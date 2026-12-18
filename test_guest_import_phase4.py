import json
import os
import tempfile
import unittest
from unittest.mock import patch

from app import build_app
from src.data.auth_service import AuthService, SESSION_COOKIE_NAME
from src.data.guest_import_service import GuestImportService
from src.data.user_repository import UserRepository
from src.data.user_storage_context import UserStorageContext
from src.ui.components.account_widget import resolve_identity_from_request


class _DummyReq:
    def __init__(self, cookies=None):
        self.cookies = cookies or {}


class TestGuestImportPhase4(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.guest_a = {"is_authenticated": False, "guest_session_id": "guest-imp-aaa1"}
        self.guest_b = {"is_authenticated": False, "guest_session_id": "guest-imp-bbb2"}
        self.user_a = {
            "is_authenticated": True,
            "user_id": "usr-imp-a01",
            "handoff_guest_session_id": "guest-imp-aaa1",
        }
        self.user_b = {
            "is_authenticated": True,
            "user_id": "usr-imp-b02",
            "handoff_guest_session_id": "",
        }
        self.svc = GuestImportService(base_data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _seed_guest_data(self, guest_identity):
        g_ctx = UserStorageContext.from_identity(guest_identity, base_data_dir=self.tmpdir.name)
        mat_dir = g_ctx.get_path("materials", ensure_dir=True)
        os.makedirs(os.path.join(mat_dir, "files"), exist_ok=True)
        with open(os.path.join(mat_dir, "files", "doc1.pdf"), "wb") as f:
            f.write(b"%PDF-1.4\n")
        with open(os.path.join(mat_dir, "materials_metadata.json"), "w", encoding="utf-8") as f:
            json.dump([{"material_id": "mat-g1", "title": "Guest PDF"}], f)
        with open(os.path.join(mat_dir, "materials_content.json"), "w", encoding="utf-8") as f:
            json.dump({"mat-g1": {"pages": ["hello"]}}, f)

        notes_dir = g_ctx.get_path("study_notes", ensure_dir=True)
        os.makedirs(os.path.join(notes_dir, "notes"), exist_ok=True)
        with open(os.path.join(notes_dir, "notes", "note-g1.json"), "w", encoding="utf-8") as f:
            json.dump({"note": {"note_id": "note-g1"}}, f)

        prac_dir = g_ctx.get_path("practice", ensure_dir=True)
        with open(os.path.join(prac_dir, "wrong_questions.json"), "w", encoding="utf-8") as f:
            json.dump([{"wrong_id": "w-g1", "subject": "資安"}], f)

        # 模擬含敏感鍵的 ai_preferences.json，驗證絕不匯入 api_key
        with open(g_ctx.get_path("ai_preferences.json"), "w", encoding="utf-8") as f:
            json.dump({"ai_source": "personal", "personal_provider": "gemini", "personal_model": "gemini-3.5-flash-lite", "api_key": "SECRET_KEY"}, f)
        return g_ctx

    def test_01_import_success_dedup_preserve_existing_and_strip_secrets(self):
        g_ctx = self._seed_guest_data(self.guest_a)
        u_ctx = UserStorageContext.from_identity(self.user_a, base_data_dir=self.tmpdir.name)

        # 預先在使用者 A 目錄放入既有資料，驗證不被覆蓋
        u_mat_dir = u_ctx.get_path("materials", ensure_dir=True)
        with open(os.path.join(u_mat_dir, "materials_metadata.json"), "w", encoding="utf-8") as f:
            json.dump([{"material_id": "mat-existing", "title": "Existing"}], f)

        summary = self.svc.get_pending_import_summary(self.user_a)
        self.assertIsNotNone(summary)
        self.assertEqual(summary["counts"]["materials"], 1)
        self.assertEqual(summary["counts"]["study_notes"], 1)

        res = self.svc.import_guest_data(self.user_a)
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "completed")

        # 既有資料與新匯入資料並存
        with open(os.path.join(u_mat_dir, "materials_metadata.json"), "r", encoding="utf-8") as f:
            mats = json.load(f)
        self.assertEqual({m["material_id"] for m in mats}, {"mat-existing", "mat-g1"})

        # 原訪客資料未被刪除
        self.assertTrue(os.path.isfile(os.path.join(g_ctx.root_dir, "materials", "files", "doc1.pdf")))

        # API Key 絕未被匯入
        with open(u_ctx.get_path("ai_preferences.json"), "r", encoding="utf-8") as f:
            pref = json.load(f)
        self.assertNotIn("api_key", pref)

        # 重複匯入不產生重複資料
        res2 = self.svc.import_guest_data(self.user_a)
        self.assertTrue(res2["already_imported"])
        self.assertIsNone(self.svc.get_pending_import_summary(self.user_a))

        # 使用者 B 完全隔離
        self.assertIsNone(self.svc.get_pending_import_summary(self.user_b))

    def test_02_partial_failure_keeps_guest_data_and_allows_retry(self):
        self._seed_guest_data(self.guest_a)
        with patch.object(GuestImportService, "_copy_missing_files", side_effect=OSError("disk full")):
            res_fail = self.svc.import_guest_data(self.user_a)
        self.assertFalse(res_fail["success"])
        self.assertEqual(res_fail["status"], "partial")

        # 重試後可順利完成
        res_ok = self.svc.import_guest_data(self.user_a)
        self.assertTrue(res_ok["success"])
        self.assertEqual(res_ok["status"], "completed")

    def test_03_decline_import_stops_prompting(self):
        self._seed_guest_data(self.guest_a)
        self.assertIsNotNone(self.svc.get_pending_import_summary(self.user_a))
        self.assertTrue(self.svc.decline_import(self.user_a))
        self.assertIsNone(self.svc.get_pending_import_summary(self.user_a))

    def test_04_resolve_identity_carries_handoff_and_build_app(self):
        repo = UserRepository(storage_dir=os.path.join(self.tmpdir.name, "users_auth"))
        auth = AuthService(
            user_repository=repo,
            oauth_config={
                "env": "development",
                "is_production": False,
                "client_id": "cid",
                "client_secret": "csec",
                "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
                "session_secret": "test-secret-key-32bytes-minimum",
            },
        )
        u = repo.upsert_google_user(google_sub="sub-imp", email="imp@example.com")
        tok = auth.create_session_token(user_id=u["user_id"], handoff_guest_session_id="guest-imp-aaa1")
        ident = resolve_identity_from_request(_DummyReq({SESSION_COOKIE_NAME: tok}), auth)
        self.assertTrue(ident["is_authenticated"])
        self.assertEqual(ident["handoff_guest_session_id"], "guest-imp-aaa1")
        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
