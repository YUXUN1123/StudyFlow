"""StudyFlow：訪客資料自動清理與 Google 登入持續保存完整測試（全數使用 TemporaryDirectory）。"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import create_fastapi_app
from src.data.auth_service import AuthService, GUEST_COOKIE_NAME, SESSION_COOKIE_NAME
from src.data.guest_cleanup_service import delete_guest_session_data
from src.data.user_repository import UserRepository
from src.data.user_storage_context import UserStorageContext
from src.ui.components.account_widget import resolve_identity_from_request


def _populate_dummy_session_files(root_dir: Path) -> None:
    """模擬完整訪客／使用者專屬目錄內容（教材、OCR 快取、MKP、筆記、對話、考題、錯題、讀書計畫）。"""
    subdirs = [
        "materials",
        "workspaces",
        "study_notes",
        "knowledge_packs",
        "chapter_reviews",
        "conversations",
        "exams",
        "practice",
        "study_plans",
    ]
    for sub in subdirs:
        p = root_dir / sub
        p.mkdir(parents=True, exist_ok=True)
        (p / "sample.json").write_text('{"ok": true}', encoding="utf-8")
    (root_dir / "materials" / "uploaded.pdf").write_bytes(b"%PDF-1.4 dummy")
    (root_dir / "materials" / "materials_content.json").write_text('{"m1": {"page_cache": {"1": {"ocr_text": "abc"}}}}', encoding="utf-8")


class TestGuestCleanupAndPersistentLogin(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_data = Path(self._tmp.name) / "data"
        self.base_data.mkdir(parents=True, exist_ok=True)

        # 建立獨立 data/local/ 與 Google 使用者永久資料、另一個訪客資料
        self.local_dir = self.base_data / "local"
        self.local_dir.mkdir(parents=True, exist_ok=True)
        (self.local_dir / "legacy.json").write_text('{"legacy": true}', encoding="utf-8")

        self.user_repo = UserRepository(storage_dir=str(self.base_data / "auth"))
        self.google_user = self.user_repo.upsert_google_user(
            google_sub="google-sub-test-001",
            email="student@example.com",
            display_name="測試同學",
            avatar_url="",
        )
        self.google_uid = self.google_user["user_id"]
        self.google_user_dir = self.base_data / "users" / self.google_uid
        _populate_dummy_session_files(self.google_user_dir)

        self.other_guest_id = "guest-other-active-9999"
        self.other_guest_dir = self.base_data / "guest_sessions" / self.other_guest_id
        _populate_dummy_session_files(self.other_guest_dir)

        self.auth_svc = AuthService(
            user_repository=self.user_repo,
            oauth_config={
                "client_id": "test-client-id",
                "client_secret": "test-secret",
                "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
                "session_secret": "unit-test-fixed-session-secret-12345",
                "is_production": False,
            },
        )
        self.app = create_fastapi_app(auth_service=self.auth_svc, base_data_dir=str(self.base_data))

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_guest_refresh_deletes_old_data_and_creates_blank_session(self):
        """訪客重新整理：刪除舊訪客所有專屬資料、建立全新空白工作階段，且不影響其他訪客、Google 使用者與 data/local/。"""
        with TestClient(self.app) as client:
            # 第一次進入 StudyFlow（訪客模式）
            r1 = client.get("/")
            self.assertEqual(r1.status_code, 200)
            cookie1 = client.cookies.get(GUEST_COOKIE_NAME)
            self.assertTrue(cookie1)
            gid1 = self.auth_svc.verify_guest_token(cookie1)
            self.assertTrue(gid1.startswith("guest-"))

            # 模擬訪客建立教材、OCR 快取、筆記、對話等資料
            gid1_dir = self.base_data / "guest_sessions" / gid1
            _populate_dummy_session_files(gid1_dir)
            self.assertTrue((gid1_dir / "materials" / "uploaded.pdf").exists())

            # 訪客重新整理網頁
            r2 = client.get("/")
            self.assertEqual(r2.status_code, 200)
            cookie2 = client.cookies.get(GUEST_COOKIE_NAME)
            gid2 = self.auth_svc.verify_guest_token(cookie2)
            self.assertTrue(gid2.startswith("guest-"))
            self.assertNotEqual(gid1, gid2)

            # 舊訪客資料已從硬碟徹底刪除
            self.assertFalse(gid1_dir.exists())

            # 新工作階段完全空白
            ctx2 = UserStorageContext.from_identity(
                {"is_authenticated": False, "guest_session_id": gid2},
                base_data_dir=str(self.base_data),
            )
            self.assertEqual(list(Path(ctx2.root_dir).iterdir()), [])

            # 其他訪客、Google 使用者永久資料、data/local/ 完全不受影響
            self.assertTrue((self.other_guest_dir / "materials" / "uploaded.pdf").exists())
            self.assertTrue((self.google_user_dir / "materials" / "uploaded.pdf").exists())
            self.assertTrue((self.local_dir / "legacy.json").exists())

    def test_02_google_login_persists_across_refresh_reopen_and_only_explicit_logout(self):
        """Google 使用者：重整、切換頁面、關閉重開皆保持登入；唯有主動登出才登出並保留永久資料，登出後重進為全新訪客。"""
        session_token = self.auth_svc.create_session_token(user_id=self.google_uid)

        # 1. 登入後重整網頁：保持登入，不發訪客 Cookie，不刪 Google 資料
        with TestClient(self.app) as client:
            client.cookies.set(SESSION_COOKIE_NAME, session_token)
            r1 = client.get("/")
            self.assertEqual(r1.status_code, 200)
            self.assertIsNone(client.cookies.get(GUEST_COOKIE_NAME))

            # 解析身分（模擬 app.load 與切換頁面）
            fake_req = SimpleNamespace(cookies={SESSION_COOKIE_NAME: session_token}, headers={})
            ident = resolve_identity_from_request(fake_req, self.auth_svc)
            self.assertTrue(ident["is_authenticated"])
            self.assertEqual(ident["user_id"], self.google_uid)

            # 再次重整
            r2 = client.get("/")
            self.assertEqual(r2.status_code, 200)
            ident2 = resolve_identity_from_request(fake_req, self.auth_svc)
            self.assertTrue(ident2["is_authenticated"])

        # 2. 關閉瀏覽器後重開（全新 TestClient 帶入有效期內 Cookie）：仍保持登入
        with TestClient(self.app) as client_reopen:
            client_reopen.cookies.set(SESSION_COOKIE_NAME, session_token)
            r_reopen = client_reopen.get("/")
            self.assertEqual(r_reopen.status_code, 200)
            fake_req = SimpleNamespace(cookies={SESSION_COOKIE_NAME: session_token}, headers={})
            ident_reopen = resolve_identity_from_request(fake_req, self.auth_svc)
            self.assertTrue(ident_reopen["is_authenticated"])
            self.assertEqual(ident_reopen["user_id"], self.google_uid)

            # 3. 主動點擊「登出」
            r_logout = client_reopen.get("/auth/logout", follow_redirects=False)
            self.assertEqual(r_logout.status_code, 302)
            # Token 已被撤銷
            self.assertIsNone(self.auth_svc.verify_session_token(session_token))
            # Google 永久資料完整保留
            self.assertTrue((self.google_user_dir / "materials" / "uploaded.pdf").exists())

            # 4. 登出後重新進入 → 進入全新訪客模式
            client_reopen.cookies.delete(SESSION_COOKIE_NAME)
            r_after = client_reopen.get("/")
            self.assertEqual(r_after.status_code, 200)
            new_guest_cookie = client_reopen.cookies.get(GUEST_COOKIE_NAME)
            self.assertTrue(self.auth_svc.verify_guest_token(new_guest_cookie).startswith("guest-"))

    def test_03_multitab_handoff_protection_and_cleanup_error_resilience(self):
        """多分頁／進行中 OAuth handoff 保護不誤刪；清理失敗時不影響新工作階段與其他使用者；非法路徑絕不刪除。"""
        # 1. 進行中 OAuth handoff 保護：不得誤刪
        gid_handoff = "guest-handoff-active-1111"
        handoff_dir = self.base_data / "guest_sessions" / gid_handoff
        _populate_dummy_session_files(handoff_dir)
        res_prot = delete_guest_session_data(
            gid_handoff,
            base_data_dir=str(self.base_data),
            protected_guest_ids={gid_handoff},
        )
        self.assertFalse(res_prot["deleted"])
        self.assertEqual(res_prot["skipped_reason"], "protected_active_session")
        self.assertTrue(handoff_dir.exists())

        # 2. 路徑穿越／非法 ID 拒絕刪除
        for bad_id in ("", "default", "../users", "users/" + self.google_uid, "local"):
            res_bad = delete_guest_session_data(bad_id, base_data_dir=str(self.base_data))
            self.assertFalse(res_bad["deleted"])

        # 3. 清理失敗（I/O 權限錯誤）不影響新工作階段建立與其他使用者
        with TestClient(self.app) as client:
            client.get("/")
            gid_err = self.auth_svc.verify_guest_token(client.cookies.get(GUEST_COOKIE_NAME))
            err_dir = self.base_data / "guest_sessions" / gid_err
            _populate_dummy_session_files(err_dir)

            with patch.object(shutil, "rmtree", side_effect=PermissionError("File locked")):
                r_refresh = client.get("/")
                self.assertEqual(r_refresh.status_code, 200)
                gid_new = self.auth_svc.verify_guest_token(client.cookies.get(GUEST_COOKIE_NAME))
                self.assertTrue(gid_new.startswith("guest-"))
                self.assertNotEqual(gid_new, gid_err)

        # Google 使用者與 data/local/ 仍完好
        self.assertTrue((self.google_user_dir / "materials" / "uploaded.pdf").exists())
        self.assertTrue((self.local_dir / "legacy.json").exists())

    def test_04_two_tabs_active_op_protection_and_server_restart_persistence(self):
        """1, 2, 3, 5, 6: 雙分頁進行中操作不被另一分頁重整誤刪；重整分頁仍獲空白工作階段；伺服器重啟後 Google 登入仍有效。"""
        from src.data.user_storage_context import user_storage_scopes

        # --- A. 雙分頁操作與重整保護 ---
        with TestClient(self.app) as client:
            # 分頁 1 載入並建立資料
            client.get("/")
            gid_tab1 = self.auth_svc.verify_guest_token(client.cookies.get(GUEST_COOKIE_NAME))
            tab1_dir = self.base_data / "guest_sessions" / gid_tab1
            _populate_dummy_session_files(tab1_dir)
            tab1_ident = {"is_authenticated": False, "guest_session_id": gid_tab1}

            # 分頁 1 正在執行操作（進入 user_storage_scopes），同時分頁 2 重整 GET /
            with user_storage_scopes(tab1_ident, base_data_dir=str(self.base_data)):
                r_tab2 = client.get("/")
                self.assertEqual(r_tab2.status_code, 200)
                gid_tab2 = self.auth_svc.verify_guest_token(client.cookies.get(GUEST_COOKIE_NAME))
                self.assertNotEqual(gid_tab1, gid_tab2)
                # 分頁 1 進行中的資料絕對不能被誤刪！
                self.assertTrue((tab1_dir / "materials" / "uploaded.pdf").exists())
                # 分頁 2 仍獲得全新空白工作階段
                ctx_tab2 = UserStorageContext.from_identity(
                    {"is_authenticated": False, "guest_session_id": gid_tab2},
                    base_data_dir=str(self.base_data),
                )
                self.assertEqual(list(Path(ctx_tab2.root_dir).iterdir()), [])

        # --- B. 伺服器重啟後 Google 登入持續有效（固定 Secret 與本機持久化 Secret） ---
        # 1) 固定 SESSION_SECRET 重啟
        tok_fixed = self.auth_svc.create_session_token(user_id=self.google_uid)
        restarted_svc_fixed = AuthService(
            user_repository=self.user_repo,
            oauth_config={
                "client_id": "test-client-id",
                "client_secret": "test-secret",
                "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
                "session_secret": "unit-test-fixed-session-secret-12345",
                "is_production": False,
            },
        )
        self.assertIsNotNone(restarted_svc_fixed.verify_session_token(tok_fixed))

        # 2) 未設定環境變數 Secret 時，透過本機 .session_secret 持久化：重啟後仍有效，且登出可撤銷
        svc_local_1 = AuthService(
            user_repository=self.user_repo,
            oauth_config={"client_id": "c", "client_secret": "s", "redirect_uri": "http://127.0.0.1:7860/auth/google/callback", "session_secret": "", "is_production": False},
        )
        tok_local = svc_local_1.create_session_token(user_id=self.google_uid)
        svc_local_2 = AuthService(
            user_repository=self.user_repo,
            oauth_config={"client_id": "c", "client_secret": "s", "redirect_uri": "http://127.0.0.1:7860/auth/google/callback", "session_secret": "", "is_production": False},
        )
        self.assertIsNotNone(svc_local_2.verify_session_token(tok_local))
        svc_local_2.revoke_session(tok_local)
        self.assertIsNone(svc_local_2.verify_session_token(tok_local))


if __name__ == "__main__":
    unittest.main()
