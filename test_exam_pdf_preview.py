"""
教師考題分析：原始考卷 PDF 預覽路由 (/api/exams/{exam_id}/preview) 安全與功能測試

驗證項目：
1. 訪客模式可正常預覽自己上傳的考卷 PDF（含繁體中文、空白與括號檔名）
2. Google 登入使用者可正常預覽自己上傳的考卷 PDF
3. 未攜帶合法 Cookie 時拒絕存取 (403)
4. 跨訪客 / 跨使用者不可讀取他人考卷 (404)
5. 不存在的 exam_id 拒絕存取 (404)
6. 非法路徑參數與指向 exams 目錄外的檔案路徑均被拒絕 (400 / 403)
"""

import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from app import GUEST_COOKIE_NAME, SESSION_COOKIE_NAME, create_fastapi_app
from src.data.auth_service import AuthService
from src.data.exam_service import ExamService, exam_storage_scope
from src.data.user_repository import UserRepository
from src.data.user_storage_context import UserStorageContext


class TestExamPdfPreview(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_data_dir = os.path.join(self.tmpdir.name, "data")
        os.makedirs(self.base_data_dir, exist_ok=True)
        self.repo = UserRepository(storage_dir=self.base_data_dir)
        self.auth_svc = AuthService(
            user_repository=self.repo,
            oauth_config={
                "env": "development",
                "is_production": False,
                "client_id": "test-client-id.apps.googleusercontent.com",
                "client_secret": "test-secret",
                "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
                "session_secret": "test-exam-preview-secret-key-32bytes",
            },
        )
        self.app = create_fastapi_app(
            auth_service=self.auth_svc,
            base_data_dir=self.base_data_dir,
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _create_dummy_pdf(self, filename: str, content: bytes = b"%PDF-1.4\n%test exam pdf\n%%EOF\n") -> str:
        src_path = os.path.join(self.tmpdir.name, filename)
        with open(src_path, "wb") as f:
            f.write(content)
        return src_path

    def _upload_exam_for_identity(self, ident: dict, filename: str, content: bytes) -> dict:
        ctx = UserStorageContext.from_identity(ident, base_data_dir=self.base_data_dir)
        exam_dir = ctx.get_path("exams", ensure_dir=True)
        src_pdf = self._create_dummy_pdf(filename, content)
        with exam_storage_scope(exam_dir):
            res = ExamService.save_uploaded_exams([src_pdf], subject="統計學", teacher="王老師", year="113-1", exam_type="期中考")
            self.assertTrue(res["success"], msg=f"Upload failed: {res}")
            exams = ExamService.get_all_exams()
            self.assertTrue(exams)
            return exams[-1]

    def test_guest_can_preview_own_chinese_exam_pdf(self):
        gid = "guest-35091b2c3ef44db02c327840"
        guest_cookie = self.auth_svc.create_guest_token(gid)
        pdf_bytes = b"%PDF-1.4\n%guest-stats-midterm\n%%EOF\n"
        rec = self._upload_exam_for_identity(
            {"is_authenticated": False, "guest_session_id": gid},
            "113_1統計學(一)期中考 (2).pdf",
            pdf_bytes,
        )

        resp = self.client.get(
            f"/api/exams/{rec['id']}/preview",
            cookies={GUEST_COOKIE_NAME: guest_cookie},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("content-type"), "application/pdf")
        self.assertNotIn("attachment", resp.headers.get("content-disposition", "").lower())
        self.assertEqual(resp.content, pdf_bytes)

    def test_google_user_can_preview_own_exam_pdf(self):
        user = self.repo.upsert_google_user(
            google_sub="sub-preview-user-1",
            email="student1@example.com",
            display_name="Student One",
        )
        session_token = self.auth_svc.create_session_token(user_id=user["user_id"])
        pdf_bytes = b"%PDF-1.4\n%google-user-exam\n%%EOF\n"
        rec = self._upload_exam_for_identity(
            {"is_authenticated": True, "user_id": user["user_id"]},
            "113_統計學期末考.pdf",
            pdf_bytes,
        )

        resp = self.client.get(
            f"/api/exams/{rec['id']}/preview",
            cookies={SESSION_COOKIE_NAME: session_token},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("content-type"), "application/pdf")
        self.assertEqual(resp.content, pdf_bytes)

    def test_cross_guest_and_cross_user_rejected(self):
        gid_a = "guest-aaaaaaaaaaaaaaaaaaaaaaaa"
        gid_b = "guest-bbbbbbbbbbbbbbbbbbbbbbbb"
        cookie_b = self.auth_svc.create_guest_token(gid_b)
        rec_a = self._upload_exam_for_identity(
            {"is_authenticated": False, "guest_session_id": gid_a},
            "guest_a_exam.pdf",
            b"%PDF-1.4\n%secret-a\n%%EOF\n",
        )

        # Guest B tries to access Guest A's exam_id
        resp = self.client.get(
            f"/api/exams/{rec_a['id']}/preview",
            cookies={GUEST_COOKIE_NAME: cookie_b},
        )
        self.assertEqual(resp.status_code, 404)

        # Authenticated user tries to access Guest A's exam_id
        user = self.repo.upsert_google_user(
            google_sub="sub-preview-user-2",
            email="student2@example.com",
            display_name="Student Two",
        )
        session_token = self.auth_svc.create_session_token(user_id=user["user_id"])
        resp_user = self.client.get(
            f"/api/exams/{rec_a['id']}/preview",
            cookies={SESSION_COOKIE_NAME: session_token},
        )
        self.assertEqual(resp_user.status_code, 404)

    def test_unauthenticated_and_invalid_paths_rejected(self):
        # 1. No cookie -> 403
        resp_no_cookie = self.client.get("/api/exams/exam-nonexistent/preview")
        self.assertEqual(resp_no_cookie.status_code, 403)

        # 2. Valid guest cookie, nonexistent exam_id -> 404
        gid = "guest-cccccccccccccccccccccccc"
        cookie = self.auth_svc.create_guest_token(gid)
        resp_missing = self.client.get(
            "/api/exams/exam-does-not-exist/preview",
            cookies={GUEST_COOKIE_NAME: cookie},
        )
        self.assertEqual(resp_missing.status_code, 404)

        # 3. Path traversal in exam_id -> 400
        resp_traversal = self.client.get(
            "/api/exams/..%5Csecret/preview",
            cookies={GUEST_COOKIE_NAME: cookie},
        )
        self.assertEqual(resp_traversal.status_code, 400)

        # 4. Tampered metadata pointing outside guest's exams directory -> 403
        outside_pdf = self._create_dummy_pdf("outside_secret.pdf", b"%PDF-1.4\n%outside\n%%EOF\n")
        ctx = UserStorageContext.from_identity(
            {"is_authenticated": False, "guest_session_id": gid},
            base_data_dir=self.base_data_dir,
        )
        exam_dir = ctx.get_path("exams", ensure_dir=True)
        meta_path = os.path.join(exam_dir, "exams_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                [
                    {
                        "id": "exam-tampered-1",
                        "filename": "outside_secret.pdf",
                        "file_path": outside_pdf,
                    }
                ],
                f,
                ensure_ascii=False,
            )

        resp_outside = self.client.get(
            "/api/exams/exam-tampered-1/preview",
            cookies={GUEST_COOKIE_NAME: cookie},
        )
        self.assertEqual(resp_outside.status_code, 403)


if __name__ == "__main__":
    unittest.main()
