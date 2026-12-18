"""StudyFlow：真實圖片型掃描 PDF 本機 RapidOCR 與認證教材預覽安全測試（TemporaryDirectory 隔離）。"""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app import create_fastapi_app
from src.data.auth_service import AuthService, GUEST_COOKIE_NAME, SESSION_COOKIE_NAME
from src.data.local_ocr_service import LocalOCRService
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService, material_storage_scope
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.data.user_repository import UserRepository
from src.data.user_storage_context import UserStorageContext, user_storage_scopes


def _create_image_only_scanned_pdf(pdf_path: Path, text_lines):
    """建立真正的圖片型掃描 PDF（無任何 PDF 文字層，僅內嵌點陣圖）。"""
    img = Image.new("RGB", (1000, 420), color="white")
    draw = ImageDraw.Draw(img)
    font = None
    for font_candidate in (
        "C:/Windows/Fonts/msjh.ttc",
        "C:/Windows/Fonts/mingliu.ttc",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if os.path.exists(font_candidate):
            try:
                font = ImageFont.truetype(font_candidate, 40)
                break
            except Exception:
                pass
    y = 60
    for line in text_lines:
        draw.text((60, y), line, fill="black", font=font)
        y += 80
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    doc = fitz.open()
    page = doc.new_page(width=595, height=300)
    page.insert_image(fitz.Rect(20, 20, 575, 280), stream=png_bytes)
    doc.save(str(pdf_path))
    doc.close()


class TestScannedPdfOcrAndMaterialPreview(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_data = Path(self._tmp.name) / "data"
        self.base_data.mkdir(parents=True, exist_ok=True)
        self.user_repo = UserRepository(storage_dir=str(self.base_data / "auth"))
        self.user_a = self.user_repo.upsert_google_user(
            google_sub="sub-preview-a", email="a@example.com", display_name="User A", avatar_url=""
        )
        self.user_b = self.user_repo.upsert_google_user(
            google_sub="sub-preview-b", email="b@example.com", display_name="User B", avatar_url=""
        )
        self.auth_svc = AuthService(
            user_repository=self.user_repo,
            oauth_config={
                "client_id": "cid",
                "client_secret": "csec",
                "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
                "session_secret": "fixed-test-secret-for-preview-987654",
                "is_production": False,
            },
        )
        self.app = create_fastapi_app(auth_service=self.auth_svc, base_data_dir=str(self.base_data))

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_real_image_only_scanned_pdf_triggers_rapidocr_writes_cache_and_shares_with_studynote(self):
        """1, 2, 4: 真實圖片型掃描 PDF 上傳自動觸發本機 RapidOCR、寫入 page_cache，並由 StudyNote / MKP 共用不重跑。"""
        self.assertTrue(LocalOCRService.is_available(), "RapidOCR 必須可用")
        scan_pdf = Path(self._tmp.name) / "5～(1) 統計學掃描.pdf"
        _create_image_only_scanned_pdf(scan_pdf, ["Chapter 4 Probability", "Bayes Theorem 2026"])

        ident = {"is_authenticated": True, "user_id": self.user_a["user_id"]}
        ctx = UserStorageContext.from_identity(ident, base_data_dir=str(self.base_data))
        mat_dir = ctx.get_path("materials", ensure_dir=True)
        notes_dir = ctx.get_path("study_notes", ensure_dir=True)
        mkp_dir = ctx.get_path("knowledge_packs", ensure_dir=True)

        with material_storage_scope(mat_dir):
            save_res = MaterialService.save_material(
                temp_file_path=str(scan_pdf),
                subject="統計學",
                auto_parse=True,
                max_sync_ocr_pages=8,
                start_background_ocr=False,
            )
            self.assertTrue(save_res["success"])
            mid = save_res["data"]["material_id"]

            # 驗證已寫入 page_cache 且確實辨識出圖片內文字
            pc = MaterialService.get_page_parse_cache(mid)
            self.assertIn(1, pc)
            self.assertEqual(pc[1]["extraction_source"], "local_ocr")
            self.assertEqual(pc[1]["extraction_status"], "succeeded")
            self.assertTrue(len(pc[1]["ocr_text"]) > 5)
            self.assertIn("Probability", pc[1]["ocr_text"])

            # 驗證 StudyNote 與 MKP 共用 page_cache（不重複呼叫 RapidOCR）
            mkp_svc = MaterialKnowledgeService(repository=JsonMaterialKnowledgeRepository(storage_dir=mkp_dir))
            note_svc = StudyNoteService(
                repository=JsonStudyNoteRepository(storage_dir=notes_dir),
                knowledge_service=mkp_svc,
            )
            with patch.object(LocalOCRService, "ocr_pdf_page", side_effect=AssertionError("命中快取不應重跑 OCR")):
                note_res = note_svc.generate_and_save_note(
                    workspace_id=None,
                    owner_user_id=self.user_a["user_id"],
                    subject="統計學",
                    material_ids=[mid],
                )
            self.assertTrue(note_res["note_id"])

    def test_02_ocr_failure_preserves_original_material_and_allows_retry(self):
        """3: OCR 失敗時保留原始 PDF 與 metadata，標記 failed 且不中斷上傳。"""
        scan_pdf = Path(self._tmp.name) / "fail_scan.pdf"
        _create_image_only_scanned_pdf(scan_pdf, ["Test OCR Failure"])
        mat_dir = str(self.base_data / "users" / self.user_a["user_id"] / "materials")
        os.makedirs(mat_dir, exist_ok=True)

        with material_storage_scope(mat_dir):
            with patch.object(
                LocalOCRService,
                "ocr_pdf_page",
                return_value={"success": False, "ocr_text": "", "line_count": 0, "error": "simulated failure"},
            ):
                save_res = MaterialService.save_material(
                    temp_file_path=str(scan_pdf),
                    subject="統計學",
                    auto_parse=True,
                    max_sync_ocr_pages=8,
                    start_background_ocr=False,
                )
            self.assertTrue(save_res["success"])
            mid = save_res["data"]["material_id"]
            self.assertTrue(os.path.isfile(MaterialService.get_material_file_path(mid)))
            pc = MaterialService.get_page_parse_cache(mid)
            self.assertEqual(pc[1]["extraction_status"], "failed")

    def test_03_material_preview_guest_google_unicode_and_strict_isolation(self):
        """5, 6, 7, 8, 9: 合法 Guest／Google 可預覽含中文括號波浪號之自己的 PDF；跨 Guest／跨 Google／未認證／路徑穿越皆拒絕。"""
        special_pdf = Path(self._tmp.name) / "5～(1) 統計學 講義.pdf"
        _create_image_only_scanned_pdf(special_pdf, ["Preview Test"])

        # 1) Guest 1 上傳含特殊字元檔名 PDF 並預覽自己的檔案
        with TestClient(self.app) as c_guest1:
            r_home = c_guest1.get("/")
            self.assertEqual(r_home.status_code, 200)
            g1_cookie = c_guest1.cookies.get(GUEST_COOKIE_NAME)
            g1_id = self.auth_svc.verify_guest_token(g1_cookie)
            g1_ident = {"is_authenticated": False, "guest_session_id": g1_id}
            g1_mat_dir = UserStorageContext.from_identity(g1_ident, base_data_dir=str(self.base_data)).get_path("materials", ensure_dir=True)
            with material_storage_scope(g1_mat_dir):
                res_g1 = MaterialService.save_material(
                    temp_file_path=str(special_pdf),
                    subject="統計學",
                    auto_parse=False,
                )
            mid_g1 = res_g1["data"]["material_id"]

            # Guest 1 預覽自己的 PDF -> 200 + application/pdf
            r_prev_g1 = c_guest1.get(f"/api/materials/{mid_g1}/preview")
            self.assertEqual(r_prev_g1.status_code, 200)
            self.assertIn("application/pdf", r_prev_g1.headers.get("content-type", ""))
            self.assertTrue(r_prev_g1.content.startswith(b"%PDF"))

            # 路徑穿越嘗試 -> 拒絕（400/404）
            r_trav = c_guest1.get("/api/materials/..%2F..%2Fsecret/preview")
            self.assertIn(r_trav.status_code, (400, 403, 404))

        # 2) Guest 2 不可預覽 Guest 1 的 PDF
        with TestClient(self.app) as c_guest2:
            c_guest2.get("/")
            r_g2_steal = c_guest2.get(f"/api/materials/{mid_g1}/preview")
            self.assertIn(r_g2_steal.status_code, (403, 404))

        # 3) 未攜帶任何 Cookie -> 403
        with TestClient(self.app) as c_anon:
            r_anon = c_anon.get(f"/api/materials/{mid_g1}/preview")
            self.assertEqual(r_anon.status_code, 403)

        # 4) Google User A 上傳 PDF；User A 可預覽，User B 不可預覽
        tok_a = self.auth_svc.create_session_token(user_id=self.user_a["user_id"])
        tok_b = self.auth_svc.create_session_token(user_id=self.user_b["user_id"])
        ua_mat_dir = UserStorageContext.from_identity(
            {"is_authenticated": True, "user_id": self.user_a["user_id"]},
            base_data_dir=str(self.base_data),
        ).get_path("materials", ensure_dir=True)
        with material_storage_scope(ua_mat_dir):
            res_ua = MaterialService.save_material(
                temp_file_path=str(special_pdf),
                subject="統計學",
                auto_parse=False,
            )
        mid_ua = res_ua["data"]["material_id"]

        with TestClient(self.app) as c_ua:
            c_ua.cookies.set(SESSION_COOKIE_NAME, tok_a)
            r_ua = c_ua.get(f"/api/materials/{mid_ua}/preview")
            self.assertEqual(r_ua.status_code, 200)
            self.assertTrue(r_ua.content.startswith(b"%PDF"))

        with TestClient(self.app) as c_ub:
            c_ub.cookies.set(SESSION_COOKIE_NAME, tok_b)
            r_ub = c_ub.get(f"/api/materials/{mid_ua}/preview")
            self.assertIn(r_ub.status_code, (403, 404))


if __name__ == "__main__":
    unittest.main()
