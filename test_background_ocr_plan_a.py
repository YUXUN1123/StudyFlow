"""StudyFlow 方案 A：非阻塞背景逐頁 OCR 工作、去重、中斷恢復、UI 真實狀態與隔離測試。"""

import io
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
from fastapi.testclient import TestClient
from PIL import Image

from app import build_app, create_fastapi_app
from src.data.auth_service import AuthService, GUEST_COOKIE_NAME
from src.data.background_ocr_manager import BackgroundOCRManager
from src.data.local_ocr_service import LocalOCRService
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService, material_storage_scope
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.data.user_repository import UserRepository
from src.data.user_storage_context import UserStorageContext


def _create_image_pdf(pdf_path: Path, num_pages: int):
    img = Image.new("RGB", (50, 30), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    doc = fitz.open()
    for _ in range(num_pages):
        page = doc.new_page(width=200, height=150)
        page.insert_image(fitz.Rect(10, 10, 190, 140), stream=png_bytes)
    doc.save(str(pdf_path))
    doc.close()


class TestBackgroundOCRPlanA(unittest.TestCase):
    def test_01_64p_upload_zero_sync_ocr_and_immediate_preview_and_status(self):
        """1, 9: 上傳 64 頁純圖片 PDF 同步 OCR=0、64 頁皆 pending、立即回傳且原始 PDF 預覽正常。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_data = root / "data"
            pdf_path = root / "64p_scan.pdf"
            _create_image_pdf(pdf_path, 64)

            user_repo = UserRepository(storage_dir=str(base_data / "auth"))
            auth_svc = AuthService(
                user_repository=user_repo,
                oauth_config={
                    "client_id": "cid",
                    "client_secret": "csec",
                    "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
                    "session_secret": "bg-ocr-test-secret-00112233",
                    "is_production": False,
                },
            )
            fapp = create_fastapi_app(auth_service=auth_svc, base_data_dir=str(base_data))

            with TestClient(fapp) as client:
                client.get("/")
                gid = auth_svc.verify_guest_token(client.cookies.get(GUEST_COOKIE_NAME))
                g_mat_dir = UserStorageContext.from_identity(
                    {"is_authenticated": False, "guest_session_id": gid},
                    base_data_dir=str(base_data),
                ).get_path("materials", ensure_dir=True)

                sync_calls = []
                with material_storage_scope(g_mat_dir):
                    with patch.object(LocalOCRService, "ocr_pdf_page", side_effect=lambda *a, **kw: sync_calls.append(a)):
                        res = MaterialService.save_material(
                            temp_file_path=str(pdf_path),
                            subject="經濟學",
                            auto_parse=True,
                            start_background_ocr=False,  # 單獨驗證上傳階段 0 次同步 OCR
                        )
                    self.assertTrue(res["success"])
                    self.assertEqual(sync_calls, [])
                    mid = res["data"]["material_id"]
                    pc = MaterialService.get_page_parse_cache(mid)
                    self.assertEqual(len(pc), 64)
                    self.assertTrue(all(v["extraction_status"] == "pending" for v in pc.values()))

                    st = MaterialService.get_material_ocr_status(mid)
                    self.assertEqual(st["state"], "not_started")
                    self.assertEqual(st["pending_pages"], 64)
                    self.assertEqual(st["succeeded_pages"], 0)

                # 原始 PDF 預覽立即可用（HTTP 200 + application/pdf）
                r_prev = client.get(f"/api/materials/{mid}/preview")
                self.assertEqual(r_prev.status_code, 200)
                self.assertIn("application/pdf", r_prev.headers.get("content-type", ""))

    def test_02_background_worker_serial_per_page_dedup_skip_succeeded_and_shared_mkp(self):
        """2, 3, 4, 5, 7, 8: 背景逐頁串行執行、逐頁持久化、防重複排程、已成功頁不重跑、跨使用者隔離、StudyNote/MKP 共用。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "4p_scan.pdf"
            _create_image_pdf(pdf_path, 4)
            dir_u1 = str(root / "u1_mat")
            dir_u2 = str(root / "u2_mat")
            mkp_u1 = str(root / "u1_mkp")
            notes_u1 = str(root / "u1_notes")
            os.makedirs(dir_u1, exist_ok=True)
            os.makedirs(dir_u2, exist_ok=True)

            active_concurrency = 0
            max_concurrency = 0
            bg_pages = []
            first_page_started = threading.Event()
            allow_continue = threading.Event()

            def _mock_bg_ocr(fp, pnum):
                nonlocal active_concurrency, max_concurrency
                active_concurrency += 1
                max_concurrency = max(max_concurrency, active_concurrency)
                bg_pages.append(pnum)
                if pnum == 1:
                    first_page_started.set()
                    allow_continue.wait(timeout=3.0)
                time.sleep(0.01)
                active_concurrency -= 1
                return {"success": True, "ocr_text": f"背景第{pnum}頁文字", "line_count": 1, "error": None}

            mgr = BackgroundOCRManager(ocr_runner=_mock_bg_ocr)
            try:
                with material_storage_scope(dir_u1):
                    res = MaterialService.save_material(
                        temp_file_path=str(pdf_path),
                        subject="統計學",
                        auto_parse=True,
                        background_ocr_manager=mgr,
                    )
                    mid = res["data"]["material_id"]
                    dest_fp = MaterialService.get_material_file_path(mid)

                    # 等待第 1 頁啟動後，嘗試重複排程同一教材 -> 必須拒絕重複排程
                    self.assertTrue(first_page_started.wait(timeout=3.0))
                    dup = mgr.schedule_material_ocr(
                        storage_dir=dir_u1,
                        material_id=mid,
                        dest_path=dest_fp,
                        original_filename="4p_scan.pdf",
                    )
                    self.assertFalse(dup["scheduled"])
                    self.assertEqual(dup["reason"], "already_scheduled")

                    st_mid = MaterialService.get_material_ocr_status(mid, background_ocr_manager=mgr)
                    self.assertEqual(st_mid["state"], "processing")

                    allow_continue.set()
                    self.assertTrue(mgr.wait_until_idle(timeout=5.0))

                    # 確認串行執行（max_concurrency == 1）且全部 4 頁完成並寫入 page_cache
                    self.assertEqual(max_concurrency, 1)
                    self.assertEqual(bg_pages, [1, 2, 3, 4])
                    st_done = MaterialService.get_material_ocr_status(mid, background_ocr_manager=mgr)
                    self.assertEqual(st_done["state"], "completed")
                    self.assertEqual(st_done["succeeded_pages"], 4)
                    self.assertEqual(st_done["pending_pages"], 0)

                    # 再次排程同一已完成教材 -> 已成功頁全部命中快取，不重跑 OCR
                    bg_pages.clear()
                    mgr.schedule_material_ocr(
                        storage_dir=dir_u1,
                        material_id=mid,
                        dest_path=dest_fp,
                        original_filename="4p_scan.pdf",
                    )
                    self.assertTrue(mgr.wait_until_idle(timeout=5.0))
                    self.assertEqual(bg_pages, [])

                    # StudyNote 與 MKP 共用背景 OCR 結果（0 次重複 OCR）
                    mkp_svc = MaterialKnowledgeService(repository=JsonMaterialKnowledgeRepository(storage_dir=mkp_u1))
                    note_svc = StudyNoteService(
                        repository=JsonStudyNoteRepository(storage_dir=notes_u1),
                        knowledge_service=mkp_svc,
                    )
                    with patch.object(LocalOCRService, "ocr_pdf_page", side_effect=AssertionError("命中快取不應重跑")):
                        nres = note_svc.generate_and_save_note(
                            workspace_id=None,
                            owner_user_id="u1",
                            subject="統計學",
                            material_ids=[mid],
                        )
                    self.assertTrue(nres["note_id"])

                # User 2 目錄完全隔離
                with material_storage_scope(dir_u2):
                    self.assertEqual(MaterialService.get_page_parse_cache(mid), {})
            finally:
                mgr.stop()

    def test_03_interrupt_recovery_and_build_app(self):
        """6, 10: 背景工作中斷後已成功頁保留、剩餘 pending 頁可由前景按需補辨識恢復；build_app() 正常。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "3p_interrupt.pdf"
            _create_image_pdf(pdf_path, 3)
            mat_dir = str(root / "u_int_mat")
            mkp_dir = str(root / "u_int_mkp")
            os.makedirs(mat_dir, exist_ok=True)

            mgr_holder = []

            def _interrupting_ocr(fp, pnum):
                if pnum == 1:
                    # 模擬第 1 頁完成後伺服器關閉中斷背景執行緒
                    mgr_holder[0].stop()
                    return {"success": True, "ocr_text": "中斷前第1頁文字", "line_count": 1, "error": None}
                return {"success": True, "ocr_text": f"第{pnum}頁", "line_count": 1, "error": None}

            mgr = BackgroundOCRManager(ocr_runner=_interrupting_ocr)
            mgr_holder.append(mgr)

            with material_storage_scope(mat_dir):
                res = MaterialService.save_material(
                    temp_file_path=str(pdf_path),
                    subject="微積分",
                    auto_parse=True,
                    background_ocr_manager=mgr,
                )
                mid = res["data"]["material_id"]
                self.assertTrue(mgr.wait_until_idle(timeout=5.0))

                pc1 = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc1[1]["extraction_status"], "succeeded")
                self.assertEqual(pc1[2]["extraction_status"], "pending")
                self.assertEqual(pc1[3]["extraction_status"], "pending")

                # 前景 MKP 按需恢復：第 1 頁命中快取不重跑，只補齊第 2、3 頁！
                resumed_pages = []

                def _resume_ocr(fp, pnum, **kw):
                    resumed_pages.append(pnum)
                    return {"success": True, "ocr_text": f"恢復補齊第{pnum}頁", "line_count": 1, "error": None}

                mkp_svc = MaterialKnowledgeService(repository=JsonMaterialKnowledgeRepository(storage_dir=mkp_dir))
                with patch.object(LocalOCRService, "is_available", return_value=True), \
                     patch.object(LocalOCRService, "ocr_pdf_page", side_effect=_resume_ocr):
                    mkp_svc._load_scoped_materials_and_units(material_ids=[mid])

                self.assertEqual(resumed_pages, [2, 3])
                pc2 = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc2[1]["extraction_status"], "succeeded")
                self.assertEqual(pc2[2]["extraction_status"], "succeeded")
                self.assertEqual(pc2[3]["extraction_status"], "succeeded")

        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
