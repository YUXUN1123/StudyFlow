"""StudyFlow：64 頁掃描 PDF 上傳有限頁數同步 OCR、逐頁保存、pending 後續補齊與隔離測試。"""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
from PIL import Image

from app import build_app
from src.data.local_ocr_service import LocalOCRService
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService, material_storage_scope
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService


def _create_64p_image_pdf(pdf_path: Path, num_pages: int = 64):
    """快速建立 64 頁純圖片掃描 PDF（無 PDF 文字層）。"""
    img = Image.new("RGB", (60, 40), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    doc = fitz.open()
    for _ in range(num_pages):
        page = doc.new_page(width=200, height=150)
        page.insert_image(fitz.Rect(10, 10, 190, 140), stream=png_bytes)
    doc.save(str(pdf_path))
    doc.close()


class TestBoundedUploadOcr64P(unittest.TestCase):
    def test_01_64p_upload_caps_sync_ocr_at_8_persists_per_page_and_backfills_pending(self):
        """1, 2, 3, 4, 5, 6, 8: 64 頁掃描 PDF 上傳僅同步 OCR 前 8 頁、逐頁即時保存、其餘標記 pending、後續可補齊且已成功頁不重跑。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "scan_64p.pdf"
            _create_64p_image_pdf(pdf_path, num_pages=64)
            mat_dir = str(root / "user_a_materials")
            mkp_dir = str(root / "user_a_mkp")
            notes_dir = str(root / "user_a_notes")
            os.makedirs(mat_dir, exist_ok=True)

            called_pages = []
            saved_during_ocr = []

            def _fake_ocr(fp, pnum, **kwargs):
                called_pages.append(pnum)
                # 驗證第 2 頁開始時，第 1 頁已經寫入磁碟 page_cache（逐頁即時保存）
                if pnum == 2:
                    cur_cache = MaterialService.get_page_parse_cache(mid_holder[0]) if mid_holder else {}
                    saved_during_ocr.append(cur_cache)
                if pnum == 3:
                    return {"success": False, "ocr_text": "", "line_count": 0, "error": "simulated page 3 error"}
                return {"success": True, "ocr_text": f"第 {pnum} 頁辨識文字內容", "line_count": 1, "error": None}

            mid_holder = []
            orig_upsert = MaterialService.upsert_page_parse_cache
            upsert_calls = []

            def _spy_upsert(material_id, entries):
                if not mid_holder:
                    mid_holder.append(material_id)
                upsert_calls.append([e.get("page_num") for e in entries])
                return orig_upsert(material_id, entries)

            with material_storage_scope(mat_dir):
                with patch.object(LocalOCRService, "is_available", return_value=True), \
                     patch.object(LocalOCRService, "ocr_pdf_page", side_effect=_fake_ocr), \
                     patch.object(MaterialService, "upsert_page_parse_cache", side_effect=_spy_upsert):
                    res = MaterialService.save_material(
                        temp_file_path=str(pdf_path),
                        subject="統計學",
                        auto_parse=True,
                        max_sync_ocr_pages=8,
                        start_background_ocr=False,
                    )

                self.assertTrue(res["success"])
                mid = res["data"]["material_id"]
                # 1. 上傳同步 OCR 嚴格不超過 8 頁
                self.assertEqual(called_pages, [1, 2, 3, 4, 5, 6, 7, 8])
                # 2. 驗證逐頁即時保存（初始化 1 次 + 8 頁各 1 次 = 9 次，且第 2 頁執行時第 1 頁已在磁碟）
                self.assertGreaterEqual(len(upsert_calls), 9)
                self.assertEqual(saved_during_ocr[0][1]["extraction_status"], "succeeded")

                # 3 & 4. 第 1,2,4..8 頁為 succeeded、第 3 頁為 failed、第 9..64 頁為 pending，原始 PDF 完好
                pc = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(len(pc), 64)
                self.assertEqual(pc[1]["extraction_status"], "succeeded")
                self.assertEqual(pc[3]["extraction_status"], "failed")
                self.assertEqual(pc[8]["extraction_status"], "succeeded")
                self.assertEqual(pc[9]["extraction_status"], "pending")
                self.assertEqual(pc[64]["extraction_status"], "pending")
                self.assertTrue(os.path.isfile(MaterialService.get_material_file_path(mid)))

                # 5 & 6 & 8. 後續 MKP / StudyNote 載入第 7～10 頁：
                # 第 7, 8 頁命中快取不重跑 OCR；第 9, 10 頁（pending）自動補齊！
                backfill_calls = []

                def _fake_backfill_ocr(fp, pnum, **kwargs):
                    backfill_calls.append(pnum)
                    return {"success": True, "ocr_text": f"補齊第 {pnum} 頁 OCR 文字", "line_count": 1, "error": None}

                mkp_svc = MaterialKnowledgeService(
                    repository=JsonMaterialKnowledgeRepository(storage_dir=mkp_dir)
                )
                with patch.object(LocalOCRService, "is_available", return_value=True), \
                     patch.object(LocalOCRService, "ocr_pdf_page", side_effect=_fake_backfill_ocr):
                    _, _, units, _, _ = mkp_svc._load_scoped_materials_and_units(
                        material_ids=[mid],
                        page_start=7,
                        page_end=10,
                    )

                self.assertEqual(backfill_calls, [9, 10])
                pc_after = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc_after[9]["extraction_status"], "succeeded")
                self.assertEqual(pc_after[10]["extraction_status"], "succeeded")
                self.assertIn("補齊第 9 頁 OCR 文字", units[2]["text"])

                # StudyNote 共用已補齊快取（第 7～10 頁皆不重跑 OCR）
                note_svc = StudyNoteService(
                    repository=JsonStudyNoteRepository(storage_dir=notes_dir),
                    knowledge_service=mkp_svc,
                )
                with patch.object(LocalOCRService, "ocr_pdf_page", side_effect=AssertionError("不應重跑已快取頁")):
                    note_res = note_svc.generate_and_save_note(
                        workspace_id=None,
                        owner_user_id="user_a",
                        subject="統計學",
                        material_ids=[mid],
                        page_range=(7, 10),
                    )
                self.assertTrue(note_res["note_id"])

    def test_02_guest_and_google_ocr_cache_isolation_and_build_app(self):
        """7: Guest 與 Google 使用者 OCR 快取完全隔離，且 build_app() 正常。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "mini.pdf"
            _create_64p_image_pdf(pdf_path, num_pages=2)
            guest_dir = str(root / "guest_mat")
            google_dir = str(root / "google_mat")
            os.makedirs(guest_dir, exist_ok=True)
            os.makedirs(google_dir, exist_ok=True)

            with material_storage_scope(guest_dir):
                with patch.object(LocalOCRService, "is_available", return_value=True), \
                     patch.object(
                         LocalOCRService,
                         "ocr_pdf_page",
                         return_value={"success": True, "ocr_text": "Guest專屬OCR", "line_count": 1, "error": None},
                     ):
                    r = MaterialService.save_material(
                        temp_file_path=str(pdf_path),
                        subject="數學",
                        auto_parse=True,
                        max_sync_ocr_pages=8,
                        start_background_ocr=False,
                    )
                gid_mid = r["data"]["material_id"]
                self.assertEqual(MaterialService.get_page_parse_cache(gid_mid)[1]["ocr_text"], "Guest專屬OCR")

            with material_storage_scope(google_dir):
                self.assertEqual(MaterialService.get_page_parse_cache(gid_mid), {})

        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
