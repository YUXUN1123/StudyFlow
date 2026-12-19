"""StudyFlow 教材 OCR、內嵌圖片、數學公式與長篇分批處理自動化測試。"""

import io
import os
import tempfile
import unittest

import fitz
from PIL import Image

from src.data.local_ocr_service import LocalOCRService


def _create_sample_png_bytes(width: int = 200, height: int = 120) -> bytes:
    img = Image.new("RGB", (width, height), color=(240, 245, 250))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestOcrFormulaBatchImprovements(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.pdf_path = os.path.join(self.tmpdir.name, "sample_textbook.pdf")
        doc = fitz.open()
        # 建立 10 頁測試 PDF：第 1 頁含內嵌圖片，其餘頁供分批與重試測試
        img_bytes = _create_sample_png_bytes(220, 140)
        for i in range(10):
            page = doc.new_page(width=595, height=842)
            if i == 0:
                page.insert_text((50, 80), "Chapter 1: Normal text layer with embedded figure.")
                page.insert_image(fitz.Rect(50, 120, 270, 260), stream=img_bytes)
            else:
                page.insert_image(fitz.Rect(50, 100, 300, 280), stream=img_bytes)
        doc.save(self.pdf_path)
        doc.close()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_math_symbol_normalization_and_confidence_needs_review(self):
        # 高信心度含公式與表格
        high_conf_engine = lambda _b: (
            [
                ([[0, 0]], "條件機率：0 <= P(A|B) <= 1, x != 0, mu +- sigma", 0.92),
                ([[0, 20]], "項目    數值    備註", 0.89),
            ],
            0.05,
        )
        res_ok = LocalOCRService.ocr_image_bytes(b"fake_png", ocr_engine=high_conf_engine)
        self.assertTrue(res_ok["success"])
        self.assertFalse(res_ok["needs_review"])
        self.assertIn("≤", res_ok["ocr_text"])
        self.assertIn("≠", res_ok["ocr_text"])
        self.assertIn("±", res_ok["ocr_text"])
        self.assertGreaterEqual(res_ok["avg_confidence"], 0.85)

        # 低信心度 -> 必須明確標記 needs_review=True
        low_conf_engine = lambda _b: (
            [([[0, 0]], "模糊公式 ???", 0.41)],
            0.05,
        )
        res_low = LocalOCRService.ocr_image_bytes(b"fake_png", ocr_engine=low_conf_engine)
        self.assertTrue(res_low["success"])
        self.assertTrue(res_low["needs_review"])
        self.assertIn("人工確認", res_low["review_reason"])

    def test_02_embedded_image_ocr_on_text_pdf_preserves_page_number(self):
        fake_engine = lambda _b: ([([[0, 0]], "圖 1-1：供需平衡曲線 P* >= 10", 0.91)], 0.02)
        emb = LocalOCRService.ocr_pdf_embedded_images(
            self.pdf_path,
            page_num=1,
            ocr_engine=fake_engine,
        )
        self.assertTrue(emb["success"])
        self.assertEqual(emb["page_number"], 1)
        self.assertEqual(emb["image_count"], 1)
        self.assertIn("[內嵌圖片 OCR 辨識]", emb["ocr_text"])
        self.assertIn("≥", emb["ocr_text"])

    def test_03_long_textbook_batched_processing_cache_skip_and_retry(self):
        # 10 頁教材，batch_size=4 -> 應分成 3 批（4+4+2），完整處理不截斷
        page_units = []
        for p in range(1, 11):
            if p == 1:
                # 一般文字頁＋內嵌圖片
                page_units.append({"page": p, "raw_text": "這是一段超過八十字的完整原生文字層教材內容，用來確認一般文字頁不會執行整頁掃描 OCR，但仍會辨識頁內的內嵌圖表圖片。" * 2, "image_count": 1})
            elif p == 2:
                # 純文字頁（無圖）
                page_units.append({"page": p, "raw_text": "純文字頁內容足夠長，不需要任何 OCR 處理。" * 5, "image_count": 0})
            elif p == 3:
                # 含公式掃描頁 -> 應使用 190 DPI
                page_units.append({"page": p, "raw_text": "", "image_count": 1, "visual_signals": ["formula_dense"]})
            else:
                page_units.append({"page": p, "raw_text": "", "image_count": 1, "visual_signals": ["scanned_pdf_page"]})

        # 第 4 頁已有成功快取 -> 應跳過不重複 OCR
        existing_cache = {
            "4": {"status": "succeeded", "ocr_text": "快取第 4 頁內容", "needs_review": False}
        }

        call_counts = {"total": 0}

        def _flaky_engine(_b):
            call_counts["total"] += 1
            # 第 5 頁模擬初次失敗、重試成功
            if call_counts["total"] == 3:
                raise RuntimeError("transient ocr error")
            return ([([[0, 0]], "已辨識教材文字", 0.90)], 0.01)

        out = LocalOCRService.process_pdf_in_batches(
            self.pdf_path,
            page_units,
            batch_size=4,
            max_retries=2,
            existing_cache=existing_cache,
            ocr_engine=_flaky_engine,
        )
        self.assertEqual(out["total_pages"], 10)
        self.assertEqual(out["batch_count"], 3)
        self.assertEqual(out["pages"][4]["status"], "cached_skipped")
        self.assertEqual(out["pages"][2]["status"], "native_text_sufficient")
        self.assertEqual(out["pages"][3]["dpi_used"], 190)
        self.assertEqual(out["failed_count"], 0)
        # 確認所有 10 頁皆保留真實頁碼
        self.assertEqual(sorted(out["pages"].keys()), list(range(1, 11)))

    def test_04_persistent_failure_marked_needs_review_and_never_fabricates(self):
        page_units = [{"page": 2, "raw_text": "", "image_count": 1, "visual_signals": ["scanned_pdf_page"]}]

        def _always_fail(_b):
            raise RuntimeError("ocr engine crash")

        out = LocalOCRService.process_pdf_in_batches(
            self.pdf_path,
            page_units,
            batch_size=4,
            max_retries=2,
            ocr_engine=_always_fail,
        )
        self.assertEqual(out["failed_count"], 1)
        self.assertEqual(out["needs_review_count"], 1)
        p2 = out["pages"][2]
        self.assertEqual(p2["status"], "failed")
        self.assertTrue(p2["needs_review"])
        self.assertEqual(p2["ocr_text"], "")  # 絕不捏造無法辨識的內容
        self.assertEqual(p2["retries_used"], 1)


if __name__ == "__main__":
    unittest.main()
