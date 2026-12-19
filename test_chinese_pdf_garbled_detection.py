"""StudyFlow 中文 PDF 文字解析亂碼偵測、OCR 備援與品質閘門測試。"""

import os
import tempfile
import unittest

from src.data.local_ocr_service import LocalOCRService
from src.data.parser_service import DocumentParserService
from src.data.pdf_export_service import PdfExportService


DEMO_GARBLED_PDF = os.path.join(
    "data",
    "guest_sessions",
    "guest-6d44989352ba5ab228b5f28f",
    "materials",
    "files",
    "20261219174648_5a03c8d3_StudyFlow_統計學展示教材_模擬資料.pdf",
)


class TestChinesePdfGarbledDetection(unittest.TestCase):
    def test_01_normal_chinese_english_math_pdf_passes_quality_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 使用 StudyFlow 內建 Noto CJK 字型產生正確編碼之中文統計學 PDF
            qs = [
                {
                    "question_type": "計算題",
                    "subject": "統計學",
                    "chapter_name": "第一章 母體與樣本",
                    "stem": "母體（population）與樣本（sample）的差異為何？已知平均數 x̄ = (x1 + x2) / 2，且 P(A∩B) = P(A)P(B)，0 ≤ P(A) ≤ 1。",
                    "correct_answer": "母體為全體研究對象，樣本為抽樣所得子集。",
                    "explanation": "標準差公式 s = √(∑(x - x̄)² / (n - 1))。",
                }
            ]
            pdf_res = PdfExportService.export_practice_worksheet_pdf(qs, version="teacher", output_dir=tmp)
            self.assertTrue(pdf_res["success"])

            parsed = DocumentParserService.extract_textbook_pdf(pdf_res["file_path"])
            self.assertTrue(parsed["success"])
            self.assertEqual(parsed["text_quality"], "ok")
            self.assertFalse(parsed["blocked_for_downstream"])
            self.assertEqual(parsed["garbled_pages"], [])
            self.assertIsNone(parsed["quality_warning"])

            p1 = parsed["pages"][0]
            self.assertEqual(p1["page"], 1)
            self.assertFalse(p1["is_garbled_text"])
            self.assertIn("統計學", p1["text"])
            self.assertIn("母體", p1["text"])
            self.assertIn("population", p1["text"])
            self.assertIn("∩", p1["text"])
            self.assertFalse(LocalOCRService.needs_local_ocr(p1))

    def test_02_garbled_text_and_font_cmap_mismatch_detected(self):
        garbled_sample = (
            "StudyFlow 摯覃誣淫釳菪匐〡空毅彘展崲展岔計舑巀矩涔\n"
            "往 1 猳\n1.1 猛斝硤猒似\n"
            "猛斝﹪population﹫詛榴桔椔斌塭梀厭岡棠屁梬斝計桱唰皺瓩猒似﹪sample﹫"
        )
        det = DocumentParserService.detect_chinese_garbled_text(
            garbled_sample,
            fonts=[(1, "ttf", "Type0", "MSung-Light", "F2", "UniGB-UCS2-H")],
        )
        self.assertTrue(det["is_garbled"])
        self.assertEqual(det["quality_status"], "garbled_text")
        self.assertTrue(det["font_cmap_mismatch"])
        self.assertLess(det["common_cjk_ratio"], 0.28)
        self.assertTrue(len(det["reasons"]) >= 2)

        # 觸發 OCR 備援（即使字數 >= 80）
        self.assertTrue(LocalOCRService.needs_local_ocr({"raw_text": garbled_sample}))

        # 乾淨 OCR 結果應取代亂碼原生文字，而非拼接亂碼
        merged = LocalOCRService.merge_text_and_ocr(
            garbled_sample,
            "第一章 母體與樣本：母體是指研究對象的全體，樣本是指從母體中抽出的部分資料。",
        )
        self.assertIn("母體與樣本", merged)
        self.assertNotIn("摯覃誣淫", merged)

    def test_03_real_demo_pdf_flagged_and_blocked_for_downstream(self):
        if not os.path.isfile(DEMO_GARBLED_PDF):
            self.skipTest("展示教材 PDF 不存在於目前本機目錄")

        parsed = DocumentParserService.extract_textbook_pdf(DEMO_GARBLED_PDF)
        self.assertTrue(parsed["success"])
        self.assertEqual(parsed["page_count"], 2)
        self.assertEqual(parsed["text_quality"], "garbled_text")
        self.assertTrue(parsed["blocked_for_downstream"])
        self.assertEqual(parsed["garbled_pages"], [1, 2])
        self.assertIsNotNone(parsed["quality_warning"])
        self.assertIn("編碼異常", parsed["quality_warning"])
        for p in parsed["pages"]:
            self.assertTrue(p["is_garbled_text"])
            self.assertIn("garbled_chinese_text", p["visual_signals"])
            self.assertTrue(LocalOCRService.needs_local_ocr(p))


if __name__ == "__main__":
    unittest.main()
