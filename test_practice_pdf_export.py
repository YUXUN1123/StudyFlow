"""StudyFlow 個人化練習卷 PDF 匯出自動化測試（涵蓋 5 題型、繁中、學生版不洩漏答案、教師版含解析、多頁分頁與錯誤處理）。"""

import os
import tempfile
import unittest

import fitz

from src.data.pdf_export_service import (
    PdfExportService,
    render_practice_worksheet_html,
)
from src.ui.pages.practice import PracticeController


def _sample_five_type_questions():
    return [
        {
            "question_type": "單選題",
            "difficulty": "基礎",
            "subject": "統計學",
            "chapter": "第三章 條件機率",
            "question_text": "若事件 A 與 B 獨立，且 P(A)=0.4、P(B)=0.5，則 P(A \\cap B) 等於多少？",
            "options": ["0.1", "0.2", "0.4", "0.9"],
            "correct_answer": "B",
            "explanation": "SECRET_EXP_SINGLE: 獨立事件交集機率為 P(A)×P(B) = 0.4 × 0.5 = 0.2。",
        },
        {
            "question_type": "多選題",
            "difficulty": "中等",
            "subject": "統計學",
            "chapter": "第三章 條件機率",
            "question_text": "下列關於常態分配 N(\\mu, \\sigma^2) 的敘述，何者正確？",
            "options": ["圖形對稱於平均數 \\mu", "總面積為 1", "變異數可為負數", "中位數等於眾數"],
            "correct_answer": ["A", "B", "D"],
            "explanation": "SECRET_EXP_MULTI: 常態分配對稱、總面積為 1，且變異數必大於等於 0。",
        },
        {
            "question_type": "是非題",
            "difficulty": "基礎",
            "subject": "統計學",
            "chapter": "第三章 條件機率",
            "question_text": "樣本平均數是母體平均數的不偏估計量。",
            "correct_answer": True,
            "explanation": "SECRET_EXP_TF: E(X̄) = μ，故為不偏估計量。",
        },
        {
            "question_type": "簡答題",
            "difficulty": "中等",
            "subject": "統計學",
            "chapter": "第三章 條件機率",
            "question_text": "請簡述貝氏定理在條件機率推論中的核心意義。",
            "correct_answer": "SECRET_ANS_SHORT: 利用新觀察到的證據更新先驗機率，得到後驗機率。",
            "explanation": "SECRET_EXP_SHORT: P(A|B) = P(B|A)P(A)/P(B)。",
        },
        {
            "question_type": "計算題",
            "difficulty": "進階",
            "subject": "統計學",
            "chapter": "第三章 條件機率",
            "question_text": "已知 \\sum_{i=1}^{n} x_i = 50 且 n = 5，請計算樣本平均數 \\frac{50}{5} 並說明步驟。",
            "correct_answer": "SECRET_ANS_CALC: 10",
            "explanation": "SECRET_EXP_CALC: 樣本平均數 = 50 / 5 = 10。",
        },
    ]


class TestPracticePdfExport(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.questions = _sample_five_type_questions()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _extract_pdf_text(self, pdf_path: str) -> str:
        doc = fitz.open(pdf_path)
        try:
            return "\n".join(page.get_text("text") for page in doc)
        finally:
            doc.close()

    def test_01_student_version_all_five_types_and_no_answer_leak(self):
        res = PdfExportService.export_practice_worksheet_pdf(
            self.questions,
            version="student",
            subject="統計學",
            chapter="第三章 條件機率",
            export_date="2026-12-19",
            output_dir=self.tmpdir.name,
        )
        self.assertTrue(res["success"])
        self.assertTrue(os.path.isfile(res["file_path"]))
        self.assertGreater(res["byte_size"], 500)

        if res["format"] == "pdf":
            text = self._extract_pdf_text(res["file_path"])
        else:
            with open(res["file_path"], "r", encoding="utf-8") as f:
                text = f.read()

        # 驗證標題、科目、章節、題數、日期與 5 種題型
        for expected in ("統計學", "第三章 條件機率", "5 題", "2026-12-19", "單選題", "多選題", "是非題", "簡答題", "計算題"):
            self.assertIn(expected, text)
        # 驗證數學符號轉換
        self.assertIn("∩", text)
        self.assertIn("∑", text)
        # 嚴格驗證學生作答版絕不洩漏任何答案或解析
        for secret in (
            "SECRET_EXP_SINGLE",
            "SECRET_EXP_MULTI",
            "SECRET_EXP_TF",
            "SECRET_ANS_SHORT",
            "SECRET_EXP_SHORT",
            "SECRET_ANS_CALC",
            "SECRET_EXP_CALC",
        ):
            self.assertNotIn(secret, text)

    def test_02_teacher_version_contains_answers_and_explanations(self):
        res = PdfExportService.export_practice_worksheet_pdf(
            self.questions,
            version="teacher",
            subject="統計學",
            chapter="第三章 條件機率",
            export_date="2026-12-19",
            output_dir=self.tmpdir.name,
        )
        self.assertTrue(res["success"])
        self.assertTrue(os.path.isfile(res["file_path"]))

        if res["format"] == "pdf":
            text = self._extract_pdf_text(res["file_path"])
        else:
            with open(res["file_path"], "r", encoding="utf-8") as f:
                text = f.read()

        self.assertIn("教師參考版", text)
        for expected in (
            "參考答案",
            "解析",
            "SECRET_EXP_SINGLE",
            "SECRET_EXP_MULTI",
            "SECRET_EXP_TF",
            "SECRET_ANS_SHORT",
            "SECRET_ANS_CALC",
        ):
            self.assertIn(expected, text)

    def test_03_multi_page_auto_pagination(self):
        many_questions = []
        for i in range(12):
            many_questions.append(
                {
                    "question_type": "計算題",
                    "difficulty": "進階",
                    "subject": "微積分",
                    "chapter": "第四章 定積分",
                    "question_text": f"第 {i+1} 題：請計算 \\int_0^1 (x^2 + {i+1}) dx，並寫出完整推導步驟。",
                    "correct_answer": f"{i+1} + 1/3",
                    "explanation": "利用微積分基本定理求反導函數後代入上下界。",
                }
            )
        res = PdfExportService.export_practice_worksheet_pdf(
            many_questions,
            version="student",
            subject="微積分",
            chapter="第四章 定積分",
            output_dir=self.tmpdir.name,
        )
        self.assertTrue(res["success"])
        if res["format"] == "pdf":
            self.assertGreaterEqual(res["page_count"], 2)

    def test_04_empty_questions_and_invalid_version_errors(self):
        res_empty = PdfExportService.export_practice_worksheet_pdf(
            [],
            version="student",
            output_dir=self.tmpdir.name,
        )
        self.assertFalse(res_empty["success"])
        self.assertIsNone(res_empty["file_path"])
        self.assertIn("沒有可匯出", res_empty["error"])

        res_bad_ver = PdfExportService.export_practice_worksheet_pdf(
            self.questions,
            version="invalid_mode",
            output_dir=self.tmpdir.name,
        )
        self.assertFalse(res_bad_ver["success"])
        self.assertIn("不支援的匯出版本", res_bad_ver["error"])

    def test_05_controller_empty_session_graceful_error(self):
        ctrl = PracticeController()
        res = ctrl.export_current_session_pdf(None, version="student", output_dir=self.tmpdir.name)
        self.assertFalse(res["success"])
        self.assertIsNone(res["file_path"])
        self.assertIn("尚未載入練習題目", res["notice_html"])

    def test_06_chapter_name_fallback_priority(self):
        q_with_chapter_name = [
            {
                "question_type": "選擇題",
                "subject": "統計學",
                "chapter_name": "第三章 條件機率",
                "stem": "測試章節回退題目",
                "options": ["A. 選項一", "B. 選項二"],
                "correct_answer": "A",
                "explanation": "解析",
            }
        ]
        # 1. 明確傳入 chapter 優先
        r1 = PdfExportService.export_practice_worksheet_pdf(
            q_with_chapter_name, version="student", chapter="自訂指定章節", output_dir=self.tmpdir.name
        )
        self.assertTrue(r1["success"])
        t1 = self._extract_pdf_text(r1["file_path"]) if r1["format"] == "pdf" else open(r1["file_path"], encoding="utf-8").read()
        self.assertIn("自訂指定章節", t1)
        self.assertNotIn("第三章 條件機率", t1)

        # 2. 未傳入 chapter 時回退讀取 chapter_name
        r2 = PdfExportService.export_practice_worksheet_pdf(
            q_with_chapter_name, version="student", output_dir=self.tmpdir.name
        )
        self.assertTrue(r2["success"])
        t2 = self._extract_pdf_text(r2["file_path"]) if r2["format"] == "pdf" else open(r2["file_path"], encoding="utf-8").read()
        self.assertIn("第三章 條件機率", t2)

        # 3. 兩者皆無時使用預設值「綜合範圍」
        q_no_chapter = [{"question_type": "是非題", "subject": "統計學", "stem": "無章節測試題", "correct_answer": "True"}]
        r3 = PdfExportService.export_practice_worksheet_pdf(
            q_no_chapter, version="student", output_dir=self.tmpdir.name
        )
        self.assertTrue(r3["success"])
        t3 = self._extract_pdf_text(r3["file_path"]) if r3["format"] == "pdf" else open(r3["file_path"], encoding="utf-8").read()
        self.assertIn("綜合範圍", t3)

    def test_07_material_citations_rendered_in_student_and_teacher_pdf(self):
        qs = [
            {
                "question_type": "選擇題",
                "subject": "統計學",
                "chapter_name": "第三章 條件機率",
                "stem": "有兩個教材來源的題目",
                "options": ["A. 是", "B. 否"],
                "correct_answer": "A",
                "explanation": "解析文字",
                "material_citations": [
                    {"material_title": "統計學講義.pdf", "page": 12},
                    {"material_title": "補充教材.pdf", "page": 5},
                ],
            },
            {
                "question_type": "是非題",
                "subject": "統計學",
                "chapter_name": "第三章 條件機率",
                "stem": "沒有教材來源的題目",
                "correct_answer": "False",
                "explanation": "無來源解析",
            },
        ]
        for ver in ("student", "teacher"):
            res = PdfExportService.export_practice_worksheet_pdf(qs, version=ver, output_dir=self.tmpdir.name)
            self.assertTrue(res["success"])
            text = self._extract_pdf_text(res["file_path"]) if res["format"] == "pdf" else open(res["file_path"], encoding="utf-8").read()
            self.assertIn("第三章 條件機率", text)
            self.assertIn("統計學講義.pdf p.12", text)
            self.assertIn("補充教材.pdf p.5", text)
            # 僅有 1 題有來源，不應對無來源題目虛構第二個「教材來源：」
            self.assertEqual(text.count("教材來源："), 1)


if __name__ == "__main__":
    unittest.main()
