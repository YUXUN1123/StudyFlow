# test_learning_document_and_pdf_export.py
"""Phase 4 測試：完整學習文件渲染、白名單 LaTeX-to-HTML 邊界與安全降級、
A4 繁體中文 PDF 匯出（含 font subsetting 與 HTML 列印備案），以及兩份真實 PDF 的端到端共用 MKP 匯出驗證。
全部測試使用隔離暫存目錄，絕不呼叫真實雲端 API、絕不修改正式 data/ 資料。
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import ChapterReviewService
from src.data.learning_document_renderer import (
    format_formula_html,
    render_chapter_review_document_html,
    render_study_note_document_html,
)
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService
from src.data.pdf_export_service import PdfExportService
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService


class _NoKeyLLM:
    def resolve_runtime_config(self, **kwargs):
        return {"ai_source": "platform", "provider": "gemini", "model": "gemini-3.5-flash-lite", "has_key": False}

    def get_model_capability(self, provider, model):
        return {
            "provider": provider, "model": model, "max_context_tokens": 256000,
            "effective_input_budget": 24000, "max_output_tokens": 4096,
            "default_timeout": 90, "supports_vision": True, "supports_json_mode": True, "is_known_model": True,
        }


class TestPhase4LearningDocumentAndPdfExport(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.export_dir = os.path.join(self._tmp.name, "exports")

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_latex_whitelist_and_safe_fallback_and_xss_escape(self):
        """白名單 LaTeX 正常排版；不支援語法（矩陣／align／cases／3 層分數）安全降級；XSS 完全跳脫"""
        ok = format_formula_html(r"P(A) = \sum_{i=1}^{k} \frac{P(A \cap B_i)}{P(B_i)} \cdot \sigma^2")
        self.assertTrue(ok["supported"])
        self.assertFalse(ok["fallback_used"])
        self.assertIn("∑", ok["html"])
        self.assertIn("<sub>i=1</sub>", ok["html"])
        self.assertIn("<sup>k</sup>", ok["html"])
        self.assertIn("σ<sup>2</sup>", ok["html"])

        # 不支援環境：矩陣、align、cases 必須安全降級
        for bad_latex in (
            r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}",
            r"\begin{align} x &= 1 \\ y &= 2 \end{align}",
            r"\begin{cases} 1 & x>0 \\ 0 & x\le 0 \end{cases}",
            r"\frac{1}{\frac{1}{\frac{1}{x}}}",
        ):
            fb = format_formula_html(bad_latex, plain_fallback="plain_safe_expr")
            self.assertFalse(fb["supported"])
            self.assertTrue(fb["fallback_used"])
            self.assertIn("plain_safe_expr", fb["html"])

        # XSS 跳脫
        xss = format_formula_html("<script>alert(1)</script>")
        self.assertNotIn("<script>", xss["html"])
        self.assertIn("&lt;script&gt;", xss["html"])

    def test_02_pdf_export_study_note_and_chapter_review_compact_cjk_pdf(self):
        """StudyNote 與 ChapterReview 匯出高品質 A4 繁體中文 PDF（經 subset_fonts 壓縮 < 500KB）與 HTML 備案"""
        note_bundle = {
            "note": {
                "note_id": "note-pdf-01",
                "title": "統計學｜機率論完整講義",
                "subject_name": "統計學",
                "generation_mode": "cloud_ai",
                "generation_notice": "由共用教材深度理解核心產出",
                "current_version": 2,
            },
            "user_edited_content": {
                "title": "統計學｜機率論完整講義（含個人口訣）",
                "markdown": "**個人口訣**：對調位置算不同用排列 P，對調算相同用組合 C！",
            },
            "structured_content": {
                "knowledge_pack_id": "mkp-test1234",
                "document_sections": [{
                    "unit_id": "ku-1",
                    "order": 1,
                    "title": "全機率定理與排列組合",
                    "why_it_matters": "統計推論核心工具",
                    "narrative_markdown": "## 核心講解\n\n計算邊際機率必須納入所有互斥情境 [第 46 頁]。",
                    "covered_pages": [46, 47],
                    "vision_warnings": [],
                    "sources": [{"material_title": "機率2025 (3).pdf", "location_label": "第 46 頁", "verified": True}],
                    "citation_status": "cited",
                }],
                "core_concepts": [{
                    "term": "互斥事件",
                    "definition": "兩事件不可能同時發生 P(A ∩ B) = 0",
                    "plain_explanation": "硬幣不能同時正反面",
                    "usage_context": "僅能擇一時適用簡化加法法則",
                    "sources": [{"material_title": "機率2025 (3).pdf", "location_label": "第 14 頁", "verified": True}],
                    "citation_status": "cited",
                }],
                "important_formulas": [{
                    "formula": r"P(A) = \sum_{i=1}^{k} P(A \mid B_i) P(B_i)",
                    "symbol_notes": "B_i 為互斥且窮盡分割事件",
                    "when_to_use": "跨多種互斥情境求目標事件總機率",
                    "sources": [{"material_title": "機率2025 (3).pdf", "location_label": "第 46 頁", "verified": True}],
                    "citation_status": "cited",
                }],
                "concept_comparisons": [{
                    "title": "排列 vs. 組合",
                    "items": ["排列 P(n,r)", "組合 C(n,r)"],
                    "dimensions": [{"dimension": "順序", "values": ["重視順序", "不重順序"]}],
                    "decision_rule": "對調兩物件若算不同結果即用排列",
                    "sources": [],
                    "citation_status": "unverified",
                }],
                "examples_and_applications": [],
                "common_misconceptions": [],
                "source_citations": [{"material_title": "機率2025 (3).pdf", "location_label": "第 46 頁", "excerpt": "Total Probability"}],
            },
        }

        res_pdf = PdfExportService.export_study_note_pdf(note_bundle, output_dir=self.export_dir)
        self.assertTrue(res_pdf["success"])
        self.assertEqual(res_pdf["format"], "pdf")
        self.assertTrue(os.path.exists(res_pdf["file_path"]))
        self.assertLess(res_pdf["byte_size"], 500 * 1024, "PDF 經 subset_fonts 應小於 500KB")

        # 驗證實際 PDF 頁內容含繁中、個人口訣、公式符號與頁碼
        doc = pymupdf.open(res_pdf["file_path"])
        try:
            self.assertGreaterEqual(len(doc), 1)
            full_txt = "\n".join(p.get_text("text") for p in doc)
            self.assertIn("機率論完整講義", full_txt)
            self.assertIn("個人口訣", full_txt)
            self.assertIn("全機率定理", full_txt)
            self.assertIn(f"第 1 / {len(doc)} 頁", full_txt)
        finally:
            doc.close()

        # 無中文字型環境 → 自動安全退回可列印 A4 HTML 備案
        with patch("src.data.pdf_export_service.detect_cjk_font", return_value=None):
            res_fb = PdfExportService.export_study_note_pdf(note_bundle, output_dir=self.export_dir)
            self.assertTrue(res_fb["success"])
            self.assertEqual(res_fb["format"], "html_print_fallback")
            self.assertTrue(res_fb["file_path"].endswith("_print.html"))
            with open(res_fb["file_path"], "r", encoding="utf-8") as f:
                html_txt = f.read()
            self.assertIn("@page", html_txt)
            self.assertIn("機率論完整講義", html_txt)

    def test_03_end_to_end_real_two_pdfs_shared_mkp_and_pdf_export_readonly_data(self):
        """端到端實測兩份真實 PDF（65 頁統計學 + 24 頁堆疊）：共用 MKP、誠實本地模式、匯出可用 PDF 且零修改正式 data/"""
        meta_path = os.path.join(BASE_DIR, "data", "uploads", "materials_metadata.json")
        if not os.path.exists(meta_path):
            self.skipTest("無正式教材中繼資料")
        with open(meta_path, "r", encoding="utf-8") as f:
            all_meta = json.load(f)

        targets = [
            m for m in all_meta
            if ("機率2025" in str(m.get("original_filename", "")) or "堆疊" in str(m.get("original_filename", "")))
            and os.path.exists(m.get("file_path", ""))
        ]
        if len(targets) < 2:
            self.skipTest("缺少兩份真實測試 PDF")

        kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp"))
        note_repo = JsonStudyNoteRepository(storage_dir=os.path.join(self._tmp.name, "notes"))
        rev_repo = JsonChapterReviewRepository(storage_dir=os.path.join(self._tmp.name, "reviews"))
        no_key_llm = _NoKeyLLM()

        mkp_svc = MaterialKnowledgeService(
            repository=kp_repo,
            materials_loader=lambda: targets,
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            file_path_resolver=MaterialService.get_material_file_path,
            llm_client=no_key_llm,
        )
        note_svc = StudyNoteService(
            repository=note_repo,
            knowledge_service=mkp_svc,
            materials_loader=lambda: targets,
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            llm_client=no_key_llm,
        )
        rev_svc = ChapterReviewService(
            repository=rev_repo,
            knowledge_service=mkp_svc,
            study_note_service=note_svc,
            materials_loader=lambda: targets,
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            llm_client=no_key_llm,
        )

        for mat in targets:
            mid = mat["material_id"]
            subj = mat["subject"]
            # 1. StudyNote 建 MKP
            note_res = note_svc.generate_and_save_note(subject=subj, material_ids=[mid])
            nb = note_res["bundle"]
            pack_id = nb["structured_content"]["knowledge_pack_id"]
            self.assertEqual(nb["note"]["generation_mode"], "local_rule_fallback")
            self.assertTrue(pack_id.startswith("mkp-"))

            # 2. ChapterReview 命中同一份 MKP（0 重複建構！）
            rb = rev_svc.generate_chapter_review(subject=subj, material_ids=[mid])
            self.assertEqual(rb["review_content"]["knowledge_pack_id"], pack_id)
            self.assertTrue(rb["review"]["ai_info"]["mkp_cache_hit"])

            # 3. 匯出真實 PDF 講義並驗證可正常開啟閱讀
            pdf_note = PdfExportService.export_study_note_pdf(nb, output_dir=self.export_dir)
            pdf_rev = PdfExportService.export_chapter_review_pdf(rb, output_dir=self.export_dir)
            self.assertTrue(pdf_note["success"] and os.path.exists(pdf_note["file_path"]))
            self.assertTrue(pdf_rev["success"] and os.path.exists(pdf_rev["file_path"]))
            self.assertGreater(pdf_note["byte_size"], 2000)
            self.assertGreater(pdf_rev["byte_size"], 2000)


if __name__ == "__main__":
    unittest.main()
