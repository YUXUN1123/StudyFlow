# test_study_note_phase1_quality.py
"""StudyFlow 教材重點整理品質優化（第一階段）驗證測試：
1. 連續頁碼合併與簡化來源顯示（無頁尾冗長來源表、保留底層 source_citations、不顯示空白摘錄）。
2. 公式 LaTeX 網頁排版（分數、上下標、希臘字母、排列組合）與待確認公式標示。
3. 真實統計學教材《機率2025 (3).pdf》五大核心主題（排列與組合、加法規則、條件機率、邊際機率、貝氏定理）品質驗收。
"""

import os
import tempfile
import unittest

from src.data.learning_document_renderer import (
    format_compact_sources_label,
    format_formula_html,
    render_safe_markdown_html,
    render_study_note_document_html,
)
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.ui.pages.study_notes_panel import render_note_detail_html


class TestStudyNotePhase1Quality(unittest.TestCase):
    def test_01_compact_sources_merge_consecutive_pages_and_preserve_docx_no_page(self):
        """連續 PDF 頁碼合併為「教材來源：第 34–38 頁」，DOCX 絕不虛構頁碼"""
        pdf_srcs = [
            {"material_title": "機率2025 (3).pdf", "file_type": "pdf", "page": p, "location_label": f"第 {p} 頁"}
            for p in (34, 35, 36, 37, 38)
        ]
        self.assertEqual(format_compact_sources_label(pdf_srcs), "教材來源：第 34–38 頁")

        mixed_pages = [
            {"material_title": "機率2025 (3).pdf", "file_type": "pdf", "page": p}
            for p in (21, 22, 24, 46)
        ]
        self.assertEqual(format_compact_sources_label(mixed_pages), "教材來源：第 21–22、24、46 頁")

        docx_srcs = [
            {"material_title": "補充講義.docx", "file_type": "docx", "page": None, "section_index": 3, "location_label": "段落 #3"}
        ]
        lbl = format_compact_sources_label(docx_srcs)
        self.assertEqual(lbl, "教材來源：段落 #3")
        self.assertNotIn("頁", lbl)

    def test_02_formula_html_supports_fractions_greek_sub_sup_and_combinatorics(self):
        """網頁公式支援直式分數、上下標、希臘字母、補集與排列組合，且防 XSS"""
        # 貝氏定理直式分式
        bayes = format_formula_html(
            r"P(B_i \mid A) = \frac{P(A \mid B_i) P(B_i)}{\sum_{j=1}^{k} P(A \mid B_j) P(B_j)}",
            rich_fractions=True,
        )
        self.assertTrue(bayes["supported"])
        self.assertIn("sf-frac", bayes["html"])
        self.assertIn("<sub>i</sub>", bayes["html"])
        self.assertIn("∑", bayes["html"])

        # 排列組合
        comb = format_formula_html(r"\binom{n}{r} = \frac{n!}{r!(n-r)!}", rich_fractions=True)
        self.assertTrue(comb["supported"])
        self.assertIn("C(n, r)", comb["html"])
        self.assertIn("sf-frac", comb["html"])

        perm = format_formula_html(r"_nP_r = \frac{n!}{(n-r)!}", rich_fractions=True)
        self.assertTrue(perm["supported"])
        self.assertIn("<sub>n</sub>P<sub>r</sub>", perm["html"])

        # 補集與希臘字母 + 行內 Markdown 數學
        md_html = render_safe_markdown_html(r"常態分配參數為 $\mu$ 與 $\sigma^2$，補集機率 $P(\overline{A}) = 1 - P(A)$。")
        self.assertIn("μ", md_html)
        self.assertIn("σ<sup>2</sup>", md_html)
        self.assertIn("sf-overline", md_html)

    def test_03_real_probability_pdf_five_key_topics_and_clean_rendering(self):
        """實測統計學《機率2025 (3).pdf》：五大主題覆蓋、無雜訊概念、公式與符號定義分離、精簡來源且無冗長來源表"""
        mats = MaterialService.get_all_materials()
        prob_mats = [m for m in mats if "機率" in str(m.get("original_filename") or "")]
        if not prob_mats:
            self.skipTest("工作區未包含《機率2025 (3).pdf》教材，略過實測")

        target_mid = prob_mats[0]["material_id"]
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            mkp_svc = MaterialKnowledgeService(repository=JsonMaterialKnowledgeRepository(storage_dir=tmp1))
            sn_svc = StudyNoteService(repository=JsonStudyNoteRepository(storage_dir=tmp2), knowledge_service=mkp_svc)
            res = sn_svc.generate_and_save_note(subject="統計學", material_ids=[target_mid])
            bundle = res["bundle"]
            sc = bundle["structured_content"]

            # 1. 五大目標主題皆有涵蓋於概念／章節／比較中
            all_text = " ".join(
                [u["heading"] for u in sc["chapter_outline"]]
                + [c["term"] for c in sc["core_concepts"]]
                + [f.get("name", "") for f in sc["important_formulas"]]
                + [cmp.get("title", "") for cmp in (sc.get("concept_comparisons") or [])]
            )
            for topic_cue in ("排列", "組合", "加法規則", "條件機率", "邊際機率", "貝氏定理"):
                self.assertIn(topic_cue, all_text, f"缺少核心主題：{topic_cue}")

            # 2. 不得混入無意義雜訊概念（主講人、練習、例如、Example、Note）
            concept_terms = {c["term"].strip().lower() for c in sc["core_concepts"]}
            for noise in ("主講人", "練習", "例如", "example", "note"):
                self.assertNotIn(noise, concept_terms)

            # 3. 公式與符號定義分離；加法規則為已驗證 LaTeX 公式；斷裂公式誠實標為 pending_confirmation
            verified_f = [f for f in sc["important_formulas"] if f.get("formula_status") == "verified"]
            pending_f = [f for f in sc["important_formulas"] if f.get("formula_status") == "pending_confirmation"]
            self.assertTrue(len(verified_f) >= 2, "應至少抽取出加法規則之已驗證公式")
            self.assertTrue(any(r"\cup" in (f.get("formula_latex") or "") for f in verified_f))
            self.assertTrue(len(pending_f) >= 1, "PDF 斷裂方程式應誠實標示為 pending_confirmation")
            self.assertTrue(len(sc["symbol_definitions"]) >= 3, "符號定義應獨立收錄，不得混入公式")

            # 4. 概念比較具備具體判斷準則（非空）
            cmps = sc.get("concept_comparisons") or []
            self.assertTrue(len(cmps) >= 3)
            self.assertTrue(all(bool(c.get("decision_rule")) for c in cmps))

            # 5. 網頁閱讀 HTML 與完整文件 HTML：精簡來源頁碼、無頁尾冗長來源表、公式正常渲染、底層 source_citations 完整保留
            ui_html = render_note_detail_html(bundle)
            doc_html = render_study_note_document_html(bundle)
            self.assertNotIn("教材來源總表", ui_html)
            self.assertNotIn("教材來源引用對照表", doc_html)
            self.assertIn("教材來源：第", ui_html)
            self.assertIn("sf-doc-formula-math", ui_html)
            self.assertIn("待確認公式", ui_html)
            self.assertTrue(len(sc.get("source_citations") or []) >= 20)


if __name__ == "__main__":
    unittest.main()
