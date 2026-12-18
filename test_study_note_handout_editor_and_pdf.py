# test_study_note_handout_editor_and_pdf.py
"""StudyNote 完整學習講義閱讀、所見即所得文件編輯器、版本安全與正式 A4 PDF 匯出驗收測試。

全部測試嚴格使用隔離暫存目錄，絕不呼叫真實雲端 API、絕不修改正式 data/ 目錄。
"""

import json
import os
import re
import sys
import tempfile
import unittest

import pymupdf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.document_editor_codec import (
    build_editable_handout_markdown,
    editor_html_to_markdown,
    markdown_to_editor_html,
)
from src.data.learning_document_renderer import (
    render_safe_markdown_html,
    render_study_note_document_html,
)
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService
from src.data.pdf_export_service import PdfExportService
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.ui.components.rich_document_editor import (
    RICH_DOCUMENT_EDITOR_CSS,
    RICH_DOCUMENT_EDITOR_JS,
    render_rich_document_editor_html,
)
from src.ui.pages.study_notes_panel import SCOPE_GLOBAL_VAL, StudyNotesUIController


class _NoKeyLLM:
    def resolve_runtime_config(self, **kwargs):
        return {
            "ai_source": "platform",
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "has_key": False,
        }

    def get_model_capability(self, provider, model):
        return {
            "provider": provider,
            "model": model,
            "max_context_tokens": 256000,
            "effective_input_budget": 24000,
            "max_output_tokens": 4096,
            "default_timeout": 90,
            "supports_vision": True,
            "supports_json_mode": True,
            "is_known_model": True,
        }


class TestStudyNoteHandoutEditorAndPdf(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.export_dir = os.path.join(self._tmp.name, "exports")

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_editor_codec_round_trip_headings_styles_lists_tables_and_math(self):
        """所見即所得文件編輯器編解碼：標題、粗斜體、行內碼、清單、引用、表格、行內與區塊公式、區塊排序往返不遺失"""
        source_md = (
            "# 機率論重點講義\n\n"
            "## 一、條件機率與貝氏定理\n\n"
            "這是一段包含 **粗體**、*斜體*、`P(A|B)` 程式碼與行內公式 "
            r"$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$"
            " 的說明段落。\n\n"
            "$$\n"
            r"P(B_i \mid A) = \frac{P(A \mid B_i) P(B_i)}{\sum_{j=1}^{k} P(A \mid B_j) P(B_j)}"
            "\n$$\n\n"
            "### 關鍵步驟\n\n"
            "- 確認事件分割是否互斥且窮盡\n"
            "- 標記先驗機率與概似度\n\n"
            "1. 列出所有可能原因\n"
            "2. 帶入全機率分母求和\n\n"
            "> 提醒：條件機率的條件事件機率必須大於零。\n\n"
            "| 概念 | 適用時機 | 備註 |\n"
            "| --- | --- | --- |\n"
            "| 排列 P(n,r) | 順序重要 | 對調視為不同結果 |\n"
            "| 組合 C(n,r) | 順序不重要 | 對調視為相同結果 |\n"
        )

        editor_html = markdown_to_editor_html(source_md)
        self.assertIn("<h1>機率論重點講義</h1>", editor_html)
        self.assertIn("<h2>一、條件機率與貝氏定理</h2>", editor_html)
        self.assertIn("<h3>關鍵步驟</h3>", editor_html)
        self.assertIn('class="sf-ed-math"', editor_html)
        self.assertIn('class="sf-ed-math-block"', editor_html)
        self.assertIn('<table class="sf-ed-table">', editor_html)
        self.assertIn("<strong>粗體</strong>", editor_html)
        self.assertIn("<em>斜體</em>", editor_html)

        # 模擬區塊新增與調整順序（在開頭加入一段新區塊並刪除引用）
        modified_html = (
            "<p>新增置頂重點：本講義已於編輯器修訂。</p>"
            + editor_html.replace("<blockquote>提醒：條件機率的條件事件機率必須大於零。</blockquote>", "")
        )
        restored_md = editor_html_to_markdown(modified_html)
        self.assertIn("新增置頂重點：本講義已於編輯器修訂。", restored_md)
        self.assertIn("# 機率論重點講義", restored_md)
        self.assertIn("## 一、條件機率與貝氏定理", restored_md)
        self.assertIn("**粗體**", restored_md)
        self.assertIn("*斜體*", restored_md)
        self.assertIn(r"$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$", restored_md)
        self.assertIn(r"\sum_{j=1}^{k}", restored_md)
        self.assertIn("| 排列 P(n,r) | 順序重要 | 對調視為不同結果 |", restored_md)
        self.assertNotIn("條件機率的條件事件機率必須大於零", restored_md)

    def test_02_strict_xss_sanitization_across_editor_and_document_renderer(self):
        """嚴格白名單消毒：script、iframe、svg、onerror、javascript: 與惡意 data-latex 全面中和"""
        malicious_html = (
            '<h2>合法標題</h2>'
            '<script>alert("xss1")</script>'
            '<style>body{display:none}</style>'
            '<p onclick="alert(2)">正常文字<img src="x" onerror="alert(3)"></p>'
            '<iframe src="javascript:alert(4)"></iframe>'
            '<svg onload="alert(5)"><circle r="10"/></svg>'
            '<a href="javascript:alert(6)">點我</a>'
            '<span class="sf-ed-math" data-latex="<script>alert(7)</script> + x^2" data-display="inline">x</span>'
        )
        clean_md = editor_html_to_markdown(malicious_html)
        self.assertIn("## 合法標題", clean_md)
        self.assertIn("正常文字", clean_md)
        self.assertNotIn("<script", clean_md.lower())
        self.assertNotIn("onerror", clean_md.lower())
        self.assertNotIn("<iframe", clean_md.lower())
        self.assertNotIn("<svg", clean_md.lower())
        self.assertNotIn("javascript:", clean_md.lower())
        self.assertNotIn("onclick", clean_md.lower())

        rendered_html = render_safe_markdown_html(clean_md, for_pdf=False)
        self.assertNotIn("<script", rendered_html.lower())
        self.assertNotIn("onerror", rendered_html.lower())
        self.assertNotIn("<iframe", rendered_html.lower())
        self.assertNotIn("javascript:", rendered_html.lower())

        re_editor_html = markdown_to_editor_html(clean_md)
        self.assertNotIn("<script", re_editor_html.lower())
        self.assertNotIn("onerror", re_editor_html.lower())

    def test_03_rich_editor_ui_controller_save_versioning_restore_and_ai_isolation(self):
        """UI Controller 編輯保存流程：編輯保存產生新版本、不覆蓋原始 AI 內容、重新開啟保留、還原舊版與 PDF 反映最新版"""
        sample_mat = {
            "material_id": "mat-stat-01",
            "title": "prob_ch1.pdf",
            "original_filename": "prob_ch1.pdf",
            "subject": "統計學",
            "file_type": "PDF",
            "page_count": 3,
            "section_count": 2,
            "parse_status": "已解析",
        }
        sample_content = {
            "material_id": "mat-stat-01",
            "file_type": "PDF",
            "page_count": 3,
            "pages": [
                {
                    "page": 1,
                    "text": "條件機率定義\n條件機率 P(A|B) = P(A ∩ B) / P(B)，其中 P(B) > 0。互斥事件表示 P(A ∩ B) = 0。",
                    "char_count": 72,
                },
                {
                    "page": 2,
                    "text": "獨立事件與乘法法則\n若事件 A 與 B 互相獨立，則 P(A ∩ B) = P(A)P(B)。互斥與獨立不同。",
                    "char_count": 64,
                },
            ],
        }
        note_repo = JsonStudyNoteRepository(storage_dir=os.path.join(self._tmp.name, "notes"))
        note_svc = StudyNoteService(
            repository=note_repo,
            materials_loader=lambda: [sample_mat],
            content_loader=lambda mid: sample_content if mid == "mat-stat-01" else None,
            llm_client=_NoKeyLLM(),
        )
        ctrl = StudyNotesUIController(
            study_note_service=note_svc,
            materials_loader=lambda: [sample_mat],
        )

        gen_view = ctrl.handle_generate_note(
            scope_value=SCOPE_GLOBAL_VAL,
            selected_subject="統計學",
            selected_material_ids=["mat-stat-01"],
            scope_mode="full",
            custom_title="統計學｜條件機率講義",
        )
        note_id = gen_view["selected_note_id"]
        self.assertTrue(note_id)
        self.assertIn("sf-ed-shell", gen_view["editor_surface_html"])

        bundle_v1 = note_svc.get_note(note_id)
        orig_structured_snapshot = json.dumps(bundle_v1["structured_content"], ensure_ascii=False, sort_keys=True)

        # 使用所見即所得編輯器 HTML 保存新版
        edited_html = (
            "<h1>統計學｜條件機率講義（自訂修訂）</h1>"
            "<h2>個人考試必背重點</h2>"
            "<p>切記區分<strong>互斥事件</strong>與<em>獨立事件</em>。</p>"
            '<div class="sf-ed-math-block" contenteditable="false" '
            'data-latex="P(A \\mid B) = \\frac{P(A \\cap B)}{P(B)}" data-display="block">公式</div>'
            "<table><thead><tr><th>性質</th><th>公式</th></tr></thead>"
            "<tbody><tr><td>互斥</td><td>P(A ∩ B) = 0</td></tr>"
            "<tr><td>獨立</td><td>P(A ∩ B) = P(A)P(B)</td></tr></tbody></table>"
        )
        save_view = ctrl.handle_save_edit(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            filter_subject="統計學",
            note_id=note_id,
            edit_title="統計學｜條件機率講義（自訂修訂）",
            edit_markdown="",
            edit_note="於所見即所得編輯器整理考前對照表",
            editor_html=edited_html,
        )
        self.assertIn("個人考試必背重點", save_view["handout_html"])
        self.assertIn("sf-ed-shell", save_view["editor_surface_html"])

        # 重新讀取驗證：版本升級為 v2、原始 AI structured_content 完全未受汙染
        bundle_v2 = note_svc.get_note(note_id)
        self.assertEqual(bundle_v2["note"]["current_version"], 2)
        self.assertEqual(
            json.dumps(bundle_v2["structured_content"], ensure_ascii=False, sort_keys=True),
            orig_structured_snapshot,
        )
        self.assertIn("個人考試必背重點", bundle_v2["user_edited_content"]["markdown"])

        # 匯出 PDF 反映使用者最新修訂版本，且不改動已保存筆記
        pdf_res = PdfExportService.export_study_note_pdf(bundle_v2, output_dir=self.export_dir)
        self.assertTrue(pdf_res["success"] and pdf_res["format"] == "pdf")
        doc = pymupdf.open(pdf_res["file_path"])
        pdf_text = "\n".join(p.get_text("text") for p in doc)
        doc.close()
        self.assertIn("個人考試必背重點", pdf_text)
        self.assertIn("切記區分互斥事件與獨立事件", pdf_text)
        self.assertNotIn("\\frac{", pdf_text)
        self.assertEqual(note_svc.get_note(note_id)["note"]["current_version"], 2)

        # 還原至 v1 原始 AI 版本
        restored_view = ctrl.handle_restore_version(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            filter_subject="統計學",
            note_id=note_id,
            target_version=1,
        )
        bundle_v3 = note_svc.get_note(note_id)
        self.assertEqual(bundle_v3["note"]["current_version"], 3)
        self.assertFalse(bundle_v3.get("user_edited_content") or {})
        self.assertIn("統計學｜條件機率講義", restored_view["handout_html"])

    def test_04_clean_pdf_export_zero_technical_leakage_and_math_tables(self):
        """正式 A4 PDF 匯出不得外洩內部 ID、模型名稱、快取與除錯欄位，且正確呈現數學符號與表格"""
        bundle = {
            "note": {
                "note_id": "note-internal9999",
                "title": "微積分與機率複習講義",
                "subject_name": "統計學",
                "generation_mode": "local_rule_fallback",
                "generation_notice": "local_rule_fallback cache_hit=True model=gemini-3.5-flash-lite batch_mode=segmented",
                "current_version": 1,
                "ai_info": {
                    "provider": "gemini",
                    "model": "gemini-3.5-flash-lite",
                    "mkp_cache_hit": True,
                },
            },
            "structured_content": {
                "knowledge_pack_id": "mkp-secret123456",
                "document_sections": [
                    {
                        "unit_id": "ku-1",
                        "order": 1,
                        "title": "貝氏定理與後驗更新",
                        "why_it_matters": "用來根據新觀察證據更新事件發生機率。",
                        "narrative_markdown": "當事件 $B_1, B_2, \\dots, B_k$ 構成互斥窮盡分割時，可套用貝氏公式更新機率 [第 48 頁]。",
                        "covered_pages": [48, 49],
                        "vision_warnings": ["vision_debug_internal_flag"],
                        "sources": [{"material_title": "機率講義.pdf", "location_label": "第 48 頁", "verified": True}],
                    }
                ],
                "important_formulas": [
                    {
                        "formula": r"P(B_i \mid A) = \frac{P(A \mid B_i) P(B_i)}{\sum_{j=1}^{k} P(A \mid B_j) P(B_j)}",
                        "symbol_notes": "P(B_i): 先驗機率；P(A | B_i): 概似機率；P(B_i | A): 後驗機率",
                        "when_to_use": "已知結果事件 A 發生，反推各可能原因 B_i 的機率",
                        "sources": [{"material_title": "機率講義.pdf", "location_label": "第 48 頁", "verified": True}],
                    }
                ],
                "worked_examples": [
                    {
                        "title": "零件不良品來源判斷",
                        "problem_statement": "甲乙兩廠產量占比分別為 60% 與 40%，不良率分別為 2% 與 5%，抽中不良品來自甲廠的機率為何？",
                        "formula_used": r"P(B_1 \mid D) = \frac{0.6 \times 0.02}{0.6 \times 0.02 + 0.4 \times 0.05}",
                        "reasoning": "先以全機率求出總不良率，再以甲廠貢獻除以總不良率。",
                        "steps": ["分子：0.6 × 0.02 = 0.012", "分母：0.012 + 0.020 = 0.032", "相除得 0.375"],
                        "final_answer": "37.5%（即 3/8）",
                        "common_mistake": "誤將 P(D | B_1) 直接當成答案。",
                        "sources": [{"material_title": "機率講義.pdf", "location_label": "第 49 頁", "verified": True}],
                    }
                ],
                "concept_comparisons": [
                    {
                        "left_concept": "先驗機率 P(B_i)",
                        "right_concept": "後驗機率 P(B_i | A)",
                        "key_differences": "前者為觀察證據前之原始分布；後者為納入事件 A 後更新之條件機率。",
                        "when_to_use": "決策前估計用先驗；檢驗結果出爐後反推用後驗。",
                        "sources": [{"material_title": "機率講義.pdf", "location_label": "第 48 頁", "verified": True}],
                    }
                ],
            },
        }

        pdf_res = PdfExportService.export_study_note_pdf(bundle, output_dir=self.export_dir)
        self.assertTrue(pdf_res["success"] and pdf_res["format"] == "pdf")
        doc = pymupdf.open(pdf_res["file_path"])
        text = "\n".join(p.get_text("text") for p in doc)
        doc.close()

        # 教學內容完整呈現
        self.assertIn("微積分與機率複習講義", text)
        self.assertIn("貝氏定理與後驗更新", text)
        self.assertIn("零件不良品來源判斷", text)
        self.assertIn("37.5%", text)
        self.assertIn("∑", text)
        self.assertIn("第 1 /", text)

        # 零技術中繼資料外洩、零原始 LaTeX 指令外洩
        for forbidden in (
            "mkp-secret123456",
            "note-internal9999",
            "gemini-3.5-flash-lite",
            "local_rule_fallback",
            "cache_hit",
            "batch_mode",
            "vision_debug_internal_flag",
            r"\frac{",
            r"\sum_",
        ):
            self.assertNotIn(forbidden, text, f"Exported PDF leaked forbidden string: {forbidden}")

    def test_05_legacy_study_note_compatibility_render_edit_and_export(self):
        """舊版 StudyNote（無 document_sections、無 user_edited_content）可正常閱讀、轉入編輯器並匯出 PDF"""
        legacy_bundle = {
            "note": {
                "note_id": "note-legacy-01",
                "title": "舊版堆疊重點筆記",
                "subject_name": "資料結構",
                "current_version": 1,
            },
            "structured_content": {
                "chapter_overview": "介紹堆疊 LIFO 結構與基本操作。",
                "core_concepts": [
                    {
                        "term": "LIFO（後進先出）",
                        "definition": "最後加入的元素最先被取出。",
                        "sources": [{"material_title": "堆疊.pdf", "location_label": "第 3 頁", "verified": True}],
                    }
                ],
                "important_formulas": [
                    {
                        "formula": "Push / Pop 時間複雜度 = O(1)",
                        "symbol_notes": "僅於堆疊頂端操作",
                    }
                ],
            },
        }

        html = render_study_note_document_html(legacy_bundle, for_pdf=False, clean_export=True)
        self.assertIn("舊版堆疊重點筆記", html)
        self.assertIn("LIFO（後進先出）", html)

        md = build_editable_handout_markdown(legacy_bundle)
        self.assertIn("LIFO（後進先出）", md)
        ed_html = markdown_to_editor_html(md)
        self.assertIn("LIFO（後進先出）", ed_html)

        pdf_res = PdfExportService.export_study_note_pdf(legacy_bundle, output_dir=self.export_dir)
        self.assertTrue(pdf_res["success"] and pdf_res["format"] == "pdf")
        self.assertGreater(pdf_res["byte_size"], 2000)

    def test_06_real_two_textbooks_full_edit_and_pdf_export_isolated(self):
        """兩份真實教材（機率2025 65頁 + Ch06-1 堆疊 24頁）完整生成、富文本編輯保存、多頁 PDF 匯出與零洩漏驗收"""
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
        llm = _NoKeyLLM()

        mkp_svc = MaterialKnowledgeService(
            repository=kp_repo,
            materials_loader=lambda: targets,
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            file_path_resolver=MaterialService.get_material_file_path,
            llm_client=llm,
        )
        note_svc = StudyNoteService(
            repository=note_repo,
            knowledge_service=mkp_svc,
            materials_loader=lambda: targets,
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            llm_client=llm,
        )

        leak_re = re.compile(r"mkp-[a-z0-9]{6,}|note-[a-z0-9]{6,}|local_rule_fallback|gemini-3\.", re.IGNORECASE)

        for mat in targets:
            res = note_svc.generate_and_save_note(subject=mat["subject"], material_ids=[mat["material_id"]])
            bundle = res["bundle"]
            nid = bundle["note"]["note_id"]

            # 原始講義匯出 PDF
            orig_pdf = PdfExportService.export_study_note_pdf(bundle, output_dir=self.export_dir)
            self.assertTrue(orig_pdf["success"] and orig_pdf["format"] == "pdf")
            self.assertLess(orig_pdf["byte_size"], 600 * 1024)

            doc = pymupdf.open(orig_pdf["file_path"])
            orig_text = "\n".join(p.get_text("text") for p in doc)
            self.assertGreaterEqual(len(doc), 1)
            self.assertIsNone(leak_re.search(orig_text), f"Leak found in {mat['original_filename']}")
            self.assertIn(f"第 1 / {len(doc)} 頁", orig_text)
            doc.close()

            # 透過富文本編輯器加入自訂章節、公式與表格後再匯出
            base_md = build_editable_handout_markdown(bundle)
            ed_html = markdown_to_editor_html(base_md)
            added_html = (
                "<h2>使用者自訂複習重點</h2>"
                "<p>考前檢查<strong>關鍵定義</strong>與<em>核心步驟</em>。</p>"
                '<div class="sf-ed-math-block" contenteditable="false" '
                'data-latex="P(A \\mid B) = \\frac{P(A \\cap B)}{P(B)}" data-display="block">formula</div>'
                "<table><thead><tr><th>項目</th><th>說明</th></tr></thead>"
                "<tbody><tr><td>重點一</td><td>確認題目條件與邊界</td></tr></tbody></table>"
            )
            edited_md = editor_html_to_markdown(added_html + ed_html)
            note_svc.edit_note(
                nid,
                title=f"{mat['subject']}｜修訂講義",
                edited_markdown=edited_md,
                edit_note="富文本編輯驗收",
            )
            edited_bundle = note_svc.get_note(nid)
            edited_pdf = PdfExportService.export_study_note_pdf(edited_bundle, output_dir=self.export_dir)
            self.assertTrue(edited_pdf["success"] and edited_pdf["format"] == "pdf")
            doc2 = pymupdf.open(edited_pdf["file_path"])
            edited_text = "\n".join(p.get_text("text") for p in doc2)
            doc2.close()
            self.assertIn("使用者自訂複習重點", edited_text)
            self.assertIn("確認題目條件與邊界", edited_text)
            self.assertIsNone(leak_re.search(edited_text))
            self.assertNotIn(r"\frac{", edited_text)

    def test_07_rich_editor_component_surface_and_app_build(self):
        """驗證所見即所得編輯器工具列元件輸出與 app.build_app() 整合無誤"""
        surface = render_rich_document_editor_html("<p>測試講義段落</p>", enabled=True)
        for marker in (
            "sf-ed-shell",
            "sf-ed-toolbar",
            "sf-ed-canvas",
            "sf-ed-math-bar",
            'contenteditable="true"',
            "插入公式",
            "插入表格",
            "＋區塊",
        ):
            self.assertIn(marker, surface)
        self.assertIn("sf-doc-editor-bridge", RICH_DOCUMENT_EDITOR_JS)
        self.assertIn("sf-ed-shell", RICH_DOCUMENT_EDITOR_CSS)
        # Gradio 6 gr.HTML(js_on_load=...) 以頂層腳本執行，必須立即執行（IIFE）且不得退回未呼叫的 () => {}
        js_stripped = RICH_DOCUMENT_EDITOR_JS.strip()
        self.assertTrue(js_stripped.startswith("(() => {"), "RICH_DOCUMENT_EDITOR_JS 必須為立即執行 IIFE")
        self.assertTrue(js_stripped.endswith("})();"), "RICH_DOCUMENT_EDITOR_JS 必須立即呼叫執行")
        for js_marker in (
            "__sfDocEdBoundRoots",
            "watch('value'",
            "MutationObserver",
            "mousedown",
            "ev.preventDefault()",
            "sfSyncedLen",
        ):
            self.assertIn(js_marker, RICH_DOCUMENT_EDITOR_JS)

        import app as studyflow_app
        demo = studyflow_app.build_app()
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main()
