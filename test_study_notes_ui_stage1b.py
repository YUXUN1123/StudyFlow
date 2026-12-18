# test_study_notes_ui_stage1b.py
"""StudyFlow AI 學習助教 Stage 1B：教材重點整理 UI、Markdown 安全表格與完整操作流程測試

全程隔離於 tempfile.TemporaryDirectory，阻斷外部網路請求（絕不呼叫真實雲端 API、絕不修改正式教材資料），
涵蓋全部 12 項驗收場景：
1. 整理入口與按鈕操作（與原 AI 教材問答清楚分頁，直接呼叫 StudyNoteService）。
2. Workspace、科目與教材選擇（嚴格白名單權限驗證，不混用跨科或越權教材）。
3. 不同 Taxonomy 深度（simple / chapter / full）的章節選擇行為。
4. 多份教材整合整理（PDF + DOCX）。
5. PDF 真實頁碼與摘錄、DOCX 標題／段落／表格索引（零虛構頁碼）與未驗證來源明確標示。
6. 筆記列表、依 Workspace／科目篩選、查看、編輯與兩步軟刪除。
7. 使用者編輯後重新整理的版本保護、差異對照、保留原版（捨棄重整）與確認套用。
8. 歷史版本清單與舊版還原。
9. 不同使用者（owner_user_id）與不同 Workspace 隔離驗證。
10. 雲端完整成功、部分批次失敗（標示本地規則補摘）與本地規則備援狀態顯示。
11. render_safe_markdown_html() Markdown 表格支援與 XSS／惡意連結防護。
12. 原本 AI 問答、多輪對話與 app.build_app() 完整建構零退化。
"""

import os
import tempfile
import unittest
from unittest.mock import patch

import gradio as gr

from src.data.llm_client import LLMClient
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_service import TaxonomyService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.ui.pages.ai_assistant import (
    AIAssistantController,
    render_ai_assistant_page,
    render_safe_markdown_html,
)
from src.ui.pages.study_notes_panel import (
    CHAPTER_NONE_VAL,
    SCOPE_GLOBAL_VAL,
    SCOPE_MODE_CHAPTER,
    SCOPE_MODE_FULL,
    SCOPE_MODE_PAGE_RANGE,
    StudyNotesUIController,
    render_note_detail_html,
)


def _block_network(*args, **kwargs):
    raise AssertionError("Stage 1B 測試嚴禁呼叫真實雲端 API 或發出網路請求")


class TestStudyNotesUIStage1B(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="studyflow_stage1b_ui_")
        self.root = self._tmp.name
        self._net_patcher = patch("urllib.request.urlopen", side_effect=_block_network)
        self._net_patcher.start()

        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.root, "workspaces"), auto_recover=False
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)
        self.tax_repo = JsonTaxonomyRepository(
            storage_dir=os.path.join(self.root, "taxonomy"), auto_recover=False
        )
        self.tax_svc = TaxonomyService(
            repository=self.tax_repo, workspace_validator=self.ws_svc.is_active_workspace
        )
        self.note_repo = JsonStudyNoteRepository(
            storage_dir=os.path.join(self.root, "study_notes"), auto_recover=True
        )

        self.materials = [
            {
                "material_id": "mat-stat-pdf",
                "title": "機率與統計講義.pdf",
                "original_filename": "機率與統計講義.pdf",
                "file_type": "PDF",
                "subject": "統計學",
                "chapter": "第四章 條件機率",
                "page_count": 20,
                "section_count": 2,
                "parse_status": "已解析",
            },
            {
                "material_id": "mat-stat-docx",
                "title": "統計補充講義.docx",
                "original_filename": "統計補充講義.docx",
                "file_type": "DOCX",
                "subject": "統計學",
                "chapter": "第四章 條件機率",
                "page_count": None,
                "section_count": 3,
                "parse_status": "已解析",
            },
            {
                "material_id": "mat-db-pdf",
                "title": "資料庫正規化.pdf",
                "original_filename": "資料庫正規化.pdf",
                "file_type": "PDF",
                "subject": "資料庫",
                "chapter": "第五章 正規化",
                "page_count": 10,
                "section_count": 2,
                "parse_status": "已解析",
            },
        ]
        self.contents = {
            "mat-stat-pdf": {
                "file_type": "PDF",
                "page_count": 20,
                "pages": [
                    {
                        "page": 14,
                        "text": (
                            "條件機率核心定義\n"
                            "條件機率：已知事件 B 發生時，事件 A 發生的機率。\n"
                            "P(A|B) = P(A ∩ B) / P(B)，其中 P(B) > 0。\n"
                            "注意：P(A|B) 不同於 P(B|A)，切勿混淆條件方向。"
                        ),
                        "char_count": 115,
                    },
                    {
                        "page": 19,
                        "text": (
                            "獨立事件與範例\n"
                            "例如擲兩顆公正骰子，兩次結果互不影響屬於獨立事件。\n"
                            "獨立事件：P(A ∩ B) = P(A) * P(B)。"
                        ),
                        "char_count": 85,
                    },
                ],
            },
            "mat-stat-docx": {
                "file_type": "DOCX",
                "paragraph_count": 2,
                "table_count": 1,
                "sections": [
                    {"type": "heading", "index": 1, "style": "Heading 1", "text": "貝氏定理補充"},
                    {
                        "type": "paragraph",
                        "index": 2,
                        "style": "Normal",
                        "text": "貝氏定理：利用先驗機率與似然函數更新後驗機率。",
                    },
                    {
                        "type": "table",
                        "index": 1,
                        "rows": [["項目", "說明"], ["先驗機率", "更新前機率"], ["後驗機率", "更新後機率"]],
                        "text": "項目 | 說明\n先驗機率 | 更新前機率\n後驗機率 | 更新後機率",
                    },
                ],
            },
            "mat-db-pdf": {
                "file_type": "PDF",
                "page_count": 10,
                "pages": [
                    {"page": 6, "text": "第一正規化\n1NF：欄位值皆須具備原子性。", "char_count": 30},
                    {"page": 8, "text": "第二正規化\n2NF：消除非主鍵屬性對主鍵的部分相依。", "char_count": 35},
                ],
            },
        }

        self.note_svc = StudyNoteService(
            repository=self.note_repo,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials),
            content_loader=lambda mid: self.contents.get(mid),
        )
        self.ctrl = StudyNotesUIController(
            study_note_service=self.note_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials),
        )

    def tearDown(self) -> None:
        self._net_patcher.stop()
        self._tmp.cleanup()

    def _clean_ai_env(self):
        return patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "",
                "STUDYFLOW_PLATFORM_MODEL": "",
                "OPENAI_API_KEY": "",
                "GEMINI_API_KEY": "",
                "GOOGLE_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
            },
            clear=False,
        )

    # 1. 整理入口、獨立分頁與按鈕操作
    def test_01_distinct_entry_tab_and_generate_button_wiring(self):
        with gr.Blocks() as demo:
            render_ai_assistant_page(study_note_controller=self.ctrl)
        cfg = demo.get_config_file()
        comps = cfg.get("components", [])

        tab_labels = [c.get("props", {}).get("label") for c in comps if c.get("type") == "tabitem"]
        self.assertIn("AI 智能問答與對話", tab_labels)
        self.assertIn("教材重點整理與筆記", tab_labels)

        gen_btns = [
            c for c in comps
            if c.get("type") == "button" and c.get("props", {}).get("value") == "開始整理教材重點"
        ]
        self.assertEqual(len(gen_btns), 1)

        # 未勾選教材點擊整理 -> 回傳清楚警告而不崩潰
        with self._clean_ai_env():
            v_empty = self.ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="統計學",
                selected_material_ids=[],
            )
        self.assertIn("請至少勾選一份要整理的教材", v_empty["notice_html"])

    # 2. 直接教材清單、自動科目辨識與跨科目混選攔截
    def test_02_workspace_subject_and_material_permission_filtering(self):
        opts = self.ctrl.get_generation_form_options()
        all_mids = [v for _, v in opts["material_choices"]]
        self.assertEqual(set(all_mids), {"mat-stat-pdf", "mat-stat-docx", "mat-db-pdf"})

        # 同科目多選 -> 自動辨識科目為「統計學」
        insp_same = self.ctrl.inspect_selected_materials(["mat-stat-pdf", "mat-stat-docx"])
        self.assertTrue(insp_same["valid"])
        self.assertEqual(insp_same["detected_subject"], "統計學")

        # 混選不同科目（統計學 + 資料庫）-> 自動攔截並清楚提示
        with self._clean_ai_env():
            v_denied = self.ctrl.handle_generate_note(
                selected_material_ids=["mat-stat-pdf", "mat-db-pdf"],
            )
        self.assertIn("不同科目的教材不可混合整理", v_denied["notice_html"])
        self.assertIn("統計學", v_denied["notice_html"])
        self.assertIn("資料庫", v_denied["notice_html"])
        self.assertEqual(self.note_svc.list_notes(include_all_workspaces=True), [])

        # 嘗試偷渡不存在的教材 ID -> 拒絕
        with self._clean_ai_env():
            v_missing = self.ctrl.handle_generate_note(
                selected_material_ids=["mat-nonexistent-999"],
            )
        self.assertIn("不在目前帳號的可存取教材範圍內", v_missing["notice_html"])

    # 3. 不同 Taxonomy 深度的章節選擇行為（由所選教材自動辨識科目深度）
    def test_03_taxonomy_depth_simple_chapter_full_behavior(self):
        self.tax_svc.create_subject("資料庫", taxonomy_depth="simple")
        s_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="chapter")["subject"]
        ch4 = self.tax_svc.create_chapter(s_stat["subject_id"], "第四章 條件機率")["chapter"]

        # simple 模式不顯示章節下拉，且明確告知不強迫選章節
        opts_simple = self.ctrl.get_generation_form_options(selected_material_ids=["mat-db-pdf"])
        self.assertEqual(opts_simple["taxonomy_depth"], "simple")
        self.assertFalse(opts_simple["show_chapter_selector"])
        self.assertIn("無需建立或選擇章節", opts_simple["depth_hint_html"])

        # chapter 模式存在正式章節 -> 顯示章節下拉選項
        opts_chapter = self.ctrl.get_generation_form_options(selected_material_ids=["mat-stat-pdf"])
        self.assertEqual(opts_chapter["taxonomy_depth"], "chapter")
        self.assertTrue(opts_chapter["show_chapter_selector"])
        self.assertIn(ch4["chapter_id"], [v for _, v in opts_chapter["chapter_choices"]])

        # 升級為 full 模式亦正常顯示章節選單，並可以指定章節整理
        self.tax_svc.update_subject(s_stat["subject_id"], taxonomy_depth="full")
        opts_full = self.ctrl.get_generation_form_options(selected_material_ids=["mat-stat-pdf"])
        self.assertEqual(opts_full["taxonomy_depth"], "full")
        self.assertTrue(opts_full["show_chapter_selector"])

        with self._clean_ai_env():
            v_ch = self.ctrl.handle_generate_note(
                selected_material_ids=["mat-stat-pdf"],
                scope_mode=SCOPE_MODE_CHAPTER,
                selected_chapter_id=ch4["chapter_id"],
            )
        self.assertEqual(v_ch["bundle"]["note"]["chapter_id"], ch4["chapter_id"])
        self.assertEqual(v_ch["bundle"]["note"]["scope_type"], "chapter")

    # 4 & 5. 多份教材整理＋PDF 真實頁碼與摘錄、DOCX 段落／表格索引與未驗證來源標示
    def test_04_and_05_multi_material_and_pdf_docx_unverified_citation_rendering(self):
        with self._clean_ai_env():
            v = self.ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="統計學",
                selected_material_ids=["mat-stat-pdf", "mat-stat-docx"],
                scope_mode=SCOPE_MODE_FULL,
                custom_title="統計學雙教材完整整理",
            )
        html_out = v["detail_html"]
        self.assertEqual(v["bundle"]["note"]["scope_type"], "multi_material")

        # 驗證結構化區塊、精簡合併頁碼來源（無頁尾冗長教材來源總表）、PDF 真實頁碼 (14, 19) + 摘錄 + DOCX 表格 #1（絕無頁碼）
        for sec_name in (
            "教材資訊", "章節架構", "各章節重點", "核心觀念與定義",
            "重要公式", "範例與應用", "常見錯誤觀念",
        ):
            self.assertIn(sec_name, html_out)
        self.assertNotIn("教材來源總表", html_out)
        self.assertTrue(len(v["bundle"]["structured_content"]["source_citations"]) >= 2)
        self.assertIn("第 14 頁", html_out)
        self.assertIn("第 19 頁", html_out)
        self.assertIn("查看原文摘錄", html_out)
        self.assertIn("表格 #1", html_out)
        self.assertNotIn("統計補充講義.docx · 第", html_out)

        # 驗證未驗證來源明確標示「來源未確認」，絕不偽裝為已引用
        def _llm_with_unverified(prompt, **kwargs):
            return {
                "chapter_outline": [{"heading": "條件機率", "summary": "真實", "source_unit_ids": ["U1"]}],
                "section_highlights": [
                    {
                        "section_title": "重點測試",
                        "points": [
                            {"text": "已驗證條目", "source_unit_ids": ["U1"]},
                            {"text": "虛構頁碼條目", "source_unit_ids": ["U999"]},
                        ],
                    }
                ],
                "core_concepts": [],
                "important_formulas": [],
                "examples_and_applications": [],
                "common_misconceptions": [],
            }

        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": "AIzaFakeKeyUnitTest12345"},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_llm_with_unverified):
            v_unv = self.ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="統計學",
                selected_material_ids=["mat-stat-pdf"],
            )
        self.assertIn('data-citation-status="unverified"', v_unv["detail_html"])
        self.assertIn("來源未確認", v_unv["detail_html"])

        # 測試 PDF 頁碼範圍整理（僅第 14～15 頁）
        with self._clean_ai_env():
            v_pr = self.ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="統計學",
                selected_material_ids=["mat-stat-pdf"],
                scope_mode=SCOPE_MODE_PAGE_RANGE,
                page_start=14,
                page_end=15,
            )
        self.assertIn("第 14 頁", v_pr["detail_html"])
        self.assertNotIn("第 19 頁", v_pr["detail_html"])

    # 6, 7, 8. 筆記列表篩選、編輯、安全重新整理（差異對照／保留原版／套用）、舊版還原與兩步刪除
    def test_06_07_08_note_management_edit_refresh_diff_restore_and_delete(self):
        with self._clean_ai_env():
            v1 = self.ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="統計學",
                selected_material_ids=["mat-stat-pdf"],
                custom_title="統計筆記一",
            )
            self.ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="資料庫",
                selected_material_ids=["mat-db-pdf"],
                custom_title="資料庫筆記一",
            )

        nid = v1["selected_note_id"]

        # 依教材篩選列表
        v_f_db = self.ctrl.build_panel_view(filter_material_id="mat-db-pdf")
        self.assertEqual(len(v_f_db["note_choices"]), 1)
        self.assertIn("資料庫筆記一", v_f_db["note_choices"][0][0])

        # 編輯筆記（含 Markdown 表格）-> v2
        user_md = (
            "# 我的期中重點\n\n"
            "| 概念 | 重點 |\n"
            "| :--- | :--- |\n"
            "| 條件機率 | P(B) 不可為 0 |\n"
        )
        v_edit = self.ctrl.handle_save_edit(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            filter_subject="統計學",
            note_id=nid,
            edit_title="統計筆記（我編輯過）",
            edit_markdown=user_md,
            edit_note="整理成對照表",
        )
        self.assertEqual(v_edit["bundle"]["note"]["current_version"], 2)
        self.assertTrue(v_edit["bundle"]["note"]["is_user_edited"])
        self.assertIn('<table class="sf-md-table">', v_edit["detail_html"])
        self.assertIn("使用者已編輯", v_edit["detail_html"])

        # 重新整理 -> 嚴格保護不覆蓋，顯示待確認差異區
        with self._clean_ai_env():
            v_ref = self.ctrl.handle_refresh_note(
                scope_value=SCOPE_GLOBAL_VAL,
                gen_subject="統計學",
                filter_subject="統計學",
                note_id=nid,
            )
        self.assertTrue(v_ref["has_pending_refresh"])
        self.assertEqual(v_ref["bundle"]["note"]["current_version"], 2)
        self.assertIn("待確認的重新整理版本", v_ref["pending_diff_html"])
        self.assertIn("我的期中重點", v_ref["detail_html"])

        # 路線 A：保留原本編輯版本（捨棄本次重整）
        v_disc = self.ctrl.handle_discard_pending_refresh(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            filter_subject="統計學",
            note_id=nid,
        )
        self.assertFalse(v_disc["has_pending_refresh"])
        self.assertTrue(v_disc["bundle"]["note"]["is_user_edited"])
        self.assertIn("我的期中重點", v_disc["detail_html"])

        # 路線 B：再次重整並確認套用新版本 -> v3，再從歷史版本還原 v2 -> v4
        with self._clean_ai_env():
            self.ctrl.handle_refresh_note(
                scope_value=SCOPE_GLOBAL_VAL,
                gen_subject="統計學",
                filter_subject="統計學",
                note_id=nid,
            )
        v_app = self.ctrl.handle_apply_pending_refresh(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            filter_subject="統計學",
            note_id=nid,
        )
        self.assertEqual(v_app["bundle"]["note"]["current_version"], 3)
        self.assertFalse(v_app["has_pending_refresh"])
        self.assertIn(2, [ver for _, ver in v_app["version_choices"]])

        v_rest = self.ctrl.handle_restore_version(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            filter_subject="統計學",
            note_id=nid,
            target_version=2,
        )
        self.assertEqual(v_rest["bundle"]["note"]["current_version"], 4)
        self.assertTrue(v_rest["bundle"]["note"]["is_user_edited"])
        self.assertIn("我的期中重點", v_rest["detail_html"])

        # 兩步軟刪除
        req_del = self.ctrl.handle_request_delete(scope_value=SCOPE_GLOBAL_VAL, note_id=nid)
        self.assertTrue(req_del["ok"])
        self.assertEqual(req_del["pending_delete_id"], nid)
        v_del = self.ctrl.handle_confirm_delete(
            pending_delete_id=nid,
            filter_material_id="mat-stat-pdf",
        )
        self.assertEqual(v_del["note_choices"], [])
        self.assertIn("原始教材完全保留", v_del["notice_html"])

    # 9. 不同使用者與不同 Workspace 隔離
    def test_09_multi_user_and_workspace_isolation_in_ui_controllers(self):
        ws_a = self.ws_svc.create_workspace("Alice 空間", owner_user_id="alice")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_a, "mat-stat-pdf")

        ctrl_alice = StudyNotesUIController(
            study_note_service=self.note_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials),
            owner_user_id="alice",
        )
        ctrl_bob = StudyNotesUIController(
            study_note_service=self.note_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials),
            owner_user_id="bob",
        )

        with self._clean_ai_env():
            va = ctrl_alice.handle_generate_note(
                scope_value=ws_a,
                selected_subject="統計學",
                selected_material_ids=["mat-stat-pdf"],
                custom_title="Alice 機密筆記",
            )
        nid_a = va["selected_note_id"]

        # Bob 看不到 Alice 的筆記，亦無法編輯或刪除
        vb_list = ctrl_bob.build_panel_view()
        self.assertEqual(vb_list["note_choices"], [])

        vb_edit = ctrl_bob.handle_save_edit(
            note_id=nid_a,
            edit_title="竄改",
            edit_markdown="hacked",
        )
        self.assertIn("失敗", vb_edit["notice_html"])
        req_bob_del = ctrl_bob.handle_request_delete(note_id=nid_a)
        self.assertFalse(req_bob_del["ok"])

        # 確認 Alice 筆記完好未變
        alice_recheck = self.note_svc.get_note(nid_a, owner_user_id="alice", enforce_workspace=False)
        self.assertEqual(alice_recheck["note"]["title"], "Alice 機密筆記")

    # 10. 雲端完整成功、部分批次失敗（本地補摘標記）與本地備援狀態顯示
    def test_10_cloud_success_partial_failure_and_local_fallback_display(self):
        # 1) 本地規則備援
        with self._clean_ai_env():
            v_loc = self.ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="統計學",
                selected_material_ids=["mat-stat-pdf"],
            )
        self.assertIn('data-generation-mode="local_rule_fallback"', v_loc["detail_html"])
        self.assertIn("本地規則整理（非雲端 AI）", v_loc["detail_html"])

        # 2) 雲端 AI 完整成功
        def _ok_llm(prompt, **kwargs):
            return {
                "chapter_outline": [{"heading": "條件機率", "summary": "AI 摘要", "source_unit_ids": ["U1"]}],
                "section_highlights": [{"section_title": "重點", "points": [{"text": "核心重點", "source_unit_ids": ["U1"]}]}],
                "core_concepts": [],
                "important_formulas": [],
                "examples_and_applications": [],
                "common_misconceptions": [],
            }

        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": "AIzaFakeKeyForTest12345"},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_ok_llm):
            v_ok = self.ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="統計學",
                selected_material_ids=["mat-stat-pdf"],
            )
        self.assertIn('data-generation-mode="cloud_ai"', v_ok["detail_html"])
        self.assertIn("雲端 AI 完整整理", v_ok["detail_html"])

        # 3) 部分批次失敗（2 頁拆 2 批，第 2 批失敗）-> 明確顯示部分完成與本地規則補摘
        svc_1u = StudyNoteService(
            repository=self.note_repo,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials),
            content_loader=lambda mid: self.contents.get(mid),
            max_units_per_batch=1,
        )
        ctrl_1u = StudyNotesUIController(
            study_note_service=svc_1u,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials),
        )

        def _partial_llm(prompt, **kwargs):
            if "批次：第 2 / 2 批" in prompt:
                raise RuntimeError("HTTP 503 timeout")
            if "<BATCH_SUMMARIES>" in prompt:
                raise RuntimeError("synthesis timeout")
            return {
                "chapter_outline": [{"heading": "第一批大綱", "summary": "ok", "source_unit_ids": ["U1"]}],
                "section_highlights": [{"section_title": "第一批重點", "points": [{"text": "雲端整理重點", "source_unit_ids": ["U1"]}]}],
                "core_concepts": [],
                "important_formulas": [],
                "examples_and_applications": [],
                "common_misconceptions": [],
            }

        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": "AIzaFakeKeyForTest12345"},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_partial_llm):
            v_part = ctrl_1u.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject="統計學",
                selected_material_ids=["mat-stat-pdf"],
            )
        self.assertIn('data-generation-mode="cloud_ai_partial"', v_part["detail_html"])
        self.assertIn("雲端 AI 部分完成", v_part["detail_html"])
        self.assertIn("本地規則補摘", v_part["detail_html"])
        self.assertIn("部分批次／彙整異常明細", v_part["detail_html"])
        self.assertNotIn("雲端 AI 完整整理", v_part["detail_html"])

    # 11. Markdown 表格安全呈現與 XSS 防護
    def test_11_safe_markdown_table_rendering_and_xss_protection(self):
        md = (
            "前導說明\n\n"
            "| 概念 | 公式 | 連結 |\n"
            "| :--- | :---: | ---: |\n"
            "| **Stack** | `LIFO` | [教材](https://example.com/ds) |\n"
            "| `A \\| B` | <script>alert(1)</script> | [惡意](javascript:alert(2)) |\n"
            "| <img src=x onerror=alert(3)> | <a href=\"data:text/html,hi\">bad</a> |\n"
        )
        out = render_safe_markdown_html(md)

        # 結構化表格與對齊正確產生
        self.assertIn('<table class="sf-md-table">', out)
        self.assertIn('style="text-align:center;"', out)
        self.assertIn('style="text-align:right;"', out)
        self.assertIn("<strong>Stack</strong>", out)
        self.assertIn("A | B", out)  # 轉義 \| 正確還原
        self.assertIn('href="https://example.com/ds"', out)

        # 嚴格 XSS 防護：所有惡意標籤、事件與危險協定皆被跳脫或降級
        self.assertNotIn("<script>", out)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", out)
        self.assertNotIn("<img ", out)
        self.assertIn("&lt;img ", out)
        self.assertNotIn("javascript:", out.lower())
        self.assertNotIn('href="data:', out.lower())

    # 12. 原本 AI 助教與全站 app.build_app() 零退化驗證
    def test_12_existing_ai_assistant_and_full_app_build_no_regression(self):
        import app as studyflow_app

        demo = studyflow_app.build_app()
        self.assertIsInstance(demo, gr.Blocks)
        cfg = demo.get_config_file()
        comps = cfg.get("components", [])
        tab_labels = [c.get("props", {}).get("label") for c in comps if c.get("type") == "tabitem"]
        self.assertIn("AI 智能問答與對話", tab_labels)
        self.assertIn("教材重點整理與筆記", tab_labels)


if __name__ == "__main__":
    unittest.main()
