# test_taxonomy_ui_b25.py
"""StudyFlow Phase B — Step B2-5 UI 整合與使用者介面串接測試套件

嚴格隔離規範：
1. 全部測試於 TemporaryDirectory 執行，絕不修改正式 data/ 目錄。
2. 攔截 urllib.request.urlopen 確保零真實雲端 API 呼叫，使用 Mock LLM 測試 AI 建議與 AI 出題。
3. 依階段驗證：
   - Stage 1：彈性分類管理、AI 分類建議審核、舊資料整併確認 UI（TaxonomyManagementController）
   - Stage 2：個人化練習三層選填分類選擇＋教師風格嚴格參考選單（預設不參考、同科同 Workspace 才提供參考）
   - Stage 3：錯題管理分類篩選、分類歷程呈現與手動分類編輯
   - Stage 4：學習診斷（含 simple 科目層級呈現）、讀書規劃三層選填分類與 app.py 串接
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import gradio as gr

from src.data.taxonomy_ai_suggester import TaxonomyAISuggester
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_service import TaxonomyService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.ui.pages.materials import render_materials_page
from src.ui.pages.taxonomy_panel import (
    TAX_NONE_VALUE,
    TAX_SCOPE_GLOBAL_VALUE,
    TaxonomyManagementController,
)


def _block_network(*args, **kwargs):
    raise AssertionError("Step B2-5 測試禁止呼叫真實雲端 API")


class _MockSuggestLLM:
    def __init__(self, response_dict):
        self._resp = response_dict

    def resolve_runtime_config(
        self,
        *,
        ai_source="platform",
        provider=None,
        model=None,
        personal_key="",
        custom_model="",
    ):
        return {
            "has_key": True,
            "ai_source": ai_source,
            "provider": "gemini",
            "model": "mock-gemini",
            "api_key": "mock-key",
            "error": None,
        }

    def generate_json(self, *args, **kwargs):
        return self._resp


class TestStage1TaxonomyManagementUI(unittest.TestCase):
    """Stage 1：分類管理、AI 分類建議審核與舊資料整併確認 UI"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self._net_patcher = patch("urllib.request.urlopen", side_effect=_block_network)
        self._net_patcher.start()

        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.root, "workspaces"), auto_recover=False
        )
        self.ws_service = WorkspaceService(repository=self.ws_repo)

        self.tax_repo = JsonTaxonomyRepository(
            storage_dir=os.path.join(self.root, "taxonomy"), auto_recover=False
        )
        self.tax_service = TaxonomyService(
            repository=self.tax_repo,
            workspace_validator=self.ws_service.is_active_workspace,
        )

        self.materials_db = [
            {
                "material_id": "mat-stat-01",
                "subject": "統計學(一)",
                "title": "第二章 條件機率",
                "original_filename": "ch2.pdf",
                "file_type": "pdf",
                "page_count": 2,
            },
            {
                "material_id": "mat-stat-02",
                "subject": "統計學",
                "title": "第三章 隨機變數",
                "original_filename": "ch3.pdf",
                "file_type": "pdf",
                "page_count": 2,
            },
        ]
        self.material_contents_db = {
            "mat-stat-01": {
                "file_type": "PDF",
                "page_count": 1,
                "pages": [
                    {
                        "page": 1,
                        "text": "第二章 條件機率與貝氏定理。條件機率定義為 P(A|B)=P(A∩B)/P(B)。",
                    }
                ],
            }
        }
        self.exams_db = [
            {"id": "ex-1", "subject": "統計學 (一)", "teacher": "皮老師", "filename": "mid.pdf"}
        ]

        mock_llm = _MockSuggestLLM({
            "has_sufficient_evidence": True,
            "proposed_subject_name": "統計學",
            "proposed_chapters": [
                {
                    "name": "第二章 條件機率",
                    "confidence": 0.92,
                    "evidence_refs": [
                        {
                            "source_type": "material",
                            "material_id": "mat-stat-01",
                            "page": 1,
                            "excerpt": "第二章 條件機率與貝氏定理",
                        }
                    ],
                }
            ],
            "proposed_concepts": [
                {
                    "name": "貝氏定理",
                    "chapter_name": "第二章 條件機率",
                    "confidence": 0.90,
                    "evidence_refs": [
                        {
                            "source_type": "material",
                            "material_id": "mat-stat-01",
                            "page": 1,
                            "excerpt": "條件機率與貝氏定理",
                        }
                    ],
                }
            ],
            "overall_confidence": 0.91,
            "rationale": "教材第 1 頁明確出現第二章條件機率與貝氏定理定義。",
        })
        self.suggester = TaxonomyAISuggester(
            taxonomy_service=self.tax_service,
            workspace_service=self.ws_service,
            material_lookup=lambda mid: next((m for m in self.materials_db if m["material_id"] == mid), None),
            material_content_lookup=lambda mid: dict(self.material_contents_db.get(mid, {})),
            exam_lookup=lambda eid: next((e for e in self.exams_db if e["id"] == eid), None),
            llm_client=mock_llm,
        )
        self.ctrl = TaxonomyManagementController(
            taxonomy_service=self.tax_service,
            workspace_service=self.ws_service,
            ai_suggester=self.suggester,
            materials_loader=lambda: list(self.materials_db),
            exams_loader=lambda: list(self.exams_db),
        )

    def tearDown(self) -> None:
        self._net_patcher.stop()
        self._tmp.cleanup()

    def test_01_depth_visibility_crud_and_workspace_isolation(self):
        # 1) 全域建立 simple 科目：不顯示章節與概念區塊
        v1 = self.ctrl.create_subject(
            scope_value=TAX_SCOPE_GLOBAL_VALUE,
            name="線性代數",
            taxonomy_depth="simple",
        )
        sid = v1["selected_subject_id"]
        self.assertIsNotNone(sid)
        self.assertEqual(v1["selected_depth"], "simple")
        self.assertFalse(v1["show_chapters_section"])
        self.assertFalse(v1["show_concepts_section"])

        # 2) 切換為 chapter：顯示章節區塊、不顯示概念區塊，可新增章節
        v2 = self.ctrl.change_subject_depth(
            scope_value=TAX_SCOPE_GLOBAL_VALUE, subject_id=sid, taxonomy_depth="chapter"
        )
        self.assertTrue(v2["show_chapters_section"])
        self.assertFalse(v2["show_concepts_section"])
        v3 = self.ctrl.add_chapter(
            scope_value=TAX_SCOPE_GLOBAL_VALUE, subject_id=sid, chapter_name="第一章 向量空間"
        )
        self.assertEqual(len(v3["chapter_delete_choices"]), 1)

        # 3) 切換為 full：顯示章節與概念區塊，且允許未分章概念（TAX_NONE_VALUE）
        v4 = self.ctrl.change_subject_depth(
            scope_value=TAX_SCOPE_GLOBAL_VALUE, subject_id=sid, taxonomy_depth="full"
        )
        self.assertTrue(v4["show_concepts_section"])
        v5 = self.ctrl.add_concept(
            scope_value=TAX_SCOPE_GLOBAL_VALUE,
            subject_id=sid,
            concept_name="特徵值",
            chapter_id=TAX_NONE_VALUE,
        )
        self.assertEqual(len(v5["concept_delete_choices"]), 1)
        self.assertIn("未分章", v5["concept_delete_choices"][0][0])

        # 4) Workspace 隔離：建立獨立 Workspace，切換範圍後絕不看到全域科目
        ws_id = self.ws_service.create_workspace("物理工作區")["workspace"]["workspace_id"]
        v_ws = self.ctrl.build_panel_view(scope_value=ws_id)
        self.assertEqual(v_ws["subject_choices"], [])
        v_ws2 = self.ctrl.create_subject(
            scope_value=ws_id, name="普通物理", taxonomy_depth="simple"
        )
        self.assertEqual(len(v_ws2["subject_choices"]), 1)
        # 切回全域仍只有線性代數，不含普通物理
        v_global = self.ctrl.build_panel_view(scope_value=TAX_SCOPE_GLOBAL_VALUE)
        self.assertEqual(len(v_global["subject_choices"]), 1)
        self.assertIn("線性代數", v_global["subject_choices"][0][0])

    def test_02_ai_suggestion_requires_user_confirmation_before_applying(self):
        # 1) 未建立完整模式科目時（預設 simple），系統尊重簡易深度，不強迫產生章節／概念建議
        v_simple = self.ctrl.generate_material_suggestion(
            scope_value=TAX_SCOPE_GLOBAL_VALUE,
            material_id="mat-stat-01",
        )
        self.assertEqual(v_simple["pending_suggestions_count"], 0)
        self.assertIn("簡單模式", v_simple["suggestion_notice_html"])

        # 2) 建立完整模式科目「統計學(一)」後產生建議 -> 僅建立待審核建議，絕不直接寫入正式章節與概念
        subj = self.tax_service.create_subject(
            "統計學(一)", taxonomy_depth="full", aliases=["統計學"]
        )["subject"]
        v_sug = self.ctrl.generate_material_suggestion(
            scope_value=TAX_SCOPE_GLOBAL_VALUE,
            material_id="mat-stat-01",
            subject_id=subj["subject_id"],
        )
        self.assertEqual(v_sug["pending_suggestions_count"], 1)
        self.assertIsNotNone(v_sug["selected_suggestion_id"])
        self.assertIn("待審核", v_sug["suggestion_detail_html"])
        self.assertIn("mat-stat-01", v_sug["suggestion_detail_html"])
        # 尚未確認前，正式章節與概念清單仍為空！
        self.assertEqual(self.tax_service.list_chapters(subj["subject_id"]), [])
        self.assertEqual(self.tax_service.list_concepts(subj["subject_id"]), [])

        # 3) 使用者修改並確認套用 -> 才真正建立正式章節／概念
        v_acc = self.ctrl.review_ai_suggestion(
            scope_value=TAX_SCOPE_GLOBAL_VALUE,
            suggestion_id=v_sug["selected_suggestion_id"],
            decision="modify_and_accept",
            target_subject_id=subj["subject_id"],
            subject_name_override="統計學(一)",
            chapters_override_text="第二章 條件機率",
            concepts_override_text="貝氏定理",
        )
        self.assertEqual(v_acc["pending_suggestions_count"], 0)
        self.assertEqual(len(self.tax_service.list_chapters(subj["subject_id"])), 1)
        self.assertEqual(len(self.tax_service.list_concepts(subj["subject_id"])), 1)

        # 4) 測試拒絕建議不修改正式分類（建立待審核建議並由使用者拒絕）
        extra_sug = self.tax_service.create_suggestion({
            "workspace_id": None,
            "target_type": "material",
            "target_id": "mat-stat-01",
            "proposed_subject_id": subj["subject_id"],
            "proposed_subject_name": "統計學(一)",
            "proposed_chapters": [{"name": "不該被寫入的章節", "confidence": 0.8}],
            "proposed_concepts": [],
            "overall_confidence": 0.8,
            "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-01", "page": 1, "excerpt": "條件機率"}],
        })
        v_rej = self.ctrl.review_ai_suggestion(
            scope_value=TAX_SCOPE_GLOBAL_VALUE,
            suggestion_id=extra_sug["suggestion"]["suggestion_id"],
            decision="reject",
            target_subject_id=subj["subject_id"],
        )
        self.assertIn("拒絕", v_rej["suggestion_notice_html"])
        self.assertEqual(len(self.tax_service.list_chapters(subj["subject_id"])), 1)

    def test_03_legacy_consolidation_preview_and_manual_apply(self):
        # 預覽僅唯讀掃描，不自動合併
        prev = self.ctrl.preview_legacy_consolidation(scope_value=TAX_SCOPE_GLOBAL_VALUE)
        self.assertEqual(self.tax_service.list_subjects(global_only=True), [])
        self.assertTrue(len(prev["unregistered_names"]) >= 2)

        # 使用者明確確認整併 -> 建立單一正式科目並收錄別名，原教材清單保持原樣不被破壞
        v_done = self.ctrl.apply_legacy_consolidation(
            scope_value=TAX_SCOPE_GLOBAL_VALUE,
            canonical_name="統計學",
            source_names=["統計學(一)", "統計學 (一)", "統計學"],
            taxonomy_depth="simple",
        )
        self.assertIn("已完成手動確認整併", v_done["notice_html"])
        subjects = self.tax_service.list_subjects(global_only=True)
        self.assertEqual(len(subjects), 1)
        self.assertIn("統計學(一)", subjects[0]["aliases"])
        # 原始教材資料原封不動
        self.assertEqual(self.materials_db[0]["subject"], "統計學(一)")

    def test_04_materials_page_renders_with_embedded_taxonomy_panel(self):
        with gr.Blocks() as _demo:
            page = render_materials_page(taxonomy_controller=self.ctrl)
            self.assertIsNotNone(page)


class TestStage2PracticeTaxonomyAndStyleUI(unittest.TestCase):
    """Stage 2：個人化練習三層選填分類選擇與教師風格嚴格參考選單"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self._net_patcher = patch("urllib.request.urlopen", side_effect=_block_network)
        self._net_patcher.start()

        from src.data.ai_practice_repository import JsonAIPracticeRepository
        from src.data.ai_question_generator_service import AIQuestionGeneratorService
        from src.data.practice_service import PracticeService
        from src.data.teacher_style_repository import JsonTeacherStyleRepository
        from src.data.teacher_style_service import TeacherStyleService
        from src.data.wrong_question_service import WrongQuestionService
        from src.ui.pages.practice import PracticeController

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
        self.materials_db = [
            {
                "material_id": "m-s",
                "subject": "經濟學",
                "title": "供需導論",
                "original_filename": "econ.pdf",
                "file_type": "pdf",
                "page_count": 1,
            },
            {
                "material_id": "m-c",
                "subject": "微積分",
                "title": "導數",
                "original_filename": "calc.pdf",
                "file_type": "pdf",
                "page_count": 1,
            },
            {
                "material_id": "m-f",
                "subject": "機率論",
                "title": "條件機率",
                "original_filename": "prob.pdf",
                "file_type": "pdf",
                "page_count": 1,
            },
        ]
        self.material_contents_db = {
            "m-f": {
                "pages": [
                    {"page": 1, "text": "條件機率與貝氏定理定義，樣本空間縮小到事件 B。"}
                ]
            }
        }
        self.exams_db = [
            {"id": "ex-prob-ws", "subject": "機率論", "teacher": "周老師", "filename": "p.pdf"},
            {"id": "ex-prob-g", "subject": "機率論", "teacher": "全域老師", "filename": "pg.pdf"},
        ]
        self.questions_db = {
            "ex-prob-ws": [{"id": "q1", "stem": "求條件機率", "question_type": "選擇題"}],
            "ex-prob-g": [{"id": "q1", "stem": "求邊際機率", "question_type": "選擇題"}],
        }
        self.style_repo = JsonTeacherStyleRepository(
            storage_dir=os.path.join(self.root, "styles"), auto_recover=False
        )
        self.style_svc = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
            workspace_exam_ids_resolver=self.ws_svc.resolve_allowed_exam_ids,
            taxonomy_service=self.tax_svc,
        )
        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.root, "ai_sets"), auto_recover=False
        )
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.root, "wrongs.json"), taxonomy_service=self.tax_svc
        )
        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.root, "ans.json"),
            records_file=os.path.join(self.root, "recs.json"),
            wrong_question_service=self.wrong_svc,
            ai_practice_repository=self.ai_repo,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
        )
        mock_gen_llm = _MockSuggestLLM({
            "questions": [
                {
                    "question_type": "選擇題",
                    "difficulty": "中等",
                    "stem": "已知事件 B 發生後，條件機率 P(A|B) 之樣本空間變化為何？",
                    "options": ["A. 樣本空間縮小到事件 B", "B. 樣本空間不變", "C. 樣本空間擴大", "D. 與 B 無關"],
                    "correct_answer": "A",
                    "explanation": "依條件機率定義，已知 B 發生後樣本空間縮小至 B。",
                    "solution_steps": ["確認條件事件 B", "縮小樣本空間"],
                    "concepts": ["條件機率"],
                    "material_citations": [{"material_id": "m-f", "title": "條件機率", "page": 1, "excerpt": "樣本空間縮小到事件 B"}],
                    "answer_format": "mcq_option",
                }
            ]
        })
        self.gen_svc = AIQuestionGeneratorService(
            repository=self.ai_repo,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            llm_client=mock_gen_llm,
            materials_loader=lambda: list(self.materials_db),
            material_content_loader=lambda mid: dict(self.material_contents_db.get(mid, {})),
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
        )
        self.ctrl = PracticeController(
            practice_service=self.practice_svc,
            wrong_service=self.wrong_svc,
            ai_generator_service=self.gen_svc,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials_db),
            llm_client=mock_gen_llm,
        )

    def tearDown(self) -> None:
        self._net_patcher.stop()
        self._tmp.cleanup()

    def test_05_practice_selectors_adapt_to_simple_chapter_full_depths(self):
        from src.ui.pages.practice import AI_SCOPE_GLOBAL_VALUE

        s_sim = self.tax_svc.create_subject("經濟學", taxonomy_depth="simple")["subject"]
        s_ch = self.tax_svc.create_subject("微積分", taxonomy_depth="chapter")["subject"]
        ch_c = self.tax_svc.create_chapter(s_ch["subject_id"], "第一章 極限")["chapter"]
        s_full = self.tax_svc.create_subject("機率論", taxonomy_depth="full")["subject"]
        ch_f = self.tax_svc.create_chapter(s_full["subject_id"], "第二章 條件機率")["chapter"]
        co_f = self.tax_svc.create_concept(s_full["subject_id"], "貝氏定理", chapter_id=ch_f["chapter_id"])["concept"]

        # simple 模式：隱藏章節與概念選單
        o_sim = self.ctrl.get_ai_setup_options(scope_value=AI_SCOPE_GLOBAL_VALUE, selected_subject="經濟學")
        self.assertEqual(o_sim["taxonomy_depth"], "simple")
        self.assertFalse(o_sim["show_chapter_selector"])
        self.assertFalse(o_sim["show_concept_selector"])

        # chapter 模式：顯示章節選單、隱藏概念選單
        o_ch = self.ctrl.get_ai_setup_options(scope_value=AI_SCOPE_GLOBAL_VALUE, selected_subject="微積分")
        self.assertEqual(o_ch["taxonomy_depth"], "chapter")
        self.assertTrue(o_ch["show_chapter_selector"])
        self.assertFalse(o_ch["show_concept_selector"])
        self.assertIn(ch_c["chapter_id"], [v for _, v in o_ch["chapter_choices"]])

        # full 模式：同時顯示章節與概念選單，並可帶入 AI 出題
        o_full = self.ctrl.get_ai_setup_options(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            selected_subject="機率論",
            selected_chapter_id=ch_f["chapter_id"],
        )
        self.assertEqual(o_full["taxonomy_depth"], "full")
        self.assertTrue(o_full["show_chapter_selector"])
        self.assertTrue(o_full["show_concept_selector"])
        self.assertIn(co_f["concept_id"], [v for _, v in o_full["concept_choices"]])

        gen_view = self.ctrl.generate_ai_practice_set(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            subject="機率論",
            chapter_id=ch_f["chapter_id"],
            concept_ids=[co_f["concept_id"]],
            count_choice="1",
            question_types=["選擇題"],
        )
        self.assertTrue(gen_view["has_active_session"])
        loaded_set = self.ai_repo.load_set(gen_view["session"]["ai_set_id"])
        self.assertEqual(loaded_set["set_meta"]["subject_id"], s_full["subject_id"])
        self.assertEqual(loaded_set["set_meta"]["chapter_id"], ch_f["chapter_id"])
        self.assertEqual(loaded_set["set_meta"]["concept_ids"], [co_f["concept_id"]])

    def test_06_practice_teacher_style_defaults_none_and_requires_same_subject_same_workspace(self):
        from src.ui.pages.practice import (
            AI_NO_STYLE_VALUE,
            AI_STYLE_REF_NONE_LABEL,
            AI_STYLE_REF_USE_LABEL,
        )

        ws_a = self.ws_svc.create_workspace("機率課程 A")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_a, "m-f")
        self.ws_svc.add_exam_to_workspace(ws_a, "ex-prob-ws")
        # 僅建立全域風格，ws_a 尚無自身風格 -> ws_a 不得出現「參考已分析教師風格」選項！
        self.style_svc.analyze_or_update_style(
            subject="機率論", teacher="全域老師", source_exam_ids=["ex-prob-g"], workspace_id=None
        )
        opts_no_ws_style = self.ctrl.get_ai_setup_options(scope_value=ws_a, selected_subject="機率論")
        self.assertFalse(opts_no_ws_style["has_applicable_styles"])
        self.assertEqual(opts_no_ws_style["style_ref_mode_choices"], [AI_STYLE_REF_NONE_LABEL])
        self.assertEqual(opts_no_ws_style["style_ref_mode_value"], AI_STYLE_REF_NONE_LABEL)
        self.assertFalse(opts_no_ws_style["show_style_dropdown"])
        self.assertEqual(opts_no_ws_style["style_value"], AI_NO_STYLE_VALUE)

        # 建立 ws_a 同科目風格後 -> 預設仍為「不參考」，但開放「參考已分析教師風格」選項
        ws_prof = self.style_svc.analyze_or_update_style(
            subject="機率論", teacher="周老師", source_exam_ids=["ex-prob-ws"], workspace_id=ws_a
        )["profile"]
        opts_with_ws_style = self.ctrl.get_ai_setup_options(scope_value=ws_a, selected_subject="機率論")
        self.assertTrue(opts_with_ws_style["has_applicable_styles"])
        self.assertEqual(
            opts_with_ws_style["style_ref_mode_choices"],
            [AI_STYLE_REF_NONE_LABEL, AI_STYLE_REF_USE_LABEL],
        )
        self.assertEqual(opts_with_ws_style["style_ref_mode_value"], AI_STYLE_REF_NONE_LABEL)
        self.assertFalse(opts_with_ws_style["show_style_dropdown"])
        self.assertEqual(
            [v for _, v in opts_with_ws_style["style_choices"]],
            [AI_NO_STYLE_VALUE, ws_prof["profile_id"]],
        )

        # 使用者明確切換為「參考」才顯示下拉選單
        opts_use = self.ctrl.get_ai_setup_options(
            scope_value=ws_a,
            selected_subject="機率論",
            style_reference_mode=AI_STYLE_REF_USE_LABEL,
        )
        self.assertTrue(opts_use["show_style_dropdown"])
        self.assertEqual(opts_use["style_value"], ws_prof["profile_id"])


class TestStage3MistakesTaxonomyUI(unittest.TestCase):
    """Stage 3：錯題管理分類篩選、分類歷程顯示與手動分類編輯（嚴格 Workspace 與深度守衛）"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self._net_patcher = patch("urllib.request.urlopen", side_effect=_block_network)
        self._net_patcher.start()

        from src.data.practice_service import PracticeService
        from src.data.wrong_question_service import WrongQuestionService
        from src.ui.pages.mistakes import MistakesController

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
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.root, "wrongs.json"),
            taxonomy_service=self.tax_svc,
        )
        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.root, "ans.json"),
            records_file=os.path.join(self.root, "recs.json"),
            wrong_question_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
        )
        self.ctrl = MistakesController(
            wrong_service=self.wrong_svc,
            practice_service=self.practice_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
        )

    def tearDown(self) -> None:
        self._net_patcher.stop()
        self._tmp.cleanup()

    def test_07_mistakes_taxonomy_filtering_editor_depth_and_history(self):
        from src.ui.pages.mistakes import CLS_EDIT_NONE_VALUE, render_mistakes_page

        # 建立兩個不同科目但同名章節「第一章」
        s_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        ch_stat1 = self.tax_svc.create_chapter(s_stat["subject_id"], "第一章")["chapter"]
        ch_stat2 = self.tax_svc.create_chapter(s_stat["subject_id"], "第二章 條件機率")["chapter"]
        co_stat1 = self.tax_svc.create_concept(
            s_stat["subject_id"], "樣本空間", chapter_id=ch_stat1["chapter_id"]
        )["concept"]
        co_stat2 = self.tax_svc.create_concept(
            s_stat["subject_id"], "貝氏定理", chapter_id=ch_stat2["chapter_id"]
        )["concept"]

        s_db = self.tax_svc.create_subject("資料庫", taxonomy_depth="simple")["subject"]

        # 另建 Workspace 科目（不應出現在全域錯題分類編輯器！）
        ws_id = self.ws_svc.create_workspace("獨立資料夾")["workspace"]["workspace_id"]
        s_ws = self.tax_svc.create_subject("工作區專屬科目", workspace_id=ws_id)["subject"]

        w1 = self.wrong_svc.record_wrong_question(
            "ex-s",
            "q1",
            subject="統計學",
            subject_id=s_stat["subject_id"],
            chapter_id=ch_stat1["chapter_id"],
            chapter_name="第一章",
            concept_ids=[co_stat1["concept_id"]],
            concepts=["樣本空間"],
            topic="樣本空間",
            question_data={"stem": "統計第一章題目", "question_type": "選擇題"},
        )["item"]
        w2 = self.wrong_svc.record_wrong_question(
            "ex-d",
            "q1",
            subject="資料庫",
            subject_id=s_db["subject_id"],
            question_data={"stem": "資料庫題目", "question_type": "選擇題"},
        )["item"]

        # 1) 章節篩選精準隔離同名章節，僅回傳統計學 ch_stat1
        v_ch = self.ctrl.refresh_view(chapter_id_filter=ch_stat1["chapter_id"])
        self.assertEqual(v_ch["visible_ids"], [w1["wrong_id"]])
        self.assertTrue(v_ch["show_chapter_filter"])
        self.assertTrue(v_ch["show_concept_filter"])

        # 2) 錯題分類編輯器嚴格隔離 Workspace，且依科目深度顯示對應欄位
        sel_w1 = self.ctrl.select_wrong_by_id(w1["wrong_id"])
        self.assertTrue(sel_w1["cls_enabled"])
        cls_sids = [v for _, v in sel_w1["cls_subject_choices"]]
        self.assertIn(s_stat["subject_id"], cls_sids)
        self.assertIn(s_db["subject_id"], cls_sids)
        self.assertNotIn(s_ws["subject_id"], cls_sids)
        self.assertTrue(sel_w1["cls_show_chapter"])
        self.assertTrue(sel_w1["cls_show_concepts"])

        # 切換到 simple 科目「資料庫」時，隱藏章節與概念選單
        st_simple = self.ctrl.get_wrong_classification_editor_state(
            w2["wrong_id"], subject_id_override=s_db["subject_id"]
        )
        self.assertFalse(st_simple["cls_show_chapter"])
        self.assertFalse(st_simple["cls_show_concepts"])

        # 3) 儲存手動分類變更 -> 更新正式分類、鎖定並於詳情 HTML 顯示「分類修改歷程」
        v_saved = self.ctrl.save_classification_edit(
            w1["wrong_id"],
            subject_id=s_stat["subject_id"],
            chapter_id=ch_stat2["chapter_id"],
            concept_ids=[co_stat2["concept_id"]],
        )
        self.assertIn("已儲存錯題分類變更", v_saved["action_notice_html"])
        self.assertIn("使用者已確認分類", v_saved["detail_html"])
        self.assertIn("第二章 條件機率", v_saved["detail_html"])
        self.assertIn("分類修改歷程（共 1 次）", v_saved["detail_html"])

        # 4) 嘗試綁定跨 Workspace 科目 -> 必須拒絕並顯示錯誤提示
        v_cross = self.ctrl.save_classification_edit(
            w1["wrong_id"],
            subject_id=s_ws["subject_id"],
            chapter_id=CLS_EDIT_NONE_VALUE,
            concept_ids=[],
        )
        self.assertIn("修改錯題分類失敗", v_cross["action_notice_html"])

        # 5) 驗證 render_mistakes_page 完整建構無錯
        with gr.Blocks() as _demo:
            page = render_mistakes_page(controller=self.ctrl)
            self.assertIsNotNone(page)


class TestStage4DiagnosisStudyPlanAndAppUI(unittest.TestCase):
    """Stage 4：學習診斷（簡易模式科目弱點＋深度標記）、讀書規劃（選填彈性分類）與 app.py 完整串接"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self._net_patcher = patch("urllib.request.urlopen", side_effect=_block_network)
        self._net_patcher.start()

        from src.data.learning_diagnosis_service import LearningDiagnosisService
        from src.data.practice_service import PracticeService
        from src.data.study_plan_repository import JsonStudyPlanRepository
        from src.data.study_plan_service import StudyPlanService
        from src.data.teacher_style_repository import JsonTeacherStyleRepository
        from src.data.teacher_style_service import TeacherStyleService
        from src.data.wrong_question_service import WrongQuestionService
        from src.ui.pages.diagnosis import LearningDiagnosisController
        from src.ui.pages.study_plan import StudyPlanUIController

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
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.root, "wrongs.json"),
            taxonomy_service=self.tax_svc,
        )
        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.root, "ans.json"),
            records_file=os.path.join(self.root, "recs.json"),
            wrong_question_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
        )
        self.diag_svc = LearningDiagnosisService(
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: [],
        )
        self.style_repo = JsonTeacherStyleRepository(
            storage_dir=os.path.join(self.root, "styles"), auto_recover=False
        )
        self.style_svc = TeacherStyleService(
            repository=self.style_repo,
            taxonomy_service=self.tax_svc,
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
        )
        self.plan_repo = JsonStudyPlanRepository(
            storage_dir=os.path.join(self.root, "plans"), auto_recover=False
        )
        self.plan_svc = StudyPlanService(
            repository=self.plan_repo,
            workspace_service=self.ws_svc,
            diagnosis_service=self.diag_svc,
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            teacher_style_service=self.style_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: [],
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
        )
        self.diag_ctrl = LearningDiagnosisController(diagnosis_service=self.diag_svc)
        self.plan_ctrl = StudyPlanUIController(study_plan_service=self.plan_svc)

    def tearDown(self) -> None:
        self._net_patcher.stop()
        self._tmp.cleanup()

    def test_08_diagnosis_displays_simple_mode_subject_priority_and_depth_badges(self):
        from src.ui.pages.diagnosis import render_diagnosis_page

        import json

        # 建立 simple 模式科目「經濟學」，不建任何章節或概念，塞入 3 題作答（2 錯 1 對）
        s_econ = self.tax_svc.create_subject("經濟學", taxonomy_depth="simple")["subject"]
        sid = s_econ["subject_id"]

        recs = []
        for idx, is_ok in enumerate([False, False, True], start=1):
            qid = f"q-econ-{idx}"
            rec = {
                "record_id": f"rec-econ-{idx}",
                "session_id": "sess-econ",
                "exam_id": "ex-econ",
                "question_id": qid,
                "question_ref": f"ex-econ::{qid}",
                "subject": "經濟學",
                "subject_id": sid,
                "workspace_id": None,
                "question_type": "選擇題",
                "user_answer": "B" if not is_ok else "A",
                "correct_answer": "A",
                "is_correct": is_ok,
                "grading_status": "correct" if is_ok else "incorrect",
                "timestamp": f"2026-12-10T10:0{idx}:00",
                "metadata": {"subject_id": sid},
            }
            recs.append(rec)
            if not is_ok:
                self.wrong_svc.record_wrong_question(
                    "ex-econ",
                    qid,
                    subject="經濟學",
                    subject_id=sid,
                    last_user_answer="B",
                    question_data={"stem": f"經濟學題 {idx}", "question_type": "選擇題"},
                )
        with open(self.practice_svc.records_file, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "records": recs}, f, ensure_ascii=False)

        view = self.diag_ctrl.build_view()
        # 1) 優先複習卡片正確顯示科目名稱「經濟學」、簡易模式標籤與「科目層級（簡易模式）」，絕不出現空標題
        self.assertIn("經濟學", view["priority_html"])
        self.assertIn("科目層級（簡易模式）", view["priority_html"])
        self.assertIn("分類深度：簡易", view["priority_html"])
        self.assertTrue(view["inspect_choices"])

        # 2) 跨頁跳轉 payload 完整攜帶 subject_id
        first_key = view["selected_item_key"]
        p_target = self.diag_ctrl.prepare_practice_target(view["scope_value"], first_key)
        self.assertTrue(p_target["ok"])
        self.assertEqual(p_target["payload"].get("subject_id"), sid)

        m_target = self.diag_ctrl.prepare_mistakes_target(view["scope_value"], first_key)
        self.assertTrue(m_target["ok"])
        self.assertEqual(m_target["payload"].get("subject_id"), sid)

        sp_target = self.diag_ctrl.prepare_study_plan_target(view["scope_value"], first_key)
        self.assertTrue(sp_target["ok"])
        self.assertEqual(sp_target["payload"].get("subject_id"), sid)

        # 3) 頁面渲染無誤
        with gr.Blocks() as _demo:
            page = render_diagnosis_page(controller=self.diag_ctrl)
            self.assertIsNotNone(page)

    def test_09_study_plan_taxonomy_options_and_creation_respect_depth(self):
        from src.ui.pages.study_plan import SCOPE_GLOBAL_VAL, render_study_plan_page

        # 建立三種不同深度的全域科目 + 一個獨立 Workspace 科目（驗證隔離）
        self.tax_svc.create_subject("簡易科目", taxonomy_depth="simple")
        s_ch = self.tax_svc.create_subject("章節科目", taxonomy_depth="chapter")["subject"]
        ch1 = self.tax_svc.create_chapter(s_ch["subject_id"], "CH1 基礎")["chapter"]
        s_full = self.tax_svc.create_subject("完整科目", taxonomy_depth="full")["subject"]
        fch1 = self.tax_svc.create_chapter(s_full["subject_id"], "CH1 機率")["chapter"]
        fco1 = self.tax_svc.create_concept(
            s_full["subject_id"], "貝氏定理", chapter_id=fch1["chapter_id"]
        )["concept"]

        ws_id = self.ws_svc.create_workspace("讀書資料夾")["workspace"]["workspace_id"]
        s_ws = self.tax_svc.create_subject("工作區科目", workspace_id=ws_id, taxonomy_depth="chapter")["subject"]
        self.tax_svc.create_chapter(s_ws["subject_id"], "WS CH1")

        # 1) simple 模式不顯示章節與概念
        opt_s = self.plan_ctrl.get_taxonomy_options_for_plan(SCOPE_GLOBAL_VAL, "簡易科目")
        self.assertEqual(opt_s["taxonomy_depth"], "simple")
        self.assertFalse(opt_s["show_chapters"])
        self.assertFalse(opt_s["show_concepts"])
        self.assertIn("簡易模式", opt_s["depth_badge_html"])

        # 2) chapter 模式僅顯示章節、不顯示概念
        opt_c = self.plan_ctrl.get_taxonomy_options_for_plan(SCOPE_GLOBAL_VAL, "章節科目")
        self.assertEqual(opt_c["taxonomy_depth"], "chapter")
        self.assertTrue(opt_c["show_chapters"])
        self.assertFalse(opt_c["show_concepts"])
        self.assertEqual([v for _, v in opt_c["chapter_choices"]], [ch1["chapter_id"]])

        # 3) full 模式同時顯示章節與概念
        opt_f = self.plan_ctrl.get_taxonomy_options_for_plan(SCOPE_GLOBAL_VAL, "完整科目")
        self.assertEqual(opt_f["taxonomy_depth"], "full")
        self.assertTrue(opt_f["show_chapters"])
        self.assertTrue(opt_f["show_concepts"])

        # 4) Workspace 隔離：全域看不到工作區科目
        opt_iso = self.plan_ctrl.get_taxonomy_options_for_plan(SCOPE_GLOBAL_VAL, "工作區科目")
        self.assertIsNone(opt_iso["resolved_subject_id"])
        self.assertFalse(opt_iso["show_chapters"])

        # 5) 使用正式分類建立讀書計畫 -> 總覽 HTML 顯示深度標記與正式分類範圍
        v_full = self.plan_ctrl.create_plan_from_ui(
            scope_value=SCOPE_GLOBAL_VAL,
            title="完整模式衝刺",
            subject="完整科目",
            exam_date=None,
            selected_chapters=[],
            custom_chapters_text="",
            daily_minutes=60,
            study_weekdays=[0, 1, 2, 3, 4],
            use_diagnosis=False,
            taxonomy_chapter_ids=[fch1["chapter_id"]],
            taxonomy_concept_ids=[fco1["concept_id"]],
        )
        self.assertIn("已建立讀書計畫", v_full["notice_html"])
        self.assertIn("分類深度：完整", v_full["overview_html"])
        self.assertIn("正式分類範圍", v_full["overview_html"])
        self.assertIn("已綁定正式分類", v_full["task_detail_html"])

        # 6) 簡易模式／未建分類科目仍可零障礙建立讀書計畫
        v_simple = self.plan_ctrl.create_plan_from_ui(
            scope_value=SCOPE_GLOBAL_VAL,
            title="無分類也能建計畫",
            subject="全新未建分類科目",
            exam_date=None,
            selected_chapters=[],
            custom_chapters_text="",
            daily_minutes=45,
            study_weekdays=[0, 1, 2, 3, 4],
            use_diagnosis=False,
        )
        self.assertIn("已建立讀書計畫", v_simple["notice_html"])

        # 7) 頁面渲染無誤
        with gr.Blocks() as _demo:
            page = render_study_plan_page(controller=self.plan_ctrl)
            self.assertIsNotNone(page)

    def test_10_full_app_build_with_shared_taxonomy_wiring(self):
        import app as studyflow_app

        blocks = studyflow_app.build_app()
        self.assertIsInstance(blocks, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
