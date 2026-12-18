# test_chapter_review_ui_stage2b.py
"""StudyFlow AI 學習助教 Stage 2B：個人化章節複習前端整合測試

三階段驗證（100% 隔離於 tempfile.TemporaryDirectory，封鎖所有真實網路呼叫，絕不觸碰正式 data/）：
- 第一階段：UI Controller、Workspace／科目／Taxonomy 深度隔離、六大區塊與來源渲染、XSS 防護、歷史紀錄與兩步軟刪除。
- 第二階段：頁內複習練習生成、已關聯題組載入、作答與自動批改、needs_review 零污染、錯題本與學習診斷連動、submission_id 防重複、API 失敗保留原輸入、ai_unavailable 誠實降級。
- 第三階段：render_ai_assistant_page() 三分頁相容性與 build_app() 共用 JsonAIPracticeRepository 依賴注入驗證。
"""

import copy
import os
import tempfile
import unittest
from unittest.mock import patch

import gradio as gr

from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_question_generator_service import AIQuestionGeneratorService
from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import ChapterReviewService
from src.data.learning_diagnosis_service import LearningDiagnosisService
from src.data.llm_client import LLMClient
from src.data.practice_service import PracticeService
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_service import TaxonomyService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.ai_assistant import AIAssistantController, render_ai_assistant_page
from src.ui.pages.chapter_review_panel import (
    ChapterReviewUIController,
    render_chapter_review_panel,
)
from src.ui.pages.study_notes_panel import (
    CHAPTER_NONE_VAL,
    SCOPE_GLOBAL_VAL,
    SUBJECT_ALL_FILTER_VAL,
    StudyNotesUIController,
)


def _make_fake_review_llm(*, has_key=True, responses=None):
    resp_list = list(responses) if responses is not None else []
    calls = []

    class _FakeLLM:
        call_log = calls

        @classmethod
        def resolve_runtime_config(cls, ai_source="platform", **kwargs):
            return {
                "ai_source": ai_source,
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "has_key": has_key,
                "config_error": None,
            }

        @classmethod
        def sanitize_error_message(cls, msg, secret_key=None, **kwargs):
            return LLMClient.sanitize_error_message(msg, secret_key=secret_key)

        @classmethod
        def generate_json(cls, prompt, **kwargs):
            calls.append({"prompt": prompt, "kwargs": kwargs})
            idx = len(calls) - 1
            if idx < len(resp_list):
                item = resp_list[idx]
                if isinstance(item, Exception):
                    raise item
                return item
            return {
                "chapter_learning_structure": {
                    "overview": "本章節聚焦條件機率與貝氏定理。<script>alert('xss')</script>",
                    "source_unit_ids": ["U1", "U3"],
                    "learning_sequence": [
                        {"topic": "條件機率定義", "summary": "樣本空間縮小為條件事件 B", "source_unit_ids": ["U1"]},
                    ],
                    "concept_relationships": [
                        {
                            "from_concept": "條件機率",
                            "to_concept": "貝氏定理",
                            "relationship": "由條件機率與全機率法則推導事後機率",
                            "source_unit_ids": ["U1"],
                        }
                    ],
                },
                "core_concepts": [
                    {
                        "term": "條件機率",
                        "definition": "P(A|B) = P(A∩B) / P(B)，要求 P(B) > 0。",
                        "key_understanding": "以事件 B 作為新的樣本空間。",
                        "source_unit_ids": ["U1"],
                    },
                    {
                        "term": "未驗證補充項目",
                        "definition": "故意帶虛構 unit id 測試 unverified 警示",
                        "key_understanding": "必須被標示為來源未確認",
                        "source_unit_ids": ["U999"],
                    },
                ],
                "important_formulas_and_calculations": [
                    {
                        "formula": "P(A|B) = P(A∩B) / P(B)",
                        "symbol_notes": "P(B) > 0",
                        "applicability": "已知事件 B 發生",
                        "calculation_example": "0.20 / 0.50 = 0.40",
                        "source_unit_ids": ["U1"],
                    }
                ],
                "common_misconceptions": [
                    {
                        "similar_concepts": "互斥事件 vs 獨立事件",
                        "difference": "互斥表示交集為空；獨立表示發生互不影響",
                        "common_error": "誤把互斥當成獨立",
                        "overlooked_conditions": "忽略 P(B) > 0",
                        "source_unit_ids": ["U1"],
                    }
                ],
                "examples_and_applications": [
                    {
                        "title": "篩檢陽性率表格範例",
                        "scenario": "依據 DOCX 表格估算事後患病機率",
                        "connection_to_concept": "貝氏定理應用",
                        "source_unit_ids": ["U3"],
                    }
                ],
                "weakness_guidance": [
                    {
                        "topic": "貝氏定理分母拆解",
                        "reason": "錯題易漏算假陽性分支",
                        "suggested_action": "先畫樹狀圖列齊兩條分支",
                        "source_unit_ids": ["U1"],
                    }
                ],
            }

    return _FakeLLM


def _make_fake_practice_llm(*, has_key=True):
    valid_q_payload = {
        "questions": [
            {
                "question_type": "選擇題",
                "difficulty": "中等",
                "stem": "若 P(A∩B) = 0.20 且 P(B) = 0.50，試求條件機率 P(A|B)？",
                "options": ["A) 0.10", "B) 0.40", "C) 0.50", "D) 0.70"],
                "correct_answer": "B",
                "answer_format": "mcq_option",
                "solution_steps": ["P(A|B) = P(A∩B) / P(B) = 0.20 / 0.50 = 0.40"],
                "explanation": "依據第 12 頁條件機率公式可得 0.40，故選 B。",
                "grading_rubric": {
                    "key_points": ["套用條件機率公式"],
                    "common_mistakes": ["誤將交集與條件機率相乘"],
                    "acceptable_variants": ["B"],
                },
                "concepts": ["條件機率"],
                "material_citations": [
                    {
                        "material_id": "mat-pdf-stat",
                        "page": 12,
                        "section_index": None,
                        "excerpt": "條件機率定義：P(A|B) = P(A∩B) / P(B)",
                    }
                ],
            }
        ]
    }

    class _PracticeLLM:
        @classmethod
        def resolve_runtime_config(cls, ai_source="platform", **kwargs):
            return {
                "ai_source": ai_source,
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "has_key": has_key,
                "config_error": None,
            }

        @classmethod
        def sanitize_error_message(cls, msg, **kwargs):
            return LLMClient.sanitize_error_message(msg)

        @classmethod
        def generate_json(cls, prompt, **kwargs):
            if "<QUESTION_TO_SOLVE>" in prompt:
                return {
                    "solvable": True,
                    "unique_answer": True,
                    "independent_answer": "B",
                    "verification_expression": "0.20 / 0.50",
                    "ambiguity_notes": "",
                }
            return copy.deepcopy(valid_q_payload)

    return _PracticeLLM


class TestChapterReviewUIStage2B(unittest.TestCase):
    """Stage 2B 章節複習完整前端整合測試（三階段共 9 項）"""

    def setUp(self):
        self._net_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("測試期間嚴禁發出任何真實網路呼叫"),
        )
        self._net_patcher.start()

        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

        self.ws_repo = JsonWorkspaceRepository(os.path.join(self.root, "workspaces"))
        self.ws_service = WorkspaceService(repository=self.ws_repo)

        self.tax_repo = JsonTaxonomyRepository(os.path.join(self.root, "taxonomy"))
        self.tax_service = TaxonomyService(repository=self.tax_repo)

        self.wrong_service = WrongQuestionService(
            storage_file=os.path.join(self.root, "wrong_questions.json"),
            taxonomy_service=self.tax_service,
        )
        self.ai_practice_repo = JsonAIPracticeRepository(os.path.join(self.root, "ai_practice"))
        self.grading_service = AIGradingService()
        self.practice_service = PracticeService(
            answers_file=os.path.join(self.root, "question_answers.json"),
            records_file=os.path.join(self.root, "practice_records.json"),
            wrong_question_service=self.wrong_service,
            ai_practice_repository=self.ai_practice_repo,
            ai_grading_service=self.grading_service,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            exams_loader=lambda: [],
            questions_loader=lambda _eid: [],
        )
        self.diagnosis_service = LearningDiagnosisService(
            practice_service=self.practice_service,
            wrong_question_service=self.wrong_service,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: self.materials,
        )
        self.note_repo = JsonStudyNoteRepository(os.path.join(self.root, "study_notes"))
        self.review_repo = JsonChapterReviewRepository(os.path.join(self.root, "chapter_reviews"))

        # 建立科目：full 深度（統計學）與 simple 深度（線性代數）
        self.subj_stat = self.tax_service.create_subject(
            "統計學", workspace_id=None, taxonomy_depth="full"
        )["subject"]
        self.chap_prob = self.tax_service.create_chapter(
            self.subj_stat["subject_id"], "第4章 條件機率與貝氏定理"
        )["chapter"]
        self.subj_la = self.tax_service.create_subject(
            "線性代數", workspace_id=None, taxonomy_depth="simple"
        )["subject"]

        # 教材資料（PDF 真實頁碼 12, 25 + DOCX 段落/表格 + 另一個科目）
        self.materials = [
            {
                "material_id": "mat-pdf-stat",
                "title": "統計學第四章講義.pdf",
                "file_type": "pdf",
                "subject": "統計學",
                "chapter": "第4章 條件機率與貝氏定理",
                "taxonomy": {
                    "subject_id": self.subj_stat["subject_id"],
                    "subject_name": "統計學",
                    "chapter_id": self.chap_prob["chapter_id"],
                    "chapter_name": "第4章 條件機率與貝氏定理",
                },
            },
            {
                "material_id": "mat-docx-stat",
                "title": "貝氏定理表格補充.docx",
                "file_type": "docx",
                "subject": "統計學",
                "chapter": "第4章 條件機率與貝氏定理",
                "taxonomy": {
                    "subject_id": self.subj_stat["subject_id"],
                    "subject_name": "統計學",
                    "chapter_id": self.chap_prob["chapter_id"],
                    "chapter_name": "第4章 條件機率與貝氏定理",
                },
            },
            {
                "material_id": "mat-pdf-la",
                "title": "線性代數向量空間.pdf",
                "file_type": "pdf",
                "subject": "線性代數",
                "taxonomy": {
                    "subject_id": self.subj_la["subject_id"],
                    "subject_name": "線性代數",
                },
            },
        ]
        self.contents = {
            "mat-pdf-stat": {
                "material_id": "mat-pdf-stat",
                "file_type": "pdf",
                "pages": [
                    {
                        "page": 12,
                        "text": "條件機率定義：P(A|B) = P(A∩B) / P(B)，要求 P(B) > 0。不可混淆互斥與獨立事件。",
                    },
                    {
                        "page": 25,
                        "text": "貝氏定理：P(A|B) = P(B|A)P(A) / P(B)。常見錯誤是漏算分母的假陽性分支。",
                    },
                ],
            },
            "mat-docx-stat": {
                "material_id": "mat-docx-stat",
                "file_type": "docx",
                "sections": [
                    {
                        "type": "table",
                        "index": 4,
                        "rows": [["事件", "事前機率", "陽性條件機率"], ["患病 A", "0.01", "0.95"]],
                    }
                ],
            },
            "mat-pdf-la": {
                "material_id": "mat-pdf-la",
                "file_type": "pdf",
                "pages": [{"page": 8, "text": "向量空間定義：需滿足加法與純量乘法封閉性。"}],
            },
        }

    def tearDown(self):
        self._net_patcher.stop()
        self._tmp.cleanup()

    def _build_stack(self, *, review_llm=None, practice_llm=None, max_units_per_batch=8):
        note_svc = StudyNoteService(
            repository=self.note_repo,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: self.materials,
            content_loader=lambda mid: self.contents.get(mid),
            llm_client=_make_fake_review_llm(has_key=False),
        )
        gen_svc = AIQuestionGeneratorService(
            repository=self.ai_practice_repo,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: self.materials,
            material_content_loader=lambda mid: self.contents.get(mid),
            exams_loader=lambda: [],
            questions_loader=lambda _eid: [],
            llm_client=practice_llm or _make_fake_practice_llm(has_key=True),
        )
        review_svc = ChapterReviewService(
            repository=self.review_repo,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            study_note_service=note_svc,
            wrong_question_service=self.wrong_service,
            practice_service=self.practice_service,
            diagnosis_service=self.diagnosis_service,
            ai_question_generator_service=gen_svc,
            materials_loader=lambda: self.materials,
            content_loader=lambda mid: self.contents.get(mid),
            llm_client=review_llm or _make_fake_review_llm(has_key=True),
            max_units_per_batch=max_units_per_batch,
        )
        ctrl = ChapterReviewUIController(
            chapter_review_service=review_svc,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            ai_practice_repository=self.ai_practice_repo,
            materials_loader=lambda: self.materials,
        )
        return ctrl, review_svc, note_svc

    # ==================== 第一階段：UI Controller、隔離、六大區塊、歷史與軟刪除 ====================

    def test_01_scope_subject_taxonomy_depth_and_workspace_isolation(self):
        ws_a = self.ws_service.create_workspace("統計課程工作區")["workspace"]["workspace_id"]
        ws_b = self.ws_service.create_workspace("線代空工作區")["workspace"]["workspace_id"]
        self.ws_service.add_material_to_workspace(
            ws_a, "mat-pdf-stat", material_exists_validator=lambda mid: mid in self.contents
        )

        ctrl, _, _ = self._build_stack()

        # 1. full 深度科目顯示正式章節下拉；simple 深度不強制顯示章節下拉
        opts_full = ctrl.get_generation_form_options(SCOPE_GLOBAL_VAL, "統計學")
        self.assertEqual(opts_full["taxonomy_depth"], "full")
        self.assertTrue(opts_full["show_chapter_selector"])
        self.assertIn(self.chap_prob["chapter_id"], {v for _, v in opts_full["chapter_choices"]})

        opts_simple = ctrl.get_generation_form_options(SCOPE_GLOBAL_VAL, "線性代數")
        self.assertEqual(opts_simple["taxonomy_depth"], "simple")
        self.assertFalse(opts_simple["show_chapter_selector"])
        self.assertEqual([v for _, v in opts_simple["material_choices"]], ["mat-pdf-la"])

        # 2. Workspace A 僅能看到已關聯之 mat-pdf-stat，看不到 mat-docx-stat 或 mat-pdf-la
        opts_ws_a = ctrl.get_generation_form_options(ws_a, "統計學")
        self.assertEqual([v for _, v in opts_ws_a["material_choices"]], ["mat-pdf-stat"])

        # 3. 切換到空 Workspace B 時，清空舊教材選擇、舊複習選擇與舊練習狀態
        gen_view = ctrl.handle_generate_review(
            scope_value=ws_a,
            gen_subject="統計學",
            chapter_id_val=CHAPTER_NONE_VAL,
            selected_material_ids=["mat-pdf-stat"],
        )
        self.assertTrue(gen_view["has_active_review"])

        switched = ctrl.handle_scope_change(ws_b)
        self.assertTrue(switched["clear_material_selection"])
        self.assertFalse(switched["has_active_review"])
        self.assertIsNone(switched["selected_review_id"])
        self.assertEqual(switched["practice_view"]["practice_state"]["questions"], [])
        self.assertEqual(switched["form"]["material_choices"], [])

    def test_02_generate_review_six_sections_sources_xss_and_personalization(self):
        ctrl, _, note_svc = self._build_stack()

        # 預先建立同章節既有筆記與個人錯題
        saved_note = note_svc.generate_and_save_note(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat"],
            title="第四章課堂筆記",
        )
        self.wrong_service.record_wrong_question(
            "ex-stat-1",
            "q-1",
            subject="統計學",
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            chapter_name="第4章 條件機率與貝氏定理",
            topic="貝氏定理",
            question_data={"stem": "求篩檢陽性患病機率"},
            mistake_reason="漏算假陽性分支",
        )

        view = ctrl.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            chapter_id_val=self.chap_prob["chapter_id"],
            selected_material_ids=["mat-pdf-stat", "mat-docx-stat"],
            include_saved_notes=True,
        )
        self.assertTrue(view["has_active_review"])
        header = view["header_html"]
        sections = view["sections_html"]

        # 驗證 6 大區塊全數呈現
        for idx in range(1, 7):
            self.assertIn(f'data-section-no="{idx}"', sections)
        self.assertIn("章節學習架構", sections)
        self.assertIn("核心觀念整理", sections)
        self.assertIn("重要公式與計算", sections)
        self.assertIn("容易混淆的觀念", sections)
        self.assertIn("範例與應用", sections)
        self.assertIn("個人弱點加強", sections)

        # 驗證 PDF 真實頁碼 12、DOCX 表格 #4（非頁碼）、未驗證警示、既有筆記參考與個人化模式
        self.assertIn("第 12 頁", sections)
        self.assertIn("表格 #4", sections)
        self.assertIn('data-citation-status="unverified"', sections)
        self.assertIn("來源未確認", sections)
        self.assertIn("第四章課堂筆記", header)
        self.assertIn('data-personalization-mode="personalized"', sections)
        self.assertIn("漏算假陽性分支", sections)

        # 驗證 XSS 已安全跳脫
        self.assertNotIn("<script>alert('xss')</script>", sections)
        self.assertIn("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;", sections)

        # 原筆記完好無缺
        self.assertEqual(note_svc.get_note(saved_note["note_id"])["note"]["current_version"], 1)

    def test_03_general_review_never_claims_mastery_and_partial_failure_honest(self):
        # 放入 3 筆全對作答 + 1 筆 needs_review（絕不假稱精熟，needs_review 明確標為待複核不計入）
        doc = self.practice_service._load_records_doc()
        for i in range(3):
            doc["records"].append({
                "record_id": f"rec-ok-{i}",
                "exam_id": "ai_set_g1",
                "question_id": f"q-{i}",
                "question_ref": f"ai_set_g1::q-{i}",
                "question_source": "ai_generated",
                "practice_mode": "ai_practice",
                "grading_mode": "auto_graded",
                "status": "graded",
                "subject": "統計學",
                "subject_id": self.subj_stat["subject_id"],
                "chapter_id": self.chap_prob["chapter_id"],
                "is_correct": True,
                "workspace_id": None,
            })
        doc["records"].append({
            "record_id": "rec-nr-0",
            "exam_id": "ai_set_g1",
            "question_id": "q-nr",
            "question_ref": "ai_set_g1::q-nr",
            "question_source": "ai_generated",
            "practice_mode": "ai_practice",
            "grading_mode": "needs_review",
            "status": "needs_review",
            "subject": "統計學",
            "subject_id": self.subj_stat["subject_id"],
            "chapter_id": self.chap_prob["chapter_id"],
            "is_correct": None,
            "workspace_id": None,
        })
        self.practice_service._save_records_doc(doc)

        # 第 2 批模擬含 Bearer Token 之 API 錯誤 -> 驗證部分失敗與密鑰遮罩
        partial_llm = _make_fake_review_llm(
            responses=[
                {"chapter_learning_structure": {"overview": "第一批正常", "source_unit_ids": ["U1"]}},
                RuntimeError("Bearer sk-ui-secret-9999999999 timeout"),
            ]
        )
        ctrl, _, _ = self._build_stack(review_llm=partial_llm, max_units_per_batch=1)
        view = ctrl.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            chapter_id_val=self.chap_prob["chapter_id"],
            selected_material_ids=["mat-pdf-stat"],
        )
        self.assertIn('data-generation-mode="cloud_ai_partial"', view["header_html"])
        self.assertIn("第 2 批", view["header_html"])
        self.assertNotIn("sk-ui-secret-9999999999", view["header_html"])

        self.assertIn('data-personalization-mode="general_review"', view["sections_html"])
        self.assertIn('data-learning-data-status="no_wrong_but_not_mastered"', view["sections_html"])
        self.assertIn("不會僅因無錯題", view["sections_html"])
        self.assertIn("不納入正確率與錯題", view["sections_html"])

    def test_04_history_switch_filter_and_two_step_soft_delete(self):
        ctrl, _, note_svc = self._build_stack(review_llm=_make_fake_review_llm(has_key=False))
        saved_note = note_svc.generate_and_save_note(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat"],
        )
        mats_before = copy.deepcopy(self.materials)

        v1 = ctrl.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            chapter_id_val=self.chap_prob["chapter_id"],
            selected_material_ids=["mat-pdf-stat"],
            custom_title="統計第四章複習",
        )
        rid1 = v1["selected_review_id"]
        v2 = ctrl.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="線性代數",
            chapter_id_val=CHAPTER_NONE_VAL,
            selected_material_ids=["mat-pdf-la"],
            custom_title="線性代數向量空間複習",
        )
        rid2 = v2["selected_review_id"]
        self.assertEqual(len(v2["review_list_choices"]), 2)

        # 依科目篩選僅顯示統計學
        filtered = ctrl.build_panel_view(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            filter_subject="統計學",
        )
        self.assertEqual([v for _, v in filtered["review_list_choices"]], [rid1])

        # 兩步確認軟刪除 rid2
        req_del = ctrl.handle_request_delete(scope_value=SCOPE_GLOBAL_VAL, review_id=rid2)
        self.assertTrue(req_del["ok"])
        self.assertEqual(req_del["pending_delete_id"], rid2)

        after_del = ctrl.handle_confirm_delete(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            filter_subject=SUBJECT_ALL_FILTER_VAL,
            pending_delete_id=req_del["pending_delete_id"],
        )
        self.assertEqual([v for _, v in after_del["review_list_choices"]], [rid1])
        # 原教材與筆記完好保留
        self.assertEqual(self.materials, mats_before)
        self.assertEqual(note_svc.get_note(saved_note["note_id"])["note"]["status"], "active")

    # ==================== 第二階段：頁內複習練習、批改、防重複、錯誤保留與降級 ====================

    def test_05_inpage_practice_generate_answer_wrong_syncs_wrong_book_and_diagnosis(self):
        ctrl, _, _ = self._build_stack()
        rev_view = ctrl.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            chapter_id_val=self.chap_prob["chapter_id"],
            selected_material_ids=["mat-pdf-stat"],
        )
        rid = rev_view["selected_review_id"]

        pv = ctrl.handle_generate_practice(
            scope_value=SCOPE_GLOBAL_VAL,
            review_id=rid,
            count=1,
            difficulty="中等",
            question_types=["選擇題"],
        )
        self.assertTrue(pv["practice_controls_visible"])
        self.assertTrue(pv["mcq_visible"])
        self.assertEqual(len(pv["linked_sets_choices"]), 1)

        # 提交錯誤答案（A，正確為 B）-> 驗證批改卡片、錯題管理與學習診斷全鏈同步
        sub_pv = ctrl.handle_submit_practice_answer(
            scope_value=SCOPE_GLOBAL_VAL,
            practice_state=pv["practice_state"],
            mcq_choice="A) 0.10",
        )
        self.assertIn('data-is-correct="false"', sub_pv["grading_feedback_html"])
        self.assertIn("已自動加入「錯題管理」", sub_pv["grading_feedback_html"])

        recs = self.practice_service.list_practice_records(
            subject_id=self.subj_stat["subject_id"], chapter_id=self.chap_prob["chapter_id"], global_only=True
        )
        wrongs = self.wrong_service.list_wrong_questions(
            subject_id=self.subj_stat["subject_id"], chapter_id=self.chap_prob["chapter_id"], global_only=True
        )
        diag = self.diagnosis_service.diagnose(subject_id=self.subj_stat["subject_id"], global_only=True)
        self.assertEqual(len(recs), 1)
        self.assertEqual(len(wrongs), 1)
        self.assertEqual(diag["overview"]["completed_graded_count"], 1)
        self.assertEqual(diag["overview"]["wrong_book_total"], 1)

    def test_06_duplicate_submission_prevented_by_submission_id(self):
        ctrl, _, _ = self._build_stack()
        rev_view = ctrl.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            chapter_id_val=self.chap_prob["chapter_id"],
            selected_material_ids=["mat-pdf-stat"],
        )
        pv = ctrl.handle_generate_practice(
            scope_value=SCOPE_GLOBAL_VAL,
            review_id=rev_view["selected_review_id"],
            count=1,
            difficulty="中等",
            question_types=["選擇題"],
        )
        first = ctrl.handle_submit_practice_answer(
            scope_value=SCOPE_GLOBAL_VAL,
            practice_state=pv["practice_state"],
            mcq_choice="B) 0.40",
        )
        # 相同 submission_id 再次連點提交 -> 不得重複寫入第二筆紀錄
        second = ctrl.handle_submit_practice_answer(
            scope_value=SCOPE_GLOBAL_VAL,
            practice_state=first["practice_state"],
            mcq_choice="B) 0.40",
        )
        self.assertIn("相同提交編號", second["grading_feedback_html"])
        recs = self.practice_service.list_practice_records(
            subject_id=self.subj_stat["subject_id"], global_only=True
        )
        self.assertEqual(len(recs), 1)

    def test_07_needs_review_isolated_and_api_error_preserves_user_input(self):
        ctrl, review_svc, _ = self._build_stack()
        rev_view = ctrl.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            chapter_id_val=self.chap_prob["chapter_id"],
            selected_material_ids=["mat-pdf-stat"],
        )
        rid = rev_view["selected_review_id"]

        # 建立一題簡答練習狀態驗證 API 錯誤保留原輸入 + needs_review 零污染呈現
        manual_state = {
            "review_id": rid,
            "ai_set_id": "aiset-sim-01",
            "questions": [
                {
                    "ai_question_id": "aq-short-1",
                    "question_type": "簡答題",
                    "difficulty": "中等",
                    "stem": "請解釋為何條件機率要求 P(B) > 0。",
                    "concepts": ["條件機率"],
                }
            ],
            "current_idx": 0,
            "submission_tokens": {"aq-short-1": "sub-test-err-1"},
            "answers_by_qid": {},
            "results_by_qid": {},
            "unavailable_html": "",
        }

        # A. 模擬批改 API 拋出例外 -> 必須保留使用者已輸入文字，且不可誤判答錯或寫入錯題
        with patch.object(
            review_svc,
            "submit_review_practice_answer",
            side_effect=RuntimeError("Bearer sk-hidden-999 upstream timeout"),
        ):
            err_pv = ctrl.handle_submit_practice_answer(
                scope_value=SCOPE_GLOBAL_VAL,
                practice_state=manual_state,
                text_answer="因為事件 B 成為新的樣本空間，分母不能為 0。",
            )
        self.assertEqual(err_pv["text_value"], "因為事件 B 成為新的樣本空間，分母不能為 0。")
        self.assertEqual(err_pv["grading_feedback_html"], "")
        self.assertIn("已為您保留原答案", err_pv["practice_notice_html"])
        self.assertNotIn("sk-hidden-999", err_pv["practice_notice_html"])
        self.assertEqual(len(self.wrong_service.list_wrong_questions(global_only=True)), 0)

        # B. 模擬批改回傳 needs_review -> 明確標示待複核，絕不顯示答錯或寫入錯題
        with patch.object(
            review_svc,
            "submit_review_practice_answer",
            return_value={
                "record": {"status": "needs_review", "is_correct": None, "score": None, "max_score": 1.0},
                "grading_result": {
                    "status": "needs_review",
                    "needs_review_reason": "平台雲端 AI 批改暫時不可用，無法自動判定簡答題。",
                },
                "wrong_question": None,
                "duplicate_submission": False,
            },
        ):
            nr_pv = ctrl.handle_submit_practice_answer(
                scope_value=SCOPE_GLOBAL_VAL,
                practice_state=err_pv["practice_state"],
                text_answer="因為事件 B 成為新的樣本空間，分母不能為 0。",
            )
        self.assertIn('data-grading-status="needs_review"', nr_pv["grading_feedback_html"])
        self.assertIn("不計入正確率，也不寫入錯題管理", nr_pv["grading_feedback_html"])
        self.assertEqual(len(self.wrong_service.list_wrong_questions(global_only=True)), 0)

    def test_08_ai_unavailable_honest_fallback_and_review_switch_resets_practice(self):
        # 加入一筆錯題確認 ai_unavailable 誠實附帶既有錯題指引
        self.wrong_service.record_wrong_question(
            "ex-1",
            "q-1",
            subject="統計學",
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            topic="貝氏定理",
            question_data={"stem": "貝氏定理求陽性患病機率"},
        )
        ctrl_no_key, _, _ = self._build_stack(practice_llm=_make_fake_practice_llm(has_key=False))
        v1 = ctrl_no_key.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="統計學",
            chapter_id_val=self.chap_prob["chapter_id"],
            selected_material_ids=["mat-pdf-stat"],
        )
        rid1 = v1["selected_review_id"]
        unavail = ctrl_no_key.handle_generate_practice(
            scope_value=SCOPE_GLOBAL_VAL,
            review_id=rid1,
            count=2,
        )
        self.assertFalse(unavail["practice_controls_visible"])
        self.assertEqual(unavail["practice_state"]["questions"], [])
        self.assertIn('data-practice-status="ai_unavailable"', unavail["practice_question_html"])
        self.assertIn("貝氏定理求陽性患病機率", unavail["practice_question_html"])

        # 改用有 Key 控制器產生題組，並驗證載入歷史題組與切換複習報告自動重置練習狀態
        ctrl_ok, _, _ = self._build_stack(practice_llm=_make_fake_practice_llm(has_key=True))
        gen_pv = ctrl_ok.handle_generate_practice(
            scope_value=SCOPE_GLOBAL_VAL,
            review_id=rid1,
            count=1,
            difficulty="中等",
            question_types=["選擇題"],
        )
        ai_set_id = gen_pv["practice_state"]["ai_set_id"]
        loaded_pv = ctrl_ok.handle_load_linked_practice_set(
            scope_value=SCOPE_GLOBAL_VAL,
            review_id=rid1,
            ai_set_id=ai_set_id,
        )
        self.assertEqual(len(loaded_pv["practice_state"]["questions"]), 1)

        v2 = ctrl_ok.handle_generate_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="線性代數",
            chapter_id_val=CHAPTER_NONE_VAL,
            selected_material_ids=["mat-pdf-la"],
        )
        switched = ctrl_ok.handle_select_review(
            scope_value=SCOPE_GLOBAL_VAL,
            gen_subject="線性代數",
            filter_subject=SUBJECT_ALL_FILTER_VAL,
            selected_review_id=v2["selected_review_id"],
        )
        self.assertEqual(switched["practice_view"]["practice_state"]["review_id"], v2["selected_review_id"])
        self.assertEqual(switched["practice_view"]["practice_state"]["questions"], [])

    # ==================== 第三階段：三分頁相容性與 build_app() 依賴注入 ====================

    def test_09_render_ai_assistant_page_and_build_app_three_tabs_and_shared_repo(self):
        ctrl, _, note_svc = self._build_stack()
        notes_ctrl = StudyNotesUIController(
            study_note_service=note_svc,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: self.materials,
        )

        # 1. render_ai_assistant_page 具備三個 Tab（含新增「個人化章節複習」）
        with gr.Blocks() as demo:
            render_ai_assistant_page(
                app_blocks=demo,
                study_note_controller=notes_ctrl,
                chapter_review_controller=ctrl,
            )
            tab_labels = [
                getattr(b, "label", "")
                for b in demo.blocks.values()
                if b.__class__.__name__ == "Tab"
            ]
        self.assertIn("AI 智能問答與對話", tab_labels)
        self.assertIn("教材重點整理與筆記", tab_labels)
        self.assertIn("個人化章節複習", tab_labels)

        # 2. 驗證 app.build_app() 在隔離路徑下可完整建置且共用同一 JsonAIPracticeRepository
        iso = os.path.join(self.root, "app_iso")
        created_repos = []
        orig_repo_cls = JsonAIPracticeRepository

        def _tracking_repo(*args, **kwargs):
            kwargs.setdefault("storage_dir", os.path.join(iso, "ai_practice"))
            inst = orig_repo_cls(*args, **kwargs)
            created_repos.append(inst)
            return inst

        with patch("app.JsonAIPracticeRepository", side_effect=_tracking_repo), \
             patch("src.data.conversation_repository.CONVERSATION_STORAGE_DIR", os.path.join(iso, "convs")), \
             patch("src.data.workspace_repository.DEFAULT_WORKSPACE_STORAGE_DIR", os.path.join(iso, "ws")), \
             patch("src.data.taxonomy_repository.DEFAULT_TAXONOMY_STORAGE_DIR", os.path.join(iso, "tax")), \
             patch("src.data.teacher_style_repository.DEFAULT_TEACHER_STYLES_DIR", os.path.join(iso, "ts")), \
             patch("src.data.study_plan_repository.STUDY_PLANS_DIR", os.path.join(iso, "sp")), \
             patch("src.data.study_note_repository.DEFAULT_STUDY_NOTES_DIR", os.path.join(iso, "sn")), \
             patch("src.data.chapter_review_repository.DEFAULT_CHAPTER_REVIEWS_DIR", os.path.join(iso, "cr")), \
             patch("src.data.wrong_question_service.WRONG_QUESTIONS_FILE", os.path.join(iso, "wq.json")), \
             patch("src.data.practice_service.QUESTION_ANSWERS_FILE", os.path.join(iso, "qa.json")), \
             patch("src.data.practice_service.PRACTICE_RECORDS_FILE", os.path.join(iso, "pr.json")):
            import app as studyflow_app
            built = studyflow_app.build_app()
            app_tabs = [
                getattr(b, "label", "")
                for b in built.blocks.values()
                if b.__class__.__name__ == "Tab"
            ]
        self.assertIn("AI 智能問答與對話", app_tabs)
        self.assertIn("教材重點整理與筆記", app_tabs)
        self.assertIn("個人化章節複習", app_tabs)
        # 驗證 app.py 僅建立單一共用 JsonAIPracticeRepository 實例（供 PracticeService / AIQuestionGeneratorService / ChapterReviewUIController 共用）
        self.assertEqual(len(created_repos), 1)


if __name__ == "__main__":
    unittest.main()
