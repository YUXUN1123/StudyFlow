# test_ai_practice_ui.py
"""StudyFlow Step 5A UI 測試：AI 個人化練習整合介面、Workspace 隔離與 needs_review 零污染呈現

全部使用 Mock LLM 與 tempfile.mkdtemp() 隔離目錄，並封鎖 urllib.request.urlopen 確保 0 次真實雲端 API 呼叫，
絕不觸碰正式 data/ 目錄。完整覆蓋 Step 5A 全部 12 項必測場景。
"""

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import app as studyflow_app
from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_models import (
    build_ai_practice_question,
    build_ai_practice_set_bundle,
    build_material_citation,
)
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_question_generator_service import AIQuestionGeneratorService
from src.data.llm_client import LLMClient
from src.data.practice_service import PracticeService
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.data.teacher_style_service import TeacherStyleService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.practice import (
    AI_AUTO_OPTION,
    AI_NO_STYLE_VALUE,
    AI_SCOPE_GLOBAL_VALUE,
    AI_SOURCE_PERSONAL_LABEL,
    AI_SOURCE_PLATFORM_LABEL,
    MODE_AI_LABEL,
    MODE_EXAM_LABEL,
    MODE_WRONG_LABEL,
    PracticeController,
    compute_session_summary,
    render_practice_page,
)


def _sample_materials_and_contents():
    materials = [
        {
            "material_id": "mat-stat-01",
            "title": "機率與統計講義.pdf",
            "original_filename": "機率與統計講義.pdf",
            "file_type": "pdf",
            "subject": "統計學",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-ds-01",
            "title": "資料結構導論.pdf",
            "original_filename": "資料結構導論.pdf",
            "file_type": "pdf",
            "subject": "資料結構",
            "parse_status": "已解析",
        },
    ]
    contents = {
        "mat-stat-01": {
            "pages": [
                {
                    "page": 34,
                    "text": (
                        "條件機率 (Conditional Probability) 定義：\n"
                        "已知事件 B 發生且 P(B) > 0 時，事件 A 的條件機率為 P(A|B) = P(A ∩ B) / P(B)。\n"
                        "一般乘法法則 (General Multiplication Rule)：P(A ∩ B) = P(A|B) * P(B)。\n"
                        "若事件 A 與 B 獨立 (Independent)，則 P(A ∩ B) = P(A)P(B)；"
                        "若兩正機率事件互斥 (Mutually Exclusive)，則 P(A ∩ B) = 0，故兩者不可能獨立。"
                    ),
                }
            ]
        },
        "mat-ds-01": {
            "pages": [
                {
                    "page": 12,
                    "text": (
                        "堆疊 (Stack) 是一種後進先出 (LIFO, Last-In First-Out) 的線性資料結構。\n"
                        "基本操作包含 push (推入頂端) 與 pop (彈出頂端)，時間複雜度皆為 O(1)。"
                    ),
                }
            ]
        },
    }
    return materials, contents


def _make_four_type_ai_bundle(
    *,
    set_id: str,
    subject: str = "統計學",
    workspace_id=None,
):
    cit = build_material_citation({
        "material_id": "mat-stat-01",
        "material_title": "機率與統計講義.pdf",
        "file_type": "pdf",
        "page": 34,
        "excerpt": "條件機率定義 P(A|B) = P(A∩B)/P(B)。",
    })
    qs = [
        build_ai_practice_question({
            "ai_question_id": f"{set_id}-q1-mcq",
            "set_id": set_id,
            "index": 1,
            "subject": subject,
            "workspace_id": workspace_id,
            "question_type": "選擇題",
            "difficulty": "基礎",
            "stem": "某工廠產品通過品檢事件為 A，來自甲產線事件為 B。已知 P(B)=0.30 且 P(A|B)=0.80，求 P(A ∩ B) 為何？",
            "options": ["A) 0.24", "B) 0.30", "C) 0.80", "D) 0.50"],
            "correct_answer": "A",
            "answer_format": "mcq_option",
            "solution_steps": ["步驟 1：套用一般乘法法則 P(A∩B)=P(A|B)*P(B)=0.80*0.30=0.24"],
            "explanation": "依一般乘法法則，交集機率為條件機率乘以條件事件機率。",
            "grading_rubric": {
                "key_points": ["套用一般乘法法則"],
                "common_mistakes": ["直接回答 0.80"],
                "acceptable_variants": ["A"],
            },
            "concepts": ["條件機率", "一般乘法法則"],
            "material_citations": [cit],
        }),
        build_ai_practice_question({
            "ai_question_id": f"{set_id}-q2-tf",
            "set_id": set_id,
            "index": 2,
            "subject": subject,
            "workspace_id": workspace_id,
            "question_type": "是非題",
            "difficulty": "基礎",
            "stem": "若兩個正機率事件 A 與 B 互斥，則兩事件必定同時為統計獨立事件。",
            "options": [],
            "correct_answer": "False",
            "answer_format": "boolean",
            "solution_steps": ["正機率互斥事件 P(A∩B)=0 ≠ P(A)P(B)，故不獨立。"],
            "explanation": "互斥事件代表交集機率為 0，當兩事件機率皆大於 0 時不可能獨立。",
            "grading_rubric": {
                "key_points": ["區分互斥與獨立"],
                "common_mistakes": ["混淆互斥與獨立"],
                "acceptable_variants": ["False", "錯"],
            },
            "concepts": ["獨立事件", "互斥事件"],
            "material_citations": [cit],
        }),
        build_ai_practice_question({
            "ai_question_id": f"{set_id}-q3-calc",
            "set_id": set_id,
            "index": 3,
            "subject": subject,
            "workspace_id": workspace_id,
            "question_type": "計算題",
            "difficulty": "中等",
            "stem": "某農場系統出現水壓異常之機率 P(H)=0.20；在水壓異常下閥門故障機率 P(F|H)=0.60。求水壓異常且閥門未故障之機率 P(F^c ∩ H)。",
            "options": [],
            "correct_answer": "0.08",
            "answer_format": "numeric",
            "numeric_tolerance": 0.005,
            "solution_steps": [
                "步驟 1：P(F^c|H) = 1 - 0.60 = 0.40",
                "步驟 2：P(F^c ∩ H) = 0.40 * 0.20 = 0.08",
            ],
            "explanation": "先求條件補事件機率 0.40，再乘以 P(H)=0.20 得 0.08。",
            "grading_rubric": {
                "key_points": ["求條件補事件機率 0.40", "乘以 P(H)=0.20 得 0.08"],
                "common_mistakes": ["忘記乘以 P(H)=0.20"],
                "acceptable_variants": ["8%", "2/25"],
            },
            "concepts": ["條件機率", "補事件"],
            "material_citations": [cit],
        }),
        build_ai_practice_question({
            "ai_question_id": f"{set_id}-q4-short",
            "set_id": set_id,
            "index": 4,
            "subject": subject,
            "workspace_id": workspace_id,
            "question_type": "簡答題",
            "difficulty": "進階",
            "stem": "請說明條件機率公式 P(A|B)=P(A∩B)/P(B) 為何必須除以 P(B)，以及當 P(B)=0 時所代表之意義。",
            "options": [],
            "correct_answer": "已知事件 B 發生後樣本空間縮小至 B，須除以 P(B) 重新正規化；若 P(B)=0 則分母為零無定義。",
            "answer_format": "text",
            "solution_steps": ["指出樣本空間縮小至 B", "說明 P(B)=0 分母為零無定義"],
            "explanation": "條件機率是在事件 B 已發生之條件下重新計算事件 A 的相對佔比。",
            "grading_rubric": {
                "key_points": ["樣本空間縮小至事件 B", "P(B)=0 時分母為零無定義"],
                "common_mistakes": ["僅重述公式未解釋樣本空間"],
                "acceptable_variants": [],
            },
            "concepts": ["條件機率", "樣本空間"],
            "material_citations": [cit],
        }),
    ]
    meta = {
        "set_id": set_id,
        "title": f"{subject}四題型 AI 練習組",
        "subject": subject,
        "workspace_id": workspace_id,
        "generation_version": "gen_v1",
        "material_scope": {"used_material_ids": ["mat-stat-01"]},
        "style_reference": {"used_style": False, "profile_id": None, "profile_version": None},
    }
    return build_ai_practice_set_bundle(meta, questions=qs)


class TestAIPracticeUIStep5A(unittest.TestCase):
    def setUp(self):
        # 嚴格阻斷真實網路連線，確保 0 次真實雲端 API 呼叫
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Step 5A UI 測試期間禁止呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_step5a_ui_")
        self.materials, self.contents = _sample_materials_and_contents()

        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice"),
            auto_recover=True,
        )
        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.tmp_dir, "workspaces"),
            auto_recover=True,
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)

        self.style_repo = JsonTeacherStyleRepository(
            storage_dir=os.path.join(self.tmp_dir, "teacher_styles"),
            auto_recover=True,
        )
        self.sample_exams = [
            {
                "id": "exam-stat-1",
                "filename": "113統計期中考.pdf",
                "subject": "統計學",
                "teacher": "皮世明",
                "year": "113",
                "exam_type": "期中考",
                "created_at": "2026-11-30 10:00:00",
            }
        ]
        self.sample_exam_qs = {
            "exam-stat-1": [
                {
                    "id": "q_1",
                    "display_number": "第 1 題",
                    "question_type": "選擇題",
                    "stem": "Which is a valid probability value?",
                    "options": ["A) -0.2", "B) 0.5", "C) 1.4", "D) 2.0"],
                    "page": 1,
                }
            ]
        }

        self.fake_llm = MagicMock()
        self.fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        self.fake_llm.get_provider.side_effect = LLMClient.get_provider

        self.style_svc = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: copy.deepcopy(self.sample_exams),
            questions_loader=lambda eid: copy.deepcopy(self.sample_exam_qs.get(eid, [])),
            llm_client=self.fake_llm,
        )
        self.gen_svc = AIQuestionGeneratorService(
            repository=self.ai_repo,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            llm_client=self.fake_llm,
            materials_loader=lambda: copy.deepcopy(self.materials),
            material_content_loader=lambda mid: copy.deepcopy(self.contents.get(mid, {})),
            exams_loader=lambda: copy.deepcopy(self.sample_exams),
            questions_loader=lambda eid: copy.deepcopy(self.sample_exam_qs.get(eid, [])),
        )
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.grading_svc = AIGradingService(llm_client=self.fake_llm)
        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=os.path.join(self.tmp_dir, "practice_records.json"),
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: copy.deepcopy(self.sample_exams),
            questions_loader=lambda eid: copy.deepcopy(self.sample_exam_qs.get(eid, [])),
            ai_cache_file=os.path.join(self.tmp_dir, "ai_cache.json"),
            ai_practice_repository=self.ai_repo,
            ai_grading_service=self.grading_svc,
            workspace_service=self.ws_svc,
        )
        self.ctrl = PracticeController(
            practice_service=self.practice_svc,
            wrong_service=self.wrong_svc,
            ai_generator_service=self.gen_svc,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
            llm_client=self.fake_llm,
        )

    def tearDown(self):
        self._urlopen_patcher.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ==================== 測試 1：AI 出題設定、教師風格低可信度誠實警示與頁面建構 ====================

    def test_01_ai_setup_options_teacher_style_honesty_and_page_build(self):
        """測試 1: AI 出題設定、未指定條件自動規劃、教師風格低可信度誠實提示與頁面建構皆正常"""
        # 建立一份低樣本（單卷 1 題）的教師風格分析（statistical_only -> insufficient）
        style_res = self.style_svc.analyze_or_update_style(
            subject="統計學",
            teacher="皮世明",
            source_exam_ids=["exam-stat-1"],
            ai_source="platform",
        )
        pid = style_res["profile"]["profile_id"]

        opts = self.ctrl.get_ai_setup_options(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            selected_subject="統計學",
            selected_style_id=pid,
        )
        self.assertIn("統計學", opts["subject_choices"])
        self.assertIn("資料結構", opts["subject_choices"])
        # 全域選統計學僅顯示統計學教材，不混入資料結構教材
        mat_ids = [val for _, val in opts["material_choices"]]
        self.assertEqual(mat_ids, ["mat-stat-01"])
        # 教師風格清單含皮世明，且說明區誠實標示樣本有限、非確定出題規律
        self.assertIn(pid, [val for _, val in opts["style_choices"]])
        self.assertIn("皮世明", opts["style_info_html"])
        self.assertIn("僅供有限參考", opts["style_info_html"])
        self.assertIn("並非確定的老師出題規律", opts["style_info_html"])

        # 驗證 Gradio 頁面與 app.build_app() 正常掛接，且預設模式為 AI 個人化練習
        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["首頁", "個人化練習", "錯題管理"], value="首頁")
            target_state = gr.State(value=None)
            container = render_practice_page(
                app_blocks=demo,
                nav_radio=nav,
                page_name="個人化練習",
                controller=self.ctrl,
                practice_target_state=target_state,
            )
            self.assertIsNotNone(container)

        mode_radios = [
            c for c in demo.blocks.values()
            if isinstance(c, gr.Radio) and getattr(c, "label", "") == "練習模式"
        ]
        self.assertEqual(len(mode_radios), 1)
        self.assertEqual(mode_radios[0].value, MODE_AI_LABEL)

        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)

    # ==================== 測試 2：AI 題目生成成功（含未指定條件自動規劃） ====================

    def test_02_ai_question_generation_succeeds_with_auto_planning(self):
        """測試 2: 未填完所有條件由 AI 自動規劃，題目生成成功並直接進入第 1 題作答畫面"""
        self.fake_llm.generate_json.return_value = {
            "questions": [
                {
                    "question_type": "選擇題",
                    "difficulty": "基礎",
                    "stem": "某氣象站偵測強風事件為 W，雨天事件為 R。已知 P(R)=0.40 且 P(W|R)=0.50，求 P(W ∩ R) 為何？",
                    "options": ["A) 0.20", "B) 0.40", "C) 0.50", "D) 0.90"],
                    "correct_answer": "A",
                    "answer_format": "mcq_option",
                    "solution_steps": ["P(W∩R) = P(W|R) * P(R) = 0.50 * 0.40 = 0.20"],
                    "explanation": "依據一般乘法法則計算交集機率。",
                    "grading_rubric": {
                        "key_points": ["套用一般乘法法則"],
                        "common_mistakes": ["誤選條件機率 0.50"],
                        "acceptable_variants": ["A"],
                    },
                    "concepts": ["條件機率", "一般乘法法則"],
                    "material_citations": [
                        {
                            "material_id": "mat-stat-01",
                            "material_title": "機率與統計講義.pdf",
                            "file_type": "pdf",
                            "page": 34,
                            "section_index": None,
                            "section_info": "第 34 頁",
                            "excerpt": "一般乘法法則 P(A∩B)=P(A|B)*P(B)",
                        }
                    ],
                }
            ]
        }

        secret_key = "sk-fake-step5a-generate-secret"
        view = self.ctrl.generate_ai_practice_set(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            subject="統計學",
            unit_or_concept="",
            count_choice="1",
            difficulty_choice=AI_AUTO_OPTION,
            question_types=[],
            material_ids=[],
            style_profile_id=AI_NO_STYLE_VALUE,
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key=secret_key,
        )
        self.assertTrue(view["has_active_session"])
        self.assertEqual(view["mode_label"], MODE_AI_LABEL)
        self.assertTrue(view["show_ai_submit"])
        self.assertFalse(view["show_self_eval"])
        self.assertIn("第 1 / 1 題", view["question_html"])
        self.assertIn("強風事件", view["question_html"])
        # 個人 API Key 絕不可殘留於 session State 或 HTML
        self.assertNotIn(secret_key, json.dumps(view["session"], ensure_ascii=False))
        self.assertNotIn(secret_key, view["question_html"])
        self.assertNotIn(secret_key, view["status_notice_html"])

    # ==================== 測試 3 & 4：無教材與 AI 不可用時顯示合理訊息 ====================

    def test_03_and_04_missing_material_and_ai_unavailable_notices(self):
        """測試 3 & 4: 無教材與 AI 不可用時清楚顯示提示，絕不拼湊假題"""
        # 3a. 完全無教材控制器
        empty_gen = AIQuestionGeneratorService(
            repository=self.ai_repo,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            llm_client=self.fake_llm,
            materials_loader=lambda: [],
            material_content_loader=lambda _mid: {},
        )
        empty_ctrl = PracticeController(
            practice_service=self.practice_svc,
            wrong_service=self.wrong_svc,
            ai_generator_service=empty_gen,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            materials_loader=lambda: [],
            llm_client=self.fake_llm,
        )
        empty_opts = empty_ctrl.get_ai_setup_options()
        self.assertEqual(empty_opts["subject_choices"], [])
        self.assertIn("教材", empty_opts["scope_notice_html"])

        v_no_mat = empty_ctrl.generate_ai_practice_set(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            subject="統計學",
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key="sk-fake-key",
        )
        self.assertFalse(v_no_mat["has_active_session"])
        self.assertIn("教材", v_no_mat["status_notice_html"])

        # 4. 有教材但無 API Key（個人 AI 未填 Key）-> ai_unavailable
        v_no_key = self.ctrl.generate_ai_practice_set(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            subject="統計學",
            count_choice="3",
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key="",
        )
        self.assertFalse(v_no_key["has_active_session"])
        self.assertIn("API Key", v_no_key["status_notice_html"])

        # 平台無 Key 時亦清楚回傳不可用訊息
        with patch.dict(os.environ, {}, clear=True):
            v_plat_unavail = self.ctrl.generate_ai_practice_set(
                scope_value=AI_SCOPE_GLOBAL_VALUE,
                subject="統計學",
                count_choice="3",
                ai_source_label=AI_SOURCE_PLATFORM_LABEL,
            )
            self.assertFalse(v_plat_unavail["has_active_session"])
            self.assertIn("無法生成", v_plat_unavail["status_notice_html"])

    # ==================== 測試 5、6、7、8：四種題型呈現、提交、重複送出冪等與批改結果 ====================

    def test_05_06_07_08_four_types_rendering_draft_submit_dedup_and_feedback(self):
        """測試 5, 6, 7, 8: 四種題型呈現、切換保留草稿、正確送出、重複提交冪等與完整批改結果呈現"""
        bundle = _make_four_type_ai_bundle(set_id="set-four-types", workspace_id=None)
        self.ai_repo.create_set(bundle)

        v1 = self.ctrl.load_existing_ai_set("set-four-types", scope_value=AI_SCOPE_GLOBAL_VALUE)
        self.assertTrue(v1["has_active_session"])
        # 題型 1：選擇題
        self.assertIn("選擇題", v1["question_html"])
        self.assertIn("難度：基礎", v1["question_html"])
        self.assertTrue(v1["is_mcq_or_tf"])
        self.assertEqual(len(v1["radio_choices"]), 4)
        self.assertTrue(v1["show_ai_submit"])
        self.assertFalse(v1["show_self_eval"])

        # 切換前保存未送出草稿，驗證切回後草稿保留
        v2 = self.ctrl.navigate_question(v1["session"], 1, radio_answer="A) 0.24")
        # 題型 2：是非題
        self.assertIn("是非題", v2["question_html"])
        self.assertTrue(v2["is_mcq_or_tf"])
        self.assertEqual([v for _, v in v2["radio_choices"]], ["True", "False"])

        v3 = self.ctrl.navigate_question(v2["session"], 1, radio_answer="False")
        # 題型 3：計算題（文字作答區＋解題過程引導）
        self.assertIn("計算題", v3["question_html"])
        self.assertIn("難度：中等", v3["question_html"])
        self.assertFalse(v3["is_mcq_or_tf"])
        self.assertIn("解題步驟", v3["text_label"])

        v4 = self.ctrl.navigate_question(v3["session"], 1, text_answer="步驟1: 1-0.6=0.40")
        # 題型 4：簡答題
        self.assertIn("簡答題", v4["question_html"])
        self.assertIn("難度：進階", v4["question_html"])
        self.assertFalse(v4["is_mcq_or_tf"])
        self.assertIn("簡答", v4["text_label"])

        # 切回第 1 題，確認草稿仍保留
        v1_back = self.ctrl.navigate_question(v4["session"], -3)
        self.assertEqual(v1_back["radio_value"], "A) 0.24")

        # 送出第 1 題（選擇題答對）
        r1 = self.ctrl.submit_ai_current_answer(v1_back["session"], "A) 0.24", "")
        self.assertIn("批改結果：答對", r1["feedback_html"])
        self.assertIn("100 / 100 分", r1["feedback_html"])
        self.assertIn("機率與統計講義.pdf", r1["feedback_html"])
        self.assertIn("第 34 頁", r1["feedback_html"])
        self.assertTrue(r1["already_evaluated"])
        self.assertFalse(r1["show_ai_submit"])
        self.assertEqual(self.wrong_svc.list_wrong_questions(), [])

        # 送出第 3 題（計算題答錯）並驗證重複提交（含直接重呼服務層同一 submission_id）不重複批改
        v3_back = self.ctrl.navigate_question(r1["session"], 2)
        self.assertEqual(v3_back["text_value"], "步驟1: 1-0.6=0.40")

        self.fake_llm.generate_json.return_value = {
            "verdict": "incorrect",
            "confidence": "high",
            "score": 40.0,
            "final_answer_correct": False,
            "steps_complete": False,
            "alternative_valid_method": False,
            "question_ambiguity_detected": False,
            "feedback": "計算出條件補事件 0.40，但未乘以 P(H)=0.20。",
            "error_reasons": ["忘記乘以 P(H)=0.20"],
            "missing_key_points": ["乘以 P(H)=0.20 得 0.08"],
            "grading_details": [
                {"criterion": "求條件補事件機率 0.40", "met": True, "score_ratio": 1.0, "comment": "正確"},
                {"criterion": "乘以 P(H)=0.20 得 0.08", "met": False, "score_ratio": 0.0, "comment": "遺漏"},
            ],
            "review_reason": "",
        }
        secret_k = "sk-fake-grade-secret-key"
        r3_first = self.ctrl.submit_ai_current_answer(
            v3_back["session"],
            None,
            "步驟1: 1-0.6=0.40\n最終答案: 0.40",
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key=secret_k,
        )
        self.assertIn("批改結果：答錯", r3_first["feedback_html"])
        self.assertIn("已自動收錄／更新至錯題管理", r3_first["feedback_html"])
        self.assertIn("忘記乘以 P(H)=0.20", r3_first["feedback_html"])
        self.assertNotIn(secret_k, r3_first["feedback_html"])
        self.assertNotIn(secret_k, json.dumps(r3_first["session"], ensure_ascii=False))
        self.assertEqual(self.fake_llm.generate_json.call_count, 1)

        # 測試 7：UI 重複點擊提交（且同時測試 session submissions 被清空重放相同 submission_id 時後端亦冪等）
        r3_dup_ui = self.ctrl.submit_ai_current_answer(
            r3_first["session"],
            None,
            "步驟1: 1-0.6=0.40\n最終答案: 0.40",
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key=secret_k,
        )
        self.assertIn("不重複批改", r3_dup_ui["feedback_html"])
        self.assertEqual(self.fake_llm.generate_json.call_count, 1)

        # 即使前端重放同一 submission_id 呼叫後端，也不會重複批改或新增紀錄
        replayed_session = copy.deepcopy(r3_first["session"])
        replayed_session["submissions"].pop("2", None)
        r3_dup_backend = self.ctrl.submit_ai_current_answer(
            replayed_session,
            None,
            "步驟1: 1-0.6=0.40\n最終答案: 0.40",
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key=secret_k,
        )
        self.assertIn("重複提交", r3_dup_backend["feedback_html"])
        self.assertEqual(self.fake_llm.generate_json.call_count, 1)
        self.assertEqual(len(self.practice_svc.list_practice_records(ai_set_id="set-four-types")), 2)
        wrongs = self.wrong_svc.list_wrong_questions()
        self.assertEqual(len(wrongs), 1)
        self.assertEqual(wrongs[0]["wrong_count"], 1)

    # ==================== 測試 9：needs_review 絕不顯示為答錯，API 失敗亦非答錯 ====================

    def test_09_needs_review_and_api_error_never_shown_as_wrong(self):
        """測試 9: needs_review 呈現為待複核而非答錯，不進入錯題本、不污染正確率"""
        bundle = _make_four_type_ai_bundle(set_id="set-nr-ui", workspace_id=None)
        self.ai_repo.create_set(bundle)

        v1 = self.ctrl.load_existing_ai_set("set-nr-ui", scope_value=AI_SCOPE_GLOBAL_VALUE)
        # Q1 答對
        r1 = self.ctrl.submit_ai_current_answer(v1["session"], "A) 0.24", "")
        # Q4 簡答題因 LLM 例外 -> needs_review
        v4 = self.ctrl.navigate_question(r1["session"], 3)
        self.fake_llm.generate_json.side_effect = RuntimeError("模擬雲端 API 503 逾時")
        raw_student_ans = "已知事件 B 發生後樣本空間縮小到 B，因此除以 P(B)。"
        r4 = self.ctrl.submit_ai_current_answer(
            v4["session"],
            None,
            raw_student_ans,
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key="sk-fake-nr",
        )
        self.assertIn("待複核（未判定為答錯）", r4["feedback_html"])
        self.assertNotIn("批改結果：答錯", r4["feedback_html"])
        self.assertIn(raw_student_ans, r4["feedback_html"])
        self.assertIn("不計入答錯", r4["feedback_html"])
        # 錯題本仍為空
        self.assertEqual(self.wrong_svc.list_wrong_questions(), [])

        # 結束摘要：已完成批改 1（答對 1 -> 正確率 100.0%）、待複核 1
        done = self.ctrl.finish_session(r4["session"])
        summary = compute_session_summary(done["session"])
        self.assertEqual(summary["completed_graded_count"], 1)
        self.assertEqual(summary["needs_review_count"], 1)
        self.assertEqual(summary["accuracy_rate"], 100.0)
        self.assertIn("待複核題數", done["summary_html"])
        self.assertIn("正確率：100.0%", done["summary_html"])

    # ==================== 測試 10：Workspace 嚴格隔離 ====================

    def test_10_workspace_isolation_in_ui_setup_and_practice(self):
        """測試 10: Workspace 嚴格隔離（空 Workspace 不回退全域教材、不可跨 Workspace 載入題組）"""
        ws_empty = self.ws_svc.create_workspace("空白資料夾")["workspace"]["workspace_id"]
        ws_ds = self.ws_svc.create_workspace("資料結構專區")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_ds, "mat-ds-01")

        # 建立全域題組與 ws_ds 題組
        b_global = _make_four_type_ai_bundle(set_id="set-iso-global", subject="統計學", workspace_id=None)
        b_ws = _make_four_type_ai_bundle(set_id="set-iso-ds", subject="資料結構", workspace_id=ws_ds)
        self.ai_repo.create_set(b_global)
        self.ai_repo.create_set(b_ws)

        # 1. 空 Workspace：教材清單必須為空，絕不可列出全域教材，且既有題組僅有預設佔位項目
        opts_empty = self.ctrl.get_ai_setup_options(scope_value=ws_empty)
        self.assertEqual(opts_empty["material_choices"], [])
        self.assertEqual(len(opts_empty["existing_set_choices"]), 1)
        self.assertIn("尚未關聯任何教材", opts_empty["scope_notice_html"])

        # 2. 空 Workspace 嘗試生成 -> missing_material_basis，絕不回退全域教材
        v_empty_gen = self.ctrl.generate_ai_practice_set(
            scope_value=ws_empty,
            subject="統計學",
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key="sk-fake",
        )
        self.assertFalse(v_empty_gen["has_active_session"])
        self.assertIn("尚未關聯任何教材", v_empty_gen["status_notice_html"])

        # 3. ws_ds 僅列出 mat-ds-01 與 set-iso-ds，絕不包含統計學全域教材或全域題組
        opts_ds = self.ctrl.get_ai_setup_options(scope_value=ws_ds)
        self.assertEqual([mid for _, mid in opts_ds["material_choices"]], ["mat-ds-01"])
        set_ids_ds = [sid for _, sid in opts_ds["existing_set_choices"]]
        self.assertIn("set-iso-ds", set_ids_ds)
        self.assertNotIn("set-iso-global", set_ids_ds)

        # 4. 禁止在 ws_ds 載入全域題組，亦禁止在全域模式載入 ws_ds 題組
        v_cross_1 = self.ctrl.load_existing_ai_set("set-iso-global", scope_value=ws_ds)
        self.assertFalse(v_cross_1["has_active_session"])
        v_cross_2 = self.ctrl.load_existing_ai_set("set-iso-ds", scope_value=AI_SCOPE_GLOBAL_VALUE)
        self.assertFalse(v_cross_2["has_active_session"])

        # 5. 正確於 ws_ds 載入並作答 -> 練習紀錄與錯題皆標記 workspace_id=ws_ds
        v_ok = self.ctrl.load_existing_ai_set("set-iso-ds", scope_value=ws_ds)
        self.assertTrue(v_ok["has_active_session"])
        self.ctrl.submit_ai_current_answer(v_ok["session"], "B) 0.30", "")
        self.assertEqual(len(self.practice_svc.list_practice_records(workspace_id=ws_ds)), 1)
        self.assertEqual(len(self.practice_svc.list_practice_records(global_only=True)), 0)
        self.assertEqual(len(self.wrong_svc.list_wrong_questions(workspace_id=ws_ds)), 1)
        self.assertEqual(len(self.wrong_svc.list_wrong_questions(global_only=True)), 0)

    # ==================== 測試 11：原考古題練習功能維持正常 ====================

    def test_11_legacy_past_exam_practice_still_works(self):
        """測試 11: 切換至原考卷練習模式後，抽題、答案鍵確認與自動判分完全不受影響"""
        self.practice_svc.set_answer_key("exam-stat-1", "q_1", "B", is_verified=True)
        sw = self.ctrl.switch_mode(MODE_EXAM_LABEL)
        self.assertEqual(sw["mode_label"], MODE_EXAM_LABEL)
        self.assertFalse(sw["is_ai_mode"])

        v = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-1", count_choice="1")
        self.assertTrue(v["has_active_session"])
        self.assertTrue(v["show_auto_submit"])
        self.assertFalse(v["show_ai_submit"])
        res = self.ctrl.submit_current_answer(v["session"], "B) 0.5", "", action="auto")
        self.assertIn("自動判分結果：答對", res["feedback_html"])

        # 切回 AI 模式會清空考卷 session，不混淆
        sw_ai = self.ctrl.switch_mode(MODE_AI_LABEL)
        self.assertIsNone(sw_ai["session"])
        self.assertTrue(sw_ai["is_ai_mode"])

    # ==================== 測試 12：歷史練習紀錄絕不被覆寫 ====================

    def test_12_historical_practice_records_never_overwritten(self):
        """測試 12: 重新載入同題組再次練習或重批，既有歷史練習紀錄 100% 保留不被覆寫"""
        bundle = _make_four_type_ai_bundle(set_id="set-hist-01", workspace_id=None)
        self.ai_repo.create_set(bundle)

        # 第一次練習：選 B（答錯）
        v1 = self.ctrl.load_existing_ai_set("set-hist-01", scope_value=AI_SCOPE_GLOBAL_VALUE)
        r1 = self.ctrl.submit_ai_current_answer(v1["session"], "B) 0.30", "")
        rec1_id = r1["session"]["submissions"]["0"]["practice_record_id"]

        # 第二次新開同一題組練習：選 A（答對）-> 產生新 submission_id 與新紀錄，原紀錄必須完整保留
        v2 = self.ctrl.load_existing_ai_set("set-hist-01", scope_value=AI_SCOPE_GLOBAL_VALUE)
        r2 = self.ctrl.submit_ai_current_answer(v2["session"], "A) 0.24", "")
        rec2_id = r2["session"]["submissions"]["0"]["practice_record_id"]

        self.assertNotEqual(rec1_id, rec2_id)
        all_recs = self.practice_svc.list_practice_records(ai_set_id="set-hist-01")
        self.assertEqual(len(all_recs), 2)
        persisted_1 = next(r for r in all_recs if r["practice_record_id"] == rec1_id)
        persisted_2 = next(r for r in all_recs if r["practice_record_id"] == rec2_id)
        self.assertFalse(persisted_1["is_correct"])
        self.assertEqual(persisted_1["user_answer"], "B) 0.30")
        self.assertTrue(persisted_2["is_correct"])
        self.assertEqual(persisted_2["user_answer"], "A) 0.24")


if __name__ == "__main__":
    unittest.main()
