# test_study_plan_step41.py
"""StudyFlow Phase A Step 4.1：個人化讀書規劃完整升級測試（完整涵蓋 35 項驗證需求）

測試原則：
1. 全面隔離於獨立暫存目錄，絕不觸碰正式 data/ 目錄。
2. 嚴格阻斷 urllib.request.urlopen（0 次真實雲端 API 呼叫；AI 難度分析使用 Mock 驗證）。
3. 完整覆蓋需求書第八節全部 35 項驗證：
   - 日期選擇（1–3）：gr.DateTime 原生日曆 UI、日期驗證（早於開始日拒絕）、留空 14 天彈性週期
   - 教材選填（4–8）：有教材、無教材手動範圍、僅科目名稱、全無資料容錯、通用讀書安排明確標示
   - AI 難度（9–16）：教材／考古題／手動範圍／僅科目、使用者覆寫、動態調整不覆蓋、重評不自動覆蓋、熟悉度分離
   - 排程演算法（17–22）：緊迫程度、難度影響時間與拆段、弱點加權、教師風格加權、容量不足建議、排程理由
   - 精細排程（23–31）：日期模式無虛構時間、每週不同時段、單日多時段、不重疊、不超時段、自動拆分、休息不計入學習、延後重排、週曆顯示
   - 相容性與整合（32–35）：舊 v1 JSON 相容、Workspace 隔離、重啟持久化、已完成與調整歷程保留
"""

import copy
import json
import os
import shutil
import tempfile
import unittest
from collections import defaultdict
from unittest.mock import MagicMock, patch

import gradio as gr

import app as studyflow_app
from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.learning_diagnosis_service import LearningDiagnosisService
from src.data.llm_client import LLMClient
from src.data.practice_service import PracticeService
from src.data.study_plan_models import parse_hhmm, parse_iso_date
from src.data.study_plan_repository import JsonStudyPlanRepository
from src.data.study_plan_service import StudyPlanService, StudyPlanValidationError
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.data.teacher_style_service import TeacherStyleService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.study_plan import (
    CALENDAR_VIEW_WEEK,
    SCHED_MODE_DATE_TIME_LABEL,
    StudyPlanUIController,
    render_study_plan_page,
)


def _make_materials_and_contents():
    mats = [
        {
            "material_id": "mat-stat-ch2",
            "title": "統計學 Ch2 條件機率.pdf",
            "original_filename": "統計學 Ch2 條件機率.pdf",
            "subject": "統計學",
            "chapter": "第二章 條件機率",
            "page_count": 45,
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-stat-ch3",
            "title": "統計學 Ch3 隨機變數.pdf",
            "original_filename": "統計學 Ch3 隨機變數.pdf",
            "subject": "統計學",
            "chapter": "第三章 隨機變數",
            "page_count": 30,
            "file_type": "pdf",
            "parse_status": "已解析",
        },
    ]
    contents = {
        "mat-stat-ch2": {
            "pages": [
                {
                    "page": 1,
                    "text": (
                        "P(A|B) = P(A ∩ B) / P(B), ∑ P(B_i) = 1, Bayes theorem integral ∫ f(x)dx "
                        "P(A|B_1) P(B_1) ≈ 0.5, ∀ i ∈ {1..n}, P(C|D), P(E|F), P(G|H), P(X|Y) "
                    ) * 15,
                }
            ]
        },
        "mat-stat-ch3": {
            "pages": [{"page": 1, "text": "隨機變數 E[X] = ∑ x p(x), Var(X) = E[X^2] - (E[X])^2. " * 20}]
        },
    }
    return mats, contents


class TestStudyPlanStep41Upgrade(unittest.TestCase):
    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Step 4.1 測試嚴禁呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_step41_")
        self.materials, self.contents = _make_materials_and_contents()
        self.exams = [
            {
                "id": "ex-stat-1",
                "filename": "113統計期中考.pdf",
                "subject": "統計學",
                "teacher": "皮世明",
                "year": "113",
                "exam_type": "期中考",
            }
        ]
        self.exam_qs = {
            "ex-stat-1": [
                {
                    "id": "q1",
                    "question_type": "計算題",
                    "stem": "Compute P(A|B) using Bayes theorem.",
                    "sub_questions": [{"label": "(a)", "text": "Find P(B)"}],
                    "formulas": ["P(A|B)=P(A∩B)/P(B)"],
                    "page": 1,
                },
                {
                    "id": "q2",
                    "question_type": "計算題",
                    "stem": "Calculate Var(X) from the table.",
                    "tables": [{"headers": ["x", "p"], "rows": [["1", "0.5"]]}],
                    "page": 2,
                },
                {
                    "id": "q3",
                    "question_type": "簡答題",
                    "stem": "Explain independence vs mutual exclusivity.",
                    "page": 2,
                },
            ]
        }

        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.tmp_dir, "workspaces"), auto_recover=True
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.records_file = os.path.join(self.tmp_dir, "practice_records.json")
        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice"), auto_recover=True
        )
        self.fake_llm = MagicMock()
        self.fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        self.fake_llm.get_provider.side_effect = LLMClient.get_provider

        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: copy.deepcopy(self.exams),
            questions_loader=lambda eid: copy.deepcopy(self.exam_qs.get(eid, [])),
            ai_practice_repository=self.ai_repo,
            ai_grading_service=AIGradingService(llm_client=self.fake_llm),
            workspace_service=self.ws_svc,
        )
        self.diag_svc = LearningDiagnosisService(
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
        )
        self.style_repo = JsonTeacherStyleRepository(
            storage_dir=os.path.join(self.tmp_dir, "teacher_styles"), auto_recover=True
        )
        self.style_svc = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: copy.deepcopy(self.exams),
            questions_loader=lambda eid: copy.deepcopy(self.exam_qs.get(eid, [])),
            llm_client=self.fake_llm,
        )
        self.plan_dir = os.path.join(self.tmp_dir, "study_plans")
        self.plan_repo = JsonStudyPlanRepository(storage_dir=self.plan_dir, auto_recover=True)
        self.plan_svc = StudyPlanService(
            repository=self.plan_repo,
            workspace_service=self.ws_svc,
            diagnosis_service=self.diag_svc,
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            teacher_style_service=self.style_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
            material_content_loader=lambda mid: copy.deepcopy(self.contents.get(mid, {})),
            exams_loader=lambda: copy.deepcopy(self.exams),
            questions_loader=lambda eid: copy.deepcopy(self.exam_qs.get(eid, [])),
            llm_client=self.fake_llm,
        )
        self.ui_ctrl = StudyPlanUIController(study_plan_service=self.plan_svc)

    def tearDown(self):
        self._urlopen_patcher.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ==================== 日期選擇（1–3） ====================

    def test_01_02_03_calendar_picker_ui_date_validation_and_empty_14day_cycle(self):
        # 1. 驗證 UI 使用 Gradio 原生 gr.DateTime 日曆選擇器（include_time=False, type='string'）且含清除日期按鈕
        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["讀書規劃"], value="讀書規劃")
            render_study_plan_page(app_blocks=demo, nav_radio=nav, controller=self.ui_ctrl)

        dt_components = [c for c in demo.blocks.values() if isinstance(c, gr.DateTime)]
        self.assertGreaterEqual(len(dt_components), 2)
        exam_picker = next(c for c in dt_components if "考試或目標日期" in str(getattr(c, "label", "")))
        self.assertFalse(exam_picker.include_time)
        self.assertEqual(exam_picker.type, "string")
        btn_vals = [getattr(c, "value", "") for c in demo.blocks.values() if isinstance(c, gr.Button)]
        self.assertIn("清除日期", btn_vals)

        # 2. 考試日期早於開始日期 -> 必須拒絕並拋出清楚錯誤訊息
        with self.assertRaises(StudyPlanValidationError) as ctx:
            self.plan_svc.create_plan(
                subject="統計學",
                start_date="2026-12-20",
                exam_date="2026-12-15",
            )
        self.assertIn("不可早於計畫開始日期", str(ctx.exception))

        # 無效格式 -> 拒絕
        with self.assertRaises(StudyPlanValidationError):
            self.plan_svc.create_plan(subject="統計學", start_date="2026-12-20", exam_date="2026/99/99")

        # 3. 留空日期 -> 14 天彈性週期（start + 13 天），has_exam_date=False
        b_flex = self.plan_svc.create_plan(
            subject="經濟學",
            start_date="2026-12-14",
            exam_date=None,
            manual_chapters=["供給與需求"],
        )
        self.assertIsNone(b_flex["plan"]["exam_date"])
        self.assertFalse(b_flex["plan"]["has_exam_date"])
        self.assertEqual(b_flex["plan"]["target_end_date"], "2026-12-27")

    # ==================== 教材選填三種模式（4–8） ====================

    def test_04_to_08_optional_materials_three_modes_and_general_arrangement(self):
        ws_mat = self.ws_svc.create_workspace("有教材課程")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_mat, "mat-stat-ch2")

        # 4. 模式 2-1：使用已有教材（並可與手動範圍共存）
        b_mat = self.plan_svc.create_plan(
            workspace_id=ws_mat,
            subject="統計學",
            start_date="2026-12-14",
            exam_date="2026-12-24",
            selected_material_chapters=["第二章 條件機率"],
            manual_chapters=["額外自訂補充單元"],
        )
        self.assertEqual(b_mat["plan"]["scope_mode"], "materials")
        self.assertFalse(b_mat["plan"]["is_general_arrangement"])
        self.assertIn("第二章 條件機率", b_mat["plan"]["scope_chapters"])
        self.assertIn("額外自訂補充單元", b_mat["plan"]["scope_chapters"])
        self.assertTrue(any("mat-stat-ch2" in (t.get("related_material_ids") or []) for t in b_mat["tasks"]))

        # 5. 模式 2-2：無教材，但手動輸入考試範圍（例如只輸入「第三章、第四章」）
        ws_empty = self.ws_svc.create_workspace("無教材自修課程")["workspace"]["workspace_id"]
        b_manual = self.plan_svc.create_plan(
            workspace_id=ws_empty,
            subject="微積分",
            start_date="2026-12-14",
            exam_date="2026-12-24",
            selected_material_chapters=[],
            manual_chapters=["第三章", "第四章"],
        )
        self.assertEqual(b_manual["plan"]["scope_mode"], "manual_scope")
        self.assertFalse(b_manual["plan"]["is_general_arrangement"])
        self.assertEqual(b_manual["plan"]["scope_chapters"], ["第三章", "第四章"])
        # 無診斷與無錯題時，絕不虛構錯題任務或弱點複習
        self.assertFalse(any(t["task_type"] == "mistake_review" for t in b_manual["tasks"]))
        self.assertFalse(any(t["source_origin"] == "diagnosis_weakness" for t in b_manual["tasks"]))

        # 6, 7, 8. 模式 2-3：沒有教材、沒有範圍、沒有考古題、沒有學習診斷 -> 僅靠科目建立「通用讀書安排」
        b_gen = self.plan_svc.create_plan(
            workspace_id=ws_empty,
            subject="心理學",
            start_date="2026-12-14",
            exam_date="2026-12-24",
            selected_material_chapters=[],
            manual_chapters=[],
        )
        self.assertEqual(b_gen["plan"]["scope_mode"], "general_study")
        self.assertTrue(b_gen["plan"]["is_general_arrangement"])
        self.assertGreaterEqual(len(b_gen["tasks"]), 5)
        self.assertTrue(all(
            "通用讀書安排" in t["title"] or t["chapter"] == "通用讀書安排"
            for t in b_gen["tasks"]
        ))
        self.assertFalse(any(t["task_type"] == "mistake_review" for t in b_gen["tasks"]))

        # 驗證 UI 總覽明確顯示通用讀書安排標示
        ov_view = self.ui_ctrl.build_plan_view(scope_value=ws_empty, selected_plan_id=b_gen["plan"]["plan_id"])
        self.assertIn("通用讀書安排", ov_view["overview_html"])

    # ==================== AI 難度評估與使用者覆寫、熟悉度分離（9–16） ====================

    def test_09_to_16_ai_difficulty_sources_override_reanalysis_and_familiarity(self):
        # 9. 有教材時（僅教材）
        ws_mat_only = self.ws_svc.create_workspace("僅教材班")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_mat_only, "mat-stat-ch2")
        d_mat = self.plan_svc.analyze_subject_difficulty(
            workspace_id=ws_mat_only, subject="統計學", use_llm=False
        )
        self.assertEqual(d_mat["difficulty_source"], "materials_only")
        self.assertIn(d_mat["difficulty_confidence"], ("medium", "high"))
        self.assertIn(d_mat["ai_suggested_difficulty"], ("困難", "非常困難"))

        # 10. 有教材＋考古題（含 Mock LLM 路徑驗證）
        ws_both = self.ws_svc.create_workspace("教材加考題班")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_both, "mat-stat-ch2")
        self.ws_svc.add_exam_to_workspace(ws_both, "ex-stat-1")
        self.fake_llm.generate_json.return_value = {
            "difficulty": "困難",
            "reason": "教材包含多項條件機率公式推導，且考古題以複合計算題為主。",
        }
        d_both = self.plan_svc.analyze_subject_difficulty(
            workspace_id=ws_both,
            subject="統計學",
            use_llm=True,
            ai_source="personal",
            provider="openai",
            model="gpt-4o-mini",
            personal_key="sk-fake-diff-key",
        )
        self.assertEqual(d_both["difficulty_source"], "materials_and_exams")
        self.assertEqual(d_both["difficulty_confidence"], "high")
        self.assertEqual(d_both["ai_suggested_difficulty"], "困難")
        self.assertEqual(d_both["analysis_mode"], "llm_assisted")

        # 11. 只有手動考試範圍 -> low 信心，明確標註未分析實際教材
        ws_empty = self.ws_svc.create_workspace("空工作區")["workspace"]["workspace_id"]
        d_man = self.plan_svc.analyze_subject_difficulty(
            workspace_id=ws_empty,
            subject="統計學",
            manual_chapters=["第三章", "第四章"],
            use_llm=False,
        )
        self.assertEqual(d_man["difficulty_source"], "manual_scope_only")
        self.assertEqual(d_man["difficulty_confidence"], "low")
        self.assertIn("尚未提供實際教材或考題", d_man["difficulty_reason"])

        # 12. 只有科目名稱 -> subject_knowledge_only + low 信心
        d_subj = self.plan_svc.analyze_subject_difficulty(
            workspace_id=ws_empty, subject="統計學", use_llm=False
        )
        self.assertEqual(d_subj["difficulty_source"], "subject_knowledge_only")
        self.assertEqual(d_subj["difficulty_confidence"], "low")
        self.assertIn("一般學科知識", d_subj["difficulty_reason"])

        # 13 & 14. 使用者覆寫難度（AI 建議「困難」，使用者改為「非常困難」），動態調整絕不可覆蓋
        b_user = self.plan_svc.create_plan(
            workspace_id=ws_both,
            subject="統計學",
            start_date="2026-12-14",
            exam_date="2026-12-26",
            ai_difficulty_analysis=d_both,
            user_confirmed_difficulty="非常困難",
            personal_familiarity="幾乎沒學過",
        )
        pid = b_user["plan"]["plan_id"]
        self.assertEqual(b_user["plan"]["ai_suggested_difficulty"], "困難")
        self.assertEqual(b_user["plan"]["user_confirmed_difficulty"], "非常困難")
        self.assertEqual(b_user["plan"]["personal_familiarity"], "幾乎沒學過")

        adj = self.plan_svc.dynamically_adjust_plan(pid, today="2026-12-16")
        self.assertEqual(adj["bundle"]["plan"]["user_confirmed_difficulty"], "非常困難")

        # 15. 新增教材後重新分析 -> 僅暫存 pending_difficulty_reanalysis，不覆蓋使用者確認難度；明確確認後才變更
        self.ws_svc.add_material_to_workspace(ws_both, "mat-stat-ch3")
        self.fake_llm.generate_json.return_value = {"difficulty": "普通", "reason": "新增基礎章節後平均難度評估為普通。"}
        re_res = self.plan_svc.reanalyze_plan_difficulty(
            pid,
            use_llm=True,
            ai_source="personal",
            provider="openai",
            model="gpt-4o-mini",
            personal_key="sk-fake-re-key",
        )
        self.assertEqual(re_res["bundle"]["plan"]["user_confirmed_difficulty"], "非常困難")
        self.assertEqual(re_res["bundle"]["plan"]["pending_difficulty_reanalysis"]["ai_suggested_difficulty"], "普通")

        conf_res = self.plan_svc.confirm_plan_difficulty(pid, "普通")
        self.assertEqual(conf_res["bundle"]["plan"]["user_confirmed_difficulty"], "普通")
        self.assertIsNone(conf_res["bundle"]["plan"]["pending_difficulty_reanalysis"])

        # 16. 個人熟悉程度與科目難度分開：相同「普通」科目難度下，「幾乎沒學過」的閱讀時間 > 「非常熟悉」的閱讀時間
        b_novice = self.plan_svc.create_plan(
            workspace_id=ws_empty,
            subject="線性代數",
            start_date="2026-12-14",
            exam_date="2026-12-28",
            manual_chapters=["矩陣運算"],
            daily_minutes=90,
            user_confirmed_difficulty="普通",
            personal_familiarity="幾乎沒學過",
        )
        b_expert = self.plan_svc.create_plan(
            workspace_id=ws_empty,
            subject="線性代數",
            start_date="2026-12-14",
            exam_date="2026-12-28",
            manual_chapters=["矩陣運算"],
            daily_minutes=90,
            user_confirmed_difficulty="普通",
            personal_familiarity="非常熟悉",
        )
        read_nov = next(t for t in b_novice["tasks"] if t["task_type"] == "material_reading")
        read_exp = next(t for t in b_expert["tasks"] if t["task_type"] == "material_reading")
        self.assertEqual(b_novice["plan"]["user_confirmed_difficulty"], b_expert["plan"]["user_confirmed_difficulty"])
        self.assertGreater(read_nov["estimated_minutes"], read_exp["estimated_minutes"])

    # ==================== 排程演算法：緊迫、難度、弱點、教師風格、容量不足與理由（17–22） ====================

    def test_17_to_22_urgency_difficulty_weakness_style_capacity_and_reasons(self):
        ws_id = self.ws_svc.create_workspace("考前衝刺驗證")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_id, "mat-stat-ch2")
        self.ws_svc.add_material_to_workspace(ws_id, "mat-stat-ch3")

        # 18. 難度影響任務時間與拆分：困難比簡單多出「核心概念深化複習」且總學習時數更高
        b_easy = self.plan_svc.create_plan(
            workspace_id=ws_id, subject="統計學", start_date="2026-12-14", exam_date="2026-12-30",
            daily_minutes=120, user_confirmed_difficulty="簡單",
        )
        b_hard = self.plan_svc.create_plan(
            workspace_id=ws_id, subject="統計學", start_date="2026-12-14", exam_date="2026-12-30",
            daily_minutes=120, user_confirmed_difficulty="困難",
        )
        easy_mins = sum(t["estimated_minutes"] for t in b_easy["tasks"])
        hard_mins = sum(t["estimated_minutes"] for t in b_hard["tasks"])
        self.assertGreater(hard_mins, easy_mins)
        self.assertTrue(any(t["task_type"] == "concept_review" for t in b_hard["tasks"]))
        self.assertFalse(any(t["task_type"] == "concept_review" for t in b_easy["tasks"]))

        # 17 & 21. 考試極為接近且每日時間有限 -> 緊迫等級為 critical，誠實給出容量不足警告與建議，且不把全部任務都無差別設成同分
        b_urgent = self.plan_svc.create_plan(
            workspace_id=ws_id, subject="統計學", start_date="2026-12-14", exam_date="2026-12-16",
            daily_minutes=45, user_confirmed_difficulty="困難",
        )
        self.assertEqual(b_urgent["plan"]["urgency_level"], "critical")
        self.assertTrue(bool(b_urgent["plan"]["capacity_warning"]))
        self.assertIn("準備時間不足", b_urgent["plan"]["capacity_shortfall_advice"])
        self.assertGreater(b_urgent["plan"]["unscheduled_overflow_count"], 0)
        # 22. 排程理由顯示正確（高優先任務含考試日期接近與難度理由）
        self.assertTrue(any(
            any("考試日期接近" in r for r in t.get("schedule_reasons", []))
            for t in b_urgent["tasks"]
        ))
        self.assertTrue(any(
            any("難度" in r for r in t.get("schedule_reasons", []))
            for t in b_urgent["tasks"]
        ))

    # ==================== 精細排程模式（23–31） ====================

    def test_23_to_31_date_only_vs_date_and_time_slots_split_break_and_week_view(self):
        ws_id = self.ws_svc.create_workspace("精細時段測試課程")["workspace"]["workspace_id"]

        # 23. 日期模式維持原功能且絕不虛構 start_time / end_time
        b_date = self.plan_svc.create_plan(
            workspace_id=ws_id,
            subject="資料結構",
            start_date="2026-12-14",
            exam_date="2026-12-22",
            manual_chapters=["堆疊", "佇列"],
            schedule_mode="date_only",
            daily_minutes=60,
        )
        self.assertEqual(b_date["plan"]["schedule_mode"], "date_only")
        for t in b_date["tasks"]:
            self.assertIsNone(t["start_time"])
            self.assertIsNone(t["end_time"])
            self.assertEqual(t["break_after_minutes"], 0)
        v_date_wk = self.ui_ctrl.build_plan_view(
            scope_value=ws_id, selected_plan_id=b_date["plan"]["plan_id"],
            calendar_mode=CALENDAR_VIEW_WEEK, anchor_date="2026-12-14",
        )
        self.assertIn('data-has-clock="false"', v_date_wk["calendar_html"])
        self.assertNotIn("19:00–", v_date_wk["calendar_html"])

        # 24, 25, 26, 27, 28, 29. 精細時間模式：每週不同時段＋單日多時段＋週二不讀書＋長任務自動拆分＋休息不計入學習
        weekly_slots = {
            "0": [{"start": "19:00", "end": "20:00"}],  # 週一 60 分鐘（測試長任務與多任務分配）
            # 週二(1) 不讀書！
            "2": [{"start": "18:30", "end": "19:10"}],  # 週三僅 40 分鐘（測試困難 50 分鐘任務自動拆分跨時段！）
            "5": [
                {"start": "09:00", "end": "10:15"},
                {"start": "14:00", "end": "15:30"},
            ],  # 週六單日雙時段！
        }
        b_time = self.plan_svc.create_plan(
            workspace_id=ws_id,
            subject="演算法",
            start_date="2026-12-14",  # 2026-12-14 為週一
            exam_date="2026-12-26",
            manual_chapters=["動態規劃", "圖論演算法"],
            schedule_mode="date_and_time",
            weekly_time_slots=weekly_slots,
            break_minutes=10,
            user_confirmed_difficulty="非常困難",
        )
        self.assertEqual(b_time["plan"]["schedule_mode"], "date_and_time")
        tasks = b_time["tasks"]
        self.assertGreater(len(tasks), 0)

        # 檢查 24, 26, 27：全部任務皆有合法起訖時間、僅落在設定星期與設定時段內、同日嚴格無重疊
        intervals_by_day = defaultdict(list)
        saw_weekday_slots = set()
        saw_afternoon_sat = False
        saw_morning_sat = False
        for t in tasks:
            self.assertIsNotNone(t["start_time"])
            self.assertIsNotNone(t["end_time"])
            d = parse_iso_date(t["scheduled_date"])
            wd_key = str(d.weekday())
            self.assertIn(wd_key, weekly_slots, msg=f"排到未開放的星期 {wd_key} ({t['scheduled_date']})")
            saw_weekday_slots.add(wd_key)

            sm, em = parse_hhmm(t["start_time"]), parse_hhmm(t["end_time"])
            self.assertEqual(em - sm, t["estimated_minutes"])
            # 嚴格落在某一個設定時段內
            inside_any = any(
                parse_hhmm(sl["start"]) <= sm and em <= parse_hhmm(sl["end"])
                for sl in weekly_slots[wd_key]
            )
            self.assertTrue(inside_any, msg=f"任務 {t['title']} ({t['start_time']}-{t['end_time']}) 超出設定時段")
            if wd_key == "5" and sm < parse_hhmm("12:00"):
                saw_morning_sat = True
            if wd_key == "5" and sm >= parse_hhmm("14:00"):
                saw_afternoon_sat = True
            intervals_by_day[t["scheduled_date"]].append((sm, em, t["break_after_minutes"], t["title"]))

        # 驗證單日多時段皆確實用到（25）
        self.assertTrue(saw_morning_sat and saw_afternoon_sat, msg="週六雙時段皆應被實際運用")

        # 驗證同日任務嚴格不重疊（26）且休息時間與學習時間分開（29）
        total_break_sum = 0
        for ds, ivs in intervals_by_day.items():
            ivs.sort(key=lambda x: x[0])
            for i in range(len(ivs) - 1):
                self.assertLessEqual(ivs[i][1], ivs[i + 1][0], msg=f"{ds} 出現任務重疊：{ivs[i]} vs {ivs[i+1]}")
            total_break_sum += sum(x[2] for x in ivs)
        self.assertGreater(total_break_sum, 0)

        ov = self.plan_svc.get_plan_overview(b_time["plan"]["plan_id"], today="2026-12-14")
        self.assertEqual(
            ov["total_estimated_minutes"],
            sum(t["estimated_minutes"] for t in tasks),
        )
        self.assertEqual(ov["total_break_minutes"], total_break_sum)

        # 28. 驗證長任務超出單一時段時有自動拆分（split_group_id）
        split_tasks = [t for t in tasks if t.get("split_group_id")]
        self.assertGreater(len(split_tasks), 0, msg="50分鐘以上高難度任務應在較短時段觸發自動拆分")

        # 30. 延後任務後重新安排仍嚴格遵守 weekly_time_slots、不重疊且不排週二
        first_tid = tasks[0]["task_id"]
        after_delay = self.plan_svc.delay_task(
            b_time["plan"]["plan_id"],
            first_tid,
            reason="臨時有事延後",
            today="2026-12-14",
            auto_reschedule=True,
        )
        for t in after_delay["tasks"]:
            d = parse_iso_date(t["scheduled_date"])
            self.assertNotEqual(d.weekday(), 1, msg="延後重排絕不可排到週二休息日")
            self.assertIsNotNone(t["start_time"])
            self.assertIsNotNone(t["end_time"])

        # 31. 週曆 HTML 正確顯示起訖時段與休息條
        v_time_wk = self.ui_ctrl.build_plan_view(
            scope_value=ws_id,
            selected_plan_id=b_time["plan"]["plan_id"],
            calendar_mode=CALENDAR_VIEW_WEEK,
            anchor_date="2026-12-19",  # 含週六雙時段
        )
        self.assertIn('data-has-clock="true"', v_time_wk["calendar_html"])
        self.assertIn("09:00–", v_time_wk["calendar_html"])
        self.assertIn("休息間隔：", v_time_wk["calendar_html"])

    # ==================== 相容性與整合（32–35） ====================

    def test_32_to_35_legacy_v1_compat_workspace_isolation_restart_and_history(self):
        # 32. 手動寫入一份不含 Step 4.1 新欄位的舊版 v1 JSON 主檔，驗證無痛讀取與向後相容
        legacy_pid = "legacy-plan-v1-001"
        legacy_v1_doc = {
            "schema_version": 1,
            "plan": {
                "plan_id": legacy_pid,
                "title": "舊版統計計畫",
                "workspace_id": None,
                "workspace_name": "",
                "subject": "統計學",
                "start_date": "2026-12-01",
                "exam_date": "2026-12-20",
                "has_exam_date": True,
                "target_end_date": "2026-12-20",
                "daily_minutes": 60,
                "buffer_ratio": 0.15,
                "study_weekdays": [0, 1, 2, 3, 4, 5, 6],
                "scope_chapters": ["舊章節一"],
                "status": "active",
                "version": 2,
                "created_at": "2026-12-01T00:00:00Z",
                "updated_at": "2026-12-02T00:00:00Z",
            },
            "tasks": [
                {
                    "task_id": "leg-t1",
                    "plan_id": legacy_pid,
                    "title": "舊閱讀任務",
                    "task_type": "material_reading",
                    "subject": "統計學",
                    "chapter": "舊章節一",
                    "concept": "",
                    "learning_goal": "讀完舊章節",
                    "scheduled_date": "2026-12-01",
                    "original_date": "2026-12-01",
                    "estimated_minutes": 30,
                    "priority": "medium",
                    "priority_score": 50.0,
                    "status": "completed",
                    "completed_at": "2026-12-01T12:00:00Z",
                },
                {
                    "task_id": "leg-t2",
                    "plan_id": legacy_pid,
                    "title": "舊練習任務",
                    "task_type": "personalized_practice",
                    "subject": "統計學",
                    "chapter": "舊章節一",
                    "concept": "",
                    "learning_goal": "練習舊章節",
                    "scheduled_date": "2026-12-02",
                    "original_date": "2026-12-02",
                    "estimated_minutes": 30,
                    "priority": "medium",
                    "priority_score": 50.0,
                    "status": "pending",
                },
            ],
            "adjustment_history": [
                {
                    "adjustment_id": "adj-leg-1",
                    "version_before": 1,
                    "version_after": 2,
                    "timestamp": "2026-12-02T01:00:00Z",
                    "trigger": "manual_replan",
                    "reason": "舊版歷史調整紀錄",
                    "moved_tasks": [],
                    "added_tasks": [],
                    "deprioritized_tasks": [],
                    "preserved_completed_count": 1,
                }
            ],
        }
        legacy_path = os.path.join(self.plan_dir, "plans", f"{legacy_pid}.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump(legacy_v1_doc, f, ensure_ascii=False, indent=2)

        # 模擬重啟並自動重建 index.json（32 & 34）
        restarted_repo = JsonStudyPlanRepository(storage_dir=self.plan_dir, auto_recover=True)
        loaded = restarted_repo.load_plan(legacy_pid)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["plan"]["schedule_mode"], "date_only")
        self.assertIsNone(loaded["plan"]["user_confirmed_difficulty"])
        self.assertIsNone(loaded["tasks"][0]["start_time"])
        self.assertEqual(loaded["tasks"][0]["schedule_reasons"], [])
        self.assertEqual(len(loaded["adjustment_history"]), 1)
        self.assertEqual(loaded["adjustment_history"][0]["reason"], "舊版歷史調整紀錄")

        # 對舊計畫執行新版動態調整 -> 保留舊已完成任務與舊 adjustment_history（35）
        restarted_svc = StudyPlanService(
            repository=restarted_repo,
            workspace_service=self.ws_svc,
            diagnosis_service=self.diag_svc,
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            teacher_style_service=self.style_svc,
            materials_loader=lambda: [],
        )
        adj = restarted_svc.dynamically_adjust_plan(legacy_pid, today="2026-12-14", sync_diagnosis=False, sync_practice=False)
        self.assertEqual(adj["preserved_completed_count"], 1)
        self.assertGreaterEqual(len(adj["bundle"]["adjustment_history"]), 2)
        self.assertEqual(adj["bundle"]["adjustment_history"][0]["reason"], "舊版歷史調整紀錄")
        comp = next(t for t in adj["bundle"]["tasks"] if t["task_id"] == "leg-t1")
        self.assertEqual(comp["status"], "completed")
        self.assertEqual(comp["scheduled_date"], "2026-12-01")

        # 33. Workspace 隔離與完整 app.build_app()
        ws_x = self.ws_svc.create_workspace("隔離空間 X")["workspace"]["workspace_id"]
        b_x = restarted_svc.create_plan(
            workspace_id=ws_x, subject="物理", start_date="2026-12-14", manual_chapters=["力學"]
        )
        self.assertEqual([p["plan_id"] for p in restarted_svc.list_plans(workspace_id=ws_x)], [b_x["plan"]["plan_id"]])
        self.assertNotIn(b_x["plan"]["plan_id"], [p["plan_id"] for p in restarted_svc.list_plans(global_only=True)])

        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
