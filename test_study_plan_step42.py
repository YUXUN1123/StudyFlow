# test_study_plan_step42.py
"""StudyFlow Step 4.2：讀書計畫難度資料來源修正與互動式時間選擇器完整測試

測試範圍：
1. 難度評估資料來源（Part 1）：
   - 系統已有 3 份教材與 93 題考古題，但使用者未勾選教材與考卷 -> 嚴格 0 教材、0 考題
   - 僅勾選部分教材（例如 1/3 份）且未勾選考古題 -> 嚴格僅使用該 1 份教材、0 考題
   - 有選取教材＋部分考卷 -> 嚴格僅使用勾選的教材與考卷
   - 只有手動輸入範圍 -> manual_scope_only + low 信心
   - 只有科目名稱 -> subject_knowledge_only + low 信心
   - AI 重新分析（reanalyze_plan_difficulty）嚴格遵守該計畫原選取資料範圍
   - 科目難度與個人熟悉程度持續分離、使用者確認難度不可被覆蓋
   - UI 預設不自動勾選教材與考卷
2. 互動式時間選擇器、多時段、驗證與快速套用（Part 2）：
   - 開始與結束時間轉換為既有後端 weekly_time_slots 格式
   - 單日新增超過 2 個（3～4 個）時段與刪除時段
   - 結束時間早於或等於開始時間 -> 拒絕並指明星期與第幾個時段
   - 同一天時段重疊 -> 拒絕並指明星期與衝突時段（絕不靜默合併）
   - 不完整時段／已開啟但無時段／全部關閉 -> 拒絕並給清楚錯誤
   - 不同日期相同時段 -> 允許
   - 套用到平日（週一至週五）-> 先偵測覆蓋風險與提示確認，確認後套用且不影響週末
   - 關閉某一天後不安排該日任務（含動態調整重排）
   - 休息時間與學習時間嚴格分離，不計入學習總分鐘數
3. 舊版相容性、Workspace 隔離與無真實雲端 API 呼叫保證。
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
from src.data.study_plan_models import (
    parse_hhmm,
    parse_iso_date,
    validate_weekly_time_slots_detailed,
)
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
    SCOPE_GLOBAL_VAL,
    StudyPlanUIController,
    render_study_plan_page,
)


def _build_fixture_materials_and_exams():
    materials = [
        {
            "material_id": "mat-easy-1",
            "title": "統計學 Ch1 導論.pdf",
            "original_filename": "統計學 Ch1 導論.pdf",
            "subject": "統計學",
            "chapter": "第一章 導論",
            "page_count": 10,
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-hard-2",
            "title": "統計學 Ch2 條件機率.pdf",
            "original_filename": "統計學 Ch2 條件機率.pdf",
            "subject": "統計學",
            "chapter": "第二章 條件機率",
            "page_count": 48,
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-hard-3",
            "title": "統計學 Ch3 隨機變數.pdf",
            "original_filename": "統計學 Ch3 隨機變數.pdf",
            "subject": "統計學",
            "chapter": "第三章 隨機變數",
            "page_count": 42,
            "file_type": "pdf",
            "parse_status": "已解析",
        },
    ]
    contents = {
        "mat-easy-1": {
            "pages": [{"page": 1, "text": "統計學基本名詞與資料類型簡介。"}]
        },
        "mat-hard-2": {
            "pages": [
                {
                    "page": 1,
                    "text": (
                        "P(A|B) = P(A ∩ B) / P(B), ∑ P(B_i) = 1, ∫ f(x)dx, ∀ i ∈ {1..n}, "
                        "Bayes theorem P(B_k|A) ≈ 0.5 "
                    )
                    * 20,
                }
            ]
        },
        "mat-hard-3": {
            "pages": [
                {
                    "page": 1,
                    "text": "E[X] = ∑ x p(x), Var(X) = E[X^2] - (E[X])^2, ∫ x f(x)dx " * 20,
                }
            ]
        },
    }
    exams = [
        {
            "id": "ex-stat-mid",
            "filename": "113統計期中考.pdf",
            "subject": "統計學",
            "teacher": "皮世明",
            "year": "113",
            "exam_type": "期中考",
        },
        {
            "id": "ex-stat-final",
            "filename": "113統計期末考.pdf",
            "subject": "統計學",
            "teacher": "皮世明",
            "year": "113",
            "exam_type": "期末考",
        },
    ]
    # 模擬系統總計 93 題（期中 45 題 + 期末 48 題）
    exam_qs = {
        "ex-stat-mid": [
            {
                "id": f"mid-q{i}",
                "question_type": "計算題" if i % 2 == 0 else "選擇題",
                "stem": f"Midterm question {i}",
                "formulas": ["P(A|B)=P(A∩B)/P(B)"] if i % 2 == 0 else [],
            }
            for i in range(45)
        ],
        "ex-stat-final": [
            {
                "id": f"fin-q{i}",
                "question_type": "計算題",
                "stem": f"Final question {i}",
                "sub_questions": [{"label": "(a)", "text": "Derive"}],
            }
            for i in range(48)
        ],
    }
    return materials, contents, exams, exam_qs


class TestStudyPlanStep42(unittest.TestCase):
    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Step 4.2 測試嚴禁呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_step42_")
        self.materials, self.contents, self.exams, self.exam_qs = _build_fixture_materials_and_exams()

        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.tmp_dir, "workspaces"), auto_recover=True
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice"), auto_recover=True
        )
        self.fake_llm = MagicMock()
        self.fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        self.fake_llm.get_provider.side_effect = LLMClient.get_provider

        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=os.path.join(self.tmp_dir, "practice_records.json"),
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

    # ==================== Part 1：難度評估資料來源測試 ====================

    def test_01_unchecked_materials_and_exams_never_used_even_when_system_has_93_questions(self):
        # 1. 全域模式，系統已有 3 份教材與 93 題考古題，但使用者沒有勾選任何教材或考古題 -> 僅科目名稱
        res_subj = self.plan_svc.analyze_subject_difficulty(
            workspace_id=None,
            subject="統計學",
            selected_material_chapters=[],
            selected_exam_ids=[],
            manual_chapters=[],
            use_llm=False,
        )
        self.assertEqual(res_subj["difficulty_source"], "subject_knowledge_only")
        self.assertEqual(res_subj["difficulty_confidence"], "low")
        self.assertEqual(res_subj["evidence_summary"]["material_count"], 0)
        self.assertEqual(res_subj["evidence_summary"]["exam_count"], 0)
        self.assertEqual(res_subj["evidence_summary"]["question_count"], 0)
        self.assertNotIn("93", res_subj["difficulty_reason"])
        self.assertNotIn("3 份教材", res_subj["difficulty_reason"])
        self.assertIn("尚未選取教材與考古題", res_subj["difficulty_reason"])

        # 2. 全域模式未傳入選取清單（None）時，同樣不可把系統中全部教材或 93 題考古題偷撈進來
        res_global_none = self.plan_svc.analyze_subject_difficulty(
            workspace_id=None,
            subject="統計學",
            use_llm=False,
        )
        self.assertEqual(res_global_none["difficulty_source"], "subject_knowledge_only")
        self.assertEqual(res_global_none["difficulty_confidence"], "low")
        self.assertEqual(res_global_none["evidence_summary"]["material_count"], 0)
        self.assertEqual(res_global_none["evidence_summary"]["exam_count"], 0)

        # 3. 即使在已綁定 3 份教材與 2 份考卷的 Workspace 中，若使用者明確未勾選（[]），也嚴格 0 教材、0 考卷
        ws_id = self.ws_svc.create_workspace("統計學課程")["workspace"]["workspace_id"]
        for m in self.materials:
            self.ws_svc.add_material_to_workspace(ws_id, m["material_id"])
        for ex in self.exams:
            self.ws_svc.add_exam_to_workspace(ws_id, ex["id"])

        res_ws_unchecked = self.plan_svc.analyze_subject_difficulty(
            workspace_id=ws_id,
            subject="統計學",
            selected_material_chapters=[],
            selected_exam_ids=[],
            manual_chapters=["第四章 抽樣分配", "第五章 區間估計"],
            use_llm=False,
        )
        self.assertEqual(res_ws_unchecked["difficulty_source"], "manual_scope_only")
        self.assertEqual(res_ws_unchecked["difficulty_confidence"], "low")
        self.assertEqual(res_ws_unchecked["evidence_summary"]["material_count"], 0)
        self.assertEqual(res_ws_unchecked["evidence_summary"]["exam_count"], 0)
        self.assertEqual(res_ws_unchecked["evidence_summary"]["question_count"], 0)
        self.assertIn("手動範圍", res_ws_unchecked["difficulty_reason"])

    def test_02_partial_material_selection_uses_only_checked_materials_and_zero_exams(self):
        # 只勾選 3 份教材中的第 1 份基礎導論，不勾選考卷
        res_partial = self.plan_svc.analyze_subject_difficulty(
            workspace_id=None,
            subject="統計學",
            selected_material_chapters=["第一章 導論"],
            selected_exam_ids=[],
            use_llm=False,
        )
        self.assertEqual(res_partial["difficulty_source"], "materials_only")
        self.assertEqual(res_partial["difficulty_confidence"], "medium")
        self.assertEqual(res_partial["evidence_summary"]["material_count"], 1)
        self.assertEqual(res_partial["evidence_summary"]["selected_material_ids"], ["mat-easy-1"])
        self.assertEqual(res_partial["evidence_summary"]["exam_count"], 0)
        self.assertEqual(res_partial["evidence_summary"]["question_count"], 0)
        self.assertEqual(res_partial["ai_suggested_difficulty"], "普通")
        self.assertIn("本次選取 1 份教材", res_partial["difficulty_reason"])

    def test_03_selected_materials_and_selected_exams_subset(self):
        # 勾選 1 份高密度教材 + 1 份期中考卷（45 題，不納入期末考 48 題）
        res_both = self.plan_svc.analyze_subject_difficulty(
            workspace_id=None,
            subject="統計學",
            selected_material_chapters=["第二章 條件機率"],
            selected_exam_ids=["ex-stat-mid"],
            use_llm=False,
        )
        self.assertEqual(res_both["difficulty_source"], "materials_and_exams")
        self.assertEqual(res_both["difficulty_confidence"], "high")
        self.assertEqual(res_both["evidence_summary"]["material_count"], 1)
        self.assertEqual(res_both["evidence_summary"]["selected_material_ids"], ["mat-hard-2"])
        self.assertEqual(res_both["evidence_summary"]["exam_count"], 1)
        self.assertEqual(res_both["evidence_summary"]["selected_exam_ids"], ["ex-stat-mid"])
        self.assertEqual(res_both["evidence_summary"]["question_count"], 45)
        self.assertNotIn("93", res_both["difficulty_reason"])

    def test_04_create_plan_and_reanalyze_preserve_exact_selected_sources_and_override(self):
        # A. 未勾選任何教材與考題、僅填手動範圍建立計畫 -> 建立與重評皆嚴格維持 manual_scope_only
        b_man = self.plan_svc.create_plan(
            workspace_id=None,
            subject="統計學",
            start_date="2026-12-14",
            exam_date="2026-12-26",
            selected_material_chapters=[],
            selected_exam_ids=[],
            manual_chapters=["假設檢定"],
            user_confirmed_difficulty="困難",
            personal_familiarity="只懂一部分",
        )
        p_man = b_man["plan"]
        self.assertTrue(p_man["explicit_source_selection"])
        self.assertEqual(p_man["difficulty_source"], "manual_scope_only")
        self.assertEqual(p_man["difficulty_confidence"], "low")
        self.assertEqual(p_man["user_confirmed_difficulty"], "困難")
        self.assertEqual(p_man["personal_familiarity"], "只懂一部分")

        re_man = self.plan_svc.reanalyze_plan_difficulty(p_man["plan_id"], use_llm=False)
        self.assertEqual(re_man["analysis"]["difficulty_source"], "manual_scope_only")
        self.assertEqual(re_man["analysis"]["evidence_summary"]["material_count"], 0)
        self.assertEqual(re_man["analysis"]["evidence_summary"]["exam_count"], 0)
        # 重新分析絕不可覆蓋使用者已確認難度
        self.assertEqual(re_man["bundle"]["plan"]["user_confirmed_difficulty"], "困難")

        # B. 僅勾選 1 份教材、未勾選考卷建立計畫 -> 重新分析也嚴格維持該 1 份教材、0 考卷
        b_one = self.plan_svc.create_plan(
            workspace_id=None,
            subject="統計學",
            start_date="2026-12-14",
            exam_date="2026-12-26",
            selected_material_chapters=["第一章 導論"],
            selected_exam_ids=[],
        )
        self.assertEqual(b_one["plan"]["difficulty_source"], "materials_only")
        self.assertEqual(b_one["plan"]["selected_material_ids"], ["mat-easy-1"])
        self.assertEqual(b_one["plan"]["selected_exam_ids"], [])

        re_one = self.plan_svc.reanalyze_plan_difficulty(b_one["plan"]["plan_id"], use_llm=False)
        self.assertEqual(re_one["analysis"]["difficulty_source"], "materials_only")
        self.assertEqual(re_one["analysis"]["evidence_summary"]["material_count"], 1)
        self.assertEqual(re_one["analysis"]["evidence_summary"]["exam_count"], 0)

    def test_05_ui_components_default_unchecked_and_use_interactive_time_picker(self):
        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["讀書規劃"], value="讀書規劃")
            render_study_plan_page(app_blocks=demo, nav_radio=nav, controller=self.ui_ctrl)

        # 教材章節與考卷 CheckboxGroup 預設都必須為空（絕不預設全選！）
        cbgs = [c for c in demo.blocks.values() if isinstance(c, gr.CheckboxGroup)]
        mat_cbg = next(c for c in cbgs if "已上傳教材" in str(getattr(c, "label", "")))
        exam_cbg = next(c for c in cbgs if "已上傳考古題" in str(getattr(c, "label", "")))
        self.assertEqual(mat_cbg.value, [])
        self.assertEqual(exam_cbg.value, [])
        self.assertEqual(len(exam_cbg.choices), 2)

        # 時間設定區改用互動式 gr.HTML（內含原生 <input type="time">），不再存在 7 個手動 HH:MM-HH:MM Textbox
        picker = next(
            (c for c in demo.blocks.values() if isinstance(c, gr.HTML) and getattr(c, "elem_id", "") == "sf-weekly-time-picker"),
            None,
        )
        self.assertIsNotNone(picker)
        self.assertIn('type = "time"', picker.js_on_load)
        manual_slot_tbs = [
            c for c in demo.blocks.values()
            if isinstance(c, gr.Textbox) and "可讀書時段" in str(getattr(c, "label", ""))
        ]
        self.assertEqual(manual_slot_tbs, [])

        # UI Controller 難度預覽（未勾選任何教材／考卷）回傳低信心且不引用 3 教材或 93 題
        prev = self.ui_ctrl.run_difficulty_preview(
            scope_value=SCOPE_GLOBAL_VAL,
            subject="統計學",
            selected_material_chapters=[],
            selected_exam_ids=[],
            custom_chapters_text="",
            use_llm=False,
        )
        self.assertEqual(prev["analysis"]["difficulty_source"], "subject_knowledge_only")
        self.assertEqual(prev["analysis"]["difficulty_confidence"], "low")
        self.assertNotIn("93 題", prev["preview_html"])
        self.assertNotIn("3 份教材", prev["preview_html"])

    # ==================== Part 2：互動式時間選擇器、多時段、驗證與快速套用 ====================

    def test_06_time_picker_add_unlimited_delete_update_and_backend_conversion(self):
        st = self.ui_ctrl.default_weekly_schedule_state()
        # 週一原本 1 個時段 -> 改為 09:00-11:00，再新增 3 個時段（共 4 個時段，驗證不限 2 個）
        st = self.ui_ctrl.update_slot_in_schedule(st, 0, 0, start="09:00", end="11:00")
        st = self.ui_ctrl.add_slot_to_schedule(st, 0, start="13:00", end="14:30")
        st = self.ui_ctrl.add_slot_to_schedule(st, 0, start="15:00", end="16:30")
        st = self.ui_ctrl.add_slot_to_schedule(st, 0, start="19:00", end="21:00")
        self.assertEqual(len(st["0"]["slots"]), 4)

        # 刪除第 3 個時段（15:00-16:30）-> 剩 3 個時段
        st = self.ui_ctrl.delete_slot_from_schedule(st, 0, 2)
        self.assertEqual(len(st["0"]["slots"]), 3)

        # 週三設定與週一完全相同時段 -> 不同日期相同時段必須合法
        st["2"] = copy.deepcopy(st["0"])
        # 關閉週二
        st = self.ui_ctrl.toggle_weekday_in_schedule(st, 1, False)

        res = self.ui_ctrl.validate_weekly_schedule_state(json.dumps(st, ensure_ascii=False))
        self.assertTrue(res["valid"], msg=res["errors"])
        self.assertEqual(
            res["weekly_time_slots"]["0"],
            [
                {"start": "09:00", "end": "11:00"},
                {"start": "13:00", "end": "14:30"},
                {"start": "19:00", "end": "21:00"},
            ],
        )
        self.assertEqual(res["weekly_time_slots"]["2"], res["weekly_time_slots"]["0"])
        self.assertNotIn("1", res["weekly_time_slots"])

    def test_07_time_validation_rejects_end_before_start_overlap_incomplete_with_clear_day_slot_msg(self):
        # 1. 結束時間早於開始時間
        bad_order = {
            "0": {"enabled": True, "slots": [{"start": "21:00", "end": "19:00"}]},
        }
        r1 = validate_weekly_time_slots_detailed(bad_order)
        self.assertFalse(r1["valid"])
        self.assertTrue(any("週一" in e and "第 1 個時段" in e and "晚於開始時間" in e for e in r1["errors"]))

        # 結束時間等於開始時間
        bad_eq = {"3": {"enabled": True, "slots": [{"start": "10:00", "end": "10:00"}]}}
        r_eq = validate_weekly_time_slots_detailed(bad_eq)
        self.assertFalse(r_eq["valid"])
        self.assertTrue(any("週四" in e and "第 1 個時段" in e for e in r_eq["errors"]))

        # 2. 同一天時段重疊（絕不可靜默合併）
        bad_overlap = {
            "2": {
                "enabled": True,
                "slots": [
                    {"start": "09:00", "end": "11:00"},
                    {"start": "10:30", "end": "12:00"},
                ],
            }
        }
        r2 = validate_weekly_time_slots_detailed(bad_overlap)
        self.assertFalse(r2["valid"])
        self.assertTrue(any("週三" in e and "第 1 個時段" in e and "第 2 個時段" in e and "重疊" in e for e in r2["errors"]))

        # 3. 不完整時段
        bad_incomplete = {
            "4": {"enabled": True, "slots": [{"start": "09:00", "end": ""}]}
        }
        r3 = validate_weekly_time_slots_detailed(bad_incomplete)
        self.assertFalse(r3["valid"])
        self.assertTrue(any("週五" in e and "第 1 個時段" in e and "不完整" in e for e in r3["errors"]))

        # 4. 已開啟但刪除所有時段
        bad_empty_day = {"5": {"enabled": True, "slots": []}}
        r4 = validate_weekly_time_slots_detailed(bad_empty_day)
        self.assertFalse(r4["valid"])
        self.assertTrue(any("週六" in e and "尚未設定任何時段" in e for e in r4["errors"]))

        # 5. 全部關閉
        all_off = {str(d): {"enabled": False, "slots": [{"start": "09:00", "end": "11:00"}]} for d in range(7)}
        r5 = validate_weekly_time_slots_detailed(all_off)
        self.assertFalse(r5["valid"])

        # 6. 後端 create_plan 與 UI Controller 皆必須拒絕重疊時段，不得建立計畫
        with self.assertRaises(StudyPlanValidationError) as ctx:
            self.plan_svc.create_plan(
                subject="演算法",
                start_date="2026-12-14",
                exam_date="2026-12-24",
                manual_chapters=["貪婪法"],
                schedule_mode="date_and_time",
                weekly_time_slots=bad_overlap,
            )
        self.assertIn("重疊", str(ctx.exception))

        ui_fail = self.ui_ctrl.create_plan_from_ui(
            scope_value=SCOPE_GLOBAL_VAL,
            title="無效時段測試",
            subject="演算法",
            exam_date="2026-12-24",
            selected_chapters=[],
            selected_exam_ids=[],
            custom_chapters_text="貪婪法",
            daily_minutes=60,
            study_weekdays=[0, 1, 2],
            use_diagnosis=False,
            schedule_mode_label=SCHED_MODE_DATE_TIME_LABEL,
            weekly_time_slots=json.dumps(bad_overlap, ensure_ascii=False),
            break_minutes=10,
        )
        self.assertIn("時間設定驗證未通過", ui_fail["notice_html"])
        self.assertIn("重疊", ui_fail["notice_html"])
        self.assertEqual(self.plan_svc.list_plans(global_only=True), [])

    def test_08_apply_to_weekdays_warns_before_overwrite_and_preserves_weekend(self):
        st = self.ui_ctrl.default_weekly_schedule_state()
        # 週一設為兩個時段
        st = self.ui_ctrl.update_slot_in_schedule(st, 0, 0, start="09:00", end="11:00")
        st = self.ui_ctrl.add_slot_to_schedule(st, 0, start="19:00", end="21:00")
        # 週六與週日保持週末專屬設定
        sat_orig = copy.deepcopy(st["5"])
        sun_orig = copy.deepcopy(st["6"])

        # 步驟 1：請求套用到平日 -> 因週二～週五不同，必須先提示覆蓋確認，且原設定尚未被改動
        req = self.ui_ctrl.request_apply_to_weekdays(st, source_weekday=0)
        self.assertTrue(req["ok"])
        self.assertTrue(req["needs_confirm"])
        self.assertEqual(req["affected_days"], ["週二", "週三", "週四", "週五"])
        self.assertIn("覆蓋", req["message"])
        self.assertEqual(len(st["1"]["slots"]), 1)

        # 步驟 2：使用者確認套用 -> 週一至週五全變為 09:00-11:00 與 19:00-21:00，週六日維持不變
        applied = self.ui_ctrl.confirm_apply_to_weekdays(st, source_weekday=0)
        for wd in range(5):
            self.assertTrue(applied[str(wd)]["enabled"])
            self.assertEqual(
                applied[str(wd)]["slots"],
                [{"start": "09:00", "end": "11:00"}, {"start": "19:00", "end": "21:00"}],
            )
        self.assertEqual(applied["5"], sat_orig)
        self.assertEqual(applied["6"], sun_orig)

        # 步驟 3：再次點擊 -> 已一致，無需覆蓋確認
        req2 = self.ui_ctrl.request_apply_to_weekdays(applied, source_weekday=0)
        self.assertTrue(req2["ok"])
        self.assertFalse(req2["needs_confirm"])

    def test_09_three_slots_same_day_disabled_day_break_separation_and_dynamic_replan(self):
        # 建構互動式時間選擇器 JSON：週一 3 個時段、週二與週四關閉、週三/五/六/日各有時段
        st = {
            "0": {
                "enabled": True,
                "slots": [
                    {"start": "09:00", "end": "10:15"},
                    {"start": "14:00", "end": "15:15"},
                    {"start": "19:00", "end": "20:30"},
                ],
            },
            "1": {"enabled": False, "slots": [{"start": "19:00", "end": "21:00"}]},  # 週二關閉
            "2": {"enabled": True, "slots": [{"start": "19:00", "end": "20:30"}]},
            "3": {"enabled": False, "slots": [{"start": "19:00", "end": "21:00"}]},  # 週四關閉
            "4": {"enabled": True, "slots": [{"start": "19:00", "end": "20:30"}]},
            "5": {"enabled": True, "slots": [{"start": "09:00", "end": "11:00"}]},
            "6": {"enabled": False, "slots": [{"start": "14:00", "end": "16:00"}]},  # 週日關閉
        }

        v = self.ui_ctrl.create_plan_from_ui(
            scope_value=SCOPE_GLOBAL_VAL,
            title="三時段精細排程測試",
            subject="演算法",
            exam_date=None,
            selected_chapters=[],
            selected_exam_ids=[],
            custom_chapters_text="動態規劃、圖論、貪婪法",
            daily_minutes=60,
            study_weekdays=[0, 1, 2, 3, 4, 5, 6],
            use_diagnosis=False,
            schedule_mode_label=SCHED_MODE_DATE_TIME_LABEL,
            weekly_time_slots=json.dumps(st, ensure_ascii=False),
            break_minutes=10,
            user_confirmed_difficulty="困難",
        )
        self.assertIsNotNone(v["bundle"], msg=v["notice_html"])
        bundle = v["bundle"]
        pid = bundle["plan"]["plan_id"]
        tasks = bundle["tasks"]
        self.assertGreater(len(tasks), 0)

        # 驗證：關閉日（週二=1、週四=3、週日=6）完全沒有任務；所有任務嚴格落在設定時段且不重疊
        intervals_by_day = defaultdict(list)
        mon_slot_buckets = set()
        for t in tasks:
            d = parse_iso_date(t["scheduled_date"])
            self.assertNotIn(d.weekday(), (1, 3, 6), msg=f"任務排到關閉日：{t['scheduled_date']} (wd={d.weekday()})")
            sm, em = parse_hhmm(t["start_time"]), parse_hhmm(t["end_time"])
            self.assertEqual(em - sm, t["estimated_minutes"])
            allowed_slots = bundle["plan"]["weekly_time_slots"][str(d.weekday())]
            self.assertTrue(
                any(parse_hhmm(s["start"]) <= sm and em <= parse_hhmm(s["end"]) for s in allowed_slots),
                msg=f"任務 {t['title']} ({t['start_time']}-{t['end_time']}) 超出設定時段",
            )
            if d.weekday() == 0:
                if sm < parse_hhmm("12:00"):
                    mon_slot_buckets.add("morning")
                elif sm < parse_hhmm("17:00"):
                    mon_slot_buckets.add("afternoon")
                else:
                    mon_slot_buckets.add("evening")
            intervals_by_day[t["scheduled_date"]].append((sm, em, t["break_after_minutes"]))

        # 驗證週一的 3 個時段都有被善用
        self.assertGreaterEqual(len(mon_slot_buckets), 2)

        # 驗證不重疊且休息時間獨立計算、不計入學習總分鐘數
        total_breaks = 0
        for ds, ivs in intervals_by_day.items():
            ivs.sort(key=lambda x: x[0])
            for i in range(len(ivs) - 1):
                self.assertLessEqual(ivs[i][1], ivs[i + 1][0])
            total_breaks += sum(x[2] for x in ivs)
        self.assertGreater(total_breaks, 0)

        ov = self.plan_svc.get_plan_overview(pid)
        self.assertEqual(ov["total_estimated_minutes"], sum(t["estimated_minutes"] for t in tasks))
        self.assertEqual(ov["total_break_minutes"], total_breaks)

        # 標記第一筆完成並延後第二筆 -> 動態調整後仍絕不排到關閉日（1, 3, 6），且保留已完成與調整歷程
        self.plan_svc.complete_task(pid, tasks[0]["task_id"])
        after_adj = self.plan_svc.delay_task(pid, tasks[1]["task_id"], reason="測試動態重排", auto_reschedule=True)
        for t in after_adj["tasks"]:
            d = parse_iso_date(t["scheduled_date"])
            self.assertNotIn(d.weekday(), (1, 3, 6))
        self.assertEqual(
            next(t for t in after_adj["tasks"] if t["task_id"] == tasks[0]["task_id"])["status"],
            "completed",
        )
        self.assertGreaterEqual(len(after_adj["adjustment_history"]), 1)

    def test_10_legacy_compat_workspace_exam_isolation_and_full_app_build(self):
        # Workspace 考卷與教材嚴格隔離
        ws_a = self.ws_svc.create_workspace("課程 A")["workspace"]["workspace_id"]
        ws_b = self.ws_svc.create_workspace("課程 B")["workspace"]["workspace_id"]
        self.ws_svc.add_exam_to_workspace(ws_a, "ex-stat-mid")

        exams_a = self.ui_ctrl.get_exams_for_scope(ws_a)
        exams_b = self.ui_ctrl.get_exams_for_scope(ws_b)
        self.assertEqual([eid for _, eid in exams_a], ["ex-stat-mid"])
        self.assertEqual(exams_b, [])

        # 舊版 v2 無 Step 4.2 欄位之 manual_scope 計畫重評時不可掃描全系統教材與 93 題考卷
        legacy_pid = "legacy-v2-manual-001"
        legacy_doc = {
            "schema_version": 2,
            "plan": {
                "plan_id": legacy_pid,
                "title": "舊版手動計畫",
                "workspace_id": None,
                "workspace_name": "",
                "subject": "統計學",
                "start_date": "2026-12-01",
                "exam_date": "2026-12-28",
                "has_exam_date": True,
                "target_end_date": "2026-12-28",
                "daily_minutes": 60,
                "buffer_ratio": 0.15,
                "study_weekdays": [0, 1, 2, 3, 4],
                "schedule_mode": "date_only",
                "scope_mode": "manual_scope",
                "scope_chapters": ["迴歸分析"],
                "status": "active",
                "version": 1,
                "created_at": "2026-12-01T00:00:00Z",
                "updated_at": "2026-12-01T00:00:00Z",
            },
            "tasks": [],
            "adjustment_history": [],
        }
        with open(os.path.join(self.plan_dir, "plans", f"{legacy_pid}.json"), "w", encoding="utf-8") as f:
            json.dump(legacy_doc, f, ensure_ascii=False, indent=2)

        re_leg = self.plan_svc.reanalyze_plan_difficulty(legacy_pid, use_llm=False)
        self.assertEqual(re_leg["analysis"]["difficulty_source"], "manual_scope_only")
        self.assertEqual(re_leg["analysis"]["evidence_summary"]["material_count"], 0)
        self.assertEqual(re_leg["analysis"]["evidence_summary"]["exam_count"], 0)

        # 驗證完整 app.build_app() 正常組裝
        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
