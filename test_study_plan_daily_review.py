# test_study_plan_daily_review.py
"""StudyFlow Phase B：每日學習回顧與動態重新排程完整測試（涵蓋規格第九節全部 20 項案例）

嚴格測試原則：
1. 全部測試於獨立暫存目錄執行，絕不觸碰正式 data/ 目錄。
2. 嚴格 patch urllib.request.urlopen，0 次真實雲端 API 呼叫。
3. 完整覆蓋 20 項必測場景＋UI 控制器與完整 app.build_app() 驗證。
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
    SCOPE_GLOBAL_VAL,
    StudyPlanUIController,
    render_study_plan_page,
)


class TestStudyPlanDailyReviewAndReschedule(unittest.TestCase):
    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("每日回顧測試嚴禁呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_daily_review_")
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
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
            ai_practice_repository=self.ai_repo,
            ai_grading_service=AIGradingService(llm_client=self.fake_llm),
            workspace_service=self.ws_svc,
        )
        self.diag_svc = LearningDiagnosisService(
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            materials_loader=lambda: [],
        )
        self.style_repo = JsonTeacherStyleRepository(
            storage_dir=os.path.join(self.tmp_dir, "teacher_styles"), auto_recover=True
        )
        self.style_svc = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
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
            materials_loader=lambda: [],
            material_content_loader=lambda mid: {},
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
            llm_client=self.fake_llm,
        )
        self.ui_ctrl = StudyPlanUIController(study_plan_service=self.plan_svc)

    def tearDown(self):
        self._urlopen_patcher.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _create_base_plan(
        self,
        *,
        workspace_id=None,
        subject="統計學",
        start_date="2026-12-14",
        exam_date="2026-12-26",
        chapters=None,
        daily_minutes=120,
        schedule_mode="date_only",
        weekly_time_slots=None,
        break_minutes=10,
        difficulty="普通",
    ):
        return self.plan_svc.create_plan(
            workspace_id=workspace_id,
            subject=subject,
            start_date=start_date,
            exam_date=exam_date,
            selected_material_chapters=[],
            selected_exam_ids=[],
            manual_chapters=chapters or ["第一章 條件機率", "第二章 隨機變數", "第三章 常態分配"],
            daily_minutes=daily_minutes,
            study_weekdays=[0, 1, 2, 3, 4, 5, 6],
            schedule_mode=schedule_mode,
            weekly_time_slots=weekly_time_slots,
            break_minutes=break_minutes,
            user_confirmed_difficulty=difficulty,
            use_diagnosis=True,
        )

    # 1. 全部任務完成
    def test_01_all_tasks_completed_no_reschedule_needed(self):
        b = self._create_base_plan()
        pid = b["plan"]["plan_id"]
        ctx = self.plan_svc.get_daily_review_context(pid, review_date="2026-12-14")
        day_tasks = ctx["day_tasks"]
        self.assertGreater(len(day_tasks), 0)

        items = [
            {
                "task_id": t["task_id"],
                "review_status": "completed",
                "actual_minutes": t["estimated_minutes"],
                "user_note": "順利讀完",
            }
            for t in day_tasks
        ]
        prev = self.plan_svc.preview_daily_review_reschedule(pid, items, review_date="2026-12-14")
        self.assertFalse(prev["needs_reschedule"])
        self.assertEqual(prev["time_pressure_mode"], "sufficient")
        self.assertEqual(prev["progress_summary"]["completed_count"], len(day_tasks))
        self.assertEqual(prev["progress_summary"]["remaining_minutes_total"], 0)
        # 尚未確認前原計畫仍未改寫
        live_before = self.plan_svc.get_plan(pid)
        self.assertEqual(live_before["plan"]["version"], 1)
        self.assertEqual(live_before["tasks"][0]["status"], "pending")

        # 確認套用後任務標記完成並保留每日回顧紀錄
        res = self.plan_svc.apply_daily_review_preview(pid, prev, decision="accepted")
        self.assertTrue(res["applied"])
        saved = res["bundle"]
        for t in day_tasks:
            st_after = next(x for x in saved["tasks"] if x["task_id"] == t["task_id"])
            self.assertEqual(st_after["status"], "completed")
        self.assertEqual(len(saved["daily_reviews"]), 1)
        self.assertEqual(saved["daily_reviews"][0]["status"], "completed_no_replan")

    # 2. 全部任務尚未開始（不可全部硬塞今日，應自隔日起均衡重排）
    def test_02_all_tasks_not_started_rescheduled_from_next_day(self):
        b = self._create_base_plan()
        pid = b["plan"]["plan_id"]
        ctx = self.plan_svc.get_daily_review_context(pid, review_date="2026-12-14")
        day_tasks = ctx["day_tasks"]
        items = [
            {"task_id": t["task_id"], "review_status": "not_started", "actual_minutes": 0}
            for t in day_tasks
        ]
        prev = self.plan_svc.preview_daily_review_reschedule(pid, items, review_date="2026-12-14")
        self.assertTrue(prev["needs_reschedule"])
        self.assertEqual(prev["progress_summary"]["not_started_count"], len(day_tasks))
        # 所有未開始任務皆移至 >= 2026-12-15，且總任務數未暴增重複
        self.assertEqual(len(prev["after_tasks"]), len(prev["before_tasks"]))
        for t in day_tasks:
            after_t = next(x for x in prev["after_tasks"] if x["task_id"] == t["task_id"])
            self.assertGreaterEqual(after_t["scheduled_date"], "2026-12-15")
            self.assertEqual(after_t["delay_count"], 1)

    # 3 & 6. 部分完成與剩餘工作量（保留已完成部分 + 僅重排剩餘分鐘與子任務說明）
    def test_03_and_06_partially_completed_preserves_done_and_schedules_only_remaining(self):
        b = self._create_base_plan(daily_minutes=120)
        pid = b["plan"]["plan_id"]
        ctx = self.plan_svc.get_daily_review_context(pid, review_date="2026-12-14")
        target = ctx["day_tasks"][0]
        orig_mins = target["estimated_minutes"]

        items = [
            {
                "task_id": target["task_id"],
                "review_status": "partially_completed",
                "actual_minutes": 20,
                "completion_percent": 60,
                "remaining_minutes": 15,
                "remaining_subtask_note": "剩下最後 2 題條件機率證明",
                "user_note": "前半段觀念已懂",
            }
        ]
        prev = self.plan_svc.preview_daily_review_reschedule(pid, items, review_date="2026-12-14")
        self.assertTrue(prev["needs_reschedule"])

        # 原任務保留已完成部分（status=completed）
        orig_after = next(x for x in prev["after_tasks"] if x["task_id"] == target["task_id"])
        self.assertEqual(orig_after["status"], "completed")
        self.assertEqual(orig_after["completed_minutes"], 20)
        self.assertEqual(orig_after["completion_percent"], 60)

        # 衍生剩餘任務僅安排 15 分鐘（而非原完整時間），並保留 parent_task_id 與剩餘子任務說明
        rem_tasks = [x for x in prev["after_tasks"] if x.get("parent_task_id") == target["task_id"]]
        self.assertEqual(len(rem_tasks), 1)
        self.assertEqual(rem_tasks[0]["estimated_minutes"], 15)
        self.assertLess(rem_tasks[0]["estimated_minutes"], orig_mins + 1)
        self.assertIn("剩下最後 2 題條件機率證明", rem_tasks[0]["learning_goal"])
        self.assertGreaterEqual(rem_tasks[0]["scheduled_date"], "2026-12-15")

        # 驗證部分完成缺少比例與剩餘分鐘數會被拒絕
        with self.assertRaises(StudyPlanValidationError):
            self.plan_svc.preview_daily_review_reschedule(
                pid,
                [{"task_id": target["task_id"], "review_status": "partially_completed", "actual_minutes": 10}],
                review_date="2026-12-14",
            )

    # 4. 需要重新學習（建立高優先概念複習任務，區別於一般未開始）
    def test_04_needs_relearning_creates_high_priority_concept_review_followup(self):
        b = self._create_base_plan()
        pid = b["plan"]["plan_id"]
        ctx = self.plan_svc.get_daily_review_context(pid, review_date="2026-12-14")
        target = ctx["day_tasks"][0]

        items = [
            {
                "task_id": target["task_id"],
                "review_status": "needs_relearning",
                "actual_minutes": 25,
                "remaining_minutes": 35,
                "remaining_subtask_note": "公式推導完全卡關需從定義重讀",
            }
        ]
        prev = self.plan_svc.preview_daily_review_reschedule(pid, items, review_date="2026-12-14")
        self.assertTrue(prev["needs_reschedule"])
        self.assertEqual(prev["progress_summary"]["needs_relearning_count"], 1)

        orig_after = next(x for x in prev["after_tasks"] if x["task_id"] == target["task_id"])
        self.assertEqual(orig_after["status"], "skipped")
        self.assertEqual(orig_after["completed_minutes"], 25)

        rl_tasks = [x for x in prev["after_tasks"] if x.get("source_origin") == "daily_review_relearning"]
        self.assertEqual(len(rl_tasks), 1)
        self.assertEqual(rl_tasks[0]["parent_task_id"], target["task_id"])
        self.assertEqual(rl_tasks[0]["task_type"], "concept_review")
        self.assertEqual(rl_tasks[0]["priority"], "high")
        self.assertEqual(rl_tasks[0]["estimated_minutes"], 35)
        self.assertIn("重新學習補強：", rl_tasks[0]["title"])
        self.assertIn("公式推導完全卡關", rl_tasks[0]["learning_goal"])

    # 5, 7, 8. 多個任務未完成＋保留已完成任務＋重複提交每日回顧絕不重複生成任務
    def test_05_07_08_multiple_unfinished_preserve_completed_and_idempotent_no_duplicates(self):
        b = self._create_base_plan(daily_minutes=150)
        pid = b["plan"]["plan_id"]
        ctx = self.plan_svc.get_daily_review_context(pid, review_date="2026-12-14")
        day_tasks = ctx["day_tasks"]
        self.assertGreaterEqual(len(day_tasks), 3)

        # 先將第 1 筆標記為已完成
        self.plan_svc.complete_task(pid, day_tasks[0]["task_id"])

        # 混合回報：第 1 筆已完成、第 2 筆部分完成、第 3 筆未開始
        items = [
            {"task_id": day_tasks[0]["task_id"], "review_status": "completed", "actual_minutes": 30},
            {
                "task_id": day_tasks[1]["task_id"],
                "review_status": "partially_completed",
                "actual_minutes": 15,
                "remaining_minutes": 15,
            },
            {"task_id": day_tasks[2]["task_id"], "review_status": "not_started", "actual_minutes": 0},
        ]
        prev1 = self.plan_svc.preview_daily_review_reschedule(pid, items, review_date="2026-12-14")
        res1 = self.plan_svc.apply_daily_review_preview(pid, prev1, decision="accepted")
        count_after_1 = len(res1["bundle"]["tasks"])

        # 確認第 1 筆已完成任務永久保留為 completed，絕不回到待辦
        t0_after = next(x for x in res1["bundle"]["tasks"] if x["task_id"] == day_tasks[0]["task_id"])
        self.assertEqual(t0_after["status"], "completed")
        self.assertEqual(t0_after["scheduled_date"], "2026-12-14")

        # 針對同一日重複提交每日回顧（甚至微調剩餘分鐘數）-> 嚴格冪等，不可生成重複剩餘任務或重複回顧紀錄！
        items_repeat = copy.deepcopy(items)
        items_repeat[1]["remaining_minutes"] = 20
        prev2 = self.plan_svc.preview_daily_review_reschedule(pid, items_repeat, review_date="2026-12-14")
        res2 = self.plan_svc.apply_daily_review_preview(pid, prev2, decision="accepted")

        self.assertEqual(len(res2["bundle"]["tasks"]), count_after_1, "重複提交不可重複生成剩餘任務")
        rem_children = [x for x in res2["bundle"]["tasks"] if x.get("parent_task_id") == day_tasks[1]["task_id"]]
        self.assertEqual(len(rem_children), 1)
        self.assertEqual(rem_children[0]["estimated_minutes"], 20)
        self.assertEqual(len(res2["bundle"]["daily_reviews"]), 1, "同日回顧應更新而非產生重複紀錄")

    # 9, 10, 11, 12. 時間充足 / 時間緊張 / 考前時間不足優先順序 / 考前總複習保留
    def test_09_to_12_time_sufficiency_tiers_priority_and_sprint_preservation(self):
        # 9 & 12. 時間充足（16 天，每日 150 分）-> sufficient 且完整保留考前總複習
        b_ok = self._create_base_plan(
            start_date="2026-12-14",
            exam_date="2026-12-30",
            chapters=["第一章", "第二章"],
            daily_minutes=150,
        )
        pid_ok = b_ok["plan"]["plan_id"]
        t_ok = self.plan_svc.get_daily_review_context(pid_ok, review_date="2026-12-14")["day_tasks"][0]
        prev_ok = self.plan_svc.preview_daily_review_reschedule(
            pid_ok,
            [{"task_id": t_ok["task_id"], "review_status": "not_started", "actual_minutes": 0}],
            review_date="2026-12-14",
        )
        self.assertEqual(prev_ok["time_pressure_mode"], "sufficient")
        self.assertEqual(prev_ok["shortfall_minutes"], 0)
        self.assertFalse(prev_ok["exam_sprint_affected"])
        sprints_ok = [t for t in prev_ok["after_tasks"] if t["task_type"] == "exam_sprint_review"]
        self.assertEqual(len(sprints_ok), 1)
        self.assertLessEqual(sprints_ok[0]["scheduled_date"], "2026-12-30")

        # 10 & 11. 考前時間不足（僅剩 2 天、4 章困難科目、每日僅 45 分）-> insufficient、誠實列出缺口與優先順序、絕不擅自刪除章節或標記完成
        b_short = self._create_base_plan(
            start_date="2026-12-14",
            exam_date="2026-12-16",
            chapters=["第一章", "第二章", "第三章", "第四章"],
            daily_minutes=45,
            difficulty="困難",
        )
        pid_short = b_short["plan"]["plan_id"]
        orig_task_cnt = len(b_short["tasks"])
        day_ts = self.plan_svc.get_daily_review_context(pid_short, review_date="2026-12-14")["day_tasks"]
        prev_short = self.plan_svc.preview_daily_review_reschedule(
            pid_short,
            [{"task_id": t["task_id"], "review_status": "not_started", "actual_minutes": 0} for t in day_ts],
            review_date="2026-12-14",
        )
        self.assertEqual(prev_short["time_pressure_mode"], "insufficient")
        self.assertGreater(prev_short["shortfall_minutes"], 0)
        self.assertGreater(len(prev_short["priority_guidance"]["top_priority_essentials"]), 0)
        self.assertGreater(prev_short["priority_guidance"]["suggested_extra_daily_minutes"], 0)
        # 絕不可擅自刪除任務或把未完成任務標示為完成
        self.assertGreaterEqual(len(prev_short["after_tasks"]), orig_task_cnt)
        self.assertEqual(sum(1 for t in prev_short["after_tasks"] if t["status"] == "completed"), 0)

    # 13 & 14. 不同星期的可用時段限制＋日期與時間嚴格不得重疊
    def test_13_and_14_weekly_slot_restrictions_and_zero_time_overlap(self):
        weekly_slots = {
            "0": [{"start": "09:00", "end": "10:30"}, {"start": "19:00", "end": "20:30"}],
            # 週二(1)、週四(3)、週日(6) 關閉！
            "2": [{"start": "19:00", "end": "21:00"}],
            "4": [{"start": "19:00", "end": "21:00"}],
            "5": [{"start": "09:00", "end": "11:00"}],
        }
        b = self._create_base_plan(
            start_date="2026-12-14",  # 週一
            exam_date="2026-12-26",
            chapters=["堆疊", "佇列"],
            schedule_mode="date_and_time",
            weekly_time_slots=weekly_slots,
            break_minutes=10,
            difficulty="困難",
        )
        pid = b["plan"]["plan_id"]
        day_ts = self.plan_svc.get_daily_review_context(pid, review_date="2026-12-14")["day_tasks"]
        self.assertGreater(len(day_ts), 0)

        items = [
            {
                "task_id": day_ts[0]["task_id"],
                "review_status": "partially_completed",
                "actual_minutes": 15,
                "remaining_minutes": 25,
            }
        ] + [
            {"task_id": t["task_id"], "review_status": "not_started", "actual_minutes": 0}
            for t in day_ts[1:]
        ]
        prev = self.plan_svc.preview_daily_review_reschedule(pid, items, review_date="2026-12-14")
        res = self.plan_svc.apply_daily_review_preview(pid, prev, decision="accepted")

        by_day = defaultdict(list)
        for t in res["bundle"]["tasks"]:
            if t["status"] == "skipped":
                continue
            d = parse_iso_date(t["scheduled_date"])
            self.assertNotIn(d.weekday(), (1, 3, 6), msg=f"重排後絕不可排到關閉日：{t['scheduled_date']}")
            self.assertIsNotNone(t["start_time"])
            self.assertIsNotNone(t["end_time"])
            sm, em = parse_hhmm(t["start_time"]), parse_hhmm(t["end_time"])
            self.assertGreater(em, sm)
            self.assertTrue(
                any(parse_hhmm(s["start"]) <= sm and em <= parse_hhmm(s["end"]) for s in weekly_slots[str(d.weekday())])
            )
            by_day[t["scheduled_date"]].append((sm, em))

        for ds, ivs in by_day.items():
            ivs.sort(key=lambda x: x[0])
            for i in range(1, len(ivs)):
                self.assertLessEqual(ivs[i - 1][1], ivs[i][0], msg=f"{ds} 發生任務重疊")

    # 15, 16, 17, 18. 接受新計畫 / 修改後套用 / 取消保留原計畫 / 多次重排與版本追蹤
    def test_15_to_18_accept_modify_cancel_and_multi_version_tracking(self):
        b = self._create_base_plan(start_date="2026-12-14", exam_date="2026-12-28", daily_minutes=90)
        pid = b["plan"]["plan_id"]
        orig_snapshot = copy.deepcopy(b)
        day_ts = self.plan_svc.get_daily_review_context(pid, review_date="2026-12-14")["day_tasks"]

        items = [{"task_id": day_ts[0]["task_id"], "review_status": "not_started", "actual_minutes": 0}]
        prev = self.plan_svc.preview_daily_review_reschedule(pid, items, review_date="2026-12-14")

        # 17. 使用者取消並保留原計畫 -> 磁碟上版本、任務與日期 100% 不變
        res_cancel = self.plan_svc.apply_daily_review_preview(pid, prev, decision="kept_original")
        self.assertFalse(res_cancel["applied"])
        after_cancel = self.plan_svc.get_plan(pid)
        self.assertEqual(after_cancel["plan"]["version"], orig_snapshot["plan"]["version"])
        self.assertEqual(after_cancel["tasks"], orig_snapshot["tasks"])
        self.assertEqual(after_cancel["daily_reviews"], [])

        # 16. 使用者修改後再套用（增加每日時間 +30 分，並將該任務指定移至 2026-12-18 且優先度改為 high）
        res_mod = self.plan_svc.apply_daily_review_preview(
            pid,
            prev,
            decision="modified_and_applied",
            user_modifications={
                "extra_daily_minutes": 30,
                "task_overrides": {
                    day_ts[0]["task_id"]: {
                        "scheduled_date": "2026-12-18",
                        "priority": "high",
                    }
                },
            },
        )
        self.assertTrue(res_mod["applied"])
        self.assertEqual(res_mod["version_before"], 1)
        self.assertEqual(res_mod["version_after"], 2)
        mod_t = next(x for x in res_mod["bundle"]["tasks"] if x["task_id"] == day_ts[0]["task_id"])
        self.assertEqual(mod_t["scheduled_date"], "2026-12-18")
        self.assertEqual(mod_t["priority"], "high")
        self.assertEqual(res_mod["bundle"]["plan"]["daily_minutes"], 120)
        self.assertEqual(res_mod["bundle"]["daily_reviews"][0]["reschedule_decision"], "modified_and_applied")

        # 15 & 18. 隔日（2026-12-15）再次回顧並接受新計畫 -> 版本升至 v3、保留所有調整歷史與雙日回顧紀錄
        ctx_d2 = self.plan_svc.get_daily_review_context(pid, review_date="2026-12-15")
        self.assertGreater(len(ctx_d2["day_tasks"]), 0)
        t_d2 = ctx_d2["day_tasks"][0]
        prev_d2 = self.plan_svc.preview_daily_review_reschedule(
            pid,
            [{"task_id": t_d2["task_id"], "review_status": "needs_relearning", "actual_minutes": 15, "remaining_minutes": 25}],
            review_date="2026-12-15",
        )
        res_acc = self.plan_svc.apply_daily_review_preview(pid, prev_d2, decision="accepted")
        self.assertTrue(res_acc["applied"])
        self.assertEqual(res_acc["bundle"]["plan"]["version"], 3)
        self.assertEqual(len(res_acc["bundle"]["adjustment_history"]), 2)
        self.assertEqual(len(res_acc["bundle"]["daily_reviews"]), 2)

    # 19 & 20. Workspace 資料隔離、跨模組無重複寫入、舊版 JSON 相容與 UI 驗證
    def test_19_and_20_workspace_isolation_legacy_compat_and_ui_integration(self):
        # 19. Workspace 隔離 + 錯題紀錄不因排程調整而消失或重複建立
        ws_a = self.ws_svc.create_workspace("課程 A")["workspace"]["workspace_id"]
        ws_b = self.ws_svc.create_workspace("課程 B")["workspace"]["workspace_id"]
        wq = self.wrong_svc.record_wrong_question(
            exam_id="ex-1",
            question_id="q-1",
            subject="統計學",
            question_data={"stem": "計算條件機率 P(A|B)"},
            topic="條件機率",
            workspace_id=ws_a,
        )
        b_a = self._create_base_plan(workspace_id=ws_a, subject="統計學", chapters=["條件機率"])
        b_b = self._create_base_plan(workspace_id=ws_b, subject="物理", chapters=["力學"])

        pid_a = b_a["plan"]["plan_id"]
        t_a = self.plan_svc.get_daily_review_context(pid_a, review_date="2026-12-14")["day_tasks"][0]
        prev_a = self.plan_svc.preview_daily_review_reschedule(
            pid_a,
            [{"task_id": t_a["task_id"], "review_status": "not_started", "actual_minutes": 0}],
            review_date="2026-12-14",
        )
        self.plan_svc.apply_daily_review_preview(pid_a, prev_a, decision="accepted")

        # 確認 Workspace B 計畫完全不受影響，且錯題數維持剛好 1 筆無消失無複製
        loaded_b = self.plan_svc.get_plan(b_b["plan"]["plan_id"])
        self.assertEqual(loaded_b["plan"]["version"], 1)
        self.assertEqual(loaded_b["daily_reviews"], [])
        wrongs_a = self.wrong_svc.list_wrong_questions(workspace_id=ws_a)
        self.assertEqual(len(wrongs_a), 1)
        wq_id = (
            wq["item"]["wrong_id"]
            if isinstance(wq.get("item"), dict)
            else (wq["record"]["wrong_id"] if isinstance(wq.get("record"), dict) else wq.get("wrong_id"))
        )
        self.assertEqual(wrongs_a[0]["wrong_id"], wq_id)

        # 20. 舊版 v1 JSON（完全不含 daily_reviews 與 parent_task_id）可無痛讀取並執行每日回顧
        legacy_pid = "legacy-v1-daily-review-001"
        legacy_doc = {
            "schema_version": 1,
            "plan": {
                "plan_id": legacy_pid,
                "title": "舊版相容計畫",
                "workspace_id": None,
                "subject": "微積分",
                "start_date": "2026-12-14",
                "exam_date": "2026-12-24",
                "has_exam_date": True,
                "target_end_date": "2026-12-24",
                "daily_minutes": 60,
                "buffer_ratio": 0.15,
                "study_weekdays": [0, 1, 2, 3, 4, 5, 6],
                "scope_chapters": ["極限與連續"],
                "status": "active",
                "version": 1,
                "created_at": "2026-12-14T00:00:00Z",
                "updated_at": "2026-12-14T00:00:00Z",
            },
            "tasks": [
                {
                    "task_id": "leg-t1",
                    "plan_id": legacy_pid,
                    "title": "舊版閱讀任務",
                    "task_type": "material_reading",
                    "subject": "微積分",
                    "chapter": "極限與連續",
                    "learning_goal": "讀完極限定義",
                    "scheduled_date": "2026-12-14",
                    "original_date": "2026-12-14",
                    "estimated_minutes": 30,
                    "priority": "high",
                    "priority_score": 70.0,
                    "status": "pending",
                }
            ],
            "adjustment_history": [],
        }
        with open(os.path.join(self.plan_dir, "plans", f"{legacy_pid}.json"), "w", encoding="utf-8") as f:
            json.dump(legacy_doc, f, ensure_ascii=False, indent=2)

        loaded_leg = self.plan_svc.get_plan(legacy_pid)
        self.assertIsNotNone(loaded_leg)
        self.assertEqual(loaded_leg["daily_reviews"], [])

        # UI 控制器完整流程驗證（載入 -> 預覽 -> 接受 -> 刷新行事曆）
        widget_json = self.ui_ctrl.build_daily_review_payload_json(legacy_pid, review_date="2026-12-14")
        parsed_w = json.loads(widget_json)
        self.assertEqual(len(parsed_w["items"]), 1)
        parsed_w["items"][0]["review_status"] = "partially_completed"
        parsed_w["items"][0]["actual_minutes"] = 15
        parsed_w["items"][0]["remaining_minutes"] = 15

        ui_prev = self.ui_ctrl.handle_preview_daily_review(
            legacy_pid, json.dumps(parsed_w, ensure_ascii=False), review_date="2026-12-14"
        )
        self.assertTrue(ui_prev["ok"])
        self.assertIn("原本任務安排", ui_prev["preview_html"])
        self.assertIn("新任務安排", ui_prev["preview_html"])

        ui_applied = self.ui_ctrl.handle_apply_daily_review(
            scope_value=SCOPE_GLOBAL_VAL,
            plan_id=legacy_pid,
            preview_payload=ui_prev["preview"],
            decision="accepted",
            calendar_mode=CALENDAR_VIEW_WEEK,
            anchor_date="2026-12-14",
        )
        self.assertTrue(ui_applied["clear_preview"])
        self.assertIn("已確認並套用新讀書計畫", ui_applied["notice_html"])
        self.assertIn("舊版閱讀任務（剩餘部分）", ui_applied["calendar_html"])

        # 驗證完整頁與 app.build_app() 正常組裝
        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["讀書規劃"], value="讀書規劃")
            render_study_plan_page(app_blocks=demo, nav_radio=nav, controller=self.ui_ctrl)
        dr_widget = next(
            (c for c in demo.blocks.values() if isinstance(c, gr.HTML) and getattr(c, "elem_id", "") == "sf-daily-review-widget"),
            None,
        )
        self.assertIsNotNone(dr_widget)

        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
