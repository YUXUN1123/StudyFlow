import os
import tempfile
import unittest
from datetime import date, timedelta

from src.data.guest_cleanup_service import delete_guest_session_data
from src.data.notification_service import (
    NOTIFICATION_STATE_FILENAME,
    NotificationService,
)
from src.data.study_plan_models import (
    build_adjustment_record,
    build_study_plan_bundle,
    build_study_plan_meta,
    build_study_task,
)
from src.data.user_storage_context import build_user_practice_stack


def _save_plan_bundle(
    stack: dict,
    *,
    plan_id: str,
    title: str,
    subject: str,
    exam_date: str | None,
    workspace_id: str | None = None,
    workspace_name: str = "",
    status: str = "active",
    tasks: list | None = None,
    adjustments: list | None = None,
) -> dict:
    plan = build_study_plan_meta(
        {
            "plan_id": plan_id,
            "title": title,
            "subject": subject,
            "workspace_id": workspace_id,
            "workspace_name": workspace_name,
            "exam_date": exam_date,
            "status": status,
        }
    )
    built_tasks = [build_study_task(t, plan_id=plan_id) for t in (tasks or [])]
    built_adjs = [build_adjustment_record(a) for a in (adjustments or [])]
    bundle = build_study_plan_bundle(
        plan,
        tasks=built_tasks,
        adjustment_history=built_adjs,
    )
    return stack["study_plan_service"].repository.save_plan(bundle)


class TestNotificationService(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_data_dir = os.path.join(self.tmpdir.name, "data")
        os.makedirs(self.base_data_dir, exist_ok=True)

        self.today = date(2026, 12, 18)
        self.user_a = {"is_authenticated": True, "user_id": "usr-notif-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-notif-b02"}
        self.guest_1 = {"is_authenticated": False, "guest_session_id": "guest-nf1111"}
        self.guest_2 = {"is_authenticated": False, "guest_session_id": "guest-nf2222"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_all_four_notification_types_derived_from_real_services(self):
        stack = build_user_practice_stack(self.user_a, base_data_dir=self.base_data_dir)
        ws = stack["workspace_service"].create_workspace(name="經濟學課程", owner_user_id="usr-notif-a01")["workspace"]

        _save_plan_bundle(
            stack,
            plan_id="plan-econ-1",
            title="個體經濟學期末考",
            subject="經濟學",
            workspace_id=ws["workspace_id"],
            exam_date=(self.today + timedelta(days=3)).isoformat(),
            tasks=[
                {
                    "task_id": "t-overdue",
                    "title": "複習消費者剩餘",
                    "scheduled_date": (self.today - timedelta(days=2)).isoformat(),
                    "status": "pending",
                },
                {
                    "task_id": "t-today",
                    "title": "練習彈性計算題",
                    "scheduled_date": self.today.isoformat(),
                    "status": "pending",
                    "estimated_minutes": 45,
                },
            ],
            adjustments=[
                {
                    "adjustment_id": "adj-001",
                    "timestamp": f"{(self.today - timedelta(days=1)).isoformat()}T09:00:00+00:00",
                    "reason": "依昨日進度自動將 1 筆任務延後至明天",
                }
            ],
        )

        res = NotificationService.list_notifications(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        types = {n["type"] for n in res["notifications"]}
        self.assertEqual(types, {"exam_upcoming", "task_overdue", "task_today", "plan_adjusted"})
        self.assertEqual(res["unread_count"], 4)
        self.assertEqual(res["total_count"], 4)
        # 驗證能透過 WorkspaceService 解析真實課程名稱
        for n in res["notifications"]:
            self.assertEqual(n["workspace_name"], "經濟學課程")
            self.assertEqual(n["subject"], "經濟學")
            self.assertFalse(n["is_read"])

    def test_02_completed_tasks_and_far_exam_and_old_adjustment_not_notified(self):
        stack = build_user_practice_stack(self.user_a, base_data_dir=self.base_data_dir)
        _save_plan_bundle(
            stack,
            plan_id="plan-far",
            title="下學期微積分",
            subject="微積分",
            exam_date=(self.today + timedelta(days=10)).isoformat(),  # 超過 7 天
            tasks=[
                {
                    "task_id": "t-done-old",
                    "title": "已完成舊任務",
                    "scheduled_date": (self.today - timedelta(days=3)).isoformat(),
                    "status": "completed",
                },
                {
                    "task_id": "t-done-today",
                    "title": "已完成今日任務",
                    "scheduled_date": self.today.isoformat(),
                    "status": "completed",
                },
                {
                    "task_id": "t-skipped",
                    "title": "已略過任務",
                    "scheduled_date": (self.today - timedelta(days=1)).isoformat(),
                    "status": "skipped",
                },
                {
                    "task_id": "t-future",
                    "title": "未來任務",
                    "scheduled_date": (self.today + timedelta(days=2)).isoformat(),
                    "status": "pending",
                },
            ],
            adjustments=[
                {
                    "adjustment_id": "adj-old",
                    "timestamp": f"{(self.today - timedelta(days=5)).isoformat()}T08:00:00+00:00",  # 超過 3 天
                    "reason": "五天前的舊調整",
                }
            ],
        )

        res = NotificationService.list_notifications(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(res["notifications"], [])
        self.assertEqual(res["unread_count"], 0)

    def test_03_deduplication_and_read_state_persistence_across_reload(self):
        stack = build_user_practice_stack(self.user_a, base_data_dir=self.base_data_dir)
        _save_plan_bundle(
            stack,
            plan_id="plan-dedup",
            title="統計學期中",
            subject="統計學",
            exam_date=self.today.isoformat(),
            tasks=[
                {
                    "task_id": "t-1",
                    "title": "貝氏定理練習",
                    "scheduled_date": self.today.isoformat(),
                    "status": "pending",
                }
            ],
            adjustments=[
                {
                    "adjustment_id": "adj-dup",
                    "timestamp": f"{self.today.isoformat()}T02:00:00+00:00",
                    "reason": "重排 1",
                },
                {
                    "adjustment_id": "adj-dup",
                    "timestamp": f"{self.today.isoformat()}T02:00:00+00:00",
                    "reason": "重複調整 ID",
                },
            ],
        )

        first = NotificationService.list_notifications(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        ids = [n["notification_id"] for n in first["notifications"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 3)  # exam_upcoming + task_today + plan_adjusted (去重)

        # 標記單筆已讀，重新查詢（模擬重整／重新登入）仍為已讀
        target_id = ids[0]
        self.assertTrue(
            NotificationService.mark_as_read(self.user_a, target_id, base_data_dir=self.base_data_dir)
        )
        reloaded = NotificationService.list_notifications(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(reloaded["unread_count"], 2)
        by_id = {n["notification_id"]: n for n in reloaded["notifications"]}
        self.assertTrue(by_id[target_id]["is_read"])
        self.assertTrue(bool(by_id[target_id]["read_at"]))

        # 全部標記已讀
        marked = NotificationService.mark_all_as_read(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(marked, 2)
        self.assertEqual(
            NotificationService.get_unread_count(
                self.user_a, today=self.today, base_data_dir=self.base_data_dir
            ),
            0,
        )

    def test_04_task_complete_reschedule_exam_change_and_archive_update_notifications(self):
        stack = build_user_practice_stack(self.user_a, base_data_dir=self.base_data_dir)
        orig_exam = (self.today + timedelta(days=4)).isoformat()
        _save_plan_bundle(
            stack,
            plan_id="plan-dyn",
            title="資料結構",
            subject="資料結構",
            exam_date=orig_exam,
            tasks=[
                {
                    "task_id": "t-ov",
                    "title": "二元樹走訪",
                    "scheduled_date": (self.today - timedelta(days=1)).isoformat(),
                    "status": "pending",
                },
                {
                    "task_id": "t-td",
                    "title": "堆疊實作",
                    "scheduled_date": self.today.isoformat(),
                    "status": "pending",
                },
            ],
        )

        # 標記 t-td 已讀
        td_key = f"today:plan-dyn:t-td:{self.today.isoformat()}"
        NotificationService.mark_as_read(self.user_a, td_key, base_data_dir=self.base_data_dir)

        # 1) 完成 t-ov、將 t-td 改期至後天、變更考試日期至 6 天後
        new_exam = (self.today + timedelta(days=6)).isoformat()
        _save_plan_bundle(
            stack,
            plan_id="plan-dyn",
            title="資料結構",
            subject="資料結構",
            exam_date=new_exam,
            tasks=[
                {
                    "task_id": "t-ov",
                    "title": "二元樹走訪",
                    "scheduled_date": (self.today - timedelta(days=1)).isoformat(),
                    "status": "completed",
                },
                {
                    "task_id": "t-td",
                    "title": "堆疊實作",
                    "scheduled_date": (self.today + timedelta(days=2)).isoformat(),
                    "status": "pending",
                },
            ],
        )

        updated = NotificationService.list_notifications(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        upd_ids = [n["notification_id"] for n in updated["notifications"]]
        self.assertEqual(upd_ids, [f"exam:plan-dyn:{new_exam}"])
        self.assertNotIn(f"exam:plan-dyn:{orig_exam}", upd_ids)
        self.assertNotIn(td_key, upd_ids)

        # 標記新考試通知已讀後執行 prune_stale_keys：舊 td_key 被清掉，新 exam key 必須保留已讀
        new_exam_key = f"exam:plan-dyn:{new_exam}"
        NotificationService.mark_as_read(self.user_a, new_exam_key, base_data_dir=self.base_data_dir)
        removed = NotificationService.prune_stale_keys(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(removed, 1)
        after_prune = NotificationService.list_notifications(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(after_prune["unread_count"], 0)
        self.assertTrue(after_prune["notifications"][0]["is_read"])

        # 2) 封存計畫後，不再產生通知
        _save_plan_bundle(
            stack,
            plan_id="plan-dyn",
            title="資料結構",
            subject="資料結構",
            exam_date=new_exam,
            status="archived",
        )
        archived_res = NotificationService.list_notifications(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(archived_res["notifications"], [])

    def test_05_google_users_and_guests_strictly_isolated_and_guest_cleanup_removes_state(self):
        # Google A 建立通知
        stack_a = build_user_practice_stack(self.user_a, base_data_dir=self.base_data_dir)
        _save_plan_bundle(
            stack_a,
            plan_id="plan-a",
            title="Alice 計畫",
            subject="統計學",
            exam_date=(self.today + timedelta(days=2)).isoformat(),
        )

        # Guest 1 建立通知並標記已讀
        stack_g1 = build_user_practice_stack(self.guest_1, base_data_dir=self.base_data_dir)
        _save_plan_bundle(
            stack_g1,
            plan_id="plan-g1",
            title="訪客 1 計畫",
            subject="微積分",
            exam_date=(self.today + timedelta(days=1)).isoformat(),
        )
        g1_key = f"exam:plan-g1:{(self.today + timedelta(days=1)).isoformat()}"
        NotificationService.mark_as_read(self.guest_1, g1_key, base_data_dir=self.base_data_dir)
        g1_state_file = os.path.join(
            self.base_data_dir, "guest_sessions", "guest-nf1111", NOTIFICATION_STATE_FILENAME
        )
        self.assertTrue(os.path.isfile(g1_state_file))

        # Google B 看不到 A，也看不到 Guest 1
        res_b = NotificationService.list_notifications(
            self.user_b, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(res_b["notifications"], [])
        self.assertEqual(res_b["unread_count"], 0)

        # Guest 2 看不到 Guest 1，也看不到 Google A
        res_g2 = NotificationService.list_notifications(
            self.guest_2, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(res_g2["notifications"], [])
        self.assertEqual(res_g2["unread_count"], 0)

        # 訪客 1 經既有清理服務清除後，其 notifications_state.json 一併刪除，且不影響 Google A
        cleanup = delete_guest_session_data("guest-nf1111", base_data_dir=self.base_data_dir)
        self.assertTrue(cleanup["deleted"])
        self.assertFalse(os.path.exists(g1_state_file))

        res_a_after = NotificationService.list_notifications(
            self.user_a, today=self.today, base_data_dir=self.base_data_dir
        )
        self.assertEqual(res_a_after["unread_count"], 1)
        self.assertEqual(res_a_after["notifications"][0]["plan_id"], "plan-a")

    def test_06_invalid_identity_returns_empty_and_never_reads_or_writes_any_data(self):
        invalid_idents = [
            None,
            {},
            {"is_authenticated": True, "user_id": ""},
            {"is_authenticated": True, "user_id": "default"},
            {"is_authenticated": False, "guest_session_id": ""},
            {"is_authenticated": False, "guest_session_id": "../local"},
        ]
        for bad in invalid_idents:
            res = NotificationService.list_notifications(
                bad, today=self.today, base_data_dir=self.base_data_dir
            )
            self.assertEqual(res["notifications"], [])
            self.assertEqual(res["unread_count"], 0)
            self.assertIsNone(res["owner_id"])
            self.assertFalse(
                NotificationService.mark_as_read(bad, "exam:x:2026-12-20", base_data_dir=self.base_data_dir)
            )
            self.assertEqual(
                NotificationService.mark_all_as_read(bad, today=self.today, base_data_dir=self.base_data_dir),
                0,
            )
            self.assertFalse(
                NotificationService.dismiss_notification(bad, "exam:x:2026-12-20", base_data_dir=self.base_data_dir)
            )
        # 確認沒有在 data/local/ 建立任何檔案
        self.assertFalse(os.path.exists(os.path.join(self.base_data_dir, "local")))


if __name__ == "__main__":
    unittest.main()
