import json
import os
import tempfile
import unittest
from datetime import date, timedelta

from app import build_app, create_fastapi_app
from src.data.study_plan_models import (
    build_study_plan_bundle,
    build_study_plan_meta,
    build_study_task,
)
from src.data.user_storage_context import build_user_practice_stack
from src.ui.components.notification_widget import (
    NotificationUIController,
    format_unread_badge_text,
    render_notification_bell_html,
)
from src.ui.styles import CUSTOM_CSS, LIGHT_MODE_HEAD


def _seed_plan(stack: dict, *, plan_id: str, title: str, subject: str, exam_date: str, tasks: list):
    plan = build_study_plan_meta(
        {
            "plan_id": plan_id,
            "title": title,
            "subject": subject,
            "exam_date": exam_date,
            "status": "active",
        }
    )
    built_tasks = [build_study_task(t, plan_id=plan_id) for t in tasks]
    bundle = build_study_plan_bundle(plan, tasks=built_tasks)
    stack["study_plan_service"].repository.save_plan(bundle)


class TestNotificationUI(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_data_dir = os.path.join(self.tmpdir.name, "data")
        os.makedirs(self.base_data_dir, exist_ok=True)
        self.ctrl = NotificationUIController(base_data_dir=self.base_data_dir)
        self.user_a = {"is_authenticated": True, "user_id": "usr-nui-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-nui-b02"}
        self.guest_1 = {"is_authenticated": False, "guest_session_id": "guest-nui111"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_bell_badge_rules_zero_normal_and_over_99(self):
        self.assertEqual(format_unread_badge_text(0), "")
        self.assertEqual(format_unread_badge_text(7), "7")
        self.assertEqual(format_unread_badge_text(99), "99")
        self.assertEqual(format_unread_badge_text(100), "99+")
        self.assertEqual(format_unread_badge_text(250), "99+")

        html_zero = render_notification_bell_html(0)
        self.assertNotIn("sf-notif-badge", html_zero)
        html_five = render_notification_bell_html(5)
        self.assertIn("sf-notif-badge", html_five)
        self.assertIn(">5<", html_five)
        html_many = render_notification_bell_html(120)
        self.assertIn(">99+<", html_many)

    def test_02_open_mark_read_dismiss_navigate_and_account_switch_isolation(self):
        today = date.today()
        exam_str = (today + timedelta(days=2)).isoformat()
        stack_a = build_user_practice_stack(self.user_a, base_data_dir=self.base_data_dir)
        _seed_plan(
            stack_a,
            plan_id="plan-ui-a",
            title="經濟學期末",
            subject="經濟學",
            exam_date=exam_str,
            tasks=[
                {
                    "task_id": "t-today-1",
                    "title": "複習供需彈性",
                    "scheduled_date": today.isoformat(),
                    "status": "pending",
                }
            ],
        )

        # 1. 開啟抽屜取得最新通知（2 則未讀：考試提醒 + 今日任務）
        drawer_upd, bg_upd, bell, header, list_html, owner = self.ctrl.handle_open_drawer(self.user_a)
        self.assertTrue(drawer_upd["visible"])
        self.assertTrue(bg_upd["visible"])
        self.assertIn(">2<", bell)
        self.assertIn("2 則未讀", header)
        self.assertIn("考試提醒", list_html)
        self.assertIn("今日任務", list_html)
        self.assertEqual(owner, "usr-nui-a01")

        # 2. 單則標記已讀
        exam_nid = f"exam:plan-ui-a:{exam_str}"
        _, _, bell2, header2, _, _owner2, _nav2 = self.ctrl.handle_item_action(
            json.dumps({"action": "mark_read", "nid": exam_nid}),
            self.user_a,
        )
        self.assertIn(">1<", bell2)
        self.assertIn("1 則未讀", header2)

        # 3. 點擊通知導向 target_page（「讀書規劃」）並自動關閉抽屜與標記已讀
        today_nid = f"today:plan-ui-a:t-today-1:{today.isoformat()}"
        dr3, bg3, bell3, header3, _, _, nav3 = self.ctrl.handle_item_action(
            json.dumps({"action": "navigate", "nid": today_nid, "target": "讀書規劃"}),
            self.user_a,
        )
        self.assertFalse(dr3["visible"])
        self.assertFalse(bg3["visible"])
        self.assertEqual(nav3, "讀書規劃")
        self.assertNotIn("sf-notif-badge", bell3)
        self.assertIn("已全部讀完", header3)

        # 4. 忽略通知後不再顯示
        _, _, _, _, list_after_dismiss, _, _ = self.ctrl.handle_item_action(
            json.dumps({"action": "dismiss", "nid": exam_nid}),
            self.user_a,
        )
        self.assertNotIn(exam_nid, list_after_dismiss)

        # 5. 切換至 Google User B 或 Guest 1 或無效身分：完全隔離、無舊通知
        for other in (self.user_b, self.guest_1, None, {"is_authenticated": True, "user_id": "default"}):
            _, _, obell, oheader, olist, _ = self.ctrl.handle_open_drawer(other)
            self.assertNotIn("sf-notif-badge", obell)
            self.assertIn("目前沒有新通知", olist)
            self.assertNotIn("經濟學期末", olist)

    def test_03_build_app_and_styles_bridge_intact(self):
        self.assertIn("__sfOpenNotifDrawer", LIGHT_MODE_HEAD)
        self.assertIn("__sfNotifAction", LIGHT_MODE_HEAD)
        self.assertIn(".sf-notif-bell-wrap", CUSTOM_CSS)
        self.assertIn(".sf-notif-drawer", CUSTOM_CSS)
        app_blocks = build_app()
        self.assertIsNotNone(app_blocks)
        fa = create_fastapi_app()
        self.assertIsNotNone(fa)


if __name__ == "__main__":
    unittest.main()
