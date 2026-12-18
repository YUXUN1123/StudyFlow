"""StudyFlow Web Push 階段 3：背景排程 Worker 離線自動化測試（全 Mock，不呼叫真實 Push Service）。"""

import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

from src.data.notification_service import NotificationService
from src.data.push_subscription_repository import PushSubscriptionRepository
from src.data.study_plan_models import (
    build_study_plan_bundle,
    build_study_plan_meta,
    build_study_task,
)
from src.data.user_repository import UserRepository
from src.data.user_storage_context import build_user_practice_stack
from src.data.web_push_service import WebPushService
from src.data.web_push_worker import WebPushSchedulerWorker


def _sample_sub(endpoint: str) -> dict:
    return {
        "endpoint": endpoint,
        "keys": {
            "p256dh": "BEl62iUYgUivxIkv69yViEuiBIa-Ib9-SkvMeAtA3LFgDzkrxZJjSgSnfckjBJuBkr3qBUYIHBQFLXYp5Nksh8U",
            "auth": "tBHItJI5svbpez7KI4CCXg",
        },
    }


class _FakeHTTPExc(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class TestWebPushWorker(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_repo = UserRepository(storage_dir=os.path.join(self.tmpdir.name, "auth_users"))
        self.today = date(2026, 12, 18)
        self.vapid_env = {
            "VAPID_PUBLIC_KEY": "TEST_VAPID_PUB_KEY",
            "VAPID_PRIVATE_KEY": "TEST_VAPID_PRIV_KEY_SECRET",
            "VAPID_SUBJECT": "mailto:worker@example.com",
        }

    def tearDown(self):
        self.tmpdir.cleanup()

    def _create_user_with_plan(
        self,
        *,
        google_sub: str,
        email: str,
        plan_title: str,
        subject: str,
        exam_offset_days: int = 3,
    ) -> dict:
        profile = self.user_repo.upsert_google_user(
            google_sub=google_sub,
            email=email,
            display_name=email.split("@")[0],
        )
        ident = {"is_authenticated": True, "user_id": profile["user_id"]}
        stack = build_user_practice_stack(ident, base_data_dir=self.tmpdir.name)
        sps = stack["study_plan_service"]
        exam_date_str = (self.today + timedelta(days=exam_offset_days)).isoformat()
        plan_id = f"plan-{google_sub}"
        plan = build_study_plan_meta(
            {
                "plan_id": plan_id,
                "title": plan_title,
                "subject": subject,
                "exam_date": exam_date_str,
                "status": "active",
            }
        )
        task = build_study_task(
            {
                "title": f"{subject} 今日複習任務",
                "scheduled_date": self.today.isoformat(),
                "task_type": "review",
                "status": "pending",
                "estimated_minutes": 30,
            },
            plan_id=plan_id,
        )
        bundle = build_study_plan_bundle(plan, tasks=[task])
        sps.repository.save_plan(bundle)
        return ident

    def test_01_authenticated_user_receives_push_and_dedup_prevents_duplicates(self):
        ident_a = self._create_user_with_plan(
            google_sub="sub-w-1",
            email="a@example.com",
            plan_title="微積分期末",
            subject="微積分",
        )
        dev = WebPushService.register_device(
            ident_a,
            _sample_sub("https://push.example/u1-d1"),
            device_label="Win Chrome",
            base_data_dir=self.tmpdir.name,
        )
        sent_calls = []

        def fake_sender(**kwargs):
            sent_calls.append(kwargs)
            return {"status_code": 201}

        worker = WebPushSchedulerWorker(
            user_repository=self.user_repo,
            base_data_dir=self.tmpdir.name,
            retry_backoff_seconds=0,
            sender=fake_sender,
        )

        with patch.dict(os.environ, self.vapid_env, clear=False):
            # 第 1 次掃描：應收到 exam_upcoming + task_today（共 2 則）
            res1 = worker.run_once(today=self.today)
            self.assertTrue(res1["enabled"])
            self.assertEqual(res1["users_checked"], 1)
            self.assertEqual(res1["sent_count"], 2)
            self.assertEqual(len(sent_calls), 2)

            # 確認推播未改動站內通知的已讀狀態
            listing = NotificationService.list_notifications(
                ident_a, today=self.today, base_data_dir=self.tmpdir.name
            )
            self.assertEqual(listing["unread_count"], 2)

            # 第 2 次掃描：同一通知不得重複推送到同一裝置
            res2 = worker.run_once(today=self.today)
            self.assertEqual(res2["sent_count"], 0)
            self.assertEqual(res2["skipped_count"], 2)
            self.assertEqual(len(sent_calls), 2)
            self.assertIsNotNone(dev["subscription_id"])

    def test_02_guest_never_receives_push(self):
        # 建立訪客資料與讀書計畫（但未註冊於 UserRepository）
        guest_ident = {"is_authenticated": False, "guest_session_id": "guest-worker-test-001"}
        stack = build_user_practice_stack(guest_ident, base_data_dir=self.tmpdir.name)
        plan = build_study_plan_meta(
            {
                "plan_id": "plan-guest-1",
                "title": "訪客讀書計畫",
                "subject": "統計學",
                "exam_date": (self.today + timedelta(days=2)).isoformat(),
                "status": "active",
            }
        )
        stack["study_plan_service"].repository.save_plan(
            build_study_plan_bundle(plan, tasks=[])
        )

        sent_calls = []
        worker = WebPushSchedulerWorker(
            user_repository=self.user_repo,
            base_data_dir=self.tmpdir.name,
            sender=lambda **kw: sent_calls.append(kw),
        )
        with patch.dict(os.environ, self.vapid_env, clear=False):
            res = worker.run_once(today=self.today)
            self.assertEqual(res["users_checked"], 0)
            self.assertEqual(res["sent_count"], 0)
            self.assertEqual(len(sent_calls), 0)

    def test_03_multi_device_delivery_and_cross_user_isolation(self):
        ident_a = self._create_user_with_plan(
            google_sub="sub-w-a",
            email="a@example.com",
            plan_title="線性代數",
            subject="線性代數",
        )
        ident_b = self._create_user_with_plan(
            google_sub="sub-w-b",
            email="b@example.com",
            plan_title="經濟學",
            subject="經濟學",
        )
        WebPushService.register_device(
            ident_a, _sample_sub("https://push.example/a-pc"), device_label="A PC", base_data_dir=self.tmpdir.name
        )
        WebPushService.register_device(
            ident_a, _sample_sub("https://push.example/a-phone"), device_label="A Phone", base_data_dir=self.tmpdir.name
        )
        WebPushService.register_device(
            ident_b, _sample_sub("https://push.example/b-ipad"), device_label="B iPad", base_data_dir=self.tmpdir.name
        )

        delivered_by_endpoint = {}

        def fake_sender(**kwargs):
            ep = kwargs["subscription_info"]["endpoint"]
            delivered_by_endpoint.setdefault(ep, []).append(kwargs["data"])
            return {"status_code": 201}

        worker = WebPushSchedulerWorker(
            user_repository=self.user_repo,
            base_data_dir=self.tmpdir.name,
            sender=fake_sender,
        )
        with patch.dict(os.environ, self.vapid_env, clear=False):
            res = worker.run_once(today=self.today)
            self.assertEqual(res["users_checked"], 2)
            # User A 有 2 則通知 × 2 台裝置 = 4；User B 有 2 則通知 × 1 台裝置 = 2；共 6
            self.assertEqual(res["sent_count"], 6)

        # User A 兩台裝置只收到線性代數，絕不含經濟學
        for ep in ("https://push.example/a-pc", "https://push.example/a-phone"):
            self.assertEqual(len(delivered_by_endpoint[ep]), 2)
            joined = " ".join(delivered_by_endpoint[ep])
            self.assertIn("線性代數", joined)
            self.assertNotIn("經濟學", joined)

        # User B 裝置只收到經濟學，絕不含線性代數
        self.assertEqual(len(delivered_by_endpoint["https://push.example/b-ipad"]), 2)
        joined_b = " ".join(delivered_by_endpoint["https://push.example/b-ipad"])
        self.assertIn("經濟學", joined_b)
        self.assertNotIn("線性代數", joined_b)

    def test_04_single_device_failure_retry_cap_and_410_cleanup(self):
        ident_a = self._create_user_with_plan(
            google_sub="sub-w-fail",
            email="fail@example.com",
            plan_title="資料結構",
            subject="資料結構",
        )
        d_ok = WebPushService.register_device(
            ident_a, _sample_sub("https://push.example/ok"), device_label="OK", base_data_dir=self.tmpdir.name
        )
        d_flaky = WebPushService.register_device(
            ident_a, _sample_sub("https://push.example/flaky"), device_label="Flaky", base_data_dir=self.tmpdir.name
        )
        d_gone = WebPushService.register_device(
            ident_a, _sample_sub("https://push.example/gone"), device_label="Gone", base_data_dir=self.tmpdir.name
        )

        attempts_by_ep = {}

        def fake_sender(**kwargs):
            ep = kwargs["subscription_info"]["endpoint"]
            attempts_by_ep[ep] = attempts_by_ep.get(ep, 0) + 1
            if ep == "https://push.example/gone":
                raise _FakeHTTPExc(410)
            if ep == "https://push.example/flaky":
                raise _FakeHTTPExc(500)
            return {"status_code": 201}

        worker = WebPushSchedulerWorker(
            user_repository=self.user_repo,
            base_data_dir=self.tmpdir.name,
            max_retry_attempts=2,
            retry_backoff_seconds=0,
            sender=fake_sender,
        )
        with patch.dict(os.environ, self.vapid_env, clear=False):
            # 第 1 輪：ok 成功 2 則；flaky 失敗 2 則；gone 第 1 則即遇 410 被清除
            res1 = worker.run_once(today=self.today)
            self.assertEqual(res1["sent_count"], 2)
            self.assertEqual(res1["removed_expired_count"], 1)

            # 確認 gone 已被清理，ok 與 flaky 仍在
            remaining_ids = {
                d["subscription_id"]
                for d in WebPushService.list_devices(ident_a, base_data_dir=self.tmpdir.name)
            }
            self.assertIn(d_ok["subscription_id"], remaining_ids)
            self.assertIn(d_flaky["subscription_id"], remaining_ids)
            self.assertNotIn(d_gone["subscription_id"], remaining_ids)

            # 第 2 輪：flaky 重試第 2 次失敗（達 max_retry_attempts=2）
            worker.run_once(today=self.today)
            flaky_attempts_after_2 = attempts_by_ep["https://push.example/flaky"]
            self.assertEqual(flaky_attempts_after_2, 4)  # 2 則通知 × 2 次嘗試

            # 第 3 輪：超過重試上限，不得無限重試
            res3 = worker.run_once(today=self.today)
            self.assertEqual(res3["sent_count"], 0)
            self.assertEqual(attempts_by_ep["https://push.example/flaky"], flaky_attempts_after_2)

    def test_05_missing_vapid_does_not_crash(self):
        self._create_user_with_plan(
            google_sub="sub-w-novapid",
            email="nv@example.com",
            plan_title="演算法",
            subject="演算法",
        )
        worker = WebPushSchedulerWorker(
            user_repository=self.user_repo,
            base_data_dir=self.tmpdir.name,
        )
        empty_vapid = {"VAPID_PUBLIC_KEY": "", "VAPID_PRIVATE_KEY": "", "VAPID_SUBJECT": ""}
        with patch.dict(os.environ, empty_vapid, clear=False):
            res = worker.run_once(today=self.today)
            self.assertFalse(res["enabled"])
            self.assertEqual(res["skipped_reason"], "vapid_not_configured")
            self.assertEqual(res["sent_count"], 0)

    def test_06_scheduler_idempotent_start_and_clean_stop(self):
        worker = WebPushSchedulerWorker(
            user_repository=self.user_repo,
            base_data_dir=self.tmpdir.name,
            interval_seconds=0.1,
        )
        empty_vapid = {"VAPID_PUBLIC_KEY": "", "VAPID_PRIVATE_KEY": "", "VAPID_SUBJECT": ""}
        with patch.dict(os.environ, empty_vapid, clear=False):
            self.assertFalse(worker.is_running)
            self.assertTrue(worker.start())
            self.assertTrue(worker.is_running)
            # 重複呼叫 start() 不得重複啟動
            self.assertFalse(worker.start())
            self.assertTrue(worker.is_running)

            # 正常停止
            self.assertTrue(worker.stop(timeout=3.0))
            self.assertFalse(worker.is_running)


if __name__ == "__main__":
    unittest.main()
