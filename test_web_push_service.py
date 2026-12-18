import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.config import get_vapid_config
from src.data.push_subscription_repository import (
    PushAuthError,
    PushSubscriptionRepository,
    compute_subscription_id,
)
from src.data.web_push_service import (
    WebPushService,
    WebPushValidationError,
)


class _FakeHttpPushError(Exception):
    def __init__(self, status_code: int, message: str = "push error") -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status_code)


def _make_sub(endpoint: str, p256dh: str = "p256dh-key", auth: str = "auth-key") -> dict:
    return {
        "endpoint": endpoint,
        "keys": {"p256dh": p256dh, "auth": auth},
    }


class TestWebPushService(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_data_dir = os.path.join(self.tmpdir.name, "data")
        os.makedirs(self.base_data_dir, exist_ok=True)

        self.user_a = {"is_authenticated": True, "user_id": "usr-push-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-push-b02"}
        self.guest = {"is_authenticated": False, "guest_session_id": "guest-push111"}

        # 僅供單元測試使用的假環境變數（非真實金鑰）
        self.mock_vapid_env = {
            "VAPID_PUBLIC_KEY": "TEST_PUBLIC_KEY_PLACEHOLDER",
            "VAPID_PRIVATE_KEY": "TEST_PRIVATE_KEY_PLACEHOLDER",
            "VAPID_SUBJECT": "mailto:test@example.com",
        }

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_multi_device_register_and_idempotent_endpoint_update(self):
        sub1 = _make_sub("https://push.example.com/sub/pc-1", p256dh="k1", auth="a1")
        sub2 = _make_sub("https://push.example.com/sub/phone-1", p256dh="k2", auth="a2")

        d1 = WebPushService.register_device(
            self.user_a, sub1, device_label="Chrome · Windows", base_data_dir=self.base_data_dir
        )
        d2 = WebPushService.register_device(
            self.user_a, sub2, device_label="Chrome · Android", base_data_dir=self.base_data_dir
        )
        self.assertEqual(d1["subscription_id"], compute_subscription_id(sub1["endpoint"]))
        self.assertNotEqual(d1["subscription_id"], d2["subscription_id"])
        self.assertEqual(len(WebPushService.list_devices(self.user_a, base_data_dir=self.base_data_dir)), 2)

        # 同一 endpoint 重複註冊 → 冪等更新，不產生重複裝置
        sub1_updated = _make_sub("https://push.example.com/sub/pc-1", p256dh="k1-new", auth="a1-new")
        d1_again = WebPushService.register_device(
            self.user_a, sub1_updated, device_label="Chrome · Windows 11", base_data_dir=self.base_data_dir
        )
        self.assertEqual(d1_again["subscription_id"], d1["subscription_id"])
        self.assertEqual(d1_again["keys"]["p256dh"], "k1-new")
        self.assertEqual(d1_again["device_label"], "Chrome · Windows 11")
        self.assertEqual(len(WebPushService.list_devices(self.user_a, base_data_dir=self.base_data_dir)), 2)

    def test_02_single_device_disable_and_delete_do_not_affect_other_devices(self):
        d1 = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/d1"), device_label="PC", base_data_dir=self.base_data_dir
        )
        d2 = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/d2"), device_label="iPad", base_data_dir=self.base_data_dir
        )

        # 停用 d1 不影響 d2
        upd = WebPushService.set_device_enabled(
            self.user_a, d1["subscription_id"], False, base_data_dir=self.base_data_dir
        )
        self.assertFalse(upd["enabled"])
        enabled_only = WebPushService.list_devices(
            self.user_a, enabled_only=True, base_data_dir=self.base_data_dir
        )
        self.assertEqual([d["subscription_id"] for d in enabled_only], [d2["subscription_id"]])

        # 刪除 d1 不影響 d2
        self.assertTrue(
            WebPushService.remove_device(self.user_a, d1["subscription_id"], base_data_dir=self.base_data_dir)
        )
        remaining = WebPushService.list_devices(self.user_a, base_data_dir=self.base_data_dir)
        self.assertEqual([d["subscription_id"] for d in remaining], [d2["subscription_id"]])

    def test_03_google_accounts_strictly_isolated_and_guests_rejected(self):
        d_a = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/a"), device_label="Alice PC", base_data_dir=self.base_data_dir
        )
        self.assertEqual(len(WebPushService.list_devices(self.user_b, base_data_dir=self.base_data_dir)), 0)
        # B 無法停用或刪除 A 的裝置
        self.assertIsNone(
            WebPushService.set_device_enabled(self.user_b, d_a["subscription_id"], False, base_data_dir=self.base_data_dir)
        )
        self.assertFalse(
            WebPushService.remove_device(self.user_b, d_a["subscription_id"], base_data_dir=self.base_data_dir)
        )
        self.assertEqual(len(WebPushService.list_devices(self.user_a, base_data_dir=self.base_data_dir)), 1)

        # 訪客與無效身分一律拒絕
        for bad in (
            self.guest,
            None,
            {},
            {"is_authenticated": True, "user_id": ""},
            {"is_authenticated": True, "user_id": "default"},
        ):
            with self.assertRaises(PushAuthError):
                WebPushService.register_device(
                    bad, _make_sub("https://push.example.com/sub/x"), base_data_dir=self.base_data_dir
                )
            with self.assertRaises(PushAuthError):
                WebPushService.list_devices(bad, base_data_dir=self.base_data_dir)

    def test_04_missing_vapid_safely_disables_push_and_never_exposes_private_key(self):
        d1 = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/novapid"), base_data_dir=self.base_data_dir
        )
        with patch.dict(os.environ, {"VAPID_PUBLIC_KEY": "", "VAPID_PRIVATE_KEY": "", "VAPID_SUBJECT": ""}, clear=False):
            cfg = get_vapid_config()
            self.assertFalse(cfg["configured"])
            pub_status = WebPushService.get_public_status()
            self.assertFalse(pub_status["enabled"])
            self.assertNotIn("private_key", pub_status)

            called = []
            res = WebPushService.send_test_push(
                self.user_a,
                d1["subscription_id"],
                base_data_dir=self.base_data_dir,
                sender=lambda **kw: called.append(kw),
            )
            self.assertFalse(res["sent"])
            self.assertEqual(res["skipped_reason"], "vapid_not_configured")
            self.assertEqual(called, [])

        # 有 VAPID 時公開狀態僅含公鑰、絕不含私鑰
        with patch.dict(os.environ, self.mock_vapid_env, clear=False):
            pub_status = WebPushService.get_public_status()
            self.assertTrue(pub_status["enabled"])
            self.assertEqual(pub_status["public_key"], "TEST_PUBLIC_KEY_PLACEHOLDER")
            self.assertNotIn("private_key", pub_status)

    def test_05_http_404_and_410_automatically_remove_expired_subscriptions(self):
        d_404 = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/404"), base_data_dir=self.base_data_dir
        )
        d_410 = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/410"), base_data_dir=self.base_data_dir
        )
        d_ok = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/ok"), base_data_dir=self.base_data_dir
        )

        def _fake_sender(**kwargs):
            ep = kwargs["subscription_info"]["endpoint"]
            if ep.endswith("/404"):
                raise _FakeHttpPushError(404)
            if ep.endswith("/410"):
                raise _FakeHttpPushError(410)
            return True

        with patch.dict(os.environ, self.mock_vapid_env, clear=False):
            summary = WebPushService.send_notification_to_user(
                self.user_a,
                "exam:plan-1:2026-12-20",
                {"title": "考試提醒", "body": "剩 2 天"},
                base_data_dir=self.base_data_dir,
                sender=_fake_sender,
            )

        self.assertEqual(summary["sent_count"], 1)
        self.assertEqual(summary["removed_expired_count"], 2)
        remaining = WebPushService.list_devices(self.user_a, base_data_dir=self.base_data_dir)
        self.assertEqual([d["subscription_id"] for d in remaining], [d_ok["subscription_id"]])
        self.assertEqual(remaining[0]["last_push_status"], "succeeded")

    def test_06_per_device_dedup_new_device_delivery_and_failed_retry(self):
        d1 = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/dev1"), device_label="PC", base_data_dir=self.base_data_dir
        )
        d2 = WebPushService.register_device(
            self.user_a, _make_sub("https://push.example.com/sub/dev2"), device_label="Phone", base_data_dir=self.base_data_dir
        )
        nid = "today:plan-1:task-1:2026-12-18"
        sent_endpoints = []
        fail_dev2 = {"flag": True}

        def _sender(**kwargs):
            ep = kwargs["subscription_info"]["endpoint"]
            if ep.endswith("/dev2") and fail_dev2["flag"]:
                raise _FakeHttpPushError(503, "temporary error")
            sent_endpoints.append(ep)
            return True

        with patch.dict(os.environ, self.mock_vapid_env, clear=False):
            # 第 1 次發送：dev1 成功、dev2 失敗（503，保留訂閱且標記 failed）
            r1 = WebPushService.send_notification_to_user(
                self.user_a, nid, {"title": "今日任務"}, base_data_dir=self.base_data_dir, sender=_sender
            )
            self.assertEqual(r1["sent_count"], 1)
            self.assertEqual(r1["failed_count"], 1)
            self.assertEqual(sent_endpoints, ["https://push.example.com/sub/dev1"])

            repo = PushSubscriptionRepository(self.user_a, base_data_dir=self.base_data_dir)
            self.assertEqual(repo.get_subscription(d2["subscription_id"])["last_push_status"], "failed")
            self.assertEqual(repo.get_subscription(d2["subscription_id"])["failure_count"], 1)

            # 第 2 次重試（dev2 恢復正常）：dev1 不得重複投遞，dev2 重試成功！
            fail_dev2["flag"] = False
            r2 = WebPushService.send_notification_to_user(
                self.user_a, nid, {"title": "今日任務"}, base_data_dir=self.base_data_dir, sender=_sender
            )
            self.assertEqual(r2["sent_count"], 1)
            self.assertEqual(r2["skipped_count"], 1)
            self.assertEqual(
                sent_endpoints,
                ["https://push.example.com/sub/dev1", "https://push.example.com/sub/dev2"],
            )

            # 新增第 3 台裝置 dev3：不受 dev1 / dev2 投遞紀錄影響，仍會收到同一事件！
            WebPushService.register_device(
                self.user_a, _make_sub("https://push.example.com/sub/dev3"), device_label="Tablet", base_data_dir=self.base_data_dir
            )
            r3 = WebPushService.send_notification_to_user(
                self.user_a, nid, {"title": "今日任務"}, base_data_dir=self.base_data_dir, sender=_sender
            )
            self.assertEqual(r3["sent_count"], 1)
            self.assertEqual(r3["skipped_count"], 2)
            self.assertEqual(sent_endpoints[-1], "https://push.example.com/sub/dev3")

    def test_07_invalid_subscription_format_rejected(self):
        for bad_sub in (
            None,
            {},
            {"endpoint": "http://insecure.example.com/sub", "keys": {"p256dh": "k", "auth": "a"}},
            {"endpoint": "https://push.example.com/sub", "keys": {"p256dh": "", "auth": "a"}},
        ):
            with self.assertRaises(WebPushValidationError):
                WebPushService.register_device(self.user_a, bad_sub, base_data_dir=self.base_data_dir)


if __name__ == "__main__":
    unittest.main()
