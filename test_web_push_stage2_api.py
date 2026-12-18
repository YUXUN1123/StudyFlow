"""StudyFlow Web Push 階段 2：FastAPI API、SW/Manifest 與設定頁 UI 離線測試。"""

import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import create_fastapi_app
from src.data.auth_service import AuthService, SESSION_COOKIE_NAME

GUEST_SESSION_COOKIE_NAME = "studyflow_guest_session"
from src.data.user_repository import UserRepository
from src.ui.pages.settings import _render_web_push_section_html


def _sample_sub(endpoint: str) -> dict:
    return {
        "endpoint": endpoint,
        "keys": {
            "p256dh": "BEl62iUYgUivxIkv69yViEuiBIa-Ib9-SkvMeAtA3LFgDzkrxZJjSgSnfckjBJuBkr3qBUYIHBQFLXYp5Nksh8U",
            "auth": "tBHItJI5svbpez7KI4CCXg",
        },
    }


class TestWebPushStage2API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.repo = UserRepository(storage_dir=os.path.join(cls.tmpdir.name, "auth"))
        cls.auth_service = AuthService(
            user_repository=cls.repo,
            oauth_config={
                "env": "development",
                "is_production": False,
                "client_id": "test-client-id.apps.googleusercontent.com",
                "client_secret": "test-secret",
                "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
                "session_secret": "test-secret-for-web-push-stage2-32bytes",
            },
        )
        cls.sent_calls = []

        def _fake_sender(**kwargs):
            cls.sent_calls.append(kwargs)
            return {"status_code": 201}

        cls.fake_sender = _fake_sender
        cls.app = create_fastapi_app(
            auth_service=cls.auth_service,
            base_data_dir=cls.tmpdir.name,
            push_sender=cls.fake_sender,
        )
        cls.client = TestClient(cls.app)

        user_a = cls.repo.upsert_google_user(
            google_sub="sub-push-a",
            email="a@example.com",
            display_name="User A",
        )
        user_b = cls.repo.upsert_google_user(
            google_sub="sub-push-b",
            email="b@example.com",
            display_name="User B",
        )
        cls.token_a = cls.auth_service.create_session_token(user_id=user_a["user_id"])
        cls.token_b = cls.auth_service.create_session_token(user_id=user_b["user_id"])
        cls.vapid_env = {
            "VAPID_PUBLIC_KEY": "TEST_PUBLIC_KEY_ABC123",
            "VAPID_PRIVATE_KEY": "SUPER_SECRET_PRIVATE_KEY_DO_NOT_LEAK",
            "VAPID_SUBJECT": "mailto:test@example.com",
        }

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def setUp(self):
        self.sent_calls.clear()

    def test_sw_manifest_and_icon_routes(self):
        sw_res = self.client.get("/sw.js")
        self.assertEqual(sw_res.status_code, 200)
        self.assertIn("javascript", sw_res.headers.get("content-type", ""))
        self.assertEqual(sw_res.headers.get("service-worker-allowed"), "/")
        self.assertIn("notificationclick", sw_res.text)

        man_res = self.client.get("/manifest.json")
        self.assertEqual(man_res.status_code, 200)
        self.assertIn("manifest+json", man_res.headers.get("content-type", ""))
        man_data = man_res.json()
        self.assertEqual(man_data.get("display"), "standalone")
        self.assertEqual(man_data.get("start_url"), "/")

        icon_res = self.client.get("/manifest-icon.svg")
        self.assertEqual(icon_res.status_code, 200)
        self.assertIn("image/svg+xml", icon_res.headers.get("content-type", ""))

    def test_unauthenticated_and_guest_rejected_with_401(self):
        endpoints = [
            ("GET", "/api/push/vapid-public-key", None),
            ("GET", "/api/push/subscriptions", None),
            ("POST", "/api/push/subscribe", {"subscription": _sample_sub("https://push.example/1")}),
            ("POST", "/api/push/unsubscribe", {"subscription_id": "sub_x"}),
            ("POST", "/api/push/toggle", {"subscription_id": "sub_x", "enabled": False}),
            ("POST", "/api/push/test", {"subscription_id": "sub_x"}),
        ]
        # 1. 未登入
        for method, path, body in endpoints:
            res = self.client.request(method, path, json=body)
            self.assertEqual(res.status_code, 401, f"Unauthenticated {method} {path} should be 401")

        # 2. 僅有訪客 Cookie
        guest_cookies = {GUEST_SESSION_COOKIE_NAME: "guest_session_test_123"}
        for method, path, body in endpoints:
            res = self.client.request(method, path, json=body, cookies=guest_cookies)
            self.assertEqual(res.status_code, 401, f"Guest {method} {path} should be 401")

    def test_google_user_lifecycle_and_cross_user_isolation(self):
        cookies_a = {SESSION_COOKIE_NAME: self.token_a}
        cookies_b = {SESSION_COOKIE_NAME: self.token_b}

        with patch.dict(os.environ, self.vapid_env, clear=False):
            # 1. 取得 VAPID 公鑰（絕不可外洩私鑰）
            key_res = self.client.get("/api/push/vapid-public-key", cookies=cookies_a)
            self.assertEqual(key_res.status_code, 200)
            key_data = key_res.json()
            self.assertTrue(key_data["enabled"])
            self.assertEqual(key_data["public_key"], "TEST_PUBLIC_KEY_ABC123")
            self.assertNotIn("SUPER_SECRET_PRIVATE_KEY_DO_NOT_LEAK", key_res.text)
            self.assertNotIn("private_key", key_data)

            # 2. 註冊兩台裝置（即使 payload 夾帶偽造 user_id 也應忽略）
            sub1 = self.client.post(
                "/api/push/subscribe",
                cookies=cookies_a,
                json={
                    "user_id": "google_user_b",
                    "subscription": _sample_sub("https://push.example/device-1"),
                    "device_label": "Windows Chrome",
                    "platform": "Win32",
                    "browser": "Chrome",
                },
            )
            self.assertEqual(sub1.status_code, 200)
            dev1 = sub1.json()["device"]
            sid1 = dev1["subscription_id"]
            self.assertNotIn("endpoint", dev1)
            self.assertNotIn("keys", dev1)

            sub2 = self.client.post(
                "/api/push/subscribe",
                cookies=cookies_a,
                json={
                    "subscription": _sample_sub("https://push.example/device-2"),
                    "device_label": "iPhone Safari",
                    "platform": "iPhone",
                    "browser": "Safari",
                },
            )
            self.assertEqual(sub2.status_code, 200)
            sid2 = sub2.json()["device"]["subscription_id"]

            # 3. 查詢清單：User A 有 2 台，且不含原始 endpoint / keys
            list_a = self.client.get("/api/push/subscriptions", cookies=cookies_a)
            self.assertEqual(list_a.status_code, 200)
            devices_a = list_a.json()["devices"]
            self.assertEqual(len(devices_a), 2)
            self.assertNotIn("https://push.example/device-1", list_a.text)
            self.assertNotIn("p256dh", list_a.text)

            # 4. 跨使用者隔離：User B 看不到也無法操作 User A 的裝置
            list_b = self.client.get("/api/push/subscriptions", cookies=cookies_b)
            self.assertEqual(list_b.status_code, 200)
            self.assertEqual(list_b.json()["devices"], [])

            self.assertEqual(
                self.client.post(
                    "/api/push/toggle",
                    cookies=cookies_b,
                    json={"subscription_id": sid1, "enabled": False},
                ).status_code,
                404,
            )
            self.assertEqual(
                self.client.post(
                    "/api/push/test",
                    cookies=cookies_b,
                    json={"subscription_id": sid1},
                ).status_code,
                404,
            )
            self.assertEqual(
                self.client.post(
                    "/api/push/unsubscribe",
                    cookies=cookies_b,
                    json={"subscription_id": sid1, "mode": "delete"},
                ).status_code,
                404,
            )

            # 5. 測試推播（Mock sender，不呼叫真實外部服務）
            test_res = self.client.post(
                "/api/push/test",
                cookies=cookies_a,
                json={"subscription_id": sid1},
            )
            self.assertEqual(test_res.status_code, 200)
            self.assertTrue(test_res.json()["ok"])
            self.assertEqual(len(self.sent_calls), 1)

            # 6. 停用單一裝置不影響另一台
            tog_res = self.client.post(
                "/api/push/toggle",
                cookies=cookies_a,
                json={"subscription_id": sid1, "enabled": False},
            )
            self.assertEqual(tog_res.status_code, 200)
            devs_after_toggle = {
                d["subscription_id"]: d
                for d in self.client.get("/api/push/subscriptions", cookies=cookies_a).json()["devices"]
            }
            self.assertFalse(devs_after_toggle[sid1]["enabled"])
            self.assertTrue(devs_after_toggle[sid2]["enabled"])

            # 7. 移除單一裝置不影響另一台
            del_res = self.client.post(
                "/api/push/unsubscribe",
                cookies=cookies_a,
                json={"subscription_id": sid1, "mode": "delete"},
            )
            self.assertEqual(del_res.status_code, 200)
            remaining = self.client.get("/api/push/subscriptions", cookies=cookies_a).json()["devices"]
            self.assertEqual([d["subscription_id"] for d in remaining], [sid2])

    def test_missing_vapid_config_graceful_behavior(self):
        cookies_a = {SESSION_COOKIE_NAME: self.token_a}
        empty_vapid = {
            "VAPID_PUBLIC_KEY": "",
            "VAPID_PRIVATE_KEY": "",
            "VAPID_SUBJECT": "",
        }
        with patch.dict(os.environ, empty_vapid, clear=False):
            key_res = self.client.get("/api/push/vapid-public-key", cookies=cookies_a)
            self.assertEqual(key_res.status_code, 200)
            self.assertFalse(key_res.json()["enabled"])
            self.assertEqual(key_res.json()["public_key"], "")

            sub = self.client.post(
                "/api/push/subscribe",
                cookies=cookies_a,
                json={"subscription": _sample_sub("https://push.example/no-vapid")},
            )
            self.assertEqual(sub.status_code, 200)
            sid = sub.json()["device"]["subscription_id"]

            test_res = self.client.post(
                "/api/push/test",
                cookies=cookies_a,
                json={"subscription_id": sid},
            )
            self.assertEqual(test_res.status_code, 503)

    def test_settings_push_section_html_states(self):
        empty_vapid = {"VAPID_PUBLIC_KEY": "", "VAPID_PRIVATE_KEY": "", "VAPID_SUBJECT": ""}
        with patch.dict(os.environ, empty_vapid, clear=False):
            guest_html = _render_web_push_section_html({"authenticated": False})
            self.assertIn("僅限已登入 Google 帳號", guest_html)
            self.assertIn("尚未設定 VAPID 金鑰", guest_html)

            auth_no_vapid = _render_web_push_section_html(
                {"authenticated": True, "user_id": "google_user_a"}
            )
            self.assertIn("尚未設定 VAPID 金鑰", auth_no_vapid)
            self.assertIn("啟用此裝置推播", auth_no_vapid)

        with patch.dict(os.environ, self.vapid_env, clear=False):
            auth_ready = _render_web_push_section_html(
                {"authenticated": True, "user_id": "google_user_a"}
            )
            self.assertIn("已設定 VAPID", auth_ready)
            self.assertNotIn("SUPER_SECRET_PRIVATE_KEY_DO_NOT_LEAK", auth_ready)


if __name__ == "__main__":
    unittest.main()
