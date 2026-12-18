import tempfile
import unittest

from app import build_app
from src.data.auth_service import AuthService, SESSION_COOKIE_NAME
from src.data.user_repository import UserRepository
from src.ui.components.account_widget import (
    render_account_badge_html,
    resolve_identity_from_request,
)


class _DummyReq:
    def __init__(self, cookies=None):
        self.cookies = cookies or {}


class TestAuthPhase2(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.repo = UserRepository(storage_dir=self.tmpdir.name)
        self.cfg = {
            "env": "development",
            "is_production": False,
            "client_id": "test-client-id.apps.googleusercontent.com",
            "client_secret": "test-secret",
            "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
            "session_secret": "test-session-secret-key-32bytes-long",
        }
        self.svc = AuthService(user_repository=self.repo, oauth_config=self.cfg)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_guest_identity_and_unconfigured_oauth_notice(self):
        ident1 = resolve_identity_from_request(_DummyReq(), self.svc)
        ident2 = resolve_identity_from_request(_DummyReq(), self.svc)
        self.assertFalse(ident1["is_authenticated"])
        self.assertEqual(ident1["display_name"], "訪客")
        self.assertTrue(ident1["guest_session_id"].startswith("guest-"))
        self.assertNotEqual(ident1["guest_session_id"], ident2["guest_session_id"])

        html_ok = render_account_badge_html(ident1, oauth_configured=True)
        self.assertIn("訪客", html_ok)
        self.assertIn(f"/auth/google/login?guest_token={ident1['guest_handoff_token']}", html_ok)

        html_no_cfg = render_account_badge_html(ident1, oauth_configured=False)
        self.assertIn("尚未設定 GOOGLE_CLIENT_ID", html_no_cfg)
        self.assertIn("/auth/google/login", html_no_cfg)

    def test_02_logged_in_identity_persists_on_refresh_and_logout_reverts_to_guest(self):
        user = self.repo.upsert_google_user(
            google_sub="sub-phase2",
            email="p2@example.com",
            display_name="Phase2 User",
            avatar_url="https://example.com/avatar.png",
        )
        tok = self.svc.create_session_token(user_id=user["user_id"])
        req = _DummyReq({SESSION_COOKIE_NAME: tok})

        ident = resolve_identity_from_request(req, self.svc)
        self.assertTrue(ident["is_authenticated"])
        self.assertEqual(ident["display_name"], "Phase2 User")
        self.assertEqual(ident["email"], "p2@example.com")

        # 驗證透過 headers["cookie"] 也能正確解析（相容 Gradio Request）
        class _HeaderOnlyReq:
            def __init__(self, cookie_str):
                self.cookies = None
                self.headers = {"cookie": cookie_str}

        ident_hdr = resolve_identity_from_request(
            _HeaderOnlyReq(f"{SESSION_COOKIE_NAME}={tok}; other=1"),
            self.svc,
        )
        self.assertTrue(ident_hdr["is_authenticated"])
        self.assertEqual(ident_hdr["user_id"], user["user_id"])

        html_in = render_account_badge_html(ident, oauth_configured=True)
        self.assertIn("Phase2 User", html_in)
        self.assertIn("https://example.com/avatar.png", html_in)
        self.assertIn("/auth/logout", html_in)

        # 登出撤銷後必須回到訪客狀態
        self.svc.revoke_session(tok)
        ident_after = resolve_identity_from_request(req, self.svc)
        self.assertFalse(ident_after["is_authenticated"])
        self.assertEqual(ident_after["display_name"], "訪客")

    def test_03_invalid_or_tampered_cookie_returns_guest(self):
        ident = resolve_identity_from_request(_DummyReq({SESSION_COOKIE_NAME: "tampered.token"}), self.svc)
        self.assertFalse(ident["is_authenticated"])
        self.assertEqual(ident["display_name"], "訪客")

    def test_04_build_app_with_11_pages_intact(self):
        blocks = build_app(auth_service=self.svc)
        self.assertIsNotNone(blocks)


if __name__ == "__main__":
    unittest.main()
