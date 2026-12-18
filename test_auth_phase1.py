import tempfile
import time
import unittest
from fastapi.testclient import TestClient

from app import build_app, create_fastapi_app
from src.data.auth_service import AuthError, AuthService, SESSION_COOKIE_NAME
from src.data.user_repository import UserRepository


class TestAuthPhase1(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.repo = UserRepository(storage_dir=self.tmpdir.name)
        self.cfg = {
            "env": "development",
            "is_production": False,
            "client_id": "test-client-id.apps.googleusercontent.com",
            "client_secret": "test-client-secret",
            "redirect_uri": "http://127.0.0.1:7860/auth/google/callback",
            "session_secret": "test-session-secret-key-32bytes-long",
        }

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_user_repository_upsert_and_google_sub_uniqueness(self):
        u1 = self.repo.upsert_google_user(
            google_sub="sub-12345",
            email="a@example.com",
            display_name="Alice",
            avatar_url="https://example.com/a.png",
        )
        u2 = self.repo.upsert_google_user(
            google_sub="sub-12345",
            email="a@example.com",
            display_name="Alice Updated",
        )
        self.assertEqual(u1["user_id"], u2["user_id"])
        self.assertEqual(u2["display_name"], "Alice Updated")
        fetched = self.repo.get_user_by_google_sub("sub-12345")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["user_id"], u1["user_id"])

    def test_02_guest_identity_is_unique_per_refresh(self):
        g1 = AuthService.new_guest_session_id()
        g2 = AuthService.new_guest_session_id()
        self.assertTrue(g1.startswith("guest-"))
        self.assertNotEqual(g1, g2)

    def test_03_oidc_flow_success_and_handoff_one_time_only(self):
        captured = {}

        def _exchanger(code, verifier, cfg):
            captured["verifier"] = verifier
            return {"id_token": "mock-id-token"}

        def _verifier(id_token, cfg):
            return {
                "iss": "https://accounts.google.com",
                "aud": cfg["client_id"],
                "exp": time.time() + 3600,
                "nonce": captured["nonce"],
                "sub": "google-sub-999",
                "email": "student@example.com",
                "name": "Student",
                "picture": "https://example.com/p.png",
            }

        svc = AuthService(
            user_repository=self.repo,
            oauth_config=self.cfg,
            token_exchanger=_exchanger,
            id_token_verifier=_verifier,
        )
        login_info = svc.create_google_login_url(guest_session_id="guest-abc123")
        state = login_info["state"]
        captured["nonce"] = svc._pending_states[state]["nonce"]

        res = svc.handle_google_callback(code="auth-code-1", state=state)
        self.assertEqual(res["user"]["google_sub"], "google-sub-999")
        self.assertEqual(res["handoff_guest_session_id"], "guest-abc123")

        verified = svc.verify_session_token(res["session_token"])
        self.assertIsNotNone(verified)
        self.assertEqual(verified["handoff_guest_session_id"], "guest-abc123")

        # state 一次性使用：重放必須失敗
        with self.assertRaises(AuthError):
            svc.handle_google_callback(code="auth-code-1", state=state)

    def test_04_reject_invalid_state_nonce_iss_aud_exp(self):
        svc = AuthService(
            user_repository=self.repo,
            oauth_config=self.cfg,
            token_exchanger=lambda c, v, cfg: {"id_token": "tok"},
            id_token_verifier=lambda t, cfg: {
                "iss": "https://evil.example.com",
                "aud": cfg["client_id"],
                "exp": time.time() + 3600,
                "nonce": "wrong-nonce",
                "sub": "sub-1",
            },
        )
        login_info = svc.create_google_login_url()
        with self.assertRaises(AuthError):
            svc.handle_google_callback(code="c", state="bad-state")
        with self.assertRaises(AuthError):
            svc.handle_google_callback(code="c", state=login_info["state"])

    def test_05_cookie_options_and_logout_revocation(self):
        svc = AuthService(user_repository=self.repo, oauth_config=self.cfg)
        opts_dev = svc.get_cookie_options()
        self.assertTrue(opts_dev["httponly"])
        self.assertEqual(opts_dev["samesite"], "lax")
        self.assertFalse(opts_dev["secure"])

        prod_cfg = dict(self.cfg, env="production", is_production=True)
        svc_prod = AuthService(user_repository=self.repo, oauth_config=prod_cfg)
        self.assertTrue(svc_prod.get_cookie_options()["secure"])

        u = self.repo.upsert_google_user(google_sub="sub-logout", email="l@example.com")
        tok = svc.create_session_token(user_id=u["user_id"])
        self.assertIsNotNone(svc.verify_session_token(tok))
        svc.revoke_session(tok)
        self.assertIsNone(svc.verify_session_token(tok))

    def test_06_build_app_and_fastapi_auth_routes(self):
        blocks = build_app()
        self.assertIsNotNone(blocks)

        captured = {}
        svc = AuthService(
            user_repository=self.repo,
            oauth_config=self.cfg,
            token_exchanger=lambda c, v, cfg: {"id_token": "tok"},
            id_token_verifier=lambda t, cfg: {
                "iss": "https://accounts.google.com",
                "aud": cfg["client_id"],
                "exp": time.time() + 3600,
                "nonce": captured["nonce"],
                "sub": "sub-route-1",
                "email": "r@example.com",
                "name": "Route User",
            },
        )
        fapp = create_fastapi_app(auth_service=svc)
        client = TestClient(fapp)

        # 偽造或未簽章的 guest_token 必須被忽略，不得綁定他人 guest_id
        r_forged = client.get("/auth/google/login?guest_token=guest-other.tampered", follow_redirects=False)
        self.assertEqual(r_forged.status_code, 302)
        forged_state = list(svc._pending_states.keys())[0]
        self.assertEqual(svc._pending_states[forged_state]["guest_session_id"], "")
        svc._pending_states.clear()

        valid_gtok = svc.create_guest_token("guest-xyz")
        r_login = client.get(f"/auth/google/login?guest_token={valid_gtok}", follow_redirects=False)
        self.assertEqual(r_login.status_code, 302)
        loc = r_login.headers["location"]
        self.assertIn("accounts.google.com", loc)

        # 取得伺服器端綁定的 state 與 nonce
        state = list(svc._pending_states.keys())[0]
        captured["nonce"] = svc._pending_states[state]["nonce"]

        r_cb = client.get(f"/auth/google/callback?code=ok&state={state}", follow_redirects=False)
        self.assertEqual(r_cb.status_code, 302)
        self.assertIn(SESSION_COOKIE_NAME, r_cb.cookies)

        r_out = client.post("/auth/logout", follow_redirects=False)
        self.assertEqual(r_out.status_code, 302)


if __name__ == "__main__":
    unittest.main()
