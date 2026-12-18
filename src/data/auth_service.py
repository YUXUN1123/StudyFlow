# src/data/auth_service.py
"""StudyFlow Google OIDC 身分驗證與 Session 管理服務（AuthService）。"""

import base64
import hashlib
import hmac
import json
import secrets
import time
import urllib.parse
from typing import Any, Callable, Dict, Optional
import httpx

from src.config import get_google_oauth_config
from src.data.user_repository import UserRepository

SESSION_COOKIE_NAME = "studyflow_session"
GUEST_COOKIE_NAME = "studyflow_guest_session"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
VALID_GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * ((4 - len(val) % 4) % 4)
    return base64.urlsafe_b64decode((val + pad).encode("ascii"))


class AuthError(Exception):
    """可控的身分驗證錯誤（不含任何敏感資訊）。"""


class AuthService:
    """管理 Google OIDC 登入、PKCE/state/nonce 驗證、訪客交接紀錄與 Session Cookie。"""

    def __init__(
        self,
        *,
        user_repository: Optional[UserRepository] = None,
        oauth_config: Optional[Dict[str, Any]] = None,
        token_exchanger: Optional[Callable[[str, str, Dict[str, Any]], Dict[str, Any]]] = None,
        id_token_verifier: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
        state_ttl_seconds: int = 300,
        session_ttl_seconds: int = 86400 * 7,
    ) -> None:
        self._user_repo = user_repository or UserRepository()
        self._oauth_config = oauth_config
        self._token_exchanger = token_exchanger
        self._id_token_verifier = id_token_verifier
        self._state_ttl = max(60, int(state_ttl_seconds))
        self._session_ttl = max(300, int(session_ttl_seconds))
        self._ephemeral_secret = secrets.token_urlsafe(32)
        # 伺服器端短效一次性登入交接紀錄：{state: {nonce, code_verifier, guest_session_id, expires_at}}
        self._pending_states: Dict[str, Dict[str, Any]] = {}
        # 已登出撤銷之 session jti：{jti: exp_ts}
        self._revoked_jtis: Dict[str, float] = {}

    def _cfg(self) -> Dict[str, Any]:
        return self._oauth_config if self._oauth_config is not None else get_google_oauth_config()

    def _load_or_create_local_secret(self) -> str:
        """未設定環境變數 Secret 時，於本機受保護目錄持久化隨機金鑰，避免伺服器重啟導致 Google 登入失效。"""
        import os
        storage_dir = (
            getattr(self._user_repo, "_dir", None)
            or getattr(self._user_repo, "storage_dir", None)
            or getattr(self._user_repo, "_storage_dir", None)
        )
        if not storage_dir:
            return self._ephemeral_secret
        secret_file = os.path.join(str(storage_dir), ".session_secret")
        try:
            if os.path.exists(secret_file):
                with open(secret_file, "r", encoding="utf-8") as f:
                    val = f.read().strip()
                if len(val) >= 32:
                    return val
            os.makedirs(str(storage_dir), exist_ok=True)
            val = secrets.token_urlsafe(48)
            with open(secret_file, "w", encoding="utf-8") as f:
                f.write(val)
            return val
        except OSError:
            return self._ephemeral_secret

    def _signing_key(self) -> bytes:
        sec = str(self._cfg().get("session_secret") or "").strip()
        if not sec:
            sec = self._load_or_create_local_secret()
        return sec.encode("utf-8")

    @staticmethod
    def new_guest_session_id() -> str:
        return f"guest-{secrets.token_hex(12)}"

    def create_guest_token(self, guest_session_id: str, *, ttl_seconds: int = 1800) -> str:
        """建立伺服器端 HMAC-SHA256 簽章的短效訪客 Token，防止前端或網址竄改 guest_id。"""
        gid = str(guest_session_id or "").strip()
        if not gid.startswith("guest-"):
            return ""
        payload = {"gid": gid, "exp": int(time.time()) + max(60, int(ttl_seconds))}
        body = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        sig = _b64url_encode(hmac.new(self._signing_key(), body.encode("ascii"), hashlib.sha256).digest())
        return f"{body}.{sig}"

    def verify_guest_token(self, token: Optional[str]) -> str:
        """驗證訪客 Token 簽章與效期，失敗回傳空字串。"""
        raw = str(token or "").strip()
        if not raw or "." not in raw:
            return ""
        try:
            body, sig = raw.split(".", 1)
            expected = _b64url_encode(
                hmac.new(self._signing_key(), body.encode("ascii"), hashlib.sha256).digest()
            )
            if not hmac.compare_digest(sig, expected):
                return ""
            payload = json.loads(_b64url_decode(body).decode("utf-8"))
            if not isinstance(payload, dict) or float(payload.get("exp", 0)) <= time.time():
                return ""
            gid = str(payload.get("gid") or "").strip()
            return gid if gid.startswith("guest-") else ""
        except Exception:
            return ""

    def _cleanup_expired(self) -> None:
        now = time.time()
        expired_states = [k for k, v in self._pending_states.items() if float(v.get("expires_at", 0)) <= now]
        for k in expired_states:
            self._pending_states.pop(k, None)
        expired_jtis = [k for k, exp in self._revoked_jtis.items() if exp <= now]
        for k in expired_jtis:
            self._revoked_jtis.pop(k, None)

    def create_google_login_url(self, *, guest_session_id: Optional[str] = None) -> Dict[str, str]:
        """建立 Google OIDC 授權網址，並於伺服器端綁定 state、nonce、PKCE 與原訪客 Session。"""
        cfg = self._cfg()
        client_id = cfg.get("client_id") or ""
        redirect_uri = cfg.get("redirect_uri") or ""
        if not client_id or not redirect_uri:
            raise AuthError("尚未設定 GOOGLE_CLIENT_ID 或 GOOGLE_REDIRECT_URI")

        self._cleanup_expired()
        state = secrets.token_urlsafe(24)
        nonce = secrets.token_urlsafe(24)
        code_verifier = secrets.token_urlsafe(48)
        code_challenge = _b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())

        clean_guest = str(guest_session_id or "").strip()
        if not clean_guest.startswith("guest-"):
            clean_guest = ""

        self._pending_states[state] = {
            "nonce": nonce,
            "code_verifier": code_verifier,
            "guest_session_id": clean_guest,
            "expires_at": time.time() + self._state_ttl,
        }

        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "access_type": "online",
            "prompt": "select_account",
        }
        return {
            "auth_url": f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}",
            "state": state,
        }

    def _exchange_code_for_tokens(self, code: str, code_verifier: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        if self._token_exchanger is not None:
            return self._token_exchanger(code, code_verifier, cfg)
        client_id = cfg.get("client_id") or ""
        client_secret = cfg.get("client_secret") or ""
        redirect_uri = cfg.get("redirect_uri") or ""
        if not client_id or not client_secret:
            raise AuthError("尚未設定 GOOGLE_CLIENT_ID 或 GOOGLE_CLIENT_SECRET")
        resp = httpx.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
                "code_verifier": code_verifier,
            },
            timeout=15.0,
        )
        if resp.status_code != 200:
            raise AuthError(f"Google Token 交換失敗（HTTP {resp.status_code}）")
        return resp.json()

    def _verify_id_token_claims(self, id_token: str, expected_nonce: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        if self._id_token_verifier is not None:
            claims = self._id_token_verifier(id_token, cfg)
        else:
            resp = httpx.get(GOOGLE_TOKENINFO_URL, params={"id_token": id_token}, timeout=15.0)
            if resp.status_code != 200:
                raise AuthError("Google ID Token 簽章或有效性驗證失敗")
            claims = resp.json()

        if not isinstance(claims, dict):
            raise AuthError("無效的 ID Token 聲明格式")

        iss = str(claims.get("iss") or "").strip()
        if iss not in VALID_GOOGLE_ISSUERS:
            raise AuthError("ID Token 發行者（iss）無效")

        aud = str(claims.get("aud") or "").strip()
        if not aud or aud != str(cfg.get("client_id") or "").strip():
            raise AuthError("ID Token 受眾（aud）不符")

        try:
            exp = float(claims.get("exp", 0))
        except (TypeError, ValueError):
            exp = 0.0
        if exp <= time.time():
            raise AuthError("ID Token 已過期")

        nonce = str(claims.get("nonce") or "").strip()
        if not expected_nonce or nonce != expected_nonce:
            raise AuthError("ID Token nonce 驗證失敗")

        sub = str(claims.get("sub") or "").strip()
        if not sub:
            raise AuthError("ID Token 缺少使用者識別碼（sub）")

        return claims

    def handle_google_callback(self, *, code: str, state: str) -> Dict[str, Any]:
        """處理 Google OAuth 回呼：驗證 state（一次性）、PKCE、ID Token 與 nonce，並建立 Session。"""
        self._cleanup_expired()
        clean_state = str(state or "").strip()
        clean_code = str(code or "").strip()
        if not clean_state or not clean_code:
            raise AuthError("缺少授權碼或 state 參數")

        # 一次性取出並刪除，防止重放攻擊
        handoff = self._pending_states.pop(clean_state, None)
        if not handoff or float(handoff.get("expires_at", 0)) <= time.time():
            raise AuthError("登入 state 無效或已過期")

        cfg = self._cfg()
        token_data = self._exchange_code_for_tokens(clean_code, handoff["code_verifier"], cfg)
        id_token = str(token_data.get("id_token") or "").strip()
        if not id_token:
            raise AuthError("Google 回應缺少 id_token")

        claims = self._verify_id_token_claims(id_token, handoff["nonce"], cfg)
        profile = self._user_repo.upsert_google_user(
            google_sub=claims["sub"],
            email=str(claims.get("email") or ""),
            display_name=str(claims.get("name") or claims.get("email") or ""),
            avatar_url=str(claims.get("picture") or ""),
        )
        session_token = self.create_session_token(
            user_id=profile["user_id"],
            handoff_guest_session_id=handoff.get("guest_session_id") or "",
        )
        return {
            "user": profile,
            "session_token": session_token,
            "handoff_guest_session_id": handoff.get("guest_session_id") or "",
        }

    def create_session_token(self, *, user_id: str, handoff_guest_session_id: str = "") -> str:
        """建立 HMAC-SHA256 簽章的伺服器 Session Token。"""
        now = int(time.time())
        payload = {
            "uid": str(user_id),
            "jti": secrets.token_hex(12),
            "iat": now,
            "exp": now + self._session_ttl,
        }
        if handoff_guest_session_id and str(handoff_guest_session_id).startswith("guest-"):
            payload["hgid"] = str(handoff_guest_session_id)
        body = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        sig = _b64url_encode(hmac.new(self._signing_key(), body.encode("ascii"), hashlib.sha256).digest())
        return f"{body}.{sig}"

    def verify_session_token(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        """驗證 Session Token 簽章、有效期限與是否已登出撤銷。"""
        raw = str(token or "").strip()
        if not raw or "." not in raw:
            return None
        try:
            body, sig = raw.split(".", 1)
            expected_sig = _b64url_encode(
                hmac.new(self._signing_key(), body.encode("ascii"), hashlib.sha256).digest()
            )
            if not hmac.compare_digest(sig, expected_sig):
                return None
            payload = json.loads(_b64url_decode(body).decode("utf-8"))
            if not isinstance(payload, dict):
                return None
            if float(payload.get("exp", 0)) <= time.time():
                return None
            jti = str(payload.get("jti") or "")
            if jti and jti in self._revoked_jtis:
                return None
            uid = str(payload.get("uid") or "").strip()
            if not uid:
                return None
            user = self._user_repo.get_user_by_id(uid)
            if not user:
                return None
            return {
                "user": user,
                "jti": jti,
                "exp": float(payload["exp"]),
                "handoff_guest_session_id": str(payload.get("hgid") or ""),
            }
        except Exception:
            return None

    def revoke_session(self, token: Optional[str]) -> None:
        """登出時撤銷目前 Session Token，使其立即失效。"""
        info = self.verify_session_token(token)
        if info and info.get("jti"):
            self._revoked_jtis[info["jti"]] = info["exp"]

    def get_pending_handoff_guest_ids(self) -> set:
        """回傳目前正在進行 Google OAuth 交接且尚未過期的 guest_session_id 集合，避免清理程序誤刪。"""
        self._cleanup_expired()
        return {
            str(v.get("guest_session_id") or "").strip()
            for v in self._pending_states.values()
            if str(v.get("guest_session_id") or "").strip().startswith("guest-")
        }

    def get_guest_cookie_options(self) -> Dict[str, Any]:
        """回傳訪客工作階段 Cookie 屬性（Session Cookie，關閉瀏覽器即失效）。"""
        is_prod = bool(self._cfg().get("is_production"))
        return {
            "key": GUEST_COOKIE_NAME,
            "httponly": True,
            "samesite": "lax",
            "secure": is_prod,
            "path": "/",
        }

    def get_cookie_options(self) -> Dict[str, Any]:
        """回傳符合安全規範的 Cookie 屬性（正式 HTTPS 環境啟用 Secure）。"""
        is_prod = bool(self._cfg().get("is_production"))
        return {
            "key": SESSION_COOKIE_NAME,
            "httponly": True,
            "samesite": "lax",
            "secure": is_prod,
            "max_age": self._session_ttl,
            "path": "/",
        }
