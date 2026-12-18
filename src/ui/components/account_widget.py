# src/ui/components/account_widget.py
"""StudyFlow 左側欄左下角帳號入口元件與身分狀態解析（Phase 2）。"""

import html
from typing import Any, Dict, Optional

from src.config import get_google_oauth_config
from src.data.auth_service import AuthService, GUEST_COOKIE_NAME, SESSION_COOKIE_NAME


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def resolve_identity_from_request(
    request: Optional[Any],
    auth_service: Optional[AuthService] = None,
) -> Dict[str, Any]:
    """從伺服器端 Request Cookie 解析目前身分（絕不信任前端傳入之身分參數）。"""
    svc = auth_service or AuthService()
    token = ""
    guest_cookie_token = ""
    if request is not None:
        cookies = getattr(request, "cookies", None)
        if cookies is not None and hasattr(cookies, "get"):
            token = str(cookies.get(SESSION_COOKIE_NAME) or "")
            guest_cookie_token = str(cookies.get(GUEST_COOKIE_NAME) or "")
        if not token or not guest_cookie_token:
            headers = getattr(request, "headers", None)
            raw_cookie = headers.get("cookie") if headers is not None and hasattr(headers, "get") else ""
            if raw_cookie:
                from http.cookies import SimpleCookie
                parsed = SimpleCookie()
                parsed.load(str(raw_cookie))
                if not token and SESSION_COOKIE_NAME in parsed:
                    token = str(parsed[SESSION_COOKIE_NAME].value or "")
                if not guest_cookie_token and GUEST_COOKIE_NAME in parsed:
                    guest_cookie_token = str(parsed[GUEST_COOKIE_NAME].value or "")

    # 1. 優先檢查有效的 Google 登入 Session；有效時絕不建立訪客 Session
    verified = svc.verify_session_token(token)
    if verified and isinstance(verified.get("user"), dict):
        user = verified["user"]
        return {
            "is_authenticated": True,
            "user_id": str(user.get("user_id") or ""),
            "display_name": str(user.get("display_name") or "Google 使用者"),
            "email": str(user.get("email") or ""),
            "avatar_url": str(user.get("avatar_url") or ""),
            "guest_session_id": "",
            "handoff_guest_session_id": str(verified.get("handoff_guest_session_id") or ""),
        }

    # 2. 無有效登入 Session 時才進入訪客流程：沿用伺服器端於頁面載入時簽發的訪客 Cookie（若無則新建）
    verified_gid = svc.verify_guest_token(guest_cookie_token) if guest_cookie_token else ""
    guest_id = verified_gid or AuthService.new_guest_session_id()
    return {
        "is_authenticated": False,
        "user_id": "",
        "display_name": "訪客",
        "email": "",
        "avatar_url": "",
        "guest_session_id": guest_id,
        "guest_handoff_token": svc.create_guest_token(guest_id),
        "handoff_guest_session_id": "",
    }


def is_google_oauth_configured(auth_service: Optional[AuthService] = None) -> bool:
    if auth_service is not None:
        cfg = auth_service._cfg()
    else:
        cfg = get_google_oauth_config()
    return bool(str(cfg.get("client_id") or "").strip() and str(cfg.get("redirect_uri") or "").strip())


def render_account_badge_html(
    identity: Dict[str, Any],
    *,
    oauth_configured: bool = True,
) -> str:
    """渲染左側欄左下角 ChatGPT 風格帳號入口與展開選單。"""
    is_auth = bool(identity.get("is_authenticated"))
    name = str(identity.get("display_name") or "訪客").strip() or "訪客"
    email = str(identity.get("email") or "").strip()
    avatar_url = str(identity.get("avatar_url") or "").strip()
    guest_token = str(identity.get("guest_handoff_token") or "").strip()

    if is_auth and avatar_url:
        avatar_html = (
            f'<img src="{_esc(avatar_url)}" alt="avatar" '
            'style="width:24px;height:24px;border-radius:999px;object-fit:cover;flex-shrink:0;" />'
        )
    else:
        initial = _esc(name[0].upper() if is_auth and name else "訪")
        bg = "#1E3A8A" if is_auth else "#64748B"
        avatar_html = (
            f'<div style="width:24px;height:24px;border-radius:999px;background:{bg};color:#FFFFFF;'
            'display:flex;align-items:center;justify-content:center;font-weight:700;font-size:11.5px;flex-shrink:0;">'
            f"{initial}</div>"
        )

    display_title = name if is_auth else "訪客"

    if is_auth:
        return f"""
        <div class="sf-account-entry" title="{_esc(email or display_title)}" style="margin:0;padding:0;width:100%;">
            <div style="display:flex;align-items:center;gap:6px;background:#1E293B;border:1px solid #334155;border-radius:8px;padding:4px 6px;height:34px;box-sizing:border-box;width:100%;">
                {avatar_html}
                <div style="min-width:0;flex:1;font-size:12px;font-weight:600;color:#F8FAFC;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{_esc(display_title)}</div>
                <a href="/auth/logout"
                   style="flex-shrink:0;white-space:nowrap;padding:3px 8px;border-radius:6px;background:#0F172A;color:#F8FAFC;text-decoration:none;font-size:12px;font-weight:600;border:1px solid #334155;">登出</a>
            </div>
        </div>
        """

    login_href = f"/auth/google/login?guest_token={_esc(guest_token)}" if guest_token else "/auth/google/login"
    hint_html = (
        ""
        if oauth_configured
        else '<div style="font-size:10.5px;color:#FCD34D;margin-top:4px;line-height:1.3;">尚未設定 GOOGLE_CLIENT_ID，點擊後將顯示設定指引。</div>'
    )
    return f"""
    <div class="sf-account-entry" title="訪客模式：登入以保存個人學習資料" style="margin:0;padding:0;width:100%;">
        <a href="{login_href}"
           style="display:flex;align-items:center;justify-content:center;gap:6px;height:34px;box-sizing:border-box;padding:0 10px;border-radius:8px;background:#0F766E;color:#FFFFFF;text-decoration:none;font-size:12.5px;font-weight:600;white-space:nowrap;border:1px solid #14B8A6;width:100%;">Google 登入</a>
        {hint_html}
    </div>
    """
