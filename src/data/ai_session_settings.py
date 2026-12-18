# src/data/ai_session_settings.py
"""StudyFlow 工作階段 AI 服務共用設定（Session-Scoped In-Memory AI Settings Store）

安全設計不變量（Invariants）：
1. 個人 API Key 僅保存於後端行程記憶體中，依瀏覽器工作階段（opaque session_id）隔離。
2. 絕不寫入任何 JSON、SQLite、對話紀錄、MKP 快取、日誌或 Git。
3. 絕不將 API Key 明文存入 gr.State 或回傳給前端（對外僅回傳遮罩尾碼提示，如 ****1234）。
4. 嚴格隔離平台 AI 與個人 AI：
   - 平台模式一律回傳 provider=None, model=None, personal_key=None，由 LLMClient.resolve_runtime_config(ai_source="platform") 獨立解析。
   - 個人模式更換供應商若未提供新 Key，自動清除舊供應商 Key，絕不將 A 供應商金鑰誤送給 B 供應商。
   - 個人模式測試連線留空時絕不回退讀取平台環境金鑰。
"""

import html
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.data.llm_client import LLMClient


PROVIDER_DISPLAY_LABELS: Dict[str, str] = {
    "gemini": "Google (Gemini)",
    "openai": "OpenAI (GPT)",
    "anthropic": "Anthropic (Claude)",
}

PROVIDER_CHOICES: List[Tuple[str, str]] = [
    ("Google (Gemini)", "gemini"),
    ("OpenAI (GPT)", "openai"),
    ("Anthropic (Claude)", "anthropic"),
]

_DEFAULT_SESSION_ID = "local_default_session"
_MAX_SESSIONS = 256


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def mask_api_key_hint(raw_key: Optional[str]) -> str:
    """產出安全的金鑰狀態提示（僅顯示末 4 碼遮罩，絕不回傳明文）。"""
    s = str(raw_key or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "已設定（****）"
    return f"已設定（****{s[-4:]}）"


class SessionAISettingsStore:
    """依工作階段隔離的純記憶體 AI 設定管理中心（支援平台 AI / 個人 AI 切換與跨頁共用）。"""

    def __init__(self, *, llm_client: Any = LLMClient, max_sessions: int = _MAX_SESSIONS) -> None:
        self._llm_client = llm_client if llm_client is not None else LLMClient
        self._max_sessions = max(16, int(max_sessions))
        self._lock = threading.RLock()
        self._sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    @staticmethod
    def new_session_id() -> str:
        """產生僅供查詢記憶體設定之不透明工作階段識別碼（絕不含金鑰）。"""
        return f"aisess-{uuid.uuid4().hex[:16]}"

    @staticmethod
    def _norm_sid(session_id: Optional[str]) -> str:
        s = str(session_id or "").strip()
        return s if s else _DEFAULT_SESSION_ID

    def _default_record(self) -> Dict[str, Any]:
        default_prov = "gemini"
        prov_cls = self._llm_client.get_provider(default_prov)
        return {
            "ai_source": "platform",
            "provider": prov_cls.PROVIDER_NAME,
            "model": prov_cls.DEFAULT_MODEL,
            "_personal_key": "",
            "updated_at": _utc_now_iso(),
        }

    def _get_or_init_locked(self, session_id: Optional[str]) -> Dict[str, Any]:
        sid = self._norm_sid(session_id)
        if sid in self._sessions:
            self._sessions.move_to_end(sid)
            return self._sessions[sid]
        rec = self._default_record()
        self._sessions[sid] = rec
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return rec

    def get_platform_status(self) -> Dict[str, Any]:
        """查詢目前平台 AI 環境變數組態狀態（絕不含金鑰明文）。"""
        try:
            rt = self._llm_client.resolve_runtime_config(ai_source="platform")
        except Exception as exc:
            safe_msg = LLMClient.sanitize_error_message(
                exc, default_message="平台 AI 環境設定無效", max_len=180
            )
            return {
                "valid": False,
                "provider": "",
                "provider_label": "未就緒",
                "model": "",
                "has_key": False,
                "error": safe_msg,
            }
        prov = str(rt.get("provider") or "gemini")
        model = str(rt.get("model") or "")
        return {
            "valid": True,
            "provider": prov,
            "provider_label": PROVIDER_DISPLAY_LABELS.get(prov, prov),
            "model": model,
            "has_key": bool(rt.get("has_key")),
            "error": "",
        }

    def get_public_status(self, session_id: Optional[str]) -> Dict[str, Any]:
        """取得該工作階段之安全公開狀態（絕不含個人或平台 API Key 明文）。"""
        with self._lock:
            rec = self._get_or_init_locked(session_id)
            ai_source = rec["ai_source"]
            provider = rec["provider"]
            model = rec["model"]
            has_personal_key = bool(rec["_personal_key"])
            key_hint = mask_api_key_hint(rec["_personal_key"])
            updated_at = rec["updated_at"]

        plat = self.get_platform_status()
        return {
            "ai_source": ai_source,
            "provider": provider,
            "provider_label": PROVIDER_DISPLAY_LABELS.get(provider, provider),
            "model": model,
            "has_personal_key": has_personal_key,
            "personal_key_hint": key_hint,
            "updated_at": updated_at,
            "platform": plat,
        }

    def update_settings(
        self,
        session_id: Optional[str],
        *,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        keep_existing_key: bool = True,
    ) -> Dict[str, Any]:
        """更新該工作階段之 AI 服務偏好與（可選）記憶體個人 API Key；回傳安全狀態摘要。"""
        new_key_clean = str(personal_key or "").strip()
        # 若使用者本次明確輸入非空個人 API Key，自動切換為 personal 模式，避免「已存 Key 卻仍停在 platform」之狀態分裂
        src_clean = (
            "personal"
            if (new_key_clean or str(ai_source or "").strip().lower() == "personal")
            else "platform"
        )

        with self._lock:
            rec = self._get_or_init_locked(session_id)
            old_provider = rec["provider"]

            target_prov_name = str(provider or old_provider or "gemini").strip().lower()
            prov_cls = self._llm_client.get_provider(target_prov_name)
            norm_prov = prov_cls.PROVIDER_NAME

            if model is not None and str(model).strip():
                norm_model = self._llm_client.validate_model_name(str(model).strip())
            elif norm_prov != old_provider:
                norm_model = prov_cls.DEFAULT_MODEL
            else:
                norm_model = rec["model"] or prov_cls.DEFAULT_MODEL

            if new_key_clean:
                rec["_personal_key"] = new_key_clean
            elif not keep_existing_key or norm_prov != old_provider:
                # 若更換供應商且未提供新金鑰，立即清除舊供應商金鑰，避免錯送跨供應商金鑰
                rec["_personal_key"] = ""

            rec["ai_source"] = src_clean
            rec["provider"] = norm_prov
            rec["model"] = norm_model
            rec["updated_at"] = _utc_now_iso()

        return self.get_public_status(session_id)

    def clear_personal_settings(self, session_id: Optional[str]) -> Dict[str, Any]:
        """清除該工作階段的個人 API Key 並重設回平台 AI 預設值。"""
        with self._lock:
            sid = self._norm_sid(session_id)
            self._sessions[sid] = self._default_record()
            self._sessions.move_to_end(sid)
        return self.get_public_status(session_id)

    def resolve_call_params(
        self,
        session_id: Optional[str],
        *,
        explicit_ai_source: Optional[str] = None,
        explicit_provider: Optional[str] = None,
        explicit_model: Optional[str] = None,
        explicit_personal_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """解析單次後端 AI 呼叫所需之 (ai_source, provider, model, personal_key)。

        規則：
        1. 若呼叫端明確傳入個人模式與個人 Key（向下相容既有機制與單元測試），優先採用顯式參數。
        2. 否則採用本工作階段在「個人設定」中設定的共用模式：
           - 若共用模式為 personal：使用記憶體中之 provider / model / _personal_key。
           - 若共用模式為 platform：嚴格回傳 provider=None / model=None / personal_key=None。
        """
        exp_src = str(explicit_ai_source or "").strip().lower()
        exp_key = str(explicit_personal_key or "").strip()
        if exp_src == "personal" and exp_key:
            prov_name = str(explicit_provider or "gemini").strip().lower() or "gemini"
            mdl_clean = str(explicit_model or "").strip() or None
            return {
                "ai_source": "personal",
                "provider": prov_name,
                "model": mdl_clean,
                "personal_key": exp_key,
            }

        with self._lock:
            rec = self._get_or_init_locked(session_id)
            if rec["ai_source"] == "personal":
                return {
                    "ai_source": "personal",
                    "provider": rec["provider"],
                    "model": rec["model"],
                    "personal_key": rec["_personal_key"] or None,
                }
            return {
                "ai_source": "platform",
                "provider": None,
                "model": None,
                "personal_key": None,
            }

    def test_platform_connection(self, timeout: int = 10) -> Dict[str, Any]:
        """獨立測試平台 AI 環境設定連線（絕不讀取個人設定）。"""
        return self._llm_client.test_connection(
            ai_source="platform",
            timeout=timeout,
        )

    def test_personal_connection(
        self,
        session_id: Optional[str],
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        candidate_key: Optional[str] = None,
        timeout: int = 10,
    ) -> Dict[str, Any]:
        """獨立測試個人 AI 連線（嚴格隔離平台環境金鑰；未輸入且記憶體無對應供應商金鑰時直接回報未提供）。"""
        cand_clean = str(candidate_key or "").strip()
        with self._lock:
            rec = self._get_or_init_locked(session_id)
            target_prov = str(provider or rec["provider"] or "gemini").strip().lower()
            target_model = str(model or "").strip() or None
            if cand_clean:
                eff_key = cand_clean
            elif target_prov == rec["provider"] and rec["_personal_key"]:
                eff_key = rec["_personal_key"]
            else:
                eff_key = ""

        return self._llm_client.test_connection(
            provider=target_prov,
            api_key=eff_key,
            model=target_model,
            timeout=timeout,
            ai_source="personal",
        )

    def render_compact_status_html(
        self,
        session_id: Optional[str],
        *,
        feature_label: str = "",
    ) -> str:
        """產出各功能頁面共用的精簡 AI 服務狀態列 HTML（絕不含任何 API Key 明文）。"""
        st = self.get_public_status(session_id)
        prefix = f"<span>{html.escape(feature_label)}｜</span>" if feature_label else ""
        if st["ai_source"] == "personal":
            prov_disp = html.escape(st["provider_label"])
            mdl_disp = html.escape(st["model"])
            if st["has_personal_key"]:
                hint = html.escape(st["personal_key_hint"])
                badge = (
                    f'<span style="color:#047857;font-weight:600;">個人 AI（共用設定）：{prov_disp} / {mdl_disp}</span>'
                    f' <span style="color:#475569;">｜{hint}（僅存於本次工作階段記憶體）</span>'
                )
            else:
                badge = (
                    f'<span style="color:#B45309;font-weight:600;">個人 AI（尚未填入 API Key）：{prov_disp} / {mdl_disp}</span>'
                    ' <span style="color:#64748B;">｜請至左側「個人設定」填入或切回平台 AI</span>'
                )
        else:
            plat = st["platform"]
            if not plat["valid"]:
                err = html.escape(plat["error"])
                badge = (
                    f'<span style="color:#B91C1C;font-weight:600;">平台 AI 設定異常：{err}</span>'
                    ' <span style="color:#64748B;">｜提問／整理將自動改用本地規則模式</span>'
                )
            elif plat["has_key"]:
                prov_disp = html.escape(plat["provider_label"])
                mdl_disp = html.escape(plat["model"])
                badge = (
                    f'<span style="color:#1D4ED8;font-weight:600;">平台 AI：{prov_disp} / {mdl_disp}</span>'
                    ' <span style="color:#475569;">｜環境金鑰已就緒（免填金鑰）</span>'
                )
            else:
                prov_disp = html.escape(plat["provider_label"])
                mdl_disp = html.escape(plat["model"])
                badge = (
                    f'<span style="color:#B45309;font-weight:600;">平台 AI：{prov_disp} / {mdl_disp}（尚未偵測到平台金鑰）</span>'
                    ' <span style="color:#64748B;">｜將使用本地規則模式，或可至左側「個人設定」改用個人 AI</span>'
                )

        return (
            '<div class="sf-shared-ai-banner" '
            'style="padding:8px 12px;margin:6px 0 10px 0;border-radius:8px;'
            'background:#F8FAFC;border:1px solid #E2E8F0;font-size:13px;line-height:1.5;color:#334155;">'
            f'{prefix}{badge}'
            ' <span style="color:#94A3B8;font-size:12px;">（如需調整請前往左側「個人設定」）</span>'
            '</div>'
        )


def save_user_ai_preferences(
    auth_identity: Optional[Dict[str, Any]],
    *,
    ai_source: str,
    provider: str,
    model: str,
    base_data_dir: Optional[str] = None,
) -> bool:
    """僅為已登入使用者持久化非敏感 AI 偏好（絕不寫入 API Key 或 Token）。"""
    if not isinstance(auth_identity, dict) or not auth_identity.get("is_authenticated"):
        return False
    from src.data.user_storage_context import UserStorageContext
    import json, os

    ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=base_data_dir)
    pref_path = ctx.get_path("ai_preferences.json")
    payload = {
        "ai_source": "personal" if str(ai_source).strip().lower() == "personal" else "platform",
        "personal_provider": str(provider or "").strip()[:40],
        "personal_model": str(model or "").strip()[:120],
    }
    tmp = f"{pref_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, pref_path)
    return True


def load_user_ai_preferences(
    auth_identity: Optional[Dict[str, Any]],
    *,
    base_data_dir: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """讀取已登入使用者的非敏感 AI 偏好（訪客回傳 None）。"""
    if not isinstance(auth_identity, dict) or not auth_identity.get("is_authenticated"):
        return None
    from src.data.user_storage_context import UserStorageContext
    import json, os

    ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=base_data_dir)
    pref_path = ctx.get_path("ai_preferences.json")
    if not os.path.exists(pref_path):
        return None
    try:
        with open(pref_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        return {
            "ai_source": "personal" if str(data.get("ai_source")).strip().lower() == "personal" else "platform",
            "personal_provider": str(data.get("personal_provider") or "").strip()[:40],
            "personal_model": str(data.get("personal_model") or "").strip()[:120],
        }
    except Exception:
        return None
