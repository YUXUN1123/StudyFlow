# src/ui/pages/settings.py
"""StudyFlow 集中式「個人設定 / AI 服務設定中心」頁面

設計原則：
1. 清楚區分「平台 AI（由伺服器環境變數／.env 管理，免填金鑰）」與「個人 AI（由使用者自備 API Key，僅暫存於本次瀏覽器工作階段記憶體）」。
2. 嚴格安全不變量：
   - 絕不在前端顯示平台或個人 API Key 明文。
   - 儲存個人 Key 後立刻清空輸入框，僅顯示安全遮罩狀態（如 ****1234）。
   - 平台與個人連線測試完全隔離，個人模式留空絕不誤用平台環境金鑰。
   - 不寫入任何 JSON、對話紀錄、MKP 快取或 Git。
3. 沿用 StudyFlow 專業簡潔亮色學術介面，不堆砌過度裝飾。
"""

import html
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from src.data.ai_session_settings import (
    PROVIDER_CHOICES,
    PROVIDER_DISPLAY_LABELS,
    SessionAISettingsStore,
)
from src.data.llm_client import LLMClient
from src.data.web_push_service import WebPushService


SOURCE_CHOICE_PLATFORM = "平台 AI（由系統環境提供，免填金鑰）"
SOURCE_CHOICE_PERSONAL = "個人 AI（使用自備 API Key，費用由個人帳戶負擔）"


def _source_code_to_label(code: str) -> str:
    return SOURCE_CHOICE_PERSONAL if code == "personal" else SOURCE_CHOICE_PLATFORM


def _source_label_to_code(label: Optional[str]) -> str:
    raw = str(label or "").strip().lower()
    if "personal" in raw or "個人" in raw:
        return "personal"
    return "platform"


def _render_notice_box(message: str, level: str = "info") -> str:
    palette = {
        "ok": ("#ECFDF5", "#A7F3D0", "#065F46"),
        "warn": ("#FFFBEB", "#FDE68A", "#92400E"),
        "error": ("#FEF2F2", "#FECACA", "#991B1B"),
        "info": ("#F8FAFC", "#CBD5E1", "#334155"),
    }
    bg, bd, fg = palette.get(level, palette["info"])
    return (
        f'<div style="padding:10px 14px;border-radius:8px;background:{bg};'
        f'border:1px solid {bd};color:{fg};font-size:13px;line-height:1.55;">'
        f'{html.escape(message)}</div>'
    )


def _render_active_overview_html(status: Dict[str, Any]) -> str:
    """渲染頂部目前生效 AI 服務總覽卡（絕不含金鑰明文）。"""
    ai_source = status.get("ai_source", "platform")
    plat = status.get("platform") or {}

    if ai_source == "personal":
        mode_tag = "個人 AI（跨頁共用工作階段）"
        tag_bg, tag_fg = "#ECFDF5", "#047857"
        prov_disp = status.get("provider_label") or status.get("provider") or "Google (Gemini)"
        model_disp = status.get("model") or ""
        if status.get("has_personal_key"):
            key_state = f"{status.get('personal_key_hint', '已設定')}（僅保留於本次工作階段記憶體，重啟後自動清除）"
            state_color = "#047857"
        else:
            key_state = "尚未輸入個人 API Key（請於下方輸入並套用，或切換回平台 AI）"
            state_color = "#B45309"
    else:
        mode_tag = "平台 AI（預設，免填金鑰）"
        tag_bg, tag_fg = "#EFF6FF", "#1D4ED8"
        prov_disp = plat.get("provider_label") or "Google (Gemini)"
        model_disp = plat.get("model") or "（未定）"
        if not plat.get("valid", True):
            key_state = f"環境設定異常：{plat.get('error', '請檢查環境變數')}（目前自動降級為本地規則模式）"
            state_color = "#B91C1C"
        elif plat.get("has_key"):
            key_state = "已偵測到伺服器環境金鑰（金鑰僅於後端讀取，不向前端顯示）"
            state_color = "#047857"
        else:
            key_state = "尚未偵測到平台環境金鑰（可在專案根目錄建立 .env 或設定系統環境變數，或切換至下方個人 AI）"
            state_color = "#B45309"

    return (
        '<div style="padding:16px 18px;border-radius:10px;background:#FFFFFF;border:1px solid #E2E8F0;margin-bottom:8px;">'
        '<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:10px;">'
        '<div style="font-size:15px;font-weight:700;color:#0F172A;">目前生效 AI 服務狀態</div>'
        f'<span style="padding:3px 10px;border-radius:999px;background:{tag_bg};color:{tag_fg};font-size:12px;font-weight:600;">'
        f'{html.escape(mode_tag)}</span>'
        '</div>'
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;font-size:13px;color:#334155;">'
        f'<div><span style="color:#64748B;">供應商：</span><b>{html.escape(str(prov_disp))}</b></div>'
        f'<div><span style="color:#64748B;">使用模型：</span><code>{html.escape(str(model_disp))}</code></div>'
        '</div>'
        f'<div style="margin-top:8px;font-size:13px;color:{state_color};">{html.escape(key_state)}</div>'
        '</div>'
    )


def _render_platform_card_html(plat: Dict[str, Any]) -> str:
    """渲染平台 AI 環境變數狀態（嚴格不顯示任何金鑰明文）。"""
    if not plat.get("valid", True):
        status_badge = '<span style="color:#B91C1C;font-weight:600;">設定無效（fail-closed）</span>'
        detail = f"錯誤說明：{plat.get('error', '平台環境設定無效')}"
    elif plat.get("has_key"):
        status_badge = '<span style="color:#047857;font-weight:600;">已就緒（已設定環境變數金鑰）</span>'
        detail = "由伺服器環境變數或根目錄 .env 載入，金鑰絕不傳送至瀏覽器。"
    else:
        status_badge = '<span style="color:#B45309;font-weight:600;">未設定 API Key</span>'
        detail = "請參考專案根目錄 .env.example 設定對應供應商金鑰，未設定時系統會誠實降級為本地規則模式。"

    prov = plat.get("provider_label") or "未指定"
    mdl = plat.get("model") or "—"
    return (
        '<div style="padding:14px 16px;border-radius:8px;background:#F8FAFC;border:1px solid #E2E8F0;font-size:13px;color:#334155;line-height:1.65;">'
        f'<div><span style="color:#64748B;">平台供應商：</span><b>{html.escape(str(prov))}</b>'
        f' &nbsp;｜&nbsp; <span style="color:#64748B;">平台模型：</span><code>{html.escape(str(mdl))}</code></div>'
        f'<div><span style="color:#64748B;">金鑰狀態：</span>{status_badge}</div>'
        f'<div style="color:#64748B;font-size:12px;margin-top:4px;">{html.escape(detail)}</div>'
        '</div>'
    )


def _render_personal_key_status_html(status: Dict[str, Any]) -> str:
    if status.get("has_personal_key"):
        hint = html.escape(status.get("personal_key_hint") or "已設定")
        prov = html.escape(status.get("provider_label") or "")
        mdl = html.escape(status.get("model") or "")
        if status.get("ai_source") == "personal":
            return (
                '<div style="padding:8px 12px;border-radius:6px;background:#ECFDF5;border:1px solid #A7F3D0;'
                'color:#065F46;font-size:12.5px;">'
                f'目前工作階段金鑰：{hint}（適用 {prov} / {mdl}，已啟用個人 AI；僅保留於伺服器記憶體，絕不寫入磁碟或回傳明文）'
                '</div>'
            )
        return (
            '<div style="padding:8px 12px;border-radius:6px;background:#FFFBEB;border:1px solid #FDE68A;'
            'color:#92400E;font-size:12.5px;">'
            f'已暫存工作階段金鑰：{hint}（適用 {prov} / {mdl}），但<b>目前未啟用</b>（生效來源為平台 AI）。'
            '請將上方來源切為「個人 AI」並點擊「套用設定」使其生效。'
            '</div>'
        )
    return (
        '<div style="padding:8px 12px;border-radius:6px;background:#F8FAFC;border:1px solid #E2E8F0;'
        'color:#64748B;font-size:12.5px;">'
        '目前尚未暫存個人 API Key。輸入並點擊「套用設定」後，將在本次瀏覽器工作階段中自動套用至主要 AI 功能。'
        '</div>'
    )


class AISettingsUIController:
    """集中式 AI 設定頁控制器（連接 SessionAISettingsStore 與 LLMClient）。"""

    def __init__(
        self,
        *,
        session_store: Optional[SessionAISettingsStore] = None,
        llm_client: Any = LLMClient,
    ) -> None:
        self.llm_client = llm_client if llm_client is not None else LLMClient
        self.session_store = (
            session_store
            if session_store is not None
            else SessionAISettingsStore(llm_client=self.llm_client)
        )

    def get_provider_models(self, provider: Optional[str]) -> Tuple[List[str], str]:
        try:
            p_cls = self.llm_client.get_provider(provider or "gemini")
            return list(p_cls.AVAILABLE_MODELS), p_cls.DEFAULT_MODEL
        except Exception:
            p_cls = self.llm_client.get_provider("gemini")
            return list(p_cls.AVAILABLE_MODELS), p_cls.DEFAULT_MODEL

    def handle_refresh(self, session_id: Optional[str]) -> Tuple[str, str, str, str, Any, Any, str]:
        st = self.session_store.get_public_status(session_id)
        models, default_m = self.get_provider_models(st["provider"])
        active_model = st["model"] if st["model"] in models else default_m
        return (
            _render_active_overview_html(st),
            _render_platform_card_html(st["platform"]),
            _render_personal_key_status_html(st),
            _source_code_to_label(st["ai_source"]),
            gr.update(value=st["provider"]),
            gr.update(choices=models, value=active_model),
            "",
        )

    def handle_provider_change(self, selected_provider: Optional[str]):
        models, default_m = self.get_provider_models(selected_provider)
        return gr.update(choices=models, value=default_m), ""

    def handle_test_platform(self, session_id: Optional[str]) -> Tuple[str, str, str]:
        res = self.session_store.test_platform_connection()
        st = self.session_store.get_public_status(session_id)
        if res.get("ok"):
            prov_label = PROVIDER_DISPLAY_LABELS.get(res.get("provider", ""), res.get("provider", ""))
            notice = _render_notice_box(
                f"平台 AI 連線成功：{prov_label} ({res.get('model', '')})。",
                level="ok",
            )
        else:
            notice = _render_notice_box(
                f"平台 AI 連線失敗：{res.get('message') or '請確認環境變數與網路狀態'}",
                level="warn",
            )
        return _render_active_overview_html(st), _render_platform_card_html(st["platform"]), notice

    def handle_save_settings(
        self,
        session_id: Optional[str],
        source_label: Optional[str],
        selected_provider: Optional[str],
        selected_model: Optional[str],
        personal_key_input: Optional[str],
    ) -> Tuple[str, str, str, str, str]:
        """儲存工作階段 AI 設定，成功後立即清空密碼輸入欄（絕不回傳明文 Key）。"""
        src_code = _source_label_to_code(source_label)
        try:
            st = self.session_store.update_settings(
                session_id,
                ai_source=src_code,
                provider=selected_provider,
                model=selected_model,
                personal_key=personal_key_input,
                keep_existing_key=True,
            )
        except Exception as exc:
            safe_err = LLMClient.sanitize_error_message(
                exc, secret_key=personal_key_input, default_message="設定格式無效"
            )
            st = self.session_store.get_public_status(session_id)
            return (
                _render_active_overview_html(st),
                _render_platform_card_html(st["platform"]),
                _render_personal_key_status_html(st),
                "",
                _render_notice_box(f"設定未套用：{safe_err}", level="error"),
            )

        if st["ai_source"] == "personal":
            if st["has_personal_key"]:
                notice = _render_notice_box(
                    f"已啟用個人 AI（{st['provider_label']} / {st['model']}），"
                    "本次工作階段中所有主要 AI 功能將自動共用此設定。",
                    level="ok",
                )
            else:
                notice = _render_notice_box(
                    f"已切換為個人 AI（{st['provider_label']} / {st['model']}），"
                    "但目前尚未填入個人 API Key；請輸入金鑰後再次點擊「套用設定」，或切回平台 AI。",
                    level="warn",
                )
        else:
            plat = st["platform"]
            if plat.get("valid") and plat.get("has_key"):
                notice = _render_notice_box(
                    f"已啟用平台 AI（{plat['provider_label']} / {plat['model']}），免填個人金鑰即可使用。",
                    level="ok",
                )
            else:
                notice = _render_notice_box(
                    "已切換為平台 AI；目前伺服器尚未設定平台 API Key，呼叫 AI 功能時將自動使用本地規則模式。",
                    level="info",
                )

        # 清空密碼框（回傳 ""），絕不把明文 API Key 留在前端欄位
        return (
            _render_active_overview_html(st),
            _render_platform_card_html(st["platform"]),
            _render_personal_key_status_html(st),
            "",
            notice,
        )

    def handle_save_settings_with_source(
        self,
        session_id: Optional[str],
        source_label: Optional[str],
        selected_provider: Optional[str],
        selected_model: Optional[str],
        personal_key_input: Optional[str],
    ) -> Tuple[str, str, str, str, str, str]:
        """UI 專用包裝：儲存設定後同步回傳實際生效的 source_radio 選項。"""
        overview, plat, pers, cleared_key, notice = self.handle_save_settings(
            session_id,
            source_label,
            selected_provider,
            selected_model,
            personal_key_input,
        )
        st = self.session_store.get_public_status(session_id)
        return overview, plat, pers, cleared_key, notice, _source_code_to_label(st["ai_source"])

    def handle_test_personal(
        self,
        session_id: Optional[str],
        selected_provider: Optional[str],
        selected_model: Optional[str],
        personal_key_input: Optional[str],
    ) -> str:
        """獨立測試個人 AI 連線（嚴格不讀取平台環境金鑰）。"""
        res = self.session_store.test_personal_connection(
            session_id,
            provider=selected_provider,
            model=selected_model,
            candidate_key=personal_key_input,
        )
        if res.get("ok"):
            prov_label = PROVIDER_DISPLAY_LABELS.get(res.get("provider", ""), res.get("provider", ""))
            return _render_notice_box(
                f"個人 AI 連線成功：{prov_label} ({res.get('model', '')})。若尚未套用，請點擊「套用設定」讓各功能生效。",
                level="ok",
            )
        return _render_notice_box(
            f"個人 AI 連線測試未通過：{res.get('message') or '請檢查 API Key 與模型名稱'}",
            level="warn",
        )

    def handle_clear_personal(
        self,
        session_id: Optional[str],
    ) -> Tuple[str, str, str, str, Any, Any, str, str]:
        st = self.session_store.clear_personal_settings(session_id)
        models, default_m = self.get_provider_models(st["provider"])
        return (
            _render_active_overview_html(st),
            _render_platform_card_html(st["platform"]),
            _render_personal_key_status_html(st),
            _source_code_to_label(st["ai_source"]),
            gr.update(value=st["provider"]),
            gr.update(choices=models, value=default_m),
            "",
            _render_notice_box("已清除本次工作階段之個人 API Key 與設定，並切回平台 AI。", level="info"),
        )


def _render_web_push_section_html(ident: Optional[dict] = None) -> str:
    """渲染「跨裝置推播通知」管理區塊（僅已登入 Google 使用者可啟用）。"""
    push_status = WebPushService.get_public_status()
    vapid_ready = bool(push_status.get("enabled"))
    is_google_user = bool(
        isinstance(ident, dict)
        and (ident.get("is_authenticated") or ident.get("authenticated"))
        and str(ident.get("user_id") or "").strip()
    )

    vapid_pill = (
        '<span class="sf-push-pill sf-push-pill-ok">伺服器推播：已設定 VAPID</span>'
        if vapid_ready
        else '<span class="sf-push-pill sf-push-pill-warn">伺服器推播：尚未設定 VAPID 金鑰</span>'
    )

    if not is_google_user:
        body_html = (
            '<div class="sf-push-empty">'
            '僅限已登入 Google 帳號啟用跨裝置推播通知；訪客模式請使用右上角站內通知。'
            '</div>'
        )
    else:
        enable_disabled = "" if vapid_ready else " disabled style='opacity:0.55;cursor:not-allowed;'"
        vapid_hint = (
            ""
            if vapid_ready
            else (
                '<div style="margin-bottom:10px;padding:8px 12px;border-radius:7px;background:#FFFBEB;'
                'border:1px solid #FDE68A;color:#92400E;font-size:12.5px;">'
                '目前伺服器尚未設定 VAPID 金鑰（<code>VAPID_PUBLIC_KEY</code> / <code>VAPID_PRIVATE_KEY</code>），'
                '暫時無法註冊新裝置或發送推播。'
                '</div>'
            )
        )
        body_html = (
            f'{vapid_hint}'
            '<div class="sf-push-toolbar">'
            f'<button type="button" class="sf-push-btn sf-push-btn-primary"{enable_disabled} '
            'onclick="window.StudyFlowPush && window.StudyFlowPush.enableCurrentDevice()">啟用此裝置推播</button>'
            '<button type="button" class="sf-push-btn" '
            'onclick="window.StudyFlowPush && window.StudyFlowPush.disableCurrentDevice()">停用此裝置推播</button>'
            '<button type="button" class="sf-push-btn" '
            'onclick="window.StudyFlowPush && window.StudyFlowPush.refreshDevices()">重新整理裝置清單</button>'
            '</div>'
            '<div id="sf-push-feedback" class="sf-push-feedback"></div>'
            '<div id="sf-push-device-list" class="sf-push-device-list">'
            '<div class="sf-push-empty">點擊「重新整理裝置清單」檢視已綁定裝置。</div>'
            '</div>'
        )

    return (
        '<div class="sf-push-panel">'
        '<div class="sf-push-header">'
        '<div style="font-size:15px;font-weight:700;color:#0F172A;">跨裝置推播通知（Web Push）</div>'
        '</div>'
        '<p style="margin:0 0 10px 0;font-size:12.5px;color:#475569;line-height:1.6;">'
        '同一 Google 帳號可在電腦、手機、平板分別啟用推播通知。每台裝置須各自授權瀏覽器通知權限；'
        '若使用 iOS Safari，請先透過「加入主畫面」安裝 StudyFlow 後再啟用推播。'
        '停用或移除單一裝置不會影響其他已綁定裝置。'
        '</p>'
        '<div class="sf-push-status-row">'
        f'{vapid_pill}'
        '<span class="sf-push-pill">瀏覽器權限：<span id="sf-push-perm-status">尚未檢查</span></span>'
        '</div>'
        f'{body_html}'
        '</div>'
    )


def render_settings_page(
    *,
    controller: Optional[AISettingsUIController] = None,
    ai_session_id_state: Optional[gr.State] = None,
    page_enter_token: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
):
    """渲染集中式「個人設定 / AI 服務設定中心」頁面。"""
    ctrl = controller if controller is not None else AISettingsUIController()
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)
    local_sid_state = (
        ai_session_id_state
        if ai_session_id_state is not None
        else gr.State(value=SessionAISettingsStore.new_session_id)
    )

    init_status = ctrl.session_store.get_public_status(None)
    init_models, init_default_model = ctrl.get_provider_models(init_status["provider"])

    with gr.Column(visible=False, elem_classes=["sf-page-container"]) as page_container:
        gr.HTML(
            '<div style="margin-bottom:14px;">'
            '<h2 style="margin:0 0 6px 0;font-size:22px;font-weight:700;color:#0F172A;">個人設定與 AI 服務中心</h2>'
            '<p style="margin:0;font-size:13.5px;color:#475569;line-height:1.6;">'
            '集中管理平台 AI 與個人 AI 連線設定。<b>平台 AI</b> 由系統環境變數提供，免填金鑰即可使用；'
            '<b>個人 AI</b> 使用您自備的 API Key，僅暫存於本次瀏覽器工作階段記憶體中，絕不寫入磁碟或對話紀錄，重新啟動後自動清除。'
            '</p>'
            '</div>'
        )

        # 頂部目前生效狀態總覽
        active_overview_html = gr.HTML(value=_render_active_overview_html(init_status))

        # 區塊 1：平台 AI 狀態與連線測試
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML(
                '<div style="margin-bottom:8px;">'
                '<h3 style="margin:0 0 4px 0;font-size:16px;font-weight:700;color:#1E293B;">一、平台 AI 服務狀態</h3>'
                '<div style="font-size:12.5px;color:#64748B;">平台金鑰由後端環境變數（或專案根目錄 <code>.env</code>）安全管理，前端絕不讀取或顯示金鑰明文。</div>'
                '</div>'
            )
            platform_card_html = gr.HTML(value=_render_platform_card_html(init_status["platform"]))
            with gr.Row():
                test_platform_btn = gr.Button("測試平台 AI 連線", variant="secondary", scale=1)
                refresh_status_btn = gr.Button("重新整理狀態", variant="secondary", scale=1)
            platform_notice_html = gr.HTML(value="")

        # 區塊 2：個人 AI 設定與平台／個人切換
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML(
                '<div style="margin-bottom:8px;">'
                '<h3 style="margin:0 0 4px 0;font-size:16px;font-weight:700;color:#1E293B;">二、AI 服務來源與個人 AI 設定（跨頁共用）</h3>'
                '<div style="font-size:12.5px;color:#64748B;">在此套用後，本次工作階段的 AI 學習助教、教材重點整理（MKP）、章節複習、個人化練習、錯題重批與教師命題風格分析將自動共用同一份設定。</div>'
                '</div>'
            )
            source_radio = gr.Radio(
                choices=[SOURCE_CHOICE_PLATFORM, SOURCE_CHOICE_PERSONAL],
                value=_source_code_to_label(init_status["ai_source"]),
                label="目前生效的 AI 服務來源",
                interactive=True,
            )
            with gr.Row():
                provider_dd = gr.Dropdown(
                    choices=PROVIDER_CHOICES,
                    value=init_status["provider"],
                    label="個人 AI 供應商",
                    interactive=True,
                    scale=1,
                )
                model_dd = gr.Dropdown(
                    choices=init_models,
                    value=init_default_model,
                    label="個人 AI 模型（現行官方有效模型）",
                    interactive=True,
                    scale=1,
                )
            personal_key_tb = gr.Textbox(
                label="個人 API Key（密碼輸入；點擊「套用設定」後將立即清空輸入框，僅留存於本次工作階段記憶體）",
                placeholder="例如：AIza... / sk-... / sk-ant-...（若已暫存同供應商金鑰，留空可僅調整模型或切換模式）",
                type="password",
            )
            personal_key_status_html = gr.HTML(value=_render_personal_key_status_html(init_status))
            with gr.Row():
                save_settings_btn = gr.Button("套用設定", variant="primary", scale=2)
                test_personal_btn = gr.Button("測試個人 AI 連線", variant="secondary", scale=1)
                clear_personal_btn = gr.Button("清除個人設定", variant="secondary", scale=1)
            personal_notice_html = gr.HTML(value="")

        # 區塊 3：跨裝置推播通知（Web Push）
        web_push_section_html = gr.HTML(value=_render_web_push_section_html(None))

        # 區塊 4：共用範圍與安全說明
        gr.HTML(
            '<div style="padding:12px 16px;border-radius:8px;background:#F8FAFC;border:1px solid #E2E8F0;font-size:12.5px;color:#475569;line-height:1.65;">'
            '<div style="font-weight:700;color:#1E293B;margin-bottom:4px;">共用範圍與安全說明</div>'
            '<div>• <b>已共用此工作階段設定之功能</b>：AI 學習助教、教材重點整理（StudyNote / MKP）、個人化章節複習、個人化練習（AI 出題與批改）、錯題管理（待複核重批）、教師命題風格分析。</div>'
            '<div>• <b>獨立入口說明</b>：教師考題分析之舊版「AI 考點分析」仍保留原有單次 Gemini API Key 欄位與平台環境變數支援；讀書規劃難度評估與彈性分類 AI 建議目前維持使用平台 AI。</div>'
            '<div>• <b>安全保證</b>：個人 API Key 絕不寫入磁碟 JSON、對話紀錄、MKP 快取或 Git，且不存放於瀏覽器可讀取之 HTML 或永久狀態。</div>'
            '</div>'
        )

        # 事件綁定（僅在使用者手動切換供應商時重設模型選單，避免 handle_refresh 程式更新供應商時覆蓋非預設模型）
        provider_dd.input(
            fn=ctrl.handle_provider_change,
            inputs=[provider_dd],
            outputs=[model_dd, personal_notice_html],
            show_progress="hidden",
        )
        test_platform_btn.click(
            fn=ctrl.handle_test_platform,
            inputs=[local_sid_state],
            outputs=[active_overview_html, platform_card_html, platform_notice_html],
        )
        refresh_status_btn.click(
            fn=ctrl.handle_refresh,
            inputs=[local_sid_state],
            outputs=[
                active_overview_html,
                platform_card_html,
                personal_key_status_html,
                source_radio,
                provider_dd,
                model_dd,
                platform_notice_html,
            ],
            show_progress="hidden",
        )
        save_settings_btn.click(
            fn=ctrl.handle_save_settings_with_source,
            inputs=[local_sid_state, source_radio, provider_dd, model_dd, personal_key_tb],
            outputs=[
                active_overview_html,
                platform_card_html,
                personal_key_status_html,
                personal_key_tb,
                personal_notice_html,
                source_radio,
            ],
        )
        test_personal_btn.click(
            fn=ctrl.handle_test_personal,
            inputs=[local_sid_state, provider_dd, model_dd, personal_key_tb],
            outputs=[personal_notice_html],
        )
        clear_personal_btn.click(
            fn=ctrl.handle_clear_personal,
            inputs=[local_sid_state],
            outputs=[
                active_overview_html,
                platform_card_html,
                personal_key_status_html,
                source_radio,
                provider_dd,
                model_dd,
                personal_key_tb,
                personal_notice_html,
            ],
        )

        def _handle_page_enter(sid, ident):
            base = ctrl.handle_refresh(sid)
            return (*base, _render_web_push_section_html(ident))

        if page_enter_token is not None:
            page_enter_token.change(
                fn=_handle_page_enter,
                inputs=[local_sid_state, local_ident_state],
                outputs=[
                    active_overview_html,
                    platform_card_html,
                    personal_key_status_html,
                    source_radio,
                    provider_dd,
                    model_dd,
                    platform_notice_html,
                    web_push_section_html,
                ],
                show_progress="hidden",
            )

    return page_container
