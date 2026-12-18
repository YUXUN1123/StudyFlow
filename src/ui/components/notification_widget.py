# src/ui/components/notification_widget.py
"""StudyFlow 全站右上角固定通知鈴鐺與右側抽屜面板元件（方案 C）。

職責：
1. 100% 沿用 src.data.notification_service.NotificationService，不重複實作後端邏輯。
2. 嚴格透過伺服器端 auth_identity_state 隔離不同 Google 使用者與訪客，無效身分回傳空清單與 0 未讀。
3. 透過既有 nav_radio 導覽狀態完成點擊通知導向 target_page，不另建導覽系統。
"""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from src.config import NAVIGATION_PAGES
from src.data.notification_service import NotificationService

_TYPE_LABELS: Dict[str, Tuple[str, str, str]] = {
    "exam_upcoming": ("考試提醒", "#991B1B", "#FEF2F2"),
    "task_overdue": ("逾期任務", "#9A3412", "#FFF7ED"),
    "task_today": ("今日任務", "#1E40AF", "#EFF6FF"),
    "plan_adjusted": ("讀書計畫調整", "#0F766E", "#F0FDFA"),
}


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def format_unread_badge_text(unread_count: int) -> str:
    cnt = max(0, int(unread_count or 0))
    if cnt <= 0:
        return ""
    if cnt > 99:
        return "99+"
    return str(cnt)


def render_notification_bell_html(unread_count: int = 0) -> str:
    """渲染固定於全站右上角的精簡通知鈴鐺按鈕（無未讀時不顯示紅色徽章；>99 顯示 99+）。"""
    badge_text = format_unread_badge_text(unread_count)
    badge_html = (
        f'<span class="sf-notif-badge" aria-label="未讀通知 {badge_text} 則">{_esc(badge_text)}</span>'
        if badge_text
        else ""
    )
    aria = f"開啟通知面板（{badge_text} 則未讀）" if badge_text else "開啟通知面板"
    return (
        f'<button type="button" id="sf-notif-bell-btn" class="sf-notif-bell-btn" '
        f'aria-label="{_esc(aria)}" title="站內通知" '
        'onclick="if(window.__sfOpenNotifDrawer){window.__sfOpenNotifDrawer();}">'
        '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path>'
        '<path d="M13.73 21a2 2 0 0 1-3.46 0"></path>'
        "</svg>"
        f"{badge_html}"
        "</button>"
    )


def render_drawer_header_html(unread_count: int = 0, total_count: int = 0) -> str:
    cnt = max(0, int(unread_count or 0))
    tot = max(0, int(total_count or 0))
    pill = (
        f'<span class="sf-notif-unread-pill">{cnt} 則未讀</span>'
        if cnt > 0
        else '<span class="sf-notif-unread-pill sf-notif-unread-pill-zero">已全部讀完</span>'
    )
    return (
        '<div class="sf-notif-drawer-title-wrap">'
        '<span class="sf-notif-drawer-title">通知</span>'
        f"{pill}"
        f'<span class="sf-notif-total-meta">共 {tot} 則</span>'
        "</div>"
    )


def render_notification_list_html(notifications: List[Dict[str, Any]]) -> str:
    """渲染右側通知抽屜內的通知清單（區分已讀／未讀，提供單則已讀、忽略與前往對應頁面）。"""
    if not notifications:
        return (
            '<div class="sf-notif-empty">'
            '<div class="sf-notif-empty-title">目前沒有新通知</div>'
            '<div class="sf-notif-empty-sub">當您建立讀書計畫、接近考試日期或有待完成任務時，提醒會顯示在這裡。</div>'
            "</div>"
        )

    cards: List[str] = []
    for item in notifications:
        nid = str(item.get("notification_id") or "").strip()
        ntype = str(item.get("type") or "").strip()
        label, fg, bg = _TYPE_LABELS.get(ntype, ("系統提醒", "#334155", "#F1F5F9"))
        title = str(item.get("title") or "通知").strip()
        message = str(item.get("message") or "").strip()
        event_date = str(item.get("event_date") or "").strip()
        subject = str(item.get("subject") or "").strip()
        ws_name = str(item.get("workspace_name") or "").strip()
        target_page = str(item.get("target_page") or "").strip()
        is_read = bool(item.get("is_read"))

        state_cls = "sf-notif-item sf-notif-item-read" if is_read else "sf-notif-item sf-notif-item-unread"
        dot_html = "" if is_read else '<span class="sf-notif-dot" aria-hidden="true"></span>'

        meta_parts = [p for p in (ws_name, subject, event_date) if p]
        meta_html = (
            f'<div class="sf-notif-meta">{_esc(" · ".join(meta_parts))}</div>'
            if meta_parts
            else ""
        )

        # 安全編碼 JS 參數（透過 HTML attribute + data-*，避免 inline JS 注入）
        nid_esc = _esc(nid)
        target_esc = _esc(target_page if target_page in NAVIGATION_PAGES else "")

        read_btn = (
            ""
            if is_read
            else (
                f'<button type="button" class="sf-notif-act-btn" '
                f'data-sf-action="mark_read" data-sf-nid="{nid_esc}" '
                'onclick="window.__sfNotifAction && window.__sfNotifAction(this)">標記已讀</button>'
            )
        )
        nav_btn = (
            f'<button type="button" class="sf-notif-act-btn sf-notif-act-link" '
            f'data-sf-action="navigate" data-sf-nid="{nid_esc}" data-sf-target="{target_esc}" '
            f'onclick="window.__sfNotifAction && window.__sfNotifAction(this)">前往{_esc(target_page)}</button>'
            if target_esc
            else ""
        )
        dismiss_btn = (
            f'<button type="button" class="sf-notif-act-btn sf-notif-act-muted" '
            f'data-sf-action="dismiss" data-sf-nid="{nid_esc}" '
            'onclick="window.__sfNotifAction && window.__sfNotifAction(this)">忽略</button>'
        )

        cards.append(
            f'<article class="{state_cls}" data-notification-id="{nid_esc}" data-read="{"true" if is_read else "false"}">'
            '<div class="sf-notif-item-top">'
            f'<span class="sf-notif-type-badge" style="color:{fg};background:{bg};">{_esc(label)}</span>'
            f"{dot_html}"
            "</div>"
            f'<div class="sf-notif-item-title">{_esc(title)}</div>'
            f'<div class="sf-notif-item-msg">{_esc(message)}</div>'
            f"{meta_html}"
            '<div class="sf-notif-item-actions">'
            f"{nav_btn}{read_btn}{dismiss_btn}"
            "</div>"
            "</article>"
        )

    return f'<div class="sf-notif-list">{"".join(cards)}</div>'


class NotificationUIController:
    """封裝通知 UI 狀態更新與 NotificationService 呼叫（便於單元測試與 app.py 接線）。"""

    def __init__(self, *, base_data_dir: Optional[str] = None) -> None:
        self._base_data_dir = base_data_dir

    def refresh_summary(self, identity: Optional[Dict[str, Any]]) -> Tuple[str, str, str, Optional[str]]:
        """依當前伺服器端 identity 讀取最新通知並產出 (bell_html, header_html, list_html, owner_id)。"""
        data = NotificationService.list_notifications(identity, base_data_dir=self._base_data_dir)
        unread = int(data["unread_count"])
        total = int(data["total_count"])
        owner_id = data.get("owner_id")
        return (
            render_notification_bell_html(unread),
            render_drawer_header_html(unread, total),
            render_notification_list_html(data["notifications"]),
            owner_id,
        )

    def handle_open_drawer(self, identity: Optional[Dict[str, Any]]):
        """開啟抽屜並即時重新取得最新通知。"""
        bell_html, header_html, list_html, owner_id = self.refresh_summary(identity)
        return (
            gr.update(visible=True),
            gr.update(visible=True),
            bell_html,
            header_html,
            list_html,
            owner_id,
        )

    def handle_close_drawer(self):
        return gr.update(visible=False), gr.update(visible=False)

    def handle_mark_all_read(self, identity: Optional[Dict[str, Any]]):
        NotificationService.mark_all_as_read(identity, base_data_dir=self._base_data_dir)
        bell_html, header_html, list_html, owner_id = self.refresh_summary(identity)
        return bell_html, header_html, list_html, owner_id

    def handle_item_action(
        self,
        raw_payload: Optional[str],
        identity: Optional[Dict[str, Any]],
    ):
        """處理單則通知的標記已讀、忽略或導向 target_page。"""
        action = ""
        nid = ""
        target_page = ""
        try:
            parsed = json.loads(str(raw_payload or "{}"))
            if isinstance(parsed, dict):
                action = str(parsed.get("action") or "").strip()
                nid = str(parsed.get("nid") or "").strip()
                target_page = str(parsed.get("target") or "").strip()
        except Exception:
            pass

        drawer_vis = gr.skip()
        backdrop_vis = gr.skip()
        nav_upd = gr.skip()

        if action == "mark_read" and nid:
            NotificationService.mark_as_read(identity, nid, base_data_dir=self._base_data_dir)
        elif action == "dismiss" and nid:
            NotificationService.dismiss_notification(identity, nid, base_data_dir=self._base_data_dir)
        elif action == "navigate":
            if nid:
                NotificationService.mark_as_read(identity, nid, base_data_dir=self._base_data_dir)
            if target_page in NAVIGATION_PAGES:
                nav_upd = target_page
                drawer_vis = gr.update(visible=False)
                backdrop_vis = gr.update(visible=False)

        bell_html, header_html, list_html, owner_id = self.refresh_summary(identity)
        return (
            drawer_vis,
            backdrop_vis,
            bell_html,
            header_html,
            list_html,
            owner_id,
            nav_upd,
        )


def create_notification_widget(
    *,
    auth_identity_state: gr.State,
    nav_radio: gr.Textbox,
    controller: Optional[NotificationUIController] = None,
) -> Dict[str, Any]:
    """建立全站共用右上角固定通知鈴鐺與右側抽屜面板，並綁定所有事件。"""
    ctrl = controller or NotificationUIController()

    notif_owner_state = gr.State(value=None)

    # 1. 固定於右上角的通知鈴鐺（獨立浮動定位，不影響原本頁面排版）
    notif_bell_html = gr.HTML(
        value=render_notification_bell_html(0),
        elem_classes=["sf-notif-bell-wrap"],
    )

    # 2. 半透明背景遮罩（展開抽屜時顯示，點擊可關閉）
    notif_backdrop = gr.HTML(
        value='<div class="sf-notif-backdrop" onclick="if(window.__sfCloseNotifDrawer){window.__sfCloseNotifDrawer();}"></div>',
        visible=False,
        elem_classes=["sf-notif-backdrop-wrap"],
    )

    # 3. 右側展開通知抽屜面板
    with gr.Column(visible=False, elem_classes=["sf-notif-drawer"]) as notif_drawer:
        with gr.Row(elem_classes=["sf-notif-drawer-header"]):
            notif_header_html = gr.HTML(
                value=render_drawer_header_html(0, 0),
                elem_classes=["sf-notif-header-wrap"],
            )
            notif_close_btn = gr.Button(
                "✕",
                variant="secondary",
                size="sm",
                elem_id="sf-notif-close-btn",
                elem_classes=["sf-notif-close-btn"],
            )
        with gr.Row(elem_classes=["sf-notif-drawer-toolbar"]):
            notif_mark_all_btn = gr.Button(
                "全部標記為已讀",
                variant="secondary",
                size="sm",
                elem_classes=["sf-notif-mark-all-btn"],
            )
        notif_list_html = gr.HTML(
            value=render_notification_list_html([]),
            elem_classes=["sf-notif-list-scroll"],
        )

    # 4. 隱藏觸發橋接元件（供右上角鈴鐺與清單內按鈕呼叫 Gradio 後端）
    notif_open_trigger = gr.Button("", visible=True, elem_id="sf-notif-open-trigger", elem_classes=["sf-notif-hidden-bridge"])
    notif_action_input = gr.Textbox(value="", visible=True, elem_id="sf-notif-action-input", elem_classes=["sf-notif-hidden-bridge"])
    notif_action_trigger = gr.Button("", visible=True, elem_id="sf-notif-action-trigger", elem_classes=["sf-notif-hidden-bridge"])

    notif_open_trigger.click(
        fn=ctrl.handle_open_drawer,
        inputs=[auth_identity_state],
        outputs=[
            notif_drawer,
            notif_backdrop,
            notif_bell_html,
            notif_header_html,
            notif_list_html,
            notif_owner_state,
        ],
        show_progress="hidden",
    )

    notif_close_btn.click(
        fn=ctrl.handle_close_drawer,
        inputs=[],
        outputs=[notif_drawer, notif_backdrop],
        show_progress="hidden",
        queue=False,
    )

    notif_mark_all_btn.click(
        fn=ctrl.handle_mark_all_read,
        inputs=[auth_identity_state],
        outputs=[notif_bell_html, notif_header_html, notif_list_html, notif_owner_state],
        show_progress="hidden",
    )

    notif_action_trigger.click(
        fn=ctrl.handle_item_action,
        inputs=[notif_action_input, auth_identity_state],
        outputs=[
            notif_drawer,
            notif_backdrop,
            notif_bell_html,
            notif_header_html,
            notif_list_html,
            notif_owner_state,
            nav_radio,
        ],
        show_progress="hidden",
    )

    return {
        "controller": ctrl,
        "bell_html": notif_bell_html,
        "backdrop": notif_backdrop,
        "drawer": notif_drawer,
        "header_html": notif_header_html,
        "list_html": notif_list_html,
        "owner_state": notif_owner_state,
    }
