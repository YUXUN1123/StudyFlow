# src/ui/components/sidebar.py
"""
左側導覽列元件（純按鈕導覽列，無 Radio 圓圈，支援固定側邊欄與 RWD）。
"""
import gradio as gr
from src.config import NAVIGATION_PAGES


def create_sidebar():
    """建立左側導覽選單，回傳 (nav_state, home_logo_btn, nav_buttons_dict)。"""
    sidebar_pages = [p for p in NAVIGATION_PAGES if p not in ("首頁", "個人設定")]
    nav_buttons = {}
    with gr.Column(scale=1, min_width=240, elem_classes=["sidebar-panel"]):
        home_logo_btn = gr.Button(
            "S  StudyFlow",
            elem_classes=["brand-home-btn"],
        )

        # 隱藏的目前頁面狀態，維持與既有跨頁跳轉 (outputs=[nav_radio]) 的 100% 相容
        nav_state = gr.Textbox(value="首頁", visible=False)

        with gr.Column(elem_classes=["sf-nav-list"]):
            for page_name in sidebar_pages:
                nav_buttons[page_name] = gr.Button(
                    page_name,
                    variant="secondary",
                    elem_classes=["sf-nav-btn"],
                )

    return nav_state, home_logo_btn, nav_buttons
