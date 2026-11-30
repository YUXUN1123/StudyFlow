# app.py
"""
StudyFlow - AI 個人化學習管理平台
主應用程式進入點。

負責：
1. 載入全域樣式與配置
2. 建立響應式版面（左側側邊欄 + 右側主內容區）
3. 綁定頁面切換邏輯
"""
import gradio as gr
from src.config import APP_TITLE, APP_SUBTITLE, NAVIGATION_PAGES, EXAM_UPLOADS_DIR, MATERIAL_UPLOADS_DIR
from src.ui.styles import CUSTOM_CSS
from src.ui.components.sidebar import create_sidebar
from src.ui.pages.home import render_home_page
from src.ui.pages.placeholder import render_placeholder_page
from src.ui.pages.exams import render_exams_page
from src.ui.pages.materials import render_materials_page

def build_app():
    """構建 Gradio 應用介面"""
    with gr.Blocks(title=f"{APP_TITLE} - {APP_SUBTITLE}") as app:
        with gr.Row(elem_classes=["main-wrapper"]):
            # 左側導覽欄 (RWD: 電腦寬度佔 1，手機自動摺疊)
            nav_radio = create_sidebar()

            # 右側主要功能展示區
            with gr.Column(scale=4):
                pages_dict = {}

                # 1. 建立首頁
                pages_dict["首頁"] = render_home_page()

                # 2. 建立教師考題分析（實際功能）
                pages_dict["教師考題分析"] = render_exams_page()

                # 3. 建立教材管理（Phase 2 實際功能）
                pages_dict["教材管理"] = render_materials_page()

                # 4. 建立其餘各功能頁面骨架
                for page_name in NAVIGATION_PAGES:
                    if page_name not in ("首頁", "教師考題分析", "教材管理"):
                        pages_dict[page_name] = render_placeholder_page(page_name)

                # 3. 定義頁面切換事件處理
                def switch_page(selected_page):
                    """
                    根據選取的導覽按鈕，切換頁面的 visible 屬性
                    """
                    updates = []
                    for name in NAVIGATION_PAGES:
                        page_component = pages_dict[name]
                        # 只有被選中的頁面為 visible=True，其餘為 False
                        is_visible = (name == selected_page)
                        updates.append(gr.update(visible=is_visible))
                    return updates

                # 監聽導覽列選項切換
                nav_radio.change(
                    fn=switch_page,
                    inputs=[nav_radio],
                    outputs=[pages_dict[p] for p in NAVIGATION_PAGES]
                )

    return app

if __name__ == "__main__":
    app = build_app()
    theme = gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Noto Sans TC"), "sans-serif"]
    )
    # 啟動 Gradio 服務，預設在 127.0.0.1:7860
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        theme=theme,
        css=CUSTOM_CSS,
        allowed_paths=[EXAM_UPLOADS_DIR, MATERIAL_UPLOADS_DIR]
    )
