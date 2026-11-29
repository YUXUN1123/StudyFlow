# src/ui/components/sidebar.py
"""
左側導覽列元件
支援頁面選取狀態顯示與 RWD 自適應排版。
"""
import gradio as gr
from src.config import NAVIGATION_PAGES

def create_sidebar():
    """建立左側導覽選單"""
    with gr.Column(scale=1, min_width=240, elem_classes=["sidebar-panel"]):
        # 品牌標題區域
        gr.HTML("""
        <div class="brand-header" style="margin-bottom: 12px; border: none; padding: 4px 0;">
            <div class="brand-icon">S</div>
            <div>
                <h1 class="brand-title">StudyFlow</h1>
                <p class="brand-subtitle">AI 學習管理平台</p>
            </div>
        </div>
        """)
        
        gr.Markdown("導覽選單", elem_classes=["sidebar-title"])
        
        # 使用 Radio 或 Button 群組作為頁面切換控制項
        nav_menu = gr.Radio(
            choices=NAVIGATION_PAGES,
            value="首頁",
            label="功能選單",
            show_label=False,
            interactive=True,
            elem_classes=["nav-radio"]
        )
        
        # 底部狀態小標示
        gr.HTML("""
        <div style="margin-top: 30px; padding: 12px; background: #F8FAFC; border-radius: 8px; border: 1px solid #E2E8F0; font-size: 12px; color: #64748B;">
            <span style="display:inline-block; width:8px; height:8px; background:#10B981; border-radius:50%; margin-right:6px;"></span>
            系統狀態：本地執行中 (v0.1.0)
        </div>
        """)
        
    return nav_menu
