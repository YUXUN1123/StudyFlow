# src/ui/pages/placeholder.py
"""
尚未實作頁面的佔位模組。
清楚標示功能名稱與未來規劃說明，維持視覺與架構的一致性。
"""
import gradio as gr

PAGES_INFO = {
    "我的課程": ("管理本學期所有修習課程，檢視授課進度與各科學習指標。", "📚"),
    "教材管理": ("上傳並管理各堂課程的講義、投影片與筆記 (支援 PDF, Word)。", "📂"),
    "教師考題分析": ("專屬特色功能：解析歷年考古題與平時測驗，掌握授課教師的出題偏好。", "🎯"),
    "AI 學習輔助": ("基於課程教材的 RAG 智能問答與觀念解讀小幫手。", "🤖"),
    "個人化練習": ("依據個人錯題弱點與老師常考觀念，自動生成的精準練習卷。", "✍️"),
    "錯題管理": ("記錄各科答錯題目、原因分析與觀念複習標籤。", "📝"),
    "讀書規劃": ("根據考試日程與考題重點，由 AI 協助排定的個人化讀書進度。", "📅"),
    "行事曆": ("期中、期末考、作業繳交期限與重要學習里程碑。", "🗓️"),
    "個人設定": ("帳號資訊、學習偏好、雲端同步與系統外觀設定。", "⚙️"),
}

def render_placeholder_page(page_name: str):
    """渲染子功能頁面骨架"""
    desc, icon = PAGES_INFO.get(page_name, ("此功能模組正在依序建置中。", "📌"))
    
    with gr.Column(elem_classes=["sf-card"], visible=False) as page_container:
        gr.HTML(f"""
        <div style="padding: 30px 20px; text-align: center;">
            <div style="font-size: 42px; margin-bottom: 12px;">{icon}</div>
            <h2 style="font-size: 22px; font-weight: 700; color: #1E293B; margin-bottom: 8px;">{page_name}</h2>
            <p style="color: #64748B; font-size: 14px; max-width: 480px; margin: 0 auto 24px auto; line-height: 1.6;">
                {desc}
            </p>
            <div style="display: inline-block; padding: 6px 16px; background: #F1F5F9; border-radius: 20px; font-size: 13px; color: #475569;">
                此功能將在後續階段依序開發，介面框架已就緒
            </div>
        </div>
        """)
    return page_container
