# src/ui/styles.py
"""
StudyFlow 全域 CSS 樣式。
遵循現代、極簡、質感美學：
- 不使用過度鮮豔色彩，以 Slate/Indigo/Neutral 灰階與柔和靛藍為主色調
- 嚴謹的資訊層級、俐落的卡片圓角、陰影與邊框
- 響應式排版支援（RWD）
"""

CUSTOM_CSS = """
/* 全域重設與字型 */
:root {
    --sf-primary: #3B82F6;
    --sf-primary-dark: #1D4ED8;
    --sf-primary-light: #EFF6FF;
    --sf-accent: #6366F1;
    --sf-bg: #F8FAFC;
    --sf-card-bg: #FFFFFF;
    --sf-border: #E2E8F0;
    --sf-text-main: #0F172A;
    --sf-text-muted: #64748B;
    --sf-success: #10B981;
    --sf-warning: #F59E0B;
}

body, .gradio-container {
    background-color: var(--sf-bg) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "Noto Sans TC", sans-serif !important;
    color: var(--sf-text-main) !important;
}

/* 隱藏 Gradio 預設頁尾干擾 */
footer {
    display: none !important;
}

/* 主容器排版 */
.main-wrapper {
    max-width: 1440px;
    margin: 0 auto;
    padding: 10px 16px;
}

/* 品牌 Logo 區 */
.brand-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 14px 16px;
    margin-bottom: 16px;
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid var(--sf-border);
}

.brand-icon {
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, #2563EB, #4F46E5);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-weight: 800;
    font-size: 18px;
    box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2);
}

.brand-title {
    font-size: 20px;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.2;
}

.brand-subtitle {
    font-size: 12px;
    color: var(--sf-text-muted);
    margin: 0;
}

/* 左側導覽列按鈕群 */
.sidebar-panel {
    background: #FFFFFF;
    padding: 14px;
    border-radius: 12px;
    border: 1px solid var(--sf-border);
    margin-bottom: 16px;
}

.sidebar-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--sf-text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 8px;
    padding-left: 4px;
}

.nav-radio label {
    display: flex !important;
    align-items: center !important;
    padding: 10px 14px !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    color: #334155 !important;
    cursor: pointer !important;
    transition: all 0.15s ease-in-out !important;
    border: 1px solid transparent !important;
    margin-bottom: 4px !important;
}

.nav-radio label:hover {
    background-color: #F1F5F9 !important;
    color: #0F172A !important;
}

.nav-radio label.selected {
    background-color: #EFF6FF !important;
    color: #1D4ED8 !important;
    font-weight: 600 !important;
    border-color: #BFDBFE !important;
}

/* 內容卡片通風格 */
.sf-card {
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid var(--sf-border);
    padding: 18px 20px;
    margin-bottom: 16px;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.02);
}

.sf-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    border-bottom: 1px solid #F1F5F9;
    padding-bottom: 10px;
}

.sf-card-title {
    font-size: 16px;
    font-weight: 700;
    color: #1E293B;
    margin: 0;
}

.sf-badge {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
}

.badge-primary { background: #DBEAFE; color: #1E40AF; }
.badge-warning { background: #FEF3C7; color: #92400E; }
.badge-success { background: #D1FAE5; color: #065F46; }
.badge-purple  { background: #EDE9FE; color: #5B21B6; }

/* 核心特色：考題分析強調卡片 */
.feature-exam-card {
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
    border-left: 4px solid #3B82F6;
    border-radius: 12px;
    border-top: 1px solid var(--sf-border);
    border-right: 1px solid var(--sf-border);
    border-bottom: 1px solid var(--sf-border);
    padding: 20px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04);
}

.feature-tag {
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
}

/* 列表行樣式 */
.task-row, .mistake-row {
    padding: 10px 12px;
    border-radius: 8px;
    background: #F8FAFC;
    margin-bottom: 8px;
    border: 1px solid #F1F5F9;
}

.exam-pill {
    padding: 8px 12px;
    border-radius: 8px;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    margin-bottom: 8px;
}
"""
