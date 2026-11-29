# src/ui/pages/home.py
"""
StudyFlow 首頁（儀表板）視圖。
具備清晰的視覺層級，包含：
1. 頂部迎賓與快速進度總覽
2. 教師考題分析（核心特色，醒目且具質感）
3. 今日讀書任務 & 近期考試
4. 我的課程
5. 最近錯題
"""
import gradio as gr
from src.data.service import DataService

def render_home_page():
    """渲染首頁所有資訊區塊"""
    with gr.Column(visible=True) as home_container:
        # 取得模擬資料
        tasks = DataService.get_today_tasks()
        exams = DataService.get_upcoming_exams()
        courses = DataService.get_my_courses()
        analysis = DataService.get_featured_exam_analysis()
        progress = DataService.get_learning_progress()
        mistakes = DataService.get_recent_mistakes()

        # 1. 頂部狀態橫幅（學習進度）
        gr.HTML(f"""
        <div class="sf-card" style="background: linear-gradient(135deg, #1E293B, #0F172A); color: white; padding: 22px 24px; border: none;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
                <div>
                    <h2 style="font-size: 20px; font-weight: 700; margin: 0 0 6px 0; color: #FFFFFF;">歡迎回到 StudyFlow</h2>
                    <p style="margin: 0; font-size: 13px; color: #94A3B8;">已連續學習 {progress['streak_days']} 天 • 本週已完成 {progress['completed_hours']} / {progress['weekly_goal_hours']} 小時讀書目標</p>
                </div>
                <div style="display: flex; gap: 20px; align-items: center;">
                    <div style="text-align: right;">
                        <span style="font-size: 24px; font-weight: 800; color: #38BDF8;">{progress['completion_rate']}%</span>
                        <div style="font-size: 12px; color: #94A3B8;">本週進度</div>
                    </div>
                    <div style="text-align: right; border-left: 1px solid #334155; padding-left: 20px;">
                        <span style="font-size: 24px; font-weight: 800; color: #34D399;">{progress['accuracy_rate']}%</span>
                        <div style="font-size: 12px; color: #94A3B8;">練習平均答對率</div>
                    </div>
                </div>
            </div>
        </div>
        """)

        # 2. 核心特色：教師考題分析 (醒目專區)
        concepts_html = "".join([
            f"""
            <div style="display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; background: #FFFFFF; border-radius: 6px; margin-bottom: 6px; border: 1px solid #E2E8F0;">
                <span style="font-size: 13px; font-weight: 600; color: #1E293B;">{c['name']}</span>
                <div style="display: flex; gap: 8px; align-items: center;">
                    <span class="sf-badge badge-primary">{c['freq']}</span>
                    <span style="font-size: 12px; color: #64748B;">出題率 {c['rate']}</span>
                </div>
            </div>
            """ for c in analysis["top_concepts"]
        ])

        gr.HTML(f"""
        <div class="feature-exam-card" style="margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span class="feature-tag">重點考題分析</span>
                    <h3 style="font-size: 17px; font-weight: 700; margin: 0; color: #0F172A;">{analysis['course']} - {analysis['teacher']} 出題偏好報告</h3>
                </div>
                <span style="font-size: 12px; color: #64748B;">樣本來源：{analysis['sample_source']}</span>
            </div>
            <p style="font-size: 13px; color: #334155; margin: 0 0 14px 0; line-height: 1.5; background: #FFFFFF; padding: 10px 14px; border-radius: 8px; border: 1px dashed #CBD5E1;">
                💡 <strong>分析結論：</strong> {analysis['focus_summary']}
            </p>
            <div style="margin-bottom: 14px;">
                <div style="font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 8px; text-transform: uppercase;">常考觀念 TOP 3</div>
                {concepts_html}
            </div>
            <div style="padding: 10px 14px; background: #EFF6FF; border-radius: 8px; font-size: 13px; color: #1E40AF; display: flex; justify-content: space-between; align-items: center;">
                <span>🎯 {analysis['suggested_action']}</span>
                <span style="font-size: 12px; font-weight: 600; cursor: pointer;">查看完整報告 →</span>
            </div>
        </div>
        """)

        # 3. 雙欄佈局：今日讀書任務 與 近期考試
        with gr.Row():
            # 左欄：今日讀書任務
            with gr.Column(scale=3):
                tasks_html = "".join([
                    f"""
                    <div class="task-row" style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span class="sf-badge badge-purple" style="margin-right: 6px;">{t['course']}</span>
                            <span style="font-size: 14px; font-weight: 500; color: #1E293B;">{t['title']}</span>
                        </div>
                        <div style="display: flex; align-items: center; gap: 10px;">
                            <span style="font-size: 12px; color: #64748B;">⏱️ {t['duration']}</span>
                            <span class="sf-badge {'badge-primary' if t['status']=='進行中' else 'badge-warning'}">{t['status']}</span>
                        </div>
                    </div>
                    """ for t in tasks
                ])
                gr.HTML(f"""
                <div class="sf-card">
                    <div class="sf-card-header">
                        <h3 class="sf-card-title">📖 今日讀書任務</h3>
                        <span style="font-size: 12px; color: #3B82F6; font-weight: 600;">共 {len(tasks)} 項</span>
                    </div>
                    {tasks_html}
                </div>
                """)

            # 右欄：近期考試
            with gr.Column(scale=2):
                exams_html = "".join([
                    f"""
                    <div class="exam-pill" style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <div style="font-size: 13px; font-weight: 700; color: #78350F;">{e['course']} - {e['type']}</div>
                            <div style="font-size: 12px; color: #92400E;">{e['date']} • {e['location']}</div>
                        </div>
                        <div style="text-align: right;">
                            <span style="font-size: 18px; font-weight: 800; color: #D97706;">倒數 {e['days_left']}</span>
                            <span style="font-size: 12px; color: #92400E;">天</span>
                        </div>
                    </div>
                    """ for e in exams
                ])
                gr.HTML(f"""
                <div class="sf-card">
                    <div class="sf-card-header">
                        <h3 class="sf-card-title">⏰ 近期考試與測驗</h3>
                        <span style="font-size: 12px; color: #64748B;">即將來臨</span>
                    </div>
                    {exams_html}
                </div>
                """)

        # 4. 雙欄佈局：我的課程 與 最近錯題
        with gr.Row():
            # 我的課程
            with gr.Column(scale=3):
                courses_html = "".join([
                    f"""
                    <div style="padding: 10px 12px; border-radius: 8px; border: 1px solid #E2E8F0; margin-bottom: 8px; background: #FFFFFF; display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <div style="font-size: 14px; font-weight: 600; color: #0F172A;">{c['name']} <span style="font-size: 12px; color: #64748B; font-weight: normal;">({c['teacher']})</span></div>
                            <div style="font-size: 12px; color: #64748B; margin-top: 2px;">
                                已上傳教材: {c['materials_count']} 份
                                {' • <span style="color:#059669; font-weight:600;">✓ 考題已分析</span>' if c['exam_analyzed'] else ' • <span style="color:#64748B;">尚未分析</span>'}
                            </div>
                        </div>
                        <div style="text-align: right; min-width: 80px;">
                            <div style="font-size: 13px; font-weight: 700; color: #2563EB;">{c['progress']}%</div>
                            <div style="font-size: 11px; color: #94A3B8;">掌握度</div>
                        </div>
                    </div>
                    """ for c in courses
                ])
                gr.HTML(f"""
                <div class="sf-card">
                    <div class="sf-card-header">
                        <h3 class="sf-card-title">📚 我的課程</h3>
                        <span style="font-size: 12px; color: #3B82F6; font-weight: 600;">管理全部 →</span>
                    </div>
                    {courses_html}
                </div>
                """)

            # 最近錯題
            with gr.Column(scale=2):
                mistakes_html = "".join([
                    f"""
                    <div class="mistake-row">
                        <div style="display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 2px;">
                            <span class="sf-badge badge-warning">{m['course']}</span>
                            <span style="color: #94A3B8;">{m['date']}</span>
                        </div>
                        <div style="font-size: 13px; font-weight: 600; color: #1E293B; margin: 4px 0;">{m['topic']}</div>
                        <div style="font-size: 12px; color: #64748B;">原因: {m['mistake_reason']}</div>
                    </div>
                    """ for m in mistakes
                ])
                gr.HTML(f"""
                <div class="sf-card">
                    <div class="sf-card-header">
                        <h3 class="sf-card-title">📝 最近錯題回顧</h3>
                        <span style="font-size: 12px; color: #EF4444; font-weight: 600;">重點加強</span>
                    </div>
                    {mistakes_html}
                </div>
                """)

    return home_container
