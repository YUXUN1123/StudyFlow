# src/ui/pages/home.py
"""StudyFlow 首頁（動態個人化學習儀表板）。"""

import html
from typing import Any, Dict, Optional
import gradio as gr

from src.data.home_dashboard_service import HomeDashboardService


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def build_home_dashboard_html(data: Dict[str, Any]) -> str:
    """將 HomeDashboardService 回傳的真實資料渲染為專業學術風格儀表板 HTML。"""
    ts = data.get("today_summary") or {}
    cp = data.get("course_progress") or {}
    tt = data.get("today_tasks") or {}
    ls = data.get("learning_stats") or {}
    recs = data.get("ai_recommendations") or []

    acc_display = f"{ls['accuracy_rate']}%" if ls.get("has_practice_data") and ls.get("accuracy_rate") is not None else "尚無資料"
    wrong_display = str(ls.get("wrong_count", 0))

    # 1. 頂部今日學習概況
    header_html = f"""
    <div style="background: #0F172A; color: #FFFFFF; border-radius: 10px; padding: 20px 24px; margin-bottom: 16px;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
            <div>
                <h2 style="margin: 0 0 6px 0; font-size: 20px; font-weight: 700; color: #FFFFFF;">學習概況總覽（{_esc(data.get('today'))}）</h2>
                <p style="margin: 0; font-size: 13px; color: #CBD5E1;">
                    今日完成任務 <strong>{ts.get('completed_tasks_today', 0)}</strong> 項 ｜
                    今日練習 <strong>{ts.get('practice_records_today', 0)}</strong> 題 ｜
                    今日新增筆記 <strong>{ts.get('notes_generated_today', 0)}</strong> 份
                </p>
            </div>
            <div style="display: flex; gap: 24px; align-items: center;">
                <div style="text-align: right;">
                    <div style="font-size: 22px; font-weight: 800; color: #38BDF8;">{cp.get('workspace_count', 0)} / {cp.get('material_count', 0)}</div>
                    <div style="font-size: 12px; color: #94A3B8;">課程 / 教材數</div>
                </div>
                <div style="text-align: right; border-left: 1px solid #334155; padding-left: 20px;">
                    <div style="font-size: 22px; font-weight: 800; color: #34D399;">{_esc(acc_display)}</div>
                    <div style="font-size: 12px; color: #94A3B8;">練習正確率</div>
                </div>
                <div style="text-align: right; border-left: 1px solid #334155; padding-left: 20px;">
                    <div style="font-size: 22px; font-weight: 800; color: #FBBF24;">{_esc(wrong_display)}</div>
                    <div style="font-size: 12px; color: #94A3B8;">待複習錯題</div>
                </div>
            </div>
        </div>
    </div>
    """

    # 2. 個人化學習建議
    rec_items = "".join(
        f'<li style="margin: 4px 0; color: #1E293B; font-size: 13.5px;">{_esc(r)}</li>'
        for r in recs
    )
    rec_html = f"""
    <div style="background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 4px solid #1E3A8A; border-radius: 8px; padding: 14px 18px; margin-bottom: 16px;">
        <div style="font-size: 14px; font-weight: 700; color: #1E3A8A; margin-bottom: 6px;">個人化學習建議</div>
        <ul style="margin: 0; padding-left: 18px;">{rec_items}</ul>
    </div>
    """

    # 3. 今日任務（待完成 / 逾期 / 已完成）
    pending = tt.get("pending") or []
    overdue = tt.get("overdue") or []
    completed = tt.get("completed") or []

    def _task_row(t: Dict[str, Any], badge_text: str, badge_bg: str, badge_fg: str) -> str:
        return (
            '<div style="display:flex; justify-content:space-between; align-items:center; padding:8px 10px; '
            'border-bottom:1px solid #E2E8F0; font-size:13px;">'
            f'<div><span style="color:#475569; margin-right:6px;">[{_esc(t.get("subject"))}]</span>'
            f'<strong style="color:#0F172A;">{_esc(t.get("title"))}</strong></div>'
            f'<span style="background:{badge_bg}; color:{badge_fg}; padding:2px 8px; border-radius:999px; font-size:11.5px; font-weight:600;">{_esc(badge_text)}</span>'
            '</div>'
        )

    task_rows = (
        [_task_row(t, f"逾期 ({t.get('scheduled_date')})", "#FEE2E2", "#991B1B") for t in overdue[:5]]
        + [_task_row(t, "待完成", "#DBEAFE", "#1E40AF") for t in pending[:6]]
        + [_task_row(t, "已完成", "#DCFCE7", "#166534") for t in completed[:4]]
    )
    tasks_body = "".join(task_rows) if task_rows else '<div style="padding:12px; color:#64748B; font-size:13px;">今日尚無讀書規劃任務，可至「讀書規劃」建立計畫。</div>'

    # 4. 課程與教材進度
    courses = cp.get("courses") or []
    course_rows = []
    for c in courses[:6]:
        pct = c.get("progress_pct")
        pct_txt = f"進度 {pct}% ({c.get('completed_tasks')}/{c.get('total_tasks')})" if pct is not None else "尚未建立讀書計畫"
        course_rows.append(
            '<div style="display:flex; justify-content:space-between; align-items:center; padding:8px 10px; '
            'border-bottom:1px solid #E2E8F0; font-size:13px;">'
            f'<strong style="color:#0F172A;">{_esc(c.get("name"))}</strong>'
            f'<span style="color:#475569;">教材 {c.get("material_count", 0)} 份 ｜ {_esc(pct_txt)}</span>'
            '</div>'
        )
    courses_body = "".join(course_rows) if course_rows else '<div style="padding:12px; color:#64748B; font-size:13px;">尚未建立任何課程／學習資料夾，請先至「我的課程」建立。</div>'

    # 5. 學習成效摘要
    if ls.get("has_practice_data"):
        stats_body = (
            f'<div style="padding:10px; font-size:13px; color:#334155;">'
            f'已批改練習共 <strong>{ls.get("total_practiced", 0)}</strong> 題，'
            f'平均正確率 <strong>{_esc(acc_display)}</strong>，'
            f'待複習錯題 <strong>{wrong_display}</strong> 題'
            + (f'（另有 {ls.get("needs_review_count", 0)} 題待人工確認，不計入統計）。' if ls.get("needs_review_count", 0) > 0 else '。')
            + '</div>'
        )
    else:
        stats_body = '<div style="padding:12px; color:#64748B; font-size:13px;">尚無已批改的練習紀錄，完成「個人化練習」後將自動顯示正確率與錯題統計。</div>'

    grid_html = f"""
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px;">
        <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-radius:8px; padding:14px 16px;">
            <div style="font-size:15px; font-weight:700; color:#0F172A; margin-bottom:8px;">今日讀書任務</div>
            {tasks_body}
        </div>
        <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-radius:8px; padding:14px 16px;">
            <div style="font-size:15px; font-weight:700; color:#0F172A; margin-bottom:8px;">課程與教材進度</div>
            {courses_body}
        </div>
    </div>
    <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-radius:8px; padding:14px 16px; margin-top:16px;">
        <div style="font-size:15px; font-weight:700; color:#0F172A; margin-bottom:6px;">學習成效分析</div>
        {stats_body}
    </div>
    """
    return header_html + rec_html + grid_html


def _build_scoped_dashboard_service(ident: Dict[str, Any]) -> HomeDashboardService:
    import os
    from src.data.user_storage_context import UserStorageContext
    from src.data.workspace_repository import JsonWorkspaceRepository
    from src.data.workspace_service import WorkspaceService
    from src.data.study_note_repository import JsonStudyNoteRepository
    from src.data.study_note_service import StudyNoteService
    from src.data.study_plan_repository import JsonStudyPlanRepository
    from src.data.study_plan_service import StudyPlanService
    from src.data.practice_service import PracticeService
    from src.data.wrong_question_service import WrongQuestionService
    from src.data.ai_practice_repository import JsonAIPracticeRepository
    from src.data.material_service import MaterialService, material_storage_scope

    ctx = UserStorageContext.from_identity(ident)
    ws_svc = WorkspaceService(repository=JsonWorkspaceRepository(storage_dir=ctx.get_path("workspaces", ensure_dir=True)))
    note_svc = StudyNoteService(repository=JsonStudyNoteRepository(storage_dir=ctx.get_path("study_notes", ensure_dir=True)), workspace_service=ws_svc)
    plan_svc = StudyPlanService(repository=JsonStudyPlanRepository(storage_dir=ctx.get_path("study_plans", ensure_dir=True)))
    p_dir = ctx.get_path("practice", ensure_dir=True)
    w_svc = WrongQuestionService(storage_file=os.path.join(p_dir, "wrong_questions.json"))
    p_svc = PracticeService(
        answers_file=os.path.join(p_dir, "question_answers.json"),
        records_file=os.path.join(p_dir, "practice_records.json"),
        wrong_question_service=w_svc,
        ai_practice_repository=JsonAIPracticeRepository(storage_dir=ctx.get_path("ai_practice", ensure_dir=True)),
        workspace_service=ws_svc,
    )

    class _ScopedMatSvc:
        @staticmethod
        def list_materials():
            with material_storage_scope(ctx.get_path("materials", ensure_dir=True)):
                return MaterialService.get_all_materials()

    return HomeDashboardService(
        workspace_service=ws_svc,
        material_service=_ScopedMatSvc(),
        study_note_service=note_svc,
        study_plan_service=plan_svc,
        practice_service=p_svc,
        wrong_question_service=w_svc,
    )


def render_home_page(
    *,
    page_enter_token: Optional[gr.Number] = None,
    dashboard_service: Optional[HomeDashboardService] = None,
    auth_identity_state: Optional[gr.State] = None,
):
    """渲染首頁動態個人化學習儀表板，並支援 page_enter_token 與 auth_identity_state 動態刷新。"""
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)

    def _load_html(ident=None):
        if dashboard_service is not None:
            return build_home_dashboard_html(dashboard_service.get_dashboard_data())
        if not ident:
            # 尚未載入身分時顯示空白初始狀態，絕不讀取全域 data/local/
            return build_home_dashboard_html({
                "today": "",
                "today_summary": {},
                "course_progress": {},
                "today_tasks": {},
                "learning_stats": {"has_practice_data": False, "wrong_count": 0},
                "ai_recommendations": ["尚無足夠學習紀錄。建議先至「我的課程」或「教材管理」建立課程並上傳教材。"],
            })
        scoped_svc = _build_scoped_dashboard_service(ident)
        oid = str(ident.get("user_id") if ident.get("is_authenticated") else ident.get("guest_session_id") or "")
        return build_home_dashboard_html(scoped_svc.get_dashboard_data(owner_user_id=oid))

    with gr.Column(visible=True) as home_container:
        dashboard_html = gr.HTML(value=_load_html(None))

        if page_enter_token is not None:
            page_enter_token.change(
                fn=_load_html,
                inputs=[local_ident_state],
                outputs=[dashboard_html],
                show_progress="hidden",
            )
        if auth_identity_state is not None:
            auth_identity_state.change(
                fn=_load_html,
                inputs=[local_ident_state],
                outputs=[dashboard_html],
                show_progress="hidden",
            )

    return home_container
