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
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from src.data.auth_service import AuthError, AuthService, GUEST_COOKIE_NAME, SESSION_COOKIE_NAME
from src.data.guest_cleanup_service import GLOBAL_GUEST_REGISTRY, delete_guest_session_data
from src.data.guest_import_service import GuestImportService
from src.ui.components.account_widget import (
    is_google_oauth_configured,
    render_account_badge_html,
    resolve_identity_from_request,
)
from src.config import (
    APP_TITLE,
    APP_SUBTITLE,
    NAVIGATION_PAGES,
    EXAM_UPLOADS_DIR,
    MATERIAL_UPLOADS_DIR,
    load_local_env,
)
from src.ui.styles import CUSTOM_CSS, LIGHT_MODE_HEAD, create_studyflow_theme
from src.ui.components.sidebar import create_sidebar
from src.ui.components.notification_widget import create_notification_widget
from src.ui.pages.home import render_home_page
from src.ui.pages.placeholder import render_placeholder_page
from src.ui.pages.exams import render_exams_page
from src.ui.pages.teacher_style_panel import TeacherStyleUIController
from src.ui.pages.materials import render_materials_page
from src.ui.pages.taxonomy_panel import TaxonomyManagementController
from src.ui.pages.ai_assistant import AIAssistantController, render_ai_assistant_page
from src.ui.pages.study_notes_panel import StudyNotesUIController
from src.ui.pages.chapter_review_panel import ChapterReviewUIController
from src.ui.pages.courses import CoursesWorkspaceController, render_courses_page
from src.ui.pages.mistakes import MistakesController, render_mistakes_page
from src.ui.pages.practice import PracticeController, render_practice_page
from src.ui.pages.diagnosis import LearningDiagnosisController, render_diagnosis_page
from src.ui.pages.settings import AISettingsUIController, render_settings_page
from src.ui.pages.study_plan import (
    StudyPlanUIController,
    render_calendar_page,
    render_study_plan_page,
)
from src.data.ai_session_settings import SessionAISettingsStore
from src.data.conversation_service import ConversationService
from src.data.workspace_service import WorkspaceService
from src.data.taxonomy_service import TaxonomyService
from src.data.wrong_question_service import WrongQuestionService
from src.data.practice_service import PracticeService
from src.data.teacher_style_service import TeacherStyleService
from src.data.learning_diagnosis_service import LearningDiagnosisService
from src.data.study_plan_service import StudyPlanService
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.study_note_service import StudyNoteService
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_question_generator_service import AIQuestionGeneratorService
from src.data.chapter_review_service import ChapterReviewService

def build_app(auth_service: AuthService = None):
    """構建 Gradio 應用介面"""
    svc = auth_service or AuthService()
    oauth_ok = is_google_oauth_configured(svc)
    with gr.Blocks(title=f"{APP_TITLE} - {APP_SUBTITLE}", fill_width=True) as app:
        auth_identity_state = gr.State(value=None)
        with gr.Row(elem_classes=["main-wrapper"]):
            # 左側導覽欄 (桌機固定側欄，平板／手機自動切換單欄)
            with gr.Column(scale=1, min_width=230, elem_classes=["sf-sidebar-col"]):
                gr.HTML(
                    '<button type="button" class="sf-mobile-nav-toggle" '
                    'onclick="this.closest(\'.sf-sidebar-col\').classList.toggle(\'sf-mobile-open\')">'
                    '☰ 導覽選單</button>'
                )
                nav_radio, home_logo_btn, nav_buttons = create_sidebar()
                with gr.Row(elem_classes=["sf-sidebar-bottom-row"]):
                    nav_buttons["個人設定"] = gr.Button(
                        "個人設定",
                        variant="secondary",
                        elem_classes=["sf-nav-btn", "sf-bottom-settings-btn"],
                    )
                    account_badge_html = gr.HTML(
                        value=render_account_badge_html(
                            {"is_authenticated": False, "display_name": "訪客", "guest_session_id": ""},
                            oauth_configured=oauth_ok,
                        ),
                        elem_classes=["sf-account-inline-wrap"],
                    )

            # 右側主要功能展示區
            with gr.Column(scale=4, min_width=0, elem_classes=["sf-main-content"]):
                guest_import_svc = GuestImportService()
                with gr.Column(visible=False, elem_classes=["sf-card"]) as guest_import_box:
                    guest_import_summary_html = gr.HTML(value="")
                    with gr.Row():
                        guest_import_confirm_btn = gr.Button("匯入訪客學習資料", variant="primary", size="sm")
                        guest_import_decline_btn = gr.Button("不匯入", variant="secondary", size="sm")
                guest_import_result_html = gr.HTML(value="", visible=False)
                # 訪客資料保存一次性提醒（每個 guest_session_id 最多顯示一次，不阻擋原本建立／儲存流程）
                guest_data_saved_token = gr.State(value=0)
                guest_reminder_shown_gid_state = gr.State(value="")
                with gr.Column(visible=False, elem_classes=["sf-guest-save-reminder"]) as guest_save_reminder_box:
                    guest_save_reminder_html = gr.HTML(value="", elem_classes=["sf-guest-reminder-body"])
                    with gr.Row(elem_classes=["sf-guest-reminder-footer"]):
                        guest_reminder_later_btn = gr.Button(
                            "稍後再說",
                            variant="secondary",
                            size="sm",
                            elem_classes=["sf-guest-reminder-later-btn"],
                        )
                pages_dict = {}

                # 共用跨頁狀態與核心服務實例（確保課程、考題風格、AI 助教、練習、錯題、診斷與讀書規劃共享即時狀態）
                practice_target_wrong_id_state = gr.State(value=None)
                practice_weakness_target_state = gr.State(value=None)
                mistakes_filter_target_state = gr.State(value=None)
                diagnosis_scope_target_state = gr.State(value=None)
                study_plan_scope_target_state = gr.State(value=None)
                study_plan_weakness_target_state = gr.State(value=None)
                # 共用工作階段 AI 設定儲存（純記憶體隔離，State 僅保存不透明隨機 session_id，絕不含金鑰）
                shared_ai_session_store = SessionAISettingsStore()
                ai_session_id_state = gr.State(value=SessionAISettingsStore.new_session_id)
                # 單一路由分派器用之各頁進入觸發器（只有真正切換至該目標頁才遞增，避免非目標頁執行無用 RPC）
                refreshable_pages = (
                    "首頁",
                    "教師考題分析",
                    "我的課程",
                    "AI 學習助教",
                    "個人化練習",
                    "錯題管理",
                    "教材管理",
                    "學習診斷",
                    "讀書規劃",
                    "行事曆",
                    "個人設定",
                )
                page_enter_tokens = {name: gr.State(value=0) for name in refreshable_pages}
                shared_conversation_service = ConversationService()
                shared_workspace_service = WorkspaceService(conversation_service=shared_conversation_service)
                shared_taxonomy_service = TaxonomyService(
                    workspace_validator=shared_workspace_service.is_active_workspace,
                )
                shared_conversation_service.set_taxonomy_service(shared_taxonomy_service)
                shared_teacher_style_service = TeacherStyleService(
                    workspace_exam_ids_resolver=shared_workspace_service.resolve_allowed_exam_ids,
                    taxonomy_service=shared_taxonomy_service,
                )
                shared_wrong_service = WrongQuestionService(
                    taxonomy_service=shared_taxonomy_service,
                )
                shared_ai_practice_repo = JsonAIPracticeRepository()
                shared_practice_service = PracticeService(
                    wrong_question_service=shared_wrong_service,
                    ai_practice_repository=shared_ai_practice_repo,
                    workspace_service=shared_workspace_service,
                    taxonomy_service=shared_taxonomy_service,
                )
                shared_ai_generator_service = AIQuestionGeneratorService(
                    repository=shared_ai_practice_repo,
                    teacher_style_service=shared_teacher_style_service,
                    workspace_service=shared_workspace_service,
                    taxonomy_service=shared_taxonomy_service,
                )
                shared_diagnosis_service = LearningDiagnosisService(
                    practice_service=shared_practice_service,
                    wrong_question_service=shared_wrong_service,
                    workspace_service=shared_workspace_service,
                    taxonomy_service=shared_taxonomy_service,
                )
                shared_study_plan_service = StudyPlanService(
                    workspace_service=shared_workspace_service,
                    diagnosis_service=shared_diagnosis_service,
                    practice_service=shared_practice_service,
                    wrong_question_service=shared_wrong_service,
                    teacher_style_service=shared_teacher_style_service,
                    taxonomy_service=shared_taxonomy_service,
                )
                shared_study_plan_ctrl = StudyPlanUIController(
                    study_plan_service=shared_study_plan_service,
                )
                shared_material_knowledge_service = MaterialKnowledgeService(
                    workspace_service=shared_workspace_service,
                )
                shared_study_note_service = StudyNoteService(
                    workspace_service=shared_workspace_service,
                    taxonomy_service=shared_taxonomy_service,
                    knowledge_service=shared_material_knowledge_service,
                )
                shared_study_note_ctrl = StudyNotesUIController(
                    study_note_service=shared_study_note_service,
                    workspace_service=shared_workspace_service,
                    taxonomy_service=shared_taxonomy_service,
                    ai_session_store=shared_ai_session_store,
                )
                shared_chapter_review_service = ChapterReviewService(
                    workspace_service=shared_workspace_service,
                    taxonomy_service=shared_taxonomy_service,
                    knowledge_service=shared_material_knowledge_service,
                    study_note_service=shared_study_note_service,
                    wrong_question_service=shared_wrong_service,
                    practice_service=shared_practice_service,
                    diagnosis_service=shared_diagnosis_service,
                    ai_question_generator_service=shared_ai_generator_service,
                    teacher_style_service=shared_teacher_style_service,
                )
                shared_chapter_review_ctrl = ChapterReviewUIController(
                    chapter_review_service=shared_chapter_review_service,
                    workspace_service=shared_workspace_service,
                    taxonomy_service=shared_taxonomy_service,
                    ai_practice_repository=shared_ai_practice_repo,
                    ai_session_store=shared_ai_session_store,
                )

                # 1. 建立首頁
                pages_dict["首頁"] = render_home_page(
                    page_enter_token=page_enter_tokens["首頁"],
                    auth_identity_state=auth_identity_state,
                )

                # 2. 建立教師考題分析（含 Phase A Step 2 教師命題風格分析整合）
                pages_dict["教師考題分析"] = render_exams_page(
                    app_blocks=app,
                    nav_radio=nav_radio,
                    page_name="教師考題分析",
                    teacher_style_controller=TeacherStyleUIController(
                        teacher_style_service=shared_teacher_style_service,
                        ai_session_store=shared_ai_session_store,
                    ),
                    page_enter_token=page_enter_tokens["教師考題分析"],
                    ai_session_id_state=ai_session_id_state,
                    auth_identity_state=auth_identity_state,
                    guest_data_saved_token=guest_data_saved_token,
                )

                # 3. 建立教材管理（Phase 2 實際功能 + Phase B2-5 彈性科目分類與 AI 建議審核整合）
                pages_dict["教材管理"] = render_materials_page(
                    taxonomy_controller=TaxonomyManagementController(
                        taxonomy_service=shared_taxonomy_service,
                        workspace_service=shared_workspace_service,
                    ),
                    auth_identity_state=auth_identity_state,
                    page_enter_token=page_enter_tokens["教材管理"],
                    guest_data_saved_token=guest_data_saved_token,
                )

                # 4. 建立我的課程與 Learning Workspace（Phase A Step 1 + Step 3/4 診斷與讀書規劃捷徑）
                pages_dict["我的課程"] = render_courses_page(
                    app_blocks=app,
                    nav_radio=nav_radio,
                    page_enter_token=page_enter_tokens["我的課程"],
                    page_name="我的課程",
                    auth_identity_state=auth_identity_state,
                    guest_data_saved_token=guest_data_saved_token,
                    controller=CoursesWorkspaceController(
                        workspace_service=shared_workspace_service,
                        conversation_service=shared_conversation_service,
                        practice_service=shared_practice_service,
                        wrong_service=shared_wrong_service,
                    ),
                    diagnosis_scope_state=diagnosis_scope_target_state,
                    study_plan_scope_state=study_plan_scope_target_state,
                )

                # 5. 建立 AI 學習助教（Phase 1E 多對話；Phase B2-3 Workspace/Taxonomy；Stage 1B 教材重點整理；Stage 2B 個人化章節複習）
                pages_dict["AI 學習助教"] = render_ai_assistant_page(
                    app_blocks=app,
                    nav_radio=nav_radio,
                    page_name="AI 學習助教",
                    auth_identity_state=auth_identity_state,
                    controller=AIAssistantController(
                        conversation_service=shared_conversation_service,
                        workspace_service=shared_workspace_service,
                        taxonomy_service=shared_taxonomy_service,
                        ai_session_store=shared_ai_session_store,
                    ),
                    study_note_controller=shared_study_note_ctrl,
                    chapter_review_controller=shared_chapter_review_ctrl,
                    page_enter_token=page_enter_tokens["AI 學習助教"],
                    ai_session_id_state=ai_session_id_state,
                )

                # 6. 建立個人化練習（Sprint 1 Step 3 + AI 個人化練習 Step 5A + 教師命題風格與弱點練習整合 + B2-5 彈性分類）
                pages_dict["個人化練習"] = render_practice_page(
                    app_blocks=app,
                    nav_radio=nav_radio,
                    page_name="個人化練習",
                    controller=PracticeController(
                        practice_service=shared_practice_service,
                        wrong_service=shared_wrong_service,
                        ai_generator_service=shared_ai_generator_service,
                        teacher_style_service=shared_teacher_style_service,
                        workspace_service=shared_workspace_service,
                        taxonomy_service=shared_taxonomy_service,
                        ai_session_store=shared_ai_session_store,
                    ),
                    practice_target_state=practice_target_wrong_id_state,
                    practice_weakness_state=practice_weakness_target_state,
                    page_enter_token=page_enter_tokens["個人化練習"],
                    ai_session_id_state=ai_session_id_state,
                    auth_identity_state=auth_identity_state,
                )

                # 7. 建立錯題管理（Sprint 1 Step 2 + Step 3 重練串接 + Step 5B 待複核管理 + 學習診斷聯動 + B2-5 分類編輯）
                pages_dict["錯題管理"] = render_mistakes_page(
                    app_blocks=app,
                    nav_radio=nav_radio,
                    page_name="錯題管理",
                    controller=MistakesController(
                        wrong_service=shared_wrong_service,
                        practice_service=shared_practice_service,
                        workspace_service=shared_workspace_service,
                        taxonomy_service=shared_taxonomy_service,
                        ai_session_store=shared_ai_session_store,
                    ),
                    practice_target_state=practice_target_wrong_id_state,
                    practice_page_name="個人化練習",
                    mistakes_filter_state=mistakes_filter_target_state,
                    page_enter_token=page_enter_tokens["錯題管理"],
                    ai_session_id_state=ai_session_id_state,
                    auth_identity_state=auth_identity_state,
                )

                # 8. 建立學習診斷與知識弱點分析（Phase A Step 3 + Step 4 弱點讀書任務串接）
                pages_dict["學習診斷"] = render_diagnosis_page(
                    app_blocks=app,
                    nav_radio=nav_radio,
                    page_enter_token=page_enter_tokens["學習診斷"],
                    page_name="學習診斷",
                    controller=LearningDiagnosisController(
                        diagnosis_service=shared_diagnosis_service,
                    ),
                    practice_weakness_state=practice_weakness_target_state,
                    mistakes_filter_state=mistakes_filter_target_state,
                    diagnosis_scope_state=diagnosis_scope_target_state,
                    study_plan_weakness_state=study_plan_weakness_target_state,
                    practice_page_name="個人化練習",
                    mistakes_page_name="錯題管理",
                    study_plan_page_name="讀書規劃",
                    auth_identity_state=auth_identity_state,
                )

                # 9. 建立個人化讀書規劃與行事曆（Phase A Step 4）
                pages_dict["讀書規劃"] = render_study_plan_page(
                    app_blocks=app,
                    nav_radio=nav_radio,
                    page_enter_token=page_enter_tokens["讀書規劃"],
                    page_name="讀書規劃",
                    controller=shared_study_plan_ctrl,
                    study_plan_scope_state=study_plan_scope_target_state,
                    study_plan_weakness_state=study_plan_weakness_target_state,
                    auth_identity_state=auth_identity_state,
                    guest_data_saved_token=guest_data_saved_token,
                )

                pages_dict["行事曆"] = render_calendar_page(
                    app_blocks=app,
                    nav_radio=nav_radio,
                    page_enter_token=page_enter_tokens["行事曆"],
                    page_name="行事曆",
                    controller=shared_study_plan_ctrl,
                    auth_identity_state=auth_identity_state,
                )

                # 10. 建立集中式 AI 服務設定頁（個人設定）
                pages_dict["個人設定"] = render_settings_page(
                    controller=AISettingsUIController(session_store=shared_ai_session_store),
                    ai_session_id_state=ai_session_id_state,
                    page_enter_token=page_enter_tokens["個人設定"],
                    auth_identity_state=auth_identity_state,
                )

                # 11. 建立其餘各功能頁面骨架
                for page_name in NAVIGATION_PAGES:
                    if page_name not in ("首頁", "我的課程", "教師考題分析", "教材管理", "AI 學習助教", "個人化練習", "錯題管理", "學習診斷", "讀書規劃", "行事曆", "個人設定"):
                        pages_dict[page_name] = render_placeholder_page(page_name)

                # 3. 定義單一路由分派器：即時切換所有頁面可見度，並僅遞增目標頁面的 page_enter_token
                token_components = [page_enter_tokens[p] for p in refreshable_pages]

                def switch_page(selected_page, *current_tokens):
                    """
                    單一路由分派器：
                    1. 更新全部頁面容器的 visible 屬性（僅目標頁為 True）
                    2. 僅遞增目標頁對應的 page_enter_token（其餘回傳 gr.skip()），確保不觸發任何非目標頁 RPC
                    """
                    if not selected_page:
                        return (*[gr.skip() for _ in NAVIGATION_PAGES], *[gr.skip() for _ in refreshable_pages])
                    vis_updates = [gr.update(visible=(name == selected_page)) for name in NAVIGATION_PAGES]
                    token_updates = [
                        ((cur_val or 0) + 1) if name == selected_page else gr.skip()
                        for name, cur_val in zip(refreshable_pages, current_tokens)
                    ]
                    return (*vis_updates, *token_updates)

                # 全專案唯一的左側導覽切換監聽器
                def _switch_with_btn_styles(selected_page, *current_tokens):
                    res = switch_page(selected_page, *current_tokens)
                    btn_updates = [
                        gr.update(variant="primary" if name == selected_page else "secondary")
                        for name in nav_buttons
                    ]
                    return (*res, *btn_updates)

                nav_btn_list = list(nav_buttons.values())
                all_nav_outputs = [pages_dict[p] for p in NAVIGATION_PAGES] + token_components + nav_btn_list

                nav_radio.change(
                    fn=_switch_with_btn_styles,
                    inputs=[nav_radio] + token_components,
                    outputs=all_nav_outputs,
                    show_progress="hidden",
                    queue=False,
                )

                for p_name, btn in nav_buttons.items():
                    btn.click(
                        fn=lambda *toks, target=p_name: _switch_with_btn_styles(target, *toks),
                        inputs=token_components,
                        outputs=all_nav_outputs,
                        show_progress="hidden",
                        queue=False,
                    )

                home_logo_btn.click(
                    fn=lambda *toks: _switch_with_btn_styles("首頁", *toks),
                    inputs=token_components,
                    outputs=all_nav_outputs,
                    show_progress="hidden",
                    queue=False,
                )

                def _format_import_summary_html(summary: dict) -> str:
                    c = summary.get("counts") or {}
                    labels = [
                        ("workspaces", "課程／Workspace"),
                        ("materials", "教材"),
                        ("study_notes", "學習筆記"),
                        ("knowledge_packs", "知識包"),
                        ("chapter_reviews", "章節複習"),
                        ("conversations", "AI 對話"),
                        ("exams", "考卷"),
                        ("practice_records", "練習紀錄"),
                        ("wrong_questions", "錯題"),
                        ("study_plans", "讀書計畫"),
                    ]
                    items = [f"{lbl} {c.get(k, 0)} 筆" for k, lbl in labels if c.get(k, 0) > 0]
                    detail = "、".join(items) if items else f"共 {summary.get('total', 0)} 項資料"
                    return (
                        '<div style="font-size:13.5px;color:#0F172A;line-height:1.5;">'
                        '<strong>偵測到您登入前的訪客學習資料</strong><br/>'
                        f'<span style="color:#475569;">可匯入項目：{detail}。是否將這些資料匯入至您的個人帳號？（不會覆蓋帳號既有資料）</span>'
                        '</div>'
                    )

                def _on_app_load(request: gr.Request):
                    ident = resolve_identity_from_request(request, svc)
                    summary = guest_import_svc.get_pending_import_summary(ident)
                    if summary:
                        return (
                            render_account_badge_html(ident, oauth_configured=oauth_ok),
                            ident,
                            gr.update(visible=True),
                            _format_import_summary_html(summary),
                            gr.update(visible=False, value=""),
                        )
                    return (
                        render_account_badge_html(ident, oauth_configured=oauth_ok),
                        ident,
                        gr.update(visible=False),
                        "",
                        gr.update(visible=False, value=""),
                    )

                def _on_confirm_guest_import(ident):
                    res = guest_import_svc.import_guest_data(ident)
                    if res.get("success"):
                        msg = (
                            '<div style="padding:10px 14px;background:#DCFCE7;border:1px solid #86EFAC;'
                            'color:#166534;border-radius:8px;font-size:13px;margin-bottom:12px;">'
                            '已成功匯入訪客學習資料至您的個人帳號！請切換或重新整理頁面查看最新資料。</div>'
                        )
                        return gr.update(visible=False), gr.update(visible=True, value=msg)
                    err = res.get("error") or "匯入失敗，請稍後重試。"
                    msg = (
                        '<div style="padding:10px 14px;background:#FEE2E2;border:1px solid #FCA5A5;'
                        f'color:#991B1B;border-radius:8px;font-size:13px;margin-bottom:12px;">{err}</div>'
                    )
                    return gr.update(visible=True), gr.update(visible=True, value=msg)

                def _on_decline_guest_import(ident):
                    guest_import_svc.decline_import(ident)
                    return gr.update(visible=False), gr.update(visible=False, value="")

                guest_import_confirm_btn.click(
                    fn=_on_confirm_guest_import,
                    inputs=[auth_identity_state],
                    outputs=[guest_import_box, guest_import_result_html],
                    show_progress="hidden",
                )
                guest_import_decline_btn.click(
                    fn=_on_decline_guest_import,
                    inputs=[auth_identity_state],
                    outputs=[guest_import_box, guest_import_result_html],
                    show_progress="hidden",
                )

                def _render_guest_save_reminder_html(ident: dict) -> str:
                    import html as _html
                    guest_token = str((ident or {}).get("guest_handoff_token") or "").strip()
                    login_href = (
                        f"/auth/google/login?guest_token={_html.escape(guest_token, quote=True)}"
                        if guest_token
                        else "/auth/google/login"
                    )
                    return (
                        '<div class="sf-guest-toast-content">'
                        '<div class="sf-guest-toast-title">訪客模式資料保存提醒</div>'
                        '<div class="sf-guest-toast-text">你的學習資料目前暫存在本次訪客工作階段中。登入 Google 帳號，可以保留你的學習進度，方便日後繼續使用。</div>'
                        f'<a href="{login_href}" class="sf-guest-toast-login-btn">使用 Google 帳號登入</a>'
                        '</div>'
                    )

                def _on_guest_data_saved(ident, shown_gid):
                    if not isinstance(ident, dict) or ident.get("is_authenticated"):
                        return gr.update(visible=False), gr.skip(), shown_gid or ""
                    gid = str(ident.get("guest_session_id") or "").strip()
                    if not gid:
                        return gr.update(visible=False), gr.skip(), shown_gid or ""
                    if shown_gid == gid:
                        return gr.skip(), gr.skip(), shown_gid
                    return gr.update(visible=True), _render_guest_save_reminder_html(ident), gid

                def _on_dismiss_guest_reminder(ident, shown_gid):
                    gid = (
                        str(ident.get("guest_session_id") or "").strip()
                        if isinstance(ident, dict) and not ident.get("is_authenticated")
                        else ""
                    )
                    return gr.update(visible=False), (gid or shown_gid or "")

                guest_data_saved_token.change(
                    fn=_on_guest_data_saved,
                    inputs=[auth_identity_state, guest_reminder_shown_gid_state],
                    outputs=[guest_save_reminder_box, guest_save_reminder_html, guest_reminder_shown_gid_state],
                    show_progress="hidden",
                )
                guest_reminder_later_btn.click(
                    fn=_on_dismiss_guest_reminder,
                    inputs=[auth_identity_state, guest_reminder_shown_gid_state],
                    outputs=[guest_save_reminder_box, guest_reminder_shown_gid_state],
                    show_progress="hidden",
                    queue=False,
                )

                def _on_app_load_and_refresh(request: gr.Request, selected_page, *current_tokens):
                    res = _on_app_load(request)
                    ident = res[1]
                    bell_html, header_html, list_html, owner_id = notif_widget["controller"].refresh_summary(ident)
                    target = selected_page or "首頁"
                    tok_updates = [
                        ((cur_val or 0) + 1) if name == target else gr.skip()
                        for name, cur_val in zip(refreshable_pages, current_tokens)
                    ]
                    return (
                        *res,
                        *tok_updates,
                        bell_html,
                        header_html,
                        list_html,
                        owner_id,
                        gr.update(visible=False),
                        gr.update(visible=False),
                        gr.update(visible=False),
                        "",
                    )

                notif_widget = create_notification_widget(
                    auth_identity_state=auth_identity_state,
                    nav_radio=nav_radio,
                )

                app.load(
                    fn=_on_app_load_and_refresh,
                    inputs=[nav_radio] + token_components,
                    outputs=(
                        [account_badge_html, auth_identity_state, guest_import_box, guest_import_summary_html, guest_import_result_html]
                        + token_components
                        + [
                            notif_widget["bell_html"],
                            notif_widget["header_html"],
                            notif_widget["list_html"],
                            notif_widget["owner_state"],
                            notif_widget["drawer"],
                            notif_widget["backdrop"],
                            guest_save_reminder_box,
                            guest_reminder_shown_gid_state,
                        ]
                    ),
                    show_progress="hidden",
                )

    return app


def _configure_ocr_logging() -> None:
    """僅針對本機／背景 OCR 模組啟用 INFO 終端機日誌，不影響 Uvicorn 既有日誌設定。"""
    import logging

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for logger_name in ("src.data.background_ocr_manager", "src.data.material_service"):
        lg = logging.getLogger(logger_name)
        lg.setLevel(logging.INFO)
        if not any(getattr(h, "_studyflow_ocr_handler", False) for h in lg.handlers):
            handler = logging.StreamHandler()
            handler.setLevel(logging.INFO)
            handler.setFormatter(formatter)
            handler._studyflow_ocr_handler = True  # type: ignore[attr-defined]
            lg.addHandler(handler)
        lg.propagate = False


def create_fastapi_app(
    auth_service: AuthService = None,
    *,
    base_data_dir: str = None,
    push_sender=None,
    start_push_worker: bool = True,
) -> FastAPI:
    """建立掛載 Gradio Blocks 與 Google OIDC 認證路由的 FastAPI 應用。"""
    load_local_env()
    _configure_ocr_logging()
    svc = auth_service or AuthService()
    fastapi_app = FastAPI(title=APP_TITLE)

    import os as _os

    if start_push_worker and str(_os.getenv("STUDYFLOW_DISABLE_PUSH_WORKER") or "").strip().lower() not in (
        "1",
        "true",
        "yes",
    ):
        from src.data.web_push_worker import get_global_web_push_worker

        @fastapi_app.on_event("startup")
        def _start_web_push_worker():
            get_global_web_push_worker().start()

        @fastapi_app.on_event("shutdown")
        def _stop_web_push_worker():
            get_global_web_push_worker().stop()

    @fastapi_app.middleware("http")
    async def guest_lifecycle_middleware(request: Request, call_next):
        """頁面載入／重整時：優先保留有效 Google 登入；僅在訪客重整時安全清理舊訪客資料並簽發新訪客 Cookie。"""
        rotate_guest_token = None
        if request.method == "GET" and request.url.path == "/":
            session_token = request.cookies.get(SESSION_COOKIE_NAME)
            verified_user = svc.verify_session_token(session_token)
            if not verified_user:
                old_guest_cookie = request.cookies.get(GUEST_COOKIE_NAME)
                old_gid = svc.verify_guest_token(old_guest_cookie) if old_guest_cookie else ""
                if old_gid:
                    protected = svc.get_pending_handoff_guest_ids() | GLOBAL_GUEST_REGISTRY.get_active_guest_ids()
                    delete_guest_session_data(
                        old_gid,
                        base_data_dir=base_data_dir,
                        protected_guest_ids=protected,
                    )
                new_gid = AuthService.new_guest_session_id()
                rotate_guest_token = svc.create_guest_token(new_gid)

        response = await call_next(request)
        if rotate_guest_token:
            guest_opts = svc.get_guest_cookie_options()
            response.set_cookie(value=rotate_guest_token, **guest_opts)
        return response

    @fastapi_app.get("/auth/google/login")
    def auth_google_login(guest_token: str = ""):
        try:
            # 僅接受伺服器端 HMAC 簽章且未過期之 guest_token，絕不信任前端自行傳入的 guest_id
            clean_gid = svc.verify_guest_token(guest_token)
            res = svc.create_google_login_url(guest_session_id=clean_gid)
            return RedirectResponse(url=res["auth_url"], status_code=302)
        except AuthError as exc:
            html_msg = (
                "<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'/>"
                "<title>Google 登入設定提示</title></head>"
                "<body style='font-family:Microsoft JhengHei,sans-serif;background:#F8FAFC;padding:40px;color:#0F172A;'>"
                "<div style='max-width:560px;margin:0 auto;background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;padding:24px;'>"
                "<h2 style='margin-top:0;color:#1E3A8A;'>尚未完成 Google OAuth 設定</h2>"
                f"<p style='color:#334155;font-size:14px;'>{exc}</p>"
                "<p style='color:#475569;font-size:13px;'>請於專案根目錄 <code>.env</code> 設定 "
                "<code>GOOGLE_CLIENT_ID</code>、<code>GOOGLE_CLIENT_SECRET</code> 與 "
                "<code>GOOGLE_REDIRECT_URI=http://127.0.0.1:7860/auth/google/callback</code> 後重新啟動。</p>"
                "<a href='/' style='display:inline-block;margin-top:12px;padding:8px 16px;background:#0F766E;"
                "color:#FFFFFF;text-decoration:none;border-radius:6px;font-size:13px;font-weight:600;'>返回 StudyFlow</a>"
                "</div></body></html>"
            )
            return HTMLResponse(content=html_msg, status_code=503)

    @fastapi_app.get("/auth/google/callback")
    def auth_google_callback(code: str = "", state: str = "", error: str = ""):
        if error:
            return JSONResponse({"error": f"Google 授權已取消或失敗：{error}"}, status_code=400)
        try:
            res = svc.handle_google_callback(code=code, state=state)
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        resp = RedirectResponse(url="/", status_code=302)
        cookie_opts = svc.get_cookie_options()
        resp.set_cookie(value=res["session_token"], **cookie_opts)
        return resp

    @fastapi_app.api_route("/auth/logout", methods=["GET", "POST"])
    def auth_logout(request: Request):
        token = request.cookies.get(SESSION_COOKIE_NAME)
        svc.revoke_session(token)
        resp = RedirectResponse(url="/", status_code=302)
        resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        resp.delete_cookie(key=GUEST_COOKIE_NAME, path="/")
        return resp

    @fastapi_app.get("/api/materials/{material_id}/preview")
    def preview_user_material(material_id: str, request: Request):
        """經伺服器端 Session 驗證的教材原始檔案預覽路由（嚴格隔離使用者與訪客，絕不放寬全域目錄）。"""
        import os
        from fastapi.responses import FileResponse
        from src.data.material_service import MaterialService, material_storage_scope
        from src.data.user_storage_context import UserStorageContext

        mid = str(material_id or "").strip()
        if not mid or "/" in mid or "\\" in mid or ".." in mid:
            return JSONResponse({"detail": "Invalid material_id"}, status_code=400)

        # 1. 嚴格從伺服器端 Cookie 解析身分（優先 Google Session，其次已簽章 Guest Session）
        session_token = request.cookies.get(SESSION_COOKIE_NAME)
        verified_user = svc.verify_session_token(session_token)
        if verified_user and isinstance(verified_user.get("user"), dict):
            ident = {
                "is_authenticated": True,
                "user_id": str(verified_user["user"].get("user_id") or ""),
            }
        else:
            guest_cookie = request.cookies.get(GUEST_COOKIE_NAME)
            gid = svc.verify_guest_token(guest_cookie) if guest_cookie else ""
            if not gid:
                return JSONResponse({"detail": "Authentication or valid guest session required"}, status_code=403)
            ident = {"is_authenticated": False, "guest_session_id": gid}

        # 2. 建立目前身分專屬儲存上下文並驗證檔案嚴格位於該身分目錄內
        try:
            ctx = UserStorageContext.from_identity(ident, base_data_dir=base_data_dir)
            mat_dir = ctx.get_path("materials", ensure_dir=True)
        except ValueError:
            return JSONResponse({"detail": "Forbidden"}, status_code=403)

        with material_storage_scope(mat_dir):
            fp = MaterialService.get_material_file_path(mid)
            mat_meta = MaterialService.get_material_by_id(mid)

        if not fp or not mat_meta:
            return JSONResponse({"detail": "Material not found"}, status_code=404)

        try:
            safe_fp = ctx.ensure_within_root(fp)
        except ValueError:
            return JSONResponse({"detail": "Forbidden path"}, status_code=403)

        if not os.path.isfile(safe_fp):
            return JSONResponse({"detail": "File not found"}, status_code=404)

        ext = os.path.splitext(safe_fp)[1].lower()
        media_type = "application/pdf" if ext == ".pdf" else "application/octet-stream"
        return FileResponse(
            path=safe_fp,
            media_type=media_type,
            content_disposition_type="inline",
        )

    @fastapi_app.get("/api/exams/{exam_id}/preview")
    def preview_user_exam(exam_id: str, request: Request):
        """經伺服器端 Session 驗證的考卷原始檔案預覽路由（嚴格隔離使用者與訪客，絕不放寬全域目錄）。"""
        import os
        from fastapi.responses import FileResponse
        from src.data.exam_service import ExamService, exam_storage_scope
        from src.data.user_storage_context import UserStorageContext

        eid = str(exam_id or "").strip()
        if not eid or "/" in eid or "\\" in eid or ".." in eid:
            return JSONResponse({"detail": "Invalid exam_id"}, status_code=400)

        # 1. 嚴格從伺服器端 Cookie 解析身分（優先 Google Session，其次已簽章 Guest Session）
        session_token = request.cookies.get(SESSION_COOKIE_NAME)
        verified_user = svc.verify_session_token(session_token)
        if verified_user and isinstance(verified_user.get("user"), dict):
            ident = {
                "is_authenticated": True,
                "user_id": str(verified_user["user"].get("user_id") or ""),
            }
        else:
            guest_cookie = request.cookies.get(GUEST_COOKIE_NAME)
            gid = svc.verify_guest_token(guest_cookie) if guest_cookie else ""
            if not gid:
                return JSONResponse({"detail": "Authentication or valid guest session required"}, status_code=403)
            ident = {"is_authenticated": False, "guest_session_id": gid}

        # 2. 建立目前身分專屬儲存上下文並驗證檔案嚴格位於該身分 exams 目錄內
        try:
            ctx = UserStorageContext.from_identity(ident, base_data_dir=base_data_dir)
            exam_dir = ctx.get_path("exams", ensure_dir=True)
        except ValueError:
            return JSONResponse({"detail": "Forbidden"}, status_code=403)

        with exam_storage_scope(exam_dir):
            records = ExamService.get_all_exams()
            target = next((r for r in records if str(r.get("id", "")) == eid), None)

        if not target:
            return JSONResponse({"detail": "Exam not found"}, status_code=404)

        fp = str(target.get("file_path") or "").strip()
        if not fp:
            return JSONResponse({"detail": "File not found"}, status_code=404)

        try:
            safe_fp = ctx.ensure_within_root(fp)
        except ValueError:
            return JSONResponse({"detail": "Forbidden path"}, status_code=403)

        real_exam_dir = os.path.realpath(exam_dir)
        real_safe_fp = os.path.realpath(safe_fp)
        try:
            if os.path.commonpath([real_exam_dir, real_safe_fp]) != real_exam_dir:
                return JSONResponse({"detail": "Forbidden path"}, status_code=403)
        except ValueError:
            return JSONResponse({"detail": "Forbidden path"}, status_code=403)

        if not os.path.isfile(safe_fp):
            return JSONResponse({"detail": "File not found"}, status_code=404)

        ext = os.path.splitext(safe_fp)[1].lower()
        media_type = "application/pdf" if ext == ".pdf" else "application/octet-stream"
        return FileResponse(
            path=safe_fp,
            media_type=media_type,
            content_disposition_type="inline",
        )

    # ==================== Web Push 階段 2：Service Worker、PWA Manifest 與推播 API ====================
    import os as _os
    from fastapi.responses import FileResponse as _FileResponse, Response as _Response
    from src.config import BASE_DIR as _BASE_DIR
    from src.data.push_subscription_repository import (
        PushAuthError as _PushAuthError,
        compute_subscription_id as _compute_sub_id,
    )
    from src.data.web_push_service import (
        WebPushService as _WebPushService,
        WebPushValidationError as _WebPushValidationError,
    )

    _static_dir = _os.path.join(_BASE_DIR, "src", "ui", "static")

    def _require_google_push_identity(request: Request):
        """嚴格由伺服器端 studyflow_session Cookie 驗證已登入 Google 使用者；未登入與訪客一律回傳 None。"""
        session_token = request.cookies.get(SESSION_COOKIE_NAME)
        verified_user = svc.verify_session_token(session_token)
        if not verified_user or not isinstance(verified_user.get("user"), dict):
            return None
        uid = str(verified_user["user"].get("user_id") or "").strip()
        if not uid:
            return None
        return {"is_authenticated": True, "user_id": uid}

    def _sanitize_device_public(rec: dict) -> dict:
        """移除原始 endpoint 與加密金鑰，避免前端存取其他裝置的 endpoint 或敏感資訊。"""
        return {
            "subscription_id": rec.get("subscription_id"),
            "device_label": rec.get("device_label") or "未命名裝置",
            "enabled": bool(rec.get("enabled", True)),
            "created_at": rec.get("created_at"),
            "last_seen_at": rec.get("last_seen_at"),
            "last_push_status": rec.get("last_push_status") or "never",
            "last_success_at": rec.get("last_success_at"),
            "failure_count": int(rec.get("failure_count") or 0),
        }

    @fastapi_app.get("/sw.js")
    def serve_service_worker():
        sw_path = _os.path.join(_static_dir, "sw.js")
        if not _os.path.isfile(sw_path):
            return JSONResponse({"detail": "Service Worker not found"}, status_code=404)
        return _FileResponse(
            path=sw_path,
            media_type="application/javascript",
            headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
        )

    @fastapi_app.get("/manifest.json")
    def serve_pwa_manifest():
        mf_path = _os.path.join(_static_dir, "manifest.json")
        if not _os.path.isfile(mf_path):
            return JSONResponse({"detail": "Manifest not found"}, status_code=404)
        return _FileResponse(
            path=mf_path,
            media_type="application/manifest+json",
            headers={"Cache-Control": "no-cache"},
        )

    @fastapi_app.get("/manifest-icon.svg")
    def serve_pwa_icon():
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            '<rect width="64" height="64" rx="14" fill="#0F172A"/>'
            '<text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" '
            'fill="#F8FAFC" font-family="Arial,sans-serif" font-size="34" font-weight="700">S</text>'
            "</svg>"
        )
        return _Response(content=svg, media_type="image/svg+xml")

    @fastapi_app.get("/api/push/vapid-public-key")
    def api_push_vapid_public_key(request: Request):
        ident = _require_google_push_identity(request)
        if ident is None:
            return JSONResponse({"detail": "僅限已登入 Google 使用者使用推播功能"}, status_code=401)
        return JSONResponse(_WebPushService.get_public_status())

    @fastapi_app.get("/api/push/subscriptions")
    def api_push_list_subscriptions(request: Request):
        ident = _require_google_push_identity(request)
        if ident is None:
            return JSONResponse({"detail": "僅限已登入 Google 使用者使用推播功能"}, status_code=401)
        try:
            devices = _WebPushService.list_devices(ident, base_data_dir=base_data_dir)
        except _PushAuthError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=401)
        status = _WebPushService.get_public_status()
        return JSONResponse({
            "enabled": status["enabled"],
            "devices": [_sanitize_device_public(d) for d in devices],
        })

    @fastapi_app.post("/api/push/subscribe")
    async def api_push_subscribe(request: Request):
        ident = _require_google_push_identity(request)
        if ident is None:
            return JSONResponse({"detail": "僅限已登入 Google 使用者使用推播功能"}, status_code=401)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"detail": "無效的 JSON 請求內容"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"detail": "請求內容必須為 JSON 物件"}, status_code=400)
        sub = body.get("subscription") if isinstance(body.get("subscription"), dict) else body
        device_label = str(body.get("device_label") or "").strip()[:120]
        try:
            rec = _WebPushService.register_device(
                ident,
                sub,
                device_label=device_label,
                base_data_dir=base_data_dir,
            )
        except _WebPushValidationError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        except _PushAuthError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=401)
        return JSONResponse({"ok": True, "device": _sanitize_device_public(rec)})

    @fastapi_app.post("/api/push/unsubscribe")
    async def api_push_unsubscribe(request: Request):
        ident = _require_google_push_identity(request)
        if ident is None:
            return JSONResponse({"detail": "僅限已登入 Google 使用者使用推播功能"}, status_code=401)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"detail": "無效的 JSON 請求內容"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"detail": "請求內容必須為 JSON 物件"}, status_code=400)
        sid = str(body.get("subscription_id") or "").strip()
        endpoint = str(body.get("endpoint") or "").strip()
        if not sid and endpoint:
            sid = _compute_sub_id(endpoint)
        if not sid:
            return JSONResponse({"detail": "請提供 subscription_id 或 endpoint"}, status_code=400)
        mode = str(body.get("mode") or "delete").strip().lower()
        try:
            if mode == "disable":
                updated = _WebPushService.set_device_enabled(ident, sid, False, base_data_dir=base_data_dir)
                if updated is None:
                    return JSONResponse({"detail": "找不到指定裝置訂閱"}, status_code=404)
                return JSONResponse({"ok": True, "device": _sanitize_device_public(updated)})
            removed = _WebPushService.remove_device(ident, sid, base_data_dir=base_data_dir)
            if not removed:
                return JSONResponse({"detail": "找不到指定裝置訂閱"}, status_code=404)
            return JSONResponse({"ok": True, "removed": True, "subscription_id": sid})
        except _PushAuthError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=401)

    @fastapi_app.post("/api/push/toggle")
    async def api_push_toggle(request: Request):
        ident = _require_google_push_identity(request)
        if ident is None:
            return JSONResponse({"detail": "僅限已登入 Google 使用者使用推播功能"}, status_code=401)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"detail": "無效的 JSON 請求內容"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"detail": "請求內容必須為 JSON 物件"}, status_code=400)
        sid = str(body.get("subscription_id") or "").strip()
        if not sid or "enabled" not in body:
            return JSONResponse({"detail": "請提供 subscription_id 與 enabled"}, status_code=400)
        updated = _WebPushService.set_device_enabled(
            ident, sid, bool(body.get("enabled")), base_data_dir=base_data_dir
        )
        if updated is None:
            return JSONResponse({"detail": "找不到指定裝置訂閱"}, status_code=404)
        return JSONResponse({"ok": True, "device": _sanitize_device_public(updated)})

    @fastapi_app.post("/api/push/test")
    async def api_push_test(request: Request):
        ident = _require_google_push_identity(request)
        if ident is None:
            return JSONResponse({"detail": "僅限已登入 Google 使用者使用推播功能"}, status_code=401)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"detail": "無效的 JSON 請求內容"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"detail": "請求內容必須為 JSON 物件"}, status_code=400)
        sid = str(body.get("subscription_id") or "").strip()
        endpoint = str(body.get("endpoint") or "").strip()
        if not sid and endpoint:
            sid = _compute_sub_id(endpoint)
        if not sid:
            return JSONResponse({"detail": "請提供 subscription_id 或 endpoint"}, status_code=400)
        res = _WebPushService.send_test_push(
            ident,
            sid,
            base_data_dir=base_data_dir,
            sender=push_sender,
        )
        if res.get("skipped_reason") == "vapid_not_configured":
            return JSONResponse({"ok": False, "detail": "伺服器尚未設定 VAPID 推播金鑰", "result": res}, status_code=503)
        if res.get("skipped_reason") == "subscription_not_found":
            return JSONResponse({"ok": False, "detail": "找不到指定裝置訂閱", "result": res}, status_code=404)
        return JSONResponse({"ok": bool(res.get("sent")), "result": res})

    blocks = build_app(auth_service=svc)
    theme = create_studyflow_theme()
    return gr.mount_gradio_app(
        fastapi_app,
        blocks,
        path="/",
        theme=theme,
        css=CUSTOM_CSS,
        head=LIGHT_MODE_HEAD,
    )


if __name__ == "__main__":
    import uvicorn

    # 啟動時安全載入本機 .env（僅補齊尚未於系統環境變數設定之鍵，絕不覆寫既有 OS 環境變數）
    load_local_env()
    # 啟動 FastAPI + Gradio 服務，預設在 127.0.0.1:7860
    uvicorn.run(create_fastapi_app(), host="127.0.0.1", port=7860)
