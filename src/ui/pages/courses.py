# src/ui/pages/courses.py
"""StudyFlow — 我的課程（My Courses）與學習工作區（Learning Workspace）介面（Phase A Step 1）

核心能力：
1. 我的課程總覽：建立、修改、兩步安全刪除課程或任意自主學習項目（不強迫填寫學校、教師或學期）。
2. Learning Workspace 工作區：每個課程／學習項目皆擁有獨立工作區，清楚顯示目前所在課程並可自由切換。
3. 嚴格資料隔離：
   - 課程教材：依 WorkspaceService.resolve_allowed_material_ids() 嚴格白名單隔離（引用制，絕不複製實體檔）。
   - 課程考卷：依 WorkspaceService.resolve_allowed_exam_ids() 嚴格白名單隔離（引用制，絕不複製實體檔）。
   - 課程 AI 對話：依 ConversationService.list_conversations(workspace_id=...) 嚴格隔離，支援工作區內直接提問與追問。
   - 練習與錯題摘要：依 PracticeService / WrongQuestionService 的 workspace_id 嚴格篩選。
4. 非破壞性刪除：刪除課程僅軟刪除工作區並將對話移回全域清單，絕不刪除既有教材、考卷或 AI 對話。
5. 現況誠實揭露：目前為單人本機模式（owner_user_id 欄位已預留供未來多使用者隔離）。
"""

import html
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr
from src.utils.time_utils import render_local_time_html

from src.data.conversation_service import ConversationService, ConversationServiceError
from src.data.exam_service import ExamService
from src.data.material_service import MaterialService
from src.data.practice_service import PracticeService
from src.data.question_service import QuestionService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.user_storage_context import UserStorageContext
from src.data.workspace_service import (
    WorkspaceConflictError,
    WorkspaceNotFoundError,
    WorkspaceService,
    WorkspaceServiceError,
    WorkspaceValidationError,
)
from src.data.wrong_question_service import WrongQuestionService


COURSE_MODE_CHOICES: List[Tuple[str, str]] = [
    ("教材＋知識補充（推薦）", "hybrid_tutor"),
    ("教材優先（僅依本課程教材）", "material_only"),
    ("自由學習（不限教材）", "free_tutor"),
]

EXAM_TYPE_CHOICES: List[str] = ["期中考", "期末考", "平時測驗", "小考", "模擬考", "其他"]


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _fmt_time(ts: Any) -> str:
    s = str(ts or "").strip()
    if not s:
        return "—"
    return s.replace("T", " ")[:16]


def _render_notice_html(message: str, level: str = "info") -> str:
    if not message:
        return ""
    palette = {
        "info": ("#1E40AF", "#EFF6FF", "#BFDBFE"),
        "success": ("#166534", "#F0FDF4", "#BBF7D0"),
        "warning": ("#92400E", "#FFFBEB", "#FCD34D"),
        "error": ("#991B1B", "#FEF2F2", "#FECACA"),
    }
    fg, bg, border = palette.get(level, palette["info"])
    return (
        f'<div class="sf-course-notice" data-level="{_esc(level)}" '
        f'style="padding:10px 14px; border-radius:8px; border:1px solid {border}; '
        f'background:{bg}; color:{fg}; font-size:13px; line-height:1.5; margin:6px 0;">'
        f"{_esc(message)}</div>"
    )


def _extract_file_path(file_obj: Any) -> str:
    if file_obj is None:
        return ""
    if isinstance(file_obj, str):
        return file_obj.strip()
    if isinstance(file_obj, dict):
        return str(file_obj.get("path") or file_obj.get("name") or "").strip()
    return str(getattr(file_obj, "name", "") or "").strip()


class CoursesWorkspaceController:
    """我的課程與 Learning Workspace 控制器（純 Python，與 Gradio 解耦便於單元測試）"""

    def __init__(
        self,
        *,
        workspace_service: Optional[WorkspaceService] = None,
        conversation_service: Optional[ConversationService] = None,
        practice_service: Optional[PracticeService] = None,
        wrong_service: Optional[WrongQuestionService] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        material_saver: Optional[Callable[..., Dict[str, Any]]] = None,
        exams_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        exam_saver: Optional[Callable[..., Dict[str, Any]]] = None,
        questions_loader: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        qa_service: Optional[Any] = None,
    ) -> None:
        self.conversation_service = (
            conversation_service if conversation_service is not None else ConversationService()
        )
        self.workspace_service = (
            workspace_service
            if workspace_service is not None
            else WorkspaceService(conversation_service=self.conversation_service)
        )
        # 確保雙向協調（刪除工作區自動解綁對話 + 對話強制套用工作區教材白名單隔離）
        self.workspace_service.attach_conversation_service(self.conversation_service)
        self._scoped_ws_services: Dict[str, WorkspaceService] = {}

        self.wrong_service = wrong_service if wrong_service is not None else WrongQuestionService()
        self.practice_service = (
            practice_service
            if practice_service is not None
            else PracticeService(
                wrong_question_service=self.wrong_service,
                workspace_service=self.workspace_service,
            )
        )
        self._materials_loader = (
            materials_loader if materials_loader is not None else MaterialService.get_all_materials
        )
        self._material_saver = (
            material_saver if material_saver is not None else MaterialService.save_material
        )
        self._exams_loader = exams_loader if exams_loader is not None else ExamService.get_all_exams
        self._exam_saver = (
            exam_saver if exam_saver is not None else ExamService.save_uploaded_exams
        )
        self._questions_loader = (
            questions_loader
            if questions_loader is not None
            else QuestionService.get_questions_by_exam_id
        )
        self._qa_service = qa_service

    # ==================== 資料查詢輔助 ====================

    def resolve_workspace_context(
        self,
        auth_identity: Optional[Dict[str, Any]] = None,
        *,
        base_data_dir: Optional[str] = None,
    ) -> Tuple[WorkspaceService, str]:
        """依據伺服器端 auth_identity 取得專屬 WorkspaceService 與 effective_owner_id。"""
        if auth_identity is None:
            return self.workspace_service, "default"
        ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=base_data_dir)
        ws_dir = ctx.get_path("workspaces", ensure_dir=True)
        svc = self._scoped_ws_services.get(ws_dir)
        if svc is None:
            repo = JsonWorkspaceRepository(storage_dir=ws_dir)
            svc = WorkspaceService(repository=repo, conversation_service=self.conversation_service)
            svc.attach_conversation_service(self.conversation_service)
            self._scoped_ws_services[ws_dir] = svc
        return svc, ctx.effective_owner_id

    def _get_materials_map(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for m in (self._materials_loader() or []):
            if isinstance(m, dict):
                mid = str(m.get("material_id") or "").strip()
                if mid:
                    out[mid] = m
        return out

    def _get_exams_map(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for e in (self._exams_loader() or []):
            if isinstance(e, dict):
                eid = str(e.get("id") or "").strip()
                if eid:
                    out[eid] = e
        return out

    def _list_workspace_conversations(self, workspace_id: str) -> List[Dict[str, Any]]:
        try:
            return self.conversation_service.list_conversations(
                include_deleted=False,
                status="active",
                workspace_id=workspace_id,
            )
        except Exception:
            return []

    def _list_global_conversations(self) -> List[Dict[str, Any]]:
        try:
            return self.conversation_service.list_conversations(
                include_deleted=False,
                status="active",
                global_only=True,
            )
        except Exception:
            return []

    def _get_workspace_practice_summary(self, workspace_id: str) -> Dict[str, Any]:
        try:
            stats = self.practice_service.get_practice_stats(workspace_id=workspace_id)
        except Exception:
            stats = {
                "total_attempts": 0,
                "completed_graded_count": 0,
                "needs_review_count": 0,
                "accuracy_rate": None,
            }
        try:
            ai_sets = self.practice_service.list_ai_practice_sets(workspace_id=workspace_id)
        except Exception:
            ai_sets = []
        try:
            wrongs = self.wrong_service.list_wrong_questions(workspace_id=workspace_id)
        except Exception:
            wrongs = []
        return {
            "ai_set_count": len(ai_sets),
            "total_attempts": int(stats.get("total_attempts", 0)),
            "completed_graded_count": int(stats.get("completed_graded_count", 0)),
            "needs_review_count": int(stats.get("needs_review_count", 0)),
            "accuracy_rate": stats.get("accuracy_rate"),
            "wrong_count": len(wrongs),
            "ai_sets": ai_sets,
        }

    # ==================== HTML 視圖渲染 ====================

    @staticmethod
    def _render_overview_summary_html(
        courses: List[Dict[str, Any]],
        total_materials: int,
        total_exams: int,
    ) -> str:
        return (
            '<div class="sf-course-overview-bar" style="display:flex; flex-wrap:wrap; justify-content:space-between; '
            'align-items:center; gap:12px; padding:14px 18px; background:#FFFFFF; border:1px solid #E2E8F0; '
            'border-radius:10px; margin-bottom:12px;">'
            '<div style="display:flex; flex-wrap:wrap; gap:16px; align-items:center;">'
            f'<div><span style="font-size:12px; color:#64748B;">進行中課程／學習項目</span>'
            f'<div style="font-size:20px; font-weight:700; color:#0F172A;">{len(courses)}</div></div>'
            '<div style="width:1px; height:28px; background:#E2E8F0;"></div>'
            f'<div><span style="font-size:12px; color:#64748B;">全站既有教材</span>'
            f'<div style="font-size:18px; font-weight:600; color:#1E293B;">{total_materials} 份</div></div>'
            '<div style="width:1px; height:28px; background:#E2E8F0;"></div>'
            f'<div><span style="font-size:12px; color:#64748B;">全站既有考卷</span>'
            f'<div style="font-size:18px; font-weight:600; color:#1E293B;">{total_exams} 份</div></div>'
            "</div>"
            '<div style="font-size:12px; color:#64748B; background:#F8FAFC; padding:6px 10px; '
            'border-radius:6px; border:1px solid #E2E8F0;">'
            "目前為單人本機模式（資料模型已預留 <code>owner_user_id</code> 欄位供未來多使用者隔離）"
            "</div>"
            "</div>"
        )

    @staticmethod
    def _render_workspace_header_html(
        ws: Optional[Dict[str, Any]],
        *,
        mat_count: int = 0,
        exam_count: int = 0,
        conv_count: int = 0,
        practice_summary: Optional[Dict[str, Any]] = None,
    ) -> str:
        if ws is None:
            return (
                '<div class="sf-ws-empty-banner" style="padding:24px; text-align:center; background:#F8FAFC; '
                'border:1px dashed #CBD5E1; border-radius:10px; color:#475569;">'
                '<div style="font-size:15px; font-weight:600; color:#1E293B; margin-bottom:6px;">尚未選取課程工作區</div>'
                '<div style="font-size:13px;">請於上方建立新課程／自主學習主題（如：統計學、Python 自學、英文），或從課程清單選擇一門課程進入工作區。</div>'
                "</div>"
            )

        ps = practice_summary or {}
        desc = str(ws.get("description") or "").strip()
        desc_html = (
            f'<div style="font-size:13px; color:#475569; margin-top:4px;">{_esc(desc)}</div>'
            if desc
            else '<div style="font-size:12px; color:#94A3B8; margin-top:4px;">尚無說明（可於下方「修改課程資訊」補充學習目標）</div>'
        )
        return (
            f'<div class="sf-ws-active-banner" data-workspace-id="{_esc(ws["workspace_id"])}" '
            'style="padding:16px 20px; background:#F8FAFC; border:1px solid #CBD5E1; '
            'border-left:4px solid #2563EB; border-radius:10px; margin-bottom:10px;">'
            '<div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:12px;">'
            "<div>"
            '<div style="font-size:11px; font-weight:700; color:#2563EB; letter-spacing:0.04em; text-transform:uppercase;">目前所在學習工作區（Learning Workspace）</div>'
            f'<div style="font-size:20px; font-weight:700; color:#0F172A; margin-top:2px;">{_esc(ws["name"])}</div>'
            f"{desc_html}"
            "</div>"
            '<div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">'
            f'<span style="padding:4px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; font-size:12px; color:#334155;">教材：<strong>{mat_count}</strong></span>'
            f'<span style="padding:4px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; font-size:12px; color:#334155;">考卷：<strong>{exam_count}</strong></span>'
            f'<span style="padding:4px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; font-size:12px; color:#334155;">AI 對話：<strong>{conv_count}</strong></span>'
            f'<span style="padding:4px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; font-size:12px; color:#334155;">AI 題組：<strong>{int(ps.get("ai_set_count", 0))}</strong></span>'
            f'<span style="padding:4px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; font-size:12px; color:#334155;">錯題：<strong>{int(ps.get("wrong_count", 0))}</strong></span>'
            "</div>"
            "</div>"
            "</div>"
        )

    @staticmethod
    def _render_conversation_detail_html(conv_bundle: Optional[Dict[str, Any]]) -> str:
        if conv_bundle is None:
            return (
                '<div style="padding:18px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; color:#64748B; font-size:13px;">'
                "尚未選取課程對話。您可以在下方直接提出新問題建立屬於此課程的 AI 對話，或從列表選擇既有對話檢視並追問。"
                "</div>"
            )
        conv = conv_bundle.get("conversation") or {}
        messages = [m for m in (conv_bundle.get("messages") or []) if not m.get("is_deleted", False)]
        sources_by_msg: Dict[str, List[Dict[str, Any]]] = {}
        for src in (conv_bundle.get("sources") or []):
            mid = str(src.get("message_id") or "")
            if mid:
                sources_by_msg.setdefault(mid, []).append(src)

        blocks: List[str] = [
            f'<div style="font-size:14px; font-weight:700; color:#0F172A; margin-bottom:10px; '
            f'padding-bottom:6px; border-bottom:1px solid #E2E8F0;">{_esc(conv.get("title", "未命名對話"))}</div>'
        ]
        if not messages:
            blocks.append('<div style="font-size:13px; color:#64748B;">尚無訊息內容。</div>')
        for m in messages:
            role = m.get("role")
            content_html = _esc(m.get("content", "")).replace("\n", "<br>")
            if role == "user":
                blocks.append(
                    '<div style="padding:10px 12px; background:#EFF6FF; border:1px solid #BFDBFE; '
                    'border-radius:8px; margin-bottom:8px;">'
                    '<div style="font-size:11px; font-weight:700; color:#1D4ED8; margin-bottom:4px;">提問</div>'
                    f'<div style="font-size:13px; color:#0F172A; line-height:1.55;">{content_html}</div>'
                    "</div>"
                )
            else:
                prov = m.get("provider") or "本地備援"
                mdl = m.get("model") or ""
                meta_tag = f"{prov} / {mdl}" if mdl else str(prov)
                src_items = sources_by_msg.get(str(m.get("message_id") or ""), [])
                src_html = ""
                if src_items:
                    chips = "".join(
                        f'<span style="display:inline-block; padding:2px 8px; margin:2px 4px 2px 0; '
                        f'background:#F1F5F9; border:1px solid #CBD5E1; border-radius:4px; font-size:11px; color:#334155;">'
                        f'{_esc(s.get("material_title") or s.get("citation_label") or "來源")}'
                        f'{(" · 第 " + str(s.get("page")) + " 頁") if s.get("page") else ""}'
                        "</span>"
                        for s in src_items[:6]
                    )
                    src_html = f'<div style="margin-top:8px; padding-top:6px; border-top:1px dashed #E2E8F0;">{chips}</div>'
                blocks.append(
                    '<div style="padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; '
                    'border-radius:8px; margin-bottom:10px;">'
                    f'<div style="font-size:11px; font-weight:600; color:#475569; margin-bottom:4px;">AI 助教回覆（{_esc(meta_tag)}）</div>'
                    f'<div style="font-size:13px; color:#1E293B; line-height:1.6;">{content_html}</div>'
                    f"{src_html}"
                    "</div>"
                )

        return (
            '<div class="sf-ws-conv-thread" style="max-height:420px; overflow-y:auto; padding:12px; '
            'background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">'
            f'{"".join(blocks)}</div>'
        )

    @staticmethod
    def _render_practice_summary_html(ws_name: str, summary: Dict[str, Any]) -> str:
        acc = summary.get("accuracy_rate")
        acc_text = f"{acc:.1f}%" if isinstance(acc, (int, float)) else "尚無已批改紀錄"
        sets = summary.get("ai_sets") or []
        set_rows = ""
        if sets:
            items = "".join(
                f'<li style="margin-bottom:4px;"><strong>{_esc(s.get("title") or "AI 練習題組")}</strong>'
                f'（{_esc(s.get("question_count", 0))} 題 · {render_local_time_html(s.get("created_at"))}）</li>'
                for s in sets[:8]
            )
            set_rows = f'<ul style="margin:8px 0 0 18px; font-size:13px; color:#334155;">{items}</ul>'
        else:
            set_rows = '<div style="font-size:13px; color:#64748B; margin-top:6px;">此課程工作區尚未建立 AI 練習題組，可點擊下方按鈕前往「個人化練習」並選擇此工作區出題。</div>'

        return (
            '<div class="sf-ws-practice-card" style="padding:16px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px;">'
            f'<div style="font-size:14px; font-weight:700; color:#0F172A; margin-bottom:10px;">「{_esc(ws_name)}」專屬練習與學習紀錄（嚴格隔離他課程資料）</div>'
            '<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:10px; margin-bottom:12px;">'
            f'<div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;"><div style="font-size:11px; color:#64748B;">AI 練習題組</div><div style="font-size:18px; font-weight:700; color:#0F172A;">{summary["ai_set_count"]}</div></div>'
            f'<div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;"><div style="font-size:11px; color:#64748B;">總作答次數</div><div style="font-size:18px; font-weight:700; color:#0F172A;">{summary["total_attempts"]}</div></div>'
            f'<div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;"><div style="font-size:11px; color:#64748B;">答對率（不含待複核）</div><div style="font-size:18px; font-weight:700; color:#059669;">{_esc(acc_text)}</div></div>'
            f'<div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;"><div style="font-size:11px; color:#64748B;">待複核紀錄</div><div style="font-size:18px; font-weight:700; color:#B45309;">{summary["needs_review_count"]}</div></div>'
            f'<div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;"><div style="font-size:11px; color:#64748B;">本課程錯題</div><div style="font-size:18px; font-weight:700; color:#DC2626;">{summary["wrong_count"]}</div></div>'
            "</div>"
            '<div style="font-size:12px; font-weight:600; color:#475569;">近期工作區 AI 練習題組：</div>'
            f"{set_rows}"
            "</div>"
        )

    # ==================== 主視圖狀態組裝 ====================

    def build_page_view(
        self,
        *,
        selected_workspace_id: Optional[str] = None,
        selected_conv_id: Optional[str] = None,
        notice_html: str = "",
        pending_delete_ws_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """從後端服務讀取最新資料，組裝「我的課程」總覽與「目前 Learning Workspace」完整視圖"""
        courses = self.workspace_service.list_workspaces(include_deleted=False, include_archived=False)
        materials_map = self._get_materials_map()
        exams_map = self._get_exams_map()

        course_rows: List[List[Any]] = []
        course_choices: List[Tuple[str, str]] = []
        active_ids: List[str] = []

        for entry in courses:
            wid = str(entry.get("workspace_id") or "").strip()
            if not wid:
                continue
            active_ids.append(wid)
            wname = str(entry.get("name") or "")
            wdesc = str(entry.get("description") or "")
            valid_mids = [mid for mid in (entry.get("material_ids") or []) if mid in materials_map]
            valid_eids = [eid for eid in (entry.get("exam_ids") or []) if eid in exams_map]
            convs = self._list_workspace_conversations(wid)
            ps = self._get_workspace_practice_summary(wid)
            course_rows.append([
                wname,
                (wdesc[:36] + "…") if len(wdesc) > 36 else (wdesc or "—"),
                len(valid_mids),
                len(valid_eids),
                len(convs),
                ps["total_attempts"],
                _fmt_time(entry.get("updated_at")),
            ])
            course_choices.append((f"{wname}（教材 {len(valid_mids)} · 考卷 {len(valid_eids)} · 對話 {len(convs)}）", wid))

        # 解析目前選取的 Workspace（若無指定或已失效，安全選擇第一筆或 None）
        clean_sel_wid = str(selected_workspace_id or "").strip() or None
        if clean_sel_wid not in active_ids:
            clean_sel_wid = active_ids[0] if active_ids else None

        active_ws = (
            self.workspace_service.get_workspace(clean_sel_wid, include_deleted=False)
            if clean_sel_wid
            else None
        )

        # 工作區明細（嚴格隔離）
        ws_material_rows: List[List[Any]] = []
        ws_material_remove_choices: List[Tuple[str, str]] = []
        available_material_add_choices: List[Tuple[str, str]] = []

        ws_exam_rows: List[List[Any]] = []
        ws_exam_remove_choices: List[Tuple[str, str]] = []
        available_exam_add_choices: List[Tuple[str, str]] = []

        ws_conv_rows: List[List[Any]] = []
        ws_conv_choices: List[Tuple[str, str]] = []
        available_global_conv_choices: List[Tuple[str, str]] = []
        resolved_conv_id: Optional[str] = None
        ws_conv_detail_html = self._render_conversation_detail_html(None)
        ws_practice_html = ""
        practice_summary: Dict[str, Any] = {}

        if active_ws is not None and clean_sel_wid is not None:
            # 1. 教材隔離：僅顯示此工作區白名單內教材
            allowed_mids = self.workspace_service.resolve_allowed_material_ids(clean_sel_wid)
            allowed_mid_set = set(allowed_mids)
            for mid in allowed_mids:
                mat = materials_map.get(mid)
                if not mat:
                    continue
                fname = str(mat.get("original_filename") or mat.get("title") or mid)
                subj = str(mat.get("subject") or "—")
                ftype = str(mat.get("file_type") or "").upper()
                loc_cnt = (
                    f'{mat.get("page_count")} 頁'
                    if ftype == "PDF" and mat.get("page_count")
                    else f'{mat.get("section_count", 0)} 段'
                )
                status = str(mat.get("parse_status") or "—")
                ws_material_rows.append([fname, subj, ftype, loc_cnt, status])
                ws_material_remove_choices.append((f"{fname}（{subj}）", mid))

            for mid, mat in materials_map.items():
                if mid not in allowed_mid_set:
                    fname = str(mat.get("original_filename") or mat.get("title") or mid)
                    subj = str(mat.get("subject") or "未分類")
                    available_material_add_choices.append((f"[{subj}] {fname}", mid))

            # 2. 考卷隔離：僅顯示此工作區白名單內考卷
            allowed_eids = self.workspace_service.resolve_allowed_exam_ids(clean_sel_wid)
            allowed_eid_set = set(allowed_eids)
            for eid in allowed_eids:
                ex = exams_map.get(eid)
                if not ex:
                    continue
                fname = str(ex.get("filename") or eid)
                subj = str(ex.get("subject") or "—")
                teacher = str(ex.get("teacher") or "未指定")
                year = str(ex.get("year") or "—")
                etype = str(ex.get("exam_type") or "—")
                q_cnt = len(self._questions_loader(eid) or [])
                ws_exam_rows.append([fname, subj, teacher, year, etype, q_cnt])
                ws_exam_remove_choices.append((f"{fname}（{subj} · {etype}）", eid))

            for eid, ex in exams_map.items():
                if eid not in allowed_eid_set:
                    fname = str(ex.get("filename") or eid)
                    subj = str(ex.get("subject") or "未分類")
                    etype = str(ex.get("exam_type") or "")
                    available_exam_add_choices.append((f"[{subj}] {fname}（{etype}）", eid))

            # 3. AI 對話隔離：僅顯示歸屬此工作區的對話
            ws_convs = self._list_workspace_conversations(clean_sel_wid)
            valid_cids: List[str] = []
            for c in ws_convs:
                cid = str(c.get("conversation_id") or "").strip()
                if not cid:
                    continue
                valid_cids.append(cid)
                title = str(c.get("title") or "未命名對話")
                msg_cnt = int(c.get("message_count", 0))
                updated = _fmt_time(c.get("updated_at"))
                preview = str(c.get("last_message_preview") or "")[:40]
                ws_conv_rows.append([title, msg_cnt, updated, preview])
                ws_conv_choices.append((f"{title}（{msg_cnt} 則 · {updated}）", cid))

            clean_sel_cid = str(selected_conv_id or "").strip() or None
            if clean_sel_cid in valid_cids:
                resolved_conv_id = clean_sel_cid
            elif valid_cids:
                resolved_conv_id = valid_cids[0]

            if resolved_conv_id:
                conv_bundle = self.conversation_service.get_conversation(resolved_conv_id)
                ws_conv_detail_html = self._render_conversation_detail_html(conv_bundle)

            for gc in self._list_global_conversations():
                gcid = str(gc.get("conversation_id") or "").strip()
                if gcid:
                    gtitle = str(gc.get("title") or "未命名對話")
                    available_global_conv_choices.append((f"{gtitle}（{_fmt_time(gc.get('updated_at'))}）", gcid))

            # 4. 練習與學習進度（嚴格工作區隔離）
            practice_summary = self._get_workspace_practice_summary(clean_sel_wid)
            ws_practice_html = self._render_practice_summary_html(active_ws["name"], practice_summary)

        pending_del_clean = (
            pending_delete_ws_id
            if (pending_delete_ws_id and pending_delete_ws_id == clean_sel_wid and active_ws is not None)
            else None
        )
        delete_confirm_html = ""
        if pending_del_clean and active_ws is not None:
            delete_confirm_html = _render_notice_html(
                f"確認刪除課程「{active_ws['name']}」？刪除後此工作區將移除，原歸屬的 AI 對話會安全移回全域清單，所有既有教材與考卷檔案皆會完整保留。",
                level="warning",
            )

        return {
            "overview_summary_html": self._render_overview_summary_html(
                courses, len(materials_map), len(exams_map)
            ),
            "course_rows": course_rows,
            "course_choices": course_choices,
            "active_workspace_id": clean_sel_wid,
            "has_active_workspace": active_ws is not None,
            "workspace_header_html": self._render_workspace_header_html(
                active_ws,
                mat_count=len(ws_material_rows),
                exam_count=len(ws_exam_rows),
                conv_count=len(ws_conv_rows),
                practice_summary=practice_summary,
            ),
            "edit_name": active_ws["name"] if active_ws else "",
            "edit_desc": active_ws.get("description", "") if active_ws else "",
            "notice_html": notice_html,
            "pending_delete_ws_id": pending_del_clean,
            "delete_confirm_html": delete_confirm_html,
            "ws_material_rows": ws_material_rows,
            "ws_material_remove_choices": ws_material_remove_choices,
            "available_material_add_choices": available_material_add_choices,
            "ws_exam_rows": ws_exam_rows,
            "ws_exam_remove_choices": ws_exam_remove_choices,
            "available_exam_add_choices": available_exam_add_choices,
            "ws_conv_rows": ws_conv_rows,
            "ws_conv_choices": ws_conv_choices,
            "selected_conv_id": resolved_conv_id,
            "ws_conv_detail_html": ws_conv_detail_html,
            "available_global_conv_choices": available_global_conv_choices,
            "ws_practice_html": ws_practice_html,
        }

    # ==================== 課程 CRUD 操作 ====================

    def create_course(self, name: str, description: str = "") -> Dict[str, Any]:
        try:
            res = self.workspace_service.create_workspace(name=name, description=description or "")
            new_ws = res["workspace"]
            return self.build_page_view(
                selected_workspace_id=new_ws["workspace_id"],
                notice_html=_render_notice_html(
                    f"已建立課程／學習工作區「{new_ws['name']}」，可直接加入教材、考卷或開始 AI 學習對話。",
                    level="success",
                ),
            )
        except (WorkspaceValidationError, WorkspaceConflictError, WorkspaceServiceError) as exc:
            return self.build_page_view(
                notice_html=_render_notice_html(f"建立課程失敗：{exc}", level="warning")
            )

    def update_course(
        self,
        workspace_id: Optional[str],
        new_name: str,
        new_description: str = "",
    ) -> Dict[str, Any]:
        if not workspace_id:
            return self.build_page_view(
                notice_html=_render_notice_html("請先選取要修改的課程工作區。", level="warning")
            )
        try:
            res = self.workspace_service.update_workspace(
                workspace_id,
                name=new_name,
                description=new_description if new_description is not None else "",
            )
            ws = res["workspace"]
            return self.build_page_view(
                selected_workspace_id=ws["workspace_id"],
                notice_html=_render_notice_html(f"已更新課程「{ws['name']}」資訊。", level="success"),
            )
        except (WorkspaceValidationError, WorkspaceConflictError, WorkspaceNotFoundError, WorkspaceServiceError) as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"更新課程失敗：{exc}", level="warning"),
            )

    def request_delete_course(self, workspace_id: Optional[str]) -> Dict[str, Any]:
        if not workspace_id:
            return self.build_page_view(
                notice_html=_render_notice_html("請先選取要刪除的課程工作區。", level="warning")
            )
        return self.build_page_view(
            selected_workspace_id=workspace_id,
            pending_delete_ws_id=workspace_id,
        )

    def cancel_delete_course(self, workspace_id: Optional[str]) -> Dict[str, Any]:
        return self.build_page_view(
            selected_workspace_id=workspace_id,
            notice_html=_render_notice_html("已取消刪除操作。", level="info"),
            pending_delete_ws_id=None,
        )

    def confirm_delete_course(self, workspace_id: Optional[str]) -> Dict[str, Any]:
        if not workspace_id:
            return self.build_page_view(
                notice_html=_render_notice_html("請先選取要刪除的課程工作區。", level="warning")
            )
        try:
            res = self.workspace_service.delete_workspace(
                workspace_id,
                conversation_service=self.conversation_service,
            )
            ws_name = res["workspace"].get("name", "")
            detached_cnt = len(res.get("detached_conversation_ids") or [])
            msg = (
                f"已刪除課程工作區「{ws_name}」（已將 {detached_cnt} 筆關聯對話安全移回全域清單，原有教材與考卷皆完整保留）。"
                if detached_cnt > 0
                else f"已刪除課程工作區「{ws_name}」（原有教材與考卷皆完整保留）。"
            )
            return self.build_page_view(
                selected_workspace_id=None,
                notice_html=_render_notice_html(msg, level="success"),
                pending_delete_ws_id=None,
            )
        except WorkspaceServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"刪除課程失敗：{exc}", level="error"),
                pending_delete_ws_id=None,
            )

    # ==================== 工作區教材操作 ====================

    def add_existing_material(self, workspace_id: Optional[str], material_id: Optional[str]) -> Dict[str, Any]:
        if not workspace_id:
            return self.build_page_view(
                notice_html=_render_notice_html("請先選取課程工作區。", level="warning")
            )
        if not material_id:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html("請先選擇要加入的既有教材。", level="warning"),
            )
        materials_map = self._get_materials_map()
        try:
            res = self.workspace_service.add_material_to_workspace(
                workspace_id,
                material_id,
                material_exists_validator=lambda mid: mid in materials_map,
            )
            mat = materials_map.get(material_id, {})
            title = mat.get("original_filename") or mat.get("title") or material_id
            msg = f"教材「{title}」已在目前課程工作區中。" if res.get("already_linked") else f"已將教材「{title}」加入目前課程工作區。"
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(msg, level="success"),
            )
        except WorkspaceServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"加入教材失敗：{exc}", level="warning"),
            )

    def remove_material(self, workspace_id: Optional[str], material_id: Optional[str]) -> Dict[str, Any]:
        if not workspace_id or not material_id:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html("請選擇要移出的教材。", level="warning"),
            )
        try:
            self.workspace_service.remove_material_from_workspace(workspace_id, material_id)
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(
                    "已從目前課程工作區移除該教材關聯（原始教材檔案仍保留於「教材管理」）。",
                    level="info",
                ),
            )
        except WorkspaceServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"移除教材失敗：{exc}", level="warning"),
            )

    def upload_and_link_material(
        self,
        workspace_id: Optional[str],
        file_obj: Any,
        subject_override: str = "",
        chapter: str = "",
    ) -> Dict[str, Any]:
        if not workspace_id:
            return self.build_page_view(
                notice_html=_render_notice_html("請先選取或建立課程工作區再上傳教材。", level="warning")
            )
        ws = self.workspace_service.get_workspace(workspace_id, include_deleted=False)
        if ws is None:
            return self.build_page_view(
                notice_html=_render_notice_html("找不到目標課程工作區。", level="warning")
            )
        file_path = _extract_file_path(file_obj)
        if not file_path:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html("請先選擇要上傳的 PDF 或 DOCX 教材檔案。", level="warning"),
            )
        # 科目選填：留空自動以本課程名稱作為分類科目（支援自主學習與學校課程）
        effective_subject = (subject_override or "").strip() or ws["name"]
        save_res = self._material_saver(
            temp_file_path=file_path,
            subject=effective_subject,
            chapter=(chapter or "").strip(),
            auto_parse=True,
        )
        if not save_res.get("success") or not isinstance(save_res.get("data"), dict):
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(
                    save_res.get("message") or "教材上傳失敗。", level="warning"
                ),
            )
        new_mid = str(save_res["data"].get("material_id") or "").strip()
        try:
            self.workspace_service.add_material_to_workspace(workspace_id, new_mid)
        except WorkspaceServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"教材已儲存但加入工作區失敗：{exc}", level="warning"),
            )
        return self.build_page_view(
            selected_workspace_id=workspace_id,
            notice_html=_render_notice_html(
                f"已上傳並解析教材「{save_res['data'].get('original_filename', '')}」，並自動加入「{ws['name']}」工作區。",
                level="success",
            ),
        )

    # ==================== 工作區考卷操作 ====================

    def add_existing_exam(self, workspace_id: Optional[str], exam_id: Optional[str]) -> Dict[str, Any]:
        if not workspace_id:
            return self.build_page_view(
                notice_html=_render_notice_html("請先選取課程工作區。", level="warning")
            )
        if not exam_id:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html("請先選擇要加入的既有考卷。", level="warning"),
            )
        exams_map = self._get_exams_map()
        try:
            res = self.workspace_service.add_exam_to_workspace(
                workspace_id,
                exam_id,
                exam_exists_validator=lambda eid: eid in exams_map,
            )
            ex = exams_map.get(exam_id, {})
            fname = ex.get("filename") or exam_id
            msg = f"考卷「{fname}」已在目前課程工作區中。" if res.get("already_linked") else f"已將考卷「{fname}」加入目前課程工作區。"
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(msg, level="success"),
            )
        except WorkspaceServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"加入考卷失敗：{exc}", level="warning"),
            )

    def remove_exam(self, workspace_id: Optional[str], exam_id: Optional[str]) -> Dict[str, Any]:
        if not workspace_id or not exam_id:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html("請選擇要移出的考卷。", level="warning"),
            )
        try:
            self.workspace_service.remove_exam_from_workspace(workspace_id, exam_id)
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(
                    "已從目前課程工作區移除該考卷關聯（原始考卷仍保留於「教師考題分析」）。",
                    level="info",
                ),
            )
        except WorkspaceServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"移除考卷失敗：{exc}", level="warning"),
            )

    def upload_and_link_exam(
        self,
        workspace_id: Optional[str],
        files_obj: Any,
        subject_override: str = "",
        teacher: str = "",
        year: str = "",
        exam_type: str = "期中考",
    ) -> Dict[str, Any]:
        if not workspace_id:
            return self.build_page_view(
                notice_html=_render_notice_html("請先選取或建立課程工作區再上傳考卷。", level="warning")
            )
        ws = self.workspace_service.get_workspace(workspace_id, include_deleted=False)
        if ws is None:
            return self.build_page_view(
                notice_html=_render_notice_html("找不到目標課程工作區。", level="warning")
            )
        raw_list = files_obj if isinstance(files_obj, list) else ([files_obj] if files_obj else [])
        file_paths = [p for p in (_extract_file_path(f) for f in raw_list) if p]
        if not file_paths:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html("請先選擇至少一份 PDF 或 DOCX 考卷檔案。", level="warning"),
            )

        before_ids = set(self._get_exams_map().keys())
        effective_subject = (subject_override or "").strip() or ws["name"]
        save_res = self._exam_saver(
            file_paths=file_paths,
            subject=effective_subject,
            teacher=(teacher or "").strip(),
            year=(year or "").strip(),
            exam_type=(exam_type or "期中考").strip(),
        )
        if not save_res.get("success"):
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(
                    save_res.get("message") or "考卷上傳失敗。", level="warning"
                ),
            )

        after_map = self._get_exams_map()
        new_exam_ids = [eid for eid in after_map.keys() if eid not in before_ids]
        linked_cnt = 0
        for eid in new_exam_ids:
            try:
                self.workspace_service.add_exam_to_workspace(workspace_id, eid)
                linked_cnt += 1
            except WorkspaceServiceError:
                pass
        return self.build_page_view(
            selected_workspace_id=workspace_id,
            notice_html=_render_notice_html(
                f"已上傳 {save_res.get('saved_count', linked_cnt)} 份考卷並關聯至「{ws['name']}」工作區。",
                level="success",
            ),
        )

    # ==================== 工作區 AI 對話操作 ====================

    def ask_in_workspace(
        self,
        workspace_id: Optional[str],
        question: str,
        *,
        mode: str = "hybrid_tutor",
        selected_conv_id: Optional[str] = None,
        start_new_conversation: bool = True,
    ) -> Dict[str, Any]:
        """在目前課程工作區中建立新對話或延續既有對話（嚴格套用工作區教材白名單隔離與平台 AI 設定）"""
        if not workspace_id:
            return self.build_page_view(
                notice_html=_render_notice_html("請先選取或建立課程工作區再開始 AI 學習對話。", level="warning")
            )
        ws = self.workspace_service.get_workspace(workspace_id, include_deleted=False)
        if ws is None:
            return self.build_page_view(
                notice_html=_render_notice_html("找不到目標課程工作區。", level="warning")
            )
        clean_q = (question or "").strip()
        if not clean_q:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                selected_conv_id=selected_conv_id,
                notice_html=_render_notice_html("請輸入您想學習或提問的內容。", level="warning"),
            )

        try:
            if not start_new_conversation and selected_conv_id:
                existing = self.conversation_service.get_conversation(selected_conv_id)
                if (
                    existing is not None
                    and existing["conversation"].get("workspace_id") == workspace_id
                    and existing["conversation"].get("status") == "active"
                ):
                    res = self.conversation_service.ask_followup(
                        conversation_id=selected_conv_id,
                        question=clean_q,
                        mode=mode,
                        ai_source="platform",
                        qa_service=self._qa_service,
                    )
                    target_cid = selected_conv_id
                else:
                    res = self.conversation_service.ask_new_question(
                        question=clean_q,
                        subject=ws["name"],
                        mode=mode,
                        ai_source="platform",
                        workspace_id=workspace_id,
                        qa_service=self._qa_service,
                    )
                    target_cid = res["conversation"]["conversation_id"]
            else:
                res = self.conversation_service.ask_new_question(
                    question=clean_q,
                    subject=ws["name"],
                    mode=mode,
                    ai_source="platform",
                    workspace_id=workspace_id,
                    qa_service=self._qa_service,
                )
                target_cid = res["conversation"]["conversation_id"]
        except ConversationServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                selected_conv_id=selected_conv_id,
                notice_html=_render_notice_html(f"AI 對話請求失敗：{exc}", level="warning"),
            )

        if res.get("status") == "failed":
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                selected_conv_id=target_cid,
                notice_html=_render_notice_html(
                    res.get("error") or "AI 回覆暫時無法完成，請稍後重試。", level="warning"
                ),
            )
        return self.build_page_view(
            selected_workspace_id=workspace_id,
            selected_conv_id=target_cid,
            notice_html=_render_notice_html(
                f"已於「{ws['name']}」工作區完成 AI 對話回覆（僅檢索本工作區允許教材）。",
                level="success",
            ),
        )

    def move_global_conversation_in(
        self, workspace_id: Optional[str], conversation_id: Optional[str]
    ) -> Dict[str, Any]:
        if not workspace_id or not conversation_id:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html("請先選擇要歸入本課程工作區的全域對話。", level="warning"),
            )
        try:
            self.conversation_service.move_conversation_to_workspace(conversation_id, workspace_id)
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                selected_conv_id=conversation_id,
                notice_html=_render_notice_html("已將該對話歸類至目前課程工作區。", level="success"),
            )
        except ConversationServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"歸類對話失敗：{exc}", level="warning"),
            )

    def detach_conversation_to_global(
        self, workspace_id: Optional[str], conversation_id: Optional[str]
    ) -> Dict[str, Any]:
        if not workspace_id or not conversation_id:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html("請先選擇要移回全域清單的對話。", level="warning"),
            )
        try:
            self.conversation_service.move_conversation_to_workspace(conversation_id, None)
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                selected_conv_id=None,
                notice_html=_render_notice_html(
                    "已將該對話移回全域對話清單（對話內容完整保留）。", level="info"
                ),
            )
        except ConversationServiceError as exc:
            return self.build_page_view(
                selected_workspace_id=workspace_id,
                notice_html=_render_notice_html(f"移出對話失敗：{exc}", level="warning"),
            )


def render_courses_page(
    *,
    app_blocks: Optional[gr.Blocks] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_enter_token: Optional[gr.State] = None,
    page_name: str = "我的課程",
    controller: Optional[CoursesWorkspaceController] = None,
    diagnosis_scope_state: Optional[gr.State] = None,
    study_plan_scope_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
    guest_data_saved_token: Optional[gr.State] = None,
):
    """渲染「我的課程與 Learning Workspace」頁面"""
    ctrl = controller if controller is not None else CoursesWorkspaceController()
    ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)
    local_saved_tok = guest_data_saved_token if guest_data_saved_token is not None else gr.State(value=0)
    # 建構期不讀取全域課程與考卷資料，改由 page_enter_token 依當前身分載入
    init_view = {
        "active_workspace_id": None,
        "overview_summary_html": CoursesWorkspaceController._render_overview_summary_html([], 0, 0),
        "notice_html": "<div style='padding: 12px; color: #64748B;'>尚未建立任何課程或學習資料夾，請先建立新課程。</div>",
        "course_rows": [],
        "course_choices": [],
        "workspace_header_html": "<div style='padding: 12px; color: #94A3B8;'>請先選擇或建立一個課程／Workspace。</div>",
        "edit_name": "",
        "edit_desc": "",
        "has_active_workspace": False,
        "ws_material_rows": [],
        "available_material_add_choices": [],
        "ws_material_remove_choices": [],
        "ws_exam_rows": [],
        "available_exam_add_choices": [],
        "ws_exam_remove_choices": [],
        "ws_conv_rows": [],
        "ws_conv_choices": [],
        "selected_conv_id": None,
        "ws_conv_detail_html": "<div style='padding: 16px; color: #94A3B8;'>尚未選取對話紀錄。</div>",
        "available_global_conv_choices": [],
        "ws_practice_html": "<div style='padding: 16px; color: #94A3B8;'>尚未產生課程練習紀錄。</div>",
    }

    with gr.Column(visible=False, elem_classes=["page-container", "sf-courses-page"]) as page_container:
        active_ws_state = gr.State(value=init_view["active_workspace_id"])
        pending_del_state = gr.State(value=None)

        gr.HTML("""
        <div style="margin-bottom: 14px;">
            <h2 style="font-size: 22px; font-weight: 700; color: #0F172A; margin: 0 0 4px 0;">我的課程與學習工作區</h2>
            <p style="font-size: 13px; color: #64748B; margin: 0;">
                依學校課程或自主學習主題（如：統計學、Python 自學、英文）建立獨立 Learning Workspace，集中管理教材、考卷、AI 學習對話與練習紀錄。
            </p>
        </div>
        """)

        overview_summary_html = gr.HTML(value=init_view["overview_summary_html"])
        notice_html = gr.HTML(value=init_view["notice_html"])

        # ==================== 區塊一：我的課程列表與快速建立 ====================
        with gr.Row():
            with gr.Column(scale=3):
                courses_table = gr.Dataframe(
                    headers=["課程／學習項目", "說明", "教材", "考卷", "AI 對話", "練習次數", "最近更新"],
                    value=init_view["course_rows"],
                    interactive=False,
                    wrap=True,
                    label="我的課程清單",
                )
            with gr.Column(scale=2):
                with gr.Group():
                    gr.Markdown("#### 建立新課程／學習項目")
                    new_course_name = gr.Textbox(
                        label="課程或學習主題名稱（必填）",
                        placeholder="例如：統計學、Python 自學、多益英文、機器學習筆記",
                    )
                    new_course_desc = gr.Textbox(
                        label="學習說明或目標（選填，不須填寫學校或學期）",
                        placeholder="例如：期中考重點整理與自主練習",
                        lines=2,
                    )
                    create_course_btn = gr.Button("建立課程並進入工作區", variant="primary")

        # ==================== 區塊二：課程工作區切換與管理 ====================
        with gr.Row():
            ws_selector_dd = gr.Dropdown(
                label="目前開啟的課程工作區（可隨時切換不同課程）",
                choices=init_view["course_choices"],
                value=init_view["active_workspace_id"],
                interactive=True,
                scale=4,
            )
            refresh_ws_btn = gr.Button("重新整理", variant="secondary", scale=1)

        ws_header_html = gr.HTML(value=init_view["workspace_header_html"])

        with gr.Accordion("管理此課程資訊（修改名稱／說明、刪除課程）", open=False):
            with gr.Row():
                edit_name_input = gr.Textbox(
                    label="課程名稱",
                    value=init_view["edit_name"],
                    interactive=init_view["has_active_workspace"],
                    scale=2,
                )
                edit_desc_input = gr.Textbox(
                    label="課程說明（選填）",
                    value=init_view["edit_desc"],
                    interactive=init_view["has_active_workspace"],
                    scale=3,
                )
            with gr.Row():
                save_edit_btn = gr.Button(
                    "儲存修改",
                    variant="primary",
                    interactive=init_view["has_active_workspace"],
                    scale=1,
                )
                request_del_btn = gr.Button(
                    "刪除此課程工作區",
                    variant="stop",
                    interactive=init_view["has_active_workspace"],
                    scale=1,
                )
            del_confirm_html = gr.HTML(value="")
            with gr.Row(visible=False) as del_confirm_row:
                confirm_del_btn = gr.Button("確認刪除（保留所有教材、考卷與對話）", variant="stop")
                cancel_del_btn = gr.Button("取消", variant="secondary")

        # ==================== 區塊三：工作區內容（嚴格依目前課程隔離） ====================
        with gr.Tabs():
            # Tab 1: 教材
            with gr.Tab("課程教材"):
                ws_materials_table = gr.Dataframe(
                    headers=["檔名", "科目", "格式", "頁數／段落", "解析狀態"],
                    value=init_view["ws_material_rows"],
                    interactive=False,
                    wrap=True,
                    label="本課程工作區已關聯教材（與其他課程嚴格隔離）",
                )
                with gr.Row():
                    add_mat_dd = gr.Dropdown(
                        label="從既有教材庫加入本工作區（引用制，不複製檔案）",
                        choices=init_view["available_material_add_choices"],
                        value=None,
                        interactive=init_view["has_active_workspace"],
                        scale=3,
                    )
                    add_mat_btn = gr.Button(
                        "加入工作區",
                        variant="primary",
                        interactive=init_view["has_active_workspace"],
                        scale=1,
                    )
                with gr.Row():
                    rem_mat_dd = gr.Dropdown(
                        label="從本工作區移除教材關聯（不刪除原始教材）",
                        choices=init_view["ws_material_remove_choices"],
                        value=None,
                        interactive=init_view["has_active_workspace"],
                        scale=3,
                    )
                    rem_mat_btn = gr.Button(
                        "移出工作區",
                        variant="secondary",
                        interactive=init_view["has_active_workspace"],
                        scale=1,
                    )
                with gr.Accordion("快速上傳新教材並自動加入本工作區（PDF / DOCX）", open=False):
                    ws_mat_upload_file = gr.File(
                        label="選擇教材檔案（.pdf / .docx）",
                        file_types=[".pdf", ".docx"],
                        type="filepath",
                    )
                    with gr.Row():
                        ws_mat_subject_in = gr.Textbox(
                            label="科目標籤（留空自動使用本課程名稱）",
                            placeholder="選填",
                        )
                        ws_mat_chapter_in = gr.Textbox(
                            label="章節備註（選填）",
                            placeholder="例如：Ch3 條件機率",
                        )
                    ws_mat_upload_btn = gr.Button(
                        "上傳並加入本課程工作區",
                        variant="primary",
                        interactive=init_view["has_active_workspace"],
                    )

            # Tab 2: 考卷
            with gr.Tab("課程考卷"):
                ws_exams_table = gr.Dataframe(
                    headers=["檔名", "科目", "教師", "學年度", "類型", "已辨識題數"],
                    value=init_view["ws_exam_rows"],
                    interactive=False,
                    wrap=True,
                    label="本課程工作區已關聯考卷（與其他課程嚴格隔離）",
                )
                with gr.Row():
                    add_exam_dd = gr.Dropdown(
                        label="從既有考卷庫加入本工作區（引用制）",
                        choices=init_view["available_exam_add_choices"],
                        value=None,
                        interactive=init_view["has_active_workspace"],
                        scale=3,
                    )
                    add_exam_btn = gr.Button(
                        "加入工作區",
                        variant="primary",
                        interactive=init_view["has_active_workspace"],
                        scale=1,
                    )
                with gr.Row():
                    rem_exam_dd = gr.Dropdown(
                        label="從本工作區移除考卷關聯（不刪除原始考卷）",
                        choices=init_view["ws_exam_remove_choices"],
                        value=None,
                        interactive=init_view["has_active_workspace"],
                        scale=3,
                    )
                    rem_exam_btn = gr.Button(
                        "移出工作區",
                        variant="secondary",
                        interactive=init_view["has_active_workspace"],
                        scale=1,
                    )
                with gr.Accordion("快速上傳考卷並自動加入本工作區（PDF / DOCX）", open=False):
                    ws_exam_upload_files = gr.File(
                        label="選擇考卷檔案（可多選 .pdf / .docx）",
                        file_types=[".pdf", ".docx"],
                        file_count="multiple",
                        type="filepath",
                    )
                    with gr.Row():
                        ws_exam_subject_in = gr.Textbox(
                            label="科目標籤（留空自動使用本課程名稱）",
                            placeholder="選填",
                        )
                        ws_exam_teacher_in = gr.Textbox(label="教師（選填）", placeholder="選填")
                        ws_exam_year_in = gr.Textbox(label="學年度（選填）", placeholder="選填")
                        ws_exam_type_dd = gr.Dropdown(
                            label="考試類型",
                            choices=EXAM_TYPE_CHOICES,
                            value="期中考",
                        )
                    ws_exam_upload_btn = gr.Button(
                        "上傳並加入本課程工作區",
                        variant="primary",
                        interactive=init_view["has_active_workspace"],
                    )

            # Tab 3: AI 學習對話
            with gr.Tab("課程 AI 對話"):
                ws_convs_table = gr.Dataframe(
                    headers=["對話標題", "訊息數", "最近更新", "最新摘要"],
                    value=init_view["ws_conv_rows"],
                    interactive=False,
                    wrap=True,
                    label="歸屬於本課程工作區的 AI 學習對話",
                )
                with gr.Row():
                    ws_conv_dd = gr.Dropdown(
                        label="檢視／追問本課程對話",
                        choices=init_view["ws_conv_choices"],
                        value=init_view["selected_conv_id"],
                        interactive=init_view["has_active_workspace"],
                        scale=3,
                    )
                    detach_conv_btn = gr.Button(
                        "移回全域對話",
                        variant="secondary",
                        interactive=init_view["has_active_workspace"],
                        scale=1,
                    )
                ws_conv_detail_html = gr.HTML(value=init_view["ws_conv_detail_html"])

                with gr.Group():
                    gr.Markdown("#### 在目前課程工作區提問（自動限定檢索本課程教材）")
                    ws_ask_mode_radio = gr.Radio(
                        choices=COURSE_MODE_CHOICES,
                        value="hybrid_tutor",
                        label="教學模式",
                    )
                    ws_ask_input = gr.Textbox(
                        label="輸入問題",
                        placeholder="例如：請用簡單例子解釋這門課的核心概念...",
                        lines=2,
                        interactive=init_view["has_active_workspace"],
                    )
                    with gr.Row():
                        ws_ask_new_btn = gr.Button(
                            "開新課程對話並提問",
                            variant="primary",
                            interactive=init_view["has_active_workspace"],
                        )
                        ws_ask_followup_btn = gr.Button(
                            "在選取對話中繼續追問",
                            variant="secondary",
                            interactive=init_view["has_active_workspace"],
                        )

                with gr.Row():
                    move_global_conv_dd = gr.Dropdown(
                        label="將既有全域 AI 對話歸類至此課程工作區",
                        choices=init_view["available_global_conv_choices"],
                        value=None,
                        interactive=init_view["has_active_workspace"],
                        scale=3,
                    )
                    move_global_conv_btn = gr.Button(
                        "歸類至本課程",
                        variant="secondary",
                        interactive=init_view["has_active_workspace"],
                        scale=1,
                    )

            # Tab 4: 練習與學習進度
            with gr.Tab("練習與學習進度"):
                ws_practice_html = gr.HTML(value=init_view["ws_practice_html"])
                with gr.Row():
                    go_practice_btn = gr.Button("前往「個人化練習」", variant="primary")
                    go_mistakes_btn = gr.Button("前往「錯題管理」", variant="secondary")
                    go_diagnosis_btn = gr.Button("前往「學習診斷」", variant="secondary")
                    go_study_plan_btn = gr.Button("前往「讀書規劃」", variant="secondary")
                    go_ai_tutor_btn = gr.Button("前往「AI 學習助教」", variant="secondary")

        # ==================== 統一輸出打包 ====================
        all_outputs = [
            active_ws_state,
            pending_del_state,
            overview_summary_html,
            notice_html,
            courses_table,
            ws_selector_dd,
            ws_header_html,
            edit_name_input,
            edit_desc_input,
            save_edit_btn,
            request_del_btn,
            del_confirm_html,
            del_confirm_row,
            ws_materials_table,
            add_mat_dd,
            add_mat_btn,
            rem_mat_dd,
            rem_mat_btn,
            ws_mat_upload_btn,
            ws_exams_table,
            add_exam_dd,
            add_exam_btn,
            rem_exam_dd,
            rem_exam_btn,
            ws_exam_upload_btn,
            ws_convs_table,
            ws_conv_dd,
            detach_conv_btn,
            ws_conv_detail_html,
            ws_ask_input,
            ws_ask_new_btn,
            ws_ask_followup_btn,
            move_global_conv_dd,
            move_global_conv_btn,
            ws_practice_html,
        ]

        def _pack(view: Dict[str, Any]):
            has_ws = bool(view["has_active_workspace"])
            has_conv = bool(view["selected_conv_id"])
            return (
                view["active_workspace_id"],
                view["pending_delete_ws_id"],
                view["overview_summary_html"],
                view["notice_html"],
                view["course_rows"],
                gr.update(choices=view["course_choices"], value=view["active_workspace_id"]),
                view["workspace_header_html"],
                gr.update(value=view["edit_name"], interactive=has_ws),
                gr.update(value=view["edit_desc"], interactive=has_ws),
                gr.update(interactive=has_ws),
                gr.update(interactive=has_ws),
                view["delete_confirm_html"],
                gr.update(visible=bool(view["pending_delete_ws_id"])),
                view["ws_material_rows"],
                gr.update(choices=view["available_material_add_choices"], value=None, interactive=has_ws),
                gr.update(interactive=has_ws),
                gr.update(choices=view["ws_material_remove_choices"], value=None, interactive=has_ws),
                gr.update(interactive=has_ws),
                gr.update(interactive=has_ws),
                view["ws_exam_rows"],
                gr.update(choices=view["available_exam_add_choices"], value=None, interactive=has_ws),
                gr.update(interactive=has_ws),
                gr.update(choices=view["ws_exam_remove_choices"], value=None, interactive=has_ws),
                gr.update(interactive=has_ws),
                gr.update(interactive=has_ws),
                view["ws_conv_rows"],
                gr.update(choices=view["ws_conv_choices"], value=view["selected_conv_id"], interactive=has_ws),
                gr.update(interactive=has_ws and has_conv),
                view["ws_conv_detail_html"],
                gr.update(value="", interactive=has_ws),
                gr.update(interactive=has_ws),
                gr.update(interactive=has_ws and has_conv),
                gr.update(choices=view["available_global_conv_choices"], value=None, interactive=has_ws),
                gr.update(interactive=has_ws),
                view["ws_practice_html"],
            )

        # ==================== 事件綁定 ====================
        def on_create_course(name, desc, cur_saved_tok):
            v = ctrl.create_course(name, desc)
            clear_ok = 'data-level="success"' in v.get("notice_html", "")
            tok_upd = ((cur_saved_tok or 0) + 1) if clear_ok else gr.skip()
            return _pack(v) + ("" if clear_ok else name, "" if clear_ok else desc, tok_upd)

        create_course_btn.click(
            fn=on_create_course,
            inputs=[new_course_name, new_course_desc, local_saved_tok],
            outputs=all_outputs + [new_course_name, new_course_desc, local_saved_tok],
        )

        ws_selector_dd.input(
            fn=lambda wid: _pack(ctrl.build_page_view(selected_workspace_id=wid)),
            inputs=[ws_selector_dd],
            outputs=all_outputs,
        )

        refresh_ws_btn.click(
            fn=lambda wid: _pack(ctrl.build_page_view(selected_workspace_id=wid)),
            inputs=[active_ws_state],
            outputs=all_outputs,
        )

        save_edit_btn.click(
            fn=lambda wid, n, d: _pack(ctrl.update_course(wid, n, d)),
            inputs=[active_ws_state, edit_name_input, edit_desc_input],
            outputs=all_outputs,
        )

        request_del_btn.click(
            fn=lambda wid: _pack(ctrl.request_delete_course(wid)),
            inputs=[active_ws_state],
            outputs=all_outputs,
        )
        confirm_del_btn.click(
            fn=lambda wid: _pack(ctrl.confirm_delete_course(wid)),
            inputs=[pending_del_state],
            outputs=all_outputs,
        )
        cancel_del_btn.click(
            fn=lambda wid: _pack(ctrl.cancel_delete_course(wid)),
            inputs=[active_ws_state],
            outputs=all_outputs,
        )

        # 教材事件
        add_mat_btn.click(
            fn=lambda wid, mid: _pack(ctrl.add_existing_material(wid, mid)),
            inputs=[active_ws_state, add_mat_dd],
            outputs=all_outputs,
        )
        rem_mat_btn.click(
            fn=lambda wid, mid: _pack(ctrl.remove_material(wid, mid)),
            inputs=[active_ws_state, rem_mat_dd],
            outputs=all_outputs,
        )
        def _on_ws_mat_upload(wid, f, s, c, cur_saved_tok):
            v = ctrl.upload_and_link_material(wid, f, s, c)
            ok = 'data-level="success"' in str(v.get("notice_html") or "")
            tok_upd = ((cur_saved_tok or 0) + 1) if ok else gr.skip()
            return _pack(v) + (None, "", "", tok_upd)

        ws_mat_upload_btn.click(
            fn=_on_ws_mat_upload,
            inputs=[active_ws_state, ws_mat_upload_file, ws_mat_subject_in, ws_mat_chapter_in, local_saved_tok],
            outputs=all_outputs + [ws_mat_upload_file, ws_mat_subject_in, ws_mat_chapter_in, local_saved_tok],
        )

        # 考卷事件
        add_exam_btn.click(
            fn=lambda wid, eid: _pack(ctrl.add_existing_exam(wid, eid)),
            inputs=[active_ws_state, add_exam_dd],
            outputs=all_outputs,
        )
        rem_exam_btn.click(
            fn=lambda wid, eid: _pack(ctrl.remove_exam(wid, eid)),
            inputs=[active_ws_state, rem_exam_dd],
            outputs=all_outputs,
        )
        def _on_ws_exam_upload(wid, fs, s, t, y, et, cur_saved_tok):
            v = ctrl.upload_and_link_exam(wid, fs, s, t, y, et)
            ok = 'data-level="success"' in str(v.get("notice_html") or "")
            tok_upd = ((cur_saved_tok or 0) + 1) if ok else gr.skip()
            return _pack(v) + (None, "", "", "", tok_upd)

        ws_exam_upload_btn.click(
            fn=_on_ws_exam_upload,
            inputs=[
                active_ws_state,
                ws_exam_upload_files,
                ws_exam_subject_in,
                ws_exam_teacher_in,
                ws_exam_year_in,
                ws_exam_type_dd,
                local_saved_tok,
            ],
            outputs=all_outputs + [ws_exam_upload_files, ws_exam_subject_in, ws_exam_teacher_in, ws_exam_year_in, local_saved_tok],
        )

        # AI 對話事件
        ws_conv_dd.input(
            fn=lambda wid, cid: _pack(ctrl.build_page_view(selected_workspace_id=wid, selected_conv_id=cid)),
            inputs=[active_ws_state, ws_conv_dd],
            outputs=all_outputs,
        )
        ws_ask_new_btn.click(
            fn=lambda wid, q, m, cid: _pack(
                ctrl.ask_in_workspace(wid, q, mode=m, selected_conv_id=cid, start_new_conversation=True)
            ),
            inputs=[active_ws_state, ws_ask_input, ws_ask_mode_radio, ws_conv_dd],
            outputs=all_outputs,
        )
        ws_ask_followup_btn.click(
            fn=lambda wid, q, m, cid: _pack(
                ctrl.ask_in_workspace(wid, q, mode=m, selected_conv_id=cid, start_new_conversation=False)
            ),
            inputs=[active_ws_state, ws_ask_input, ws_ask_mode_radio, ws_conv_dd],
            outputs=all_outputs,
        )
        move_global_conv_btn.click(
            fn=lambda wid, cid: _pack(ctrl.move_global_conversation_in(wid, cid)),
            inputs=[active_ws_state, move_global_conv_dd],
            outputs=all_outputs,
        )
        detach_conv_btn.click(
            fn=lambda wid, cid: _pack(ctrl.detach_conversation_to_global(wid, cid)),
            inputs=[active_ws_state, ws_conv_dd],
            outputs=all_outputs,
        )

        # 跨頁導覽捷徑
        if nav_radio is not None:
            go_practice_btn.click(fn=lambda: gr.update(value="個人化練習"), outputs=[nav_radio])
            go_mistakes_btn.click(fn=lambda: gr.update(value="錯題管理"), outputs=[nav_radio])
            go_ai_tutor_btn.click(fn=lambda: gr.update(value="AI 學習助教"), outputs=[nav_radio])
            if diagnosis_scope_state is not None:
                go_diagnosis_btn.click(
                    fn=lambda wid: wid,
                    inputs=[active_ws_state],
                    outputs=[diagnosis_scope_state],
                ).then(
                    fn=lambda: gr.update(value="學習診斷"),
                    outputs=[nav_radio],
                )
            else:
                go_diagnosis_btn.click(fn=lambda: gr.update(value="學習診斷"), outputs=[nav_radio])
            if study_plan_scope_state is not None:
                go_study_plan_btn.click(
                    fn=lambda wid: wid,
                    inputs=[active_ws_state],
                    outputs=[study_plan_scope_state],
                ).then(
                    fn=lambda: gr.update(value="讀書規劃"),
                    outputs=[nav_radio],
                )
            else:
                go_study_plan_btn.click(fn=lambda: gr.update(value="讀書規劃"), outputs=[nav_radio])

        # 切入「我的課程」頁面時自動刷新最新資料（由 app.py 單一路由分派器透過 page_enter_token 觸發）
        def _refresh_for_identity(wid, ident):
            from src.data.user_storage_context import user_storage_scopes
            if ident is not None:
                ws_svc, _ = ctrl.resolve_workspace_context(ident)
                ctrl.workspace_service = ws_svc
            with user_storage_scopes(ident):
                return _pack(ctrl.build_page_view(selected_workspace_id=wid))

        if page_enter_token is not None:
            page_enter_token.change(
                fn=_refresh_for_identity,
                inputs=[active_ws_state, ident_state],
                outputs=all_outputs,
                show_progress="hidden",
            )

        if app_blocks is not None and page_enter_token is None:
            app_blocks.load(
                fn=_refresh_for_identity,
                inputs=[active_ws_state, ident_state],
                outputs=all_outputs,
                show_progress="hidden",
            )

    return page_container
