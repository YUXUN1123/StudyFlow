# src/ui/pages/taxonomy_panel.py
"""StudyFlow — 彈性科目分類管理、AI 分類建議審核與舊資料整併確認面板（Phase B — Step B2-5）

核心設計原則：
1. 100% 沿用既有 TaxonomyService、TaxonomyAISuggester 與 WorkspaceService，絕不直接讀寫 JSON。
2. 完整支援三種科目級分類深度：
   - simple（簡易模式，預設）：僅建立科目，不強迫章節與核心概念。
   - chapter（章節模式）：科目 → 章節，不強迫概念。
   - full（完整模式）：科目 → 章節 → 核心概念（並允許未分章概念 chapter_id=None）。
3. 嚴格維持全域與各學習資料夾（Workspace）隔離，絕不跨 Workspace 顯示、建議或整併。
4. AI 分類建議一律採「產生待審核建議 → 呈現來源證據（教材 ID／頁碼／原文片段）→ 使用者明確確認或拒絕」，
   絕不繞過使用者直接改寫正式分類。
5. 舊資料整併採「唯讀掃描 → 預覽確認 → 顯式套用」，絕不自動大量遷移或破壞既有資料檔。
"""

import html
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr

from src.data.exam_service import ExamService
from src.data.material_service import MaterialService
from src.data.taxonomy_ai_suggester import TaxonomyAISuggester
from src.data.taxonomy_models import VALID_TAXONOMY_DEPTHS
from src.data.taxonomy_service import (
    TaxonomyConflictError,
    TaxonomyNotFoundError,
    TaxonomyService,
    TaxonomyServiceError,
    TaxonomyValidationError,
)
from src.data.workspace_service import WorkspaceService


TAX_SCOPE_GLOBAL_VALUE = "__GLOBAL__"
TAX_SCOPE_GLOBAL_LABEL = "全域科目空間"
TAX_NONE_VALUE = "__NONE__"

DEPTH_LABELS: Dict[str, str] = {
    "simple": "簡易模式（僅科目，預設）",
    "chapter": "章節模式（科目 → 章節）",
    "full": "完整模式（科目 → 章節 → 核心概念）",
}
DEPTH_SHORT_LABELS: Dict[str, str] = {
    "simple": "簡易",
    "chapter": "章節",
    "full": "完整",
}
DEPTH_CHOICES: List[Tuple[str, str]] = [
    (DEPTH_LABELS[d], d) for d in VALID_TAXONOMY_DEPTHS
]


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _render_notice_html(message: str, level: str = "info") -> str:
    if not message:
        return ""
    palette = {
        "info": ("#1E40AF", "#EFF6FF", "#BFDBFE"),
        "success": ("#166534", "#F0FDF4", "#86EFAC"),
        "warning": ("#92400E", "#FFFBEB", "#FCD34D"),
        "error": ("#991B1B", "#FEF2F2", "#FCA5A5"),
    }
    fg, bg, bd = palette.get(level, palette["info"])
    return (
        f'<div class="sf-tax-notice" data-level="{_esc(level)}" '
        f'style="padding:9px 13px; border-radius:8px; border:1px solid {bd}; '
        f'background:{bg}; color:{fg}; font-size:12.5px; line-height:1.5; margin:6px 0;">'
        f"{_esc(message)}</div>"
    )


def format_depth_badge_html(depth: Optional[str]) -> str:
    """渲染簡潔的科目分類深度徽章（可供多個頁面共用）"""
    d = str(depth or "simple").strip().lower()
    if d not in DEPTH_SHORT_LABELS:
        d = "simple"
    styles = {
        "simple": ("#475569", "#F1F5F9", "#CBD5E1"),
        "chapter": ("#1D4ED8", "#EFF6FF", "#BFDBFE"),
        "full": ("#047857", "#ECFDF5", "#A7F3D0"),
    }
    fg, bg, bd = styles[d]
    return (
        f'<span class="sf-tax-depth-badge" data-depth="{_esc(d)}" '
        f'style="display:inline-block; padding:2px 8px; border-radius:999px; font-size:11.5px; '
        f'font-weight:600; color:{fg}; background:{bg}; border:1px solid {bd};">'
        f"分類深度：{DEPTH_SHORT_LABELS[d]}</span>"
    )


class TaxonomyManagementController:
    """彈性科目分類管理、AI 分類建議審核與舊資料整併確認控制器（純 Python，便於完整單元測試）"""

    def __init__(
        self,
        *,
        taxonomy_service: Optional[TaxonomyService] = None,
        workspace_service: Optional[WorkspaceService] = None,
        ai_suggester: Optional[TaxonomyAISuggester] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        exams_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    ) -> None:
        self.workspace_service = (
            workspace_service if workspace_service is not None else WorkspaceService()
        )
        self.taxonomy_service = (
            taxonomy_service
            if taxonomy_service is not None
            else TaxonomyService(
                workspace_validator=self.workspace_service.is_active_workspace
            )
        )
        self._materials_loader = (
            materials_loader if materials_loader is not None else MaterialService.get_all_materials
        )
        self._exams_loader = (
            exams_loader if exams_loader is not None else ExamService.get_all_exams
        )
        def _lookup_mat(mid: str) -> Optional[Dict[str, Any]]:
            for m in (self._materials_loader() or []):
                if isinstance(m, dict) and str(m.get("material_id") or "").strip() == str(mid or "").strip():
                    return m
            return None

        def _lookup_exam(eid: str) -> Optional[Dict[str, Any]]:
            for e in (self._exams_loader() or []):
                if isinstance(e, dict) and str(e.get("id") or "").strip() == str(eid or "").strip():
                    return e
            return None

        self.ai_suggester = (
            ai_suggester
            if ai_suggester is not None
            else TaxonomyAISuggester(
                taxonomy_service=self.taxonomy_service,
                workspace_service=self.workspace_service,
                material_lookup=_lookup_mat,
                exam_lookup=_lookup_exam,
            )
        )

    @staticmethod
    def parse_scope_workspace_id(scope_value: Optional[str]) -> Optional[str]:
        val = str(scope_value or TAX_SCOPE_GLOBAL_VALUE).strip()
        if not val or val == TAX_SCOPE_GLOBAL_VALUE:
            return None
        return val

    def get_scope_choices(self) -> List[Tuple[str, str]]:
        choices: List[Tuple[str, str]] = [(TAX_SCOPE_GLOBAL_LABEL, TAX_SCOPE_GLOBAL_VALUE)]
        try:
            for ws in self.workspace_service.list_workspaces(
                include_deleted=False, include_archived=False
            ):
                wid = str(ws.get("workspace_id") or "").strip()
                wname = str(ws.get("name") or "").strip()
                if wid and wname:
                    choices.append((f"學習資料夾：{wname}", wid))
        except Exception:
            pass
        return choices

    def _get_scoped_materials(self, workspace_id: Optional[str]) -> List[Dict[str, Any]]:
        all_mats = [m for m in (self._materials_loader() or []) if isinstance(m, dict)]
        if workspace_id is None:
            return all_mats
        try:
            allowed = set(self.workspace_service.resolve_allowed_material_ids(workspace_id))
        except Exception:
            allowed = set()
        return [m for m in all_mats if str(m.get("material_id") or "").strip() in allowed]

    def _get_scoped_exams(self, workspace_id: Optional[str]) -> List[Dict[str, Any]]:
        all_exams = [e for e in (self._exams_loader() or []) if isinstance(e, dict)]
        if workspace_id is None:
            return all_exams
        try:
            allowed = set(self.workspace_service.resolve_allowed_exam_ids(workspace_id))
        except Exception:
            allowed = set()
        return [e for e in all_exams if str(e.get("id") or "").strip() in allowed]

    # ==================== 1. 分類樹狀態檢視 ====================

    def build_panel_view(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        selected_subject_id: Optional[str] = None,
        selected_suggestion_id: Optional[str] = None,
        notice_html: str = "",
        suggestion_notice_html: str = "",
        consolidation_preview_html: str = "",
    ) -> Dict[str, Any]:
        ws_id = self.parse_scope_workspace_id(scope_value)
        scope_choices = self.get_scope_choices()
        subjects = self.taxonomy_service.list_subjects(
            workspace_id=ws_id,
            global_only=(ws_id is None),
            include_archived=False,
            include_deleted=False,
        )

        subject_choices: List[Tuple[str, str]] = []
        valid_sids = set()
        for s in subjects:
            sid = s["subject_id"]
            valid_sids.add(sid)
            d_short = DEPTH_SHORT_LABELS.get(s.get("taxonomy_depth", "simple"), "簡易")
            lbl = f"{s['name']}（{d_short} · {s.get('chapter_count', 0)}章 / {s.get('concept_count', 0)}概念）"
            subject_choices.append((lbl, sid))

        eff_sid = (
            selected_subject_id
            if (selected_subject_id and selected_subject_id in valid_sids)
            else (subjects[0]["subject_id"] if subjects else None)
        )

        selected_depth = "simple"
        selected_subject_name = ""
        chapters: List[Dict[str, Any]] = []
        concepts: List[Dict[str, Any]] = []
        if eff_sid:
            bundle = self.taxonomy_service.get_subject_bundle(eff_sid)
            if bundle and isinstance(bundle.get("subject"), dict):
                selected_depth = str(bundle["subject"].get("taxonomy_depth") or "simple")
                selected_subject_name = str(bundle["subject"].get("name") or "")
                chapters = [c for c in (bundle.get("chapters") or []) if c.get("status") == "active"]
                concepts = [c for c in (bundle.get("concepts") or []) if c.get("status") == "active"]

        chapter_choices: List[Tuple[str, str]] = [("未分章（不綁定章節）", TAX_NONE_VALUE)]
        chapter_delete_choices: List[Tuple[str, str]] = []
        ch_name_map: Dict[str, str] = {}
        for ch in chapters:
            cid = ch["chapter_id"]
            cname = ch["name"]
            ch_name_map[cid] = cname
            chapter_choices.append((cname, cid))
            chapter_delete_choices.append((cname, cid))

        concept_delete_choices: List[Tuple[str, str]] = []
        for co in concepts:
            c_ch = ch_name_map.get(co.get("chapter_id") or "", "未分章")
            concept_delete_choices.append((f"{co['name']}（{c_ch}）", co["concept_id"]))

        # 依深度決定章節／概念管理區是否展開顯示（絕不強迫 simple 建立章節或 chapter 建立概念）
        show_chapters_section = bool(eff_sid and selected_depth in ("chapter", "full"))
        show_concepts_section = bool(eff_sid and selected_depth == "full")

        overview_html = self._render_taxonomy_overview_html(
            subjects=subjects,
            selected_subject_id=eff_sid,
            selected_depth=selected_depth,
            chapters=chapters,
            concepts=concepts,
            ch_name_map=ch_name_map,
        )

        # 範圍內教材清單（供觸發 AI 分類建議）
        scoped_mats = self._get_scoped_materials(ws_id)
        material_choices: List[Tuple[str, str]] = []
        for m in scoped_mats:
            mid = str(m.get("material_id") or "").strip()
            if not mid:
                continue
            title = str(m.get("title") or m.get("original_filename") or mid).strip()
            subj = str(m.get("subject") or "未標註科目").strip()
            material_choices.append((f"[{subj}] {title}", mid))

        # 待審核 AI 分類建議清單（嚴格限於目前範圍）
        pending_suggestions = self.taxonomy_service.list_suggestions(
            workspace_id=ws_id,
            global_only=(ws_id is None),
            status="pending",
        )
        suggestion_choices: List[Tuple[str, str]] = []
        valid_sug_ids = set()
        for sg in pending_suggestions:
            sg_id = sg["suggestion_id"]
            valid_sug_ids.add(sg_id)
            s_name = sg.get("proposed_subject_name") or "未指定科目"
            ch_cnt = len(sg.get("proposed_chapters") or [])
            co_cnt = len(sg.get("proposed_concepts") or [])
            conf_val = sg.get("overall_confidence")
            conf_txt = f"{float(conf_val):.0%}" if isinstance(conf_val, (int, float)) else "—"
            suggestion_choices.append(
                (f"[{sg.get('target_type', 'material')}] {s_name}（{ch_cnt}章 / {co_cnt}概念 · 信心：{conf_txt}）", sg_id)
            )

        eff_sug_id = (
            selected_suggestion_id
            if (selected_suggestion_id and selected_suggestion_id in valid_sug_ids)
            else (pending_suggestions[0]["suggestion_id"] if pending_suggestions else None)
        )
        selected_sug = (
            self.taxonomy_service.get_suggestion(eff_sug_id)
            if eff_sug_id
            else None
        )
        suggestion_detail_html = self._render_suggestion_detail_html(
            selected_sug, pending_count=len(pending_suggestions)
        )
        def _extract_names(items: Any) -> List[str]:
            out: List[str] = []
            for it in (items or []):
                if isinstance(it, dict):
                    n = str(it.get("name") or "").strip()
                else:
                    n = str(it or "").strip()
                if n and n not in out:
                    out.append(n)
            return out

        override_subject_default = (
            str(selected_sug.get("proposed_subject_name") or "") if selected_sug else ""
        )
        override_chapters_default = (
            ", ".join(_extract_names(selected_sug.get("proposed_chapters"))) if selected_sug else ""
        )
        override_concepts_default = (
            ", ".join(_extract_names(selected_sug.get("proposed_concepts"))) if selected_sug else ""
        )

        # 舊資料待整併候選名稱掃描（僅唯讀收集目前範圍內之科目名稱）
        legacy_preview = self.preview_legacy_consolidation(scope_value=scope_value)
        legacy_name_choices = sorted({
            nm
            for grp in (legacy_preview.get("groups") or [])
            for nm in (grp.get("variants") or [])
        } | set(legacy_preview.get("unregistered_names") or []))

        return {
            "scope_value": ws_id if ws_id is not None else TAX_SCOPE_GLOBAL_VALUE,
            "scope_choices": scope_choices,
            "subject_choices": subject_choices,
            "selected_subject_id": eff_sid,
            "selected_subject_name": selected_subject_name,
            "selected_depth": selected_depth,
            "show_chapters_section": show_chapters_section,
            "show_concepts_section": show_concepts_section,
            "chapter_choices": chapter_choices,
            "chapter_delete_choices": chapter_delete_choices,
            "concept_delete_choices": concept_delete_choices,
            "overview_html": overview_html,
            "notice_html": notice_html,
            "material_choices": material_choices,
            "pending_suggestions_count": len(pending_suggestions),
            "suggestion_choices": suggestion_choices,
            "selected_suggestion_id": eff_sug_id,
            "suggestion_detail_html": suggestion_detail_html,
            "suggestion_notice_html": suggestion_notice_html,
            "override_subject_default": override_subject_default,
            "override_chapters_default": override_chapters_default,
            "override_concepts_default": override_concepts_default,
            "legacy_preview": legacy_preview,
            "legacy_name_choices": legacy_name_choices,
            "consolidation_preview_html": (
                consolidation_preview_html or self._render_consolidation_preview_html(legacy_preview)
            ),
        }

    # ==================== 2. 分類 CRUD 操作 ====================

    def create_subject(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        name: str,
        taxonomy_depth: str = "simple",
        aliases_text: str = "",
    ) -> Dict[str, Any]:
        ws_id = self.parse_scope_workspace_id(scope_value)
        aliases = [a.strip() for a in str(aliases_text or "").replace("，", ",").split(",") if a.strip()]
        try:
            res = self.taxonomy_service.create_subject(
                name=name,
                workspace_id=ws_id,
                taxonomy_depth=taxonomy_depth,
                aliases=aliases,
            )
            sid = res["subject"]["subject_id"]
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=sid,
                notice_html=_render_notice_html(
                    f"已建立科目「{res['subject']['name']}」（深度：{DEPTH_SHORT_LABELS.get(taxonomy_depth, taxonomy_depth)}）。",
                    "success",
                ),
            )
        except (TaxonomyServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                notice_html=_render_notice_html(f"建立科目失敗：{exc}", "error"),
            )

    def change_subject_depth(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        subject_id: Optional[str],
        taxonomy_depth: str,
    ) -> Dict[str, Any]:
        if not subject_id:
            return self.build_panel_view(
                scope_value=scope_value,
                notice_html=_render_notice_html("請先選擇要調整深度的科目。", "warning"),
            )
        try:
            res = self.taxonomy_service.set_taxonomy_depth(subject_id, taxonomy_depth)
            subj = res["subject"]
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html(
                    f"已將科目「{subj['name']}」分類深度切換為「{DEPTH_LABELS.get(taxonomy_depth, taxonomy_depth)}」（已保存的既有章節與概念資料不會遺失）。",
                    "success",
                ),
            )
        except (TaxonomyServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html(f"切換分類深度失敗：{exc}", "error"),
            )

    def add_chapter(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        subject_id: Optional[str],
        chapter_name: str,
    ) -> Dict[str, Any]:
        if not subject_id:
            return self.build_panel_view(
                scope_value=scope_value,
                notice_html=_render_notice_html("請先選擇科目再新增章節。", "warning"),
            )
        try:
            res = self.taxonomy_service.create_chapter(subject_id, chapter_name)
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html(f"已新增章節「{res['chapter']['name']}」。", "success"),
            )
        except (TaxonomyServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html(f"新增章節失敗：{exc}", "error"),
            )

    def delete_chapter(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        subject_id: Optional[str],
        chapter_id: Optional[str],
    ) -> Dict[str, Any]:
        if not subject_id or not chapter_id:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html("請先選擇要刪除的章節。", "warning"),
            )
        try:
            self.taxonomy_service.delete_chapter(subject_id, chapter_id, detach_concepts=True)
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html("已刪除章節（其下概念已安全解除章節綁定，不會遺失）。", "success"),
            )
        except (TaxonomyServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html(f"刪除章節失敗：{exc}", "error"),
            )

    def add_concept(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        subject_id: Optional[str],
        concept_name: str,
        chapter_id: Optional[str] = TAX_NONE_VALUE,
    ) -> Dict[str, Any]:
        if not subject_id:
            return self.build_panel_view(
                scope_value=scope_value,
                notice_html=_render_notice_html("請先選擇科目再新增核心概念。", "warning"),
            )
        eff_chid = None if (not chapter_id or chapter_id == TAX_NONE_VALUE) else chapter_id
        try:
            res = self.taxonomy_service.create_concept(
                subject_id, concept_name, chapter_id=eff_chid
            )
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html(f"已新增核心概念「{res['concept']['name']}」。", "success"),
            )
        except (TaxonomyServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html(f"新增概念失敗：{exc}", "error"),
            )

    def delete_concept(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        subject_id: Optional[str],
        concept_id: Optional[str],
    ) -> Dict[str, Any]:
        if not subject_id or not concept_id:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html("請先選擇要刪除的核心概念。", "warning"),
            )
        try:
            self.taxonomy_service.delete_concept(subject_id, concept_id)
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html("已刪除核心概念。", "success"),
            )
        except (TaxonomyServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                notice_html=_render_notice_html(f"刪除概念失敗：{exc}", "error"),
            )

    # ==================== 3. AI 分類建議產生與使用者審核 ====================

    def generate_material_suggestion(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        material_id: Optional[str],
        subject_id: Optional[str] = None,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """從教材產生待審核 AI 分類建議（嚴格通過防幻覺證據閘門，絕不直接寫入正式分類）"""
        ws_id = self.parse_scope_workspace_id(scope_value)
        if not material_id:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                suggestion_notice_html=_render_notice_html("請先選擇一份教材以產生分類建議。", "warning"),
            )
        try:
            res = self.ai_suggester.suggest_for_material(
                material_id,
                workspace_id=ws_id,
                subject_id=subject_id,
                ai_source=ai_source,
                provider=provider,
                model=model,
                personal_key=personal_key,
                persist=True,
            )
            sug = res.get("suggestion")
            status = res.get("status")
            if status in ("suggested", "ok", "pending") and isinstance(sug, dict):
                return self.build_panel_view(
                    scope_value=scope_value,
                    selected_subject_id=subject_id,
                    selected_suggestion_id=sug.get("suggestion_id"),
                    suggestion_notice_html=_render_notice_html(
                        "已產生待審核 AI 分類建議（尚未修改正式分類）。請於下方核對來源證據後決定「接受」或「拒絕」。",
                        "success",
                    ),
                )
            msg = str(res.get("reason") or res.get("message") or "目前證據不足或無新增建議，未建立待審核項目。").strip()
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                suggestion_notice_html=_render_notice_html(msg, "info"),
            )
        except (TaxonomyServiceError, ValueError, RuntimeError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subject_id,
                suggestion_notice_html=_render_notice_html(f"產生 AI 分類建議失敗：{exc}", "error"),
            )

    def review_ai_suggestion(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        suggestion_id: Optional[str],
        decision: str,
        target_subject_id: Optional[str] = None,
        subject_name_override: str = "",
        chapters_override_text: str = "",
        concepts_override_text: str = "",
        resolution_note: str = "",
    ) -> Dict[str, Any]:
        """使用者明確審核待處理 AI 分類建議（accept / modify_and_accept / reject）"""
        if not suggestion_id:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=target_subject_id,
                suggestion_notice_html=_render_notice_html("請先選擇一筆待審核的 AI 分類建議。", "warning"),
            )
        ch_ov = [
            x.strip()
            for x in str(chapters_override_text or "").replace("，", ",").split(",")
            if x.strip()
        ]
        co_ov = [
            x.strip()
            for x in str(concepts_override_text or "").replace("，", ",").split(",")
            if x.strip()
        ]
        dec_map = {
            "accept": "accepted",
            "accepted": "accepted",
            "modify_and_accept": "modified",
            "modified": "modified",
            "reject": "rejected",
            "rejected": "rejected",
        }
        norm_decision = dec_map.get(str(decision or "").strip().lower(), str(decision or "").strip().lower())
        try:
            res = self.taxonomy_service.review_suggestion(
                suggestion_id,
                norm_decision,
                target_subject_id=target_subject_id or None,
                subject_name_override=subject_name_override.strip() or None,
                chapter_names_override=ch_ov if norm_decision == "modified" else None,
                concept_names_override=co_ov if norm_decision == "modified" else None,
                resolution_note=resolution_note,
            )
            action_lbl = {
                "accepted": "已確認接受 AI 建議並套用至正式分類",
                "modified": "已依您的調整確認並套用至正式分類",
                "rejected": "已拒絕此筆 AI 建議（正式分類未受影響）",
            }.get(norm_decision, "已完成審核")
            binding = res.get("binding") if isinstance(res.get("binding"), dict) else {}
            new_sid = binding.get("subject_id") or target_subject_id
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=new_sid,
                suggestion_notice_html=_render_notice_html(action_lbl, "success"),
            )
        except (TaxonomyServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=target_subject_id,
                selected_suggestion_id=suggestion_id,
                suggestion_notice_html=_render_notice_html(f"審核失敗：{exc}", "error"),
            )

    # ==================== 4. 舊資料手動確認整併（預覽後原子套用） ====================

    def preview_legacy_consolidation(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        extra_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """唯讀掃描目前範圍內之既有教材與考題科目名稱，產出整併預覽（零寫入、絕不自動合併）"""
        ws_id = self.parse_scope_workspace_id(scope_value)
        names: List[str] = []
        for m in self._get_scoped_materials(ws_id):
            s = str(m.get("subject") or "").strip()
            if s:
                names.append(s)
        for e in self._get_scoped_exams(ws_id):
            s = str(e.get("subject") or "").strip()
            if s:
                names.append(s)
        for ex_n in (extra_names or []):
            s = str(ex_n or "").strip()
            if s:
                names.append(s)

        preview = self.taxonomy_service.preview_subject_consolidation(
            names, workspace_id=ws_id
        )
        # 補齊尚未登記為正式科目的獨立名稱清單（方便使用者主動建檔或整併）
        existing_subjects = self.taxonomy_service.list_subjects(
            workspace_id=ws_id, global_only=(ws_id is None), include_archived=False, include_deleted=False
        )
        registered_keys = set()
        for s in existing_subjects:
            registered_keys.add(str(s.get("name") or "").strip().lower())
            for al in (s.get("aliases") or []):
                registered_keys.add(str(al or "").strip().lower())
        unregistered = sorted({n for n in names if n.lower() not in registered_keys})
        preview["unregistered_names"] = unregistered
        return preview

    def apply_legacy_consolidation(
        self,
        *,
        scope_value: str = TAX_SCOPE_GLOBAL_VALUE,
        canonical_name: str,
        source_names: List[str],
        target_subject_id: Optional[str] = None,
        taxonomy_depth: str = "simple",
    ) -> Dict[str, Any]:
        """經使用者明確確認後，原子建立／寫入別名以整併舊科目名稱（絕不覆寫歷史教材／考題原檔）"""
        ws_id = self.parse_scope_workspace_id(scope_value)
        clean_sources = [str(x or "").strip() for x in (source_names or []) if str(x or "").strip()]
        clean_canon = str(canonical_name or "").strip()
        if not clean_canon or not clean_sources:
            return self.build_panel_view(
                scope_value=scope_value,
                notice_html=_render_notice_html("請輸入標準科目名稱，並勾選至少一個要整併的舊名稱。", "warning"),
            )
        try:
            res = self.taxonomy_service.apply_subject_consolidation(
                canonical_name=clean_canon,
                source_names=clean_sources,
                workspace_id=ws_id,
                target_subject_id=target_subject_id or None,
                taxonomy_depth=taxonomy_depth,
            )
            subj = res["subject"]
            return self.build_panel_view(
                scope_value=scope_value,
                selected_subject_id=subj["subject_id"],
                notice_html=_render_notice_html(
                    f"已完成手動確認整併：正式科目「{subj['name']}」已收錄別名（{', '.join(subj.get('aliases') or []) or '無額外別名'}），原有教材與考題檔案保持不變。",
                    "success",
                ),
            )
        except (TaxonomyServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                notice_html=_render_notice_html(f"整併失敗：{exc}", "error"),
            )

    # ==================== HTML 渲染輔助 ====================

    @staticmethod
    def _render_taxonomy_overview_html(
        *,
        subjects: List[Dict[str, Any]],
        selected_subject_id: Optional[str],
        selected_depth: str,
        chapters: List[Dict[str, Any]],
        concepts: List[Dict[str, Any]],
        ch_name_map: Dict[str, str],
    ) -> str:
        if not subjects:
            return (
                '<div style="padding:14px; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; font-size:12.5px; color:#64748B;">'
                "此範圍尚未建立正式分類科目。分類完全選填：即使不建立任何章節或概念，仍可正常使用教材、AI 助教、練習、錯題與讀書規劃。"
                "</div>"
            )
        chips: List[str] = []
        for s in subjects:
            is_sel = s["subject_id"] == selected_subject_id
            bd = "#2563EB" if is_sel else "#E2E8F0"
            bg = "#EFF6FF" if is_sel else "#FFFFFF"
            d_short = DEPTH_SHORT_LABELS.get(s.get("taxonomy_depth", "simple"), "簡易")
            aliases = s.get("aliases") or []
            al_txt = f" · 別名：{', '.join(aliases[:3])}" if aliases else ""
            chips.append(
                f'<div style="padding:8px 10px; border:1px solid {bd}; background:{bg}; border-radius:8px; font-size:12px;">'
                f'<strong style="color:#0F172A;">{_esc(s["name"])}</strong> '
                f'<span style="color:#1D4ED8; font-weight:600;">[{_esc(d_short)}]</span>'
                f'<div style="color:#64748B; font-size:11.5px; margin-top:2px;">{s.get("chapter_count", 0)} 章 · {s.get("concept_count", 0)} 概念{_esc(al_txt)}</div>'
                "</div>"
            )

        detail_html = ""
        if selected_subject_id:
            ch_html = (
                "、".join(_esc(c["name"]) for c in chapters)
                if chapters
                else '<span style="color:#94A3B8;">尚無章節（選填）</span>'
            )
            co_html = (
                "、".join(
                    f'{_esc(co["name"])}({ _esc(ch_name_map.get(co.get("chapter_id") or "", "未分章")) })'
                    for co in concepts
                )
                if concepts
                else '<span style="color:#94A3B8;">尚無核心概念（選填）</span>'
            )
            depth_hint = {
                "simple": "目前為「簡易模式」：僅需維護科目即可，系統不會強迫建立章節或概念。",
                "chapter": "目前為「章節模式」：可選填維護章節，系統不會強迫建立核心概念。",
                "full": "目前為「完整模式」：支援科目 → 章節 → 核心概念三層結構（概念可不綁定章節）。",
            }.get(selected_depth, "")
            detail_html = (
                '<div style="margin-top:10px; padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; font-size:12.5px;">'
                f'<div style="margin-bottom:6px;">{format_depth_badge_html(selected_depth)} '
                f'<span style="color:#475569; margin-left:6px;">{_esc(depth_hint)}</span></div>'
                + (
                    f'<div style="margin-top:4px; color:#334155;"><strong>已建立章節：</strong>{ch_html}</div>'
                    if selected_depth in ("chapter", "full")
                    else ""
                )
                + (
                    f'<div style="margin-top:4px; color:#334155;"><strong>已建立核心概念：</strong>{co_html}</div>'
                    if selected_depth == "full"
                    else ""
                )
                + "</div>"
            )

        return (
            '<div style="display:grid; grid-template-columns:repeat(auto-fill, minmax(180px, 1fr)); gap:8px;">'
            f'{"".join(chips)}</div>{detail_html}'
        )

    @staticmethod
    def _render_suggestion_detail_html(
        suggestion: Optional[Dict[str, Any]],
        *,
        pending_count: int = 0,
    ) -> str:
        if suggestion is None:
            return (
                '<div style="padding:14px; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; font-size:12.5px; color:#64748B;">'
                f"目前範圍共有 {pending_count} 筆待審核 AI 分類建議。請選擇教材點擊「產生 AI 分類建議」，所有建議皆須經您確認後才會套用至正式分類。"
                "</div>"
            )
        ev_items = []
        raw_evs = list(suggestion.get("evidence_refs") or [])
        for it in list(suggestion.get("proposed_chapters") or []) + list(suggestion.get("proposed_concepts") or []):
            if isinstance(it, dict):
                raw_evs.extend(it.get("evidence_refs") or [])
        seen_ev = set()
        for ev in raw_evs:
            if not isinstance(ev, dict):
                continue
            src_id = ev.get("material_id") or ev.get("exam_id") or ev.get("source_type") or "來源"
            page = ev.get("page")
            loc = f"第 {page} 頁" if page is not None else str(ev.get("section_info") or "來源依據")
            quote = str(ev.get("excerpt") or ev.get("quote") or "").strip()
            ev_key = (str(src_id), str(loc), quote[:60])
            if ev_key in seen_ev:
                continue
            seen_ev.add(ev_key)
            ev_items.append(
                f'<li><strong>{_esc(src_id)}（{_esc(loc)}）</strong>：{_esc(quote[:140])}</li>'
            )
            if len(ev_items) >= 5:
                break
        ev_html = (
            f'<ul style="margin:4px 0 0 18px; font-size:12px; color:#475569;">{"".join(ev_items)}</ul>'
            if ev_items
            else '<div style="font-size:12px; color:#94A3B8;">無額外引用片段</div>'
        )
        ch_names = [
            (c.get("name") if isinstance(c, dict) else str(c))
            for c in (suggestion.get("proposed_chapters") or [])
            if (c.get("name") if isinstance(c, dict) else str(c))
        ]
        co_names = [
            (c.get("name") if isinstance(c, dict) else str(c))
            for c in (suggestion.get("proposed_concepts") or [])
            if (c.get("name") if isinstance(c, dict) else str(c))
        ]
        chs = "、".join(ch_names) or "（無新增章節）"
        cos = "、".join(co_names) or "（無新增概念）"
        conf_val = suggestion.get("overall_confidence")
        conf_txt = f"{float(conf_val):.0%}" if isinstance(conf_val, (int, float)) else "—"
        return (
            '<div style="padding:12px 14px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px; font-size:12.5px;">'
            '<div style="font-weight:700; color:#92400E; margin-bottom:6px;">待審核 AI 分類建議（尚未生效，需經使用者確認）</div>'
            f'<div><strong>建議科目：</strong>{_esc(suggestion.get("proposed_subject_name") or "未指定")}</div>'
            f'<div><strong>建議章節：</strong>{_esc(chs)}</div>'
            f'<div><strong>建議核心概念：</strong>{_esc(cos)}</div>'
            f'<div><strong>建議可信度：</strong>{_esc(conf_txt)}</div>'
            f'<div style="margin-top:6px;"><strong>來源證據（防幻覺閘門已驗證）：</strong>{ev_html}</div>'
            "</div>"
        )

    @staticmethod
    def _render_consolidation_preview_html(preview: Dict[str, Any]) -> str:
        groups = preview.get("groups") or []
        unreg = preview.get("unregistered_names") or []
        if not groups and not unreg:
            return (
                '<div style="padding:12px; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; font-size:12.5px; color:#64748B;">'
                "目前範圍內所有教材與考題的科目名稱皆已整齊對應，沒有發現待整併的舊科目變體。"
                "</div>"
            )
        blocks: List[str] = []
        if groups:
            lis = "".join(
                f'<li>建議標準名稱 <strong>{_esc(g.get("suggested_canonical"))}</strong> ← 候選變體：{_esc("、".join(g.get("variants") or []))}</li>'
                for g in groups
            )
            blocks.append(
                '<div style="margin-bottom:8px;"><strong>偵測到疑似同科異名群組（系統絕不自動合併，需手動確認）：</strong>'
                f'<ul style="margin:4px 0 0 18px;">{lis}</ul></div>'
            )
        if unreg:
            blocks.append(
                f'<div><strong>尚未建立正式分類節點的既有科目名稱：</strong>{_esc("、".join(unreg))}</div>'
            )
        return (
            '<div style="padding:12px 14px; background:#F8FAFC; border:1px solid #CBD5E1; '
            'border-radius:8px; font-size:12.5px; color:#334155;">'
            f'{"".join(blocks)}'
            '<div style="margin-top:6px; font-size:11.5px; color:#64748B;">'
            "說明：確認整併僅於分類系統新增正式科目與顯式別名，絕不修改或破壞原有教材、考題與練習紀錄檔。"
            "</div></div>"
        )


def render_taxonomy_management_panel(
    *,
    controller: Optional[TaxonomyManagementController] = None,
) -> Dict[str, Any]:
    """渲染預設收合之彈性科目分類管理面板（融入既有頁面，不額外增加獨立側邊欄頁面）"""
    ctrl = controller if controller is not None else TaxonomyManagementController()
    init_view = ctrl.build_panel_view()

    with gr.Accordion(
        "彈性科目分類管理・AI 分類建議審核・舊資料整併（選填）",
        open=False,
    ):
        gr.HTML(
            '<div style="font-size:12.5px; color:#475569; margin-bottom:8px;">'
            "分類完全選填：您可針對不同科目自由選擇<b>簡易</b>（僅科目）、<b>章節</b>或<b>完整</b>（含核心概念）三種深度；"
            "不設定任何章節或概念也不影響教材、AI 助教、個人化練習、錯題管理與讀書規劃。"
            "</div>"
        )

        with gr.Row():
            tax_scope_dd = gr.Dropdown(
                label="管理範圍（嚴格 Workspace 隔離）",
                choices=init_view["scope_choices"],
                value=init_view["scope_value"],
                scale=3,
            )
            tax_refresh_btn = gr.Button("重新整理分類", variant="secondary", size="sm", scale=1)

        tax_notice_html = gr.HTML(value=init_view["notice_html"])
        tax_overview_html = gr.HTML(value=init_view["overview_html"])

        with gr.Tabs():
            # Tab 1：科目／章節／概念結構管理
            with gr.Tab("科目與分類深度"):
                with gr.Row():
                    new_subj_name = gr.Textbox(label="新增科目名稱", placeholder="例如：機率與統計", scale=3)
                    new_subj_depth = gr.Dropdown(
                        label="初始分類深度（預設簡易）",
                        choices=DEPTH_CHOICES,
                        value="simple",
                        scale=2,
                    )
                    new_subj_aliases = gr.Textbox(
                        label="選填別名（逗號分隔）",
                        placeholder="例如：統計學(一), 機率論",
                        scale=2,
                    )
                    create_subj_btn = gr.Button("建立科目", variant="primary", scale=1)

                with gr.Row():
                    sel_subj_dd = gr.Dropdown(
                        label="選取既有科目",
                        choices=init_view["subject_choices"],
                        value=init_view["selected_subject_id"],
                        scale=3,
                    )
                    edit_depth_dd = gr.Dropdown(
                        label="調整此科目分類深度",
                        choices=DEPTH_CHOICES,
                        value=init_view["selected_depth"],
                        scale=2,
                    )
                    save_depth_btn = gr.Button("更新深度", variant="secondary", scale=1)

                with gr.Group(visible=init_view["show_chapters_section"]) as chapters_box:
                    with gr.Row():
                        new_chap_tb = gr.Textbox(label="新增章節（章節／完整模式）", placeholder="例如：第一章 機率公理", scale=3)
                        add_chap_btn = gr.Button("新增章節", variant="secondary", scale=1)
                    with gr.Row():
                        del_chap_dd = gr.Dropdown(
                            label="刪除章節（安全保留概念）",
                            choices=init_view["chapter_delete_choices"],
                            value=None,
                            scale=3,
                        )
                        del_chap_btn = gr.Button("刪除章節", variant="stop", scale=1)

                with gr.Group(visible=init_view["show_concepts_section"]) as concepts_box:
                    with gr.Row():
                        new_conc_tb = gr.Textbox(label="新增核心概念（完整模式）", placeholder="例如：條件機率", scale=2)
                        new_conc_chap_dd = gr.Dropdown(
                            label="歸屬章節（可選未分章）",
                            choices=init_view["chapter_choices"],
                            value=TAX_NONE_VALUE,
                            scale=2,
                        )
                        add_conc_btn = gr.Button("新增概念", variant="secondary", scale=1)
                    with gr.Row():
                        del_conc_dd = gr.Dropdown(
                            label="刪除核心概念",
                            choices=init_view["concept_delete_choices"],
                            value=None,
                            scale=3,
                        )
                        del_conc_btn = gr.Button("刪除概念", variant="stop", scale=1)

            # Tab 2：AI 分類建議審核（所有建議皆須確認）
            with gr.Tab("AI 分類建議審核"):
                with gr.Row():
                    sug_mat_dd = gr.Dropdown(
                        label="選擇範圍內教材（依來源內容提出分類建議）",
                        choices=init_view["material_choices"],
                        value=init_view["material_choices"][0][1] if init_view["material_choices"] else None,
                        scale=3,
                    )
                    gen_sug_btn = gr.Button("產生 AI 分類建議", variant="secondary", scale=1)

                sug_notice_html = gr.HTML(value=init_view["suggestion_notice_html"])
                pending_sug_dd = gr.Dropdown(
                    label="待審核建議清單（須人工確認才會套用）",
                    choices=init_view["suggestion_choices"],
                    value=init_view["selected_suggestion_id"],
                )
                sug_detail_html = gr.HTML(value=init_view["suggestion_detail_html"])

                with gr.Row():
                    ov_subj_tb = gr.Textbox(
                        label="確認／微調科目名稱（選填）",
                        value=init_view["override_subject_default"],
                    )
                    ov_ch_tb = gr.Textbox(
                        label="確認／微調章節（逗號分隔）",
                        value=init_view["override_chapters_default"],
                    )
                    ov_co_tb = gr.Textbox(
                        label="確認／微調概念（逗號分隔）",
                        value=init_view["override_concepts_default"],
                    )

                with gr.Row():
                    accept_sug_btn = gr.Button("確認接受建議", variant="primary")
                    modify_accept_sug_btn = gr.Button("依上方調整後套用", variant="secondary")
                    reject_sug_btn = gr.Button("拒絕此建議", variant="stop")

            # Tab 3：舊資料手動整併確認（預覽後原子寫入）
            with gr.Tab("舊資料整併確認"):
                cons_preview_html = gr.HTML(value=init_view["consolidation_preview_html"])
                with gr.Row():
                    cons_canon_tb = gr.Textbox(
                        label="整併後的正式標準科目名稱",
                        placeholder="例如：統計學",
                        scale=2,
                    )
                    cons_sources_cb = gr.CheckboxGroup(
                        label="勾選欲整併為同科別名的舊名稱（原檔不修改）",
                        choices=init_view["legacy_name_choices"],
                        value=[],
                        scale=3,
                    )
                    cons_depth_dd = gr.Dropdown(
                        label="整併後預設深度",
                        choices=DEPTH_CHOICES,
                        value="simple",
                        scale=2,
                    )
                cons_apply_btn = gr.Button("確認並套用舊資料整併", variant="primary")

        def _pack_view(v: Dict[str, Any]):
            return (
                gr.update(choices=v["scope_choices"], value=v["scope_value"]),
                v["notice_html"],
                v["overview_html"],
                gr.update(choices=v["subject_choices"], value=v["selected_subject_id"]),
                gr.update(value=v["selected_depth"]),
                gr.update(visible=v["show_chapters_section"]),
                gr.update(visible=v["show_concepts_section"]),
                gr.update(choices=v["chapter_delete_choices"], value=None),
                gr.update(choices=v["chapter_choices"], value=TAX_NONE_VALUE),
                gr.update(choices=v["concept_delete_choices"], value=None),
                gr.update(
                    choices=v["material_choices"],
                    value=v["material_choices"][0][1] if v["material_choices"] else None,
                ),
                v["suggestion_notice_html"],
                gr.update(choices=v["suggestion_choices"], value=v["selected_suggestion_id"]),
                v["suggestion_detail_html"],
                v["override_subject_default"],
                v["override_chapters_default"],
                v["override_concepts_default"],
                v["consolidation_preview_html"],
                gr.update(choices=v["legacy_name_choices"], value=[]),
            )

        all_outputs = [
            tax_scope_dd,
            tax_notice_html,
            tax_overview_html,
            sel_subj_dd,
            edit_depth_dd,
            chapters_box,
            concepts_box,
            del_chap_dd,
            new_conc_chap_dd,
            del_conc_dd,
            sug_mat_dd,
            sug_notice_html,
            pending_sug_dd,
            sug_detail_html,
            ov_subj_tb,
            ov_ch_tb,
            ov_co_tb,
            cons_preview_html,
            cons_sources_cb,
        ]

        tax_scope_dd.change(
            fn=lambda sc: _pack_view(ctrl.build_panel_view(scope_value=sc)),
            inputs=[tax_scope_dd],
            outputs=all_outputs,
        )
        tax_refresh_btn.click(
            fn=lambda sc, sid: _pack_view(ctrl.build_panel_view(scope_value=sc, selected_subject_id=sid)),
            inputs=[tax_scope_dd, sel_subj_dd],
            outputs=all_outputs,
        )
        sel_subj_dd.change(
            fn=lambda sc, sid: _pack_view(ctrl.build_panel_view(scope_value=sc, selected_subject_id=sid)),
            inputs=[tax_scope_dd, sel_subj_dd],
            outputs=all_outputs,
        )
        create_subj_btn.click(
            fn=lambda sc, nm, dp, al: _pack_view(
                ctrl.create_subject(scope_value=sc, name=nm, taxonomy_depth=dp, aliases_text=al)
            ),
            inputs=[tax_scope_dd, new_subj_name, new_subj_depth, new_subj_aliases],
            outputs=all_outputs,
        )
        save_depth_btn.click(
            fn=lambda sc, sid, dp: _pack_view(
                ctrl.change_subject_depth(scope_value=sc, subject_id=sid, taxonomy_depth=dp)
            ),
            inputs=[tax_scope_dd, sel_subj_dd, edit_depth_dd],
            outputs=all_outputs,
        )
        add_chap_btn.click(
            fn=lambda sc, sid, cname: _pack_view(
                ctrl.add_chapter(scope_value=sc, subject_id=sid, chapter_name=cname)
            ),
            inputs=[tax_scope_dd, sel_subj_dd, new_chap_tb],
            outputs=all_outputs,
        )
        del_chap_btn.click(
            fn=lambda sc, sid, cid: _pack_view(
                ctrl.delete_chapter(scope_value=sc, subject_id=sid, chapter_id=cid)
            ),
            inputs=[tax_scope_dd, sel_subj_dd, del_chap_dd],
            outputs=all_outputs,
        )
        add_conc_btn.click(
            fn=lambda sc, sid, cname, chid: _pack_view(
                ctrl.add_concept(scope_value=sc, subject_id=sid, concept_name=cname, chapter_id=chid)
            ),
            inputs=[tax_scope_dd, sel_subj_dd, new_conc_tb, new_conc_chap_dd],
            outputs=all_outputs,
        )
        del_conc_btn.click(
            fn=lambda sc, sid, coid: _pack_view(
                ctrl.delete_concept(scope_value=sc, subject_id=sid, concept_id=coid)
            ),
            inputs=[tax_scope_dd, sel_subj_dd, del_conc_dd],
            outputs=all_outputs,
        )
        gen_sug_btn.click(
            fn=lambda sc, mid, sid: _pack_view(
                ctrl.generate_material_suggestion(scope_value=sc, material_id=mid, subject_id=sid)
            ),
            inputs=[tax_scope_dd, sug_mat_dd, sel_subj_dd],
            outputs=all_outputs,
        )
        pending_sug_dd.change(
            fn=lambda sc, sid, sug_id: _pack_view(
                ctrl.build_panel_view(
                    scope_value=sc, selected_subject_id=sid, selected_suggestion_id=sug_id
                )
            ),
            inputs=[tax_scope_dd, sel_subj_dd, pending_sug_dd],
            outputs=all_outputs,
        )
        accept_sug_btn.click(
            fn=lambda sc, sid, sug_id: _pack_view(
                ctrl.review_ai_suggestion(
                    scope_value=sc, suggestion_id=sug_id, decision="accepted", target_subject_id=sid
                )
            ),
            inputs=[tax_scope_dd, sel_subj_dd, pending_sug_dd],
            outputs=all_outputs,
        )
        modify_accept_sug_btn.click(
            fn=lambda sc, sid, sug_id, s_ov, ch_ov, co_ov: _pack_view(
                ctrl.review_ai_suggestion(
                    scope_value=sc,
                    suggestion_id=sug_id,
                    decision="modified",
                    target_subject_id=sid,
                    subject_name_override=s_ov,
                    chapters_override_text=ch_ov,
                    concepts_override_text=co_ov,
                )
            ),
            inputs=[tax_scope_dd, sel_subj_dd, pending_sug_dd, ov_subj_tb, ov_ch_tb, ov_co_tb],
            outputs=all_outputs,
        )
        reject_sug_btn.click(
            fn=lambda sc, sid, sug_id: _pack_view(
                ctrl.review_ai_suggestion(
                    scope_value=sc, suggestion_id=sug_id, decision="rejected", target_subject_id=sid
                )
            ),
            inputs=[tax_scope_dd, sel_subj_dd, pending_sug_dd],
            outputs=all_outputs,
        )
        cons_apply_btn.click(
            fn=lambda sc, canon, srcs, dp: _pack_view(
                ctrl.apply_legacy_consolidation(
                    scope_value=sc,
                    canonical_name=canon,
                    source_names=srcs,
                    taxonomy_depth=dp,
                )
            ),
            inputs=[tax_scope_dd, cons_canon_tb, cons_sources_cb, cons_depth_dd],
            outputs=all_outputs,
        )

    return {"controller": ctrl}
