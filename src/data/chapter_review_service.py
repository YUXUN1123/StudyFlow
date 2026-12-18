# src/data/chapter_review_service.py
"""StudyFlow AI 學習助教 — 個人化章節複習核心服務（Stage 2A）

整合架構：
1. 教材與分類層：
   - 嚴格沿用 MaterialService、MaterialScopeResolver、WorkspaceService、TaxonomyResolver。
   - 完整支援 simple / chapter / full 三種分類深度（不強迫建立完整三層結構）。
   - PDF 嚴格採用真實 p["page"]，DOCX 嚴格採用 section_type + section_index（page=None，絕不虛構頁碼）。
2. 既有教材重點筆記整合（唯讀輔助）：
   - 自動查詢同範圍（owner_user_id / workspace_id / subject_id / chapter_id）已保存之 StudyNote，
     作為 AI 複習輔助重點，絕不覆寫或修改原有筆記，亦不取代原始教材來源驗證。
3. 個人學習紀錄與弱點整合：
   - 整合 WrongQuestionService、PracticeService 與 LearningDiagnosisService（唯讀查詢）。
   - 區分四種學習資料狀態：sufficient（個人化弱點模式）、unattempted、insufficient_data、
     no_wrong_but_not_mastered（絕不單憑無錯題假稱已精熟），並嚴格排除 needs_review 污染統計。
4. 複習練習題與自動批改串接：
   - 沿用 AIQuestionGeneratorService 產生符合該章節與個人弱點的全新練習題（平台 AI 模式）。
   - 作答直接串接 PracticeService.submit_ai_answer()，自動批改並同步寫入練習紀錄、錯題管理與學習診斷。
5. 平台 AI 呼叫與誠實降級：
   - 100% 共用 LLMClient.resolve_runtime_config(ai_source="platform")，絕不要求個人 API Key、絕不洩漏密鑰。
   - 無 Key／設定無效（fail-closed）／全部失敗時降級為本地規則章節複習並明確標示；部分批次失敗明確標示 partial。
"""

import copy
import json
import logging
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.data.chapter_review_models import (
    build_chapter_review_bundle,
    build_chapter_review_content,
    new_review_id,
    render_chapter_review_markdown,
)
from src.data.chapter_review_quality import (
    build_local_wrong_question_tutorials,
    classify_chapter_formula_candidate,
    cluster_units_into_knowledge_modules,
    extract_concept_comparisons_local,
    extract_worked_examples_local,
    validate_and_sanitize_chapter_review,
)
from src.data.chapter_review_repository import (
    BaseChapterReviewRepository,
    JsonChapterReviewRepository,
)
from src.data.llm_client import LLMClient, LLMJsonParseError
from src.data.mapping_service import MappingService
from src.data.material_knowledge_service import project_mkp_to_chapter_review_content
from src.data.material_scope_resolver import MaterialScopeResolver
from src.data.material_service import MaterialService
from src.data.study_note_models import (
    build_source_ref,
    format_source_location_label,
    source_ref_dedup_key,
    utc_now_iso,
)
from src.data.study_note_quality import (
    normalize_material_text,
    validate_and_sanitize_note_content,
)
from src.data.study_note_service import StudyNoteService
from src.data.taxonomy_resolver import TaxonomyResolver

logger = logging.getLogger(__name__)


class ChapterReviewServiceError(Exception):
    """章節複習服務基礎例外"""


class ChapterReviewNotFoundError(ChapterReviewServiceError):
    """找不到指定章節複習或無權存取（跨 Workspace／跨使用者隔離）"""


class ChapterReviewValidationError(ChapterReviewServiceError):
    """參數、教材範圍、分類、Workspace 或權限驗證失敗"""


def _clean_str(val: Any) -> str:
    return str(val or "").strip()


def _sanitize_prompt_block(text: str) -> str:
    """中和教材／筆記原文中的 Prompt 邊界標籤，避免資料被模型誤當系統指令"""
    if not text:
        return ""
    out = text.replace("【", "[").replace("】", "]")
    for tag in (
        "MATERIAL_BATCH",
        "AUXILIARY_STUDY_NOTES",
        "PERSONAL_WEAKNESS_CONTEXT",
        "SYSTEM_INSTRUCTIONS",
        "USER_SCOPE",
    ):
        out = re.sub(
            rf"<\s*/?\s*{tag}(?:\s+[^>]*)?\s*>",
            f"[{tag}]",
            out,
            flags=re.IGNORECASE,
        )
    return out


class ChapterReviewService:
    """個人化章節複習引擎：整合教材、重點筆記、個人弱點與複習練習串接"""

    DEFAULT_BATCH_CHAR_LIMIT = 6000
    DEFAULT_MAX_UNITS_PER_BATCH = 8
    DEFAULT_LLM_TIMEOUT = 45
    MIN_SAMPLES_FOR_DIAGNOSIS = 3

    def __init__(
        self,
        *,
        repository: Optional[BaseChapterReviewRepository] = None,
        workspace_service: Optional[Any] = None,
        taxonomy_service: Optional[Any] = None,
        knowledge_service: Optional[Any] = None,
        study_note_service: Optional[Any] = None,
        wrong_question_service: Optional[Any] = None,
        practice_service: Optional[Any] = None,
        diagnosis_service: Optional[Any] = None,
        ai_question_generator_service: Optional[Any] = None,
        teacher_style_service: Optional[Any] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        content_loader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        llm_client: Any = LLMClient,
        batch_char_limit: int = DEFAULT_BATCH_CHAR_LIMIT,
        max_units_per_batch: int = DEFAULT_MAX_UNITS_PER_BATCH,
        llm_timeout: int = DEFAULT_LLM_TIMEOUT,
    ) -> None:
        self._repository: BaseChapterReviewRepository = (
            repository if repository is not None else JsonChapterReviewRepository()
        )
        self._workspace_service = workspace_service
        self._taxonomy_service = taxonomy_service
        self._knowledge_service = knowledge_service
        self._study_note_service = study_note_service
        self._wrong_question_service = wrong_question_service
        self._practice_service = practice_service
        self._diagnosis_service = diagnosis_service
        self._ai_question_generator_service = ai_question_generator_service
        self._teacher_style_service = teacher_style_service
        self._materials_loader = materials_loader or MaterialService.get_all_materials
        self._content_loader = content_loader or MaterialService.get_material_content
        self._llm_client = llm_client
        self._batch_char_limit = max(600, int(batch_char_limit))
        self._max_units_per_batch = max(1, int(max_units_per_batch))
        self._llm_timeout = max(5, int(llm_timeout))
        self._lock = threading.RLock()

    @property
    def repository(self) -> BaseChapterReviewRepository:
        return self._repository

    # ==================== 範圍、權限與資料隔離 ====================

    @staticmethod
    def _normalize_scope_ids(
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        return _clean_str(workspace_id) or None, _clean_str(owner_user_id) or None

    def _get_workspace_owner(self, workspace_id: Optional[str]) -> Optional[str]:
        if workspace_id is None or self._workspace_service is None:
            return None
        if not hasattr(self._workspace_service, "get_workspace"):
            return None
        try:
            ws = self._workspace_service.get_workspace(workspace_id)
        except Exception:
            return None
        if not isinstance(ws, dict):
            return None
        inner = ws.get("workspace") if isinstance(ws.get("workspace"), dict) else ws
        return _clean_str(inner.get("owner_user_id")) or None

    def _resolve_allowed_material_ids(
        self,
        workspace_id: Optional[str],
        *,
        owner_user_id: Optional[str] = None,
    ) -> Optional[List[str]]:
        if workspace_id is None:
            return None
        if self._workspace_service is None:
            raise ChapterReviewValidationError(
                "指定 workspace_id 時必須提供 WorkspaceService 以確保學習資料夾隔離（fail-closed）"
            )
        if hasattr(self._workspace_service, "is_active_workspace"):
            if not self._workspace_service.is_active_workspace(workspace_id):
                raise ChapterReviewValidationError(f"找不到有效學習資料夾或資料夾已停用：{workspace_id}")
        ws_owner = self._get_workspace_owner(workspace_id)
        if ws_owner is not None and ws_owner != owner_user_id:
            raise ChapterReviewValidationError("無權存取其他使用者之學習資料夾（使用者隔離保護）")
        if not hasattr(self._workspace_service, "resolve_allowed_material_ids"):
            raise ChapterReviewValidationError("WorkspaceService 缺少 resolve_allowed_material_ids 隔離介面")
        allowed = self._workspace_service.resolve_allowed_material_ids(workspace_id)
        return MaterialScopeResolver.normalize_allowed_material_ids(allowed)

    def _assert_review_access(
        self,
        bundle: Optional[Dict[str, Any]],
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        enforce_scope: bool = True,
        allow_deleted: bool = False,
    ) -> Dict[str, Any]:
        if bundle is None:
            raise ChapterReviewNotFoundError("找不到指定的章節複習紀錄")
        rev = bundle["review"]
        if not allow_deleted and rev.get("status") == "deleted":
            raise ChapterReviewNotFoundError("指定的章節複習紀錄已刪除")
        if enforce_scope:
            req_ws, req_owner = self._normalize_scope_ids(
                workspace_id=workspace_id, owner_user_id=owner_user_id
            )
            if rev.get("workspace_id") != req_ws:
                raise ChapterReviewNotFoundError("無權存取不同學習資料夾範圍之章節複習（Workspace 隔離保護）")
            rev_owner = rev.get("owner_user_id")
            if rev_owner is not None or req_owner is not None:
                if rev_owner != req_owner:
                    raise ChapterReviewNotFoundError("無權存取其他使用者之章節複習（使用者隔離保護）")
        return bundle

    def _resolve_scope_and_materials(
        self,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        subject: str = "",
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
        material_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        ws_id, owner_id = self._normalize_scope_ids(
            workspace_id=workspace_id, owner_user_id=owner_user_id
        )
        clean_subj = _clean_str(subject)
        clean_sid = _clean_str(subject_id) or None
        clean_cid = _clean_str(chapter_id) or None
        clean_cname = _clean_str(chapter_name)

        allowed_ids = self._resolve_allowed_material_ids(ws_id, owner_user_id=owner_id)

        resolved_sid = clean_sid
        resolved_sname = clean_subj
        resolved_cid = clean_cid
        resolved_cname = clean_cname
        taxonomy_depth = "simple"

        if self._taxonomy_service is not None:
            resolver = TaxonomyResolver(self._taxonomy_service)
            if clean_sid or clean_subj:
                s_res = resolver.resolve_subject(clean_subj, subject_id=clean_sid, workspace_id=ws_id)
                if clean_sid and not s_res["matched"]:
                    raise ChapterReviewValidationError(
                        f"指定科目不存在或不屬於目前學習資料夾範圍：{clean_sid}"
                    )
                resolved_sid = s_res["subject_id"]
                resolved_sname = s_res["subject_name"] or clean_subj
                if resolved_sid and hasattr(self._taxonomy_service, "get_subject"):
                    subj_node = self._taxonomy_service.get_subject(resolved_sid)
                    if isinstance(subj_node, dict):
                        td = _clean_str(subj_node.get("taxonomy_depth")).lower()
                        if td in ("simple", "chapter", "full"):
                            taxonomy_depth = td

            if clean_cid or clean_cname:
                if clean_cid and not resolved_sid:
                    raise ChapterReviewValidationError("指定 chapter_id 時必須對應有效的科目")
                if resolved_sid:
                    c_res = resolver.resolve_chapter(
                        clean_cname,
                        subject_id=resolved_sid,
                        chapter_id=clean_cid,
                        workspace_id=ws_id,
                    )
                    if clean_cid and not c_res["matched"]:
                        raise ChapterReviewValidationError(
                            f"指定章節不存在於該科目中（禁止跨科目存取）：{clean_cid}"
                        )
                    resolved_cid = c_res["chapter_id"]
                    resolved_cname = c_res["chapter_name"] or clean_cname

        all_materials = self._materials_loader() or []
        req_mids = [str(m).strip() for m in (material_ids or []) if str(m).strip()]

        if ws_id is not None:
            if not allowed_ids:
                raise ChapterReviewValidationError("目前學習資料夾尚未關聯任何教材，無法建立章節複習")
            allowed_set = set(allowed_ids)
            if req_mids:
                forbidden = [m for m in req_mids if m not in allowed_set]
                if forbidden:
                    raise ChapterReviewValidationError(
                        f"拒絕跨學習資料夾存取教材：{', '.join(forbidden)}"
                    )
            scope = MaterialScopeResolver.resolve_scope(
                all_materials,
                workspace_id=ws_id,
                material_ids=req_mids if req_mids else None,
                allowed_material_ids=allowed_ids,
                taxonomy_service=self._taxonomy_service,
            )
            matched_materials = list(scope["materials"])
            if resolved_sname or resolved_sid:
                subj_filtered = []
                for m in matched_materials:
                    m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
                    m_sid = m_tax.get("subject_id")
                    m_subj = _clean_str(m_tax.get("subject_name") or m.get("subject"))
                    if MappingService.is_subject_compatible(
                        resolved_sname,
                        m_subj,
                        exam_subject_id=resolved_sid,
                        material_subject_id=m_sid,
                        workspace_id=ws_id,
                        taxonomy_service=self._taxonomy_service,
                    ):
                        subj_filtered.append(m)
                if req_mids and len(subj_filtered) != len(matched_materials):
                    raise ChapterReviewValidationError("選取的教材包含與指定科目不相符的項目（跨科目隔離保護）")
                matched_materials = subj_filtered
        else:
            if req_mids and not (resolved_sname or resolved_sid):
                mat_by_id = {
                    str(m.get("material_id") or "").strip(): m
                    for m in all_materials
                    if isinstance(m, dict)
                }
                missing = [mid for mid in req_mids if mid not in mat_by_id]
                if missing:
                    raise ChapterReviewValidationError(f"找不到指定教材：{', '.join(missing)}")
                chosen = [mat_by_id[mid] for mid in req_mids]
                subj_keys = set()
                first_sname = ""
                first_sid = None
                for m in chosen:
                    m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
                    msid = m_tax.get("subject_id")
                    msname = _clean_str(m_tax.get("subject_name") or m.get("subject"))
                    if msname or msid:
                        subj_keys.add(f"id:{msid}" if msid else f"name:{msname.lower()}")
                        if not first_sname and msname:
                            first_sname = msname
                        if not first_sid and msid:
                            first_sid = msid
                if len(subj_keys) > 1:
                    raise ChapterReviewValidationError("全域模式不可同時混雜不同科目的教材進行章節複習")
                resolved_sname = first_sname
                resolved_sid = first_sid
                matched_materials = chosen
            else:
                scope = MaterialScopeResolver.resolve_scope(
                    all_materials,
                    subject=resolved_sname,
                    subject_id=resolved_sid,
                    workspace_id=None,
                    material_id=req_mids[0] if len(req_mids) == 1 else None,
                    material_ids=req_mids if len(req_mids) > 1 else None,
                    allowed_material_ids=None,
                    taxonomy_service=self._taxonomy_service,
                )
                matched_materials = list(scope["materials"])
                if req_mids:
                    matched_ids = {str(m.get("material_id") or "").strip() for m in matched_materials}
                    rejected = [mid for mid in req_mids if mid not in matched_ids]
                    if rejected:
                        raise ChapterReviewValidationError(
                            f"指定教材不存在或不屬於指定科目範圍：{', '.join(rejected)}"
                        )

        if not matched_materials:
            raise ChapterReviewValidationError("目前指定範圍內找不到可供章節複習的教材")

        if not resolved_sname:
            for m in matched_materials:
                m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
                s_cand = _clean_str(m_tax.get("subject_name") or m.get("subject"))
                if s_cand:
                    resolved_sname = s_cand
                    if not resolved_sid and m_tax.get("subject_id"):
                        resolved_sid = m_tax.get("subject_id")
                    break

        return {
            "workspace_id": ws_id,
            "owner_user_id": owner_id,
            "subject_id": resolved_sid,
            "subject_name": resolved_sname,
            "chapter_id": resolved_cid,
            "chapter_name": resolved_cname,
            "taxonomy_depth": taxonomy_depth,
            "materials": matched_materials,
        }

    # ==================== 教材單元抽取（保留真實 PDF 頁碼與 DOCX 索引） ====================

    @staticmethod
    def _clean_pdf_text(raw_text: str) -> str:
        if not raw_text:
            return ""
        try:
            cleaned = MappingService._clean_page_body_text(raw_text)
        except Exception:
            cleaned = raw_text
        return normalize_material_text(cleaned)

    @staticmethod
    def _normalize_docx_section_text(sec: Dict[str, Any]) -> str:
        txt = _clean_str(sec.get("text"))
        if txt:
            return txt
        rows = sec.get("rows")
        if isinstance(rows, list):
            row_lines = []
            for r in rows:
                if isinstance(r, list):
                    cells = [str(c).strip() for c in r if str(c).strip()]
                    if cells:
                        row_lines.append(" | ".join(cells))
            return "\n".join(row_lines).strip()
        return ""

    def _filter_materials_by_chapter(
        self,
        materials: List[Dict[str, Any]],
        *,
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
    ) -> Tuple[List[Dict[str, Any]], bool]:
        if not chapter_id and not chapter_name:
            return materials, False
        target_low = chapter_name.lower()
        meta_matched: List[Dict[str, Any]] = []
        for m in materials:
            m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
            m_cid = _clean_str(m_tax.get("chapter_id"))
            m_cname = _clean_str(m_tax.get("chapter_name") or m.get("chapter"))
            if chapter_id and m_cid and m_cid == chapter_id:
                meta_matched.append(m)
            elif target_low and m_cname and (
                m_cname.lower() == target_low or target_low in m_cname.lower()
            ):
                meta_matched.append(m)
        if meta_matched:
            return meta_matched, True
        return materials, False

    def _split_long_text(self, text: str, max_len: int) -> List[str]:
        if len(text) <= max_len:
            return [text]
        parts: List[str] = []
        remaining = text
        while len(remaining) > max_len:
            cut = remaining.rfind("\n", 0, max_len)
            if cut < int(max_len * 0.4):
                cut = remaining.rfind("。", 0, max_len)
                if cut >= int(max_len * 0.4):
                    cut += 1
            if cut < int(max_len * 0.4):
                cut = remaining.rfind(". ", 0, max_len)
                if cut >= int(max_len * 0.4):
                    cut += 1
            if cut < int(max_len * 0.3):
                cut = max_len
            chunk = remaining[:cut].strip()
            if chunk:
                parts.append(chunk)
            remaining = remaining[cut:].strip()
        if remaining:
            parts.append(remaining)
        return parts

    def _extract_material_units(
        self,
        materials: List[Dict[str, Any]],
        *,
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
        page_range: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """嚴格由原始教材抽出待複習單元：PDF 使用 p["page"]，DOCX 使用 section_type/index 且 page=None"""
        scoped_mats, matched_by_meta = self._filter_materials_by_chapter(
            materials, chapter_id=chapter_id, chapter_name=chapter_name
        )
        raw_units: List[Dict[str, Any]] = []
        material_info_list: List[Dict[str, Any]] = []
        max_single_chars = max(500, int(self._batch_char_limit * 0.85))
        need_content_filter = bool((chapter_id or chapter_name) and not matched_by_meta)
        chapter_cue_low = chapter_name.lower()

        for mat in scoped_mats:
            mid = _clean_str(mat.get("material_id"))
            if not mid:
                continue
            m_title = _clean_str(mat.get("title") or mat.get("original_filename")) or "未命名教材"
            m_tax = mat.get("taxonomy") if isinstance(mat.get("taxonomy"), dict) else {}
            m_subj = _clean_str(m_tax.get("subject_name") or mat.get("subject"))
            m_chap = _clean_str(m_tax.get("chapter_name") or mat.get("chapter"))
            m_ft = _clean_str(mat.get("file_type")).lower()

            content = self._content_loader(mid)
            if not isinstance(content, dict):
                continue

            eff_ft = _clean_str(content.get("file_type")).lower() or m_ft
            if eff_ft not in ("pdf", "docx"):
                eff_ft = "pdf" if "pages" in content else ("docx" if "sections" in content else "pdf")

            before_cnt = len(raw_units)
            if eff_ft == "pdf":
                pages = content.get("pages") or []
                for p in pages:
                    if not isinstance(p, dict):
                        continue
                    raw_page = p.get("page")
                    if isinstance(raw_page, bool) or not isinstance(raw_page, int) or raw_page < 1:
                        continue
                    if page_range is not None:
                        if raw_page < page_range[0] or raw_page > page_range[1]:
                            continue
                    clean_text = self._clean_pdf_text(str(p.get("text") or ""))
                    if not clean_text:
                        continue
                    if need_content_filter and chapter_cue_low:
                        if chapter_cue_low not in clean_text.lower() and chapter_cue_low not in m_title.lower():
                            continue
                    for piece in self._split_long_text(clean_text, max_single_chars):
                        raw_units.append({
                            "material_id": mid,
                            "material_title": m_title,
                            "file_type": "pdf",
                            "page": raw_page,
                            "section_type": None,
                            "section_index": None,
                            "location_label": format_source_location_label(file_type="pdf", page=raw_page),
                            "text": piece,
                            "excerpt": piece[:200].replace("\n", " ").strip(),
                            "style": None,
                        })
            else:
                sections = content.get("sections") or []
                in_target = not need_content_filter
                seen_match = False
                docx_candidates: List[Dict[str, Any]] = []
                for sec in sections:
                    if not isinstance(sec, dict):
                        continue
                    sec_type = _clean_str(sec.get("type")).lower() or "paragraph"
                    if sec_type not in ("heading", "paragraph", "table"):
                        sec_type = "paragraph"
                    raw_idx = sec.get("index")
                    if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 1:
                        continue
                    sec_text = self._normalize_docx_section_text(sec)
                    if not sec_text:
                        continue
                    if need_content_filter and chapter_cue_low:
                        if sec_type == "heading":
                            if chapter_cue_low in sec_text.lower():
                                in_target = True
                                seen_match = True
                            elif seen_match:
                                style_str = _clean_str(sec.get("style")).lower()
                                if "1" in style_str or re.match(
                                    r"^(?:第[一二三四五六七八九十0-9]+章|chapter\s+\d+|ch\s*\d+)",
                                    sec_text.lower(),
                                ):
                                    in_target = False
                        if not in_target:
                            continue
                    loc_label = format_source_location_label(
                        file_type="docx",
                        section_type=sec_type,
                        section_index=raw_idx,
                    )
                    for piece in self._split_long_text(sec_text, max_single_chars):
                        docx_candidates.append({
                            "material_id": mid,
                            "material_title": m_title,
                            "file_type": "docx",
                            "page": None,
                            "section_type": sec_type,
                            "section_index": raw_idx,
                            "location_label": loc_label,
                            "text": piece,
                            "excerpt": piece[:200].replace("\n", " ").strip(),
                            "style": _clean_str(sec.get("style")) or None,
                        })
                raw_units.extend(docx_candidates)

            added = len(raw_units) - before_cnt
            if added > 0:
                material_info_list.append({
                    "material_id": mid,
                    "title": m_title,
                    "file_type": eff_ft,
                    "subject": m_subj,
                    "chapter": m_chap,
                    "page_count": len(content.get("pages") or []) if eff_ft == "pdf" else None,
                    "section_count": len(content.get("sections") or []) if eff_ft == "docx" else 0,
                    "covered_units_count": added,
                })

        for idx, unit in enumerate(raw_units, start=1):
            unit["unit_id"] = f"U{idx}"
        return raw_units, material_info_list

    def _build_batches(self, units: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        batches: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []
        cur_chars = 0
        for u in units:
            u_len = len(u["text"]) + 120
            if current and (
                len(current) >= self._max_units_per_batch
                or (cur_chars + u_len) > self._batch_char_limit
            ):
                batches.append(current)
                current = []
                cur_chars = 0
            current.append(u)
            cur_chars += u_len
        if current:
            batches.append(current)
        return batches

    # ==================== 既有教材重點筆記唯讀輔助整合 ====================

    def _load_auxiliary_study_notes(
        self,
        *,
        workspace_id: Optional[str],
        owner_user_id: Optional[str],
        subject_id: Optional[str],
        subject_name: str,
        chapter_id: Optional[str],
        material_ids: List[str],
    ) -> Tuple[List[Dict[str, Any]], str]:
        """唯讀讀取同範圍已保存之教材重點筆記（呼叫統一共用介面，正確讀取核心概念、公式、易混淆觀念與手動補充）"""
        if self._study_note_service is None:
            return [], ""
        if hasattr(self._study_note_service, "get_auxiliary_notes_context"):
            try:
                return self._study_note_service.get_auxiliary_notes_context(
                    workspace_id=workspace_id,
                    owner_user_id=owner_user_id,
                    subject_id=subject_id,
                    subject_name=subject_name,
                    chapter_id=chapter_id,
                    material_ids=material_ids,
                )
            except Exception as exc:
                logger.warning("查詢輔助教材重點筆記失敗（將略過筆記輔助）：%s", exc)
                return [], ""
        return [], ""

    # ==================== 個人學習紀錄與弱點整合（唯讀＋嚴格隔離） ====================

    def _record_belongs_to_owner(
        self,
        record: Dict[str, Any],
        *,
        owner_user_id: Optional[str],
        workspace_id: Optional[str],
        workspace_owned_by_caller: bool,
    ) -> bool:
        if not isinstance(record, dict):
            return False
        meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        rec_owner = _clean_str(record.get("owner_user_id") or meta.get("owner_user_id")) or None
        if owner_user_id is None:
            return rec_owner is None
        if rec_owner is not None:
            return rec_owner == owner_user_id
        # 若為單人舊資料（無 owner_user_id），僅在明確屬於該使用者擁有之 Workspace 內才納入，避免全域跨使用者洩漏
        return bool(workspace_id is not None and workspace_owned_by_caller)

    @staticmethod
    def _matches_chapter_fallback(
        record: Dict[str, Any],
        *,
        chapter_id: Optional[str],
        chapter_name: str,
    ) -> bool:
        if chapter_id:
            return _clean_str(record.get("chapter_id")) == chapter_id
        if not chapter_name:
            return True
        cname_low = chapter_name.lower()
        candidates = [
            _clean_str(record.get("chapter_name")),
            _clean_str(record.get("chapter")),
            _clean_str(record.get("topic")),
            _clean_str(record.get("unit_or_concept")),
        ]
        for c in candidates:
            if c and (c.lower() == cname_low or cname_low in c.lower()):
                return True
        return False

    def _collect_personal_learning_context(
        self,
        *,
        workspace_id: Optional[str],
        owner_user_id: Optional[str],
        subject_id: Optional[str],
        subject_name: str,
        chapter_id: Optional[str],
        chapter_name: str,
    ) -> Dict[str, Any]:
        """唯讀收集本章節之個人錯題、練習紀錄與學習診斷，誠實判斷個人化或一般複習模式"""
        ws_owner = self._get_workspace_owner(workspace_id)
        ws_owned_by_caller = bool(
            workspace_id is not None and owner_user_id is not None and ws_owner == owner_user_id
        )

        # 1. 讀取錯題紀錄（嚴格限制 Workspace / Subject / Chapter / Owner）
        raw_wrongs: List[Dict[str, Any]] = []
        if self._wrong_question_service is not None:
            try:
                raw_wrongs = list(
                    self._wrong_question_service.list_wrong_questions(
                        subject=subject_name if not subject_id else None,
                        subject_id=subject_id,
                        chapter_id=chapter_id,
                        workspace_id=workspace_id,
                        global_only=(workspace_id is None),
                    )
                    or []
                )
                # 若以 subject_id 查無資料，檢查同 Workspace 下尚未回填 subject_id 的舊資料（同科目名稱）
                if not raw_wrongs and subject_id and subject_name:
                    legacy_wrongs = list(
                        self._wrong_question_service.list_wrong_questions(
                            subject=subject_name,
                            chapter_id=chapter_id,
                            workspace_id=workspace_id,
                            global_only=(workspace_id is None),
                        )
                        or []
                    )
                    raw_wrongs = [
                        w for w in legacy_wrongs
                        if not w.get("subject_id") or w.get("subject_id") == subject_id
                    ]
            except Exception as exc:
                logger.warning("讀取章節錯題紀錄失敗：%s", exc)
                raw_wrongs = []

        scoped_wrongs: List[Dict[str, Any]] = []
        for w in raw_wrongs:
            if not self._record_belongs_to_owner(
                w,
                owner_user_id=owner_user_id,
                workspace_id=workspace_id,
                workspace_owned_by_caller=ws_owned_by_caller,
            ):
                continue
            if not self._matches_chapter_fallback(w, chapter_id=chapter_id, chapter_name=chapter_name):
                continue
            scoped_wrongs.append(w)

        active_wrongs = [
            w for w in scoped_wrongs
            if _clean_str(w.get("status")).lower() not in ("已掌握", "mastered", "deleted", "archived")
        ]

        # 2. 讀取練習紀錄（嚴格區分正式已批改題目與 needs_review）
        raw_practices: List[Dict[str, Any]] = []
        if self._practice_service is not None:
            try:
                raw_practices = list(
                    self._practice_service.list_practice_records(
                        subject=subject_name if not subject_id else None,
                        subject_id=subject_id,
                        chapter_id=chapter_id,
                        workspace_id=workspace_id,
                        global_only=(workspace_id is None),
                    )
                    or []
                )
                if not raw_practices and subject_id and subject_name:
                    legacy_pr = list(
                        self._practice_service.list_practice_records(
                            subject=subject_name,
                            chapter_id=chapter_id,
                            workspace_id=workspace_id,
                            global_only=(workspace_id is None),
                        )
                        or []
                    )
                    raw_practices = [
                        r for r in legacy_pr
                        if not r.get("subject_id") or r.get("subject_id") == subject_id
                    ]
            except Exception as exc:
                logger.warning("讀取章節練習紀錄失敗：%s", exc)
                raw_practices = []

        scoped_practices: List[Dict[str, Any]] = []
        for r in raw_practices:
            if not self._record_belongs_to_owner(
                r,
                owner_user_id=owner_user_id,
                workspace_id=workspace_id,
                workspace_owned_by_caller=ws_owned_by_caller,
            ):
                continue
            if not self._matches_chapter_fallback(r, chapter_id=chapter_id, chapter_name=chapter_name):
                continue
            scoped_practices.append(r)

        graded_records: List[Dict[str, Any]] = []
        needs_review_count = 0
        for r in scoped_practices:
            st = _clean_str(r.get("status")).lower()
            gst = _clean_str(
                r.get("grading_status") or (r.get("grading_result") or {}).get("grading_status")
            ).lower()
            if st == "needs_review" or gst == "needs_review":
                needs_review_count += 1
                continue
            is_correct = r.get("is_correct")
            if isinstance(is_correct, bool):
                graded_records.append(r)

        graded_count = len(graded_records)
        correct_count = sum(1 for r in graded_records if r.get("is_correct") is True)
        accuracy_rate = round((correct_count / graded_count) * 100.0, 2) if graded_count > 0 else None

        # 3. 讀取學習診斷弱點（多使用者全域模式避免讀取未分使用者的共享診斷）
        diag_weaknesses: List[Dict[str, Any]] = []
        can_query_diagnosis = (
            self._diagnosis_service is not None
            and (owner_user_id is None or ws_owned_by_caller)
        )
        if can_query_diagnosis:
            try:
                diag = self._diagnosis_service.diagnose(
                    workspace_id=workspace_id,
                    subject=subject_name or None,
                    subject_id=subject_id,
                    global_only=(workspace_id is None),
                )
            except Exception as exc:
                logger.warning("呼叫 LearningDiagnosisService 失敗：%s", exc)
                diag = None

            if isinstance(diag, dict):
                target_cname_low = chapter_name.lower()
                for item in (diag.get("chapter_performance") or []) + (diag.get("concept_performance") or []):
                    if not isinstance(item, dict):
                        continue
                    d_status = _clean_str(item.get("diagnosis_status")).lower()
                    if d_status not in ("weakness", "needs_attention"):
                        continue
                    item_cid = _clean_str(item.get("chapter_id")) or None
                    item_cname = _clean_str(item.get("chapter") or item.get("chapter_name") or item.get("label"))
                    if chapter_id:
                        if item_cid and item_cid != chapter_id:
                            continue
                        if not item_cid and target_cname_low and target_cname_low not in item_cname.lower():
                            continue
                    elif target_cname_low:
                        if target_cname_low not in item_cname.lower() and target_cname_low not in _clean_str(item.get("label")).lower():
                            continue
                    if item.get("item_type") == "concept" and item.get("concept"):
                        item_label = _clean_str(item.get("concept"))
                    else:
                        item_label = _clean_str(
                            item.get("label") or item.get("concept") or item.get("chapter") or "章節弱點"
                        )
                    diag_weaknesses.append({
                        "item_key": _clean_str(item.get("item_key") or item.get("chapter_id") or item.get("concept_id")),
                        "label": item_label,
                        "diagnosis_status": d_status,
                        "accuracy_rate": item.get("accuracy_rate"),
                        "attempt_count": int(item.get("attempt_count") or 0),
                        "wrong_count": int(item.get("wrong_count") or 0),
                        "primary_error_label": _clean_str(item.get("primary_error_label") or item.get("primary_error_type")),
                        "diagnosis_reason": _clean_str(item.get("diagnosis_reason") or item.get("summary")),
                    })

        # 4. 整理關聯錯題完整權威明細（串接 PracticeService 取回使用者真實作答與批改回饋）與優先複習重點
        latest_wrong_practice_by_ref: Dict[str, Dict[str, Any]] = {}
        for pr in sorted(
            graded_records,
            key=lambda x: str(x.get("completed_at") or x.get("created_at") or ""),
        ):
            if pr.get("is_correct") is False:
                qref = _clean_str(pr.get("question_ref"))
                if qref:
                    latest_wrong_practice_by_ref[qref] = pr

        related_wrongs: List[Dict[str, Any]] = []
        active_wrongs_sorted = sorted(
            active_wrongs,
            key=lambda x: (-int(x.get("wrong_count") or 1), str(x.get("updated_at") or "")),
        )
        for w in active_wrongs_sorted[:10]:
            q_snap = (
                w.get("snapshot")
                if isinstance(w.get("snapshot"), dict)
                else (w.get("question_snapshot") if isinstance(w.get("question_snapshot"), dict) else {})
            )
            rubric = q_snap.get("grading_rubric") if isinstance(q_snap.get("grading_rubric"), dict) else {}
            qref = _clean_str(w.get("question_ref"))
            matched_pr = latest_wrong_practice_by_ref.get(qref) or {}
            pr_grading = (
                matched_pr.get("grading_result")
                if isinstance(matched_pr.get("grading_result"), dict)
                else {}
            )

            full_stem = _clean_str(
                w.get("stem")
                or q_snap.get("stem")
                or q_snap.get("question_text")
                or w.get("topic")
                or qref
            )
            options = [str(o).strip() for o in (q_snap.get("options") or w.get("options") or []) if str(o).strip()][:8]
            user_answer = _clean_str(
                matched_pr.get("user_answer")
                or pr_grading.get("user_answer")
                or w.get("last_user_answer")
                or w.get("user_answer")
            )
            correct_answer = _clean_str(
                q_snap.get("correct_answer")
                or pr_grading.get("correct_answer")
                or w.get("correct_answer")
            )
            explanation = _clean_str(
                q_snap.get("explanation")
                or pr_grading.get("detailed_explanation")
                or pr_grading.get("explanation")
            )
            sol_steps = [
                str(s).strip()
                for s in (q_snap.get("solution_steps") or w.get("solution_steps") or [])
                if str(s).strip()
            ][:10]
            key_points = [str(k).strip() for k in (rubric.get("key_points") or []) if str(k).strip()][:8]
            common_mistakes = [str(m).strip() for m in (rubric.get("common_mistakes") or []) if str(m).strip()][:8]
            grading_feedback = _clean_str(pr_grading.get("feedback"))
            mat_cites = list(q_snap.get("material_citations") or [])

            concepts_raw = q_snap.get("concepts") or w.get("concept_names") or w.get("concepts") or []
            if not concepts_raw and w.get("topic"):
                concepts_raw = [w.get("topic")]
            related_wrongs.append({
                "wrong_id": _clean_str(w.get("wrong_id")),
                "question_ref": qref,
                "stem_preview": full_stem[:180],
                "full_stem": full_stem[:1200],
                "options": options,
                "user_answer": user_answer,
                "correct_answer": correct_answer,
                "explanation": explanation[:1000],
                "solution_steps": sol_steps,
                "key_points": key_points,
                "common_mistakes": common_mistakes,
                "grading_feedback": grading_feedback[:500],
                "material_citations": mat_cites,
                "wrong_count": max(1, int(w.get("wrong_count") or 1)),
                "status": _clean_str(w.get("status")) or "unreviewed",
                "mistake_reason": _clean_str(w.get("mistake_reason") or w.get("error_type")),
                "concepts": [str(c).strip() for c in concepts_raw if str(c).strip()][:6],
            })

        priority_topics: List[Dict[str, Any]] = []
        seen_topics = set()
        for dw in diag_weaknesses:
            lbl = dw["label"]
            if lbl and lbl.lower() not in seen_topics:
                seen_topics.add(lbl.lower())
                acc_txt = f"正確率 {dw['accuracy_rate']}%" if dw.get("accuracy_rate") is not None else "答題表現偏弱"
                err_txt = f"，常見錯誤：{dw['primary_error_label']}" if dw.get("primary_error_label") else ""
                priority_topics.append({
                    "topic": lbl,
                    "reason": f"學習診斷標記為 {dw['diagnosis_status']}（{acc_txt}，錯題 {dw['wrong_count']} 次{err_txt}）",
                    "suggested_action": "重新檢視教材定義與例題條件，再透過本章節弱點練習驗證理解。",
                    "evidence_type": "learning_diagnosis",
                    "sources": [],
                    "citation_status": "unverified",
                })

        for rw in related_wrongs:
            topic_name = (rw["concepts"][0] if rw["concepts"] else "") or rw["stem_preview"][:48] or "章節錯題重點"
            key_low = topic_name.lower()
            if key_low in seen_topics:
                continue
            seen_topics.add(key_low)
            reason_bit = f"（原因：{rw['mistake_reason']}）" if rw["mistake_reason"] else ""
            priority_topics.append({
                "topic": topic_name,
                "reason": f"本章節個人錯題紀錄累計答錯 {rw['wrong_count']} 次{reason_bit}",
                "suggested_action": "對照核心觀念與易混淆區分，重新演練同概念題目。",
                "evidence_type": "wrong_question",
                "sources": [],
                "citation_status": "unverified",
            })

        # 5. 誠實判定 4 種學習資料狀態（永不單憑無錯題假稱精熟）
        has_personal_weakness = bool(related_wrongs or diag_weaknesses)
        if has_personal_weakness:
            learning_data_status = "sufficient"
            personalization_mode = "personalized"
            status_notice = (
                f"已整合您在本章節的學習紀錄（未解決錯題 {len(related_wrongs)} 題、學習診斷弱點 {len(diag_weaknesses)} 項），"
                "以下內容將優先針對個人弱點加強說明。"
            )
        elif graded_count == 0:
            learning_data_status = "unattempted"
            personalization_mode = "general_review"
            nr_hint = f"（另有 {needs_review_count} 題待複核，不納入弱點或正確率統計）" if needs_review_count else ""
            status_notice = (
                f"目前在本章節尚無已批改作答與錯題紀錄{nr_hint}，以下提供一般章節複習內容；"
                "完成複習練習後系統將自動建立個人弱點分析。"
            )
        elif graded_count < self.MIN_SAMPLES_FOR_DIAGNOSIS:
            learning_data_status = "insufficient_data"
            personalization_mode = "general_review"
            status_notice = (
                f"本章節目前僅有 {graded_count} 筆有效作答紀錄（少於診斷樣本門檻 {self.MIN_SAMPLES_FOR_DIAGNOSIS} 題），"
                "尚不足以判定個人弱點或精熟度，以下採一般章節複習模式。"
            )
        else:
            learning_data_status = "no_wrong_but_not_mastered"
            personalization_mode = "general_review"
            status_notice = (
                f"本章節目前有 {graded_count} 筆有效作答且無未解決錯題，但系統不會僅因無錯題就判定您已完全精熟；"
                "以下提供完整一般章節複習，建議持續透過不同題型檢驗核心觀念。"
            )

        focus_payload = {
            "personalization_mode": personalization_mode,
            "learning_data_status": learning_data_status,
            "status_notice": status_notice,
            "chapter_stats": {
                "graded_attempt_count": graded_count,
                "needs_review_count": needs_review_count,
                "wrong_question_count": len(related_wrongs),
                "accuracy_rate": accuracy_rate,
                "mastery_claimed": False,
            },
            "priority_topics": priority_topics,
            "related_wrong_questions": related_wrongs,
            "diagnosis_weaknesses": diag_weaknesses,
        }

        prompt_lines = [
            f"個人化模式：{personalization_mode}（資料狀態：{learning_data_status}）",
            f"統計：已批改 {graded_count} 題，正確率 {accuracy_rate if accuracy_rate is not None else '尚無'}%，"
            f"未解決錯題 {len(related_wrongs)} 題，診斷弱點 {len(diag_weaknesses)} 項（待複核 {needs_review_count} 題不計入）。",
        ]
        for pt in priority_topics[:6]:
            prompt_lines.append(f"- 弱點主題：{_sanitize_prompt_block(pt['topic'])}｜原因：{_sanitize_prompt_block(pt['reason'])}")
        for idx_w, rw in enumerate(related_wrongs[:6], start=1):
            prompt_lines.append(
                f"- 錯題 #{idx_w} [wrong_id={rw['wrong_id']}｜概念={'、'.join(rw['concepts'])}]\n"
                f"  題目：{_sanitize_prompt_block(rw['full_stem'])}\n"
                + (f"  選項：{_sanitize_prompt_block(' / '.join(rw['options']))}\n" if rw["options"] else "")
                + f"  學生作答：{_sanitize_prompt_block(rw['user_answer'] or '未記錄')}｜"
                + f"正確答案：{_sanitize_prompt_block(rw['correct_answer'] or '未提供')}\n"
                + (f"  錯因紀錄：{_sanitize_prompt_block(rw['mistake_reason'])}\n" if rw["mistake_reason"] else "")
                + (f"  題庫解析：{_sanitize_prompt_block(rw['explanation'][:300])}\n" if rw["explanation"] else "")
                + (f"  解題步驟：{_sanitize_prompt_block(' → '.join(rw['solution_steps'][:5]))}\n" if rw["solution_steps"] else "")
                + (f"  常見錯誤：{_sanitize_prompt_block('；'.join(rw['common_mistakes'][:3]))}" if rw["common_mistakes"] else "")
            )

        return {
            "focus_payload": focus_payload,
            "prompt_context": "\n".join(prompt_lines),
        }

    # ==================== 來源驗證與 Prompt 建構 ====================

    @staticmethod
    def _resolve_verified_sources(
        raw_unit_ids: Any,
        unit_map: Dict[str, Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], str]:
        """嚴格依原始教材 unit_map 驗證來源；任何虛構或無法對應之 ID 一律拒絕並標為 unverified"""
        if not isinstance(raw_unit_ids, list):
            return [], "unverified"
        sources: List[Dict[str, Any]] = []
        seen = set()
        for uid in raw_unit_ids:
            uid_s = _clean_str(uid)
            unit = unit_map.get(uid_s)
            if not unit:
                continue
            ref = build_source_ref({
                "material_id": unit["material_id"],
                "material_title": unit["material_title"],
                "file_type": unit["file_type"],
                "page": unit["page"],
                "section_type": unit["section_type"],
                "section_index": unit["section_index"],
                "location_label": unit["location_label"],
                "excerpt": unit["excerpt"],
                "verified": True,
            })
            key = source_ref_dedup_key(ref)
            if key not in seen:
                seen.add(key)
                sources.append(ref)
        return (sources, "cited") if sources else ([], "unverified")

    @staticmethod
    def _extract_user_note_supplements(referenced_notes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """由輔助 StudyNote 提取使用者手動編輯重點，確保雲端 AI 與本地模式皆完整尊重並呈現使用者修訂"""
        supps: List[Dict[str, Any]] = []
        for rn in (referenced_notes or []):
            if not isinstance(rn, dict):
                continue
            excerpt = _clean_str(rn.get("user_edited_excerpt"))
            if excerpt:
                supps.append({
                    "note_id": _clean_str(rn.get("note_id")),
                    "title": _clean_str(rn.get("title")) or "使用者手動筆記",
                    "version": int(rn.get("version") or 1),
                    "edit_note": _clean_str(rn.get("edit_note")),
                    "content": excerpt,
                })
        return supps

    @staticmethod
    def _build_batch_prompt(
        *,
        subject_name: str,
        chapter_name: str,
        batch_index: int,
        total_batches: int,
        batch_units: List[Dict[str, Any]],
        auxiliary_notes_text: str,
        personal_context_text: str,
        rolling_context: Optional[Dict[str, Any]] = None,
    ) -> str:
        unit_blocks: List[str] = []
        for u in batch_units:
            unit_blocks.append(
                f"[{u['unit_id']}] {u['material_title']} | {u['location_label']}\n"
                f"{_sanitize_prompt_block(u['text'])}"
            )
        aux_block = (
            f"<AUXILIARY_STUDY_NOTES>\n{auxiliary_notes_text}\n</AUXILIARY_STUDY_NOTES>\n"
            if auxiliary_notes_text
            else ""
        )
        roll_block = ""
        if isinstance(rolling_context, dict) and (rolling_context.get("active_theme") or rolling_context.get("recent_concepts")):
            roll_block = (
                f"前一批次脈絡：主題「{_sanitize_prompt_block(str(rolling_context.get('active_theme') or ''))}」，"
                f"已涵蓋概念：{_sanitize_prompt_block('、'.join(rolling_context.get('recent_concepts') or []))}\n\n"
            )
        return (
            "你是 StudyFlow 大學專業課程 AI 教學助教，請為學生建立真正具有教學價值的「個人化章節複習」，而不是逐頁標題堆疊或原文濃縮。\n"
            "【嚴格教學與防幻覺規範】\n"
            "1. 只能依據 <MATERIAL_BATCH> 中的真實教材內容整理，無法確認的內容不可自行編造。\n"
            "2. 每個條目都必須提供 source_unit_ids（陣列，僅能填入 <MATERIAL_BATCH> 實際出現的 [U編號]）。\n"
            "3. 知識架構必須歸納真正的章節主題、核心概念、子概念、前置知識與應用情境；嚴格過濾講師姓名、投影片裝飾字、純練習題頁、Example/Note 標籤。\n"
            "4. 公式整理必須嚴格區分：\n"
            "   - important_formulas_and_calculations：只放真正的數學／統計／演算法公式，並附符號意義、成立條件、適用情境、判斷何時使用、計算步驟與完整範例。\n"
            "   - symbol_definitions：符號與變數定義（如 P(A) = marginal probability）。\n"
            "   - event_definitions：事件定義（如 A = 某事件），絕不可放入公式清單。\n"
            "   - incomplete_or_unverified_formulas：教材中不完整或 PDF 斷裂無法確認的公式，標示待確認原因，不可自行補造。\n"
            "5. common_misconceptions（概念比較）：只有在教材證據足夠時才建立；必須寫出兩者定義、核心區分維度（如是否考慮順序）、如何判斷題目、公式差異、具體例題與常見錯誤；禁止使用「容易忽略前提條件」等空泛套話。\n"
            "6. examples_and_applications（完整例題解析）：盡可能完整包含題目、已知條件、題目要求、解題觀念、為什麼選這個公式、逐步計算、最終答案與常見錯誤；若教材只有題目沒有解答，AI 可推導完整解法但 answer_source 必須明確標為 \"ai_derived\"（教材原解則為 \"material_original\"），絕不可把 AI 推導假裝成教材原解。\n"
            "7. <AUXILIARY_STUDY_NOTES> 若含使用者手動編輯重點，必須尊重並融入整理；但所有教材知識條目仍須對應 <MATERIAL_BATCH> 的 source_unit_ids。\n"
            "8. 若 <PERSONAL_WEAKNESS_CONTEXT> 含真實錯題，請在 wrong_question_tutorials 提供針對學生實際錯答的深度教學與一道全新相似練習題（含答案與解析）；若無錯題或資料不足，絕不可宣稱學生已經精熟。\n"
            "9. 只輸出合法 JSON 物件，不要輸出多餘解釋文字。\n\n"
            f"科目：{_sanitize_prompt_block(subject_name or '未指定科目')}｜"
            f"章節：{_sanitize_prompt_block(chapter_name or '整體範圍')}｜"
            f"批次：{batch_index}/{total_batches}\n\n"
            f"{roll_block}"
            f"<PERSONAL_WEAKNESS_CONTEXT>\n{personal_context_text}\n</PERSONAL_WEAKNESS_CONTEXT>\n\n"
            f"{aux_block}"
            "<MATERIAL_BATCH>\n"
            + "\n\n".join(unit_blocks)
            + "\n</MATERIAL_BATCH>\n\n"
            "請輸出以下 JSON 結構：\n"
            "{\n"
            '  "chapter_learning_structure": {\n'
            '    "chapter_theme": "本章核心主題",\n'
            '    "overview": "本章節知識脈絡總覽",\n'
            '    "prerequisites": ["前置知識"],\n'
            '    "application_scenarios": ["應用情境"],\n'
            '    "source_unit_ids": ["U1"],\n'
            '    "knowledge_hierarchy": [{"core_concept": "核心概念模組", "sub_concepts": ["子概念"], "prerequisites": ["前置"], "application_scenarios": ["應用"], "summary": "模組核心脈絡", "source_unit_ids": ["U1"]}],\n'
            '    "learning_sequence": [{"topic": "核心單元主題", "summary": "學習重點", "source_unit_ids": ["U1"]}],\n'
            '    "concept_relationships": [{"from_concept": "觀念A", "to_concept": "觀念B", "relationship": "具體關聯說明", "source_unit_ids": ["U1"]}]\n'
            "  },\n"
            '  "core_concepts": [{"term": "核心概念", "definition": "精確定義", "why_needed": "為什麼需要這個概念", "core_principle": "核心原理", "applicable_scenarios": "適用情境", "problem_solving_cue": "解題時如何判斷", "related_concepts": ["關聯概念"], "key_understanding": "核心要點", "source_unit_ids": ["U1"]}],\n'
            '  "important_formulas_and_calculations": [{"formula": "真正公式", "symbol_notes": "符號意義", "conditions": "成立條件", "applicability": "適用情境", "when_to_use": "判斷何時使用", "calculation_steps": ["步驟1", "步驟2"], "worked_example": "完整計算範例", "verification_status": "verified", "source_unit_ids": ["U1"]}],\n'
            '  "symbol_definitions": [{"symbol": "符號", "meaning": "符號意義", "source_unit_ids": ["U1"]}],\n'
            '  "event_definitions": [{"symbol": "A", "meaning": "事件定義", "source_unit_ids": ["U1"]}],\n'
            '  "incomplete_or_unverified_formulas": [{"raw_expression": "不完整公式原文", "pending_reason": "待確認原因", "source_unit_ids": ["U1"]}],\n'
            '  "common_misconceptions": [{"concept_a": "概念A", "concept_b": "概念B", "definition_a": "A定義", "definition_b": "B定義", "key_dimension": "核心區分維度", "difference": "具體差異", "how_to_distinguish": "解題判斷方法", "formula_difference": "公式差異", "concrete_example": "具體對照例題", "common_mistakes": ["具體常見錯誤"], "source_unit_ids": ["U1"]}],\n'
            '  "examples_and_applications": [{"title": "例題標題", "problem_statement": "完整題目", "given_conditions": "已知條件", "question_goal": "題目要求", "solving_concept": "解題觀念", "why_choose_formula": "為什麼選此公式", "solution_steps": ["步驟1", "步驟2"], "final_answer": "最終答案", "answer_source": "material_original", "common_mistakes": "常見錯誤", "source_unit_ids": ["U1"]}],\n'
            '  "weakness_guidance": [{"topic": "弱點觀念", "reason": "加強理由", "suggested_action": "具體複習步驟", "source_unit_ids": ["U1"]}],\n'
            '  "wrong_question_tutorials": [{"wrong_id": "對應錯題ID", "concept_focus": "弱點概念", "error_analysis": "針對學生實際錯答的具體錯因分析", "correct_concept": "正確觀念教學", "step_by_step_solution": ["完整步驟1", "步驟2"], "pitfalls_to_avoid": ["容易再犯處"], "similar_practice_question": {"stem": "一道全新相似練習題題幹", "options": ["A) ...", "B) ...", "C) ...", "D) ..."], "answer": "正確答案", "explanation": "完整解析"}, "source_unit_ids": ["U1"]}]\n'
            "}"
        )

    def _parse_ai_batch_output(
        self,
        raw: Dict[str, Any],
        unit_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """將單批 AI JSON 轉為嚴格驗證來源之深度結構化區塊"""
        if not isinstance(raw, dict):
            return {}

        st_raw = raw.get("chapter_learning_structure") if isinstance(raw.get("chapter_learning_structure"), dict) else {}
        ov_srcs, ov_cst = self._resolve_verified_sources(st_raw.get("source_unit_ids"), unit_map)
        hier_list = []
        for hm in (st_raw.get("knowledge_hierarchy") or []):
            if not isinstance(hm, dict):
                continue
            srcs, cst = self._resolve_verified_sources(hm.get("source_unit_ids"), unit_map)
            hier_list.append({
                "core_concept": _clean_str(hm.get("core_concept")),
                "sub_concepts": [str(x).strip() for x in (hm.get("sub_concepts") or []) if str(x).strip()],
                "prerequisites": [str(x).strip() for x in (hm.get("prerequisites") or []) if str(x).strip()],
                "application_scenarios": [str(x).strip() for x in (hm.get("application_scenarios") or []) if str(x).strip()],
                "summary": _clean_str(hm.get("summary")),
                "sources": srcs,
                "citation_status": cst,
            })
        seq_list = []
        for s in (st_raw.get("learning_sequence") or []):
            if not isinstance(s, dict):
                continue
            srcs, cst = self._resolve_verified_sources(s.get("source_unit_ids"), unit_map)
            seq_list.append({
                "topic": _clean_str(s.get("topic")),
                "summary": _clean_str(s.get("summary")),
                "sources": srcs,
                "citation_status": cst,
            })
        rel_list = []
        for r in (st_raw.get("concept_relationships") or []):
            if not isinstance(r, dict):
                continue
            srcs, cst = self._resolve_verified_sources(r.get("source_unit_ids"), unit_map)
            rel_list.append({
                "from_concept": _clean_str(r.get("from_concept")),
                "to_concept": _clean_str(r.get("to_concept")),
                "relationship": _clean_str(r.get("relationship")),
                "sources": srcs,
                "citation_status": cst,
            })

        concepts = []
        for c in (raw.get("core_concepts") or []):
            if not isinstance(c, dict):
                continue
            srcs, cst = self._resolve_verified_sources(c.get("source_unit_ids"), unit_map)
            concepts.append({
                "term": _clean_str(c.get("term")),
                "definition": _clean_str(c.get("definition")),
                "why_needed": _clean_str(c.get("why_needed")),
                "core_principle": _clean_str(c.get("core_principle")),
                "applicable_scenarios": _clean_str(c.get("applicable_scenarios")),
                "problem_solving_cue": _clean_str(c.get("problem_solving_cue")),
                "related_concepts": [str(x).strip() for x in (c.get("related_concepts") or []) if str(x).strip()],
                "key_understanding": _clean_str(c.get("key_understanding") or c.get("core_principle")),
                "sources": srcs,
                "citation_status": cst,
            })

        formulas = []
        for f in (raw.get("important_formulas_and_calculations") or []):
            if not isinstance(f, dict):
                continue
            srcs, cst = self._resolve_verified_sources(f.get("source_unit_ids"), unit_map)
            worked = _clean_str(f.get("worked_example") or f.get("calculation_example"))
            formulas.append({
                "formula": _clean_str(f.get("formula")),
                "symbol_notes": _clean_str(f.get("symbol_notes")),
                "conditions": _clean_str(f.get("conditions")),
                "applicability": _clean_str(f.get("applicability")),
                "when_to_use": _clean_str(f.get("when_to_use")),
                "calculation_steps": [str(x).strip() for x in (f.get("calculation_steps") or []) if str(x).strip()],
                "calculation_example": worked,
                "worked_example": worked,
                "verification_status": _clean_str(f.get("verification_status")) or "verified",
                "pending_reason": _clean_str(f.get("pending_reason")),
                "sources": srcs,
                "citation_status": cst,
            })

        symbol_defs = []
        for sd in (raw.get("symbol_definitions") or []):
            if not isinstance(sd, dict):
                continue
            srcs, cst = self._resolve_verified_sources(sd.get("source_unit_ids"), unit_map)
            symbol_defs.append({
                "symbol": _clean_str(sd.get("symbol")),
                "meaning": _clean_str(sd.get("meaning")),
                "sources": srcs,
                "citation_status": cst,
            })

        event_defs = []
        for ed in (raw.get("event_definitions") or []):
            if not isinstance(ed, dict):
                continue
            srcs, cst = self._resolve_verified_sources(ed.get("source_unit_ids"), unit_map)
            event_defs.append({
                "symbol": _clean_str(ed.get("symbol")),
                "meaning": _clean_str(ed.get("meaning")),
                "sources": srcs,
                "citation_status": cst,
            })

        incomplete_fs = []
        for inc in (raw.get("incomplete_or_unverified_formulas") or []):
            if not isinstance(inc, dict):
                continue
            srcs, cst = self._resolve_verified_sources(inc.get("source_unit_ids"), unit_map)
            incomplete_fs.append({
                "raw_expression": _clean_str(inc.get("raw_expression") or inc.get("formula")),
                "pending_reason": _clean_str(inc.get("pending_reason")) or "教材公式不完整，待人工確認",
                "sources": srcs,
                "citation_status": cst,
            })

        misconceptions = []
        for mc in (raw.get("common_misconceptions") or []):
            if not isinstance(mc, dict):
                continue
            srcs, cst = self._resolve_verified_sources(mc.get("source_unit_ids"), unit_map)
            ca = _clean_str(mc.get("concept_a"))
            cb = _clean_str(mc.get("concept_b"))
            cm_list = [str(x).strip() for x in (mc.get("common_mistakes") or []) if str(x).strip()]
            misconceptions.append({
                "concept_a": ca,
                "concept_b": cb,
                "similar_concepts": _clean_str(mc.get("similar_concepts")) or (f"{ca} vs {cb}" if (ca and cb) else ""),
                "definition_a": _clean_str(mc.get("definition_a")),
                "definition_b": _clean_str(mc.get("definition_b")),
                "key_dimension": _clean_str(mc.get("key_dimension")),
                "difference": _clean_str(mc.get("difference")),
                "how_to_distinguish": _clean_str(mc.get("how_to_distinguish")),
                "formula_difference": _clean_str(mc.get("formula_difference")),
                "concrete_example": _clean_str(mc.get("concrete_example")),
                "common_error": _clean_str(mc.get("common_error")) or (cm_list[0] if cm_list else ""),
                "common_mistakes": cm_list,
                "overlooked_conditions": _clean_str(mc.get("overlooked_conditions") or mc.get("how_to_distinguish")),
                "sources": srcs,
                "citation_status": cst,
            })

        examples = []
        for ex in (raw.get("examples_and_applications") or []):
            if not isinstance(ex, dict):
                continue
            srcs, cst = self._resolve_verified_sources(ex.get("source_unit_ids"), unit_map)
            prob = _clean_str(ex.get("problem_statement") or ex.get("scenario"))
            ans_src = _clean_str(ex.get("answer_source")) or "material_original"
            if ans_src not in ("material_original", "ai_derived", "unsolved_in_material"):
                ans_src = "material_original"
            examples.append({
                "title": _clean_str(ex.get("title")),
                "scenario": _clean_str(ex.get("scenario")) or prob,
                "connection_to_concept": _clean_str(ex.get("connection_to_concept") or ex.get("solving_concept")),
                "problem_statement": prob,
                "given_conditions": _clean_str(ex.get("given_conditions")),
                "question_goal": _clean_str(ex.get("question_goal")),
                "solving_concept": _clean_str(ex.get("solving_concept") or ex.get("connection_to_concept")),
                "why_choose_formula": _clean_str(ex.get("why_choose_formula")),
                "solution_steps": [str(s).strip() for s in (ex.get("solution_steps") or []) if str(s).strip()],
                "final_answer": _clean_str(ex.get("final_answer")),
                "answer_source": ans_src,
                "common_mistakes": _clean_str(ex.get("common_mistakes")),
                "sources": srcs,
                "citation_status": cst,
            })

        weakness_guidance = []
        for wg in (raw.get("weakness_guidance") or []):
            if not isinstance(wg, dict):
                continue
            srcs, cst = self._resolve_verified_sources(wg.get("source_unit_ids"), unit_map)
            weakness_guidance.append({
                "topic": _clean_str(wg.get("topic")),
                "reason": _clean_str(wg.get("reason")),
                "suggested_action": _clean_str(wg.get("suggested_action")),
                "evidence_type": "ai_personalized_guidance",
                "sources": srcs,
                "citation_status": cst,
            })

        raw_tutorials = []
        for wt in (raw.get("wrong_question_tutorials") or []):
            if not isinstance(wt, dict):
                continue
            srcs, cst = self._resolve_verified_sources(wt.get("source_unit_ids"), unit_map)
            sim_q = wt.get("similar_practice_question") if isinstance(wt.get("similar_practice_question"), dict) else {}
            sim_stem = _clean_str(sim_q.get("stem"))
            raw_tutorials.append({
                "wrong_id": _clean_str(wt.get("wrong_id")),
                "concept_focus": _clean_str(wt.get("concept_focus")),
                "error_analysis": _clean_str(wt.get("error_analysis")),
                "correct_concept": _clean_str(wt.get("correct_concept")),
                "step_by_step_solution": [str(s).strip() for s in (wt.get("step_by_step_solution") or []) if str(s).strip()],
                "pitfalls_to_avoid": [str(p).strip() for p in (wt.get("pitfalls_to_avoid") or []) if str(p).strip()],
                "similar_practice_question": {
                    "stem": sim_stem,
                    "options": [str(o).strip() for o in (sim_q.get("options") or []) if str(o).strip()],
                    "answer": _clean_str(sim_q.get("answer")),
                    "explanation": _clean_str(sim_q.get("explanation")),
                    "source_type": "cloud_ai_generated" if sim_stem else "unavailable_in_local_mode",
                },
                "sources": srcs,
                "citation_status": cst,
                "tutorial_mode": "cloud_ai_personalized",
            })

        return {
            "chapter_learning_structure": {
                "chapter_theme": _clean_str(st_raw.get("chapter_theme")),
                "overview": _clean_str(st_raw.get("overview")),
                "prerequisites": [str(x).strip() for x in (st_raw.get("prerequisites") or []) if str(x).strip()],
                "application_scenarios": [str(x).strip() for x in (st_raw.get("application_scenarios") or []) if str(x).strip()],
                "knowledge_hierarchy": hier_list,
                "sources": ov_srcs,
                "citation_status": ov_cst,
                "learning_sequence": seq_list,
                "concept_relationships": rel_list,
            },
            "core_concepts": concepts,
            "important_formulas_and_calculations": formulas,
            "symbol_definitions": symbol_defs,
            "event_definitions": event_defs,
            "incomplete_or_unverified_formulas": incomplete_fs,
            "common_misconceptions": misconceptions,
            "examples_and_applications": examples,
            "weakness_guidance": weakness_guidance,
            "wrong_question_tutorials": raw_tutorials,
        }

    def _merge_ai_wrong_tutorials(
        self,
        *,
        related_wrongs: List[Dict[str, Any]],
        ai_tutorials: List[Dict[str, Any]],
        core_concepts: List[Dict[str, Any]],
        formulas: List[Dict[str, Any]],
        units: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """將雲端 AI 產出之個人錯題教學與真實 WrongQuestion/PracticeRecord 權威欄位融合，未覆蓋到的錯題以權威紀錄補齊"""
        base_tutorials = build_local_wrong_question_tutorials(
            related_wrongs,
            core_concepts=core_concepts,
            formulas=formulas,
            units=units,
        )
        if not ai_tutorials:
            return base_tutorials

        ai_by_wid = {t["wrong_id"]: t for t in ai_tutorials if t.get("wrong_id")}
        merged: List[Dict[str, Any]] = []
        for idx, base in enumerate(base_tutorials):
            ai_match = ai_by_wid.get(base["wrong_id"])
            if ai_match is None and idx < len(ai_tutorials) and not ai_tutorials[idx].get("wrong_id"):
                ai_match = ai_tutorials[idx]
            if ai_match is None:
                merged.append(base)
                continue
            combined = copy.deepcopy(base)
            combined["tutorial_mode"] = "cloud_ai_personalized"
            if ai_match.get("concept_focus"):
                combined["concept_focus"] = ai_match["concept_focus"]
            if ai_match.get("error_analysis"):
                combined["error_analysis"] = ai_match["error_analysis"]
            if ai_match.get("correct_concept"):
                combined["correct_concept"] = ai_match["correct_concept"]
            if ai_match.get("step_by_step_solution"):
                combined["step_by_step_solution"] = ai_match["step_by_step_solution"]
            if ai_match.get("pitfalls_to_avoid"):
                combined["pitfalls_to_avoid"] = ai_match["pitfalls_to_avoid"]
            sim_ai = ai_match.get("similar_practice_question") or {}
            if sim_ai.get("stem") and sim_ai.get("answer"):
                combined["similar_practice_question"] = {
                    "stem": sim_ai["stem"],
                    "options": sim_ai.get("options") or [],
                    "answer": sim_ai["answer"],
                    "explanation": sim_ai.get("explanation") or "",
                    "source_type": "cloud_ai_generated",
                }
            if ai_match.get("sources"):
                combined["sources"] = ai_match["sources"]
                combined["citation_status"] = ai_match.get("citation_status") or "cited"
            merged.append(combined)
        return merged

    def _run_cloud_synthesis_and_tutoring(
        self,
        *,
        provider: Optional[str],
        model: Optional[str],
        subject_name: str,
        chapter_name: str,
        parsed_batches: List[Dict[str, Any]],
        personal_context: Dict[str, Any],
        auxiliary_notes_text: str,
        unit_map: Dict[str, Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """跨批知識架構統整＋個人錯題專責教學階段（僅於多批教材或具個人錯題時啟動，失敗時安全降級）"""
        related_wrongs = personal_context["focus_payload"].get("related_wrong_questions") or []
        if len(parsed_batches) <= 1 and not related_wrongs:
            return None

        batch_summaries: List[str] = []
        for idx, pb in enumerate(parsed_batches, start=1):
            st = pb.get("chapter_learning_structure") or {}
            c_names = [c.get("term") for c in (pb.get("core_concepts") or []) if c.get("term")][:8]
            f_names = [f.get("formula") for f in (pb.get("important_formulas_and_calculations") or []) if f.get("formula")][:5]
            batch_summaries.append(
                f"批次 {idx}｜主題：{st.get('chapter_theme') or ''}｜總覽：{str(st.get('overview') or '')[:160]}｜"
                f"核心概念：{'、'.join(c_names)}｜公式：{'；'.join(f_names)}"
            )

        unit_index_lines = [
            f"[{uid}] {u['material_title']} {u['location_label']}：{u['excerpt'][:70]}"
            for uid, u in list(unit_map.items())[:35]
        ]

        prompt = (
            "你是 StudyFlow 大學課程資深教學助教，請根據各批次教材整理結果與學生真實錯題，完成：\n"
            "1. 跨頁統一知識架構（chapter_theme、overview、prerequisites、application_scenarios、knowledge_hierarchy）。\n"
            "2. 針對每一題學生真實錯題（<PERSONAL_WEAKNESS_CONTEXT> 中列出之 wrong_id），撰寫真正能教會學生的個人錯題輔導：\n"
            "   - 針對學生實際錯答指出具體錯誤原因（不可使用空泛套話）\n"
            "   - 講清正確觀念與判斷依據\n"
            "   - 給出完整逐步計算步驟\n"
            "   - 指出下次最容易再犯的陷阱\n"
            "   - 出一道【全新且數值／情境不同】的相似練習題，並附完整答案與解析。\n"
            "3. 所有 source_unit_ids 必須嚴格取自下方教材單元索引（不可捏造）。只輸出合法 JSON。\n\n"
            f"科目：{_sanitize_prompt_block(subject_name or '未指定科目')}｜章節：{_sanitize_prompt_block(chapter_name or '整體範圍')}\n\n"
            + (f"<AUXILIARY_STUDY_NOTES>\n{auxiliary_notes_text[:1200]}\n</AUXILIARY_STUDY_NOTES>\n\n" if auxiliary_notes_text else "")
            + f"<PERSONAL_WEAKNESS_CONTEXT>\n{personal_context['prompt_context']}\n</PERSONAL_WEAKNESS_CONTEXT>\n\n"
            + "【各批次整理摘要】\n" + "\n".join(batch_summaries) + "\n\n"
            + "【可用來源單元索引】\n" + "\n".join(unit_index_lines) + "\n\n"
            "請輸出 JSON：\n"
            "{\n"
            '  "chapter_learning_structure": {\n'
            '    "chapter_theme": "統一章節主題",\n'
            '    "overview": "完整跨頁知識脈絡總覽",\n'
            '    "prerequisites": ["前置知識"],\n'
            '    "application_scenarios": ["應用情境"],\n'
            '    "source_unit_ids": ["U1"],\n'
            '    "knowledge_hierarchy": [{"core_concept": "核心概念", "sub_concepts": ["子概念"], "prerequisites": ["前置"], "application_scenarios": ["應用"], "summary": "核心脈絡", "source_unit_ids": ["U1"]}]\n'
            "  },\n"
            '  "wrong_question_tutorials": [\n'
            '    {"wrong_id": "原錯題ID", "concept_focus": "弱點觀念", "error_analysis": "針對學生錯答之具體原因", "correct_concept": "正確觀念教學", "step_by_step_solution": ["步驟1", "步驟2"], "pitfalls_to_avoid": ["易再犯點"], "similar_practice_question": {"stem": "新相似練習題", "options": ["A) ...", "B) ...", "C) ...", "D) ..."], "answer": "正確答案", "explanation": "完整解析"}, "source_unit_ids": ["U1"]}\n'
            "  ]\n"
            "}"
        )
        try:
            resp = self._llm_client.generate_json(
                prompt,
                temperature=0.2,
                model=model,
                timeout=self._llm_timeout,
                provider=provider or "gemini",
                api_key=None,
                max_tokens=2800,
                expected_type=dict,
            )
            if isinstance(resp, dict):
                return self._parse_ai_batch_output(resp, unit_map)
        except Exception as exc:
            logger.warning("雲端 AI 跨批統整／錯題教學階段失敗（保留既有批次與權威錯題輔導）：%s", exc)
        return None

    # ==================== 本地規則式章節複習備援 ====================

    def _build_local_rule_review_content(
        self,
        *,
        units: List[Dict[str, Any]],
        material_info: List[Dict[str, Any]],
        referenced_notes: List[Dict[str, Any]],
        personal_focus: Dict[str, Any],
        subject_name: str,
        chapter_name: str,
    ) -> Dict[str, Any]:
        """無雲端 AI 或 API 失敗時，建構可靠之本地規則章節複習：
        - 跨整份教材語意主題聚類（不逐頁截斷、不堆疊練習頁／雜訊頁）
        - 嚴格 5 分流公式／符號／事件／待確認公式
        - 完整多頁例題拆解（誠實標示 material_original 或 unsolved_in_material，絕不補造答案）
        - 實證概念比較（零空泛套話）
        - 權威個人錯題輔導（完整呈現原題、學生錯答、錯因、正確觀念與完整步驟，誠實標示本地模式不生成新類題）
        - 完整保留並呈現使用者手動編輯之 StudyNote 補充
        """
        unit_map = {u["unit_id"]: u for u in units}
        first_uid = units[0]["unit_id"]
        first_srcs, first_cst = self._resolve_verified_sources([first_uid], unit_map)

        # 1. 全教材語意聚類知識架構（涵蓋全 65 頁／24 頁，不截斷前 15 頁）
        clustered = cluster_units_into_knowledge_modules(
            units, subject_name=subject_name, chapter_name=chapter_name
        )
        valid_slides = clustered["valid_slides"]
        knowledge_hierarchy = clustered["knowledge_hierarchy"]

        learning_sequence = [
            {
                "topic": mod["core_concept"],
                "summary": (
                    (f"涵蓋：{'、'.join(mod['sub_concepts'][:4])}。" if mod.get("sub_concepts") else "")
                    + (mod.get("summary") or "")
                )[:420],
                "sources": mod.get("sources") or [],
                "citation_status": mod.get("citation_status") or "unverified",
            }
            for mod in knowledge_hierarchy
        ]

        # 2. 沿用升級版 StudyNote 本地抽取取得核心概念、關係與基礎公式，再經 Chapter Review 嚴格 5 分流與淨化
        raw_extracted = StudyNoteService._extract_local_rule_for_units(units)
        clean_note, _ = validate_and_sanitize_note_content(
            raw_extracted, generation_mode="local_rule_fallback"
        )

        concept_relationships = [
            {
                "from_concept": r["from_concept"],
                "to_concept": r["to_concept"],
                "relationship": r["relationship"],
                "sources": r.get("sources") or [],
                "citation_status": r.get("citation_status") or "unverified",
            }
            for r in (clean_note.get("concept_relationships") or [])[:12]
        ]
        # 若教材中未擷取顯性關聯，依知識模組教學先後脈絡建立有頁碼支持的前後銜接關聯
        if not concept_relationships and len(knowledge_hierarchy) >= 2:
            for idx in range(len(knowledge_hierarchy) - 1):
                a_mod = knowledge_hierarchy[idx]
                b_mod = knowledge_hierarchy[idx + 1]
                rel_srcs = (a_mod.get("sources") or [])[:1] + (b_mod.get("sources") or [])[:1]
                concept_relationships.append({
                    "from_concept": a_mod["core_concept"],
                    "to_concept": b_mod["core_concept"],
                    "relationship": f"先掌握「{a_mod['core_concept']}」基礎定義，再銜接至「{b_mod['core_concept']}」。",
                    "sources": rel_srcs,
                    "citation_status": "cited" if rel_srcs else "unverified",
                })
                if len(concept_relationships) >= 6:
                    break

        core_concepts = [
            {
                "term": c["term"],
                "definition": c["definition"],
                "why_needed": "",
                "core_principle": c.get("plain_explanation") or c.get("core_principle") or "",
                "applicable_scenarios": c.get("usage_context") or (f"教材情境：{c['example']}" if c.get("example") else ""),
                "problem_solving_cue": "",
                "related_concepts": [],
                "key_understanding": c.get("plain_explanation") or (f"教材實例：{c['example']}" if c.get("example") else ""),
                "sources": c.get("sources") or [],
                "citation_status": c.get("citation_status") or "unverified",
            }
            for c in (clean_note.get("core_concepts") or [])[:18]
        ]

        # 若雙欄投影片等排版造成行內定義擷取偏少，直接以語意模組的乾淨教材說明補齊核心概念（嚴格附真實來源頁碼）
        if len(core_concepts) < 4:
            existing_c_keys = {re.sub(r"\s+", "", c["term"]).lower() for c in core_concepts}
            for mod in knowledge_hierarchy:
                cname = mod["core_concept"]
                csum = str(mod.get("summary") or "").strip()
                ck = re.sub(r"\s+", "", cname).lower()
                if not csum or len(csum) < 10 or ck in existing_c_keys:
                    continue
                if re.search(r"(?:例子|範例|例題|案例|運算的範例|測試|結果)", cname):
                    continue
                existing_c_keys.add(ck)
                core_concepts.append({
                    "term": cname,
                    "definition": csum[:360],
                    "why_needed": "",
                    "core_principle": "",
                    "applicable_scenarios": "、".join(mod.get("application_scenarios") or [])[:240],
                    "problem_solving_cue": "",
                    "related_concepts": list(mod.get("sub_concepts") or [])[:5],
                    "key_understanding": "",
                    "sources": mod.get("sources") or [],
                    "citation_status": mod.get("citation_status") or "unverified",
                })
                if len(core_concepts) >= 8:
                    break

        # 3. 嚴格 5 分流公式掃描（從 clean_note 公式 + 掃描有效頁偵測 PDF 斷裂待確認公式與事件定義）
        formulas: List[Dict[str, Any]] = [
            {
                "formula": f["formula"],
                "formula_type": f.get("formula_type") or "math_formula",
                "verification_status": "verified",
                "symbol_notes": f.get("symbol_notes") or "",
                "conditions": f.get("applicability") or "",
                "applicability": f.get("applicability") or "",
                "when_to_use": "",
                "calculation_steps": list(f.get("calculation_steps") or []),
                "calculation_example": f.get("worked_example") or "",
                "worked_example": f.get("worked_example") or "",
                "sources": f.get("sources") or [],
                "citation_status": f.get("citation_status") or "unverified",
            }
            for f in (clean_note.get("important_formulas") or [])[:16]
        ]
        symbol_defs: List[Dict[str, Any]] = []
        event_defs: List[Dict[str, Any]] = []
        incomplete_fs: List[Dict[str, Any]] = []
        for sd in (clean_note.get("symbol_definitions") or []):
            if not isinstance(sd, dict):
                continue
            target = event_defs if sd.get("category") == "event" else symbol_defs
            target.append({
                "symbol": sd.get("symbol") or "",
                "meaning": sd.get("meaning") or "",
                "sources": sd.get("sources") or [],
                "citation_status": sd.get("citation_status") or "unverified",
            })

        # 主動掃描有效頁中的斷裂 PDF 公式（如貝氏定理殘缺分式、下標漂移等），誠實放入待確認公式清單
        for sl in valid_slides:
            for ln in sl["body"]:
                cls = classify_chapter_formula_candidate(ln)
                if cls["kind"] == "incomplete_formula":
                    incomplete_fs.append({
                        "raw_expression": cls["raw_expression"],
                        "pending_reason": cls["pending_reason"],
                        "sources": [sl["src"]],
                        "citation_status": "cited",
                    })
                elif cls["kind"] == "event_def":
                    event_defs.append({
                        "symbol": cls["symbol"],
                        "meaning": cls["meaning"],
                        "sources": [sl["src"]],
                        "citation_status": "cited",
                    })
                elif cls["kind"] == "symbol_def":
                    symbol_defs.append({
                        "symbol": cls["symbol"],
                        "meaning": cls["meaning"],
                        "sources": [sl["src"]],
                        "citation_status": "cited",
                    })

        # 4. 完整多頁例題拆解（合併 continued/續 頁、誠實標示 material_original / unsolved_in_material）
        examples = extract_worked_examples_local(
            valid_slides, subject_name=subject_name, chapter_name=chapter_name
        )

        # 5. 教材實證概念比較（嚴格過濾空泛套話，只輸出教材證據支持之成對比較）
        misconceptions = [
            {
                "concept_a": mc.get("concept_a") or "",
                "concept_b": mc.get("concept_b") or "",
                "similar_concepts": (
                    f"{mc['concept_a']} vs {mc['concept_b']}"
                    if (mc.get("concept_a") and mc.get("concept_b"))
                    else mc.get("misconception") or ""
                ),
                "definition_a": "",
                "definition_b": "",
                "key_dimension": "",
                "difference": mc.get("definition_difference") or mc.get("clarification") or "",
                "how_to_distinguish": mc.get("how_to_distinguish") or mc.get("applicability_difference") or "",
                "formula_difference": "",
                "concrete_example": "",
                "common_error": mc.get("common_mistake") or "",
                "common_mistakes": [mc["common_mistake"]] if mc.get("common_mistake") else [],
                "overlooked_conditions": mc.get("applicability_difference") or mc.get("how_to_distinguish") or "",
                "sources": mc.get("sources") or [],
                "citation_status": mc.get("citation_status") or "unverified",
            }
            for mc in (clean_note.get("common_misconceptions") or [])[:8]
        ]
        grounded_comparisons = extract_concept_comparisons_local(core_concepts, valid_slides, formulas)
        misconceptions.extend(grounded_comparisons)

        # 6. 個人弱點與權威錯題逐題輔導（完整帶出原題、學生實際錯答、錯因、正確觀念與完整解題步驟）
        enriched_focus = copy.deepcopy(personal_focus)
        wrong_tutorials = build_local_wrong_question_tutorials(
            enriched_focus.get("related_wrong_questions") or [],
            core_concepts=core_concepts,
            formulas=formulas,
            units=units,
        )
        enriched_focus["wrong_question_tutorials"] = wrong_tutorials

        if enriched_focus.get("related_wrong_questions"):
            for pt in (enriched_focus.get("priority_topics") or []):
                topic_txt = str(pt.get("topic") or "").strip()
                if not topic_txt:
                    continue
                rel_tut = next(
                    (
                        t for t in wrong_tutorials
                        if topic_txt.lower() in (t.get("concept_focus") or "").lower()
                        or (t.get("concept_focus") or "").lower() in topic_txt.lower()
                    ),
                    None,
                )
                if rel_tut:
                    if rel_tut.get("sources"):
                        pt["sources"] = rel_tut["sources"]
                        pt["citation_status"] = rel_tut["citation_status"]
                    bits = [f"錯題診斷焦點：{rel_tut.get('error_analysis') or ''}"]
                    tokens = [
                        tok.lower()
                        for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z]{3,}", topic_txt)
                    ]
                    hit_c = next(
                        (
                            c for c in core_concepts
                            if tokens and any(t in (c["term"] + " " + c["definition"]).lower() for t in tokens)
                        ),
                        None,
                    )
                    if hit_c:
                        bits.append(f"教材定義對照（{hit_c['term']}）：{hit_c['definition'][:100]}")
                    if rel_tut.get("step_by_step_solution"):
                        bits.append("關鍵步驟：" + rel_tut["step_by_step_solution"][0])
                    if rel_tut.get("sources"):
                        bits.append(f"對照來源：{rel_tut['sources'][0]['material_title']} {rel_tut['sources'][0]['location_label']}")
                    pt["suggested_action"] = "｜".join(b for b in bits if b)[:390]

        user_supps = self._extract_user_note_supplements(referenced_notes)

        skipped_ex = clustered["skipped_exercise_pages"]
        skipped_img = clustered["skipped_image_only_pages"]
        filter_note = (
            f"（已自動濾除 {skipped_ex} 頁純練習題頁"
            + (f"與 {skipped_img} 頁純標題／圖片頁" if skipped_img else "")
            + "）"
            if (skipped_ex or skipped_img)
            else ""
        )
        overview = (
            f"本章節（{subject_name or '未分類科目'}"
            + (f" — {chapter_name}" if chapter_name else "")
            + f"）共彙整 {len(material_info)} 份教材、{len(units)} 個教材頁／段落單元{filter_note}，"
            f"已依語意聚類為 {len(knowledge_hierarchy)} 個核心知識模組"
            + (f"，並整合 {len(user_supps)} 份使用者手動編輯筆記補充" if user_supps else "")
            + "。"
        )

        raw_bundle_content = {
            "material_info": material_info,
            "referenced_notes": referenced_notes,
            "user_note_supplements": user_supps,
            "chapter_learning_structure": {
                "chapter_theme": clustered["chapter_theme"],
                "overview": overview,
                "prerequisites": clustered["prerequisites"],
                "application_scenarios": clustered["application_scenarios"],
                "knowledge_hierarchy": knowledge_hierarchy,
                "sources": first_srcs,
                "citation_status": first_cst,
                "learning_sequence": learning_sequence,
                "concept_relationships": concept_relationships,
            },
            "core_concepts": core_concepts,
            "important_formulas_and_calculations": formulas,
            "symbol_definitions": symbol_defs,
            "event_definitions": event_defs,
            "incomplete_or_unverified_formulas": incomplete_fs,
            "common_misconceptions": misconceptions,
            "examples_and_applications": examples,
            "personal_weakness_focus": enriched_focus,
        }
        sanitized, _ = validate_and_sanitize_chapter_review(
            raw_bundle_content, generation_mode="local_rule_fallback"
        )
        return build_chapter_review_content(sanitized)

    # ==================== 生成管線（平台 AI + 誠實降級） ====================

    def _run_review_generation_pipeline(
        self,
        *,
        units: List[Dict[str, Any]],
        material_info: List[Dict[str, Any]],
        referenced_notes: List[Dict[str, Any]],
        auxiliary_notes_text: str,
        personal_context: Dict[str, Any],
        subject_name: str,
        chapter_name: str,
    ) -> Dict[str, Any]:
        unit_map = {u["unit_id"]: u for u in units}
        batches = self._build_batches(units)
        personal_focus = personal_context["focus_payload"]

        runtime = self._llm_client.resolve_runtime_config(ai_source="platform")
        provider = runtime.get("provider")
        model = runtime.get("model")
        has_key = bool(runtime.get("has_key"))
        config_error = _clean_str(runtime.get("config_error"))

        if config_error:
            safe_err = self._llm_client.sanitize_error_message(config_error)
            local_content = self._build_local_rule_review_content(
                units=units,
                material_info=material_info,
                referenced_notes=referenced_notes,
                personal_focus=personal_focus,
                subject_name=subject_name,
                chapter_name=chapter_name,
            )
            return {
                "review_content": local_content,
                "generation_mode": "local_rule_fallback",
                "generation_status": "local_fallback_config_error",
                "generation_notice": (
                    f"【本地規則章節複習】平台 AI 設定驗證未通過（{safe_err}），"
                    "以下為依據真實教材與個人學習紀錄生成之本地規則章節複習，非雲端 AI 生成。"
                ),
                "ai_info": {
                    "ai_source": "platform",
                    "provider": provider,
                    "model": model,
                    "used_cloud_ai": False,
                    "batch_count": len(batches),
                    "successful_batches": 0,
                    "failed_batches": 0,
                    "failed_batch_details": [],
                },
            }

        if not has_key:
            local_content = self._build_local_rule_review_content(
                units=units,
                material_info=material_info,
                referenced_notes=referenced_notes,
                personal_focus=personal_focus,
                subject_name=subject_name,
                chapter_name=chapter_name,
            )
            return {
                "review_content": local_content,
                "generation_mode": "local_rule_fallback",
                "generation_status": "local_fallback_no_key",
                "generation_notice": (
                    "【本地規則章節複習】平台目前尚未設定可用雲端 AI 金鑰，"
                    "以下為依據真實教材與個人學習紀錄生成之本地規則章節複習，非雲端 AI 生成。"
                ),
                "ai_info": {
                    "ai_source": "platform",
                    "provider": provider,
                    "model": model,
                    "used_cloud_ai": False,
                    "batch_count": len(batches),
                    "successful_batches": 0,
                    "failed_batches": 0,
                    "failed_batch_details": [],
                },
            }

        # 呼叫平台雲端 AI（逐批處理完整覆蓋長章節，帶跨批滾動脈絡）
        parsed_batches: List[Dict[str, Any]] = []
        failed_details: List[Dict[str, Any]] = []
        rolling_context: Dict[str, Any] = {"active_theme": "", "recent_concepts": []}

        for b_idx, batch in enumerate(batches, start=1):
            unit_range = f"{batch[0]['location_label']} ～ {batch[-1]['location_label']}"
            prompt = self._build_batch_prompt(
                subject_name=subject_name,
                chapter_name=chapter_name,
                batch_index=b_idx,
                total_batches=len(batches),
                batch_units=batch,
                auxiliary_notes_text=auxiliary_notes_text,
                personal_context_text=personal_context["prompt_context"],
                rolling_context=rolling_context,
            )
            try:
                resp = self._llm_client.generate_json(
                    prompt,
                    temperature=0.2,
                    model=model,
                    timeout=self._llm_timeout,
                    provider=provider or "gemini",
                    api_key=None,
                    max_tokens=3000,
                    expected_type=dict,
                )
                if not isinstance(resp, dict):
                    failed_details.append({
                        "batch_index": b_idx,
                        "unit_range": unit_range,
                        "error": "AI 未回傳有效章節複習 JSON 物件",
                    })
                    continue
                pb_parsed = self._parse_ai_batch_output(resp, unit_map)
                parsed_batches.append(pb_parsed)
                st_b = pb_parsed.get("chapter_learning_structure") or {}
                if st_b.get("chapter_theme"):
                    rolling_context["active_theme"] = st_b["chapter_theme"]
                new_c = [c["term"] for c in (pb_parsed.get("core_concepts") or []) if c.get("term")]
                if new_c:
                    rolling_context["recent_concepts"] = (rolling_context["recent_concepts"] + new_c)[-10:]
            except (LLMJsonParseError, Exception) as exc:
                failed_details.append({
                    "batch_index": b_idx,
                    "unit_range": unit_range,
                    "error": self._llm_client.sanitize_error_message(str(exc))[:220],
                })

        if not parsed_batches:
            local_content = self._build_local_rule_review_content(
                units=units,
                material_info=material_info,
                referenced_notes=referenced_notes,
                personal_focus=personal_focus,
                subject_name=subject_name,
                chapter_name=chapter_name,
            )
            return {
                "review_content": local_content,
                "generation_mode": "local_rule_fallback",
                "generation_status": "local_fallback_api_error",
                "generation_notice": (
                    "【本地規則章節複習】平台雲端 AI 呼叫全部失敗，已自動降級為本地規則章節複習（非雲端 AI 生成）。"
                ),
                "ai_info": {
                    "ai_source": "platform",
                    "provider": provider,
                    "model": model,
                    "used_cloud_ai": False,
                    "batch_count": len(batches),
                    "successful_batches": 0,
                    "failed_batches": len(failed_details),
                    "failed_batch_details": failed_details,
                },
            }

        # 合併所有成功批次並保留個人弱點權威資料
        themes: List[str] = []
        overviews: List[str] = []
        prereqs: List[str] = []
        app_scens: List[str] = []
        ov_sources: List[Dict[str, Any]] = []
        knowledge_hier: List[Dict[str, Any]] = []
        learning_seq: List[Dict[str, Any]] = []
        concept_rels: List[Dict[str, Any]] = []
        core_concepts: List[Dict[str, Any]] = []
        formulas: List[Dict[str, Any]] = []
        symbol_defs: List[Dict[str, Any]] = []
        event_defs: List[Dict[str, Any]] = []
        incomplete_fs: List[Dict[str, Any]] = []
        misconceptions: List[Dict[str, Any]] = []
        examples: List[Dict[str, Any]] = []
        ai_weakness_hints: List[Dict[str, Any]] = []
        ai_wrong_tutorials: List[Dict[str, Any]] = []

        for pb in parsed_batches:
            st = pb.get("chapter_learning_structure") or {}
            if st.get("chapter_theme"):
                themes.append(st["chapter_theme"])
            if st.get("overview"):
                overviews.append(st["overview"])
            for p_item in (st.get("prerequisites") or []):
                if p_item not in prereqs:
                    prereqs.append(p_item)
            for a_item in (st.get("application_scenarios") or []):
                if a_item not in app_scens:
                    app_scens.append(a_item)
            ov_sources.extend(st.get("sources") or [])
            knowledge_hier.extend(st.get("knowledge_hierarchy") or [])
            learning_seq.extend(st.get("learning_sequence") or [])
            concept_rels.extend(st.get("concept_relationships") or [])
            core_concepts.extend(pb.get("core_concepts") or [])
            formulas.extend(pb.get("important_formulas_and_calculations") or [])
            symbol_defs.extend(pb.get("symbol_definitions") or [])
            event_defs.extend(pb.get("event_definitions") or [])
            incomplete_fs.extend(pb.get("incomplete_or_unverified_formulas") or [])
            misconceptions.extend(pb.get("common_misconceptions") or [])
            examples.extend(pb.get("examples_and_applications") or [])
            ai_weakness_hints.extend(pb.get("weakness_guidance") or [])
            ai_wrong_tutorials.extend(pb.get("wrong_question_tutorials") or [])

        # 若有多批教材或有未獲完整 AI 教學之個人錯題，執行一次跨批統整與錯題專責輔導
        need_synthesis = (len(parsed_batches) > 1) or (
            personal_focus["personalization_mode"] == "personalized"
            and bool(personal_focus.get("related_wrong_questions"))
            and len(ai_wrong_tutorials) < len(personal_focus.get("related_wrong_questions") or [])
        )
        if need_synthesis:
            synth = self._run_cloud_synthesis_and_tutoring(
                provider=provider,
                model=model,
                subject_name=subject_name,
                chapter_name=chapter_name,
                parsed_batches=parsed_batches,
                personal_context=personal_context,
                auxiliary_notes_text=auxiliary_notes_text,
                unit_map=unit_map,
            )
            if isinstance(synth, dict):
                s_st = synth.get("chapter_learning_structure") or {}
                if s_st.get("chapter_theme"):
                    themes.insert(0, s_st["chapter_theme"])
                if s_st.get("overview"):
                    overviews = [s_st["overview"]]
                if s_st.get("knowledge_hierarchy"):
                    knowledge_hier = s_st["knowledge_hierarchy"]
                if s_st.get("prerequisites"):
                    prereqs = s_st["prerequisites"]
                if s_st.get("application_scenarios"):
                    app_scens = s_st["application_scenarios"]
                if s_st.get("sources"):
                    ov_sources = s_st["sources"] + ov_sources
                if synth.get("wrong_question_tutorials"):
                    ai_wrong_tutorials = synth["wrong_question_tutorials"] + ai_wrong_tutorials

        merged_focus = copy.deepcopy(personal_focus)
        if merged_focus["personalization_mode"] == "personalized" and ai_weakness_hints:
            existing_topics = {pt["topic"].lower() for pt in merged_focus["priority_topics"]}
            for hint in ai_weakness_hints:
                if hint["topic"] and hint["topic"].lower() not in existing_topics:
                    existing_topics.add(hint["topic"].lower())
                    merged_focus["priority_topics"].append(hint)

        merged_focus["wrong_question_tutorials"] = self._merge_ai_wrong_tutorials(
            related_wrongs=merged_focus.get("related_wrong_questions") or [],
            ai_tutorials=ai_wrong_tutorials,
            core_concepts=core_concepts,
            formulas=formulas,
            units=units,
        )

        is_partial = len(failed_details) > 0
        gen_mode = "cloud_ai_partial" if is_partial else "cloud_ai"
        user_supps = self._extract_user_note_supplements(referenced_notes)

        raw_merged = {
            "material_info": material_info,
            "referenced_notes": referenced_notes,
            "user_note_supplements": user_supps,
            "chapter_learning_structure": {
                "chapter_theme": themes[0] if themes else (chapter_name or subject_name or "章節主題"),
                "overview": " ".join(overviews)[:1100],
                "prerequisites": prereqs,
                "application_scenarios": app_scens,
                "knowledge_hierarchy": knowledge_hier,
                "sources": ov_sources,
                "citation_status": "cited" if ov_sources else "unverified",
                "learning_sequence": learning_seq,
                "concept_relationships": concept_rels,
            },
            "core_concepts": core_concepts,
            "important_formulas_and_calculations": formulas,
            "symbol_definitions": symbol_defs,
            "event_definitions": event_defs,
            "incomplete_or_unverified_formulas": incomplete_fs,
            "common_misconceptions": misconceptions,
            "examples_and_applications": examples,
            "personal_weakness_focus": merged_focus,
        }
        sanitized_merged, _ = validate_and_sanitize_chapter_review(
            raw_merged, generation_mode=gen_mode
        )
        merged_content = build_chapter_review_content(sanitized_merged)

        if is_partial:
            failed_ranges = "、".join(f"第 {d['batch_index']} 批（{d['unit_range']}）" for d in failed_details)
            gen_status = "partial_completed"
            gen_notice = (
                f"【部分完成】雲端 AI 已完成 {len(parsed_batches)}/{len(batches)} 批章節複習，"
                f"但以下範圍處理失敗：{failed_ranges}。系統未補造缺失內容，建議稍後重新產生。"
            )
        else:
            gen_status = "completed"
            gen_notice = ""

        return {
            "review_content": merged_content,
            "generation_mode": gen_mode,
            "generation_status": gen_status,
            "generation_notice": gen_notice,
            "ai_info": {
                "ai_source": "platform",
                "provider": provider,
                "model": model,
                "used_cloud_ai": True,
                "batch_count": len(batches),
                "successful_batches": len(parsed_batches),
                "failed_batches": len(failed_details),
                "failed_batch_details": failed_details,
            },
        }

    def _generate_personalized_weakness_tutorials_from_mkp(
        self,
        *,
        pack: Dict[str, Any],
        personal_context: Dict[str, Any],
        units: List[Dict[str, Any]],
        subject_name: str,
        chapter_name: str,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """針對學生真實錯題產生個人化教學拆解（有雲端 AI 時呼叫 LLM 針對每題做深度再教學與變式題，
        無雲端 AI 或失敗時誠實回退至 build_local_wrong_question_tutorials，絕不偽裝）。"""
        focus_data = (
            personal_context.get("focus_payload")
            if isinstance(personal_context.get("focus_payload"), dict)
            else personal_context
        )
        related_wrongs = list(focus_data.get("related_wrong_questions") or [])
        if not related_wrongs:
            return [], False

        # 先檢查是否有可用雲端 AI（嚴格隔離 platform 與 personal）
        src_clean = "personal" if str(ai_source or "").strip().lower() == "personal" else "platform"
        runtime_cfg: Optional[Dict[str, Any]] = None
        try:
            if src_clean == "personal":
                runtime_cfg = self._llm_client.resolve_runtime_config(
                    ai_source="personal",
                    provider=provider,
                    model=model,
                    personal_key=personal_key,
                )
            else:
                runtime_cfg = self._llm_client.resolve_runtime_config(ai_source="platform")
        except Exception:
            runtime_cfg = None

        if runtime_cfg and runtime_cfg.get("has_key"):
            eff_provider = runtime_cfg["provider"]
            eff_model = runtime_cfg["model"]
            cap = (
                self._llm_client.get_model_capability(eff_provider, eff_model)
                if hasattr(self._llm_client, "get_model_capability")
                else LLMClient.get_model_capability(eff_provider, eff_model)
            )
            formula_brief = "\n".join(
                f"- {f.get('name', '')}: {f.get('formula_plain', '')}（適用：{f.get('when_to_use', '')}）"
                for f in (pack.get("formulas") or [])[:10]
            )
            concept_brief = "\n".join(
                f"- {c.get('name', '')}: {c.get('definition', '')[:120]}"
                for c in (pack.get("concepts") or [])[:12]
            )
            wrongs_json = json.dumps(related_wrongs[:6], ensure_ascii=False)
            prompt = (
                f"你是一位耐心的「{subject_name}」個人學習助教，請根據教材核心知識與學生真實錯題，為每一題撰寫真正能教會學生的個人化補救教學。\n\n"
                f"【教材核心概念】\n{concept_brief or '（見錯題內容）'}\n\n"
                f"【教材重要公式】\n{formula_brief or '（見錯題內容）'}\n\n"
                "【嚴格教學要求】\n"
                "1. error_cause：具體點出學生為何會選到該錯誤答案（例如：把有順序的排列誤當成無順序的組合、忽略各互斥情境的先驗機率加權）。\n"
                "2. correct_concept：白話＋嚴謹講清楚正確觀念與考場判斷準則，禁止「多複習即可」等空話。\n"
                "3. step_by_step_solution：提供完整計算步驟與最終數值答案，每一步都要寫出算式與理由。\n"
                "4. pitfalls_to_avoid：列出 2～3 個具體避錯檢查點。\n"
                "5. similar_practice_question：設計一題「同觀念、換數字／換情境」的全新變式練習題（不可照抄原題），附 options、answer、explanation。\n\n"
                "請嚴格回傳合法 JSON 物件：\n"
                "{\n"
                '  "tutorials": [\n'
                "    {\n"
                '      "wrong_id": "對應原錯題 ID",\n'
                '      "concept_name": "核心考點",\n'
                '      "question_summary": "原題簡述",\n'
                '      "student_mistake": "學生原本答錯內容",\n'
                '      "error_cause": "具體錯因診斷",\n'
                '      "correct_concept": "正確觀念與判斷準則",\n'
                '      "step_by_step_solution": ["步驟1...", "步驟2..."],\n'
                '      "pitfalls_to_avoid": ["檢查點1", "檢查點2"],\n'
                '      "similar_practice_question": {"stem": "", "options": ["A) ...", "B) ...", "C) ...", "D) ..."], "answer": "", "explanation": "", "source_type": "ai_generated_similar"}\n'
                "    }\n"
                "  ]\n"
                "}\n\n"
                f"<STUDENT_WRONG_QUESTIONS>\n{wrongs_json}\n</STUDENT_WRONG_QUESTIONS>"
            )
            try:
                call_kwargs: Dict[str, Any] = {
                    "prompt": prompt,
                    "temperature": 0.2,
                    "provider": eff_provider,
                    "model": eff_model,
                    "api_key": personal_key if src_clean == "personal" else None,
                    "max_tokens": min(4096, int(cap.get("max_output_tokens") or 4096)),
                    "timeout": int(cap.get("default_timeout") or 90),
                    "expected_type": dict,
                }
                if cap.get("supports_json_mode"):
                    call_kwargs["response_json_mode"] = True
                res = self._llm_client.generate_json(**call_kwargs)
                raw_tuts = [t for t in (res.get("tutorials") or []) if isinstance(t, dict) and (t.get("error_analysis") or t.get("error_cause"))]
                if raw_tuts:
                    wrong_by_id = {str(w.get("wrong_id") or ""): w for w in related_wrongs}
                    norm_tuts: List[Dict[str, Any]] = []
                    for idx_t, t in enumerate(raw_tuts):
                        wid = _clean_str(t.get("wrong_id"))
                        src_w = wrong_by_id.get(wid) or (related_wrongs[idx_t] if idx_t < len(related_wrongs) else {})
                        orig_q = _clean_str(t.get("original_question") or t.get("question_summary") or src_w.get("full_stem") or src_w.get("stem_preview"))
                        if not orig_q:
                            continue
                        sim_raw = t.get("similar_practice_question") if isinstance(t.get("similar_practice_question"), dict) else {}
                        sim_stem = _clean_str(sim_raw.get("stem"))
                        norm_tuts.append({
                            "wrong_id": wid or _clean_str(src_w.get("wrong_id")),
                            "question_ref": _clean_str(src_w.get("question_ref")),
                            "concept_focus": _clean_str(t.get("concept_focus") or t.get("concept_name")) or "錯題弱點觀念",
                            "original_question": orig_q,
                            "options": list(src_w.get("options") or []),
                            "user_answer": _clean_str(t.get("user_answer") or t.get("student_mistake") or src_w.get("user_answer")),
                            "correct_answer": _clean_str(t.get("correct_answer") or src_w.get("correct_answer")),
                            "error_analysis": _clean_str(t.get("error_analysis") or t.get("error_cause")),
                            "correct_concept": _clean_str(t.get("correct_concept")),
                            "step_by_step_solution": list(t.get("step_by_step_solution") or []),
                            "pitfalls_to_avoid": list(t.get("pitfalls_to_avoid") or []),
                            "similar_practice_question": {
                                "stem": sim_stem,
                                "options": list(sim_raw.get("options") or []),
                                "answer": _clean_str(sim_raw.get("answer")),
                                "explanation": _clean_str(sim_raw.get("explanation")),
                                "source_type": "cloud_ai_generated" if sim_stem else "unavailable_in_local_mode",
                            },
                            "sources": list(src_w.get("material_citations") or []),
                            "tutorial_mode": "cloud_ai_personalized",
                        })
                    if norm_tuts:
                        return norm_tuts, True
            except Exception:
                pass

        # 離線或雲端失敗 → 誠實退回既有本地規則錯題教學（同步帶入 MKP 概念與已驗證公式）
        mkp_concepts = [
            {
                "term": _clean_str(c.get("name")),
                "definition": _clean_str(c.get("definition")),
            }
            for c in (pack.get("concepts") or [])
            if isinstance(c, dict) and _clean_str(c.get("name"))
        ]
        mkp_formulas = [
            {
                "formula": _clean_str(f.get("formula_plain") or f.get("formula_latex")),
                "applicability": _clean_str(f.get("when_to_use")),
            }
            for f in (pack.get("formulas") or [])
            if isinstance(f, dict)
            and f.get("formula_status") != "pending_confirmation"
            and _clean_str(f.get("formula_plain") or f.get("formula_latex"))
        ]
        local_tuts = build_local_wrong_question_tutorials(
            related_wrongs,
            core_concepts=mkp_concepts,
            formulas=mkp_formulas,
            units=units,
            subject_name=subject_name,
            chapter_name=chapter_name,
        )
        return local_tuts, False

    def _run_mkp_review_pipeline(
        self,
        *,
        scope: Dict[str, Any],
        units: List[Dict[str, Any]],
        material_info: List[Dict[str, Any]],
        referenced_notes: List[Dict[str, Any]],
        personal_context: Dict[str, Any],
        page_range: Optional[Tuple[int, int]],
        max_vision_pages: int = 16,
        pinned_vision_pages: Optional[List[int]] = None,
        force_refresh_mkp: bool = False,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """透過共用 MaterialKnowledgeService 取得或建構標準 MKP，結合使用者筆記修訂與個人弱點教學投影為 ChapterReview。"""
        covered_mids = [m["material_id"] for m in material_info]
        scope_type = (
            "page_range" if page_range is not None
            else ("chapter" if (scope.get("chapter_id") or scope.get("chapter_name")) else ("multi_material" if len(covered_mids) > 1 else "full_material"))
        )
        src_clean = "personal" if str(ai_source or "").strip().lower() == "personal" else "platform"
        mkp_res = self._knowledge_service.get_or_build_pack(
            material_ids=covered_mids,
            subject_name=scope["subject_name"] or "未分類科目",
            subject_id=scope["subject_id"],
            workspace_id=scope["workspace_id"],
            owner_user_id=scope["owner_user_id"] or "local_default",
            scope_type=scope_type,
            chapter_id=scope["chapter_id"],
            chapter_name=scope["chapter_name"],
            page_start=page_range[0] if page_range else None,
            page_end=page_range[1] if page_range else None,
            ai_source=src_clean,
            provider=provider if src_clean == "personal" else None,
            model=model if src_clean == "personal" else None,
            personal_key=personal_key if src_clean == "personal" else None,
            max_vision_pages=max_vision_pages,
            pinned_vision_pages=pinned_vision_pages,
            force_refresh=force_refresh_mkp,
        )
        pack = mkp_res["pack"]
        cache_hit = bool(mkp_res.get("cache_hit", False))
        gen = pack.get("generation") or {}
        gen_mode = gen.get("mode") or "local_rule_fallback"
        gen_status = gen.get("status") or "completed"

        # 尊重使用者於 StudyNote 中的手動修訂（獨立呈現，絕不覆寫原始 MKP），
        # 並依 note_id 去重，避免重複附加與共用 MKP 相同且無使用者修訂之 StudyNote 輔助內容。
        deduped_referenced_notes: List[Dict[str, Any]] = []
        seen_ref_note_ids = set()
        user_note_supplements: List[Dict[str, Any]] = []
        seen_supp_note_ids = set()
        for rn in (referenced_notes or []):
            if not isinstance(rn, dict):
                continue
            rn_id = _clean_str(rn.get("note_id"))
            if rn_id and rn_id in seen_ref_note_ids:
                continue
            if rn_id:
                seen_ref_note_ids.add(rn_id)
            same_mkp = bool(rn.get("knowledge_pack_id") and rn.get("knowledge_pack_id") == pack["pack_id"])
            has_user_ed = bool(rn.get("is_user_edited") and rn.get("user_edited_excerpt"))
            # 若筆記與本報告共用同一份 MKP 且沒有使用者手動修訂，則不重複列為額外輔助內容
            if not (same_mkp and not has_user_ed):
                deduped_referenced_notes.append(rn)
            if has_user_ed and rn_id not in seen_supp_note_ids:
                seen_supp_note_ids.add(rn_id)
                user_note_supplements.append({
                    "note_id": rn_id,
                    "title": rn.get("title") or "使用者手動筆記",
                    "version": int(rn.get("version") or 1),
                    "edit_note": rn.get("edit_note") or "",
                    "content": rn.get("user_edited_excerpt") or "",
                })

        tutorials, used_ai_tutorials = self._generate_personalized_weakness_tutorials_from_mkp(
            pack=pack,
            personal_context=personal_context,
            units=units,
            subject_name=scope["subject_name"],
            chapter_name=scope["chapter_name"],
            ai_source=src_clean,
            provider=provider if src_clean == "personal" else None,
            model=model if src_clean == "personal" else None,
            personal_key=personal_key if src_clean == "personal" else None,
        )

        projected = project_mkp_to_chapter_review_content(
            pack,
            material_info,
            personal_context=personal_context,
            referenced_notes=deduped_referenced_notes,
            user_note_supplements=user_note_supplements,
            wrong_question_tutorials=tutorials,
        )
        built_content = build_chapter_review_content(projected)

        if gen_mode == "cloud_ai":
            notice = (
                f"由共用教材深度理解核心（MKP: {pack['pack_id']}，{gen.get('provider')}/{gen.get('model')}）產出"
                + ("（命中共用快取）" if cache_hit else "")
                + ("，並結合雲端 AI 個人弱點再教學" if used_ai_tutorials else "")
            )
        elif gen_mode == "cloud_ai_partial":
            notice = f"共用教材深度理解核心（MKP: {pack['pack_id']}）部分知識單元生成失敗，已保留成功單元。"
        else:
            notice = f"本地規則基礎章節複習（共用 MKP: {pack['pack_id']}，尚未啟用雲端 AI 深度理解）。"

        vis_sum = gen.get("vision_summary") or {}
        skipped_vis = vis_sum.get("skipped_budget_pages") or []
        if skipped_vis:
            notice += f"（尚有 {len(skipped_vis)} 頁含圖片／公式未進行視覺解析：{skipped_vis[:10]}）"

        return {
            "generation_mode": gen_mode,
            "generation_status": gen_status,
            "generation_notice": notice,
            "ai_info": {
                "provider": gen.get("provider") or "local",
                "model": gen.get("model") or "local-rules",
                "knowledge_pack_id": pack["pack_id"],
                "mkp_cache_hit": cache_hit,
                "personalized_ai_tutorials": used_ai_tutorials,
                "vision_summary": vis_sum,
            },
            "review_content": built_content,
        }

    # ==================== 公開服務 API ====================

    def generate_chapter_review(
        self,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        subject: str = "",
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
        material_ids: Optional[List[str]] = None,
        page_range: Optional[Tuple[int, int]] = None,
        title: str = "",
        include_saved_notes: bool = True,
        max_vision_pages: int = 16,
        pinned_vision_pages: Optional[List[int]] = None,
        force_refresh_mkp: bool = False,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """產生並持久化個人化章節複習（整合教材＋既有筆記＋個人錯題與學習診斷）"""
        if page_range is not None:
            if (
                not isinstance(page_range, (tuple, list))
                or len(page_range) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in page_range)
                or page_range[0] > page_range[1]
            ):
                raise ChapterReviewValidationError(f"無效的頁碼範圍：{page_range!r}")
            page_range = (int(page_range[0]), int(page_range[1]))

        scope = self._resolve_scope_and_materials(
            workspace_id=workspace_id,
            owner_user_id=owner_user_id,
            subject=subject,
            subject_id=subject_id,
            chapter_id=chapter_id,
            chapter_name=chapter_name,
            material_ids=material_ids,
        )

        units, material_info = self._extract_material_units(
            scope["materials"],
            chapter_id=scope["chapter_id"],
            chapter_name=scope["chapter_name"],
            page_range=page_range,
        )
        if not units:
            raise ChapterReviewValidationError(
                "指定章節或教材範圍內沒有可抽取的有效文字內容（教材可能尚未解析、為空白或與指定章節／頁碼不符），無法生成章節複習"
            )

        covered_mids = [m["material_id"] for m in material_info]

        referenced_notes: List[Dict[str, Any]] = []
        auxiliary_notes_text = ""
        if include_saved_notes:
            referenced_notes, auxiliary_notes_text = self._load_auxiliary_study_notes(
                workspace_id=scope["workspace_id"],
                owner_user_id=scope["owner_user_id"],
                subject_id=scope["subject_id"],
                subject_name=scope["subject_name"],
                chapter_id=scope["chapter_id"],
                material_ids=covered_mids,
            )

        personal_context = self._collect_personal_learning_context(
            workspace_id=scope["workspace_id"],
            owner_user_id=scope["owner_user_id"],
            subject_id=scope["subject_id"],
            subject_name=scope["subject_name"],
            chapter_id=scope["chapter_id"],
            chapter_name=scope["chapter_name"],
        )

        if self._knowledge_service is not None:
            gen = self._run_mkp_review_pipeline(
                scope=scope,
                units=units,
                material_info=material_info,
                referenced_notes=referenced_notes,
                personal_context=personal_context,
                page_range=page_range,
                max_vision_pages=max_vision_pages,
                pinned_vision_pages=pinned_vision_pages,
                force_refresh_mkp=force_refresh_mkp,
                ai_source=ai_source,
                provider=provider,
                model=model,
                personal_key=personal_key,
            )
        else:
            gen = self._run_review_generation_pipeline(
                units=units,
                material_info=material_info,
                referenced_notes=referenced_notes,
                auxiliary_notes_text=auxiliary_notes_text,
                personal_context=personal_context,
                subject_name=scope["subject_name"],
                chapter_name=scope["chapter_name"],
            )

        final_title = _clean_str(title)
        if not final_title:
            parts = [p for p in (scope["subject_name"], scope["chapter_name"]) if p]
            final_title = (f"{' — '.join(parts)} 章節複習") if parts else f"{material_info[0]['title']} 章節複習"

        review_content = gen["review_content"]
        review_content["markdown_snapshot"] = render_chapter_review_markdown(
            review_content,
            title=final_title,
            generation_notice=gen["generation_notice"],
        )

        now = utc_now_iso()
        bundle = build_chapter_review_bundle(
            {
                "review_id": new_review_id(),
                "owner_user_id": scope["owner_user_id"],
                "workspace_id": scope["workspace_id"],
                "subject_id": scope["subject_id"],
                "subject_name": scope["subject_name"],
                "chapter_id": scope["chapter_id"],
                "chapter_name": scope["chapter_name"],
                "taxonomy_depth": scope["taxonomy_depth"],
                "material_ids": covered_mids,
                "title": final_title,
                "status": "active",
                "generation_mode": gen["generation_mode"],
                "generation_status": gen["generation_status"],
                "generation_notice": gen["generation_notice"],
                "ai_info": gen["ai_info"],
                "version": 1,
                "created_at": now,
                "updated_at": now,
            },
            review_content=review_content,
            linked_practice_sets=[],
        )

        with self._lock:
            self._repository.create_review(bundle)
        return copy.deepcopy(bundle)

    def get_review(
        self,
        review_id: str,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        enforce_scope: bool = True,
        allow_deleted: bool = False,
    ) -> Dict[str, Any]:
        bundle = self._repository.load_review(review_id)
        verified = self._assert_review_access(
            bundle,
            workspace_id=workspace_id,
            owner_user_id=owner_user_id,
            enforce_scope=enforce_scope,
            allow_deleted=allow_deleted,
        )
        return copy.deepcopy(verified)

    def list_reviews(
        self,
        *,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        owner_user_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        subject_name: Optional[str] = None,
        chapter_id: Optional[str] = None,
        include_deleted: bool = False,
    ) -> List[Dict[str, Any]]:
        req_ws, req_owner = self._normalize_scope_ids(
            workspace_id=workspace_id, owner_user_id=owner_user_id
        )
        entries = self._repository.list_index_entries(include_deleted=include_deleted)
        clean_sid = _clean_str(subject_id) or None
        clean_sname = _clean_str(subject_name).lower()
        clean_cid = _clean_str(chapter_id) or None

        result: List[Dict[str, Any]] = []
        for e in entries:
            e_ws = e.get("workspace_id")
            if global_only:
                if e_ws is not None:
                    continue
            elif req_ws is not None:
                if e_ws != req_ws:
                    continue

            e_owner = e.get("owner_user_id")
            if req_owner is not None:
                if e_owner != req_owner:
                    continue
            else:
                if e_owner is not None:
                    continue

            if clean_sid and e.get("subject_id") != clean_sid:
                continue
            if clean_sname and _clean_str(e.get("subject_name")).lower() != clean_sname:
                continue
            if clean_cid and e.get("chapter_id") != clean_cid:
                continue
            result.append(dict(e))
        return result

    def delete_review(
        self,
        review_id: str,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """軟刪除章節複習紀錄，絕不更動或刪除原始教材與既有重點筆記"""
        with self._lock:
            bundle = self._repository.load_review(review_id)
            verified = self._assert_review_access(
                bundle,
                workspace_id=workspace_id,
                owner_user_id=owner_user_id,
                enforce_scope=True,
                allow_deleted=False,
            )
            now = utc_now_iso()
            updated = copy.deepcopy(verified)
            updated["review"]["status"] = "deleted"
            updated["review"]["deleted_at"] = now
            updated["review"]["updated_at"] = now
            self._repository.save_review(updated)
            return {
                "deleted": True,
                "review_id": review_id,
                "deleted_at": now,
            }

    # ==================== 章節複習練習題生成與作答串接 ====================

    def generate_review_practice(
        self,
        review_id: str,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        count: int = 3,
        difficulty: str = "auto",
        question_types: Optional[List[str]] = None,
        reference_teacher_style: bool = False,
        style_profile_id: Optional[str] = None,
        teacher: Optional[str] = None,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        timeout: int = 45,
        max_tokens: int = 4096,
    ) -> Dict[str, Any]:
        """依據章節複習範圍與個人弱點，透過既有 AIQuestionGeneratorService 產生對應練習題"""
        bundle = self.get_review(
            review_id,
            workspace_id=workspace_id,
            owner_user_id=owner_user_id,
            enforce_scope=True,
        )
        if self._ai_question_generator_service is None:
            raise ChapterReviewValidationError("尚未注入 AIQuestionGeneratorService，無法產生章節複習練習題")

        rev = bundle["review"]
        rc = bundle["review_content"]
        pw = rc.get("personal_weakness_focus") or {}

        # 依個人弱點優先排序練習焦點
        focus_concepts: List[str] = []
        if pw.get("personalization_mode") == "personalized":
            for pt in (pw.get("priority_topics") or [])[:4]:
                t = _clean_str(pt.get("topic"))
                if t and t not in focus_concepts:
                    focus_concepts.append(t)
        for c in (rc.get("core_concepts") or [])[:4]:
            t = _clean_str(c.get("term"))
            if t and t not in focus_concepts:
                focus_concepts.append(t)

        unit_parts = [p for p in (rev.get("chapter_name"), "、".join(focus_concepts[:4])) if p]
        unit_or_concept = "｜重點加強：".join(unit_parts) if len(unit_parts) == 2 else (unit_parts[0] if unit_parts else "")

        diff_alias = {
            "easy": "基礎",
            "basic": "基礎",
            "medium": "中等",
            "hard": "進階",
            "advanced": "進階",
        }
        raw_diff = _clean_str(difficulty) or "auto"
        eff_difficulty = diff_alias.get(raw_diff.lower(), raw_diff)
        if eff_difficulty.lower() == "auto":
            stats = pw.get("chapter_stats") or {}
            acc = stats.get("accuracy_rate")
            graded_cnt = int(stats.get("graded_attempt_count") or 0)
            if acc is not None and acc < 50.0:
                eff_difficulty = "基礎"
            elif acc is not None and acc >= 85.0 and graded_cnt >= self.MIN_SAMPLES_FOR_DIAGNOSIS:
                eff_difficulty = "進階"
            else:
                eff_difficulty = "中等"

        src_clean = "personal" if str(ai_source or "").strip().lower() == "personal" else "platform"
        res = self._ai_question_generator_service.generate_practice_set(
            subject=rev.get("subject_name") or "",
            workspace_id=rev.get("workspace_id"),
            material_ids=list(rev.get("material_ids") or []),
            unit_or_concept=unit_or_concept,
            count=count,
            difficulty=eff_difficulty,
            question_types=question_types,
            style_profile_id=style_profile_id,
            teacher=teacher,
            reference_teacher_style=reference_teacher_style,
            subject_id=rev.get("subject_id"),
            chapter_id=rev.get("chapter_id"),
            ai_source=src_clean,
            provider=provider if src_clean == "personal" else None,
            model=model if src_clean == "personal" else None,
            personal_key=personal_key if src_clean == "personal" else None,
            timeout=timeout,
            max_tokens=max_tokens,
        )

        status = _clean_str((res or {}).get("status")) or "generation_failed"
        set_meta = (res or {}).get("set_meta") if isinstance((res or {}).get("set_meta"), dict) else None
        questions = list((res or {}).get("questions") or [])

        ai_set_id = _clean_str(set_meta.get("set_id") or set_meta.get("ai_set_id")) if set_meta else ""
        if status in ("success", "partial_success", "completed", "partial") and ai_set_id:
            with self._lock:
                fresh = self._repository.load_review(review_id)
                verified = self._assert_review_access(
                    fresh,
                    workspace_id=workspace_id,
                    owner_user_id=owner_user_id,
                    enforce_scope=True,
                )
                updated = copy.deepcopy(verified)
                linked = list(updated.get("linked_practice_sets") or [])
                linked.append({
                    "ai_set_id": ai_set_id,
                    "status": status,
                    "question_count": len(questions),
                    "difficulty": eff_difficulty,
                    "focus_concepts": focus_concepts[:8],
                    "created_at": utc_now_iso(),
                })
                updated["linked_practice_sets"] = linked
                updated["review"]["updated_at"] = utc_now_iso()
                self._repository.save_review(updated)

            return {
                "status": status,
                "message": _clean_str((res or {}).get("message")),
                "review_id": review_id,
                "ai_set_id": ai_set_id,
                "set_meta": set_meta,
                "questions": questions,
                "quality_report": (res or {}).get("quality_report"),
                "focus_concepts": focus_concepts,
                "difficulty": eff_difficulty,
                "fallback_wrong_questions": [],
            }

        # 誠實回傳 AI 無法出題狀態，絕不偽造 AI 練習題，並附帶既有錯題供呼叫端提供重練選項
        return {
            "status": status,
            "message": _clean_str((res or {}).get("message")) or "目前無法產生 AI 章節複習練習題",
            "review_id": review_id,
            "ai_set_id": None,
            "set_meta": None,
            "questions": [],
            "quality_report": (res or {}).get("quality_report"),
            "focus_concepts": focus_concepts,
            "difficulty": eff_difficulty,
            "fallback_wrong_questions": list(pw.get("related_wrong_questions") or []),
        }

    def submit_review_practice_answer(
        self,
        review_id: str,
        ai_set_id: str,
        ai_question_id: str,
        user_answer: str,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        submission_id: Optional[str] = None,
        max_score: Optional[float] = None,
        auto_add_to_wrong_book: bool = True,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        timeout: int = 30,
    ) -> Dict[str, Any]:
        """提交章節複習練習題作答，直接串接 PracticeService.submit_ai_answer（自動批改＋錯題管理＋診斷連動）"""
        bundle = self.get_review(
            review_id,
            workspace_id=workspace_id,
            owner_user_id=owner_user_id,
            enforce_scope=True,
        )
        if self._practice_service is None:
            raise ChapterReviewValidationError("尚未注入 PracticeService，無法批改並保存章節複習作答紀錄")

        clean_set_id = _clean_str(ai_set_id)
        linked_ids = {
            _clean_str(item.get("ai_set_id"))
            for item in (bundle.get("linked_practice_sets") or [])
            if isinstance(item, dict)
        }
        if not clean_set_id or clean_set_id not in linked_ids:
            raise ChapterReviewValidationError(
                f"指定的練習題組（{clean_set_id or '空白'}）不屬於此章節複習（{review_id}）"
            )

        rev = bundle["review"]
        ws_id = rev.get("workspace_id")
        src_clean = "personal" if str(ai_source or "").strip().lower() == "personal" else "platform"
        result = self._practice_service.submit_ai_answer(
            clean_set_id,
            ai_question_id,
            user_answer,
            submission_id=submission_id,
            practice_mode="ai_practice",
            workspace_id=ws_id,
            global_only=(ws_id is None),
            max_score=max_score,
            ai_source=src_clean,
            provider=provider if src_clean == "personal" else None,
            model=model if src_clean == "personal" else None,
            personal_key=personal_key if src_clean == "personal" else None,
            auto_add_to_wrong_book=auto_add_to_wrong_book,
            timeout=timeout,
        )
        out = dict(result) if isinstance(result, dict) else {"result": result}
        out["review_id"] = review_id
        out["ai_set_id"] = clean_set_id
        return out
