# src/data/material_knowledge_service.py
"""StudyFlow 共用 AI 深度教材理解核心服務（MaterialKnowledgeService — Phase 2）

核心職責：
1. 統一教材載入（優先採用 textbook-v2.0 雙欄／表格／PUA 保留解析）與 Workspace／owner_user_id 隔離。
2. Model-Aware 三階段深度理解管線：
   - Stage A：全域知識藍圖（依實際模型 effective_input_budget 決定單次通讀或重疊分段掃描 + 頁碼覆蓋度檢核）
   - Stage B：逐單元深度教學撰寫（雙層輸出：連貫長文 narrative_markdown + 結構化知識實體；攜帶該單元精選視覺頁 PNG；支援單單元獨立重試）
   - Stage C：全域跨單元整合與確定性來源／品質驗證閘門
3. 可控視覺分流（Visual Triage）：
   - max_vision_pages 預設 16 且可調，支援使用者手動指定 pinned_vision_pages。
   - 逐頁記錄 succeeded / failed / skipped_budget / not_needed；視覺失敗或超限絕不偽裝已理解。
4. 嚴格快取與誠實降級：
   - 依 5 維指紋 + workspace_id + owner_user_id 隔離快取；無雲端金鑰或失敗時誠實降級為 local_rule_fallback。
5. 提供 StudyNote 與 ChapterReview 共用投影函式，確保兩者底層教材理解 100% 一致。
"""

import copy
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

MKP_UNIT_MAX_WORKERS = 3

from src.data.chapter_review_quality import (
    _split_two_column_bleed_line,
    classify_chapter_formula_candidate,
    cluster_units_into_knowledge_modules,
    extract_concept_comparisons_local,
    extract_worked_examples_local,
)
from src.data.llm_client import LLMClient, LLMJsonParseError
from src.data.material_knowledge_models import (
    MKP_PROMPT_VERSION,
    build_material_knowledge_pack,
    compute_composite_cache_key,
    compute_material_content_fingerprint,
    compute_scope_hash,
    compute_vision_config_hash,
    new_pack_id,
)
from src.data.material_knowledge_repository import (
    BaseMaterialKnowledgeRepository,
    JsonMaterialKnowledgeRepository,
)
from src.data.material_scope_resolver import MaterialScopeResolver
from src.data.material_service import MaterialService
from src.data.parser_service import DocumentParserService, TEXTBOOK_PARSER_VERSION
from src.data.study_note_models import (
    build_source_ref,
    format_source_location_label,
    source_ref_dedup_key,
    utc_now_iso,
)
from src.data.study_note_quality import (
    _text_similarity_ratio,
    clean_heading_text,
    evaluate_study_note_quality_gate,
    is_administrative_line,
    is_administrative_page,
    is_exercise_slide,
    is_generic_misconception,
    is_noise_concept_term,
    is_noise_heading,
    normalize_material_text,
    reassemble_slide_paragraphs,
    reconstruct_multiline_equations,
)

logger = logging.getLogger(__name__)


class MaterialKnowledgeServiceError(Exception):
    """共用教材深度理解核心基礎例外"""


class MaterialKnowledgeValidationError(MaterialKnowledgeServiceError):
    """範圍、權限或教材參數驗證失敗"""


_GENERIC_FILLER_PHRASES = (
    "請參考原教材",
    "請參見原教材",
    "詳見教材",
    "注意適用條件",
    "請注意條件",
    "視情況而定",
    "需多加練習",
    "理解概念即可",
)

_SYMBOL_ASSIGNMENT_RE = re.compile(
    r"^\s*[A-Za-z](?:_[A-Za-z0-9]+)?\s*=\s*(?:[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s,.'-]{2,})$"
)


def _clean_str(val: Any) -> str:
    return str(val or "").strip()


def _estimate_tokens(text: str) -> int:
    """保守估算中英混合文字 Token 數（約 1.35 字元 = 1 token），避免低估造成模型截斷。"""
    if not text:
        return 0
    return max(1, int(len(text) / 1.35))


def _sanitize_prompt_block(text: str) -> str:
    if not text:
        return ""
    out = text.replace("【", "[").replace("】", "]")
    for tag in ("TEXTBOOK_CONTENT", "UNIT_PAGES", "GLOBAL_BLUEPRINT", "SYSTEM_INSTRUCTIONS"):
        out = re.sub(rf"<\s*/?\s*{tag}(?:\s+[^>]*)?\s*>", f"[{tag}]", out, flags=re.IGNORECASE)
    return out


def _is_generic_filler(text: str) -> bool:
    s = _clean_str(text)
    if not s:
        return True
    if len(s) <= 18 and any(p in s for p in _GENERIC_FILLER_PHRASES):
        return True
    return False


def _is_symbol_definition_not_formula(expr: str) -> bool:
    """嚴格識別『A = Planned to Purchase』、『E = 擲出偶數』等符號定義，禁止混入公式區。"""
    s = _clean_str(expr)
    if not s:
        return True
    # 若含真實數學運算子／函式／複雜度記號，則非單純文字標籤定義
    if re.search(r"\\frac|\\sum|\\prod|\\int|P\s*\(|C\s*\(|O\s*\(|[+\-*/^÷×∑∏∩∪|!]", s):
        return False
    if _SYMBOL_ASSIGNMENT_RE.match(s):
        return True
    return False


class MaterialKnowledgeService:
    """共用 AI 深度教材理解核心引擎（供 StudyNote、ChapterReview、文件與 PDF 匯出共用）"""

    DEFAULT_MAX_VISION_PAGES = 16

    def __init__(
        self,
        *,
        repository: Optional[BaseMaterialKnowledgeRepository] = None,
        workspace_service: Optional[Any] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        content_loader: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        file_path_resolver: Optional[Callable[[str], Optional[str]]] = None,
        llm_client: Any = LLMClient,
        prompt_version: str = MKP_PROMPT_VERSION,
        ocr_engine: Optional[Callable[[bytes], Any]] = None,
    ) -> None:
        self._repository: BaseMaterialKnowledgeRepository = (
            repository if repository is not None else JsonMaterialKnowledgeRepository()
        )
        self._workspace_service = workspace_service
        self._materials_loader = materials_loader or MaterialService.get_all_materials
        self._content_loader = content_loader or (
            lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False)
        )
        self._file_path_resolver = file_path_resolver or MaterialService.get_material_file_path
        self._llm_client = llm_client
        self._prompt_version = prompt_version
        self._ocr_engine = ocr_engine
        self._lock = threading.RLock()
        self._usage_lock = threading.Lock()
        self._tls_usage = threading.local()

    @property
    def repository(self) -> BaseMaterialKnowledgeRepository:
        return self._repository

    # ==================== 隔離與教材範圍載入 ====================

    def _resolve_allowed_material_ids(self, workspace_id: Optional[str]) -> Optional[List[str]]:
        ws_id = _clean_str(workspace_id) or None
        if ws_id is None:
            return None
        if self._workspace_service is None:
            raise MaterialKnowledgeValidationError(
                "指定 workspace_id 時必須提供 WorkspaceService（fail-closed 隔離保護）"
            )
        if hasattr(self._workspace_service, "is_active_workspace"):
            if not self._workspace_service.is_active_workspace(ws_id):
                raise MaterialKnowledgeValidationError(f"學習資料夾無效或已停用：{ws_id}")
        if not hasattr(self._workspace_service, "resolve_allowed_material_ids"):
            raise MaterialKnowledgeValidationError("WorkspaceService 缺少 resolve_allowed_material_ids")
        allowed = self._workspace_service.resolve_allowed_material_ids(ws_id)
        return MaterialScopeResolver.normalize_allowed_material_ids(allowed)

    def _load_scoped_materials_and_units(
        self,
        *,
        material_ids: Sequence[str],
        workspace_id: Optional[str] = None,
        page_start: Optional[int] = None,
        page_end: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]], str]:
        """驗證教材白名單並組裝統一的 SourceUnit 清單與真實 SourceRef 對照表。"""
        clean_mids: List[str] = []
        for m in material_ids:
            cm = _clean_str(m)
            if cm and cm not in clean_mids:
                clean_mids.append(cm)
        if not clean_mids:
            raise MaterialKnowledgeValidationError("必須至少指定一份教材（material_ids 不可為空）")

        allowed_ids = self._resolve_allowed_material_ids(workspace_id)
        if allowed_ids is not None:
            allowed_set = set(allowed_ids)
            for mid in clean_mids:
                if mid not in allowed_set:
                    raise MaterialKnowledgeValidationError(
                        f"教材 {mid} 不屬於目前學習資料夾（Workspace 嚴格隔離）"
                    )

        all_mats = self._materials_loader() or []
        mat_by_id = {str(m.get("material_id") or ""): m for m in all_mats if isinstance(m, dict)}

        selected_metas: List[Dict[str, Any]] = []
        content_map: Dict[str, Dict[str, Any]] = {}
        units: List[Dict[str, Any]] = []
        unit_source_map: Dict[str, Dict[str, Any]] = {}
        parser_versions = set()

        for mid in clean_mids:
            meta = mat_by_id.get(mid)
            if meta is None:
                raise MaterialKnowledgeValidationError(f"找不到指定教材：{mid}")
            content = self._content_loader(mid)
            if not isinstance(content, dict):
                raise MaterialKnowledgeValidationError(
                    f"教材「{meta.get('original_filename', mid)}」尚未完成解析或無結構化內容"
                )
            selected_metas.append(meta)
            content_map[mid] = content
            parser_versions.add(str(content.get("parser_version") or "legacy-v1"))

            mat_title = _clean_str(meta.get("original_filename")) or mid
            file_type = str(content.get("file_type") or meta.get("file_type") or "").strip().lower()

            if file_type == "pdf" or isinstance(content.get("pages"), list):
                import os
                from src.data.local_ocr_service import LocalOCRService

                page_cache_map = MaterialService.get_page_parse_cache(mid)
                fp_for_ocr = self._file_path_resolver(mid)
                file_mtime_val: Optional[float] = None
                if fp_for_ocr and os.path.exists(fp_for_ocr):
                    try:
                        file_mtime_val = float(os.path.getmtime(fp_for_ocr))
                    except OSError:
                        file_mtime_val = None
                ocr_cache_updates: List[Dict[str, Any]] = []

                for p in (content.get("pages") or []):
                    if not isinstance(p, dict):
                        continue
                    pnum = p.get("page")
                    if isinstance(pnum, bool) or not isinstance(pnum, int) or pnum < 1:
                        continue
                    if page_start is not None and pnum < page_start:
                        continue
                    if page_end is not None and pnum > page_end:
                        continue
                    # 優先採用含 [頁內結構化表格] 之 display text，避免丟失教材表格與操作追蹤表
                    text = str(p.get("text") or p.get("clean_text") or "").strip()
                    raw_text = str(p.get("raw_text") if "raw_text" in p else text)
                    img_cnt = int(p.get("image_count") or 0)
                    drw_cnt = int(p.get("drawing_count") or 0)
                    vis_sigs = list(p.get("visual_signals") or [])

                    # 階段 3：查詢逐頁快取或對掃描／低文字圖片頁執行本機 OCR（絕不冒充原生文字層）
                    expected_hash = MaterialService.compute_page_content_hash(
                        pnum,
                        raw_text,
                        image_count=img_cnt,
                        drawing_count=drw_cnt,
                        file_mtime=file_mtime_val,
                    )
                    cached_entry = page_cache_map.get(pnum)
                    hit_info = MaterialService.check_page_cache_hit(
                        cached_entry,
                        expected_hash=expected_hash,
                        require_vision=False,
                    )
                    ocr_text_val = ""
                    text_source = "text_layer"
                    if hit_info.get("ocr_hit") and cached_entry is not None:
                        ocr_text_val = str(cached_entry.get("ocr_text") or "").strip()
                    elif (
                        not hit_info.get("vision_hit")
                        and LocalOCRService.needs_local_ocr({
                            "raw_text": raw_text,
                            "text": text,
                            "image_count": img_cnt,
                            "drawing_count": drw_cnt,
                            "visual_signals": vis_sigs,
                        })
                    ):
                        if fp_for_ocr and os.path.exists(fp_for_ocr) and (
                            self._ocr_engine is not None or LocalOCRService.is_available()
                        ):
                            from src.data.background_ocr_manager import GLOBAL_BACKGROUND_OCR_MANAGER
                            cur_storage = MaterialService.get_current_storage_dir()
                            with GLOBAL_BACKGROUND_OCR_MANAGER.page_lock(cur_storage, mid, pnum):
                                # 取得逐頁鎖後重新檢查 page_cache，避免背景剛完成同一頁而前景重複辨識
                                latest_entry = MaterialService.get_page_parse_cache(mid).get(pnum)
                                latest_hit = MaterialService.check_page_cache_hit(
                                    latest_entry,
                                    expected_hash=expected_hash,
                                    require_vision=False,
                                )
                                if latest_hit.get("ocr_hit") and latest_entry is not None:
                                    ocr_text_val = str(latest_entry.get("ocr_text") or "").strip()
                                else:
                                    ocr_res = LocalOCRService.ocr_pdf_page(
                                        fp_for_ocr,
                                        pnum,
                                        ocr_engine=self._ocr_engine,
                                    )
                                    if ocr_res.get("success") and ocr_res.get("ocr_text"):
                                        ocr_text_val = str(ocr_res["ocr_text"]).strip()
                                        self.save_page_parse_results(mid, [{
                                            "page_num": pnum,
                                            "text_content": raw_text,
                                            "ocr_text": ocr_text_val,
                                            "extraction_source": "local_ocr",
                                            "extraction_status": "succeeded",
                                            "content_hash": expected_hash,
                                        }])
                                    elif not ocr_res.get("success"):
                                        self.save_page_parse_results(mid, [{
                                            "page_num": pnum,
                                            "text_content": raw_text,
                                            "extraction_source": "local_ocr",
                                            "extraction_status": "failed",
                                            "content_hash": expected_hash,
                                        }])

                    if ocr_text_val:
                        text = LocalOCRService.merge_text_and_ocr(text, ocr_text_val)
                        text_source = "merged_native_and_local_ocr" if raw_text.strip() else "local_ocr"

                    uid = f"U:{mid}:p{pnum}"
                    excerpt = normalize_material_text(text)[:180]
                    src_ref = build_source_ref({
                        "material_id": mid,
                        "material_title": mat_title,
                        "file_type": "pdf",
                        "page": pnum,
                        "location_label": format_source_location_label(file_type="pdf", page=pnum),
                        "excerpt": excerpt,
                        "verified": True,
                    })
                    unit_obj = {
                        "unit_id": uid,
                        "material_id": mid,
                        "material_title": mat_title,
                        "file_type": "pdf",
                        "page": pnum,
                        "section_type": None,
                        "section_index": None,
                        "location_label": src_ref["location_label"],
                        "text": text,
                        "raw_text": raw_text,
                        "ocr_text": ocr_text_val,
                        "text_source": text_source,
                        "tables": list(p.get("tables") or []),
                        "image_count": img_cnt,
                        "drawing_count": drw_cnt,
                        "pua_char_count": int(p.get("pua_char_count") or 0),
                        "suspected_formula_encoding_loss": bool(p.get("suspected_formula_encoding_loss", False)),
                        "visual_signals": vis_sigs,
                        "visual_priority": int(p.get("visual_priority") or 0),
                        "source_ref": src_ref,
                    }
                    units.append(unit_obj)
                    unit_source_map[uid] = src_ref

                if ocr_cache_updates:
                    self.save_page_parse_results(mid, ocr_cache_updates)
            else:
                for sec in (content.get("sections") or []):
                    if not isinstance(sec, dict):
                        continue
                    st = _clean_str(sec.get("type")).lower() or "paragraph"
                    if st not in ("heading", "paragraph", "table"):
                        st = "paragraph"
                    sidx = sec.get("index")
                    if isinstance(sidx, bool) or not isinstance(sidx, int) or sidx < 1:
                        continue
                    text = str(sec.get("text") or "").strip()
                    if not text:
                        continue
                    uid = f"U:{mid}:{st[0]}{sidx}"
                    src_ref = build_source_ref({
                        "material_id": mid,
                        "material_title": mat_title,
                        "file_type": "docx",
                        "page": None,
                        "section_type": st,
                        "section_index": sidx,
                        "location_label": format_source_location_label(
                            file_type="docx", section_type=st, section_index=sidx
                        ),
                        "excerpt": text[:180],
                        "verified": True,
                    })
                    unit_obj = {
                        "unit_id": uid,
                        "material_id": mid,
                        "material_title": mat_title,
                        "file_type": "docx",
                        "page": None,
                        "section_type": st,
                        "section_index": sidx,
                        "location_label": src_ref["location_label"],
                        "text": text,
                        "raw_text": text,
                        "tables": [],
                        "image_count": 0,
                        "drawing_count": 0,
                        "pua_char_count": 0,
                        "suspected_formula_encoding_loss": False,
                        "visual_signals": [],
                        "visual_priority": 0,
                        "source_ref": src_ref,
                    }
                    units.append(unit_obj)
                    unit_source_map[uid] = src_ref

        if not units:
            raise MaterialKnowledgeValidationError("所選教材範圍內無任何可整理內容（請確認頁碼範圍或解析結果）")

        # 領域無關頁尾去重：若同一份 PDF 連續多頁（>= 3 頁）在表格前的最後一行出現相同短頁尾字串（如投影片左下角主題名「堆疊」），
        # 自動移除該重複頁尾，防止頁尾字詞黏接到最後一個概念定義句尾
        by_mat_pdf: Dict[str, List[Dict[str, Any]]] = {}
        for u in units:
            if u.get("file_type") == "pdf":
                by_mat_pdf.setdefault(u["material_id"], []).append(u)
        for mat_units in by_mat_pdf.values():
            if len(mat_units) < 4:
                continue
            tail_counts: Dict[str, int] = {}
            for u in mat_units:
                pre_table = str(u.get("text") or "").split("[頁內結構化表格]", 1)[0]
                non_empty = [ln.strip() for ln in pre_table.splitlines() if ln.strip() and not re.match(r"^\d{1,3}$", ln.strip())]
                if non_empty:
                    last_ln = non_empty[-1]
                    if 1 <= len(last_ln) <= 24:
                        tail_counts[last_ln] = tail_counts.get(last_ln, 0) + 1
            repeated_footers = {k for k, cnt in tail_counts.items() if cnt >= max(3, int(len(mat_units) * 0.4))}
            if repeated_footers:
                for u in mat_units:
                    txt_orig = str(u.get("text") or "")
                    if "[頁內結構化表格]" in txt_orig:
                        head_part, tbl_part = txt_orig.split("[頁內結構化表格]", 1)
                        tbl_suffix = "\n[頁內結構化表格]" + tbl_part
                    else:
                        head_part, tbl_suffix = txt_orig, ""
                    ln_list = head_part.splitlines()
                    # 只移除頁面尾部（最後 3 行內）的重複頁尾，不誤刪頁首標題
                    cut_from = max(1, len(ln_list) - 3)
                    cleaned_tail = [
                        ln for idx_l, ln in enumerate(ln_list)
                        if not (idx_l >= cut_from and ln.strip() in repeated_footers)
                    ]
                    u["text"] = "\n".join(cleaned_tail).strip() + tbl_suffix

        effective_parser_version = (
            TEXTBOOK_PARSER_VERSION if TEXTBOOK_PARSER_VERSION in parser_versions else sorted(parser_versions)[0]
        )
        return selected_metas, content_map, units, unit_source_map, effective_parser_version

    # ==================== 視覺頁準備（選擇性算繪與誠實狀態追蹤） ====================

    def _prepare_visual_assets(
        self,
        units: List[Dict[str, Any]],
        *,
        supports_vision: bool,
        max_vision_pages: int = DEFAULT_MAX_VISION_PAGES,
        pinned_vision_pages: Optional[Sequence[int]] = None,
    ) -> Tuple[Dict[Tuple[str, int], Dict[str, Any]], Dict[str, Any]]:
        """執行 Visual Triage 並只針對選中 PDF 頁進行 PNG 算繪。
        回傳：(rendered_images_by_mat_page, vision_summary)
        """
        pdf_units = [u for u in units if u.get("file_type") == "pdf" and isinstance(u.get("page"), int)]
        if not pdf_units:
            return {}, {
                "max_vision_pages": max_vision_pages,
                "base_vision_budget": max_vision_pages,
                "effective_vision_budget": max_vision_pages,
                "adaptive_budget_reason": "no_pdf_pages",
                "pinned_vision_pages": [],
                "succeeded_pages": [],
                "failed_pages": [],
                "skipped_budget_pages": [],
                "model_unsupported_pages": [],
                "not_needed_pages": [],
                "not_needed_count": len(units),
                "render_profiles": {},
            }

        budget_info = DocumentParserService.compute_adaptive_vision_budget(
            pdf_units,
            base_budget=max_vision_pages,
        )
        # 若呼叫端使用預設值，啟用自適應預算；若呼叫端明確指定自訂上限，則嚴格尊重該上限
        effective_budget = (
            budget_info["effective_budget"]
            if max_vision_pages == self.DEFAULT_MAX_VISION_PAGES
            else max_vision_pages
        )

        triage = DocumentParserService.triage_visual_pages(
            pdf_units,
            max_vision_pages=effective_budget,
            pinned_pages=pinned_vision_pages,
        )
        selected_page_nums = [item["page"] for item in triage["selected_pages"]]
        skipped_page_nums = [item["page"] for item in triage["skipped_budget_pages"]]
        not_needed_pages = list(triage["not_needed_pages"])
        not_needed_count = len(not_needed_pages)

        if not supports_vision:
            # 模型不支援視覺：所有候選頁皆誠實列為 model_unsupported_pages 與 skipped_budget_pages，絕不偽裝已讀圖
            all_unprocessed = sorted(set(selected_page_nums + skipped_page_nums))
            return {}, {
                "max_vision_pages": effective_budget,
                "base_vision_budget": max_vision_pages,
                "effective_vision_budget": effective_budget,
                "adaptive_budget_reason": budget_info["reason"],
                "pinned_vision_pages": triage["pinned_pages"],
                "succeeded_pages": [],
                "failed_pages": [],
                "skipped_budget_pages": all_unprocessed,
                "model_unsupported_pages": all_unprocessed,
                "not_needed_pages": not_needed_pages,
                "not_needed_count": not_needed_count,
                "render_profiles": {},
            }

        # 建立 (material_id, page) 對應以便多份 PDF 時精準算繪
        page_to_units: Dict[int, List[Dict[str, Any]]] = {}
        for u in pdf_units:
            page_to_units.setdefault(int(u["page"]), []).append(u)

        rendered_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
        succeeded_pages: List[int] = []
        cache_hit_pages: List[int] = []
        failed_pages: List[Dict[str, Any]] = []
        render_profiles: Dict[int, Dict[str, Any]] = {}
        page_caches_by_mid: Dict[str, Dict[int, Dict[str, Any]]] = {}
        file_mtimes_by_mid: Dict[str, Optional[float]] = {}
        text_cache_pending: Dict[str, List[Dict[str, Any]]] = {}

        def _get_mtime(mid_key: str) -> Optional[float]:
            import os
            if mid_key not in file_mtimes_by_mid:
                fp_local = self._file_path_resolver(mid_key)
                if fp_local and os.path.exists(fp_local):
                    try:
                        file_mtimes_by_mid[mid_key] = float(os.path.getmtime(fp_local))
                    except OSError:
                        file_mtimes_by_mid[mid_key] = None
                else:
                    file_mtimes_by_mid[mid_key] = None
            return file_mtimes_by_mid[mid_key]

        # 1) 為所有 PDF 頁面計算一致的 content_hash，並將純文字頁寫入逐頁快取
        selected_set = set(selected_page_nums)
        for u in pdf_units:
            mid = u["material_id"]
            pnum = int(u["page"])
            raw_txt = str(u.get("raw_text") or u.get("text") or "")
            expected_hash = MaterialService.compute_page_content_hash(
                pnum,
                raw_txt,
                image_count=int(u.get("image_count") or 0),
                drawing_count=int(u.get("drawing_count") or 0),
                file_mtime=_get_mtime(mid),
            )
            u["page_content_hash"] = expected_hash
            if mid not in page_caches_by_mid:
                page_caches_by_mid[mid] = MaterialService.get_page_parse_cache(mid)
            if pnum not in selected_set and raw_txt.strip():
                cached_entry = page_caches_by_mid[mid].get(pnum)
                hit_info = MaterialService.check_page_cache_hit(
                    cached_entry,
                    expected_hash=expected_hash,
                    require_vision=False,
                )
                if not hit_info["text_hit"]:
                    text_cache_pending.setdefault(mid, []).append({
                        "page_num": pnum,
                        "text_content": raw_txt,
                        "extraction_source": "text_layer",
                        "extraction_status": "succeeded",
                        "content_hash": expected_hash,
                    })

        for pnum in selected_page_nums:
            matched_units = page_to_units.get(pnum) or []
            if not matched_units:
                continue
            u = matched_units[0]
            mid = u["material_id"]
            if mid not in page_caches_by_mid:
                page_caches_by_mid[mid] = MaterialService.get_page_parse_cache(mid)
            cached_entry = page_caches_by_mid[mid].get(pnum)
            expected_hash = str(u.get("page_content_hash") or MaterialService.compute_page_content_hash(
                pnum,
                str(u.get("raw_text") or u.get("text") or ""),
                image_count=int(u.get("image_count") or 0),
                drawing_count=int(u.get("drawing_count") or 0),
                file_mtime=_get_mtime(mid),
            ))
            hit_info = MaterialService.check_page_cache_hit(
                cached_entry,
                expected_hash=expected_hash,
                require_vision=True,
            )
            if hit_info["vision_hit"] and cached_entry is not None:
                u["cached_vision_caption"] = str(cached_entry.get("vision_caption") or "")
                cache_hit_pages.append(pnum)
                succeeded_pages.append(pnum)
                continue

            # 若該頁有文字層但尚未寫入文字快取，先以 partial 狀態持久化文字層結果
            raw_txt = str(u.get("raw_text") or u.get("text") or "")
            if raw_txt.strip() and not hit_info["text_hit"]:
                text_cache_pending.setdefault(mid, []).append({
                    "page_num": pnum,
                    "text_content": raw_txt,
                    "extraction_source": "text_layer",
                    "extraction_status": "partial",
                    "content_hash": expected_hash,
                })

            fp = self._file_path_resolver(mid)
            if not fp:
                failed_pages.append({"page": pnum, "reason": "找不到實體 PDF 檔案，無法視覺解析此頁"})
                continue
            prof = DocumentParserService.recommend_page_render_profile(u)
            render_res = DocumentParserService.render_page_png_base64(
                fp,
                pnum,
                dpi=prof["dpi"],
                max_dimension=prof["max_dimension"],
            )
            if render_res.get("success") and render_res.get("base64"):
                rendered_map[(mid, pnum)] = {
                    "material_id": mid,
                    "mime_type": render_res["mime_type"],
                    "data": render_res["base64"],
                    "label": f"[{u['material_title']} 第 {pnum} 頁原頁截圖]",
                    "page": pnum,
                    "render_profile": prof["profile"],
                    "dpi": prof["dpi"],
                    "content_hash": expected_hash,
                    "text_content": raw_txt,
                }
                render_profiles[pnum] = prof
                succeeded_pages.append(pnum)
            else:
                failed_pages.append({
                    "page": pnum,
                    "reason": _clean_str(render_res.get("error")) or "頁面轉圖失敗",
                })

        for mid_key, entries in text_cache_pending.items():
            if entries:
                self.save_page_parse_results(mid_key, entries)

        return rendered_map, {
            "max_vision_pages": effective_budget,
            "base_vision_budget": max_vision_pages,
            "effective_vision_budget": effective_budget,
            "adaptive_budget_reason": budget_info["reason"],
            "pinned_vision_pages": triage["pinned_pages"],
            "succeeded_pages": succeeded_pages,
            "cache_hit_pages": cache_hit_pages,
            "failed_pages": failed_pages,
            "skipped_budget_pages": skipped_page_nums,
            "model_unsupported_pages": [],
            "not_needed_pages": not_needed_pages,
            "not_needed_count": not_needed_count,
            "render_profiles": render_profiles,
        }

    @staticmethod
    def save_page_parse_results(
        material_id: str,
        entries: List[Dict[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """將逐頁文字／OCR／視覺解析結果寫入目前使用者的教材逐頁快取（供 StudyNote 與 ChapterReview 共用）。"""
        return MaterialService.upsert_page_parse_cache(material_id, entries)

    # ==================== 主入口：取得快取或建構 MKP ====================

    def get_or_build_pack(
        self,
        *,
        material_ids: Sequence[str],
        subject_name: str,
        subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        owner_user_id: str = "local_default",
        scope_type: str = "full_material",
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
        page_start: Optional[int] = None,
        page_end: Optional[int] = None,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        max_vision_pages: int = DEFAULT_MAX_VISION_PAGES,
        pinned_vision_pages: Optional[Sequence[int]] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """共用入口：先檢查 5 維隔離快取；未命中或 force_refresh 時執行深度教材理解並持久化。"""
        norm_ws = _clean_str(workspace_id) or None
        norm_owner = _clean_str(owner_user_id) or "local_default"

        selected_metas, content_map, units, unit_source_map, parser_ver = self._load_scoped_materials_and_units(
            material_ids=material_ids,
            workspace_id=norm_ws,
            page_start=page_start,
            page_end=page_end,
        )

        scope_obj = {
            "scope_type": _clean_str(scope_type) or "full_material",
            "chapter_id": _clean_str(chapter_id) or None,
            "chapter_name": _clean_str(chapter_name),
            "page_start": page_start,
            "page_end": page_end,
        }
        scope_hash = compute_scope_hash(scope_obj)
        scope_obj["scope_hash"] = scope_hash

        mat_fp = compute_material_content_fingerprint(
            [m["material_id"] for m in selected_metas], content_map
        )
        vis_hash = compute_vision_config_hash(
            max_vision_pages=max_vision_pages,
            pinned_vision_pages=pinned_vision_pages,
        )

        # 解析執行期 AI 設定（fail-closed 捕獲無效設定）
        runtime_cfg: Optional[Dict[str, Any]] = None
        config_error_msg: Optional[str] = None
        try:
            runtime_cfg = self._llm_client.resolve_runtime_config(
                ai_source=ai_source,
                provider=provider if ai_source == "personal" else None,
                model=model if ai_source == "personal" else None,
                personal_key=personal_key if ai_source == "personal" else None,
            )
        except Exception as e:
            config_error_msg = LLMClient.sanitize_error_message(
                e, secret_key=personal_key, default_message="AI 平台設定無效"
            )

        has_cloud_key = bool(runtime_cfg and runtime_cfg.get("has_key"))
        eff_provider = runtime_cfg["provider"] if has_cloud_key else "local"
        eff_model = runtime_cfg["model"] if has_cloud_key else "local-rules"

        comp_key = compute_composite_cache_key(
            workspace_id=norm_ws,
            owner_user_id=norm_owner,
            material_ids=[m["material_id"] for m in selected_metas],
            scope_hash=scope_hash,
            material_content_fingerprint=mat_fp,
            parser_version=parser_ver,
            provider=eff_provider,
            model=eff_model,
            prompt_version=self._prompt_version,
            vision_config_hash=vis_hash,
        )

        if not force_refresh:
            cached = self._repository.find_by_cache_key(
                comp_key,
                workspace_id=norm_ws,
                owner_user_id=norm_owner,
            )
            if cached is not None:
                return {"pack": cached, "cache_hit": True}

        # 未命中快取 → 建構全新 MKP
        if not has_cloud_key:
            fallback_status = (
                "local_fallback_config_error" if config_error_msg else "local_fallback_no_key"
            )
            _, vis_summary = self._prepare_visual_assets(
                units,
                supports_vision=False,
                max_vision_pages=max_vision_pages,
                pinned_vision_pages=pinned_vision_pages,
            )
            pack = self._build_local_fallback_pack(
                selected_metas=selected_metas,
                units=units,
                unit_source_map=unit_source_map,
                subject_name=subject_name,
                subject_id=subject_id,
                workspace_id=norm_ws,
                owner_user_id=norm_owner,
                scope_obj=scope_obj,
                mat_fp=mat_fp,
                parser_ver=parser_ver,
                vis_hash=vis_hash,
                vis_summary=vis_summary,
                fallback_status=fallback_status,
                fallback_issue=config_error_msg or "尚未設定雲端 AI API Key，目前為本地規則基礎整理（非雲端 AI 深度理解）。",
            )
            saved = self._repository.save_pack(pack)
            return {"pack": saved, "cache_hit": False}

        # 雲端 AI 深度理解管線
        cap = (
            self._llm_client.get_model_capability(eff_provider, eff_model)
            if hasattr(self._llm_client, "get_model_capability")
            else LLMClient.get_model_capability(eff_provider, eff_model)
        )
        rendered_images, vis_summary = self._prepare_visual_assets(
            units,
            supports_vision=bool(cap.get("supports_vision", False)),
            max_vision_pages=max_vision_pages,
            pinned_vision_pages=pinned_vision_pages,
        )

        pack = self._run_cloud_deep_understanding(
            selected_metas=selected_metas,
            units=units,
            unit_source_map=unit_source_map,
            rendered_images=rendered_images,
            vis_summary=vis_summary,
            subject_name=subject_name,
            subject_id=subject_id,
            workspace_id=norm_ws,
            owner_user_id=norm_owner,
            scope_obj=scope_obj,
            mat_fp=mat_fp,
            parser_ver=parser_ver,
            vis_hash=vis_hash,
            provider=eff_provider,
            model=eff_model,
            api_key=personal_key if ai_source == "personal" else None,
            capability=cap,
        )
        saved = self._repository.save_pack(pack)
        return {"pack": saved, "cache_hit": False}

    # ==================== 雲端 AI 三階段深度理解引擎 ====================

    def _reset_run_usage_log(self) -> None:
        with self._usage_lock:
            self._tls_usage.records = []

    def _summarize_run_usage(self) -> Dict[str, Any]:
        with self._usage_lock:
            recs = list(getattr(self._tls_usage, "records", None) or [])
        in_tok = sum(int(r.get("prompt_token_count") or 0) for r in recs)
        out_tok = sum(int(r.get("candidates_token_count") or 0) for r in recs)
        th_tok = sum(int(r.get("thoughts_token_count") or 0) for r in recs)
        tot_tok = sum(int(r.get("total_token_count") or 0) for r in recs)
        costs = [r.get("estimated_cost_usd") for r in recs if isinstance(r.get("estimated_cost_usd"), (int, float))]
        return {
            "calls_count": len(recs),
            "prompt_token_count": in_tok,
            "candidates_token_count": out_tok,
            "thoughts_token_count": th_tok,
            "total_token_count": tot_tok,
            "estimated_cost_usd": round(sum(costs), 6) if costs else None,
        }

    def _call_llm_json(
        self,
        prompt: str,
        *,
        provider: str,
        model: str,
        api_key: Optional[str],
        capability: Dict[str, Any],
        images: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "temperature": 0.2,
            "provider": provider,
            "model": model,
            "api_key": api_key,
            "max_tokens": max_tokens or int(capability.get("max_output_tokens") or 4096),
            "timeout": timeout or int(capability.get("default_timeout") or 90),
            "expected_type": dict,
        }
        if images:
            kwargs["images"] = images
        if capability.get("supports_json_mode"):
            kwargs["response_json_mode"] = True
        parsed = self._llm_client.generate_json(**kwargs)
        # 每次呼叫後擷取實際 usage metadata 供真實成本校準
        usage = (
            self._llm_client.get_last_usage()
            if hasattr(self._llm_client, "get_last_usage")
            else None
        )
        if isinstance(usage, dict):
            entry = dict(usage)
            entry["estimated_cost_usd"] = LLMClient.estimate_usage_cost_usd(usage)
            with self._usage_lock:
                if not hasattr(self._tls_usage, "records") or self._tls_usage.records is None:
                    self._tls_usage.records = []
                self._tls_usage.records.append(entry)
        return parsed

    def _build_blueprint_prompt(
        self,
        *,
        subject_name: str,
        chapter_hint: str,
        units: List[Dict[str, Any]],
        vis_summary: Dict[str, Any],
        per_page_chars: int = 1800,
        prior_segments_context: str = "",
    ) -> str:
        lines: List[str] = []
        for u in units:
            flags = []
            is_admin = (
                u.get("file_type") == "pdf"
                and isinstance(u.get("page"), int)
                and is_administrative_page(
                    str(u.get("raw_text") or u.get("text") or ""),
                    page_number=int(u["page"]),
                    subject_name=subject_name,
                )
            )
            if is_admin:
                flags.append("行政封面／聯絡頁：請列於 skipped_noise_unit_ids")
            else:
                if u.get("suspected_formula_encoding_loss"):
                    flags.append("含疑似公式符號頁")
                if u.get("image_count", 0) > 0:
                    compact_len = len(re.sub(r"\s+", "", str(u.get("text") or "")))
                    if compact_len < 150:
                        flags.append(f"低文字高圖片頁（含{u['image_count']}張圖）：含關鍵截圖／程式碼／圖表，請併入相鄰核心知識單元並在 Stage B 由視覺模型解讀，切勿略過")
                    else:
                        flags.append(f"含{u['image_count']}張圖")
                if u.get("drawing_count", 0) >= 25:
                    flags.append("含複雜向量圖")
            flag_str = f" [{'、'.join(flags)}]" if flags else ""
            snippet = _sanitize_prompt_block(u["text"][:per_page_chars])
            lines.append(f"### {u['unit_id']} | {u['location_label']}{flag_str}\n{snippet}")

        body = "\n\n".join(lines)
        prior_block = (
            f"【先前區段已識別之知識單元與術語脈絡（請延續術語並避免重複切分）】\n{prior_segments_context}\n\n"
            if prior_segments_context
            else ""
        )
        return (
            f"你是一位頂尖大學助教與教材架構師。請完整閱讀以下「{subject_name}」"
            f"{('（章節：' + chapter_hint + '）') if chapter_hint else ''}教材內容，"
            "從知識邏輯而非投影片頁碼出發，規劃一份「全域知識藍圖」。\n\n"
            f"{prior_block}"
            "【嚴格原則】\n"
            "1. 必須依知識邏輯重組為 3 至 6 個核心知識單元（knowledge_units），將散落不同頁面的同一主題（例如背景案例、漏洞／概念原理、程式碼／操作展示、防禦／應用對策）整合在一起，"
            "嚴禁把每一頁投影片標題、單行輸入範例或半截英文句子逐一列成扁平清單！\n"
            "2. 僅在教材確實存在先備或推導依賴時，才標示 prerequisite_unit_ids / leads_to_unit_ids；"
            "嚴禁僅因兩個主題出現在相鄰頁碼就認定兩者有因果或先備關係！\n"
            "3. 每個單元列出實際涵蓋的 source_unit_ids（必須精確使用下方提供的 U:... 代碼）；對於標註『低文字高圖片頁』的截圖／程式碼／案例頁，務必併入所屬主題單元，不要因文字少就丟棄。\n"
            "4. 跳過純封面、主講人／授課教師／課程助教聯絡頁、Email／純網址頁、純選擇題練習頁、重要術語過場頁、Example/Note 裝飾頁（在 skipped_noise_unit_ids 列出）。\n"
            "5. 同時整理一份簡潔的全域專有名詞表（glossary，最多 15 項）供後續逐單元撰寫維持術語一致。\n\n"
            "請嚴格回傳合法 JSON 物件（繁體中文）：\n"
            "{\n"
            '  "title": "本教材核心主題標題",\n'
            '  "executive_summary": "2-4句高密度整體架構導讀",\n'
            '  "learning_objectives": ["學習目標1", "學習目標2"],\n'
            '  "prerequisites": ["先備知識1"],\n'
            '  "glossary": [{"term": "術語", "brief": "簡明定義"}],\n'
            '  "skipped_noise_unit_ids": ["U:..."],\n'
            '  "units": [\n'
            "    {\n"
            '      "unit_id": "ku-1",\n'
            '      "title": "單元主題名稱",\n'
            '      "why_it_matters": "為什麼需要學此單元",\n'
            '      "prerequisite_unit_ids": [],\n'
            '      "leads_to_unit_ids": ["ku-2"],\n'
            '      "source_unit_ids": ["U:..."]\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"<TEXTBOOK_CONTENT>\n{body}\n</TEXTBOOK_CONTENT>"
        )

    def _build_unit_deep_prompt(
        self,
        *,
        subject_name: str,
        unit_plan: Dict[str, Any],
        unit_sources: List[Dict[str, Any]],
        glossary: List[Dict[str, str]],
        neighbor_context: str,
        vision_warning_note: str,
        chapter_blueprint_context: str = "",
        prior_units_digest: str = "",
    ) -> str:
        page_blocks: List[str] = []
        for u in unit_sources:
            block = f"### {u['unit_id']} | {u['location_label']}\n{_sanitize_prompt_block(u['text'])}"
            cached_cap = str(u.get("cached_vision_caption") or "").strip()
            if cached_cap:
                block += f"\n【已快取之原頁視覺解析】\n{_sanitize_prompt_block(cached_cap)}"
            page_blocks.append(block)
        pages_text = "\n\n".join(page_blocks)
        glossary_str = "\n".join(
            f"- {g.get('term', '')}: {g.get('brief', '')}"
            for g in glossary[:15]
            if isinstance(g, dict) and g.get("term")
        )
        allowed_ids = [u["unit_id"] for u in unit_sources]

        blueprint_block = f"【全章知識藍圖脈絡】\n{chapter_blueprint_context}\n" if chapter_blueprint_context else ""
        prior_block = f"【先前單元已建立概念與公式（避免重複定義，必要時建立跨單元關聯）】\n{prior_units_digest}\n" if prior_units_digest else ""
        glossary_block = f"【全域術語表】\n{glossary_str}\n" if glossary_str else ""
        warning_block = f"【重要視覺限制警告】\n{vision_warning_note}\n" if vision_warning_note else ""

        return (
            f"你是一位擅長深度教學的「{subject_name}」大學助教，正在撰寫知識單元「{unit_plan['title']}」的深度教材解析。\n"
            f"本單元在全章脈絡中的位置：{neighbor_context}\n"
            f"{blueprint_block}"
            f"{prior_block}"
            f"{glossary_block}"
            f"{warning_block}\n"
            "【嚴格教學品質要求】\n"
            "1. narrative_markdown：必須先綜合理解本單元涵蓋的所有頁面與附帶截圖，再用連貫、有邏輯的大學講義口吻撰寫深度教學長文（包含：核心動機 → 白話直覺 → 嚴謹定義與運作原理 → 關鍵程式碼／操作／公式解析 → 典型案例拆解 → 考場陷阱），在段落中標示 [第 X 頁]；**嚴禁逐頁照抄投影片條列或重複貼上相同原文**。\n"
            "2. concepts：嚴格區分核心概念與行政／碎片雜訊；**嚴禁**收錄 Email、獨立網址、http/https、教師／助教聯絡資訊、課程名封面、純輸入攻擊字串、Example/Note/練習標籤或半截英文句子。每個概念的 definition（它是什麼）與 core_principle（它如何運作／背後機制）**必須內容有實質區別，嚴禁互相複製貼上**（若無獨立機制可留空）；並補齊 why_needed、intuitive_explanation、applicable_conditions、when_to_use_or_recognize、related_concept_ids 與 concrete_example。\n"
            "3. 嚴格區分「教材原始內容」與「AI 延伸補充」：教材實際提到的內容標 provenance='material_direct'（或由截圖讀出標 'material_vision_extracted'）並附真實 source_unit_ids；額外教學補充或背景脈絡標 provenance='ai_pedagogical_synthesis' 且不得假裝成老師課堂原話。\n"
            "4. formulas：只收錄真正的數學／統計／演算法複雜度公式！**絕對禁止**將符號定義（如 A = Planned to Purchase、E = 偶數）或單一例題代入算式誤放進公式區；時間／空間複雜度（如 O(1)、O(n)）必須寫明針對何種操作或資源、符號意義與適用範圍，不可只丟出孤立符號。每條必備 formula_latex（標準 LaTeX）、formula_plain、formula_status（明確區分三類：教材可靠辨識為 'verified'、AI 推導補充為 'ai_supplement'、原頁模糊／截斷無法確認則填 'pending_confirmation' 且絕不猜測編造）、variables、conditions、when_to_use、calculation_steps、common_mistakes。\n"
            "5. worked_examples：保留並深入解析教材中具教學價值的案例、程式碼、攻擊／防禦實例與題目，提供完整要素（problem_statement、known_conditions、question_goal、concept_links、formula_or_method_choice、step_by_step_solution、final_answer、common_mistakes、key_takeaway）。明確標示 solution_provenance：教材原有解答標 'material_original'、AI 額外推導標 'ai_derived_solution'、教材資訊不足無法可靠推導則標 'pending_confirmation' 且絕不編造。\n"
            "6. misconceptions：寫出具體會犯的思維錯誤與明確避錯判斷問句，禁止空泛口號。\n"
            "7. 若教材包含程式碼截圖、架構圖或流程圖且圖片已隨本次請求附上，請確實解讀圖中關鍵邏輯；若圖片未能解析，必須明確標示無法辨識並提醒參見原頁，**絕不得自行編造不存在的程式碼或圖表內容**。\n"
            f"8. source_unit_ids 只能從本次允許的代碼中選取：{json.dumps(allowed_ids, ensure_ascii=False)}；若為 AI 教學延伸補充無單一頁對應則留空 []。\n\n"
            "請嚴格回傳合法 JSON 物件（繁體中文）：\n"
            "{\n"
            '  "narrative_markdown": "## ...（完整教學長文）",\n'
            '  "key_points": ["本單元核心結論1", "本單元核心結論2"],\n'
            '  "concepts": [\n'
            '    {"name": "", "definition": "", "core_principle": "", "why_needed": "", "intuitive_explanation": "", "applicable_conditions": "", "when_to_use_or_recognize": "", "related_concept_ids": [], "concrete_example": "", "importance": "high", "provenance": "material_direct", "source_unit_ids": ["U:..."]}\n'
            "  ],\n"
            '  "formulas": [\n'
            '    {"name": "", "formula_latex": "", "formula_plain": "", "formula_status": "verified", "variables": [{"symbol": "", "meaning": ""}], "conditions": "", "when_to_use": "", "calculation_steps": ["步驟1", "步驟2"], "common_mistakes": "", "formula_type": "statistical_formula", "provenance": "material_direct", "source_unit_ids": ["U:..."]}\n'
            "  ],\n"
            '  "worked_examples": [\n'
            '    {"title": "", "problem_statement": "", "known_conditions": "", "question_goal": "", "concept_links": ["考驗觀念"], "formula_or_method_choice": "", "step_by_step_solution": ["步驟1", "步驟2"], "final_answer": "", "common_mistakes": "", "key_takeaway": "", "solution_provenance": "material_original", "source_unit_ids": ["U:..."]}\n'
            "  ],\n"
            '  "misconceptions": [\n'
            '    {"trap": "", "why_wrong": "", "how_to_avoid": "", "provenance": "ai_pedagogical_synthesis", "source_unit_ids": ["U:..."]}\n'
            "  ]\n"
            "}\n\n"
            f"<UNIT_PAGES>\n{pages_text}\n</UNIT_PAGES>"
        )

    def _build_global_synthesis_prompt(
        self,
        *,
        subject_name: str,
        blueprint: Dict[str, Any],
        unit_summaries: List[Dict[str, Any]],
        valid_unit_ids: List[str],
    ) -> str:
        summary_json = json.dumps(unit_summaries, ensure_ascii=False)
        return (
            f"請根據以下「{subject_name}」各知識單元的整理成果，產出跨單元的『具體概念比較表（comparisons）』與知識圖譜邊（edges）。\n"
            "【嚴格要求】\n"
            "1. 只比較「真正存在共同比較基礎與易混淆風險」的概念配對（例如：互斥事件 vs. 獨立事件、排列 vs. 組合、聯合機率 vs. 邊際機率、Stack ADT vs. 陣列實作、ArrayStack vs. NodeStack、push/pop vs. top）。"
            "**嚴禁**強行比較毫無共同比較基礎的兩個主題（例如：資料結構的陣列實作 vs. 程式語言的泛型型別）！\n"
            "2. 每個比較維度都要有實質差異內容（definition / applicability / formula / complexity）、concrete_example（具體例子）、common_mistakes（常見誤用）與 decision_rule（考場一句話判斷準則），嚴禁用通用空話敷衍！\n"
            "3. edges 僅可建立有實質知識依賴或推導依據的邊（relation 可用 prerequisite / derives_from / special_case_of / contrasts_with / applies_to），每條邊必寫 evidence 說明依據；嚴禁僅因頁面相鄰就捏造因果或先備邊！\n"
            f"4. source_unit_ids 僅可引用真實代碼（如 {json.dumps(valid_unit_ids[:12], ensure_ascii=False)} 等）。\n\n"
            "請嚴格回傳合法 JSON 物件：\n"
            "{\n"
            '  "comparisons": [\n'
            "    {\n"
            '      "title": "概念A vs. 概念B",\n'
            '      "items": ["概念A", "概念B"],\n'
            '      "dimensions": [{"dimension": "比較面向", "values": ["A的具體特徵", "B的具體特徵"]}],\n'
            '      "decision_rule": "明確判斷準則",\n'
            '      "concrete_example": "一個能同時看出 A 與 B 差異的具體例子",\n'
            '      "common_mistakes": ["常見混用錯誤"],\n'
            '      "provenance": "ai_pedagogical_synthesis",\n'
            '      "source_unit_ids": ["U:..."]\n'
            "    }\n"
            "  ],\n"
            '  "edges": [{"from": "ku-1", "to": "ku-2", "relation": "prerequisite", "evidence": "ku-2 的公式直接建立在 ku-1 的定義之上"}]\n'
            "}\n\n"
            f"<GLOBAL_BLUEPRINT>\n{summary_json[:18000]}\n</GLOBAL_BLUEPRINT>"
        )

    def _run_stage_a_blueprint(
        self,
        *,
        subject_name: str,
        chapter_hint: str,
        units: List[Dict[str, Any]],
        vis_summary: Dict[str, Any],
        provider: str,
        model: str,
        api_key: Optional[str],
        capability: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], str]:
        """Stage A：依模型能力動態決定單次通讀或分段掃描藍圖，並執行頁碼覆蓋度檢查。"""
        budget = max(8000, int(capability.get("effective_input_budget") or 16000))
        total_tokens = sum(_estimate_tokens(u["text"]) for u in units)

        if total_tokens <= budget:
            strategy = "whole_doc_blueprint_then_unit_deep_write"
            prompt = self._build_blueprint_prompt(
                subject_name=subject_name,
                chapter_hint=chapter_hint,
                units=units,
                vis_summary=vis_summary,
                per_page_chars=1800,
            )
            bp = self._call_llm_json(
                prompt,
                provider=provider,
                model=model,
                api_key=api_key,
                capability=capability,
                max_tokens=min(4096, int(capability.get("max_output_tokens") or 4096)),
            )
        else:
            # 長篇教材分段掃描（每段取 65% budget 並保留 2 頁重疊與先前區段脈絡，絕不硬塞超出模型推理視窗）
            strategy = "segmented_blueprint_then_unit_deep_write"
            seg_budget = max(4000, int(budget * 0.65))
            seg_page_chars = 1100
            segments: List[List[Dict[str, Any]]] = []
            cur: List[Dict[str, Any]] = []
            cur_tok = 0
            for u in units:
                t = _estimate_tokens(u["text"][:seg_page_chars])
                if cur and cur_tok + t > seg_budget:
                    segments.append(cur)
                    overlap = cur[-2:] if len(cur) >= 2 else cur[-1:]
                    cur = list(overlap) + [u]
                    cur_tok = sum(_estimate_tokens(x["text"][:seg_page_chars]) for x in cur)
                else:
                    cur.append(u)
                    cur_tok += t
            if cur:
                segments.append(cur)

            partial_units: List[Dict[str, Any]] = []
            glossary_all: List[Dict[str, str]] = []
            skipped_all: List[str] = []
            for s_idx, seg in enumerate(segments, start=1):
                prior_ctx_parts: List[str] = []
                if partial_units:
                    prior_titles = [str(x.get("title") or "") for x in partial_units[-8:] if x.get("title")]
                    if prior_titles:
                        prior_ctx_parts.append("已規劃單元：" + "、".join(prior_titles))
                if glossary_all:
                    prior_terms = [str(g.get("term") or "") for g in glossary_all[-12:] if g.get("term")]
                    if prior_terms:
                        prior_ctx_parts.append("已建立術語：" + "、".join(prior_terms))
                seg_prompt = self._build_blueprint_prompt(
                    subject_name=f"{subject_name}（第 {s_idx}/{len(segments)} 區段）",
                    chapter_hint=chapter_hint,
                    units=seg,
                    vis_summary=vis_summary,
                    per_page_chars=seg_page_chars,
                    prior_segments_context="\n".join(prior_ctx_parts),
                )
                seg_bp = self._call_llm_json(
                    seg_prompt,
                    provider=provider,
                    model=model,
                    api_key=api_key,
                    capability=capability,
                    max_tokens=min(3072, int(capability.get("max_output_tokens") or 4096)),
                )
                for u_item in (seg_bp.get("units") or []):
                    if isinstance(u_item, dict):
                        partial_units.append(u_item)
                for g_item in (seg_bp.get("glossary") or []):
                    if isinstance(g_item, dict) and g_item.get("term"):
                        glossary_all.append(g_item)
                for sk_id in (seg_bp.get("skipped_noise_unit_ids") or []):
                    if str(sk_id) not in skipped_all:
                        skipped_all.append(str(sk_id))

            # 合併區段藍圖為統一 3-6 單元藍圖，並傳遞所有區段已識別之雜訊頁與術語
            merge_prompt = (
                f"以下是「{subject_name}」長篇教材各區段的初步知識單元，請整併為 3 至 6 個無重複、有邏輯順序的核心知識單元，"
                "並保留全部對應的 source_unit_ids（U:...）與 skipped_noise_unit_ids。嚴格回傳相同格式 JSON 物件。\n\n"
                + json.dumps(
                    {"partial_units": partial_units, "glossary": glossary_all[:25], "skipped_noise_unit_ids": skipped_all},
                    ensure_ascii=False,
                )
            )
            bp = self._call_llm_json(
                merge_prompt,
                provider=provider,
                model=model,
                api_key=api_key,
                capability=capability,
                max_tokens=min(4096, int(capability.get("max_output_tokens") or 4096)),
            )
            if skipped_all:
                merged_sk = list(bp.get("skipped_noise_unit_ids") or [])
                for sk_id in skipped_all:
                    if sk_id not in merged_sk:
                        merged_sk.append(sk_id)
                bp["skipped_noise_unit_ids"] = merged_sk

        # 藍圖覆蓋度檢核與正規化（確保不遺漏核心頁面）
        valid_uid_set = {u["unit_id"] for u in units}
        uid_order = {u["unit_id"]: idx for idx, u in enumerate(units)}
        skipped_set = {
            str(x) for x in (bp.get("skipped_noise_unit_ids") or [])
            if str(x) in valid_uid_set
        }

        norm_units: List[Dict[str, Any]] = []
        assigned = set()
        for idx, raw_u in enumerate(bp.get("units") or [], start=1):
            if not isinstance(raw_u, dict):
                continue
            title = clean_heading_text(_clean_str(raw_u.get("title")))
            if not title or is_noise_heading(title):
                continue
            src_ids = [
                str(x) for x in (raw_u.get("source_unit_ids") or [])
                if str(x) in valid_uid_set
            ]
            if not src_ids:
                continue
            assigned.update(src_ids)
            norm_units.append({
                "unit_id": _clean_str(raw_u.get("unit_id")) or f"ku-{idx}",
                "title": title,
                "why_it_matters": _clean_str(raw_u.get("why_it_matters")),
                "prerequisite_unit_ids": [str(x) for x in (raw_u.get("prerequisite_unit_ids") or []) if str(x).strip()],
                "leads_to_unit_ids": [str(x) for x in (raw_u.get("leads_to_unit_ids") or []) if str(x).strip()],
                "source_unit_ids": src_ids,
            })

        # 若模型回傳空藍圖，依本地分群兜底建立單元骨架
        if not norm_units:
            clustered = cluster_units_into_knowledge_modules(units, subject_name=subject_name)
            hier = clustered.get("knowledge_hierarchy") or []
            if hier:
                for idx, h_item in enumerate(hier[:6], start=1):
                    src_pages = {s.get("page") for s in (h_item.get("sources") or []) if s.get("page")}
                    c_uids = [
                        u["unit_id"] for u in units
                        if (src_pages and u.get("page") in src_pages) or (not src_pages)
                    ]
                    if not c_uids:
                        c_uids = [u["unit_id"] for u in units]
                    assigned.update(c_uids)
                    norm_units.append({
                        "unit_id": f"ku-{idx}",
                        "title": h_item.get("core_concept") or f"核心單元 {idx}",
                        "why_it_matters": h_item.get("summary") or "",
                        "prerequisite_unit_ids": [f"ku-{idx - 1}"] if idx > 1 else [],
                        "leads_to_unit_ids": [],
                        "source_unit_ids": c_uids,
                    })
            else:
                all_uids = [u["unit_id"] for u in units]
                assigned.update(all_uids)
                norm_units.append({
                    "unit_id": "ku-1",
                    "title": f"{subject_name} 核心知識",
                    "why_it_matters": "",
                    "prerequisite_unit_ids": [],
                    "leads_to_unit_ids": [],
                    "source_unit_ids": all_uids,
                })

        # Coverage Gate：檢查是否有非行政、非雜訊的核心頁（包含低字數圖片／程式碼截圖頁！）被模型漏分，若有則依頁序併入最近單元
        uncovered = []
        for u in units:
            if u["unit_id"] in assigned or u["unit_id"] in skipped_set:
                continue
            if u.get("file_type") == "pdf" and isinstance(u.get("page"), int):
                if is_administrative_page(
                    str(u.get("raw_text") or u.get("text") or ""),
                    page_number=int(u["page"]),
                    subject_name=subject_name,
                ):
                    continue
            has_substantive_text = len(u["text"].strip()) >= 30
            has_visual_page = int(u.get("image_count") or 0) >= 1 or int(u.get("visual_priority") or 0) > 0
            if not (has_substantive_text or has_visual_page):
                continue
            if is_exercise_slide([ln.strip() for ln in u["text"].splitlines() if ln.strip()]):
                continue
            uncovered.append(u)
        if uncovered and norm_units:
            for u in uncovered:
                u_pos = uid_order.get(u["unit_id"], 0)
                best_unit = min(
                    norm_units,
                    key=lambda nu: min(abs(uid_order.get(sid, 0) - u_pos) for sid in nu["source_unit_ids"]),
                )
                if u["unit_id"] not in best_unit["source_unit_ids"]:
                    best_unit["source_unit_ids"].append(u["unit_id"])

        bp_out = {
            "title": _clean_str(bp.get("title")) or f"{subject_name} 深度教材理解",
            "executive_summary": _clean_str(bp.get("executive_summary")),
            "learning_objectives": [str(x).strip() for x in (bp.get("learning_objectives") or []) if str(x).strip()],
            "prerequisites": [str(x).strip() for x in (bp.get("prerequisites") or []) if str(x).strip()],
            "glossary": [g for g in (bp.get("glossary") or []) if isinstance(g, dict) and g.get("term")],
            "units": norm_units,
        }
        return bp_out, strategy

    MAX_IMAGES_PER_UNIT_CALL = 6

    def _execute_single_unit(
        self,
        *,
        subject_name: str,
        unit_plan: Dict[str, Any],
        unit_sources: List[Dict[str, Any]],
        glossary: List[Dict[str, str]],
        neighbor_context: str,
        rendered_images: Dict[Tuple[str, int], Dict[str, Any]],
        vis_summary: Dict[str, Any],
        provider: str,
        model: str,
        api_key: Optional[str],
        capability: Dict[str, Any],
        unit_source_map: Dict[str, Dict[str, Any]],
        chapter_blueprint_context: str = "",
        prior_units_digest: str = "",
    ) -> Dict[str, Any]:
        """執行單一知識單元的深度撰寫（含視覺圖附掛、超載／多圖自動拆子塊與視覺失敗誠實警告）。"""
        budget = max(8000, int(capability.get("effective_input_budget") or 16000))
        sub_text_limit = int(budget * 0.75)

        # 若單一單元文字過長或附圖超過 MAX_IMAGES_PER_UNIT_CALL，自動拆為子塊分批理解後合併
        unit_est_tokens = sum(_estimate_tokens(u["text"]) for u in unit_sources)
        unit_img_count = sum(
            1 for u in unit_sources
            if u.get("file_type") == "pdf" and isinstance(u.get("page"), int) and (u["material_id"], int(u["page"])) in rendered_images
        )
        if len(unit_sources) > 1 and (unit_est_tokens > sub_text_limit or unit_img_count > self.MAX_IMAGES_PER_UNIT_CALL):
            sub_chunks: List[List[Dict[str, Any]]] = []
            cur_chunk: List[Dict[str, Any]] = []
            cur_tok = 0
            cur_imgs = 0
            for u in unit_sources:
                u_tok = _estimate_tokens(u["text"])
                has_img = int(
                    u.get("file_type") == "pdf"
                    and isinstance(u.get("page"), int)
                    and (u["material_id"], int(u["page"])) in rendered_images
                )
                if cur_chunk and (cur_tok + u_tok > sub_text_limit or cur_imgs + has_img > self.MAX_IMAGES_PER_UNIT_CALL):
                    sub_chunks.append(cur_chunk)
                    cur_chunk = [u]
                    cur_tok = u_tok
                    cur_imgs = has_img
                else:
                    cur_chunk.append(u)
                    cur_tok += u_tok
                    cur_imgs += has_img
            if cur_chunk:
                sub_chunks.append(cur_chunk)

            if len(sub_chunks) > 1:
                merged_narratives: List[str] = []
                merged_kps: List[str] = []
                merged_warns: List[str] = []
                merged_pages: List[int] = []
                merged_srcs: List[Dict[str, Any]] = []
                merged_concepts: List[Dict[str, Any]] = []
                merged_formulas: List[Dict[str, Any]] = []
                merged_examples: List[Dict[str, Any]] = []
                merged_misc: List[Dict[str, Any]] = []

                for sc_idx, chunk in enumerate(sub_chunks, start=1):
                    sub_plan = dict(unit_plan)
                    sub_plan["title"] = f"{unit_plan['title']}（段落 {sc_idx}/{len(sub_chunks)}）"
                    sub_prior = prior_units_digest
                    if merged_concepts or merged_formulas:
                        local_c = "、".join(c["name"] for c in merged_concepts[-8:] if c.get("name"))
                        local_f = "、".join(f["name"] for f in merged_formulas[-6:] if f.get("name"))
                        chunk_note = f"同單元前段已涵蓋：概念[{local_c or '無'}]、公式[{local_f or '無'}]"
                        sub_prior = f"{sub_prior}\n{chunk_note}".strip()
                    sub_out = self._execute_single_unit(
                        subject_name=subject_name,
                        unit_plan=sub_plan,
                        unit_sources=chunk,
                        glossary=glossary,
                        neighbor_context=neighbor_context,
                        rendered_images=rendered_images,
                        vis_summary=vis_summary,
                        provider=provider,
                        model=model,
                        api_key=api_key,
                        capability=capability,
                        unit_source_map=unit_source_map,
                        chapter_blueprint_context=chapter_blueprint_context,
                        prior_units_digest=sub_prior,
                    )
                    su = sub_out["unit"]
                    if su.get("narrative_markdown"):
                        merged_narratives.append(su["narrative_markdown"])
                    for kp in (su.get("key_points") or []):
                        if kp not in merged_kps:
                            merged_kps.append(kp)
                    for vw in (su.get("vision_warnings") or []):
                        if vw not in merged_warns:
                            merged_warns.append(vw)
                    for p in (su.get("covered_pages") or []):
                        if p not in merged_pages:
                            merged_pages.append(p)
                    merged_srcs.extend(su.get("sources") or [])
                    merged_concepts.extend(sub_out["concepts"])
                    merged_formulas.extend(sub_out["formulas"])
                    merged_examples.extend(sub_out["worked_examples"])
                    merged_misc.extend(sub_out["misconceptions"])

                return {
                    "unit": {
                        "unit_id": unit_plan["unit_id"],
                        "title": unit_plan["title"],
                        "why_it_matters": unit_plan.get("why_it_matters") or "",
                        "prerequisite_unit_ids": unit_plan.get("prerequisite_unit_ids") or [],
                        "leads_to_unit_ids": unit_plan.get("leads_to_unit_ids") or [],
                        "narrative_markdown": "\n\n".join(merged_narratives),
                        "key_points": merged_kps[:16],
                        "covered_pages": sorted(merged_pages),
                        "vision_warnings": merged_warns,
                        "sources": merged_srcs[:8],
                        "citation_status": "cited" if merged_srcs else "unverified",
                    },
                    "concepts": merged_concepts,
                    "formulas": merged_formulas,
                    "worked_examples": merged_examples,
                    "misconceptions": merged_misc,
                }

        failed_page_set = {fp["page"] for fp in (vis_summary.get("failed_pages") or [])}
        skipped_page_set = set(vis_summary.get("skipped_budget_pages") or [])

        unit_pages = sorted({u["page"] for u in unit_sources if isinstance(u.get("page"), int)})
        unit_vision_warnings: List[str] = []
        failed_in_unit = [p for p in unit_pages if p in failed_page_set]
        skipped_in_unit = [p for p in unit_pages if p in skipped_page_set]
        if failed_in_unit:
            unit_vision_warnings.append(
                f"第 {', '.join(map(str, failed_in_unit))} 頁圖片視覺解析失敗，相關程式碼或圖表請參見原教材（系統絕不憑空補造）。"
            )
        if skipped_in_unit:
            unit_vision_warnings.append(
                f"第 {', '.join(map(str, skipped_in_unit))} 頁因超過視覺解析上限或模型不支援視覺而未解析圖片，建議調高上限或手動指定此頁。"
            )
        warning_note = "\n".join(unit_vision_warnings)

        # 收集本單元對應的視覺頁 PNG
        unit_images: List[Dict[str, Any]] = []
        for u in unit_sources:
            if u.get("file_type") == "pdf" and isinstance(u.get("page"), int):
                img = rendered_images.get((u["material_id"], int(u["page"])))
                if img:
                    unit_images.append(img)

        prompt = self._build_unit_deep_prompt(
            subject_name=subject_name,
            unit_plan=unit_plan,
            unit_sources=unit_sources,
            glossary=glossary,
            neighbor_context=neighbor_context,
            vision_warning_note=warning_note,
            chapter_blueprint_context=chapter_blueprint_context,
            prior_units_digest=prior_units_digest,
        )

        # 若攜帶圖片呼叫失敗，先記錄為視覺解析失敗再嘗試純文字補救（且加上嚴格禁止編造圖片警告）
        try:
            raw_res = self._call_llm_json(
                prompt,
                provider=provider,
                model=model,
                api_key=api_key,
                capability=capability,
                images=unit_images if unit_images else None,
            )
            if unit_images:
                # 視覺解析成功後自動寫回逐頁快取（供後續 StudyNote／ChapterReview 共用）
                nar = _clean_str(raw_res.get("narrative_markdown"))
                kps = [
                    _clean_str(k) for k in (raw_res.get("key_points") or []) if _clean_str(k)
                ]
                caption_summary = (nar[:800] if nar else "") or ("；".join(kps[:4]) if kps else _clean_str(unit_plan.get("title")))
                by_mid_ok: Dict[str, List[Dict[str, Any]]] = {}
                for img in unit_images:
                    img_mid = str(img.get("material_id") or "")
                    if not img_mid:
                        continue
                    by_mid_ok.setdefault(img_mid, []).append({
                        "page_num": int(img["page"]),
                        "text_content": str(img.get("text_content") or ""),
                        "vision_caption": caption_summary,
                        "extraction_source": "cloud_vision",
                        "extraction_status": "succeeded",
                        "content_hash": str(img.get("content_hash") or ""),
                    })
                for img_mid, entries in by_mid_ok.items():
                    self.save_page_parse_results(img_mid, entries)
        except Exception as e:
            if unit_images:
                err_clean = LLMClient.sanitize_error_message(e, secret_key=api_key, default_message="多模態請求失敗")
                by_mid_fail: Dict[str, List[Dict[str, Any]]] = {}
                for img in unit_images:
                    pnum = int(img["page"])
                    if pnum not in failed_page_set:
                        vis_summary["failed_pages"].append({"page": pnum, "reason": f"視覺呼叫失敗：{err_clean}"})
                        failed_page_set.add(pnum)
                    if pnum in vis_summary["succeeded_pages"]:
                        vis_summary["succeeded_pages"].remove(pnum)
                    img_mid = str(img.get("material_id") or "")
                    if img_mid:
                        by_mid_fail.setdefault(img_mid, []).append({
                            "page_num": pnum,
                            "text_content": str(img.get("text_content") or ""),
                            "extraction_source": "cloud_vision",
                            "extraction_status": "failed",
                            "content_hash": str(img.get("content_hash") or ""),
                        })
                for img_mid, entries in by_mid_fail.items():
                    self.save_page_parse_results(img_mid, entries)
                unit_vision_warnings.append(
                    f"第 {', '.join(str(i['page']) for i in unit_images)} 頁雲端多模態解析失敗，已誠實退回純文字分析，不猜測圖片內容。"
                )
                fallback_prompt = self._build_unit_deep_prompt(
                    subject_name=subject_name,
                    unit_plan=unit_plan,
                    unit_sources=unit_sources,
                    glossary=glossary,
                    neighbor_context=neighbor_context,
                    vision_warning_note="\n".join(unit_vision_warnings),
                    chapter_blueprint_context=chapter_blueprint_context,
                    prior_units_digest=prior_units_digest,
                )
                raw_res = self._call_llm_json(
                    fallback_prompt,
                    provider=provider,
                    model=model,
                    api_key=api_key,
                    capability=capability,
                    images=None,
                )
            else:
                raise

        return self._sanitize_unit_output(
            unit_plan=unit_plan,
            unit_sources=unit_sources,
            raw_res=raw_res,
            unit_source_map=unit_source_map,
            unit_vision_warnings=unit_vision_warnings,
            vision_used_pages=set(vis_summary.get("succeeded_pages") or []),
        )

    @staticmethod
    def _normalize_narrative_unit_ids(
        narrative_md: str,
        *,
        unit_source_map: Dict[str, Dict[str, Any]],
    ) -> str:
        """將正文中殘留的內部 [U:<material_id>:pN] 代碼正規化為可讀的 [第 N 頁]（無法確認頁碼時不猜測）。"""
        text = str(narrative_md or "")
        if not text or "U:" not in text:
            return text

        def _repl(match: re.Match) -> str:
            uid = match.group(1)
            ref = unit_source_map.get(uid)
            if isinstance(ref, dict):
                if isinstance(ref.get("page"), int) and ref["page"] >= 1:
                    return f"[第 {ref['page']} 頁]"
                loc = _clean_str(ref.get("location_label"))
                if loc:
                    return f"[{loc}]"
            return ""

        text = re.sub(r"\[(U:[A-Za-z0-9._:-]+)\]", _repl, text)
        text = re.sub(r"\b(U:[0-9a-fA-F\-]{8,}:(?:p\d+|s\d+))\b", _repl, text)
        return re.sub(r"[ \t]{2,}", " ", text).strip()

    def _resolve_verified_sources(
        self,
        raw_ids: Any,
        unit_source_map: Dict[str, Dict[str, Any]],
        allowed_ids: Sequence[str],
    ) -> List[Dict[str, Any]]:
        allowed_set = set(allowed_ids)
        out: List[Dict[str, Any]] = []
        seen = set()
        if isinstance(raw_ids, list):
            for rid in raw_ids:
                s = _clean_str(rid)
                if s in allowed_set and s in unit_source_map:
                    ref = copy.deepcopy(unit_source_map[s])
                    k = source_ref_dedup_key(ref)
                    if k not in seen:
                        seen.add(k)
                        out.append(ref)
        return out

    def _sanitize_unit_output(
        self,
        *,
        unit_plan: Dict[str, Any],
        unit_sources: List[Dict[str, Any]],
        raw_res: Dict[str, Any],
        unit_source_map: Dict[str, Dict[str, Any]],
        unit_vision_warnings: List[str],
        vision_used_pages: set,
    ) -> Dict[str, Any]:
        """對單一單元輸出執行確定性品質與來源驗證閘門。"""
        uid = unit_plan["unit_id"]
        allowed_ids = [u["unit_id"] for u in unit_sources]
        unit_src_refs = [copy.deepcopy(u["source_ref"]) for u in unit_sources[:6]]
        covered_pages = sorted({int(u["page"]) for u in unit_sources if isinstance(u.get("page"), int)})

        # Concepts（嚴格去噪）
        clean_concepts: List[Dict[str, Any]] = []
        for c in (raw_res.get("concepts") or []):
            if not isinstance(c, dict):
                continue
            name = _clean_str(c.get("name"))
            defn = self._normalize_narrative_unit_ids(
                _clean_str(c.get("definition")),
                unit_source_map=unit_source_map,
            )
            if not name or is_noise_concept_term(name, defn) or is_noise_heading(name):
                continue
            if _is_generic_filler(defn):
                continue
            prin = _clean_str(c.get("core_principle"))
            if prin and _text_similarity_ratio(defn, prin) >= 0.85:
                prin = ""
            srcs = self._resolve_verified_sources(c.get("source_unit_ids"), unit_source_map, allowed_ids)
            prov = _clean_str(c.get("provenance")) or "material_direct"
            if any(s.get("page") in vision_used_pages for s in srcs) and prov == "material_direct":
                prov = "material_vision_extracted"
            clean_concepts.append({
                "unit_id": uid,
                "name": name,
                "definition": defn,
                "core_principle": prin,
                "why_needed": _clean_str(c.get("why_needed")),
                "intuitive_explanation": _clean_str(c.get("intuitive_explanation")),
                "applicable_conditions": _clean_str(c.get("applicable_conditions") or c.get("when_to_use_or_recognize")),
                "when_to_use_or_recognize": _clean_str(c.get("when_to_use_or_recognize") or c.get("applicable_conditions")),
                "related_concept_ids": [str(x).strip() for x in (c.get("related_concept_ids") or []) if str(x).strip()][:10],
                "concrete_example": _clean_str(c.get("concrete_example")),
                "importance": _clean_str(c.get("importance")) or "medium",
                "provenance": prov,
                "sources": srcs,
                "citation_status": "cited" if srcs else "unverified",
            })

        # Formulas（嚴格拒絕符號定義如 A = Planned to Purchase 與空泛說明，並強制三態公式來源分流）
        clean_formulas: List[Dict[str, Any]] = []
        for f in (raw_res.get("formulas") or []):
            if not isinstance(f, dict):
                continue
            f_latex = _clean_str(f.get("formula_latex"))
            f_plain = _clean_str(f.get("formula_plain") or f.get("expression"))
            expr = f_plain or f_latex
            if not expr or _is_symbol_definition_not_formula(expr):
                continue
            when_to_use = _clean_str(f.get("when_to_use") or f.get("conditions"))
            if _is_generic_filler(when_to_use):
                when_to_use = ""
            conds = _clean_str(f.get("conditions") or when_to_use)
            if _is_generic_filler(conds):
                conds = ""
            srcs = self._resolve_verified_sources(f.get("source_unit_ids"), unit_source_map, allowed_ids)
            prov = _clean_str(f.get("provenance")) or "material_direct"
            if any(s.get("page") in vision_used_pages for s in srcs) and prov == "material_direct":
                prov = "material_vision_extracted"
            raw_st = _clean_str(f.get("formula_status")).lower()
            if raw_st in ("verified", "ai_supplement", "pending_confirmation"):
                f_status = raw_st
            elif prov == "ai_pedagogical_synthesis":
                f_status = "ai_supplement"
            elif srcs:
                f_status = "verified"
            else:
                f_status = "pending_confirmation"
            if f_status == "verified" and not srcs:
                f_status = "ai_supplement" if prov == "ai_pedagogical_synthesis" else "pending_confirmation"

            clean_formulas.append({
                "unit_id": uid,
                "name": _clean_str(f.get("name")) or "核心公式",
                "formula_latex": f_latex or expr,
                "formula_plain": expr,
                "formula_status": f_status,
                "variables": f.get("variables") if isinstance(f.get("variables"), list) else [],
                "conditions": conds,
                "when_to_use": when_to_use,
                "calculation_steps": [str(x).strip() for x in (f.get("calculation_steps") or []) if str(x).strip()][:10],
                "common_mistakes": _clean_str(f.get("common_mistakes")),
                "formula_type": _clean_str(f.get("formula_type")) or "general_expression",
                "provenance": prov,
                "sources": srcs,
                "citation_status": "cited" if srcs else "unverified",
            })

        # Worked Examples（完整七要素）
        clean_examples: List[Dict[str, Any]] = []
        for ex in (raw_res.get("worked_examples") or []):
            if not isinstance(ex, dict):
                continue
            title = _clean_str(ex.get("title"))
            prob = self._normalize_narrative_unit_ids(
                _clean_str(ex.get("problem_statement")),
                unit_source_map=unit_source_map,
            )
            if not (title or prob):
                continue
            srcs = self._resolve_verified_sources(ex.get("source_unit_ids"), unit_source_map, allowed_ids)
            raw_steps = ex.get("step_by_step_solution") or []
            norm_steps = [
                self._normalize_narrative_unit_ids(str(st), unit_source_map=unit_source_map)
                for st in raw_steps
                if str(st).strip()
            ]
            clean_examples.append({
                "unit_id": uid,
                "title": title or "核心範例",
                "problem_statement": prob,
                "known_conditions": _clean_str(ex.get("known_conditions") or ex.get("given_conditions")),
                "question_goal": _clean_str(ex.get("question_goal")),
                "concept_links": [str(x).strip() for x in (ex.get("concept_links") or ex.get("tested_concepts") or []) if str(x).strip()][:8],
                "formula_or_method_choice": _clean_str(ex.get("formula_or_method_choice")),
                "step_by_step_solution": norm_steps,
                "final_answer": self._normalize_narrative_unit_ids(
                    _clean_str(ex.get("final_answer")),
                    unit_source_map=unit_source_map,
                ),
                "common_mistakes": self._normalize_narrative_unit_ids(
                    _clean_str(ex.get("common_mistakes")),
                    unit_source_map=unit_source_map,
                ),
                "key_takeaway": self._normalize_narrative_unit_ids(
                    _clean_str(ex.get("key_takeaway") or ex.get("common_mistakes")),
                    unit_source_map=unit_source_map,
                ),
                "solution_provenance": _clean_str(ex.get("solution_provenance")) or "material_original",
                "sources": srcs,
                "citation_status": "cited" if srcs else "unverified",
            })

        # Misconceptions（拒絕空泛口號）
        clean_misc: List[Dict[str, Any]] = []
        for mis in (raw_res.get("misconceptions") or []):
            if not isinstance(mis, dict):
                continue
            trap = _clean_str(mis.get("trap"))
            why = _clean_str(mis.get("why_wrong"))
            if not trap or is_generic_misconception(trap, why):
                continue
            if _is_generic_filler(why):
                continue
            srcs = self._resolve_verified_sources(mis.get("source_unit_ids"), unit_source_map, allowed_ids)
            clean_misc.append({
                "unit_id": uid,
                "trap": trap,
                "why_wrong": why,
                "how_to_avoid": _clean_str(mis.get("how_to_avoid")),
                "provenance": _clean_str(mis.get("provenance")) or "ai_pedagogical_synthesis",
                "sources": srcs,
                "citation_status": "cited" if srcs else "unverified",
            })

        unit_record = {
            "unit_id": uid,
            "title": unit_plan["title"],
            "why_it_matters": self._normalize_narrative_unit_ids(
                unit_plan.get("why_it_matters") or "",
                unit_source_map=unit_source_map,
            ),
            "prerequisite_unit_ids": unit_plan.get("prerequisite_unit_ids") or [],
            "leads_to_unit_ids": unit_plan.get("leads_to_unit_ids") or [],
            "narrative_markdown": self._normalize_narrative_unit_ids(
                _clean_str(raw_res.get("narrative_markdown")),
                unit_source_map=unit_source_map,
            ),
            "key_points": [str(x).strip() for x in (raw_res.get("key_points") or []) if str(x).strip()],
            "covered_pages": covered_pages,
            "vision_warnings": unit_vision_warnings,
            "sources": unit_src_refs,
            "citation_status": "cited" if unit_src_refs else "unverified",
        }
        return {
            "unit": unit_record,
            "concepts": clean_concepts,
            "formulas": clean_formulas,
            "worked_examples": clean_examples,
            "misconceptions": clean_misc,
        }

    def _run_cloud_deep_understanding(
        self,
        *,
        selected_metas: List[Dict[str, Any]],
        units: List[Dict[str, Any]],
        unit_source_map: Dict[str, Dict[str, Any]],
        rendered_images: Dict[Tuple[str, int], Dict[str, Any]],
        vis_summary: Dict[str, Any],
        subject_name: str,
        subject_id: Optional[str],
        workspace_id: Optional[str],
        owner_user_id: str,
        scope_obj: Dict[str, Any],
        mat_fp: str,
        parser_ver: str,
        vis_hash: str,
        provider: str,
        model: str,
        api_key: Optional[str],
        capability: Dict[str, Any],
    ) -> Dict[str, Any]:
        self._reset_run_usage_log()
        # Stage A: 全域知識藍圖
        try:
            blueprint, strategy_used = self._run_stage_a_blueprint(
                subject_name=subject_name,
                chapter_hint=scope_obj.get("chapter_name") or "",
                units=units,
                vis_summary=vis_summary,
                provider=provider,
                model=model,
                api_key=api_key,
                capability=capability,
            )
        except Exception as e:
            err_msg = LLMClient.sanitize_error_message(
                e, secret_key=api_key, default_message="雲端 AI 藍圖規劃失敗"
            )
            err_summary = self._build_safe_error_summary(
                e, stage="Stage A", provider=provider, model=model, secret_key=api_key
            )
            return self._build_local_fallback_pack(
                selected_metas=selected_metas,
                units=units,
                unit_source_map=unit_source_map,
                subject_name=subject_name,
                subject_id=subject_id,
                workspace_id=workspace_id,
                owner_user_id=owner_user_id,
                scope_obj=scope_obj,
                mat_fp=mat_fp,
                parser_ver=parser_ver,
                vis_hash=vis_hash,
                vis_summary=vis_summary,
                fallback_status="local_fallback_api_error",
                fallback_issue=f"雲端 AI 執行失敗已誠實降級為本地規則整理：{err_msg}",
                error_summary=err_summary,
            )

        unit_by_uid = {u["unit_id"]: u for u in units}
        planned_units = blueprint["units"]
        glossary = blueprint.get("glossary") or []

        knowledge_units: List[Dict[str, Any]] = []
        all_concepts: List[Dict[str, Any]] = []
        all_formulas: List[Dict[str, Any]] = []
        all_examples: List[Dict[str, Any]] = []
        all_misc: List[Dict[str, Any]] = []
        unit_exec_status: List[Dict[str, Any]] = []

        # 組合全章知識藍圖脈絡，讓 Stage B 每一單元皆掌握全章定位與前序單元已建立之知識
        bp_outline_lines = []
        if blueprint.get("executive_summary"):
            bp_outline_lines.append(f"全章總覽：{blueprint['executive_summary']}")
        bp_outline_lines.append(
            "全章單元順序：" + " → ".join(f"{pu['unit_id']} {pu['title']}" for pu in planned_units)
        )
        chapter_bp_ctx = "\n".join(bp_outline_lines)

        # Stage B: 逐單元深度理解（受控併發 max_workers=3、嚴格保持原始單元順序、單單元獨立容錯）
        unit_tasks: List[Tuple[int, Dict[str, Any], List[Dict[str, Any]], str, List[int]]] = []
        for idx, uplan in enumerate(planned_units):
            u_sources = [unit_by_uid[sid] for sid in uplan["source_unit_ids"] if sid in unit_by_uid]
            if not u_sources:
                continue
            prev_t = planned_units[idx - 1]["title"] if idx > 0 else "（本章起點）"
            next_t = planned_units[idx + 1]["title"] if idx + 1 < len(planned_units) else "（本章結尾）"
            neighbor_ctx = f"前一單元：{prev_t} → 本單元：{uplan['title']} → 下一單元：{next_t}"
            covered_p = sorted({int(u["page"]) for u in u_sources if isinstance(u.get("page"), int)})
            unit_tasks.append((idx, uplan, u_sources, neighbor_ctx, covered_p))

        with self._usage_lock:
            if not hasattr(self._tls_usage, "records") or self._tls_usage.records is None:
                self._tls_usage.records = []
            shared_run_usage_records = self._tls_usage.records

        def _execute_unit_worker(
            task: Tuple[int, Dict[str, Any], List[Dict[str, Any]], str, List[int]]
        ) -> Tuple[int, bool, Any, Tuple[int, Dict[str, Any], List[Dict[str, Any]], str, List[int]]]:
            t_idx, t_uplan, t_sources, t_neighbor, _t_covered = task
            # 綁定本次執行的共用 usage list（受 self._usage_lock 保護），不影響其他併發使用者
            self._tls_usage.records = shared_run_usage_records
            try:
                u_out = self._execute_single_unit(
                    subject_name=subject_name,
                    unit_plan=t_uplan,
                    unit_sources=t_sources,
                    glossary=glossary,
                    neighbor_context=t_neighbor,
                    rendered_images=rendered_images,
                    vis_summary=vis_summary,
                    provider=provider,
                    model=model,
                    api_key=api_key,
                    capability=capability,
                    unit_source_map=unit_source_map,
                    chapter_blueprint_context=chapter_bp_ctx,
                    prior_units_digest="",
                )
                return (t_idx, True, u_out, task)
            except Exception as e:
                err_clean = LLMClient.sanitize_error_message(
                    e, secret_key=api_key, default_message="單元深度理解失敗"
                )
                return (t_idx, False, err_clean, task)

        worker_count = min(MKP_UNIT_MAX_WORKERS, max(1, len(unit_tasks)))
        if worker_count <= 1:
            ordered_results = [_execute_unit_worker(t) for t in unit_tasks]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                ordered_results = list(pool.map(_execute_unit_worker, unit_tasks))

        # 嚴格依原始 planned_units 順序組裝結果，絕不依完成時間亂序
        for _t_idx, ok_flag, payload, task in ordered_results:
            _, uplan, u_sources, _, covered_p = task
            if ok_flag:
                u_out = payload
                knowledge_units.append(u_out["unit"])
                all_concepts.extend(u_out["concepts"])
                all_formulas.extend(u_out["formulas"])
                all_examples.extend(u_out["worked_examples"])
                all_misc.extend(u_out["misconceptions"])
                unit_exec_status.append({
                    "unit_id": uplan["unit_id"],
                    "title": uplan["title"],
                    "status": "completed",
                    "retries": 0,
                    "error": None,
                    "covered_pages": covered_p,
                })
            else:
                err_clean = str(payload)
                unit_exec_status.append({
                    "unit_id": uplan["unit_id"],
                    "title": uplan["title"],
                    "status": "failed",
                    "retries": 0,
                    "error": err_clean,
                    "covered_pages": covered_p,
                })
                # 保留骨架佔位並誠實標記失敗（供 retry_failed_units 單獨補跑）
                knowledge_units.append({
                    "unit_id": uplan["unit_id"],
                    "title": uplan["title"],
                    "why_it_matters": uplan.get("why_it_matters") or "",
                    "prerequisite_unit_ids": uplan.get("prerequisite_unit_ids") or [],
                    "leads_to_unit_ids": uplan.get("leads_to_unit_ids") or [],
                    "narrative_markdown": f"（本單元雲端 AI 生成失敗：{err_clean}，請點擊「重試失敗單元」補完）",
                    "key_points": [],
                    "covered_pages": covered_p,
                    "vision_warnings": [f"單元生成失敗：{err_clean}"],
                    "sources": [copy.deepcopy(u["source_ref"]) for u in u_sources[:3]],
                    "citation_status": "cited" if u_sources else "unverified",
                })

        completed_cnt = sum(1 for s in unit_exec_status if s["status"] == "completed")
        failed_cnt = sum(1 for s in unit_exec_status if s["status"] == "failed")

        # 跨單元去重（僅於完全相同或「一方無括號＋另一方為括號翻譯別名」時合併；若雙方皆有不同括號限定詞如 Stack (Array) vs Stack (Linked List) 則絕不誤併）
        def _split_base_and_paren(name: str) -> Tuple[str, str, str]:
            raw_n = clean_heading_text(name)
            full_norm = re.sub(r"[\s()（）\-_]+", "", raw_n.lower())
            m = re.match(r"^([^\(（]+?)[\(（]([^()（）]+)[\)）]\s*$", raw_n)
            if m:
                base_norm = re.sub(r"[\s\-_]+", "", m.group(1).strip().lower())
                paren_norm = re.sub(r"[\s\-_]+", "", m.group(2).strip().lower())
                return full_norm, base_norm, paren_norm
            base_norm = re.sub(r"[\s\-_]+", "", raw_n.lower())
            return full_norm, base_norm, ""

        def _concepts_are_same_alias(name_a: str, name_b: str) -> bool:
            fa, ba, pa = _split_base_and_paren(name_a)
            fb, bb, pb = _split_base_and_paren(name_b)
            if not fa or not fb:
                return False
            if fa == fb:
                return True
            if ba and ba == bb and (not pa or not pb):
                return True
            return False

        def _merge_sources_into(target: Dict[str, Any], incoming: Dict[str, Any]) -> None:
            seen_s = {source_ref_dedup_key(s) for s in (target.get("sources") or []) if isinstance(s, dict)}
            for s in (incoming.get("sources") or []):
                if isinstance(s, dict) and source_ref_dedup_key(s) not in seen_s:
                    target.setdefault("sources", []).append(s)
                    seen_s.add(source_ref_dedup_key(s))
            if target.get("sources"):
                target["citation_status"] = "cited"

        def _dedup_concepts_cloud(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            deduped: List[Dict[str, Any]] = []
            for it in items:
                name = _clean_str(it.get("name"))
                if not name:
                    continue
                existing: Optional[Dict[str, Any]] = None
                for cand in deduped:
                    if _concepts_are_same_alias(name, _clean_str(cand.get("name"))):
                        existing = cand
                        break
                if existing is None:
                    deduped.append(it)
                else:
                    _merge_sources_into(existing, it)
                    if len(_clean_str(it.get("definition"))) > len(_clean_str(existing.get("definition"))):
                        existing["definition"] = it["definition"]
                    if len(_clean_str(it.get("core_principle"))) > len(_clean_str(existing.get("core_principle"))):
                        existing["core_principle"] = it["core_principle"]
                    for fld in ("why_needed", "intuitive_explanation", "applicable_conditions", "when_to_use_or_recognize", "concrete_example"):
                        if not _clean_str(existing.get(fld)) and _clean_str(it.get(fld)):
                            existing[fld] = it[fld]
            return deduped

        def _dedup_misc_cloud(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            deduped: List[Dict[str, Any]] = []
            for it in items:
                trap = _clean_str(it.get("trap"))
                if not trap:
                    continue
                dup_target: Optional[Dict[str, Any]] = None
                for ex in deduped:
                    ex_trap = _clean_str(ex.get("trap"))
                    if re.sub(r"\s+", "", trap.lower()) == re.sub(r"\s+", "", ex_trap.lower()):
                        dup_target = ex
                        break
                    if _text_similarity_ratio(trap, ex_trap) >= 0.72 and _text_similarity_ratio(
                        _clean_str(it.get("why_wrong")), _clean_str(ex.get("why_wrong"))
                    ) >= 0.72:
                        dup_target = ex
                        break
                if dup_target is None:
                    deduped.append(it)
                else:
                    _merge_sources_into(dup_target, it)
                    if len(_clean_str(it.get("why_wrong"))) > len(_clean_str(dup_target.get("why_wrong"))):
                        dup_target["why_wrong"] = it["why_wrong"]
                    if not _clean_str(dup_target.get("how_to_avoid")) and _clean_str(it.get("how_to_avoid")):
                        dup_target["how_to_avoid"] = it["how_to_avoid"]
            return deduped

        def _dedup_by_key(items: List[Dict[str, Any]], key_fn) -> List[Dict[str, Any]]:
            deduped: List[Dict[str, Any]] = []
            index_by_key: Dict[str, int] = {}
            for it in items:
                k = re.sub(r"\s+", "", str(key_fn(it) or "").lower())
                if not k:
                    continue
                if k not in index_by_key:
                    index_by_key[k] = len(deduped)
                    deduped.append(it)
                else:
                    _merge_sources_into(deduped[index_by_key[k]], it)
            return deduped

        all_concepts = _dedup_concepts_cloud(all_concepts)
        all_formulas = _dedup_by_key(all_formulas, lambda x: x.get("formula_plain") or x.get("formula_latex"))
        all_examples = _dedup_by_key(all_examples, lambda x: x.get("title"))
        all_misc = _dedup_misc_cloud(all_misc)

        if completed_cnt == 0:
            first_unit_err = next(
                (str(e.get("error") or "").strip() for e in unit_exec_status if e.get("error")),
                "",
            )
            fail_issue = (
                f"全部知識單元雲端 AI 生成皆失敗（原因：{first_unit_err}），已誠實降級為本地基礎文字草稿。"
                if first_unit_err
                else "全部知識單元雲端 AI 生成皆失敗，已誠實降級為本地基礎文字草稿。"
            )
            return self._build_local_fallback_pack(
                selected_metas=selected_metas,
                units=units,
                unit_source_map=unit_source_map,
                subject_name=subject_name,
                subject_id=subject_id,
                workspace_id=workspace_id,
                owner_user_id=owner_user_id,
                scope_obj=scope_obj,
                mat_fp=mat_fp,
                parser_ver=parser_ver,
                vis_hash=vis_hash,
                vis_summary=vis_summary,
                fallback_status="local_fallback_api_error",
                fallback_issue=fail_issue,
                error_summary={
                    "exception_type": "UnitGenerationError",
                    "http_status": None,
                    "provider": provider,
                    "model": model,
                    "stage": "Stage B",
                    "summary": _clean_str(first_unit_err or "全部知識單元雲端 AI 生成皆失敗")[:300],
                },
            )

        # Stage C: 全域跨單元比較與知識圖譜整合（傳入完整概念定義、適用條件、公式與頁碼來源，避免空泛或張冠李戴比較）
        all_comparisons: List[Dict[str, Any]] = []
        kg_edges: List[Dict[str, Any]] = []
        valid_uids = [u["unit_id"] for u in units]
        try:
            u_summaries = [
                {
                    "unit_id": ku["unit_id"],
                    "title": ku["title"],
                    "why_it_matters": (ku.get("why_it_matters") or "")[:160],
                    "covered_pages": ku.get("covered_pages") or [],
                    "concepts": [
                        {
                            "name": c["name"],
                            "definition": (c.get("definition") or "")[:140],
                            "applicable_conditions": (c.get("applicable_conditions") or "")[:100],
                            "pages": [s.get("page") for s in (c.get("sources") or []) if isinstance(s, dict) and s.get("page")][:3],
                        }
                        for c in all_concepts if c["unit_id"] == ku["unit_id"]
                    ][:8],
                    "formulas": [
                        {
                            "name": f["name"],
                            "formula_plain": (f.get("formula_plain") or "")[:100],
                            "when_to_use": (f.get("when_to_use") or "")[:100],
                            "formula_status": f.get("formula_status") or "verified",
                        }
                        for f in all_formulas if f["unit_id"] == ku["unit_id"]
                    ][:6],
                }
                for ku in knowledge_units
            ]
            syn_prompt = self._build_global_synthesis_prompt(
                subject_name=subject_name,
                blueprint=blueprint,
                unit_summaries=u_summaries,
                valid_unit_ids=valid_uids,
            )
            syn_res = self._call_llm_json(
                syn_prompt,
                provider=provider,
                model=model,
                api_key=api_key,
                capability=capability,
                max_tokens=min(3072, int(capability.get("max_output_tokens") or 4096)),
            )
            for cmp in (syn_res.get("comparisons") or []):
                if not isinstance(cmp, dict):
                    continue
                srcs = self._resolve_verified_sources(cmp.get("source_unit_ids"), unit_source_map, valid_uids)
                norm_dims = []
                for d in (cmp.get("dimensions") or []):
                    if isinstance(d, dict):
                        nd = dict(d)
                        nd["values"] = [
                            self._normalize_narrative_unit_ids(str(v), unit_source_map=unit_source_map)
                            for v in (d.get("values") or [])
                        ]
                        norm_dims.append(nd)
                all_comparisons.append({
                    "title": self._normalize_narrative_unit_ids(_clean_str(cmp.get("title")), unit_source_map=unit_source_map),
                    "items": cmp.get("items") or [],
                    "dimensions": norm_dims,
                    "decision_rule": self._normalize_narrative_unit_ids(_clean_str(cmp.get("decision_rule")), unit_source_map=unit_source_map),
                    "concrete_example": self._normalize_narrative_unit_ids(_clean_str(cmp.get("concrete_example")), unit_source_map=unit_source_map),
                    "common_mistakes": [
                        self._normalize_narrative_unit_ids(str(cm), unit_source_map=unit_source_map)
                        for cm in (cmp.get("common_mistakes") or [])
                    ],
                    "provenance": _clean_str(cmp.get("provenance")) or "ai_pedagogical_synthesis",
                    "sources": srcs,
                    "citation_status": "cited" if srcs else "unverified",
                })
            for edge in (syn_res.get("edges") or []):
                if isinstance(edge, dict) and edge.get("from") and edge.get("to"):
                    kg_edges.append(edge)
        except Exception:
            # 比較表為增強項，失敗不影響已成功生成的各單元
            pass

        # 僅從明確有知識依賴依據的 prerequisite_unit_ids 補齊圖譜邊；
        # 嚴禁只因相鄰頁面順序（i -> i+1）就捏造因果或先備邊！
        if not kg_edges and len(knowledge_units) >= 2:
            valid_ku_ids = {ku["unit_id"] for ku in knowledge_units}
            for ku in knowledge_units:
                for pre_id in (ku.get("prerequisite_unit_ids") or []):
                    if pre_id in valid_ku_ids and pre_id != ku["unit_id"]:
                        kg_edges.append({
                            "from": pre_id,
                            "to": ku["unit_id"],
                            "relation": "prerequisite",
                            "evidence": "依據 Stage A 藍圖標示之概念先備關係",
                        })

        visual_assets = self._build_visual_assets_from_units(
            units=units,
            vis_summary=vis_summary,
            knowledge_units=knowledge_units,
            concepts=all_concepts,
            is_local_fallback=False,
        )

        # 品質與覆蓋度計算（共用 7 維度品質檢查閘門）
        gen_mode = "cloud_ai" if failed_cnt == 0 else "cloud_ai_partial"
        gen_status = "completed" if failed_cnt == 0 else "partial_completed"
        quality_report = self._compute_quality_report(
            units=units,
            knowledge_units=knowledge_units,
            concepts=all_concepts,
            formulas=all_formulas,
            worked_examples=all_examples,
            comparisons=all_comparisons,
            misconceptions=all_misc,
            vis_summary=vis_summary,
            failed_unit_count=failed_cnt,
            is_local_fallback=False,
            generation_mode=gen_mode,
            generation_status=gen_status,
            subject_name=subject_name,
        )

        return build_material_knowledge_pack({
            "pack_id": new_pack_id(),
            "workspace_id": workspace_id,
            "owner_user_id": owner_user_id,
            "subject_id": subject_id,
            "subject_name": subject_name,
            "material_ids": [m["material_id"] for m in selected_metas],
            "scope": scope_obj,
            "cache_keys": {
                "material_content_fingerprint": mat_fp,
                "parser_version": parser_ver,
                "provider": provider,
                "model": model,
                "prompt_version": self._prompt_version,
                "vision_config_hash": vis_hash,
            },
            "generation": {
                "mode": gen_mode,
                "status": gen_status,
                "provider": provider,
                "model": model,
                "model_profile_used": {
                    "effective_input_budget": int(capability.get("effective_input_budget") or 0),
                    "max_output_tokens": int(capability.get("max_output_tokens") or 0),
                    "supports_vision": bool(capability.get("supports_vision", False)),
                },
                "strategy_used": strategy_used,
                "vision_summary": vis_summary,
                "usage_summary": self._summarize_run_usage(),
                "unit_execution_status": unit_exec_status,
            },
            "document_meta": {
                "title": blueprint["title"],
                "executive_summary": blueprint["executive_summary"],
                "learning_objectives": blueprint["learning_objectives"],
                "prerequisites": blueprint["prerequisites"],
            },
            "knowledge_units": knowledge_units,
            "concepts": all_concepts,
            "formulas": all_formulas,
            "worked_examples": all_examples,
            "comparisons": all_comparisons,
            "misconceptions": all_misc,
            "knowledge_graph": {
                "root_title": blueprint["title"],
                "nodes": [
                    {"id": ku["unit_id"], "label": ku["title"], "parent_id": "root", "kind": "unit"}
                    for ku in knowledge_units
                ],
                "edges": kg_edges,
            },
            "visual_assets": visual_assets,
            "quality_report": quality_report,
        })

    def retry_failed_units(
        self,
        pack_id: str,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: str = "local_default",
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """僅重試指定 MKP 中狀態為 failed 的知識單元，完整保留所有已成功單元。"""
        pack = self._repository.load_pack(pack_id)
        if pack is None:
            raise MaterialKnowledgeValidationError(f"找不到指定的知識核心：{pack_id}")

        norm_ws = _clean_str(workspace_id) or None
        norm_owner = _clean_str(owner_user_id) or "local_default"
        if pack.get("workspace_id") != norm_ws or (pack.get("owner_user_id") or "local_default") != norm_owner:
            raise MaterialKnowledgeValidationError("無權存取此知識核心（Workspace／使用者隔離）")

        exec_list = list((pack.get("generation") or {}).get("unit_execution_status") or [])
        failed_entries = [e for e in exec_list if e.get("status") == "failed"]
        if not failed_entries:
            return {"pack": pack, "retried_count": 0, "remaining_failed": 0}

        runtime_cfg = self._llm_client.resolve_runtime_config(
            ai_source=ai_source,
            provider=provider if ai_source == "personal" else None,
            model=model if ai_source == "personal" else None,
            personal_key=personal_key if ai_source == "personal" else None,
        )
        if not runtime_cfg.get("has_key"):
            raise MaterialKnowledgeValidationError("尚未設定可用雲端 AI 金鑰，無法重試失敗單元")

        eff_provider = runtime_cfg["provider"]
        eff_model = runtime_cfg["model"]
        cap = (
            self._llm_client.get_model_capability(eff_provider, eff_model)
            if hasattr(self._llm_client, "get_model_capability")
            else LLMClient.get_model_capability(eff_provider, eff_model)
        )

        scope = pack.get("scope") or {}
        _, _, units, unit_source_map, _ = self._load_scoped_materials_and_units(
            material_ids=pack["material_ids"],
            workspace_id=norm_ws,
            page_start=scope.get("page_start"),
            page_end=scope.get("page_end"),
        )
        vis_summary = copy.deepcopy((pack.get("generation") or {}).get("vision_summary") or {})
        rendered_images, _ = self._prepare_visual_assets(
            units,
            supports_vision=bool(cap.get("supports_vision", False)),
            max_vision_pages=int(vis_summary.get("max_vision_pages") or self.DEFAULT_MAX_VISION_PAGES),
            pinned_vision_pages=vis_summary.get("pinned_vision_pages") or [],
        )

        updated_pack = copy.deepcopy(pack)
        ku_by_id = {ku["unit_id"]: idx for idx, ku in enumerate(updated_pack["knowledge_units"])}
        retried_ok = 0

        for entry in failed_entries:
            uid = entry["unit_id"]
            pages_needed = set(entry.get("covered_pages") or [])
            u_sources = [u for u in units if (not pages_needed) or (u.get("page") in pages_needed)]
            if not u_sources:
                u_sources = units[:6]
            uplan = {
                "unit_id": uid,
                "title": entry.get("title") or uid,
                "why_it_matters": "",
                "prerequisite_unit_ids": [],
                "leads_to_unit_ids": [],
                "source_unit_ids": [u["unit_id"] for u in u_sources],
            }
            entry["retries"] = int(entry.get("retries") or 0) + 1
            try:
                u_out = self._execute_single_unit(
                    subject_name=updated_pack.get("subject_name") or "",
                    unit_plan=uplan,
                    unit_sources=u_sources,
                    glossary=[],
                    neighbor_context=f"重試補完單元：{uplan['title']}",
                    rendered_images=rendered_images,
                    vis_summary=vis_summary,
                    provider=eff_provider,
                    model=eff_model,
                    api_key=personal_key if ai_source == "personal" else None,
                    capability=cap,
                    unit_source_map=unit_source_map,
                )
                if uid in ku_by_id:
                    updated_pack["knowledge_units"][ku_by_id[uid]] = u_out["unit"]
                else:
                    updated_pack["knowledge_units"].append(u_out["unit"])
                updated_pack["concepts"] = [c for c in updated_pack["concepts"] if c.get("unit_id") != uid] + u_out["concepts"]
                updated_pack["formulas"] = [f for f in updated_pack["formulas"] if f.get("unit_id") != uid] + u_out["formulas"]
                updated_pack["worked_examples"] = [ex for ex in updated_pack["worked_examples"] if ex.get("unit_id") != uid] + u_out["worked_examples"]
                updated_pack["misconceptions"] = [m for m in updated_pack["misconceptions"] if m.get("unit_id") != uid] + u_out["misconceptions"]
                entry["status"] = "completed"
                entry["error"] = None
                retried_ok += 1
            except Exception as e:
                entry["error"] = LLMClient.sanitize_error_message(
                    e, secret_key=personal_key, default_message="單元重試失敗"
                )

        remaining_failed = sum(1 for e in exec_list if e.get("status") == "failed")
        updated_pack["generation"]["unit_execution_status"] = exec_list
        updated_pack["generation"]["vision_summary"] = vis_summary
        updated_pack["generation"]["mode"] = "cloud_ai" if remaining_failed == 0 else "cloud_ai_partial"
        updated_pack["generation"]["status"] = "completed" if remaining_failed == 0 else "partial_completed"
        updated_pack["generation"]["updated_at"] = utc_now_iso()
        updated_pack["quality_report"] = self._compute_quality_report(
            units=units,
            knowledge_units=updated_pack["knowledge_units"],
            concepts=updated_pack["concepts"],
            formulas=updated_pack["formulas"],
            worked_examples=updated_pack["worked_examples"],
            comparisons=updated_pack["comparisons"],
            misconceptions=updated_pack["misconceptions"],
            vis_summary=vis_summary,
            failed_unit_count=remaining_failed,
            is_local_fallback=False,
            generation_mode=updated_pack["generation"]["mode"],
            generation_status=updated_pack["generation"]["status"],
            subject_name=updated_pack.get("subject_name") or "",
        )
        saved = self._repository.save_pack(updated_pack)
        return {"pack": saved, "retried_count": retried_ok, "remaining_failed": remaining_failed}

    # ==================== 誠實本地規則保底建構器（絕不冒充 AI 深度理解） ====================

    @staticmethod
    def _build_visual_assets_from_units(
        *,
        units: List[Dict[str, Any]],
        vis_summary: Dict[str, Any],
        knowledge_units: List[Dict[str, Any]],
        concepts: List[Dict[str, Any]],
        is_local_fallback: bool,
    ) -> List[Dict[str, Any]]:
        """依教材解析器與視覺分流結果，建立標準化 visual_assets（預留原 PDF 圖表引用、概念關聯、辨識狀態與未來 AI 圖解擴充點）。"""
        succeeded = set(vis_summary.get("succeeded_pages") or [])
        failed = {int(fp["page"]) for fp in (vis_summary.get("failed_pages") or []) if isinstance(fp, dict) and isinstance(fp.get("page"), int)}
        skipped = set(vis_summary.get("skipped_budget_pages") or [])

        assets: List[Dict[str, Any]] = []
        seen_keys = set()
        for u in units:
            if u.get("file_type") != "pdf" or not isinstance(u.get("page"), int):
                continue
            pg = int(u["page"])
            img_cnt = int(u.get("image_count") or 0)
            drw_cnt = int(u.get("drawing_count") or 0)
            signals = list(u.get("visual_signals") or [])
            has_visual = img_cnt > 0 or drw_cnt >= 25 or bool(signals) or pg in succeeded or pg in failed or pg in skipped
            if not has_visual:
                continue
            mid = str(u.get("material_id") or "")
            ak = (mid, pg)
            if ak in seen_keys:
                continue
            seen_keys.add(ak)

            if pg in succeeded:
                rec_status = "succeeded"
            elif pg in failed:
                rec_status = "failed"
            elif pg in skipped:
                rec_status = "skipped_budget"
            elif is_local_fallback:
                rec_status = "pending_cloud_vision"
            else:
                rec_status = "not_applicable"

            linked_uids = [
                ku["unit_id"] for ku in knowledge_units
                if pg in (ku.get("covered_pages") or [])
            ]
            linked_concepts = [
                c["name"] for c in concepts
                if any(isinstance(s, dict) and s.get("page") == pg for s in (c.get("sources") or []))
            ]
            first_line = next((clean_heading_text(ln) for ln in (u.get("text") or "").splitlines() if clean_heading_text(ln)), "")
            caption = f"{first_line}（第 {pg} 頁原圖／視覺內容）" if first_line else f"第 {pg} 頁原圖／視覺內容"
            assets.append({
                "asset_id": f"va-{mid[:8]}-p{pg:02d}",
                "asset_type": "pdf_original_figure" if img_cnt > 0 else "pdf_original_page_render",
                "material_id": mid,
                "material_title": str(u.get("material_title") or ""),
                "page": pg,
                "caption": caption[:280],
                "visual_signals": signals or (["embedded_image"] if img_cnt > 0 else ["vector_diagram"]),
                "linked_unit_ids": linked_uids[:6],
                "linked_concept_names": linked_concepts[:10],
                "recognition_status": rec_status,
                "storage_ref": None,
                "sources": [copy.deepcopy(u["source_ref"])] if u.get("source_ref") else [],
                "citation_status": "cited" if u.get("source_ref") else "unverified",
            })
        return assets

    @staticmethod
    def _build_safe_error_summary(
        exc: Exception,
        *,
        stage: str,
        provider: str,
        model: str,
        secret_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """建立不含機密資訊的安全雲端錯誤摘要。"""
        exc_type = type(exc).__name__
        http_status: Optional[int] = None
        for attr in ("status_code", "code"):
            val = getattr(exc, attr, None)
            if isinstance(val, int) and 100 <= val <= 599:
                http_status = val
                break
        if http_status is None:
            resp = getattr(exc, "response", None)
            val = getattr(resp, "status_code", None)
            if isinstance(val, int) and 100 <= val <= 599:
                http_status = val
        if http_status is None:
            m = re.search(r"\b(400|401|403|404|408|429|500|502|503|504)\b", str(exc))
            if m:
                http_status = int(m.group(1))
        sanitized = LLMClient.sanitize_error_message(
            exc, secret_key=secret_key, default_message="雲端 API 呼叫失敗"
        )
        sanitized = re.sub(r"(?i)(Bearer\s+[A-Za-z0-9._\-]+|key=[A-Za-z0-9._\-]+)", "[REDACTED]", sanitized)
        return {
            "exception_type": exc_type[:80],
            "http_status": http_status,
            "provider": _clean_str(provider)[:40],
            "model": _clean_str(model)[:80],
            "stage": _clean_str(stage)[:32],
            "summary": _clean_str(sanitized)[:300],
        }

    def _build_local_fallback_pack(
        self,
        *,
        selected_metas: List[Dict[str, Any]],
        units: List[Dict[str, Any]],
        unit_source_map: Dict[str, Dict[str, Any]],
        subject_name: str,
        subject_id: Optional[str],
        workspace_id: Optional[str],
        owner_user_id: str,
        scope_obj: Dict[str, Any],
        mat_fp: str,
        parser_ver: str,
        vis_hash: str,
        vis_summary: Dict[str, Any],
        fallback_status: str,
        fallback_issue: str,
        error_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """無可用雲端 AI 時的誠實本地規則基礎整理（保留真實來源與視覺未解析提示，絕不偽裝為 AI 深度理解）。"""
        clustered = cluster_units_into_knowledge_modules(
            units,
            subject_name=subject_name,
            chapter_name=scope_obj.get("chapter_name") or "",
        )
        hierarchy = clustered.get("knowledge_hierarchy") or []
        valid_slides = clustered.get("valid_slides") or []

        knowledge_units: List[Dict[str, Any]] = []
        concepts: List[Dict[str, Any]] = []
        formulas: List[Dict[str, Any]] = []
        symbol_definitions: List[Dict[str, Any]] = []
        unit_exec_status: List[Dict[str, Any]] = []

        skipped_set = set(vis_summary.get("skipped_budget_pages") or [])

        def _plain_to_latex(expr: str) -> str:
            s = _clean_str(expr)
            if not s:
                return ""
            s = re.sub(r"\b(?:and)\b", r" \\cap ", s, flags=re.IGNORECASE)
            s = re.sub(r"\b(?:or)\b", r" \\cup ", s, flags=re.IGNORECASE)
            s = re.sub(r"\s*\|\s*", r" \\mid ", s)
            s = s.replace("≤", r" \leq ").replace("≥", r" \geq ").replace("≠", r" \neq ")
            s = s.replace("×", r" \times ").replace("∑", r"\sum ")
            s = re.sub(r"\s{2,}", " ", s).strip()
            return s

        def _is_clean_prose_line(line: str) -> bool:
            s = _clean_str(line)
            if not s or len(s) < 6 or "[SYM?]" in s:
                return False
            if is_administrative_line(s):
                return False
            if s.startswith("[頁內結構化表格]") or s.startswith("|"):
                return False
            if s.count("(") != s.count(")") and len(s) <= 60:
                return False
            if re.match(r"^(?:Chap(?:ter)?\.?\s*\d+[-–]\d+|Total|Color|Type|Event|Certain|Impossible|Impossibl|All\s+Cars|no\s+[A-Z]{1,4}\s*[:：]?|\d+(?:\.\d+)?)$", s, re.IGNORECASE):
                return False
            if re.match(r"^(?:[A-Za-z]\s*\)|[A-Za-z]{1,4}\s+(?:and|or))$", s, re.IGNORECASE):
                return False
            # 排除 PDF 反向字序 MathType／文字方塊錯序殘片（如 "outcomes elementary of number total"、"occur can event the ways of numb"）
            if re.search(r"\b(?:of|the|to|in|for)\s+(?:number|total|ways|numb)\s*$", s, re.IGNORECASE):
                return False
            if re.search(r"\boccur\s+can\s+event\b", s, re.IGNORECASE):
                return False
            # 排除程式執行輸出與列聯表原始單元格傾倒
            if re.search(r"(?:output\s+of\s+the\s+execution|is\s+shown\s+below)", s, re.IGNORECASE):
                return False
            if re.search(r"\[[^\[\]]+,\s*[^\[\]]+\]", s) and ("Student(" in s or "ID:" in s or re.search(r"\[[A-Za-z_]+,\s*\d+", s)):
                return False
            if re.search(r"\bTotal\b", s) and len(re.findall(r"\b\d+\b", s)) >= 3:
                return False
            # 排除孤立斷裂詞（如 MathType 分式殘片 "satisfying"、"outcomes"）
            if re.match(r"^[A-Za-z]{3,16}$", s):
                return False
            return True

        def _split_heading_gloss(raw_h: str) -> Tuple[str, str]:
            h = clean_heading_text(raw_h)
            m = re.match(r"^([^()（）]{2,32})[\(（]([^()（）]{2,48})[\)）]$", h)
            if m:
                main = m.group(1).strip()
                gloss = m.group(2).strip()
                # 英文對照保留於名詞，中文白話解釋拆出為 intuitive_explanation
                if re.search(r"[\u4e00-\u9fff]{2,}", gloss):
                    return main, gloss
            return h, ""

        def _prepare_slide_lines(raw_text: str) -> List[str]:
            """對投影片文字執行正規化、雙欄斷開與軟換行段落重組，產出完整不截斷的句子清單。"""
            base_lines = [ln.strip() for ln in normalize_material_text(raw_text).splitlines() if ln.strip()]
            if not base_lines:
                return []
            expanded: List[str] = []
            for ln in base_lines:
                expanded.extend(_split_two_column_bleed_line(ln))
            return reassemble_slide_paragraphs(expanded, preserve_first_line=True)

        def _is_garbage_concept_value(term: str, defn: str) -> bool:
            """領域無關雜訊過濾：排除純 HTML 標籤範例、純括號符號、程式輸出陣列、原始表格傾倒與過短殘片。"""
            t = term.strip()
            d = defn.strip()
            if not t or not d or len(d) < 4:
                return True
            if t.startswith("[") or t.endswith("]"):
                return True
            if re.match(r"^(?:<[^>]+>\s*)+", d) and re.search(r"</[A-Za-z0-9]+>", d):
                return True
            if re.match(r"^[\s()\[\]{}<>|/\\+\-*=.,;:0-9]+$", d):
                return True
            if re.search(r"(?:output\s+of\s+the\s+execution|is\s+shown\s+below)", d, re.IGNORECASE):
                return True
            if re.search(r"\[[^\[\]]+,\s*[^\[\]]+\]", d) and ("Student(" in d or "ID:" in d or re.search(r"\[[A-Za-z_]+,\s*\d+", d)):
                return True
            if re.search(r"\bTotal\b", d) and len(re.findall(r"\b\d+\b", d)) >= 3:
                return True
            if re.match(r"^(?:Given\s+\w+\s+or|P\([A-Za-z0-9]+\s+and\s+[A-Za-z0-9]+\))", d, re.IGNORECASE) and len(d) <= 45:
                return True
            if re.match(r"^(?:no\s+[A-Z]{1,4}\s*[:：]?|Certain|Impossible|Impossibl)$", d, re.IGNORECASE):
                return True
            if re.match(r"^(?:正確|不正確|錯誤|輸出|輸入|測試|結果)$", t):
                return True
            return False

        def _concept_alias_keys(name: str) -> List[str]:
            """萃取概念中英文正規化別名鍵，確保 'Permutations' 與 '排列(permutations)'、'泛型型別' 與 '泛型型別（Generic Type）' 能自動整併。"""
            raw_n = clean_heading_text(name)
            keys = [re.sub(r"[\s()（）\-_]+", "", raw_n.lower())]
            no_paren = re.sub(r"[\(（][^()（）]*[\)）]", "", raw_n).strip()
            if len(no_paren) >= 2:
                nk = re.sub(r"[\s\-_]+", "", no_paren.lower())
                if nk and nk not in keys:
                    keys.append(nk)
            for ep in re.findall(r"[A-Za-z][A-Za-z\s]{2,28}", raw_n):
                ek = re.sub(r"\s+", "", ep.lower())
                if len(ek) >= 4 and ek not in keys:
                    keys.append(ek)
            return [k for k in keys if k]

        # 若無分群結果，至少建立一個基礎單元以保留真實來源
        if not hierarchy:
            hierarchy = [{
                "core_concept": f"{subject_name} 基礎內容",
                "sub_concepts": [],
                "prerequisites": [],
                "summary": "",
                "sources": [copy.deepcopy(u["source_ref"]) for u in units[:4] if u.get("source_ref")],
            }]

        # 先建立模組名稱 -> unit_id 對照，供實證先備關聯映射（絕不因相鄰頁面捏造先備關係）
        selected_hierarchy = hierarchy[:12]
        title_to_uid: Dict[str, str] = {}
        for idx, h_item in enumerate(selected_hierarchy, start=1):
            uid = f"ku-{idx}"
            raw_h_title = _clean_str(h_item.get("core_concept")) or f"核心單元 {idx}"
            h_t, _ = _split_heading_gloss(raw_h_title)
            title_to_uid[raw_h_title] = uid
            if h_t:
                title_to_uid[h_t] = uid

        local_kg_edges: List[Dict[str, Any]] = []

        # 保留最多 12 個邏輯知識單元（對齊聚類上限，避免長篇投影片後半部重要主題如貝氏定理、排列組合被截斷）
        for idx, h_item in enumerate(selected_hierarchy, start=1):
            uid = f"ku-{idx}"
            raw_h_title = _clean_str(h_item.get("core_concept")) or f"核心單元 {idx}"
            h_title, h_gloss = _split_heading_gloss(raw_h_title)
            h_title = h_title or raw_h_title
            src_refs = [copy.deepcopy(s) for s in (h_item.get("sources") or []) if isinstance(s, dict)]
            src_pages = sorted({int(s["page"]) for s in src_refs if isinstance(s.get("page"), int)})
            cl_units = [u for u in units if (src_pages and u.get("page") in src_pages)] or units
            covered_p = src_pages or sorted({int(u["page"]) for u in cl_units if isinstance(u.get("page"), int)})
            if not src_refs:
                src_refs = [copy.deepcopy(u["source_ref"]) for u in cl_units[:4] if u.get("source_ref")]

            skipped_in_u = [p for p in covered_p if p in skipped_set]
            v_warns = []
            if skipped_in_u:
                v_warns.append(
                    f"第 {', '.join(map(str, skipped_in_u))} 頁含圖片或疑似公式編碼遺失，本地規則模式無法視覺辨識，請啟用雲端 AI 深度整理。"
                )

            key_pts: List[str] = []

            def _append_unique_pt(text_val: str) -> None:
                tv = _clean_str(text_val)
                if not tv:
                    return
                if any(_text_similarity_ratio(tv, prev) >= 0.85 for prev in key_pts):
                    return
                key_pts.append(tv)

            clean_sum = normalize_material_text(h_item.get("summary") or "")
            if clean_sum and not _is_clean_prose_line(clean_sum):
                clean_sum = ""

            for sc in (h_item.get("sub_concepts") or []):
                sc_clean = clean_heading_text(sc)
                if sc_clean and not is_noise_heading(sc_clean) and not is_administrative_line(sc_clean):
                    _append_unique_pt(sc_clean)
            if len(key_pts) < 4:
                for u in cl_units:
                    if is_administrative_page(
                        str(u.get("raw_text") or u.get("text") or ""),
                        page_number=u.get("page"),
                        subject_name=subject_name,
                    ):
                        continue
                    for ln in _prepare_slide_lines(u.get("text") or ""):
                        s = clean_heading_text(ln)
                        if 10 <= len(s) <= 220 and _is_clean_prose_line(s) and not is_noise_heading(s):
                            _append_unique_pt(s)
                            if len(key_pts) >= 6:
                                break
                    if len(key_pts) >= 6:
                        break

            # 避免 why_it_matters 與 key_pts 首句完全重複
            if h_gloss:
                why_text = h_gloss
                key_pts = [p for p in key_pts if _text_similarity_ratio(why_text, p) < 0.85]
            elif clean_sum and any(_text_similarity_ratio(clean_sum, p) < 0.85 for p in key_pts):
                why_text = clean_sum
                key_pts = [p for p in key_pts if _text_similarity_ratio(why_text, p) < 0.85]
            else:
                if clean_sum and not key_pts:
                    _append_unique_pt(clean_sum)
                why_text = "（本地基礎文字草稿：尚未啟用雲端 AI 深度跨頁解析）"

            narrative_lines = [
                f"## {idx}. {h_title}",
                "> 本段為**本地基礎文字草稿**（尚未啟用雲端 AI 深度理解與圖片視覺解析）。",
                "",
            ]
            for pt in key_pts[:6]:
                narrative_lines.append(f"- {pt}")
            if v_warns:
                narrative_lines.append("")
                for w in v_warns:
                    narrative_lines.append(f"> 視覺限制提醒：{w}")

            # 僅映射有教材文字引用佐證的先備單元（不以相鄰頁序硬塞 prerequisite）
            evidenced_prereq_ids: List[str] = []
            for pr_name in (h_item.get("prerequisites") or []):
                pr_uid = title_to_uid.get(pr_name)
                if pr_uid and pr_uid != uid and pr_uid not in evidenced_prereq_ids:
                    evidenced_prereq_ids.append(pr_uid)
                    local_kg_edges.append({
                        "from": pr_uid,
                        "to": uid,
                        "relation": "prerequisite",
                        "evidence": f"本單元教材正文明確引用前置概念「{pr_name}」",
                    })

            knowledge_units.append({
                "unit_id": uid,
                "title": h_title,
                "why_it_matters": why_text,
                "prerequisite_unit_ids": evidenced_prereq_ids,
                "leads_to_unit_ids": [],
                "narrative_markdown": "\n".join(narrative_lines),
                "key_points": key_pts[:8],
                "covered_pages": covered_p,
                "vision_warnings": v_warns,
                "sources": src_refs,
                "citation_status": "cited" if src_refs else "unverified",
            })
            unit_exec_status.append({
                "unit_id": uid,
                "title": h_title,
                "status": "completed",
                "retries": 0,
                "error": None,
                "covered_pages": covered_p,
            })

            # 嚴格公式與符號定義分流（支援多行公式重組、符號定義獨立、斷裂公式標示待確認）
            for u in cl_units:
                raw_u_text = str(u.get("text") or "")
                has_sym_marker = "[SYM?]" in raw_u_text
                raw_lines = _prepare_slide_lines(raw_u_text)
                if not raw_lines or is_exercise_slide(raw_lines):
                    continue
                reconstructed_lines = reconstruct_multiline_equations(raw_lines)
                slide_heading = clean_heading_text(raw_lines[0]) if raw_lines else h_title
                slide_head_clean, slide_head_gloss = _split_heading_gloss(slide_heading)
                if not slide_head_clean or is_noise_heading(slide_head_clean) or "的例子" in slide_head_clean:
                    slide_head_clean = h_title

                slide_vars: List[Dict[str, str]] = []
                slide_conditions: List[str] = []
                slide_verified_formulas: List[Dict[str, Any]] = []
                slide_has_incomplete = False

                for ln in reconstructed_lines:
                    ln_clean = clean_heading_text(ln)
                    # 偵測中文變數宣告句（如「令 n 為堆疊中的元素個數」）
                    m_let = re.match(r"^(?:令|設|其中)\s*([A-Za-z][A-Za-z0-9_]{0,8})\s*(?:為|代表|表示)\s*(.{3,120})$", ln_clean)
                    if m_let:
                        sym_l, mean_l = m_let.group(1).strip(), m_let.group(2).strip()
                        slide_vars.append({"symbol": sym_l, "meaning": mean_l})
                        if not any(sd["symbol"] == sym_l and sd["meaning"] == mean_l for sd in symbol_definitions):
                            symbol_definitions.append({
                                "symbol": sym_l,
                                "meaning": mean_l,
                                "category": "variable",
                                "sources": [copy.deepcopy(u["source_ref"])],
                                "citation_status": "cited",
                            })
                        continue

                    if re.search(r"^(?:if\s+|for\s+(?:any|mutually)|note\s*:|如果|當|適用於|when\s+)", ln_clean, re.IGNORECASE) and _is_clean_prose_line(ln_clean):
                        if ln_clean not in slide_conditions:
                            slide_conditions.append(ln_clean)
                    cand = classify_chapter_formula_candidate(ln)
                    ck = cand.get("kind")
                    if ck == "verified_formula":
                        expr = _clean_str(cand.get("formula"))
                        if expr and not _is_symbol_definition_not_formula(expr):
                            # 保留該行自身語境（如「所使用的空間為 O(n)」「執行每個操作的時間為 O(1)」「0 ≤ P(A) ≤ 1 For any event A」）
                            line_ctx = ln_clean if (len(ln_clean) > len(expr) + 2 and _is_clean_prose_line(ln_clean)) else ""
                            # 為複雜度公式建立具體可辨識的名稱（避免全部都叫同一頁標題「效能與限制」）
                            ftype = cand.get("formula_type") or "math_formula"
                            f_name = slide_head_clean or "教材公式"
                            if ftype == "complexity_expression":
                                if re.search(r"(?:空間|space|memory)", line_ctx, re.IGNORECASE):
                                    f_name = f"{slide_head_clean} — 空間複雜度" if slide_head_clean else "空間複雜度"
                                elif re.search(r"(?:時間|time|每個操作|operation)", line_ctx, re.IGNORECASE):
                                    f_name = f"{slide_head_clean} — 操作時間複雜度" if slide_head_clean else "操作時間複雜度"
                                else:
                                    f_name = f"{slide_head_clean} — 複雜度 ({expr})" if slide_head_clean else f"複雜度 ({expr})"
                            elif "≤" in expr and "P(" in expr:
                                f_name = f"{slide_head_clean} — 機率範圍公理" if slide_head_clean else "機率範圍公理"
                            slide_verified_formulas.append({
                                "name": f_name,
                                "expr": expr,
                                "formula_type": ftype,
                                "line_context": line_ctx,
                            })
                    elif ck in ("symbol_def", "event_def"):
                        sym = _clean_str(cand.get("symbol"))
                        meaning = _clean_str(cand.get("meaning"))
                        if sym and meaning and _is_clean_prose_line(meaning) and not meaning.endswith((":", "：")) and "so the rule" not in meaning.lower():
                            slide_vars.append({"symbol": sym, "meaning": meaning})
                            if not any(sd["symbol"] == sym and sd["meaning"] == meaning for sd in symbol_definitions):
                                symbol_definitions.append({
                                    "symbol": sym,
                                    "meaning": meaning,
                                    "category": cand.get("category") or "symbol",
                                    "sources": [copy.deepcopy(u["source_ref"])],
                                    "citation_status": "cited",
                                })
                    elif ck == "symbol_def_multi":
                        for sub in (cand.get("items") or []):
                            sym = _clean_str(sub.get("symbol"))
                            meaning = _clean_str(sub.get("meaning"))
                            if sym and meaning and _is_clean_prose_line(meaning):
                                slide_vars.append({"symbol": sym, "meaning": meaning})
                                if not any(sd["symbol"] == sym and sd["meaning"] == meaning for sd in symbol_definitions):
                                    symbol_definitions.append({
                                        "symbol": sym,
                                        "meaning": meaning,
                                        "category": sub.get("category") or "symbol",
                                        "sources": [copy.deepcopy(u["source_ref"])],
                                        "citation_status": "cited",
                                    })
                    elif ck == "incomplete_formula":
                        slide_has_incomplete = True

                when_text = "；".join(slide_conditions[:2]) or slide_head_gloss
                for vf in slide_verified_formulas:
                    expr = vf["expr"]
                    ctx_hint = vf.get("line_context") or when_text
                    if not any(f["formula_plain"] == expr for f in formulas):
                        formulas.append({
                            "unit_id": uid,
                            "name": vf.get("name") or slide_head_clean or "教材公式",
                            "formula_latex": _plain_to_latex(expr),
                            "formula_plain": expr,
                            "formula_status": "verified",
                            "variables": list(slide_vars[:6]),
                            "conditions": ctx_hint,
                            "when_to_use": ctx_hint,
                            "calculation_steps": [],
                            "common_mistakes": "",
                            "formula_type": vf["formula_type"],
                            "provenance": "material_direct",
                            "sources": [copy.deepcopy(u["source_ref"])],
                            "citation_status": "cited",
                        })

                # 若此頁為正式規則／定理／公式頁，但原 PDF 方程式含 [SYM?] 或斷裂殘片而無法完整擷取，誠實標示待確認
                is_formula_topic_slide = bool(
                    (slide_has_incomplete or has_sym_marker)
                    and not slide_verified_formulas
                    and "例子" not in slide_heading
                    and re.search(
                        r"(?:公式|規則|定理|法則|排列|組合|機率|獨立|rule|theorem|formula|permut|combin|probability|independent)",
                        slide_heading + " " + " ".join(raw_lines[:4]),
                        re.IGNORECASE,
                    )
                )
                if is_formula_topic_slide:
                    pend_name = slide_head_clean or h_title
                    if not any(f["name"] == pend_name for f in formulas):
                        prose_hint = when_text
                        if not prose_hint:
                            clean_prose = [ln for ln in raw_lines[1:6] if _is_clean_prose_line(ln) and not re.match(r"^(?:where|例如|example)\b", ln, re.IGNORECASE)]
                            prose_hint = "；".join(clean_prose[:2])[:260]
                        formulas.append({
                            "unit_id": uid,
                            "name": pend_name,
                            "formula_latex": "",
                            "formula_plain": "（待確認：教材原頁公式含嵌入方程式或特殊符號，本地規則無法完整辨識，請對照教材原頁或啟用雲端 AI 視覺解析）",
                            "formula_status": "pending_confirmation",
                            "variables": list(slide_vars[:6]),
                            "conditions": prose_hint,
                            "when_to_use": prose_hint,
                            "calculation_steps": [],
                            "common_mistakes": "原頁公式為圖片／特殊符號編碼，請勿以殘缺文字直接背誦，務必核對教材原頁。",
                            "formula_type": "statistical_formula" if "統計" in subject_name or "機率" in subject_name else "math_formula",
                            "provenance": "material_direct",
                            "sources": [copy.deepcopy(u["source_ref"])],
                            "citation_status": "cited",
                        })

            # 精簡核心概念（同時支援「名詞：定義」與投影片主題頁定義，嚴格去噪與雙語去重）
            def _find_existing_concept(candidate_name: str) -> Optional[Dict[str, Any]]:
                cand_keys = set(_concept_alias_keys(candidate_name))
                for c in concepts:
                    if cand_keys & set(_concept_alias_keys(c["name"])):
                        return c
                return None

            for u in cl_units:
                if is_administrative_page(
                    str(u.get("raw_text") or u.get("text") or ""),
                    page_number=u.get("page"),
                    subject_name=subject_name,
                ):
                    continue
                raw_lines = _prepare_slide_lines(u.get("text") or "")
                if not raw_lines or is_exercise_slide(raw_lines):
                    continue
                # 跳過折行後的純程式碼範例頁（如「泛型類別」+「的範例(程式碼2.15)」+「The output of the execution...」）
                is_wrapped_code_example_slide = bool(
                    len(raw_lines) >= 2
                    and re.match(r"^(?:的?範例\s*\(|程式碼\s*\d)", clean_heading_text(raw_lines[1]))
                )
                if is_wrapped_code_example_slide:
                    continue
                # (A) 明確「名詞：定義」行（含操作定義如 push(object)：插入一個元素成為堆疊最頂端）
                for ln in raw_lines:
                    ln_c = clean_heading_text(ln)
                    if is_administrative_line(ln_c) or "://" in ln_c or re.match(r"^(?:https?|ftp|mailto)\s*:", ln_c, re.IGNORECASE):
                        continue
                    m = re.match(r"^([^:：]{2,40})[:：]\s*(.{8,260})$", ln_c)
                    if not m:
                        continue
                    term_raw = clean_heading_text(m.group(1))
                    term, gloss = _split_heading_gloss(term_raw)
                    defn = normalize_material_text(m.group(2))
                    if (
                        term
                        and _is_clean_prose_line(defn)
                        and not _is_garbage_concept_value(term, defn)
                        and not is_noise_concept_term(term, defn)
                        and not is_noise_concept_term(term, ln_c)
                        and not is_noise_heading(term)
                        and not re.search(r"(?:錯誤情況|的?範例|程式碼\s*\d)$", term)
                    ):
                        existing_c = _find_existing_concept(term)
                        if existing_c is None:
                            concepts.append({
                                "unit_id": uid,
                                "name": term,
                                "definition": defn,
                                "core_principle": "",
                                "why_needed": "",
                                "intuitive_explanation": gloss,
                                "applicable_conditions": "",
                                "when_to_use_or_recognize": "",
                                "concrete_example": "",
                                "importance": "high",
                                "provenance": "material_direct",
                                "sources": [copy.deepcopy(u["source_ref"])],
                                "citation_status": "cited",
                            })
                        else:
                            seen_s = {source_ref_dedup_key(s) for s in existing_c.get("sources") or []}
                            if source_ref_dedup_key(u["source_ref"]) not in seen_s:
                                existing_c.setdefault("sources", []).append(copy.deepcopy(u["source_ref"]))
                            if len(defn) > len(existing_c.get("definition") or ""):
                                existing_c["definition"] = defn

                # (B) 投影片概念頁（非範例頁、非純練習頁、非行政頁、非操作／除錯／敘事句子標題）
                first_h = clean_heading_text(raw_lines[0])
                is_non_concept_slide_title = bool(
                    re.match(r"^(?:當.+的時候|如何|為什麼|步驟|實作步驟|注意事項|新聞|案例|實例|若輸入|假設|使用|以[A-Za-z]+撰寫|前後端相連)", first_h, re.IGNORECASE)
                    or re.search(r"[，。？！;'\"=]", first_h)
                    or (len(first_h) > 34 and "(" not in first_h and "（" not in first_h)
                )
                if (
                    2 <= len(first_h) <= 52
                    and not is_non_concept_slide_title
                    and not is_noise_heading(first_h)
                    and not is_noise_concept_term(first_h)
                    and "例子" not in first_h
                    and "範例" not in first_h
                    and "開場案例" not in first_h
                    and not re.match(r"^(?:Counting\s+Rules|Venn\s+Diagram|Contingency\s+Tables?|Decision\s+Tree|決策樹|Chapter\s+Summary|重要術語|使用列聯表|HTML標籤配對|以[A-Za-z]+撰寫)", first_h, re.IGNORECASE)
                    and not (u.get("page") == 1 and re.search(r"[\-–—]", first_h))
                ):
                    c_name, c_gloss = _split_heading_gloss(first_h)
                    body_prose = [
                        clean_heading_text(ln) for ln in raw_lines[1:12]
                        if _is_clean_prose_line(ln)
                        and not re.match(r"^(?:where\b|例如[:：]|example[:：]|列的方法|輔助的堆疊操作|堆疊的主要操作|基本觀念)", clean_heading_text(ln), re.IGNORECASE)
                        and not re.match(r"^[^:：]{2,36}[:：]\s*$", clean_heading_text(ln))
                        and classify_chapter_formula_candidate(ln).get("kind") == "ignore"
                    ]
                    body_prose = [bp for bp in body_prose if not _is_garbage_concept_value(c_name, bp)]
                    # 過濾只剩冒號結尾導語而無實質解釋的句子（例如 "Marginal probability for event A:"）
                    substantive_prose = [
                        bp for bp in body_prose
                        if not (bp.endswith((":", "：")) and len(bp) <= 46)
                    ]
                    if c_name and (substantive_prose or c_gloss):
                        if substantive_prose:
                            defn_txt = "；".join(substantive_prose[:2])[:380]
                        else:
                            # 若正文僅有冒號引導句（實際公式在原頁圖片／符號中），優先以標題內中文白話解釋作為核心定義
                            defn_txt = c_gloss
                        if _is_garbage_concept_value(c_name, defn_txt) or is_noise_concept_term(c_name, defn_txt):
                            continue
                        usage_lines = [ln for ln in substantive_prose if re.search(r"(?:如果|當|適用於|限制|不能|when\b|if\b|given\s+that|in\s+order|irrespective)", ln, re.IGNORECASE)]
                        usage_txt = "；".join(usage_lines[:2])[:260]
                        example_lines = [clean_heading_text(ln) for ln in raw_lines[1:12] if re.match(r"^(?:例如|範例|e\.g\.|example)\s*[:：]?", clean_heading_text(ln), re.IGNORECASE)]
                        example_txt = example_lines[0][:240] if example_lines else ""
                        existing_c = _find_existing_concept(c_name)
                        if existing_c is None:
                            concepts.append({
                                "unit_id": uid,
                                "name": c_name,
                                "definition": defn_txt,
                                "core_principle": "",
                                "why_needed": "",
                                "intuitive_explanation": c_gloss,
                                "applicable_conditions": usage_txt,
                                "when_to_use_or_recognize": usage_txt,
                                "concrete_example": example_txt,
                                "importance": "high",
                                "provenance": "material_direct",
                                "sources": [copy.deepcopy(u["source_ref"])],
                                "citation_status": "cited",
                            })
                        else:
                            # 合併雙語同概念的多頁來源與較完整說明（優先保留含中文名稱）
                            if re.search(r"[\u4e00-\u9fff]", c_name) and not re.search(r"[\u4e00-\u9fff]", existing_c["name"]):
                                existing_c["name"] = f"{c_name} ({existing_c['name']})" if existing_c["name"].lower() not in c_name.lower() else c_name
                            seen_s = {source_ref_dedup_key(s) for s in existing_c.get("sources") or []}
                            if source_ref_dedup_key(u["source_ref"]) not in seen_s:
                                existing_c.setdefault("sources", []).append(copy.deepcopy(u["source_ref"]))
                            if not existing_c.get("intuitive_explanation") and c_gloss:
                                existing_c["intuitive_explanation"] = c_gloss
                            if not existing_c.get("applicable_conditions") and usage_txt:
                                existing_c["applicable_conditions"] = usage_txt
                                existing_c["when_to_use_or_recognize"] = usage_txt
                            if not existing_c.get("concrete_example") and example_txt:
                                existing_c["concrete_example"] = example_txt

        # 依頁碼重疊將例題歸屬至對應的知識單元
        def _match_unit_id_by_sources(srcs: List[Dict[str, Any]]) -> str:
            pages = {int(s["page"]) for s in (srcs or []) if isinstance(s, dict) and isinstance(s.get("page"), int)}
            if pages and knowledge_units:
                best_ku = max(
                    knowledge_units,
                    key=lambda ku: len(pages & set(ku.get("covered_pages") or [])),
                )
                if pages & set(best_ku.get("covered_pages") or []):
                    return best_ku["unit_id"]
            return knowledge_units[0]["unit_id"] if knowledge_units else "ku-1"

        raw_examples = extract_worked_examples_local(
            valid_slides,
            subject_name=subject_name,
            chapter_name=scope_obj.get("chapter_name") or "",
        )[:8]
        worked_examples: List[Dict[str, Any]] = []
        for ex in raw_examples:
            ex_srcs = ex.get("sources") or []
            ans_src = ex.get("answer_source") or ("unsolved_in_material" if not (ex.get("steps") or ex.get("solution_steps")) else "material_original")
            concept_tag = _clean_str(ex.get("solving_concept") or ex.get("connection_to_concept"))
            worked_examples.append({
                "unit_id": _match_unit_id_by_sources(ex_srcs),
                "title": _clean_str(ex.get("title")) or "教材例題",
                "problem_statement": _clean_str(ex.get("problem_statement") or ex.get("scenario")),
                "known_conditions": _clean_str(ex.get("given_conditions")),
                "question_goal": _clean_str(ex.get("question_goal")),
                "concept_links": [concept_tag] if concept_tag else [],
                "formula_or_method_choice": _clean_str(ex.get("method_or_formula") or ex.get("why_choose_formula") or ex.get("formula_used")),
                "step_by_step_solution": ex.get("steps") or ex.get("solution_steps") or [],
                "final_answer": _clean_str(ex.get("final_answer") or ex.get("result")),
                "common_mistakes": _clean_str(ex.get("common_mistakes")),
                "key_takeaway": _clean_str(ex.get("key_takeaway") or ex.get("takeaway")),
                "solution_provenance": ans_src if ans_src in ("material_original", "ai_derived_solution", "unsolved_in_material", "pending_confirmation") else "unsolved_in_material",
                "sources": ex_srcs,
                "citation_status": "cited" if ex_srcs else "unverified",
            })

        compat_concepts = [
            {"term": c["name"], "definition": c["definition"], "sources": c["sources"]}
            for c in concepts
        ]
        compat_formulas = [
            {"name": f["name"], "formula": f["formula_plain"], "expression": f["formula_plain"], "applicability": f.get("when_to_use", ""), "sources": f["sources"]}
            for f in formulas
            if f.get("formula_status") != "pending_confirmation"
        ]
        raw_comparisons = extract_concept_comparisons_local(compat_concepts, valid_slides, compat_formulas)
        comparisons: List[Dict[str, Any]] = []
        for cmp in raw_comparisons:
            srcs = cmp.get("sources") or []
            pair_a = _clean_str(cmp.get("concept_a"))
            pair_b = _clean_str(cmp.get("concept_b"))
            items = [x for x in (pair_a, pair_b) if x]
            title = _clean_str(cmp.get("title")) or (" vs. ".join(items) if len(items) >= 2 else "概念比較")
            dims = list(cmp.get("dimensions") or [])
            if not dims and len(items) >= 2:
                def_a = _clean_str(cmp.get("definition_a"))
                def_b = _clean_str(cmp.get("definition_b"))
                if def_a or def_b:
                    dims.append({"dimension": "核心定義與特徵", "values": [def_a or "—", def_b or "—"]})
                fa = _clean_str(cmp.get("formula_a"))
                fb = _clean_str(cmp.get("formula_b"))
                if fa or fb:
                    dims.append({"dimension": "公式或形式差異", "values": [fa or "—", fb or "—"]})
                key_dim = _clean_str(cmp.get("key_dimension"))
                if key_dim and not dims:
                    dims.append({"dimension": key_dim, "values": [def_a or pair_a, def_b or pair_b]})
            elif not dims and cmp.get("difference"):
                dims = [{"dimension": "核心差異", "values": [cmp.get("difference")]}]
            dec_rule = _clean_str(cmp.get("decision_rule") or cmp.get("how_to_distinguish") or cmp.get("distinguish_tip"))
            comparisons.append({
                "title": title,
                "items": items,
                "dimensions": dims,
                "decision_rule": dec_rule,
                "concrete_example": _clean_str(cmp.get("concrete_example")),
                "common_mistakes": cmp.get("common_mistakes") or ([_clean_str(cmp.get("common_error"))] if cmp.get("common_error") else []),
                "provenance": "material_direct",
                "sources": srcs,
                "citation_status": "cited" if srcs else "unverified",
            })

        quality_report = self._compute_quality_report(
            units=units,
            knowledge_units=knowledge_units,
            concepts=concepts,
            formulas=formulas,
            worked_examples=worked_examples,
            comparisons=comparisons,
            misconceptions=[],
            vis_summary=vis_summary,
            failed_unit_count=0,
            is_local_fallback=True,
            generation_mode="local_rule_fallback",
            generation_status=fallback_status,
            subject_name=subject_name,
            extra_issues=[fallback_issue],
        )

        visual_assets = self._build_visual_assets_from_units(
            units=units,
            vis_summary=vis_summary,
            knowledge_units=knowledge_units,
            concepts=concepts,
            is_local_fallback=True,
        )

        mat_names = "、".join(_clean_str(m.get("original_filename")) for m in selected_metas[:3])
        return build_material_knowledge_pack({
            "pack_id": new_pack_id(),
            "workspace_id": workspace_id,
            "owner_user_id": owner_user_id,
            "subject_id": subject_id,
            "subject_name": subject_name,
            "material_ids": [m["material_id"] for m in selected_metas],
            "scope": scope_obj,
            "cache_keys": {
                "material_content_fingerprint": mat_fp,
                "parser_version": parser_ver,
                "provider": "local",
                "model": "local-rules",
                "prompt_version": self._prompt_version,
                "vision_config_hash": vis_hash,
            },
            "generation": {
                "mode": "local_rule_fallback",
                "status": fallback_status,
                "provider": "local",
                "model": "local-rules",
                "model_profile_used": {
                    "effective_input_budget": 0,
                    "max_output_tokens": 0,
                    "supports_vision": False,
                },
                "strategy_used": "local_rule_fallback",
                "vision_summary": vis_summary,
                "error_summary": error_summary,
                "unit_execution_status": unit_exec_status,
            },
            "document_meta": {
                "title": f"{subject_name} 教材整理（{mat_names}）",
                "executive_summary": f"本份資料為本地規則基礎整理（非雲端 AI 深度理解）。共收錄 {len(knowledge_units)} 個基礎單元、{len(concepts)} 項概念與 {len(formulas)} 條公式；請設定雲端 AI 金鑰以獲得完整跨頁深度理解與圖片／程式碼解析。",
                "learning_objectives": [],
                "prerequisites": [],
            },
            "knowledge_units": knowledge_units,
            "concepts": concepts,
            "formulas": formulas,
            "symbol_definitions": symbol_definitions,
            "worked_examples": worked_examples,
            "comparisons": comparisons,
            "misconceptions": [],
            "knowledge_graph": {
                "root_title": f"{subject_name} 教材整理（{mat_names}）",
                "nodes": [
                    {"id": ku["unit_id"], "label": ku["title"], "parent_id": "root", "kind": "unit"}
                    for ku in knowledge_units
                ],
                "edges": local_kg_edges,
            },
            "visual_assets": visual_assets,
            "quality_report": quality_report,
        })

    @staticmethod
    def _compute_quality_report(
        *,
        units: List[Dict[str, Any]],
        knowledge_units: List[Dict[str, Any]],
        concepts: List[Dict[str, Any]],
        formulas: List[Dict[str, Any]],
        worked_examples: List[Dict[str, Any]],
        comparisons: List[Dict[str, Any]],
        misconceptions: List[Dict[str, Any]],
        vis_summary: Dict[str, Any],
        failed_unit_count: int,
        is_local_fallback: bool = False,
        generation_mode: Optional[str] = None,
        generation_status: str = "",
        subject_name: str = "",
        extra_issues: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        eff_mode = generation_mode or ("local_rule_fallback" if is_local_fallback else "cloud_ai")
        return evaluate_study_note_quality_gate(
            units=units,
            knowledge_units=knowledge_units,
            concepts=concepts,
            formulas=formulas,
            worked_examples=worked_examples,
            comparisons=comparisons,
            misconceptions=misconceptions,
            vis_summary=vis_summary,
            generation_mode=eff_mode,
            generation_status=generation_status,
            failed_unit_count=failed_unit_count,
            subject_name=subject_name,
            extra_issues=extra_issues,
        )


# ==================== 共用投影函式（供 StudyNote 與 ChapterReview 共享同一份 MKP） ====================


def project_mkp_to_study_note_content(
    pack: Dict[str, Any],
    material_info: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """將標準 MaterialKnowledgePack 投影為 100% 相容 study_note_models.build_structured_note_content() 之結構。"""
    kus = pack.get("knowledge_units") or []
    concepts = pack.get("concepts") or []
    formulas = pack.get("formulas") or []
    examples = pack.get("worked_examples") or []
    comparisons = pack.get("comparisons") or []
    misconceptions = pack.get("misconceptions") or []
    kg_edges = (pack.get("knowledge_graph") or {}).get("edges") or []
    ku_title_by_id = {ku["unit_id"]: ku["title"] for ku in kus if isinstance(ku, dict) and ku.get("unit_id")}

    # 正規化 material_info 為 List[Dict]（相容 StudyNote）
    mat_info_list: List[Dict[str, Any]] = []
    for m in (material_info or []):
        if not isinstance(m, dict):
            continue
        mid = _clean_str(m.get("material_id"))
        if not mid:
            continue
        mat_info_list.append({
            "material_id": mid,
            "title": _clean_str(m.get("title") or m.get("original_filename")) or mid,
            "file_type": (_clean_str(m.get("file_type")) or "pdf").lower(),
            "subject": _clean_str(m.get("subject")) or pack.get("subject_name") or "",
            "chapter": _clean_str(m.get("chapter")),
            "page_count": m.get("page_count"),
            "section_count": int(m.get("section_count") or m.get("page_count") or 0),
            "covered_units_count": int(m.get("covered_units_count") or m.get("page_count") or 0),
        })

    chapter_outline: List[Dict[str, Any]] = []
    section_highlights: List[Dict[str, Any]] = []
    document_sections: List[Dict[str, Any]] = []

    for ku in kus:
        uid = ku["unit_id"]
        unit_concepts = [c["name"] for c in concepts if c.get("unit_id") == uid][:12]
        ku_srcs = copy.deepcopy(ku.get("sources") or [])
        ku_cst = ku.get("citation_status") or ("cited" if ku_srcs else "unverified")

        chapter_outline.append({
            "heading": ku["title"],
            "summary": ku.get("why_it_matters") or (ku.get("key_points")[0] if ku.get("key_points") else ""),
            "unit_topics": list(ku.get("key_points") or [])[:6],
            "sub_concepts": unit_concepts,
            "support_type": "material_direct" if ku_srcs else "ai_extension",
            "sources": ku_srcs,
            "citation_status": ku_cst,
        })

        pts = []
        for pt in (ku.get("key_points") or []):
            pts.append({
                "text": pt,
                "support_type": "material_direct" if ku_srcs else "ai_extension",
                "sources": copy.deepcopy(ku_srcs),
                "citation_status": ku_cst,
            })
        if pts:
            section_highlights.append({
                "section_title": ku["title"],
                "points": pts,
            })

        document_sections.append({
            "unit_id": uid,
            "order": ku.get("order", len(document_sections) + 1),
            "title": ku["title"],
            "why_it_matters": ku.get("why_it_matters") or "",
            "narrative_markdown": ku.get("narrative_markdown") or "",
            "covered_pages": list(ku.get("covered_pages") or []),
            "vision_warnings": list(ku.get("vision_warnings") or []),
            "sources": copy.deepcopy(ku_srcs),
            "citation_status": ku_cst,
        })

    concept_relationships: List[Dict[str, Any]] = []
    for edge in kg_edges:
        fc = ku_title_by_id.get(edge.get("from"), edge.get("from") or "")
        tc = ku_title_by_id.get(edge.get("to"), edge.get("to") or "")
        if fc and tc:
            rel_label = "為先備基礎，銜接至" if edge.get("relation") == "prerequisite" else f"關聯（{edge.get('relation')}）"
            concept_relationships.append({
                "from_concept": fc,
                "to_concept": tc,
                "relationship": f"{fc} {rel_label} {tc}",
                "support_type": "ai_extension",
                "sources": [],
                "citation_status": "unverified",
            })

    core_concepts: List[Dict[str, Any]] = []
    for c in concepts:
        c_srcs = copy.deepcopy(c.get("sources") or [])
        c_cst = c.get("citation_status") or ("cited" if c_srcs else "unverified")
        c_def = c.get("definition") or ""
        c_prin = c.get("core_principle") or ""
        if c_def and c_prin and _text_similarity_ratio(c_def, c_prin) >= 0.85:
            c_prin = ""
        c_prov = _clean_str(c.get("provenance"))
        c_support = "ai_extension" if (c_prov == "ai_pedagogical_synthesis" or not c_srcs) else "material_direct"
        core_concepts.append({
            "term": c["name"],
            "definition": c_def,
            "plain_explanation": c.get("intuitive_explanation") or c.get("why_needed") or "",
            "core_principle": c_prin,
            "usage_context": c.get("applicable_conditions") or c.get("when_to_use_or_recognize") or "",
            "related_concepts": list(c.get("related_concept_ids") or []),
            "example": c.get("concrete_example") or "",
            "importance_level": "core" if c.get("importance") in ("high", "core") else "extended",
            "support_type": c_support,
            "sources": c_srcs,
            "citation_status": c_cst,
        })

    important_formulas: List[Dict[str, Any]] = []
    for f in formulas:
        f_srcs = copy.deepcopy(f.get("sources") or [])
        f_cst = f.get("citation_status") or ("cited" if f_srcs else "unverified")
        var_desc = "；".join(
            f"{v.get('symbol', '')}: {v.get('meaning', '')}".strip(": ")
            for v in (f.get("variables") or [])
            if isinstance(v, dict)
        )
        f_status = f.get("formula_status") or (
            "pending_confirmation"
            if (not f.get("formula_latex") and "待確認" in str(f.get("formula_plain") or ""))
            else "verified"
        )
        f_latex = f.get("formula_latex") or ""
        expr = f.get("formula_plain") or f_latex or ""
        f_name = _clean_str(f.get("name"))
        if f_name and f_name not in expr:
            formula_disp = f"{f_name}：{expr}"
        else:
            formula_disp = expr
        important_formulas.append({
            "name": f_name,
            "formula": formula_disp,
            "formula_latex": f_latex if f_status in ("verified", "ai_supplement") else "",
            "formula_status": f_status,
            "formula_type": f.get("formula_type") or "general_expression",
            "symbol_notes": var_desc,
            "applicability": f.get("conditions") or f.get("when_to_use") or "",
            "when_to_use": f.get("when_to_use") or f.get("conditions") or "",
            "calculation_steps": list(f.get("calculation_steps") or []),
            "worked_example": f.get("common_mistakes") or "",
            "support_type": "ai_extension" if (f_status == "ai_supplement" or not f_srcs) else "material_direct",
            "sources": f_srcs,
            "citation_status": f_cst,
        })

    examples_out: List[Dict[str, Any]] = []
    for ex in examples:
        ex_srcs = copy.deepcopy(ex.get("sources") or [])
        ex_cst = ex.get("citation_status") or ("cited" if ex_srcs else "unverified")
        prov_tag = {
            "material_original": "[教材原解]",
            "ai_derived_solution": "[AI 推導解答]",
            "unsolved_in_material": "[教材未附解答]",
            "pending_confirmation": "[待確認解答]",
        }.get(ex.get("solution_provenance") or "material_original", "")
        ex_prov = _clean_str(ex.get("provenance"))
        ex_sol_prov = _clean_str(ex.get("solution_provenance"))
        ex_support = (
            "ai_extension"
            if (ex_prov == "ai_pedagogical_synthesis" or ex_sol_prov == "ai_derived_solution" or not ex_srcs)
            else "material_direct"
        )
        examples_out.append({
            "title": f"{ex['title']} {prov_tag}".strip(),
            "description": ex.get("problem_statement") or "",
            "problem_statement": ex.get("problem_statement") or "",
            "known_conditions": ex.get("known_conditions") or "",
            "question_goal": ex.get("question_goal") or "",
            "related_concepts": list(ex.get("concept_links") or []),
            "method_rationale": ex.get("formula_or_method_choice") or "",
            "solution_steps": list(ex.get("step_by_step_solution") or []),
            "result": ex.get("final_answer") or "",
            "common_mistakes": ex.get("common_mistakes") or ex.get("key_takeaway") or "",
            "support_type": ex_support,
            "sources": ex_srcs,
            "citation_status": ex_cst,
        })

    # 僅將真正的 misconceptions 投影進 common_misconceptions（comparisons 已獨立投影於 concept_comparisons，不再重複寫入）
    misconceptions_out: List[Dict[str, Any]] = []
    for m in misconceptions:
        m_srcs = copy.deepcopy(m.get("sources") or [])
        m_cst = m.get("citation_status") or ("cited" if m_srcs else "unverified")
        m_prov = _clean_str(m.get("provenance"))
        m_support = "ai_extension" if (m_prov == "ai_pedagogical_synthesis" or not m_srcs) else "material_direct"
        misconceptions_out.append({
            "concept_a": "",
            "concept_b": "",
            "misconception": m["trap"],
            "clarification": m.get("why_wrong") or "",
            "definition_difference": m.get("why_wrong") or "",
            "applicability_difference": "",
            "how_to_distinguish": m.get("how_to_avoid") or "",
            "comparison_example": "",
            "common_mistake": m.get("why_wrong") or "",
            "support_type": m_support,
            "sources": m_srcs,
            "citation_status": m_cst,
        })

    qr = pack.get("quality_report") or {}
    qr_status = str(qr.get("status") or "needs_review")
    qr_passed = bool(qr["passed"]) if isinstance(qr.get("passed"), bool) else (qr_status == "passed")
    qr_issues_out: List[Dict[str, Any]] = []
    for item in (qr.get("issues") or []):
        if isinstance(item, dict) and item.get("message"):
            qr_issues_out.append(copy.deepcopy(item))
        elif isinstance(item, str) and item.strip():
            msg = item.strip()
            if "【未達標" in msg or "失敗" in msg or "異常" in msg:
                sev = "error"
            elif "【留意" in msg or "尚未" in msg or "本地規則" in msg or "未啟用" in msg:
                sev = "warning"
            else:
                sev = "info"
            qr_issues_out.append({"code": "mkp_quality_gate", "severity": sev, "message": msg})
    qr_checks_out = copy.deepcopy(qr.get("checks")) if isinstance(qr.get("checks"), dict) else {}
    return {
        "knowledge_pack_id": pack["pack_id"],
        "material_info": mat_info_list,
        "chapter_outline": chapter_outline,
        "concept_relationships": concept_relationships,
        "section_highlights": section_highlights,
        "document_sections": document_sections,
        "core_concepts": core_concepts,
        "important_formulas": important_formulas,
        "symbol_definitions": copy.deepcopy(pack.get("symbol_definitions") or []),
        "examples_and_applications": examples_out,
        "concept_comparisons": copy.deepcopy(comparisons),
        "common_misconceptions": misconceptions_out,
        "vision_summary": copy.deepcopy((pack.get("generation") or {}).get("vision_summary") or {}),
        "visual_assets": copy.deepcopy(pack.get("visual_assets") or []),
        "quality_report": {
            "passed": qr_passed,
            "status": qr_status,
            "score": int(qr.get("score") or 0),
            "checks": qr_checks_out,
            "issues": qr_issues_out,
            "recommendations": list(qr.get("recommendations") or []),
            "effective_visual_pages": list(qr.get("effective_visual_pages") or []),
            "admin_pages_excluded": list(qr.get("admin_pages_excluded") or []),
        },
    }


def _match_wrong_questions_to_unit(
    ku: Dict[str, Any],
    unit_concepts: List[Dict[str, Any]],
    unit_formulas: List[Dict[str, Any]],
    wrong_tutorials: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """將真實錯題教學精準對應到所屬的 MKP 知識單元，讓弱點提醒直接嵌入概念講解中。"""
    if not wrong_tutorials:
        return []
    unit_haystack = " ".join([
        ku.get("title") or "",
        ku.get("narrative_markdown") or "",
        " ".join(c.get("name") or "" for c in unit_concepts),
        " ".join(f.get("name") or "" for f in unit_formulas),
    ]).lower()

    matched: List[Dict[str, Any]] = []
    for wt in wrong_tutorials:
        probe_terms = []
        for field in ("concept_focus", "concept_name", "original_question", "question_summary", "correct_concept"):
            txt = _clean_str(wt.get(field))
            if txt:
                probe_terms.extend(re.findall(r"[\u4e00-\u9fff]{2,6}|[A-Za-z]{4,}", txt))
        # 關鍵領域詞彙強化匹配
        score = 0
        for tok in set(probe_terms):
            tl = tok.lower()
            if tl in ("題目", "答案", "計算", "正確", "錯誤", "問題", "下列", "何者", "請問"):
                continue
            if tl in unit_haystack:
                score += 1
        if score >= 2:
            matched.append(wt)
    return matched


def project_mkp_to_chapter_review_content(
    pack: Dict[str, Any],
    material_info: Sequence[Dict[str, Any]],
    *,
    personal_context: Dict[str, Any],
    referenced_notes: Optional[List[Dict[str, Any]]] = None,
    user_note_supplements: Optional[List[Dict[str, Any]]] = None,
    wrong_question_tutorials: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """將標準 MaterialKnowledgePack + 個人弱點／錯題教學 + 使用者筆記覆蓋層投影為 ChapterReview 結構。"""
    dm = pack.get("document_meta") or {}
    kus = pack.get("knowledge_units") or []
    concepts = pack.get("concepts") or []
    formulas = pack.get("formulas") or []
    examples = pack.get("worked_examples") or []
    comparisons = pack.get("comparisons") or []
    misconceptions = pack.get("misconceptions") or []
    kg_edges = (pack.get("knowledge_graph") or {}).get("edges") or []
    ku_title_by_id = {ku["unit_id"]: ku["title"] for ku in kus if isinstance(ku, dict) and ku.get("unit_id")}

    tutorials = list(wrong_question_tutorials or [])
    matched_tutorial_ids = set()

    knowledge_hierarchy: List[Dict[str, Any]] = []
    learning_sequence: List[Dict[str, Any]] = []
    document_sections: List[Dict[str, Any]] = []

    for ku in kus:
        uid = ku["unit_id"]
        u_concepts = [c for c in concepts if c.get("unit_id") == uid]
        u_formulas = [f for f in formulas if f.get("unit_id") == uid]
        ku_srcs = copy.deepcopy(ku.get("sources") or [])
        ku_cst = ku.get("citation_status") or ("cited" if ku_srcs else "unverified")

        knowledge_hierarchy.append({
            "core_concept": ku["title"],
            "sub_concepts": [c["name"] for c in u_concepts][:10],
            "prerequisites": [ku_title_by_id.get(p, p) for p in (ku.get("prerequisite_unit_ids") or [])][:6],
            "application_scenarios": list(ku.get("key_points") or [])[:4],
            "summary": ku.get("why_it_matters") or "",
            "sources": copy.deepcopy(ku_srcs),
            "citation_status": ku_cst,
        })
        learning_sequence.append({
            "topic": ku["title"],
            "summary": ku.get("why_it_matters") or (ku.get("key_points")[0] if ku.get("key_points") else ""),
            "sources": copy.deepcopy(ku_srcs),
            "citation_status": ku_cst,
        })

        # 個人化弱點直接融入該單元講解（不是外掛無關段落）
        unit_matched_wts = _match_wrong_questions_to_unit(ku, u_concepts, u_formulas, tutorials)
        weakness_callouts: List[str] = []
        narrative = ku.get("narrative_markdown") or ""
        if unit_matched_wts:
            callout_lines = ["\n\n> **個人弱點提醒與針對性再教學**"]
            for wt in unit_matched_wts:
                matched_tutorial_ids.add(wt.get("wrong_id") or wt.get("original_question") or wt.get("question_summary"))
                title_lbl = wt.get("concept_focus") or wt.get("concept_name") or (wt.get("original_question") or "")[:40]
                cause_txt = wt.get("error_analysis") or wt.get("error_cause") or "觀念混淆"
                msg = (
                    f"針對你的錯題「{title_lbl}」："
                    f"錯因：{cause_txt}；"
                    f"關鍵釐清：{wt.get('correct_concept') or ''}"
                ).strip()
                weakness_callouts.append(msg)
                callout_lines.append(f"> - {msg}")
            narrative = narrative + "\n".join(callout_lines)

        document_sections.append({
            "unit_id": uid,
            "order": ku.get("order", len(document_sections) + 1),
            "title": ku["title"],
            "why_it_matters": ku.get("why_it_matters") or "",
            "narrative_markdown": narrative,
            "covered_pages": list(ku.get("covered_pages") or []),
            "vision_warnings": list(ku.get("vision_warnings") or []),
            "weakness_callouts": weakness_callouts,
            "sources": copy.deepcopy(ku_srcs),
            "citation_status": ku_cst,
        })

    # 若有錯題尚未匹配到任何特定單元，掛到第一個單元避免遺漏
    unmatched_wts = [
        wt for wt in tutorials
        if (wt.get("wrong_id") or wt.get("original_question") or wt.get("question_summary")) not in matched_tutorial_ids
    ]
    if unmatched_wts and document_sections:
        for wt in unmatched_wts:
            title_lbl = wt.get("concept_focus") or wt.get("concept_name") or (wt.get("original_question") or "")[:40]
            cause_txt = wt.get("error_analysis") or wt.get("error_cause") or ""
            msg = (
                f"個人錯題提醒「{title_lbl}」："
                f"{cause_txt} {wt.get('correct_concept') or ''}"
            ).strip()
            document_sections[0]["weakness_callouts"].append(msg)
            document_sections[0]["narrative_markdown"] += f"\n\n> **個人弱點提醒**：{msg}"

    concept_relationships: List[Dict[str, Any]] = []
    for edge in kg_edges:
        fc = ku_title_by_id.get(edge.get("from"), edge.get("from") or "")
        tc = ku_title_by_id.get(edge.get("to"), edge.get("to") or "")
        if fc and tc:
            concept_relationships.append({
                "from_concept": fc,
                "to_concept": tc,
                "relationship": f"{fc} → {tc}（{edge.get('relation') or '先備銜接'}）",
                "sources": [],
                "citation_status": "unverified",
            })

    core_concepts_out: List[Dict[str, Any]] = []
    for c in concepts:
        c_srcs = copy.deepcopy(c.get("sources") or [])
        c_cst = c.get("citation_status") or ("cited" if c_srcs else "unverified")
        core_concepts_out.append({
            "term": c["name"],
            "definition": c.get("definition") or "",
            "why_needed": c.get("why_needed") or c.get("intuitive_explanation") or "",
            "core_principle": c.get("core_principle") or c.get("definition") or "",
            "applicable_scenarios": c.get("applicable_conditions") or c.get("when_to_use_or_recognize") or "",
            "problem_solving_cue": c.get("when_to_use_or_recognize") or c.get("applicable_conditions") or "",
            "related_concepts": list(c.get("related_concept_ids") or []),
            "key_understanding": c.get("intuitive_explanation") or c.get("core_principle") or c.get("definition") or "",
            "concrete_example": c.get("concrete_example") or "",
            "sources": c_srcs,
            "citation_status": c_cst,
        })

    formulas_out: List[Dict[str, Any]] = []
    incomplete_formulas_out: List[Dict[str, Any]] = []
    for f in formulas:
        f_srcs = copy.deepcopy(f.get("sources") or [])
        f_cst = f.get("citation_status") or ("cited" if f_srcs else "unverified")
        var_desc = "；".join(
            f"{v.get('symbol', '')}: {v.get('meaning', '')}".strip(": ")
            for v in (f.get("variables") or [])
            if isinstance(v, dict)
        )
        raw_status = str(f.get("formula_status") or "").strip().lower()
        f_latex = _clean_str(f.get("formula_latex"))
        f_plain = _clean_str(f.get("formula_plain"))
        expr = f_plain or f_latex
        f_name = _clean_str(f.get("name"))
        formula_disp = f"{f_name}：{expr}" if (f_name and f_name not in expr) else expr
        calc_steps = [str(st).strip() for st in (f.get("calculation_steps") or []) if str(st).strip()]

        # 嚴格分流：唯有明確標記 formula_status == "verified" 進入已驗證公式；
        # ai_supplement 進入公式區但明確標為 verification_status == "ai_supplement"（絕不偽裝教材已驗證）；
        # pending_confirmation、未知或缺少狀態一律進入待確認公式，絕不偽裝為已驗證。
        if raw_status in ("verified", "ai_supplement"):
            formulas_out.append({
                "formula": formula_disp,
                "formula_latex": f_latex,
                "formula_type": f.get("formula_type") or "math_formula",
                "verification_status": raw_status,
                "symbol_notes": var_desc,
                "conditions": f.get("conditions") or f.get("when_to_use") or "",
                "applicability": f.get("conditions") or f.get("when_to_use") or "",
                "when_to_use": f.get("when_to_use") or f.get("conditions") or "",
                "calculation_steps": calc_steps,
                "worked_example": f.get("common_mistakes") or "",
                "sources": f_srcs,
                "citation_status": f_cst,
            })
        else:
            pending_reason = (
                _clean_str(f.get("common_mistakes"))
                or ("原頁公式擷取不完整或含特殊符號，待核對原教材" if raw_status == "pending_confirmation" else "公式驗證狀態未明，待核對原教材")
            )
            incomplete_formulas_out.append({
                "name": f_name,
                "raw_expression": formula_disp or f_name or "待確認公式",
                "formula_latex": f_latex,
                "pending_reason": pending_reason,
                "verification_status": "pending_confirmation",
                "symbol_notes": var_desc,
                "applicability": f.get("when_to_use") or "",
                "when_to_use": f.get("when_to_use") or "",
                "calculation_steps": calc_steps,
                "sources": f_srcs,
                "citation_status": f_cst,
            })

    symbol_definitions_out: List[Dict[str, Any]] = []
    for sd in (pack.get("symbol_definitions") or []):
        if not isinstance(sd, dict):
            continue
        sym = _clean_str(sd.get("symbol"))
        meaning = _clean_str(sd.get("meaning"))
        if not sym or not meaning:
            continue
        sd_srcs = copy.deepcopy(sd.get("sources") or [])
        sd_cst = sd.get("citation_status") or ("cited" if sd_srcs else "unverified")
        symbol_definitions_out.append({
            "symbol": sym,
            "meaning": meaning,
            "applicability": _clean_str(sd.get("applicability") or sd.get("context") or sd.get("category")),
            "sources": sd_srcs,
            "citation_status": sd_cst,
        })

    misconceptions_out: List[Dict[str, Any]] = []
    for cmp in comparisons:
        diff_lines = [
            f"{d.get('dimension', '')}：{' vs. '.join(d.get('values') or [])}"
            for d in (cmp.get("dimensions") or [])
            if isinstance(d, dict)
        ]
        c_srcs = copy.deepcopy(cmp.get("sources") or [])
        c_cst = cmp.get("citation_status") or ("cited" if c_srcs else "unverified")
        misconceptions_out.append({
            "similar_concepts": cmp["title"],
            "key_dimension": (cmp.get("dimensions")[0].get("dimension") if cmp.get("dimensions") else "核心定義與適用條件"),
            "difference": "；".join(diff_lines) or cmp.get("decision_rule") or "",
            "how_to_distinguish": cmp.get("decision_rule") or "",
            "formula_difference": "",
            "concrete_example": "",
            "common_error": "",
            "sources": c_srcs,
            "citation_status": c_cst,
        })
    for m in misconceptions:
        m_srcs = copy.deepcopy(m.get("sources") or [])
        m_cst = m.get("citation_status") or ("cited" if m_srcs else "unverified")
        misconceptions_out.append({
            "similar_concepts": m["trap"],
            "key_dimension": "常見思維陷阱",
            "difference": m.get("why_wrong") or "",
            "how_to_distinguish": m.get("how_to_avoid") or "",
            "formula_difference": "",
            "concrete_example": "",
            "common_error": m.get("why_wrong") or "",
            "sources": m_srcs,
            "citation_status": m_cst,
        })

    examples_out: List[Dict[str, Any]] = []
    for ex in examples:
        ex_srcs = copy.deepcopy(ex.get("sources") or [])
        ex_cst = ex.get("citation_status") or ("cited" if ex_srcs else "unverified")
        ans_src_map = {
            "material_original": "material_original",
            "ai_derived_solution": "ai_derived",
            "unsolved_in_material": "unsolved_in_material",
        }
        examples_out.append({
            "title": ex["title"],
            "problem_statement": ex.get("problem_statement") or "",
            "given_conditions": ex.get("known_conditions") or "",
            "question_goal": ex.get("question_goal") or "",
            "scenario": ex.get("problem_statement") or "",
            "connection_to_concept": "、".join(ex.get("concept_links") or []) or ex.get("formula_or_method_choice") or "",
            "solving_concept": "、".join(ex.get("concept_links") or []) or ex.get("formula_or_method_choice") or "",
            "why_choose_formula": ex.get("formula_or_method_choice") or "",
            "solution_steps": list(ex.get("step_by_step_solution") or []),
            "final_answer": ex.get("final_answer") or "",
            "answer_source": ans_src_map.get(ex.get("solution_provenance") or "material_original", "unsolved_in_material"),
            "common_mistakes": ex.get("common_mistakes") or ex.get("key_takeaway") or "",
            "common_pitfall": ex.get("common_mistakes") or ex.get("key_takeaway") or "",
            "sources": ex_srcs,
            "citation_status": ex_cst,
        })

    # 個人弱點焦點結構（相容傳入 {"focus_payload": ...} 或直接傳入 focus_payload）
    focus_data = (
        personal_context.get("focus_payload")
        if isinstance(personal_context.get("focus_payload"), dict)
        else personal_context
    )
    pw_focus = {
        "personalization_mode": focus_data.get("personalization_mode") or "general_review",
        "learning_data_status": focus_data.get("learning_data_status") or "unattempted",
        "status_notice": focus_data.get("status_notice") or "",
        "chapter_stats": copy.deepcopy(focus_data.get("chapter_stats") or {}),
        "priority_topics": copy.deepcopy(focus_data.get("priority_topics") or []),
        "related_wrong_questions": copy.deepcopy(focus_data.get("related_wrong_questions") or []),
        "wrong_question_tutorials": tutorials,
        "diagnosis_weaknesses": copy.deepcopy(focus_data.get("diagnosis_weaknesses") or []),
    }

    qr = pack.get("quality_report") or {}
    gen_mode = (pack.get("generation") or {}).get("mode") or "local_rule_fallback"
    cap_disclosure = (
        "共用 MaterialKnowledgePack 雲端 AI 深度教材理解 ＋ 個人化錯題弱點再教學"
        if gen_mode == "cloud_ai"
        else "共用 MaterialKnowledgePack 本地規則基礎整理（尚未啟用雲端 AI，請設定 API Key 取得完整深度教學）"
    )
    overview_srcs = copy.deepcopy(kus[0].get("sources") or []) if kus else []

    return {
        "knowledge_pack_id": pack["pack_id"],
        "material_info": list(material_info),
        "referenced_notes": list(referenced_notes or []),
        "user_note_supplements": list(user_note_supplements or []),
        "chapter_learning_structure": {
            "chapter_theme": dm.get("title") or pack.get("subject_name") or "章節複習",
            "overview": dm.get("executive_summary") or "",
            "prerequisites": list(dm.get("prerequisites") or []),
            "application_scenarios": list(dm.get("learning_objectives") or []),
            "knowledge_hierarchy": knowledge_hierarchy,
            "sources": overview_srcs,
            "citation_status": "cited" if overview_srcs else "unverified",
            "learning_sequence": learning_sequence,
            "concept_relationships": concept_relationships,
        },
        "document_sections": document_sections,
        "core_concepts": core_concepts_out,
        "important_formulas_and_calculations": formulas_out,
        "symbol_definitions": symbol_definitions_out,
        "event_definitions": [],
        "incomplete_or_unverified_formulas": incomplete_formulas_out,
        "concept_comparisons": copy.deepcopy(comparisons),
        "common_misconceptions": misconceptions_out,
        "examples_and_applications": examples_out,
        "personal_weakness_focus": pw_focus,
        "vision_summary": copy.deepcopy((pack.get("generation") or {}).get("vision_summary") or {}),
        "visual_assets": copy.deepcopy(pack.get("visual_assets") or []),
        "quality_report": {
            "score": int(qr.get("score") or 0),
            "status": qr.get("status") or "passed",
            "capability_mode": "cloud_ai_mkp" if gen_mode == "cloud_ai" else "local_rule_mkp",
            "capability_disclosure": cap_disclosure,
            "issues": [
                {"code": "mkp_notice", "severity": "info", "message": msg}
                for msg in (qr.get("issues") or [])
                if isinstance(msg, str) and msg.strip()
            ],
            "limitations": list(qr.get("issues") or [])[:6],
        },
    }
