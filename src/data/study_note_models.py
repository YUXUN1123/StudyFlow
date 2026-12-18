# src/data/study_note_models.py
"""StudyFlow AI 學習助教 — 教材重點筆記資料模型、驗證與防敏感資料過濾（Stage 1A）

核心實體：
1. StudyNote（筆記主檔中繼資料、Workspace／科目／使用者隔離、AI 生成狀態與版本資訊）
2. SourceRef（單一重點的精準來源參照：PDF 真實頁碼或 DOCX 段落／表格索引，絕不虛構頁碼）
3. StructuredNoteContent（可擴充結構化筆記內容：教材基本資訊、章節架構、各章節重點、
   核心概念與定義、重要公式、例子與應用情境、容易混淆的觀念、來源引用總表）
4. NoteVersionEntry（不可變版本快照，保護使用者編輯紀錄與歷次重新整理結果）

安全與完整性原則：
- 嚴格清除任何敏感欄位（api_key、personal_key、token、secret、password、authorization、full_text）。
- 嚴格數值驗證（拒絕將 bool 視為 int/float，拒絕 NaN / Infinity）。
- 嚴格來源驗證規則：DOCX 不可具有 page 頁碼；沒有驗證來源的重點不可標記為 cited。
"""

import copy
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


STUDY_NOTE_SCHEMA_VERSION = 1

VALID_NOTE_STATUSES = ("active", "archived", "deleted")
VALID_SCOPE_TYPES = ("full_material", "chapter", "page_range", "multi_material", "custom")
VALID_GENERATION_MODES = ("cloud_ai", "cloud_ai_partial", "local_rule_fallback")
VALID_GENERATION_STATUSES = (
    "completed",
    "partial_completed",
    "local_fallback_no_key",
    "local_fallback_api_error",
    "local_fallback_config_error",
)
VALID_CITATION_STATUSES = ("cited", "unverified")
VALID_SUPPORT_TYPES = ("material_direct", "ai_extension", "unverified")
VALID_FORMULA_TYPES = (
    "math_formula",
    "statistical_formula",
    "complexity_expression",
    "general_expression",
)
VALID_QUALITY_STATUSES = ("passed", "needs_review", "limited_local_fallback")
VALID_SOURCE_FILE_TYPES = ("pdf", "docx")
VALID_DOCX_SECTION_TYPES = ("heading", "paragraph", "table")
VALID_VERSION_CHANGE_TYPES = (
    "initial_generate",
    "user_edit",
    "ai_refresh",
    "apply_refresh",
    "restore_version",
    "retry_failed_batches",
)

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_FORBIDDEN_KEY_SUBSTRINGS = (
    "apikey",
    "personalkey",
    "secret",
    "password",
    "passwd",
    "token",
    "privatekey",
    "credential",
    "authorization",
    "bearer",
    "fulltext",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_note_id() -> str:
    return f"note-{uuid.uuid4().hex[:16]}"


def is_valid_safe_id(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s or ".." in s or "/" in s or "\\" in s:
        return False
    return bool(_SAFE_ID_PATTERN.match(s))


_SAFE_TOKEN_METRIC_KEYS = frozenset({
    "maxoutputtokens",
    "maxcontexttokens",
    "prompttokencount",
    "candidatestokencount",
    "thoughtstokencount",
    "cachedcontenttokencount",
    "totaltokencount",
})


def _is_forbidden_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    norm = re.sub(r"[^a-z0-9]", "", key.lower())
    if not norm:
        return False
    return any(sub in norm for sub in _FORBIDDEN_KEY_SUBSTRINGS)


def strip_sensitive_fields(obj: Any) -> Any:
    """遞迴移除所有可能含 API Key、Token、密碼或教材全文的禁止欄位（相容 snake_case / camelCase）。
    僅針對白名單中的純非負整數 LLM Token 計數指標放行，字串型 Token 欄位仍一律移除。"""
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_forbidden_key(k):
                norm_k = re.sub(r"[^a-z0-9]", "", k.lower()) if isinstance(k, str) else ""
                if norm_k in _SAFE_TOKEN_METRIC_KEYS and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    cleaned[k] = v
                continue
            cleaned[k] = strip_sensitive_fields(v)
        return cleaned
    if isinstance(obj, list):
        return [strip_sensitive_fields(item) for item in obj]
    return obj


def _clean_str(val: Any, max_len: int = 500) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if max_len > 0 and len(s) > max_len:
        return s[:max_len]
    return s


def _validate_positive_int(val: Any, field_name: str, *, allow_none: bool = True) -> Optional[int]:
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} 不可為 None")
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{field_name} 必須為 >= 1 的整數：{val!r}")
    return val


def _validate_non_negative_int(val: Any, field_name: str, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{field_name} 必須為 >= 0 的整數：{val!r}")
    return val


def _check_no_non_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"{path} 不可包含 NaN 或 Infinity")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_non_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_non_finite(item, f"{path}[{idx}]")


# ==================== SourceRef（逐項來源引用模型） ====================


def format_source_location_label(
    *,
    file_type: str,
    page: Optional[int] = None,
    section_type: Optional[str] = None,
    section_index: Optional[int] = None,
) -> str:
    ft = (file_type or "").strip().lower()
    if ft == "pdf":
        if page is not None:
            return f"第 {page} 頁"
        return "PDF 教材"
    if ft == "docx":
        st = (section_type or "").strip().lower()
        if st == "table" and section_index is not None:
            return f"表格 #{section_index}"
        if st == "heading" and section_index is not None:
            return f"標題 #{section_index}"
        if section_index is not None:
            return f"段落 #{section_index}"
        return "DOCX 教材"
    return "教材來源"


def build_source_ref(raw: Dict[str, Any]) -> Dict[str, Any]:
    """建構並正規化單一教材來源參照（PDF 保留真實頁碼；DOCX 強制 page=None 並使用段落／表格索引）"""
    if not isinstance(raw, dict):
        raise ValueError("SourceRef 必須為 dict")
    data = strip_sensitive_fields(raw)
    mid = _clean_str(data.get("material_id"), 128)
    if not mid:
        raise ValueError("SourceRef 缺少 material_id")

    ft = _clean_str(data.get("file_type"), 16).lower()
    if ft not in VALID_SOURCE_FILE_TYPES:
        raise ValueError(f"無效的來源檔案類型：{ft!r}（僅支援 pdf / docx）")

    title = _clean_str(data.get("material_title"), 240) or "未命名教材"
    excerpt = _clean_str(data.get("excerpt"), 240)
    verified = bool(data.get("verified", False))

    if ft == "pdf":
        page = _validate_positive_int(data.get("page"), "SourceRef.page", allow_none=False)
        section_type = None
        section_index = None
    else:
        # DOCX 嚴格禁止虛構頁碼
        if data.get("page") is not None:
            raise ValueError("DOCX 來源不可設定 page 頁碼，請使用 section_type 與 section_index")
        page = None
        raw_st = _clean_str(data.get("section_type"), 24).lower() or "paragraph"
        if raw_st not in VALID_DOCX_SECTION_TYPES:
            raise ValueError(f"無效的 DOCX section_type：{raw_st!r}")
        section_type = raw_st
        section_index = _validate_positive_int(
            data.get("section_index"), "SourceRef.section_index", allow_none=False
        )

    loc_label = _clean_str(data.get("location_label"), 80) or format_source_location_label(
        file_type=ft,
        page=page,
        section_type=section_type,
        section_index=section_index,
    )
    return {
        "material_id": mid,
        "material_title": title,
        "file_type": ft,
        "page": page,
        "section_type": section_type,
        "section_index": section_index,
        "location_label": loc_label,
        "excerpt": excerpt,
        "verified": verified,
    }


def source_ref_dedup_key(ref: Dict[str, Any]) -> tuple:
    return (
        ref.get("material_id"),
        ref.get("file_type"),
        ref.get("page"),
        ref.get("section_type"),
        ref.get("section_index"),
    )


def _normalize_sources_and_status(
    raw_sources: Any,
    requested_status: Optional[str] = None,
) -> tuple:
    """正規化重點來源清單，並強制執行「無法確認來源者不得標示為 cited」規則"""
    sources: List[Dict[str, Any]] = []
    seen = set()
    if isinstance(raw_sources, list):
        for s in raw_sources:
            if not isinstance(s, dict):
                continue
            try:
                built = build_source_ref(s)
            except ValueError:
                continue
            key = source_ref_dedup_key(built)
            if key not in seen:
                seen.add(key)
                sources.append(built)

    all_verified = bool(sources) and all(bool(s.get("verified")) for s in sources)
    # 嚴格守則：僅在具有至少一筆已驗證來源時才可為 "cited"；否則強制為 "unverified"
    if all_verified and requested_status != "unverified":
        status = "cited"
    else:
        status = "unverified"
    return sources, status


def _normalize_support_type(requested: Any, citation_status: str) -> str:
    """嚴格區分教材直接支持、AI 延伸補充與無法驗證三類來源支持狀態"""
    req = _clean_str(requested, 32).lower()
    if req == "ai_extension":
        return "ai_extension"
    if citation_status == "cited":
        return "material_direct"
    return "unverified"


def _clean_str_list(raw: Any, *, max_items: int = 12, max_len: int = 320) -> List[str]:
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    seen = set()
    for item in raw:
        s = _clean_str(item, max_len)
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
            if len(out) >= max_items:
                break
    return out


def _normalize_quality_report(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    data = strip_sensitive_fields(raw)
    status = _clean_str(data.get("status"), 40) or "needs_review"
    if status not in VALID_QUALITY_STATUSES:
        status = "needs_review"
    raw_score = data.get("score", 0)
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        score = 0
    else:
        score = max(0, min(100, int(round(float(raw_score)))))
    issues: List[Dict[str, str]] = []
    for it in (data.get("issues") or []):
        if not isinstance(it, dict):
            continue
        code = _clean_str(it.get("code"), 64)
        msg = _clean_str(it.get("message"), 360)
        sev = _clean_str(it.get("severity"), 16) or "warning"
        if sev not in ("error", "warning", "info"):
            sev = "warning"
        if code or msg:
            issues.append({"code": code or "quality_issue", "severity": sev, "message": msg})
    checks = data.get("checks") if isinstance(data.get("checks"), dict) else {}
    safe_checks: Dict[str, Any] = {}
    for k, v in checks.items():
        ks = _clean_str(k, 64)
        if not ks or _is_forbidden_key(ks):
            continue
        if isinstance(v, (bool, int)):
            safe_checks[ks] = v
        elif isinstance(v, float) and not (math.isnan(v) or math.isinf(v)):
            safe_checks[ks] = round(v, 4)
        elif isinstance(v, str):
            safe_checks[ks] = _clean_str(v, 200)
        elif isinstance(v, dict):
            sub_clean: Dict[str, Any] = {}
            for sk, sv in v.items():
                sks = _clean_str(sk, 48)
                if not sks or _is_forbidden_key(sks):
                    continue
                if isinstance(sv, (bool, int)):
                    sub_clean[sks] = sv
                elif isinstance(sv, float) and not (math.isnan(sv) or math.isinf(sv)):
                    sub_clean[sks] = round(sv, 4)
                elif isinstance(sv, str):
                    sub_clean[sks] = _clean_str(sv, 280)
                elif isinstance(sv, list):
                    sub_clean[sks] = [
                        (int(x) if isinstance(x, int) and not isinstance(x, bool) else _clean_str(x, 80))
                        for x in sv[:20]
                    ]
            if sub_clean:
                safe_checks[ks] = sub_clean
    eff_vis = [
        int(p) for p in (data.get("effective_visual_pages") or [])
        if isinstance(p, int) and not isinstance(p, bool) and p >= 1
    ]
    adm_excl = [
        int(p) for p in (data.get("admin_pages_excluded") or [])
        if isinstance(p, int) and not isinstance(p, bool) and p >= 1
    ]
    return {
        "passed": bool(data.get("passed", False)),
        "status": status,
        "score": score,
        "checks": safe_checks,
        "issues": issues[:30],
        "recommendations": _clean_str_list(data.get("recommendations"), max_items=10, max_len=280),
        "effective_visual_pages": sorted(set(eff_vis)),
        "admin_pages_excluded": sorted(set(adm_excl)),
    }


# ==================== StructuredNoteContent（結構化筆記內容） ====================


def build_structured_note_content(raw: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """建立並正規化可擴充之結構化筆記內容，保留每項重點之獨立來源參照與驗證狀態（100% 相容舊版）"""
    data = strip_sensitive_fields(raw if isinstance(raw, dict) else {})

    # 1. 教材基本資訊
    mat_info: List[Dict[str, Any]] = []
    for item in (data.get("material_info") or []):
        if not isinstance(item, dict):
            continue
        mid = _clean_str(item.get("material_id"), 128)
        if not mid:
            continue
        ft = _clean_str(item.get("file_type"), 16).lower() or "pdf"
        mat_info.append({
            "material_id": mid,
            "title": _clean_str(item.get("title"), 240) or "未命名教材",
            "file_type": ft if ft in VALID_SOURCE_FILE_TYPES else "pdf",
            "subject": _clean_str(item.get("subject"), 120),
            "chapter": _clean_str(item.get("chapter"), 160),
            "page_count": _validate_positive_int(item.get("page_count"), "material_info.page_count", allow_none=True),
            "section_count": _validate_non_negative_int(item.get("section_count"), "material_info.section_count", 0),
            "covered_units_count": _validate_non_negative_int(
                item.get("covered_units_count"), "material_info.covered_units_count", 0
            ),
        })

    # 2. 章節架構（支援章節 -> 單元 -> 子概念層級）
    chapter_outline: List[Dict[str, Any]] = []
    for item in (data.get("chapter_outline") or []):
        if not isinstance(item, dict):
            continue
        heading = _clean_str(item.get("heading"), 200)
        summary = _clean_str(item.get("summary"), 700)
        if not heading and not summary:
            continue
        srcs, c_st = _normalize_sources_and_status(item.get("sources"), item.get("citation_status"))
        chapter_outline.append({
            "heading": heading or "未命名章節",
            "summary": summary,
            "unit_topics": _clean_str_list(item.get("unit_topics"), max_items=12, max_len=160),
            "sub_concepts": _clean_str_list(item.get("sub_concepts"), max_items=16, max_len=120),
            "support_type": _normalize_support_type(item.get("support_type"), c_st),
            "sources": srcs,
            "citation_status": c_st,
        })

    # 2b. 概念之間的關聯
    concept_relationships: List[Dict[str, Any]] = []
    for item in (data.get("concept_relationships") or []):
        if not isinstance(item, dict):
            continue
        fc = _clean_str(item.get("from_concept"), 140)
        tc = _clean_str(item.get("to_concept"), 140)
        rel = _clean_str(item.get("relationship"), 500)
        if not rel or (not fc and not tc):
            continue
        srcs, c_st = _normalize_sources_and_status(item.get("sources"), item.get("citation_status"))
        concept_relationships.append({
            "from_concept": fc,
            "to_concept": tc,
            "relationship": rel,
            "support_type": _normalize_support_type(item.get("support_type"), c_st),
            "sources": srcs,
            "citation_status": c_st,
        })

    # 3. 各章節重點
    section_highlights: List[Dict[str, Any]] = []
    for sec in (data.get("section_highlights") or []):
        if not isinstance(sec, dict):
            continue
        stitle = _clean_str(sec.get("section_title"), 200) or "核心重點"
        pts: List[Dict[str, Any]] = []
        for p in (sec.get("points") or []):
            if not isinstance(p, dict):
                continue
            txt = _clean_str(p.get("text"), 800)
            if not txt:
                continue
            srcs, c_st = _normalize_sources_and_status(p.get("sources"), p.get("citation_status"))
            pts.append({
                "text": txt,
                "support_type": _normalize_support_type(p.get("support_type"), c_st),
                "sources": srcs,
                "citation_status": c_st,
            })
        if pts:
            section_highlights.append({
                "section_title": stitle,
                "points": pts,
            })

    # 4. 核心概念與定義（含白話解釋、核心原理、使用情境、關聯概念、例子）
    core_concepts: List[Dict[str, Any]] = []
    for item in (data.get("core_concepts") or []):
        if not isinstance(item, dict):
            continue
        term = _clean_str(item.get("term"), 160)
        definition = _clean_str(item.get("definition"), 1000)
        if not term and not definition:
            continue
        srcs, c_st = _normalize_sources_and_status(item.get("sources"), item.get("citation_status"))
        imp = _clean_str(item.get("importance_level"), 20).lower()
        if imp not in ("core", "extended"):
            imp = "core"
        core_concepts.append({
            "term": term or "核心概念",
            "definition": definition,
            "plain_explanation": _clean_str(item.get("plain_explanation"), 800),
            "core_principle": _clean_str(item.get("core_principle"), 700),
            "usage_context": _clean_str(item.get("usage_context"), 500),
            "related_concepts": _clean_str_list(item.get("related_concepts"), max_items=8, max_len=120),
            "example": _clean_str(item.get("example"), 600),
            "importance_level": imp,
            "support_type": _normalize_support_type(item.get("support_type"), c_st),
            "sources": srcs,
            "citation_status": c_st,
        })

    # 5. 重要公式（區分類型、適用條件、使用時機、計算步驟與例題）
    important_formulas: List[Dict[str, Any]] = []
    for item in (data.get("important_formulas") or []):
        if not isinstance(item, dict):
            continue
        formula = _clean_str(item.get("formula"), 420)
        if not formula:
            continue
        srcs, c_st = _normalize_sources_and_status(item.get("sources"), item.get("citation_status"))
        ftype = _clean_str(item.get("formula_type"), 32).lower() or "general_expression"
        if ftype not in VALID_FORMULA_TYPES:
            ftype = "general_expression"
        f_status = _clean_str(item.get("formula_status"), 32).lower() or "verified"
        if f_status not in ("verified", "ai_supplement", "pending_confirmation"):
            f_status = "pending_confirmation"
        important_formulas.append({
            "name": _clean_str(item.get("name"), 180),
            "formula": formula,
            "formula_latex": _clean_str(item.get("formula_latex"), 600),
            "formula_status": f_status,
            "formula_type": ftype,
            "symbol_notes": _clean_str(item.get("symbol_notes"), 600),
            "applicability": _clean_str(item.get("applicability"), 500),
            "when_to_use": _clean_str(item.get("when_to_use"), 400),
            "calculation_steps": _clean_str_list(item.get("calculation_steps"), max_items=10, max_len=320),
            "worked_example": _clean_str(item.get("worked_example"), 700),
            "support_type": _normalize_support_type(item.get("support_type"), c_st),
            "sources": srcs,
            "citation_status": c_st,
        })

    # 5b. 變數與事件符號定義（獨立於公式，絕不與數學公式混雜）
    symbol_definitions: List[Dict[str, Any]] = []
    for item in (data.get("symbol_definitions") or []):
        if not isinstance(item, dict):
            continue
        sym = _clean_str(item.get("symbol"), 120)
        meaning = _clean_str(item.get("meaning"), 400)
        if not sym or not meaning:
            continue
        srcs, c_st = _normalize_sources_and_status(item.get("sources"), item.get("citation_status"))
        cat = _clean_str(item.get("category"), 32).lower() or "symbol"
        if cat not in ("event", "variable", "symbol", "notation"):
            cat = "symbol"
        symbol_definitions.append({
            "symbol": sym,
            "meaning": meaning,
            "category": cat,
            "sources": srcs,
            "citation_status": c_st,
        })

    # 6. 例題與應用情境（問題、相關概念、方法依據、解題步驟、計算結果、常見錯誤）
    examples: List[Dict[str, Any]] = []
    for item in (data.get("examples_and_applications") or []):
        if not isinstance(item, dict):
            continue
        title = _clean_str(item.get("title"), 200)
        desc = _clean_str(item.get("description"), 1000)
        prob = _clean_str(item.get("problem_statement"), 800)
        if not title and not desc and not prob:
            continue
        srcs, c_st = _normalize_sources_and_status(item.get("sources"), item.get("citation_status"))
        examples.append({
            "title": title or "教材範例",
            "description": desc or prob,
            "problem_statement": prob,
            "related_concepts": _clean_str_list(item.get("related_concepts"), max_items=6, max_len=120),
            "method_rationale": _clean_str(item.get("method_rationale"), 500),
            "solution_steps": _clean_str_list(item.get("solution_steps"), max_items=10, max_len=360),
            "result": _clean_str(item.get("result"), 300),
            "common_mistakes": _clean_str(item.get("common_mistakes"), 500),
            "support_type": _normalize_support_type(item.get("support_type"), c_st),
            "sources": srcs,
            "citation_status": c_st,
        })

    # 7. 容易混淆的觀念（具體 A vs B 比較、適用情境、判斷方式、例子、常見誤解）
    misconceptions: List[Dict[str, Any]] = []
    for item in (data.get("common_misconceptions") or []):
        if not isinstance(item, dict):
            continue
        ca = _clean_str(item.get("concept_a"), 140)
        cb = _clean_str(item.get("concept_b"), 140)
        misc = _clean_str(item.get("misconception"), 400) or (f"{ca} vs {cb}" if (ca and cb) else "")
        clar = _clean_str(item.get("clarification"), 800) or _clean_str(item.get("definition_difference"), 800)
        if not misc and not clar:
            continue
        srcs, c_st = _normalize_sources_and_status(item.get("sources"), item.get("citation_status"))
        misconceptions.append({
            "concept_a": ca,
            "concept_b": cb,
            "misconception": misc or "易混淆觀念",
            "clarification": clar,
            "definition_difference": _clean_str(item.get("definition_difference"), 700),
            "applicability_difference": _clean_str(item.get("applicability_difference"), 600),
            "how_to_distinguish": _clean_str(item.get("how_to_distinguish"), 600),
            "comparison_example": _clean_str(item.get("comparison_example"), 600),
            "common_mistake": _clean_str(item.get("common_mistake"), 500),
            "support_type": _normalize_support_type(item.get("support_type"), c_st),
            "sources": srcs,
            "citation_status": c_st,
        })

    # 8. 彙總所有實際已驗證來源引用 + 統計 unverified 項目數（AI 明確延伸補充不誤計為「未驗證教材聲稱」）
    all_citations: List[Dict[str, Any]] = []
    seen_cite = set()
    unverified_count = 0

    def _collect(item_dict: Dict[str, Any]) -> None:
        nonlocal unverified_count
        st_type = item_dict.get("support_type")
        if st_type != "ai_extension" and item_dict.get("citation_status") != "cited":
            unverified_count += 1
        for s in (item_dict.get("sources") or []):
            if not s.get("verified"):
                continue
            k = source_ref_dedup_key(s)
            if k not in seen_cite:
                seen_cite.add(k)
                all_citations.append(copy.deepcopy(s))

    for it in chapter_outline:
        _collect(it)
    for it in concept_relationships:
        _collect(it)
    for sec in section_highlights:
        for p in sec["points"]:
            _collect(p)
    for it in core_concepts:
        _collect(it)
    for it in important_formulas:
        _collect(it)
    for it in symbol_definitions:
        _collect(it)
    for it in examples:
        _collect(it)
    for it in misconceptions:
        _collect(it)

    # 亦可保留呼叫端額外彙總的已驗證來源（若來自同一筆記且 verified=True）
    for extra_s in (data.get("source_citations") or []):
        if not isinstance(extra_s, dict):
            continue
        try:
            built_s = build_source_ref(extra_s)
        except ValueError:
            continue
        if not built_s.get("verified"):
            continue
        k = source_ref_dedup_key(built_s)
        if k not in seen_cite:
            seen_cite.add(k)
            all_citations.append(built_s)

    # 可選共用 MKP 擴充欄位（100% 向後相容舊版筆記）
    knowledge_pack_id = _clean_str(data.get("knowledge_pack_id"), 128) or None
    document_sections: List[Dict[str, Any]] = []
    for ds in (data.get("document_sections") or []):
        if not isinstance(ds, dict):
            continue
        ds_title = _clean_str(ds.get("title"), 220)
        ds_md = _clean_str(ds.get("narrative_markdown"), 24000)
        if not (ds_title or ds_md):
            continue
        ds_srcs, ds_cst = _normalize_sources_and_status(ds.get("sources"), ds.get("citation_status"))
        document_sections.append({
            "unit_id": _clean_str(ds.get("unit_id"), 64),
            "order": _validate_non_negative_int(ds.get("order"), "document_sections.order", len(document_sections) + 1),
            "title": ds_title or "核心單元",
            "why_it_matters": _clean_str(ds.get("why_it_matters"), 600),
            "narrative_markdown": ds_md,
            "covered_pages": [
                int(p) for p in (ds.get("covered_pages") or [])
                if isinstance(p, int) and not isinstance(p, bool) and p >= 1
            ],
            "vision_warnings": _clean_str_list(ds.get("vision_warnings"), max_items=10, max_len=400),
            "sources": ds_srcs,
            "citation_status": ds_cst,
        })

    concept_comparisons: List[Dict[str, Any]] = []
    for cc in (data.get("concept_comparisons") or []):
        if not isinstance(cc, dict):
            continue
        cc_title = _clean_str(cc.get("title"), 220)
        if not cc_title:
            continue
        cc_srcs, cc_cst = _normalize_sources_and_status(cc.get("sources"), cc.get("citation_status"))
        dims = []
        for d in (cc.get("dimensions") or []):
            if isinstance(d, dict) and _clean_str(d.get("dimension"), 120):
                dims.append({
                    "dimension": _clean_str(d.get("dimension"), 120),
                    "values": [_clean_str(v, 400) for v in (d.get("values") or [])][:6],
                })
        concept_comparisons.append({
            "title": cc_title,
            "items": _clean_str_list(cc.get("items"), max_items=6, max_len=120),
            "dimensions": dims,
            "decision_rule": _clean_str(cc.get("decision_rule"), 600),
            "sources": cc_srcs,
            "citation_status": cc_cst,
        })

    vision_summary = (
        copy.deepcopy(data.get("vision_summary"))
        if isinstance(data.get("vision_summary"), dict)
        else None
    )

    visual_assets = [
        copy.deepcopy(va)
        for va in (data.get("visual_assets") or [])
        if isinstance(va, dict)
    ][:80]

    structured = {
        "knowledge_pack_id": knowledge_pack_id,
        "material_info": mat_info,
        "chapter_outline": chapter_outline,
        "concept_relationships": concept_relationships,
        "section_highlights": section_highlights,
        "document_sections": document_sections,
        "core_concepts": core_concepts,
        "important_formulas": important_formulas,
        "symbol_definitions": symbol_definitions,
        "examples_and_applications": examples,
        "concept_comparisons": concept_comparisons,
        "common_misconceptions": misconceptions,
        "vision_summary": vision_summary,
        "visual_assets": visual_assets,
        "quality_report": _normalize_quality_report(data.get("quality_report")),
        "source_citations": all_citations,
        "unverified_items_count": unverified_count,
        "markdown_snapshot": _clean_str(data.get("markdown_snapshot"), 80000),
    }
    if not structured["markdown_snapshot"]:
        structured["markdown_snapshot"] = render_structured_note_markdown(structured)
    return structured


def _format_inline_citations(
    sources: List[Dict[str, Any]],
    citation_status: str,
    support_type: str = "material_direct",
) -> str:
    if support_type == "ai_extension":
        return "（AI 延伸補充）"
    if citation_status != "cited" or not sources:
        return "（來源未確認）"
    tags: List[str] = []
    for s in sources:
        tags.append(f"{s['material_title']} {s['location_label']}")
    return f"（來源：{'；'.join(tags)}）"


def render_structured_note_markdown(
    structured: Dict[str, Any],
    *,
    title: str = "",
    generation_notice: str = "",
) -> str:
    """將結構化筆記轉為易讀且帶逐條來源引用的 Markdown 文件"""
    lines: List[str] = []
    if title:
        lines.append(f"# {title}")
        lines.append("")
    if generation_notice:
        lines.append(f"> {generation_notice}")
        lines.append("")

    mat_info = structured.get("material_info") or []
    if mat_info:
        lines.append("## 教材基本資訊")
        for m in mat_info:
            ft = str(m.get("file_type") or "").upper()
            meta_parts = [ft] if ft else []
            if m.get("subject"):
                meta_parts.append(f"科目：{m['subject']}")
            if m.get("chapter"):
                meta_parts.append(f"章節：{m['chapter']}")
            if m.get("page_count") is not None:
                meta_parts.append(f"共 {m['page_count']} 頁")
            elif m.get("section_count"):
                meta_parts.append(f"共 {m['section_count']} 區塊")
            lines.append(f"- **{m['title']}**（{' ｜ '.join(meta_parts)}）")
        lines.append("")

    outline = structured.get("chapter_outline") or []
    if outline:
        lines.append("## 章節架構")
        for idx, item in enumerate(outline, start=1):
            cite = _format_inline_citations(item.get("sources") or [], item.get("citation_status", "unverified"))
            summary_part = f"：{item['summary']}" if item.get("summary") else ""
            lines.append(f"{idx}. **{item['heading']}**{summary_part} {cite}")
        lines.append("")

    highlights = structured.get("section_highlights") or []
    if highlights:
        lines.append("## 各章節重點")
        for sec in highlights:
            lines.append(f"### {sec['section_title']}")
            for p in (sec.get("points") or []):
                cite = _format_inline_citations(p.get("sources") or [], p.get("citation_status", "unverified"))
                lines.append(f"- {p['text']} {cite}")
            lines.append("")

    concepts = structured.get("core_concepts") or []
    if concepts:
        lines.append("## 核心概念與定義")
        for c in concepts:
            cite = _format_inline_citations(
                c.get("sources") or [],
                c.get("citation_status", "unverified"),
                c.get("support_type", "material_direct"),
            )
            lines.append(f"- **{c['term']}**：{c['definition']} {cite}")
            if c.get("plain_explanation"):
                lines.append(f"  - 白話解釋：{c['plain_explanation']}")
            if c.get("core_principle"):
                lines.append(f"  - 核心原理：{c['core_principle']}")
            if c.get("usage_context"):
                lines.append(f"  - 使用情境：{c['usage_context']}")
            if c.get("related_concepts"):
                lines.append(f"  - 相關概念：{'、'.join(c['related_concepts'])}")
            if c.get("example"):
                lines.append(f"  - 實例：{c['example']}")
        lines.append("")

    rels = structured.get("concept_relationships") or []
    if rels:
        lines.append("## 概念關聯")
        for r in rels:
            cite = _format_inline_citations(
                r.get("sources") or [],
                r.get("citation_status", "unverified"),
                r.get("support_type", "material_direct"),
            )
            lines.append(f"- **{r['from_concept']} → {r['to_concept']}**：{r['relationship']} {cite}")
        lines.append("")

    formulas = structured.get("important_formulas") or []
    if formulas:
        lines.append("## 重要公式")
        for f in formulas:
            cite = _format_inline_citations(
                f.get("sources") or [],
                f.get("citation_status", "unverified"),
                f.get("support_type", "material_direct"),
            )
            lines.append(f"- `{f['formula']}` {cite}")
            if f.get("symbol_notes"):
                lines.append(f"  - 符號說明：{f['symbol_notes']}")
            if f.get("applicability"):
                lines.append(f"  - 適用條件：{f['applicability']}")
            if f.get("when_to_use"):
                lines.append(f"  - 使用時機：{f['when_to_use']}")
            if f.get("calculation_steps"):
                lines.append("  - 計算步驟：" + " → ".join(f["calculation_steps"]))
            if f.get("worked_example"):
                lines.append(f"  - 計算範例：{f['worked_example']}")
        lines.append("")

    sym_defs = structured.get("symbol_definitions") or []
    if sym_defs:
        lines.append("## 符號與事件定義")
        for sd in sym_defs:
            cite = _format_inline_citations(sd.get("sources") or [], sd.get("citation_status", "unverified"))
            lines.append(f"- `{sd['symbol']}`：{sd['meaning']} {cite}")
        lines.append("")

    examples = structured.get("examples_and_applications") or []
    if examples:
        lines.append("## 例題與應用情境")
        for ex in examples:
            cite = _format_inline_citations(
                ex.get("sources") or [],
                ex.get("citation_status", "unverified"),
                ex.get("support_type", "material_direct"),
            )
            lines.append(f"- **{ex['title']}**：{ex['description']} {cite}")
            if ex.get("method_rationale"):
                lines.append(f"  - 方法依據：{ex['method_rationale']}")
            if ex.get("solution_steps"):
                lines.append("  - 解題步驟：" + " → ".join(ex["solution_steps"]))
            if ex.get("result"):
                lines.append(f"  - 計算結果：{ex['result']}")
            if ex.get("common_mistakes"):
                lines.append(f"  - 常見錯誤：{ex['common_mistakes']}")
        lines.append("")

    miscs = structured.get("common_misconceptions") or []
    if miscs:
        lines.append("## 容易混淆的觀念")
        for mc in miscs:
            cite = _format_inline_citations(
                mc.get("sources") or [],
                mc.get("citation_status", "unverified"),
                mc.get("support_type", "material_direct"),
            )
            head = (
                f"**{mc['concept_a']} vs {mc['concept_b']}**"
                if (mc.get("concept_a") and mc.get("concept_b"))
                else f"**易混淆點**：{mc['misconception']}"
            )
            lines.append(f"- {head}：{mc['clarification']} {cite}")
            if mc.get("applicability_difference"):
                lines.append(f"  - 適用情境差異：{mc['applicability_difference']}")
            if mc.get("how_to_distinguish"):
                lines.append(f"  - 判斷方式：{mc['how_to_distinguish']}")
            if mc.get("comparison_example"):
                lines.append(f"  - 比較例子：{mc['comparison_example']}")
            if mc.get("common_mistake"):
                lines.append(f"  - 常見誤解：{mc['common_mistake']}")
        lines.append("")

    citations = structured.get("source_citations") or []
    if citations:
        lines.append("## 來源引用總表")
        for idx, s in enumerate(citations, start=1):
            ex_part = f" — 「{s['excerpt'][:80]}」" if s.get("excerpt") else ""
            lines.append(f"{idx}. {s['material_title']}（{s['location_label']}，ID: `{s['material_id']}`）{ex_part}")
        lines.append("")

    return "\n".join(lines).strip()


# ==================== StudyNote Bundle 建構與完整性驗證 ====================


def _build_ai_info(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    data = strip_sensitive_fields(raw if isinstance(raw, dict) else {})
    failed_details: List[Dict[str, Any]] = []
    for fd in (data.get("failed_batch_details") or []):
        if not isinstance(fd, dict):
            continue
        failed_details.append({
            "batch_index": _validate_positive_int(fd.get("batch_index"), "failed_batch_details.batch_index", allow_none=False),
            "unit_range": _clean_str(fd.get("unit_range"), 120),
            "error": _clean_str(fd.get("error"), 240),
        })
    checkpoints: List[Dict[str, Any]] = []
    for cp in (data.get("batch_checkpoints") or []):
        if not isinstance(cp, dict):
            continue
        b_idx = _validate_positive_int(cp.get("batch_index"), "batch_checkpoints.batch_index", allow_none=True)
        if b_idx is None:
            continue
        cp_st = _clean_str(cp.get("status"), 24) or "pending"
        if cp_st not in ("succeeded", "failed", "local_fallback", "pending"):
            cp_st = "pending"
        checkpoints.append({
            "batch_index": b_idx,
            "status": cp_st,
            "unit_ids": _clean_str_list(cp.get("unit_ids"), max_items=32, max_len=24),
            "unit_range": _clean_str(cp.get("unit_range"), 120),
            "chapter_context": _clean_str(cp.get("chapter_context"), 160),
            "retry_count": _validate_non_negative_int(cp.get("retry_count"), "batch_checkpoints.retry_count", 0),
            "error": _clean_str(cp.get("error"), 240) or None,
        })
    return {
        "ai_source": _clean_str(data.get("ai_source"), 32) or "platform",
        "provider": _clean_str(data.get("provider"), 32) or None,
        "model": _clean_str(data.get("model"), 128) or None,
        "used_cloud_ai": bool(data.get("used_cloud_ai", False)),
        "batch_count": _validate_non_negative_int(data.get("batch_count"), "ai_info.batch_count", 0),
        "successful_batches": _validate_non_negative_int(data.get("successful_batches"), "ai_info.successful_batches", 0),
        "failed_batches": _validate_non_negative_int(data.get("failed_batches"), "ai_info.failed_batches", 0),
        "total_retries": _validate_non_negative_int(data.get("total_retries"), "ai_info.total_retries", 0),
        "synthesis_used_cloud_ai": bool(data.get("synthesis_used_cloud_ai", False)),
        "synthesis_error": _clean_str(data.get("synthesis_error"), 240) or None,
        "failed_batch_details": failed_details,
        "batch_checkpoints": checkpoints,
        "knowledge_pack_id": _clean_str(data.get("knowledge_pack_id"), 128) or None,
        "mkp_cache_hit": bool(data.get("mkp_cache_hit", False)),
    }


def _build_user_edited_content(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("user_edited_content 必須為 dict 或 None")
    data = strip_sensitive_fields(raw)
    edited_struct = (
        build_structured_note_content(data["structured_content"])
        if isinstance(data.get("structured_content"), dict)
        else None
    )
    return {
        "title": _clean_str(data.get("title"), 200),
        "markdown": _clean_str(data.get("markdown"), 80000),
        "structured_content": edited_struct,
        "edit_note": _clean_str(data.get("edit_note"), 300),
        "edited_at": _clean_str(data.get("edited_at"), 64) or utc_now_iso(),
    }


def _build_pending_refresh(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("pending_refresh 必須為 dict 或 None")
    data = strip_sensitive_fields(raw)
    gen_mode = _clean_str(data.get("generation_mode"), 40) or "local_rule_fallback"
    if gen_mode not in VALID_GENERATION_MODES:
        raise ValueError(f"pending_refresh.generation_mode 無效：{gen_mode!r}")
    gen_status = _clean_str(data.get("generation_status"), 48) or "completed"
    if gen_status not in VALID_GENERATION_STATUSES:
        raise ValueError(f"pending_refresh.generation_status 無效：{gen_status!r}")
    return {
        "title": _clean_str(data.get("title"), 200),
        "generation_mode": gen_mode,
        "generation_status": gen_status,
        "fallback_reason": _clean_str(data.get("fallback_reason"), 360) or None,
        "generation_notice": _clean_str(data.get("generation_notice"), 600),
        "ai_info": _build_ai_info(data.get("ai_info")),
        "structured_content": build_structured_note_content(data.get("structured_content")),
        "generated_at": _clean_str(data.get("generated_at"), 64) or utc_now_iso(),
    }


def _build_version_entry(raw: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("version_history 項目必須為 dict")
    data = strip_sensitive_fields(raw)
    version = _validate_positive_int(data.get("version"), "version_history.version", allow_none=False)
    ctype = _clean_str(data.get("change_type"), 40) or "initial_generate"
    if ctype not in VALID_VERSION_CHANGE_TYPES:
        raise ValueError(f"無效的版本變更類型：{ctype!r}")
    gen_mode = _clean_str(data.get("generation_mode"), 40) or "local_rule_fallback"
    if gen_mode not in VALID_GENERATION_MODES:
        raise ValueError(f"無效的版本 generation_mode：{gen_mode!r}")
    gen_status = _clean_str(data.get("generation_status"), 48) or "completed"
    if gen_status not in VALID_GENERATION_STATUSES:
        raise ValueError(f"無效的版本 generation_status：{gen_status!r}")
    return {
        "version": version,
        "change_type": ctype,
        "change_summary": _clean_str(data.get("change_summary"), 300),
        "title": _clean_str(data.get("title"), 200),
        "generation_mode": gen_mode,
        "generation_status": gen_status,
        "fallback_reason": _clean_str(data.get("fallback_reason"), 360) or None,
        "generation_notice": _clean_str(data.get("generation_notice"), 600),
        "ai_info": _build_ai_info(data.get("ai_info")),
        "structured_content": build_structured_note_content(data.get("structured_content")),
        "user_edited_content": _build_user_edited_content(data.get("user_edited_content")),
        "created_at": _clean_str(data.get("created_at"), 64) or utc_now_iso(),
    }


def build_study_note_bundle(
    note_meta: Dict[str, Any],
    *,
    structured_content: Optional[Dict[str, Any]] = None,
    user_edited_content: Optional[Dict[str, Any]] = None,
    pending_refresh: Optional[Dict[str, Any]] = None,
    version_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """建構並消毒完整的 StudyNote 主檔 Bundle（供 Repository 原子持久化）"""
    if not isinstance(note_meta, dict):
        raise ValueError("note_meta 必須為 dict")
    _check_no_non_finite(note_meta, "note")
    if structured_content is not None:
        _check_no_non_finite(structured_content, "structured_content")
    if user_edited_content is not None:
        _check_no_non_finite(user_edited_content, "user_edited_content")
    if pending_refresh is not None:
        _check_no_non_finite(pending_refresh, "pending_refresh")

    meta = strip_sensitive_fields(note_meta)
    now = utc_now_iso()

    nid = _clean_str(meta.get("note_id"), 128) or new_note_id()
    if not is_valid_safe_id(nid):
        raise ValueError(f"無效或不安全的 note_id：{nid!r}")

    ws_raw = meta.get("workspace_id")
    ws_id: Optional[str] = None
    if ws_raw is not None and str(ws_raw).strip():
        ws_id = str(ws_raw).strip()
        if not is_valid_safe_id(ws_id):
            raise ValueError(f"無效或不安全的 workspace_id：{ws_id!r}")

    owner_raw = meta.get("owner_user_id")
    owner_user_id: Optional[str] = None
    if owner_raw is not None and str(owner_raw).strip():
        owner_user_id = str(owner_raw).strip()
        if not is_valid_safe_id(owner_user_id):
            raise ValueError(f"無效或不安全的 owner_user_id：{owner_user_id!r}")

    subj_id = _clean_str(meta.get("subject_id"), 128) or None
    subj_name = _clean_str(meta.get("subject_name"), 120)
    chap_id = _clean_str(meta.get("chapter_id"), 128) or None
    chap_name = _clean_str(meta.get("chapter_name"), 160)

    raw_mids = meta.get("material_ids") or []
    if not isinstance(raw_mids, list):
        raise ValueError("material_ids 必須為 list")
    material_ids: List[str] = []
    seen_mids = set()
    for m in raw_mids:
        ms = _clean_str(m, 128)
        if ms and ms not in seen_mids:
            seen_mids.add(ms)
            material_ids.append(ms)

    scope_type = _clean_str(meta.get("scope_type"), 32) or "full_material"
    if scope_type not in VALID_SCOPE_TYPES:
        raise ValueError(f"無效的 scope_type：{scope_type!r}")
    scope_label = _clean_str(meta.get("scope_label"), 240)

    page_range = None
    if isinstance(meta.get("page_range"), dict):
        pr_start = _validate_positive_int(meta["page_range"].get("start"), "page_range.start", allow_none=False)
        pr_end = _validate_positive_int(meta["page_range"].get("end"), "page_range.end", allow_none=False)
        if pr_start > pr_end:
            raise ValueError(f"page_range.start ({pr_start}) 不可大於 page_range.end ({pr_end})")
        page_range = {"start": pr_start, "end": pr_end}

    status = _clean_str(meta.get("status"), 24) or "active"
    if status not in VALID_NOTE_STATUSES:
        raise ValueError(f"無效的筆記狀態：{status!r}")

    gen_mode = _clean_str(meta.get("generation_mode"), 40) or "local_rule_fallback"
    if gen_mode not in VALID_GENERATION_MODES:
        raise ValueError(f"無效的 generation_mode：{gen_mode!r}")

    gen_status = _clean_str(meta.get("generation_status"), 48) or "completed"
    if gen_status not in VALID_GENERATION_STATUSES:
        raise ValueError(f"無效的 generation_status：{gen_status!r}")

    title = _clean_str(meta.get("title"), 200) or "未命名教材筆記"
    gen_notice = _clean_str(meta.get("generation_notice"), 600)
    current_version = _validate_positive_int(
        meta.get("current_version", 1), "current_version", allow_none=False
    )

    built_struct = build_structured_note_content(structured_content)
    built_edited = _build_user_edited_content(user_edited_content)
    built_pending = _build_pending_refresh(pending_refresh)

    built_history: List[Dict[str, Any]] = []
    if version_history is not None:
        if not isinstance(version_history, list):
            raise ValueError("version_history 必須為 list")
        for entry in version_history:
            built_history.append(_build_version_entry(entry))

    is_user_edited = bool(meta.get("is_user_edited", built_edited is not None))
    if built_edited is not None:
        is_user_edited = True
    has_pending_refresh = built_pending is not None

    note_obj = {
        "note_id": nid,
        "owner_user_id": owner_user_id,
        "workspace_id": ws_id,
        "subject_id": subj_id,
        "subject_name": subj_name,
        "chapter_id": chap_id,
        "chapter_name": chap_name,
        "material_ids": material_ids,
        "scope_type": scope_type,
        "scope_label": scope_label,
        "page_range": page_range,
        "title": title,
        "status": status,
        "generation_mode": gen_mode,
        "generation_status": gen_status,
        "fallback_reason": _clean_str(meta.get("fallback_reason"), 360) or None,
        "generation_notice": gen_notice,
        "ai_info": _build_ai_info(meta.get("ai_info")),
        "current_version": current_version,
        "is_user_edited": is_user_edited,
        "has_pending_refresh": has_pending_refresh,
        "created_at": _clean_str(meta.get("created_at"), 64) or now,
        "updated_at": _clean_str(meta.get("updated_at"), 64) or now,
        "deleted_at": _clean_str(meta.get("deleted_at"), 64) or None,
        "schema_version": STUDY_NOTE_SCHEMA_VERSION,
    }

    return {
        "schema_version": STUDY_NOTE_SCHEMA_VERSION,
        "note": note_obj,
        "structured_content": built_struct,
        "user_edited_content": built_edited,
        "pending_refresh": built_pending,
        "version_history": built_history,
    }


def validate_study_note_bundle(bundle: Any) -> Dict[str, Any]:
    """檢核 StudyNote 主檔完整性與安全邊界"""
    errors: List[str] = []
    if not isinstance(bundle, dict):
        return {"valid": False, "errors": ["筆記主檔根結構必須為 dict"]}

    note = bundle.get("note")
    if not isinstance(note, dict):
        return {"valid": False, "errors": ["筆記主檔缺少 note 物件"]}

    if not is_valid_safe_id(note.get("note_id")):
        errors.append(f"無效的 note_id：{note.get('note_id')!r}")

    ws_id = note.get("workspace_id")
    if ws_id is not None and not is_valid_safe_id(ws_id):
        errors.append(f"無效的 workspace_id：{ws_id!r}")

    owner_id = note.get("owner_user_id")
    if owner_id is not None and not is_valid_safe_id(owner_id):
        errors.append(f"無效的 owner_user_id：{owner_id!r}")

    if note.get("status") not in VALID_NOTE_STATUSES:
        errors.append(f"無效的 status：{note.get('status')!r}")

    if note.get("generation_mode") not in VALID_GENERATION_MODES:
        errors.append(f"無效的 generation_mode：{note.get('generation_mode')!r}")

    if note.get("generation_status") not in VALID_GENERATION_STATUSES:
        errors.append(f"無效的 generation_status：{note.get('generation_status')!r}")

    if not isinstance(note.get("material_ids"), list):
        errors.append("material_ids 必須為 list")

    cv = note.get("current_version")
    if isinstance(cv, bool) or not isinstance(cv, int) or cv < 1:
        errors.append(f"無效的 current_version：{cv!r}")

    if not isinstance(bundle.get("structured_content"), dict):
        errors.append("缺少有效的 structured_content")
    else:
        sc = bundle["structured_content"]
        # 驗證任何標記為 cited 的項目都必須具備 verified=True 的來源
        def _check_item(item: Dict[str, Any], label: str) -> None:
            st = item.get("citation_status")
            srcs = item.get("sources") or []
            if st == "cited":
                if not srcs or not all(isinstance(s, dict) and s.get("verified") is True for s in srcs):
                    errors.append(f"{label} 標記為 cited 但缺少已驗證來源")
            for s in srcs:
                if isinstance(s, dict) and s.get("file_type") == "docx" and s.get("page") is not None:
                    errors.append(f"{label} 的 DOCX 來源不得虛構 page 頁碼")

        for it in (sc.get("chapter_outline") or []):
            if isinstance(it, dict):
                _check_item(it, "chapter_outline")
        for sec in (sc.get("section_highlights") or []):
            if isinstance(sec, dict):
                for p in (sec.get("points") or []):
                    if isinstance(p, dict):
                        _check_item(p, "section_highlights.points")
        for it in (sc.get("core_concepts") or []):
            if isinstance(it, dict):
                _check_item(it, "core_concepts")
        for it in (sc.get("important_formulas") or []):
            if isinstance(it, dict):
                _check_item(it, "important_formulas")
        for it in (sc.get("examples_and_applications") or []):
            if isinstance(it, dict):
                _check_item(it, "examples_and_applications")
        for it in (sc.get("common_misconceptions") or []):
            if isinstance(it, dict):
                _check_item(it, "common_misconceptions")

    if not isinstance(bundle.get("version_history"), list):
        errors.append("version_history 必須為 list")

    # 遞迴確認無任何禁止敏感欄位殘留
    def _scan_forbidden(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if _is_forbidden_key(k):
                    errors.append(f"偵測到禁止落盤欄位：{path}.{k}")
                else:
                    _scan_forbidden(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _scan_forbidden(item, f"{path}[{idx}]")

    _scan_forbidden(bundle, "bundle")

    try:
        _check_no_non_finite(bundle, "bundle")
    except ValueError as exc:
        errors.append(str(exc))

    return {"valid": len(errors) == 0, "errors": errors}
