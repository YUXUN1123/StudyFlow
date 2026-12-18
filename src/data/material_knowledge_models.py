# src/data/material_knowledge_models.py
"""StudyFlow 共用 AI 深度教材理解核心 — MaterialKnowledgePack（MKP）資料模型與強制不變量驗證（Phase 2）

核心不變量（Invariants）：
1. 原始 MKP 不可變：使用者手動編輯以 StudyNote.user_edits 覆蓋層保存，絕不覆寫原始 MKP。
2. 零虛構來源：任何項目若 sources 為空或無 verified=True 來源，citation_status 強制為 'unverified'。
3. 來源性質透明：明確區分教材直接內容（material_direct）、視覺還原（material_vision_extracted）、
   AI 跨頁歸納（ai_pedagogical_synthesis），以及例題之教材原解（material_original）與 AI 補解（ai_derived_solution）。
4. 視覺狀態誠實：逐頁記錄 succeeded / failed / skipped_budget / not_needed，失敗絕不偽裝已理解。
5. 五維快取失效鍵與嚴格隔離：納入 workspace_id、owner_user_id、material_ids、scope_hash、
   material_content_fingerprint、parser_version、provider、model、prompt_version、vision_config_hash。
6. 安全過濾：嚴格清除任何 API Key、Token、Password、full_text 等敏感欄位，並拒絕 NaN / Infinity / bool-as-int。
"""

import copy
import hashlib
import json
import math
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.data.parser_service import TEXTBOOK_PARSER_VERSION
from src.data.study_note_models import (
    VALID_CITATION_STATUSES,
    VALID_FORMULA_TYPES,
    build_source_ref,
    is_valid_safe_id,
    source_ref_dedup_key,
    strip_sensitive_fields,
    utc_now_iso,
)

MKP_SCHEMA_VERSION = 1
MKP_PROMPT_VERSION = "mkp-prompt-v1.4"

VALID_MKP_GENERATION_MODES = ("cloud_ai", "cloud_ai_partial", "local_rule_fallback")
VALID_MKP_GENERATION_STATUSES = (
    "completed",
    "partial_completed",
    "local_fallback_no_key",
    "local_fallback_api_error",
    "local_fallback_config_error",
)
VALID_MKP_PROVENANCE = (
    "material_direct",
    "material_vision_extracted",
    "ai_pedagogical_synthesis",
)
VALID_FORMULA_STATUSES = (
    "verified",
    "ai_supplement",
    "pending_confirmation",
)
VALID_SOLUTION_PROVENANCE = (
    "material_original",
    "ai_derived_solution",
    "unsolved_in_material",
    "pending_confirmation",
)
VALID_VISUAL_ASSET_TYPES = (
    "pdf_original_figure",
    "pdf_original_page_render",
    "ai_generated_diagram",
)
VALID_VISUAL_RECOGNITION_STATUSES = (
    "succeeded",
    "failed",
    "skipped_budget",
    "pending_cloud_vision",
    "not_applicable",
)
VALID_QUALITY_STATUSES = ("passed", "needs_review", "limited_local_fallback")
VALID_IMPORTANCE_LEVELS = ("high", "medium", "low")


def new_pack_id() -> str:
    return f"mkp-{uuid.uuid4().hex[:16]}"


def _clean_str(val: Any, max_len: int = 800) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if max_len > 0 and len(s) > max_len:
        return s[:max_len]
    return s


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


def _sha256_canonical(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def compute_scope_hash(scope: Dict[str, Any]) -> str:
    canonical = {
        "scope_type": _clean_str(scope.get("scope_type"), 40) or "full_material",
        "chapter_id": _clean_str(scope.get("chapter_id"), 128) or None,
        "chapter_name": _clean_str(scope.get("chapter_name"), 200) or "",
        "page_start": scope.get("page_start"),
        "page_end": scope.get("page_end"),
    }
    return _sha256_canonical(canonical)


def compute_material_content_fingerprint(
    material_ids: Sequence[str],
    content_map: Dict[str, Dict[str, Any]],
) -> str:
    """依據各教材真實內容（頁碼、raw_text/text、段落索引、解析器版本）計算穩定指紋。"""
    parts: List[Dict[str, Any]] = []
    for mid in sorted(str(m).strip() for m in material_ids if str(m).strip()):
        c = content_map.get(mid) or {}
        ft = str(c.get("file_type") or "").upper()
        pv = str(c.get("parser_version") or "legacy-v1")
        if ft == "PDF" or isinstance(c.get("pages"), list):
            page_digests = []
            for p in (c.get("pages") or []):
                if not isinstance(p, dict):
                    continue
                txt = str(p.get("raw_text") if "raw_text" in p else p.get("text") or "")
                page_digests.append({
                    "page": p.get("page"),
                    "len": len(txt),
                    "h": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
                })
            parts.append({"id": mid, "ft": "PDF", "pv": pv, "pages": page_digests})
        else:
            sec_digests = []
            for s in (c.get("sections") or []):
                if not isinstance(s, dict):
                    continue
                txt = str(s.get("text") or "")
                sec_digests.append({
                    "t": s.get("type"),
                    "i": s.get("index"),
                    "h": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
                })
            parts.append({"id": mid, "ft": "DOCX", "pv": pv, "sections": sec_digests})
    return _sha256_canonical(parts)


def compute_vision_config_hash(
    *,
    max_vision_pages: int = 16,
    pinned_vision_pages: Optional[Sequence[int]] = None,
) -> str:
    pinned_sorted = sorted({
        int(p) for p in (pinned_vision_pages or [])
        if isinstance(p, int) and not isinstance(p, bool) and p >= 1
    })
    return _sha256_canonical({
        "max_vision_pages": int(max_vision_pages),
        "pinned_vision_pages": pinned_sorted,
    })


def compute_composite_cache_key(
    *,
    workspace_id: Optional[str],
    owner_user_id: str,
    material_ids: Sequence[str],
    scope_hash: str,
    material_content_fingerprint: str,
    parser_version: str,
    provider: str,
    model: str,
    prompt_version: str,
    vision_config_hash: str,
) -> str:
    """五維失效鍵＋嚴格 Workspace/User 隔離鍵。任一維度變更皆產生不同鍵值。"""
    return _sha256_canonical({
        "workspace_id": _clean_str(workspace_id, 128) or "__GLOBAL__",
        "owner_user_id": _clean_str(owner_user_id, 128) or "local_default",
        "material_ids": sorted({str(m).strip() for m in material_ids if str(m).strip()}),
        "scope_hash": _clean_str(scope_hash, 128),
        "material_content_fingerprint": _clean_str(material_content_fingerprint, 128),
        "parser_version": _clean_str(parser_version, 64),
        "provider": _clean_str(provider, 64).lower(),
        "model": _clean_str(model, 160),
        "prompt_version": _clean_str(prompt_version, 64),
        "vision_config_hash": _clean_str(vision_config_hash, 128),
    })


def _normalize_sources_and_citation_status(
    raw_sources: Any,
    requested_status: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """強制執行『無真實已驗證來源者絕不可標為 cited』不變量。"""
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

    has_verified = any(bool(s.get("verified")) for s in sources)
    req = _clean_str(requested_status, 32).lower()
    if has_verified and req != "unverified":
        return sources, "cited"
    return sources, "unverified"


def _normalize_provenance(val: Any, default: str = "material_direct") -> str:
    s = _clean_str(val, 40).lower()
    if s in VALID_MKP_PROVENANCE:
        return s
    return default


def _normalize_solution_provenance(val: Any, default: str = "material_original") -> str:
    s = _clean_str(val, 40).lower()
    if s in VALID_SOLUTION_PROVENANCE:
        return s
    return default


def _normalize_int_list(raw: Any) -> List[int]:
    out: List[int] = []
    seen = set()
    if isinstance(raw, (list, tuple)):
        for x in raw:
            if isinstance(x, int) and not isinstance(x, bool) and x >= 1 and x not in seen:
                seen.add(x)
                out.append(x)
    return out


def _normalize_str_list(raw: Any, max_len: int = 400, max_items: int = 30) -> List[str]:
    out: List[str] = []
    if isinstance(raw, list):
        for item in raw:
            s = _clean_str(item, max_len)
            if s and s not in out:
                out.append(s)
                if len(out) >= max_items:
                    break
    return out


def build_material_knowledge_pack(raw: Dict[str, Any]) -> Dict[str, Any]:
    """建構並正規化標準 MaterialKnowledgePack（強制執行全部資料正確性不變量）。"""
    if not isinstance(raw, dict):
        raise ValueError("MaterialKnowledgePack 必須為 dict")

    data = strip_sensitive_fields(copy.deepcopy(raw))
    _check_no_non_finite(data)

    pack_id = _clean_str(data.get("pack_id"), 128) or new_pack_id()
    if not is_valid_safe_id(pack_id):
        raise ValueError(f"無效的 pack_id：{pack_id!r}")

    ws_raw = data.get("workspace_id")
    workspace_id = _clean_str(ws_raw, 128) or None
    if workspace_id is not None and not is_valid_safe_id(workspace_id):
        raise ValueError(f"無效的 workspace_id：{workspace_id!r}")

    owner_user_id = _clean_str(data.get("owner_user_id"), 128) or "local_default"
    subject_id = _clean_str(data.get("subject_id"), 128) or None
    subject_name = _clean_str(data.get("subject_name"), 160) or "未分類科目"

    material_ids = [
        _clean_str(m, 128) for m in (data.get("material_ids") or [])
        if _clean_str(m, 128)
    ]
    if not material_ids:
        raise ValueError("MaterialKnowledgePack 必須至少包含一個 material_id")

    scope_in = data.get("scope") if isinstance(data.get("scope"), dict) else {}
    scope = {
        "scope_type": _clean_str(scope_in.get("scope_type"), 40) or "full_material",
        "chapter_id": _clean_str(scope_in.get("chapter_id"), 128) or None,
        "chapter_name": _clean_str(scope_in.get("chapter_name"), 200),
        "page_start": scope_in.get("page_start") if isinstance(scope_in.get("page_start"), int) and not isinstance(scope_in.get("page_start"), bool) else None,
        "page_end": scope_in.get("page_end") if isinstance(scope_in.get("page_end"), int) and not isinstance(scope_in.get("page_end"), bool) else None,
        "scope_hash": _clean_str(scope_in.get("scope_hash"), 128) or compute_scope_hash(scope_in),
    }

    gen_in = data.get("generation") if isinstance(data.get("generation"), dict) else {}
    gen_mode = _clean_str(gen_in.get("mode"), 40) or "local_rule_fallback"
    if gen_mode not in VALID_MKP_GENERATION_MODES:
        gen_mode = "local_rule_fallback"
    gen_status = _clean_str(gen_in.get("status"), 48) or "completed"
    if gen_status not in VALID_MKP_GENERATION_STATUSES:
        gen_status = "completed"

    provider = _clean_str(gen_in.get("provider"), 64).lower() or "local"
    model = _clean_str(gen_in.get("model"), 160) or "local-rules"
    now_iso = utc_now_iso()

    vis_in = gen_in.get("vision_summary") if isinstance(gen_in.get("vision_summary"), dict) else {}
    max_vp = vis_in.get("max_vision_pages", 16)
    if isinstance(max_vp, bool) or not isinstance(max_vp, int) or max_vp < 0:
        max_vp = 16
    failed_pages_norm: List[Dict[str, Any]] = []
    for fp in (vis_in.get("failed_pages") or []):
        if isinstance(fp, dict) and isinstance(fp.get("page"), int) and not isinstance(fp.get("page"), bool):
            failed_pages_norm.append({
                "page": int(fp["page"]),
                "reason": _clean_str(fp.get("reason"), 240) or "視覺解析失敗",
            })
        elif isinstance(fp, int) and not isinstance(fp, bool):
            failed_pages_norm.append({"page": int(fp), "reason": "視覺解析失敗"})

    vision_summary = {
        "max_vision_pages": max_vp,
        "pinned_vision_pages": _normalize_int_list(vis_in.get("pinned_vision_pages")),
        "succeeded_pages": _normalize_int_list(vis_in.get("succeeded_pages")),
        "failed_pages": failed_pages_norm,
        "skipped_budget_pages": _normalize_int_list(vis_in.get("skipped_budget_pages")),
        "not_needed_count": int(vis_in.get("not_needed_count", 0)) if isinstance(vis_in.get("not_needed_count"), int) and not isinstance(vis_in.get("not_needed_count"), bool) else 0,
    }

    unit_exec_norm: List[Dict[str, Any]] = []
    for ue in (gen_in.get("unit_execution_status") or []):
        if not isinstance(ue, dict):
            continue
        uid = _clean_str(ue.get("unit_id"), 64)
        if not uid:
            continue
        st = _clean_str(ue.get("status"), 32) or "completed"
        if st not in ("completed", "failed", "pending"):
            st = "failed"
        retries = ue.get("retries", 0)
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            retries = 0
        unit_exec_norm.append({
            "unit_id": uid,
            "title": _clean_str(ue.get("title"), 200),
            "status": st,
            "retries": retries,
            "error": _clean_str(ue.get("error"), 240) or None,
            "covered_pages": _normalize_int_list(ue.get("covered_pages")),
        })

    model_prof_in = gen_in.get("model_profile_used") if isinstance(gen_in.get("model_profile_used"), dict) else {}
    usage_in = gen_in.get("usage_summary") if isinstance(gen_in.get("usage_summary"), dict) else {}
    def _safe_u_int(v: Any) -> int:
        return int(v) if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0
    cost_raw = usage_in.get("estimated_cost_usd")
    cost_usd = round(float(cost_raw), 6) if isinstance(cost_raw, (int, float)) and not isinstance(cost_raw, bool) and math.isfinite(cost_raw) and cost_raw >= 0 else None

    generation = {
        "mode": gen_mode,
        "status": gen_status,
        "provider": provider,
        "model": model,
        "model_profile_used": {
            "effective_input_budget": int(model_prof_in.get("effective_input_budget", 0)) if isinstance(model_prof_in.get("effective_input_budget"), int) and not isinstance(model_prof_in.get("effective_input_budget"), bool) else 0,
            "max_output_tokens": int(model_prof_in.get("max_output_tokens", 0)) if isinstance(model_prof_in.get("max_output_tokens"), int) and not isinstance(model_prof_in.get("max_output_tokens"), bool) else 0,
            "supports_vision": bool(model_prof_in.get("supports_vision", False)),
        },
        "strategy_used": _clean_str(gen_in.get("strategy_used"), 80) or "local_rule_fallback",
        "vision_summary": vision_summary,
        "usage_summary": {
            "calls_count": _safe_u_int(usage_in.get("calls_count")),
            "prompt_token_count": _safe_u_int(usage_in.get("prompt_token_count")),
            "candidates_token_count": _safe_u_int(usage_in.get("candidates_token_count")),
            "thoughts_token_count": _safe_u_int(usage_in.get("thoughts_token_count")),
            "total_token_count": _safe_u_int(usage_in.get("total_token_count")),
            "estimated_cost_usd": cost_usd,
        },
        "unit_execution_status": unit_exec_norm,
        "error_summary": (
            {
                "exception_type": _clean_str(gen_in["error_summary"].get("exception_type"), 80),
                "http_status": (
                    int(gen_in["error_summary"]["http_status"])
                    if isinstance(gen_in["error_summary"].get("http_status"), int)
                    and not isinstance(gen_in["error_summary"].get("http_status"), bool)
                    else None
                ),
                "provider": _clean_str(gen_in["error_summary"].get("provider"), 40),
                "model": _clean_str(gen_in["error_summary"].get("model"), 80),
                "stage": _clean_str(gen_in["error_summary"].get("stage"), 32),
                "summary": _clean_str(gen_in["error_summary"].get("summary"), 300),
            }
            if isinstance(gen_in.get("error_summary"), dict)
            else None
        ),
        "created_at": _clean_str(gen_in.get("created_at"), 64) or now_iso,
        "updated_at": _clean_str(gen_in.get("updated_at"), 64) or now_iso,
    }

    ck_in = data.get("cache_keys") if isinstance(data.get("cache_keys"), dict) else {}
    parser_ver = _clean_str(ck_in.get("parser_version"), 64) or TEXTBOOK_PARSER_VERSION
    prompt_ver = _clean_str(ck_in.get("prompt_version"), 64) or MKP_PROMPT_VERSION
    mat_fp = _clean_str(ck_in.get("material_content_fingerprint"), 128) or _sha256_canonical(material_ids)
    vis_hash = _clean_str(ck_in.get("vision_config_hash"), 128) or compute_vision_config_hash(
        max_vision_pages=vision_summary["max_vision_pages"],
        pinned_vision_pages=vision_summary["pinned_vision_pages"],
    )
    comp_key = compute_composite_cache_key(
        workspace_id=workspace_id,
        owner_user_id=owner_user_id,
        material_ids=material_ids,
        scope_hash=scope["scope_hash"],
        material_content_fingerprint=mat_fp,
        parser_version=parser_ver,
        provider=provider,
        model=model,
        prompt_version=prompt_ver,
        vision_config_hash=vis_hash,
    )
    cache_keys = {
        "material_content_fingerprint": mat_fp,
        "parser_version": parser_ver,
        "provider": provider,
        "model": model,
        "prompt_version": prompt_ver,
        "vision_config_hash": vis_hash,
        "composite_cache_key": comp_key,
    }

    dm_in = data.get("document_meta") if isinstance(data.get("document_meta"), dict) else {}
    document_meta = {
        "title": _clean_str(dm_in.get("title"), 240) or f"{subject_name} 深度教材理解",
        "executive_summary": _clean_str(dm_in.get("executive_summary"), 2000),
        "learning_objectives": _normalize_str_list(dm_in.get("learning_objectives"), 300, 12),
        "prerequisites": _normalize_str_list(dm_in.get("prerequisites"), 240, 10),
    }

    # 1. Knowledge Units
    knowledge_units: List[Dict[str, Any]] = []
    for idx, ku in enumerate(data.get("knowledge_units") or [], start=1):
        if not isinstance(ku, dict):
            continue
        title = _clean_str(ku.get("title"), 220)
        if not title:
            continue
        uid = _clean_str(ku.get("unit_id"), 64) or f"ku-{idx}"
        sources, cite_status = _normalize_sources_and_citation_status(
            ku.get("sources"), ku.get("citation_status")
        )
        knowledge_units.append({
            "unit_id": uid,
            "order": idx,
            "title": title,
            "why_it_matters": _clean_str(ku.get("why_it_matters"), 600),
            "prerequisite_unit_ids": _normalize_str_list(ku.get("prerequisite_unit_ids"), 64, 10),
            "leads_to_unit_ids": _normalize_str_list(ku.get("leads_to_unit_ids"), 64, 10),
            "narrative_markdown": _clean_str(ku.get("narrative_markdown"), 24000),
            "key_points": _normalize_str_list(ku.get("key_points"), 600, 20),
            "covered_pages": _normalize_int_list(ku.get("covered_pages")),
            "vision_warnings": _normalize_str_list(ku.get("vision_warnings"), 400, 12),
            "sources": sources,
            "citation_status": cite_status,
        })

    # 2. Concepts
    concepts: List[Dict[str, Any]] = []
    for idx, c in enumerate(data.get("concepts") or [], start=1):
        if not isinstance(c, dict):
            continue
        name = _clean_str(c.get("name"), 200)
        if not name:
            continue
        sources, cite_status = _normalize_sources_and_citation_status(
            c.get("sources"), c.get("citation_status")
        )
        imp = _clean_str(c.get("importance"), 16).lower()
        if imp not in VALID_IMPORTANCE_LEVELS:
            imp = "medium"
        concepts.append({
            "concept_id": _clean_str(c.get("concept_id"), 64) or f"c-{idx:02d}",
            "unit_id": _clean_str(c.get("unit_id"), 64) or (knowledge_units[0]["unit_id"] if knowledge_units else "ku-1"),
            "name": name,
            "definition": _clean_str(c.get("definition"), 1200),
            "core_principle": _clean_str(c.get("core_principle"), 1000),
            "why_needed": _clean_str(c.get("why_needed"), 600),
            "intuitive_explanation": _clean_str(c.get("intuitive_explanation"), 800),
            "applicable_conditions": _clean_str(c.get("applicable_conditions") or c.get("when_to_use_or_recognize"), 600),
            "when_to_use_or_recognize": _clean_str(c.get("when_to_use_or_recognize") or c.get("applicable_conditions"), 600),
            "concrete_example": _clean_str(c.get("concrete_example"), 600),
            "importance": imp,
            "provenance": _normalize_provenance(c.get("provenance"), "material_direct"),
            "related_concept_ids": _normalize_str_list(c.get("related_concept_ids"), 64, 10),
            "sources": sources,
            "citation_status": cite_status,
        })

    # 3. Formulas (3-way status: verified / ai_supplement / pending_confirmation)
    formulas: List[Dict[str, Any]] = []
    for idx, f in enumerate(data.get("formulas") or [], start=1):
        if not isinstance(f, dict):
            continue
        name = _clean_str(f.get("name"), 200)
        f_latex = _clean_str(f.get("formula_latex"), 600)
        f_plain = _clean_str(f.get("formula_plain") or f.get("expression"), 600)
        if not (f_latex or f_plain):
            continue
        vars_norm: List[Dict[str, str]] = []
        for v in (f.get("variables") or []):
            if isinstance(v, dict):
                sym = _clean_str(v.get("symbol"), 64)
                meaning = _clean_str(v.get("meaning"), 300)
                if sym or meaning:
                    vars_norm.append({"symbol": sym, "meaning": meaning})
            elif isinstance(v, str) and v.strip():
                vars_norm.append({"symbol": "", "meaning": _clean_str(v, 300)})
        ft = _clean_str(f.get("formula_type"), 40).lower()
        if ft not in VALID_FORMULA_TYPES:
            ft = "general_expression"
        prov = _normalize_provenance(f.get("provenance"), "material_direct")
        sources, cite_status = _normalize_sources_and_citation_status(
            f.get("sources"), f.get("citation_status")
        )
        raw_f_status = _clean_str(f.get("formula_status"), 32).lower()
        if raw_f_status:
            f_status = raw_f_status if raw_f_status in VALID_FORMULA_STATUSES else "pending_confirmation"
        else:
            if "待確認" in f_plain:
                f_status = "pending_confirmation"
            elif prov == "ai_pedagogical_synthesis":
                f_status = "ai_supplement"
            elif cite_status == "cited":
                f_status = "verified"
            else:
                f_status = "pending_confirmation"
        # 不變量：無已驗證教材來源時，絕不可標為教材已驗證（僅能為 ai_supplement 或 pending_confirmation）
        if f_status == "verified" and cite_status != "cited":
            f_status = "ai_supplement" if prov == "ai_pedagogical_synthesis" else "pending_confirmation"

        formulas.append({
            "formula_id": _clean_str(f.get("formula_id"), 64) or f"f-{idx:02d}",
            "unit_id": _clean_str(f.get("unit_id"), 64) or (knowledge_units[0]["unit_id"] if knowledge_units else "ku-1"),
            "name": name or f"公式 {idx}",
            "formula_latex": f_latex if f_status != "pending_confirmation" else _clean_str(f.get("formula_latex"), 600),
            "formula_plain": f_plain or f_latex,
            "formula_status": f_status,
            "variables": vars_norm,
            "conditions": _clean_str(f.get("conditions") or f.get("applicable_conditions") or f.get("when_to_use"), 600),
            "when_to_use": _clean_str(f.get("when_to_use") or f.get("applicable_conditions") or f.get("conditions"), 600),
            "calculation_steps": _normalize_str_list(f.get("calculation_steps"), 300, 10),
            "common_mistakes": _clean_str(f.get("common_mistakes"), 600),
            "formula_type": ft,
            "provenance": prov,
            "sources": sources,
            "citation_status": cite_status,
        })

    # 4. Worked Examples (7-element structured teaching)
    worked_examples: List[Dict[str, Any]] = []
    for idx, ex in enumerate(data.get("worked_examples") or [], start=1):
        if not isinstance(ex, dict):
            continue
        title = _clean_str(ex.get("title"), 220)
        prob = _clean_str(ex.get("problem_statement"), 1500)
        if not (title or prob):
            continue
        steps_raw = ex.get("step_by_step_solution")
        if isinstance(steps_raw, str) and steps_raw.strip():
            steps = [s.strip() for s in steps_raw.splitlines() if s.strip()][:16]
        else:
            steps = _normalize_str_list(steps_raw, 600, 16)
        sources, cite_status = _normalize_sources_and_citation_status(
            ex.get("sources"), ex.get("citation_status")
        )
        worked_examples.append({
            "example_id": _clean_str(ex.get("example_id"), 64) or f"ex-{idx:02d}",
            "unit_id": _clean_str(ex.get("unit_id"), 64) or (knowledge_units[0]["unit_id"] if knowledge_units else "ku-1"),
            "title": title or f"範例 {idx}",
            "problem_statement": prob,
            "known_conditions": _clean_str(ex.get("known_conditions") or ex.get("given_conditions"), 600),
            "question_goal": _clean_str(ex.get("question_goal"), 360),
            "formula_or_method_choice": _clean_str(ex.get("formula_or_method_choice"), 500),
            "concept_links": _normalize_str_list(ex.get("concept_links") or ex.get("tested_concepts"), 80, 10),
            "step_by_step_solution": steps,
            "final_answer": _clean_str(ex.get("final_answer"), 400),
            "common_mistakes": _clean_str(ex.get("common_mistakes"), 500),
            "key_takeaway": _clean_str(ex.get("key_takeaway") or ex.get("common_mistakes"), 500),
            "solution_provenance": _normalize_solution_provenance(ex.get("solution_provenance"), "material_original"),
            "sources": sources,
            "citation_status": cite_status,
        })

    # 5. Comparisons
    comparisons: List[Dict[str, Any]] = []
    for idx, cmp in enumerate(data.get("comparisons") or [], start=1):
        if not isinstance(cmp, dict):
            continue
        title = _clean_str(cmp.get("title"), 220)
        items = _normalize_str_list(cmp.get("items"), 120, 6)
        dims_norm: List[Dict[str, Any]] = []
        for d in (cmp.get("dimensions") or []):
            if isinstance(d, dict):
                dim_name = _clean_str(d.get("dimension"), 120)
                vals = [_clean_str(v, 400) for v in (d.get("values") or [])]
                if dim_name and any(vals):
                    dims_norm.append({"dimension": dim_name, "values": vals})
        if not title and len(items) >= 2:
            title = " vs. ".join(items[:2])
        if not title:
            continue
        sources, cite_status = _normalize_sources_and_citation_status(
            cmp.get("sources"), cmp.get("citation_status")
        )
        comparisons.append({
            "comparison_id": _clean_str(cmp.get("comparison_id"), 64) or f"cmp-{idx:02d}",
            "title": title,
            "items": items,
            "dimensions": dims_norm,
            "decision_rule": _clean_str(cmp.get("decision_rule"), 600),
            "concrete_example": _clean_str(cmp.get("concrete_example"), 400),
            "common_mistakes": _normalize_str_list(cmp.get("common_mistakes"), 240, 6),
            "provenance": _normalize_provenance(cmp.get("provenance"), "ai_pedagogical_synthesis"),
            "sources": sources,
            "citation_status": cite_status,
        })

    # 6. Misconceptions
    misconceptions: List[Dict[str, Any]] = []
    for idx, mis in enumerate(data.get("misconceptions") or [], start=1):
        if not isinstance(mis, dict):
            continue
        trap = _clean_str(mis.get("trap") or mis.get("concept"), 300)
        if not trap:
            continue
        sources, cite_status = _normalize_sources_and_citation_status(
            mis.get("sources"), mis.get("citation_status")
        )
        misconceptions.append({
            "misconception_id": _clean_str(mis.get("misconception_id"), 64) or f"mis-{idx:02d}",
            "unit_id": _clean_str(mis.get("unit_id"), 64) or (knowledge_units[0]["unit_id"] if knowledge_units else "ku-1"),
            "trap": trap,
            "why_wrong": _clean_str(mis.get("why_wrong") or mis.get("difference"), 600),
            "how_to_avoid": _clean_str(mis.get("how_to_avoid") or mis.get("tip"), 600),
            "provenance": _normalize_provenance(mis.get("provenance"), "ai_pedagogical_synthesis"),
            "sources": sources,
            "citation_status": cite_status,
        })

    # 7. Knowledge Graph (預留 Phase 5 心智圖直接投影)
    kg_in = data.get("knowledge_graph") if isinstance(data.get("knowledge_graph"), dict) else {}
    kg_nodes = []
    for n in (kg_in.get("nodes") or []):
        if isinstance(n, dict) and _clean_str(n.get("id"), 64) and _clean_str(n.get("label"), 200):
            kg_nodes.append({
                "id": _clean_str(n["id"], 64),
                "label": _clean_str(n["label"], 200),
                "parent_id": _clean_str(n.get("parent_id"), 64) or "root",
                "kind": _clean_str(n.get("kind"), 32) or "unit",
            })
    if not kg_nodes and knowledge_units:
        for ku in knowledge_units:
            kg_nodes.append({
                "id": ku["unit_id"],
                "label": ku["title"],
                "parent_id": "root",
                "kind": "unit",
            })
    kg_edges = []
    for e in (kg_in.get("edges") or []):
        if isinstance(e, dict) and _clean_str(e.get("from"), 64) and _clean_str(e.get("to"), 64):
            kg_edges.append({
                "from": _clean_str(e["from"], 64),
                "to": _clean_str(e["to"], 64),
                "relation": _clean_str(e.get("relation"), 40) or "related_topic",
                "evidence": _clean_str(e.get("evidence"), 240),
            })
    knowledge_graph = {
        "root_title": _clean_str(kg_in.get("root_title"), 200) or document_meta["title"],
        "nodes": kg_nodes,
        "edges": kg_edges,
    }

    # 7b. Visual Assets（預留原 PDF 圖片／圖表引用、頁碼、概念關聯、辨識狀態與未來 AI 生成圖解儲存位置）
    visual_assets: List[Dict[str, Any]] = []
    for idx, va in enumerate(data.get("visual_assets") or [], start=1):
        if not isinstance(va, dict):
            continue
        asset_type = _clean_str(va.get("asset_type"), 48).lower() or "pdf_original_figure"
        if asset_type not in VALID_VISUAL_ASSET_TYPES:
            asset_type = "pdf_original_figure"
        rec_status = _clean_str(va.get("recognition_status"), 48).lower() or "pending_cloud_vision"
        if rec_status not in VALID_VISUAL_RECOGNITION_STATUSES:
            rec_status = "pending_cloud_vision"
        pg = va.get("page")
        page_num = int(pg) if isinstance(pg, int) and not isinstance(pg, bool) and pg > 0 else None
        va_srcs, va_cst = _normalize_sources_and_citation_status(va.get("sources"), va.get("citation_status"))
        visual_assets.append({
            "asset_id": _clean_str(va.get("asset_id"), 64) or f"va-{idx:02d}",
            "asset_type": asset_type,
            "material_id": _clean_str(va.get("material_id"), 128),
            "material_title": _clean_str(va.get("material_title"), 200),
            "page": page_num,
            "caption": _clean_str(va.get("caption"), 300),
            "visual_signals": _normalize_str_list(va.get("visual_signals"), 48, 8),
            "linked_unit_ids": _normalize_str_list(va.get("linked_unit_ids"), 64, 8),
            "linked_concept_names": _normalize_str_list(va.get("linked_concept_names"), 120, 12),
            "recognition_status": rec_status,
            "storage_ref": _clean_str(va.get("storage_ref"), 260) or None,
            "sources": va_srcs,
            "citation_status": va_cst,
        })

    # 8. Quality Report
    qr_in = data.get("quality_report") if isinstance(data.get("quality_report"), dict) else {}
    q_status = _clean_str(qr_in.get("status"), 40) or (
        "limited_local_fallback" if gen_mode == "local_rule_fallback" else "passed"
    )
    if q_status not in VALID_QUALITY_STATUSES:
        q_status = "needs_review"
    score_raw = qr_in.get("score", 0)
    score = int(score_raw) if isinstance(score_raw, (int, float)) and not isinstance(score_raw, bool) else 0
    score = max(0, min(100, score))

    def _ratio(val: Any) -> float:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return round(max(0.0, min(1.0, float(val))), 4)
        return 0.0

    checks_in = qr_in.get("checks") if isinstance(qr_in.get("checks"), dict) else {}
    safe_checks: Dict[str, Any] = {}
    for ck, cv in checks_in.items():
        cks = _clean_str(ck, 64)
        if not cks:
            continue
        if isinstance(cv, (bool, int)):
            safe_checks[cks] = cv
        elif isinstance(cv, float) and math.isfinite(cv):
            safe_checks[cks] = round(cv, 4)
        elif isinstance(cv, str):
            safe_checks[cks] = _clean_str(cv, 200)
        elif isinstance(cv, dict):
            sub_clean: Dict[str, Any] = {}
            for sk, sv in cv.items():
                sks = _clean_str(sk, 48)
                if not sks:
                    continue
                if isinstance(sv, (bool, int)):
                    sub_clean[sks] = sv
                elif isinstance(sv, float) and math.isfinite(sv):
                    sub_clean[sks] = round(sv, 4)
                elif isinstance(sv, str):
                    sub_clean[sks] = _clean_str(sv, 280)
                elif isinstance(sv, list):
                    sub_clean[sks] = [
                        (int(x) if isinstance(x, int) and not isinstance(x, bool) else _clean_str(x, 80))
                        for x in sv[:20]
                    ]
            if sub_clean:
                safe_checks[cks] = sub_clean

    quality_report = {
        "passed": bool(qr_in.get("passed", q_status == "passed" and gen_mode == "cloud_ai")),
        "status": q_status,
        "score": score,
        "page_coverage_ratio": _ratio(qr_in.get("page_coverage_ratio")),
        "cited_ratio": _ratio(qr_in.get("cited_ratio")),
        "unprocessed_vision_pages": _normalize_int_list(qr_in.get("unprocessed_vision_pages", vision_summary["skipped_budget_pages"])),
        "failed_vision_pages": [fp["page"] for fp in vision_summary["failed_pages"]],
        "effective_visual_pages": _normalize_int_list(qr_in.get("effective_visual_pages", [])),
        "admin_pages_excluded": _normalize_int_list(qr_in.get("admin_pages_excluded", [])),
        "checks": safe_checks,
        "issues": _normalize_str_list(qr_in.get("issues"), 360, 25),
        "recommendations": _normalize_str_list(qr_in.get("recommendations"), 300, 12),
    }

    return {
        "schema_version": MKP_SCHEMA_VERSION,
        "pack_id": pack_id,
        "workspace_id": workspace_id,
        "owner_user_id": owner_user_id,
        "subject_id": subject_id,
        "subject_name": subject_name,
        "material_ids": material_ids,
        "scope": scope,
        "cache_keys": cache_keys,
        "generation": generation,
        "document_meta": document_meta,
        "knowledge_units": knowledge_units,
        "concepts": concepts,
        "formulas": formulas,
        "symbol_definitions": [
            {
                "symbol": _clean_str(sd.get("symbol"), 120),
                "meaning": _clean_str(sd.get("meaning"), 400),
                "category": _clean_str(sd.get("category"), 32) or "symbol",
                "sources": _normalize_sources_and_citation_status(sd.get("sources"), sd.get("citation_status"))[0],
                "citation_status": _normalize_sources_and_citation_status(sd.get("sources"), sd.get("citation_status"))[1],
            }
            for sd in (data.get("symbol_definitions") or [])
            if isinstance(sd, dict) and _clean_str(sd.get("symbol"), 120) and _clean_str(sd.get("meaning"), 400)
        ][:30],
        "worked_examples": worked_examples,
        "comparisons": comparisons,
        "misconceptions": misconceptions,
        "knowledge_graph": knowledge_graph,
        "visual_assets": visual_assets[:80],
        "quality_report": quality_report,
    }


def validate_material_knowledge_pack(pack: Any) -> List[str]:
    """嚴格驗證 MaterialKnowledgePack 是否違反任何資料正確性或安全不變量。回傳錯誤訊息列表（空表示通過）。"""
    errors: List[str] = []
    if not isinstance(pack, dict):
        return ["MaterialKnowledgePack 必須為 dict"]
    try:
        _check_no_non_finite(pack)
    except ValueError as e:
        errors.append(str(e))

    pid = pack.get("pack_id")
    if not is_valid_safe_id(pid):
        errors.append(f"無效的 pack_id：{pid!r}")
    ws_id = pack.get("workspace_id")
    if ws_id is not None and not is_valid_safe_id(ws_id):
        errors.append(f"無效的 workspace_id：{ws_id!r}")
    if not isinstance(pack.get("owner_user_id"), str) or not pack["owner_user_id"].strip():
        errors.append("缺少 owner_user_id")
    if not isinstance(pack.get("material_ids"), list) or not pack["material_ids"]:
        errors.append("缺少 material_ids")

    # 檢查所有條目的『無已驗證來源不可標 cited』不變量
    for section in ("knowledge_units", "concepts", "formulas", "worked_examples", "comparisons", "misconceptions"):
        items = pack.get(section)
        if not isinstance(items, list):
            errors.append(f"{section} 必須為 list")
            continue
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"{section}[{idx}] 必須為 dict")
                continue
            status = item.get("citation_status")
            if status not in VALID_CITATION_STATUSES:
                errors.append(f"{section}[{idx}].citation_status 無效：{status!r}")
            sources = item.get("sources") or []
            has_verified = any(isinstance(s, dict) and s.get("verified") is True for s in sources)
            if status == "cited" and not has_verified:
                errors.append(f"{section}[{idx}] 無已驗證真實來源，禁止標記為 cited")
            for s_idx, s in enumerate(sources):
                if isinstance(s, dict) and s.get("file_type") == "docx" and s.get("page") is not None:
                    errors.append(f"{section}[{idx}].sources[{s_idx}] DOCX 來源禁止設定 page")

    return errors
