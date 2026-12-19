# src/data/ai_practice_models.py
"""AI 個人化練習系統共用資料模型、嚴格白名單驗證與敏感欄位防護（Step 1）

涵蓋實體：
1. TeacherStyleProfile（教師命題風格檔案與版本歷史，Step 1）
2. AIPracticeSet / AIPracticeQuestion（AI 自主生成題組與題目，Step 2 預備）
3. AIGradingResult（多題型自動批改與 needs_review 零污染守衛，Step 3 預備）

核心安全與一致性約束：
1. 嚴格欄位白名單＋遞迴敏感欄位掃描（攔截 snake_case / camelCase API Key、Token、Authorization、完整 Prompt）。
2. 嚴格數值型別檢查（拒絕 bool 被當成 int，拒絕 NaN / Infinity）。
3. 明確區分「統計上實際觀察到的結果（sample_stats）」、「AI 推論的命題風格（style_dimensions）」與「尚無法確認的命題趨勢（unconfirmed_trends）」。
4. AI 生成題目採 ai_set_<set_id>::<ai_question_id> 參照鍵，與既有 WrongQuestionService.make_question_ref 完全相容且不與考古題碰撞。
"""

import copy
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

TEACHER_STYLE_SCHEMA_VERSION = 1
AI_PRACTICE_SCHEMA_VERSION = 1

VALID_STYLE_STATUSES = ("active", "deleted")
VALID_STYLE_CONFIDENCE_LEVELS = ("insufficient", "low", "moderate", "high")
VALID_STYLE_ANALYSIS_MODES = ("llm_hybrid", "statistical_only")

VALID_AI_SOURCES = ("platform", "personal")
VALID_AI_QUESTION_TYPES = ("選擇題", "多選題", "是非題", "計算題", "簡答題", "申論題")
VALID_AI_DIFFICULTIES = ("基礎", "中等", "進階")
VALID_ANSWER_FORMATS = ("mcq_option", "multi_select", "boolean", "numeric", "symbolic", "text", "essay")
VALID_VALIDATION_STATUSES = ("verified", "flagged")
VALID_GRADING_STATUSES = ("graded", "needs_review")
VALID_GRADING_MODES = ("auto_graded", "ai_graded", "needs_review")
VALID_GRADING_VERDICTS = ("correct", "incorrect", "needs_review")
VALID_GRADING_CONFIDENCES = ("high", "medium", "low")
VALID_GRADING_METHODS = (
    "deterministic_mcq",
    "deterministic_multi_select",
    "deterministic_tf",
    "calculation_hybrid",
    "short_answer_llm",
    "essay_llm",
    "needs_review_guard",
)

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_AI_SET_PREFIX = "ai_set_"
_QUESTION_REF_SEP = "::"

# 遞迴敏感欄位與禁止保存欄位（比對前移除底線與連字號並轉小寫，涵蓋 snake_case / camelCase）
_FORBIDDEN_NORMALIZED_KEYS = frozenset({
    "apikey",
    "personalkey",
    "secret",
    "secretkey",
    "password",
    "passwd",
    "authorization",
    "bearer",
    "accesstoken",
    "refreshtoken",
    "idtoken",
    "token",
    "xapikey",
    "rawprompt",
    "fullprompt",
    "systemprompt",
    "prompttext",
})

# ==================== 白名單定義 ====================

TEACHER_STYLE_BUNDLE_ALLOWED_FIELDS = frozenset({
    "schema_version",
    "profile",
    "version_history",
})

TEACHER_STYLE_PROFILE_ALLOWED_FIELDS = frozenset({
    "profile_id",
    "subject",
    "subject_id",
    "teacher",
    "workspace_id",
    "taxonomy",
    "scope_key",
    "current_version",
    "status",
    "created_at",
    "updated_at",
    "deleted_at",
    "source_exam_ids",
    "source_exams_snapshot",
    "sample_stats",
    "confidence",
    "style_dimensions",
    "unconfirmed_trends",
    "analysis_meta",
})

TEACHER_STYLE_DIMENSIONS_ALLOWED_FIELDS = frozenset({
    "ai_semantic_available",
    "frequent_topics",
    "question_type_patterns",
    "difficulty_distribution",
    "wording_and_phrasing",
    "mcq_distractor_patterns",
    "calculation_style",
    "common_traps",
    "confusable_concepts",
    "cross_exam_trends",
    "prompt_guidance_summary",
})

TEACHER_STYLE_ANALYSIS_META_ALLOWED_FIELDS = frozenset({
    "analysis_mode",
    "ai_source",
    "provider",
    "model",
    "analyzed_question_count",
    "analyzed_at",
    "fallback_reason",
})

TEACHER_STYLE_VERSION_ENTRY_ALLOWED_FIELDS = frozenset({
    "version",
    "analyzed_at",
    "source_exam_ids",
    "added_exam_ids",
    "removed_exam_ids",
    "exam_count",
    "total_questions",
    "confidence_level",
    "analysis_mode",
    "change_summary",
    "style_summary_snapshot",
})

MATERIAL_CITATION_ALLOWED_FIELDS = frozenset({
    "material_id",
    "material_title",
    "file_type",
    "page",
    "section_index",
    "section_info",
    "excerpt",
})

GRADING_RUBRIC_ALLOWED_FIELDS = frozenset({
    "key_points",
    "common_mistakes",
    "acceptable_variants",
    "criteria",
    "max_score",
    "passing_score",
    "answer_requirements",
})

AI_PRACTICE_QUESTION_ALLOWED_FIELDS = frozenset({
    "ai_question_id",
    "set_id",
    "question_ref",
    "question_source",
    "index",
    "subject",
    "subject_id",
    "chapter_id",
    "chapter_name",
    "concept_ids",
    "taxonomy",
    "workspace_id",
    "question_type",
    "difficulty",
    "stem",
    "options",
    "tables",
    "formulas",
    "correct_answer",
    "answer_format",
    "numeric_tolerance",
    "solution_steps",
    "explanation",
    "grading_rubric",
    "concepts",
    "material_citations",
    "generation_version",
    "style_profile_id",
    "style_profile_version",
    "validation_status",
    "validation_notes",
})

AI_PRACTICE_SET_META_ALLOWED_FIELDS = frozenset({
    "set_id",
    "title",
    "subject",
    "subject_id",
    "chapter_id",
    "chapter_name",
    "concept_ids",
    "taxonomy_depth",
    "taxonomy",
    "workspace_id",
    "created_at",
    "updated_at",
    "status",
    "deleted_at",
    "generation_version",
    "user_request_config",
    "effective_config",
    "material_scope",
    "style_reference",
    "llm_meta",
    "quality_report",
})

AI_PRACTICE_SET_BUNDLE_ALLOWED_FIELDS = frozenset({
    "schema_version",
    "set_meta",
    "questions",
})

AI_GRADING_RESULT_ALLOWED_FIELDS = frozenset({
    "question_ref",
    "question_type",
    "status",
    "grading_mode",
    "grading_method",
    "verdict",
    "is_correct",
    "score",
    "max_score",
    "confidence",
    "user_answer",
    "correct_answer",
    "feedback",
    "explanation",
    "detailed_explanation",
    "solution_steps",
    "error_reason",
    "error_reasons",
    "missing_key_points",
    "grading_details",
    "rubric_breakdown",
    "strengths",
    "improvement_suggestions",
    "concepts",
    "error_concept_tags",
    "material_citations",
    "review_reason",
    "needs_review_reason",
    "counts_toward_accuracy",
    "eligible_for_wrong_book",
    "llm_meta",
    "graded_at",
})


# ==================== 通用基礎工具與安全檢查 ====================

def utc_now_iso() -> str:
    """回傳統一 UTC ISO 8601 時間字串（含微秒與 Z）"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_uuid() -> str:
    """產生新的 UUID4 識別碼"""
    return str(uuid.uuid4())


def is_strict_int(value: Any) -> bool:
    """嚴格整數判斷：排除 bool"""
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    """嚴格有限數值判斷：排除 bool、NaN、Infinity"""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    return False


def is_valid_safe_id(value: Any) -> bool:
    """驗證識別碼格式安全（禁止空值、前後空白、路徑穿越 '..' 與路徑分隔符）"""
    if not isinstance(value, str):
        return False
    if not value or value != value.strip():
        return False
    if ".." in value or "/" in value or "\\" in value or _QUESTION_REF_SEP in value:
        return False
    return bool(_SAFE_ID_PATTERN.match(value))


def normalize_scope_token(value: Any) -> str:
    """正規化科目或教師名稱作為隔離比對鍵"""
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def make_teacher_style_scope_key(
    subject: str,
    teacher: str,
    workspace_id: Optional[str] = None,
) -> str:
    """建立 (subject, teacher, workspace_id) 嚴格隔離複合鍵"""
    subj_key = normalize_scope_token(subject)
    tea_key = normalize_scope_token(teacher)
    ws_key = str(workspace_id or "").strip() if workspace_id else "__GLOBAL__"
    return f"{subj_key}||{tea_key}||{ws_key}"


def make_ai_question_ref(set_id: str, ai_question_id: str) -> str:
    """組合與 WrongQuestionService.make_question_ref 完全相容之 AI 題目全域參照鍵"""
    sid = str(set_id or "").strip()
    qid = str(ai_question_id or "").strip()
    if not is_valid_safe_id(sid):
        raise ValueError(f"無效的 set_id：{set_id!r}")
    if not is_valid_safe_id(qid):
        raise ValueError(f"無效的 ai_question_id：{ai_question_id!r}")
    return f"{_AI_SET_PREFIX}{sid}{_QUESTION_REF_SEP}{qid}"


def _normalize_key_name(key: Any) -> str:
    return re.sub(r"[_-]", "", str(key or "").strip().lower())


def find_forbidden_persistence_keys(obj: Any, path: str = "$") -> List[str]:
    """遞迴掃描任意巢狀結構，找出所有敏感或禁止落盤之欄位（API Key、Token、完整 Prompt 等）"""
    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            norm = _normalize_key_name(k)
            cur_path = f"{path}.{k}"
            if norm in _FORBIDDEN_NORMALIZED_KEYS:
                hits.append(f"禁止落盤之敏感或內部欄位：{cur_path}")
            hits.extend(find_forbidden_persistence_keys(v, cur_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_forbidden_persistence_keys(item, f"{path}[{idx}]"))
    return hits


def find_non_finite_numbers(obj: Any, path: str = "$") -> List[str]:
    """遞迴掃描任意巢狀結構，攔截 NaN / Infinity"""
    hits: List[str] = []
    if isinstance(obj, float) and not math.isfinite(obj):
        hits.append(f"數值不得為 NaN 或 Infinity：{path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(find_non_finite_numbers(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_non_finite_numbers(item, f"{path}[{idx}]"))
    return hits


# ==================== 1. TeacherStyleProfile 建構與驗證 ====================

def build_empty_style_dimensions(*, ai_semantic_available: bool = False) -> Dict[str, Any]:
    """建構預設空結構之 10 大命題風格維度（無 AI 語意分析時嚴格保持空白不捏造）"""
    return {
        "ai_semantic_available": bool(ai_semantic_available),
        "frequent_topics": [],
        "question_type_patterns": [],
        "difficulty_distribution": {
            "basic": None,
            "medium": None,
            "advanced": None,
            "notes": "" if ai_semantic_available else "尚未執行 AI 語意分析，未估計難度分布。",
        },
        "wording_and_phrasing": {
            "language_style": "",
            "common_directives": [],
            "notes": "",
        },
        "mcq_distractor_patterns": [],
        "calculation_style": [],
        "common_traps": [],
        "confusable_concepts": [],
        "cross_exam_trends": [],
        "prompt_guidance_summary": "",
    }


def build_teacher_style_bundle(
    profile: Dict[str, Any],
    version_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """依白名單建構教師命題風格 JSON 主檔結構（保留未允許欄位交由驗證器拒絕，絕不靜默吞錯）"""
    raw_p = copy.deepcopy(profile) if isinstance(profile, dict) else {}
    now = utc_now_iso()
    ws_id_raw = raw_p.get("workspace_id")
    ws_id = str(ws_id_raw).strip() if isinstance(ws_id_raw, str) and ws_id_raw.strip() else (
        None if ws_id_raw is None else ws_id_raw
    )
    subject = str(raw_p.get("subject") or "").strip()
    teacher = str(raw_p.get("teacher") or "").strip()

    built_profile = copy.deepcopy(raw_p)
    built_profile.setdefault("profile_id", new_uuid())
    built_profile["subject"] = subject
    built_profile["teacher"] = teacher
    built_profile["workspace_id"] = ws_id
    built_profile["scope_key"] = make_teacher_style_scope_key(
        subject, teacher, ws_id if isinstance(ws_id, str) else None
    )
    built_profile.setdefault("current_version", 1)
    built_profile.setdefault("status", "active")
    built_profile.setdefault("created_at", now)
    built_profile.setdefault("updated_at", built_profile["created_at"])
    built_profile.setdefault("deleted_at", None)
    built_profile.setdefault("source_exam_ids", [])
    built_profile.setdefault("source_exams_snapshot", [])
    built_profile.setdefault("sample_stats", {})
    built_profile.setdefault("confidence", {})
    built_profile.setdefault("style_dimensions", build_empty_style_dimensions(ai_semantic_available=False))
    built_profile.setdefault("unconfirmed_trends", [])
    built_profile.setdefault("analysis_meta", {})

    history = copy.deepcopy(version_history) if version_history is not None else []
    return {
        "schema_version": TEACHER_STYLE_SCHEMA_VERSION,
        "profile": built_profile,
        "version_history": history,
    }


def validate_teacher_style_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """嚴格驗證教師命題風格主檔：白名單、敏感欄位零落盤、有限數值、版本與狀態一致性"""
    errors: List[str] = []
    if not isinstance(bundle, dict):
        return {"valid": False, "errors": ["TeacherStyle bundle 必須為 dict"]}

    # 1. 遞迴安全掃描（敏感欄位與 NaN/Infinity）
    errors.extend(find_forbidden_persistence_keys(bundle))
    errors.extend(find_non_finite_numbers(bundle))

    extra_top = set(bundle.keys()) - TEACHER_STYLE_BUNDLE_ALLOWED_FIELDS
    if extra_top:
        errors.append(f"TeacherStyle bundle 包含未允許頂層欄位：{sorted(extra_top)}")

    sv = bundle.get("schema_version")
    if not is_strict_int(sv) or sv < 1:
        errors.append(f"schema_version 必須為 >= 1 的整數（不可為 bool）：{sv!r}")

    profile = bundle.get("profile")
    if not isinstance(profile, dict):
        errors.append("bundle.profile 必須為 dict")
    else:
        extra_p = set(profile.keys()) - TEACHER_STYLE_PROFILE_ALLOWED_FIELDS
        if extra_p:
            errors.append(f"profile 包含未允許欄位：{sorted(extra_p)}")

        if not is_valid_safe_id(profile.get("profile_id")):
            errors.append(f"無效或不安全的 profile_id：{profile.get('profile_id')!r}")

        if not isinstance(profile.get("subject"), str) or not profile["subject"].strip():
            errors.append("profile.subject 不得為空")

        if not isinstance(profile.get("teacher"), str) or not profile["teacher"].strip():
            errors.append("profile.teacher 不得為空")

        ws_id = profile.get("workspace_id")
        if ws_id is not None and not is_valid_safe_id(ws_id):
            errors.append(f"無效或不安全的 profile.workspace_id：{ws_id!r}")

        cur_ver = profile.get("current_version")
        if not is_strict_int(cur_ver) or cur_ver < 1:
            errors.append(f"profile.current_version 必須為 >= 1 的整數：{cur_ver!r}")

        status = profile.get("status")
        if status not in VALID_STYLE_STATUSES:
            errors.append(f"無效的 profile.status：{status!r}")
        else:
            del_at = profile.get("deleted_at")
            if status == "deleted" and (not isinstance(del_at, str) or not del_at.strip()):
                errors.append("status 為 deleted 時 deleted_at 不得為空")
            if status != "deleted" and del_at is not None:
                errors.append(f"status 為 {status} 時 deleted_at 必須為 None")

        src_ids = profile.get("source_exam_ids")
        if not isinstance(src_ids, list) or not src_ids:
            errors.append("profile.source_exam_ids 必須為非空 list")
        else:
            seen_eids = set()
            for eid in src_ids:
                if not isinstance(eid, str) or not eid.strip():
                    errors.append(f"source_exam_ids 包含無效項目：{eid!r}")
                elif eid in seen_eids:
                    errors.append(f"source_exam_ids 包含重複 ID：{eid}")
                else:
                    seen_eids.add(eid)

        if not isinstance(profile.get("source_exams_snapshot"), list):
            errors.append("profile.source_exams_snapshot 必須為 list")

        sample_stats = profile.get("sample_stats")
        if not isinstance(sample_stats, dict):
            errors.append("profile.sample_stats 必須為 dict")
        else:
            for int_field in ("exam_count", "total_questions"):
                val = sample_stats.get(int_field)
                if not is_strict_int(val) or val < 0:
                    errors.append(f"sample_stats.{int_field} 必須為 >= 0 的整數：{val!r}")

        conf = profile.get("confidence")
        if not isinstance(conf, dict):
            errors.append("profile.confidence 必須為 dict")
        else:
            if conf.get("level") not in VALID_STYLE_CONFIDENCE_LEVELS:
                errors.append(f"無效的 confidence.level：{conf.get('level')!r}")
            if not isinstance(conf.get("reason"), str) or not conf["reason"].strip():
                errors.append("confidence.reason 不得為空")
            if not isinstance(conf.get("is_sufficient_for_trend"), bool):
                errors.append("confidence.is_sufficient_for_trend 必須為 bool")

        dims = profile.get("style_dimensions")
        if not isinstance(dims, dict):
            errors.append("profile.style_dimensions 必須為 dict")
        else:
            extra_dims = set(dims.keys()) - TEACHER_STYLE_DIMENSIONS_ALLOWED_FIELDS
            if extra_dims:
                errors.append(f"style_dimensions 包含未允許欄位：{sorted(extra_dims)}")
            if not isinstance(dims.get("ai_semantic_available"), bool):
                errors.append("style_dimensions.ai_semantic_available 必須為 bool")

        unconfirmed = profile.get("unconfirmed_trends")
        if not isinstance(unconfirmed, list) or not all(isinstance(x, str) for x in unconfirmed):
            errors.append("profile.unconfirmed_trends 必須為字串 list")

        meta = profile.get("analysis_meta")
        if not isinstance(meta, dict):
            errors.append("profile.analysis_meta 必須為 dict")
        else:
            extra_meta = set(meta.keys()) - TEACHER_STYLE_ANALYSIS_META_ALLOWED_FIELDS
            if extra_meta:
                errors.append(f"analysis_meta 包含未允許欄位：{sorted(extra_meta)}")
            if meta.get("analysis_mode") not in VALID_STYLE_ANALYSIS_MODES:
                errors.append(f"無效的 analysis_meta.analysis_mode：{meta.get('analysis_mode')!r}")
            if meta.get("ai_source") is not None and meta.get("ai_source") not in VALID_AI_SOURCES:
                errors.append(f"無效的 analysis_meta.ai_source：{meta.get('ai_source')!r}")
            aqc = meta.get("analyzed_question_count")
            if not is_strict_int(aqc) or aqc < 0:
                errors.append(f"analysis_meta.analyzed_question_count 必須為 >= 0 整數：{aqc!r}")
            # 一致性檢查：statistical_only 不可宣稱 ai_semantic_available=True
            if (
                isinstance(dims, dict)
                and meta.get("analysis_mode") == "statistical_only"
                and dims.get("ai_semantic_available") is True
            ):
                errors.append("analysis_mode 為 statistical_only 時，ai_semantic_available 必須為 False")

    history = bundle.get("version_history")
    if not isinstance(history, list):
        errors.append("bundle.version_history 必須為 list")
    else:
        seen_vers = set()
        for idx, item in enumerate(history):
            if not isinstance(item, dict):
                errors.append(f"version_history[{idx}] 必須為 dict")
                continue
            extra_vh = set(item.keys()) - TEACHER_STYLE_VERSION_ENTRY_ALLOWED_FIELDS
            if extra_vh:
                errors.append(f"version_history[{idx}] 包含未允許欄位：{sorted(extra_vh)}")
            v = item.get("version")
            if not is_strict_int(v) or v < 1:
                errors.append(f"version_history[{idx}].version 必須為 >= 1 整數：{v!r}")
            elif v in seen_vers:
                errors.append(f"version_history 出現重複版本號：{v}")
            else:
                seen_vers.add(v)
            if item.get("confidence_level") not in VALID_STYLE_CONFIDENCE_LEVELS:
                errors.append(f"version_history[{idx}].confidence_level 無效")
            if item.get("analysis_mode") not in VALID_STYLE_ANALYSIS_MODES:
                errors.append(f"version_history[{idx}].analysis_mode 無效")

    return {"valid": len(errors) == 0, "errors": errors}


# ==================== 2. 共用 AI 出題與自動批改模型（供 Step 2～4 復用） ====================

def build_material_citation(data: Dict[str, Any]) -> Dict[str, Any]:
    raw = data or {}
    return {
        "material_id": str(raw.get("material_id") or "").strip(),
        "material_title": str(raw.get("material_title") or "").strip(),
        "file_type": str(raw.get("file_type") or "").strip().lower(),
        "page": raw.get("page"),
        "section_index": raw.get("section_index"),
        "section_info": str(raw.get("section_info") or "").strip(),
        "excerpt": str(raw.get("excerpt") or "").strip()[:300],
    }


def validate_material_citation(citation: Any) -> List[str]:
    errors: List[str] = []
    if not isinstance(citation, dict):
        return ["material_citation 必須為 dict"]
    extra = set(citation.keys()) - MATERIAL_CITATION_ALLOWED_FIELDS
    if extra:
        errors.append(f"material_citation 包含未允許欄位：{sorted(extra)}")
    if not is_valid_safe_id(citation.get("material_id")):
        errors.append(f"material_citation.material_id 無效：{citation.get('material_id')!r}")
    if not isinstance(citation.get("material_title"), str) or not citation["material_title"].strip():
        errors.append("material_citation.material_title 不得為空")
    page = citation.get("page")
    sec_idx = citation.get("section_index")
    if page is not None and (not is_strict_int(page) or page < 1):
        errors.append(f"material_citation.page 必須為 >= 1 整數或 None：{page!r}")
    if sec_idx is not None and (not is_strict_int(sec_idx) or sec_idx < 0):
        errors.append(f"material_citation.section_index 必須為 >= 0 整數或 None：{sec_idx!r}")
    if page is None and sec_idx is None:
        errors.append("material_citation 至少須提供 page 或 section_index")
    return errors


def build_grading_rubric(data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw = data or {}
    out: Dict[str, Any] = {
        "key_points": [str(x).strip() for x in (raw.get("key_points") or []) if str(x).strip()],
        "common_mistakes": [str(x).strip() for x in (raw.get("common_mistakes") or []) if str(x).strip()],
        "acceptable_variants": [str(x).strip() for x in (raw.get("acceptable_variants") or []) if str(x).strip()],
    }
    if isinstance(raw.get("criteria"), list) and raw.get("criteria"):
        cleaned_criteria = []
        for c in raw["criteria"]:
            if not isinstance(c, dict):
                continue
            name = str(c.get("name") or c.get("criterion") or "").strip()
            if not name:
                continue
            entry: Dict[str, Any] = {"name": name}
            if is_finite_number(c.get("max_score")) and float(c["max_score"]) > 0:
                entry["max_score"] = float(c["max_score"])
            desc = str(c.get("description") or "").strip()
            if desc:
                entry["description"] = desc
            cleaned_criteria.append(entry)
        if cleaned_criteria:
            out["criteria"] = cleaned_criteria
    if is_finite_number(raw.get("max_score")) and float(raw["max_score"]) > 0:
        out["max_score"] = float(raw["max_score"])
    if is_finite_number(raw.get("passing_score")) and float(raw["passing_score"]) >= 0:
        out["passing_score"] = float(raw["passing_score"])
    ans_req = str(raw.get("answer_requirements") or "").strip()
    if ans_req:
        out["answer_requirements"] = ans_req
    return out


def validate_grading_rubric(rubric: Any) -> List[str]:
    errors: List[str] = []
    if not isinstance(rubric, dict):
        return ["grading_rubric 必須為 dict"]
    extra = set(rubric.keys()) - GRADING_RUBRIC_ALLOWED_FIELDS
    if extra:
        errors.append(f"grading_rubric 包含未允許欄位：{sorted(extra)}")
    for field in ("key_points", "common_mistakes", "acceptable_variants"):
        val = rubric.get(field)
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            errors.append(f"grading_rubric.{field} 必須為字串 list")
    return errors


def build_ai_practice_question(data: Dict[str, Any]) -> Dict[str, Any]:
    raw = copy.deepcopy(data) if isinstance(data, dict) else {}
    set_id = str(raw.get("set_id") or "").strip()
    ai_qid = str(raw.get("ai_question_id") or new_uuid()).strip()
    q_ref = raw.get("question_ref")
    if not q_ref and is_valid_safe_id(set_id) and is_valid_safe_id(ai_qid):
        q_ref = make_ai_question_ref(set_id, ai_qid)

    out = copy.deepcopy(raw)
    out["ai_question_id"] = ai_qid
    out["set_id"] = set_id
    out["question_ref"] = q_ref or ""
    out["question_source"] = "ai_generated"
    out.setdefault("index", 1)
    out["subject"] = str(raw.get("subject") or "").strip()
    ws_raw = raw.get("workspace_id")
    out["workspace_id"] = str(ws_raw).strip() if isinstance(ws_raw, str) and ws_raw.strip() else (
        None if ws_raw is None else ws_raw
    )
    out["question_type"] = str(raw.get("question_type") or "").strip()
    out["difficulty"] = str(raw.get("difficulty") or "中等").strip()
    out["stem"] = str(raw.get("stem") or "").strip()
    out.setdefault("options", [])
    out.setdefault("tables", [])
    out.setdefault("formulas", [])
    raw_ca = raw.get("correct_answer")
    if isinstance(raw_ca, (list, tuple, set)):
        out["correct_answer"] = ", ".join(str(x).strip() for x in raw_ca if str(x).strip())
    else:
        out["correct_answer"] = str(raw_ca or "").strip()
    out["answer_format"] = str(raw.get("answer_format") or "text").strip()
    out.setdefault("numeric_tolerance", None)
    out.setdefault("solution_steps", [])
    out["explanation"] = str(raw.get("explanation") or "").strip()
    out["grading_rubric"] = (
        build_grading_rubric(raw.get("grading_rubric"))
        if isinstance(raw.get("grading_rubric"), dict)
        else raw.get("grading_rubric")
    )
    out.setdefault("concepts", [])
    out.setdefault("material_citations", [])
    out["generation_version"] = str(raw.get("generation_version") or "gen_v1").strip()
    out.setdefault("style_profile_id", None)
    out.setdefault("style_profile_version", None)
    out.setdefault("validation_status", "verified")
    out.setdefault("validation_notes", [])
    return out


def validate_ai_practice_question(question: Any) -> List[str]:
    errors: List[str] = []
    if not isinstance(question, dict):
        return ["AIPracticeQuestion 必須為 dict"]
    errors.extend(find_forbidden_persistence_keys(question))
    errors.extend(find_non_finite_numbers(question))

    extra = set(question.keys()) - AI_PRACTICE_QUESTION_ALLOWED_FIELDS
    if extra:
        errors.append(f"AIPracticeQuestion 包含未允許欄位：{sorted(extra)}")
    if not is_valid_safe_id(question.get("ai_question_id")):
        errors.append("ai_question_id 無效")
    if not is_valid_safe_id(question.get("set_id")):
        errors.append("set_id 無效")
    if question.get("question_source") != "ai_generated":
        errors.append("question_source 必須為 'ai_generated'")
    if not is_strict_int(question.get("index")) or question["index"] < 1:
        errors.append("index 必須為 >= 1 整數")
    if not isinstance(question.get("subject"), str) or not question["subject"].strip():
        errors.append("subject 不得為空")
    if question.get("question_type") not in VALID_AI_QUESTION_TYPES:
        errors.append(f"不支援的題型：{question.get('question_type')!r}")
    if question.get("difficulty") not in VALID_AI_DIFFICULTIES:
        errors.append(f"無效的難度：{question.get('difficulty')!r}")
    if not isinstance(question.get("stem"), str) or not question["stem"].strip():
        errors.append("stem 不得為空")
    if not isinstance(question.get("correct_answer"), str) or not question["correct_answer"].strip():
        errors.append("correct_answer 不得為空")
    if question.get("answer_format") not in VALID_ANSWER_FORMATS:
        errors.append(f"無效的 answer_format：{question.get('answer_format')!r}")
    tol = question.get("numeric_tolerance")
    if tol is not None and (not is_finite_number(tol) or tol < 0):
        errors.append(f"numeric_tolerance 必須為 >= 0 有限數值或 None：{tol!r}")
    if not isinstance(question.get("explanation"), str) or not question["explanation"].strip():
        errors.append("explanation 不得為空")
    if not isinstance(question.get("solution_steps"), list):
        errors.append("solution_steps 必須為 list")
    errors.extend(validate_grading_rubric(question.get("grading_rubric")))
    if not isinstance(question.get("concepts"), list) or not question["concepts"]:
        errors.append("concepts 必須為非空 list")
    cits = question.get("material_citations")
    if not isinstance(cits, list) or not cits:
        errors.append("material_citations 必須為非空 list（每題須具備教材依據）")
    else:
        for idx, c in enumerate(cits):
            for err in validate_material_citation(c):
                errors.append(f"material_citations[{idx}]: {err}")
    if question.get("validation_status") not in VALID_VALIDATION_STATUSES:
        errors.append(f"無效的 validation_status：{question.get('validation_status')!r}")
    return errors


def build_ai_practice_set_bundle(
    set_meta: Dict[str, Any],
    questions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    raw_meta = copy.deepcopy(set_meta) if isinstance(set_meta, dict) else {}
    now = utc_now_iso()
    raw_meta.setdefault("set_id", new_uuid())
    raw_meta.setdefault("created_at", now)
    raw_meta.setdefault("updated_at", raw_meta["created_at"])
    raw_meta.setdefault("status", "active")
    raw_meta.setdefault("deleted_at", None)
    raw_meta.setdefault("generation_version", "gen_v1")
    return {
        "schema_version": AI_PRACTICE_SCHEMA_VERSION,
        "set_meta": raw_meta,
        "questions": copy.deepcopy(questions) if questions is not None else [],
    }


def validate_ai_practice_set_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    errors: List[str] = []
    if not isinstance(bundle, dict):
        return {"valid": False, "errors": ["AIPracticeSet bundle 必須為 dict"]}
    errors.extend(find_forbidden_persistence_keys(bundle))
    errors.extend(find_non_finite_numbers(bundle))
    extra_top = set(bundle.keys()) - AI_PRACTICE_SET_BUNDLE_ALLOWED_FIELDS
    if extra_top:
        errors.append(f"AIPracticeSet bundle 包含未允許頂層欄位：{sorted(extra_top)}")
    if not is_strict_int(bundle.get("schema_version")) or bundle["schema_version"] < 1:
        errors.append("bundle.schema_version 無效")
    meta = bundle.get("set_meta")
    if not isinstance(meta, dict):
        errors.append("bundle.set_meta 必須為 dict")
    else:
        extra_m = set(meta.keys()) - AI_PRACTICE_SET_META_ALLOWED_FIELDS
        if extra_m:
            errors.append(f"set_meta 包含未允許欄位：{sorted(extra_m)}")
        if not is_valid_safe_id(meta.get("set_id")):
            errors.append("set_meta.set_id 無效")
    qs = bundle.get("questions")
    if not isinstance(qs, list):
        errors.append("bundle.questions 必須為 list")
    else:
        seen_qids = set()
        for idx, q in enumerate(qs):
            for err in validate_ai_practice_question(q):
                errors.append(f"questions[{idx}]: {err}")
            if isinstance(q, dict) and q.get("ai_question_id"):
                qid = q["ai_question_id"]
                if qid in seen_qids:
                    errors.append(f"questions 出現重複 ai_question_id：{qid}")
                else:
                    seen_qids.add(qid)
    return {"valid": len(errors) == 0, "errors": errors}


def build_ai_grading_result(data: Dict[str, Any]) -> Dict[str, Any]:
    """建構 AI 自動批改結果物件（向後相容既有欄位，並內建 needs_review 零污染標記）"""
    raw = copy.deepcopy(data) if isinstance(data, dict) else {}
    out = copy.deepcopy(raw)

    verdict = out.get("verdict")
    is_nr = (verdict == "needs_review") or (out.get("status") == "needs_review")

    out.setdefault("status", "needs_review" if is_nr else "graded")
    out.setdefault("graded_at", utc_now_iso())
    out.setdefault("max_score", 100.0)
    if is_nr:
        out.setdefault("score", None)
    out.setdefault("feedback", "")
    # 雙向同步 explanation / detailed_explanation
    if "explanation" in out and "detailed_explanation" not in out:
        out["detailed_explanation"] = out["explanation"]
    elif "detailed_explanation" in out and "explanation" not in out:
        out["explanation"] = out["detailed_explanation"]
    else:
        out.setdefault("explanation", "")
        out.setdefault("detailed_explanation", "")

    out.setdefault("solution_steps", [])

    # 雙向同步 error_reasons / error_reason
    if "error_reasons" in out and "error_reason" not in out:
        er_list = out["error_reasons"] if isinstance(out["error_reasons"], list) else []
        out["error_reason"] = "；".join(str(x) for x in er_list if str(x).strip())
    elif "error_reason" in out and "error_reasons" not in out:
        er_str = str(out["error_reason"] or "").strip()
        out["error_reasons"] = [er_str] if er_str else []
    else:
        out.setdefault("error_reason", "")
        out.setdefault("error_reasons", [])

    out.setdefault("missing_key_points", [])

    # 雙向同步 grading_details / rubric_breakdown
    if "grading_details" in out and "rubric_breakdown" not in out:
        out["rubric_breakdown"] = copy.deepcopy(out["grading_details"])
    elif "rubric_breakdown" in out and "grading_details" not in out:
        out["grading_details"] = copy.deepcopy(out["rubric_breakdown"])
    else:
        out.setdefault("grading_details", [])
        out.setdefault("rubric_breakdown", [])

    out.setdefault("concepts", [])

    # 雙向同步 review_reason / needs_review_reason
    if "review_reason" in out and "needs_review_reason" not in out:
        out["needs_review_reason"] = out["review_reason"]
    elif "needs_review_reason" in out and "review_reason" not in out:
        out["review_reason"] = out["needs_review_reason"]
    else:
        out.setdefault("review_reason", "")
        out.setdefault("needs_review_reason", "")

    out.setdefault("material_citations", [])
    out.setdefault("llm_meta", {})

    # 零污染守衛旗標：只有確定批改才納入統計；只有確定答錯才可進錯題與產生錯誤概念標籤
    if is_nr:
        out.setdefault("counts_toward_accuracy", False)
        out.setdefault("eligible_for_wrong_book", False)
        out.setdefault("error_concept_tags", [])
    else:
        is_corr = out.get("is_correct")
        out.setdefault("counts_toward_accuracy", isinstance(is_corr, bool))
        out.setdefault("eligible_for_wrong_book", is_corr is False)
        out.setdefault(
            "error_concept_tags",
            list(out.get("concepts") or []) if is_corr is False else [],
        )

    return out


def validate_ai_grading_result(result: Any) -> Dict[str, Any]:
    """嚴格驗證批改結果，強制執行分數界線、型別安全與 needs_review 零污染不變量"""
    errors: List[str] = []
    if not isinstance(result, dict):
        return {"valid": False, "errors": ["AIGradingResult 必須為 dict"]}
    errors.extend(find_forbidden_persistence_keys(result))
    errors.extend(find_non_finite_numbers(result))

    extra = set(result.keys()) - AI_GRADING_RESULT_ALLOWED_FIELDS
    if extra:
        errors.append(f"AIGradingResult 包含未允許欄位：{sorted(extra)}")
    if result.get("grading_mode") not in VALID_GRADING_MODES:
        errors.append(f"無效的 grading_mode：{result.get('grading_mode')!r}")
    verdict = result.get("verdict")
    if verdict not in VALID_GRADING_VERDICTS:
        errors.append(f"無效的 verdict：{verdict!r}")
    if result.get("confidence") not in VALID_GRADING_CONFIDENCES:
        errors.append(f"無效的 confidence：{result.get('confidence')!r}")

    status = result.get("status")
    if status is not None and status not in VALID_GRADING_STATUSES:
        errors.append(f"無效的 status：{status!r}")

    grading_method = result.get("grading_method")
    if grading_method is not None and grading_method not in VALID_GRADING_METHODS:
        errors.append(f"無效的 grading_method：{grading_method!r}")

    # 分數型別與範圍嚴格驗證（排除 bool、NaN、Infinity、負分與超滿分）
    max_score = result.get("max_score", 100.0)
    if not is_finite_number(max_score) or float(max_score) <= 0:
        errors.append(f"max_score 必須為 > 0 的有限數值（不可為 bool）：{max_score!r}")
        max_score_val = 100.0
    else:
        max_score_val = float(max_score)

    score = result.get("score")
    if score is not None:
        if not is_finite_number(score):
            errors.append(f"score 必須為有限數值或 None（不可為 bool）：{score!r}")
        elif float(score) < 0 or float(score) > max_score_val:
            errors.append(f"score ({score}) 超出合法範圍 [0, {max_score_val}]")

    is_correct = result.get("is_correct")
    if verdict == "correct":
        if is_correct is not True:
            errors.append("verdict 為 correct 時 is_correct 必須為 True")
        if status is not None and status != "graded":
            errors.append("verdict 為 correct 時 status 必須為 'graded'")
        if result.get("eligible_for_wrong_book") is True:
            errors.append("verdict 為 correct 時不可標記 eligible_for_wrong_book=True")
        if result.get("error_concept_tags"):
            errors.append("verdict 為 correct 時不可產生 error_concept_tags")
    elif verdict == "incorrect":
        if is_correct is not False:
            errors.append("verdict 為 incorrect 時 is_correct 必須為 False")
        if status is not None and status != "graded":
            errors.append("verdict 為 incorrect 時 status 必須為 'graded'")
    elif verdict == "needs_review":
        if is_correct is not None:
            errors.append("verdict 為 needs_review 時 is_correct 必須為 None（禁止強判對錯）")
        if result.get("grading_mode") != "needs_review":
            errors.append("verdict 為 needs_review 時 grading_mode 必須為 'needs_review'")
        if status is not None and status != "needs_review":
            errors.append("verdict 為 needs_review 時 status 必須為 'needs_review'")
        if score is not None:
            errors.append("verdict 為 needs_review 時 score 必須為 None（不得產生正式得分）")
        if result.get("counts_toward_accuracy") is True:
            errors.append("needs_review 不可計入答對率（counts_toward_accuracy 必須為 False）")
        if result.get("eligible_for_wrong_book") is True:
            errors.append("needs_review 不可視為正式錯題（eligible_for_wrong_book 必須為 False）")
        if result.get("error_concept_tags"):
            errors.append("needs_review 不可產生錯誤概念標籤（error_concept_tags 必須為空）")

    return {"valid": len(errors) == 0, "errors": errors}
