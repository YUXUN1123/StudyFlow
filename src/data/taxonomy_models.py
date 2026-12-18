# src/data/taxonomy_models.py
"""彈性科目分類系統資料模型、白名單驗證與完整性檢核（Phase B — Step B2-1）

核心實體：
1. SubjectNode（科目節點，Layer 1，可獨立存在，每個科目各自獨立選擇分類深度）
2. ChapterNode（章節／單元節點，Layer 2，可選；必屬於單一 subject_id）
3. ConceptNode（知識概念節點，Layer 3，可選；必屬於單一 subject_id，允許 chapter_id = None）
4. TaxonomyBinding（掛載於既有業務實體的輕量、可選、向後相容分類參照）
5. TaxonomySuggestion（AI 待確認分類建議實體，與已確認分類物理隔離）

設計原則：
- 預設分類深度為 simple（僅科目），絕不強迫使用者建立完整三層分類。
- 跨科目與跨 Workspace 同名節點皆透過 (workspace_id, subject_id) 嚴格隔離，絕不誤合併。
- 嚴格白名單欄位過濾、敏感欄位縱深防禦，拒絕 bool 充當 int/float，拒絕 NaN／Infinity。
- 純資料模型與驗證函式，不依賴 Gradio、LLMClient 或任何業務服務。
"""

import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

TAXONOMY_SCHEMA_VERSION = 1

GLOBAL_SCOPE_KEY = "__GLOBAL__"

VALID_TAXONOMY_DEPTHS = ("simple", "chapter", "full")
TAXONOMY_DEPTH_LABELS = {
    "simple": "簡單模式（僅科目）",
    "chapter": "章節模式（科目 → 章節）",
    "full": "完整模式（科目 → 章節 → 知識概念）",
}

VALID_NODE_STATUSES = ("active", "archived", "deleted")
VALID_NODE_SOURCES = ("user", "ai_confirmed", "material_import", "consolidation")
VALID_BINDING_STATUSES = ("confirmed", "pending_review", "unclassified")
VALID_BINDING_SOURCES = ("user", "ai_confirmed", "rule_migrated", "unclassified")
VALID_SUGGESTION_TARGET_TYPES = (
    "material",
    "exam",
    "question",
    "conversation",
    "message",
    "wrong_question",
    "ai_question",
)
VALID_SUGGESTION_STATUSES = ("pending", "accepted", "modified", "rejected", "expired")

MAX_NAME_LENGTH = 80
MAX_DESCRIPTION_LENGTH = 300
MAX_ALIASES_PER_NODE = 20
MAX_RATIONALE_LENGTH = 500
MAX_EXCERPT_LENGTH = 300

# 歷史各模組空值／佔位詞集合（小寫比對用），避免誤把系統佔位文字當成真實科目或概念
UNCLASSIFIED_PLACEHOLDER_TOKENS = frozenset({
    "未分類",
    "未分類科目",
    "未指定科目",
    "未分類考點",
    "未標註考點",
    "未標註",
    "未指定",
    "待分類",
    "待分類（未標記章節）",
    "待分類（未標記概念）",
    "一般科目",
    "自主學習",
    "跨科資料夾",
    "通用讀書安排",
    "綜合核心概念",
    "綜合重點",
    "未知",
    "n/a",
    "none",
    "null",
    "—",
    "-",
})

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TRAILING_COURSE_SEQ_PATTERN = re.compile(
    r"[\(（]\s*(?:[一二三四五六七八九十]+|\d+|[IVXivx]{1,4}|上|下)\s*[\)）]\s*$"
)

_FORBIDDEN_NORMALIZED_EXACT = frozenset({
    "apikey",
    "personalkey",
    "openaiapikey",
    "geminiapikey",
    "googleapikey",
    "anthropicapikey",
    "accesstoken",
    "refreshtoken",
    "idtoken",
    "token",
    "authtoken",
    "bearer",
    "authorization",
    "secret",
    "secretkey",
    "clientsecret",
    "privatekey",
    "password",
    "passwd",
    "fulltext",
})

_FORBIDDEN_NORMALIZED_SUBSTRINGS = (
    "apikey",
    "personalkey",
    "secret",
    "password",
    "passwd",
    "token",
    "privatekey",
    "credential",
    "fulltext",
)

SUBJECT_NODE_ALLOWED_FIELDS = frozenset({
    "subject_id",
    "workspace_id",
    "owner_user_id",
    "name",
    "canonical_key",
    "aliases",
    "taxonomy_depth",
    "description",
    "sort_order",
    "status",
    "created_at",
    "updated_at",
    "archived_at",
    "deleted_at",
    "schema_version",
})

CHAPTER_NODE_ALLOWED_FIELDS = frozenset({
    "chapter_id",
    "subject_id",
    "workspace_id",
    "name",
    "canonical_key",
    "aliases",
    "order_index",
    "description",
    "linked_material_ids",
    "source",
    "status",
    "created_at",
    "updated_at",
    "deleted_at",
})

CONCEPT_NODE_ALLOWED_FIELDS = frozenset({
    "concept_id",
    "subject_id",
    "chapter_id",
    "workspace_id",
    "name",
    "canonical_key",
    "aliases",
    "description",
    "source",
    "status",
    "created_at",
    "updated_at",
    "deleted_at",
})

SUBJECT_BUNDLE_ALLOWED_FIELDS = frozenset({
    "schema_version",
    "subject",
    "chapters",
    "concepts",
})

TAXONOMY_BINDING_ALLOWED_FIELDS = frozenset({
    "workspace_id",
    "subject_id",
    "subject_name",
    "chapter_id",
    "chapter_name",
    "concept_ids",
    "concept_names",
    "classification_status",
    "classification_source",
    "is_user_locked",
    "pending_suggestion_id",
    "updated_at",
})

TAXONOMY_SUGGESTION_ALLOWED_FIELDS = frozenset({
    "suggestion_id",
    "workspace_id",
    "target_type",
    "target_id",
    "proposed_subject_id",
    "proposed_subject_name",
    "proposed_chapters",
    "proposed_concepts",
    "overall_confidence",
    "rationale",
    "evidence_refs",
    "status",
    "provider",
    "model",
    "created_at",
    "updated_at",
    "resolved_at",
    "resolution_note",
})


# ==================== 基礎工具與安全檢核 ====================

def utc_now_iso() -> str:
    """回傳統一格式之 UTC ISO 8601 時間字串（含微秒與 Z）"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_taxonomy_id(prefix: str = "") -> str:
    """產生新的分類節點識別碼（UUID4，可選前綴如 subj-/chap-/conc-/sugg-）"""
    uid = str(uuid.uuid4())
    p = str(prefix or "").strip()
    return f"{p}-{uid}" if p else uid


def is_valid_taxonomy_id(value: Any) -> bool:
    """驗證分類實體 ID 格式安全（ASCII 英數起頭、無空白與路徑穿越字元）"""
    if not isinstance(value, str):
        return False
    if not value or value != value.strip():
        return False
    if ".." in value or "/" in value or "\\" in value:
        return False
    return bool(_SAFE_ID_PATTERN.match(value))


def is_valid_workspace_id(workspace_id: Any) -> bool:
    """與 workspace_models 對齊之 workspace_id 格式驗證"""
    return is_valid_taxonomy_id(workspace_id)


def make_scope_key(workspace_id: Optional[str] = None) -> str:
    """將 workspace_id 正規化為穩定範圍鍵（None 或空字串 -> '__GLOBAL__'）"""
    wid = str(workspace_id or "").strip()
    return wid if wid else GLOBAL_SCOPE_KEY


def normalize_display_name(value: Any) -> str:
    """正規化顯示名稱（收斂前後與多餘連續空白，保留使用者原大小寫與中英字元）"""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def normalize_canonical_key(value: Any) -> str:
    """正規化比對鍵（收斂連續空白並轉小寫 casefold，不任意截斷或子字串化）"""
    clean = normalize_display_name(value)
    if not clean:
        return ""
    return clean.casefold()


def normalize_legacy_subject_key(value: Any) -> str:
    """供舊資料相容比對使用：僅去除尾端括號學期／序號如 (一)/(1)/(上)，並收斂空白與 casefold。
    嚴禁進行任意子字串比對，避免「數學」與「離散數學」互相碰撞。
    """
    clean = normalize_display_name(value)
    if not clean:
        return ""
    stripped = _TRAILING_COURSE_SEQ_PATTERN.sub("", clean).strip()
    return re.sub(r"\s+", "", stripped).casefold()


def is_placeholder_label(value: Any) -> bool:
    """判斷字串是否屬於空值或系統佔位詞（如「未分類科目」、「待分類」）"""
    key = normalize_canonical_key(value)
    if not key:
        return True
    return key in UNCLASSIFIED_PLACEHOLDER_TOKENS


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _preserve_strict_int(raw_val: Any, default: Any = 0) -> Any:
    if raw_val is None:
        return default
    if isinstance(raw_val, bool):
        return raw_val
    if isinstance(raw_val, int):
        return raw_val
    if isinstance(raw_val, str) and re.fullmatch(r"[+-]?\d+", raw_val.strip()):
        return int(raw_val.strip())
    return raw_val


def _preserve_finite_float(raw_val: Any, round_digits: Optional[int] = 4) -> Any:
    if raw_val is None:
        return None
    if isinstance(raw_val, bool):
        return raw_val
    if isinstance(raw_val, (int, float)):
        fval = float(raw_val)
        if not math.isfinite(fval):
            return fval
        return round(fval, round_digits) if round_digits is not None else fval
    if isinstance(raw_val, str):
        try:
            fval = float(raw_val.strip())
            if not math.isfinite(fval):
                return fval
            return round(fval, round_digits) if round_digits is not None else fval
        except ValueError:
            return raw_val
    return raw_val


def _clean_opt_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _normalize_key_for_check(key: str) -> str:
    return re.sub(r"[\s_-]+", "", str(key).strip()).lower()


def _is_forbidden_key(key: str) -> bool:
    norm = _normalize_key_for_check(key)
    if norm in _FORBIDDEN_NORMALIZED_EXACT:
        return True
    return any(pat in norm for pat in _FORBIDDEN_NORMALIZED_SUBSTRINGS)


def sanitize_nested_value(value: Any) -> Any:
    """遞迴移除禁止落盤之敏感欄位（API Key / Token / Password / full_text）"""
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in value.items():
            if _is_forbidden_key(str(k)):
                continue
            cleaned[k] = sanitize_nested_value(v)
        return cleaned
    if isinstance(value, list):
        return [sanitize_nested_value(item) for item in value]
    return value


def normalize_aliases(
    raw_aliases: Any,
    *,
    exclude_name: str = "",
) -> List[str]:
    """正規化別名清單：去空白、去重（依 canonical_key）、排除與主名稱重複者"""
    if raw_aliases is None:
        return []
    if not isinstance(raw_aliases, (list, tuple, set)):
        return []
    exclude_key = normalize_canonical_key(exclude_name)
    seen: Set[str] = set()
    result: List[str] = []
    for item in raw_aliases:
        if not isinstance(item, str):
            continue
        clean = normalize_display_name(item)
        key = normalize_canonical_key(clean)
        if not key or key == exclude_key or key in seen:
            continue
        seen.add(key)
        result.append(clean)
    return result


def _normalize_id_list(raw_ids: Any) -> List[str]:
    if raw_ids is None or not isinstance(raw_ids, (list, tuple, set)):
        return []
    seen: Set[str] = set()
    out: List[str] = []
    for item in raw_ids:
        if not isinstance(item, str):
            continue
        cid = item.strip()
        if not cid or cid in seen:
            continue
        seen.add(cid)
        out.append(cid)
    return out


# ==================== 1. SubjectNode ====================

def build_subject_node(data: Dict[str, Any]) -> Dict[str, Any]:
    """依白名單建構 SubjectNode（預設 taxonomy_depth='simple'，可獨立存在）"""
    raw = data or {}
    now = utc_now_iso()
    subject_id = str(raw.get("subject_id") or new_taxonomy_id("subj")).strip()
    name = normalize_display_name(raw.get("name"))
    canonical_key = normalize_canonical_key(raw.get("canonical_key") or name)
    aliases = normalize_aliases(raw.get("aliases"), exclude_name=name)
    depth = str(raw.get("taxonomy_depth") or "simple").strip().lower()
    description = str(raw.get("description") or "").strip()
    sort_order = _preserve_strict_int(raw.get("sort_order", 0), default=0)
    status = str(raw.get("status") or "active").strip().lower()
    schema_ver = _preserve_strict_int(
        raw.get("schema_version", TAXONOMY_SCHEMA_VERSION),
        default=TAXONOMY_SCHEMA_VERSION,
    )
    created_at = str(raw.get("created_at") or now).strip()
    updated_at = str(raw.get("updated_at") or created_at).strip()

    return {
        "subject_id": subject_id,
        "workspace_id": _clean_opt_str(raw.get("workspace_id")),
        "owner_user_id": _clean_opt_str(raw.get("owner_user_id")),
        "name": name,
        "canonical_key": canonical_key,
        "aliases": aliases,
        "taxonomy_depth": depth,
        "description": description,
        "sort_order": sort_order,
        "status": status,
        "created_at": created_at,
        "updated_at": updated_at,
        "archived_at": _clean_opt_str(raw.get("archived_at")),
        "deleted_at": _clean_opt_str(raw.get("deleted_at")),
        "schema_version": schema_ver,
    }


def validate_subject_node(subj: Dict[str, Any]) -> List[str]:
    """驗證 SubjectNode 欄位、深度列舉、名稱規範與狀態一致性"""
    errors: List[str] = []
    if not isinstance(subj, dict):
        return ["SubjectNode 必須為 dict"]

    extra = set(subj.keys()) - SUBJECT_NODE_ALLOWED_FIELDS
    if extra:
        errors.append(f"SubjectNode 包含未允許欄位：{sorted(extra)}")

    if not is_valid_taxonomy_id(subj.get("subject_id")):
        errors.append(f"無效或不安全的 subject_id：{subj.get('subject_id')!r}")

    ws_id = subj.get("workspace_id")
    if ws_id is not None and not is_valid_workspace_id(ws_id):
        errors.append(f"無效或不安全的 workspace_id：{ws_id!r}")

    owner = subj.get("owner_user_id")
    if owner is not None and (not isinstance(owner, str) or not owner.strip()):
        errors.append("owner_user_id 必須為非空字串或 None")

    name = subj.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("科目名稱不得為空")
    elif len(name.strip()) > MAX_NAME_LENGTH:
        errors.append(f"科目名稱長度不得超過 {MAX_NAME_LENGTH} 字元")
    elif is_placeholder_label(name):
        errors.append(f"科目名稱不可使用系統佔位詞：{name!r}")

    ck = subj.get("canonical_key")
    if not isinstance(ck, str) or not ck.strip():
        errors.append("SubjectNode.canonical_key 不得為空")

    aliases = subj.get("aliases")
    if not isinstance(aliases, list):
        errors.append("SubjectNode.aliases 必須為 list")
    else:
        if len(aliases) > MAX_ALIASES_PER_NODE:
            errors.append(f"SubjectNode.aliases 數量不得超過 {MAX_ALIASES_PER_NODE}")
        for idx, al in enumerate(aliases):
            if not isinstance(al, str) or not al.strip():
                errors.append(f"SubjectNode.aliases[{idx}] 必須為非空字串")
            elif len(al.strip()) > MAX_NAME_LENGTH:
                errors.append(f"SubjectNode.aliases[{idx}] 長度不得超過 {MAX_NAME_LENGTH} 字元")

    if subj.get("taxonomy_depth") not in VALID_TAXONOMY_DEPTHS:
        errors.append(f"無效的 taxonomy_depth：{subj.get('taxonomy_depth')!r}")

    desc = subj.get("description", "")
    if not isinstance(desc, str):
        errors.append("SubjectNode.description 必須為字串")
    elif len(desc) > MAX_DESCRIPTION_LENGTH:
        errors.append(f"SubjectNode.description 長度不得超過 {MAX_DESCRIPTION_LENGTH} 字元")

    if not _is_strict_int(subj.get("sort_order", 0)):
        errors.append(f"SubjectNode.sort_order 必須為整數（不可為 bool）：{subj.get('sort_order')!r}")

    status = subj.get("status")
    if status not in VALID_NODE_STATUSES:
        errors.append(f"無效的 SubjectNode.status：{status!r}")
    else:
        archived_at = _clean_opt_str(subj.get("archived_at"))
        deleted_at = _clean_opt_str(subj.get("deleted_at"))
        if status == "deleted" and not deleted_at:
            errors.append("SubjectNode 狀態為 deleted 時 deleted_at 不得為空")
        if status != "deleted" and deleted_at is not None:
            errors.append(f"SubjectNode 狀態為 {status} 時 deleted_at 必須為 None")
        if status == "archived" and not archived_at:
            errors.append("SubjectNode 狀態為 archived 時 archived_at 不得為空")
        if status == "active" and archived_at is not None:
            errors.append("SubjectNode 狀態為 active 時 archived_at 必須為 None")

    sv = subj.get("schema_version")
    if not _is_strict_int(sv) or sv < 1:
        errors.append(f"SubjectNode.schema_version 必須為 >= 1 的整數：{sv!r}")

    return errors


# ==================== 2. ChapterNode ====================

def build_chapter_node(data: Dict[str, Any]) -> Dict[str, Any]:
    """依白名單建構 ChapterNode（Layer 2，必屬於單一 subject_id）"""
    raw = data or {}
    now = utc_now_iso()
    chapter_id = str(raw.get("chapter_id") or new_taxonomy_id("chap")).strip()
    subject_id = str(raw.get("subject_id") or "").strip()
    name = normalize_display_name(raw.get("name"))
    canonical_key = normalize_canonical_key(raw.get("canonical_key") or name)
    aliases = normalize_aliases(raw.get("aliases"), exclude_name=name)
    order_index = _preserve_strict_int(raw.get("order_index", 0), default=0)
    description = str(raw.get("description") or "").strip()
    linked_material_ids = _normalize_id_list(raw.get("linked_material_ids"))
    source = str(raw.get("source") or "user").strip().lower()
    status = str(raw.get("status") or "active").strip().lower()
    created_at = str(raw.get("created_at") or now).strip()
    updated_at = str(raw.get("updated_at") or created_at).strip()

    return {
        "chapter_id": chapter_id,
        "subject_id": subject_id,
        "workspace_id": _clean_opt_str(raw.get("workspace_id")),
        "name": name,
        "canonical_key": canonical_key,
        "aliases": aliases,
        "order_index": order_index,
        "description": description,
        "linked_material_ids": linked_material_ids,
        "source": source,
        "status": status,
        "created_at": created_at,
        "updated_at": updated_at,
        "deleted_at": _clean_opt_str(raw.get("deleted_at")),
    }


def validate_chapter_node(chap: Dict[str, Any]) -> List[str]:
    """驗證 ChapterNode 欄位與狀態一致性"""
    errors: List[str] = []
    if not isinstance(chap, dict):
        return ["ChapterNode 必須為 dict"]

    extra = set(chap.keys()) - CHAPTER_NODE_ALLOWED_FIELDS
    if extra:
        errors.append(f"ChapterNode 包含未允許欄位：{sorted(extra)}")

    if not is_valid_taxonomy_id(chap.get("chapter_id")):
        errors.append(f"無效或不安全的 chapter_id：{chap.get('chapter_id')!r}")
    if not is_valid_taxonomy_id(chap.get("subject_id")):
        errors.append(f"無效或不安全的 chapter.subject_id：{chap.get('subject_id')!r}")

    ws_id = chap.get("workspace_id")
    if ws_id is not None and not is_valid_workspace_id(ws_id):
        errors.append(f"無效或不安全的 chapter.workspace_id：{ws_id!r}")

    name = chap.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("章節名稱不得為空")
    elif len(name.strip()) > MAX_NAME_LENGTH:
        errors.append(f"章節名稱長度不得超過 {MAX_NAME_LENGTH} 字元")
    elif is_placeholder_label(name):
        errors.append(f"章節名稱不可使用系統佔位詞：{name!r}")

    if not isinstance(chap.get("canonical_key"), str) or not chap["canonical_key"].strip():
        errors.append("ChapterNode.canonical_key 不得為空")

    aliases = chap.get("aliases")
    if not isinstance(aliases, list):
        errors.append("ChapterNode.aliases 必須為 list")
    elif len(aliases) > MAX_ALIASES_PER_NODE:
        errors.append(f"ChapterNode.aliases 數量不得超過 {MAX_ALIASES_PER_NODE}")

    if not _is_strict_int(chap.get("order_index", 0)):
        errors.append(f"ChapterNode.order_index 必須為整數（不可為 bool）：{chap.get('order_index')!r}")

    desc = chap.get("description", "")
    if not isinstance(desc, str):
        errors.append("ChapterNode.description 必須為字串")
    elif len(desc) > MAX_DESCRIPTION_LENGTH:
        errors.append(f"ChapterNode.description 長度不得超過 {MAX_DESCRIPTION_LENGTH} 字元")

    lmids = chap.get("linked_material_ids")
    if not isinstance(lmids, list):
        errors.append("ChapterNode.linked_material_ids 必須為 list")
    else:
        for mid in lmids:
            if not is_valid_taxonomy_id(mid):
                errors.append(f"ChapterNode.linked_material_ids 包含無效 ID：{mid!r}")

    if chap.get("source") not in VALID_NODE_SOURCES:
        errors.append(f"無效的 ChapterNode.source：{chap.get('source')!r}")

    status = chap.get("status")
    if status not in VALID_NODE_STATUSES:
        errors.append(f"無效的 ChapterNode.status：{status!r}")
    else:
        deleted_at = _clean_opt_str(chap.get("deleted_at"))
        if status == "deleted" and not deleted_at:
            errors.append("ChapterNode 狀態為 deleted 時 deleted_at 不得為空")
        if status != "deleted" and deleted_at is not None:
            errors.append(f"ChapterNode 狀態為 {status} 時 deleted_at 必須為 None")

    return errors


# ==================== 3. ConceptNode ====================

def build_concept_node(data: Dict[str, Any]) -> Dict[str, Any]:
    """依白名單建構 ConceptNode（Layer 3，必屬於 subject_id，明確允許 chapter_id = None）"""
    raw = data or {}
    now = utc_now_iso()
    concept_id = str(raw.get("concept_id") or new_taxonomy_id("conc")).strip()
    subject_id = str(raw.get("subject_id") or "").strip()
    chapter_id = _clean_opt_str(raw.get("chapter_id"))
    name = normalize_display_name(raw.get("name"))
    canonical_key = normalize_canonical_key(raw.get("canonical_key") or name)
    aliases = normalize_aliases(raw.get("aliases"), exclude_name=name)
    description = str(raw.get("description") or "").strip()
    source = str(raw.get("source") or "user").strip().lower()
    status = str(raw.get("status") or "active").strip().lower()
    created_at = str(raw.get("created_at") or now).strip()
    updated_at = str(raw.get("updated_at") or created_at).strip()

    return {
        "concept_id": concept_id,
        "subject_id": subject_id,
        "chapter_id": chapter_id,
        "workspace_id": _clean_opt_str(raw.get("workspace_id")),
        "name": name,
        "canonical_key": canonical_key,
        "aliases": aliases,
        "description": description,
        "source": source,
        "status": status,
        "created_at": created_at,
        "updated_at": updated_at,
        "deleted_at": _clean_opt_str(raw.get("deleted_at")),
    }


def validate_concept_node(conc: Dict[str, Any]) -> List[str]:
    """驗證 ConceptNode 欄位（明確允許 chapter_id=None 以支援無章節直屬概念）"""
    errors: List[str] = []
    if not isinstance(conc, dict):
        return ["ConceptNode 必須為 dict"]

    extra = set(conc.keys()) - CONCEPT_NODE_ALLOWED_FIELDS
    if extra:
        errors.append(f"ConceptNode 包含未允許欄位：{sorted(extra)}")

    if not is_valid_taxonomy_id(conc.get("concept_id")):
        errors.append(f"無效或不安全的 concept_id：{conc.get('concept_id')!r}")
    if not is_valid_taxonomy_id(conc.get("subject_id")):
        errors.append(f"無效或不安全的 concept.subject_id：{conc.get('subject_id')!r}")

    chap_id = conc.get("chapter_id")
    if chap_id is not None and not is_valid_taxonomy_id(chap_id):
        errors.append(f"無效或不安全的 concept.chapter_id：{chap_id!r}")

    ws_id = conc.get("workspace_id")
    if ws_id is not None and not is_valid_workspace_id(ws_id):
        errors.append(f"無效或不安全的 concept.workspace_id：{ws_id!r}")

    name = conc.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("知識概念名稱不得為空")
    elif len(name.strip()) > MAX_NAME_LENGTH:
        errors.append(f"知識概念名稱長度不得超過 {MAX_NAME_LENGTH} 字元")
    elif is_placeholder_label(name):
        errors.append(f"知識概念名稱不可使用系統佔位詞：{name!r}")

    if not isinstance(conc.get("canonical_key"), str) or not conc["canonical_key"].strip():
        errors.append("ConceptNode.canonical_key 不得為空")

    aliases = conc.get("aliases")
    if not isinstance(aliases, list):
        errors.append("ConceptNode.aliases 必須為 list")
    elif len(aliases) > MAX_ALIASES_PER_NODE:
        errors.append(f"ConceptNode.aliases 數量不得超過 {MAX_ALIASES_PER_NODE}")

    desc = conc.get("description", "")
    if not isinstance(desc, str):
        errors.append("ConceptNode.description 必須為字串")
    elif len(desc) > MAX_DESCRIPTION_LENGTH:
        errors.append(f"ConceptNode.description 長度不得超過 {MAX_DESCRIPTION_LENGTH} 字元")

    if conc.get("source") not in VALID_NODE_SOURCES:
        errors.append(f"無效的 ConceptNode.source：{conc.get('source')!r}")

    status = conc.get("status")
    if status not in VALID_NODE_STATUSES:
        errors.append(f"無效的 ConceptNode.status：{status!r}")
    else:
        deleted_at = _clean_opt_str(conc.get("deleted_at"))
        if status == "deleted" and not deleted_at:
            errors.append("ConceptNode 狀態為 deleted 時 deleted_at 不得為空")
        if status != "deleted" and deleted_at is not None:
            errors.append(f"ConceptNode 狀態為 {status} 時 deleted_at 必須為 None")

    return errors


# ==================== 4. SubjectBundle（單科目主檔封裝） ====================

def build_subject_bundle(
    subject: Dict[str, Any],
    chapters: Optional[List[Dict[str, Any]]] = None,
    concepts: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """建構單一科目主檔封裝（內嵌該科目的可選 chapters 與 concepts）"""
    built_subj = build_subject_node(subject)
    subj_id = built_subj["subject_id"]
    ws_id = built_subj["workspace_id"]

    built_chapters: List[Any] = []
    for item in (chapters or []):
        if isinstance(item, dict):
            merged = dict(item)
            if not str(merged.get("subject_id") or "").strip():
                merged["subject_id"] = subj_id
            if "workspace_id" not in merged:
                merged["workspace_id"] = ws_id
            extra_keys = set(merged.keys()) - CHAPTER_NODE_ALLOWED_FIELDS
            built_ch = build_chapter_node(merged)
            for k in extra_keys:
                built_ch[k] = merged[k]
            built_chapters.append(built_ch)
        else:
            built_chapters.append(item)

    built_concepts: List[Any] = []
    for item in (concepts or []):
        if isinstance(item, dict):
            merged = dict(item)
            if not str(merged.get("subject_id") or "").strip():
                merged["subject_id"] = subj_id
            if "workspace_id" not in merged:
                merged["workspace_id"] = ws_id
            extra_keys = set(merged.keys()) - CONCEPT_NODE_ALLOWED_FIELDS
            built_co = build_concept_node(merged)
            for k in extra_keys:
                built_co[k] = merged[k]
            built_concepts.append(built_co)
        else:
            built_concepts.append(item)

    return {
        "schema_version": TAXONOMY_SCHEMA_VERSION,
        "subject": built_subj,
        "chapters": built_chapters,
        "concepts": built_concepts,
    }


def validate_subject_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """驗證單一科目主檔的結構、主外鍵歸屬、Workspace 一致性與同科目唯一性"""
    errors: List[str] = []
    if not isinstance(bundle, dict):
        return {"valid": False, "errors": ["SubjectBundle 必須為 dict"]}

    extra_top = set(bundle.keys()) - SUBJECT_BUNDLE_ALLOWED_FIELDS
    if extra_top:
        errors.append(f"SubjectBundle 包含未允許頂層欄位：{sorted(extra_top)}")

    sv = bundle.get("schema_version")
    if not _is_strict_int(sv) or sv < 1:
        errors.append(f"SubjectBundle.schema_version 無效：{sv!r}")

    subj = bundle.get("subject")
    if not isinstance(subj, dict):
        errors.append("SubjectBundle 缺少有效的 subject 物件")
        subj_id = ""
        ws_id = None
    else:
        errors.extend(validate_subject_node(subj))
        subj_id = str(subj.get("subject_id") or "").strip()
        ws_id = subj.get("workspace_id")

    chapters = bundle.get("chapters")
    if not isinstance(chapters, list):
        errors.append("SubjectBundle.chapters 必須為 list")
        chapters = []

    concepts = bundle.get("concepts")
    if not isinstance(concepts, list):
        errors.append("SubjectBundle.concepts 必須為 list")
        concepts = []

    chapter_ids: Set[str] = set()
    active_chapter_keys: Set[str] = set()
    for idx, ch in enumerate(chapters):
        ch_errs = validate_chapter_node(ch)
        for err in ch_errs:
            errors.append(f"chapters[{idx}]: {err}")
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("chapter_id") or "").strip()
        if cid in chapter_ids:
            errors.append(f"重複的 chapter_id：{cid}")
        elif cid:
            chapter_ids.add(cid)

        if subj_id and ch.get("subject_id") != subj_id:
            errors.append(
                f"chapters[{idx}] ({cid}) 的 subject_id ({ch.get('subject_id')}) 與主科目 ({subj_id}) 不一致"
            )
        if ch.get("workspace_id") != ws_id:
            errors.append(
                f"chapters[{idx}] ({cid}) 的 workspace_id ({ch.get('workspace_id')!r}) 與主科目 ({ws_id!r}) 不一致"
            )
        if ch.get("status") == "active":
            ck = str(ch.get("canonical_key") or "").strip()
            if ck in active_chapter_keys:
                errors.append(f"同科目出現重複的啟用章節名稱：{ch.get('name')!r}")
            elif ck:
                active_chapter_keys.add(ck)

    concept_ids: Set[str] = set()
    active_concept_keys: Set[str] = set()
    for idx, co in enumerate(concepts):
        co_errs = validate_concept_node(co)
        for err in co_errs:
            errors.append(f"concepts[{idx}]: {err}")
        if not isinstance(co, dict):
            continue
        coid = str(co.get("concept_id") or "").strip()
        if coid in concept_ids:
            errors.append(f"重複的 concept_id：{coid}")
        elif coid:
            concept_ids.add(coid)

        if subj_id and co.get("subject_id") != subj_id:
            errors.append(
                f"concepts[{idx}] ({coid}) 的 subject_id ({co.get('subject_id')}) 與主科目 ({subj_id}) 不一致"
            )
        if co.get("workspace_id") != ws_id:
            errors.append(
                f"concepts[{idx}] ({coid}) 的 workspace_id ({co.get('workspace_id')!r}) 與主科目 ({ws_id!r}) 不一致"
            )

        parent_ch = co.get("chapter_id")
        if parent_ch is not None and parent_ch not in chapter_ids:
            errors.append(
                f"concepts[{idx}] ({coid}) 參照不存在於本科目之 chapter_id：{parent_ch!r}"
            )

        if co.get("status") == "active":
            ck = str(co.get("canonical_key") or "").strip()
            if ck in active_concept_keys:
                errors.append(f"同科目出現重複的啟用概念名稱：{co.get('name')!r}")
            elif ck:
                active_concept_keys.add(ck)

    return {"valid": len(errors) == 0, "errors": errors}


# ==================== 5. TaxonomyBinding（嵌入式輕量參照） ====================

def build_taxonomy_binding(data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """建構掛載於各業務實體的輕量標準分類參照（可選、向後相容）"""
    raw = data or {}
    now = utc_now_iso()
    subject_id = _clean_opt_str(raw.get("subject_id"))
    subject_name = normalize_display_name(raw.get("subject_name"))
    chapter_id = _clean_opt_str(raw.get("chapter_id"))
    chapter_name = normalize_display_name(raw.get("chapter_name"))
    concept_ids = _normalize_id_list(raw.get("concept_ids"))

    raw_cnames = raw.get("concept_names") or []
    concept_names: List[str] = []
    if isinstance(raw_cnames, (list, tuple)):
        seen_cn: Set[str] = set()
        for item in raw_cnames:
            cn = normalize_display_name(item)
            ck = normalize_canonical_key(cn)
            if ck and ck not in seen_cn:
                seen_cn.add(ck)
                concept_names.append(cn)

    default_status = "confirmed" if (subject_id or subject_name) else "unclassified"
    status = str(raw.get("classification_status") or default_status).strip().lower()
    default_source = "user" if status == "confirmed" else "unclassified"
    source = str(raw.get("classification_source") or default_source).strip().lower()

    return {
        "workspace_id": _clean_opt_str(raw.get("workspace_id")),
        "subject_id": subject_id,
        "subject_name": subject_name,
        "chapter_id": chapter_id,
        "chapter_name": chapter_name,
        "concept_ids": concept_ids,
        "concept_names": concept_names,
        "classification_status": status,
        "classification_source": source,
        "is_user_locked": bool(raw.get("is_user_locked", False)),
        "pending_suggestion_id": _clean_opt_str(raw.get("pending_suggestion_id")),
        "updated_at": str(raw.get("updated_at") or now).strip(),
    }


def validate_taxonomy_binding(binding: Dict[str, Any]) -> List[str]:
    """驗證嵌入式 TaxonomyBinding 結構"""
    errors: List[str] = []
    if not isinstance(binding, dict):
        return ["TaxonomyBinding 必須為 dict"]

    extra = set(binding.keys()) - TAXONOMY_BINDING_ALLOWED_FIELDS
    if extra:
        errors.append(f"TaxonomyBinding 包含未允許欄位：{sorted(extra)}")

    ws_id = binding.get("workspace_id")
    if ws_id is not None and not is_valid_workspace_id(ws_id):
        errors.append(f"TaxonomyBinding.workspace_id 無效：{ws_id!r}")

    for id_field in ("subject_id", "chapter_id", "pending_suggestion_id"):
        val = binding.get(id_field)
        if val is not None and not is_valid_taxonomy_id(val):
            errors.append(f"TaxonomyBinding.{id_field} 無效：{val!r}")

    cids = binding.get("concept_ids")
    if not isinstance(cids, list):
        errors.append("TaxonomyBinding.concept_ids 必須為 list")
    else:
        for cid in cids:
            if not is_valid_taxonomy_id(cid):
                errors.append(f"TaxonomyBinding.concept_ids 包含無效 ID：{cid!r}")

    if not isinstance(binding.get("concept_names"), list):
        errors.append("TaxonomyBinding.concept_names 必須為 list")

    if binding.get("classification_status") not in VALID_BINDING_STATUSES:
        errors.append(
            f"無效的 classification_status：{binding.get('classification_status')!r}"
        )
    if binding.get("classification_source") not in VALID_BINDING_SOURCES:
        errors.append(
            f"無效的 classification_source：{binding.get('classification_source')!r}"
        )
    if not isinstance(binding.get("is_user_locked"), bool):
        errors.append("TaxonomyBinding.is_user_locked 必須為 bool")

    return errors


# ==================== 6. TaxonomySuggestion（AI 待確認建議） ====================

def build_taxonomy_suggestion(data: Dict[str, Any]) -> Dict[str, Any]:
    """建構 AI 分類建議實體（與已確認分類物理隔離，預設 status='pending'）"""
    raw = data or {}
    now = utc_now_iso()
    sugg_id = str(raw.get("suggestion_id") or new_taxonomy_id("sugg")).strip()
    target_type = str(raw.get("target_type") or "").strip().lower()
    target_id = str(raw.get("target_id") or "").strip()
    status = str(raw.get("status") or "pending").strip().lower()
    confidence = _preserve_finite_float(raw.get("overall_confidence"))
    rationale = str(raw.get("rationale") or "").strip()[:MAX_RATIONALE_LENGTH]
    created_at = str(raw.get("created_at") or now).strip()
    updated_at = str(raw.get("updated_at") or created_at).strip()

    raw_chapters = raw.get("proposed_chapters") or []
    proposed_chapters = sanitize_nested_value(raw_chapters) if isinstance(raw_chapters, list) else raw_chapters

    raw_concepts = raw.get("proposed_concepts") or []
    proposed_concepts = sanitize_nested_value(raw_concepts) if isinstance(raw_concepts, list) else raw_concepts

    raw_ev = raw.get("evidence_refs") or []
    evidence_refs = sanitize_nested_value(raw_ev) if isinstance(raw_ev, list) else raw_ev

    return {
        "suggestion_id": sugg_id,
        "workspace_id": _clean_opt_str(raw.get("workspace_id")),
        "target_type": target_type,
        "target_id": target_id,
        "proposed_subject_id": _clean_opt_str(raw.get("proposed_subject_id")),
        "proposed_subject_name": normalize_display_name(raw.get("proposed_subject_name")),
        "proposed_chapters": proposed_chapters,
        "proposed_concepts": proposed_concepts,
        "overall_confidence": confidence,
        "rationale": rationale,
        "evidence_refs": evidence_refs,
        "status": status,
        "provider": _clean_opt_str(raw.get("provider")),
        "model": _clean_opt_str(raw.get("model")),
        "created_at": created_at,
        "updated_at": updated_at,
        "resolved_at": _clean_opt_str(raw.get("resolved_at")),
        "resolution_note": str(raw.get("resolution_note") or "").strip(),
    }


def validate_taxonomy_suggestion(sugg: Dict[str, Any]) -> List[str]:
    """驗證 TaxonomySuggestion 實體欄位、信心值範圍與審核狀態一致性"""
    errors: List[str] = []
    if not isinstance(sugg, dict):
        return ["TaxonomySuggestion 必須為 dict"]

    extra = set(sugg.keys()) - TAXONOMY_SUGGESTION_ALLOWED_FIELDS
    if extra:
        errors.append(f"TaxonomySuggestion 包含未允許欄位：{sorted(extra)}")

    if not is_valid_taxonomy_id(sugg.get("suggestion_id")):
        errors.append(f"無效或不安全的 suggestion_id：{sugg.get('suggestion_id')!r}")

    ws_id = sugg.get("workspace_id")
    if ws_id is not None and not is_valid_workspace_id(ws_id):
        errors.append(f"無效的 suggestion.workspace_id：{ws_id!r}")

    if sugg.get("target_type") not in VALID_SUGGESTION_TARGET_TYPES:
        errors.append(f"無效的 suggestion.target_type：{sugg.get('target_type')!r}")

    if not str(sugg.get("target_id") or "").strip():
        errors.append("suggestion.target_id 不得為空")

    psid = sugg.get("proposed_subject_id")
    if psid is not None and not is_valid_taxonomy_id(psid):
        errors.append(f"無效的 proposed_subject_id：{psid!r}")

    for list_field in ("proposed_chapters", "proposed_concepts", "evidence_refs"):
        if not isinstance(sugg.get(list_field), list):
            errors.append(f"suggestion.{list_field} 必須為 list")

    conf = sugg.get("overall_confidence")
    if conf is not None:
        if not _is_finite_number(conf) or conf < 0.0 or conf > 1.0:
            errors.append(
                f"overall_confidence 必須為介於 0.0 與 1.0 的有限實數：{conf!r}"
            )

    status = sugg.get("status")
    if status not in VALID_SUGGESTION_STATUSES:
        errors.append(f"無效的 suggestion.status：{status!r}")
    else:
        resolved_at = _clean_opt_str(sugg.get("resolved_at"))
        if status == "pending" and resolved_at is not None:
            errors.append("suggestion 狀態為 pending 時 resolved_at 必須為 None")
        if status in ("accepted", "modified", "rejected", "expired") and not resolved_at:
            errors.append(f"suggestion 狀態為 {status} 時 resolved_at 不得為空")

    return errors
