# src/data/conversation_models.py
"""AI 學習助教對話管理資料模型、白名單驗證與完整性檢核（Phase 1A）

核心實體（4 個）：
1. Conversation（對話）
2. Message（訊息，供應商中立 AI 欄位）
3. MessageSource（訊息來源：material 教材引用 / web 網路來源預留）
4. Classification（分類事實與修正歷程，與未來顯示模式分離）

附加輕量結構：
- requests：內嵌於單對話主檔的請求狀態紀錄（pending / completed / failed）

安全與品質原則：
- 嚴格欄位白名單過濾與多命名風格（snake_case / camelCase / kebab-case）敏感欄位清除。
- 嚴格數值驗證：拒絕將 bool 視為 int/float，拒絕 NaN 與 Infinity。
- 獨立純函式設計，不耦合 MappingService 私有方法，亦不依賴 Gradio。
"""

import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

SCHEMA_VERSION = 1

VALID_CONVERSATION_STATUSES = ("active", "archived", "deleted")
VALID_TITLE_SOURCES = ("auto_rule", "user", "auto_llm")
VALID_MODES = ("hybrid_tutor", "material_only", "free_tutor")
VALID_MESSAGE_ROLES = ("user", "assistant")
VALID_AI_SOURCES = ("platform", "personal")
VALID_RESPONSE_STATUSES = (
    "cloud_ai_success",
    "fallback_no_key",
    "fallback_api_error",
    "no_evidence",
    "no_key_no_material",
    "api_error_no_material",
    "invalid_input",
)
VALID_SOURCE_TYPES = ("material", "web")
VALID_MATERIAL_FILE_TYPES = ("pdf", "docx")
VALID_TRUST_TIERS = ("official", "academic", "reference", "general", "unknown")
VALID_TARGET_TYPES = ("conversation", "message")
VALID_CLASSIFICATION_SOURCES = ("user", "ai", "rule", "unclassified")
VALID_REQUEST_STATUSES = ("pending", "completed", "failed")
_SAFE_WORKSPACE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

# 經壓縮正規化（移除 _、-、空白並轉小寫）後禁止落盤的敏感／大型欄位特徵
# 可同時攔截 snake_case (api_key)、camelCase (apiKey)、PascalCase (ApiKey)、kebab-case (api-key)
FORBIDDEN_NORMALIZED_EXACT = frozenset({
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

FORBIDDEN_NORMALIZED_SUBSTRINGS = (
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

CONVERSATION_ALLOWED_FIELDS = frozenset({
    "conversation_id",
    "workspace_id",
    "owner_user_id",
    "title",
    "title_source",
    "summary",
    "status",
    "subject_hint",
    "default_mode",
    "message_count",
    "last_message_preview",
    "created_at",
    "updated_at",
    "archived_at",
    "deleted_at",
    "schema_version",
})

MESSAGE_ALLOWED_FIELDS = frozenset({
    "message_id",
    "conversation_id",
    "sequence_no",
    "role",
    "content",
    "parent_message_id",
    "request_id",
    "response_status",
    "raw_qa_status",
    "mode",
    "ai_source",
    "provider",
    "model",
    "used_cloud_ai",
    "intent",
    "quality_check",
    "is_deleted",
    "deleted_at",
    "created_at",
})

MESSAGE_SOURCE_ALLOWED_FIELDS = frozenset({
    "source_id",
    "message_id",
    "conversation_id",
    "source_type",
    "rank",
    "citation_label",
    "material_id",
    "material_title",
    "file_type",
    "location_type",
    "page",
    "section_index",
    "section_info",
    "content_type",
    "score",
    "matched_keywords",
    "snippet",
    "url",
    "web_title",
    "domain",
    "search_provider",
    "trust_tier",
    "retrieved_at",
    "created_at",
})

CLASSIFICATION_ALLOWED_FIELDS = frozenset({
    "classification_id",
    "conversation_id",
    "target_type",
    "target_id",
    "subject",
    "subject_key",
    "unit",
    "concept",
    "extra_labels",
    "confidence",
    "source",
    "is_user_modified",
    "original_classification",
    "revision_history",
    "created_at",
    "updated_at",
})

REQUEST_STATE_ALLOWED_FIELDS = frozenset({
    "request_id",
    "status",
    "user_message_id",
    "assistant_message_id",
    "error_message",
    "created_at",
    "updated_at",
})


def utc_now_iso() -> str:
    """回傳統一格式之 UTC ISO 8601 時間字串（含微秒與 Z）"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_uuid() -> str:
    """產生新的 UUID4 字串"""
    return str(uuid.uuid4())


def is_valid_workspace_id(workspace_id: Any) -> bool:
    """與 workspace_models 對齊之 workspace_id 格式安全驗證（ASCII 英數起頭、最長 128 字元、禁止空白與路徑穿越）"""
    if not isinstance(workspace_id, str):
        return False
    if not workspace_id or workspace_id != workspace_id.strip():
        return False
    if ".." in workspace_id or "/" in workspace_id or "\\" in workspace_id:
        return False
    return bool(_SAFE_WORKSPACE_ID_PATTERN.match(workspace_id))


def normalize_subject_key(subject: Optional[str]) -> str:
    """獨立實作科目正規化（移除括號序號如 (一)/(1) 並收斂空白），不耦合 MappingService 私有方法"""
    if not subject or not str(subject).strip():
        return ""
    s = str(subject).strip()
    s = re.sub(r"[\(（][一二三四1234I|V|X]+[\)）]", "", s)
    s = re.sub(r"[\s_]+", "", s)
    return s.strip()


def map_qa_status(raw_status: Optional[str]) -> Optional[str]:
    """將 QAService 歷史回傳狀態轉譯為供應商中立的通用 response_status"""
    if raw_status is None:
        return None
    s = str(raw_status).strip()
    if not s:
        return None
    if s == "gemini_success":
        return "cloud_ai_success"
    return s


def generate_auto_title(question: str, max_len: int = 28) -> str:
    """由提問文字以規則擷取精簡對話標題"""
    q = re.sub(r"\s+", " ", (question or "").strip())
    if not q:
        return "未命名對話"
    first_part = re.split(r"[？?\n；;]+", q)[0].strip(" 。，,.：:")
    candidate = first_part if first_part else q
    if len(candidate) > max_len:
        return candidate[:max_len].rstrip() + "…"
    return candidate


def _is_strict_int(value: Any) -> bool:
    """嚴格整數判斷：排除 bool（Python 中 bool 是 int 子類別）"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """嚴格有限實數判斷：排除 bool、NaN、Infinity 與 -Infinity"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_valid_http_url(url: str) -> bool:
    """檢查 URL 是否為合法的 http / https 網址（含有效主機名稱且不含空白或控制字元）"""
    if not isinstance(url, str):
        return False
    u = url.strip()
    if not u or any(ch.isspace() or ord(ch) < 32 for ch in u):
        return False
    try:
        parsed = urlparse(u)
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if not parsed.netloc or not parsed.hostname:
        return False
    return True


def _normalize_key_for_check(key: str) -> str:
    """將鍵名統一壓縮為小寫英數字串，同時涵蓋 snake_case、camelCase、PascalCase、kebab-case"""
    return re.sub(r"[\s_-]+", "", str(key).strip()).lower()


def _is_forbidden_key(key: str) -> bool:
    """判斷鍵名是否為禁止落盤之敏感或大型欄位"""
    norm = _normalize_key_for_check(key)
    if norm in FORBIDDEN_NORMALIZED_EXACT:
        return True
    if any(pat in norm for pat in FORBIDDEN_NORMALIZED_SUBSTRINGS):
        return True
    return False


def sanitize_nested_value(value: Any) -> Any:
    """遞迴移除巢狀字典／清單中禁止落盤的敏感與大型欄位（縱深防禦）"""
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


def _clean_opt_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _preserve_strict_int(raw_val: Any, default: Any = None) -> Any:
    """僅接受嚴格整數或純整數字串；若為 bool / float / 非法型別則原樣保留交由 validator 攔截"""
    if raw_val is None:
        return default
    if isinstance(raw_val, bool):
        return raw_val
    if isinstance(raw_val, int):
        return raw_val
    if isinstance(raw_val, str) and re.fullmatch(r"[+-]?\d+", raw_val.strip()):
        return int(raw_val.strip())
    return raw_val


def _preserve_finite_float(raw_val: Any, round_digits: Optional[int] = None) -> Any:
    """僅接受有限實數（排除 bool / NaN / Infinity）；異常值原樣保留交由 validator 攔截"""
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


# ==================== 1. Conversation ====================

def build_conversation(data: Dict[str, Any]) -> Dict[str, Any]:
    """依白名單建構並正規化 Conversation 實體字典"""
    raw = data or {}
    now = utc_now_iso()
    conv_id = str(raw.get("conversation_id") or new_uuid()).strip()
    title_raw = str(raw.get("title") or "").strip()
    title = title_raw if title_raw else "未命名對話"
    title_source = str(raw.get("title_source") or "auto_rule").strip()
    status = str(raw.get("status") or "active").strip()
    default_mode = str(raw.get("default_mode") or "hybrid_tutor").strip()

    msg_count = _preserve_strict_int(raw.get("message_count", 0), default=0)
    schema_ver = _preserve_strict_int(raw.get("schema_version", SCHEMA_VERSION), default=SCHEMA_VERSION)

    preview = str(raw.get("last_message_preview") or "").strip()
    if len(preview) > 80:
        preview = preview[:80].rstrip() + "…"

    created_at = str(raw.get("created_at") or now).strip()
    updated_at = str(raw.get("updated_at") or created_at).strip()

    return {
        "conversation_id": conv_id,
        "workspace_id": _clean_opt_str(raw.get("workspace_id")),
        "owner_user_id": _clean_opt_str(raw.get("owner_user_id")),
        "title": title,
        "title_source": title_source,
        "summary": str(raw.get("summary") or "").strip(),
        "status": status,
        "subject_hint": str(raw.get("subject_hint") or "").strip(),
        "default_mode": default_mode,
        "message_count": msg_count,
        "last_message_preview": preview,
        "created_at": created_at,
        "updated_at": updated_at,
        "archived_at": _clean_opt_str(raw.get("archived_at")),
        "deleted_at": _clean_opt_str(raw.get("deleted_at")),
        "schema_version": schema_ver,
    }


def validate_conversation(conv: Dict[str, Any]) -> List[str]:
    """驗證 Conversation 實體欄位、數值型別與軟刪除／封存狀態一致性"""
    errors: List[str] = []
    if not isinstance(conv, dict):
        return ["Conversation 必須為 dict"]

    extra_keys = set(conv.keys()) - CONVERSATION_ALLOWED_FIELDS
    if extra_keys:
        errors.append(f"Conversation 包含未允許欄位：{sorted(extra_keys)}")

    if not str(conv.get("conversation_id") or "").strip():
        errors.append("conversation_id 不得為空")

    ws_id = conv.get("workspace_id")
    if ws_id is not None and not is_valid_workspace_id(ws_id):
        errors.append(f"無效或不安全的 workspace_id：{ws_id!r}")

    owner_uid = conv.get("owner_user_id")
    if owner_uid is not None and (not isinstance(owner_uid, str) or not owner_uid.strip()):
        errors.append(f"無效的 owner_user_id：{owner_uid!r}")
    if not str(conv.get("title") or "").strip():
        errors.append("title 不得為空")
    if conv.get("title_source") not in VALID_TITLE_SOURCES:
        errors.append(f"無效的 title_source：{conv.get('title_source')}")

    status = conv.get("status")
    if status not in VALID_CONVERSATION_STATUSES:
        errors.append(f"無效的 conversation status：{status}")
    else:
        deleted_at = _clean_opt_str(conv.get("deleted_at"))
        archived_at = _clean_opt_str(conv.get("archived_at"))
        if status == "deleted" and not deleted_at:
            errors.append("軟刪除狀態不一致：status 為 deleted 時 deleted_at 不得為空")
        if status != "deleted" and deleted_at is not None:
            errors.append(f"軟刪除狀態不一致：status 為 {status} 時 deleted_at 必須為 None")
        if status == "active" and archived_at is not None:
            errors.append("封存狀態不一致：status 為 active 時 archived_at 必須為 None")

    if conv.get("default_mode") not in VALID_MODES:
        errors.append(f"無效的 default_mode：{conv.get('default_mode')}")

    msg_count = conv.get("message_count")
    if not _is_strict_int(msg_count) or msg_count < 0:
        errors.append(f"message_count 必須為非負整數（不可為 bool）：{msg_count!r}")

    schema_ver = conv.get("schema_version")
    if not _is_strict_int(schema_ver) or schema_ver < 1:
        errors.append(f"schema_version 必須為 >= 1 的整數（不可為 bool）：{schema_ver!r}")

    return errors


# ==================== 2. Message ====================

def build_message(data: Dict[str, Any]) -> Dict[str, Any]:
    """依白名單建構供應商中立的 Message 實體字典（自動轉譯舊 Gemini 命名並排除敏感欄位）"""
    raw = data or {}
    now = utc_now_iso()
    role = str(raw.get("role") or "").strip().lower()

    raw_qa_status = _clean_opt_str(raw.get("raw_qa_status"))
    explicit_resp_status = _clean_opt_str(raw.get("response_status"))
    if explicit_resp_status is None and raw_qa_status is not None:
        response_status = map_qa_status(raw_qa_status)
    else:
        response_status = map_qa_status(explicit_resp_status)

    if "used_cloud_ai" in raw:
        used_cloud_ai = raw.get("used_cloud_ai")
    elif "used_gemini" in raw:
        used_cloud_ai = bool(raw.get("used_gemini"))
    else:
        used_cloud_ai = False

    ai_source = _clean_opt_str(raw.get("ai_source"))
    if ai_source is not None:
        ai_source = ai_source.lower()

    provider = _clean_opt_str(raw.get("provider"))
    if provider is not None:
        provider = provider.lower()

    seq_no = _preserve_strict_int(raw.get("sequence_no", 0), default=0)

    intent_val = raw.get("intent")
    quality_val = raw.get("quality_check")

    return {
        "message_id": str(raw.get("message_id") or new_uuid()).strip(),
        "conversation_id": str(raw.get("conversation_id") or "").strip(),
        "sequence_no": seq_no,
        "role": role,
        "content": str(raw.get("content") or ""),
        "parent_message_id": _clean_opt_str(raw.get("parent_message_id")),
        "request_id": _clean_opt_str(raw.get("request_id")),
        "response_status": response_status,
        "raw_qa_status": raw_qa_status,
        "mode": _clean_opt_str(raw.get("mode")),
        "ai_source": ai_source,
        "provider": provider,
        "model": _clean_opt_str(raw.get("model")),
        "used_cloud_ai": used_cloud_ai,
        "intent": sanitize_nested_value(intent_val) if isinstance(intent_val, dict) else None,
        "quality_check": sanitize_nested_value(quality_val) if isinstance(quality_val, dict) else None,
        "is_deleted": raw.get("is_deleted", False),
        "deleted_at": _clean_opt_str(raw.get("deleted_at")),
        "created_at": str(raw.get("created_at") or now).strip(),
    }


def validate_message(msg: Dict[str, Any]) -> List[str]:
    """驗證 Message 實體欄位、數值型別與軟刪除狀態一致性"""
    errors: List[str] = []
    if not isinstance(msg, dict):
        return ["Message 必須為 dict"]

    extra_keys = set(msg.keys()) - MESSAGE_ALLOWED_FIELDS
    if extra_keys:
        errors.append(f"Message 包含未允許欄位：{sorted(extra_keys)}")

    if not str(msg.get("message_id") or "").strip():
        errors.append("message_id 不得為空")
    if not str(msg.get("conversation_id") or "").strip():
        errors.append("message.conversation_id 不得為空")

    seq_no = msg.get("sequence_no")
    if not _is_strict_int(seq_no) or seq_no < 1:
        errors.append(f"sequence_no 必須為 >= 1 的整數（不可為 bool）：{seq_no!r}")

    if msg.get("role") not in VALID_MESSAGE_ROLES:
        errors.append(f"無效的 message role：{msg.get('role')}")
    if msg.get("ai_source") is not None and msg.get("ai_source") not in VALID_AI_SOURCES:
        errors.append(f"無效的 ai_source：{msg.get('ai_source')}")
    if msg.get("mode") is not None and msg.get("mode") not in VALID_MODES:
        errors.append(f"無效的 mode：{msg.get('mode')}")
    if msg.get("response_status") is not None and msg.get("response_status") not in VALID_RESPONSE_STATUSES:
        errors.append(f"無效的 response_status：{msg.get('response_status')}")
    if not isinstance(msg.get("used_cloud_ai"), bool):
        errors.append("used_cloud_ai 必須為 bool")

    is_deleted = msg.get("is_deleted")
    if not isinstance(is_deleted, bool):
        errors.append("is_deleted 必須為 bool")
    else:
        deleted_at = _clean_opt_str(msg.get("deleted_at"))
        if is_deleted and not deleted_at:
            errors.append("訊息軟刪除狀態不一致：is_deleted 為 True 時 deleted_at 不得為空")
        if not is_deleted and deleted_at is not None:
            errors.append("訊息軟刪除狀態不一致：is_deleted 為 False 時 deleted_at 必須為 None")

    return errors


# ==================== 3. MessageSource ====================

def build_message_source(data: Dict[str, Any]) -> Dict[str, Any]:
    """依白名單建構 MessageSource（同時支援 material 與預留 web，嚴格排除 full_text）"""
    raw = data or {}
    now = utc_now_iso()
    source_type = str(raw.get("source_type") or "material").strip().lower()
    rank = _preserve_strict_int(raw.get("rank", 1), default=1)

    file_type = _clean_opt_str(raw.get("file_type"))
    if file_type is not None:
        file_type = file_type.lower()

    raw_page = raw.get("page")
    if file_type == "docx":
        # DOCX 嚴守不虛構頁碼原則
        page = None
    else:
        page = _preserve_strict_int(raw_page, default=None)

    section_index = _preserve_strict_int(raw.get("section_index"), default=None)
    score = _preserve_finite_float(raw.get("score"), round_digits=4)

    snippet = str(raw.get("snippet") or "").strip()
    if len(snippet) > 280:
        snippet = snippet[:280].rstrip() + "…"

    raw_kws = raw.get("matched_keywords") or []
    matched_kws = [str(k).strip() for k in raw_kws if str(k).strip()] if isinstance(raw_kws, list) else []

    citation_label = str(raw.get("citation_label") or "").strip()
    if not citation_label and _is_strict_int(rank) and rank >= 1:
        prefix = "M" if source_type == "material" else "W"
        citation_label = f"{prefix}{rank}"

    trust_tier = _clean_opt_str(raw.get("trust_tier"))
    if trust_tier is not None:
        trust_tier = trust_tier.lower()

    return {
        "source_id": str(raw.get("source_id") or new_uuid()).strip(),
        "message_id": str(raw.get("message_id") or "").strip(),
        "conversation_id": str(raw.get("conversation_id") or "").strip(),
        "source_type": source_type,
        "rank": rank,
        "citation_label": citation_label,
        "material_id": _clean_opt_str(raw.get("material_id")),
        "material_title": _clean_opt_str(raw.get("material_title")),
        "file_type": file_type,
        "location_type": _clean_opt_str(raw.get("location_type")),
        "page": page,
        "section_index": section_index,
        "section_info": str(raw.get("section_info") or "").strip(),
        "content_type": _clean_opt_str(raw.get("content_type")),
        "score": score,
        "matched_keywords": matched_kws,
        "snippet": snippet,
        "url": _clean_opt_str(raw.get("url")),
        "web_title": _clean_opt_str(raw.get("web_title")),
        "domain": _clean_opt_str(raw.get("domain")),
        "search_provider": _clean_opt_str(raw.get("search_provider")),
        "trust_tier": trust_tier,
        "retrieved_at": _clean_opt_str(raw.get("retrieved_at")),
        "created_at": str(raw.get("created_at") or now).strip(),
    }


def build_material_source_from_chunk(
    chunk: Dict[str, Any],
    message_id: str,
    conversation_id: str,
    rank: int = 1,
) -> Dict[str, Any]:
    """將 QAService.retrieve_relevant_chunks() 回傳之片段轉為 MessageSource（嚴格丟棄 full_text）"""
    payload = dict(chunk or {})
    payload.pop("full_text", None)
    payload["source_type"] = "material"
    payload["message_id"] = message_id
    payload["conversation_id"] = conversation_id
    payload["rank"] = rank
    payload["citation_label"] = f"M{rank}"
    return build_message_source(payload)


def validate_message_source(src: Dict[str, Any]) -> List[str]:
    """驗證 MessageSource 實體欄位、數值型別、URL 格式與依 source_type 區分之來源欄位"""
    errors: List[str] = []
    if not isinstance(src, dict):
        return ["MessageSource 必須為 dict"]

    extra_keys = set(src.keys()) - MESSAGE_SOURCE_ALLOWED_FIELDS
    if extra_keys:
        errors.append(f"MessageSource 包含未允許欄位：{sorted(extra_keys)}")

    if not str(src.get("source_id") or "").strip():
        errors.append("source_id 不得為空")
    if not str(src.get("message_id") or "").strip():
        errors.append("source.message_id 不得為空")
    if not str(src.get("conversation_id") or "").strip():
        errors.append("source.conversation_id 不得為空")

    source_type = src.get("source_type")
    if source_type not in VALID_SOURCE_TYPES:
        errors.append(f"無效的 source_type：{source_type}")

    rank = src.get("rank")
    if not _is_strict_int(rank) or rank < 1:
        errors.append(f"source.rank 必須為 >= 1 的整數（不可為 bool）：{rank!r}")

    page = src.get("page")
    if page is not None and (not _is_strict_int(page) or page < 1):
        errors.append(f"source.page 必須為 >= 1 的整數（不可為 bool）：{page!r}")

    sec_idx = src.get("section_index")
    if sec_idx is not None and (not _is_strict_int(sec_idx) or sec_idx < 0):
        errors.append(f"source.section_index 必須為 >= 0 的整數（不可為 bool）：{sec_idx!r}")

    score = src.get("score")
    if score is not None and not _is_finite_number(score):
        errors.append(f"source.score 必須為有限實數（不可為 bool/NaN/Infinity）：{score!r}")

    if src.get("trust_tier") is not None and src.get("trust_tier") not in VALID_TRUST_TIERS:
        errors.append(f"無效的 trust_tier：{src.get('trust_tier')}")

    url = src.get("url")
    if url is not None and not _is_valid_http_url(url):
        errors.append(f"不合法的來源 URL（僅允許含有效主機之 http/https）：{url!r}")

    if source_type == "material":
        if not src.get("material_id") and not src.get("material_title"):
            errors.append("material 來源必須提供 material_id 或 material_title")
        ft = src.get("file_type")
        if ft is not None and ft not in VALID_MATERIAL_FILE_TYPES:
            errors.append(f"material 來源的 file_type 無效：{ft}")
        if ft == "docx" and page is not None:
            errors.append("DOCX 教材來源不得包含頁碼 (page 必須為 None)")
        if url is not None:
            errors.append("material 來源不得填入 web url")
    elif source_type == "web":
        if not url:
            errors.append("web 來源必須提供合法的 url")
        if src.get("material_id") is not None or page is not None or sec_idx is not None:
            errors.append("web 來源不得混入 material_id、page 或 section_index")

    return errors


# ==================== 4. Classification ====================

def build_classification(data: Dict[str, Any]) -> Dict[str, Any]:
    """依白名單建構 Classification 實體（僅保存語意分類事實與修正歷程，與顯示模式分離）"""
    raw = data or {}
    now = utc_now_iso()
    target_type = str(raw.get("target_type") or "").strip().lower()
    target_id = str(raw.get("target_id") or "").strip()
    conversation_id = str(raw.get("conversation_id") or "").strip()
    if target_type == "conversation" and not conversation_id and target_id:
        conversation_id = target_id

    subject = str(raw.get("subject") or "").strip()
    raw_sub_key = str(raw.get("subject_key") or "").strip()
    subject_key = raw_sub_key if raw_sub_key else normalize_subject_key(subject)

    source = str(raw.get("source") or ("unclassified" if not subject else "rule")).strip().lower()
    confidence = _preserve_finite_float(raw.get("confidence"))

    raw_labels = raw.get("extra_labels") or []
    extra_labels = [str(x).strip() for x in raw_labels if str(x).strip()] if isinstance(raw_labels, list) else []

    orig = raw.get("original_classification")
    revs = raw.get("revision_history") or []
    created_at = str(raw.get("created_at") or now).strip()
    updated_at = str(raw.get("updated_at") or created_at).strip()

    return {
        "classification_id": str(raw.get("classification_id") or new_uuid()).strip(),
        "conversation_id": conversation_id,
        "target_type": target_type,
        "target_id": target_id,
        "subject": subject,
        "subject_key": subject_key,
        "unit": str(raw.get("unit") or "").strip(),
        "concept": str(raw.get("concept") or "").strip(),
        "extra_labels": extra_labels,
        "confidence": confidence,
        "source": source,
        "is_user_modified": bool(raw.get("is_user_modified", False)),
        "original_classification": sanitize_nested_value(orig) if isinstance(orig, dict) else None,
        "revision_history": sanitize_nested_value(revs) if isinstance(revs, list) else [],
        "created_at": created_at,
        "updated_at": updated_at,
    }


def validate_classification(cls_obj: Dict[str, Any]) -> List[str]:
    """驗證 Classification 實體欄位、數值範圍（排除 bool/NaN/Infinity）與多型類型白名單"""
    errors: List[str] = []
    if not isinstance(cls_obj, dict):
        return ["Classification 必須為 dict"]

    extra_keys = set(cls_obj.keys()) - CLASSIFICATION_ALLOWED_FIELDS
    if extra_keys:
        errors.append(f"Classification 包含未允許欄位：{sorted(extra_keys)}")

    if not str(cls_obj.get("classification_id") or "").strip():
        errors.append("classification_id 不得為空")
    if not str(cls_obj.get("conversation_id") or "").strip():
        errors.append("classification.conversation_id 不得為空")
    target_type = cls_obj.get("target_type")
    if target_type not in VALID_TARGET_TYPES:
        errors.append(f"無效的 target_type：{target_type}")
    if not str(cls_obj.get("target_id") or "").strip():
        errors.append("target_id 不得為空")
    if target_type == "conversation" and cls_obj.get("target_id") != cls_obj.get("conversation_id"):
        errors.append("target_type 為 conversation 時，target_id 必須等於 conversation_id")
    if cls_obj.get("source") not in VALID_CLASSIFICATION_SOURCES:
        errors.append(f"無效的 classification source：{cls_obj.get('source')}")

    conf = cls_obj.get("confidence")
    if conf is not None:
        if not _is_finite_number(conf) or conf < 0.0 or conf > 1.0:
            errors.append(f"confidence 必須為介於 0.0 與 1.0 的有限實數（不可為 bool/NaN/Infinity）：{conf!r}")

    if not isinstance(cls_obj.get("revision_history"), list):
        errors.append("revision_history 必須為 list")

    return errors


# ==================== 5. Lightweight Request State ====================

def build_request_state(data: Dict[str, Any]) -> Dict[str, Any]:
    """建構內嵌於對話主檔的輕量 request 狀態紀錄（pending / completed / failed）"""
    raw = data or {}
    now = utc_now_iso()
    created_at = str(raw.get("created_at") or now).strip()
    updated_at = str(raw.get("updated_at") or created_at).strip()
    return {
        "request_id": str(raw.get("request_id") or "").strip(),
        "status": str(raw.get("status") or "pending").strip().lower(),
        "user_message_id": str(raw.get("user_message_id") or "").strip(),
        "assistant_message_id": _clean_opt_str(raw.get("assistant_message_id")),
        "error_message": _clean_opt_str(raw.get("error_message")),
        "created_at": created_at,
        "updated_at": updated_at,
    }


def validate_request_state(req: Dict[str, Any]) -> List[str]:
    """驗證輕量 request 狀態紀錄"""
    errors: List[str] = []
    if not isinstance(req, dict):
        return ["RequestState 必須為 dict"]

    extra_keys = set(req.keys()) - REQUEST_STATE_ALLOWED_FIELDS
    if extra_keys:
        errors.append(f"RequestState 包含未允許欄位：{sorted(extra_keys)}")

    if not str(req.get("request_id") or "").strip():
        errors.append("request_state.request_id 不得為空")
    if req.get("status") not in VALID_REQUEST_STATUSES:
        errors.append(f"無效的 request status：{req.get('status')}")
    if not str(req.get("user_message_id") or "").strip():
        errors.append("request_state.user_message_id 不得為空")
    if req.get("status") == "completed" and not _clean_opt_str(req.get("assistant_message_id")):
        errors.append("request_state 狀態為 completed 時，assistant_message_id 不得為空")

    return errors


# ==================== 6. Thread Bundle & Integrity Validation ====================

def build_thread_bundle(
    conversation: Dict[str, Any],
    messages: Optional[List[Dict[str, Any]]] = None,
    sources: Optional[List[Dict[str, Any]]] = None,
    classifications: Optional[List[Dict[str, Any]]] = None,
    requests: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """依白名單建構完整單對話主檔結構（嚴禁靜默覆蓋重複或不一致的 request_id）"""
    conv_obj = build_conversation(conversation)
    msg_list = [build_message(m) for m in (messages or [])]
    src_list = [build_message_source(s) for s in (sources or [])]
    cls_list = [build_classification(c) for c in (classifications or [])]

    if requests is not None and not isinstance(requests, dict):
        raise ValueError("requests 必須為 dict")

    req_map: Dict[str, Dict[str, Any]] = {}
    for req_key, req_val in (requests or {}).items():
        if not isinstance(req_val, dict):
            raise ValueError(f"requests[{req_key!r}] 必須為 dict")
        key_clean = str(req_key or "").strip()
        if not key_clean:
            raise ValueError("requests 鍵名 (request_id) 不得為空")

        merged = dict(req_val)
        inner_id_raw = merged.get("request_id")
        if inner_id_raw is not None and str(inner_id_raw).strip():
            inner_id_clean = str(inner_id_raw).strip()
            if inner_id_clean != key_clean:
                raise ValueError(
                    f"requests 鍵名 ({key_clean}) 與內部 request_id ({inner_id_clean}) 不一致"
                )
        else:
            merged["request_id"] = key_clean

        if key_clean in req_map:
            raise ValueError(f"偵測到重複的 request_id：{key_clean}")

        built_req = build_request_state(merged)
        req_map[key_clean] = built_req

    return {
        "schema_version": SCHEMA_VERSION,
        "conversation": conv_obj,
        "messages": msg_list,
        "sources": src_list,
        "classifications": cls_list,
        "requests": req_map,
    }


def validate_thread_integrity(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """檢查單對話主檔的結構、主外鍵參照、複合唯一性、Request 角色／狀態一致性與多型關聯完整性"""
    errors: List[str] = []
    warnings: List[str] = []
    orphan_classifications: List[str] = []
    soft_deleted_target_classifications: List[str] = []

    if not isinstance(bundle, dict):
        return {
            "valid": False,
            "errors": ["Thread bundle 必須為 dict"],
            "warnings": [],
            "orphan_classifications": [],
            "soft_deleted_target_classifications": [],
        }

    conv = bundle.get("conversation")
    errors.extend(validate_conversation(conv))
    conv_id = conv.get("conversation_id", "") if isinstance(conv, dict) else ""

    messages = bundle.get("messages")
    sources = bundle.get("sources")
    classifications = bundle.get("classifications")
    requests_map = bundle.get("requests")

    if not isinstance(messages, list):
        errors.append("messages 必須為 list")
        messages = []
    if not isinstance(sources, list):
        errors.append("sources 必須為 list")
        sources = []
    if not isinstance(classifications, list):
        errors.append("classifications 必須為 list")
        classifications = []
    if not isinstance(requests_map, dict):
        errors.append("requests 必須為 dict")
        requests_map = {}

    msg_by_id: Dict[str, Dict[str, Any]] = {}
    seq_nos = set()
    active_req_roles = set()

    for m in messages:
        errors.extend(validate_message(m))
        if not isinstance(m, dict):
            continue
        mid = m.get("message_id")
        if mid in msg_by_id:
            errors.append(f"重複的 message_id：{mid}")
        else:
            msg_by_id[mid] = m

        if conv_id and m.get("conversation_id") != conv_id:
            errors.append(f"訊息 {mid} 的 conversation_id 與主檔不一致")

        seq = m.get("sequence_no")
        if _is_strict_int(seq):
            if seq in seq_nos:
                errors.append(f"重複的 sequence_no：{seq}")
            seq_nos.add(seq)

        req_id = m.get("request_id")
        role = m.get("role")
        if req_id and not m.get("is_deleted", False):
            pair = (conv_id, req_id, role)
            if pair in active_req_roles:
                errors.append(f"違反複合唯一約束 (conversation_id, request_id, role)：{pair}")
            active_req_roles.add(pair)

    # 驗證 parent_message_id 參照與角色合理性
    for m in messages:
        if not isinstance(m, dict):
            continue
        parent_id = m.get("parent_message_id")
        if parent_id:
            if parent_id not in msg_by_id:
                errors.append(f"訊息 {m.get('message_id')} 的 parent_message_id 不存在：{parent_id}")
            elif parent_id == m.get("message_id"):
                errors.append(f"訊息 {m.get('message_id')} 的 parent_message_id 不得指向自己")

    # 驗證 MessageSource 外鍵
    src_ids = set()
    for s in sources:
        errors.extend(validate_message_source(s))
        if not isinstance(s, dict):
            continue
        sid = s.get("source_id")
        if sid in src_ids:
            errors.append(f"重複的 source_id：{sid}")
        src_ids.add(sid)

        if conv_id and s.get("conversation_id") != conv_id:
            errors.append(f"來源 {sid} 的 conversation_id 與主檔不一致")
        if s.get("message_id") not in msg_by_id:
            errors.append(f"來源 {sid} 參照不存在的 message_id：{s.get('message_id')}")

    # 驗證 Classification 多型關聯 (target_type, target_id) 完整性、唯一性與軟刪除目標偵測
    target_pairs = set()
    for c in classifications:
        errors.extend(validate_classification(c))
        if not isinstance(c, dict):
            continue
        cid = c.get("classification_id")
        if conv_id and c.get("conversation_id") != conv_id:
            errors.append(f"分類 {cid} 的 conversation_id 與主檔不一致")

        t_type = c.get("target_type")
        t_id = c.get("target_id")
        pair = (t_type, t_id)
        if pair in target_pairs:
            errors.append(f"重複的分類目標 (target_type, target_id)：{pair}")
        target_pairs.add(pair)

        if t_type == "conversation" and conv_id and t_id != conv_id:
            errors.append(f"對話分類 {cid} 的 target_id ({t_id}) 不等於 conversation_id ({conv_id})")
        elif t_type == "message":
            target_msg = msg_by_id.get(t_id)
            if target_msg is None:
                errors.append(f"訊息分類 {cid} 參照不存在的 message_id：{t_id}")
                orphan_classifications.append(str(cid))
            elif target_msg.get("is_deleted", False):
                soft_deleted_target_classifications.append(str(cid))
                warnings.append(f"訊息分類 {cid} 指向已軟刪除的訊息：{t_id}")

    # 驗證 requests 參照、角色、request_id 與狀態一致性
    seen_norm_req_ids = set()
    for req_key, req_obj in requests_map.items():
        errors.extend(validate_request_state(req_obj))
        if not isinstance(req_obj, dict):
            continue

        key_clean = str(req_key or "").strip()
        if key_clean in seen_norm_req_ids:
            errors.append(f"重複的 request_id：{key_clean}")
        seen_norm_req_ids.add(key_clean)

        inner_req_id = str(req_obj.get("request_id") or "").strip()
        if inner_req_id != key_clean:
            errors.append(f"requests 鍵名 ({key_clean}) 與內部 request_id ({inner_req_id}) 不一致")

        req_status = req_obj.get("status")
        u_mid = req_obj.get("user_message_id")
        a_mid = req_obj.get("assistant_message_id")

        if u_mid and a_mid and u_mid == a_mid:
            errors.append(f"request {key_clean} 的 user_message_id 與 assistant_message_id 不得相同")

        u_msg = msg_by_id.get(u_mid) if u_mid else None
        a_msg = msg_by_id.get(a_mid) if a_mid else None

        if u_mid:
            if u_msg is None:
                errors.append(f"request {key_clean} 參照不存在的 user_message_id：{u_mid}")
            else:
                if u_msg.get("role") != "user":
                    errors.append(
                        f"request {key_clean} 的 user_message_id ({u_mid}) 角色錯置為 {u_msg.get('role')}"
                    )
                if u_msg.get("request_id") != key_clean:
                    errors.append(
                        f"request {key_clean} 的 user 訊息 ({u_mid}) request_id ({u_msg.get('request_id')}) 不一致"
                    )

        if a_mid:
            if a_msg is None:
                errors.append(f"request {key_clean} 參照不存在的 assistant_message_id：{a_mid}")
            else:
                if a_msg.get("role") != "assistant":
                    errors.append(
                        f"request {key_clean} 的 assistant_message_id ({a_mid}) 角色錯置為 {a_msg.get('role')}"
                    )
                if a_msg.get("request_id") != key_clean:
                    errors.append(
                        f"request {key_clean} 的 assistant 訊息 ({a_mid}) request_id ({a_msg.get('request_id')}) 不一致"
                    )
                if u_mid and a_msg.get("parent_message_id") != u_mid:
                    errors.append(
                        f"request {key_clean} 的 assistant 訊息 ({a_mid}) parent_message_id ({a_msg.get('parent_message_id')}) 與 user_message_id ({u_mid}) 不一致"
                    )
                if req_status in ("pending", "failed") and not a_msg.get("is_deleted", False):
                    errors.append(
                        f"request {key_clean} 狀態為 {req_status}，不應關聯有效的 assistant 訊息 ({a_mid})"
                    )
        elif req_status == "completed":
            errors.append(f"request {key_clean} 狀態為 completed 但缺少 assistant_message_id")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "orphan_classifications": orphan_classifications,
        "soft_deleted_target_classifications": soft_deleted_target_classifications,
    }
