# src/data/workspace_models.py
"""學習資料夾（Learning Workspace）資料模型、白名單驗證與完整性檢核（Phase 1F-1）

核心實體：
- Workspace（學習資料夾）：整合 AI 對話與未來教材、筆記、練習、錯題及進度之獨立工作空間。

設計原則：
1. 第一版不支援子資料夾（parent_workspace_id 嚴格限制為 None，預留未來欄位）。
2. 預留 owner_user_id 欄位（單機模式為 None），保留未來多使用者資料隔離能力。
3. 嚴格欄位白名單過濾與敏感欄位檢查，不耦合 Gradio 或 ConversationService。
4. 嚴格數值驗證：拒絕 bool 被當作 int，拒絕 NaN／Infinity。
"""

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

WORKSPACE_SCHEMA_VERSION = 1

VALID_WORKSPACE_STATUSES = ("active", "archived", "deleted")
MAX_WORKSPACE_NAME_LENGTH = 60
MAX_WORKSPACE_DESCRIPTION_LENGTH = 300
MAX_MATERIAL_LINK_NOTE_LENGTH = 200
MAX_EXAM_LINK_NOTE_LENGTH = 200

_SAFE_WORKSPACE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_MATERIAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_EXAM_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

WORKSPACE_ALLOWED_FIELDS = frozenset({
    "workspace_id",
    "name",
    "description",
    "owner_user_id",
    "parent_workspace_id",
    "sort_order",
    "status",
    "created_at",
    "updated_at",
    "archived_at",
    "deleted_at",
    "schema_version",
})

WORKSPACE_MATERIAL_LINK_ALLOWED_FIELDS = frozenset({
    "material_id",
    "added_at",
    "note",
})

WORKSPACE_EXAM_LINK_ALLOWED_FIELDS = frozenset({
    "exam_id",
    "added_at",
    "note",
})

WORKSPACE_BUNDLE_ALLOWED_FIELDS = frozenset({
    "schema_version",
    "workspace",
    "material_links",
    "exam_links",
})


def utc_now_iso() -> str:
    """回傳統一格式之 UTC ISO 8601 時間字串（含微秒與 Z）"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_workspace_id() -> str:
    """產生新的 UUID4 資料夾識別碼"""
    return str(uuid.uuid4())


def is_valid_workspace_id(workspace_id: Any) -> bool:
    """驗證 workspace_id 格式安全（禁止空值、前後空白、路徑穿越 '..' 與不安全字元）"""
    if not isinstance(workspace_id, str):
        return False
    if not workspace_id or workspace_id != workspace_id.strip():
        return False
    if ".." in workspace_id or "/" in workspace_id or "\\" in workspace_id:
        return False
    return bool(_SAFE_WORKSPACE_ID_PATTERN.match(workspace_id))


def is_valid_material_id(material_id: Any) -> bool:
    """驗證 material_id 格式安全（禁止空值、前後空白、路徑穿越 '..' 與不安全字元）"""
    if not isinstance(material_id, str):
        return False
    if not material_id or material_id != material_id.strip():
        return False
    if ".." in material_id or "/" in material_id or "\\" in material_id:
        return False
    return bool(_SAFE_MATERIAL_ID_PATTERN.match(material_id))


def build_material_link(
    material_id: Any,
    *,
    added_at: Optional[str] = None,
    note: Any = "",
) -> Dict[str, Any]:
    """依白名單建構 Workspace 教材關聯紀錄（僅存參照 ID，絕不複製教材檔案內容）"""
    mid = material_id.strip() if isinstance(material_id, str) else material_id
    ts = str(added_at or utc_now_iso()).strip()
    clean_note = "" if note is None else (note.strip() if isinstance(note, str) else note)
    return {
        "material_id": mid,
        "added_at": ts,
        "note": clean_note,
    }


def validate_material_link(link: Any) -> List[str]:
    """驗證單筆 Workspace 教材關聯紀錄（嚴格白名單，禁止保存 full_text 或敏感欄位）"""
    errors: List[str] = []
    if not isinstance(link, dict):
        return ["material_link 必須為 dict"]

    extra_keys = set(link.keys()) - WORKSPACE_MATERIAL_LINK_ALLOWED_FIELDS
    if extra_keys:
        errors.append(f"material_link 包含未允許欄位：{sorted(extra_keys)}")

    mid = link.get("material_id")
    if not is_valid_material_id(mid):
        errors.append(f"無效或不安全的 material_id：{mid!r}")

    added_at = link.get("added_at")
    if not isinstance(added_at, str) or not added_at.strip():
        errors.append("material_link.added_at 必須為非空時間字串")

    note = link.get("note", "")
    if not isinstance(note, str):
        errors.append("material_link.note 必須為字串")
    elif len(note) > MAX_MATERIAL_LINK_NOTE_LENGTH:
        errors.append(f"material_link.note 長度不得超過 {MAX_MATERIAL_LINK_NOTE_LENGTH} 字元")

    return errors


def is_valid_exam_id(exam_id: Any) -> bool:
    """驗證 exam_id 格式安全（禁止空值、前後空白、路徑穿越 '..' 與不安全字元）"""
    if not isinstance(exam_id, str):
        return False
    if not exam_id or exam_id != exam_id.strip():
        return False
    if ".." in exam_id or "/" in exam_id or "\\" in exam_id:
        return False
    return bool(_SAFE_EXAM_ID_PATTERN.match(exam_id))


def build_exam_link(
    exam_id: Any,
    *,
    added_at: Optional[str] = None,
    note: Any = "",
) -> Dict[str, Any]:
    """依白名單建構 Workspace 考卷關聯紀錄（僅存參照 ID，絕不複製實體考卷檔案）"""
    eid = exam_id.strip() if isinstance(exam_id, str) else exam_id
    ts = str(added_at or utc_now_iso()).strip()
    clean_note = "" if note is None else (note.strip() if isinstance(note, str) else note)
    return {
        "exam_id": eid,
        "added_at": ts,
        "note": clean_note,
    }


def validate_exam_link(link: Any) -> List[str]:
    """驗證單筆 Workspace 考卷關聯紀錄（嚴格白名單）"""
    errors: List[str] = []
    if not isinstance(link, dict):
        return ["exam_link 必須為 dict"]

    extra_keys = set(link.keys()) - WORKSPACE_EXAM_LINK_ALLOWED_FIELDS
    if extra_keys:
        errors.append(f"exam_link 包含未允許欄位：{sorted(extra_keys)}")

    eid = link.get("exam_id")
    if not is_valid_exam_id(eid):
        errors.append(f"無效或不安全的 exam_id：{eid!r}")

    added_at = link.get("added_at")
    if not isinstance(added_at, str) or not added_at.strip():
        errors.append("exam_link.added_at 必須為非空時間字串")

    note = link.get("note", "")
    if not isinstance(note, str):
        errors.append("exam_link.note 必須為字串")
    elif len(note) > MAX_EXAM_LINK_NOTE_LENGTH:
        errors.append(f"exam_link.note 長度不得超過 {MAX_EXAM_LINK_NOTE_LENGTH} 字元")

    return errors


def normalize_workspace_name(name: Any) -> str:
    """去除資料夾名稱前後空白"""
    if name is None:
        return ""
    return str(name).strip()


def workspace_name_key(name: Any) -> str:
    """產生忽略大小寫與前後空白之名稱唯一性比對鍵"""
    return normalize_workspace_name(name).casefold()


def _is_strict_int(value: Any) -> bool:
    """嚴格整數判斷：排除 bool"""
    return isinstance(value, int) and not isinstance(value, bool)


def _clean_opt_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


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


def build_workspace(data: Dict[str, Any]) -> Dict[str, Any]:
    """依白名單建構並正規化 Workspace 實體字典"""
    raw = data or {}
    now = utc_now_iso()
    ws_id = str(raw.get("workspace_id") or new_workspace_id()).strip()
    name = normalize_workspace_name(raw.get("name"))
    description = str(raw.get("description") or "").strip()
    status = str(raw.get("status") or "active").strip()
    sort_order = _preserve_strict_int(raw.get("sort_order", 0), default=0)
    schema_ver = _preserve_strict_int(
        raw.get("schema_version", WORKSPACE_SCHEMA_VERSION),
        default=WORKSPACE_SCHEMA_VERSION,
    )
    created_at = str(raw.get("created_at") or now).strip()
    updated_at = str(raw.get("updated_at") or created_at).strip()

    return {
        "workspace_id": ws_id,
        "name": name,
        "description": description,
        "owner_user_id": _clean_opt_str(raw.get("owner_user_id")),
        "parent_workspace_id": _clean_opt_str(raw.get("parent_workspace_id")),
        "sort_order": sort_order,
        "status": status,
        "created_at": created_at,
        "updated_at": updated_at,
        "archived_at": _clean_opt_str(raw.get("archived_at")),
        "deleted_at": _clean_opt_str(raw.get("deleted_at")),
        "schema_version": schema_ver,
    }


def validate_workspace(ws: Dict[str, Any]) -> List[str]:
    """驗證 Workspace 實體欄位、名稱規則、無子資料夾約束與狀態時間戳一致性"""
    errors: List[str] = []
    if not isinstance(ws, dict):
        return ["Workspace 必須為 dict"]

    extra_keys = set(ws.keys()) - WORKSPACE_ALLOWED_FIELDS
    if extra_keys:
        errors.append(f"Workspace 包含未允許欄位：{sorted(extra_keys)}")

    ws_id = ws.get("workspace_id")
    if not is_valid_workspace_id(ws_id):
        errors.append(f"無效或不安全的 workspace_id：{ws_id!r}")

    name = ws.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("Workspace 名稱不得為空")
    elif len(name.strip()) > MAX_WORKSPACE_NAME_LENGTH:
        errors.append(f"Workspace 名稱長度不得超過 {MAX_WORKSPACE_NAME_LENGTH} 字元")

    desc = ws.get("description", "")
    if not isinstance(desc, str):
        errors.append("Workspace description 必須為字串")
    elif len(desc) > MAX_WORKSPACE_DESCRIPTION_LENGTH:
        errors.append(f"Workspace description 長度不得超過 {MAX_WORKSPACE_DESCRIPTION_LENGTH} 字元")

    if ws.get("parent_workspace_id") is not None:
        errors.append("第一版不支援子資料夾，parent_workspace_id 必須為 None")

    owner = ws.get("owner_user_id")
    if owner is not None and (not isinstance(owner, str) or not owner.strip()):
        errors.append("owner_user_id 必須為非空字串或 None")

    sort_order = ws.get("sort_order", 0)
    if not _is_strict_int(sort_order):
        errors.append(f"sort_order 必須為整數（不可為 bool）：{sort_order!r}")

    status = ws.get("status")
    if status not in VALID_WORKSPACE_STATUSES:
        errors.append(f"無效的 workspace status：{status!r}")
    else:
        archived_at = _clean_opt_str(ws.get("archived_at"))
        deleted_at = _clean_opt_str(ws.get("deleted_at"))
        if status == "deleted" and not deleted_at:
            errors.append("軟刪除狀態不一致：status 為 deleted 時 deleted_at 不得為空")
        if status != "deleted" and deleted_at is not None:
            errors.append(f"軟刪除狀態不一致：status 為 {status} 時 deleted_at 必須為 None")
        if status == "archived" and not archived_at:
            errors.append("封存狀態不一致：status 為 archived 時 archived_at 不得為空")
        if status == "active" and archived_at is not None:
            errors.append("封存狀態不一致：status 為 active 時 archived_at 必須為 None")

    schema_ver = ws.get("schema_version")
    if not _is_strict_int(schema_ver) or schema_ver < 1:
        errors.append(f"schema_version 必須為 >= 1 的整數（不可為 bool）：{schema_ver!r}")

    return errors


def build_workspace_bundle(
    workspace: Dict[str, Any],
    material_links: Optional[List[Dict[str, Any]]] = None,
    exam_links: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """建構單一學習資料夾 JSON 主檔封裝結構（支援多對多 material_links 與 exam_links 引用清單）"""
    built_ws = build_workspace(workspace)
    built_links: List[Any] = []
    if material_links is not None:
        if not isinstance(material_links, list):
            built_links = material_links  # type: ignore[assignment]
        else:
            for item in material_links:
                if isinstance(item, dict):
                    extra_keys = set(item.keys()) - WORKSPACE_MATERIAL_LINK_ALLOWED_FIELDS
                    built = build_material_link(
                        item.get("material_id"),
                        added_at=item.get("added_at"),
                        note=item.get("note", ""),
                    )
                    # 保留未允許欄位交由 validate_workspace_bundle 明確拒絕，避免靜默吞掉異常欄位
                    for k in extra_keys:
                        built[k] = item[k]
                    built_links.append(built)
                else:
                    built_links.append(item)

    built_exam_links: List[Any] = []
    if exam_links is not None:
        if not isinstance(exam_links, list):
            built_exam_links = exam_links  # type: ignore[assignment]
        else:
            for item in exam_links:
                if isinstance(item, dict):
                    extra_keys = set(item.keys()) - WORKSPACE_EXAM_LINK_ALLOWED_FIELDS
                    built_e = build_exam_link(
                        item.get("exam_id"),
                        added_at=item.get("added_at"),
                        note=item.get("note", ""),
                    )
                    for k in extra_keys:
                        built_e[k] = item[k]
                    built_exam_links.append(built_e)
                else:
                    built_exam_links.append(item)

    return {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "workspace": built_ws,
        "material_links": built_links,
        "exam_links": built_exam_links,
    }


def validate_workspace_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """驗證單一學習資料夾主檔完整性（向後相容無 material_links / exam_links 欄位之舊主檔）"""
    errors: List[str] = []
    if not isinstance(bundle, dict):
        return {"valid": False, "errors": ["Workspace bundle 必須為 dict"]}

    extra_top = set(bundle.keys()) - WORKSPACE_BUNDLE_ALLOWED_FIELDS
    if extra_top:
        errors.append(f"Workspace bundle 包含未允許頂層欄位：{sorted(extra_top)}")

    sv = bundle.get("schema_version")
    if not _is_strict_int(sv) or sv < 1:
        errors.append(f"bundle schema_version 無效：{sv!r}")

    ws = bundle.get("workspace")
    if not isinstance(ws, dict):
        errors.append("Workspace bundle 缺少有效的 workspace 物件")
    else:
        errors.extend(validate_workspace(ws))

    # material_links 為可選欄位：舊版 Phase 1F-1 JSON 未包含此欄位時視為空清單（完全向後相容）
    if "material_links" in bundle:
        links = bundle.get("material_links")
        if not isinstance(links, list):
            errors.append("Workspace bundle.material_links 必須為 list")
        else:
            seen_material_ids = set()
            for idx, link in enumerate(links):
                link_errs = validate_material_link(link)
                for err in link_errs:
                    errors.append(f"material_links[{idx}]: {err}")
                if isinstance(link, dict) and is_valid_material_id(link.get("material_id")):
                    mid = link["material_id"]
                    if mid in seen_material_ids:
                        errors.append(f"material_links 出現重複的 material_id：{mid}")
                    else:
                        seen_material_ids.add(mid)

    # exam_links 為可選欄位：舊版 JSON 未包含此欄位時視為空清單（完全向後相容）
    if "exam_links" in bundle:
        elinks = bundle.get("exam_links")
        if not isinstance(elinks, list):
            errors.append("Workspace bundle.exam_links 必須為 list")
        else:
            seen_exam_ids = set()
            for idx, link in enumerate(elinks):
                link_errs = validate_exam_link(link)
                for err in link_errs:
                    errors.append(f"exam_links[{idx}]: {err}")
                if isinstance(link, dict) and is_valid_exam_id(link.get("exam_id")):
                    eid = link["exam_id"]
                    if eid in seen_exam_ids:
                        errors.append(f"exam_links 出現重複的 exam_id：{eid}")
                    else:
                        seen_exam_ids.add(eid)

    return {"valid": len(errors) == 0, "errors": errors}
