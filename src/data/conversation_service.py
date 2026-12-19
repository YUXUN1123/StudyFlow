# src/data/conversation_service.py
"""AI 學習助教對話管理服務層（Phase 1B：ConversationService 核心）

職責範圍（Phase 1B）：
1. 建立、讀取、列出與更新對話（透過 BaseConversationRepository，不直接碰 JSON 檔案）。
2. 新增使用者訊息、新增供應商中立 AI 回覆與附加來源（material / 預留 web）。
3. 依 sequence_no 嚴格排序取得對話訊息與歷史問答配對。
4. Request 狀態生命週期管理（pending / completed / failed）與相同 request_id 安全重試。
5. 雙層程序內併發鎖：嚴格遵守 Request Lock (conversation_id, request_id) →
   Per-Conversation Lock (conversation_id) → Repository Index Lock 單向加鎖順序，
   防止同一請求重複執行、防止不同請求互相覆蓋主檔，且不同對話間互不阻塞。

說明：
- 保持 AI Provider 中立，不寫死 Gemini／OpenAI／Anthropic，不依賴 QAService 或 Gradio。
- 單程序程序內鎖僅適用於單一 Python 程序內多執行緒；未來多程序部署須切換 SQLite／PostgreSQL Repository。
"""

import copy
import re
import threading
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from src.data.conversation_models import (
    VALID_AI_SOURCES,
    VALID_CLASSIFICATION_SOURCES,
    VALID_CONVERSATION_STATUSES,
    VALID_MODES,
    VALID_RESPONSE_STATUSES,
    VALID_TARGET_TYPES,
    VALID_TITLE_SOURCES,
    build_classification,
    build_conversation,
    build_material_source_from_chunk,
    build_message,
    build_message_source,
    build_request_state,
    build_thread_bundle,
    generate_auto_title,
    is_valid_workspace_id,
    map_qa_status,
    new_uuid,
    normalize_subject_key,
    utc_now_iso,
)

VALID_DISPLAY_MODES = ("general", "multilevel", "custom")
from src.data.conversation_repository import (
    BaseConversationRepository,
    JsonConversationRepository,
)


class ConversationServiceError(Exception):
    """ConversationService 基底例外"""


class ConversationNotFoundError(ConversationServiceError):
    """指定對話不存在時拋出"""


class ConversationValidationError(ConversationServiceError):
    """輸入參數、狀態轉換或對話／訊息關聯不合法時拋出"""


class _RefCountedLockRegistry:
    """以引用計數管理細粒度程序內鎖，避免長期執行累積閒置鎖物件"""

    def __init__(self, lock_factory: Callable[[], Any]) -> None:
        self._factory = lock_factory
        self._guard = threading.Lock()
        self._entries: Dict[Any, List[Any]] = {}

    @contextmanager
    def acquire(self, key: Any) -> Iterator[None]:
        with self._guard:
            entry = self._entries.get(key)
            if entry is None:
                entry = [self._factory(), 0]
                self._entries[key] = entry
            entry[1] += 1
            lock = entry[0]

        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._guard:
                cur = self._entries.get(key)
                if cur is not None:
                    cur[1] -= 1
                    if cur[1] <= 0:
                        del self._entries[key]


class ConversationService:
    """對話管理核心服務層（Phase 1B～1D）"""

    GENERIC_AI_ERROR_MESSAGE = "AI 助教服務暫時無法完成回答，請稍後重試。"

    _SENSITIVE_ERROR_PATTERNS = (
        (
            re.compile(
                r"(?i)(authorization\s*[:=]\s*['\"]?)(?:(?:bearer|basic|digest|token)\s+)?[^\s,;'\")\}\]]+"
            ),
            r"\1[REDACTED]",
        ),
        (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{6,}"), r"\1 [REDACTED]"),
        (re.compile(r"(?i)((?:set-)?cookie\s*[:=]\s*['\"]?)[^;\r\n'\"]+"), r"\1[REDACTED]"),
        (
            re.compile(
                r"(?i)((?:x-api-key|api[_-]?key|personal[_-]?key|access[_-]?token|"
                r"refresh[_-]?token|id[_-]?token|secret(?:[_-]?key)?|password|passwd|session[_-]?id|token)"
                r"\s*[:=]\s*['\"]?)[^\s&,'\";\)\}\]]+"
            ),
            r"\1[REDACTED]",
        ),
        (re.compile(r"(?i)([?&](?:key|api_key|apikey|token|access_token)=)[^&\s'\"]+"), r"\1[REDACTED]"),
        (re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}"), "[REDACTED]"),
        (re.compile(r"\bAIza[0-9A-Za-z_-]{16,}"), "[REDACTED]"),
        (re.compile(r"\bghp_[A-Za-z0-9]{16,}"), "[REDACTED]"),
    )

    def __init__(
        self,
        repository: Optional[BaseConversationRepository] = None,
        qa_service: Optional[Any] = None,
        workspace_validator: Optional[Callable[[str], bool]] = None,
        workspace_lock_provider: Optional[Callable[[], Any]] = None,
        workspace_material_ids_resolver: Optional[Callable[[str], List[str]]] = None,
        taxonomy_service: Optional[Any] = None,
    ) -> None:
        self._repository: BaseConversationRepository = (
            repository if repository is not None else JsonConversationRepository()
        )
        self._qa_service = qa_service
        self._workspace_validator: Optional[Callable[[str], bool]] = workspace_validator
        self._workspace_lock_provider: Optional[Callable[[], Any]] = workspace_lock_provider
        self._workspace_material_ids_resolver: Optional[Callable[[str], List[str]]] = (
            workspace_material_ids_resolver
        )
        self._taxonomy_service: Optional[Any] = taxonomy_service
        # 嚴格單向加鎖順序（避免跨服務與跨執行緒 AB-BA 死鎖）：
        # 1. WorkspaceService._lock（跨服務協調鎖，僅於建立／移動歸屬 Workspace 與刪除 Workspace 時取得，絕不包住慢速 AI handler）
        # 2. _request_locks[(conversation_id, request_id)]（與 WorkspaceService._lock 互不巢狀）
        # 3. _conversation_locks[conversation_id]
        # 4. Repository 內部 _index_lock
        self._request_locks = _RefCountedLockRegistry(threading.Lock)
        self._conversation_locks = _RefCountedLockRegistry(threading.RLock)

    @property
    def repository(self) -> BaseConversationRepository:
        return self._repository

    def set_workspace_validator(self, validator: Optional[Callable[[str], bool]]) -> None:
        """透過依賴注入設定活躍 Workspace 驗證函式（避免與 WorkspaceService 產生循環匯入）"""
        self._workspace_validator = validator

    def set_workspace_lock_provider(self, lock_provider: Optional[Callable[[], Any]]) -> None:
        """透過依賴注入設定 Workspace 協調鎖工廠（Context Manager），用於消除刪除與建立／移動之 TOCTOU 競態"""
        self._workspace_lock_provider = lock_provider

    def set_workspace_material_ids_resolver(
        self,
        resolver: Optional[Callable[[str], List[str]]],
    ) -> None:
        """透過依賴注入設定 Workspace 允許教材 ID 白名單解析器（於未持對話鎖時呼叫，遵守單向加鎖順序）"""
        self._workspace_material_ids_resolver = resolver

    def set_taxonomy_service(self, taxonomy_service: Optional[Any]) -> None:
        """透過依賴注入設定 Flexible Taxonomy 服務（選配，供科目／別名對齊與分類上下文解析）"""
        self._taxonomy_service = taxonomy_service

    def _resolve_workspace_allowed_material_ids(
        self,
        workspace_id: Optional[str],
        explicit_allowed_material_ids: Optional[List[str]] = None,
    ) -> Optional[List[str]]:
        """解析本次 QA 檢索允許之教材白名單（嚴格於未持對話鎖前呼叫，避免反序持鎖）

        - 若為 Workspace 對話且已註冊 resolver：由後端即時取得該資料夾允許之 material_ids（空資料夾回傳 []）。
        - 若為 Workspace 對話但尚未註冊 resolver：採 fail-closed（僅允許顯式白名單，否則回傳 []，絕不回退全域 None）。
        - 若呼叫端亦顯式傳入 explicit_allowed_material_ids：僅允許縮小範圍（與後端白名單取交集），絕不可越權放寬。
        - 若為全域對話（workspace_id 為空）且未傳入 explicit_allowed_material_ids：回傳 None，維持全域科目隔離。
        """
        clean_wid = str(workspace_id or "").strip() if isinstance(workspace_id, str) else ""

        normalized_explicit: Optional[List[str]] = None
        if explicit_allowed_material_ids is not None:
            if isinstance(explicit_allowed_material_ids, (str, bytes)):
                raise ConversationValidationError(
                    "allowed_material_ids 必須為教材 ID 列表，不可為單一字串"
                )
            normalized_explicit = []
            seen_exp = set()
            for item in explicit_allowed_material_ids:
                if isinstance(item, str) and item.strip() and item.strip() not in seen_exp:
                    seen_exp.add(item.strip())
                    normalized_explicit.append(item.strip())

        if clean_wid:
            if self._workspace_material_ids_resolver is not None:
                ws_allowed = [
                    str(m).strip()
                    for m in (self._workspace_material_ids_resolver(clean_wid) or [])
                    if isinstance(m, str) and m.strip()
                ]
                if normalized_explicit is not None:
                    ws_set = set(ws_allowed)
                    return [m for m in normalized_explicit if m in ws_set]
                return ws_allowed
            # Fail-closed：Workspace 對話缺少 resolver 時絕不退回 None（全域模式）
            return normalized_explicit if normalized_explicit is not None else []

        return normalized_explicit

    def _acquire_workspace_lock(self):
        """取得跨服務 Workspace 協調鎖；未註冊時回傳無操作 context manager"""
        provider = self._workspace_lock_provider
        return provider() if provider is not None else nullcontext()

    @staticmethod
    def _has_nonempty_workspace_id(workspace_id: Optional[str]) -> bool:
        """檢查 workspace_id 型別並判斷是否指定了非空目標 Workspace"""
        if workspace_id is None:
            return False
        if not isinstance(workspace_id, str):
            raise ConversationValidationError(f"workspace_id 必須為字串或 None：{workspace_id!r}")
        return bool(workspace_id.strip())

    def _resolve_and_validate_workspace_id(
        self,
        workspace_id: Optional[str],
        *,
        workspace_validator: Optional[Callable[[str], bool]] = None,
    ) -> Optional[str]:
        """驗證目標 workspace_id（None／空字串代表全域；非空值須符合安全格式且 Workspace 存在並為 active）"""
        if workspace_id is None:
            return None
        if not isinstance(workspace_id, str):
            raise ConversationValidationError(f"workspace_id 必須為字串或 None：{workspace_id!r}")
        clean_wid = workspace_id.strip()
        if not clean_wid:
            return None
        if not is_valid_workspace_id(clean_wid):
            raise ConversationValidationError(f"無效或不安全的 workspace_id：{workspace_id!r}")

        validator = workspace_validator if workspace_validator is not None else self._workspace_validator
        if validator is None:
            raise ConversationValidationError(
                "未設定 Workspace 驗證器，無法驗證目標資料夾是否存在且為進行中狀態"
            )
        if not validator(clean_wid):
            raise ConversationValidationError(
                f"目標學習資料夾不存在、已封存或已刪除，無法歸屬：{clean_wid}"
            )
        return clean_wid

    @classmethod
    def _sanitize_error_text(
        cls,
        raw_text: Any,
        extra_secrets: Optional[List[str]] = None,
        max_len: int = 300,
    ) -> str:
        """對診斷／錯誤訊息進行敏感資訊遮罩，遮罩流程異常時安全降級回傳固定代碼"""
        try:
            text = str(raw_text or "").replace("\r", " ").replace("\n", " ").strip()
            if not text:
                return "UNKNOWN_ERROR"

            for secret in extra_secrets or []:
                sec = str(secret or "").strip()
                if len(sec) >= 4 and sec in text:
                    text = text.replace(sec, "[REDACTED]")

            for pattern, replacement in cls._SENSITIVE_ERROR_PATTERNS:
                text = pattern.sub(replacement, text)

            text = re.sub(r"\s+", " ", text).strip()
            return text[:max_len] if text else "UNKNOWN_ERROR"
        except Exception:
            return "ERROR_SANITIZATION_FALLBACK"

    @classmethod
    def _build_safe_qa_diagnostic(
        cls,
        exc: Exception,
        extra_secrets: Optional[List[str]] = None,
    ) -> str:
        """以嚴格白名單產出受控診斷碼（僅含分類碼、例外類別與可選標準 HTTP 狀態碼）

        絕不將原始例外字串、Prompt、教材原文、使用者問題、HTTP Payload 或本機路徑寫入磁碟。
        若遮罩或解析過程發生任何異常，一律安全降級為固定分類碼。
        """
        try:
            raw_type = type(exc).__name__
            exc_type = (
                raw_type
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", raw_type)
                else "Exception"
            )
            try:
                raw_str = str(exc) or ""
            except Exception:
                return f"QA_EXECUTION_ERROR ({exc_type})"

            sanitized_probe = cls._sanitize_error_text(
                raw_str, extra_secrets=extra_secrets, max_len=500
            )
            if sanitized_probe == "ERROR_SANITIZATION_FALLBACK":
                return f"QA_EXECUTION_ERROR ({exc_type})"

            has_redacted = "[REDACTED]" in sanitized_probe
            lower_probe = sanitized_probe.lower()

            http_match = re.search(
                r"\b(?:http\s*)?(400|401|403|404|408|429|500|502|503|504)\b",
                lower_probe,
            )
            http_code = http_match.group(1) if http_match else None

            if http_code in ("401", "403") or any(
                k in lower_probe
                for k in ("unauthorized", "forbidden", "invalid api key", "權限不足", "api key 無效")
            ):
                code = "QA_AUTH_ERROR"
            elif http_code == "429" or any(
                k in lower_probe for k in ("rate limit", "too many requests", "quota", "額度不足")
            ):
                code = "QA_RATE_LIMIT"
            elif http_code in ("500", "502", "503", "504") or any(
                k in lower_probe for k in ("service unavailable", "暫時無法使用")
            ):
                code = "QA_UPSTREAM_UNAVAILABLE"
            elif (
                isinstance(exc, TimeoutError)
                or http_code == "408"
                or "timeout" in lower_probe
                or "逾時" in lower_probe
            ):
                code = "QA_TIMEOUT_ERROR"
            elif isinstance(exc, ConnectionError) or any(
                k in lower_probe for k in ("connection", "network", "網路連線")
            ):
                code = "QA_NETWORK_ERROR"
            elif any(
                k in lower_probe
                for k in ("qa_invalid_response", "回傳格式無效", "有效回答", "無效的 status")
            ):
                code = "QA_INVALID_RESPONSE"
            else:
                code = "QA_EXECUTION_ERROR"

            detail = f"{exc_type}, HTTP {http_code}" if http_code else exc_type
            suffix = " [REDACTED]" if has_redacted else ""
            return f"{code} ({detail}){suffix}"
        except Exception:
            return "QA_EXECUTION_ERROR"

    # ==================== 內部共用輔助 ====================

    @staticmethod
    def _next_sequence_no(messages: List[Dict[str, Any]]) -> int:
        if not messages:
            return 1
        return max(int(m.get("sequence_no", 0)) for m in messages) + 1

    @staticmethod
    def _refresh_conversation_summary(bundle: Dict[str, Any], now_iso: Optional[str] = None) -> None:
        """依據有效（未軟刪）訊息重算 Conversation.message_count、last_message_preview 與 updated_at"""
        conv = bundle["conversation"]
        active_msgs = [m for m in bundle.get("messages", []) if not m.get("is_deleted", False)]
        active_msgs.sort(key=lambda m: (m.get("sequence_no", 0), m.get("created_at", "")))
        conv["message_count"] = len(active_msgs)
        if active_msgs:
            last_text = str(active_msgs[-1].get("content") or "").strip().replace("\n", " ")
            conv["last_message_preview"] = (
                last_text[:80].rstrip() + "…" if len(last_text) > 80 else last_text
            )
        else:
            conv["last_message_preview"] = ""
        conv["updated_at"] = now_iso or utc_now_iso()

    @staticmethod
    def _sort_messages(
        messages: List[Dict[str, Any]],
        include_deleted: bool = False,
    ) -> List[Dict[str, Any]]:
        filtered = [
            copy.deepcopy(m)
            for m in (messages or [])
            if include_deleted or not m.get("is_deleted", False)
        ]
        filtered.sort(key=lambda m: (m.get("sequence_no", 0), m.get("created_at", "")))
        return filtered

    @staticmethod
    def _group_sources_by_message(
        sources: List[Dict[str, Any]],
        valid_message_ids: Optional[set] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for src in sources or []:
            mid = src.get("message_id")
            if valid_message_ids is not None and mid not in valid_message_ids:
                continue
            grouped.setdefault(mid, []).append(copy.deepcopy(src))
        for mid in grouped:
            grouped[mid].sort(key=lambda s: (s.get("rank", 0), s.get("created_at", "")))
        return grouped

    @staticmethod
    def _is_conversation_deleted(conv: Dict[str, Any]) -> bool:
        return conv.get("status") == "deleted" or bool(str(conv.get("deleted_at") or "").strip())

    @staticmethod
    def _is_conversation_archived(conv: Dict[str, Any]) -> bool:
        return conv.get("status") == "archived" or bool(str(conv.get("archived_at") or "").strip())

    @classmethod
    def _ensure_active_conversation(cls, conv: Dict[str, Any], action_desc: str) -> None:
        """於 Per-Conversation Lock 內強制驗證對話為 active，禁止對已封存或已軟刪對話執行一般寫入"""
        if cls._is_conversation_deleted(conv):
            raise ConversationValidationError(f"對話已軟刪除，無法{action_desc}")
        if cls._is_conversation_archived(conv):
            raise ConversationValidationError(f"對話已封存，請先還原後再{action_desc}")

    def _mutate_thread(
        self,
        conversation_id: str,
        mutator: Callable[[Dict[str, Any]], Tuple[Optional[Dict[str, Any]], Any]],
    ) -> Tuple[Any, Optional[Dict[str, Any]]]:
        """在 Per-Conversation Lock 保護下執行單對話 Read-Modify-Write，確保不同請求互不覆蓋。
        若 mutator 回傳 updated_bundle 為 None，表示無實際變更，略過磁碟寫入。
        """
        cid = (conversation_id or "").strip()
        if not cid:
            raise ConversationValidationError("conversation_id 不得為空")

        with self._conversation_locks.acquire(cid):
            loaded = self._repository.load_thread(cid)
            if loaded is None:
                raise ConversationNotFoundError(f"找不到對話：{cid}")

            working = copy.deepcopy(loaded)
            updated_bundle, result = mutator(working)
            if updated_bundle is None:
                return result, None
            try:
                save_info = self._repository.save_thread(updated_bundle)
            except ValueError as exc:
                raise ConversationValidationError(str(exc)) from exc
            return result, save_info

    # ==================== 1~4. 對話 CRUD ====================

    def create_conversation(
        self,
        title: Optional[str] = None,
        first_question: str = "",
        summary: str = "",
        subject_hint: str = "",
        default_mode: str = "hybrid_tutor",
        conversation_id: Optional[str] = None,
        title_source: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """建立新對話並透過 Repository 持久化（同時建立對話層級初始分類紀錄，可選歸屬於指定 Workspace）"""
        mode_clean = (default_mode or "hybrid_tutor").strip()
        if mode_clean not in VALID_MODES:
            raise ConversationValidationError(f"無效的 default_mode：{default_mode}")

        conv_id = (conversation_id or new_uuid()).strip()
        if not conv_id:
            raise ConversationValidationError("conversation_id 不得為空")

        has_target_ws = self._has_nonempty_workspace_id(workspace_id)

        if title is not None and str(title).strip():
            resolved_title = str(title).strip()
            resolved_title_source = (title_source or "user").strip()
        else:
            resolved_title = generate_auto_title(first_question)
            resolved_title_source = (title_source or "auto_rule").strip()

        if resolved_title_source not in VALID_TITLE_SOURCES:
            raise ConversationValidationError(f"無效的 title_source：{resolved_title_source}")

        now = utc_now_iso()
        subject_clean = (subject_hint or "").strip()

        ws_lock_ctx = self._acquire_workspace_lock() if has_target_ws else nullcontext()
        with ws_lock_ctx:
            resolved_wid = self._resolve_and_validate_workspace_id(workspace_id)

            with self._conversation_locks.acquire(conv_id):
                if self._repository.thread_exists(conv_id):
                    raise ConversationValidationError(f"對話 ID 已存在：{conv_id}")

                conv = build_conversation({
                    "conversation_id": conv_id,
                    "workspace_id": resolved_wid,
                    "title": resolved_title,
                    "title_source": resolved_title_source,
                    "summary": (summary or "").strip(),
                    "status": "active",
                    "subject_hint": subject_clean,
                    "default_mode": mode_clean,
                    "message_count": 0,
                    "last_message_preview": "",
                    "created_at": now,
                    "updated_at": now,
                })

                conv_cls = build_classification({
                    "conversation_id": conv_id,
                    "target_type": "conversation",
                    "target_id": conv_id,
                    "subject": subject_clean,
                    "subject_key": normalize_subject_key(subject_clean),
                    "source": "user" if subject_clean else "unclassified",
                    "confidence": 1.0 if subject_clean else None,
                    "is_user_modified": False,
                    "created_at": now,
                    "updated_at": now,
                })

                bundle = build_thread_bundle(
                    conversation=conv,
                    messages=[],
                    sources=[],
                    classifications=[conv_cls],
                    requests={},
                )
                try:
                    save_info = self._repository.save_thread(bundle)
                except ValueError as exc:
                    raise ConversationValidationError(str(exc)) from exc

        return {
            "conversation": bundle["conversation"],
            "classification": bundle["classifications"][0],
            "save_info": save_info,
        }

    def get_conversation(
        self,
        conversation_id: str,
        include_deleted_messages: bool = False,
        include_deleted_conversation: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """取得單一對話完整資料（預設排除已軟刪除對話；訊息依 sequence_no 嚴格排序，來源依 rank 排序）"""
        cid = (conversation_id or "").strip()
        if not cid:
            return None

        bundle = self._repository.load_thread(cid)
        if bundle is None:
            return None

        conv = bundle["conversation"]
        if not include_deleted_conversation and self._is_conversation_deleted(conv):
            return None

        sorted_msgs = self._sort_messages(
            bundle.get("messages", []),
            include_deleted=include_deleted_messages,
        )
        valid_mids = {m["message_id"] for m in sorted_msgs}
        sources_by_msg = self._group_sources_by_message(
            bundle.get("sources", []),
            valid_message_ids=valid_mids,
        )
        flat_sources = [s for m in sorted_msgs for s in sources_by_msg.get(m["message_id"], [])]

        conv_copy = copy.deepcopy(conv)
        # 舊版 JSON 缺少 workspace_id 時，讀取一律安全預設為 None（全域對話）
        conv_copy.setdefault("workspace_id", None)
        conv_copy.setdefault("owner_user_id", None)

        return {
            "conversation": conv_copy,
            "messages": sorted_msgs,
            "sources": flat_sources,
            "sources_by_message": sources_by_msg,
            "classifications": copy.deepcopy(bundle.get("classifications", [])),
            "requests": copy.deepcopy(bundle.get("requests", {})),
        }

    def list_conversations(
        self,
        include_deleted: bool = False,
        status: Optional[str] = None,
        subject: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """取得對話列表（依 updated_at 降冪排序，支援狀態、科目、Workspace 範圍篩選與分頁）"""
        if status is not None and status not in VALID_CONVERSATION_STATUSES:
            raise ConversationValidationError(f"無效的 status 篩選條件：{status}")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ConversationValidationError(f"offset 必須為 >= 0 的整數：{offset!r}")
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 0):
            raise ConversationValidationError(f"limit 必須為 >= 0 的整數或 None：{limit!r}")
        if global_only and workspace_id is not None and str(workspace_id).strip():
            raise ConversationValidationError("不可同時指定 workspace_id 與 global_only=True")

        entries = self._repository.list_index_entries(
            include_deleted=include_deleted or (status == "deleted")
        )
        # 舊索引項目若缺少 workspace_id，統一正規化為 None
        normalized_entries: List[Dict[str, Any]] = []
        for e in entries:
            item = dict(e)
            item.setdefault("workspace_id", None)
            normalized_entries.append(item)
        entries = normalized_entries

        if status is not None:
            entries = [e for e in entries if e.get("status") == status]

        if global_only:
            entries = [e for e in entries if e.get("workspace_id") is None]
        elif workspace_id is not None and str(workspace_id).strip():
            target_wid = str(workspace_id).strip()
            entries = [e for e in entries if e.get("workspace_id") == target_wid]

        if subject is not None and str(subject).strip():
            clean_subj_filter = str(subject).strip()
            if self._taxonomy_service is not None:
                from src.data.taxonomy_resolver import TaxonomyResolver

                resolver = TaxonomyResolver(self._taxonomy_service)
                filtered_entries: List[Dict[str, Any]] = []
                for e in entries:
                    entry_subj = str(
                        (e.get("classification") or {}).get("subject")
                        or (e.get("classification") or {}).get("subject_key")
                        or e.get("subject_hint")
                        or ""
                    ).strip()
                    if resolver.is_subject_match(
                        clean_subj_filter,
                        entry_subj,
                        workspace_id=e.get("workspace_id"),
                        allow_legacy_seq_compat=True,
                    ):
                        filtered_entries.append(e)
                entries = filtered_entries
            else:
                target_key = normalize_subject_key(clean_subj_filter)
                entries = [
                    e
                    for e in entries
                    if normalize_subject_key(
                        (e.get("classification") or {}).get("subject_key")
                        or (e.get("classification") or {}).get("subject")
                        or ""
                    ) == target_key
                ]

        if offset > 0:
            entries = entries[offset:]
        if limit is not None:
            entries = entries[:limit]
        return entries

    def list_workspace_conversations(
        self,
        workspace_id: str,
        status: Optional[str] = None,
        subject: Optional[str] = None,
        include_deleted: bool = False,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """列出指定 Workspace 的對話"""
        clean_wid = str(workspace_id or "").strip()
        if not clean_wid:
            raise ConversationValidationError("workspace_id 不得為空")
        return self.list_conversations(
            include_deleted=include_deleted,
            status=status,
            subject=subject,
            limit=limit,
            offset=offset,
            workspace_id=clean_wid,
        )

    def list_global_conversations(
        self,
        status: Optional[str] = None,
        subject: Optional[str] = None,
        include_deleted: bool = False,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """僅列出未歸屬於任何 Workspace 的全域對話（workspace_id=None）"""
        return self.list_conversations(
            include_deleted=include_deleted,
            status=status,
            subject=subject,
            limit=limit,
            offset=offset,
            global_only=True,
        )

    def list_all_conversations(
        self,
        status: Optional[str] = None,
        subject: Optional[str] = None,
        include_deleted: bool = False,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """列出全部對話（包含資料夾內與全域對話，各筆附帶 workspace_id 以辨識所屬資料夾）"""
        return self.list_conversations(
            include_deleted=include_deleted,
            status=status,
            subject=subject,
            limit=limit,
            offset=offset,
        )

    def list_active_conversations(
        self,
        subject: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """僅查詢進行中的一般對話（不含封存與軟刪除，依 updated_at 由新到舊排序）"""
        return self.list_conversations(
            include_deleted=False,
            status="active",
            subject=subject,
            limit=limit,
            offset=offset,
            workspace_id=workspace_id,
            global_only=global_only,
        )

    def list_archived_conversations(
        self,
        subject: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """僅查詢已封存對話（與一般對話分開查詢，絕不含軟刪除對話）"""
        return self.list_conversations(
            include_deleted=False,
            status="archived",
            subject=subject,
            limit=limit,
            offset=offset,
            workspace_id=workspace_id,
            global_only=global_only,
        )

    def query_conversation_history(
        self,
        status: str = "active",
        subject: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> Dict[str, Any]:
        """分頁查詢一般或封存歷史對話（明確禁止查詢軟刪除對話），支援可選 Workspace 篩選"""
        if status not in ("active", "archived"):
            raise ConversationValidationError(
                f"歷史紀錄查詢僅允許 status 為 active 或 archived，不可為：{status}"
            )
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ConversationValidationError(f"limit 必須為 >= 1 的整數：{limit!r}")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ConversationValidationError(f"offset 必須為 >= 0 的整數：{offset!r}")

        all_matched = self.list_conversations(
            include_deleted=False,
            status=status,
            subject=subject,
            limit=None,
            offset=0,
            workspace_id=workspace_id,
            global_only=global_only,
        )
        total = len(all_matched)
        page_items = all_matched[offset : offset + limit]
        return {
            "items": page_items,
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": (offset + len(page_items)) < total,
        }

    def move_conversation_to_workspace(
        self,
        conversation_id: str,
        target_workspace_id: Optional[str],
        *,
        workspace_validator: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, Any]:
        """將進行中的 Conversation 移入指定 Workspace 或移回全域（target_workspace_id=None）

        嚴格規則：
        - 僅允許移動 active、未刪除的對話；archived 必須先 restore；deleted 不可移動。
        - 指定目標 workspace_id 時，在 Workspace 協調鎖保護下驗證該 Workspace 存在且為 active 並完成對話落盤，
          徹底消除與 delete_workspace 併發執行時的 TOCTOU 競態。
        - 不得更動原本的訊息、歷史、分類、來源、標題或 Request 狀態。
        """
        has_target_ws = self._has_nonempty_workspace_id(target_workspace_id)
        ws_lock_ctx = self._acquire_workspace_lock() if has_target_ws else nullcontext()

        with ws_lock_ctx:
            resolved_wid = self._resolve_and_validate_workspace_id(
                target_workspace_id,
                workspace_validator=workspace_validator,
            )

            def _mutate(bundle: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
                conv = bundle["conversation"]
                self._ensure_active_conversation(conv, "移動至學習資料夾")
                previous_wid = conv.get("workspace_id")
                if previous_wid == resolved_wid:
                    conv_out = copy.deepcopy(conv)
                    conv_out.setdefault("workspace_id", None)
                    return None, {
                        "conversation": conv_out,
                        "previous_workspace_id": previous_wid,
                        "moved": False,
                    }
                conv["workspace_id"] = resolved_wid
                conv["updated_at"] = utc_now_iso()
                return bundle, {
                    "conversation": copy.deepcopy(conv),
                    "previous_workspace_id": previous_wid,
                    "moved": True,
                }

            res, save_info = self._mutate_thread(conversation_id, _mutate)
            res["save_info"] = save_info
            return res

    def _detach_conversation_from_workspace_for_deletion(
        self,
        conversation_id: str,
        *,
        expected_workspace_id: str,
    ) -> Dict[str, Any]:
        """內部系統專用非破壞性解綁：僅供 WorkspaceService.delete_workspace() 呼叫

        - 必須提供非空 expected_workspace_id，僅當對話目前仍歸屬於該資料夾時才解綁至全域（workspace_id=None）。
        - 保留原對話完整狀態（active／archived／deleted）、訊息、來源、分類與請求紀錄，絕不刪除對話主檔。
        - 已封存（archived）與已軟刪除（deleted）對話解綁時，嚴格保留其原始 updated_at、archived_at、deleted_at 不變。
        """
        if not isinstance(expected_workspace_id, str) or not expected_workspace_id.strip():
            raise ConversationValidationError("系統解綁必須提供非空的 expected_workspace_id")
        expected_clean = expected_workspace_id.strip()

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
            conv = bundle["conversation"]
            current_wid = conv.get("workspace_id")
            if current_wid != expected_clean:
                return None, {
                    "conversation": copy.deepcopy(conv),
                    "detached": False,
                    "previous_workspace_id": current_wid,
                }
            conv["workspace_id"] = None
            # 僅 active 對話更新 updated_at；archived 與 deleted 嚴格保留原 updated_at／archived_at／deleted_at
            if (
                conv.get("status") == "active"
                and not self._is_conversation_deleted(conv)
                and not self._is_conversation_archived(conv)
            ):
                conv["updated_at"] = utc_now_iso()
            return bundle, {
                "conversation": copy.deepcopy(conv),
                "detached": True,
                "previous_workspace_id": current_wid,
            }

        res, save_info = self._mutate_thread(conversation_id, _mutate)
        res["save_info"] = save_info
        return res

    def update_conversation(
        self,
        conversation_id: str,
        title: Optional[str] = None,
        title_source: Optional[str] = None,
        summary: Optional[str] = None,
        subject_hint: Optional[str] = None,
        default_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """更新對話中繼資料（在 Per-Conversation Lock 保護下執行；使用者手動標題不受系統自動覆蓋）"""
        if default_mode is not None and default_mode not in VALID_MODES:
            raise ConversationValidationError(f"無效的 default_mode：{default_mode}")
        if title_source is not None and title_source not in VALID_TITLE_SOURCES:
            raise ConversationValidationError(f"無效的 title_source：{title_source}")

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
            conv = bundle["conversation"]
            self._ensure_active_conversation(conv, "修改對話資料")
            changed = False

            if title is not None:
                clean_title = str(title).strip()
                if not clean_title:
                    raise ConversationValidationError("對話標題不得為空")
                next_source = title_source or "user"
                # 保護使用者手動命名不被 auto_rule 或 auto_llm 系統自動覆蓋
                if not (
                    conv.get("title_source") == "user"
                    and next_source in ("auto_rule", "auto_llm")
                ):
                    if conv.get("title") != clean_title or conv.get("title_source") != next_source:
                        conv["title"] = clean_title
                        conv["title_source"] = next_source
                        changed = True

            if summary is not None:
                clean_summary = str(summary).strip()
                if conv.get("summary", "") != clean_summary:
                    conv["summary"] = clean_summary
                    changed = True

            if subject_hint is not None:
                clean_hint = str(subject_hint).strip()
                if conv.get("subject_hint", "") != clean_hint:
                    conv["subject_hint"] = clean_hint
                    changed = True
                # 確保 subject_hint 與對話層級 Classification.subject 一致不致分歧
                cid = conv["conversation_id"]
                conv_cls = next(
                    (
                        c
                        for c in bundle["classifications"]
                        if c.get("target_type") == "conversation" and c.get("target_id") == cid
                    ),
                    None,
                )
                hint_key = normalize_subject_key(clean_hint)
                if conv_cls is None:
                    now_sync = utc_now_iso()
                    bundle["classifications"].append(
                        build_classification({
                            "conversation_id": cid,
                            "target_type": "conversation",
                            "target_id": cid,
                            "subject": clean_hint,
                            "subject_key": hint_key,
                            "source": "user" if clean_hint else "unclassified",
                            "confidence": 1.0 if clean_hint else None,
                            "is_user_modified": False,
                            "created_at": now_sync,
                            "updated_at": now_sync,
                        })
                    )
                    changed = True
                elif (
                    conv_cls.get("subject", "") != clean_hint
                    or conv_cls.get("subject_key", "") != hint_key
                ):
                    conv_cls["subject"] = clean_hint
                    conv_cls["subject_key"] = hint_key
                    if clean_hint:
                        conv_cls["source"] = "user"
                        conv_cls["confidence"] = 1.0
                    conv_cls["updated_at"] = utc_now_iso()
                    changed = True

            if default_mode is not None and conv.get("default_mode") != default_mode:
                conv["default_mode"] = default_mode
                changed = True

            if not changed:
                return None, copy.deepcopy(conv)

            conv["updated_at"] = utc_now_iso()
            return bundle, copy.deepcopy(conv)

        updated_conv, save_info = self._mutate_thread(conversation_id, _mutate)
        return {"conversation": updated_conv, "save_info": save_info}

    def rename_conversation(self, conversation_id: str, new_title: str) -> Dict[str, Any]:
        """由使用者手動重新命名對話，標記 title_source='user' 防止系統後續覆蓋"""
        return self.update_conversation(
            conversation_id=conversation_id,
            title=new_title,
            title_source="user",
        )

    # ==================== 5~7. 訊息與歷史紀錄 ====================

    def _build_sources_for_message(
        self,
        raw_sources: Optional[List[Dict[str, Any]]],
        message_id: str,
        conversation_id: str,
    ) -> List[Dict[str, Any]]:
        built: List[Dict[str, Any]] = []
        for idx, raw_s in enumerate(raw_sources or [], start=1):
            if not isinstance(raw_s, dict):
                raise ConversationValidationError("每筆 source 必須為 dict")
            src_type = str(raw_s.get("source_type") or "material").strip().lower()
            rank = raw_s.get("rank", idx)
            if src_type == "material" and "full_text" in raw_s:
                built.append(
                    build_material_source_from_chunk(
                        raw_s,
                        message_id=message_id,
                        conversation_id=conversation_id,
                        rank=rank,
                    )
                )
            else:
                payload = dict(raw_s)
                payload["message_id"] = message_id
                payload["conversation_id"] = conversation_id
                payload.setdefault("rank", idx)
                built.append(build_message_source(payload))
        return built

    def add_user_message(
        self,
        conversation_id: str,
        content: str,
        request_id: Optional[str] = None,
        mode: Optional[str] = None,
        intent: Optional[Dict[str, Any]] = None,
        create_request_state: bool = False,
    ) -> Dict[str, Any]:
        """於指定對話新增使用者訊息（可選同步建立 pending Request 紀錄）"""
        clean_content = (content or "").strip()
        if not clean_content:
            raise ConversationValidationError("使用者訊息內容不得為空")
        if mode is not None and mode not in VALID_MODES:
            raise ConversationValidationError(f"無效的 mode：{mode}")

        resolved_req_id = (request_id or "").strip() or (new_uuid() if create_request_state else None)

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            conv = bundle["conversation"]
            self._ensure_active_conversation(conv, "新增訊息")

            now = utc_now_iso()
            messages = bundle["messages"]
            requests_map = bundle["requests"]

            if resolved_req_id and resolved_req_id in requests_map:
                raise ConversationValidationError(f"request_id 已存在，請使用重試流程：{resolved_req_id}")

            msg = build_message({
                "conversation_id": conv["conversation_id"],
                "sequence_no": self._next_sequence_no(messages),
                "role": "user",
                "content": clean_content,
                "parent_message_id": None,
                "request_id": resolved_req_id,
                "mode": mode,
                "intent": intent,
                "created_at": now,
            })
            messages.append(msg)

            # 若對話仍為預設「未命名對話」且未經使用者手動命名，依初次提問自動產生標題
            if conv.get("title") == "未命名對話" and conv.get("title_source") == "auto_rule":
                conv["title"] = generate_auto_title(clean_content)

            req_obj = None
            if create_request_state and resolved_req_id:
                req_obj = build_request_state({
                    "request_id": resolved_req_id,
                    "status": "pending",
                    "user_message_id": msg["message_id"],
                    "assistant_message_id": None,
                    "error_message": None,
                    "created_at": now,
                    "updated_at": now,
                })
                requests_map[resolved_req_id] = req_obj

            self._refresh_conversation_summary(bundle, now_iso=now)
            return bundle, {
                "message": copy.deepcopy(msg),
                "request": copy.deepcopy(req_obj),
                "conversation": copy.deepcopy(conv),
            }

        res, save_info = self._mutate_thread(conversation_id, _mutate)
        res["save_info"] = save_info
        return res

    def add_assistant_message(
        self,
        conversation_id: str,
        content: str,
        parent_message_id: str,
        request_id: Optional[str] = None,
        response_status: str = "cloud_ai_success",
        raw_qa_status: Optional[str] = None,
        mode: Optional[str] = None,
        ai_source: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        used_cloud_ai: bool = False,
        intent: Optional[Dict[str, Any]] = None,
        quality_check: Optional[Dict[str, Any]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """於指定對話新增供應商中立 AI 回覆，嚴格驗證 parent_message_id 與 request_id 關聯"""
        clean_content = (content or "").strip()
        if not clean_content:
            raise ConversationValidationError("AI 回覆內容不得為空")
        clean_parent_id = (parent_message_id or "").strip()
        if not clean_parent_id:
            raise ConversationValidationError("AI 回覆必須指定有效的 parent_message_id")

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            conv = bundle["conversation"]
            self._ensure_active_conversation(conv, "新增 AI 回覆")

            messages = bundle["messages"]
            msg_by_id = {m["message_id"]: m for m in messages}
            parent_msg = msg_by_id.get(clean_parent_id)
            if parent_msg is None:
                raise ConversationValidationError(
                    f"parent_message_id 不存在於對話 {conv['conversation_id']} 中：{clean_parent_id}"
                )
            if parent_msg.get("role") != "user":
                raise ConversationValidationError(
                    f"AI 回覆的 parent_message_id 必須指向 user 訊息，實際為：{parent_msg.get('role')}"
                )
            if parent_msg.get("is_deleted", False):
                raise ConversationValidationError(
                    f"無法回覆已軟刪除的使用者訊息：{clean_parent_id}"
                )

            resolved_req_id = (request_id or "").strip() or parent_msg.get("request_id")
            if resolved_req_id and parent_msg.get("request_id") and resolved_req_id != parent_msg.get("request_id"):
                raise ConversationValidationError(
                    f"AI 回覆的 request_id ({resolved_req_id}) 與原使用者訊息 ({parent_msg.get('request_id')}) 不一致"
                )

            now = utc_now_iso()
            asst_msg = build_message({
                "conversation_id": conv["conversation_id"],
                "sequence_no": self._next_sequence_no(messages),
                "role": "assistant",
                "content": clean_content,
                "parent_message_id": clean_parent_id,
                "request_id": resolved_req_id,
                "response_status": response_status,
                "raw_qa_status": raw_qa_status,
                "mode": mode,
                "ai_source": ai_source,
                "provider": provider,
                "model": model,
                "used_cloud_ai": used_cloud_ai,
                "intent": intent,
                "quality_check": quality_check,
                "created_at": now,
            })

            built_sources = self._build_sources_for_message(
                sources,
                message_id=asst_msg["message_id"],
                conversation_id=conv["conversation_id"],
            )

            messages.append(asst_msg)
            bundle["sources"].extend(built_sources)

            req_obj = None
            if resolved_req_id and resolved_req_id in bundle["requests"]:
                existing_req = bundle["requests"][resolved_req_id]
                if existing_req.get("user_message_id") != clean_parent_id:
                    raise ConversationValidationError(
                        f"request {resolved_req_id} 綁定的 user_message_id 與 parent_message_id 不一致"
                    )
                req_obj = build_request_state({
                    "request_id": resolved_req_id,
                    "status": "completed",
                    "user_message_id": clean_parent_id,
                    "assistant_message_id": asst_msg["message_id"],
                    # 保留先前失敗紀錄（若有），絕不破壞既有 error_message
                    "error_message": existing_req.get("error_message"),
                    "created_at": existing_req.get("created_at", now),
                    "updated_at": now,
                })
                bundle["requests"][resolved_req_id] = req_obj

            self._refresh_conversation_summary(bundle, now_iso=now)
            return bundle, {
                "message": copy.deepcopy(asst_msg),
                "sources": copy.deepcopy(built_sources),
                "request": copy.deepcopy(req_obj),
                "conversation": copy.deepcopy(conv),
            }

        res, save_info = self._mutate_thread(conversation_id, _mutate)
        res["save_info"] = save_info
        return res

    def get_messages(
        self,
        conversation_id: str,
        include_deleted: bool = False,
        include_sources: bool = False,
    ) -> List[Dict[str, Any]]:
        """依 sequence_no 嚴格排序取得對話訊息清單"""
        conv_data = self.get_conversation(
            conversation_id,
            include_deleted_messages=include_deleted,
        )
        if conv_data is None:
            raise ConversationNotFoundError(f"找不到對話：{conversation_id}")

        messages = conv_data["messages"]
        if include_sources:
            src_map = conv_data["sources_by_message"]
            for m in messages:
                m["sources"] = src_map.get(m["message_id"], [])
        return messages

    def get_conversation_history(
        self,
        conversation_id: str,
        max_turns: int = 5,
    ) -> List[Dict[str, str]]:
        """依 sequence_no 配對有效問答，回傳最近 max_turns 輪 [{user, assistant}] 歷史紀錄"""
        if max_turns <= 0:
            return []
        messages = self.get_messages(conversation_id, include_deleted=False)
        msg_by_id = {m["message_id"]: m for m in messages}

        turns: List[Dict[str, str]] = []
        for m in messages:
            if m.get("role") != "assistant":
                continue
            parent_id = m.get("parent_message_id")
            user_msg = msg_by_id.get(parent_id) if parent_id else None
            if user_msg is None or user_msg.get("role") != "user":
                continue
            turns.append({
                "user": user_msg.get("content", ""),
                "assistant": m.get("content", ""),
            })

        return turns[-max_turns:]

    # ==================== 8~9. Request 狀態管理與安全重試 ====================

    def get_request_state(
        self,
        conversation_id: str,
        request_id: str,
        include_deleted_conversation: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """查詢指定對話中單一 request_id 的最新狀態（預設排除已軟刪除對話，與 get_conversation 一致）"""
        cid = (conversation_id or "").strip()
        rid = (request_id or "").strip()
        if not cid or not rid:
            return None
        bundle = self._repository.load_thread(cid)
        if bundle is None:
            return None
        conv = bundle.get("conversation") or {}
        if not include_deleted_conversation and self._is_conversation_deleted(conv):
            return None
        req = bundle.get("requests", {}).get(rid)
        return copy.deepcopy(req) if req else None

    def begin_request(
        self,
        conversation_id: str,
        user_content: str,
        request_id: Optional[str] = None,
        mode: Optional[str] = None,
        intent: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """開始或重試一筆問答請求（於 Per-Conversation Lock 內原子檢查並落盤 pending 狀態）

        回傳 action：
        - "return_existing"：該 request_id 已 completed，直接回傳既有 user/assistant/sources，絕不重跑
        - "retry"：前次 pending 中斷或 failed，重用原 user_message_id（不重複建 user 訊息）並標記 pending，保留既有 error_message
        - "execute"：全新 request_id，建立 user 訊息與 pending 狀態並落盤
        """
        clean_content = (user_content or "").strip()
        if not clean_content:
            raise ConversationValidationError("提問內容不得為空")
        if mode is not None and mode not in VALID_MODES:
            raise ConversationValidationError(f"無效的 mode：{mode}")

        # 未傳入 request_id 時產生全新 UUID，不做時間窗去重
        resolved_req_id = (request_id or "").strip() or new_uuid()

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            conv = bundle["conversation"]
            self._ensure_active_conversation(conv, "建立或重試請求")

            messages = bundle["messages"]
            msg_by_id = {m["message_id"]: m for m in messages}
            requests_map = bundle["requests"]
            existing_req = requests_map.get(resolved_req_id)

            if existing_req is not None:
                u_msg = msg_by_id.get(existing_req.get("user_message_id"))
                a_mid = existing_req.get("assistant_message_id")
                a_msg = msg_by_id.get(a_mid) if a_mid else None

                # 1. 已完成：直接回傳既有結果，不修改磁碟也不再執行處理流程
                if (
                    existing_req.get("status") == "completed"
                    and u_msg is not None
                    and a_msg is not None
                    and not a_msg.get("is_deleted", False)
                ):
                    src_map = self._group_sources_by_message(
                        bundle.get("sources", []),
                        valid_message_ids={a_msg["message_id"]},
                    )
                    return bundle, {
                        "action": "return_existing",
                        "need_save": False,
                        "request_id": resolved_req_id,
                        "request": copy.deepcopy(existing_req),
                        "user_message": copy.deepcopy(u_msg),
                        "assistant_message": copy.deepcopy(a_msg),
                        "sources": src_map.get(a_msg["message_id"], []),
                        "conversation": copy.deepcopy(conv),
                    }

                # 2. 前次中斷 (pending) 或失敗 (failed)：重用既有 user 訊息，保留既有 error_message
                if u_msg is None or u_msg.get("role") != "user" or u_msg.get("is_deleted", False):
                    raise ConversationValidationError(
                        f"request {resolved_req_id} 關聯的 user 訊息無效或已刪除，無法安全重試"
                    )

                now = utc_now_iso()
                retry_req = build_request_state({
                    "request_id": resolved_req_id,
                    "status": "pending",
                    "user_message_id": u_msg["message_id"],
                    "assistant_message_id": None,
                    # 關鍵：重試期間保留既有失敗紀錄，不得破壞
                    "error_message": existing_req.get("error_message"),
                    "created_at": existing_req.get("created_at", now),
                    "updated_at": now,
                })
                requests_map[resolved_req_id] = retry_req
                conv["updated_at"] = now
                return bundle, {
                    "action": "retry",
                    "need_save": True,
                    "request_id": resolved_req_id,
                    "request": copy.deepcopy(retry_req),
                    "user_message": copy.deepcopy(u_msg),
                    "assistant_message": None,
                    "sources": [],
                    "conversation": copy.deepcopy(conv),
                }

            # 3. 全新 request_id：建立 user 訊息與 pending 請求狀態
            now = utc_now_iso()
            user_msg = build_message({
                "conversation_id": conv["conversation_id"],
                "sequence_no": self._next_sequence_no(messages),
                "role": "user",
                "content": clean_content,
                "parent_message_id": None,
                "request_id": resolved_req_id,
                "mode": mode,
                "intent": intent,
                "created_at": now,
            })
            messages.append(user_msg)

            # 若對話仍為預設「未命名對話」且未經使用者手動命名，依初次提問自動產生標題
            if conv.get("title") == "未命名對話" and conv.get("title_source") == "auto_rule":
                conv["title"] = generate_auto_title(clean_content)

            new_req = build_request_state({
                "request_id": resolved_req_id,
                "status": "pending",
                "user_message_id": user_msg["message_id"],
                "assistant_message_id": None,
                "error_message": None,
                "created_at": now,
                "updated_at": now,
            })
            requests_map[resolved_req_id] = new_req
            self._refresh_conversation_summary(bundle, now_iso=now)

            return bundle, {
                "action": "execute",
                "need_save": True,
                "request_id": resolved_req_id,
                "request": copy.deepcopy(new_req),
                "user_message": copy.deepcopy(user_msg),
                "assistant_message": None,
                "sources": [],
                "conversation": copy.deepcopy(conv),
            }

        cid = (conversation_id or "").strip()
        if not cid:
            raise ConversationValidationError("conversation_id 不得為空")

        with self._conversation_locks.acquire(cid):
            loaded = self._repository.load_thread(cid)
            if loaded is None:
                raise ConversationNotFoundError(f"找不到對話：{cid}")

            working = copy.deepcopy(loaded)
            updated_bundle, result = _mutate(working)
            if result.pop("need_save", True):
                try:
                    result["save_info"] = self._repository.save_thread(updated_bundle)
                except ValueError as exc:
                    raise ConversationValidationError(str(exc)) from exc
            else:
                result["save_info"] = None
            return result

    def complete_request(
        self,
        conversation_id: str,
        request_id: str,
        assistant_content: str,
        response_status: str = "cloud_ai_success",
        raw_qa_status: Optional[str] = None,
        mode: Optional[str] = None,
        ai_source: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        used_cloud_ai: bool = False,
        intent: Optional[Dict[str, Any]] = None,
        quality_check: Optional[Dict[str, Any]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """將 pending 請求標記為 completed，並寫入對應的唯一有效 AI 回覆與來源"""
        rid = (request_id or "").strip()
        if not rid:
            raise ConversationValidationError("request_id 不得為空")
        clean_content = (assistant_content or "").strip()
        if not clean_content:
            raise ConversationValidationError("AI 回覆內容不得為空")

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            conv = bundle["conversation"]
            messages = bundle["messages"]
            msg_by_id = {m["message_id"]: m for m in messages}
            req_obj = bundle["requests"].get(rid)
            if req_obj is None:
                raise ConversationValidationError(f"找不到指定的 request_id：{rid}")

            u_mid = req_obj.get("user_message_id")
            u_msg = msg_by_id.get(u_mid)
            if u_msg is None or u_msg.get("role") != "user":
                raise ConversationValidationError(f"request {rid} 缺少對應的合法 user 訊息")

            # 若已完成則冪等回傳（軟刪除對話或已軟刪 user 訊息除外），絕不產生重複有效 assistant 回覆
            if req_obj.get("status") == "completed":
                if self._is_conversation_deleted(conv):
                    raise ConversationValidationError("對話已軟刪除，無法完成請求")
                a_msg = msg_by_id.get(req_obj.get("assistant_message_id"))
                if (
                    a_msg is not None
                    and not a_msg.get("is_deleted", False)
                    and not u_msg.get("is_deleted", False)
                ):
                    src_map = self._group_sources_by_message(
                        bundle.get("sources", []),
                        valid_message_ids={a_msg["message_id"]},
                    )
                    return bundle, {
                        "need_save": False,
                        "aborted": False,
                        "aborted_reason": None,
                        "reused_existing": True,
                        "request": copy.deepcopy(req_obj),
                        "user_message": copy.deepcopy(u_msg),
                        "assistant_message": copy.deepcopy(a_msg),
                        "sources": src_map.get(a_msg["message_id"], []),
                        "conversation": copy.deepcopy(conv),
                    }

            # 進行中請求於執行期間遇到「軟刪除」：中止寫入可見訊息，將 RequestState 收尾為 failed，絕不留在 pending 亦不恢復對話
            if self._is_conversation_deleted(conv):
                if req_obj.get("status") != "pending":
                    raise ConversationValidationError("對話已軟刪除，無法完成非進行中之請求")
                now = utc_now_iso()
                abort_code = "REQUEST_ABORTED_CONVERSATION_DELETED"
                prev_err = (req_obj.get("error_message") or "").strip()
                if prev_err and abort_code not in prev_err:
                    combined_err = f"{prev_err} | {abort_code}"[:500]
                else:
                    combined_err = prev_err or abort_code
                failed_req = build_request_state({
                    "request_id": rid,
                    "status": "failed",
                    "user_message_id": u_mid,
                    "assistant_message_id": None,
                    "error_message": combined_err,
                    "created_at": req_obj.get("created_at", now),
                    "updated_at": now,
                })
                bundle["requests"][rid] = failed_req
                return bundle, {
                    "need_save": True,
                    "aborted": True,
                    "aborted_reason": "conversation_deleted",
                    "error": "對話已軟刪除，本次請求已中止。",
                    "diagnostic_error": abort_code,
                    "reused_existing": False,
                    "request": copy.deepcopy(failed_req),
                    "user_message": copy.deepcopy(u_msg),
                    "assistant_message": None,
                    "sources": [],
                    "conversation": copy.deepcopy(conv),
                }

            # 進行中請求於執行期間對應的 user_message 已被軟刪除：
            # 絕不新增孤兒可見 assistant_message，亦不復活訊息，將 RequestState 安全收尾為 failed
            if u_msg.get("is_deleted", False):
                if req_obj.get("status") != "pending":
                    raise ConversationValidationError(
                        f"request {rid} 對應的 user 訊息已軟刪除，無法完成請求"
                    )
                now = utc_now_iso()
                abort_code = "REQUEST_ABORTED_USER_MESSAGE_DELETED"
                prev_err = (req_obj.get("error_message") or "").strip()
                if prev_err and abort_code not in prev_err:
                    combined_err = f"{prev_err} | {abort_code}"[:500]
                else:
                    combined_err = prev_err or abort_code
                failed_req = build_request_state({
                    "request_id": rid,
                    "status": "failed",
                    "user_message_id": u_mid,
                    "assistant_message_id": None,
                    "error_message": combined_err,
                    "created_at": req_obj.get("created_at", now),
                    "updated_at": now,
                })
                bundle["requests"][rid] = failed_req
                return bundle, {
                    "need_save": True,
                    "aborted": True,
                    "aborted_reason": "user_message_deleted",
                    "error": "對應提問已刪除，本次請求已中止。",
                    "diagnostic_error": abort_code,
                    "reused_existing": False,
                    "request": copy.deepcopy(failed_req),
                    "user_message": copy.deepcopy(u_msg),
                    "assistant_message": None,
                    "sources": [],
                    "conversation": copy.deepcopy(conv),
                }

            # 進行中請求於執行期間遇到「封存」：僅允許已完成啟動的 pending 請求正常落盤收尾，並保持 archived 狀態與 archived_at 不變
            if self._is_conversation_archived(conv) and req_obj.get("status") != "pending":
                raise ConversationValidationError("對話已封存，請先還原後再完成請求")

            now = utc_now_iso()
            asst_msg = build_message({
                "conversation_id": conv["conversation_id"],
                "sequence_no": self._next_sequence_no(messages),
                "role": "assistant",
                "content": clean_content,
                "parent_message_id": u_mid,
                "request_id": rid,
                "response_status": response_status,
                "raw_qa_status": raw_qa_status,
                "mode": mode,
                "ai_source": ai_source,
                "provider": provider,
                "model": model,
                "used_cloud_ai": used_cloud_ai,
                "intent": intent,
                "quality_check": quality_check,
                "created_at": now,
            })
            built_sources = self._build_sources_for_message(
                sources,
                message_id=asst_msg["message_id"],
                conversation_id=conv["conversation_id"],
            )

            messages.append(asst_msg)
            bundle["sources"].extend(built_sources)

            completed_req = build_request_state({
                "request_id": rid,
                "status": "completed",
                "user_message_id": u_mid,
                "assistant_message_id": asst_msg["message_id"],
                # 保留前次失敗資訊（若有），不抹除失敗歷史
                "error_message": req_obj.get("error_message"),
                "created_at": req_obj.get("created_at", now),
                "updated_at": now,
            })
            bundle["requests"][rid] = completed_req
            self._refresh_conversation_summary(bundle, now_iso=now)

            return bundle, {
                "need_save": True,
                "aborted": False,
                "aborted_reason": None,
                "reused_existing": False,
                "request": copy.deepcopy(completed_req),
                "user_message": copy.deepcopy(u_msg),
                "assistant_message": copy.deepcopy(asst_msg),
                "sources": copy.deepcopy(built_sources),
                "conversation": copy.deepcopy(conv),
            }

        cid = (conversation_id or "").strip()
        if not cid:
            raise ConversationValidationError("conversation_id 不得為空")

        with self._conversation_locks.acquire(cid):
            loaded = self._repository.load_thread(cid)
            if loaded is None:
                raise ConversationNotFoundError(f"找不到對話：{cid}")

            working = copy.deepcopy(loaded)
            updated_bundle, result = _mutate(working)
            if result.pop("need_save", True):
                try:
                    result["save_info"] = self._repository.save_thread(updated_bundle)
                except ValueError as exc:
                    raise ConversationValidationError(str(exc)) from exc
            else:
                result["save_info"] = None
            return result

    def fail_request(
        self,
        conversation_id: str,
        request_id: str,
        error_message: str,
    ) -> Dict[str, Any]:
        """將未完成請求標記為 failed 並保留完整失敗資訊（絕不覆蓋已完成請求或破壞既有失敗紀錄）"""
        rid = (request_id or "").strip()
        if not rid:
            raise ConversationValidationError("request_id 不得為空")
        new_err = self._sanitize_error_text(error_message or "未知錯誤", max_len=300)

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            conv = bundle["conversation"]
            req_obj = bundle["requests"].get(rid)
            if req_obj is None:
                raise ConversationValidationError(f"找不到指定的 request_id：{rid}")
            if req_obj.get("status") == "completed":
                raise ConversationValidationError(f"request {rid} 已完成，不可變更為 failed")

            # 已封存或已軟刪對話僅允許將「進行中 (pending)」請求安全收尾為 failed，禁止事後異動非 pending 請求
            is_deleted = self._is_conversation_deleted(conv)
            is_archived = self._is_conversation_archived(conv)
            if (is_deleted or is_archived) and req_obj.get("status") != "pending":
                if is_deleted:
                    raise ConversationValidationError("對話已軟刪除，無法異動非進行中之請求")
                raise ConversationValidationError("對話已封存，請先還原後再異動非進行中之請求")

            prev_err = (req_obj.get("error_message") or "").strip()
            if prev_err and new_err not in prev_err:
                combined_err = f"{prev_err} | {new_err}"[:500]
            else:
                combined_err = prev_err or new_err

            now = utc_now_iso()
            failed_req = build_request_state({
                "request_id": rid,
                "status": "failed",
                "user_message_id": req_obj["user_message_id"],
                "assistant_message_id": None,
                "error_message": combined_err,
                "created_at": req_obj.get("created_at", now),
                "updated_at": now,
            })
            bundle["requests"][rid] = failed_req
            if not is_deleted:
                conv["updated_at"] = now
            return bundle, {
                "request": copy.deepcopy(failed_req),
                "conversation": copy.deepcopy(conv),
            }

        res, save_info = self._mutate_thread(conversation_id, _mutate)
        res["save_info"] = save_info
        return res

    def execute_request(
        self,
        conversation_id: str,
        user_content: str,
        handler: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
        request_id: Optional[str] = None,
        mode: Optional[str] = None,
        intent: Optional[Dict[str, Any]] = None,
        raise_on_error: bool = False,
    ) -> Dict[str, Any]:
        """受雙層併發鎖保護的供應商中立請求執行與安全重試編排

        鎖定順序：Request Lock (conversation_id, request_id) → Per-Conversation Lock (conversation_id) → Index Lock。
        handler 執行期間不持有 Per-Conversation Lock，讓同對話其他短操作與不同 request_id 可並行執行。
        """
        cid = (conversation_id or "").strip()
        if not cid:
            raise ConversationValidationError("conversation_id 不得為空")
        if not callable(handler):
            raise ConversationValidationError("handler 必須為可呼叫函式")

        resolved_req_id = (request_id or "").strip() or new_uuid()

        with self._request_locks.acquire((cid, resolved_req_id)):
            begin_res = self.begin_request(
                conversation_id=cid,
                user_content=user_content,
                request_id=resolved_req_id,
                mode=mode,
                intent=intent,
            )

            # 已完成：直接回傳既有結果，絕不重複執行 handler
            if begin_res["action"] == "return_existing":
                return {
                    "status": "completed",
                    "request_id": resolved_req_id,
                    "reused_existing": True,
                    "retried": False,
                    "request": begin_res["request"],
                    "user_message": begin_res["user_message"],
                    "assistant_message": begin_res["assistant_message"],
                    "sources": begin_res["sources"],
                    "conversation": begin_res["conversation"],
                    "save_info": None,
                }

            is_retry = begin_res["action"] == "retry"
            user_msg = begin_res["user_message"]
            conv_snapshot = begin_res["conversation"]

            # 呼叫外部處理器（此時不持有 Per-Conversation Lock）
            try:
                reply = handler(copy.deepcopy(user_msg), copy.deepcopy(conv_snapshot))
                if not isinstance(reply, dict) or not str(reply.get("content") or "").strip():
                    raise ValueError("handler 必須回傳含非空 content 的 dict")
            except Exception as exc:
                safe_diag = self._sanitize_error_text(str(exc), max_len=300)
                fail_res = self.fail_request(cid, resolved_req_id, safe_diag)
                if raise_on_error:
                    raise
                return {
                    "status": "failed",
                    "request_id": resolved_req_id,
                    "reused_existing": False,
                    "retried": is_retry,
                    "request": fail_res["request"],
                    "user_message": user_msg,
                    "assistant_message": None,
                    "sources": [],
                    "conversation": fail_res["conversation"],
                    "error": safe_diag,
                    "diagnostic_error": safe_diag,
                    "save_info": fail_res["save_info"],
                }

            # 再次短暫取得 Per-Conversation Lock 重讀最新主檔並完成寫入；
            # 若完成階段發生驗證或其他可處理例外且請求仍為 pending，安全收尾為 failed（不遞迴、不覆蓋 completed）
            try:
                comp_res = self.complete_request(
                    conversation_id=cid,
                    request_id=resolved_req_id,
                    assistant_content=str(reply["content"]),
                    response_status=reply.get("response_status") or "cloud_ai_success",
                    raw_qa_status=reply.get("raw_qa_status"),
                    mode=reply.get("mode", mode),
                    ai_source=reply.get("ai_source"),
                    provider=reply.get("provider"),
                    model=reply.get("model"),
                    used_cloud_ai=bool(reply.get("used_cloud_ai", False)),
                    intent=reply.get("intent", intent),
                    quality_check=reply.get("quality_check"),
                    sources=reply.get("sources"),
                )
            except Exception as comp_exc:
                cur_req = self.get_request_state(
                    cid, resolved_req_id, include_deleted_conversation=True
                )
                if cur_req is not None and cur_req.get("status") == "completed":
                    # 請求已完成，絕不重複完成或回退為 failed
                    raise

                comp_diag = f"COMPLETE_REQUEST_ERROR ({type(comp_exc).__name__})"
                if cur_req is not None and cur_req.get("status") == "pending":
                    # 僅執行一次非遞迴收尾；若底層磁碟／Repository 無法寫入則原樣向上拋出，絕不假裝已轉為 failed
                    fail_res = self.fail_request(cid, resolved_req_id, comp_diag)
                    if raise_on_error:
                        raise
                    return {
                        "status": "failed",
                        "request_id": resolved_req_id,
                        "reused_existing": False,
                        "retried": is_retry,
                        "request": fail_res["request"],
                        "user_message": user_msg,
                        "assistant_message": None,
                        "sources": [],
                        "conversation": fail_res["conversation"],
                        "error": comp_diag,
                        "diagnostic_error": comp_diag,
                        "save_info": fail_res["save_info"],
                    }

                if raise_on_error or cur_req is None:
                    raise
                latest_data = self.get_conversation(cid, include_deleted_conversation=True)
                latest_conv = latest_data["conversation"] if latest_data else conv_snapshot
                return {
                    "status": "failed",
                    "request_id": resolved_req_id,
                    "reused_existing": False,
                    "retried": is_retry,
                    "request": cur_req,
                    "user_message": user_msg,
                    "assistant_message": None,
                    "sources": [],
                    "conversation": latest_conv,
                    "error": comp_diag,
                    "diagnostic_error": comp_diag,
                    "save_info": None,
                }

            if comp_res.get("aborted"):
                if raise_on_error:
                    raise ConversationValidationError(comp_res.get("error") or "請求於執行期間已中止")
                return {
                    "status": "failed",
                    "aborted_reason": comp_res.get("aborted_reason"),
                    "error": comp_res.get("error"),
                    "diagnostic_error": comp_res.get("diagnostic_error") or comp_res.get("aborted_reason"),
                    "request_id": resolved_req_id,
                    "reused_existing": False,
                    "retried": is_retry,
                    "request": comp_res["request"],
                    "user_message": comp_res["user_message"],
                    "assistant_message": None,
                    "sources": [],
                    "conversation": comp_res["conversation"],
                    "save_info": comp_res["save_info"],
                }

            return {
                "status": "completed",
                "request_id": resolved_req_id,
                "reused_existing": comp_res["reused_existing"],
                "retried": is_retry,
                "request": comp_res["request"],
                "user_message": comp_res["user_message"],
                "assistant_message": comp_res["assistant_message"],
                "sources": comp_res["sources"],
                "conversation": comp_res["conversation"],
                "save_info": comp_res["save_info"],
            }

    # ==================== Phase 1C：多對話管理、生命週期與分類修正 ====================

    def start_new_conversation(
        self,
        question: str,
        subject_hint: str = "",
        default_mode: str = "hybrid_tutor",
        summary: str = "",
        request_id: Optional[str] = None,
        handler: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
        title: Optional[str] = None,
        intent: Optional[Dict[str, Any]] = None,
        raise_on_error: bool = False,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """針對新的主要問題建立獨立對話（與其他對話完全隔離），並可選歸屬於指定 Workspace 與立即執行首輪請求"""
        clean_q = (question or "").strip()
        if not clean_q:
            raise ConversationValidationError("新對話的主要問題內容不得為空")

        created = self.create_conversation(
            title=title,
            first_question=clean_q,
            summary=summary,
            subject_hint=subject_hint,
            default_mode=default_mode,
            workspace_id=workspace_id,
        )
        conv = created["conversation"]
        cid = conv["conversation_id"]

        if handler is not None:
            exec_res = self.execute_request(
                conversation_id=cid,
                user_content=clean_q,
                handler=handler,
                request_id=request_id,
                mode=default_mode,
                intent=intent,
                raise_on_error=raise_on_error,
            )
            exec_res["classification"] = created["classification"]
            return exec_res

        msg_res = self.add_user_message(
            conversation_id=cid,
            content=clean_q,
            request_id=request_id,
            mode=default_mode,
            intent=intent,
            create_request_state=bool(request_id),
        )
        return {
            "conversation": msg_res["conversation"],
            "user_message": msg_res["message"],
            "request": msg_res["request"],
            "classification": created["classification"],
            "save_info": msg_res["save_info"],
        }

    def continue_conversation(
        self,
        conversation_id: str,
        followup_question: str,
        request_id: Optional[str] = None,
        handler: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
        mode: Optional[str] = None,
        intent: Optional[Dict[str, Any]] = None,
        raise_on_error: bool = False,
    ) -> Dict[str, Any]:
        """於指定既有對話中延續追問（僅允許 active 對話，絕不混入其他對話上下文）"""
        clean_q = (followup_question or "").strip()
        if not clean_q:
            raise ConversationValidationError("追問內容不得為空")

        conv_data = self.get_conversation(conversation_id, include_deleted_conversation=True)
        if conv_data is None:
            raise ConversationNotFoundError(f"找不到對話：{conversation_id}")

        cur_status = conv_data["conversation"].get("status")
        if cur_status == "deleted":
            raise ConversationValidationError("無法對已軟刪除的對話繼續追問")
        if cur_status == "archived":
            raise ConversationValidationError("對話已封存，請先還原後再繼續追問")

        active_mode = mode or conv_data["conversation"].get("default_mode") or "hybrid_tutor"
        if handler is not None:
            return self.execute_request(
                conversation_id=conversation_id,
                user_content=clean_q,
                handler=handler,
                request_id=request_id,
                mode=active_mode,
                intent=intent,
                raise_on_error=raise_on_error,
            )

        msg_res = self.add_user_message(
            conversation_id=conversation_id,
            content=clean_q,
            request_id=request_id,
            mode=active_mode,
            intent=intent,
            create_request_state=bool(request_id),
        )
        return {
            "conversation": msg_res["conversation"],
            "user_message": msg_res["message"],
            "request": msg_res["request"],
            "save_info": msg_res["save_info"],
        }

    # ---------- 對話封存、還原與軟刪除（不實體刪除主檔） ----------

    def archive_conversation(self, conversation_id: str) -> Dict[str, Any]:
        """將對話封存（保留全部資料，從一般列表移至封存列表，維持主檔與索引一致）"""
        def _mutate(bundle: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
            conv = bundle["conversation"]
            if self._is_conversation_deleted(conv):
                raise ConversationValidationError("無法封存已軟刪除的對話，請先還原")
            if conv.get("status") == "archived" and conv.get("archived_at"):
                return None, copy.deepcopy(conv)
            now = utc_now_iso()
            conv["status"] = "archived"
            conv["archived_at"] = now
            conv["deleted_at"] = None
            conv["updated_at"] = now
            return bundle, copy.deepcopy(conv)

        updated_conv, save_info = self._mutate_thread(conversation_id, _mutate)
        return {"conversation": updated_conv, "save_info": save_info}

    def restore_conversation(self, conversation_id: str) -> Dict[str, Any]:
        """將已封存或已軟刪除的對話還原為 active 狀態，清空 archived_at 與 deleted_at"""
        def _mutate(bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            conv = bundle["conversation"]
            now = utc_now_iso()
            conv["status"] = "active"
            conv["archived_at"] = None
            conv["deleted_at"] = None
            conv["updated_at"] = now
            return bundle, copy.deepcopy(conv)

        updated_conv, save_info = self._mutate_thread(conversation_id, _mutate)
        return {"conversation": updated_conv, "save_info": save_info}

    def soft_delete_conversation(self, conversation_id: str) -> Dict[str, Any]:
        """軟刪除對話（不實際刪除 JSON 主檔；一般查詢與封存列表皆不可取得，並維持索引一致）"""
        def _mutate(bundle: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
            conv = bundle["conversation"]
            if conv.get("status") == "deleted" and conv.get("deleted_at"):
                return None, copy.deepcopy(conv)
            now = utc_now_iso()
            conv["status"] = "deleted"
            conv["deleted_at"] = now
            conv["archived_at"] = None
            conv["updated_at"] = now
            return bundle, copy.deepcopy(conv)

        updated_conv, save_info = self._mutate_thread(conversation_id, _mutate)
        return {"conversation": updated_conv, "save_info": save_info}

    def soft_delete_message(
        self,
        conversation_id: str,
        message_id: str,
        cascade_reply: bool = True,
    ) -> Dict[str, Any]:
        """單則訊息軟刪除（不重編 sequence_no；刪除 user 訊息預設成對軟刪對應 assistant 回覆）"""
        target_mid = (message_id or "").strip()
        if not target_mid:
            raise ConversationValidationError("message_id 不得為空")

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            conv = bundle["conversation"]
            self._ensure_active_conversation(conv, "軟刪除訊息")
            messages = bundle["messages"]
            target = next((m for m in messages if m.get("message_id") == target_mid), None)
            if target is None:
                raise ConversationValidationError(
                    f"對話 {conversation_id} 中找不到訊息：{target_mid}"
                )

            now = utc_now_iso()
            deleted_ids: List[str] = []
            if not target.get("is_deleted", False):
                target["is_deleted"] = True
                target["deleted_at"] = now
                deleted_ids.append(target_mid)

            if cascade_reply and target.get("role") == "user":
                for m in messages:
                    if (
                        m.get("role") == "assistant"
                        and m.get("parent_message_id") == target_mid
                        and not m.get("is_deleted", False)
                    ):
                        m["is_deleted"] = True
                        m["deleted_at"] = now
                        deleted_ids.append(m["message_id"])

            self._refresh_conversation_summary(bundle, now_iso=now)
            return bundle, {
                "deleted_message_ids": deleted_ids,
                "conversation": copy.deepcopy(bundle["conversation"]),
            }

        res, save_info = self._mutate_thread(conversation_id, _mutate)
        res["save_info"] = save_info
        return res

    # ---------- 分類管理、修正歷程、subject_hint 同步與顯示模式投影 ----------

    @staticmethod
    def _classification_snapshot(cls_obj: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "subject": cls_obj.get("subject", ""),
            "subject_key": cls_obj.get("subject_key", ""),
            "unit": cls_obj.get("unit", ""),
            "concept": cls_obj.get("concept", ""),
            "extra_labels": list(cls_obj.get("extra_labels") or []),
            "confidence": cls_obj.get("confidence"),
            "source": cls_obj.get("source", "unclassified"),
        }

    def get_classification(
        self,
        conversation_id: str,
        target_type: str = "conversation",
        target_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """取得指定對話或訊息的細緻分類事實紀錄"""
        t_type = (target_type or "conversation").strip().lower()
        if t_type not in VALID_TARGET_TYPES:
            raise ConversationValidationError(f"無效的 target_type：{target_type}")

        conv_data = self.get_conversation(conversation_id, include_deleted_messages=True)
        if conv_data is None:
            return None

        resolved_tid = (target_id or conversation_id).strip() if t_type == "conversation" else (target_id or "").strip()
        for c in conv_data.get("classifications", []):
            if c.get("target_type") == t_type and c.get("target_id") == resolved_tid:
                return copy.deepcopy(c)
        return None

    def apply_auto_classification(
        self,
        conversation_id: str,
        subject: str = "",
        unit: str = "",
        concept: str = "",
        confidence: Optional[float] = None,
        source: str = "ai",
        target_type: str = "conversation",
        target_id: Optional[str] = None,
        extra_labels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """寫入 AI 或規則自動分類結果

        規則：
        1. 永遠保存首次自動判定的 original_classification 快照。
        2. 若該分類已由使用者手動修正（is_user_modified=True），AI／規則不得覆蓋使用者選擇。
        3. 若對話 subject_hint 為空且非使用者鎖定，單向補填 subject_hint。
        """
        src_clean = (source or "ai").strip().lower()
        if src_clean not in ("ai", "rule"):
            raise ConversationValidationError(f"自動分類 source 必須為 ai 或 rule：{source}")
        t_type = (target_type or "conversation").strip().lower()
        if t_type not in VALID_TARGET_TYPES:
            raise ConversationValidationError(f"無效的 target_type：{target_type}")

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
            conv = bundle["conversation"]
            self._ensure_active_conversation(conv, "寫入自動分類")
            cid = conv["conversation_id"]
            resolved_tid = cid if t_type == "conversation" else (target_id or "").strip()
            if t_type == "conversation" and target_id and target_id.strip() != cid:
                raise ConversationValidationError("conversation 分類的 target_id 必須等於 conversation_id")
            if t_type == "message":
                msg_ids = {m["message_id"] for m in bundle["messages"]}
                if resolved_tid not in msg_ids:
                    raise ConversationValidationError(f"找不到目標訊息：{resolved_tid}")

            now = utc_now_iso()
            sub_clean = (subject or "").strip()
            sub_key = normalize_subject_key(sub_clean)
            unit_clean = (unit or "").strip()
            concept_clean = (concept or "").strip()
            labels_clean = [str(x).strip() for x in (extra_labels or []) if str(x).strip()]

            auto_snapshot = {
                "subject": sub_clean,
                "subject_key": sub_key,
                "unit": unit_clean,
                "concept": concept_clean,
                "confidence": confidence,
                "source": src_clean,
                "recorded_at": now,
            }

            classifications = bundle["classifications"]
            existing_idx = next(
                (
                    i
                    for i, c in enumerate(classifications)
                    if c.get("target_type") == t_type and c.get("target_id") == resolved_tid
                ),
                None,
            )

            if existing_idx is None:
                user_hint = (conv.get("subject_hint") or "").strip() if t_type == "conversation" else ""
                effective_sub = user_hint if user_hint else sub_clean
                effective_sub_key = normalize_subject_key(effective_sub)
                effective_source = (
                    "user"
                    if user_hint
                    else (src_clean if (sub_clean or unit_clean or concept_clean) else "unclassified")
                )
                new_cls = build_classification({
                    "conversation_id": cid,
                    "target_type": t_type,
                    "target_id": resolved_tid,
                    "subject": effective_sub,
                    "subject_key": effective_sub_key,
                    "unit": unit_clean,
                    "concept": concept_clean,
                    "extra_labels": labels_clean,
                    "confidence": 1.0 if user_hint else confidence,
                    "source": effective_source,
                    "is_user_modified": False,
                    "original_classification": auto_snapshot,
                    "revision_history": [],
                    "created_at": now,
                    "updated_at": now,
                })
                classifications.append(new_cls)
                if t_type == "conversation" and not user_hint and sub_clean:
                    conv["subject_hint"] = sub_clean
                conv["updated_at"] = now
                return bundle, {
                    "classification": copy.deepcopy(new_cls),
                    "applied": True,
                    "skipped_reason": None,
                    "conversation": copy.deepcopy(conv),
                }

            existing = classifications[existing_idx]
            recorded_original = False
            # 首次自動分類快照永遠保留
            if existing.get("original_classification") is None:
                existing["original_classification"] = auto_snapshot
                recorded_original = True

            # 使用者修正後，AI／規則自動分類絕不可覆蓋使用者選擇，且不更新對話 updated_at
            if existing.get("is_user_modified", False):
                return (bundle if recorded_original else None), {
                    "classification": copy.deepcopy(existing),
                    "applied": False,
                    "skipped_reason": "user_modified_protected",
                    "conversation": copy.deepcopy(conv),
                }

            # 使用者於建立／設定對話時已指定 subject_hint（source == "user" 且 subject 非空）：
            # 嚴格保護該科目不被 AI 自動分類覆蓋，但允許 AI 補充空白的 unit、concept、extra_labels
            is_user_subject_protected = (
                t_type == "conversation"
                and existing.get("source") == "user"
                and bool(str(existing.get("subject") or "").strip())
            )
            before = self._classification_snapshot(existing)

            if is_user_subject_protected:
                protected_sub = str(existing.get("subject") or "").strip()
                protected_key = normalize_subject_key(protected_sub)
                existing["subject"] = protected_sub
                existing["subject_key"] = protected_key
                conv_hint_changed = False
                if conv.get("subject_hint", "") != protected_sub:
                    conv["subject_hint"] = protected_sub
                    conv_hint_changed = True

                if not str(existing.get("unit") or "").strip() and unit_clean:
                    existing["unit"] = unit_clean
                if not str(existing.get("concept") or "").strip() and concept_clean:
                    existing["concept"] = concept_clean
                if not (existing.get("extra_labels") or []) and labels_clean:
                    existing["extra_labels"] = labels_clean
                existing["source"] = "user"
                after = self._classification_snapshot(existing)

                if before != after:
                    existing["updated_at"] = now
                    existing.setdefault("revision_history", []).append({
                        "revision_id": new_uuid(),
                        "changed_by": src_clean,
                        "before": before,
                        "after": after,
                        "reason": "auto_classification_supplement",
                        "changed_at": now,
                    })
                    conv["updated_at"] = now
                    return bundle, {
                        "classification": copy.deepcopy(existing),
                        "applied": True,
                        "skipped_reason": None,
                        "conversation": copy.deepcopy(conv),
                    }

                if conv_hint_changed:
                    conv["updated_at"] = now
                    return bundle, {
                        "classification": copy.deepcopy(existing),
                        "applied": False,
                        "skipped_reason": "user_subject_protected",
                        "conversation": copy.deepcopy(conv),
                    }

                return (bundle if recorded_original else None), {
                    "classification": copy.deepcopy(existing),
                    "applied": False,
                    "skipped_reason": "user_subject_protected",
                    "conversation": copy.deepcopy(conv),
                }

            existing["subject"] = sub_clean
            existing["subject_key"] = sub_key
            existing["unit"] = unit_clean
            existing["concept"] = concept_clean
            if extra_labels is not None:
                existing["extra_labels"] = labels_clean
            existing["confidence"] = confidence
            existing["source"] = src_clean if (sub_clean or unit_clean or concept_clean) else "unclassified"
            after = self._classification_snapshot(existing)

            hint_changed = False
            if t_type == "conversation" and sub_clean and conv.get("subject_hint", "") != sub_clean:
                conv["subject_hint"] = sub_clean
                hint_changed = True

            if before != after:
                existing["updated_at"] = now
                existing.setdefault("revision_history", []).append({
                    "revision_id": new_uuid(),
                    "changed_by": src_clean,
                    "before": before,
                    "after": after,
                    "reason": "auto_classification_update",
                    "changed_at": now,
                })
                conv["updated_at"] = now
                return bundle, {
                    "classification": copy.deepcopy(existing),
                    "applied": True,
                    "skipped_reason": None,
                    "conversation": copy.deepcopy(conv),
                }

            if hint_changed:
                conv["updated_at"] = now
                return bundle, {
                    "classification": copy.deepcopy(existing),
                    "applied": True,
                    "skipped_reason": None,
                    "conversation": copy.deepcopy(conv),
                }

            return (bundle if recorded_original else None), {
                "classification": copy.deepcopy(existing),
                "applied": True,
                "skipped_reason": None,
                "conversation": copy.deepcopy(conv),
            }

        res, save_info = self._mutate_thread(conversation_id, _mutate)
        res["save_info"] = save_info
        return res

    def update_classification(
        self,
        conversation_id: str,
        subject: Optional[str] = None,
        unit: Optional[str] = None,
        concept: Optional[str] = None,
        extra_labels: Optional[List[str]] = None,
        target_type: str = "conversation",
        target_id: Optional[str] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """由使用者修正分類（保留原始 AI 分類與完整修改歷史，並單向同步對話 subject_hint）"""
        t_type = (target_type or "conversation").strip().lower()
        if t_type not in VALID_TARGET_TYPES:
            raise ConversationValidationError(f"無效的 target_type：{target_type}")

        def _mutate(bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            conv = bundle["conversation"]
            self._ensure_active_conversation(conv, "修正分類")
            cid = conv["conversation_id"]
            resolved_tid = cid if t_type == "conversation" else (target_id or "").strip()
            if t_type == "conversation" and target_id and target_id.strip() != cid:
                raise ConversationValidationError("conversation 分類的 target_id 必須等於 conversation_id")
            if t_type == "message":
                msg_ids = {m["message_id"] for m in bundle["messages"]}
                if resolved_tid not in msg_ids:
                    raise ConversationValidationError(f"找不到目標訊息：{resolved_tid}")

            now = utc_now_iso()
            classifications = bundle["classifications"]
            existing = next(
                (
                    c
                    for c in classifications
                    if c.get("target_type") == t_type and c.get("target_id") == resolved_tid
                ),
                None,
            )

            if existing is None:
                existing = build_classification({
                    "conversation_id": cid,
                    "target_type": t_type,
                    "target_id": resolved_tid,
                    "subject": "",
                    "subject_key": "",
                    "source": "unclassified",
                    "created_at": now,
                    "updated_at": now,
                })
                classifications.append(existing)

            # 若原先是 AI／規則判定但尚未建立快照，先保留為 original_classification
            if existing.get("original_classification") is None and existing.get("source") in ("ai", "rule"):
                existing["original_classification"] = {
                    "subject": existing.get("subject", ""),
                    "subject_key": existing.get("subject_key", ""),
                    "unit": existing.get("unit", ""),
                    "concept": existing.get("concept", ""),
                    "confidence": existing.get("confidence"),
                    "source": existing.get("source"),
                    "recorded_at": existing.get("created_at", now),
                }

            before = self._classification_snapshot(existing)

            if subject is not None:
                new_sub = str(subject).strip()
                existing["subject"] = new_sub
                existing["subject_key"] = normalize_subject_key(new_sub)
                # 單向同步規則：使用者修正對話層級 subject 時，同步更新 Conversation.subject_hint
                if t_type == "conversation":
                    conv["subject_hint"] = new_sub
            if unit is not None:
                existing["unit"] = str(unit).strip()
            if concept is not None:
                existing["concept"] = str(concept).strip()
            if extra_labels is not None:
                existing["extra_labels"] = [str(x).strip() for x in extra_labels if str(x).strip()]

            existing["source"] = "user"
            existing["confidence"] = 1.0
            existing["is_user_modified"] = True
            existing["updated_at"] = now

            after = self._classification_snapshot(existing)
            existing.setdefault("revision_history", []).append({
                "revision_id": new_uuid(),
                "changed_by": "user",
                "before": before,
                "after": after,
                "reason": (reason or "").strip(),
                "changed_at": now,
            })

            conv["updated_at"] = now
            return bundle, {
                "classification": copy.deepcopy(existing),
                "conversation": copy.deepcopy(conv),
            }

        res, save_info = self._mutate_thread(conversation_id, _mutate)
        res["save_info"] = save_info
        return res

    @staticmethod
    def project_classification_view(
        classification: Optional[Dict[str, Any]],
        display_mode: str = "multilevel",
        custom_rules: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """將底層細緻分類資料投影為三種顯示模式（純唯讀投影，絕不修改或遺失原始分類資料）

        - general：一般分類，僅呈現大方向科目（subject）
        - multilevel：多層分類，呈現 科目 → 單元 → 知識概念
        - custom：自訂分類，依 custom_rules 比對投影至使用者自訂節點，未命中歸為「未分類」
        """
        mode_clean = (display_mode or "multilevel").strip().lower()
        if mode_clean not in VALID_DISPLAY_MODES:
            raise ConversationValidationError(f"不支援的分類顯示模式：{display_mode}")

        cls_data = classification or {}
        sub = str(cls_data.get("subject") or "").strip()
        sub_key = str(cls_data.get("subject_key") or normalize_subject_key(sub)).strip()
        unit = str(cls_data.get("unit") or "").strip()
        concept = str(cls_data.get("concept") or "").strip()
        labels = [str(x).strip() for x in (cls_data.get("extra_labels") or []) if str(x).strip()]

        if mode_clean == "general":
            path = [sub] if sub else ["未分類"]
            return {
                "display_mode": "general",
                "display_path": path,
                "display_label": path[0],
                "matched_custom_node": None,
            }

        if mode_clean == "multilevel":
            path = [p for p in (sub, unit, concept) if p] or ["未分類"]
            return {
                "display_mode": "multilevel",
                "display_path": path,
                "display_label": " / ".join(path),
                "matched_custom_node": None,
            }

        # custom 模式：依使用者規則比對，不覆寫底層分類
        for rule in custom_rules or []:
            if not isinstance(rule, dict):
                continue
            node_name = str(rule.get("node_name") or "").strip()
            match_spec = rule.get("match") or {}
            if not node_name or not isinstance(match_spec, dict) or not match_spec:
                continue

            matched = True
            if "subject_key" in match_spec:
                if normalize_subject_key(match_spec["subject_key"]) != sub_key:
                    matched = False
            if matched and "subject" in match_spec:
                if str(match_spec["subject"]).strip() != sub:
                    matched = False
            if matched and "unit" in match_spec:
                if str(match_spec["unit"]).strip() != unit:
                    matched = False
            if matched and "concept" in match_spec:
                if str(match_spec["concept"]).strip() != concept:
                    matched = False
            if matched and "extra_label" in match_spec:
                if str(match_spec["extra_label"]).strip() not in labels:
                    matched = False

            if matched:
                parent_path = [str(p).strip() for p in (rule.get("parent_path") or []) if str(p).strip()]
                path = parent_path + [node_name]
                return {
                    "display_mode": "custom",
                    "display_path": path,
                    "display_label": " / ".join(path),
                    "matched_custom_node": node_name,
                }

        return {
            "display_mode": "custom",
            "display_path": ["未分類"],
            "display_label": "未分類",
            "matched_custom_node": None,
        }

    def list_conversations_with_display_mode(
        self,
        display_mode: str = "multilevel",
        status: str = "active",
        subject: Optional[str] = None,
        custom_rules: Optional[List[Dict[str, Any]]] = None,
        limit: int = 20,
        offset: int = 0,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> Dict[str, Any]:
        """以指定分類顯示模式（general / multilevel / custom）分頁回傳對話歷史，並嚴格支援 Workspace／全域隔離"""
        page = self.query_conversation_history(
            status=status,
            subject=subject,
            limit=limit,
            offset=offset,
            workspace_id=workspace_id,
            global_only=global_only,
        )
        projected_items: List[Dict[str, Any]] = []
        for entry in page["items"]:
            item = copy.deepcopy(entry)
            item["classification_view"] = self.project_classification_view(
                entry.get("classification"),
                display_mode=display_mode,
                custom_rules=custom_rules,
            )
            projected_items.append(item)
        page["items"] = projected_items
        page["display_mode"] = (display_mode or "multilevel").strip().lower()
        return page

    # ==================== Phase 1D：與既有 QAService 整合 ====================

    def _resolve_qa_service(self, qa_service: Optional[Any] = None) -> Any:
        """取得實際執行的 QAService（支援依賴注入 Fake/Mock，預設使用既有 QAService）"""
        if qa_service is not None:
            return qa_service
        if self._qa_service is not None:
            return self._qa_service
        from src.data.qa_service import QAService
        return QAService

    @staticmethod
    def _resolve_provider_default_model(
        provider: Optional[str],
        ai_source: str = "platform",
    ) -> Optional[str]:
        """若雲端呼叫未顯式指定 model，依 ai_source 由 LLMClient 對應供應商補齊一致模型名稱
        （平台模式納入 STUDYFLOW_PLATFORM_MODEL 覆寫；個人模式嚴格不受平台模型覆寫影響）
        """
        key = (provider or "").strip().lower()
        if not key:
            return None
        try:
            from src.data.llm_client import LLMClient
            if key not in LLMClient.PROVIDERS:
                return None
            if ai_source == "personal":
                return LLMClient.PROVIDERS[key].DEFAULT_MODEL
            cfg = LLMClient.resolve_runtime_config(ai_source="platform", provider=key)
            return cfg.get("model")
        except Exception:
            return None

    def get_qa_history(
        self,
        conversation_id: str,
        max_turns: int = 5,
    ) -> List[Dict[str, str]]:
        """取得與 QAService.answer_question(history=...) 完全相容的歷史問答清單

        - 僅回傳指定 conversation_id 內未軟刪且已完成配對之 [{user, assistant}]。
        - 自動略過本次尚未回覆的 pending user 訊息與已軟刪除訊息，絕不跨對話混入。
        """
        return self.get_conversation_history(conversation_id, max_turns=max_turns)

    def _resolve_effective_subject(
        self,
        conversation_id: str,
        subject: Optional[str],
    ) -> str:
        """解析追問實際使用的科目：優先採用顯式傳入 → 對話層級 Classification.subject → Conversation.subject_hint"""
        if subject is not None and str(subject).strip():
            return str(subject).strip()
        conv_cls = self.get_classification(conversation_id, target_type="conversation")
        if conv_cls and str(conv_cls.get("subject") or "").strip():
            return str(conv_cls["subject"]).strip()
        conv_data = self.get_conversation(conversation_id)
        if conv_data:
            return str(conv_data["conversation"].get("subject_hint") or "").strip()
        return ""

    @staticmethod
    def _combine_qa_sources(
        material_chunks: Optional[List[Dict[str, Any]]],
        web_sources: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """整合 QAService 教材片段與預留網路來源，準備交由 _build_sources_for_message 正規化落盤"""
        combined: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(material_chunks or [], start=1):
            if not isinstance(chunk, dict):
                continue
            item = dict(chunk)
            item.setdefault("source_type", "material")
            item["rank"] = idx
            combined.append(item)

        offset = len(combined)
        for idx, web_src in enumerate(web_sources or [], start=1):
            if not isinstance(web_src, dict):
                continue
            item = dict(web_src)
            item["source_type"] = "web"
            item.setdefault("rank", offset + idx)
            combined.append(item)
        return combined

    def _build_qa_handler(
        self,
        *,
        qa_service_obj: Any,
        subject: str,
        material_id: Optional[str],
        mode: str,
        ai_source: str,
        provider: Optional[str],
        model: Optional[str],
        personal_key: Optional[str],
        top_k: int,
        include_history: bool,
        max_history_turns: int,
        web_sources: Optional[List[Dict[str, Any]]],
        materials_override: Optional[List[Dict[str, Any]]],
        contents_override: Optional[Dict[str, Any]],
        allowed_material_ids: Optional[List[str]] = None,
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_ids: Optional[List[str]] = None,
        taxonomy_context: Optional[Dict[str, Any]] = None,
        enable_web_search: bool = False,
    ) -> Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]:
        """封裝呼叫既有 QAService.answer_question() 之 handler（確保金鑰零落盤、例外遮罩與供應商中立欄位轉譯）"""
        is_personal_req = str(ai_source or "").strip().lower() == "personal"
        transient_key = (personal_key or "").strip() or None if is_personal_req else None
        extra_secrets = [transient_key] if transient_key else None

        def _handler(user_msg: Dict[str, Any], conv_snapshot: Dict[str, Any]) -> Dict[str, Any]:
            cid = conv_snapshot["conversation_id"]
            qa_history: List[Dict[str, str]] = (
                self.get_qa_history(cid, max_turns=max_history_turns)
                if include_history
                else []
            )

            call_kwargs: Dict[str, Any] = {
                "question": user_msg["content"],
                "subject": subject,
                "material_id": material_id,
                "top_k": top_k,
                "mode": mode,
                "history": qa_history,
                "ai_source": "personal" if is_personal_req else "platform",
                "provider": (provider or "gemini").strip().lower() if is_personal_req else None,
                "model": model if is_personal_req else None,
                "personal_key": transient_key if is_personal_req else None,
            }
            if materials_override is not None:
                call_kwargs["materials_override"] = materials_override
            if contents_override is not None:
                call_kwargs["contents_override"] = contents_override
            if allowed_material_ids is not None:
                call_kwargs["allowed_material_ids"] = list(allowed_material_ids)
            # 僅於有實際分類參數或已注入 taxonomy_service 時傳遞，保持對既有簡化 FakeQAService 的向後相容
            if workspace_id is not None and str(workspace_id).strip():
                call_kwargs["workspace_id"] = str(workspace_id).strip()
            if subject_id is not None and str(subject_id).strip():
                call_kwargs["subject_id"] = str(subject_id).strip()
            if chapter_id is not None and str(chapter_id).strip():
                call_kwargs["chapter_id"] = str(chapter_id).strip()
            if concept_ids is not None:
                call_kwargs["concept_ids"] = list(concept_ids)
            if taxonomy_context is not None:
                call_kwargs["taxonomy_context"] = dict(taxonomy_context)
            if self._taxonomy_service is not None:
                call_kwargs["taxonomy_service"] = self._taxonomy_service
            if enable_web_search:
                call_kwargs["enable_web_search"] = True

            try:
                qa_res = qa_service_obj.answer_question(**call_kwargs)
            except Exception as exc:
                safe_diag = self._build_safe_qa_diagnostic(
                    exc,
                    extra_secrets=extra_secrets,
                )
                raise RuntimeError(safe_diag) from None

            if not isinstance(qa_res, dict):
                raise RuntimeError("QA_INVALID_RESPONSE (TypeError)")

            answer_text = str(qa_res.get("answer") or "").strip()
            if not answer_text:
                raise RuntimeError("QA_INVALID_RESPONSE (ValueError)")

            # 防禦性驗證 status：絕不將缺漏或未知 status 預設為 cloud_ai_success
            raw_status = str(qa_res.get("status") or "").strip()
            if not raw_status:
                raise RuntimeError("QA_INVALID_RESPONSE (ValueError)")
            mapped_status = map_qa_status(raw_status)
            if not mapped_status or mapped_status not in VALID_RESPONSE_STATUSES:
                raise RuntimeError("QA_INVALID_RESPONSE (ValueError)")

            resolved_mode = qa_res.get("mode") if qa_res.get("mode") in VALID_MODES else mode
            resolved_ai_source = (
                qa_res.get("ai_source")
                if qa_res.get("ai_source") in VALID_AI_SOURCES
                else ai_source
            )
            if "provider" in qa_res:
                resolved_provider = (
                    str(qa_res.get("provider") or "").strip().lower() or None
                )
            else:
                resolved_provider = (
                    str(provider or "").strip().lower() or None
                    if resolved_ai_source == "personal"
                    else None
                )
            if mapped_status == "cloud_ai_success":
                used_cloud_ai = bool(
                    qa_res["used_cloud_ai"]
                    if "used_cloud_ai" in qa_res
                    else qa_res.get("used_gemini", True)
                )
            else:
                used_cloud_ai = False
            if "model" in qa_res:
                resolved_model = str(qa_res.get("model") or "").strip() or None
            else:
                resolved_model = (
                    (str(model or "").strip() or None)
                    if resolved_ai_source == "personal"
                    else None
                )
            if resolved_model is None and used_cloud_ai:
                resolved_model = self._resolve_provider_default_model(
                    resolved_provider,
                    ai_source=resolved_ai_source,
                )

            combined_sources = self._combine_qa_sources(
                qa_res.get("sources"),
                web_sources,
            )

            return {
                "content": answer_text,
                "response_status": mapped_status,
                "raw_qa_status": raw_status,
                "mode": resolved_mode,
                "ai_source": resolved_ai_source,
                "provider": resolved_provider,
                "model": resolved_model,
                "used_cloud_ai": used_cloud_ai,
                "intent": qa_res.get("intent"),
                "quality_check": qa_res.get("quality_check"),
                "sources": combined_sources,
            }

        return _handler

    def ask_new_question(
        self,
        question: str,
        subject: str = "",
        material_id: Optional[str] = None,
        mode: str = "hybrid_tutor",
        ai_source: str = "platform",
        provider: str = "gemini",
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        top_k: int = 5,
        request_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        title: Optional[str] = None,
        summary: str = "",
        web_sources: Optional[List[Dict[str, Any]]] = None,
        materials_override: Optional[List[Dict[str, Any]]] = None,
        contents_override: Optional[Dict[str, Any]] = None,
        qa_service: Optional[Any] = None,
        raise_on_error: bool = False,
        workspace_id: Optional[str] = None,
        allowed_material_ids: Optional[List[str]] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_ids: Optional[List[str]] = None,
        taxonomy_context: Optional[Dict[str, Any]] = None,
        enable_web_search: bool = False,
    ) -> Dict[str, Any]:
        """針對新的主要問題建立獨立對話並透過既有 QAService 取得 AI 教學回覆

        - 空白提問直接驗證拒絕，不建立空對話。
        - 新對話 history 固定為空清單，絕不混入任何其他對話上下文。
        - 支援選填預生成 conversation_id：
          - 對話不存在時以該 ID 建立新對話並執行首輪請求。
          - 對話已存在且 request_id 屬於同一個請求時，沿用既有 execute_request() 達成冪等重送／失敗重試。
          - 對話已存在但未提供 request_id 或 request_id 不同，嚴格拒絕，絕不覆蓋既有對話。
        - personal_key 僅於當次請求透傳給 QAService，絕不寫入對話、訊息、來源或 Request 紀錄。
        """
        clean_q = (question or "").strip()
        if not clean_q:
            raise ConversationValidationError("提問內容不得為空")

        mode_clean = (mode or "hybrid_tutor").strip()
        if mode_clean not in VALID_MODES:
            raise ConversationValidationError(f"無效的教學模式：{mode}")

        source_clean = (ai_source or "platform").strip().lower()
        if source_clean not in VALID_AI_SOURCES:
            raise ConversationValidationError(f"無效的 ai_source：{ai_source}")

        provider_clean = (
            (provider or "gemini").strip().lower()
            if source_clean == "personal"
            else None
        )
        effective_model = model if source_clean == "personal" else None
        effective_personal_key = personal_key if source_clean == "personal" else None
        subject_clean = (subject or "").strip()
        qa_obj = self._resolve_qa_service(qa_service)

        pre_cid = (conversation_id or "").strip()
        effective_ws_id_for_scope = workspace_id
        if pre_cid and not self._has_nonempty_workspace_id(workspace_id):
            existing_preview = self.get_conversation(pre_cid, include_deleted_conversation=True)
            if existing_preview is not None:
                effective_ws_id_for_scope = existing_preview["conversation"].get("workspace_id")

        effective_allowed_material_ids = self._resolve_workspace_allowed_material_ids(
            effective_ws_id_for_scope,
            explicit_allowed_material_ids=allowed_material_ids,
        )

        handler = self._build_qa_handler(
            qa_service_obj=qa_obj,
            subject=subject_clean,
            material_id=material_id,
            mode=mode_clean,
            ai_source=source_clean,
            provider=provider_clean,
            model=effective_model,
            personal_key=effective_personal_key,
            top_k=top_k,
            include_history=False,
            max_history_turns=0,
            web_sources=web_sources,
            materials_override=materials_override,
            contents_override=contents_override,
            allowed_material_ids=effective_allowed_material_ids,
            workspace_id=effective_ws_id_for_scope,
            subject_id=subject_id,
            chapter_id=chapter_id,
            concept_ids=concept_ids,
            taxonomy_context=taxonomy_context,
            enable_web_search=enable_web_search,
        )

        if pre_cid:
            explicit_req_id = (request_id or "").strip()
            resolved_req_id = explicit_req_id or new_uuid()
            created_cls = None
            has_target_ws = self._has_nonempty_workspace_id(workspace_id)
            ws_lock_ctx = self._acquire_workspace_lock() if has_target_ws else nullcontext()

            # 嚴格遵守單向加鎖順序：先取 Workspace 協調鎖，再取 _conversation_locks[pre_cid]；
            # 建立／檢核完成後立即釋放兩層鎖，絕不於 execute_request 呼叫 AI 期間持有 Workspace 鎖。
            with ws_lock_ctx:
                with self._conversation_locks.acquire(pre_cid):
                    existing = self._repository.load_thread(pre_cid)
                    if existing is None:
                        created = self.create_conversation(
                            title=title,
                            first_question=clean_q,
                            summary=summary,
                            subject_hint=subject_clean,
                            default_mode=mode_clean,
                            conversation_id=pre_cid,
                            workspace_id=workspace_id,
                        )
                        created_cls = created["classification"]
                    else:
                        self._ensure_active_conversation(existing["conversation"], "重送新問題請求")
                        existing_reqs = existing.get("requests") or {}
                        existing_msgs = existing.get("messages") or []
                        if not explicit_req_id:
                            raise ConversationValidationError(
                                f"對話 {pre_cid} 已存在，重送 ask_new_question 必須提供相同 request_id"
                            )
                        if explicit_req_id not in existing_reqs:
                            # 僅允許同一預生成 conversation_id 剛建立完尚未落盤首筆請求的併發雙擊進入請求鎖序列化；
                            # 若既有對話已有任何其他請求或訊息，一律拒絕以防覆蓋
                            if existing_reqs or existing_msgs:
                                raise ConversationValidationError(
                                    f"對話 {pre_cid} 已存在且 request_id ({explicit_req_id}) 不屬於原請求，禁止覆蓋既有對話"
                                )
                        created_cls = next(
                            (
                                copy.deepcopy(c)
                                for c in (existing.get("classifications") or [])
                                if c.get("target_type") == "conversation" and c.get("target_id") == pre_cid
                            ),
                            None,
                        )

            res = self.execute_request(
                conversation_id=pre_cid,
                user_content=clean_q,
                handler=handler,
                request_id=resolved_req_id,
                mode=mode_clean,
                raise_on_error=raise_on_error,
            )
            res["classification"] = created_cls
        else:
            res = self.start_new_conversation(
                question=clean_q,
                subject_hint=subject_clean,
                default_mode=mode_clean,
                summary=summary,
                request_id=request_id,
                handler=handler,
                title=title,
                raise_on_error=raise_on_error,
                workspace_id=workspace_id,
            )

        if res.get("status") == "failed":
            diag = self._sanitize_error_text(
                res.get("diagnostic_error") or res.get("error") or "QA_EXECUTION_ERROR",
                extra_secrets=[personal_key] if personal_key else None,
            )
            res["diagnostic_error"] = diag
            if res.get("aborted_reason") == "conversation_deleted":
                res["error"] = "對話已軟刪除，本次請求已中止。"
            elif res.get("aborted_reason") == "user_message_deleted":
                res["error"] = "對應提問已刪除，本次請求已中止。"
            else:
                res["error"] = self.GENERIC_AI_ERROR_MESSAGE
        return res

    def ask_followup(
        self,
        conversation_id: str,
        question: str,
        subject: Optional[str] = None,
        material_id: Optional[str] = None,
        mode: Optional[str] = None,
        ai_source: str = "platform",
        provider: str = "gemini",
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        top_k: int = 5,
        max_history_turns: int = 5,
        request_id: Optional[str] = None,
        web_sources: Optional[List[Dict[str, Any]]] = None,
        materials_override: Optional[List[Dict[str, Any]]] = None,
        contents_override: Optional[Dict[str, Any]] = None,
        qa_service: Optional[Any] = None,
        raise_on_error: bool = False,
        workspace_id: Optional[str] = None,
        allowed_material_ids: Optional[List[str]] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_ids: Optional[List[str]] = None,
        taxonomy_context: Optional[Dict[str, Any]] = None,
        enable_web_search: bool = False,
    ) -> Dict[str, Any]:
        """於指定既有對話中延續追問（僅取本對話有效歷史傳入 QAService，支援同 request_id 安全重試）

        - 封存或軟刪除對話一律拒絕一般追問。
        - 自動排除本次尚未回覆之 user 訊息與已軟刪訊息，確保 history 不重複亦不跨對話污染。
        - personal_key 僅透傳當次請求，絕不落盤或殘留於錯誤訊息。
        """
        cid = (conversation_id or "").strip()
        if not cid:
            raise ConversationValidationError("conversation_id 不得為空")
        clean_q = (question or "").strip()
        if not clean_q:
            raise ConversationValidationError("追問內容不得為空")

        if mode is not None and mode not in VALID_MODES:
            raise ConversationValidationError(f"無效的教學模式：{mode}")

        source_clean = (ai_source or "platform").strip().lower()
        if source_clean not in VALID_AI_SOURCES:
            raise ConversationValidationError(f"無效的 ai_source：{ai_source}")

        conv_data = self.get_conversation(cid, include_deleted_conversation=True)
        if conv_data is None:
            raise ConversationNotFoundError(f"找不到對話：{cid}")

        conv_obj = conv_data["conversation"]
        self._ensure_active_conversation(conv_obj, "繼續追問")

        # 嚴格 Workspace 一致性守衛：呼叫端若指定 workspace_id，必須與該對話實際歸屬一致
        conv_ws_id = conv_obj.get("workspace_id")
        if workspace_id is not None and str(workspace_id).strip():
            req_ws_id = str(workspace_id).strip()
            if conv_ws_id != req_ws_id:
                raise ConversationValidationError(
                    f"跨學習資料夾追問被拒絕：對話歸屬 ({conv_ws_id!r}) 與目前範圍 ({req_ws_id!r}) 不一致"
                )

        active_mode = mode or conv_obj.get("default_mode") or "hybrid_tutor"
        effective_subject = self._resolve_effective_subject(cid, subject)
        provider_clean = (
            (provider or "gemini").strip().lower()
            if source_clean == "personal"
            else None
        )
        effective_model = model if source_clean == "personal" else None
        effective_personal_key = personal_key if source_clean == "personal" else None
        qa_obj = self._resolve_qa_service(qa_service)

        # 以對話實際歸屬的 workspace_id 為主解析白名單（未持對話鎖，嚴格遵守單向加鎖順序）
        effective_allowed_material_ids = self._resolve_workspace_allowed_material_ids(
            conv_ws_id,
            explicit_allowed_material_ids=allowed_material_ids,
        )

        handler = self._build_qa_handler(
            qa_service_obj=qa_obj,
            subject=effective_subject,
            material_id=material_id,
            mode=active_mode,
            ai_source=source_clean,
            provider=provider_clean,
            model=effective_model,
            personal_key=effective_personal_key,
            top_k=top_k,
            include_history=True,
            max_history_turns=max_history_turns,
            web_sources=web_sources,
            materials_override=materials_override,
            contents_override=contents_override,
            allowed_material_ids=effective_allowed_material_ids,
            workspace_id=conv_ws_id,
            subject_id=subject_id,
            chapter_id=chapter_id,
            concept_ids=concept_ids,
            taxonomy_context=taxonomy_context,
            enable_web_search=enable_web_search,
        )

        res = self.continue_conversation(
            conversation_id=cid,
            followup_question=clean_q,
            request_id=request_id,
            handler=handler,
            mode=active_mode,
            raise_on_error=raise_on_error,
        )
        if res.get("status") == "failed":
            diag = self._sanitize_error_text(
                res.get("diagnostic_error") or res.get("error") or "QA_EXECUTION_ERROR",
                extra_secrets=[personal_key] if personal_key else None,
            )
            res["diagnostic_error"] = diag
            if res.get("aborted_reason") == "conversation_deleted":
                res["error"] = "對話已軟刪除，本次請求已中止。"
            elif res.get("aborted_reason") == "user_message_deleted":
                res["error"] = "對應提問已刪除，本次請求已中止。"
            else:
                res["error"] = self.GENERIC_AI_ERROR_MESSAGE
        return res
