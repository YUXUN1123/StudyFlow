# src/data/push_subscription_repository.py
"""StudyFlow Web Push 多裝置訂閱與投遞紀錄儲存層（階段 1）。

設計原則：
1. 嚴格透過 UserStorageContext.from_identity() 解析使用者根目錄，絕不自行拼接路徑。
2. 僅允許已登入 Google 使用者（user_type == "authenticated"）建立與操作持久訂閱，嚴格拒絕訪客與無效身分。
3. 以 endpoint SHA-256 前 16 碼建立穩定 subscription_id，同一 endpoint 重複註冊採冪等更新。
4. 推播去重採「notification_id + subscription_id」複合鍵，確保不同裝置各自獨立投遞、失敗可安全重試。
5. 所有檔案寫入均採用同目錄暫存檔 + fsync + os.replace 原子寫入。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.data.user_storage_context import UserStorageContext

PUSH_SUBSCRIPTIONS_FILENAME = "push_subscriptions.json"
PUSH_DELIVERY_LOG_FILENAME = "push_delivery_log.json"
PUSH_SCHEMA_VERSION = 1

_PUSH_IO_LOCK = threading.RLock()


class PushAuthError(PermissionError):
    """未登入 Google 帳號、訪客或無效身分嘗試存取推播訂閱時拋出。"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_subscription_id(endpoint: str) -> str:
    """依推播 endpoint 產生穩定的 16 字元 hex subscription_id。"""
    clean = str(endpoint or "").strip()
    if not clean:
        raise ValueError("endpoint 不可為空")
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:16]


def make_delivery_key(notification_id: str, subscription_id: str) -> str:
    """建立「通知事件 + 裝置」複合投遞鍵。"""
    nid = str(notification_id or "").strip()
    sid = str(subscription_id or "").strip()
    if not nid or not sid:
        raise ValueError("notification_id 與 subscription_id 皆不可為空")
    return f"{nid}::{sid}"


def _atomic_write_json(target_path: str, payload: Dict[str, Any]) -> None:
    parent_dir = os.path.dirname(os.path.abspath(target_path))
    with _PUSH_IO_LOCK:
        os.makedirs(parent_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=".push_tmp_",
            suffix=".tmp",
            dir=parent_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise


def _read_json_dict(target_path: str) -> Optional[Dict[str, Any]]:
    with _PUSH_IO_LOCK:
        if not os.path.isfile(target_path):
            return None
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception:
            return None


class PushSubscriptionRepository:
    """單一已登入 Google 使用者的多裝置 Web Push 訂閱與投遞紀錄儲存庫。"""

    def __init__(
        self,
        identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> None:
        self._ctx = self._require_authenticated_context(identity, base_data_dir=base_data_dir)
        self._subs_path = self._ctx.get_path(PUSH_SUBSCRIPTIONS_FILENAME)
        self._log_path = self._ctx.get_path(PUSH_DELIVERY_LOG_FILENAME)

    @staticmethod
    def _require_authenticated_context(
        identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> UserStorageContext:
        if not isinstance(identity, dict) or not identity:
            raise PushAuthError("僅允許已登入 Google 使用者使用跨裝置推播功能")
        if not bool(identity.get("is_authenticated")):
            raise PushAuthError("訪客模式不支援跨裝置推播訂閱，請先登入 Google 帳號")
        try:
            ctx = UserStorageContext.from_identity(identity, base_data_dir=base_data_dir)
        except ValueError as exc:
            raise PushAuthError(str(exc)) from exc
        if ctx.user_type != "authenticated":
            raise PushAuthError("僅允許已登入 Google 使用者使用跨裝置推播功能")
        return ctx

    @property
    def owner_user_id(self) -> str:
        return self._ctx.effective_owner_id

    @property
    def subscriptions_path(self) -> str:
        return self._subs_path

    @property
    def delivery_log_path(self) -> str:
        return self._log_path

    # ==================== 多裝置訂閱 CRUD ====================

    def _load_subs_store(self) -> Dict[str, Any]:
        raw = _read_json_dict(self._subs_path)
        if not raw or not isinstance(raw.get("subscriptions"), dict):
            return {
                "schema_version": PUSH_SCHEMA_VERSION,
                "owner_user_id": self.owner_user_id,
                "updated_at": _utc_now_iso(),
                "subscriptions": {},
            }
        return {
            "schema_version": PUSH_SCHEMA_VERSION,
            "owner_user_id": self.owner_user_id,
            "updated_at": str(raw.get("updated_at") or _utc_now_iso()),
            "subscriptions": copy.deepcopy(raw["subscriptions"]),
        }

    def _save_subs_store(self, store: Dict[str, Any]) -> None:
        store["schema_version"] = PUSH_SCHEMA_VERSION
        store["owner_user_id"] = self.owner_user_id
        store["updated_at"] = _utc_now_iso()
        _atomic_write_json(self._subs_path, store)

    def list_subscriptions(self, *, enabled_only: bool = False) -> List[Dict[str, Any]]:
        with _PUSH_IO_LOCK:
            store = self._load_subs_store()
            items = list(store["subscriptions"].values())
        if enabled_only:
            items = [it for it in items if bool(it.get("enabled", True))]
        items.sort(key=lambda x: str(x.get("created_at") or ""))
        return copy.deepcopy(items)

    def get_subscription(self, subscription_id: str) -> Optional[Dict[str, Any]]:
        sid = str(subscription_id or "").strip()
        if not sid:
            return None
        with _PUSH_IO_LOCK:
            store = self._load_subs_store()
            rec = store["subscriptions"].get(sid)
            return copy.deepcopy(rec) if isinstance(rec, dict) else None

    def upsert_subscription(
        self,
        *,
        endpoint: str,
        p256dh: str,
        auth: str,
        device_label: str = "",
        enabled: bool = True,
    ) -> Dict[str, Any]:
        """新增或冪等更新單一裝置訂閱（依 endpoint hash 產生穩定 subscription_id）。"""
        clean_ep = str(endpoint or "").strip()
        clean_p256dh = str(p256dh or "").strip()
        clean_auth = str(auth or "").strip()
        clean_label = str(device_label or "").strip()[:120]
        sid = compute_subscription_id(clean_ep)
        now = _utc_now_iso()

        with _PUSH_IO_LOCK:
            store = self._load_subs_store()
            existing = store["subscriptions"].get(sid)
            if isinstance(existing, dict):
                record = copy.deepcopy(existing)
                record["endpoint"] = clean_ep
                record["keys"] = {"p256dh": clean_p256dh, "auth": clean_auth}
                if clean_label:
                    record["device_label"] = clean_label
                record["enabled"] = bool(enabled)
                record["last_seen_at"] = now
                record["updated_at"] = now
            else:
                record = {
                    "subscription_id": sid,
                    "owner_user_id": self.owner_user_id,
                    "endpoint": clean_ep,
                    "keys": {"p256dh": clean_p256dh, "auth": clean_auth},
                    "device_label": clean_label or "未命名裝置",
                    "enabled": bool(enabled),
                    "created_at": now,
                    "updated_at": now,
                    "last_seen_at": now,
                    "last_push_status": "never",
                    "last_success_at": None,
                    "last_failure_at": None,
                    "last_error": None,
                    "failure_count": 0,
                }
            store["subscriptions"][sid] = record
            self._save_subs_store(store)
            return copy.deepcopy(record)

    def set_device_enabled(self, subscription_id: str, enabled: bool) -> Optional[Dict[str, Any]]:
        sid = str(subscription_id or "").strip()
        if not sid:
            return None
        now = _utc_now_iso()
        with _PUSH_IO_LOCK:
            store = self._load_subs_store()
            rec = store["subscriptions"].get(sid)
            if not isinstance(rec, dict):
                return None
            rec["enabled"] = bool(enabled)
            rec["updated_at"] = now
            rec["last_seen_at"] = now
            store["subscriptions"][sid] = rec
            self._save_subs_store(store)
            return copy.deepcopy(rec)

    def delete_subscription(self, subscription_id: str) -> bool:
        sid = str(subscription_id or "").strip()
        if not sid:
            return False
        with _PUSH_IO_LOCK:
            store = self._load_subs_store()
            if sid not in store["subscriptions"]:
                return False
            del store["subscriptions"][sid]
            self._save_subs_store(store)
            return True

    def record_push_result(
        self,
        subscription_id: str,
        *,
        success: bool,
        error_summary: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        sid = str(subscription_id or "").strip()
        if not sid:
            return None
        now = _utc_now_iso()
        with _PUSH_IO_LOCK:
            store = self._load_subs_store()
            rec = store["subscriptions"].get(sid)
            if not isinstance(rec, dict):
                return None
            rec["updated_at"] = now
            if success:
                rec["last_push_status"] = "succeeded"
                rec["last_success_at"] = now
                rec["last_error"] = None
                rec["failure_count"] = 0
            else:
                rec["last_push_status"] = "failed"
                rec["last_failure_at"] = now
                rec["last_error"] = str(error_summary or "推播發送失敗")[:240]
                rec["failure_count"] = int(rec.get("failure_count") or 0) + 1
            store["subscriptions"][sid] = rec
            self._save_subs_store(store)
            return copy.deepcopy(rec)

    # ==================== 通知事件 × 裝置 投遞去重紀錄 ====================

    def _load_delivery_log(self) -> Dict[str, Any]:
        raw = _read_json_dict(self._log_path)
        if not raw or not isinstance(raw.get("deliveries"), dict):
            return {
                "schema_version": PUSH_SCHEMA_VERSION,
                "owner_user_id": self.owner_user_id,
                "updated_at": _utc_now_iso(),
                "deliveries": {},
            }
        return {
            "schema_version": PUSH_SCHEMA_VERSION,
            "owner_user_id": self.owner_user_id,
            "updated_at": str(raw.get("updated_at") or _utc_now_iso()),
            "deliveries": copy.deepcopy(raw["deliveries"]),
        }

    def _save_delivery_log(self, log: Dict[str, Any]) -> None:
        log["schema_version"] = PUSH_SCHEMA_VERSION
        log["owner_user_id"] = self.owner_user_id
        log["updated_at"] = _utc_now_iso()
        _atomic_write_json(self._log_path, log)

    def get_delivery_record(
        self,
        notification_id: str,
        subscription_id: str,
    ) -> Optional[Dict[str, Any]]:
        key = make_delivery_key(notification_id, subscription_id)
        with _PUSH_IO_LOCK:
            log = self._load_delivery_log()
            rec = log["deliveries"].get(key)
            return copy.deepcopy(rec) if isinstance(rec, dict) else None

    def is_delivered(self, notification_id: str, subscription_id: str) -> bool:
        """僅當該 (notification_id, subscription_id) 明確為 status=='sent' 時回傳 True；失敗狀態允許安全重試。"""
        rec = self.get_delivery_record(notification_id, subscription_id)
        return bool(rec and rec.get("status") == "sent")

    def record_delivery(
        self,
        notification_id: str,
        subscription_id: str,
        *,
        success: bool,
        error_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        key = make_delivery_key(notification_id, subscription_id)
        now = _utc_now_iso()
        with _PUSH_IO_LOCK:
            log = self._load_delivery_log()
            existing = log["deliveries"].get(key)
            attempts = int(existing.get("attempts") or 0) + 1 if isinstance(existing, dict) else 1
            record = {
                "delivery_key": key,
                "notification_id": str(notification_id).strip(),
                "subscription_id": str(subscription_id).strip(),
                "status": "sent" if success else "failed",
                "attempts": attempts,
                "last_attempt_at": now,
                "sent_at": now if success else (existing.get("sent_at") if isinstance(existing, dict) else None),
                "last_error": None if success else str(error_summary or "推播發送失敗")[:240],
            }
            log["deliveries"][key] = record
            self._save_delivery_log(log)
            return copy.deepcopy(record)
