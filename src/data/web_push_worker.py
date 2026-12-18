# src/data/web_push_worker.py
"""StudyFlow Web Push 階段 3：背景排程 Worker。

設計原則：
1. 僅針對 UserRepository 中已註冊的 Google 使用者執行推播，絕不掃描或推播給訪客。
2. 嚴格以使用者自己的 identity（{"is_authenticated": True, "user_id": uid}）
   呼叫既有 NotificationService 取得有效通知，不重新實作通知判斷邏輯。
3. 推播去重與重試完全獨立於站內通知已讀狀態，依賴 PushSubscriptionRepository 的
   (notification_id, subscription_id) delivery log。
4. 單一裝置或單一使用者失敗絕不影響其他裝置與使用者；遇 HTTP 404/410 沿用 WebPushService 自動清理。
5. 未設定 VAPID 金鑰時安全停用推播，不崩潰、不呼叫外部服務。
6. 以 process-level 鎖與 threading.Event 保證不重複啟動、不阻塞 Gradio UI，並支援獨立程序執行。
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from src.data.notification_service import NotificationService
from src.data.push_subscription_repository import PushSubscriptionRepository
from src.data.user_repository import UserRepository
from src.data.web_push_service import WebPushService

logger = logging.getLogger(__name__)

DEFAULT_WORKER_INTERVAL_SECONDS = 60.0
DEFAULT_MAX_RETRY_ATTEMPTS = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 300.0


def _parse_positive_float(raw: Optional[str], default: float, *, minimum: float = 1.0) -> float:
    try:
        val = float(str(raw or "").strip())
        if val >= minimum:
            return val
    except (TypeError, ValueError):
        pass
    return default


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _build_push_payload(notification: Dict[str, Any]) -> Dict[str, Any]:
    """將 NotificationService 產出的通知轉換為不含敏感教材內容的 Web Push 負載。"""
    title = str(notification.get("title") or "StudyFlow 學習提醒").strip()[:120]
    body = str(notification.get("message") or "").strip()[:240]
    return {
        "title": title,
        "body": body,
        "type": str(notification.get("type") or "notification"),
        "target_page": str(notification.get("target_page") or "讀書規劃"),
        "notification_id": str(notification.get("notification_id") or ""),
        "url": "/",
    }


class WebPushSchedulerWorker:
    """跨裝置 Web Push 背景排程器（防重複啟動、非阻塞、支援獨立程序或 FastAPI 生命週期）。"""

    def __init__(
        self,
        *,
        user_repository: Optional[UserRepository] = None,
        base_data_dir: Optional[str] = None,
        interval_seconds: Optional[float] = None,
        max_retry_attempts: int = DEFAULT_MAX_RETRY_ATTEMPTS,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sender: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._user_repository = user_repository
        self._base_data_dir = base_data_dir
        if interval_seconds is None:
            self._interval_seconds = _parse_positive_float(
                os.getenv("WEB_PUSH_WORKER_INTERVAL_SECONDS"),
                DEFAULT_WORKER_INTERVAL_SECONDS,
                minimum=1.0,
            )
        else:
            self._interval_seconds = max(0.05, float(interval_seconds))
        self._max_retry_attempts = max(1, int(max_retry_attempts))
        self._retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._sender = sender

        self._lifecycle_lock = threading.Lock()
        self._tick_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def interval_seconds(self) -> float:
        return self._interval_seconds

    @property
    def is_running(self) -> bool:
        with self._lifecycle_lock:
            return self._thread is not None and self._thread.is_alive()

    def _get_user_repository(self) -> UserRepository:
        if self._user_repository is not None:
            return self._user_repository
        return UserRepository()

    def _should_skip_delivery(
        self,
        repo: PushSubscriptionRepository,
        notification_id: str,
        subscription_id: str,
        *,
        now_utc: datetime,
    ) -> Optional[str]:
        """依據既有 delivery log 判斷是否應略過（已送達、超過重試上限或冷卻中）。"""
        rec = repo.get_delivery_record(notification_id, subscription_id)
        if not isinstance(rec, dict):
            return None
        status = str(rec.get("status") or "").strip().lower()
        if status == "sent":
            return "already_delivered"
        if status == "failed":
            attempts = int(rec.get("attempts") or 0)
            if attempts >= self._max_retry_attempts:
                return "max_retries_exceeded"
            if self._retry_backoff_seconds > 0:
                last_at = _parse_iso_utc(rec.get("last_attempt_at"))
                if last_at is not None:
                    elapsed = (now_utc - last_at).total_seconds()
                    if elapsed < self._retry_backoff_seconds:
                        return "retry_backoff"
        return None

    def _process_single_user(
        self,
        user_id: str,
        *,
        today: Optional[date] = None,
        now_utc: datetime,
    ) -> Dict[str, int]:
        stats = {
            "sent": 0,
            "skipped": 0,
            "failed": 0,
            "removed_expired": 0,
        }
        uid = str(user_id or "").strip()
        if not uid or uid.startswith("guest-"):
            return stats

        identity = {"is_authenticated": True, "user_id": uid}
        devices = WebPushService.list_devices(
            identity,
            enabled_only=True,
            base_data_dir=self._base_data_dir,
        )
        if not devices:
            return stats

        listing = NotificationService.list_notifications(
            identity,
            today=today,
            base_data_dir=self._base_data_dir,
        )
        notifications: List[Dict[str, Any]] = listing.get("notifications") or []
        if not notifications:
            return stats

        repo = PushSubscriptionRepository(identity, base_data_dir=self._base_data_dir)
        for item in notifications:
            nid = str(item.get("notification_id") or "").strip()
            if not nid:
                continue
            payload = _build_push_payload(item)
            for dev in devices:
                sid = str(dev.get("subscription_id") or "").strip()
                if not sid:
                    continue
                try:
                    skip_reason = self._should_skip_delivery(
                        repo,
                        nid,
                        sid,
                        now_utc=now_utc,
                    )
                    if skip_reason:
                        stats["skipped"] += 1
                        continue

                    res = WebPushService.send_to_device(
                        identity,
                        sid,
                        payload,
                        notification_id=nid,
                        base_data_dir=self._base_data_dir,
                        sender=self._sender,
                    )
                    if res.get("sent"):
                        stats["sent"] += 1
                    elif res.get("removed_expired"):
                        stats["removed_expired"] += 1
                        stats["failed"] += 1
                    elif res.get("skipped_reason") in (
                        "already_delivered",
                        "device_disabled",
                        "subscription_not_found",
                    ):
                        stats["skipped"] += 1
                    else:
                        stats["failed"] += 1
                except Exception as exc:
                    stats["failed"] += 1
                    logger.warning(
                        "[WebPushWorker] 裝置推播異常 user_id=%s subscription_id=%s err=%s",
                        uid,
                        sid,
                        type(exc).__name__,
                    )
        return stats

    def run_once(
        self,
        *,
        today: Optional[date] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """執行單次全站已註冊使用者推播掃描（具單飛鎖避免重疊執行）。"""
        if not self._tick_lock.acquire(blocking=False):
            return {
                "enabled": WebPushService.is_configured(),
                "skipped_reason": "already_running_tick",
                "users_checked": 0,
                "sent_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "removed_expired_count": 0,
            }
        try:
            if not WebPushService.is_configured():
                return {
                    "enabled": False,
                    "skipped_reason": "vapid_not_configured",
                    "users_checked": 0,
                    "sent_count": 0,
                    "skipped_count": 0,
                    "failed_count": 0,
                    "removed_expired_count": 0,
                }

            current_utc = now_utc or datetime.now(timezone.utc)
            users = self._get_user_repository().list_users()
            summary = {
                "enabled": True,
                "skipped_reason": None,
                "users_checked": 0,
                "sent_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "removed_expired_count": 0,
            }

            for profile in users:
                if self._stop_event.is_set():
                    break
                uid = str(profile.get("user_id") or "").strip()
                if not uid or uid.startswith("guest-"):
                    continue
                summary["users_checked"] += 1
                try:
                    u_stats = self._process_single_user(
                        uid,
                        today=today,
                        now_utc=current_utc,
                    )
                    summary["sent_count"] += u_stats["sent"]
                    summary["skipped_count"] += u_stats["skipped"]
                    summary["failed_count"] += u_stats["failed"]
                    summary["removed_expired_count"] += u_stats["removed_expired"]
                except Exception as exc:
                    summary["failed_count"] += 1
                    logger.warning(
                        "[WebPushWorker] 使用者掃描異常 user_id=%s err=%s",
                        uid,
                        type(exc).__name__,
                    )
            return summary
        finally:
            self._tick_lock.release()

    def _run_loop(self) -> None:
        logger.info(
            "[WebPushWorker] 背景排程已啟動（interval=%.1fs, max_retries=%d）",
            self._interval_seconds,
            self._max_retry_attempts,
        )
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as exc:
                logger.warning("[WebPushWorker] 排程週期例外：%s", type(exc).__name__)
            if self._stop_event.wait(self._interval_seconds):
                break
        logger.info("[WebPushWorker] 背景排程已停止")

    def start(self) -> bool:
        """啟動背景排程（冪等：若已啟動則不重複建立執行緒並回傳 False）。"""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            t = threading.Thread(
                target=self._run_loop,
                name="studyflow-web-push-worker",
                daemon=True,
            )
            self._thread = t
            t.start()
            return True

    def stop(self, *, timeout: float = 5.0) -> bool:
        """安全停止背景排程並等待執行緒結束。"""
        with self._lifecycle_lock:
            t = self._thread
            if t is None:
                self._stop_event.set()
                return False
            self._stop_event.set()
        if t.is_alive():
            t.join(timeout=timeout)
        with self._lifecycle_lock:
            if self._thread is t and not t.is_alive():
                self._thread = None
        return not t.is_alive()


_GLOBAL_WORKER_LOCK = threading.Lock()
_GLOBAL_WEB_PUSH_WORKER: Optional[WebPushSchedulerWorker] = None


def get_global_web_push_worker() -> WebPushSchedulerWorker:
    """取得行程內唯一的 WebPushSchedulerWorker 單例。"""
    global _GLOBAL_WEB_PUSH_WORKER
    with _GLOBAL_WORKER_LOCK:
        if _GLOBAL_WEB_PUSH_WORKER is None:
            _GLOBAL_WEB_PUSH_WORKER = WebPushSchedulerWorker()
        return _GLOBAL_WEB_PUSH_WORKER


if __name__ == "__main__":
    # 支援獨立程序執行（適用於多 worker 部署架構）：python -m src.data.web_push_worker
    import signal
    import time

    from src.config import load_local_env

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_local_env()
    worker = get_global_web_push_worker()
    worker.start()

    def _handle_sig(_signum, _frame):
        worker.stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    while worker.is_running:
        time.sleep(0.5)
