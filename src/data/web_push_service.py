# src/data/web_push_service.py
"""StudyFlow Web Push 推播服務層（階段 1：訂閱驗證、裝置管理與安全發送）。

設計原則：
1. 僅允許已登入 Google 使用者管理與發送推播，訪客與無效身分一律拒絕。
2. 嚴格從伺服器端 auth_identity 建立專屬 PushSubscriptionRepository，不接受前端傳入 user_id。
3. 缺少 VAPID 設定或未安裝 pywebpush 時安全停用，絕不導致 StudyFlow 啟動失敗。
4. VAPID 私鑰絕不回傳至前端、公開狀態或錯誤訊息。
5. 遇 HTTP 404 / 410 Gone 自動清理過期訂閱；推播去重以 (notification_id, subscription_id) 為單位。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from src.config import get_vapid_config
from src.data.push_subscription_repository import (
    PushAuthError,
    PushSubscriptionRepository,
)

logger = logging.getLogger(__name__)


class WebPushValidationError(ValueError):
    """推播訂閱資料或推播負載格式不合法時拋出。"""


def _extract_http_status(exc: Exception) -> Optional[int]:
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    return None


def _safe_error_summary(exc: Exception, status_code: Optional[int] = None) -> str:
    """產出不含私鑰或敏感 Token 的安全錯誤摘要。"""
    if status_code is not None:
        return f"Push service HTTP {status_code} ({type(exc).__name__})"
    return f"Web push error ({type(exc).__name__})"


def validate_subscription_payload(subscription: Any) -> Dict[str, str]:
    """驗證瀏覽器 PushSubscription JSON 格式並回傳正規化欄位。"""
    if not isinstance(subscription, dict):
        raise WebPushValidationError("訂閱資料必須為 JSON 物件")

    endpoint = str(subscription.get("endpoint") or "").strip()
    if not endpoint:
        raise WebPushValidationError("訂閱資料缺少 endpoint")
    parsed = urlparse(endpoint)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise WebPushValidationError("推播 endpoint 必須為有效的 HTTPS 網址")

    keys = subscription.get("keys")
    if not isinstance(keys, dict):
        raise WebPushValidationError("訂閱資料缺少 keys 物件")
    p256dh = str(keys.get("p256dh") or "").strip()
    auth = str(keys.get("auth") or "").strip()
    if not p256dh or not auth:
        raise WebPushValidationError("訂閱資料 keys 必須包含有效的 p256dh 與 auth")

    return {
        "endpoint": endpoint,
        "p256dh": p256dh,
        "auth": auth,
    }


def _default_pywebpush_sender(
    *,
    subscription_info: Dict[str, Any],
    data: str,
    vapid_private_key: str,
    vapid_claims: Dict[str, Any],
    ttl: int = 3600,
) -> Any:
    try:
        from pywebpush import webpush
    except ImportError as exc:
        raise RuntimeError("尚未安裝 pywebpush 套件") from exc
    return webpush(
        subscription_info=subscription_info,
        data=data,
        vapid_private_key=vapid_private_key,
        vapid_claims=vapid_claims,
        ttl=ttl,
    )


class WebPushService:
    """StudyFlow 跨裝置 Web Push 推播核心服務。"""

    @staticmethod
    def get_public_status() -> Dict[str, Any]:
        """回傳不含私鑰的公開設定狀態（可供前端檢查是否啟用與取得公鑰）。"""
        cfg = get_vapid_config()
        return {
            "enabled": bool(cfg["configured"]),
            "public_key": cfg["public_key"] if cfg["configured"] else "",
        }

    @staticmethod
    def is_configured() -> bool:
        return bool(get_vapid_config()["configured"])

    @staticmethod
    def _repo(
        identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> PushSubscriptionRepository:
        return PushSubscriptionRepository(identity, base_data_dir=base_data_dir)

    # ==================== 裝置訂閱管理 ====================

    @classmethod
    def register_device(
        cls,
        identity: Optional[Dict[str, Any]],
        subscription: Dict[str, Any],
        *,
        device_label: str = "",
        base_data_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """為已登入 Google 使用者註冊或冪等更新單一裝置推播訂閱。"""
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        norm = validate_subscription_payload(subscription)
        return repo.upsert_subscription(
            endpoint=norm["endpoint"],
            p256dh=norm["p256dh"],
            auth=norm["auth"],
            device_label=device_label,
            enabled=True,
        )

    @classmethod
    def list_devices(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        enabled_only: bool = False,
        base_data_dir: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        return repo.list_subscriptions(enabled_only=enabled_only)

    @classmethod
    def set_device_enabled(
        cls,
        identity: Optional[Dict[str, Any]],
        subscription_id: str,
        enabled: bool,
        *,
        base_data_dir: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        return repo.set_device_enabled(subscription_id, enabled)

    @classmethod
    def remove_device(
        cls,
        identity: Optional[Dict[str, Any]],
        subscription_id: str,
        *,
        base_data_dir: Optional[str] = None,
    ) -> bool:
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        return repo.delete_subscription(subscription_id)

    # ==================== 推播發送（單一裝置／多裝置事件去重） ====================

    @classmethod
    def send_to_device(
        cls,
        identity: Optional[Dict[str, Any]],
        subscription_id: str,
        payload: Dict[str, Any],
        *,
        notification_id: Optional[str] = None,
        base_data_dir: Optional[str] = None,
        sender: Optional[Callable[..., Any]] = None,
    ) -> Dict[str, Any]:
        """向單一裝置發送推播，支援 (notification_id, subscription_id) 去重與 404/410 自動清理。"""
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        cfg = get_vapid_config()
        if not cfg["configured"]:
            return {
                "sent": False,
                "skipped_reason": "vapid_not_configured",
                "subscription_id": subscription_id,
                "removed_expired": False,
                "error": None,
            }

        sub = repo.get_subscription(subscription_id)
        if sub is None:
            return {
                "sent": False,
                "skipped_reason": "subscription_not_found",
                "subscription_id": subscription_id,
                "removed_expired": False,
                "error": None,
            }

        if not bool(sub.get("enabled", True)):
            return {
                "sent": False,
                "skipped_reason": "device_disabled",
                "subscription_id": subscription_id,
                "removed_expired": False,
                "error": None,
            }

        clean_nid = str(notification_id or "").strip() or None
        if clean_nid and repo.is_delivered(clean_nid, subscription_id):
            return {
                "sent": False,
                "skipped_reason": "already_delivered",
                "subscription_id": subscription_id,
                "removed_expired": False,
                "error": None,
            }

        send_fn = sender or _default_pywebpush_sender
        sub_info = {
            "endpoint": sub["endpoint"],
            "keys": {
                "p256dh": sub["keys"]["p256dh"],
                "auth": sub["keys"]["auth"],
            },
        }
        body_str = json.dumps(payload, ensure_ascii=False)
        claims = {"sub": cfg["subject"]}

        try:
            send_fn(
                subscription_info=sub_info,
                data=body_str,
                vapid_private_key=cfg["private_key"],
                vapid_claims=claims,
            )
            repo.record_push_result(subscription_id, success=True)
            if clean_nid:
                repo.record_delivery(clean_nid, subscription_id, success=True)
            return {
                "sent": True,
                "skipped_reason": None,
                "subscription_id": subscription_id,
                "removed_expired": False,
                "error": None,
            }
        except Exception as exc:
            status_code = _extract_http_status(exc)
            safe_err = _safe_error_summary(exc, status_code=status_code)
            removed_expired = False
            if status_code in (404, 410):
                removed_expired = repo.delete_subscription(subscription_id)
                logger.info(
                    "[WebPush] 自動清理失效訂閱 subscription_id=%s status=%s",
                    subscription_id,
                    status_code,
                )
            else:
                repo.record_push_result(subscription_id, success=False, error_summary=safe_err)
            if clean_nid:
                repo.record_delivery(
                    clean_nid,
                    subscription_id,
                    success=False,
                    error_summary=safe_err,
                )
            return {
                "sent": False,
                "skipped_reason": "expired_subscription_removed" if removed_expired else "send_failed",
                "subscription_id": subscription_id,
                "removed_expired": removed_expired,
                "error": safe_err,
            }

    @classmethod
    def send_test_push(
        cls,
        identity: Optional[Dict[str, Any]],
        subscription_id: str,
        *,
        base_data_dir: Optional[str] = None,
        sender: Optional[Callable[..., Any]] = None,
    ) -> Dict[str, Any]:
        """向指定單一裝置發送測試推播（不寫入事件去重鍵，可重複測試）。"""
        payload = {
            "title": "StudyFlow 推播測試",
            "body": "此裝置已成功啟用 StudyFlow 跨裝置通知。",
            "type": "test_push",
            "target_page": "個人設定",
        }
        return cls.send_to_device(
            identity,
            subscription_id,
            payload,
            notification_id=None,
            base_data_dir=base_data_dir,
            sender=sender,
        )

    @classmethod
    def send_notification_to_user(
        cls,
        identity: Optional[Dict[str, Any]],
        notification_id: str,
        payload: Dict[str, Any],
        *,
        base_data_dir: Optional[str] = None,
        sender: Optional[Callable[..., Any]] = None,
    ) -> Dict[str, Any]:
        """將單一通知事件投遞至該使用者所有啟用中裝置（各裝置獨立去重，互不影響）。"""
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if not cls.is_configured():
            return {
                "enabled": False,
                "sent_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "removed_expired_count": 0,
                "results": [],
            }

        devices = repo.list_subscriptions(enabled_only=True)
        results: List[Dict[str, Any]] = []
        sent_cnt = 0
        skipped_cnt = 0
        failed_cnt = 0
        removed_cnt = 0

        for dev in devices:
            res = cls.send_to_device(
                identity,
                dev["subscription_id"],
                payload,
                notification_id=notification_id,
                base_data_dir=base_data_dir,
                sender=sender,
            )
            results.append(res)
            if res["sent"]:
                sent_cnt += 1
            elif res["removed_expired"]:
                removed_cnt += 1
                failed_cnt += 1
            elif res["skipped_reason"] in ("already_delivered", "device_disabled"):
                skipped_cnt += 1
            else:
                failed_cnt += 1

        return {
            "enabled": True,
            "sent_count": sent_cnt,
            "skipped_count": skipped_cnt,
            "failed_count": failed_cnt,
            "removed_expired_count": removed_cnt,
            "results": results,
        }
