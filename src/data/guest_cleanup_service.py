# src/data/guest_cleanup_service.py
"""StudyFlow 訪客工作階段專屬資料自動清理服務。

安全保證：
1. 僅允許刪除 `data/guest_sessions/<valid_guest_session_id>/` 目錄。
2. 嚴格驗證 guest_session_id 格式，防止路徑穿越或誤刪 data/users/、data/local/ 或整個 data/。
3. 支援 active_guest_ids 保護清單，避免多分頁或進行中的 OAuth handoff 誤刪仍在使用中的資料。
4. 刪除過程發生任何 I/O 例外時安全捕獲並回傳狀態，不影響新工作階段建立或其他使用者。
"""

from __future__ import annotations

import os
import re
import shutil
import threading
from typing import Any, Dict, Iterable, Optional, Set

from src.config import BASE_DIR

_SAFE_GUEST_ID_RE = re.compile(r"^guest-[A-Za-z0-9_-]{4,64}$")
_CLEANUP_LOCK = threading.RLock()


class GuestSessionRegistry:
    """追蹤進行中操作的訪客工作階段（多分頁安全保護，避免分頁重整誤刪另一分頁使用中的資料）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_ops: Dict[str, int] = {}

    def begin_operation(self, guest_session_id: Optional[str]) -> None:
        gid = str(guest_session_id or "").strip()
        if not is_valid_guest_session_id(gid):
            return
        with self._lock:
            self._active_ops[gid] = self._active_ops.get(gid, 0) + 1

    def end_operation(self, guest_session_id: Optional[str]) -> None:
        gid = str(guest_session_id or "").strip()
        if not is_valid_guest_session_id(gid):
            return
        with self._lock:
            cur = self._active_ops.get(gid, 0)
            if cur <= 1:
                self._active_ops.pop(gid, None)
            else:
                self._active_ops[gid] = cur - 1

    def get_active_guest_ids(self) -> Set[str]:
        with self._lock:
            return {gid for gid, cnt in self._active_ops.items() if cnt > 0}


GLOBAL_GUEST_REGISTRY = GuestSessionRegistry()


def is_valid_guest_session_id(guest_session_id: Optional[str]) -> bool:
    gid = str(guest_session_id or "").strip()
    return bool(gid and _SAFE_GUEST_ID_RE.match(gid))


def resolve_guest_session_dir(
    guest_session_id: str,
    *,
    base_data_dir: Optional[str] = None,
) -> Optional[str]:
    """安全解析訪客專屬目錄；若 ID 不合法或路徑越界則回傳 None。"""
    gid = str(guest_session_id or "").strip()
    if not is_valid_guest_session_id(gid):
        return None
    data_root = os.path.abspath(base_data_dir or os.path.join(BASE_DIR, "data"))
    guest_sessions_root = os.path.abspath(os.path.join(data_root, "guest_sessions"))
    target_dir = os.path.abspath(os.path.join(guest_sessions_root, gid))
    if target_dir == guest_sessions_root:
        return None
    if os.path.dirname(target_dir) != guest_sessions_root:
        return None
    try:
        if os.path.commonpath([guest_sessions_root, target_dir]) != guest_sessions_root:
            return None
    except ValueError:
        return None
    return target_dir


def delete_guest_session_data(
    guest_session_id: Optional[str],
    *,
    base_data_dir: Optional[str] = None,
    protected_guest_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """安全刪除單一訪客工作階段的專屬資料目錄（含教材、OCR 快取、MKP、筆記、對話、考題、練習、錯題、讀書計畫）。"""
    gid = str(guest_session_id or "").strip()
    if not is_valid_guest_session_id(gid):
        return {"deleted": False, "skipped_reason": "invalid_guest_id", "error": None}

    protected: Set[str] = {str(x).strip() for x in (protected_guest_ids or []) if str(x).strip()}
    if gid in protected:
        return {"deleted": False, "skipped_reason": "protected_active_session", "error": None}

    target_dir = resolve_guest_session_dir(gid, base_data_dir=base_data_dir)
    if not target_dir:
        return {"deleted": False, "skipped_reason": "unsafe_path", "error": None}

    with _CLEANUP_LOCK:
        if not os.path.exists(target_dir):
            return {"deleted": False, "skipped_reason": "not_found", "error": None}
        if not os.path.isdir(target_dir):
            return {"deleted": False, "skipped_reason": "not_a_directory", "error": None}
        try:
            shutil.rmtree(target_dir)
            return {"deleted": True, "skipped_reason": None, "error": None, "deleted_path": target_dir}
        except Exception as exc:
            return {
                "deleted": False,
                "skipped_reason": "io_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
