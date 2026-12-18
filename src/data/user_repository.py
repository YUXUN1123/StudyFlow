# src/data/user_repository.py
"""StudyFlow 使用者帳號儲存庫（UserRepository）。

採用與現有 JSON Repository 一致的原子寫入（tmp + os.replace），
並以 google_sub 作為唯一外部身分識別鍵，確保同一個 Google 帳號永遠對應同一筆 user_id。
"""

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from src.config import USERS_STORAGE_DIR


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def build_user_profile(raw: Dict[str, Any]) -> Dict[str, Any]:
    """正規化 UserProfile 資料模型。"""
    if not isinstance(raw, dict):
        raise ValueError("UserProfile 資料必須為 dict")
    google_sub = str(raw.get("google_sub") or "").strip()
    if not google_sub:
        raise ValueError("UserProfile 缺少必要的 google_sub")
    user_id = str(raw.get("user_id") or "").strip() or f"usr-{uuid.uuid4().hex[:16]}"
    now = _utc_now_iso()
    return {
        "user_id": user_id,
        "google_sub": google_sub,
        "email": str(raw.get("email") or "").strip()[:320],
        "display_name": str(raw.get("display_name") or "").strip()[:120] or "Google 使用者",
        "avatar_url": str(raw.get("avatar_url") or "").strip()[:500],
        "created_at": str(raw.get("created_at") or "").strip() or now,
        "last_login_at": str(raw.get("last_login_at") or "").strip() or now,
    }


class UserRepository:
    """管理已登入使用者的 UserProfile 與 google_sub 唯一性索引。"""

    def __init__(self, storage_dir: Optional[str] = None) -> None:
        self._dir = os.path.abspath(storage_dir or USERS_STORAGE_DIR)
        self._profiles_dir = os.path.join(self._dir, "profiles")
        self._index_path = os.path.join(self._dir, "index.json")
        os.makedirs(self._profiles_dir, exist_ok=True)

    @staticmethod
    def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp.{uuid.uuid4().hex[:8]}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

    def _load_index(self) -> Dict[str, Any]:
        if not os.path.exists(self._index_path):
            return {"sub_to_user": {}}
        try:
            with open(self._index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("sub_to_user"), dict):
                return data
        except Exception:
            pass
        return {"sub_to_user": {}}

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        uid = str(user_id or "").strip()
        if not uid:
            return None
        path = os.path.join(self._profiles_dir, f"{uid}.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def get_user_by_google_sub(self, google_sub: str) -> Optional[Dict[str, Any]]:
        sub = str(google_sub or "").strip()
        if not sub:
            return None
        idx = self._load_index()
        uid = idx["sub_to_user"].get(sub)
        if not uid:
            return None
        return self.get_user_by_id(uid)

    def upsert_google_user(
        self,
        *,
        google_sub: str,
        email: str = "",
        display_name: str = "",
        avatar_url: str = "",
    ) -> Dict[str, Any]:
        """依 google_sub 建立或更新使用者，保證 google_sub 唯一性。"""
        sub = str(google_sub or "").strip()
        if not sub:
            raise ValueError("google_sub 不可為空")
        now = _utc_now_iso()
        existing = self.get_user_by_google_sub(sub)
        if existing:
            profile = build_user_profile({
                "user_id": existing["user_id"],
                "google_sub": sub,
                "email": email or existing.get("email", ""),
                "display_name": display_name or existing.get("display_name", ""),
                "avatar_url": avatar_url or existing.get("avatar_url", ""),
                "created_at": existing.get("created_at", now),
                "last_login_at": now,
            })
        else:
            profile = build_user_profile({
                "google_sub": sub,
                "email": email,
                "display_name": display_name,
                "avatar_url": avatar_url,
                "created_at": now,
                "last_login_at": now,
            })
            idx = self._load_index()
            idx["sub_to_user"][sub] = profile["user_id"]
            self._atomic_write_json(self._index_path, idx)

        profile_path = os.path.join(self._profiles_dir, f"{profile['user_id']}.json")
        self._atomic_write_json(profile_path, profile)
        return profile

    def list_users(self) -> list:
        """列出所有已註冊的 Google 使用者資料（唯讀，不含訪客）。"""
        if not os.path.isdir(self._profiles_dir):
            return []
        users = []
        for fname in sorted(os.listdir(self._profiles_dir)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(self._profiles_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and str(data.get("user_id") or "").strip():
                    users.append(data)
            except Exception:
                continue
        return users
