# src/data/workspace_repository.py
"""學習資料夾（Learning Workspace）持久化儲存層（Phase 1F-1）

設計原則（與 Phase 1A JsonConversationRepository 完全一致）：
1. items/<workspace_id>.json 為唯一真實來源（Source of Truth）。
2. index.json 為衍生查詢索引（Derived Index），隨時可由 items/*.json 完整重建。
3. 透過單檔原子替換（.tmp + flush + fsync + os.replace）＋主檔優先寫入＋啟動一致性復原確保資料安全。
4. 嚴格區分 JSON 格式／結構損毀（CorruptWorkspaceJsonError）與系統 I/O／權限錯誤（PermissionError / OSError）。
5. 提供 BaseWorkspaceRepository 抽象介面，保留未來無痛抽換 SQLite / PostgreSQL 之彈性。
"""

import json
import logging
import os
import shutil
import threading
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from src.config import WORKSPACE_STORAGE_DIR
from src.data.workspace_models import (
    WORKSPACE_SCHEMA_VERSION,
    build_workspace_bundle,
    is_valid_workspace_id,
    validate_workspace_bundle,
)

logger = logging.getLogger(__name__)

DEFAULT_WORKSPACE_STORAGE_DIR = WORKSPACE_STORAGE_DIR


class CorruptWorkspaceJsonError(ValueError):
    """Workspace JSON 格式損毀、編碼損毀或根結構非 dict 時拋出的專屬例外"""


class DuplicateWorkspaceIdError(ValueError):
    """嘗試建立已存在之 workspace_id 時拋出的專屬例外"""


class BaseWorkspaceRepository(ABC):
    """Workspace 持久化抽象介面（供 JSON / SQLite / PostgreSQL 實作抽換）"""

    @abstractmethod
    def create_workspace(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """建立新 Workspace 主檔（若 workspace_id 已存在則拒絕，絕不靜默覆蓋）"""

    @abstractmethod
    def save_workspace(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並保存 Workspace 主檔，並嘗試同步更新衍生索引"""

    @abstractmethod
    def load_workspace(self, workspace_id: str) -> Optional[Dict[str, Any]]:
        """依 workspace_id 讀取完整 Workspace 主檔"""

    @abstractmethod
    def workspace_exists(self, workspace_id: str) -> bool:
        """檢查指定 Workspace 主檔是否存在"""

    @abstractmethod
    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """讀取排序後之 Workspace 索引摘要清單"""

    @abstractmethod
    def rebuild_index(self) -> Dict[str, Any]:
        """由所有 Workspace 主檔全量重建衍生索引"""

    @abstractmethod
    def verify_and_recover_index(self) -> Dict[str, Any]:
        """執行啟動一致性檢查、殘留暫存檔清理、損毀檔案備份與索引補建"""


class JsonWorkspaceRepository(BaseWorkspaceRepository):
    """以本機 JSON 主檔為唯一權威來源、index.json 為衍生索引的 Workspace 儲存實作"""

    _ACTIVE_TMP_PATHS: Set[str] = set()
    _ACTIVE_TMP_LOCK = threading.Lock()

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or DEFAULT_WORKSPACE_STORAGE_DIR)
        self.items_dir = os.path.join(self.storage_dir, "items")
        self.index_file = os.path.join(self.storage_dir, "index.json")
        self._index_lock = threading.RLock()
        self._index_dirty = False
        self.last_recovery_report: Optional[Dict[str, Any]] = None

        self._ensure_dirs()
        if auto_recover:
            self.last_recovery_report = self.verify_and_recover_index()

    # ==================== 路徑與安全驗證 ====================

    def _ensure_dirs(self) -> None:
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.items_dir, exist_ok=True)

    @classmethod
    def _validate_workspace_id(cls, workspace_id: str) -> str:
        wid = (workspace_id or "").strip() if isinstance(workspace_id, str) else ""
        if not is_valid_workspace_id(wid):
            raise ValueError(f"無效或不安全的 workspace_id：{workspace_id!r}")
        return wid

    def _item_path(self, workspace_id: str) -> str:
        wid = self._validate_workspace_id(workspace_id)
        return os.path.join(self.items_dir, f"{wid}.json")

    @staticmethod
    def _is_soft_deleted(entry: Dict[str, Any]) -> bool:
        if not isinstance(entry, dict):
            return False
        return entry.get("status") == "deleted" or bool(str(entry.get("deleted_at") or "").strip())

    # ==================== 單檔原子寫入、壞檔備份與暫存檔清理 ====================

    def _atomic_write_json(self, target_path: str, payload: Dict[str, Any]) -> None:
        parent_dir = os.path.dirname(target_path)
        os.makedirs(parent_dir, exist_ok=True)
        base_name = os.path.basename(target_path)
        tmp_path = os.path.abspath(
            os.path.join(parent_dir, f".{base_name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
        )

        with self._ACTIVE_TMP_LOCK:
            self._ACTIVE_TMP_PATHS.add(tmp_path)
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
        finally:
            with self._ACTIVE_TMP_LOCK:
                self._ACTIVE_TMP_PATHS.discard(tmp_path)

    def _backup_corrupt_file(self, file_path: str) -> Optional[str]:
        if not file_path or not os.path.exists(file_path):
            return None
        ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
        backup_path = f"{file_path}.corrupt.{ts}.{uuid.uuid4().hex[:6]}"
        try:
            shutil.move(file_path, backup_path)
            logger.error("偵測到損毀 Workspace JSON 檔案，已備份至：%s", backup_path)
            return backup_path
        except Exception as exc:
            logger.error("備份損毀 Workspace 檔案失敗 (%s): %s", file_path, exc)
            return None

    def cleanup_temp_files(self, min_age_seconds: float = 0.0) -> List[str]:
        """清理 storage_dir 與 items_dir 中殘留的 .*.tmp.* 暫存檔（排除進行中寫入與寬限期內新檔）"""
        self._ensure_dirs()
        cleaned: List[str] = []
        now_ts = time.time()

        for directory in (self.storage_dir, self.items_dir):
            if not os.path.isdir(directory):
                continue
            for name in os.listdir(directory):
                if ".tmp." not in name or not name.startswith("."):
                    continue
                full_path = os.path.abspath(os.path.join(directory, name))
                with self._ACTIVE_TMP_LOCK:
                    if full_path in self._ACTIVE_TMP_PATHS:
                        continue
                try:
                    if min_age_seconds > 0:
                        mtime = os.path.getmtime(full_path)
                        if (now_ts - mtime) < min_age_seconds:
                            continue
                    os.remove(full_path)
                    cleaned.append(full_path)
                except OSError:
                    continue
        return cleaned

    # ==================== 索引摘要與讀寫 ====================

    @staticmethod
    def _extract_index_entry(bundle: Dict[str, Any]) -> Dict[str, Any]:
        ws = bundle["workspace"]
        raw_links = bundle.get("material_links") or []
        material_ids = [
            str(link["material_id"]).strip()
            for link in raw_links
            if isinstance(link, dict) and str(link.get("material_id") or "").strip()
        ]
        raw_exam_links = bundle.get("exam_links") or []
        exam_ids = [
            str(link["exam_id"]).strip()
            for link in raw_exam_links
            if isinstance(link, dict) and str(link.get("exam_id") or "").strip()
        ]
        return {
            "workspace_id": ws["workspace_id"],
            "name": ws.get("name", ""),
            "description": ws.get("description", ""),
            "owner_user_id": ws.get("owner_user_id"),
            "parent_workspace_id": ws.get("parent_workspace_id"),
            "sort_order": ws.get("sort_order", 0),
            "status": ws.get("status", "active"),
            "created_at": ws.get("created_at", ""),
            "updated_at": ws.get("updated_at", ""),
            "archived_at": ws.get("archived_at"),
            "deleted_at": ws.get("deleted_at"),
            "material_ids": material_ids,
            "material_count": len(material_ids),
            "exam_ids": exam_ids,
            "exam_count": len(exam_ids),
        }

    def _read_raw_json(self, path: str) -> Optional[Dict[str, Any]]:
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return None
        except (PermissionError, OSError):
            raise
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise CorruptWorkspaceJsonError(f"Workspace JSON 格式或編碼損毀 ({path}): {exc}") from exc

        if not isinstance(data, dict):
            raise CorruptWorkspaceJsonError(f"Workspace JSON 根結構非 dict ({path})")
        return data

    def _load_valid_index(self) -> Optional[Dict[str, Any]]:
        raw = self._read_raw_json(self.index_file)
        if raw is None:
            return None
        ws_map = raw.get("workspaces")
        if not isinstance(ws_map, dict):
            raise CorruptWorkspaceJsonError(f"index.json 缺少有效的 workspaces 字典 ({self.index_file})")
        return raw

    def _write_index_data(self, workspaces_map: Dict[str, Dict[str, Any]]) -> None:
        with self._index_lock:
            payload = {
                "schema_version": WORKSPACE_SCHEMA_VERSION,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "workspaces": workspaces_map,
            }
            self._atomic_write_json(self.index_file, payload)
            self._index_dirty = False

    def _upsert_index_entry(self, entry: Dict[str, Any]) -> None:
        with self._index_lock:
            try:
                index_data = self._load_valid_index()
            except CorruptWorkspaceJsonError:
                self._backup_corrupt_file(self.index_file)
                index_data = None

            workspaces_map: Dict[str, Dict[str, Any]] = (
                {} if index_data is None else dict(index_data.get("workspaces", {}))
            )
            workspaces_map[entry["workspace_id"]] = entry
            self._write_index_data(workspaces_map)

    # ==================== 主檔 CRUD ====================

    def _prepare_validated_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, dict) or not isinstance(bundle.get("workspace"), dict):
            raise ValueError("Workspace bundle 缺少有效的 workspace 結構")
        sanitized = build_workspace_bundle(
            bundle["workspace"],
            material_links=bundle.get("material_links"),
            exam_links=bundle.get("exam_links"),
        )
        integrity = validate_workspace_bundle(sanitized)
        if not integrity["valid"]:
            raise ValueError(f"Workspace 資料完整性驗證失敗：{'；'.join(integrity['errors'])}")
        return sanitized

    def create_workspace(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """建立全新 Workspace 主檔；若相同 workspace_id 已存在則明確拒絕（不覆蓋）"""
        sanitized = self._prepare_validated_bundle(bundle)
        wid = self._validate_workspace_id(sanitized["workspace"]["workspace_id"])
        item_path = self._item_path(wid)

        with self._index_lock:
            if os.path.exists(item_path):
                raise DuplicateWorkspaceIdError(f"Workspace ID 已存在：{wid}")
            self._atomic_write_json(item_path, sanitized)

            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {
                    "saved": True,
                    "workspace_id": wid,
                    "index_updated": True,
                    "index_error": None,
                }
            except Exception as exc:
                self._index_dirty = True
                logger.error("Workspace 主檔已建立但更新 index.json 失敗 (%s): %s", wid, exc)
                return {
                    "saved": True,
                    "workspace_id": wid,
                    "index_updated": False,
                    "index_error": str(exc),
                }

    def save_workspace(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並於鎖保護下原子寫入主檔 items/<id>.json 與同步更新衍生索引，避免併發寫入造成索引落後"""
        sanitized = self._prepare_validated_bundle(bundle)
        wid = self._validate_workspace_id(sanitized["workspace"]["workspace_id"])
        item_path = self._item_path(wid)

        with self._index_lock:
            # Step 1: 優先原子寫入唯一真實來源
            self._atomic_write_json(item_path, sanitized)

            # Step 2: 嘗試更新衍生查詢索引（失敗時保留主檔並標記待復原）
            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {
                    "saved": True,
                    "workspace_id": wid,
                    "index_updated": True,
                    "index_error": None,
                }
            except Exception as exc:
                self._index_dirty = True
                logger.error("Workspace 主檔已保存但更新 index.json 失敗 (%s): %s", wid, exc)
                return {
                    "saved": True,
                    "workspace_id": wid,
                    "index_updated": False,
                    "index_error": str(exc),
                }

    def load_workspace(self, workspace_id: str) -> Optional[Dict[str, Any]]:
        """從唯一真實來源 items/<id>.json 讀取完整 Workspace 主檔"""
        try:
            item_path = self._item_path(workspace_id)
        except ValueError:
            return None

        if not os.path.exists(item_path):
            return None

        try:
            raw = self._read_raw_json(item_path)
        except CorruptWorkspaceJsonError as exc:
            logger.error("Workspace 主檔 JSON 損毀 (%s): %s", workspace_id, exc)
            self._backup_corrupt_file(item_path)
            return None

        if raw is None:
            return None

        integrity = validate_workspace_bundle(raw)
        if not integrity["valid"]:
            logger.error("Workspace 主檔結構異常 (%s): %s", workspace_id, integrity["errors"])
            self._backup_corrupt_file(item_path)
            return None

        # 向後相容舊主檔：記憶體補齊 material_links=[] 與 exam_links=[]，不修改原檔
        raw.setdefault("material_links", [])
        raw.setdefault("exam_links", [])
        return raw

    def workspace_exists(self, workspace_id: str) -> bool:
        try:
            return os.path.isfile(self._item_path(workspace_id))
        except ValueError:
            return False

    def list_item_ids(self) -> List[str]:
        self._ensure_dirs()
        ids: List[str] = []
        for name in sorted(os.listdir(self.items_dir)):
            if name.startswith(".") or not name.endswith(".json"):
                continue
            wid = name[:-5]
            if is_valid_workspace_id(wid):
                ids.append(wid)
        return ids

    # ==================== 索引重建與啟動一致性復原 ====================

    def rebuild_index(self) -> Dict[str, Any]:
        with self._index_lock:
            self._ensure_dirs()
            workspaces_map: Dict[str, Dict[str, Any]] = {}
            corrupt_files: List[str] = []
            unreadable_files: List[str] = []

            for wid in self.list_item_ids():
                path = self._item_path(wid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptWorkspaceJsonError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("讀取 Workspace 主檔發生 I/O 或權限錯誤（保留原檔）(%s): %s", path, exc)
                    unreadable_files.append(path)
                    continue

                if raw is None:
                    continue
                integrity = validate_workspace_bundle(raw)
                if not integrity["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue

                entry = self._extract_index_entry(raw)
                workspaces_map[entry["workspace_id"]] = entry

            self._write_index_data(workspaces_map)
            if unreadable_files:
                self._index_dirty = True

            return {
                "indexed_count": len(workspaces_map),
                "corrupt_files": corrupt_files,
                "unreadable_files": unreadable_files,
            }

    def verify_and_recover_index(self, temp_min_age_seconds: float = 0.0) -> Dict[str, Any]:
        with self._index_lock:
            cleaned_tmp = self.cleanup_temp_files(min_age_seconds=temp_min_age_seconds)
            report: Dict[str, Any] = {
                "cleaned_temp_files": cleaned_tmp,
                "rebuilt_full": False,
                "recovered_added": [],
                "recovered_updated": [],
                "removed_ghosts": [],
                "corrupt_files": [],
                "unreadable_files": [],
                "total_indexed": 0,
            }

            try:
                index_data = self._load_valid_index()
            except CorruptWorkspaceJsonError:
                bkp = self._backup_corrupt_file(self.index_file)
                if bkp:
                    report["corrupt_files"].append(bkp)
                index_data = None

            if index_data is None:
                rebuilt = self.rebuild_index()
                report["rebuilt_full"] = True
                report["corrupt_files"].extend(rebuilt["corrupt_files"])
                report["unreadable_files"].extend(rebuilt["unreadable_files"])
                report["total_indexed"] = rebuilt["indexed_count"]
                return report

            workspaces_map: Dict[str, Dict[str, Any]] = dict(index_data.get("workspaces", {}))
            item_ids = set(self.list_item_ids())
            changed = False

            # 1. 移除幽靈索引
            for indexed_wid in list(workspaces_map.keys()):
                if indexed_wid not in item_ids:
                    del workspaces_map[indexed_wid]
                    report["removed_ghosts"].append(indexed_wid)
                    changed = True

            # 2. 掃描每個主檔核對一致、孤兒、落後與損毀
            for wid in sorted(item_ids):
                path = self._item_path(wid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptWorkspaceJsonError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if wid in workspaces_map:
                        del workspaces_map[wid]
                        changed = True
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("一致性檢查讀取 Workspace 主檔失敗（保留原檔）(%s): %s", path, exc)
                    report["unreadable_files"].append(path)
                    continue

                if raw is None:
                    continue
                integrity = validate_workspace_bundle(raw)
                if not integrity["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if wid in workspaces_map:
                        del workspaces_map[wid]
                        changed = True
                    continue

                expected_entry = self._extract_index_entry(raw)
                existing_entry = workspaces_map.get(wid)
                if existing_entry is None:
                    workspaces_map[wid] = expected_entry
                    report["recovered_added"].append(wid)
                    changed = True
                elif existing_entry != expected_entry:
                    workspaces_map[wid] = expected_entry
                    report["recovered_updated"].append(wid)
                    changed = True

            if changed or self._index_dirty:
                self._write_index_data(workspaces_map)
            if report["unreadable_files"]:
                self._index_dirty = True

            report["total_indexed"] = len(workspaces_map)
            return report

    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """依 (sort_order 升冪, updated_at 降冪, workspace_id 升冪) 穩定排序回傳摘要"""
        with self._index_lock:
            if self._index_dirty or not os.path.exists(self.index_file):
                self.last_recovery_report = self.verify_and_recover_index()

            try:
                index_data = self._load_valid_index()
            except CorruptWorkspaceJsonError:
                index_data = None

            if index_data is None:
                self.last_recovery_report = self.verify_and_recover_index()
                index_data = self._load_valid_index() or {"workspaces": {}}

            entries = list(index_data.get("workspaces", {}).values())
            if not include_deleted:
                entries = [e for e in entries if not self._is_soft_deleted(e)]

            # 先按次排序鍵（updated_at 降冪、workspace_id 升冪），再按主排序鍵 sort_order 升冪（Python sort 具穩定性）
            entries.sort(key=lambda x: str(x.get("workspace_id", "")))
            entries.sort(key=lambda x: str(x.get("updated_at", "")), reverse=True)
            entries.sort(key=lambda x: int(x.get("sort_order", 0)))
            return entries
