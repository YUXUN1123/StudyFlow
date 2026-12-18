# src/data/teacher_style_repository.py
"""教師命題風格持久化儲存層（AI 個人化練習 Step 1）

設計原則（沿用 JsonWorkspaceRepository / JsonConversationRepository 規範）：
1. profiles/<profile_id>.json 為唯一真實來源（Source of Truth）。
2. index.json 為衍生查詢索引（Derived Index），隨時可由 profiles/*.json 全量重建。
3. 單檔原子替換（.tmp + flush + fsync + os.replace）＋損毀檔案隔離備份（含時間戳與隨機後綴）
   ＋嚴格區分 CorruptTeacherStyleJsonError 與 PermissionError / OSError（權限錯誤絕不刪除原檔）。
4. 嚴格隔離於 data/local/teacher_styles/，絕不寫入原始考古題檔案。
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

from src.config import TEACHER_STYLES_DIR
from src.data.ai_practice_models import (
    TEACHER_STYLE_SCHEMA_VERSION,
    build_teacher_style_bundle,
    is_valid_safe_id,
    make_teacher_style_scope_key,
    validate_teacher_style_bundle,
)

logger = logging.getLogger(__name__)

DEFAULT_TEACHER_STYLES_DIR = TEACHER_STYLES_DIR


class CorruptTeacherStyleJsonError(ValueError):
    """TeacherStyle JSON 格式、編碼或根結構損毀時拋出的專屬例外"""


class DuplicateTeacherStyleIdError(ValueError):
    """嘗試建立已存在之 profile_id 時拋出的專屬例外"""


class BaseTeacherStyleRepository(ABC):
    """教師命題風格持久化抽象介面"""

    @abstractmethod
    def create_profile(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """建立全新教師風格主檔（若 profile_id 已存在則拒絕）"""

    @abstractmethod
    def save_profile(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並原子寫入教師風格主檔，同步更新衍生索引"""

    @abstractmethod
    def load_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        """依 profile_id 讀取完整教師風格主檔"""

    @abstractmethod
    def profile_exists(self, profile_id: str) -> bool:
        """檢查指定主檔是否存在"""

    @abstractmethod
    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """列出排序後之教師風格索引摘要"""

    @abstractmethod
    def find_profile_by_scope(
        self,
        subject: str,
        teacher: str,
        workspace_id: Optional[str] = None,
        *,
        include_deleted: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """依嚴格 (subject, teacher, workspace_id) 查詢既有教師風格主檔"""

    @abstractmethod
    def rebuild_index(self) -> Dict[str, Any]:
        """由所有 profiles/*.json 全量重建衍生索引"""

    @abstractmethod
    def verify_and_recover_index(self) -> Dict[str, Any]:
        """執行啟動一致性檢查、殘留暫存檔清理、損毀檔備份與索引補建"""


class JsonTeacherStyleRepository(BaseTeacherStyleRepository):
    """以本機 JSON 主檔為唯一權威來源、index.json 為衍生索引之儲存實作"""

    _ACTIVE_TMP_PATHS: Set[str] = set()
    _ACTIVE_TMP_LOCK = threading.Lock()

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or DEFAULT_TEACHER_STYLES_DIR)
        self.profiles_dir = os.path.join(self.storage_dir, "profiles")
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
        os.makedirs(self.profiles_dir, exist_ok=True)

    @classmethod
    def _validate_profile_id(cls, profile_id: str) -> str:
        pid = (profile_id or "").strip() if isinstance(profile_id, str) else ""
        if not is_valid_safe_id(pid):
            raise ValueError(f"無效或不安全的 profile_id：{profile_id!r}")
        return pid

    def _profile_path(self, profile_id: str) -> str:
        pid = self._validate_profile_id(profile_id)
        return os.path.join(self.profiles_dir, f"{pid}.json")

    @staticmethod
    def _is_soft_deleted(entry: Dict[str, Any]) -> bool:
        if not isinstance(entry, dict):
            return False
        return entry.get("status") == "deleted" or bool(str(entry.get("deleted_at") or "").strip())

    # ==================== 原子寫入、壞檔備份與暫存檔清理 ====================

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
            logger.error("偵測到損毀 TeacherStyle JSON 檔案，已備份至：%s", backup_path)
            return backup_path
        except Exception as exc:
            logger.error("備份損毀 TeacherStyle 檔案失敗 (%s): %s", file_path, exc)
            return None

    def cleanup_temp_files(self, min_age_seconds: float = 0.0) -> List[str]:
        self._ensure_dirs()
        cleaned: List[str] = []
        now_ts = time.time()
        for directory in (self.storage_dir, self.profiles_dir):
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
        p = bundle["profile"]
        stats = p.get("sample_stats") or {}
        conf = p.get("confidence") or {}
        meta = p.get("analysis_meta") or {}
        return {
            "profile_id": p["profile_id"],
            "subject": p.get("subject", ""),
            "subject_id": p.get("subject_id"),
            "teacher": p.get("teacher", ""),
            "workspace_id": p.get("workspace_id"),
            "scope_key": p.get("scope_key") or make_teacher_style_scope_key(
                p.get("subject", ""), p.get("teacher", ""), p.get("workspace_id")
            ),
            "current_version": p.get("current_version", 1),
            "status": p.get("status", "active"),
            "source_exam_ids": list(p.get("source_exam_ids") or []),
            "exam_count": int(stats.get("exam_count", 0)),
            "total_questions": int(stats.get("total_questions", 0)),
            "confidence_level": conf.get("level", "insufficient"),
            "analysis_mode": meta.get("analysis_mode", "statistical_only"),
            "created_at": p.get("created_at", ""),
            "updated_at": p.get("updated_at", ""),
            "deleted_at": p.get("deleted_at"),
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
            raise CorruptTeacherStyleJsonError(f"TeacherStyle JSON 損毀 ({path}): {exc}") from exc

        if not isinstance(data, dict):
            raise CorruptTeacherStyleJsonError(f"TeacherStyle JSON 根結構非 dict ({path})")
        return data

    def _load_valid_index(self) -> Optional[Dict[str, Any]]:
        raw = self._read_raw_json(self.index_file)
        if raw is None:
            return None
        profiles_map = raw.get("profiles")
        if not isinstance(profiles_map, dict):
            raise CorruptTeacherStyleJsonError(f"index.json 缺少有效的 profiles 字典 ({self.index_file})")
        return raw

    def _write_index_data(self, profiles_map: Dict[str, Dict[str, Any]]) -> None:
        with self._index_lock:
            payload = {
                "schema_version": TEACHER_STYLE_SCHEMA_VERSION,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "profiles": profiles_map,
            }
            self._atomic_write_json(self.index_file, payload)
            self._index_dirty = False

    def _upsert_index_entry(self, entry: Dict[str, Any]) -> None:
        with self._index_lock:
            try:
                index_data = self._load_valid_index()
            except CorruptTeacherStyleJsonError:
                self._backup_corrupt_file(self.index_file)
                index_data = None

            profiles_map: Dict[str, Dict[str, Any]] = (
                {} if index_data is None else dict(index_data.get("profiles", {}))
            )
            profiles_map[entry["profile_id"]] = entry
            self._write_index_data(profiles_map)

    # ==================== 主檔 CRUD ====================

    def _prepare_validated_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, dict) or not isinstance(bundle.get("profile"), dict):
            raise ValueError("TeacherStyle bundle 缺少有效的 profile 結構")
        sanitized = build_teacher_style_bundle(
            bundle["profile"],
            version_history=bundle.get("version_history"),
        )
        # 保留頂層未允許欄位讓驗證明確失敗
        for k in set(bundle.keys()) - set(sanitized.keys()):
            sanitized[k] = bundle[k]
        integrity = validate_teacher_style_bundle(sanitized)
        if not integrity["valid"]:
            raise ValueError(f"TeacherStyle 資料完整性驗證失敗：{'；'.join(integrity['errors'])}")
        return sanitized

    def create_profile(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_validated_bundle(bundle)
        pid = self._validate_profile_id(sanitized["profile"]["profile_id"])
        path = self._profile_path(pid)

        with self._index_lock:
            if os.path.exists(path):
                raise DuplicateTeacherStyleIdError(f"TeacherStyle profile_id 已存在：{pid}")
            self._atomic_write_json(path, sanitized)

            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {"saved": True, "profile_id": pid, "index_updated": True, "index_error": None}
            except Exception as exc:
                self._index_dirty = True
                logger.error("TeacherStyle 主檔已建立但更新索引失敗 (%s): %s", pid, exc)
                return {"saved": True, "profile_id": pid, "index_updated": False, "index_error": str(exc)}

    def save_profile(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_validated_bundle(bundle)
        pid = self._validate_profile_id(sanitized["profile"]["profile_id"])
        path = self._profile_path(pid)

        with self._index_lock:
            self._atomic_write_json(path, sanitized)

            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {"saved": True, "profile_id": pid, "index_updated": True, "index_error": None}
            except Exception as exc:
                self._index_dirty = True
                logger.error("TeacherStyle 主檔已保存但更新索引失敗 (%s): %s", pid, exc)
                return {"saved": True, "profile_id": pid, "index_updated": False, "index_error": str(exc)}

    def load_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        try:
            path = self._profile_path(profile_id)
        except ValueError:
            return None

        if not os.path.exists(path):
            return None

        try:
            raw = self._read_raw_json(path)
        except CorruptTeacherStyleJsonError as exc:
            logger.error("TeacherStyle 主檔損毀 (%s): %s", profile_id, exc)
            self._backup_corrupt_file(path)
            return None

        if raw is None:
            return None

        integrity = validate_teacher_style_bundle(raw)
        if not integrity["valid"]:
            logger.error("TeacherStyle 主檔結構異常 (%s): %s", profile_id, integrity["errors"])
            self._backup_corrupt_file(path)
            return None

        return raw

    def profile_exists(self, profile_id: str) -> bool:
        try:
            return os.path.isfile(self._profile_path(profile_id))
        except ValueError:
            return False

    def list_profile_ids(self) -> List[str]:
        self._ensure_dirs()
        ids: List[str] = []
        for name in sorted(os.listdir(self.profiles_dir)):
            if name.startswith(".") or not name.endswith(".json"):
                continue
            pid = name[:-5]
            if is_valid_safe_id(pid):
                ids.append(pid)
        return ids

    # ==================== 索引重建、復原與查詢 ====================

    def rebuild_index(self) -> Dict[str, Any]:
        with self._index_lock:
            self._ensure_dirs()
            profiles_map: Dict[str, Dict[str, Any]] = {}
            corrupt_files: List[str] = []
            unreadable_files: List[str] = []

            for pid in self.list_profile_ids():
                path = self._profile_path(pid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptTeacherStyleJsonError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("讀取 TeacherStyle 主檔發生權限／I/O 錯誤（保留原檔）(%s): %s", path, exc)
                    unreadable_files.append(path)
                    continue

                if raw is None:
                    continue
                integrity = validate_teacher_style_bundle(raw)
                if not integrity["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue

                entry = self._extract_index_entry(raw)
                profiles_map[entry["profile_id"]] = entry

            self._write_index_data(profiles_map)
            if unreadable_files:
                self._index_dirty = True

            return {
                "indexed_count": len(profiles_map),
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
            except CorruptTeacherStyleJsonError:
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

            profiles_map: Dict[str, Dict[str, Any]] = dict(index_data.get("profiles", {}))
            file_ids = set(self.list_profile_ids())
            changed = False

            for indexed_pid in list(profiles_map.keys()):
                if indexed_pid not in file_ids:
                    del profiles_map[indexed_pid]
                    report["removed_ghosts"].append(indexed_pid)
                    changed = True

            for pid in sorted(file_ids):
                path = self._profile_path(pid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptTeacherStyleJsonError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if pid in profiles_map:
                        del profiles_map[pid]
                        changed = True
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("一致性檢查讀取 TeacherStyle 主檔失敗（保留原檔）(%s): %s", path, exc)
                    report["unreadable_files"].append(path)
                    continue

                if raw is None:
                    continue
                integrity = validate_teacher_style_bundle(raw)
                if not integrity["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if pid in profiles_map:
                        del profiles_map[pid]
                        changed = True
                    continue

                expected_entry = self._extract_index_entry(raw)
                existing_entry = profiles_map.get(pid)
                if existing_entry is None:
                    profiles_map[pid] = expected_entry
                    report["recovered_added"].append(pid)
                    changed = True
                elif existing_entry != expected_entry:
                    profiles_map[pid] = expected_entry
                    report["recovered_updated"].append(pid)
                    changed = True

            if changed or self._index_dirty:
                self._write_index_data(profiles_map)
            if report["unreadable_files"]:
                self._index_dirty = True

            report["total_indexed"] = len(profiles_map)
            return report

    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """依 (updated_at 降冪, profile_id 升冪) 穩定排序回傳索引摘要"""
        with self._index_lock:
            if self._index_dirty or not os.path.exists(self.index_file):
                self.last_recovery_report = self.verify_and_recover_index()

            try:
                index_data = self._load_valid_index()
            except CorruptTeacherStyleJsonError:
                index_data = None

            if index_data is None:
                self.last_recovery_report = self.verify_and_recover_index()
                index_data = self._load_valid_index() or {"profiles": {}}

            entries = list(index_data.get("profiles", {}).values())
            if not include_deleted:
                entries = [e for e in entries if not self._is_soft_deleted(e)]

            entries.sort(key=lambda x: str(x.get("profile_id", "")))
            entries.sort(key=lambda x: str(x.get("updated_at", "")), reverse=True)
            return entries

    def find_profile_by_scope(
        self,
        subject: str,
        teacher: str,
        workspace_id: Optional[str] = None,
        *,
        include_deleted: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """依嚴格 (subject, teacher, workspace_id) 查詢並載入完整主檔"""
        target_key = make_teacher_style_scope_key(subject, teacher, workspace_id)
        for entry in self.list_index_entries(include_deleted=include_deleted):
            if entry.get("scope_key") == target_key:
                loaded = self.load_profile(entry["profile_id"])
                if loaded is not None:
                    return loaded
        return None
