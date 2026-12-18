# src/data/study_note_repository.py
"""StudyFlow AI 學習助教 — 教材重點筆記持久化儲存層（Stage 1A）

沿用既有 JsonWorkspaceRepository / JsonConversationRepository 規範：
1. notes/<note_id>.json 為唯一真實來源（Source of Truth）。
2. index.json 為衍生查詢索引（Derived Index），隨時可由 notes/*.json 完整重建。
3. 透過單檔原子替換（.tmp + flush + fsync + os.replace）＋主檔優先寫入＋啟動一致性復原確保資料安全。
4. 嚴格區分 JSON 格式／結構損毀（CorruptStudyNoteJsonError）與系統 I/O／權限錯誤（PermissionError / OSError）。
5. 提供 BaseStudyNoteRepository 抽象介面，便於未來遷移至 SQLite / PostgreSQL。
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

from src.config import STUDY_NOTES_DIR
from src.data.study_note_models import (
    STUDY_NOTE_SCHEMA_VERSION,
    build_study_note_bundle,
    is_valid_safe_id,
    validate_study_note_bundle,
)

logger = logging.getLogger(__name__)

DEFAULT_STUDY_NOTES_DIR = STUDY_NOTES_DIR


class CorruptStudyNoteJsonError(ValueError):
    """筆記 JSON 格式損毀、編碼損毀或根結構非 dict 時拋出的專屬例外"""


class DuplicateStudyNoteIdError(ValueError):
    """嘗試建立已存在之 note_id 時拋出的專屬例外"""


class BaseStudyNoteRepository(ABC):
    """教材重點筆記持久化抽象介面"""

    @abstractmethod
    def create_note(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """建立全新筆記主檔（若 note_id 已存在則拒絕，絕不靜默覆蓋）"""

    @abstractmethod
    def save_note(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並原子寫入筆記主檔，並同步更新衍生索引"""

    @abstractmethod
    def load_note(self, note_id: str) -> Optional[Dict[str, Any]]:
        """依 note_id 讀取完整筆記主檔"""

    @abstractmethod
    def note_exists(self, note_id: str) -> bool:
        """檢查指定筆記主檔是否存在"""

    @abstractmethod
    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """讀取排序後之筆記索引摘要清單"""

    @abstractmethod
    def rebuild_index(self) -> Dict[str, Any]:
        """由所有筆記主檔全量重建衍生索引"""

    @abstractmethod
    def verify_and_recover_index(self) -> Dict[str, Any]:
        """執行啟動一致性檢查、殘留暫存檔清理、損毀檔案備份與索引補建"""


class JsonStudyNoteRepository(BaseStudyNoteRepository):
    """以本機 JSON 主檔為唯一權威來源、index.json 為衍生索引的教材筆記儲存實作"""

    _ACTIVE_TMP_PATHS: Set[str] = set()
    _ACTIVE_TMP_LOCK = threading.Lock()

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or DEFAULT_STUDY_NOTES_DIR)
        self.notes_dir = os.path.join(self.storage_dir, "notes")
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
        os.makedirs(self.notes_dir, exist_ok=True)

    @classmethod
    def _validate_note_id(cls, note_id: str) -> str:
        nid = (note_id or "").strip() if isinstance(note_id, str) else ""
        if not is_valid_safe_id(nid):
            raise ValueError(f"無效或不安全的 note_id：{note_id!r}")
        return nid

    def _note_path(self, note_id: str) -> str:
        nid = self._validate_note_id(note_id)
        return os.path.join(self.notes_dir, f"{nid}.json")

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
            logger.error("偵測到損毀 StudyNote JSON 檔案，已備份至：%s", backup_path)
            return backup_path
        except Exception as exc:
            logger.error("備份損毀 StudyNote 檔案失敗 (%s): %s", file_path, exc)
            return None

    def cleanup_temp_files(self, min_age_seconds: float = 0.0) -> List[str]:
        self._ensure_dirs()
        cleaned: List[str] = []
        now_ts = time.time()

        for directory in (self.storage_dir, self.notes_dir):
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
        note = bundle["note"]
        sc = bundle.get("structured_content") or {}
        edited = bundle.get("user_edited_content")
        display_title = (
            str(edited.get("title") or "").strip()
            if isinstance(edited, dict) and str(edited.get("title") or "").strip()
            else str(note.get("title") or "")
        )
        return {
            "note_id": note["note_id"],
            "owner_user_id": note.get("owner_user_id"),
            "workspace_id": note.get("workspace_id"),
            "subject_id": note.get("subject_id"),
            "subject_name": note.get("subject_name", ""),
            "chapter_id": note.get("chapter_id"),
            "chapter_name": note.get("chapter_name", ""),
            "material_ids": list(note.get("material_ids") or []),
            "material_count": len(note.get("material_ids") or []),
            "scope_type": note.get("scope_type", "full_material"),
            "scope_label": note.get("scope_label", ""),
            "title": display_title,
            "status": note.get("status", "active"),
            "generation_mode": note.get("generation_mode", "local_rule_fallback"),
            "generation_status": note.get("generation_status", "completed"),
            "current_version": note.get("current_version", 1),
            "is_user_edited": bool(note.get("is_user_edited", False)),
            "has_pending_refresh": bool(note.get("has_pending_refresh", False)),
            "citation_count": len(sc.get("source_citations") or []),
            "created_at": note.get("created_at", ""),
            "updated_at": note.get("updated_at", ""),
            "deleted_at": note.get("deleted_at"),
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
            raise CorruptStudyNoteJsonError(f"StudyNote JSON 格式或編碼損毀 ({path}): {exc}") from exc

        if not isinstance(data, dict):
            raise CorruptStudyNoteJsonError(f"StudyNote JSON 根結構非 dict ({path})")
        return data

    def _load_valid_index(self) -> Optional[Dict[str, Any]]:
        raw = self._read_raw_json(self.index_file)
        if raw is None:
            return None
        notes_map = raw.get("notes")
        if not isinstance(notes_map, dict):
            raise CorruptStudyNoteJsonError(f"index.json 缺少有效的 notes 字典 ({self.index_file})")
        return raw

    def _write_index_data(self, notes_map: Dict[str, Dict[str, Any]]) -> None:
        with self._index_lock:
            payload = {
                "schema_version": STUDY_NOTE_SCHEMA_VERSION,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "notes": notes_map,
            }
            self._atomic_write_json(self.index_file, payload)
            self._index_dirty = False

    def _upsert_index_entry(self, entry: Dict[str, Any]) -> None:
        with self._index_lock:
            try:
                index_data = self._load_valid_index()
            except CorruptStudyNoteJsonError:
                self._backup_corrupt_file(self.index_file)
                index_data = None

            notes_map: Dict[str, Dict[str, Any]] = (
                {} if index_data is None else dict(index_data.get("notes", {}))
            )
            notes_map[entry["note_id"]] = entry
            self._write_index_data(notes_map)

    # ==================== 主檔 CRUD ====================

    def _prepare_validated_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, dict) or not isinstance(bundle.get("note"), dict):
            raise ValueError("StudyNote bundle 缺少有效的 note 結構")
        sanitized = build_study_note_bundle(
            bundle["note"],
            structured_content=bundle.get("structured_content"),
            user_edited_content=bundle.get("user_edited_content"),
            pending_refresh=bundle.get("pending_refresh"),
            version_history=bundle.get("version_history"),
        )
        integrity = validate_study_note_bundle(sanitized)
        if not integrity["valid"]:
            raise ValueError(f"StudyNote 資料完整性驗證失敗：{'；'.join(integrity['errors'])}")
        return sanitized

    def create_note(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_validated_bundle(bundle)
        nid = self._validate_note_id(sanitized["note"]["note_id"])
        note_path = self._note_path(nid)

        with self._index_lock:
            if os.path.exists(note_path):
                raise DuplicateStudyNoteIdError(f"StudyNote ID 已存在：{nid}")
            self._atomic_write_json(note_path, sanitized)

            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {
                    "saved": True,
                    "note_id": nid,
                    "index_updated": True,
                    "index_error": None,
                }
            except Exception as exc:
                self._index_dirty = True
                logger.error("StudyNote 主檔已建立但更新 index.json 失敗 (%s): %s", nid, exc)
                return {
                    "saved": True,
                    "note_id": nid,
                    "index_updated": False,
                    "index_error": str(exc),
                }

    def save_note(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_validated_bundle(bundle)
        nid = self._validate_note_id(sanitized["note"]["note_id"])
        note_path = self._note_path(nid)

        with self._index_lock:
            self._atomic_write_json(note_path, sanitized)

            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {
                    "saved": True,
                    "note_id": nid,
                    "index_updated": True,
                    "index_error": None,
                }
            except Exception as exc:
                self._index_dirty = True
                logger.error("StudyNote 主檔已保存但更新 index.json 失敗 (%s): %s", nid, exc)
                return {
                    "saved": True,
                    "note_id": nid,
                    "index_updated": False,
                    "index_error": str(exc),
                }

    def load_note(self, note_id: str) -> Optional[Dict[str, Any]]:
        try:
            note_path = self._note_path(note_id)
        except ValueError:
            return None

        if not os.path.exists(note_path):
            return None

        try:
            raw = self._read_raw_json(note_path)
        except CorruptStudyNoteJsonError as exc:
            logger.error("StudyNote 主檔 JSON 損毀 (%s): %s", note_id, exc)
            self._backup_corrupt_file(note_path)
            return None

        if raw is None:
            return None

        integrity = validate_study_note_bundle(raw)
        if not integrity["valid"]:
            logger.error("StudyNote 主檔結構異常 (%s): %s", note_id, integrity["errors"])
            self._backup_corrupt_file(note_path)
            return None

        return raw

    def note_exists(self, note_id: str) -> bool:
        try:
            return os.path.isfile(self._note_path(note_id))
        except ValueError:
            return False

    def list_note_ids(self) -> List[str]:
        self._ensure_dirs()
        ids: List[str] = []
        for name in sorted(os.listdir(self.notes_dir)):
            if name.startswith(".") or not name.endswith(".json"):
                continue
            nid = name[:-5]
            if is_valid_safe_id(nid):
                ids.append(nid)
        return ids

    # ==================== 索引重建與啟動一致性復原 ====================

    def rebuild_index(self) -> Dict[str, Any]:
        with self._index_lock:
            self._ensure_dirs()
            notes_map: Dict[str, Dict[str, Any]] = {}
            corrupt_files: List[str] = []
            io_errors: List[str] = []

            for nid in self.list_note_ids():
                path = self._note_path(nid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptStudyNoteJsonError:
                    backup = self._backup_corrupt_file(path)
                    corrupt_files.append(backup or path)
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("一致性檢查讀取 StudyNote 主檔失敗（保留原檔）(%s): %s", path, exc)
                    io_errors.append(f"{path}: {exc}")
                    continue

                if raw is None:
                    continue

                integrity = validate_study_note_bundle(raw)
                if not integrity["valid"]:
                    backup = self._backup_corrupt_file(path)
                    corrupt_files.append(backup or path)
                    continue

                notes_map[nid] = self._extract_index_entry(raw)

            self._write_index_data(notes_map)
            return {
                "rebuilt": True,
                "indexed_count": len(notes_map),
                "corrupt_files": corrupt_files,
                "io_errors": io_errors,
            }

    def verify_and_recover_index(self) -> Dict[str, Any]:
        with self._index_lock:
            self._ensure_dirs()
            cleaned_tmp = self.cleanup_temp_files()
            corrupt_files: List[str] = []
            io_errors: List[str] = []
            needs_write = False

            try:
                index_data = self._load_valid_index()
            except CorruptStudyNoteJsonError:
                backup = self._backup_corrupt_file(self.index_file)
                corrupt_files.append(backup or self.index_file)
                index_data = None
                needs_write = True
            except (PermissionError, OSError) as exc:
                io_errors.append(f"{self.index_file}: {exc}")
                index_data = None

            existing_map: Dict[str, Dict[str, Any]] = (
                {} if index_data is None else dict(index_data.get("notes", {}))
            )
            if index_data is None:
                needs_write = True

            disk_ids = set(self.list_note_ids())
            index_ids = set(existing_map.keys())
            ghost_ids = sorted(index_ids - disk_ids)
            orphan_ids = sorted(disk_ids - index_ids)
            if ghost_ids:
                needs_write = True

            rebuilt_map: Dict[str, Dict[str, Any]] = {}
            stale_ids: List[str] = []

            for nid in sorted(disk_ids):
                path = self._note_path(nid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptStudyNoteJsonError:
                    backup = self._backup_corrupt_file(path)
                    corrupt_files.append(backup or path)
                    needs_write = True
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("一致性檢查讀取 StudyNote 主檔失敗（保留原檔）(%s): %s", path, exc)
                    io_errors.append(f"{path}: {exc}")
                    if nid in existing_map:
                        rebuilt_map[nid] = existing_map[nid]
                    continue

                if raw is None:
                    continue

                integrity = validate_study_note_bundle(raw)
                if not integrity["valid"]:
                    backup = self._backup_corrupt_file(path)
                    corrupt_files.append(backup or path)
                    needs_write = True
                    continue

                fresh_entry = self._extract_index_entry(raw)
                rebuilt_map[nid] = fresh_entry
                if nid in existing_map and existing_map[nid] != fresh_entry:
                    stale_ids.append(nid)
                    needs_write = True
                elif nid not in existing_map:
                    needs_write = True

            if needs_write or self._index_dirty:
                self._write_index_data(rebuilt_map)

            return {
                "cleaned_temp_files": cleaned_tmp,
                "corrupt_files": corrupt_files,
                "io_errors": io_errors,
                "orphan_ids": orphan_ids,
                "ghost_ids": ghost_ids,
                "stale_ids": stale_ids,
                "indexed_count": len(rebuilt_map),
                "repaired": bool(needs_write or cleaned_tmp or corrupt_files),
            }

    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        with self._index_lock:
            if self._index_dirty or not os.path.exists(self.index_file):
                self.verify_and_recover_index()
            try:
                index_data = self._load_valid_index()
            except CorruptStudyNoteJsonError:
                self.verify_and_recover_index()
                index_data = self._load_valid_index()

            notes_map = (index_data or {}).get("notes", {})
            entries = [
                dict(entry)
                for entry in notes_map.values()
                if isinstance(entry, dict) and (include_deleted or not self._is_soft_deleted(entry))
            ]
            # 依 updated_at 由新到舊排序，相同時間則依 note_id 穩定排序
            entries.sort(key=lambda e: str(e.get("note_id") or ""))
            entries.sort(key=lambda e: str(e.get("updated_at") or ""), reverse=True)
            return entries
