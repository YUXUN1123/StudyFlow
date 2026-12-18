# src/data/chapter_review_repository.py
"""StudyFlow AI 學習助教 — 章節複習持久化儲存層（Stage 2A）

沿用既有 JsonStudyNoteRepository / JsonWorkspaceRepository 規範：
1. reviews/<review_id>.json 為唯一真實來源（Source of Truth）。
2. index.json 為衍生查詢索引（Derived Index），隨時可由 reviews/*.json 完整重建。
3. 透過單檔原子替換（.tmp + flush + fsync + os.replace）＋主檔優先寫入＋啟動一致性復原確保資料安全。
4. 嚴格區分 JSON 損毀（CorruptChapterReviewJsonError）與系統 I/O／權限錯誤（PermissionError / OSError）。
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

from src.config import CHAPTER_REVIEWS_DIR
from src.data.chapter_review_models import (
    CHAPTER_REVIEW_SCHEMA_VERSION,
    build_chapter_review_bundle,
    validate_chapter_review_bundle,
)
from src.data.study_note_models import is_valid_safe_id

logger = logging.getLogger(__name__)

DEFAULT_CHAPTER_REVIEWS_DIR = CHAPTER_REVIEWS_DIR


class CorruptChapterReviewJsonError(ValueError):
    """章節複習 JSON 格式損毀、編碼損毀或根結構非 dict 時拋出的專屬例外"""


class DuplicateChapterReviewIdError(ValueError):
    """嘗試建立已存在之 review_id 時拋出的專屬例外"""


class BaseChapterReviewRepository(ABC):
    """章節複習持久化抽象介面"""

    @abstractmethod
    def create_review(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """建立全新章節複習主檔"""

    @abstractmethod
    def save_review(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並原子寫入章節複習主檔與衍生索引"""

    @abstractmethod
    def load_review(self, review_id: str) -> Optional[Dict[str, Any]]:
        """讀取單筆章節複習主檔"""

    @abstractmethod
    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """讀取排序後之章節複習索引摘要清單"""

    @abstractmethod
    def rebuild_index(self) -> Dict[str, Any]:
        """由所有章節複習主檔全量重建衍生索引"""

    @abstractmethod
    def verify_and_recover_index(self) -> Dict[str, Any]:
        """執行啟動一致性檢查、暫存檔清理、損毀檔備份與索引補建"""


class JsonChapterReviewRepository(BaseChapterReviewRepository):
    """以本機 JSON 主檔為唯一權威來源、index.json 為衍生索引的章節複習儲存實作"""

    _ACTIVE_TMP_PATHS: Set[str] = set()
    _ACTIVE_TMP_LOCK = threading.Lock()

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or DEFAULT_CHAPTER_REVIEWS_DIR)
        self.reviews_dir = os.path.join(self.storage_dir, "reviews")
        self.index_file = os.path.join(self.storage_dir, "index.json")
        self._index_lock = threading.RLock()
        self._index_dirty = False
        self.last_recovery_report: Optional[Dict[str, Any]] = None

        self._ensure_dirs()
        if auto_recover:
            self.last_recovery_report = self.verify_and_recover_index()

    def _ensure_dirs(self) -> None:
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.reviews_dir, exist_ok=True)

    @classmethod
    def _validate_review_id(cls, review_id: str) -> str:
        rid = (review_id or "").strip() if isinstance(review_id, str) else ""
        if not is_valid_safe_id(rid):
            raise ValueError(f"無效或不安全的 review_id：{review_id!r}")
        return rid

    def _review_path(self, review_id: str) -> str:
        return os.path.join(self.reviews_dir, f"{self._validate_review_id(review_id)}.json")

    @staticmethod
    def _is_soft_deleted(entry: Dict[str, Any]) -> bool:
        if not isinstance(entry, dict):
            return False
        return entry.get("status") == "deleted" or bool(str(entry.get("deleted_at") or "").strip())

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
            logger.error("偵測到損毀 ChapterReview JSON 檔案，已備份至：%s", backup_path)
            return backup_path
        except Exception as exc:
            logger.error("備份損毀 ChapterReview 檔案失敗 (%s): %s", file_path, exc)
            return None

    def cleanup_temp_files(self, min_age_seconds: float = 0.0) -> List[str]:
        self._ensure_dirs()
        cleaned: List[str] = []
        now_ts = time.time()
        for directory in (self.storage_dir, self.reviews_dir):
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
                    if min_age_seconds > 0 and (now_ts - os.path.getmtime(full_path)) < min_age_seconds:
                        continue
                    os.remove(full_path)
                    cleaned.append(full_path)
                except OSError:
                    continue
        return cleaned

    @staticmethod
    def _extract_index_entry(bundle: Dict[str, Any]) -> Dict[str, Any]:
        rev = bundle["review"]
        rc = bundle.get("review_content") or {}
        return {
            "review_id": rev["review_id"],
            "owner_user_id": rev.get("owner_user_id"),
            "workspace_id": rev.get("workspace_id"),
            "subject_id": rev.get("subject_id"),
            "subject_name": rev.get("subject_name", ""),
            "chapter_id": rev.get("chapter_id"),
            "chapter_name": rev.get("chapter_name", ""),
            "taxonomy_depth": rev.get("taxonomy_depth", "simple"),
            "material_ids": list(rev.get("material_ids") or []),
            "title": rev.get("title", ""),
            "status": rev.get("status", "active"),
            "personalization_mode": rev.get("personalization_mode", "general_review"),
            "learning_data_status": rev.get("learning_data_status", "unattempted"),
            "generation_mode": rev.get("generation_mode", "local_rule_fallback"),
            "generation_status": rev.get("generation_status", "completed"),
            "citation_count": len(rc.get("source_citations") or []),
            "linked_practice_count": len(bundle.get("linked_practice_sets") or []),
            "version": rev.get("version", 1),
            "created_at": rev.get("created_at", ""),
            "updated_at": rev.get("updated_at", ""),
            "deleted_at": rev.get("deleted_at"),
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
            raise CorruptChapterReviewJsonError(f"ChapterReview JSON 損毀 ({path}): {exc}") from exc
        if not isinstance(data, dict):
            raise CorruptChapterReviewJsonError(f"ChapterReview JSON 根結構非 dict ({path})")
        return data

    def _load_valid_index(self) -> Optional[Dict[str, Any]]:
        raw = self._read_raw_json(self.index_file)
        if raw is None:
            return None
        if not isinstance(raw.get("reviews"), dict):
            raise CorruptChapterReviewJsonError(f"index.json 缺少有效的 reviews 字典 ({self.index_file})")
        return raw

    def _write_index_data(self, reviews_map: Dict[str, Dict[str, Any]]) -> None:
        with self._index_lock:
            payload = {
                "schema_version": CHAPTER_REVIEW_SCHEMA_VERSION,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "reviews": reviews_map,
            }
            self._atomic_write_json(self.index_file, payload)
            self._index_dirty = False

    def _upsert_index_entry(self, entry: Dict[str, Any]) -> None:
        with self._index_lock:
            try:
                idx = self._load_valid_index()
            except CorruptChapterReviewJsonError:
                self._backup_corrupt_file(self.index_file)
                idx = None
            reviews_map = {} if idx is None else dict(idx.get("reviews", {}))
            reviews_map[entry["review_id"]] = entry
            self._write_index_data(reviews_map)

    def _prepare_validated_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, dict) or not isinstance(bundle.get("review"), dict):
            raise ValueError("ChapterReview bundle 缺少有效的 review 結構")
        sanitized = build_chapter_review_bundle(
            bundle["review"],
            review_content=bundle.get("review_content"),
            linked_practice_sets=bundle.get("linked_practice_sets"),
        )
        integrity = validate_chapter_review_bundle(sanitized)
        if not integrity["valid"]:
            raise ValueError(f"ChapterReview 資料完整性驗證失敗：{'；'.join(integrity['errors'])}")
        return sanitized

    def create_review(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_validated_bundle(bundle)
        rid = self._validate_review_id(sanitized["review"]["review_id"])
        path = self._review_path(rid)
        with self._index_lock:
            if os.path.exists(path):
                raise DuplicateChapterReviewIdError(f"ChapterReview ID 已存在：{rid}")
            self._atomic_write_json(path, sanitized)
            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {"saved": True, "review_id": rid, "index_updated": True, "index_error": None}
            except Exception as exc:
                self._index_dirty = True
                logger.error("ChapterReview 主檔已建立但更新索引失敗 (%s): %s", rid, exc)
                return {"saved": True, "review_id": rid, "index_updated": False, "index_error": str(exc)}

    def save_review(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_validated_bundle(bundle)
        rid = self._validate_review_id(sanitized["review"]["review_id"])
        path = self._review_path(rid)
        with self._index_lock:
            self._atomic_write_json(path, sanitized)
            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {"saved": True, "review_id": rid, "index_updated": True, "index_error": None}
            except Exception as exc:
                self._index_dirty = True
                logger.error("ChapterReview 主檔已保存但更新索引失敗 (%s): %s", rid, exc)
                return {"saved": True, "review_id": rid, "index_updated": False, "index_error": str(exc)}

    def load_review(self, review_id: str) -> Optional[Dict[str, Any]]:
        try:
            path = self._review_path(review_id)
        except ValueError:
            return None
        if not os.path.exists(path):
            return None
        try:
            raw = self._read_raw_json(path)
        except CorruptChapterReviewJsonError as exc:
            logger.error("ChapterReview 主檔損毀 (%s): %s", review_id, exc)
            self._backup_corrupt_file(path)
            return None
        if raw is None:
            return None
        integrity = validate_chapter_review_bundle(raw)
        if not integrity["valid"]:
            logger.error("ChapterReview 主檔結構異常 (%s): %s", review_id, integrity["errors"])
            self._backup_corrupt_file(path)
            return None
        return raw

    def list_review_ids(self) -> List[str]:
        self._ensure_dirs()
        ids: List[str] = []
        for name in sorted(os.listdir(self.reviews_dir)):
            if name.startswith(".") or not name.endswith(".json"):
                continue
            rid = name[:-5]
            if is_valid_safe_id(rid):
                ids.append(rid)
        return ids

    def rebuild_index(self) -> Dict[str, Any]:
        with self._index_lock:
            self._ensure_dirs()
            reviews_map: Dict[str, Dict[str, Any]] = {}
            corrupt_files: List[str] = []
            io_errors: List[str] = []
            for rid in self.list_review_ids():
                path = self._review_path(rid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptChapterReviewJsonError:
                    corrupt_files.append(self._backup_corrupt_file(path) or path)
                    continue
                except (PermissionError, OSError) as exc:
                    io_errors.append(f"{path}: {exc}")
                    continue
                if raw is None:
                    continue
                if not validate_chapter_review_bundle(raw)["valid"]:
                    corrupt_files.append(self._backup_corrupt_file(path) or path)
                    continue
                reviews_map[rid] = self._extract_index_entry(raw)
            self._write_index_data(reviews_map)
            return {
                "rebuilt": True,
                "indexed_count": len(reviews_map),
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
            except CorruptChapterReviewJsonError:
                corrupt_files.append(self._backup_corrupt_file(self.index_file) or self.index_file)
                index_data = None
                needs_write = True
            except (PermissionError, OSError) as exc:
                io_errors.append(f"{self.index_file}: {exc}")
                index_data = None

            existing_map = {} if index_data is None else dict(index_data.get("reviews", {}))
            if index_data is None:
                needs_write = True

            disk_ids = set(self.list_review_ids())
            index_ids = set(existing_map.keys())
            ghost_ids = sorted(index_ids - disk_ids)
            orphan_ids = sorted(disk_ids - index_ids)
            if ghost_ids:
                needs_write = True

            rebuilt_map: Dict[str, Dict[str, Any]] = {}
            stale_ids: List[str] = []
            for rid in sorted(disk_ids):
                path = self._review_path(rid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptChapterReviewJsonError:
                    corrupt_files.append(self._backup_corrupt_file(path) or path)
                    needs_write = True
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("一致性檢查讀取 ChapterReview 主檔失敗（保留原檔）(%s): %s", path, exc)
                    io_errors.append(f"{path}: {exc}")
                    if rid in existing_map:
                        rebuilt_map[rid] = existing_map[rid]
                    continue
                if raw is None:
                    continue
                if not validate_chapter_review_bundle(raw)["valid"]:
                    corrupt_files.append(self._backup_corrupt_file(path) or path)
                    needs_write = True
                    continue
                fresh = self._extract_index_entry(raw)
                rebuilt_map[rid] = fresh
                if rid in existing_map and existing_map[rid] != fresh:
                    stale_ids.append(rid)
                    needs_write = True
                elif rid not in existing_map:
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
            except CorruptChapterReviewJsonError:
                self.verify_and_recover_index()
                index_data = self._load_valid_index()
            reviews_map = (index_data or {}).get("reviews", {})
            entries = [
                dict(e)
                for e in reviews_map.values()
                if isinstance(e, dict) and (include_deleted or not self._is_soft_deleted(e))
            ]
            entries.sort(key=lambda e: str(e.get("review_id") or ""))
            entries.sort(key=lambda e: str(e.get("updated_at") or ""), reverse=True)
            return entries
