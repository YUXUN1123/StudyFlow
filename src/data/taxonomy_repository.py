# src/data/taxonomy_repository.py
"""彈性科目分類系統持久化儲存層（Phase B — Step B2-1）

設計原則（與 JsonWorkspaceRepository / JsonConversationRepository 完全一致）：
1. subjects/<subject_id>.json 為科目、章節與知識概念之唯一真實來源（Source of Truth）。
2. suggestions/<suggestion_id>.json 為 AI 待確認分類建議之獨立儲存區，與已確認分類實體物理隔離。
3. index.json 為衍生查詢索引（Derived Index），隨時可由 subjects/*.json 與 suggestions/*.json 完整重建。
4. 單檔原子替換（.tmp + flush + fsync + os.replace）＋主檔優先寫入＋啟動一致性復原。
5. 嚴格區分 JSON 格式／結構損毀（CorruptTaxonomyJsonError）與系統 I/O／權限錯誤（PermissionError / OSError）。
6. 提供 BaseTaxonomyRepository 抽象介面，保留未來無痛抽換 SQLite / PostgreSQL 之彈性。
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

from src.config import TAXONOMY_STORAGE_DIR
from src.data.taxonomy_models import (
    TAXONOMY_SCHEMA_VERSION,
    build_subject_bundle,
    build_taxonomy_suggestion,
    is_valid_taxonomy_id,
    make_scope_key,
    validate_subject_bundle,
    validate_taxonomy_suggestion,
)

logger = logging.getLogger(__name__)

DEFAULT_TAXONOMY_STORAGE_DIR = TAXONOMY_STORAGE_DIR


class CorruptTaxonomyJsonError(ValueError):
    """Taxonomy JSON 格式損毀、編碼損毀或根結構非 dict 時拋出的專屬例外"""


class DuplicateTaxonomyIdError(ValueError):
    """嘗試建立已存在之 subject_id 或 suggestion_id 時拋出的專屬例外"""


class BaseTaxonomyRepository(ABC):
    """彈性科目分類系統持久化抽象介面"""

    @abstractmethod
    def create_subject_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """建立新科目主檔（若 subject_id 已存在則拒絕，絕不靜默覆蓋）"""

    @abstractmethod
    def save_subject_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並原子寫入科目主檔，並嘗試同步更新衍生索引"""

    @abstractmethod
    def load_subject_bundle(self, subject_id: str) -> Optional[Dict[str, Any]]:
        """依 subject_id 讀取完整科目主檔（含 chapters 與 concepts）"""

    @abstractmethod
    def subject_exists(self, subject_id: str) -> bool:
        """檢查指定科目主檔是否存在"""

    @abstractmethod
    def list_subject_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """讀取排序後之科目索引摘要清單"""

    @abstractmethod
    def save_suggestion(self, suggestion: Dict[str, Any], *, create_only: bool = False) -> Dict[str, Any]:
        """驗證並原子寫入 AI 分類建議主檔"""

    @abstractmethod
    def load_suggestion(self, suggestion_id: str) -> Optional[Dict[str, Any]]:
        """依 suggestion_id 讀取單筆 AI 分類建議"""

    @abstractmethod
    def list_suggestion_index_entries(self) -> List[Dict[str, Any]]:
        """讀取排序後之 AI 建議索引摘要清單"""

    @abstractmethod
    def rebuild_index(self) -> Dict[str, Any]:
        """由所有科目主檔與建議主檔全量重建衍生索引"""

    @abstractmethod
    def verify_and_recover_index(self) -> Dict[str, Any]:
        """執行啟動一致性檢查、殘留暫存檔清理、損毀檔案備份與索引補建"""


class JsonTaxonomyRepository(BaseTaxonomyRepository):
    """以本機 JSON 主檔為唯一權威來源、index.json 為衍生索引的分類倉儲實作"""

    _ACTIVE_TMP_PATHS: Set[str] = set()
    _ACTIVE_TMP_LOCK = threading.Lock()

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or DEFAULT_TAXONOMY_STORAGE_DIR)
        self.subjects_dir = os.path.join(self.storage_dir, "subjects")
        self.suggestions_dir = os.path.join(self.storage_dir, "suggestions")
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
        os.makedirs(self.subjects_dir, exist_ok=True)
        os.makedirs(self.suggestions_dir, exist_ok=True)

    @classmethod
    def _validate_id(cls, raw_id: str, label: str) -> str:
        cid = (raw_id or "").strip() if isinstance(raw_id, str) else ""
        if not is_valid_taxonomy_id(cid):
            raise ValueError(f"無效或不安全的 {label}：{raw_id!r}")
        return cid

    def _subject_path(self, subject_id: str) -> str:
        sid = self._validate_id(subject_id, "subject_id")
        return os.path.join(self.subjects_dir, f"{sid}.json")

    def _suggestion_path(self, suggestion_id: str) -> str:
        sid = self._validate_id(suggestion_id, "suggestion_id")
        return os.path.join(self.suggestions_dir, f"{sid}.json")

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
            logger.error("偵測到損毀 Taxonomy JSON 檔案，已備份至：%s", backup_path)
            return backup_path
        except Exception as exc:
            logger.error("備份損毀 Taxonomy 檔案失敗 (%s): %s", file_path, exc)
            return None

    def cleanup_temp_files(self, min_age_seconds: float = 0.0) -> List[str]:
        """清理殘留的 .*.tmp.* 暫存檔（排除進行中寫入與寬限期內新檔）"""
        self._ensure_dirs()
        cleaned: List[str] = []
        now_ts = time.time()

        for directory in (self.storage_dir, self.subjects_dir, self.suggestions_dir):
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
    def _extract_subject_index_entry(bundle: Dict[str, Any]) -> Dict[str, Any]:
        subj = bundle["subject"]
        chapters = bundle.get("chapters") or []
        concepts = bundle.get("concepts") or []
        active_chapters = [c for c in chapters if isinstance(c, dict) and c.get("status") == "active"]
        active_concepts = [c for c in concepts if isinstance(c, dict) and c.get("status") == "active"]
        return {
            "subject_id": subj["subject_id"],
            "workspace_id": subj.get("workspace_id"),
            "scope_key": make_scope_key(subj.get("workspace_id")),
            "owner_user_id": subj.get("owner_user_id"),
            "name": subj.get("name", ""),
            "canonical_key": subj.get("canonical_key", ""),
            "aliases": list(subj.get("aliases") or []),
            "taxonomy_depth": subj.get("taxonomy_depth", "simple"),
            "description": subj.get("description", ""),
            "sort_order": subj.get("sort_order", 0),
            "status": subj.get("status", "active"),
            "chapter_count": len(active_chapters),
            "concept_count": len(active_concepts),
            "created_at": subj.get("created_at", ""),
            "updated_at": subj.get("updated_at", ""),
            "archived_at": subj.get("archived_at"),
            "deleted_at": subj.get("deleted_at"),
        }

    @staticmethod
    def _extract_suggestion_index_entry(sugg: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "suggestion_id": sugg["suggestion_id"],
            "workspace_id": sugg.get("workspace_id"),
            "scope_key": make_scope_key(sugg.get("workspace_id")),
            "target_type": sugg.get("target_type", ""),
            "target_id": sugg.get("target_id", ""),
            "proposed_subject_id": sugg.get("proposed_subject_id"),
            "proposed_subject_name": sugg.get("proposed_subject_name", ""),
            "overall_confidence": sugg.get("overall_confidence"),
            "status": sugg.get("status", "pending"),
            "created_at": sugg.get("created_at", ""),
            "updated_at": sugg.get("updated_at", ""),
            "resolved_at": sugg.get("resolved_at"),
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
            raise CorruptTaxonomyJsonError(f"Taxonomy JSON 格式或編碼損毀 ({path}): {exc}") from exc

        if not isinstance(data, dict):
            raise CorruptTaxonomyJsonError(f"Taxonomy JSON 根結構非 dict ({path})")
        return data

    def _load_valid_index(self) -> Optional[Dict[str, Any]]:
        raw = self._read_raw_json(self.index_file)
        if raw is None:
            return None
        if not isinstance(raw.get("subjects"), dict) or not isinstance(raw.get("suggestions"), dict):
            raise CorruptTaxonomyJsonError(
                f"index.json 缺少有效的 subjects/suggestions 字典 ({self.index_file})"
            )
        return raw

    def _write_index(
        self,
        subjects_map: Dict[str, Dict[str, Any]],
        suggestions_map: Dict[str, Dict[str, Any]],
    ) -> None:
        payload = {
            "schema_version": TAXONOMY_SCHEMA_VERSION,
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "subjects": subjects_map,
            "suggestions": suggestions_map,
        }
        self._atomic_write_json(self.index_file, payload)

    def _list_json_ids_in_dir(self, directory: str) -> List[str]:
        self._ensure_dirs()
        ids: List[str] = []
        if not os.path.isdir(directory):
            return ids
        for name in os.listdir(directory):
            if name.startswith(".") or not name.endswith(".json"):
                continue
            stem = name[:-5]
            if is_valid_taxonomy_id(stem):
                ids.append(stem)
        return sorted(ids)

    def _prepare_subject_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, dict):
            raise ValueError("SubjectBundle 必須為 dict")
        subj = bundle.get("subject")
        if not isinstance(subj, dict):
            raise ValueError("SubjectBundle 缺少 subject 物件")
        prepared = build_subject_bundle(
            subj,
            chapters=bundle.get("chapters"),
            concepts=bundle.get("concepts"),
        )
        # 保留未知頂層欄位交由 validator 明確拒絕
        for k in set(bundle.keys()) - set(prepared.keys()):
            prepared[k] = bundle[k]
        check = validate_subject_bundle(prepared)
        if not check["valid"]:
            raise ValueError("SubjectBundle 驗證失敗：" + "；".join(check["errors"]))
        return prepared

    # ==================== Subject 主檔 CRUD ====================

    def create_subject_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        prepared = self._prepare_subject_bundle(bundle)
        sid = prepared["subject"]["subject_id"]
        path = self._subject_path(sid)

        with self._index_lock:
            if os.path.exists(path):
                raise DuplicateTaxonomyIdError(f"科目主檔已存在，禁止覆蓋：{sid}")
            self._atomic_write_json(path, prepared)
            return self._sync_subject_index_entry(sid, prepared)

    def save_subject_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        prepared = self._prepare_subject_bundle(bundle)
        sid = prepared["subject"]["subject_id"]
        path = self._subject_path(sid)

        with self._index_lock:
            self._atomic_write_json(path, prepared)
            return self._sync_subject_index_entry(sid, prepared)

    def _sync_subject_index_entry(self, subject_id: str, prepared: Dict[str, Any]) -> Dict[str, Any]:
        entry = self._extract_subject_index_entry(prepared)
        index_updated = False
        index_error: Optional[str] = None
        try:
            idx = None
            try:
                idx = self._load_valid_index()
            except CorruptTaxonomyJsonError:
                self._backup_corrupt_file(self.index_file)
                idx = None

            if idx is None or self._index_dirty:
                self.rebuild_index()
            else:
                subjects_map = dict(idx.get("subjects") or {})
                suggestions_map = dict(idx.get("suggestions") or {})
                subjects_map[subject_id] = entry
                self._write_index(subjects_map, suggestions_map)
            self._index_dirty = False
            index_updated = True
        except Exception as exc:
            self._index_dirty = True
            index_error = str(exc)
            logger.warning("Taxonomy 主檔已保存但更新 index.json 失敗 (%s): %s", subject_id, exc)

        return {
            "subject_id": subject_id,
            "main_saved": True,
            "index_updated": index_updated,
            "index_error": index_error,
        }

    def load_subject_bundle(self, subject_id: str) -> Optional[Dict[str, Any]]:
        path = self._subject_path(subject_id)
        raw = self._read_raw_json(path)
        if raw is None:
            return None
        check = validate_subject_bundle(raw)
        if not check["valid"]:
            raise CorruptTaxonomyJsonError(
                f"Taxonomy 科目主檔驗證失敗 ({path}): {'；'.join(check['errors'])}"
            )
        return raw

    def subject_exists(self, subject_id: str) -> bool:
        try:
            path = self._subject_path(subject_id)
        except ValueError:
            return False
        return os.path.exists(path)

    def list_subject_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        with self._index_lock:
            idx = None
            if not self._index_dirty:
                try:
                    idx = self._load_valid_index()
                except CorruptTaxonomyJsonError:
                    self._backup_corrupt_file(self.index_file)
                    idx = None
            if idx is None:
                self.rebuild_index()
                idx = self._load_valid_index() or {"subjects": {}, "suggestions": {}}

            entries = [
                dict(e)
                for e in (idx.get("subjects") or {}).values()
                if isinstance(e, dict)
            ]

        if not include_deleted:
            entries = [e for e in entries if not self._is_soft_deleted(e)]

        entries.sort(
            key=lambda e: (
                int(e.get("sort_order", 0)),
                str(e.get("canonical_key", "")),
                str(e.get("subject_id", "")),
            )
        )
        return entries

    # ==================== Suggestion 主檔 CRUD ====================

    def save_suggestion(
        self,
        suggestion: Dict[str, Any],
        *,
        create_only: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(suggestion, dict):
            raise ValueError("TaxonomySuggestion 必須為 dict")
        prepared = build_taxonomy_suggestion(suggestion)
        for k in set(suggestion.keys()) - set(prepared.keys()):
            prepared[k] = suggestion[k]
        errs = validate_taxonomy_suggestion(prepared)
        if errs:
            raise ValueError("TaxonomySuggestion 驗證失敗：" + "；".join(errs))

        sugg_id = prepared["suggestion_id"]
        path = self._suggestion_path(sugg_id)

        with self._index_lock:
            if create_only and os.path.exists(path):
                raise DuplicateTaxonomyIdError(f"分類建議主檔已存在，禁止覆蓋：{sugg_id}")
            self._atomic_write_json(path, prepared)
            return self._sync_suggestion_index_entry(sugg_id, prepared)

    def _sync_suggestion_index_entry(self, suggestion_id: str, prepared: Dict[str, Any]) -> Dict[str, Any]:
        entry = self._extract_suggestion_index_entry(prepared)
        index_updated = False
        index_error: Optional[str] = None
        try:
            idx = None
            try:
                idx = self._load_valid_index()
            except CorruptTaxonomyJsonError:
                self._backup_corrupt_file(self.index_file)
                idx = None

            if idx is None or self._index_dirty:
                self.rebuild_index()
            else:
                subjects_map = dict(idx.get("subjects") or {})
                suggestions_map = dict(idx.get("suggestions") or {})
                suggestions_map[suggestion_id] = entry
                self._write_index(subjects_map, suggestions_map)
            self._index_dirty = False
            index_updated = True
        except Exception as exc:
            self._index_dirty = True
            index_error = str(exc)
            logger.warning("Suggestion 主檔已保存但更新 index.json 失敗 (%s): %s", suggestion_id, exc)

        return {
            "suggestion_id": suggestion_id,
            "main_saved": True,
            "index_updated": index_updated,
            "index_error": index_error,
        }

    def load_suggestion(self, suggestion_id: str) -> Optional[Dict[str, Any]]:
        path = self._suggestion_path(suggestion_id)
        raw = self._read_raw_json(path)
        if raw is None:
            return None
        errs = validate_taxonomy_suggestion(raw)
        if errs:
            raise CorruptTaxonomyJsonError(
                f"Taxonomy 建議主檔驗證失敗 ({path}): {'；'.join(errs)}"
            )
        return raw

    def list_suggestion_index_entries(self) -> List[Dict[str, Any]]:
        with self._index_lock:
            idx = None
            if not self._index_dirty:
                try:
                    idx = self._load_valid_index()
                except CorruptTaxonomyJsonError:
                    self._backup_corrupt_file(self.index_file)
                    idx = None
            if idx is None:
                self.rebuild_index()
                idx = self._load_valid_index() or {"subjects": {}, "suggestions": {}}

            entries = [
                dict(e)
                for e in (idx.get("suggestions") or {}).values()
                if isinstance(e, dict)
            ]

        entries.sort(
            key=lambda e: (str(e.get("created_at", "")), str(e.get("suggestion_id", ""))),
            reverse=True,
        )
        return entries

    # ==================== 索引重建與啟動一致性復原 ====================

    def rebuild_index(self) -> Dict[str, Any]:
        """掃描所有科目與建議主檔並全量重建 index.json（損毀主檔安全備份，權限錯誤保留原檔）"""
        with self._index_lock:
            self._ensure_dirs()
            subjects_map: Dict[str, Dict[str, Any]] = {}
            suggestions_map: Dict[str, Dict[str, Any]] = {}
            corrupt_backups: List[str] = []
            unreadable_files: List[str] = []

            for sid in self._list_json_ids_in_dir(self.subjects_dir):
                path = self._subject_path(sid)
                try:
                    bundle = self.load_subject_bundle(sid)
                    if bundle is None:
                        continue
                    subjects_map[bundle["subject"]["subject_id"]] = self._extract_subject_index_entry(bundle)
                except CorruptTaxonomyJsonError:
                    bp = self._backup_corrupt_file(path)
                    if bp:
                        corrupt_backups.append(bp)
                except (PermissionError, OSError) as exc:
                    logger.warning("一致性檢查讀取科目主檔失敗（保留原檔）(%s): %s", path, exc)
                    unreadable_files.append(path)

            for sgid in self._list_json_ids_in_dir(self.suggestions_dir):
                path = self._suggestion_path(sgid)
                try:
                    sugg = self.load_suggestion(sgid)
                    if sugg is None:
                        continue
                    suggestions_map[sugg["suggestion_id"]] = self._extract_suggestion_index_entry(sugg)
                except CorruptTaxonomyJsonError:
                    bp = self._backup_corrupt_file(path)
                    if bp:
                        corrupt_backups.append(bp)
                except (PermissionError, OSError) as exc:
                    logger.warning("一致性檢查讀取建議主檔失敗（保留原檔）(%s): %s", path, exc)
                    unreadable_files.append(path)

            self._write_index(subjects_map, suggestions_map)
            self._index_dirty = False
            return {
                "subject_count": len(subjects_map),
                "suggestion_count": len(suggestions_map),
                "corrupt_backups": corrupt_backups,
                "unreadable_files": unreadable_files,
            }

    def verify_and_recover_index(self) -> Dict[str, Any]:
        """啟動一致性檢查：清理殘留暫存檔、檢查孤兒／幽靈／落後索引並按需重建"""
        with self._index_lock:
            cleaned_tmps = self.cleanup_temp_files(min_age_seconds=0.0)
            needs_rebuild = False
            corrupt_backups: List[str] = []

            existing_idx = None
            try:
                existing_idx = self._load_valid_index()
            except CorruptTaxonomyJsonError:
                bp = self._backup_corrupt_file(self.index_file)
                if bp:
                    corrupt_backups.append(bp)
                needs_rebuild = True
            except (PermissionError, OSError):
                needs_rebuild = True

            if existing_idx is None:
                needs_rebuild = True
            else:
                disk_subjects = set(self._list_json_ids_in_dir(self.subjects_dir))
                idx_subjects = set((existing_idx.get("subjects") or {}).keys())
                disk_suggs = set(self._list_json_ids_in_dir(self.suggestions_dir))
                idx_suggs = set((existing_idx.get("suggestions") or {}).keys())
                if disk_subjects != idx_subjects or disk_suggs != idx_suggs:
                    needs_rebuild = True
                else:
                    # 抽查 updated_at 是否落後
                    for sid in disk_subjects:
                        try:
                            b = self.load_subject_bundle(sid)
                            if b is None:
                                needs_rebuild = True
                                break
                            idx_entry = existing_idx["subjects"].get(sid, {})
                            if idx_entry.get("updated_at") != b["subject"].get("updated_at"):
                                needs_rebuild = True
                                break
                        except CorruptTaxonomyJsonError:
                            needs_rebuild = True
                            break
                        except (PermissionError, OSError):
                            continue

            unreadable_files: List[str] = []
            subject_count = len((existing_idx or {}).get("subjects") or {})
            suggestion_count = len((existing_idx or {}).get("suggestions") or {})

            if needs_rebuild:
                rep = self.rebuild_index()
                subject_count = rep["subject_count"]
                suggestion_count = rep["suggestion_count"]
                corrupt_backups.extend(rep["corrupt_backups"])
                unreadable_files.extend(rep["unreadable_files"])

            return {
                "rebuilt": needs_rebuild,
                "subject_count": subject_count,
                "suggestion_count": suggestion_count,
                "cleaned_temp_files": cleaned_tmps,
                "corrupt_backups": corrupt_backups,
                "unreadable_files": unreadable_files,
            }
