# src/data/ai_practice_repository.py
"""AI 自主生成個人化練習題組持久化儲存層（AI 個人化練習 Step 2）

設計原則（與 JsonWorkspaceRepository / JsonTeacherStyleRepository 一致）：
1. sets/<set_id>.json 為唯一真實來源（Source of Truth）。
2. index.json 為衍生查詢索引（含 sets 摘要與 question_ref_to_set 反查表），隨時可由 sets/*.json 全量重建。
3. 單檔原子寫入（.tmp + flush + fsync + os.replace）＋壞檔隔離備份（時間戳＋隨機後綴）
   ＋嚴格區分 CorruptAIPracticeJsonError 與 PermissionError / OSError（權限錯誤絕不刪除原檔）。
4. 實體儲存於 data/local/ai_practice/，與原始考古題 data/uploads/exam_questions.json 完全隔離。
"""

import copy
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

from src.config import AI_PRACTICE_DIR
from src.data.ai_practice_models import (
    AI_PRACTICE_SCHEMA_VERSION,
    build_ai_practice_set_bundle,
    is_valid_safe_id,
    normalize_scope_token,
    utc_now_iso,
    validate_ai_practice_set_bundle,
)

logger = logging.getLogger(__name__)

DEFAULT_AI_PRACTICE_DIR = AI_PRACTICE_DIR


class CorruptAIPracticeJsonError(ValueError):
    """AIPractice JSON 格式、編碼或根結構損毀時拋出的專屬例外"""


class DuplicateAIPracticeSetIdError(ValueError):
    """嘗試建立已存在之 set_id 時拋出的專屬例外"""


class BaseAIPracticeRepository(ABC):
    """AI 練習題組持久化抽象介面"""

    @abstractmethod
    def create_set(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """建立全新 AI 練習題組主檔（若 set_id 已存在則拒絕）"""

    @abstractmethod
    def save_set(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並原子保存題組主檔與更新衍生索引"""

    @abstractmethod
    def load_set(self, set_id: str) -> Optional[Dict[str, Any]]:
        """依 set_id 讀取完整題組主檔"""

    @abstractmethod
    def set_exists(self, set_id: str) -> bool:
        """檢查題組主檔是否存在"""

    @abstractmethod
    def get_question_by_ref(self, question_ref: str) -> Optional[Dict[str, Any]]:
        """依 question_ref（ai_set_<set_id>::<ai_question_id>）反查單題完整資料"""

    @abstractmethod
    def list_index_entries(
        self,
        *,
        include_deleted: bool = False,
        subject: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出排序後之 AI 練習題組索引摘要"""

    @abstractmethod
    def list_existing_questions(
        self,
        *,
        subject: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出指定範圍內既有 AI 生成題目（供防重複查重使用）"""

    @abstractmethod
    def soft_delete_set(self, set_id: str) -> Dict[str, Any]:
        """軟刪除 AI 練習題組（絕不影響原始考古題或教材）"""

    @abstractmethod
    def rebuild_index(self) -> Dict[str, Any]:
        """由所有 sets/*.json 全量重建衍生索引與題目反查表"""

    @abstractmethod
    def verify_and_recover_index(self) -> Dict[str, Any]:
        """執行啟動一致性檢查、暫存檔清理、壞檔備份與索引補建"""


class JsonAIPracticeRepository(BaseAIPracticeRepository):
    """以本機 JSON 主檔為唯一權威來源、index.json 為衍生索引之 AI 題組儲存實作"""

    _ACTIVE_TMP_PATHS: Set[str] = set()
    _ACTIVE_TMP_LOCK = threading.Lock()

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or DEFAULT_AI_PRACTICE_DIR)
        self.sets_dir = os.path.join(self.storage_dir, "sets")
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
        os.makedirs(self.sets_dir, exist_ok=True)

    @classmethod
    def _validate_set_id(cls, set_id: str) -> str:
        sid = (set_id or "").strip() if isinstance(set_id, str) else ""
        if not is_valid_safe_id(sid):
            raise ValueError(f"無效或不安全的 set_id：{set_id!r}")
        return sid

    def _set_path(self, set_id: str) -> str:
        sid = self._validate_set_id(set_id)
        return os.path.join(self.sets_dir, f"{sid}.json")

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
            logger.error("偵測到損毀 AIPractice JSON 檔案，已備份至：%s", backup_path)
            return backup_path
        except Exception as exc:
            logger.error("備份損毀 AIPractice 檔案失敗 (%s): %s", file_path, exc)
            return None

    def cleanup_temp_files(self, min_age_seconds: float = 0.0) -> List[str]:
        self._ensure_dirs()
        cleaned: List[str] = []
        now_ts = time.time()
        for directory in (self.storage_dir, self.sets_dir):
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
        meta = bundle["set_meta"]
        qs = bundle.get("questions") or []
        mat_scope = meta.get("material_scope") or {}
        style_ref = meta.get("style_reference") or {}
        q_refs = [
            str(q.get("question_ref") or "").strip()
            for q in qs
            if isinstance(q, dict) and str(q.get("question_ref") or "").strip()
        ]
        return {
            "set_id": meta["set_id"],
            "title": meta.get("title", ""),
            "subject": meta.get("subject", ""),
            "workspace_id": meta.get("workspace_id"),
            "status": meta.get("status", "active"),
            "generation_version": meta.get("generation_version", "gen_v1"),
            "question_count": len(qs),
            "question_refs": q_refs,
            "used_material_ids": list(mat_scope.get("used_material_ids") or []),
            "style_profile_id": style_ref.get("profile_id"),
            "style_profile_version": style_ref.get("profile_version"),
            "created_at": meta.get("created_at", ""),
            "updated_at": meta.get("updated_at", ""),
            "deleted_at": meta.get("deleted_at"),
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
            raise CorruptAIPracticeJsonError(f"AIPractice JSON 損毀 ({path}): {exc}") from exc

        if not isinstance(data, dict):
            raise CorruptAIPracticeJsonError(f"AIPractice JSON 根結構非 dict ({path})")
        return data

    def _load_valid_index(self) -> Optional[Dict[str, Any]]:
        raw = self._read_raw_json(self.index_file)
        if raw is None:
            return None
        sets_map = raw.get("sets")
        qref_map = raw.get("question_ref_to_set")
        if not isinstance(sets_map, dict) or not isinstance(qref_map, dict):
            raise CorruptAIPracticeJsonError(
                f"index.json 缺少有效的 sets 或 question_ref_to_set 字典 ({self.index_file})"
            )
        return raw

    def _write_index_data(
        self,
        sets_map: Dict[str, Dict[str, Any]],
        qref_map: Dict[str, str],
    ) -> None:
        with self._index_lock:
            payload = {
                "schema_version": AI_PRACTICE_SCHEMA_VERSION,
                "updated_at": utc_now_iso(),
                "sets": sets_map,
                "question_ref_to_set": qref_map,
            }
            self._atomic_write_json(self.index_file, payload)
            self._index_dirty = False

    @staticmethod
    def _rebuild_qref_map(sets_map: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
        qref_map: Dict[str, str] = {}
        for sid, entry in sets_map.items():
            for qref in (entry.get("question_refs") or []):
                if isinstance(qref, str) and qref.strip():
                    qref_map[qref.strip()] = sid
        return qref_map

    def _upsert_index_entry(self, entry: Dict[str, Any]) -> None:
        with self._index_lock:
            try:
                index_data = self._load_valid_index()
            except CorruptAIPracticeJsonError:
                self._backup_corrupt_file(self.index_file)
                index_data = None

            sets_map: Dict[str, Dict[str, Any]] = (
                {} if index_data is None else dict(index_data.get("sets", {}))
            )
            sets_map[entry["set_id"]] = entry
            qref_map = self._rebuild_qref_map(sets_map)
            self._write_index_data(sets_map, qref_map)

    # ==================== 主檔 CRUD ====================

    def _prepare_validated_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, dict) or not isinstance(bundle.get("set_meta"), dict):
            raise ValueError("AIPracticeSet bundle 缺少有效的 set_meta 結構")
        sanitized = build_ai_practice_set_bundle(
            bundle["set_meta"],
            questions=bundle.get("questions"),
        )
        for k in set(bundle.keys()) - set(sanitized.keys()):
            sanitized[k] = bundle[k]
        integrity = validate_ai_practice_set_bundle(sanitized)
        if not integrity["valid"]:
            raise ValueError(f"AIPracticeSet 資料完整性驗證失敗：{'；'.join(integrity['errors'])}")
        return sanitized

    def create_set(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_validated_bundle(bundle)
        sid = self._validate_set_id(sanitized["set_meta"]["set_id"])
        path = self._set_path(sid)

        with self._index_lock:
            if os.path.exists(path):
                raise DuplicateAIPracticeSetIdError(f"AIPractice set_id 已存在：{sid}")
            self._atomic_write_json(path, sanitized)

            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {"saved": True, "set_id": sid, "index_updated": True, "index_error": None}
            except Exception as exc:
                self._index_dirty = True
                logger.error("AIPractice 主檔已建立但更新索引失敗 (%s): %s", sid, exc)
                return {"saved": True, "set_id": sid, "index_updated": False, "index_error": str(exc)}

    def save_set(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_validated_bundle(bundle)
        sid = self._validate_set_id(sanitized["set_meta"]["set_id"])
        path = self._set_path(sid)

        with self._index_lock:
            self._atomic_write_json(path, sanitized)

            entry = self._extract_index_entry(sanitized)
            try:
                self._upsert_index_entry(entry)
                return {"saved": True, "set_id": sid, "index_updated": True, "index_error": None}
            except Exception as exc:
                self._index_dirty = True
                logger.error("AIPractice 主檔已保存但更新索引失敗 (%s): %s", sid, exc)
                return {"saved": True, "set_id": sid, "index_updated": False, "index_error": str(exc)}

    def load_set(self, set_id: str) -> Optional[Dict[str, Any]]:
        try:
            path = self._set_path(set_id)
        except ValueError:
            return None

        if not os.path.exists(path):
            return None

        try:
            raw = self._read_raw_json(path)
        except CorruptAIPracticeJsonError as exc:
            logger.error("AIPractice 主檔損毀 (%s): %s", set_id, exc)
            self._backup_corrupt_file(path)
            return None

        if raw is None:
            return None

        integrity = validate_ai_practice_set_bundle(raw)
        if not integrity["valid"]:
            logger.error("AIPractice 主檔結構異常 (%s): %s", set_id, integrity["errors"])
            self._backup_corrupt_file(path)
            return None

        return raw

    def set_exists(self, set_id: str) -> bool:
        try:
            return os.path.isfile(self._set_path(set_id))
        except ValueError:
            return False

    def list_set_ids(self) -> List[str]:
        self._ensure_dirs()
        ids: List[str] = []
        for name in sorted(os.listdir(self.sets_dir)):
            if name.startswith(".") or not name.endswith(".json"):
                continue
            sid = name[:-5]
            if is_valid_safe_id(sid):
                ids.append(sid)
        return ids

    def soft_delete_set(self, set_id: str) -> Dict[str, Any]:
        sid = self._validate_set_id(set_id)
        with self._index_lock:
            bundle = self.load_set(sid)
            if bundle is None:
                raise ValueError(f"找不到 AI 練習題組：{sid}")
            meta = copy.deepcopy(bundle["set_meta"])
            if meta.get("status") == "deleted":
                return {"set_id": sid, "already_deleted": True, "save_info": None}
            now = utc_now_iso()
            meta["status"] = "deleted"
            meta["deleted_at"] = now
            meta["updated_at"] = now
            updated = build_ai_practice_set_bundle(meta, questions=bundle.get("questions"))
            save_info = self.save_set(updated)
            return {"set_id": sid, "already_deleted": False, "save_info": save_info}

    # ==================== 索引重建、復原與查詢 ====================

    def rebuild_index(self) -> Dict[str, Any]:
        with self._index_lock:
            self._ensure_dirs()
            sets_map: Dict[str, Dict[str, Any]] = {}
            corrupt_files: List[str] = []
            unreadable_files: List[str] = []

            for sid in self.list_set_ids():
                path = self._set_path(sid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptAIPracticeJsonError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("讀取 AIPractice 主檔權限／I/O 錯誤（保留原檔）(%s): %s", path, exc)
                    unreadable_files.append(path)
                    continue

                if raw is None:
                    continue
                integrity = validate_ai_practice_set_bundle(raw)
                if not integrity["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue

                entry = self._extract_index_entry(raw)
                sets_map[entry["set_id"]] = entry

            qref_map = self._rebuild_qref_map(sets_map)
            self._write_index_data(sets_map, qref_map)
            if unreadable_files:
                self._index_dirty = True

            return {
                "indexed_count": len(sets_map),
                "indexed_questions": len(qref_map),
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
                "total_questions_indexed": 0,
            }

            try:
                index_data = self._load_valid_index()
            except CorruptAIPracticeJsonError:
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
                report["total_questions_indexed"] = rebuilt["indexed_questions"]
                return report

            sets_map: Dict[str, Dict[str, Any]] = dict(index_data.get("sets", {}))
            file_ids = set(self.list_set_ids())
            changed = False

            for indexed_sid in list(sets_map.keys()):
                if indexed_sid not in file_ids:
                    del sets_map[indexed_sid]
                    report["removed_ghosts"].append(indexed_sid)
                    changed = True

            for sid in sorted(file_ids):
                path = self._set_path(sid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptAIPracticeJsonError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if sid in sets_map:
                        del sets_map[sid]
                        changed = True
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("一致性檢查讀取 AIPractice 主檔失敗（保留原檔）(%s): %s", path, exc)
                    report["unreadable_files"].append(path)
                    continue

                if raw is None:
                    continue
                integrity = validate_ai_practice_set_bundle(raw)
                if not integrity["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if sid in sets_map:
                        del sets_map[sid]
                        changed = True
                    continue

                expected_entry = self._extract_index_entry(raw)
                existing_entry = sets_map.get(sid)
                if existing_entry is None:
                    sets_map[sid] = expected_entry
                    report["recovered_added"].append(sid)
                    changed = True
                elif existing_entry != expected_entry:
                    sets_map[sid] = expected_entry
                    report["recovered_updated"].append(sid)
                    changed = True

            expected_qref_map = self._rebuild_qref_map(sets_map)
            if expected_qref_map != index_data.get("question_ref_to_set"):
                changed = True

            if changed or self._index_dirty:
                self._write_index_data(sets_map, expected_qref_map)
            if report["unreadable_files"]:
                self._index_dirty = True

            report["total_indexed"] = len(sets_map)
            report["total_questions_indexed"] = len(expected_qref_map)
            return report

    def _ensure_index_loaded(self) -> Dict[str, Any]:
        with self._index_lock:
            if self._index_dirty or not os.path.exists(self.index_file):
                self.last_recovery_report = self.verify_and_recover_index()
            try:
                index_data = self._load_valid_index()
            except CorruptAIPracticeJsonError:
                index_data = None
            if index_data is None:
                self.last_recovery_report = self.verify_and_recover_index()
                index_data = self._load_valid_index() or {"sets": {}, "question_ref_to_set": {}}
            return index_data

    def list_index_entries(
        self,
        *,
        include_deleted: bool = False,
        subject: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出排序後之 AI 練習題組索引摘要（依 created_at 降冪、set_id 升冪穩定排序）"""
        index_data = self._ensure_index_loaded()
        entries = list(index_data.get("sets", {}).values())
        subj_key = normalize_scope_token(subject) if subject and str(subject).strip() else ""
        ws_filter = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else None

        filtered: List[Dict[str, Any]] = []
        for entry in entries:
            if not include_deleted and self._is_soft_deleted(entry):
                continue
            if subj_key and normalize_scope_token(entry.get("subject")) != subj_key:
                continue
            if global_only and entry.get("workspace_id") is not None:
                continue
            if ws_filter is not None and entry.get("workspace_id") != ws_filter:
                continue
            filtered.append(copy.deepcopy(entry))

        filtered.sort(key=lambda x: str(x.get("set_id", "")))
        filtered.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
        return filtered

    def get_question_by_ref(self, question_ref: str) -> Optional[Dict[str, Any]]:
        """透過反查表 O(1) 定位並讀取單一 AI 生成題目"""
        ref = str(question_ref or "").strip()
        if not ref:
            return None
        index_data = self._ensure_index_loaded()
        sid = (index_data.get("question_ref_to_set") or {}).get(ref)
        if not sid:
            return None
        bundle = self.load_set(sid)
        if bundle is None:
            return None
        for q in bundle.get("questions") or []:
            if isinstance(q, dict) and q.get("question_ref") == ref:
                return copy.deepcopy(q)
        return None

    def list_existing_questions(
        self,
        *,
        subject: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出指定科目／Workspace 範圍內既有有效 AI 生成題目（供防重複查重使用）"""
        entries = self.list_index_entries(
            include_deleted=False,
            subject=subject,
            workspace_id=workspace_id,
            global_only=global_only,
        )
        all_qs: List[Dict[str, Any]] = []
        for entry in entries:
            bundle = self.load_set(entry["set_id"])
            if bundle is None:
                continue
            for q in bundle.get("questions") or []:
                if isinstance(q, dict):
                    all_qs.append(copy.deepcopy(q))
        return all_qs
