# src/data/study_plan_repository.py
"""StudyFlow — 個人化讀書計畫本機 JSON Repository（Phase A Step 4）

沿用專案既有 Repository 規範：
- 主檔：plans/<plan_id>.json（唯一真實來源）
- 索引：index.json（加速清單查詢與自動復原重建）
- 單檔原子寫入（.tmp + flush + fsync + os.replace）
- 損毀 JSON 自動隔離備份（含時間戳與隨機後綴），I/O 權限錯誤原樣拋出不毀損原檔
- 執行緒安全鎖保護併發寫入
"""

import copy
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.config import STUDY_PLANS_DIR
from src.data.study_plan_models import (
    STUDY_PLAN_SCHEMA_VERSION,
    build_study_plan_bundle,
    utc_now_iso,
    validate_study_plan_bundle,
)

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_WIN_TRANSIENT_REPLACE_ERRNOS = frozenset({5, 32})
_REPLACE_MAX_RETRIES = 6
_REPLACE_BACKOFF_BASE = 0.03

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_INDEX_LOCKS: Dict[str, threading.RLock] = {}
_PATH_PLAN_LOCKS: Dict[str, threading.RLock] = {}


def _get_shared_index_lock(storage_dir: str) -> threading.RLock:
    key = os.path.normcase(os.path.abspath(storage_dir))
    with _PATH_LOCKS_GUARD:
        lk = _PATH_INDEX_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _PATH_INDEX_LOCKS[key] = lk
        return lk


def _get_shared_plan_lock(storage_dir: str, plan_id: str) -> threading.RLock:
    key = f"{os.path.normcase(os.path.abspath(storage_dir))}::{plan_id}"
    with _PATH_LOCKS_GUARD:
        lk = _PATH_PLAN_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _PATH_PLAN_LOCKS[key] = lk
        return lk


class CorruptStudyPlanJsonError(ValueError):
    """讀書計畫 JSON 檔案損毀或結構異常"""


class DuplicateStudyPlanIdError(ValueError):
    """重複建立相同的 plan_id"""


class JsonStudyPlanRepository:
    """本機 JSON 讀書計畫儲存庫（支援測試暫存目錄注入與啟動自動一致性檢查）"""

    def __init__(
        self,
        *,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or STUDY_PLANS_DIR)
        self.plans_dir = os.path.join(self.storage_dir, "plans")
        self.index_file = os.path.join(self.storage_dir, "index.json")
        self._index_lock = _get_shared_index_lock(self.storage_dir)
        os.makedirs(self.plans_dir, exist_ok=True)
        if auto_recover:
            self.verify_and_recover_index()

    def _get_plan_lock(self, plan_id: str) -> threading.RLock:
        return _get_shared_plan_lock(self.storage_dir, plan_id)

    @staticmethod
    def _validate_plan_id(plan_id: Any) -> str:
        pid = str(plan_id or "").strip()
        if not pid or not _SAFE_ID_RE.match(pid):
            raise ValueError(f"無效的 plan_id：{plan_id!r}")
        return pid

    def _plan_path(self, plan_id: str) -> str:
        pid = self._validate_plan_id(plan_id)
        return os.path.join(self.plans_dir, f"{pid}.json")

    def _atomic_write_json(self, target_path: str, payload: Dict[str, Any]) -> None:
        parent = os.path.dirname(target_path)
        os.makedirs(parent, exist_ok=True)
        base = os.path.basename(target_path)
        tmp_path = os.path.join(parent, f".{base}.tmp.{os.getpid()}.{uuid.uuid4().hex[:10]}")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            for attempt in range(_REPLACE_MAX_RETRIES):
                try:
                    os.replace(tmp_path, target_path)
                    return
                except PermissionError as exc:
                    winerr = getattr(exc, "winerror", None)
                    if attempt + 1 < _REPLACE_MAX_RETRIES and (winerr in _WIN_TRANSIENT_REPLACE_ERRNOS or winerr is None):
                        time.sleep(_REPLACE_BACKOFF_BASE * (2 ** attempt))
                        continue
                    raise
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def _backup_corrupt_file(self, path: str) -> Optional[str]:
        if not path or not os.path.exists(path):
            return None
        ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
        bkp = f"{path}.corrupt.{ts}.{uuid.uuid4().hex[:6]}"
        try:
            shutil.move(path, bkp)
            logger.error("偵測到損毀 StudyPlan JSON 檔案，已備份至：%s", bkp)
            return bkp
        except Exception as exc:
            logger.error("備份損毀 StudyPlan 檔案失敗 (%s): %s", path, exc)
            return None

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
            raise CorruptStudyPlanJsonError(f"StudyPlan JSON 損毀 ({path}): {exc}") from exc
        if not isinstance(data, dict):
            raise CorruptStudyPlanJsonError(f"StudyPlan JSON 根結構非 dict ({path})")
        return data

    @staticmethod
    def _extract_index_entry(bundle: Dict[str, Any]) -> Dict[str, Any]:
        p = bundle["plan"]
        tasks = bundle.get("tasks") or []
        completed_cnt = sum(1 for t in tasks if t.get("status") == "completed")
        pending_cnt = sum(1 for t in tasks if t.get("status") in ("pending", "delayed"))
        return {
            "plan_id": p["plan_id"],
            "title": p.get("title", ""),
            "workspace_id": p.get("workspace_id"),
            "workspace_name": p.get("workspace_name", ""),
            "subject": p.get("subject", ""),
            "start_date": p.get("start_date", ""),
            "exam_date": p.get("exam_date"),
            "target_end_date": p.get("target_end_date"),
            "daily_minutes": p.get("daily_minutes", 60),
            "status": p.get("status", "active"),
            "version": p.get("version", 1),
            "task_count": len(tasks),
            "completed_task_count": completed_cnt,
            "pending_task_count": pending_cnt,
            "created_at": p.get("created_at", ""),
            "updated_at": p.get("updated_at", ""),
            "deleted_at": p.get("deleted_at"),
        }

    def _write_index_map(self, plans_map: Dict[str, Dict[str, Any]]) -> None:
        with self._index_lock:
            payload = {
                "schema_version": STUDY_PLAN_SCHEMA_VERSION,
                "updated_at": utc_now_iso(),
                "plans": plans_map,
            }
            self._atomic_write_json(self.index_file, payload)

    def _load_valid_index(self) -> Optional[Dict[str, Any]]:
        raw = self._read_raw_json(self.index_file)
        if raw is None:
            return None
        if not isinstance(raw.get("plans"), dict):
            raise CorruptStudyPlanJsonError(f"StudyPlan index.json 缺少 plans 字典 ({self.index_file})")
        return raw

    def list_plan_ids(self) -> List[str]:
        if not os.path.isdir(self.plans_dir):
            return []
        ids: List[str] = []
        for fn in os.listdir(self.plans_dir):
            if fn.startswith(".") or not fn.endswith(".json"):
                continue
            pid = fn[:-5]
            if _SAFE_ID_RE.match(pid):
                ids.append(pid)
        return sorted(ids)

    def _prepare_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, dict) or not isinstance(bundle.get("plan"), dict):
            raise ValueError("StudyPlan bundle 缺少有效的 plan 欄位")
        sanitized = build_study_plan_bundle(
            bundle["plan"],
            tasks=bundle.get("tasks"),
            adjustment_history=bundle.get("adjustment_history"),
            daily_reviews=bundle.get("daily_reviews"),
        )
        check = validate_study_plan_bundle(sanitized)
        if not check["valid"]:
            raise ValueError(f"StudyPlan 資料完整性驗證失敗：{'；'.join(check['errors'])}")
        return sanitized

    def create_plan(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_bundle(bundle)
        pid = self._validate_plan_id(sanitized["plan"]["plan_id"])
        path = self._plan_path(pid)
        with self._get_plan_lock(pid):
            if os.path.exists(path):
                raise DuplicateStudyPlanIdError(f"plan_id 已存在：{pid}")
            self._atomic_write_json(path, sanitized)
        self._upsert_index(self._extract_index_entry(sanitized))
        return copy.deepcopy(sanitized)

    def save_plan(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        sanitized = self._prepare_bundle(bundle)
        pid = self._validate_plan_id(sanitized["plan"]["plan_id"])
        path = self._plan_path(pid)
        with self._get_plan_lock(pid):
            self._atomic_write_json(path, sanitized)
        self._upsert_index(self._extract_index_entry(sanitized))
        return copy.deepcopy(sanitized)

    def load_plan(self, plan_id: str) -> Optional[Dict[str, Any]]:
        try:
            pid = self._validate_plan_id(plan_id)
        except ValueError:
            return None
        path = self._plan_path(pid)
        with self._get_plan_lock(pid):
            if not os.path.exists(path):
                return None
            try:
                raw = self._read_raw_json(path)
            except CorruptStudyPlanJsonError:
                self._backup_corrupt_file(path)
                return None
            if raw is None:
                return None
            check = validate_study_plan_bundle(raw)
            if not check["valid"]:
                self._backup_corrupt_file(path)
                return None
            # 讀取舊版 v1/v2 主檔時於記憶體安全補齊新欄位（不覆寫歷史、不改動原檔）
            hydrated = build_study_plan_bundle(
                raw["plan"],
                tasks=raw.get("tasks"),
                adjustment_history=raw.get("adjustment_history"),
                daily_reviews=raw.get("daily_reviews"),
            )
            hydrated["schema_version"] = raw.get("schema_version", hydrated["schema_version"])
            return copy.deepcopy(hydrated)

    def _upsert_index(self, entry: Dict[str, Any]) -> None:
        with self._index_lock:
            try:
                idx = self._load_valid_index()
            except CorruptStudyPlanJsonError:
                self._backup_corrupt_file(self.index_file)
                idx = None
            plans_map = {} if idx is None else dict(idx.get("plans", {}))
            plans_map[entry["plan_id"]] = entry
            self._write_index_map(plans_map)

    def verify_and_recover_index(self) -> Dict[str, Any]:
        report = {"rebuilt": False, "corrupt_files": [], "total_indexed": 0}
        with self._index_lock:
            plans_map: Dict[str, Dict[str, Any]] = {}
            for pid in self.list_plan_ids():
                path = self._plan_path(pid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptStudyPlanJsonError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    continue
                except (PermissionError, OSError):
                    continue
                if raw is None:
                    continue
                if not validate_study_plan_bundle(raw)["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    continue
                plans_map[pid] = self._extract_index_entry(raw)
            existing_plans: Optional[Dict[str, Any]] = None
            try:
                existing_idx = self._load_valid_index()
                if isinstance(existing_idx, dict) and isinstance(existing_idx.get("plans"), dict):
                    existing_plans = existing_idx["plans"]
            except CorruptStudyPlanJsonError:
                self._backup_corrupt_file(self.index_file)
                existing_plans = None

            if existing_plans is None and not plans_map and not os.path.exists(self.index_file):
                report["rebuilt"] = False
                report["total_indexed"] = 0
                return report

            if existing_plans is not None and existing_plans == plans_map:
                report["rebuilt"] = False
                report["total_indexed"] = len(plans_map)
                return report

            self._write_index_map(plans_map)
            report["rebuilt"] = True
            report["total_indexed"] = len(plans_map)
        return report

    def list_index_entries(
        self,
        *,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        subject: Optional[str] = None,
        include_deleted: bool = False,
        include_archived: bool = False,
    ) -> List[Dict[str, Any]]:
        ws_filter = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else None
        subj_filter = str(subject or "").strip()

        with self._index_lock:
            try:
                idx = self._load_valid_index()
            except CorruptStudyPlanJsonError:
                self._backup_corrupt_file(self.index_file)
                self.verify_and_recover_index()
                idx = self._load_valid_index()
            plans_map = dict((idx or {}).get("plans", {}))

        results: List[Dict[str, Any]] = []
        for entry in plans_map.values():
            st = entry.get("status", "active")
            if not include_deleted and (st == "deleted" or entry.get("deleted_at")):
                continue
            if not include_archived and st == "archived":
                continue
            ew = entry.get("workspace_id")
            if global_only and ew is not None:
                continue
            if ws_filter is not None and ew != ws_filter:
                continue
            if subj_filter and str(entry.get("subject") or "").strip() != subj_filter:
                continue
            results.append(copy.deepcopy(entry))

        results.sort(key=lambda x: str(x.get("plan_id", "")))
        results.sort(key=lambda x: str(x.get("updated_at") or x.get("created_at") or ""), reverse=True)
        return results
