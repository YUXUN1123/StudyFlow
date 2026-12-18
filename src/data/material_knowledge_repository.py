# src/data/material_knowledge_repository.py
"""StudyFlow 共用 AI 深度教材理解核心 — MaterialKnowledgePack 持久化與五維隔離快取儲存層（Phase 2）

遵循既有 StudyFlow JSON Repository 規範：
1. packs/<pack_id>.json 為唯一真實來源（Source of Truth）。
2. index.json 為衍生查詢索引（Derived Index），可由 packs/*.json 完整重建。
3. 採單檔原子寫入（.tmp + flush + fsync + os.replace）與損毀檔案自動備份復原。
4. 嚴格執行 workspace_id + owner_user_id 隔離查詢，絕不跨 Workspace 或跨使用者共享快取。
"""

import copy
import json
import logging
import os
import shutil
import threading
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from src.config import KNOWLEDGE_PACKS_DIR
from src.data.material_knowledge_models import (
    MKP_SCHEMA_VERSION,
    build_material_knowledge_pack,
    validate_material_knowledge_pack,
)
from src.data.study_note_models import is_valid_safe_id

logger = logging.getLogger(__name__)


class CorruptKnowledgePackJsonError(ValueError):
    """MKP JSON 格式或結構損毀時拋出的專屬例外"""


class BaseMaterialKnowledgeRepository(ABC):
    """MaterialKnowledgePack 持久化抽象介面"""

    @abstractmethod
    def save_pack(self, pack: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並原子寫入 MKP 主檔，同時更新衍生索引"""

    @abstractmethod
    def load_pack(self, pack_id: str) -> Optional[Dict[str, Any]]:
        """依 pack_id 讀取完整 MKP"""

    @abstractmethod
    def find_by_cache_key(
        self,
        composite_cache_key: str,
        *,
        workspace_id: Optional[str],
        owner_user_id: str,
    ) -> Optional[Dict[str, Any]]:
        """嚴格依 composite_cache_key + workspace_id + owner_user_id 查詢快取命中"""

    @abstractmethod
    def list_index_entries(
        self,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        enforce_workspace: bool = False,
    ) -> List[Dict[str, Any]]:
        """查詢隔離範圍內的 MKP 索引摘要"""

    @abstractmethod
    def delete_pack(self, pack_id: str) -> bool:
        """刪除指定 MKP（主要供快取清理或測試使用）"""


class JsonMaterialKnowledgeRepository(BaseMaterialKnowledgeRepository):
    """本機 JSON 原子寫入實作"""

    _ACTIVE_TMP_PATHS: Set[str] = set()
    _ACTIVE_TMP_LOCK = threading.Lock()

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or KNOWLEDGE_PACKS_DIR)
        self.packs_dir = os.path.join(self.storage_dir, "packs")
        self.index_file = os.path.join(self.storage_dir, "index.json")
        self._lock = threading.RLock()
        self._ensure_dirs()
        if auto_recover:
            self.verify_and_recover_index()

    def _ensure_dirs(self) -> None:
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.packs_dir, exist_ok=True)

    @staticmethod
    def _validate_pack_id(pack_id: str) -> str:
        pid = str(pack_id or "").strip()
        if not is_valid_safe_id(pid):
            raise ValueError(f"無效或不安全的 pack_id：{pack_id!r}")
        return pid

    def _pack_path(self, pack_id: str) -> str:
        return os.path.join(self.packs_dir, f"{self._validate_pack_id(pack_id)}.json")

    def _atomic_write_json(self, target_path: str, payload: Dict[str, Any]) -> None:
        parent = os.path.dirname(target_path)
        os.makedirs(parent, exist_ok=True)
        tmp_path = f"{target_path}.{uuid.uuid4().hex[:8]}.tmp"
        with self._ACTIVE_TMP_LOCK:
            self._ACTIVE_TMP_PATHS.add(tmp_path)
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target_path)
        finally:
            with self._ACTIVE_TMP_LOCK:
                self._ACTIVE_TMP_PATHS.discard(tmp_path)
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def _backup_corrupt_file(path: str) -> Optional[str]:
        if not os.path.exists(path):
            return None
        ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
        backup = f"{path}.corrupt.{ts}"
        try:
            shutil.move(path, backup)
            return backup
        except OSError:
            return None

    @staticmethod
    def _read_json_strict(path: str) -> Dict[str, Any]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise CorruptKnowledgePackJsonError(f"JSON 損毀 ({path}): {e}") from e
        if not isinstance(data, dict):
            raise CorruptKnowledgePackJsonError(f"JSON 根節點非 dict ({path})")
        return data

    @staticmethod
    def _extract_index_entry(pack: Dict[str, Any]) -> Dict[str, Any]:
        gen = pack.get("generation") or {}
        ck = pack.get("cache_keys") or {}
        dm = pack.get("document_meta") or {}
        qr = pack.get("quality_report") or {}
        return {
            "pack_id": pack["pack_id"],
            "workspace_id": pack.get("workspace_id"),
            "owner_user_id": pack.get("owner_user_id") or "local_default",
            "subject_id": pack.get("subject_id"),
            "subject_name": pack.get("subject_name") or "",
            "material_ids": list(pack.get("material_ids") or []),
            "title": dm.get("title") or "",
            "composite_cache_key": ck.get("composite_cache_key") or "",
            "parser_version": ck.get("parser_version") or "",
            "provider": gen.get("provider") or "",
            "model": gen.get("model") or "",
            "mode": gen.get("mode") or "",
            "status": gen.get("status") or "",
            "quality_status": qr.get("status") or "",
            "updated_at": gen.get("updated_at") or "",
        }

    def _load_index(self) -> Dict[str, Any]:
        if not os.path.exists(self.index_file):
            return self.rebuild_index()
        try:
            idx = self._read_json_strict(self.index_file)
            if not isinstance(idx.get("items"), dict):
                raise CorruptKnowledgePackJsonError("index.json 缺少 items dict")
            return idx
        except CorruptKnowledgePackJsonError:
            self._backup_corrupt_file(self.index_file)
            return self.rebuild_index()

    def verify_and_recover_index(self) -> Dict[str, Any]:
        with self._lock:
            self._ensure_dirs()
            # 清理殘留 .tmp 檔
            for root_dir in (self.storage_dir, self.packs_dir):
                try:
                    for fname in os.listdir(root_dir):
                        if fname.endswith(".tmp"):
                            fpath = os.path.join(root_dir, fname)
                            with self._ACTIVE_TMP_LOCK:
                                if fpath in self._ACTIVE_TMP_PATHS:
                                    continue
                            try:
                                os.remove(fpath)
                            except OSError:
                                pass
                except OSError:
                    pass
            idx = self.rebuild_index()
            return {"count": len(idx.get("items") or {})}

    def rebuild_index(self) -> Dict[str, Any]:
        with self._lock:
            self._ensure_dirs()
            items: Dict[str, Any] = {}
            for fname in sorted(os.listdir(self.packs_dir)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(self.packs_dir, fname)
                try:
                    raw = self._read_json_strict(fpath)
                    errs = validate_material_knowledge_pack(raw)
                    if errs:
                        raise CorruptKnowledgePackJsonError("; ".join(errs))
                    entry = self._extract_index_entry(raw)
                    items[entry["pack_id"]] = entry
                except CorruptKnowledgePackJsonError:
                    self._backup_corrupt_file(fpath)
            index_payload = {
                "schema_version": MKP_SCHEMA_VERSION,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "items": items,
            }
            self._atomic_write_json(self.index_file, index_payload)
            return index_payload

    def save_pack(self, pack: Dict[str, Any]) -> Dict[str, Any]:
        normalized = build_material_knowledge_pack(pack)
        errs = validate_material_knowledge_pack(normalized)
        if errs:
            raise ValueError("MaterialKnowledgePack 驗證失敗：" + "; ".join(errs))
        with self._lock:
            self._ensure_dirs()
            path = self._pack_path(normalized["pack_id"])
            self._atomic_write_json(path, normalized)
            idx = self._load_index()
            idx["items"][normalized["pack_id"]] = self._extract_index_entry(normalized)
            idx["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            self._atomic_write_json(self.index_file, idx)
        return copy.deepcopy(normalized)

    def load_pack(self, pack_id: str) -> Optional[Dict[str, Any]]:
        try:
            path = self._pack_path(pack_id)
        except ValueError:
            return None
        with self._lock:
            if not os.path.exists(path):
                return None
            try:
                raw = self._read_json_strict(path)
                return copy.deepcopy(raw)
            except CorruptKnowledgePackJsonError:
                self._backup_corrupt_file(path)
                return None

    def find_by_cache_key(
        self,
        composite_cache_key: str,
        *,
        workspace_id: Optional[str],
        owner_user_id: str,
    ) -> Optional[Dict[str, Any]]:
        target_key = str(composite_cache_key or "").strip()
        if not target_key:
            return None
        norm_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None
        norm_owner = str(owner_user_id or "").strip() or "local_default"

        with self._lock:
            idx = self._load_index()
            candidates = [
                entry for entry in (idx.get("items") or {}).values()
                if entry.get("composite_cache_key") == target_key
                and entry.get("workspace_id") == norm_ws
                and (entry.get("owner_user_id") or "local_default") == norm_owner
            ]
            candidates.sort(key=lambda e: (e.get("updated_at") or "", e.get("pack_id") or ""), reverse=True)
            for entry in candidates:
                pack = self.load_pack(entry["pack_id"])
                if pack is None:
                    continue
                # 二次主檔權威隔離確認（絕不依賴索引單一判斷）
                if (
                    pack.get("workspace_id") == norm_ws
                    and (pack.get("owner_user_id") or "local_default") == norm_owner
                    and (pack.get("cache_keys") or {}).get("composite_cache_key") == target_key
                ):
                    return pack
        return None

    def list_index_entries(
        self,
        *,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        enforce_workspace: bool = False,
    ) -> List[Dict[str, Any]]:
        norm_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None
        norm_owner = str(owner_user_id).strip() if owner_user_id is not None and str(owner_user_id).strip() else None
        with self._lock:
            idx = self._load_index()
            out = []
            for entry in (idx.get("items") or {}).values():
                if enforce_workspace and entry.get("workspace_id") != norm_ws:
                    continue
                if norm_owner is not None and (entry.get("owner_user_id") or "local_default") != norm_owner:
                    continue
                out.append(copy.deepcopy(entry))
            out.sort(key=lambda e: (e.get("updated_at") or "", e.get("pack_id") or ""), reverse=True)
            return out

    def delete_pack(self, pack_id: str) -> bool:
        try:
            path = self._pack_path(pack_id)
        except ValueError:
            return False
        with self._lock:
            existed = os.path.exists(path)
            if existed:
                try:
                    os.remove(path)
                except OSError:
                    pass
            idx = self._load_index()
            if pack_id in idx.get("items", {}):
                del idx["items"][pack_id]
                self._atomic_write_json(self.index_file, idx)
                existed = True
            return existed
