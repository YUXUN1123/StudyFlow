# src/data/conversation_repository.py
"""AI 學習助教對話管理儲存層（Phase 1A：JSON 主檔 + 可重建查詢索引）

設計原則：
1. threads/<conversation_id>.json 為唯一真實來源（Source of Truth）。
2. index.json 僅為衍生查詢索引（Derived Index），隨時可由 threads/*.json 完整重建。
3. 不宣稱雙 JSON 檔案間具備跨檔 ACID 原子交易；透過單檔原子替換（atomic replace）＋主檔優先寫入＋啟動一致性復原確保資料不遺失、索引可自癒。
4. 區分 JSON 格式損毀（CorruptJsonFileError）與檔案讀取／權限錯誤（PermissionError / OSError），絕不將暫時性 I/O 或權限錯誤誤判為檔案損毀。
5. 以程序內 _index_lock 保護 index.json 並行讀改寫，避免不同對話同時更新索引時遺失條目；暫存檔清理排除進行中之寫入與寬限期內新檔。
"""

import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from src.config import CONVERSATION_STORAGE_DIR
from src.data.conversation_models import (
    SCHEMA_VERSION,
    build_thread_bundle,
    validate_thread_integrity,
)

logger = logging.getLogger(__name__)

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class CorruptJsonFileError(ValueError):
    """JSON 語法損毀、編碼損毀或根結構非 dict 時拋出的專屬例外（與權限／I/O 錯誤分離）"""


class BaseConversationRepository(ABC):
    """對話持久化抽象介面（供 JSON / SQLite / PostgreSQL 實作抽換）"""

    @abstractmethod
    def save_thread(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並保存完整單對話主檔，並嘗試同步更新查詢索引"""

    @abstractmethod
    def load_thread(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """依 conversation_id 讀取完整單對話主檔"""

    @abstractmethod
    def thread_exists(self, conversation_id: str) -> bool:
        """檢查指定對話主檔是否存在"""

    @abstractmethod
    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """依 updated_at 降冪讀取對話索引摘要清單"""

    @abstractmethod
    def rebuild_index(self) -> Dict[str, Any]:
        """由所有對話主檔全量重建查詢索引"""

    @abstractmethod
    def verify_and_recover_index(self) -> Dict[str, Any]:
        """執行啟動一致性檢查、暫存檔清理、壞檔備份與索引自動補建"""


class JsonConversationRepository(BaseConversationRepository):
    """以本機 JSON 主檔為唯一權威來源、index.json 為衍生索引的儲存實作"""

    # 追蹤本程序內所有進行中的原子寫入暫存檔，避免清理函式誤刪仍在寫入中的檔案
    _ACTIVE_TMP_PATHS: Set[str] = set()
    _ACTIVE_TMP_LOCK = threading.Lock()

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self.storage_dir = os.path.abspath(storage_dir or CONVERSATION_STORAGE_DIR)
        self.threads_dir = os.path.join(self.storage_dir, "threads")
        self.index_file = os.path.join(self.storage_dir, "index.json")
        self._index_lock = threading.RLock()
        self._index_dirty = False
        self.last_recovery_report: Optional[Dict[str, Any]] = None

        self._ensure_dirs()
        if auto_recover:
            self.last_recovery_report = self.verify_and_recover_index()

    # ==================== 路徑與檔名安全 ====================

    def _ensure_dirs(self) -> None:
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.threads_dir, exist_ok=True)

    @classmethod
    def _is_valid_conversation_id(cls, conversation_id: str) -> bool:
        """統一的對話 ID 合法性檢查（禁止空值、前後空白、路徑穿越 '..' 與不安全字元）"""
        if not isinstance(conversation_id, str):
            return False
        if not conversation_id or conversation_id != conversation_id.strip():
            return False
        if ".." in conversation_id or "/" in conversation_id or "\\" in conversation_id:
            return False
        return bool(_SAFE_ID_PATTERN.match(conversation_id))

    @classmethod
    def _validate_conversation_id(cls, conversation_id: str) -> str:
        cid = (conversation_id or "").strip() if isinstance(conversation_id, str) else ""
        if not cls._is_valid_conversation_id(cid):
            raise ValueError(f"無效或不安全的 conversation_id：{conversation_id}")
        return cid

    def _thread_path(self, conversation_id: str) -> str:
        cid = self._validate_conversation_id(conversation_id)
        return os.path.join(self.threads_dir, f"{cid}.json")

    @staticmethod
    def _is_soft_deleted(entry: Dict[str, Any]) -> bool:
        """統一軟刪除判斷：status 為 deleted 或 deleted_at 非空皆視為已軟刪除"""
        if not isinstance(entry, dict):
            return False
        return entry.get("status") == "deleted" or bool(str(entry.get("deleted_at") or "").strip())

    # ==================== 單檔原子寫入、備份與清理 ====================

    def _atomic_write_json(self, target_path: str, payload: Dict[str, Any]) -> None:
        """同目錄暫存檔寫入 + flush + fsync + os.replace（禁止 NaN/Infinity，寫入期間註冊保護）"""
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
        """將已確認格式或結構損毀的檔案隔離備份為 <file_path>.corrupt.<timestamp>"""
        if not file_path or not os.path.exists(file_path):
            return None
        ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
        backup_path = f"{file_path}.corrupt.{ts}"
        try:
            shutil.move(file_path, backup_path)
            logger.error("偵測到損毀 JSON 檔案，已備份至：%s", backup_path)
            return backup_path
        except Exception as exc:
            logger.error("備份損毀檔案失敗 (%s): %s", file_path, exc)
            return None

    def cleanup_temp_files(self, min_age_seconds: float = 0.0) -> List[str]:
        """清理 storage_dir 與 threads_dir 中殘留的 .*.tmp.* 暫存檔

        保護機制：
        1. 絕不刪除註冊於 _ACTIVE_TMP_PATHS 中仍在寫入的暫存檔。
        2. 當 min_age_seconds > 0 時，跳過修改時間在寬限期內的新檔。
        3. 若檔案遭鎖定（OSError/PermissionError），安全跳過不中斷流程。
        """
        self._ensure_dirs()
        cleaned: List[str] = []
        now_ts = time.time()

        for directory in (self.storage_dir, self.threads_dir):
            if not os.path.isdir(directory):
                continue
            for name in os.listdir(directory):
                if not (name.startswith(".") and ".tmp." in name):
                    continue
                full_path = os.path.abspath(os.path.join(directory, name))
                with self._ACTIVE_TMP_LOCK:
                    if full_path in self._ACTIVE_TMP_PATHS:
                        continue
                if not os.path.isfile(full_path):
                    continue
                if min_age_seconds > 0:
                    try:
                        age = now_ts - os.path.getmtime(full_path)
                        if age < min_age_seconds:
                            continue
                    except OSError:
                        continue
                try:
                    os.remove(full_path)
                    cleaned.append(full_path)
                except OSError as exc:
                    logger.warning("清理殘留暫存檔失敗 (%s): %s", full_path, exc)
        return cleaned

    # ==================== 索引條目衍生與讀取 ====================

    @staticmethod
    def _extract_index_entry(bundle: Dict[str, Any]) -> Dict[str, Any]:
        """由權威對話主檔推導出輕量 index.json 條目"""
        conv = bundle["conversation"]
        conv_id = conv["conversation_id"]
        classifications = bundle.get("classifications") or []

        conv_cls = next(
            (
                c
                for c in classifications
                if isinstance(c, dict)
                and c.get("target_type") == "conversation"
                and c.get("target_id") == conv_id
            ),
            None,
        )

        cls_summary = {
            "subject": conv_cls.get("subject", "") if conv_cls else "",
            "subject_key": conv_cls.get("subject_key", "") if conv_cls else "",
            "unit": conv_cls.get("unit", "") if conv_cls else "",
            "concept": conv_cls.get("concept", "") if conv_cls else "",
            "extra_labels": list(conv_cls.get("extra_labels") or []) if conv_cls else [],
            "source": conv_cls.get("source", "unclassified") if conv_cls else "unclassified",
            "is_user_modified": bool(conv_cls.get("is_user_modified", False)) if conv_cls else False,
        }

        return {
            "conversation_id": conv_id,
            "workspace_id": conv.get("workspace_id"),
            "title": conv.get("title", "未命名對話"),
            "title_source": conv.get("title_source", "auto_rule"),
            "summary": conv.get("summary", ""),
            "status": conv.get("status", "active"),
            "subject_hint": conv.get("subject_hint", ""),
            "default_mode": conv.get("default_mode", "hybrid_tutor"),
            "message_count": conv.get("message_count", 0),
            "last_message_preview": conv.get("last_message_preview", ""),
            "created_at": conv.get("created_at", ""),
            "updated_at": conv.get("updated_at", ""),
            "archived_at": conv.get("archived_at"),
            "deleted_at": conv.get("deleted_at"),
            "classification": cls_summary,
        }

    def _read_raw_json(self, path: str) -> Optional[Dict[str, Any]]:
        """讀取 JSON 檔並區分三種狀態：
        - 檔案不存在：回傳 None
        - JSON 語法／編碼錯誤或根節點非 dict：拋出 CorruptJsonFileError
        - 權限不足或系統 I/O 錯誤（PermissionError / OSError）：原樣拋出，絕不誤判為資料損毀
        """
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
            raise CorruptJsonFileError(f"JSON 格式或編碼損毀 ({path}): {exc}") from exc

        if not isinstance(data, dict):
            raise CorruptJsonFileError(f"JSON 根結構非物件 dict ({path})")
        return data

    def _load_valid_index(self) -> Optional[Dict[str, Any]]:
        """讀取並檢查 index.json 結構：不存在回傳 None；格式損毀拋 CorruptJsonFileError；I/O 錯誤原樣拋出"""
        raw = self._read_raw_json(self.index_file)
        if raw is None:
            return None
        convs = raw.get("conversations")
        if not isinstance(convs, dict):
            raise CorruptJsonFileError(f"index.json 缺少有效的 conversations 字典 ({self.index_file})")
        return raw

    def _write_index_data(self, conversations_map: Dict[str, Dict[str, Any]]) -> None:
        with self._index_lock:
            payload = {
                "schema_version": SCHEMA_VERSION,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "conversations": conversations_map,
            }
            self._atomic_write_json(self.index_file, payload)
            self._index_dirty = False

    def _upsert_index_entry(self, entry: Dict[str, Any]) -> None:
        """在 _index_lock 保護下執行 index.json 讀改寫，避免不同對話並行更新索引時遺失條目"""
        with self._index_lock:
            try:
                index_data = self._load_valid_index()
            except CorruptJsonFileError:
                self._backup_corrupt_file(self.index_file)
                index_data = None

            if index_data is None:
                conversations_map: Dict[str, Dict[str, Any]] = {}
            else:
                conversations_map = dict(index_data.get("conversations", {}))

            conversations_map[entry["conversation_id"]] = entry
            self._write_index_data(conversations_map)

    # ==================== 主檔讀寫介面 ====================

    def save_thread(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """驗證並原子寫入主檔 threads/<id>.json，再嘗試於 _index_lock 保護下同步更新衍生索引

        - 若驗證失敗，直接拋出 ValueError，不寫入磁碟。
        - 若主檔寫入成功但 index.json 寫入失敗，保留已成功落盤的主檔、標記 _index_dirty=True，不刪除主檔。
        """
        if not isinstance(bundle, dict) or not isinstance(bundle.get("conversation"), dict):
            raise ValueError("Thread bundle 缺少有效的 conversation 結構")

        sanitized = build_thread_bundle(
            conversation=bundle["conversation"],
            messages=bundle.get("messages"),
            sources=bundle.get("sources"),
            classifications=bundle.get("classifications"),
            requests=bundle.get("requests"),
        )
        integrity = validate_thread_integrity(sanitized)
        if not integrity["valid"]:
            raise ValueError(f"對話主檔資料完整性驗證失敗：{'；'.join(integrity['errors'])}")

        conv_id = self._validate_conversation_id(sanitized["conversation"]["conversation_id"])
        thread_path = self._thread_path(conv_id)

        # Step 1: 優先原子寫入唯一真實來源（主檔）
        self._atomic_write_json(thread_path, sanitized)

        # Step 2: 嘗試更新衍生查詢索引（失敗時保留主檔並標記待復原）
        entry = self._extract_index_entry(sanitized)
        try:
            self._upsert_index_entry(entry)
            return {
                "saved": True,
                "conversation_id": conv_id,
                "index_updated": True,
                "index_error": None,
            }
        except Exception as exc:
            self._index_dirty = True
            logger.error("主檔已保存但更新 index.json 失敗 (%s): %s", conv_id, exc)
            return {
                "saved": True,
                "conversation_id": conv_id,
                "index_updated": False,
                "index_error": str(exc),
            }

    def load_thread(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """直接從唯一真實來源 threads/<id>.json 讀取完整對話資料

        - 檔案不存在或 ID 不合法：回傳 None
        - JSON 格式／結構損毀：隔離備份並回傳 None
        - 權限／I/O 讀取錯誤：原樣拋出 PermissionError / OSError，絕不誤當成損毀備份
        """
        try:
            thread_path = self._thread_path(conversation_id)
        except ValueError:
            return None

        if not os.path.exists(thread_path):
            return None

        try:
            raw = self._read_raw_json(thread_path)
        except CorruptJsonFileError as exc:
            logger.error("對話主檔 JSON 損毀 (%s): %s", conversation_id, exc)
            self._backup_corrupt_file(thread_path)
            return None

        if raw is None:
            return None
        if not isinstance(raw.get("conversation"), dict):
            self._backup_corrupt_file(thread_path)
            return None

        integrity = validate_thread_integrity(raw)
        if not integrity["valid"]:
            logger.error("對話主檔結構異常 (%s): %s", conversation_id, integrity["errors"])
            self._backup_corrupt_file(thread_path)
            return None
        if integrity["warnings"]:
            logger.warning("對話主檔完整性提醒 (%s): %s", conversation_id, integrity["warnings"])

        return raw

    def thread_exists(self, conversation_id: str) -> bool:
        try:
            return os.path.isfile(self._thread_path(conversation_id))
        except ValueError:
            return False

    def list_thread_ids(self) -> List[str]:
        """掃描 threads/ 目錄下所有合法對話主檔 ID（與 _validate_conversation_id 共用同一驗證規則）"""
        self._ensure_dirs()
        ids: List[str] = []
        for name in sorted(os.listdir(self.threads_dir)):
            if name.startswith(".") or not name.endswith(".json"):
                continue
            cid = name[:-5]
            if self._is_valid_conversation_id(cid):
                ids.append(cid)
        return ids

    # ==================== 索引重建與啟動一致性復原 ====================

    def rebuild_index(self) -> Dict[str, Any]:
        """掃描 threads/*.json 全量重建 index.json

        - 格式或結構損毀主檔：隔離備份為 .corrupt.<ts> 並略過
        - 權限或系統 I/O 無法讀取之主檔：不備份、不刪除，記錄於 unreadable_files 並標記 _index_dirty
        """
        with self._index_lock:
            self._ensure_dirs()
            conversations_map: Dict[str, Dict[str, Any]] = {}
            corrupt_files: List[str] = []
            unreadable_files: List[str] = []

            for cid in self.list_thread_ids():
                path = self._thread_path(cid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptJsonFileError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("讀取對話主檔發生 I/O 或權限錯誤（非損毀，保留原檔）(%s): %s", path, exc)
                    unreadable_files.append(path)
                    continue

                if raw is None:
                    continue
                if not isinstance(raw.get("conversation"), dict):
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue

                integrity = validate_thread_integrity(raw)
                if not integrity["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        corrupt_files.append(bkp)
                    continue

                entry = self._extract_index_entry(raw)
                conversations_map[entry["conversation_id"]] = entry

            self._write_index_data(conversations_map)
            if unreadable_files:
                self._index_dirty = True

            return {
                "indexed_count": len(conversations_map),
                "corrupt_files": corrupt_files,
                "unreadable_files": unreadable_files,
            }

    def verify_and_recover_index(self, temp_min_age_seconds: float = 0.0) -> Dict[str, Any]:
        """啟動一致性檢查與中斷復原：

        1. 安全清理殘留暫存檔（排除進行中寫入與寬限期內新檔）。
        2. 若 index.json 缺失或格式損毀，備份壞檔並全量重建（若 index.json 權限錯誤則原樣拋出）。
        3. 逐一核對 threads/*.json 與 index.json：
           - 補建孤兒主檔（主檔存在但索引缺失）
           - 刷新落後索引（主檔內容與索引摘要不同）
           - 移除幽靈索引（索引存在但主檔缺失）
           - 隔離備份損毀主檔並移出索引
           - 權限／I/O 錯誤主檔保留原檔不誤刪，記錄於 unreadable_files
        """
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
            except CorruptJsonFileError:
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

            conversations_map: Dict[str, Dict[str, Any]] = dict(index_data.get("conversations", {}))
            thread_ids = set(self.list_thread_ids())
            changed = False

            # 1. 移除幽靈索引（index.json 有紀錄但主檔已不存在）
            for indexed_cid in list(conversations_map.keys()):
                if indexed_cid not in thread_ids:
                    del conversations_map[indexed_cid]
                    report["removed_ghosts"].append(indexed_cid)
                    changed = True

            # 2. 掃描每個主檔，比對孤兒、落後、損毀與權限錯誤
            for cid in sorted(thread_ids):
                path = self._thread_path(cid)
                try:
                    raw = self._read_raw_json(path)
                except CorruptJsonFileError:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if cid in conversations_map:
                        del conversations_map[cid]
                        changed = True
                    continue
                except (PermissionError, OSError) as exc:
                    logger.error("一致性檢查讀取主檔失敗（權限／I/O 錯誤，保留原檔）(%s): %s", path, exc)
                    report["unreadable_files"].append(path)
                    continue

                if raw is None:
                    continue
                if not isinstance(raw.get("conversation"), dict):
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if cid in conversations_map:
                        del conversations_map[cid]
                        changed = True
                    continue

                integrity = validate_thread_integrity(raw)
                if not integrity["valid"]:
                    bkp = self._backup_corrupt_file(path)
                    if bkp:
                        report["corrupt_files"].append(bkp)
                    if cid in conversations_map:
                        del conversations_map[cid]
                        changed = True
                    continue

                expected_entry = self._extract_index_entry(raw)
                existing_entry = conversations_map.get(cid)
                if existing_entry is None:
                    conversations_map[cid] = expected_entry
                    report["recovered_added"].append(cid)
                    changed = True
                elif existing_entry != expected_entry:
                    conversations_map[cid] = expected_entry
                    report["recovered_updated"].append(cid)
                    changed = True

            if changed or self._index_dirty:
                self._write_index_data(conversations_map)
            if report["unreadable_files"]:
                self._index_dirty = True

            report["total_indexed"] = len(conversations_map)
            return report

    def list_index_entries(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        """依 updated_at 降冪回傳索引摘要；統一使用 _is_soft_deleted() 過濾軟刪除項目"""
        with self._index_lock:
            if self._index_dirty or not os.path.exists(self.index_file):
                self.last_recovery_report = self.verify_and_recover_index()

            try:
                index_data = self._load_valid_index()
            except CorruptJsonFileError:
                index_data = None

            if index_data is None:
                self.last_recovery_report = self.verify_and_recover_index()
                index_data = self._load_valid_index() or {"conversations": {}}

            entries = list(index_data.get("conversations", {}).values())
            if not include_deleted:
                entries = [e for e in entries if not self._is_soft_deleted(e)]

            entries.sort(
                key=lambda x: (x.get("updated_at", ""), x.get("conversation_id", "")),
                reverse=True,
            )
            return entries
