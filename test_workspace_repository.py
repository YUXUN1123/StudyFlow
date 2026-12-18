# test_workspace_repository.py
"""StudyFlow Phase 1F-1 測試：Workspace Models 與 JsonWorkspaceRepository"""

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.conversation_models import (
    build_conversation,
    is_valid_workspace_id as conv_is_valid_workspace_id,
    validate_conversation,
)
from src.data.workspace_models import (
    MAX_WORKSPACE_DESCRIPTION_LENGTH,
    MAX_WORKSPACE_NAME_LENGTH,
    build_workspace,
    build_workspace_bundle,
    is_valid_workspace_id,
    validate_workspace,
    validate_workspace_bundle,
)
from src.data.workspace_repository import (
    DEFAULT_WORKSPACE_STORAGE_DIR,
    DuplicateWorkspaceIdError,
    JsonWorkspaceRepository,
)


class TestWorkspaceRepository(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_ws_repo_")
        self.storage_dir = os.path.join(self.temp_dir, "workspaces")
        self.repo = JsonWorkspaceRepository(storage_dir=self.storage_dir, auto_recover=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_bundle(
        self,
        workspace_id: str,
        name: str = "統計學複習",
        sort_order: int = 0,
        status: str = "active",
        updated_at: str = "2026-12-13T01:00:00.000000Z",
        archived_at=None,
        deleted_at=None,
    ):
        return build_workspace_bundle({
            "workspace_id": workspace_id,
            "name": name,
            "description": "學習資料夾測試",
            "sort_order": sort_order,
            "status": status,
            "created_at": updated_at,
            "updated_at": updated_at,
            "archived_at": archived_at,
            "deleted_at": deleted_at,
        })

    def test_01_model_validation_rules_and_strict_types(self):
        """測試 1: Workspace 模型驗證（空名稱、超長、子資料夾禁用、bool 防護、狀態時間戳一致與路徑安全）"""
        valid_ws = build_workspace({"workspace_id": "ws-ok-1", "name": "  統計學  "})
        self.assertEqual(valid_ws["name"], "統計學")
        self.assertEqual(validate_workspace(valid_ws), [])

        # 空名稱與純空白名稱
        self.assertTrue(validate_workspace(build_workspace({"workspace_id": "ws-1", "name": ""})))
        self.assertTrue(validate_workspace(build_workspace({"workspace_id": "ws-1", "name": "   "})))

        # 名稱與說明超長
        self.assertTrue(
            validate_workspace(
                build_workspace({"workspace_id": "ws-1", "name": "A" * (MAX_WORKSPACE_NAME_LENGTH + 1)})
            )
        )
        self.assertTrue(
            validate_workspace(
                build_workspace({
                    "workspace_id": "ws-1",
                    "name": "合法名稱",
                    "description": "B" * (MAX_WORKSPACE_DESCRIPTION_LENGTH + 1),
                })
            )
        )

        # 第一版禁止子資料夾
        sub_ws = build_workspace({
            "workspace_id": "ws-child",
            "name": "子資料夾",
            "parent_workspace_id": "ws-parent",
        })
        self.assertTrue(any("子資料夾" in e for e in validate_workspace(sub_ws)))

        # 拒絕 bool 被當成 int
        bool_ws = build_workspace({"workspace_id": "ws-bool", "name": "測試", "sort_order": True})
        self.assertTrue(any("sort_order" in e for e in validate_workspace(bool_ws)))

        # 狀態與時間戳一致性
        bad_del = build_workspace({"workspace_id": "ws-d", "name": "已刪缺時間", "status": "deleted"})
        self.assertTrue(any("deleted_at" in e for e in validate_workspace(bad_del)))
        bad_arc = build_workspace({"workspace_id": "ws-a", "name": "封存缺時間", "status": "archived"})
        self.assertTrue(any("archived_at" in e for e in validate_workspace(bad_arc)))

        # 路徑穿越 ID 檢查
        for bad_id in ("", "../escape", "a/b", "a\\b", " ws-space "):
            self.assertFalse(is_valid_workspace_id(bad_id))

        # 拒絕未允許欄位
        extra_ws = dict(valid_ws, api_key="sk-should-reject")
        self.assertTrue(any("未允許欄位" in e for e in validate_workspace(extra_ws)))

    def test_02_create_load_and_temp_dir_isolation(self):
        """測試 2: 建立與讀取 Workspace，並確認測試完全隔離於暫存目錄（不碰正式目錄）"""
        self.assertNotEqual(
            os.path.abspath(self.repo.storage_dir),
            os.path.abspath(DEFAULT_WORKSPACE_STORAGE_DIR),
        )
        bundle = self._make_bundle("ws-stat-1", name="統計學")
        res = self.repo.create_workspace(bundle)
        self.assertTrue(res["saved"])
        self.assertTrue(res["index_updated"])
        self.assertTrue(self.repo.workspace_exists("ws-stat-1"))

        loaded = self.repo.load_workspace("ws-stat-1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["workspace"]["name"], "統計學")
        self.assertEqual(loaded["workspace"]["status"], "active")
        self.assertIsNone(loaded["workspace"]["owner_user_id"])

        # 不存在與非法 ID 回傳 None
        self.assertIsNone(self.repo.load_workspace("ws-missing"))
        self.assertIsNone(self.repo.load_workspace("../bad"))

    def test_03_duplicate_workspace_id_rejected_without_overwrite(self):
        """測試 3: create_workspace 拒絕重複 workspace_id，絕不靜默覆蓋既有資料"""
        b1 = self._make_bundle("ws-dup-1", name="原始資料夾")
        self.repo.create_workspace(b1)

        b2 = self._make_bundle("ws-dup-1", name="覆蓋資料夾")
        with self.assertRaises(DuplicateWorkspaceIdError):
            self.repo.create_workspace(b2)

        loaded = self.repo.load_workspace("ws-dup-1")
        self.assertEqual(loaded["workspace"]["name"], "原始資料夾")

    def test_04_atomic_write_and_index_failure_self_healing(self):
        """測試 4: 原子寫入不殘留暫存檔；主檔成功但索引更新失敗時保留主檔並於下次讀取自動自癒"""
        b1 = self._make_bundle("ws-atom-1", name="原子寫入測試")
        self.repo.create_workspace(b1)

        # 確認沒有殘留 .tmp. 檔案
        for folder in (self.repo.storage_dir, self.repo.items_dir):
            tmps = [f for f in os.listdir(folder) if ".tmp." in f]
            self.assertEqual(tmps, [])

        # 模擬更新主檔成功但 index.json 寫入失敗
        b1_updated = self._make_bundle("ws-atom-1", name="更新後名稱")
        with patch.object(self.repo, "_upsert_index_entry", side_effect=OSError("disk full on index")):
            save_info = self.repo.save_workspace(b1_updated)
        self.assertTrue(save_info["saved"])
        self.assertFalse(save_info["index_updated"])
        self.assertTrue(self.repo._index_dirty)

        # 下次讀取索引會自動觸發復原並看到主檔最新名稱
        entries = self.repo.list_index_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["name"], "更新後名稱")
        self.assertFalse(self.repo._index_dirty)

    def test_05_index_rebuild_corrupt_backup_and_permission_error_preservation(self):
        """測試 5: 損毀索引／損毀主檔隔離備份、幽靈索引清除、孤兒主檔補建，且權限錯誤不誤刪原檔"""
        self.repo.create_workspace(self._make_bundle("ws-good-1", name="正常資料夾"))

        # 1. 手動放入孤兒主檔（不經索引）
        orphan_path = os.path.join(self.repo.items_dir, "ws-orphan-2.json")
        with open(orphan_path, "w", encoding="utf-8") as f:
            json.dump(self._make_bundle("ws-orphan-2", name="孤兒資料夾"), f, ensure_ascii=False)

        # 2. 手動放入損毀主檔
        corrupt_path = os.path.join(self.repo.items_dir, "ws-broken.json")
        with open(corrupt_path, "w", encoding="utf-8") as f:
            f.write("{corrupt-json!!!")

        # 3. 寫入殘留暫存檔
        stale_tmp = os.path.join(self.repo.items_dir, ".ws-stale.json.tmp.999.abc")
        with open(stale_tmp, "w", encoding="utf-8") as f:
            f.write("{}")

        # 4. 在 index.json 塞入幽靈條目並令 ws-good-1 名稱落後
        with open(self.repo.index_file, "r", encoding="utf-8") as f:
            idx_data = json.load(f)
        idx_data["workspaces"]["ws-ghost-9"] = {
            "workspace_id": "ws-ghost-9",
            "name": "幽靈",
            "status": "active",
            "sort_order": 0,
            "updated_at": "2026-12-13T00:00:00.000000Z",
        }
        idx_data["workspaces"]["ws-good-1"]["name"] = "落後舊名稱"
        with open(self.repo.index_file, "w", encoding="utf-8") as f:
            json.dump(idx_data, f, ensure_ascii=False)

        report = self.repo.verify_and_recover_index()
        self.assertIn("ws-orphan-2", report["recovered_added"])
        self.assertIn("ws-good-1", report["recovered_updated"])
        self.assertIn("ws-ghost-9", report["removed_ghosts"])
        self.assertEqual(len(report["corrupt_files"]), 1)
        self.assertTrue(os.path.exists(report["corrupt_files"][0]))
        self.assertFalse(os.path.exists(corrupt_path))
        self.assertFalse(os.path.exists(stale_tmp))

        # 5. 損毀 index.json 全量重建
        with open(self.repo.index_file, "w", encoding="utf-8") as f:
            f.write("NOT_JSON")
        report2 = self.repo.verify_and_recover_index()
        self.assertTrue(report2["rebuilt_full"])
        self.assertEqual(report2["total_indexed"], 2)

        # 6. PermissionError 不應誤將有效主檔備份為損毀檔
        orig_read = self.repo._read_raw_json
        good_path = os.path.join(self.repo.items_dir, "ws-good-1.json")

        def _perm_read(p):
            if os.path.abspath(p) == os.path.abspath(good_path):
                raise PermissionError("access denied")
            return orig_read(p)

        with patch.object(self.repo, "_read_raw_json", side_effect=_perm_read):
            rep_perm = self.repo.verify_and_recover_index()
        self.assertTrue(os.path.exists(good_path), "權限錯誤時必須保留原主檔")
        self.assertEqual(len(rep_perm["unreadable_files"]), 1)

    def test_06_stable_sorting_and_soft_deleted_filtering(self):
        """測試 6: 列表依 sort_order 升冪、updated_at 降冪、workspace_id 升冪穩定排序，並正確過濾軟刪除"""
        self.repo.create_workspace(
            self._make_bundle("ws-b", name="B", sort_order=2, updated_at="2026-12-13T03:00:00.000000Z")
        )
        self.repo.create_workspace(
            self._make_bundle("ws-a2", name="A2", sort_order=1, updated_at="2026-12-13T02:00:00.000000Z")
        )
        self.repo.create_workspace(
            self._make_bundle("ws-a1", name="A1", sort_order=1, updated_at="2026-12-13T02:00:00.000000Z")
        )
        self.repo.create_workspace(
            self._make_bundle(
                "ws-del",
                name="Deleted",
                sort_order=0,
                status="deleted",
                updated_at="2026-12-13T04:00:00.000000Z",
                deleted_at="2026-12-13T04:00:00.000000Z",
            )
        )

        visible = self.repo.list_index_entries(include_deleted=False)
        self.assertEqual([e["workspace_id"] for e in visible], ["ws-a1", "ws-a2", "ws-b"])

        all_entries = self.repo.list_index_entries(include_deleted=True)
        self.assertEqual([e["workspace_id"] for e in all_entries], ["ws-del", "ws-a1", "ws-a2", "ws-b"])

    def test_07_concurrent_save_workspace_keeps_item_and_index_consistent(self):
        """測試 7: 多執行緒併發 save_workspace 更新同一 workspace_id，主檔與 index.json 保持 100% 一致"""
        wid = "ws-concurrent-save"
        self.repo.create_workspace(self._make_bundle(wid, name="初始名稱", sort_order=0))

        num_threads = 6
        iters_per_thread = 12
        barrier = threading.Barrier(num_threads)
        errors = []

        def _worker(tid: int):
            try:
                barrier.wait(timeout=5.0)
                for step in range(iters_per_thread):
                    ts = f"2026-12-13T05:{tid:02d}:{step:02d}.000000Z"
                    b = build_workspace_bundle({
                        "workspace_id": wid,
                        "name": f"資料夾-T{tid}-S{step}",
                        "description": f"desc-{tid}-{step}",
                        "sort_order": tid * 100 + step,
                        "status": "active",
                        "created_at": "2026-12-13T01:00:00.000000Z",
                        "updated_at": ts,
                    })
                    res = self.repo.save_workspace(b)
                    if not res.get("saved") or not res.get("index_updated"):
                        errors.append(f"T{tid}-S{step} save failed: {res}")
            except Exception as exc:
                errors.append(f"T{tid}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive(), "併發 save_workspace 執行緒逾時未結束")

        self.assertEqual(errors, [])

        # 主檔 items/<wid>.json 與 index.json 必須完全一致（不可出現索引落後或覆蓋錯亂）
        loaded_item = self.repo.load_workspace(wid)["workspace"]
        with open(self.repo.index_file, "r", encoding="utf-8") as f:
            raw_index = json.load(f)
        idx_entry = raw_index["workspaces"][wid]

        self.assertEqual(idx_entry["name"], loaded_item["name"])
        self.assertEqual(idx_entry["description"], loaded_item["description"])
        self.assertEqual(idx_entry["sort_order"], loaded_item["sort_order"])
        self.assertEqual(idx_entry["updated_at"], loaded_item["updated_at"])

        # 不應殘留 .tmp. 暫存檔
        for folder in (self.repo.storage_dir, self.repo.items_dir):
            self.assertEqual([f for f in os.listdir(folder) if ".tmp." in f], [])

    def test_08_corrupt_backup_unique_suffix_never_overwrites(self):
        """測試 8: 連續兩次損毀備份即使時間戳相同，隨機後綴仍可避免互相覆蓋"""
        target = os.path.join(self.repo.items_dir, "ws-corrupt-dup.json")
        fixed_dt = datetime(2026, 12, 13, 6, 0, 0, 123456, tzinfo=timezone.utc)

        class _FixedDateTime:
            @classmethod
            def now(cls, tz=None):
                return fixed_dt

        with patch("src.data.workspace_repository.datetime", _FixedDateTime):
            with open(target, "w", encoding="utf-8") as f:
                f.write("{corrupt-1")
            bkp1 = self.repo._backup_corrupt_file(target)

            with open(target, "w", encoding="utf-8") as f:
                f.write("{corrupt-2")
            bkp2 = self.repo._backup_corrupt_file(target)

        self.assertIsNotNone(bkp1)
        self.assertIsNotNone(bkp2)
        self.assertNotEqual(bkp1, bkp2)
        self.assertTrue(os.path.exists(bkp1))
        self.assertTrue(os.path.exists(bkp2))
        with open(bkp1, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "{corrupt-1")
        with open(bkp2, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "{corrupt-2")

    def test_09_unified_workspace_id_format_validation(self):
        """測試 9: workspace_models 與 conversation_models 採用一致的 workspace_id 格式安全驗證"""
        valid_ids = [
            "ws-1",
            "A",
            "0_9.a-Z",
            "a" * 128,
            "550e8400-e29b-41d4-a716-446655440000",
        ]
        invalid_ids = [
            "",
            "   ",
            " ws-1",
            "ws-1 ",
            "ws 1",
            "../escape",
            "a/../b",
            "a/b",
            "a\\b",
            "ws:bad",
            "ws*star",
            "ws?query",
            "ws|pipe",
            ".hidden",
            "-leading",
            "_leading",
            "中文資料夾",
            "a" * 129,
            123,
            True,
        ]

        for wid in valid_ids:
            self.assertTrue(is_valid_workspace_id(wid), f"workspace_models 應接受合法 ID: {wid!r}")
            self.assertTrue(conv_is_valid_workspace_id(wid), f"conversation_models 應接受合法 ID: {wid!r}")
            ws_obj = build_workspace({"workspace_id": wid, "name": "合法資料夾"})
            self.assertEqual(validate_workspace(ws_obj), [])
            conv_obj = build_conversation({"conversation_id": "conv-1", "workspace_id": wid})
            self.assertEqual(validate_conversation(conv_obj), [])

        for bad in invalid_ids:
            self.assertFalse(is_valid_workspace_id(bad), f"workspace_models 應拒絕非法 ID: {bad!r}")
            self.assertFalse(conv_is_valid_workspace_id(bad), f"conversation_models 應拒絕非法 ID: {bad!r}")
            # 直接構造未過濾字典驗證 validate_workspace 與 validate_conversation 皆攔截
            raw_ws = build_workspace({"workspace_id": "ws-ok", "name": "測試"})
            raw_ws["workspace_id"] = bad
            self.assertTrue(
                any("workspace_id" in e for e in validate_workspace(raw_ws)),
                f"validate_workspace 應攔截 {bad!r}",
            )
            raw_conv = build_conversation({"conversation_id": "conv-1", "workspace_id": None})
            raw_conv["workspace_id"] = bad
            self.assertTrue(
                any("workspace_id" in e for e in validate_conversation(raw_conv)),
                f"validate_conversation 應攔截 {bad!r}",
            )


if __name__ == "__main__":
    unittest.main()
