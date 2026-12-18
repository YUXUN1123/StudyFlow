# test_workspace_service.py
"""StudyFlow Phase 1F-1 測試：WorkspaceService、Conversation 關聯整合與刪除中斷恢復"""

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import (
    ConversationService,
    ConversationValidationError,
)
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import (
    WorkspaceConflictError,
    WorkspaceDeleteIncompleteError,
    WorkspaceNotFoundError,
    WorkspaceService,
    WorkspaceValidationError,
)


class _FakeQAService:
    def answer_question(self, **kwargs):
        return {
            "status": "gemini_success",
            "mode": kwargs.get("mode", "hybrid_tutor"),
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": "openai",
            "model": "gpt-4o-mini",
            "used_gemini": True,
            "answer": f"回覆：{kwargs.get('question', '')}",
            "sources": [
                {
                    "source_type": "material",
                    "material_id": "mat-stat-1",
                    "material_title": "機率2025.pdf",
                    "file_type": "pdf",
                    "page": 34,
                    "score": 4.5,
                    "snippet": "條件機率定義",
                }
            ],
        }


class TestWorkspaceServiceAndConversationIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_ws_svc_")
        self.ws_dir = os.path.join(self.temp_dir, "workspaces")
        self.conv_dir = os.path.join(self.temp_dir, "conversations")

        self.conv_repo = JsonConversationRepository(storage_dir=self.conv_dir, auto_recover=True)
        self.conv_svc = ConversationService(repository=self.conv_repo, qa_service=_FakeQAService())

        self.ws_repo = JsonWorkspaceRepository(storage_dir=self.ws_dir, auto_recover=True)
        self.ws_svc = WorkspaceService(repository=self.ws_repo, conversation_service=self.conv_svc)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # ==================== Workspace Service 基本能力 ====================

    def test_01_create_get_and_list_workspaces(self):
        """測試 1: 建立、查詢單一與列出 Workspace（預設僅 active）"""
        r1 = self.ws_svc.create_workspace(name="  統計學期中  ", description="Ch1-Ch5", sort_order=1)
        r2 = self.ws_svc.create_workspace(name="資料結構", sort_order=0)
        w1 = r1["workspace"]
        w2 = r2["workspace"]

        self.assertEqual(w1["name"], "統計學期中")
        self.assertEqual(w1["status"], "active")
        self.assertIsNone(w1["owner_user_id"])
        self.assertEqual(self.ws_svc.get_workspace(w1["workspace_id"])["name"], "統計學期中")

        listed = self.ws_svc.list_workspaces()
        self.assertEqual([w["workspace_id"] for w in listed], [w2["workspace_id"], w1["workspace_id"]])

        # 預留封存狀態：預設 list_workspaces 不含 archived，include_archived=True 才包含
        self.ws_svc.archive_workspace(w2["workspace_id"])
        self.assertEqual([w["workspace_id"] for w in self.ws_svc.list_workspaces()], [w1["workspace_id"]])
        self.assertEqual(len(self.ws_svc.list_workspaces(include_archived=True)), 2)

    def test_02_empty_and_whitespace_names_rejected(self):
        """測試 2: 空名稱與純空白名稱於建立與重新命名皆遭拒絕"""
        for bad in ("", "   ", "\t\n"):
            with self.assertRaises(WorkspaceValidationError):
                self.ws_svc.create_workspace(name=bad)

        wid = self.ws_svc.create_workspace(name="正常資料夾")["workspace"]["workspace_id"]
        for bad in ("", "   "):
            with self.assertRaises(WorkspaceValidationError):
                self.ws_svc.rename_workspace(wid, bad)

    def test_03_active_name_uniqueness_case_insensitive_and_deleted_reuse(self):
        """測試 3: 進行中資料夾名稱忽略大小寫與前後空白不可重複；已刪除名稱可重用；封存還原亦檢查唯一性"""
        w1 = self.ws_svc.create_workspace(name="Statistics 101")["workspace"]

        # 同名、不同大小寫、含前後空白皆拒絕
        for dup in ("Statistics 101", "statistics 101", "  STATISTICS 101  "):
            with self.assertRaises(WorkspaceConflictError):
                self.ws_svc.create_workspace(name=dup)

        # 刪除後即可重用同名
        self.ws_svc.delete_workspace(w1["workspace_id"])
        self.assertIsNone(self.ws_svc.get_workspace(w1["workspace_id"]))
        w2 = self.ws_svc.create_workspace(name="statistics 101")["workspace"]
        self.assertNotEqual(w2["workspace_id"], w1["workspace_id"])
        self.assertEqual(w2["name"], "statistics 101")

        # 封存後允許新建同名 active；但若此時嘗試還原舊封存資料夾會因同名衝突遭拒，維持唯一性一致
        self.ws_svc.archive_workspace(w2["workspace_id"])
        w3 = self.ws_svc.create_workspace(name="Statistics 101")["workspace"]
        self.assertEqual(w3["status"], "active")
        with self.assertRaises(WorkspaceConflictError):
            self.ws_svc.restore_workspace(w2["workspace_id"])

    def test_04_rename_workspace_rules(self):
        """測試 4: 重新命名（允許自身大小寫修改、禁止與其他進行中資料夾重名、禁止改名已封存或已刪除資料夾）"""
        w1 = self.ws_svc.create_workspace(name="linear algebra")["workspace"]
        w2 = self.ws_svc.create_workspace(name="Calculus")["workspace"]

        # 自身大小寫調整允許
        renamed = self.ws_svc.rename_workspace(w1["workspace_id"], "  Linear Algebra  ")["workspace"]
        self.assertEqual(renamed["name"], "Linear Algebra")

        # 與其他進行中資料夾同名（忽略大小寫）拒絕
        with self.assertRaises(WorkspaceConflictError):
            self.ws_svc.rename_workspace(w1["workspace_id"], "calculus")

        # 已封存與已刪除資料夾禁止改名
        self.ws_svc.archive_workspace(w2["workspace_id"])
        with self.assertRaises(WorkspaceValidationError):
            self.ws_svc.rename_workspace(w2["workspace_id"], "Calculus II")

        self.ws_svc.delete_workspace(w1["workspace_id"])
        with self.assertRaises(WorkspaceValidationError):
            self.ws_svc.rename_workspace(w1["workspace_id"], "Renamed Deleted")

        with self.assertRaises(WorkspaceNotFoundError):
            self.ws_svc.rename_workspace("ws-nonexistent", "Test")

    # ==================== Conversation 關聯整合 ====================

    def test_05_legacy_conversation_json_without_workspace_id_defaults_to_none(self):
        """測試 5: 舊版 Phase 1A 對話主檔與舊索引缺少 workspace_id 時，安全讀取並預設為 None（全域對話）"""
        legacy_cid = "legacy-conv-001"
        legacy_thread = {
            "schema_version": 1,
            "conversation": {
                "conversation_id": legacy_cid,
                "title": "舊版統計學對話",
                "title_source": "auto_rule",
                "summary": "",
                "status": "active",
                "subject_hint": "統計學",
                "default_mode": "hybrid_tutor",
                "message_count": 0,
                "last_message_preview": "",
                "created_at": "2026-12-12T10:00:00.000000Z",
                "updated_at": "2026-12-12T10:00:00.000000Z",
                "archived_at": None,
                "deleted_at": None,
                "schema_version": 1,
                # 刻意不包含 workspace_id 與 owner_user_id
            },
            "messages": [],
            "sources": [],
            "classifications": [],
            "requests": {},
        }
        legacy_path = os.path.join(self.conv_repo.threads_dir, f"{legacy_cid}.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump(legacy_thread, f, ensure_ascii=False, indent=2)

        # 同時寫入舊格式 index.json（不含 workspace_id 欄位）
        legacy_index = {
            "schema_version": 1,
            "updated_at": "2026-12-12T10:00:00.000000Z",
            "conversations": {
                legacy_cid: {
                    "conversation_id": legacy_cid,
                    "title": "舊版統計學對話",
                    "title_source": "auto_rule",
                    "summary": "",
                    "status": "active",
                    "subject_hint": "統計學",
                    "default_mode": "hybrid_tutor",
                    "message_count": 0,
                    "last_message_preview": "",
                    "created_at": "2026-12-12T10:00:00.000000Z",
                    "updated_at": "2026-12-12T10:00:00.000000Z",
                    "archived_at": None,
                    "deleted_at": None,
                    "classification": {
                        "subject": "",
                        "subject_key": "",
                        "unit": "",
                        "concept": "",
                        "extra_labels": [],
                        "source": "unclassified",
                        "is_user_modified": False,
                    },
                }
            },
        }
        with open(self.conv_repo.index_file, "w", encoding="utf-8") as f:
            json.dump(legacy_index, f, ensure_ascii=False, indent=2)

        # 啟動一致性檢查應自動補齊索引中的 workspace_id: None，且不損壞或改寫舊主檔
        rep = self.conv_repo.verify_and_recover_index()
        self.assertIn(legacy_cid, rep["recovered_updated"])
        self.assertEqual(rep["corrupt_files"], [])

        loaded = self.conv_svc.get_conversation(legacy_cid)
        self.assertIsNotNone(loaded)
        self.assertIsNone(loaded["conversation"]["workspace_id"])

        global_list = self.conv_svc.list_global_conversations()
        self.assertEqual([c["conversation_id"] for c in global_list], [legacy_cid])
        self.assertIsNone(global_list[0]["workspace_id"])

    def test_06_create_conversation_with_workspace_and_scoped_queries(self):
        """測試 6: 建立對話指定 Workspace，並驗證指定資料夾、全域與全部對話三種查詢各自準確"""
        w_stat = self.ws_svc.create_workspace(name="統計學")["workspace"]["workspace_id"]
        w_ds = self.ws_svc.create_workspace(name="資料結構")["workspace"]["workspace_id"]
        w_arc = self.ws_svc.create_workspace(name="已封存夾")["workspace"]["workspace_id"]
        self.ws_svc.archive_workspace(w_arc)
        w_del = self.ws_svc.create_workspace(name="已刪除夾")["workspace"]["workspace_id"]
        self.ws_svc.delete_workspace(w_del)

        # 1. 在不同空間建立對話（含 ask_new_question 與 create_conversation）
        c_global = self.conv_svc.create_conversation(title="全域問題")["conversation"]["conversation_id"]
        c_stat = self.conv_svc.ask_new_question(
            question="什麼是條件機率？", subject="統計學", workspace_id=w_stat
        )["conversation"]["conversation_id"]
        c_ds = self.conv_svc.start_new_conversation(
            question="什麼是 Stack？", subject_hint="資料結構", workspace_id=w_ds
        )["conversation"]["conversation_id"]

        # 2. 不存在、已封存、已刪除的 Workspace 不可建立歸屬對話
        for bad_wid in ("ws-unknown", w_arc, w_del):
            with self.assertRaises(ConversationValidationError):
                self.conv_svc.create_conversation(title="無效歸屬", workspace_id=bad_wid)

        # 3. 查詢隔離驗證
        self.assertEqual(
            [c["conversation_id"] for c in self.conv_svc.list_workspace_conversations(w_stat)],
            [c_stat],
        )
        self.assertEqual(
            [c["conversation_id"] for c in self.conv_svc.list_workspace_conversations(w_ds)],
            [c_ds],
        )
        self.assertEqual(
            [c["conversation_id"] for c in self.conv_svc.list_global_conversations()],
            [c_global],
        )
        all_items = self.conv_svc.list_all_conversations()
        self.assertEqual({c["conversation_id"] for c in all_items}, {c_global, c_stat, c_ds})
        ws_map = {c["conversation_id"]: c["workspace_id"] for c in all_items}
        self.assertIsNone(ws_map[c_global])
        self.assertEqual(ws_map[c_stat], w_stat)
        self.assertEqual(ws_map[c_ds], w_ds)

        # 4. query_conversation_history 支援 workspace_id 與 global_only
        hist_stat = self.conv_svc.query_conversation_history(status="active", workspace_id=w_stat)
        self.assertEqual(hist_stat["total"], 1)
        self.assertEqual(hist_stat["items"][0]["conversation_id"], c_stat)

        hist_global = self.conv_svc.query_conversation_history(status="active", global_only=True)
        self.assertEqual(hist_global["total"], 1)
        self.assertEqual(hist_global["items"][0]["conversation_id"], c_global)

        with self.assertRaises(ConversationValidationError):
            self.conv_svc.list_conversations(workspace_id=w_stat, global_only=True)

    def test_07_move_conversation_preserves_messages_sources_classifications_and_requests(self):
        """測試 7: 將 active 對話移入、跨資料夾移動與移回全域，訊息／來源／分類／Request 完整無損"""
        w1 = self.ws_svc.create_workspace(name="資料夾一")["workspace"]["workspace_id"]
        w2 = self.ws_svc.create_workspace(name="資料夾二")["workspace"]["workspace_id"]

        res = self.conv_svc.ask_new_question(question="什麼是條件機率？", subject="統計學")
        cid = res["conversation"]["conversation_id"]
        self.conv_svc.update_classification(cid, subject="統計學", unit="機率論", concept="條件機率")

        before = self.conv_svc.get_conversation(cid)
        self.assertIsNone(before["conversation"]["workspace_id"])

        # 移入 w1
        m1 = self.conv_svc.move_conversation_to_workspace(cid, w1)
        self.assertTrue(m1["moved"])
        self.assertIsNone(m1["previous_workspace_id"])
        self.assertEqual(m1["conversation"]["workspace_id"], w1)
        self.assertEqual([c["conversation_id"] for c in self.conv_svc.list_workspace_conversations(w1)], [cid])
        self.assertEqual(self.conv_svc.list_global_conversations(), [])

        # 跨移動至 w2
        m2 = self.conv_svc.move_conversation_to_workspace(cid, w2)
        self.assertTrue(m2["moved"])
        self.assertEqual(m2["previous_workspace_id"], w1)
        self.assertEqual([c["conversation_id"] for c in self.conv_svc.list_workspace_conversations(w1)], [])
        self.assertEqual([c["conversation_id"] for c in self.conv_svc.list_workspace_conversations(w2)], [cid])

        # 移回全域 (None)
        m3 = self.conv_svc.move_conversation_to_workspace(cid, None)
        self.assertTrue(m3["moved"])
        self.assertIsNone(m3["conversation"]["workspace_id"])
        self.assertEqual([c["conversation_id"] for c in self.conv_svc.list_global_conversations()], [cid])

        # 驗證全部內容完整未變
        after = self.conv_svc.get_conversation(cid)
        self.assertEqual(after["messages"], before["messages"])
        self.assertEqual(after["sources"], before["sources"])
        self.assertEqual(after["classifications"], before["classifications"])
        self.assertEqual(after["requests"], before["requests"])
        self.assertEqual(after["conversation"]["title"], before["conversation"]["title"])

    def test_08_move_guards_block_archived_deleted_and_invalid_workspaces(self):
        """測試 8: archived 對話需先還原才能移動；deleted 對話不可移動；不存在或已刪 Workspace 遭拒"""
        w1 = self.ws_svc.create_workspace(name="有效夾")["workspace"]["workspace_id"]
        w_arc = self.ws_svc.create_workspace(name="封存夾")["workspace"]["workspace_id"]
        self.ws_svc.archive_workspace(w_arc)
        w_del = self.ws_svc.create_workspace(name="刪除夾")["workspace"]["workspace_id"]
        self.ws_svc.delete_workspace(w_del)

        cid = self.conv_svc.create_conversation(title="受保護對話")["conversation"]["conversation_id"]

        # 1. 封存後移動遭拒；還原後即可正常移入
        self.conv_svc.archive_conversation(cid)
        with self.assertRaises(ConversationValidationError) as ctx_arc:
            self.conv_svc.move_conversation_to_workspace(cid, w1)
        self.assertIn("已封存", str(ctx_arc.exception))

        self.conv_svc.restore_conversation(cid)
        moved = self.conv_svc.move_conversation_to_workspace(cid, w1)
        self.assertEqual(moved["conversation"]["workspace_id"], w1)

        # 2. 封存中移出至全域同樣遭拒
        self.conv_svc.archive_conversation(cid)
        with self.assertRaises(ConversationValidationError):
            self.conv_svc.move_conversation_to_workspace(cid, None)
        self.conv_svc.restore_conversation(cid)

        # 3. 目標資料夾無效（不存在／封存／已刪除）遭拒
        for bad_wid in ("ws-not-found", w_arc, w_del):
            with self.assertRaises(ConversationValidationError):
                self.conv_svc.move_conversation_to_workspace(cid, bad_wid)

        # 4. 軟刪除對話不可移動
        self.conv_svc.soft_delete_conversation(cid)
        with self.assertRaises(ConversationValidationError):
            self.conv_svc.move_conversation_to_workspace(cid, w1)

    # ==================== Workspace 刪除一致性與中斷恢復 ====================

    def test_09_delete_workspace_detaches_active_and_archived_conversations_without_deleting_files(self):
        """測試 9: 刪除 Workspace 後所有關聯對話（含 active 與 archived）安全退回全域且不刪實體檔"""
        w1 = self.ws_svc.create_workspace(name="期中專區")["workspace"]["workspace_id"]
        w2 = self.ws_svc.create_workspace(name="其他專區")["workspace"]["workspace_id"]

        c_active = self.conv_svc.ask_new_question(
            question="進行中的統計問題", subject="統計學", workspace_id=w1
        )["conversation"]["conversation_id"]
        c_archived = self.conv_svc.ask_new_question(
            question="已封存的統計問題", subject="統計學", workspace_id=w1
        )["conversation"]["conversation_id"]
        self.conv_svc.archive_conversation(c_archived)

        c_other = self.conv_svc.ask_new_question(
            question="其他專區的問題", subject="資料結構", workspace_id=w2
        )["conversation"]["conversation_id"]

        del_res = self.ws_svc.delete_workspace(w1)
        self.assertEqual(del_res["workspace"]["status"], "deleted")
        self.assertFalse(del_res["already_deleted"])
        self.assertEqual(set(del_res["detached_conversation_ids"]), {c_active, c_archived})

        # 驗證所有實體對話檔仍完好無損
        self.assertTrue(self.conv_repo.thread_exists(c_active))
        self.assertTrue(self.conv_repo.thread_exists(c_archived))
        self.assertTrue(self.conv_repo.thread_exists(c_other))

        # 驗證 c_active 與 c_archived 均已回到全域，且各自維持原 status 與完整訊息
        d_act = self.conv_svc.get_conversation(c_active)
        d_arc = self.conv_svc.get_conversation(c_archived)
        self.assertIsNone(d_act["conversation"]["workspace_id"])
        self.assertEqual(d_act["conversation"]["status"], "active")
        self.assertEqual(len(d_act["messages"]), 2)

        self.assertIsNone(d_arc["conversation"]["workspace_id"])
        self.assertEqual(d_arc["conversation"]["status"], "archived")
        self.assertIsNotNone(d_arc["conversation"]["archived_at"])
        self.assertEqual(len(d_arc["messages"]), 2)

        # w1 不再有任何關聯對話；w2 完全不受影響
        self.assertEqual(self.conv_svc.list_conversations(include_deleted=True, workspace_id=w1), [])
        self.assertEqual(
            [c["conversation_id"] for c in self.conv_svc.list_workspace_conversations(w2)],
            [c_other],
        )

        # 重複呼叫 delete_workspace 具冪等性
        retry_noop = self.ws_svc.delete_workspace(w1)
        self.assertTrue(retry_noop["already_deleted"])

    def test_10_delete_interruption_mid_detach_keeps_workspace_active_and_recovers_on_retry(self):
        """測試 10: 刪除中斷點 A（解綁第 2 筆對話時失敗）→ Workspace 不提前標為 deleted，重試可完整收尾"""
        w1 = self.ws_svc.create_workspace(name="中斷點A夾")["workspace"]["workspace_id"]
        c1 = self.conv_svc.create_conversation(title="對話一", workspace_id=w1)["conversation"]["conversation_id"]
        c2 = self.conv_svc.create_conversation(title="對話二", workspace_id=w1)["conversation"]["conversation_id"]
        c3 = self.conv_svc.create_conversation(title="對話三", workspace_id=w1)["conversation"]["conversation_id"]

        orig_detach = self.conv_svc._detach_conversation_from_workspace_for_deletion
        seen = {"count": 0}

        def _flaky_detach(cid, *, expected_workspace_id):
            seen["count"] += 1
            if seen["count"] == 2:
                raise OSError("simulated crash during detach #2")
            return orig_detach(cid, expected_workspace_id=expected_workspace_id)

        with patch.object(
            self.conv_svc,
            "_detach_conversation_from_workspace_for_deletion",
            side_effect=_flaky_detach,
        ):
            with self.assertRaises(WorkspaceDeleteIncompleteError):
                self.ws_svc.delete_workspace(w1)

        # 中斷當下檢查：Workspace 必須仍為 active（不可變成 deleted 卻殘留關聯對話），且三筆對話零遺失
        ws_mid = self.ws_svc.get_workspace(w1)
        self.assertIsNotNone(ws_mid)
        self.assertEqual(ws_mid["status"], "active")
        self.assertEqual(len(self.conv_svc.list_all_conversations()), 3)
        remaining_mid = self.conv_svc.list_workspace_conversations(w1)
        self.assertEqual(len(remaining_mid), 1, "應剩失敗的那 1 筆尚未解綁，其餘 2 筆已安全回全域")

        # 重試刪除 → 自動補解綁剩餘對話並完成 Workspace 軟刪除
        res_retry = self.ws_svc.delete_workspace(w1)
        self.assertEqual(res_retry["workspace"]["status"], "deleted")
        self.assertEqual(len(res_retry["detached_conversation_ids"]), 1)
        self.assertEqual(self.conv_svc.list_conversations(include_deleted=True, workspace_id=w1), [])
        self.assertEqual({c["conversation_id"] for c in self.conv_svc.list_global_conversations()}, {c1, c2, c3})

    def test_11_delete_interruption_before_marking_workspace_deleted_recovers_on_retry(self):
        """測試 11: 刪除中斷點 B（全部對話已解綁，但標記 Workspace deleted 寫盤失敗）→ 重試安全完成"""
        w1 = self.ws_svc.create_workspace(name="中斷點B夾")["workspace"]["workspace_id"]
        c1 = self.conv_svc.create_conversation(title="對話甲", workspace_id=w1)["conversation"]["conversation_id"]
        c2 = self.conv_svc.create_conversation(title="對話乙", workspace_id=w1)["conversation"]["conversation_id"]

        with patch.object(self.ws_repo, "save_workspace", side_effect=OSError("disk error saving workspace")):
            with self.assertRaises(OSError):
                self.ws_svc.delete_workspace(w1)

        # 全部對話已安全退回全域，Workspace 仍維持 active 待重試
        self.assertEqual({c["conversation_id"] for c in self.conv_svc.list_global_conversations()}, {c1, c2})
        self.assertEqual(self.ws_svc.get_workspace(w1)["status"], "active")

        # 重試刪除 → 直接完成標記 deleted
        res_retry = self.ws_svc.delete_workspace(w1)
        self.assertEqual(res_retry["workspace"]["status"], "deleted")
        self.assertEqual(res_retry["detached_conversation_ids"], [])
        self.assertIsNone(self.ws_svc.get_workspace(w1))

    def test_12_delete_interruption_at_verification_step_blocks_premature_delete(self):
        """測試 12: 刪除中斷點 C（步驟 3 驗證仍發現殘留關聯對話）→ 拒絕提前標為 deleted，重試可收尾"""
        w1 = self.ws_svc.create_workspace(name="中斷點C夾")["workspace"]["workspace_id"]
        c1 = self.conv_svc.create_conversation(title="殘留驗證對話", workspace_id=w1)["conversation"]["conversation_id"]

        # 模擬步驟 2 靜默未解綁，驗證步驟 3 能攔截並阻擋標記 deleted
        with patch.object(
            self.conv_svc,
            "_detach_conversation_from_workspace_for_deletion",
            return_value={"conversation": {}, "detached": False, "previous_workspace_id": w1},
        ):
            with self.assertRaises(WorkspaceDeleteIncompleteError):
                self.ws_svc.delete_workspace(w1)

        self.assertEqual(self.ws_svc.get_workspace(w1)["status"], "active")

        # 恢復正常後重試成功
        done = self.ws_svc.delete_workspace(w1)
        self.assertEqual(done["workspace"]["status"], "deleted")
        self.assertEqual(done["detached_conversation_ids"], [c1])
        self.assertEqual(self.conv_svc.list_workspace_conversations(w1), [])

    def test_13_delete_interruption_workspace_index_write_failure_self_heals(self):
        """測試 13: 刪除中斷點 D（Workspace 主檔已標 deleted，但 workspaces/index.json 更新失敗）→ 啟動自動自癒"""
        w1 = self.ws_svc.create_workspace(name="中斷點D夾")["workspace"]["workspace_id"]
        c1 = self.conv_svc.create_conversation(title="索引自癒對話", workspace_id=w1)["conversation"]["conversation_id"]

        with patch.object(self.ws_repo, "_upsert_index_entry", side_effect=OSError("ws index write error")):
            res = self.ws_svc.delete_workspace(w1)
        self.assertEqual(res["workspace"]["status"], "deleted")
        self.assertFalse(res["save_info"]["index_updated"])

        # 模擬重新啟動程序（全新 Repository 與 Service 執行自動一致性復原）
        restarted_ws_repo = JsonWorkspaceRepository(storage_dir=self.ws_dir, auto_recover=True)
        restarted_ws_svc = WorkspaceService(repository=restarted_ws_repo, conversation_service=self.conv_svc)
        self.assertIsNone(restarted_ws_svc.get_workspace(w1))
        self.assertEqual(restarted_ws_svc.list_workspaces(), [])
        self.assertEqual([c["conversation_id"] for c in self.conv_svc.list_global_conversations()], [c1])

    def test_14_no_workspace_validator_blocks_unverified_workspace_assignment(self):
        """測試 14: 未設定 Workspace 驗證器時，禁止指派未驗證的 workspace_id，但全域對話完全不受影響"""
        standalone_svc = ConversationService(repository=self.conv_repo)
        # 全域建立不受影響
        c_global = standalone_svc.create_conversation(title="獨立全域對話")["conversation"]["conversation_id"]
        self.assertIsNone(standalone_svc.get_conversation(c_global)["conversation"]["workspace_id"])

        # 指定未驗證 workspace_id 應明確拒絕
        with self.assertRaises(ConversationValidationError):
            standalone_svc.create_conversation(title="未驗證歸屬", workspace_id="ws-unverified")
        with self.assertRaises(ConversationValidationError):
            standalone_svc.move_conversation_to_workspace(c_global, "ws-unverified")

    # ==================== 最小修正驗收：權限、時間戳、落後索引與多執行緒併發 ====================

    def test_15_internal_detach_api_not_public_and_requires_expected_workspace_id(self):
        """測試 15: 公開 API 已移除 detach_conversation_from_workspace；內部系統解綁強制檢查 expected_workspace_id"""
        self.assertFalse(
            hasattr(self.conv_svc, "detach_conversation_from_workspace"),
            "公開介面不應暴露可繞過 archived 唯讀守衛的 detach_conversation_from_workspace",
        )
        w1 = self.ws_svc.create_workspace(name="內部解綁測試夾")["workspace"]["workspace_id"]
        c1 = self.conv_svc.create_conversation(title="封存保護對話", workspace_id=w1)["conversation"]["conversation_id"]
        self.conv_svc.archive_conversation(c1)

        # 公開移動仍嚴格擋下 archived 對話
        with self.assertRaises(ConversationValidationError):
            self.conv_svc.move_conversation_to_workspace(c1, None)

        # 內部方法缺少或傳空 expected_workspace_id 必須拒絕
        for bad_expected in ("", "   ", None):
            with self.assertRaises(ConversationValidationError):
                self.conv_svc._detach_conversation_from_workspace_for_deletion(
                    c1, expected_workspace_id=bad_expected
                )

    def test_16_delete_workspace_preserves_archived_and_deleted_conversation_timestamps(self):
        """測試 16: 刪除 Workspace 解綁 archived 與 deleted 對話時，保留其原 updated_at／archived_at／deleted_at 不變"""
        w1 = self.ws_svc.create_workspace(name="時間戳保留測試夾")["workspace"]["workspace_id"]
        c_active = self.conv_svc.create_conversation(title="進行中對話", workspace_id=w1)["conversation"]["conversation_id"]
        c_archived = self.conv_svc.create_conversation(title="已封存對話", workspace_id=w1)["conversation"]["conversation_id"]
        c_deleted = self.conv_svc.create_conversation(title="已軟刪對話", workspace_id=w1)["conversation"]["conversation_id"]

        self.conv_svc.archive_conversation(c_archived)
        self.conv_svc.soft_delete_conversation(c_deleted)

        arc_before = self.conv_svc.get_conversation(c_archived)["conversation"]
        del_before = self.conv_svc.get_conversation(c_deleted, include_deleted_conversation=True)["conversation"]

        # 稍作停頓確保 utc_now_iso() 推進，以便精準驗證原時間戳未被覆寫
        time.sleep(0.02)

        res = self.ws_svc.delete_workspace(w1)
        self.assertEqual(res["workspace"]["status"], "deleted")
        self.assertEqual(set(res["detached_conversation_ids"]), {c_active, c_archived, c_deleted})

        arc_after = self.conv_svc.get_conversation(c_archived)["conversation"]
        del_after = self.conv_svc.get_conversation(c_deleted, include_deleted_conversation=True)["conversation"]
        act_after = self.conv_svc.get_conversation(c_active)["conversation"]

        # archived 對話：已解綁至全域，但 status、archived_at、updated_at 嚴格不變
        self.assertIsNone(arc_after["workspace_id"])
        self.assertEqual(arc_after["status"], "archived")
        self.assertEqual(arc_after["archived_at"], arc_before["archived_at"])
        self.assertEqual(arc_after["updated_at"], arc_before["updated_at"])

        # deleted 對話：已解綁至全域，但 status、deleted_at、updated_at 嚴格不變
        self.assertIsNone(del_after["workspace_id"])
        self.assertEqual(del_after["status"], "deleted")
        self.assertEqual(del_after["deleted_at"], del_before["deleted_at"])
        self.assertEqual(del_after["updated_at"], del_before["updated_at"])

        # active 對話：已安全解綁至全域並維持 active
        self.assertIsNone(act_after["workspace_id"])
        self.assertEqual(act_after["status"], "active")

        # 同時確認索引內時間戳與主檔一致
        idx_map = {
            e["conversation_id"]: e
            for e in self.conv_repo.list_index_entries(include_deleted=True)
        }
        self.assertEqual(idx_map[c_archived]["updated_at"], arc_before["updated_at"])
        self.assertEqual(idx_map[c_deleted]["updated_at"], del_before["updated_at"])
        self.assertIsNone(idx_map[c_archived]["workspace_id"])
        self.assertIsNone(idx_map[c_deleted]["workspace_id"])

    def test_17_delete_workspace_reconciles_stale_conversation_index_before_delete(self):
        """測試 17: conversations/index.json 落後（即使 _index_dirty=False）且存在孤兒主檔時，delete_workspace 仍先核對主檔並全數解綁"""
        w1 = self.ws_svc.create_workspace(name="落後索引測試夾")["workspace"]["workspace_id"]
        c_stale = self.conv_svc.create_conversation(title="索引落後對話", workspace_id=w1)["conversation"]["conversation_id"]
        c_orphan = self.conv_svc.create_conversation(title="孤兒索引對話", workspace_id=w1)["conversation"]["conversation_id"]

        # 人為製造 index.json 落後於 threads/*.json（c_stale 顯示為 None、c_orphan 自索引消失），且 _index_dirty=False
        with open(self.conv_repo.index_file, "r", encoding="utf-8") as f:
            idx_data = json.load(f)
        idx_data["conversations"][c_stale]["workspace_id"] = None
        del idx_data["conversations"][c_orphan]
        with open(self.conv_repo.index_file, "w", encoding="utf-8") as f:
            json.dump(idx_data, f, ensure_ascii=False, indent=2)
        self.conv_repo._index_dirty = False

        # 刪除前舊索引查不到任何關聯，但 delete_workspace 必須先核對主檔並解綁 c_stale 與 c_orphan
        del_res = self.ws_svc.delete_workspace(w1)
        self.assertEqual(del_res["workspace"]["status"], "deleted")
        self.assertEqual(set(del_res["detached_conversation_ids"]), {c_stale, c_orphan})

        # 核對所有主檔（唯一真實來源）與索引皆已無任何對話指向 w1
        self.assertIsNone(self.conv_repo.load_thread(c_stale)["conversation"]["workspace_id"])
        self.assertIsNone(self.conv_repo.load_thread(c_orphan)["conversation"]["workspace_id"])
        self.assertEqual(self.conv_svc.list_conversations(include_deleted=True, workspace_id=w1), [])

    def test_18_concurrent_delete_workspace_vs_create_and_ask_new_question(self):
        """測試 18: 多執行緒併發 delete_workspace 與 create_conversation／ask_new_question(含預生成 conversation_id)，絕不殘留已刪資料夾之關聯對話"""
        for round_idx in range(6):
            wid = self.ws_svc.create_workspace(name=f"併發建立測試夾-{round_idx}")["workspace"]["workspace_id"]
            # 先放入一筆既有對話，拉長 delete_workspace 執行時間以增加重疊機率
            self.conv_svc.create_conversation(title=f"既有對話-{round_idx}", workspace_id=wid)

            num_creators = 3
            num_askers = 2
            total_threads = 1 + num_creators + num_askers
            barrier = threading.Barrier(total_threads)
            unexpected_errors = []

            def _deleter():
                try:
                    barrier.wait(timeout=5.0)
                    self.ws_svc.delete_workspace(wid)
                except Exception as exc:
                    unexpected_errors.append(f"deleter: {type(exc).__name__}: {exc}")

            def _creator(idx: int):
                try:
                    barrier.wait(timeout=5.0)
                    self.conv_svc.create_conversation(title=f"併發新建-{round_idx}-{idx}", workspace_id=wid)
                except ConversationValidationError:
                    pass  # 刪除後被正確拒絕屬預期行為
                except Exception as exc:
                    unexpected_errors.append(f"creator-{idx}: {type(exc).__name__}: {exc}")

            def _asker(idx: int):
                try:
                    pre_cid = f"pre-conv-{round_idx}-{idx}"
                    req_id = f"req-{round_idx}-{idx}"
                    barrier.wait(timeout=5.0)
                    self.conv_svc.ask_new_question(
                        question=f"併發提問 {round_idx}-{idx}",
                        subject="統計學",
                        conversation_id=pre_cid,
                        request_id=req_id,
                        workspace_id=wid,
                    )
                except ConversationValidationError:
                    pass  # 刪除後被正確拒絕屬預期行為
                except Exception as exc:
                    unexpected_errors.append(f"asker-{idx}: {type(exc).__name__}: {exc}")

            threads = [threading.Thread(target=_deleter)]
            threads.extend(threading.Thread(target=_creator, args=(i,)) for i in range(num_creators))
            threads.extend(threading.Thread(target=_asker, args=(i,)) for i in range(num_askers))

            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)
                self.assertFalse(t.is_alive(), f"Round {round_idx} 發生執行緒逾時（疑似死鎖）")

            self.assertEqual(unexpected_errors, [])
            self.assertIsNone(self.ws_svc.get_workspace(wid))
            ws_raw = self.ws_repo.load_workspace(wid)["workspace"]
            self.assertEqual(ws_raw["status"], "deleted")

            # 直接掃描磁碟上所有 threads/*.json 主檔：絕不可有任何對話仍指向已刪除的 wid
            self.conv_repo.verify_and_recover_index()
            for cid in self.conv_repo.list_thread_ids():
                bundle = self.conv_repo.load_thread(cid)
                self.assertNotEqual(
                    bundle["conversation"].get("workspace_id"),
                    wid,
                    f"Round {round_idx} 出現 TOCTOU 殘留：對話 {cid} 指向已刪除資料夾 {wid}",
                )
            self.assertEqual(self.conv_svc.list_conversations(include_deleted=True, workspace_id=wid), [])

    def test_19_concurrent_delete_workspace_vs_move_conversation(self):
        """測試 19: 多執行緒併發 delete_workspace 與 move_conversation_to_workspace，絕不產生已刪資料夾仍有移入對話"""
        for round_idx in range(6):
            wid = self.ws_svc.create_workspace(name=f"併發移動測試夾-{round_idx}")["workspace"]["workspace_id"]
            self.conv_svc.create_conversation(title=f"夾內原對話-{round_idx}", workspace_id=wid)
            global_cids = [
                self.conv_svc.create_conversation(title=f"全域待移動-{round_idx}-{i}")["conversation"]["conversation_id"]
                for i in range(4)
            ]

            barrier = threading.Barrier(1 + len(global_cids))
            unexpected_errors = []

            def _deleter():
                try:
                    barrier.wait(timeout=5.0)
                    self.ws_svc.delete_workspace(wid)
                except Exception as exc:
                    unexpected_errors.append(f"deleter: {type(exc).__name__}: {exc}")

            def _mover(cid: str):
                try:
                    barrier.wait(timeout=5.0)
                    self.conv_svc.move_conversation_to_workspace(cid, wid)
                except ConversationValidationError:
                    pass  # 資料夾刪除後被正確拒絕
                except Exception as exc:
                    unexpected_errors.append(f"mover-{cid}: {type(exc).__name__}: {exc}")

            threads = [threading.Thread(target=_deleter)] + [
                threading.Thread(target=_mover, args=(c,)) for c in global_cids
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)
                self.assertFalse(t.is_alive(), f"Round {round_idx} 併發移動測試逾時（疑似死鎖）")

            self.assertEqual(unexpected_errors, [])
            self.assertEqual(self.ws_repo.load_workspace(wid)["workspace"]["status"], "deleted")

            # 驗證磁碟上所有主檔皆無任何對話指向已刪除的 wid，且所有原對話均完整存在
            self.conv_repo.verify_and_recover_index()
            for cid in global_cids:
                bundle = self.conv_repo.load_thread(cid)
                self.assertIsNotNone(bundle)
                self.assertIsNone(
                    bundle["conversation"].get("workspace_id"),
                    f"Round {round_idx} 移入對話 {cid} 不可殘留指向已刪除資料夾 {wid}",
                )
            self.assertEqual(self.conv_svc.list_conversations(include_deleted=True, workspace_id=wid), [])

    def test_20_concurrent_delete_workspace_vs_ask_followup(self):
        """測試 20: delete_workspace 與同一資料夾內既有對話之 ask_followup 併發執行，無死鎖且回覆與解綁皆完整成功"""
        wid = self.ws_svc.create_workspace(name="併發追問測試夾")["workspace"]["workspace_id"]
        c1 = self.conv_svc.ask_new_question(
            question="第一輪問題：什麼是條件機率？",
            subject="統計學",
            workspace_id=wid,
        )["conversation"]["conversation_id"]

        in_handler = threading.Event()
        delete_done = threading.Event()

        class _CoordinatedSlowQA:
            def answer_question(self, **kwargs):
                in_handler.set()
                # 等待 delete_workspace 於 AI 回覆生成期間完成解綁，驗證完全不互相阻塞
                delete_done.wait(timeout=5.0)
                return {
                    "status": "gemini_success",
                    "mode": kwargs.get("mode", "hybrid_tutor"),
                    "ai_source": kwargs.get("ai_source", "platform"),
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "used_gemini": True,
                    "answer": f"追問回覆：{kwargs.get('question', '')}",
                    "sources": [],
                }

        results = {}
        errors = []

        def _followup_worker():
            try:
                results["followup"] = self.conv_svc.ask_followup(
                    conversation_id=c1,
                    question="第二輪追問：如果 P(B)=0 呢？",
                    qa_service=_CoordinatedSlowQA(),
                )
            except Exception as exc:
                errors.append(f"followup: {type(exc).__name__}: {exc}")

        def _delete_worker():
            try:
                self.assertTrue(in_handler.wait(timeout=5.0), "ask_followup 未進入 QA handler")
                results["delete"] = self.ws_svc.delete_workspace(wid)
            except Exception as exc:
                errors.append(f"delete: {type(exc).__name__}: {exc}")
            finally:
                delete_done.set()

        t_follow = threading.Thread(target=_followup_worker)
        t_del = threading.Thread(target=_delete_worker)
        t_follow.start()
        t_del.start()
        t_follow.join(timeout=10.0)
        t_del.join(timeout=10.0)

        self.assertFalse(t_follow.is_alive(), "ask_followup 執行緒逾時（發生阻塞或死鎖）")
        self.assertFalse(t_del.is_alive(), "delete_workspace 執行緒逾時（發生阻塞或死鎖）")
        self.assertEqual(errors, [])

        # 驗證刪除與追問兩者皆成功，且對話已解綁至全域並保留全部 4 則訊息
        self.assertEqual(results["delete"]["workspace"]["status"], "deleted")
        self.assertEqual(results["followup"]["status"], "completed")
        loaded = self.conv_svc.get_conversation(c1)
        self.assertIsNone(loaded["conversation"]["workspace_id"])
        self.assertEqual(len(loaded["messages"]), 4)
        self.assertEqual(self.conv_svc.list_conversations(include_deleted=True, workspace_id=wid), [])

    def test_21_multithreaded_lock_order_no_deadlock_stress(self):
        """測試 21: 多執行緒混合壓力測試（delete／create／ask_new_question／move／ask_followup／rename），明確逾時驗證零死鎖"""
        wids = [
            self.ws_svc.create_workspace(name=f"壓力夾-{i}")["workspace"]["workspace_id"]
            for i in range(4)
        ]
        seed_cids = [
            self.conv_svc.ask_new_question(
                question=f"種子問題 {i}",
                subject="統計學",
                workspace_id=wids[i],
            )["conversation"]["conversation_id"]
            for i in range(4)
        ]
        movable_cids = [
            self.conv_svc.create_conversation(title=f"可移動對話-{i}")["conversation"]["conversation_id"]
            for i in range(4)
        ]

        barrier = threading.Barrier(12)
        unexpected_errors = []

        def _run_safely(label, fn):
            try:
                barrier.wait(timeout=5.0)
                fn()
            except (
                ConversationValidationError,
                WorkspaceValidationError,
                WorkspaceConflictError,
                WorkspaceNotFoundError,
            ):
                pass
            except Exception as exc:
                unexpected_errors.append(f"{label}: {type(exc).__name__}: {exc}")

        threads = [
            # 4 個刪除／改名執行緒
            threading.Thread(target=_run_safely, args=("del-0", lambda: self.ws_svc.delete_workspace(wids[0]))),
            threading.Thread(target=_run_safely, args=("del-1", lambda: self.ws_svc.delete_workspace(wids[1]))),
            threading.Thread(target=_run_safely, args=("del-2", lambda: self.ws_svc.delete_workspace(wids[2]))),
            threading.Thread(target=_run_safely, args=("ren-3", lambda: self.ws_svc.rename_workspace(wids[3], "壓力夾-3-改名"))),
            # 2 個新建對話執行緒
            threading.Thread(
                target=_run_safely,
                args=("create-0", lambda: self.conv_svc.create_conversation(title="壓力新建0", workspace_id=wids[0])),
            ),
            threading.Thread(
                target=_run_safely,
                args=("create-1", lambda: self.conv_svc.create_conversation(title="壓力新建1", workspace_id=wids[1])),
            ),
            # 2 個預生成 ID ask_new_question 執行緒
            threading.Thread(
                target=_run_safely,
                args=(
                    "asknew-0",
                    lambda: self.conv_svc.ask_new_question(
                        question="壓力預生成問題0",
                        conversation_id="stress-pre-0",
                        request_id="stress-req-0",
                        workspace_id=wids[0],
                    ),
                ),
            ),
            threading.Thread(
                target=_run_safely,
                args=(
                    "asknew-2",
                    lambda: self.conv_svc.ask_new_question(
                        question="壓力預生成問題2",
                        conversation_id="stress-pre-2",
                        request_id="stress-req-2",
                        workspace_id=wids[2],
                    ),
                ),
            ),
            # 2 個移動對話執行緒
            threading.Thread(
                target=_run_safely,
                args=("move-1", lambda: self.conv_svc.move_conversation_to_workspace(movable_cids[0], wids[1])),
            ),
            threading.Thread(
                target=_run_safely,
                args=("move-2", lambda: self.conv_svc.move_conversation_to_workspace(movable_cids[1], wids[2])),
            ),
            # 2 個既有對話追問執行緒
            threading.Thread(
                target=_run_safely,
                args=("follow-0", lambda: self.conv_svc.ask_followup(seed_cids[0], "壓力追問0")),
            ),
            threading.Thread(
                target=_run_safely,
                args=("follow-3", lambda: self.conv_svc.ask_followup(seed_cids[3], "壓力追問3")),
            ),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive(), "混合併發壓力測試逾時：偵測到潛在死鎖")

        self.assertEqual(unexpected_errors, [])

        # 驗證已刪除的 3 個資料夾絕無任何對話殘留指向
        self.conv_repo.verify_and_recover_index()
        deleted_wids = {wids[0], wids[1], wids[2]}
        for wid in deleted_wids:
            self.assertEqual(self.ws_repo.load_workspace(wid)["workspace"]["status"], "deleted")
            self.assertEqual(self.conv_svc.list_conversations(include_deleted=True, workspace_id=wid), [])
        for cid in self.conv_repo.list_thread_ids():
            b = self.conv_repo.load_thread(cid)
            self.assertNotIn(b["conversation"].get("workspace_id"), deleted_wids)

    def test_22_conversation_service_rejects_malformed_workspace_id_consistently(self):
        """測試 22: ConversationService 建立與移動對話對非法 workspace_id 格式一致拒絕"""
        c_global = self.conv_svc.create_conversation(title="格式檢查對話")["conversation"]["conversation_id"]
        for bad_wid in ("ws:bad", "ws*1", "ws?1", "../escape", ".hidden", "-lead", "a" * 129, 12345):
            with self.assertRaises(ConversationValidationError):
                self.conv_svc.create_conversation(title="非法ID建立", workspace_id=bad_wid)
            with self.assertRaises(ConversationValidationError):
                self.conv_svc.move_conversation_to_workspace(c_global, bad_wid)


if __name__ == "__main__":
    unittest.main()
