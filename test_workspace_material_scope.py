# test_workspace_material_scope.py
"""StudyFlow Phase 1F-3 Step 0 測試：Workspace 教材多對多關聯與白名單檢索隔離

驗證範圍（全數使用暫存目錄與本地資料，絕不呼叫雲端 API、絕不碰觸正式 data/）：
1. material_links 模型白名單驗證與 Phase 1F-1 舊主檔向後相容。
2. WorkspaceService 教材加入、冪等、多對多共用、移除、反查與 prune_material_links。
3. rename / archive / restore / delete 皆保留既有 material_links 不遺失。
4. MaterialScopeResolver 與 QAService 三態隔離：
   - 全域模式（allowed_material_ids=None）維持嚴格科目隔離。
   - 空 Workspace 白名單（allowed_material_ids=[]）嚴格回傳空結果，絕不回退全域。
   - 跨科多教材白名單精準命中授權教材，絕不洩漏未授權教材；單一 material_id 強制取交集。
5. ConversationService 與 WorkspaceService 端到端白名單自動解析與單向鎖併發安全。
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.config import WORKSPACE_STORAGE_DIR
from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import ConversationService, ConversationValidationError
from src.data.material_scope_resolver import MaterialScopeResolver
from src.data.qa_service import QAService
from src.data.workspace_models import (
    MAX_MATERIAL_LINK_NOTE_LENGTH,
    build_material_link,
    build_workspace,
    build_workspace_bundle,
    is_valid_material_id,
    validate_material_link,
    validate_workspace_bundle,
)
from src.data.workspace_repository import (
    DEFAULT_WORKSPACE_STORAGE_DIR,
    JsonWorkspaceRepository,
)
from src.data.workspace_service import (
    WorkspaceNotFoundError,
    WorkspaceService,
    WorkspaceValidationError,
)


def _sample_materials_and_contents():
    """建立橫跨兩科共 4 份隔離測試教材，供白名單與科目隔離驗證使用"""
    materials = [
        {
            "material_id": "mat-stat-1",
            "title": "機率2025.pdf",
            "original_filename": "機率2025.pdf",
            "subject": "統計學",
            "file_type": "PDF",
        },
        {
            "material_id": "mat-stat-2",
            "title": "迴歸分析講義.pdf",
            "original_filename": "迴歸分析講義.pdf",
            "subject": "統計學",
            "file_type": "PDF",
        },
        {
            "material_id": "mat-ds-1",
            "title": "Ch06-1_Stacks_堆疊.pdf",
            "original_filename": "Ch06-1_Stacks_堆疊.pdf",
            "subject": "資料結構",
            "file_type": "PDF",
        },
        {
            "material_id": "mat-ds-2",
            "title": "Ch07_Queues_佇列.pdf",
            "original_filename": "Ch07_Queues_佇列.pdf",
            "subject": "資料結構",
            "file_type": "PDF",
        },
    ]
    contents = {
        "mat-stat-1": {
            "file_type": "PDF",
            "pages": [
                {
                    "page": 34,
                    "text": "條件機率 (Conditional Probability) 定義：已知事件 B 發生時，事件 A 發生的機率為 P(A|B) = P(A ∩ B) / P(B)。",
                }
            ],
        },
        "mat-stat-2": {
            "file_type": "PDF",
            "pages": [
                {
                    "page": 12,
                    "text": "簡單線性迴歸與條件機率在預測模型中的應用：Conditional Probability 條件機率估計。",
                }
            ],
        },
        "mat-ds-1": {
            "file_type": "PDF",
            "pages": [
                {
                    "page": 2,
                    "text": "堆疊 (Stack) 是一種後進先出 (LIFO) 的線性資料結構，支援 push 與 pop 操作。",
                }
            ],
        },
        "mat-ds-2": {
            "file_type": "PDF",
            "pages": [
                {
                    "page": 5,
                    "text": "佇列 (Queue) 與堆疊 (Stack) 比較：Queue 為先進先出 (FIFO)，Stack 為後進先出。",
                }
            ],
        },
    }
    return materials, contents


class TestWorkspaceMaterialLinksAndScopeIsolation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_ws_mat_")
        self.ws_dir = os.path.join(self.temp_dir, "workspaces")
        self.conv_dir = os.path.join(self.temp_dir, "conversations")

        self.conv_repo = JsonConversationRepository(storage_dir=self.conv_dir, auto_recover=True)
        self.conv_svc = ConversationService(repository=self.conv_repo)
        self.ws_repo = JsonWorkspaceRepository(storage_dir=self.ws_dir, auto_recover=True)
        self.ws_svc = WorkspaceService(repository=self.ws_repo, conversation_service=self.conv_svc)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # ==================== 1. 設定、模型驗證與舊檔相容 ====================

    def test_01_config_storage_dir_and_material_link_model_validation(self):
        """測試 1: config.WORKSPACE_STORAGE_DIR 對齊，且 material_link 嚴格執行白名單與重複檢查"""
        self.assertEqual(os.path.abspath(DEFAULT_WORKSPACE_STORAGE_DIR), os.path.abspath(WORKSPACE_STORAGE_DIR))

        # 合法 material_id 與 link
        self.assertTrue(is_valid_material_id("mat-stat-1"))
        self.assertTrue(is_valid_material_id("a1b2c3d4_01.pdf"))
        for bad_mid in ("", "  ", "../secret", "a/b", "a\\b", " mat-1 "):
            self.assertFalse(is_valid_material_id(bad_mid))

        ok_link = build_material_link("mat-stat-1", note="期中考範圍")
        self.assertEqual(validate_material_link(ok_link), [])

        # 禁止保存 full_text 或敏感欄位
        bad_extra = dict(ok_link, full_text="禁止保存教材全文", api_key="sk-secret")
        self.assertTrue(any("未允許欄位" in e for e in validate_material_link(bad_extra)))

        # 備註超長
        long_note = build_material_link("mat-stat-1", note="N" * (MAX_MATERIAL_LINK_NOTE_LENGTH + 1))
        self.assertTrue(any("note" in e for e in validate_material_link(long_note)))

        # 同一 bundle 不允許重複 material_id
        ws = build_workspace({"workspace_id": "ws-dup-mat", "name": "測試資料夾"})
        dup_bundle = build_workspace_bundle(
            ws,
            material_links=[
                build_material_link("mat-stat-1"),
                build_material_link("mat-stat-1"),
            ],
        )
        res = validate_workspace_bundle(dup_bundle)
        self.assertFalse(res["valid"])
        self.assertTrue(any("重複" in e for e in res["errors"]))

    def test_02_backward_compatibility_with_legacy_phase1f1_bundle_without_material_links(self):
        """測試 2: Phase 1F-1 舊主檔（不含 material_links 鍵）可正常驗證、載入與重建索引"""
        legacy_ws = build_workspace({"workspace_id": "ws-legacy-1", "name": "舊版資料夾"})
        legacy_bundle = {
            "schema_version": 1,
            "workspace": legacy_ws,
        }
        self.assertTrue(validate_workspace_bundle(legacy_bundle)["valid"])

        # 直接寫入舊格式主檔到磁碟
        legacy_path = os.path.join(self.ws_repo.items_dir, "ws-legacy-1.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump(legacy_bundle, f, ensure_ascii=False, indent=2)

        report = self.ws_repo.verify_and_recover_index()
        self.assertEqual(report["corrupt_files"], [])
        self.assertIn("ws-legacy-1", report["recovered_added"])

        loaded = self.ws_repo.load_workspace("ws-legacy-1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["material_links"], [])

        entries = self.ws_svc.list_workspaces()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["material_ids"], [])
        self.assertEqual(entries[0]["material_count"], 0)
        self.assertEqual(self.ws_svc.get_workspace_material_ids("ws-legacy-1"), [])

    # ==================== 2. WorkspaceService 教材多對多關聯操作 ====================

    def test_03_add_remove_idempotent_and_many_to_many_sharing(self):
        """測試 3: 加入、冪等重複加入、單一教材跨多資料夾共用與單向移除互不影響"""
        w1 = self.ws_svc.create_workspace(name="統計期中")["workspace"]["workspace_id"]
        w2 = self.ws_svc.create_workspace(name="跨科專題")["workspace"]["workspace_id"]

        # 加入教材
        r1 = self.ws_svc.add_material_to_workspace(w1, "mat-stat-1", note="第 34 頁重點")
        self.assertTrue(r1["added"])
        self.assertFalse(r1["already_linked"])
        self.assertEqual(r1["material_ids"], ["mat-stat-1"])

        # 冪等重複加入不產生重複
        r_dup = self.ws_svc.add_material_to_workspace(w1, "mat-stat-1")
        self.assertFalse(r_dup["added"])
        self.assertTrue(r_dup["already_linked"])
        self.assertEqual(r_dup["material_ids"], ["mat-stat-1"])

        # 同一份教材可同時被 w1 與 w2 引用，w2 另外加入跨科教材
        self.ws_svc.add_material_to_workspace(w2, "mat-stat-1")
        self.ws_svc.add_material_to_workspace(w2, "mat-ds-1")
        self.assertEqual(self.ws_svc.get_workspace_material_ids(w2), ["mat-stat-1", "mat-ds-1"])

        # 反向查詢引用 mat-stat-1 的資料夾
        using = self.ws_svc.list_workspaces_using_material("mat-stat-1")
        self.assertEqual({e["workspace_id"] for e in using}, {w1, w2})

        # 從 w1 移除 mat-stat-1 不影響 w2
        rm1 = self.ws_svc.remove_material_from_workspace(w1, "mat-stat-1")
        self.assertTrue(rm1["removed"])
        self.assertEqual(self.ws_svc.get_workspace_material_ids(w1), [])
        self.assertEqual(self.ws_svc.get_workspace_material_ids(w2), ["mat-stat-1", "mat-ds-1"])

        # 重複移除為冪等
        rm_again = self.ws_svc.remove_material_from_workspace(w1, "mat-stat-1")
        self.assertFalse(rm_again["removed"])

        # 重新啟動 Repository 後持久化一致
        reloaded_repo = JsonWorkspaceRepository(storage_dir=self.ws_dir, auto_recover=True)
        reloaded_svc = WorkspaceService(repository=reloaded_repo)
        self.assertEqual(reloaded_svc.get_workspace_material_ids(w1), [])
        self.assertEqual(reloaded_svc.get_workspace_material_ids(w2), ["mat-stat-1", "mat-ds-1"])

    def test_04_lifecycle_operations_preserve_material_links_and_enforce_guards(self):
        """測試 4: rename / archive / restore 保留 material_links，封存／刪除資料夾阻擋異動，fail-closed 解析器"""
        wid = self.ws_svc.create_workspace(name="演算法複習")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(wid, "mat-ds-1", note="Stack")
        self.ws_svc.add_material_to_workspace(wid, "mat-ds-2", note="Queue")

        # rename 保留連結
        self.ws_svc.rename_workspace(wid, "資料結構複習")
        self.assertEqual(self.ws_svc.get_workspace_material_ids(wid), ["mat-ds-1", "mat-ds-2"])

        # archive 保留連結，但阻擋加入／移除，且 fail-closed resolver 回傳 []
        self.ws_svc.archive_workspace(wid)
        with self.assertRaises(WorkspaceValidationError):
            self.ws_svc.add_material_to_workspace(wid, "mat-stat-1")
        with self.assertRaises(WorkspaceValidationError):
            self.ws_svc.remove_material_from_workspace(wid, "mat-ds-1")
        self.assertEqual(self.ws_svc.resolve_allowed_material_ids(wid), [])
        self.assertEqual(
            self.ws_svc.get_workspace_material_ids(wid, include_archived=True),
            ["mat-ds-1", "mat-ds-2"],
        )

        # restore 後連結完整恢復
        self.ws_svc.restore_workspace(wid)
        self.assertEqual(self.ws_svc.get_workspace_material_ids(wid), ["mat-ds-1", "mat-ds-2"])
        self.assertEqual(self.ws_svc.resolve_allowed_material_ids(wid), ["mat-ds-1", "mat-ds-2"])

        # material_exists_validator 阻擋不存在教材
        with self.assertRaises(WorkspaceValidationError):
            self.ws_svc.add_material_to_workspace(
                wid,
                "mat-nonexistent",
                material_exists_validator=lambda mid: mid == "mat-ds-1",
            )

        # delete 後不再出現在預設反查，且 fail-closed resolver 回傳 []
        self.ws_svc.delete_workspace(wid)
        self.assertEqual(self.ws_svc.list_workspaces_using_material("mat-ds-1"), [])
        self.assertEqual(self.ws_svc.resolve_allowed_material_ids(wid), [])
        with self.assertRaises(WorkspaceNotFoundError):
            self.ws_svc.get_workspace_material_ids(wid)

    def test_05_prune_material_links_across_active_and_archived_preserves_archived_timestamps(self):
        """測試 5: prune_material_links 清理 active 與 archived 失效連結，且不竄改 archived 時間戳與 deleted 紀錄"""
        w_act = self.ws_svc.create_workspace(name="進行中資料夾")["workspace"]["workspace_id"]
        w_arc = self.ws_svc.create_workspace(name="封存資料夾")["workspace"]["workspace_id"]
        w_del = self.ws_svc.create_workspace(name="已刪資料夾")["workspace"]["workspace_id"]

        for w in (w_act, w_arc, w_del):
            self.ws_svc.add_material_to_workspace(w, "mat-stat-1")
            self.ws_svc.add_material_to_workspace(w, "mat-ds-1")

        self.ws_svc.archive_workspace(w_arc)
        arc_before = self.ws_svc.get_workspace(w_arc)
        self.ws_svc.delete_workspace(w_del)
        del_before = self.ws_svc.get_workspace(w_del, include_deleted=True)

        prune_res = self.ws_svc.prune_material_links("mat-stat-1")
        self.assertEqual(prune_res["pruned_count"], 2)
        self.assertEqual(set(prune_res["pruned_workspace_ids"]), {w_act, w_arc})

        # active 與 archived 皆僅剩 mat-ds-1
        self.assertEqual(self.ws_svc.get_workspace_material_ids(w_act), ["mat-ds-1"])
        self.assertEqual(
            self.ws_svc.get_workspace_material_ids(w_arc, include_archived=True),
            ["mat-ds-1"],
        )

        # archived 時間戳與狀態未被竄改
        arc_after = self.ws_svc.get_workspace(w_arc)
        self.assertEqual(arc_after["status"], "archived")
        self.assertEqual(arc_after["updated_at"], arc_before["updated_at"])
        self.assertEqual(arc_after["archived_at"], arc_before["archived_at"])

        # deleted 資料夾未被觸動
        del_after = self.ws_svc.get_workspace(w_del, include_deleted=True)
        self.assertEqual(del_after["updated_at"], del_before["updated_at"])

    # ==================== 3. MaterialScopeResolver 與 QAService 嚴格隔離 ====================

    def test_06_scope_resolver_global_vs_workspace_allowlist_and_intersection(self):
        """測試 6: MaterialScopeResolver 全域科目隔離、空清單零回退、跨科白名單、單一交集與懸空防禦"""
        materials, _ = _sample_materials_and_contents()

        # 1. 全域模式維持嚴格科目隔離
        g_stat = MaterialScopeResolver.filter_materials(materials, subject="統計學")
        self.assertEqual([m["material_id"] for m in g_stat], ["mat-stat-1", "mat-stat-2"])
        g_empty_subj = MaterialScopeResolver.filter_materials(materials, subject="")
        self.assertEqual(g_empty_subj, [])

        # 2. 空 Workspace 白名單即使給定 subject 也嚴格回傳 []（絕不回退全域）
        ws_empty = MaterialScopeResolver.resolve_scope(
            materials,
            subject="統計學",
            allowed_material_ids=[],
        )
        self.assertEqual(ws_empty["scope_mode"], "workspace_allowlist")
        self.assertTrue(ws_empty["is_empty_allowlist"])
        self.assertEqual(ws_empty["materials"], [])

        # 3. 跨科多教材白名單（可不指定 subject），只命中授權教材
        ws_cross = MaterialScopeResolver.filter_materials(
            materials,
            subject="",
            allowed_material_ids=["mat-stat-1", "mat-ds-1", "mat-dangling-999"],
        )
        self.assertEqual({m["material_id"] for m in ws_cross}, {"mat-stat-1", "mat-ds-1"})

        # 4. 單一 material_id 與白名單強制取交集（越權 ID 一律剔除）
        ws_in = MaterialScopeResolver.filter_materials(
            materials,
            material_id="mat-stat-1",
            allowed_material_ids=["mat-stat-1", "mat-ds-1"],
        )
        self.assertEqual([m["material_id"] for m in ws_in], ["mat-stat-1"])

        ws_out = MaterialScopeResolver.filter_materials(
            materials,
            material_id="mat-stat-2",
            allowed_material_ids=["mat-stat-1", "mat-ds-1"],
        )
        self.assertEqual(ws_out, [])

        # 5. 禁止傳入單一字串
        with self.assertRaises(ValueError):
            MaterialScopeResolver.normalize_allowed_material_ids("mat-stat-1")

    def test_07_qa_service_strict_workspace_allowlist_and_zero_fallback(self):
        """測試 7: QAService 在空 Workspace 絕不回退全域、在跨科白名單不洩漏外部教材、全域模式零回歸"""
        materials, contents = _sample_materials_and_contents()

        # 1. 空 Workspace 白名單：即使問條件機率且傳入 subject='統計學'，仍嚴格回傳空片段與 no_evidence
        empty_chunks = QAService.retrieve_relevant_chunks(
            question="什麼是條件機率？",
            subject="統計學",
            materials_override=materials,
            contents_override=contents,
            allowed_material_ids=[],
        )
        self.assertEqual(empty_chunks, [])

        empty_ans = QAService.answer_question(
            question="什麼是條件機率？",
            subject="統計學",
            mode="material_only",
            ai_source="personal",
            personal_key="",
            materials_override=materials,
            contents_override=contents,
            allowed_material_ids=[],
        )
        self.assertEqual(empty_ans["status"], "no_evidence")
        self.assertEqual(empty_ans["sources"], [])

        # 2. Workspace 僅允許 mat-stat-1 與 mat-ds-1：
        #    問條件機率時只會命中 mat-stat-1，絕不會洩漏同為統計學的 mat-stat-2
        stat_chunks = QAService.retrieve_relevant_chunks(
            question="什麼是條件機率 Conditional Probability？",
            subject="",
            materials_override=materials,
            contents_override=contents,
            allowed_material_ids=["mat-stat-1", "mat-ds-1"],
        )
        self.assertTrue(stat_chunks)
        self.assertEqual({c["material_id"] for c in stat_chunks}, {"mat-stat-1"})

        #    問 Stack 時命中 mat-ds-1，絕不洩漏 mat-ds-2
        ds_chunks = QAService.retrieve_relevant_chunks(
            question="什麼是 Stack 堆疊 LIFO？",
            subject="",
            materials_override=materials,
            contents_override=contents,
            allowed_material_ids=["mat-stat-1", "mat-ds-1"],
        )
        self.assertTrue(ds_chunks)
        self.assertEqual({c["material_id"] for c in ds_chunks}, {"mat-ds-1"})

        #    越權指定未在白名單的 mat-stat-2 -> 回傳空清單
        blocked = QAService.retrieve_relevant_chunks(
            question="什麼是條件機率？",
            subject="統計學",
            material_id="mat-stat-2",
            materials_override=materials,
            contents_override=contents,
            allowed_material_ids=["mat-stat-1"],
        )
        self.assertEqual(blocked, [])

        # 3. 全域模式（allowed_material_ids=None）維持原有嚴格科目隔離
        global_stat = QAService.retrieve_relevant_chunks(
            question="什麼是條件機率 Conditional Probability？",
            subject="統計學",
            materials_override=materials,
            contents_override=contents,
        )
        self.assertEqual({c["material_id"] for c in global_stat}, {"mat-stat-1", "mat-stat-2"})

        global_no_subj = QAService.retrieve_relevant_chunks(
            question="什麼是條件機率？",
            subject="",
            materials_override=materials,
            contents_override=contents,
        )
        self.assertEqual(global_no_subj, [])

    # ==================== 4. ConversationService + WorkspaceService 端到端隔離 ====================

    def test_08_conversation_service_auto_enforces_workspace_material_allowlist(self):
        """測試 8: ConversationService 依對話 workspace_id 自動解析白名單，追問與動態移除教材立即生效"""
        materials, contents = _sample_materials_and_contents()
        ws_empty = self.ws_svc.create_workspace(name="空白資料夾")["workspace"]["workspace_id"]
        ws_stat = self.ws_svc.create_workspace(name="條件機率專區")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_stat, "mat-stat-1")

        # 1. 空資料夾新提問（material_only）：絕不回退全域統計教材
        res_empty = self.conv_svc.ask_new_question(
            question="什麼是條件機率？",
            subject="統計學",
            mode="material_only",
            ai_source="personal",
            personal_key="",
            workspace_id=ws_empty,
            materials_override=materials,
            contents_override=contents,
            qa_service=QAService,
        )
        self.assertEqual(res_empty["status"], "completed")
        self.assertEqual(res_empty["sources"], [])
        self.assertEqual(res_empty["assistant_message"]["response_status"], "no_evidence")

        # 2. 有授權 mat-stat-1 的資料夾新提問：只命中 mat-stat-1，不命中 mat-stat-2
        res_ok = self.conv_svc.ask_new_question(
            question="什麼是條件機率 Conditional Probability？",
            subject="統計學",
            mode="material_only",
            ai_source="personal",
            personal_key="",
            workspace_id=ws_stat,
            materials_override=materials,
            contents_override=contents,
            qa_service=QAService,
        )
        self.assertEqual(res_ok["status"], "completed")
        cid = res_ok["conversation"]["conversation_id"]
        self.assertTrue(res_ok["sources"])
        self.assertEqual({s["material_id"] for s in res_ok["sources"]}, {"mat-stat-1"})

        # 3. 追問時即使呼叫端嘗試傳入越權 allowed_material_ids=["mat-stat-2"]，後端仍強制與資料夾白名單取交集 -> 空
        res_widen_blocked = self.conv_svc.ask_followup(
            conversation_id=cid,
            question="再說明一次條件機率",
            mode="material_only",
            ai_source="personal",
            personal_key="",
            allowed_material_ids=["mat-stat-2"],
            materials_override=materials,
            contents_override=contents,
            qa_service=QAService,
        )
        self.assertEqual(res_widen_blocked["sources"], [])
        self.assertEqual(res_widen_blocked["assistant_message"]["response_status"], "no_evidence")

        # 4. 將 mat-stat-1 從資料夾移除後，後續追問立即不再檢索到該教材
        self.ws_svc.remove_material_from_workspace(ws_stat, "mat-stat-1")
        res_after_rm = self.conv_svc.ask_followup(
            conversation_id=cid,
            question="條件機率的公式是什麼？",
            mode="material_only",
            ai_source="personal",
            personal_key="",
            materials_override=materials,
            contents_override=contents,
            qa_service=QAService,
        )
        self.assertEqual(res_after_rm["sources"], [])
        self.assertEqual(res_after_rm["assistant_message"]["response_status"], "no_evidence")

        # 5. 全域對話（workspace_id=None）仍維持正常科目隔離，命中同科全部兩份教材
        res_global = self.conv_svc.ask_new_question(
            question="什麼是條件機率 Conditional Probability？",
            subject="統計學",
            mode="material_only",
            ai_source="personal",
            personal_key="",
            workspace_id=None,
            materials_override=materials,
            contents_override=contents,
            qa_service=QAService,
        )
        self.assertEqual({s["material_id"] for s in res_global["sources"]}, {"mat-stat-1", "mat-stat-2"})

        # 6. 非法字串型別 allowed_material_ids 驗證拒絕
        with self.assertRaises(ConversationValidationError):
            self.conv_svc.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                allowed_material_ids="mat-stat-1",  # type: ignore[arg-type]
                qa_service=QAService,
            )

    def test_09_concurrent_material_updates_and_followup_no_deadlock(self):
        """測試 9: 併發執行教材連結異動與 Workspace 追問不發生死鎖，維持單向鎖順序"""
        materials, contents = _sample_materials_and_contents()
        wid = self.ws_svc.create_workspace(name="併發測試資料夾")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(wid, "mat-stat-1")

        first = self.conv_svc.ask_new_question(
            question="什麼是條件機率？",
            subject="統計學",
            mode="material_only",
            ai_source="personal",
            personal_key="",
            workspace_id=wid,
            materials_override=materials,
            contents_override=contents,
            qa_service=QAService,
        )
        cid = first["conversation"]["conversation_id"]
        errors = []

        def _toggle_materials():
            try:
                for _ in range(5):
                    self.ws_svc.add_material_to_workspace(wid, "mat-ds-1")
                    self.ws_svc.remove_material_from_workspace(wid, "mat-ds-1")
            except Exception as exc:
                errors.append(exc)

        def _run_followups():
            try:
                for i in range(4):
                    self.conv_svc.ask_followup(
                        conversation_id=cid,
                        question=f"請再解釋條件機率 #{i}",
                        mode="material_only",
                        ai_source="personal",
                        personal_key="",
                        materials_override=materials,
                        contents_override=contents,
                        qa_service=QAService,
                    )
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_toggle_materials)
        t2 = threading.Thread(target=_run_followups)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        self.assertFalse(t1.is_alive(), "教材連結更新執行緒發生死鎖或逾時")
        self.assertFalse(t2.is_alive(), "追問執行緒發生死鎖或逾時")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
