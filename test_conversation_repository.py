# test_conversation_repository.py
"""StudyFlow Phase 1A 專屬測試：對話資料模型、白名單驗證與 JSON Repository 儲存／復原機制

測試範圍嚴格限縮於 Phase 1A（不呼叫雲端 API，不使用正式資料目錄，使用暫存目錄隔離）。
"""

import json
import math
import os
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.config import CONVERSATION_STORAGE_DIR
from src.data.conversation_models import (
    SCHEMA_VERSION,
    build_classification,
    build_conversation,
    build_material_source_from_chunk,
    build_message,
    build_message_source,
    build_request_state,
    build_thread_bundle,
    generate_auto_title,
    map_qa_status,
    normalize_subject_key,
    validate_classification,
    validate_conversation,
    validate_message,
    validate_message_source,
    validate_thread_integrity,
)
from src.data.conversation_repository import JsonConversationRepository


class TestConversationRepositoryPhase1A(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = os.path.join(self.tmp_dir.name, "conversations")

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _make_sample_bundle(
        self,
        conv_id: str = "conv-001",
        title: str = "什麼是條件機率",
        status: str = "active",
        updated_at: str = "2026-12-12T10:00:00.000000Z",
        subject: str = "統計學(一)",
    ) -> dict:
        user_msg = build_message({
            "message_id": f"{conv_id}-u1",
            "conversation_id": conv_id,
            "sequence_no": 1,
            "role": "user",
            "content": "什麼是條件機率？",
            "request_id": f"{conv_id}-req1",
            "created_at": "2026-12-12T09:59:00.000000Z",
        })
        asst_msg = build_message({
            "message_id": f"{conv_id}-a1",
            "conversation_id": conv_id,
            "sequence_no": 2,
            "role": "assistant",
            "content": "條件機率是在事件 B 已發生下，事件 A 發生的機率。",
            "parent_message_id": user_msg["message_id"],
            "request_id": f"{conv_id}-req1",
            "raw_qa_status": "gemini_success",
            "mode": "hybrid_tutor",
            "ai_source": "platform",
            "provider": "openai",
            "model": "gpt-4o-mini",
            "used_gemini": True,
            "intent": {"primary_type": "concept", "sub_questions": ["什麼是條件機率"]},
            "quality_check": {"status": "passed", "warnings": []},
            "created_at": updated_at,
        })
        mat_src = build_material_source_from_chunk(
            {
                "material_id": "stat-pdf-1",
                "material_title": "機率2025.pdf",
                "file_type": "pdf",
                "location_type": "page",
                "page": 34,
                "section_index": None,
                "section_info": "第 34 頁",
                "content_type": "core_concept",
                "score": 2.3,
                "matched_keywords": ["條件機率"],
                "snippet": "條件機率定義為 P(A|B) = P(A∩B)/P(B)",
                "full_text": "這是一大段不應進入對話主檔的完整原文內容" * 20,
            },
            message_id=asst_msg["message_id"],
            conversation_id=conv_id,
            rank=1,
        )
        web_src = build_message_source({
            "source_id": f"{conv_id}-w1",
            "message_id": asst_msg["message_id"],
            "conversation_id": conv_id,
            "source_type": "web",
            "rank": 2,
            "url": "https://example.edu/conditional-probability",
            "web_title": "Conditional Probability Lecture Notes",
            "domain": "example.edu",
            "search_provider": "planned_provider",
            "trust_tier": "academic",
            "retrieved_at": updated_at,
            "snippet": "In probability theory, conditional probability measures...",
        })
        conv_cls = build_classification({
            "classification_id": f"{conv_id}-cls-c",
            "conversation_id": conv_id,
            "target_type": "conversation",
            "target_id": conv_id,
            "subject": subject,
            "unit": "機率",
            "concept": "條件機率",
            "confidence": 0.92,
            "source": "ai",
            "original_classification": {
                "subject": subject,
                "subject_key": "統計學",
                "unit": "機率",
                "concept": "條件機率",
                "confidence": 0.92,
                "source": "ai",
                "recorded_at": updated_at,
            },
        })
        msg_cls = build_classification({
            "classification_id": f"{conv_id}-cls-m",
            "conversation_id": conv_id,
            "target_type": "message",
            "target_id": user_msg["message_id"],
            "subject": subject,
            "unit": "機率",
            "concept": "條件機率定義",
            "confidence": 0.88,
            "source": "ai",
        })
        req_state = build_request_state({
            "request_id": f"{conv_id}-req1",
            "status": "completed",
            "user_message_id": user_msg["message_id"],
            "assistant_message_id": asst_msg["message_id"],
            "created_at": "2026-12-12T09:59:00.000000Z",
            "updated_at": updated_at,
        })
        conv = build_conversation({
            "conversation_id": conv_id,
            "title": title,
            "status": status,
            "subject_hint": subject,
            "default_mode": "hybrid_tutor",
            "message_count": 2,
            "last_message_preview": asst_msg["content"],
            "created_at": "2026-12-12T09:59:00.000000Z",
            "updated_at": updated_at,
            "archived_at": updated_at if status == "archived" else None,
            "deleted_at": updated_at if status == "deleted" else None,
        })
        return build_thread_bundle(
            conversation=conv,
            messages=[user_msg, asst_msg],
            sources=[mat_src, web_src],
            classifications=[conv_cls, msg_cls],
            requests={req_state["request_id"]: req_state},
        )

    def test_01_four_entities_and_request_state_models(self):
        """測試 1: 四大核心實體與輕量 requests 狀態資料結構建構及完整性通過"""
        bundle = self._make_sample_bundle()
        self.assertEqual(bundle["schema_version"], SCHEMA_VERSION)
        self.assertEqual(bundle["conversation"]["conversation_id"], "conv-001")
        self.assertEqual(len(bundle["messages"]), 2)
        self.assertEqual(len(bundle["sources"]), 2)
        self.assertEqual(len(bundle["classifications"]), 2)
        self.assertIn("conv-001-req1", bundle["requests"])
        self.assertEqual(bundle["requests"]["conv-001-req1"]["status"], "completed")

        # 驗證網路來源預留欄位與教材來源共存
        src_types = [s["source_type"] for s in bundle["sources"]]
        self.assertEqual(src_types, ["material", "web"])
        self.assertEqual(bundle["sources"][0]["citation_label"], "M1")
        self.assertEqual(bundle["sources"][1]["citation_label"], "W2")
        self.assertEqual(bundle["sources"][1]["trust_tier"], "academic")
        self.assertEqual(bundle["classifications"][0]["subject_key"], "統計學")

        integrity = validate_thread_integrity(bundle)
        self.assertTrue(integrity["valid"], f"應通過完整性驗證: {integrity['errors']}")
        self.assertEqual(integrity["errors"], [])

        # 驗證規則標題產生器
        self.assertEqual(generate_auto_title("什麼是條件機率？為什麼要除以 P(B)？"), "什麼是條件機率")
        self.assertEqual(generate_auto_title("   "), "未命名對話")

    def test_02_whitelist_excludes_sensitive_keys_and_full_text(self):
        """測試 2: 欄位白名單與巢狀過濾嚴格排除 API Key、Token、Password 與 full_text"""
        secret_key = "sk-super-secret-key-99999"
        secret_token = "bearer-secret-token-88888"

        conv = build_conversation({
            "conversation_id": "conv-sec",
            "title": "安全性測試",
            "api_key": secret_key,
            "personal_key": secret_key,
            "access_token": secret_token,
            "unknown_extra": "should-drop",
        })
        self.assertNotIn("api_key", conv)
        self.assertNotIn("personal_key", conv)
        self.assertNotIn("access_token", conv)
        self.assertNotIn("unknown_extra", conv)

        msg = build_message({
            "message_id": "m1",
            "conversation_id": "conv-sec",
            "sequence_no": 1,
            "role": "assistant",
            "content": "安全回答",
            "personal_key": secret_key,
            "authorization": secret_token,
            "full_text": "不應存入的全文",
            "intent": {
                "primary_type": "concept",
                "api_key": secret_key,
                "nested": {"token": secret_token, "password": "pw", "safe": "ok"},
            },
            "quality_check": {
                "status": "passed",
                "full_text": "巢狀全文也必須移除",
            },
        })
        serialized = json.dumps(msg, ensure_ascii=False)
        self.assertNotIn(secret_key, serialized)
        self.assertNotIn(secret_token, serialized)
        self.assertNotIn("full_text", serialized)
        self.assertEqual(msg["intent"]["nested"]["safe"], "ok")

        # DOCX 來源強制不存 full_text 且 page 必為 None
        docx_src = build_material_source_from_chunk(
            {
                "material_id": "docx-1",
                "material_title": "講義.docx",
                "file_type": "docx",
                "location_type": "paragraph",
                "page": 99,  # 即使誤傳頁碼，DOCX 仍強制歸 None
                "section_index": 3,
                "section_info": "第 4 段",
                "snippet": "段落摘錄",
                "full_text": "超大完整段落內容",
                "api_key": secret_key,
            },
            message_id="m1",
            conversation_id="conv-sec",
            rank=1,
        )
        self.assertNotIn("full_text", docx_src)
        self.assertNotIn("api_key", docx_src)
        self.assertIsNone(docx_src["page"])
        self.assertEqual(docx_src["section_index"], 3)

    def test_03_provider_agnostic_ai_status_fields(self):
        """測試 3: AI 服務紀錄採供應商中立欄位，不綁定 Gemini 命名"""
        self.assertEqual(map_qa_status("gemini_success"), "cloud_ai_success")
        self.assertEqual(map_qa_status("fallback_no_key"), "fallback_no_key")
        self.assertIsNone(map_qa_status(None))

        for prov, mdl, raw_st, used_flag, exp_st in [
            ("openai", "gpt-4o-mini", "gemini_success", True, "cloud_ai_success"),
            ("anthropic", "claude-3-5-haiku-latest", "gemini_success", True, "cloud_ai_success"),
            ("gemini", "gemini-1.5-flash", "fallback_api_error", False, "fallback_api_error"),
        ]:
            msg = build_message({
                "message_id": f"msg-{prov}",
                "conversation_id": "conv-ai",
                "sequence_no": 1,
                "role": "assistant",
                "content": "回答",
                "raw_qa_status": raw_st,
                "ai_source": "personal",
                "provider": prov,
                "model": mdl,
                "used_gemini": used_flag,
            })
            self.assertNotIn("used_gemini", msg)
            self.assertEqual(msg["used_cloud_ai"], used_flag)
            self.assertEqual(msg["response_status"], exp_st)
            self.assertEqual(msg["provider"], prov)
            self.assertEqual(msg["model"], mdl)
            self.assertEqual(msg["ai_source"], "personal")

    def test_04_polymorphic_classification_and_integrity_validation(self):
        """測試 4: 多型關聯 (target_type, target_id)、複合唯一性與外鍵參照完整性檢核"""
        # 1. 無效 target_type
        bad_type_bundle = self._make_sample_bundle("conv-bad-1")
        bad_type_bundle["classifications"][0]["target_type"] = "material"
        res_type = validate_thread_integrity(bad_type_bundle)
        self.assertFalse(res_type["valid"])

        # 2. 訊息分類指向不存在的 message_id（孤兒分類）
        orphan_cls_bundle = self._make_sample_bundle("conv-bad-2")
        orphan_cls_bundle["classifications"][1]["target_id"] = "non-existent-msg-id"
        res_orphan = validate_thread_integrity(orphan_cls_bundle)
        self.assertFalse(res_orphan["valid"])
        self.assertIn("conv-bad-2-cls-m", res_orphan["orphan_classifications"])

        # 3. 同一 (conversation_id, request_id, role) 重複出現於有效訊息
        dup_req_bundle = self._make_sample_bundle("conv-bad-3")
        dup_asst = dict(dup_req_bundle["messages"][1])
        dup_asst["message_id"] = "conv-bad-3-a2"
        dup_asst["sequence_no"] = 3
        dup_req_bundle["messages"].append(dup_asst)
        res_dup = validate_thread_integrity(dup_req_bundle)
        self.assertFalse(res_dup["valid"])
        self.assertTrue(any("複合唯一約束" in e for e in res_dup["errors"]))

        # 4. Repository.save_thread 必須拒絕寫入不合法的主檔
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        with self.assertRaises(ValueError):
            repo.save_thread(orphan_cls_bundle)
        self.assertFalse(repo.thread_exists("conv-bad-2"))

    def test_05_save_and_load_thread_atomic_write(self):
        """測試 5: JSON 主檔讀寫與單檔原子寫入（無殘留暫存檔、路徑穿越防護）"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        bundle = self._make_sample_bundle("conv-atomic-1")

        save_res = repo.save_thread(bundle)
        self.assertTrue(save_res["saved"])
        self.assertTrue(save_res["index_updated"])
        self.assertIsNone(save_res["index_error"])
        self.assertTrue(repo.thread_exists("conv-atomic-1"))

        # 確認無殘留 .tmp 暫存檔
        all_files = os.listdir(self.storage_dir) + os.listdir(repo.threads_dir)
        self.assertFalse(any(".tmp." in f for f in all_files))

        # 確認讀取還原與磁碟上無 full_text
        loaded = repo.load_thread("conv-atomic-1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["conversation"]["title"], "什麼是條件機率")
        self.assertEqual(len(loaded["messages"]), 2)
        self.assertEqual(loaded["sources"][0]["page"], 34)
        with open(os.path.join(repo.threads_dir, "conv-atomic-1.json"), "r", encoding="utf-8") as f:
            raw_disk_text = f.read()
        self.assertNotIn("full_text", raw_disk_text)

        # 路徑穿越 ID 防護
        self.assertIsNone(repo.load_thread("../evil"))
        self.assertFalse(repo.thread_exists("../evil"))

    def test_06_index_creation_and_full_rebuild_from_threads(self):
        """測試 6: index.json 由主檔建立與全量重建，支援排序與過濾軟刪除"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        repo.save_thread(self._make_sample_bundle("conv-old", title="舊對話", updated_at="2026-12-12T08:00:00.000000Z"))
        repo.save_thread(self._make_sample_bundle("conv-new", title="新對話", updated_at="2026-12-12T12:00:00.000000Z"))
        repo.save_thread(self._make_sample_bundle("conv-del", title="已刪除對話", status="deleted", updated_at="2026-12-12T13:00:00.000000Z"))

        # 刪除 index.json 後呼叫 rebuild_index() 從 threads/ 完整重建
        os.remove(repo.index_file)
        self.assertFalse(os.path.exists(repo.index_file))
        rebuilt = repo.rebuild_index()
        self.assertEqual(rebuilt["indexed_count"], 3)
        self.assertEqual(rebuilt["corrupt_files"], [])
        self.assertTrue(os.path.exists(repo.index_file))

        # 預設列出不含 deleted，依 updated_at 降冪排序
        active_entries = repo.list_index_entries(include_deleted=False)
        self.assertEqual([e["conversation_id"] for e in active_entries], ["conv-new", "conv-old"])
        self.assertEqual(active_entries[0]["classification"]["subject_key"], "統計學")

        # include_deleted=True 時包含已刪除對話
        all_entries = repo.list_index_entries(include_deleted=True)
        self.assertEqual([e["conversation_id"] for e in all_entries], ["conv-del", "conv-new", "conv-old"])

    def test_07_corrupt_index_and_corrupt_thread_backup(self):
        """測試 7: 損毀的 index.json 與損毀的個別對話主檔自動備份為 .corrupt.<ts>，不影響正常對話"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        repo.save_thread(self._make_sample_bundle("conv-good", title="正常對話"))

        # 1. 製造損毀的對話主檔與損毀的 index.json
        bad_thread_path = os.path.join(repo.threads_dir, "conv-broken.json")
        with open(bad_thread_path, "w", encoding="utf-8") as f:
            f.write("{broken json!!!")
        with open(repo.index_file, "w", encoding="utf-8") as f:
            f.write("not a json object")

        # 2. 重新啟動 Repository 觸發啟動一致性檢查與復原
        repo2 = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        report = repo2.last_recovery_report
        self.assertTrue(report["rebuilt_full"])
        self.assertEqual(report["total_indexed"], 1)
        self.assertEqual(len(report["corrupt_files"]), 2)
        for bkp in report["corrupt_files"]:
            self.assertTrue(os.path.exists(bkp))
            self.assertIn(".corrupt.", bkp)

        # 正常對話完好可讀，損毀主檔已移出
        self.assertIsNotNone(repo2.load_thread("conv-good"))
        self.assertFalse(os.path.exists(bad_thread_path))
        self.assertEqual([e["conversation_id"] for e in repo2.list_index_entries()], ["conv-good"])

    def test_08_temp_file_cleanup_on_startup(self):
        """測試 8: 啟動時自動清理 storage_dir 與 threads_dir 殘留的 .*.tmp.* 暫存檔"""
        os.makedirs(os.path.join(self.storage_dir, "threads"), exist_ok=True)
        stale_root_tmp = os.path.join(self.storage_dir, ".index.json.tmp.deadbeef")
        stale_thread_tmp = os.path.join(self.storage_dir, "threads", ".conv-1.json.tmp.cafebabe")
        with open(stale_root_tmp, "w", encoding="utf-8") as f:
            f.write("partial")
        with open(stale_thread_tmp, "w", encoding="utf-8") as f:
            f.write("partial")

        repo = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        self.assertFalse(os.path.exists(stale_root_tmp))
        self.assertFalse(os.path.exists(stale_thread_tmp))
        self.assertEqual(len(repo.last_recovery_report["cleaned_temp_files"]), 2)

    def test_09_verify_and_recover_orphan_stale_and_ghost_entries(self):
        """測試 9: verify_and_recover_index() 修復孤兒主檔、索引落後與幽靈索引"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        repo.save_thread(self._make_sample_bundle("conv-stale", title="最新標題", updated_at="2026-12-12T11:00:00.000000Z"))

        # 直接寫入一個孤兒主檔（模擬寫完主檔後程式中斷，尚未更新 index.json）
        orphan_bundle = self._make_sample_bundle("conv-orphan", title="中斷後孤兒對話")
        with open(os.path.join(repo.threads_dir, "conv-orphan.json"), "w", encoding="utf-8") as f:
            json.dump(orphan_bundle, f, ensure_ascii=False, indent=2)

        # 竄改 index.json：讓 conv-stale 落後為舊標題，並塞入一筆不存在主檔的 conv-ghost
        with open(repo.index_file, "r", encoding="utf-8") as f:
            idx = json.load(f)
        idx["conversations"]["conv-stale"]["title"] = "過期舊標題"
        idx["conversations"]["conv-ghost"] = {
            "conversation_id": "conv-ghost",
            "title": "不存在的幽靈對話",
            "status": "active",
            "updated_at": "2026-12-12T12:00:00.000000Z",
        }
        with open(repo.index_file, "w", encoding="utf-8") as f:
            json.dump(idx, f, ensure_ascii=False, indent=2)

        # 執行一致性檢查與復原
        report = repo.verify_and_recover_index()
        self.assertFalse(report["rebuilt_full"])
        self.assertEqual(report["recovered_added"], ["conv-orphan"])
        self.assertEqual(report["recovered_updated"], ["conv-stale"])
        self.assertEqual(report["removed_ghosts"], ["conv-ghost"])
        self.assertEqual(report["total_indexed"], 2)

        entries = {e["conversation_id"]: e for e in repo.list_index_entries()}
        self.assertIn("conv-orphan", entries)
        self.assertNotIn("conv-ghost", entries)
        self.assertEqual(entries["conv-stale"]["title"], "最新標題")

    def test_10_index_write_failure_preserves_main_thread_and_recovers(self):
        """測試 10: index.json 寫入失敗時，主檔仍完整保留，後續讀取自動補建索引"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        bundle = self._make_sample_bundle("conv-idx-fail", title="索引寫入失敗測試")

        with patch.object(repo, "_upsert_index_entry", side_effect=OSError("disk full on index")):
            res = repo.save_thread(bundle)

        self.assertTrue(res["saved"])
        self.assertFalse(res["index_updated"])
        self.assertIn("disk full", res["index_error"])
        # 主檔（唯一真實來源）必須完好保留並可直接讀取
        self.assertTrue(repo.thread_exists("conv-idx-fail"))
        loaded = repo.load_thread("conv-idx-fail")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["conversation"]["title"], "索引寫入失敗測試")

        # 解除錯誤後，呼叫 list_index_entries() 應因 _index_dirty 自動補建索引
        entries = repo.list_index_entries()
        self.assertEqual([e["conversation_id"] for e in entries], ["conv-idx-fail"])
        self.assertFalse(repo._index_dirty)

    def test_11_config_storage_dir_convention(self):
        """測試 11: src.config.CONVERSATION_STORAGE_DIR 遵循既有路徑慣例（data/local/conversations）"""
        norm_path = CONVERSATION_STORAGE_DIR.replace("\\", "/")
        self.assertTrue(norm_path.endswith("data/local/conversations"))

    # ===== 第二輪品質修正新增測試 =====

    def test_12_request_message_role_and_status_mismatch(self):
        """測試 12: Request 訊息角色錯置、parent_message_id 不一致與狀態矛盾皆被攔截"""
        # 1. user_message_id 與 assistant_message_id 角色對調
        swapped = self._make_sample_bundle("conv-role-swap")
        req = swapped["requests"]["conv-role-swap-req1"]
        req["user_message_id"], req["assistant_message_id"] = req["assistant_message_id"], req["user_message_id"]
        res_swap = validate_thread_integrity(swapped)
        self.assertFalse(res_swap["valid"])
        self.assertTrue(any("角色錯置" in e for e in res_swap["errors"]))

        # 2. completed 但缺少 assistant_message_id（必須視為 error，不可僅 warning）
        no_asst = self._make_sample_bundle("conv-no-asst")
        no_asst["requests"]["conv-no-asst-req1"]["assistant_message_id"] = None
        res_no_asst = validate_thread_integrity(no_asst)
        self.assertFalse(res_no_asst["valid"])
        self.assertTrue(any("completed" in e for e in res_no_asst["errors"]))

        # 3. pending 狀態卻關聯有效的 assistant 訊息
        bad_pending = self._make_sample_bundle("conv-bad-pend")
        bad_pending["requests"]["conv-bad-pend-req1"]["status"] = "pending"
        res_pend = validate_thread_integrity(bad_pending)
        self.assertFalse(res_pend["valid"])
        self.assertTrue(any("pending" in e for e in res_pend["errors"]))

        # 4. assistant 訊息的 parent_message_id 未指向該 request 的 user_message_id
        bad_parent = self._make_sample_bundle("conv-bad-parent")
        bad_parent["messages"][1]["parent_message_id"] = None
        res_parent = validate_thread_integrity(bad_parent)
        self.assertFalse(res_parent["valid"])
        self.assertTrue(any("parent_message_id" in e for e in res_parent["errors"]))

        # save_thread 亦拒絕寫入角色錯置的主檔
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        with self.assertRaises(ValueError):
            repo.save_thread(swapped)
        self.assertFalse(repo.thread_exists("conv-role-swap"))

    def test_13_request_id_mismatch_rejected_without_silent_overwrite(self):
        """測試 13: requests 鍵名與內部 request_id 不一致、或訊息 request_id 不一致皆被拒絕"""
        base = self._make_sample_bundle("conv-req-mis")
        # 1. build_thread_bundle 不得靜默覆蓋鍵名與內部 request_id 的差異
        with self.assertRaises(ValueError):
            build_thread_bundle(
                conversation=base["conversation"],
                messages=base["messages"],
                sources=base["sources"],
                classifications=base["classifications"],
                requests={
                    "req-key-A": {
                        "request_id": "req-key-B",
                        "status": "completed",
                        "user_message_id": base["messages"][0]["message_id"],
                        "assistant_message_id": base["messages"][1]["message_id"],
                    }
                },
            )

        # 2. user / assistant 訊息上的 request_id 與 requests 鍵不一致
        msg_mis = self._make_sample_bundle("conv-msg-req-mis")
        msg_mis["messages"][1]["request_id"] = "other-req-999"
        res = validate_thread_integrity(msg_mis)
        self.assertFalse(res["valid"])
        self.assertTrue(any("request_id" in e and "不一致" in e for e in res["errors"]))

    def test_14_duplicate_request_id_rejected(self):
        """測試 14: build_thread_bundle 與 validate_thread_integrity 皆攔截重複 request_id（含前後空白變體）"""
        base = self._make_sample_bundle("conv-dup-req")
        u_id = base["messages"][0]["message_id"]
        a_id = base["messages"][1]["message_id"]
        dup_requests = {
            "req-1": {"request_id": "req-1", "status": "completed", "user_message_id": u_id, "assistant_message_id": a_id},
            " req-1 ": {"request_id": "req-1", "status": "pending", "user_message_id": u_id, "assistant_message_id": None},
        }
        with self.assertRaises(ValueError):
            build_thread_bundle(
                conversation=base["conversation"],
                messages=base["messages"],
                sources=base["sources"],
                classifications=base["classifications"],
                requests=dup_requests,
            )

        # 直接傳給 validate_thread_integrity 也必須攔截
        raw_bundle = dict(base)
        raw_bundle["requests"] = dup_requests
        res = validate_thread_integrity(raw_bundle)
        self.assertFalse(res["valid"])
        self.assertTrue(any("重複的 request_id" in e for e in res["errors"]))

    def test_15_numeric_validation_rejects_bool_nan_and_infinity(self):
        """測試 15: 數值驗證拒絕 bool 被當成 int/float，並拒絕 NaN、Infinity 與 -Infinity"""
        # bool 作為整數／浮點數皆必須失敗
        bad_conv = build_conversation({"conversation_id": "c-bool", "title": "測試", "message_count": True})
        self.assertTrue(len(validate_conversation(bad_conv)) > 0)

        bad_msg = build_message({
            "message_id": "m-bool", "conversation_id": "c-bool", "sequence_no": True, "role": "user", "content": "hi"
        })
        self.assertTrue(len(validate_message(bad_msg)) > 0)

        bad_src_bool = build_message_source({
            "source_id": "s-bool", "message_id": "m1", "conversation_id": "c-bool",
            "source_type": "material", "material_title": "講義.pdf", "rank": True, "page": True, "score": False,
        })
        src_errs = validate_message_source(bad_src_bool)
        self.assertTrue(any("rank" in e for e in src_errs))
        self.assertTrue(any("page" in e for e in src_errs))
        self.assertTrue(any("score" in e for e in src_errs))

        bad_cls_bool = build_classification({
            "conversation_id": "c-bool", "target_type": "conversation", "target_id": "c-bool",
            "subject": "統計學", "confidence": True,
        })
        self.assertTrue(len(validate_classification(bad_cls_bool)) > 0)

        # NaN, +Infinity, -Infinity 在 score 與 confidence 皆必須失敗
        for bad_float in (math.nan, math.inf, -math.inf):
            src_nf = build_message_source({
                "source_id": "s-nf", "message_id": "m1", "conversation_id": "c-nf",
                "source_type": "material", "material_title": "講義.pdf", "rank": 1, "score": bad_float,
            })
            self.assertTrue(len(validate_message_source(src_nf)) > 0, f"score={bad_float} 應被拒絕")

            cls_nf = build_classification({
                "conversation_id": "c-nf", "target_type": "conversation", "target_id": "c-nf",
                "subject": "統計學", "confidence": bad_float,
            })
            self.assertTrue(len(validate_classification(cls_nf)) > 0, f"confidence={bad_float} 應被拒絕")

    def test_16_camelcase_and_kebabcase_sensitive_fields_filtered(self):
        """測試 16: camelCase、PascalCase、kebab-case 敏感欄位與 fullText 皆被嚴格排除"""
        secret_1 = "sk-camel-secret-111"
        secret_2 = "tok-kebab-secret-222"
        msg = build_message({
            "message_id": "m-camel",
            "conversation_id": "c-camel",
            "sequence_no": 1,
            "role": "assistant",
            "content": "一般回覆",
            "apiKey": secret_1,
            "personalKey": secret_1,
            "fullText": "不應存入的全文",
            "intent": {
                "primaryType": "concept",
                "apiKey": secret_1,
                "accessToken": secret_2,
                "clientSecret": secret_2,
                "auth-token": secret_2,
                "Password": "pw",
                "fullText": "巢狀 camelCase 全文",
                "nested": {"PersonalKey": secret_1, "keepMe": "safe-value"},
            },
        })
        dumped = json.dumps(msg, ensure_ascii=False)
        self.assertNotIn(secret_1, dumped)
        self.assertNotIn(secret_2, dumped)
        self.assertNotIn("fullText", dumped)
        self.assertNotIn("apiKey", dumped)
        self.assertNotIn("accessToken", dumped)
        self.assertEqual(msg["intent"]["nested"]["keepMe"], "safe-value")
        # 驗證獨立 normalize_subject_key 不依賴 MappingService 仍正確正規化
        self.assertEqual(normalize_subject_key("統計學(一)"), "統計學")
        self.assertEqual(normalize_subject_key("資料結構（二）"), "資料結構")

    def test_17_invalid_urls_and_source_field_validation(self):
        """測試 17: 不合法 URL 格式與來源類型欄位衝突皆被 validate_message_source 攔截"""
        for bad_url in (
            "javascript:alert(1)",
            "file:///etc/passwd",
            "ftp://example.com/file.pdf",
            "https:///no-host/path",
            "not-a-url",
            "https://example.com/has space",
        ):
            src = build_message_source({
                "source_id": "s-bad-url",
                "message_id": "m1",
                "conversation_id": "c1",
                "source_type": "web",
                "rank": 1,
                "url": bad_url,
            })
            errs = validate_message_source(src)
            self.assertTrue(any("URL" in e for e in errs), f"不合法 URL 應被攔截: {bad_url}")

        # web 來源缺少 url
        web_no_url = build_message_source({
            "source_id": "s-w-empty", "message_id": "m1", "conversation_id": "c1", "source_type": "web", "rank": 1,
        })
        self.assertTrue(any("web 來源必須提供" in e for e in validate_message_source(web_no_url)))

        # material 來源誤填 url
        mat_with_url = build_message_source({
            "source_id": "s-m-url", "message_id": "m1", "conversation_id": "c1",
            "source_type": "material", "material_title": "講義.pdf", "rank": 1, "url": "https://example.com",
        })
        self.assertTrue(any("material 來源不得填入" in e for e in validate_message_source(mat_with_url)))

    def test_18_conversation_id_with_double_dot_rejected_consistently(self):
        """測試 18: 含有 '..' 的對話 ID 在驗證、讀寫與 list_thread_ids() 中採一致規則拒絕"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        repo.save_thread(self._make_sample_bundle("conv-normal-1"))

        for bad_id in ("a..b", "conv..1", "../escape", ".."):
            with self.assertRaises(ValueError):
                repo._validate_conversation_id(bad_id)
            self.assertIsNone(repo.load_thread(bad_id))
            self.assertFalse(repo.thread_exists(bad_id))

        # 即使磁碟目錄中存在非法檔名 a..b.json，list_thread_ids() 必須略過，不可讓 rebuild_index() 崩潰
        bad_file = os.path.join(repo.threads_dir, "a..b.json")
        with open(bad_file, "w", encoding="utf-8") as f:
            f.write("{}")
        self.assertEqual(repo.list_thread_ids(), ["conv-normal-1"])
        rebuilt = repo.rebuild_index()
        self.assertEqual(rebuilt["indexed_count"], 1)

    def test_19_soft_delete_state_inconsistency_and_deleted_message_classification(self):
        """測試 19: Conversation／Message 軟刪除狀態不一致被攔截；指向已軟刪訊息的分類被明確標示"""
        # 1. Conversation: status=deleted 但 deleted_at=None
        bad_del_conv = build_conversation({
            "conversation_id": "c-del-bad", "title": "不一致", "status": "deleted", "deleted_at": None
        })
        self.assertTrue(any("軟刪除狀態不一致" in e for e in validate_conversation(bad_del_conv)))

        # 2. Conversation: status=active 但 deleted_at 有值
        bad_act_conv = build_conversation({
            "conversation_id": "c-act-bad", "title": "不一致", "status": "active",
            "deleted_at": "2026-12-12T10:00:00.000000Z",
        })
        self.assertTrue(any("軟刪除狀態不一致" in e for e in validate_conversation(bad_act_conv)))

        # 3. Message: is_deleted=True 但 deleted_at=None
        bad_del_msg = build_message({
            "message_id": "m-del-bad", "conversation_id": "c1", "sequence_no": 1,
            "role": "user", "content": "hi", "is_deleted": True, "deleted_at": None,
        })
        self.assertTrue(any("訊息軟刪除狀態不一致" in e for e in validate_message(bad_del_msg)))

        # 4. 合法軟刪訊息仍有 Classification 指向它：主檔可保存，但回報 soft_deleted_target_classifications 與 warning
        soft_bundle = self._make_sample_bundle("conv-soft-cls")
        soft_bundle["messages"][0]["is_deleted"] = True
        soft_bundle["messages"][0]["deleted_at"] = "2026-12-12T10:05:00.000000Z"
        soft_bundle["messages"][1]["is_deleted"] = True
        soft_bundle["messages"][1]["deleted_at"] = "2026-12-12T10:05:00.000000Z"
        integrity = validate_thread_integrity(soft_bundle)
        self.assertTrue(integrity["valid"], f"合法軟刪除主檔應可保留: {integrity['errors']}")
        self.assertEqual(integrity["soft_deleted_target_classifications"], ["conv-soft-cls-cls-m"])
        self.assertTrue(any("已軟刪除的訊息" in w for w in integrity["warnings"]))

    def test_20_file_permission_error_not_treated_as_corruption(self):
        """測試 20: 檔案讀取權限錯誤 (PermissionError) 絕不誤判為損毀或備份搬移原檔"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        repo.save_thread(self._make_sample_bundle("conv-perm-1", title="權限測試"))
        thread_path = os.path.join(repo.threads_dir, "conv-perm-1.json")

        real_open = open

        def _deny_thread_open(file, *args, **kwargs):
            if os.path.abspath(str(file)) == os.path.abspath(thread_path):
                raise PermissionError("access denied")
            return real_open(file, *args, **kwargs)

        # 1. load_thread 遇 PermissionError 應原樣拋出，且不可將原檔備份為 .corrupt.
        with patch("builtins.open", side_effect=_deny_thread_open):
            with self.assertRaises(PermissionError):
                repo.load_thread("conv-perm-1")
        self.assertTrue(os.path.exists(thread_path), "權限錯誤絕不可搬移或刪除原主檔")
        self.assertFalse(any(".corrupt." in f for f in os.listdir(repo.threads_dir)))

        # 2. verify_and_recover_index 遇 PermissionError 應保留原檔並記錄於 unreadable_files
        with patch("builtins.open", side_effect=_deny_thread_open):
            report = repo.verify_and_recover_index()
        self.assertTrue(os.path.exists(thread_path))
        self.assertEqual(report["corrupt_files"], [])
        self.assertEqual(len(report["unreadable_files"]), 1)
        self.assertTrue(repo._index_dirty)

        # 權限恢復後檔案可正常讀取
        self.assertIsNotNone(repo.load_thread("conv-perm-1"))

    def test_21_concurrent_index_updates_preserve_all_entries(self):
        """測試 21: 多執行緒並行儲存不同對話時，index.json 不會遺失任何對話條目"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        total_threads = 12
        errors = []
        barrier = threading.Barrier(total_threads)

        def _worker(idx: int):
            try:
                bundle = self._make_sample_bundle(
                    f"conv-conc-{idx:02d}",
                    title=f"並行對話 {idx}",
                    updated_at=f"2026-12-12T10:00:{idx:02d}.000000Z",
                )
                barrier.wait(timeout=5)
                res = repo.save_thread(bundle)
                if not (res["saved"] and res["index_updated"]):
                    errors.append(f"worker {idx} failed: {res}")
            except Exception as exc:
                errors.append(f"worker {idx} raised: {exc!r}")

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(total_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])
        entries = repo.list_index_entries()
        self.assertEqual(len(entries), total_threads)
        indexed_ids = {e["conversation_id"] for e in entries}
        expected_ids = {f"conv-conc-{i:02d}" for i in range(total_threads)}
        self.assertEqual(indexed_ids, expected_ids)

    def test_22_cleanup_temp_files_protects_active_and_grace_period_files(self):
        """測試 22: 暫存檔清理絕不誤刪進行中的寫入暫存檔或寬限期內新檔"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        active_tmp = os.path.abspath(os.path.join(repo.threads_dir, ".conv-live.json.tmp.999.active"))
        recent_tmp = os.path.abspath(os.path.join(repo.threads_dir, ".conv-new.json.tmp.999.recent"))
        with open(active_tmp, "w", encoding="utf-8") as f:
            f.write("writing...")
        with open(recent_tmp, "w", encoding="utf-8") as f:
            f.write("just created...")

        # 1. 模擬正在寫入的暫存檔（註冊於 _ACTIVE_TMP_PATHS）不可被清理
        with repo._ACTIVE_TMP_LOCK:
            repo._ACTIVE_TMP_PATHS.add(active_tmp)
        try:
            cleaned_with_grace = repo.cleanup_temp_files(min_age_seconds=60.0)
            self.assertEqual(cleaned_with_grace, [])
            self.assertTrue(os.path.exists(active_tmp))
            self.assertTrue(os.path.exists(recent_tmp))

            cleaned_now = repo.cleanup_temp_files(min_age_seconds=0.0)
            self.assertTrue(os.path.exists(active_tmp), "進行中的暫存檔絕不可被清理")
            self.assertFalse(os.path.exists(recent_tmp))
            self.assertEqual(cleaned_now, [recent_tmp])
        finally:
            with repo._ACTIVE_TMP_LOCK:
                repo._ACTIVE_TMP_PATHS.discard(active_tmp)

        # 解除進行中保護後即可正常清理
        cleaned_after = repo.cleanup_temp_files(min_age_seconds=0.0)
        self.assertEqual(cleaned_after, [active_tmp])
        self.assertFalse(os.path.exists(active_tmp))

    def test_23_index_includes_extra_labels_and_recovers_legacy_index(self):
        """測試 23: index.json 包含 extra_labels，且舊索引缺此欄位時可由既有復原機制自動補齊（不動舊主檔）"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        bundle = self._make_sample_bundle("conv-labels-1", title="標籤索引測試")
        bundle["classifications"][0]["extra_labels"] = ["期中必考", "老師強調"]
        repo.save_thread(bundle)

        entries = repo.list_index_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["classification"]["extra_labels"], ["期中必考", "老師強調"])

        # 模擬舊版 index.json（缺少 extra_labels 欄位），絕不修改 threads 主檔
        with open(repo.index_file, "r", encoding="utf-8") as f:
            raw_idx = json.load(f)
        raw_idx["conversations"]["conv-labels-1"]["classification"].pop("extra_labels", None)
        with open(repo.index_file, "w", encoding="utf-8") as f:
            json.dump(raw_idx, f, ensure_ascii=False, indent=2)

        report = repo.verify_and_recover_index()
        self.assertIn("conv-labels-1", report["recovered_updated"])
        recovered_entries = repo.list_index_entries()
        self.assertEqual(
            recovered_entries[0]["classification"]["extra_labels"],
            ["期中必考", "老師強調"],
        )

    def test_24_same_updated_at_sorting_stable_across_rebuild_index(self):
        """測試 24: updated_at 相同時，重建 index 與重啟載入前後排序完全一致"""
        repo = JsonConversationRepository(storage_dir=self.storage_dir)
        same_ts = "2026-12-12T12:00:00.000000Z"
        for cid in ("conv-c", "conv-a", "conv-d", "conv-b"):
            bundle = self._make_sample_bundle(cid, title=f"同時間對話 {cid}", updated_at=same_ts)
            repo.save_thread(bundle)

        before_ids = [e["conversation_id"] for e in repo.list_index_entries()]
        self.assertEqual(before_ids, ["conv-d", "conv-c", "conv-b", "conv-a"])

        repo.rebuild_index()
        after_rebuild_ids = [e["conversation_id"] for e in repo.list_index_entries()]
        self.assertEqual(after_rebuild_ids, before_ids)

        fresh_repo = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        after_reload_ids = [e["conversation_id"] for e in fresh_repo.list_index_entries()]
        self.assertEqual(after_reload_ids, before_ids)


if __name__ == "__main__":
    unittest.main()
