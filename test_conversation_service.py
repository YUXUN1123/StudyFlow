# test_conversation_service.py
"""StudyFlow Phase 1B 專屬測試：ConversationService 核心、Request 狀態機與雙層併發控制

所有測試使用暫存目錄與 Mock handler，絕不呼叫雲端 API，亦不碰觸正式資料目錄。
"""

import os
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
    ConversationNotFoundError,
    ConversationService,
    ConversationValidationError,
)


class TestConversationServicePhase1B(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = os.path.join(self.tmp_dir.name, "conversations")
        self.repo = JsonConversationRepository(storage_dir=self.storage_dir)
        self.service = ConversationService(repository=self.repo)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_01_create_get_list_and_update_conversation(self):
        """測試 1: 建立、讀取、列出與更新對話（含標題來源保護與科目正規化）"""
        created = self.service.create_conversation(
            first_question="什麼是條件機率？為什麼要除以 P(B)？",
            subject_hint="統計學(一)",
            default_mode="hybrid_tutor",
        )
        conv = created["conversation"]
        cid = conv["conversation_id"]
        self.assertEqual(conv["title"], "什麼是條件機率")
        self.assertEqual(conv["title_source"], "auto_rule")
        self.assertEqual(conv["status"], "active")
        self.assertEqual(created["classification"]["subject_key"], "統計學")

        # 讀取單一對話
        loaded = self.service.get_conversation(cid)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["conversation"]["conversation_id"], cid)
        self.assertEqual(loaded["messages"], [])

        # 重複 conversation_id 必須拒絕
        with self.assertRaises(ConversationValidationError):
            self.service.create_conversation(conversation_id=cid, title="重複")

        # 使用者更新標題後，auto_rule 不可再覆蓋使用者手動命名
        upd1 = self.service.update_conversation(cid, title="我的統計筆記", summary="條件機率重點")
        self.assertEqual(upd1["conversation"]["title"], "我的統計筆記")
        self.assertEqual(upd1["conversation"]["title_source"], "user")
        self.assertEqual(upd1["conversation"]["summary"], "條件機率重點")

        upd2 = self.service.update_conversation(cid, title="自動標題", title_source="auto_rule")
        self.assertEqual(upd2["conversation"]["title"], "我的統計筆記")

        # 列表查詢
        listing = self.service.list_conversations(status="active")
        self.assertEqual(len(listing), 1)
        self.assertEqual(listing[0]["conversation_id"], cid)
        self.assertEqual(listing[0]["title"], "我的統計筆記")

    def test_02_add_user_and_assistant_messages_with_sources(self):
        """測試 2: 新增使用者訊息、供應商中立 AI 回覆與教材／網路來源（丟棄 full_text）"""
        cid = self.service.create_conversation(title="資料結構提問")["conversation"]["conversation_id"]

        u_res = self.service.add_user_message(cid, "什麼是 Stack？", request_id="req-stack-1", mode="hybrid_tutor")
        u_msg = u_res["message"]
        self.assertEqual(u_msg["role"], "user")
        self.assertEqual(u_msg["sequence_no"], 1)

        a_res = self.service.add_assistant_message(
            conversation_id=cid,
            content="Stack 是後進先出 (LIFO) 的資料結構。",
            parent_message_id=u_msg["message_id"],
            request_id="req-stack-1",
            response_status="cloud_ai_success",
            mode="hybrid_tutor",
            ai_source="platform",
            provider="openai",
            model="gpt-4o-mini",
            used_cloud_ai=True,
            sources=[
                {
                    "source_type": "material",
                    "material_id": "ds-1",
                    "material_title": "Ch06-1_Stacks.pdf",
                    "file_type": "pdf",
                    "location_type": "page",
                    "page": 2,
                    "section_info": "第 2 頁",
                    "score": 2.3,
                    "snippet": "Stack 是一種 LIFO 資料結構",
                    "full_text": "這段完整全文不可進入持久化主檔",
                },
                {
                    "source_type": "web",
                    "url": "https://en.wikipedia.org/wiki/Stack_(abstract_data_type)",
                    "web_title": "Stack (abstract data type)",
                    "domain": "en.wikipedia.org",
                    "trust_tier": "reference",
                    "snippet": "In computer science, a stack is an abstract data type...",
                },
            ],
        )
        a_msg = a_res["message"]
        self.assertEqual(a_msg["sequence_no"], 2)
        self.assertEqual(a_msg["parent_message_id"], u_msg["message_id"])
        self.assertEqual(a_msg["provider"], "openai")
        self.assertEqual(len(a_res["sources"]), 2)
        self.assertNotIn("full_text", a_res["sources"][0])

        # 取得含來源的訊息清單與歷史問答配對
        msgs = self.service.get_messages(cid, include_sources=True)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(len(msgs[1]["sources"]), 2)
        self.assertEqual(msgs[1]["sources"][0]["page"], 2)
        self.assertEqual(msgs[1]["sources"][1]["source_type"], "web")

        hist = self.service.get_conversation_history(cid, max_turns=5)
        self.assertEqual(hist, [{"user": "什麼是 Stack？", "assistant": "Stack 是後進先出 (LIFO) 的資料結構。"}])

    def test_03_message_ordering_strictly_by_sequence_no(self):
        """測試 3: 多輪訊息嚴格依 sequence_no 排序（不受相同時間戳影響）"""
        cid = self.service.create_conversation(title="排序測試")["conversation"]["conversation_id"]
        same_ts = "2026-12-12T10:00:00.000000Z"

        with patch("src.data.conversation_service.utc_now_iso", return_value=same_ts):
            u1 = self.service.add_user_message(cid, "第一題")["message"]
            a1 = self.service.add_assistant_message(cid, "第一答", parent_message_id=u1["message_id"])["message"]
            u2 = self.service.add_user_message(cid, "第二題")["message"]
            a2 = self.service.add_assistant_message(cid, "第二答", parent_message_id=u2["message_id"])["message"]

        msgs = self.service.get_messages(cid)
        self.assertEqual([m["sequence_no"] for m in msgs], [1, 2, 3, 4])
        self.assertEqual([m["content"] for m in msgs], ["第一題", "第一答", "第二題", "第二答"])
        self.assertEqual(a1["parent_message_id"], u1["message_id"])
        self.assertEqual(a2["parent_message_id"], u2["message_id"])

        hist_1 = self.service.get_conversation_history(cid, max_turns=1)
        self.assertEqual(hist_1, [{"user": "第二題", "assistant": "第二答"}])

    def test_04_request_pending_to_completed_lifecycle(self):
        """測試 4: Request pending → completed 完整狀態轉換（完成前絕不標記 completed）"""
        cid = self.service.create_conversation(title="生命週期測試")["conversation"]["conversation_id"]

        b_res = self.service.begin_request(cid, "什麼是貝氏定理？", request_id="req-bayes-1")
        self.assertEqual(b_res["action"], "execute")
        self.assertEqual(b_res["request"]["status"], "pending")
        self.assertIsNone(b_res["request"]["assistant_message_id"])

        # 從磁碟確認已保存 pending 與 user 訊息，且尚未 completed
        persisted_req = self.service.get_request_state(cid, "req-bayes-1")
        self.assertEqual(persisted_req["status"], "pending")
        self.assertEqual(persisted_req["user_message_id"], b_res["user_message"]["message_id"])

        # 完成請求
        c_res = self.service.complete_request(
            conversation_id=cid,
            request_id="req-bayes-1",
            assistant_content="貝氏定理用於更新條件機率。",
            response_status="cloud_ai_success",
            provider="anthropic",
            model="claude-3-5-haiku-latest",
            used_cloud_ai=True,
        )
        self.assertFalse(c_res["reused_existing"])
        self.assertEqual(c_res["request"]["status"], "completed")
        self.assertEqual(c_res["request"]["assistant_message_id"], c_res["assistant_message"]["message_id"])
        self.assertEqual(self.service.get_request_state(cid, "req-bayes-1")["status"], "completed")

    def test_05_request_pending_to_failed_preserves_error(self):
        """測試 5: Request pending → failed 保留使用者訊息、失敗狀態與錯誤資訊"""
        cid = self.service.create_conversation(title="失敗狀態測試")["conversation"]["conversation_id"]

        def _failing_handler(user_msg, conv):
            raise RuntimeError("upstream service HTTP 503")

        res = self.service.execute_request(
            conversation_id=cid,
            user_content="請解釋中央極限定理",
            handler=_failing_handler,
            request_id="req-fail-1",
        )
        self.assertEqual(res["status"], "failed")
        self.assertIsNone(res["assistant_message"])
        self.assertEqual(res["request"]["status"], "failed")
        self.assertIn("HTTP 503", res["request"]["error_message"])

        # 驗證磁碟狀態：user 訊息已保留，無 assistant 訊息，request 狀態為 failed
        loaded = self.service.get_conversation(cid)
        self.assertEqual(len(loaded["messages"]), 1)
        self.assertEqual(loaded["messages"][0]["role"], "user")
        self.assertEqual(loaded["requests"]["req-fail-1"]["status"], "failed")
        self.assertIn("HTTP 503", loaded["requests"]["req-fail-1"]["error_message"])

    def test_06_failed_request_safe_retry_reuses_user_and_keeps_error_record(self):
        """測試 6: failed Request 使用相同 request_id 安全重試，不重複建 user 訊息且不破壞既有失敗紀錄"""
        cid = self.service.create_conversation(title="失敗重試測試")["conversation"]["conversation_id"]
        attempt = {"count": 0}

        def _flaky_handler(user_msg, conv):
            attempt["count"] += 1
            if attempt["count"] == 1:
                raise RuntimeError("first error: timeout")
            if attempt["count"] == 2:
                raise RuntimeError("second error: 503")
            return {
                "content": "第三次重試成功回覆。",
                "response_status": "cloud_ai_success",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_cloud_ai": True,
            }

        # 第 1 次失敗
        r1 = self.service.execute_request(cid, "解釋正規化", _flaky_handler, request_id="req-retry-1")
        self.assertEqual(r1["status"], "failed")
        orig_user_id = r1["user_message"]["message_id"]

        # 第 2 次重試仍失敗：必須重用原 user_message_id，且保留第一次與第二次失敗紀錄
        r2 = self.service.execute_request(cid, "解釋正規化", _flaky_handler, request_id="req-retry-1")
        self.assertEqual(r2["status"], "failed")
        self.assertTrue(r2["retried"])
        self.assertEqual(r2["user_message"]["message_id"], orig_user_id)
        self.assertIn("first error: timeout", r2["request"]["error_message"])
        self.assertIn("second error: 503", r2["request"]["error_message"])

        # 第 3 次重試成功：仍重用原 user_message_id，產生唯一有效 assistant，且先前錯誤紀錄不被抹除
        r3 = self.service.execute_request(cid, "解釋正規化", _flaky_handler, request_id="req-retry-1")
        self.assertEqual(r3["status"], "completed")
        self.assertTrue(r3["retried"])
        self.assertEqual(r3["user_message"]["message_id"], orig_user_id)
        self.assertEqual(r3["assistant_message"]["parent_message_id"], orig_user_id)
        self.assertIn("first error: timeout", r3["request"]["error_message"])

        # 對話中只能有 1 則 user 與 1 則 assistant
        msgs = self.service.get_messages(cid)
        self.assertEqual(len(msgs), 2)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

    def test_07_completed_request_duplicate_submission_and_no_request_id_behavior(self):
        """測試 7: completed Request 重複提交直接回傳既有結果不重跑；未傳 request_id 產生新值不做時間窗去重"""
        cid = self.service.create_conversation(title="冪等測試")["conversation"]["conversation_id"]
        calls = {"n": 0}

        def _counting_handler(user_msg, conv):
            calls["n"] += 1
            return {
                "content": f"第 {calls['n']} 次產生回覆",
                "response_status": "cloud_ai_success",
                "provider": "openai",
                "used_cloud_ai": True,
            }

        r1 = self.service.execute_request(cid, "什麼是索引？", _counting_handler, request_id="req-idem-1")
        r2 = self.service.execute_request(cid, "什麼是索引？", _counting_handler, request_id="req-idem-1")
        self.assertEqual(calls["n"], 1, "completed 的 request_id 不可再次執行 handler")
        self.assertFalse(r1["reused_existing"])
        self.assertTrue(r2["reused_existing"])
        self.assertEqual(r1["assistant_message"]["message_id"], r2["assistant_message"]["message_id"])

        # 未傳 request_id 時，即使立刻重問相同內容也不做時間窗去重，各自產生獨立 request_id
        r3 = self.service.execute_request(cid, "什麼是索引？", _counting_handler)
        r4 = self.service.execute_request(cid, "什麼是索引？", _counting_handler)
        self.assertNotEqual(r3["request_id"], r4["request_id"])
        self.assertEqual(calls["n"], 3)
        self.assertEqual(len(self.service.get_messages(cid)), 6)

    def test_08_concurrent_same_request_id_executes_once(self):
        """測試 8: 相同 request_id 併發請求時，Request Lock 保證只執行一次 handler 且無重複訊息"""
        cid = self.service.create_conversation(title="同請求併發測試")["conversation"]["conversation_id"]
        worker_count = 6
        barrier = threading.Barrier(worker_count)
        calls = {"n": 0}
        calls_lock = threading.Lock()
        results = []
        errors = []

        def _slow_handler(user_msg, conv):
            with calls_lock:
                calls["n"] += 1
            time.sleep(0.05)
            return {
                "content": "唯一回覆內容",
                "response_status": "cloud_ai_success",
                "provider": "openai",
                "used_cloud_ai": True,
            }

        def _worker():
            try:
                barrier.wait(timeout=5)
                res = self.service.execute_request(
                    cid, "同時送出的問題", _slow_handler, request_id="req-race-1"
                )
                results.append(res)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(worker_count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), worker_count)
        self.assertEqual(calls["n"], 1, "同一 request_id 併發時 handler 僅可執行一次")
        asst_ids = {r["assistant_message"]["message_id"] for r in results}
        self.assertEqual(len(asst_ids), 1)
        self.assertEqual(sum(1 for r in results if not r["reused_existing"]), 1)
        self.assertEqual(sum(1 for r in results if r["reused_existing"]), worker_count - 1)
        self.assertEqual(len(self.service.get_messages(cid)), 2)

        # 確認引用計數鎖已完全釋放，不殘留記憶體項目
        self.assertEqual(len(self.service._request_locks._entries), 0)
        self.assertEqual(len(self.service._conversation_locks._entries), 0)

    def test_09_concurrent_different_conversations_do_not_block_each_other(self):
        """測試 9: 不同對話的並行操作互不阻塞，且各自資料與索引完整保存"""
        c1 = self.service.create_conversation(title="對話 A")["conversation"]["conversation_id"]
        c2 = self.service.create_conversation(title="對話 B")["conversation"]["conversation_id"]

        entered_both = threading.Barrier(2)
        overlap_confirmed = {"ok": False}
        errors = []

        def _parallel_handler(user_msg, conv):
            # 若兩段不同對話被全域大鎖互相阻塞，此 Barrier 會逾時失敗
            entered_both.wait(timeout=3)
            overlap_confirmed["ok"] = True
            return {
                "content": f"回覆給 {conv['title']}",
                "response_status": "cloud_ai_success",
                "provider": "openai",
                "used_cloud_ai": True,
            }

        def _run(cid: str, req_id: str):
            try:
                self.service.execute_request(cid, "並行問題", _parallel_handler, request_id=req_id)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_run, args=(c1, "req-a"))
        t2 = threading.Thread(target=_run, args=(c2, "req-b"))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertTrue(overlap_confirmed["ok"], "不同對話的請求必須可並行執行而不互相阻塞")
        self.assertEqual(len(self.service.get_messages(c1)), 2)
        self.assertEqual(len(self.service.get_messages(c2)), 2)
        self.assertEqual(len(self.service.list_conversations()), 2)

    def test_10_concurrent_different_requests_same_conversation_no_lost_updates(self):
        """測試 10: 同一對話內多個不同 request_id 並行寫入，Per-Conversation Lock 防止覆蓋與序號衝突"""
        cid = self.service.create_conversation(title="同對話多請求")["conversation"]["conversation_id"]
        n_reqs = 6
        barrier = threading.Barrier(n_reqs)
        errors = []

        def _worker(idx: int):
            def _handler(user_msg, conv):
                time.sleep(0.01)
                return {
                    "content": f"回覆 #{idx}",
                    "response_status": "cloud_ai_success",
                    "provider": "openai",
                    "used_cloud_ai": True,
                }

            try:
                barrier.wait(timeout=5)
                res = self.service.execute_request(
                    cid, f"問題 #{idx}", _handler, request_id=f"req-multi-{idx}"
                )
                if res["status"] != "completed":
                    errors.append(res)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_reqs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(errors, [])
        msgs = self.service.get_messages(cid)
        self.assertEqual(len(msgs), n_reqs * 2)
        self.assertEqual([m["sequence_no"] for m in msgs], list(range(1, n_reqs * 2 + 1)))

    def test_11_storage_failure_preserves_consistency(self):
        """測試 11: 儲存失敗時不破壞磁碟一致性（主檔寫入失敗保留 pending、索引失敗保留主檔）"""
        cid = self.service.create_conversation(title="儲存失敗一致性")["conversation"]["conversation_id"]
        b_res = self.service.begin_request(cid, "重要提問", request_id="req-io-1")
        orig_u_id = b_res["user_message"]["message_id"]

        # 1. 模擬 complete_request 寫入主檔時發生磁碟 I/O 失敗
        with patch.object(self.repo, "save_thread", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.service.complete_request(cid, "req-io-1", "無法落盤的回覆")

        # 磁碟上的狀態必須仍是 pending（絕非 completed），且原 user 訊息完好無損
        req_after = self.service.get_request_state(cid, "req-io-1")
        self.assertEqual(req_after["status"], "pending")
        self.assertIsNone(req_after["assistant_message_id"])
        self.assertEqual(len(self.service.get_messages(cid)), 1)

        # 2. 磁碟恢復後重試同 request_id，應重用原 user 訊息順利完成
        retry_res = self.service.execute_request(
            cid,
            "重要提問",
            lambda u, c: {"content": "恢復後成功寫入", "response_status": "cloud_ai_success"},
            request_id="req-io-1",
        )
        self.assertEqual(retry_res["status"], "completed")
        self.assertTrue(retry_res["retried"])
        self.assertEqual(retry_res["user_message"]["message_id"], orig_u_id)
        self.assertEqual(len(self.service.get_messages(cid)), 2)

    def test_12_reload_after_interruption_recovers_pending_request(self):
        """測試 12: 模擬程序中斷後以全新 Repository 與 Service 實例重載，可恢復並安全重試 pending 請求"""
        cid = self.service.create_conversation(title="中斷恢復測試")["conversation"]["conversation_id"]
        b_res = self.service.begin_request(cid, "中斷前的提問", request_id="req-crash-1")
        orig_u_id = b_res["user_message"]["message_id"]

        # 模擬重啟：建立全新的 Repository 與 Service 實例（無任何前次記憶體狀態）
        new_repo = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        new_service = ConversationService(repository=new_repo)

        loaded = new_service.get_conversation(cid)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["requests"]["req-crash-1"]["status"], "pending")
        self.assertEqual(len(loaded["messages"]), 1)

        # 重啟後以相同 request_id 重試，必須重用原 user 訊息完成
        res = new_service.execute_request(
            cid,
            "中斷前的提問",
            lambda u, c: {"content": "重啟後補齊回覆", "response_status": "cloud_ai_success"},
            request_id="req-crash-1",
        )
        self.assertEqual(res["status"], "completed")
        self.assertTrue(res["retried"])
        self.assertEqual(res["user_message"]["message_id"], orig_u_id)
        self.assertEqual(len(new_service.get_messages(cid)), 2)

    def test_13_invalid_conversation_and_message_relationships_rejected(self):
        """測試 13: 不合法的對話與訊息關聯、空白內容與非法狀態轉換皆被拒絕"""
        # 1. 不存在的對話
        with self.assertRaises(ConversationNotFoundError):
            self.service.add_user_message("non-existent-conv", "hi")
        with self.assertRaises(ConversationNotFoundError):
            self.service.get_messages("non-existent-conv")

        c1 = self.service.create_conversation(title="對話 1")["conversation"]["conversation_id"]
        c2 = self.service.create_conversation(title="對話 2")["conversation"]["conversation_id"]
        u1 = self.service.add_user_message(c1, "來自對話 1 的問題", request_id="req-c1")["message"]
        a1 = self.service.add_assistant_message(c1, "回覆 1", parent_message_id=u1["message_id"], request_id="req-c1")["message"]

        # 2. 跨對話引用 parent_message_id（將 c1 的 user_msg 當成 c2 的 parent）
        with self.assertRaises(ConversationValidationError):
            self.service.add_assistant_message(c2, "錯誤跨對話回覆", parent_message_id=u1["message_id"])

        # 3. parent_message_id 指向 assistant 訊息而非 user 訊息
        with self.assertRaises(ConversationValidationError):
            self.service.add_assistant_message(c1, "回覆給 assistant", parent_message_id=a1["message_id"])

        # 4. AI 回覆的 request_id 與父 user 訊息的 request_id 不一致
        with self.assertRaises(ConversationValidationError):
            self.service.add_assistant_message(
                c1, "request_id 不一致", parent_message_id=u1["message_id"], request_id="req-wrong"
            )

        # 5. 空白提問或空白回覆
        with self.assertRaises(ConversationValidationError):
            self.service.add_user_message(c1, "   ")
        with self.assertRaises(ConversationValidationError):
            self.service.add_assistant_message(c1, "   ", parent_message_id=u1["message_id"])

        # 6. 已 completed 的請求不可被 fail_request 覆寫為 failed
        b_res = self.service.begin_request(c2, "問題", request_id="req-done")
        self.service.complete_request(c2, "req-done", "完成回覆")
        self.assertEqual(b_res["request"]["status"], "pending")
        with self.assertRaises(ConversationValidationError):
            self.service.fail_request(c2, "req-done", "不應覆蓋已完成請求")

    def test_14_provider_agnostic_records(self):
        """測試 14: 驗證服務層保持 AI Provider 中立，支援多種供應商且不寫死特定模型"""
        cid = self.service.create_conversation(title="多供應商中立測試")["conversation"]["conversation_id"]
        for prov, mdl, st, cloud in [
            ("openai", "gpt-4o-mini", "cloud_ai_success", True),
            ("anthropic", "claude-3-5-haiku-latest", "cloud_ai_success", True),
            ("gemini", "gemini-1.5-flash", "fallback_api_error", False),
        ]:
            res = self.service.execute_request(
                cid,
                f"測試 {prov}",
                lambda u, c, p=prov, m=mdl, s=st, cl=cloud: {
                    "content": f"{p} 回覆",
                    "response_status": s,
                    "ai_source": "personal",
                    "provider": p,
                    "model": m,
                    "used_cloud_ai": cl,
                },
                request_id=f"req-{prov}",
            )
            self.assertEqual(res["status"], "completed")
            self.assertEqual(res["assistant_message"]["provider"], prov)
            self.assertEqual(res["assistant_message"]["model"], mdl)
            self.assertEqual(res["assistant_message"]["response_status"], st)
            self.assertEqual(res["assistant_message"]["used_cloud_ai"], cloud)

    # ===== Phase 1C 專屬測試：多對話管理、歷史分頁、生命週期與分類修正 =====

    def test_15_multi_conversation_creation_and_strict_context_isolation(self):
        """測試 15: 每個新主要問題建立獨立對話，追問延續原對話，不同對話上下文完全隔離"""
        def _echo_handler(user_msg, conv):
            return {
                "content": f"針對[{conv['title']}]回覆：{user_msg['content']}",
                "response_status": "cloud_ai_success",
                "provider": "openai",
                "used_cloud_ai": True,
            }

        c1_res = self.service.start_new_conversation(
            question="什麼是條件機率？",
            subject_hint="統計學",
            handler=_echo_handler,
        )
        c2_res = self.service.start_new_conversation(
            question="什麼是資料結構 Stack？",
            subject_hint="資料結構",
            handler=_echo_handler,
        )
        cid1 = c1_res["conversation"]["conversation_id"]
        cid2 = c2_res["conversation"]["conversation_id"]
        self.assertNotEqual(cid1, cid2)

        # 在對話 1 延續追問
        f1 = self.service.continue_conversation(
            conversation_id=cid1,
            followup_question="為什麼公式分母要除以 P(B)？",
            handler=_echo_handler,
        )
        self.assertEqual(f1["conversation"]["conversation_id"], cid1)

        # 驗證兩段對話的訊息與歷史完全隔離
        hist1 = self.service.get_conversation_history(cid1)
        hist2 = self.service.get_conversation_history(cid2)
        self.assertEqual(len(hist1), 2)
        self.assertEqual(len(hist2), 1)
        self.assertTrue(all("Stack" not in h["user"] and "Stack" not in h["assistant"] for h in hist1))
        self.assertTrue(all("條件機率" not in h["user"] and "P(B)" not in h["user"] for h in hist2))

    def test_16_auto_title_on_first_question(self):
        """測試 16: 初次提問自動產生簡潔標題（包含先建空對話再提問與直接 start_new_conversation）"""
        # 方式 1：start_new_conversation 直接由主要問題產生標題
        r1 = self.service.start_new_conversation(
            question="請說明二項分配與卜瓦松分配的差別？並舉例說明。",
        )
        self.assertEqual(r1["conversation"]["title"], "請說明二項分配與卜瓦松分配的差別")
        self.assertEqual(r1["conversation"]["title_source"], "auto_rule")

        # 方式 2：先建立空白未命名對話，送出首則訊息時自動補上標題
        empty_c = self.service.create_conversation()
        cid = empty_c["conversation"]["conversation_id"]
        self.assertEqual(empty_c["conversation"]["title"], "未命名對話")
        self.assertEqual(empty_c["conversation"]["title_source"], "auto_rule")

        add_res = self.service.add_user_message(cid, "什麼是資料庫正規化？")
        self.assertEqual(add_res["conversation"]["title"], "什麼是資料庫正規化")
        self.assertEqual(add_res["conversation"]["title_source"], "auto_rule")

        # 後續追問不覆蓋初次產生的標題
        add_res2 = self.service.add_user_message(cid, "那第三正規化 (3NF) 又是什麼？")
        self.assertEqual(add_res2["conversation"]["title"], "什麼是資料庫正規化")

    def test_17_user_renamed_title_never_overwritten_by_system(self):
        """測試 17: 使用者自行修改標題後，auto_rule 與 auto_llm 皆不得覆蓋，且 title_source 保持一致"""
        r = self.service.start_new_conversation(question="什麼是主鍵？")
        cid = r["conversation"]["conversation_id"]
        self.assertEqual(r["conversation"]["title_source"], "auto_rule")

        renamed = self.service.rename_conversation(cid, "資料庫期末重點：主鍵與外鍵")
        self.assertEqual(renamed["conversation"]["title"], "資料庫期末重點：主鍵與外鍵")
        self.assertEqual(renamed["conversation"]["title_source"], "user")

        # 系統嘗試以 auto_rule 或 auto_llm 覆蓋皆無效
        for sys_src in ("auto_rule", "auto_llm"):
            attempt = self.service.update_conversation(cid, title="系統覆蓋標題", title_source=sys_src)
            self.assertEqual(attempt["conversation"]["title"], "資料庫期末重點：主鍵與外鍵")
            self.assertEqual(attempt["conversation"]["title_source"], "user")

        # 使用者再次主動改名則允許更新
        renamed2 = self.service.rename_conversation(cid, "資料庫總複習")
        self.assertEqual(renamed2["conversation"]["title"], "資料庫總複習")
        self.assertEqual(renamed2["conversation"]["title_source"], "user")

    def test_18_history_sorting_and_active_archived_separation(self):
        """測試 18: 歷史紀錄依 updated_at 由新到舊排序，且一般與封存分開查詢並含必要欄位"""
        with patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T08:00:00.000000Z"):
            c_old = self.service.create_conversation(title="最舊對話")["conversation"]["conversation_id"]
        with patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T09:00:00.000000Z"):
            c_mid = self.service.create_conversation(title="中間封存對話")["conversation"]["conversation_id"]
        with patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T10:00:00.000000Z"):
            c_new = self.service.create_conversation(title="最新對話")["conversation"]["conversation_id"]
        with patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T09:30:00.000000Z"):
            self.service.archive_conversation(c_mid)

        active = self.service.list_active_conversations()
        archived = self.service.list_archived_conversations()
        self.assertEqual([x["conversation_id"] for x in active], [c_new, c_old])
        self.assertEqual([x["conversation_id"] for x in archived], [c_mid])

        # 確認必要呈現欄位（標題、建立時間、最後更新時間）齊全
        for item in active + archived:
            self.assertTrue(item.get("title"))
            self.assertTrue(item.get("created_at"))
            self.assertTrue(item.get("updated_at"))

    def test_19_archive_and_restore_lifecycle(self):
        """測試 19: 封存對話禁止直接追問，還原後回到一般列表並可繼續追問，索引與主檔一致"""
        r = self.service.start_new_conversation(question="什麼是期望值？")
        cid = r["conversation"]["conversation_id"]

        arc = self.service.archive_conversation(cid)
        self.assertEqual(arc["conversation"]["status"], "archived")
        self.assertIsNotNone(arc["conversation"]["archived_at"])
        self.assertIsNone(arc["conversation"]["deleted_at"])
        self.assertEqual(self.service.list_active_conversations(), [])
        self.assertEqual([x["conversation_id"] for x in self.service.list_archived_conversations()], [cid])

        # 已封存對話禁止直接追問
        with self.assertRaises(ConversationValidationError):
            self.service.continue_conversation(cid, "封存中的追問")

        # 還原後恢復 active、清空 archived_at、可正常追問
        rest = self.service.restore_conversation(cid)
        self.assertEqual(rest["conversation"]["status"], "active")
        self.assertIsNone(rest["conversation"]["archived_at"])
        self.assertEqual([x["conversation_id"] for x in self.service.list_active_conversations()], [cid])
        self.assertEqual(self.service.list_archived_conversations(), [])

        cont = self.service.continue_conversation(cid, "還原後的追問")
        self.assertEqual(len(self.service.get_messages(cid)), 2)
        self.assertEqual(cont["user_message"]["sequence_no"], 2)

    def test_20_soft_delete_preserves_file_excludes_queries_and_cascades_message(self):
        """測試 20: 軟刪除不刪 JSON 主檔、一般查詢與封存列表皆排除；單則訊息成對軟刪不重編 sequence_no"""
        r = self.service.start_new_conversation(
            question="什麼是變異數？",
            handler=lambda u, c: {"content": "變異數衡量離散程度。", "response_status": "cloud_ai_success"},
        )
        cid = r["conversation"]["conversation_id"]
        u1_id = r["user_message"]["message_id"]
        self.service.continue_conversation(
            cid,
            "標準差跟變異數有何關係？",
            handler=lambda u, c: {"content": "標準差是變異數開根號。", "response_status": "cloud_ai_success"},
        )

        # 單則訊息成對軟刪：刪 u1 連帶軟刪 a1，剩餘 u2/a2 保持原 sequence_no (3, 4) 不重編
        del_m = self.service.soft_delete_message(cid, u1_id, cascade_reply=True)
        self.assertEqual(len(del_m["deleted_message_ids"]), 2)
        remaining = self.service.get_messages(cid)
        self.assertEqual([m["sequence_no"] for m in remaining], [3, 4])
        self.assertEqual(del_m["conversation"]["message_count"], 2)

        # 對話軟刪除：JSON 主檔仍存在於磁碟，但一般查詢與封存皆不可取得
        sd = self.service.soft_delete_conversation(cid)
        self.assertEqual(sd["conversation"]["status"], "deleted")
        self.assertIsNotNone(sd["conversation"]["deleted_at"])
        self.assertTrue(self.repo.thread_exists(cid), "軟刪除不得實體刪除 JSON 主檔")
        self.assertIsNone(self.service.get_conversation(cid), "軟刪除對話不得被一般查詢取得")
        self.assertEqual(self.service.list_active_conversations(), [])
        self.assertEqual(self.service.list_archived_conversations(), [])
        with self.assertRaises(ConversationValidationError):
            self.service.query_conversation_history(status="deleted")

        # 還原後可重新讀取
        self.service.restore_conversation(cid)
        self.assertIsNotNone(self.service.get_conversation(cid))

    def test_21_classification_original_and_user_revision_history(self):
        """測試 21: 保存 AI 原始分類、使用者修正後分類及完整修改歷史（含對話與訊息層級）"""
        r = self.service.start_new_conversation(question="條件機率與交叉列聯怎麼分辨？")
        cid = r["conversation"]["conversation_id"]
        u_id = r["user_message"]["message_id"]

        # 1. AI 寫入原始細緻分類
        ai_res = self.service.apply_auto_classification(
            conversation_id=cid,
            subject="統計學(一)",
            unit="機率與列聯分析",
            concept="交叉列聯表",
            confidence=0.76,
            source="ai",
        )
        self.assertTrue(ai_res["applied"])
        self.assertEqual(ai_res["classification"]["original_classification"]["concept"], "交叉列聯表")

        # 2. 使用者修正分類
        u_res = self.service.update_classification(
            conversation_id=cid,
            subject="統計學",
            unit="條件機率",
            concept="條件機率乘法法則",
            extra_labels=["期中考重點"],
            reason="這題核心其實是條件機率乘法法則",
        )
        cls_after = u_res["classification"]
        self.assertEqual(cls_after["subject"], "統計學")
        self.assertEqual(cls_after["subject_key"], "統計學")
        self.assertEqual(cls_after["unit"], "條件機率")
        self.assertEqual(cls_after["concept"], "條件機率乘法法則")
        self.assertEqual(cls_after["source"], "user")
        self.assertTrue(cls_after["is_user_modified"])
        # AI 原始分類快照絕不被覆蓋
        self.assertEqual(cls_after["original_classification"]["concept"], "交叉列聯表")
        self.assertEqual(cls_after["original_classification"]["source"], "ai")
        # 完整記錄修改前後值
        user_revs = [rev for rev in cls_after["revision_history"] if rev["changed_by"] == "user"]
        self.assertEqual(len(user_revs), 1)
        self.assertEqual(user_revs[0]["before"]["concept"], "交叉列聯表")
        self.assertEqual(user_revs[0]["after"]["concept"], "條件機率乘法法則")
        self.assertEqual(user_revs[0]["reason"], "這題核心其實是條件機率乘法法則")

        # 3. 訊息層級分類亦正確建立與修正
        self.service.apply_auto_classification(
            cid, subject="統計學", unit="機率", concept="條件機率", source="ai",
            target_type="message", target_id=u_id,
        )
        msg_cls = self.service.get_classification(cid, target_type="message", target_id=u_id)
        self.assertEqual(msg_cls["concept"], "條件機率")

    def test_22_user_modified_classification_protected_from_ai_overwrite(self):
        """測試 22: 使用者修正分類後，後續 AI／規則自動分類不得直接覆蓋使用者選擇"""
        r = self.service.start_new_conversation(question="什麼是 Deadlock？")
        cid = r["conversation"]["conversation_id"]

        self.service.apply_auto_classification(
            cid, subject="資料庫", unit="交易管理", concept="死結", confidence=0.65, source="ai"
        )
        self.service.update_classification(
            cid, subject="作業系統", unit="行程同步", concept="Deadlock", reason="這是作業系統課程"
        )

        # AI 與規則再次嘗試覆蓋皆須被擋下
        for auto_src in ("ai", "rule"):
            blocked = self.service.apply_auto_classification(
                cid, subject="資料庫", unit="鎖定機制", concept="Lock", confidence=0.95, source=auto_src
            )
            self.assertFalse(blocked["applied"])
            self.assertEqual(blocked["skipped_reason"], "user_modified_protected")
            self.assertEqual(blocked["classification"]["subject"], "作業系統")
            self.assertEqual(blocked["classification"]["concept"], "Deadlock")
            self.assertEqual(blocked["classification"]["original_classification"]["subject"], "資料庫")

    def test_23_display_mode_switching_preserves_fine_grained_classification(self):
        """測試 23: 一般／多層／自訂三種顯示模式切換純做投影，不遺失底層細緻分類資料"""
        r = self.service.start_new_conversation(question="條件機率與補事件")
        cid = r["conversation"]["conversation_id"]
        self.service.apply_auto_classification(
            cid, subject="統計學(一)", unit="機率論", concept="條件機率", confidence=0.9, source="ai"
        )
        self.service.update_classification(
            cid, extra_labels=["期中必考"], unit="機率論", concept="條件機率"
        )

        custom_rules = [
            {
                "node_name": "統計期中衝刺",
                "parent_path": ["本學期考試"],
                "match": {"subject_key": "統計學", "concept": "條件機率"},
            }
        ]

        # 1. 一般分類模式：僅顯示大方向科目
        view_gen = self.service.list_conversations_with_display_mode(display_mode="general")
        self.assertEqual(view_gen["items"][0]["classification_view"]["display_path"], ["統計學(一)"])
        self.assertEqual(view_gen["items"][0]["classification_view"]["display_label"], "統計學(一)")

        # 2. 切換回多層分類：完整呈現 科目 → 單元 → 概念
        view_multi = self.service.list_conversations_with_display_mode(display_mode="multilevel")
        self.assertEqual(
            view_multi["items"][0]["classification_view"]["display_path"],
            ["統計學(一)", "機率論", "條件機率"],
        )

        # 3. 切換至自訂分類（命中與未命中）
        view_custom = self.service.list_conversations_with_display_mode(
            display_mode="custom", custom_rules=custom_rules
        )
        self.assertEqual(
            view_custom["items"][0]["classification_view"]["display_path"],
            ["本學期考試", "統計期中衝刺"],
        )
        view_unmatched = self.service.list_conversations_with_display_mode(
            display_mode="custom", custom_rules=[{"node_name": "其他", "match": {"subject_key": "作業系統"}}]
        )
        self.assertEqual(view_unmatched["items"][0]["classification_view"]["display_label"], "未分類")

        # 驗證底層細緻分類與原始快照毫髮無損
        stored_cls = self.service.get_classification(cid)
        self.assertEqual(stored_cls["unit"], "機率論")
        self.assertEqual(stored_cls["concept"], "條件機率")
        self.assertEqual(stored_cls["original_classification"]["concept"], "條件機率")

    def test_24_subject_hint_unidirectional_sync_with_classification(self):
        """測試 24: 使用者修正對話分類時單向同步 subject_hint；訊息層級分類不覆蓋 subject_hint；科目篩選統一 subject_key"""
        r = self.service.start_new_conversation(question="什麼是常態分配？", subject_hint="統計學(一)")
        cid = r["conversation"]["conversation_id"]
        u_id = r["user_message"]["message_id"]
        self.assertEqual(r["conversation"]["subject_hint"], "統計學(一)")

        # 對話分類修正 subject → 單向同步更新 Conversation.subject_hint
        upd = self.service.update_classification(cid, subject="機率與統計")
        self.assertEqual(upd["conversation"]["subject_hint"], "機率與統計")
        self.assertEqual(upd["classification"]["subject_key"], "機率與統計")

        # 訊息層級分類修正 subject → 不覆蓋對話層級 subject_hint
        self.service.update_classification(
            cid, subject="線性代數", target_type="message", target_id=u_id
        )
        reloaded = self.service.get_conversation(cid)
        self.assertEqual(reloaded["conversation"]["subject_hint"], "機率與統計")

        # 不同寫法（統計學(一) / 統計學）以 subject_key 一致篩選
        c_stat = self.service.start_new_conversation(question="什麼是樣本空間？", subject_hint="統計學(一)")["conversation"]["conversation_id"]
        found = self.service.list_active_conversations(subject="統計學")
        self.assertEqual([x["conversation_id"] for x in found], [c_stat])

    def test_25_history_pagination_with_many_conversations(self):
        """測試 25: 大量歷史對話分頁查詢正確排序、無重複無遺漏，且排除封存與軟刪除"""
        active_ids = []
        for i in range(25):
            ts = f"2026-12-12T10:{i // 60:02d}:{i % 60:02d}.000000Z"
            with patch("src.data.conversation_service.utc_now_iso", return_value=ts):
                cid = self.service.create_conversation(title=f"對話 #{i:02d}")["conversation"]["conversation_id"]
            if i == 23:
                with patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T11:00:00.000000Z"):
                    self.service.archive_conversation(cid)
            elif i == 24:
                with patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T11:05:00.000000Z"):
                    self.service.soft_delete_conversation(cid)
            else:
                active_ids.append(cid)

        expected_order = list(reversed(active_ids))  # 共 23 筆 active，由新到舊
        collected = []
        offset = 0
        page_size = 7
        while True:
            page = self.service.query_conversation_history(status="active", limit=page_size, offset=offset)
            self.assertEqual(page["total"], 23)
            collected.extend(item["conversation_id"] for item in page["items"])
            if not page["has_more"]:
                break
            offset += page_size

        self.assertEqual(collected, expected_order)
        # 封存列表只有 1 筆（i=23），不含軟刪除（i=24）
        arc_page = self.service.query_conversation_history(status="archived", limit=10, offset=0)
        self.assertEqual(arc_page["total"], 1)
        self.assertFalse(arc_page["has_more"])

    def test_26_reload_after_restart_preserves_multi_conversation_state(self):
        """測試 26: 重新載入（全新 Repository 與 Service 實例）後多對話、標題、封存、軟刪與分類修正完全一致"""
        c_act = self.service.start_new_conversation(
            question="什麼是雜湊表？",
            subject_hint="資料結構",
            handler=lambda u, c: {"content": "雜湊表提供平均 O(1) 查詢。", "response_status": "cloud_ai_success"},
        )["conversation"]["conversation_id"]
        self.service.rename_conversation(c_act, "資料結構：雜湊表筆記")
        self.service.apply_auto_classification(c_act, subject="演算法", unit="搜尋", concept="雜湊", source="ai")
        self.service.update_classification(c_act, subject="資料結構", unit="雜湊結構", concept="Hash Table")

        c_arc = self.service.start_new_conversation(question="已封存問題")["conversation"]["conversation_id"]
        self.service.archive_conversation(c_arc)

        c_del = self.service.start_new_conversation(question="已刪除問題")["conversation"]["conversation_id"]
        self.service.soft_delete_conversation(c_del)

        # 模擬程式重新開啟
        fresh_repo = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        fresh_svc = ConversationService(repository=fresh_repo)

        self.assertEqual([x["conversation_id"] for x in fresh_svc.list_active_conversations()], [c_act])
        self.assertEqual([x["conversation_id"] for x in fresh_svc.list_archived_conversations()], [c_arc])
        self.assertIsNone(fresh_svc.get_conversation(c_del))
        self.assertTrue(fresh_repo.thread_exists(c_del))

        loaded_act = fresh_svc.get_conversation(c_act)
        self.assertEqual(loaded_act["conversation"]["title"], "資料結構：雜湊表筆記")
        self.assertEqual(loaded_act["conversation"]["title_source"], "user")
        self.assertEqual(loaded_act["conversation"]["subject_hint"], "資料結構")
        cls_reloaded = fresh_svc.get_classification(c_act)
        self.assertEqual(cls_reloaded["concept"], "Hash Table")
        self.assertEqual(cls_reloaded["original_classification"]["concept"], "雜湊")
        self.assertTrue(cls_reloaded["is_user_modified"])

    def test_27_custom_display_mode_matches_extra_label_from_index(self):
        """測試 27: custom 顯示模式可透過 index.json 的 extra_labels 正確命中規則（含重啟後）"""
        r = self.service.start_new_conversation(question="什麼是貝氏定理？", subject_hint="統計學(一)")
        cid = r["conversation"]["conversation_id"]
        self.service.update_classification(
            cid,
            unit="機率論",
            concept="貝氏定理",
            extra_labels=["期中必考", "易錯題"],
        )

        # 以全新 Repository / Service 模擬重啟讀取 index.json
        fresh_repo = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        fresh_svc = ConversationService(repository=fresh_repo)

        rules = [
            {
                "node_name": "考前必看",
                "parent_path": ["我的重點"],
                "match": {"extra_label": "期中必考"},
            }
        ]
        view_hit = fresh_svc.list_conversations_with_display_mode(
            display_mode="custom", custom_rules=rules
        )
        self.assertEqual(len(view_hit["items"]), 1)
        self.assertEqual(
            view_hit["items"][0]["classification_view"]["display_path"],
            ["我的重點", "考前必看"],
        )
        self.assertEqual(
            view_hit["items"][0]["classification_view"]["matched_custom_node"],
            "考前必看",
        )

        view_miss = fresh_svc.list_conversations_with_display_mode(
            display_mode="custom",
            custom_rules=[{"node_name": "期末專區", "match": {"extra_label": "期末必考"}}],
        )
        self.assertEqual(view_miss["items"][0]["classification_view"]["display_label"], "未分類")

    def test_28_subject_hint_protected_from_ai_overwrite_while_allowing_supplement_and_user_edit(self):
        """測試 28: subject_hint 不被 AI 自動分類覆蓋，但 AI 可補空白 unit/concept/extra_labels，且使用者仍可主動修改科目"""
        r = self.service.start_new_conversation(question="什麼是條件機率？", subject_hint="統計學(一)")
        cid = r["conversation"]["conversation_id"]

        # 1. AI 嘗試指定不同科目並補充 unit/concept/extra_labels
        ai1 = self.service.apply_auto_classification(
            cid,
            subject="演算法",
            unit="機率論",
            concept="條件機率",
            extra_labels=["高頻考點"],
            confidence=0.88,
            source="ai",
        )
        self.assertTrue(ai1["applied"])
        self.assertEqual(ai1["classification"]["subject"], "統計學(一)")
        self.assertEqual(ai1["classification"]["subject_key"], "統計學")
        self.assertEqual(ai1["conversation"]["subject_hint"], "統計學(一)")
        self.assertEqual(ai1["classification"]["unit"], "機率論")
        self.assertEqual(ai1["classification"]["concept"], "條件機率")
        self.assertEqual(ai1["classification"]["extra_labels"], ["高頻考點"])
        self.assertEqual(ai1["classification"]["original_classification"]["subject"], "演算法")

        # 2. AI 再次嘗試覆蓋 subject 與已填寫欄位 → 不可覆蓋，且不更新 updated_at
        ts_before_second = ai1["conversation"]["updated_at"]
        with patch("src.data.conversation_service.utc_now_iso", return_value="2099-01-01T00:00:00.000000Z"):
            ai2 = self.service.apply_auto_classification(
                cid,
                subject="微積分",
                unit="極限",
                concept="羅必達法則",
                extra_labels=["新標籤"],
                confidence=0.95,
                source="ai",
            )
        self.assertFalse(ai2["applied"])
        self.assertEqual(ai2["skipped_reason"], "user_subject_protected")
        self.assertEqual(ai2["classification"]["subject"], "統計學(一)")
        self.assertEqual(ai2["classification"]["unit"], "機率論")
        self.assertEqual(ai2["classification"]["concept"], "條件機率")
        self.assertEqual(ai2["classification"]["extra_labels"], ["高頻考點"])
        self.assertEqual(ai2["conversation"]["updated_at"], ts_before_second)

        # 3. 使用者透過明確的 update_classification() 仍可主動修改科目並同步 subject_hint
        upd = self.service.update_classification(cid, subject="機率與統計", reason="改歸類至機率與統計")
        self.assertEqual(upd["classification"]["subject"], "機率與統計")
        self.assertEqual(upd["classification"]["subject_key"], "機率與統計")
        self.assertEqual(upd["conversation"]["subject_hint"], "機率與統計")
        self.assertTrue(upd["classification"]["is_user_modified"])

    def test_29_archived_and_deleted_guards_enforced_on_underlying_writes_and_request_state(self):
        """測試 29: archived 與 deleted 狀態守衛於底層鎖內一致生效，且 get_request_state 預設排除已軟刪對話"""
        r = self.service.start_new_conversation(
            question="什麼是堆疊？",
            request_id="req-guard-1",
            handler=lambda u, c: {"content": "堆疊是 LIFO 資料結構。", "response_status": "cloud_ai_success"},
        )
        cid = r["conversation"]["conversation_id"]
        u_id = r["user_message"]["message_id"]
        self.assertIsNotNone(self.service.get_request_state(cid, "req-guard-1"))

        # 1. 封存後：所有底層一般寫入與修改方法皆須拒絕
        self.service.archive_conversation(cid)
        self.assertIsNotNone(self.service.get_request_state(cid, "req-guard-1"))
        for label, fn in [
            ("add_user_message", lambda: self.service.add_user_message(cid, "偷寫 user")),
            ("add_assistant_message", lambda: self.service.add_assistant_message(cid, "偷寫 reply", parent_message_id=u_id)),
            ("begin_request", lambda: self.service.begin_request(cid, "偷建請求", request_id="req-arc-new")),
            ("execute_request", lambda: self.service.execute_request(cid, "偷執行", handler=lambda u, c: {"content": "x"})),
            ("update_conversation", lambda: self.service.update_conversation(cid, summary="偷改摘要")),
            ("rename_conversation", lambda: self.service.rename_conversation(cid, "偷改標題")),
            ("soft_delete_message", lambda: self.service.soft_delete_message(cid, u_id)),
            ("apply_auto_classification", lambda: self.service.apply_auto_classification(cid, subject="資結", source="ai")),
            ("update_classification", lambda: self.service.update_classification(cid, subject="資結")),
        ]:
            with self.subTest(state="archived", method=label):
                with self.assertRaises(ConversationValidationError):
                    fn()

        # 2. 還原再軟刪除：所有一般寫入／修改方法皆須拒絕，且 get_request_state 預設回傳 None
        self.service.restore_conversation(cid)
        self.service.soft_delete_conversation(cid)
        self.assertIsNone(self.service.get_request_state(cid, "req-guard-1"))
        self.assertIsNotNone(
            self.service.get_request_state(cid, "req-guard-1", include_deleted_conversation=True)
        )
        for label, fn in [
            ("add_user_message", lambda: self.service.add_user_message(cid, "偷寫 user")),
            ("add_assistant_message", lambda: self.service.add_assistant_message(cid, "偷寫 reply", parent_message_id=u_id)),
            ("begin_request", lambda: self.service.begin_request(cid, "偷建請求", request_id="req-del-new")),
            ("execute_request", lambda: self.service.execute_request(cid, "偷執行", handler=lambda u, c: {"content": "x"})),
            ("update_conversation", lambda: self.service.update_conversation(cid, title="偷改標題")),
            ("rename_conversation", lambda: self.service.rename_conversation(cid, "偷改標題")),
            ("soft_delete_message", lambda: self.service.soft_delete_message(cid, u_id)),
            ("apply_auto_classification", lambda: self.service.apply_auto_classification(cid, subject="資結", source="ai")),
            ("update_classification", lambda: self.service.update_classification(cid, subject="資結")),
        ]:
            with self.subTest(state="deleted", method=label):
                with self.assertRaises(ConversationValidationError):
                    fn()

    def test_30_in_flight_request_settles_safely_on_mid_flight_archive_and_soft_delete(self):
        """測試 30: 進行中請求於執行期間遇封存或軟刪除皆依明確規則安全收尾，絕不殘留 pending"""
        # A. 進行中遇封存 + handler 成功 → 內部收尾完成回覆，維持 archived 狀態不自動解除封存
        c_arc_ok = self.service.create_conversation(title="進行中封存成功")["conversation"]["conversation_id"]

        def _archive_then_succeed(u_msg, conv_snap):
            self.service.archive_conversation(c_arc_ok)
            return {
                "content": "即使封存中，已開始的請求仍可安全完成回覆。",
                "response_status": "cloud_ai_success",
                "sources": [{"material_title": "機率.pdf", "file_type": "pdf", "page": 10, "full_text": "原文"}],
            }

        res_arc_ok = self.service.execute_request(
            c_arc_ok, "什麼是條件機率？", handler=_archive_then_succeed, request_id="req-arc-ok"
        )
        self.assertEqual(res_arc_ok["status"], "completed")
        self.assertEqual(res_arc_ok["request"]["status"], "completed")
        self.assertIsNotNone(res_arc_ok["assistant_message"])
        self.assertEqual(res_arc_ok["conversation"]["status"], "archived")
        self.assertIsNotNone(res_arc_ok["conversation"]["archived_at"])
        self.assertEqual(self.service.list_active_conversations(), [])
        self.assertEqual([x["conversation_id"] for x in self.service.list_archived_conversations()], [c_arc_ok])
        self.assertEqual(self.service.get_request_state(c_arc_ok, "req-arc-ok")["status"], "completed")

        # B. 進行中遇封存 + handler 失敗 → 收尾為 failed，維持 archived 狀態
        c_arc_fail = self.service.create_conversation(title="進行中封存失敗")["conversation"]["conversation_id"]

        def _archive_then_fail(u_msg, conv_snap):
            self.service.archive_conversation(c_arc_fail)
            raise RuntimeError("Upstream 503")

        res_arc_fail = self.service.execute_request(
            c_arc_fail, "什麼是貝氏定理？", handler=_archive_then_fail, request_id="req-arc-fail"
        )
        self.assertEqual(res_arc_fail["status"], "failed")
        self.assertEqual(self.service.get_request_state(c_arc_fail, "req-arc-fail")["status"], "failed")
        self.assertEqual(self.service.get_conversation(c_arc_fail)["conversation"]["status"], "archived")

        # C. 進行中遇軟刪除 + handler 成功 → 中止寫入可見訊息、維持 deleted 不重現、RequestState 收尾為 failed
        c_del_ok = self.service.create_conversation(title="進行中軟刪成功")["conversation"]["conversation_id"]

        def _delete_then_succeed(u_msg, conv_snap):
            self.service.soft_delete_conversation(c_del_ok)
            return {"content": "軟刪除後不應寫入此可見回覆", "response_status": "cloud_ai_success"}

        res_del_ok = self.service.execute_request(
            c_del_ok, "什麼是常態分配？", handler=_delete_then_succeed, request_id="req-del-ok"
        )
        self.assertEqual(res_del_ok["status"], "failed")
        self.assertEqual(res_del_ok["aborted_reason"], "conversation_deleted")
        self.assertIsNone(res_del_ok["assistant_message"])
        self.assertEqual(res_del_ok["sources"], [])
        self.assertEqual(res_del_ok["conversation"]["status"], "deleted")
        self.assertIsNone(self.service.get_conversation(c_del_ok))
        self.assertIsNone(self.service.get_request_state(c_del_ok, "req-del-ok"))
        diag_del_ok = self.service.get_request_state(
            c_del_ok, "req-del-ok", include_deleted_conversation=True
        )
        self.assertEqual(diag_del_ok["status"], "failed")
        self.assertIsNone(diag_del_ok["assistant_message_id"])
        raw_del_ok = self.service.get_conversation(c_del_ok, include_deleted_conversation=True)
        self.assertEqual([m["role"] for m in raw_del_ok["messages"]], ["user"])

        # D. 進行中遇軟刪除 + handler 失敗 → 收尾為 failed，維持 deleted
        c_del_fail = self.service.create_conversation(title="進行中軟刪失敗")["conversation"]["conversation_id"]

        def _delete_then_fail(u_msg, conv_snap):
            self.service.soft_delete_conversation(c_del_fail)
            raise RuntimeError("Network timeout")

        res_del_fail = self.service.execute_request(
            c_del_fail, "什麼是二項分配？", handler=_delete_then_fail, request_id="req-del-fail"
        )
        self.assertEqual(res_del_fail["status"], "failed")
        self.assertIsNone(self.service.get_conversation(c_del_fail))
        diag_del_fail = self.service.get_request_state(
            c_del_fail, "req-del-fail", include_deleted_conversation=True
        )
        self.assertEqual(diag_del_fail["status"], "failed")

    def test_31_protected_noop_updates_do_not_change_updated_at_or_write_disk(self):
        """測試 31: 自動標題或 AI 分類被保護略過、或無實際欄位變更時，不更新 updated_at 亦不無謂寫檔"""
        with patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T10:00:00.000000Z"):
            r = self.service.start_new_conversation(question="什麼是條件機率？")
            cid = r["conversation"]["conversation_id"]
            self.service.rename_conversation(cid, "使用者自訂標題")
            self.service.apply_auto_classification(
                cid, subject="統計學", unit="機率", concept="條件機率", source="ai"
            )
            upd_cls = self.service.update_classification(
                cid, subject="統計學", unit="機率論", concept="條件機率定義", reason="微調概念名稱"
            )
            stable_ts = upd_cls["conversation"]["updated_at"]

        with patch("src.data.conversation_service.utc_now_iso", return_value="2099-12-31T23:59:59.000000Z"), \
             patch.object(self.repo, "save_thread", wraps=self.repo.save_thread) as save_spy:
            # 1. 自動標題被 title_source="user" 保護 → 不更新 updated_at 且不寫檔
            t_rule = self.service.update_conversation(cid, title="系統規則標題", title_source="auto_rule")
            t_llm = self.service.update_conversation(cid, title="系統 LLM 標題", title_source="auto_llm")
            t_same = self.service.update_conversation(cid, title="使用者自訂標題", title_source="user")
            self.assertEqual(t_rule["conversation"]["updated_at"], stable_ts)
            self.assertEqual(t_llm["conversation"]["updated_at"], stable_ts)
            self.assertEqual(t_same["conversation"]["updated_at"], stable_ts)
            self.assertIsNone(t_rule["save_info"])
            self.assertIsNone(t_llm["save_info"])
            self.assertIsNone(t_same["save_info"])

            # 2. AI 分類被 is_user_modified=True 保護跳過 → 不更新 updated_at 且不寫檔
            ai_skip = self.service.apply_auto_classification(
                cid, subject="作業系統", unit="行程", concept="Deadlock", source="ai"
            )
            self.assertFalse(ai_skip["applied"])
            self.assertEqual(ai_skip["skipped_reason"], "user_modified_protected")
            self.assertEqual(ai_skip["conversation"]["updated_at"], stable_ts)
            self.assertIsNone(ai_skip["save_info"])

            self.assertEqual(save_spy.call_count, 0, "無實際變更或被保護略過時不應無謂寫入磁碟")


if __name__ == "__main__":
    unittest.main()
