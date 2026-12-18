# test_conversation_integration.py
"""StudyFlow Phase 1D 整合測試：ConversationService 與現有 QAService 整合

驗證範圍：
1. 新問題建立獨立對話與自動標題（空白提問不建空對話）。
2. 同一對話延續追問與歷史上下文傳遞。
3. 不同對話的 history 與教材來源完全隔離。
4. 本次待回答的 user message 不會重複放入 history；已軟刪訊息排除於歷史。
5. 三種教學模式（hybrid_tutor / material_only / free_tutor）完整傳遞與保留。
6. 教材來源轉換保存：PDF 頁碼與 DOCX 段落索引保留、絕不保存 full_text、支援預留 web_sources。
7. AI 呼叫例外失敗時 RequestState 正確轉為 failed、不留 pending，且錯誤訊息嚴格遮罩敏感資料。
8. 失敗重試沿用原 user_message_id 不重複建立，已完成請求重送冪等不重跑 QAService。
9. 已封存與已軟刪除對話無法一般追問。
10. 個人 AI 金鑰絕不進入對話主檔、索引、訊息、來源或 Request 紀錄。
11. 多供應商（OpenAI / Gemini / Anthropic）與平台／個人模式 metadata 維持一致資料契約。
12. 既有 QAService 本地 Fallback 降級能力完整保留。

全程使用 Mock / Fake，絕不呼叫任何真實雲端 API。
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import (
    ConversationService,
    ConversationValidationError,
)
from src.data.qa_service import QAService


class _RecordingFakeQAService:
    """可記錄所有呼叫參數並模擬成功／失敗行為的 Fake QAService"""

    def __init__(self, responder=None) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._responder = responder

    def answer_question(self, **kwargs) -> Dict[str, Any]:
        # 深層複製紀錄當下傳入參數（含 history 快照）
        captured = dict(kwargs)
        captured["history"] = [dict(turn) for turn in (kwargs.get("history") or [])]
        self.calls.append(captured)
        if self._responder is not None:
            return self._responder(captured)
        return {
            "status": "gemini_success",
            "mode": kwargs.get("mode", "hybrid_tutor"),
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": kwargs.get("provider", "openai"),
            "model": kwargs.get("model") or "gpt-4o-mini",
            "intent": {"question_types": ["concept"], "sub_questions": [kwargs["question"]]},
            "quality_check": {"overall_status": "pass"},
            "used_gemini": True,
            "answer": f"針對「{kwargs['question']}」的教學說明。",
            "sources": [],
        }


class TestConversationQAServiceIntegrationPhase1D(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_conv_1d_")
        self.storage_dir = os.path.join(self.temp_dir, "conversations")
        self.repo = JsonConversationRepository(storage_dir=self.storage_dir)
        self.service = ConversationService(repository=self.repo)

        self.mock_materials = [
            {
                "material_id": "stat-pdf-1",
                "title": "機率2025.pdf",
                "original_filename": "機率2025.pdf",
                "subject": "統計學",
                "file_type": "pdf",
            },
            {
                "material_id": "stat-docx-2",
                "title": "統計補充講義.docx",
                "original_filename": "統計補充講義.docx",
                "subject": "統計學(一)",
                "file_type": "docx",
            },
            {
                "material_id": "ds-pdf-3",
                "title": "Ch06-1_Stacks.pdf",
                "original_filename": "Ch06-1_Stacks.pdf",
                "subject": "資料結構",
                "file_type": "pdf",
            },
        ]
        self.mock_contents = {
            "stat-pdf-1": {
                "pages": [
                    {
                        "page": 34,
                        "text": (
                            "--- [第 34 頁 / 共 65 頁] ---\n"
                            "條件機率 (Conditional Probability) 定義：\n"
                            "在事件 B 已經發生的條件下，事件 A 發生的機率為 P(A|B) = P(A ∩ B) / P(B)。"
                        ),
                    },
                    {
                        "page": 47,
                        "text": (
                            "--- [第 47 頁 / 共 65 頁] ---\n"
                            "貝氏定理 (Bayes' Theorem)：\n"
                            "P(B|A) = P(A|B)P(B) / P(A)。"
                        ),
                    },
                ]
            },
            "stat-docx-2": {
                "sections": [
                    {"type": "heading", "index": 0, "text": "第一章 期望值與變異數"},
                    {
                        "type": "paragraph",
                        "index": 1,
                        "text": "期望值 (Expected Value) 代表隨機變數長期重複試驗的加權平均值。",
                    },
                ]
            },
            "ds-pdf-3": {
                "pages": [
                    {
                        "page": 2,
                        "text": (
                            "--- [第 2 頁 / 共 24 頁] ---\n"
                            "堆疊 (Stack) 是一種後進先出 (LIFO) 的線性資料結構，支援 push 與 pop 操作。"
                        ),
                    }
                ]
            },
        }

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _read_all_storage_text(self) -> str:
        chunks: List[str] = []
        for root, _, files in os.walk(self.storage_dir):
            for fname in files:
                full_path = os.path.join(root, fname)
                with open(full_path, "r", encoding="utf-8") as f:
                    chunks.append(f.read())
        return "\n".join(chunks)

    def test_01_ask_new_question_creates_isolated_conversation_and_auto_title(self):
        """測試 1: 新問題建立獨立對話、保存完整問答與自動標題，且空白提問不建空對話"""
        with self.assertRaises(ConversationValidationError):
            self.service.ask_new_question(question="   ", subject="統計學")
        self.assertEqual(self.service.list_active_conversations(), [])

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch(
                 "src.data.llm_client.LLMClient.generate",
                 return_value="條件機率是指已知事件 B 發生時，事件 A 發生的機率（參考機率2025.pdf 第 34 頁）。",
             ):
            res = self.service.ask_new_question(
                question="什麼是條件機率？請簡單說明。",
                subject="統計學",
                mode="hybrid_tutor",
                ai_source="platform",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )

        self.assertEqual(res["status"], "completed")
        conv = res["conversation"]
        self.assertEqual(conv["title"], "什麼是條件機率")
        self.assertEqual(conv["title_source"], "auto_rule")
        self.assertEqual(conv["message_count"], 2)
        self.assertEqual(res["user_message"]["role"], "user")
        self.assertEqual(res["assistant_message"]["role"], "assistant")
        self.assertEqual(res["assistant_message"]["response_status"], "cloud_ai_success")
        self.assertEqual(res["assistant_message"]["raw_qa_status"], "gemini_success")
        self.assertTrue(res["assistant_message"]["used_cloud_ai"])
        self.assertEqual(res["assistant_message"]["provider"], "openai")
        self.assertEqual(res["assistant_message"]["model"], "gpt-6-luna")
        self.assertGreaterEqual(len(res["sources"]), 1)

        # 再提一個新問題會建立另一個完全獨立的對話
        fake_qa = _RecordingFakeQAService()
        res2 = self.service.ask_new_question(
            question="什麼是堆疊 Stack？",
            subject="資料結構",
            qa_service=fake_qa,
        )
        self.assertNotEqual(res2["conversation"]["conversation_id"], conv["conversation_id"])
        self.assertEqual(fake_qa.calls[0]["history"], [])
        self.assertEqual(len(self.service.list_active_conversations()), 2)

    def test_02_ask_followup_continues_same_conversation_with_history(self):
        """測試 2: 同一對話追問會延續原 conversation_id 並傳入正確歷史問答與預設科目"""
        fake_qa = _RecordingFakeQAService()
        r1 = self.service.ask_new_question(
            question="什麼是條件機率？",
            subject="統計學",
            mode="hybrid_tutor",
            qa_service=fake_qa,
        )
        cid = r1["conversation"]["conversation_id"]

        r2 = self.service.ask_followup(
            conversation_id=cid,
            question="那分母為什麼是 P(B)？",
            qa_service=fake_qa,
        )
        r3 = self.service.ask_followup(
            conversation_id=cid,
            question="如果 P(B)=0 怎麼辦？",
            qa_service=fake_qa,
        )

        self.assertEqual(r2["conversation"]["conversation_id"], cid)
        self.assertEqual(r3["conversation"]["conversation_id"], cid)
        self.assertEqual(len(fake_qa.calls), 3)

        # 第 1 輪 history 為空；第 2 輪含第 1 輪；第 3 輪含前 2 輪；追問自動沿用對話科目
        self.assertEqual(fake_qa.calls[0]["history"], [])
        self.assertEqual(len(fake_qa.calls[1]["history"]), 1)
        self.assertEqual(fake_qa.calls[1]["history"][0]["user"], "什麼是條件機率？")
        self.assertEqual(fake_qa.calls[1]["subject"], "統計學")

        self.assertEqual(len(fake_qa.calls[2]["history"]), 2)
        self.assertEqual(fake_qa.calls[2]["history"][1]["user"], "那分母為什麼是 P(B)？")

        msgs = self.service.get_messages(cid)
        self.assertEqual(len(msgs), 6)
        self.assertEqual([m["sequence_no"] for m in msgs], [1, 2, 3, 4, 5, 6])

    def test_03_cross_conversation_history_and_sources_strictly_isolated(self):
        """測試 3: 不同對話的 history 與教材來源完全隔離，切換對話絕不混入"""
        captured_calls: List[Dict[str, Any]] = []
        orig_answer = QAService.answer_question

        def _spy_answer(**kwargs):
            captured_calls.append({
                "question": kwargs["question"],
                "subject": kwargs["subject"],
                "history": [dict(h) for h in (kwargs.get("history") or [])],
            })
            return orig_answer(**kwargs)

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", side_effect=lambda prompt, **kw: "模擬教學回覆"), \
             patch.object(QAService, "answer_question", side_effect=_spy_answer):
            a1 = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            b1 = self.service.ask_new_question(
                question="什麼是堆疊 Stack？",
                subject="資料結構",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            cid_a = a1["conversation"]["conversation_id"]
            cid_b = b1["conversation"]["conversation_id"]

            a2 = self.service.ask_followup(
                conversation_id=cid_a,
                question="貝氏定理和條件機率有什麼關係？",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            b2 = self.service.ask_followup(
                conversation_id=cid_b,
                question="堆疊的 push 和 pop 時間複雜度是多少？",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )

        # 驗證傳給 QAService 的 history 完全隔離
        self.assertEqual(captured_calls[0]["history"], [])
        self.assertEqual(captured_calls[1]["history"], [])
        self.assertEqual([h["user"] for h in captured_calls[2]["history"]], ["什麼是條件機率？"])
        self.assertEqual([h["user"] for h in captured_calls[3]["history"]], ["什麼是堆疊 Stack？"])

        # 驗證各對話儲存的教材來源絕無跨對話／跨科目混入
        conv_a_data = self.service.get_conversation(cid_a)
        conv_b_data = self.service.get_conversation(cid_b)
        a_titles = {s["material_title"] for s in conv_a_data["sources"]}
        b_titles = {s["material_title"] for s in conv_b_data["sources"]}
        self.assertIn("機率2025.pdf", a_titles)
        self.assertNotIn("Ch06-1_Stacks.pdf", a_titles)
        self.assertIn("Ch06-1_Stacks.pdf", b_titles)
        self.assertNotIn("機率2025.pdf", b_titles)
        self.assertEqual(a2["conversation"]["conversation_id"], cid_a)
        self.assertEqual(b2["conversation"]["conversation_id"], cid_b)

    def test_04_current_user_message_not_duplicated_in_history_and_deleted_excluded(self):
        """測試 4: 本次待回答 user message 不重複進入 history，且已軟刪除訊息不重現於歷史"""
        fake_qa = _RecordingFakeQAService()
        r1 = self.service.ask_new_question(question="第一題：什麼是樣本空間？", qa_service=fake_qa)
        cid = r1["conversation"]["conversation_id"]
        u1_id = r1["user_message"]["message_id"]

        # Turn 2：history 只應含第一題，絕不能包含正在提問的第二題
        r2 = self.service.ask_followup(cid, question="第二題：什麼是事件交集？", qa_service=fake_qa)
        hist_t2 = fake_qa.calls[1]["history"]
        self.assertEqual(len(hist_t2), 1)
        self.assertEqual(hist_t2[0]["user"], "第一題：什麼是樣本空間？")
        self.assertFalse(any("第二題" in turn["user"] for turn in hist_t2))

        # 軟刪除第一題（連同其回覆），Turn 3 的 history 只能看到第二題，不可再出現第一題
        self.service.soft_delete_message(cid, u1_id, cascade_reply=True)
        self.service.ask_followup(cid, question="第三題：聯集怎麼算？", qa_service=fake_qa)
        hist_t3 = fake_qa.calls[2]["history"]
        self.assertEqual(len(hist_t3), 1)
        self.assertEqual(hist_t3[0]["user"], "第二題：什麼是事件交集？")
        self.assertFalse(any("第一題" in turn["user"] for turn in hist_t3))
        self.assertFalse(any("第三題" in turn["user"] for turn in hist_t3))
        self.assertEqual(r2["status"], "completed")

    def test_05_all_three_tutor_modes_passed_and_preserved(self):
        """測試 5: hybrid_tutor、material_only、free_tutor 三種教學模式均正確傳遞與保留行為"""
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="gemini"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="教學回覆內容"):
            # 1. hybrid_tutor：有教材檢索 + 雲端回答
            r_hybrid = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="hybrid_tutor",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            self.assertEqual(r_hybrid["assistant_message"]["mode"], "hybrid_tutor")
            self.assertEqual(r_hybrid["assistant_message"]["response_status"], "cloud_ai_success")
            self.assertGreaterEqual(len(r_hybrid["sources"]), 1)

            # 2. material_only：找不到依據時正確維持 no_evidence
            r_mat_miss = self.service.ask_new_question(
                question="請問量子力學的薛丁格方程式？",
                subject="統計學",
                mode="material_only",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            self.assertEqual(r_mat_miss["assistant_message"]["mode"], "material_only")
            self.assertEqual(r_mat_miss["assistant_message"]["response_status"], "no_evidence")
            self.assertFalse(r_mat_miss["assistant_message"]["used_cloud_ai"])
            self.assertEqual(r_mat_miss["sources"], [])

            # 3. free_tutor：略過教材檢索仍正常提供雲端教學
            r_free = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="free_tutor",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            self.assertEqual(r_free["assistant_message"]["mode"], "free_tutor")
            self.assertEqual(r_free["assistant_message"]["response_status"], "cloud_ai_success")
            self.assertTrue(r_free["assistant_message"]["used_cloud_ai"])
            self.assertEqual(r_free["sources"], [])

    def test_06_pdf_page_and_docx_section_preserved_without_full_text(self):
        """測試 6: PDF 頁碼與 DOCX 段落索引正確轉換保存、嚴格不落盤 full_text，並支援預留 web_sources"""
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="依據教材整理如下。"):
            # PDF 教材來源
            r_pdf = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="hybrid_tutor",
                web_sources=[
                    {
                        "web_title": "Conditional Probability - Wikipedia",
                        "url": "https://en.wikipedia.org/wiki/Conditional_probability",
                        "domain": "en.wikipedia.org",
                        "trust_tier": "reference",
                        "snippet": "Conditional probability definition.",
                    }
                ],
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            # DOCX 教材來源
            r_docx = self.service.ask_new_question(
                question="什麼是期望值？",
                subject="統計學",
                mode="hybrid_tutor",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )

        pdf_mat_sources = [s for s in r_pdf["sources"] if s["source_type"] == "material"]
        pdf_web_sources = [s for s in r_pdf["sources"] if s["source_type"] == "web"]
        self.assertGreaterEqual(len(pdf_mat_sources), 1)
        self.assertEqual(pdf_mat_sources[0]["material_id"], "stat-pdf-1")
        self.assertEqual(pdf_mat_sources[0]["material_title"], "機率2025.pdf")
        self.assertEqual(pdf_mat_sources[0]["file_type"], "pdf")
        self.assertEqual(pdf_mat_sources[0]["page"], 34)
        self.assertIsNone(pdf_mat_sources[0]["section_index"])
        self.assertEqual(len(pdf_web_sources), 1)
        self.assertEqual(pdf_web_sources[0]["url"], "https://en.wikipedia.org/wiki/Conditional_probability")

        docx_sources = [s for s in r_docx["sources"] if s["source_type"] == "material"]
        self.assertGreaterEqual(len(docx_sources), 1)
        self.assertEqual(docx_sources[0]["material_id"], "stat-docx-2")
        self.assertEqual(docx_sources[0]["file_type"], "docx")
        self.assertIsNone(docx_sources[0]["page"], "DOCX 來源不可虛構頁碼")
        self.assertIsNotNone(docx_sources[0]["section_index"])
        self.assertIn(docx_sources[0]["section_index"], (0, 1))

        # 驗證磁碟上所有 JSON 檔案皆不含 full_text
        raw_disk_text = self._read_all_storage_text()
        self.assertNotIn('"full_text"', raw_disk_text)

    def test_07_ai_failure_marks_request_failed_and_sanitizes_sensitive_errors(self):
        """測試 7: AI 呼叫拋出例外時 RequestState 正確轉為 failed，且錯誤診斷嚴格遮罩金鑰與標頭"""
        secret_personal = "my-custom-personal-secret-998877"
        secret_openai = "sk-proj-LeakedSecretToken1234567890"
        secret_gemini = "AIzaSyFakeLeakedGeminiKey123456789012"

        def _raising_qa(captured):
            raise RuntimeError(
                f"HTTP 401 Authorization: Bearer {secret_openai}; "
                f"x-api-key={secret_personal}; "
                f"https://example.test/v1?key={secret_gemini}"
            )

        fake_qa = _RecordingFakeQAService(responder=_raising_qa)
        res = self.service.ask_new_question(
            question="什麼是貝氏定理？",
            subject="統計學",
            ai_source="personal",
            provider="openai",
            personal_key=secret_personal,
            request_id="req-fail-leak-1",
            qa_service=fake_qa,
        )

        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["error"], ConversationService.GENERIC_AI_ERROR_MESSAGE)
        self.assertEqual(res["request"]["status"], "failed")
        self.assertIsNone(res["assistant_message"])

        cid = res["conversation"]["conversation_id"]
        persisted_req = self.service.get_request_state(cid, "req-fail-leak-1")
        self.assertEqual(persisted_req["status"], "failed")
        self.assertIn("[REDACTED]", persisted_req["error_message"])

        # 所有敏感值不得出現在回傳值或磁碟任何檔案中
        all_outputs = json.dumps(res, ensure_ascii=False) + "\n" + self._read_all_storage_text()
        for secret in (secret_personal, secret_openai, secret_gemini):
            self.assertNotIn(secret, all_outputs)

    def test_08_failed_request_safe_retry_reuses_user_message_and_completed_idempotent(self):
        """測試 8: 失敗重試重用原 user_message 不重複建立，且完成後同 request_id 冪等不重跑"""
        attempt = {"count": 0}

        def _flaky_qa(captured):
            attempt["count"] += 1
            if attempt["count"] == 1:
                raise RuntimeError("Transient 503 error")
            return {
                "status": "gemini_success",
                "mode": captured["mode"],
                "ai_source": captured["ai_source"],
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "重試成功後的完整教學回覆。",
                "sources": [],
            }

        fake_qa = _RecordingFakeQAService(responder=_flaky_qa)
        r1 = self.service.ask_new_question(
            question="什麼是超幾何分配？",
            subject="統計學",
            request_id="req-retry-safe-1",
            qa_service=fake_qa,
        )
        cid = r1["conversation"]["conversation_id"]
        orig_uid = r1["user_message"]["message_id"]
        self.assertEqual(r1["status"], "failed")
        self.assertEqual(len(self.service.get_messages(cid)), 1)

        # 使用相同 request_id 重試 → 重用原 user_message，history 不含待重試的 user_message
        r2 = self.service.ask_followup(
            conversation_id=cid,
            question="什麼是超幾何分配？",
            request_id="req-retry-safe-1",
            qa_service=fake_qa,
        )
        self.assertEqual(r2["status"], "completed")
        self.assertTrue(r2["retried"])
        self.assertFalse(r2["reused_existing"])
        self.assertEqual(r2["user_message"]["message_id"], orig_uid)
        self.assertEqual(fake_qa.calls[1]["history"], [])
        msgs = self.service.get_messages(cid)
        self.assertEqual(len(msgs), 2)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

        # 完成後再次送同 request_id → 直接回傳既有結果，不再呼叫 QAService
        r3 = self.service.ask_followup(
            conversation_id=cid,
            question="什麼是超幾何分配？",
            request_id="req-retry-safe-1",
            qa_service=fake_qa,
        )
        self.assertEqual(r3["status"], "completed")
        self.assertTrue(r3["reused_existing"])
        self.assertEqual(len(fake_qa.calls), 2, "已完成請求重送不可再次呼叫 QAService")
        self.assertEqual(r3["assistant_message"]["message_id"], r2["assistant_message"]["message_id"])

    def test_09_archived_and_deleted_conversations_cannot_ask_followup(self):
        """測試 9: 已封存與已軟刪除對話無法執行一般追問，且不會呼叫 QAService"""
        fake_qa = _RecordingFakeQAService()
        r1 = self.service.ask_new_question(question="什麼是二項分配？", subject="統計學", qa_service=fake_qa)
        cid = r1["conversation"]["conversation_id"]
        self.assertEqual(len(fake_qa.calls), 1)

        # 封存後不可追問
        self.service.archive_conversation(cid)
        with self.assertRaises(ConversationValidationError):
            self.service.ask_followup(cid, question="封存中的追問", qa_service=fake_qa)
        self.assertEqual(len(fake_qa.calls), 1)

        # 還原後恢復可追問
        self.service.restore_conversation(cid)
        r_restored = self.service.ask_followup(cid, question="還原後的追問", qa_service=fake_qa)
        self.assertEqual(r_restored["status"], "completed")
        self.assertEqual(len(fake_qa.calls), 2)

        # 軟刪除後不可追問
        self.service.soft_delete_conversation(cid)
        with self.assertRaises(ConversationValidationError):
            self.service.ask_followup(cid, question="軟刪除後的追問", qa_service=fake_qa)
        self.assertEqual(len(fake_qa.calls), 2)

    def test_10_personal_api_key_never_persisted_anywhere_in_storage(self):
        """測試 10: 個人 AI 金鑰僅於當次請求透傳，絕不寫入任何對話、訊息、來源、索引或請求紀錄"""
        personal_secret = "sk-personal-never-persist-xyz987654321"
        observed_keys: List[Any] = []

        def _fake_generate(prompt, **kwargs):
            observed_keys.append(kwargs.get("api_key"))
            return "這是透過個人 AI 產生的教學回答。"

        with patch("src.data.llm_client.LLMClient.generate", side_effect=_fake_generate):
            r1 = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="hybrid_tutor",
                ai_source="personal",
                provider="openai",
                model="gpt-4o-mini",
                personal_key=personal_secret,
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            cid = r1["conversation"]["conversation_id"]
            r2 = self.service.ask_followup(
                conversation_id=cid,
                question="請再舉一個生活例子。",
                ai_source="personal",
                provider="openai",
                model="gpt-4o-mini",
                personal_key=personal_secret,
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )

        self.assertEqual(observed_keys, [personal_secret, personal_secret])
        self.assertEqual(r1["status"], "completed")
        self.assertEqual(r2["status"], "completed")

        # 檢查回傳結構與所有磁碟 JSON 檔案完全不含個人金鑰
        disk_text = self._read_all_storage_text()
        ret_text = json.dumps([r1, r2], ensure_ascii=False)
        self.assertNotIn(personal_secret, disk_text)
        self.assertNotIn(personal_secret, ret_text)
        self.assertNotIn("personal_key", disk_text)

    def test_11_multi_provider_metadata_contract_consistent(self):
        """測試 11: OpenAI / Gemini / Anthropic 與平台／個人模式的 metadata 維持一致供應商中立契約"""
        cases = [
            ("platform", "openai", None, "gpt-6-luna"),
            ("personal", "gemini", "gemini-2.0-flash", "gemini-2.0-flash"),
            ("personal", "anthropic", None, "claude-haiku-5-5"),
        ]
        required_meta_keys = {
            "ai_source",
            "provider",
            "model",
            "used_cloud_ai",
            "response_status",
            "raw_qa_status",
            "mode",
        }

        for ai_src, prov, req_model, expected_model in cases:
            with self.subTest(ai_source=ai_src, provider=prov):
                with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value=prov), \
                     patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
                     patch("src.data.llm_client.LLMClient.generate", return_value=f"來自 {prov} 的回答"):
                    res = self.service.ask_new_question(
                        question="什麼是常態分配？",
                        subject="統計學",
                        mode="free_tutor",
                        ai_source=ai_src,
                        provider=prov,
                        model=req_model,
                        personal_key="sk-temp-provider-check-123456" if ai_src == "personal" else None,
                    )

                asst = res["assistant_message"]
                self.assertTrue(required_meta_keys.issubset(set(asst.keys())))
                self.assertEqual(asst["ai_source"], ai_src)
                self.assertEqual(asst["provider"], prov)
                self.assertEqual(asst["model"], expected_model)
                self.assertTrue(asst["used_cloud_ai"])
                self.assertEqual(asst["response_status"], "cloud_ai_success")
                self.assertEqual(asst["raw_qa_status"], "gemini_success")
                self.assertNotIn("used_gemini", asst)

    def test_12_qa_service_local_fallback_degradation_preserved(self):
        """測試 12: 保留既有 QAService 無金鑰與雲端錯誤時的本地教材檢索 Fallback 能力"""
        # 1. 無 API Key 但有教材 → fallback_no_key，保留教材來源與頁碼
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=False):
            r_no_key = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="hybrid_tutor",
                ai_source="platform",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
        self.assertEqual(r_no_key["status"], "completed")
        self.assertEqual(r_no_key["assistant_message"]["response_status"], "fallback_no_key")
        self.assertFalse(r_no_key["assistant_message"]["used_cloud_ai"])
        self.assertGreaterEqual(len(r_no_key["sources"]), 1)
        self.assertEqual(r_no_key["sources"][0]["page"], 34)

        # 2. 雲端 API 503 降級 → fallback_api_error，保留教材來源
        with patch("src.data.llm_client.LLMClient.generate", side_effect=RuntimeError("openai 服務暫時無法使用 (HTTP 503)")):
            r_api_err = self.service.ask_new_question(
                question="什麼是貝氏定理？",
                subject="統計學",
                mode="hybrid_tutor",
                ai_source="personal",
                provider="openai",
                personal_key="sk-fallback-key-555555",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
        self.assertEqual(r_api_err["status"], "completed")
        self.assertEqual(r_api_err["assistant_message"]["response_status"], "fallback_api_error")
        self.assertFalse(r_api_err["assistant_message"]["used_cloud_ai"])
        self.assertGreaterEqual(len(r_api_err["sources"]), 1)
        self.assertEqual(r_api_err["sources"][0]["page"], 47)
        self.assertNotIn("sk-fallback-key-555555", self._read_all_storage_text())

    def test_13_complete_request_validation_failure_does_not_leave_pending(self):
        """測試 13: complete_request() 驗證失敗或 QAService 回傳缺漏／未知 status 時，絕不留下永久 pending"""
        # 1. 非法 web_sources URL 導致 complete_request() 驗證失敗 → RequestState 安全轉為 failed
        fake_qa = _RecordingFakeQAService()
        r_bad_web = self.service.ask_new_question(
            question="什麼是條件機率？",
            subject="統計學",
            request_id="req-bad-web-1",
            web_sources=[{"url": "javascript:alert(1)", "web_title": "bad"}],
            qa_service=fake_qa,
        )
        cid_web = r_bad_web["conversation"]["conversation_id"]
        self.assertEqual(r_bad_web["status"], "failed")
        self.assertEqual(r_bad_web["error"], ConversationService.GENERIC_AI_ERROR_MESSAGE)
        self.assertIsNone(r_bad_web["assistant_message"])
        req_web = self.service.get_request_state(cid_web, "req-bad-web-1")
        self.assertEqual(req_web["status"], "failed")
        self.assertNotIn("javascript:alert(1)", req_web["error_message"])
        self.assertNotIn("javascript:alert(1)", self._read_all_storage_text())

        # 2. QAService 回傳缺漏 status 與未知 status → 不可誤判為 cloud_ai_success，且安全轉為 failed
        for case_name, bad_status in (("missing", None), ("empty", ""), ("unknown", "mystery_cloud_ok")):
            with self.subTest(bad_status=case_name):
                qa_bad_status = _RecordingFakeQAService(
                    responder=lambda cap, st=bad_status: {
                        "status": st,
                        "answer": "看似有回答但狀態非法",
                        "sources": [],
                    }
                )
                req_id = f"req-bad-status-{case_name}"
                res = self.service.ask_new_question(
                    question="什麼是常態分配？",
                    subject="統計學",
                    request_id=req_id,
                    qa_service=qa_bad_status,
                )
                cid = res["conversation"]["conversation_id"]
                self.assertEqual(res["status"], "failed")
                self.assertIsNone(res["assistant_message"])
                persisted = self.service.get_request_state(cid, req_id)
                self.assertEqual(persisted["status"], "failed")
                self.assertIn("QA_INVALID_RESPONSE", persisted["error_message"])

    def test_14_mid_flight_user_message_soft_delete_prevents_orphan_assistant_reply(self):
        """測試 14: QA 執行期間對應 user_message 被軟刪除時，不寫入孤兒 assistant_message 且收尾為 failed"""
        r1 = self.service.ask_new_question(
            question="第一輪提問",
            subject="統計學",
            qa_service=_RecordingFakeQAService(),
        )
        cid = r1["conversation"]["conversation_id"]

        def _delete_pending_user_mid_flight(captured):
            # 在 QA 執行中找出本次尚未回覆的 pending user_message 並軟刪除
            msgs = self.service.get_messages(cid, include_deleted=False)
            pending_u = next(m for m in msgs if m["role"] == "user" and m["content"] == "第二輪將被刪除的追問")
            self.service.soft_delete_message(cid, pending_u["message_id"])
            return {
                "status": "gemini_success",
                "mode": "hybrid_tutor",
                "ai_source": "platform",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "這則孤兒回覆絕不可寫入",
                "sources": [],
            }

        res = self.service.ask_followup(
            conversation_id=cid,
            question="第二輪將被刪除的追問",
            request_id="req-del-user-mid",
            qa_service=_RecordingFakeQAService(responder=_delete_pending_user_mid_flight),
        )
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["aborted_reason"], "user_message_deleted")
        self.assertIsNone(res["assistant_message"])
        self.assertEqual(res["sources"], [])
        self.assertEqual(self.service.get_request_state(cid, "req-del-user-mid")["status"], "failed")

        # 驗證沒有任何孤兒 assistant_message 存在，且被刪的 user_message 未被復活
        all_msgs = self.service.get_messages(cid, include_deleted=True)
        self.assertEqual(len(all_msgs), 3)  # 第 1 輪 (u+a) + 第 2 輪被刪的 u
        visible_msgs = self.service.get_messages(cid, include_deleted=False)
        self.assertEqual(len(visible_msgs), 2)
        self.assertFalse(any("孤兒回覆" in m["content"] for m in all_msgs))
        deleted_u = next(m for m in all_msgs if m["content"] == "第二輪將被刪除的追問")
        self.assertTrue(deleted_u["is_deleted"])

    def test_15_basic_quoted_auth_and_cookie_credentials_never_persisted(self):
        """測試 15: Authorization Basic、帶引號 Authorization 與 Cookie 憑證絕不被保存或外洩"""
        basic_secret = "dXNlcjpzdXBlcl9zZWNyZXRfMTIz"
        quoted_bearer = "quoted-bearer-token-abc987654"
        cookie_secret = "sess_cookie_secret_xyz777"

        def _raising_cred_qa(captured):
            raise RuntimeError(
                f'HTTP 401 Authorization: Basic {basic_secret}; '
                f'Authorization: "Bearer {quoted_bearer}"; '
                f'Cookie: session_id={cookie_secret}; theme=dark'
            )

        res = self.service.ask_new_question(
            question="什麼是條件機率？",
            subject="統計學",
            request_id="req-cred-mask-1",
            qa_service=_RecordingFakeQAService(responder=_raising_cred_qa),
        )
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["error"], ConversationService.GENERIC_AI_ERROR_MESSAGE)
        cid = res["conversation"]["conversation_id"]
        persisted_req = self.service.get_request_state(cid, "req-cred-mask-1")
        self.assertEqual(persisted_req["status"], "failed")
        self.assertTrue(persisted_req["error_message"].startswith("QA_AUTH_ERROR"))

        all_text = json.dumps(res, ensure_ascii=False) + "\n" + self._read_all_storage_text()
        for secret in (basic_secret, quoted_bearer, cookie_secret):
            self.assertNotIn(secret, all_text)

        # 直接驗證 _sanitize_error_text() 對 Basic / 帶引號 Authorization / Cookie 均正確遮罩
        sanitized = ConversationService._sanitize_error_text(
            f'Authorization: Basic {basic_secret} | Authorization: "Bearer {quoted_bearer}" | Cookie: sid={cookie_secret}'
        )
        for secret in (basic_secret, quoted_bearer, cookie_secret):
            self.assertNotIn(secret, sanitized)
        self.assertIn("[REDACTED]", sanitized)

    def test_16_prompt_material_excerpt_and_local_path_excluded_from_persisted_diagnostics(self):
        """測試 16: 例外包含 Prompt、教材片段、HTTP Payload 與本機絕對路徑時，絕不寫入磁碟診斷"""
        prompt_marker = "SYSTEM_PROMPT_CONFIDENTIAL_DIRECTIVE_999"
        material_marker = "講義機密原文片段_EXCERPT_888"
        local_path = r"C:\Users\yuxun\OneDrive\Desktop\private_exam_draft.pdf"
        payload_marker = '{"messages":[{"role":"user","content":"private_payload_777"}]}'

        def _leaky_qa(captured):
            raise RuntimeError(
                f"Upstream failed for prompt={prompt_marker} material={material_marker} "
                f"file={local_path} body={payload_marker}"
            )

        res = self.service.ask_new_question(
            question="請解說期望值",
            subject="統計學",
            request_id="req-whitelist-diag-1",
            qa_service=_RecordingFakeQAService(responder=_leaky_qa),
        )
        cid = res["conversation"]["conversation_id"]
        persisted_req = self.service.get_request_state(cid, "req-whitelist-diag-1")
        self.assertEqual(res["status"], "failed")
        self.assertEqual(persisted_req["status"], "failed")
        self.assertEqual(persisted_req["error_message"], "QA_EXECUTION_ERROR (RuntimeError)")
        self.assertEqual(res["diagnostic_error"], "QA_EXECUTION_ERROR (RuntimeError)")

        disk_and_ret = json.dumps(res, ensure_ascii=False) + "\n" + self._read_all_storage_text()
        for forbidden in (prompt_marker, material_marker, local_path, "private_payload_777"):
            self.assertNotIn(forbidden, disk_and_ret)

    def test_17_sanitizer_failure_falls_back_safely_to_controlled_code(self):
        """測試 17: 診斷遮罩發生異常或例外 __str__ 失敗時，自動使用安全固定 fallback"""
        class _BrokenStrObject:
            def __str__(self) -> str:
                raise RuntimeError("str failed")

        self.assertEqual(
            ConversationService._sanitize_error_text(_BrokenStrObject()),
            "ERROR_SANITIZATION_FALLBACK",
        )

        # 模擬遮罩函式異常時，_build_safe_qa_diagnostic 與 ask_new_question 仍安全降級，不外洩原始例外
        raw_secret = "RAW_UNMASKED_TOKEN_NEVER_SAVE_12345"

        def _raising_qa(captured):
            raise RuntimeError(f"sensitive={raw_secret}")

        with patch.object(
            ConversationService,
            "_sanitize_error_text",
            side_effect=RuntimeError("sanitizer crashed"),
        ):
            diag = ConversationService._build_safe_qa_diagnostic(
                RuntimeError(f"sensitive={raw_secret}")
            )
            self.assertEqual(diag, "QA_EXECUTION_ERROR")
            self.assertNotIn(raw_secret, diag)

        # 模擬 __str__ 拋出異常的例外進入 ask_new_question
        class _BrokenStrError(Exception):
            def __str__(self) -> str:
                raise ValueError(f"broken {raw_secret}")

        res = self.service.ask_new_question(
            question="測試異常 fallback",
            subject="統計學",
            request_id="req-broken-str-1",
            qa_service=_RecordingFakeQAService(responder=lambda cap: (_ for _ in ()).throw(_BrokenStrError())),
        )
        cid = res["conversation"]["conversation_id"]
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["diagnostic_error"], "QA_EXECUTION_ERROR (_BrokenStrError)")
        self.assertEqual(
            self.service.get_request_state(cid, "req-broken-str-1")["error_message"],
            "QA_EXECUTION_ERROR (_BrokenStrError)",
        )
        self.assertNotIn(raw_secret, self._read_all_storage_text())

    def test_18_ask_new_question_with_pregenerated_conversation_id_idempotent_retry(self):
        """測試 18: ask_new_question() 帶預生成 conversation_id 與相同 request_id 重送不建重複對話且維持狀態保護"""
        pre_cid = "conv-pregen-idempotent-1"
        req_id = "req-pregen-idempotent-1"
        attempts = {"count": 0}

        def _flaky_qa(captured):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("HTTP 503 temporary outage")
            return {
                "status": "gemini_success",
                "mode": captured["mode"],
                "ai_source": captured["ai_source"],
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "預生成 ID 重試成功的回覆。",
                "sources": [],
            }

        fake_qa = _RecordingFakeQAService(responder=_flaky_qa)

        # 1. 首次呼叫失敗 → 建立預生成 conversation_id 與 1 筆 user 訊息
        r1 = self.service.ask_new_question(
            question="什麼是卜瓦松分配？",
            subject="統計學",
            conversation_id=pre_cid,
            request_id=req_id,
            qa_service=fake_qa,
        )
        self.assertEqual(r1["status"], "failed")
        self.assertEqual(r1["conversation"]["conversation_id"], pre_cid)
        orig_uid = r1["user_message"]["message_id"]

        # 2. 使用相同 conversation_id + request_id 重送 ask_new_question → 重用原對話與 user_message
        r2 = self.service.ask_new_question(
            question="什麼是卜瓦松分配？",
            subject="統計學",
            conversation_id=pre_cid,
            request_id=req_id,
            qa_service=fake_qa,
        )
        self.assertEqual(r2["status"], "completed")
        self.assertTrue(r2["retried"])
        self.assertEqual(r2["conversation"]["conversation_id"], pre_cid)
        self.assertEqual(r2["user_message"]["message_id"], orig_uid)
        self.assertEqual(len(self.service.list_active_conversations()), 1)
        self.assertEqual(len(self.service.get_messages(pre_cid)), 2)

        # 3. 完成後再以相同 conversation_id + request_id 重送 → 冪等回傳，不再呼叫 QAService
        r3 = self.service.ask_new_question(
            question="什麼是卜瓦松分配？",
            subject="統計學",
            conversation_id=pre_cid,
            request_id=req_id,
            qa_service=fake_qa,
        )
        self.assertEqual(r3["status"], "completed")
        self.assertTrue(r3["reused_existing"])
        self.assertEqual(len(fake_qa.calls), 2)

        # 4. 封存或軟刪除後，重送同 conversation_id + request_id 仍受狀態防護阻擋
        self.service.archive_conversation(pre_cid)
        with self.assertRaises(ConversationValidationError):
            self.service.ask_new_question(
                question="什麼是卜瓦松分配？",
                subject="統計學",
                conversation_id=pre_cid,
                request_id=req_id,
                qa_service=fake_qa,
            )
        self.service.soft_delete_conversation(pre_cid)
        with self.assertRaises(ConversationValidationError):
            self.service.ask_new_question(
                question="什麼是卜瓦松分配？",
                subject="統計學",
                conversation_id=pre_cid,
                request_id=req_id,
                qa_service=fake_qa,
            )

    def test_19_ask_new_question_different_request_id_cannot_overwrite_existing_conversation(self):
        """測試 19: ask_new_question() 帶既有 conversation_id 但不同（或未提供）request_id 絕不可覆蓋既有對話"""
        pre_cid = "conv-no-overwrite-1"
        fake_qa = _RecordingFakeQAService()
        r1 = self.service.ask_new_question(
            question="原始主要問題",
            subject="統計學",
            conversation_id=pre_cid,
            request_id="req-origin-1",
            qa_service=fake_qa,
        )
        self.assertEqual(r1["status"], "completed")
        self.assertEqual(len(fake_qa.calls), 1)

        # 不同 request_id → 嚴格拒絕
        with self.assertRaises(ConversationValidationError):
            self.service.ask_new_question(
                question="試圖覆蓋的新問題",
                subject="資料結構",
                conversation_id=pre_cid,
                request_id="req-other-2",
                qa_service=fake_qa,
            )

        # 未提供 request_id → 嚴格拒絕
        with self.assertRaises(ConversationValidationError):
            self.service.ask_new_question(
                question="未帶 request_id 試圖覆蓋",
                subject="資料結構",
                conversation_id=pre_cid,
                request_id=None,
                qa_service=fake_qa,
            )

        self.assertEqual(len(fake_qa.calls), 1)
        loaded = self.service.get_conversation(pre_cid)
        self.assertEqual(loaded["conversation"]["title"], "原始主要問題")
        self.assertEqual(len(loaded["messages"]), 2)

    def test_20_fail_request_and_execute_request_return_latest_conversation_state(self):
        """測試 20: 執行期間對話被封存或軟刪除後失敗時，回傳的 conversation 與最新 Repository 狀態一致"""
        # 1. 執行期間被封存後 QA 失敗 → 回傳 conversation.status 必為 archived
        r_arc_init = self.service.ask_new_question(
            question="封存失敗狀態測試起點",
            subject="統計學",
            qa_service=_RecordingFakeQAService(),
        )
        cid_arc = r_arc_init["conversation"]["conversation_id"]

        def _archive_then_raise(captured):
            self.service.archive_conversation(cid_arc)
            raise RuntimeError("HTTP 503 service unavailable")

        res_arc = self.service.ask_followup(
            conversation_id=cid_arc,
            question="封存前送出的追問",
            request_id="req-arc-latest-conv",
            qa_service=_RecordingFakeQAService(responder=_archive_then_raise),
        )
        self.assertEqual(res_arc["status"], "failed")
        self.assertEqual(res_arc["conversation"]["status"], "archived")
        self.assertIsNotNone(res_arc["conversation"]["archived_at"])
        repo_arc = self.service.get_conversation(cid_arc)["conversation"]
        self.assertEqual(res_arc["conversation"]["status"], repo_arc["status"])
        self.assertEqual(res_arc["conversation"]["updated_at"], repo_arc["updated_at"])

        # 2. 執行期間被軟刪除後 QA 失敗 → 回傳 conversation.status 必為 deleted
        r_del_init = self.service.ask_new_question(
            question="軟刪失敗狀態測試起點",
            subject="統計學",
            qa_service=_RecordingFakeQAService(),
        )
        cid_del = r_del_init["conversation"]["conversation_id"]

        def _delete_then_raise(captured):
            self.service.soft_delete_conversation(cid_del)
            raise RuntimeError("HTTP 503 service unavailable")

        res_del = self.service.ask_followup(
            conversation_id=cid_del,
            question="軟刪前送出的追問",
            request_id="req-del-latest-conv",
            qa_service=_RecordingFakeQAService(responder=_delete_then_raise),
        )
        self.assertEqual(res_del["status"], "failed")
        self.assertEqual(res_del["conversation"]["status"], "deleted")
        self.assertIsNotNone(res_del["conversation"]["deleted_at"])
        repo_del = self.service.get_conversation(cid_del, include_deleted_conversation=True)["conversation"]
        self.assertEqual(res_del["conversation"]["status"], repo_del["status"])

    def test_21_max_history_turns_truncates_beyond_five_turns(self):
        """測試 21: 超過 5 輪對話時，max_history_turns 正確截斷為最近 5 輪且排除當前提問"""
        fake_qa = _RecordingFakeQAService()
        r1 = self.service.ask_new_question(question="第 1 輪問題", subject="統計學", qa_service=fake_qa)
        cid = r1["conversation"]["conversation_id"]

        for turn in range(2, 8):
            self.service.ask_followup(
                conversation_id=cid,
                question=f"第 {turn} 輪問題",
                max_history_turns=5,
                qa_service=fake_qa,
            )

        # 第 7 輪呼叫（calls[6]）應只收到第 2～6 輪，共 5 輪，不含第 1 輪與第 7 輪
        turn7_history = fake_qa.calls[6]["history"]
        self.assertEqual(len(turn7_history), 5)
        self.assertEqual(
            [h["user"] for h in turn7_history],
            ["第 2 輪問題", "第 3 輪問題", "第 4 輪問題", "第 5 輪問題", "第 6 輪問題"],
        )

    def test_22_material_id_passed_through_and_restricts_retrieval_scope(self):
        """測試 22: 指定 material_id 正確傳遞至 QAService 並限定單一教材檢索範圍"""
        # 1. 真實 QAService 驗證：指定 stat-docx-2 查「期望值」命中 DOCX；查只存在 PDF 的「條件機率」回 no_evidence
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="依據指定講義回答。"):
            r_docx = self.service.ask_new_question(
                question="什麼是期望值？",
                subject="統計學",
                material_id="stat-docx-2",
                mode="material_only",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            r_pdf_blocked = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                material_id="stat-docx-2",
                mode="material_only",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )

        self.assertEqual(r_docx["assistant_message"]["response_status"], "cloud_ai_success")
        self.assertTrue(all(s["material_id"] == "stat-docx-2" for s in r_docx["sources"]))
        self.assertEqual(r_pdf_blocked["assistant_message"]["response_status"], "no_evidence")
        self.assertEqual(r_pdf_blocked["sources"], [])

        # 2. Fake QAService 驗證 ask_followup 的 material_id 正確透傳
        fake_qa = _RecordingFakeQAService()
        cid = r_docx["conversation"]["conversation_id"]
        self.service.ask_followup(
            conversation_id=cid,
            question="請改看這份 PDF",
            material_id="stat-pdf-1",
            qa_service=fake_qa,
        )
        self.assertEqual(fake_qa.calls[0]["material_id"], "stat-pdf-1")

    def test_23_platform_provider_and_model_recorded_consistently_end_to_end(self):
        """測試 23: 完整鏈路 ConversationService -> QAService -> LLMClient -> Provider 的供應商與模型紀錄完全一致"""
        from unittest.mock import MagicMock

        def _fake_resp(body):
            m = MagicMock()
            m.read.return_value = json.dumps(body).encode("utf-8")
            m.__enter__.return_value = m
            m.__exit__.return_value = False
            return m

        env = {
            "OPENAI_API_KEY": "sk-plat-oa",
            "GEMINI_API_KEY": "AIza-plat-gem",
            "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
            "STUDYFLOW_PLATFORM_MODEL": "gemini-3.8-flash",
        }
        gem_resp = {"candidates": [{"content": {"parts": [{"text": "依據第 34 頁，條件機率定義為 P(A|B)=P(A∩B)/P(B)。"}]}}]}

        with patch.dict(os.environ, env, clear=True), \
             patch("urllib.request.urlopen", return_value=_fake_resp(gem_resp)) as mock_open:
            r1 = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="hybrid_tutor",
                ai_source="platform",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            cid = r1["conversation"]["conversation_id"]
            r2 = self.service.ask_followup(
                conversation_id=cid,
                question="可以舉個生活例子嗎？",
                mode="hybrid_tutor",
                ai_source="platform",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )

        # 實際送出的兩次 HTTP 請求皆指向 gemini-3.8-flash
        self.assertEqual(mock_open.call_count, 2)
        for call in mock_open.call_args_list:
            self.assertIn("gemini-3.8-flash:generateContent", call[0][0].full_url)

        # 持久化與回傳的 assistant_message 紀錄之 provider/model 與實際請求 100% 一致
        for r in (r1, r2):
            self.assertEqual(r["assistant_message"]["ai_source"], "platform")
            self.assertEqual(r["assistant_message"]["provider"], "gemini")
            self.assertEqual(r["assistant_message"]["model"], "gemini-3.8-flash")
            self.assertTrue(r["assistant_message"]["used_cloud_ai"])

        reloaded = self.service.get_conversation(cid)
        asst_msgs = [m for m in reloaded["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(asst_msgs), 2)
        self.assertTrue(all(m["provider"] == "gemini" and m["model"] == "gemini-3.8-flash" for m in asst_msgs))

    def test_24_invalid_platform_provider_and_missing_key_never_record_wrong_provider_or_call_api(self):
        """測試 24: 無效平台供應商不發 API、不記錄錯誤預設供應商或模型；缺 Key 不切換他家供應商"""
        env_bad = {
            "OPENAI_API_KEY": "sk-oa-secret",
            "GEMINI_API_KEY": "AIza-gem-secret",
            "STUDYFLOW_PLATFORM_PROVIDER": "not_a_provider",
        }
        with patch.dict(os.environ, env_bad, clear=True), \
             patch("urllib.request.urlopen", side_effect=AssertionError("無效平台設定不得發出 API 請求")):
            r_bad = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="hybrid_tutor",
                ai_source="platform",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
        asst_bad = r_bad["assistant_message"]
        self.assertFalse(asst_bad["used_cloud_ai"])
        self.assertIsNone(asst_bad["provider"])
        self.assertIsNone(asst_bad["model"])
        self.assertEqual(asst_bad["response_status"], "fallback_api_error")

        env_no_key = {
            "OPENAI_API_KEY": "sk-oa-secret",
            "STUDYFLOW_PLATFORM_PROVIDER": "anthropic",
        }
        with patch.dict(os.environ, env_no_key, clear=True), \
             patch("urllib.request.urlopen", side_effect=AssertionError("指定供應商缺 Key 不得發出 API 請求")):
            r_no_key = self.service.ask_new_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="hybrid_tutor",
                ai_source="platform",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
        asst_nk = r_no_key["assistant_message"]
        self.assertFalse(asst_nk["used_cloud_ai"])
        self.assertEqual(asst_nk["provider"], "anthropic")
        self.assertEqual(asst_nk["response_status"], "fallback_no_key")

    def test_25_personal_ai_and_legacy_model_history_unaffected_in_conversation(self):
        """測試 25: 個人 AI 在 ConversationService 不受平台設定干擾，且已保存之舊模型名稱對話歷史仍可正常讀取"""
        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({
            "content": [{"text": "來自個人 Anthropic 的回覆。"}]
        }).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False

        env = {
            "STUDYFLOW_PLATFORM_PROVIDER": "invalid_platform_env",
            "STUDYFLOW_PLATFORM_MODEL": "gemini-3.8-flash",
        }
        with patch.dict(os.environ, env, clear=True), \
             patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
            r_pers = self.service.ask_new_question(
                question="什麼是貝氏定理？",
                subject="統計學",
                mode="free_tutor",
                ai_source="personal",
                provider="anthropic",
                model="claude-3-5-sonnet-latest",
                personal_key="sk-ant-personal-secret",
            )
        asst = r_pers["assistant_message"]
        self.assertEqual(asst["ai_source"], "personal")
        self.assertEqual(asst["provider"], "anthropic")
        self.assertEqual(asst["model"], "claude-3-5-sonnet-latest")
        self.assertTrue(asst["used_cloud_ai"])
        sent_body = json.loads(mock_open.call_args[0][0].data.decode("utf-8"))
        self.assertEqual(sent_body["model"], "claude-3-5-sonnet-latest")

        # 驗證歷史對話中保存的舊模型名稱（gemini-1.5-flash）仍可正常保存、載入與讀取歷史
        legacy_conv = self.service.create_conversation(title="舊版模型歷史對話", subject_hint="統計學")["conversation"]
        lcid = legacy_conv["conversation_id"]
        legacy_user = self.service.add_user_message(lcid, "舊問題")["message"]
        self.service.add_assistant_message(
            lcid,
            "舊回覆",
            parent_message_id=legacy_user["message_id"],
            ai_source="platform",
            provider="gemini",
            model="gemini-1.5-flash",
            used_cloud_ai=True,
            response_status="cloud_ai_success",
        )
        loaded = self.service.get_conversation(lcid)
        self.assertEqual(loaded["messages"][1]["model"], "gemini-1.5-flash")
        self.assertEqual(len(self.service.get_qa_history(lcid)), 1)


if __name__ == "__main__":
    unittest.main()
