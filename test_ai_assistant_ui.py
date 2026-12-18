# test_ai_assistant_ui.py
"""StudyFlow Phase 1E-1 單元與整合測試：AI 學習助教多對話 UI 控制器與防覆蓋狀態層

驗證範圍（全 Mock，不呼叫任何真實雲端 API）：
1. 新問題建立獨立對話（預生成 conversation_id + request_id，自動切換 active_conv_id）。
2. 後續提問延續原對話，保留最多 5 輪歷史限制。
3. 不同對話的 history 嚴格隔離不混用。
4. 重新整理（handle_page_load）由磁碟 ConversationService 恢復最近 active 對話（無對話顯示歡迎畫面）。
5. 每輪 AI 回覆獨立顯示該輪教材來源（PDF 頁碼、DOCX 段落、教材 ID、標題，絕不含全文；含預留 web 來源）。
6. 失敗重試嚴格沿用相同 request_id 不重複建 user_message；重載可恢復原未完成請求，無法恢復時明確拒絕不假造 request_id。
7. session_id + view_epoch 防止過期長請求完成後覆蓋使用者已切換的新畫面（使用 Gradio 6 gr.skip()，不中斷後端寫入）。
8. personal_key 絕不進入任何 gr.State、HTML 或磁碟持久化資料。
9. hybrid_tutor / material_only / free_tutor 三種教學模式正確傳遞。
10. 平台 AI（model=None）與個人 AI（provider/model/personal_key）參數正確傳遞。
11. app.build_app() 可於 Gradio 6.32.0 正常建構且不破壞其他頁面。
"""

from html.parser import HTMLParser
import json
import os
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.config import NAVIGATION_PAGES
from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import ConversationService
from src.data.llm_client import LLMClient
from src.data.qa_service import QAService
from src.ui.pages.ai_assistant import (
    AIAssistantController,
    CONVERSATION_NAVIGATOR_JS,
    SUBJECT_UNSPECIFIED_LABEL,
    SUBJECT_UNSPECIFIED_VALUE,
    WELCOME_SAMPLE_PROMPTS,
    _render_conversation_navigator_html,
    _render_turn_sources_html,
    extract_conversation_nav_items,
    render_safe_markdown_html,
)
from src.ui.styles import CUSTOM_CSS


class _NavStreamParser(HTMLParser):
    """解析 stream_html 中的導覽容器、桌機節點、手機目錄項目與訊息錨點，驗證真實 DOM 對應關係"""

    def __init__(self) -> None:
        super().__init__()
        self.nav_attrs: Dict[str, str] = {}
        self.mobile_attrs: Dict[str, str] = {}
        self.desktop_nodes: List[Dict[str, Any]] = []
        self.mobile_nodes: List[Dict[str, Any]] = []
        self.turn_anchors: List[Dict[str, str]] = []
        self._in_tooltip_text = False
        self._current_node: Dict[str, Any] = {}

    def handle_starttag(self, tag: str, attrs: List[Any]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        if tag == "nav" and attr_map.get("id") == "sf-conv-nav":
            self.nav_attrs = attr_map
        elif tag == "details" and attr_map.get("id") == "sf-conv-nav-mobile":
            self.mobile_attrs = attr_map
        elif tag == "a" and "sf-conv-nav-node" in classes:
            node = dict(attr_map)
            node["tooltip_text"] = ""
            self.desktop_nodes.append(node)
            self._current_node = node
        elif tag == "a" and "sf-conv-nav-mobile-item" in classes:
            self.mobile_nodes.append(dict(attr_map))
        elif tag == "span" and "sf-conv-nav-tooltip-text" in classes:
            self._in_tooltip_text = True
        elif tag == "section" and "sf-turn-anchor" in classes:
            self.turn_anchors.append(attr_map)

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self._in_tooltip_text:
            self._in_tooltip_text = False

    def handle_data(self, data: str) -> None:
        if self._in_tooltip_text and self._current_node:
            self._current_node["tooltip_text"] += data


def _parse_nav_and_anchors(stream_html: str) -> _NavStreamParser:
    parser = _NavStreamParser()
    parser.feed(stream_html or "")
    return parser


class _FakeMaterialService:
    def __init__(self, materials: List[Dict[str, Any]]) -> None:
        self._materials = materials

    def get_all_subjects(self) -> List[str]:
        seen: List[str] = []
        for m in self._materials:
            s = m.get("subject", "")
            if s and s not in seen:
                seen.append(s)
        return seen

    def get_materials_by_subject(self, subject: str) -> List[Dict[str, Any]]:
        return [m for m in self._materials if m.get("subject") == subject]


class _FakeQAService:
    def __init__(self, responder=None) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._responder = responder

    def answer_question(self, **kwargs) -> Dict[str, Any]:
        captured = dict(kwargs)
        captured["history"] = [dict(h) for h in (kwargs.get("history") or [])]
        self.calls.append(captured)
        if self._responder is not None:
            return self._responder(captured)
        return {
            "status": "gemini_success",
            "mode": kwargs.get("mode", "hybrid_tutor"),
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": kwargs.get("provider", "openai"),
            "model": kwargs.get("model") or "gpt-4o-mini",
            "intent": {"question_types": ["concept"]},
            "quality_check": {"overall_status": "pass"},
            "used_gemini": True,
            "answer": f"教學回覆：{kwargs['question']}",
            "sources": [],
        }


class TestAIAssistantUIPhase1E1(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_ui_1e1_")
        self.storage_dir = os.path.join(self.temp_dir, "conversations")
        self.repo = JsonConversationRepository(storage_dir=self.storage_dir)
        self.conv_service = ConversationService(repository=self.repo)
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
                "subject": "統計學",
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
                            "條件機率 (Conditional Probability)：P(A|B) = P(A ∩ B) / P(B)。\n"
                            + ("補充背景說明文字。" * 45)
                            + " FULL_TEXT_ONLY_SENTINEL_NEVER_RENDER_IN_HTML"
                        ),
                    }
                ]
            },
            "stat-docx-2": {
                "sections": [
                    {"type": "heading", "index": 0, "text": "第一章 期望值"},
                    {
                        "type": "paragraph",
                        "index": 1,
                        "text": "期望值 (Expected Value) 為隨機變數的加權平均。",
                    },
                ]
            },
            "ds-pdf-3": {
                "pages": [
                    {
                        "page": 2,
                        "text": "--- [第 2 頁 / 共 24 頁] ---\n堆疊 Stack 為後進先出 (LIFO) 結構。",
                    }
                ]
            },
        }
        self.fake_mat_svc = _FakeMaterialService(self.mock_materials)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_controller(self, qa_service=None) -> AIAssistantController:
        return AIAssistantController(
            conversation_service=self.conv_service,
            material_service=self.fake_mat_svc,
            llm_client=LLMClient,
            qa_service=qa_service,
        )

    def _read_all_storage_text(self) -> str:
        parts: List[str] = []
        for root, _, files in os.walk(self.storage_dir):
            for fname in files:
                with open(os.path.join(root, fname), "r", encoding="utf-8") as f:
                    parts.append(f.read())
        return "\n".join(parts)

    def test_01_new_question_creates_independent_conversation_with_pregenerated_ids(self):
        """測試 1: 點擊開新對話預生成 ID，首次送出建立獨立對話並切換為延續追問"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)

        # 初始點開新對話
        new_out = ctrl.handle_start_new_conversation("")
        sid, active_cid, draft_cid, draft_rid, failed_req, header, stream, _, _, _, _, btn = new_out
        self.assertTrue(bool(sid))
        self.assertIsNone(active_cid)
        self.assertTrue(bool(draft_cid))
        self.assertTrue(bool(draft_rid))
        self.assertIsNone(failed_req)
        self.assertIn("新對話", header)
        self.assertIn("開始新的學習對話", stream)
        self.assertEqual(btn["value"], "送出新問題")

        # 第一次送出建立使用預生成 ID 的獨立對話
        sub1 = ctrl.handle_submit(
            sid, active_cid, draft_cid, draft_rid,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "什麼是條件機率？",
        )
        self.assertEqual(sub1[1], draft_cid)
        self.assertIn("延續追問", sub1[5])
        self.assertIn("什麼是條件機率？", sub1[6])
        self.assertEqual(sub1[11]["value"], "送出追問")

        # 再次點開新對話並提問，建立第二個獨立對話
        new_out2 = ctrl.handle_start_new_conversation(sid)
        draft_cid2, draft_rid2 = new_out2[2], new_out2[3]
        self.assertNotEqual(draft_cid2, draft_cid)

        sub2 = ctrl.handle_submit(
            sid, None, draft_cid2, draft_rid2,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "什麼是 Stack 堆疊？",
        )
        self.assertEqual(sub2[1], draft_cid2)
        self.assertEqual(len(self.conv_service.list_active_conversations()), 2)

    def test_02_followup_continues_active_conversation_with_max_five_turns(self):
        """測試 2: 後續提問延續原對話，並保留後端最多 5 輪歷史限制"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        new_out = ctrl.handle_start_new_conversation("")
        sid, _, draft_cid, draft_rid = new_out[0], new_out[1], new_out[2], new_out[3]

        sub = ctrl.handle_submit(
            sid, None, draft_cid, draft_rid,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "第 1 輪問題",
        )
        active_cid = sub[1]

        for turn in range(2, 8):
            sub = ctrl.handle_submit(
                sid, active_cid, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                f"第 {turn} 輪問題",
            )
            self.assertEqual(sub[1], active_cid)

        self.assertEqual(len(self.conv_service.list_active_conversations()), 1)
        self.assertEqual(len(self.conv_service.get_messages(active_cid)), 14)
        # 第 7 輪只傳最近 5 輪（第 2～6 輪），不含第 1 輪與第 7 輪
        turn7_hist = fake_qa.calls[6]["history"]
        self.assertEqual(len(turn7_hist), 5)
        self.assertEqual(
            [h["user"] for h in turn7_hist],
            ["第 2 輪問題", "第 3 輪問題", "第 4 輪問題", "第 5 輪問題", "第 6 輪問題"],
        )

    def test_03_different_conversations_history_strictly_isolated(self):
        """測試 3: 不同對話的 history 嚴格隔離不混用"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")

        # 對話 A
        s_a1 = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 問題一：條件機率",
        )
        cid_a = s_a1[1]
        ctrl.handle_submit(
            sid, cid_a, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 追問二：分母為什麼是 P(B)",
        )

        # 開新對話 B
        new_b = ctrl.handle_start_new_conversation(sid)
        s_b1 = ctrl.handle_submit(
            sid, None, new_b[2], new_b[3],
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 B 問題一：Stack",
        )
        cid_b = s_b1[1]
        ctrl.handle_submit(
            sid, cid_b, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 B 追問二：Push 時間複雜度",
        )

        self.assertEqual(fake_qa.calls[0]["history"], [])
        self.assertEqual([h["user"] for h in fake_qa.calls[1]["history"]], ["對話 A 問題一：條件機率"])
        self.assertEqual(fake_qa.calls[2]["history"], [], "開新對話 B 時不得混入對話 A 歷史")
        self.assertEqual([h["user"] for h in fake_qa.calls[3]["history"]], ["對話 B 問題一：Stack"])

    def test_04_page_reload_recovers_latest_active_conversation_from_disk(self):
        """測試 4: 重新整理（全新實例）可由磁碟恢復最近 active 對話，無對話則顯示歡迎畫面"""
        fake_qa = _FakeQAService()
        ctrl1 = self._make_controller(qa_service=fake_qa)

        # 尚無對話時載入 → 乾淨歡迎畫面
        empty_load = ctrl1.handle_page_load("")
        self.assertIsNone(empty_load[1])
        self.assertTrue(bool(empty_load[2]))  # draft_conv_id
        self.assertIn("開始新的學習對話", empty_load[6])
        self.assertEqual(empty_load[10]["value"], "送出新問題")

        # 建立兩筆對話
        sid = empty_load[0]
        r1 = ctrl1.handle_submit(
            sid, None, empty_load[2], empty_load[3],
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "較早的對話問題",
        )
        cid1 = r1[1]
        new2 = ctrl1.handle_start_new_conversation(sid)
        r2 = ctrl1.handle_submit(
            sid, None, new2[2], new2[3],
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "最新的對話問題",
        )
        cid2 = r2[1]
        self.assertNotEqual(cid1, cid2)

        # 模擬瀏覽器 F5 重整：全新 Repository、Service、Controller 與空白 session_id
        fresh_repo = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        fresh_svc = ConversationService(repository=fresh_repo)
        fresh_ctrl = AIAssistantController(
            conversation_service=fresh_svc,
            material_service=self.fake_mat_svc,
            llm_client=LLMClient,
            qa_service=fake_qa,
        )
        reloaded = fresh_ctrl.handle_page_load("")
        self.assertEqual(reloaded[1], cid2, "重整後應恢復最近一筆 active 對話")
        self.assertIn("最新的對話問題", reloaded[6])
        self.assertIn("延續追問", reloaded[5])
        self.assertEqual(reloaded[10]["value"], "送出追問")

    def test_05_per_turn_sources_rendered_independently_without_full_text(self):
        """測試 5: 每輪 AI 回覆獨立顯示各自教材來源（PDF 頁碼／DOCX 段落／ID），不含全文，且支援預留網路來源"""
        # 使用真實 QAService + mock 教材與 mock LLMClient.generate
        orig_answer = QAService.answer_question

        def _patched_answer(**kwargs):
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        ctrl = self._make_controller(qa_service=QAService)
        sid = ctrl.sessions.ensure_session("")

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="依據教材整理的教學說明。"), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            # 第 1 輪：命中 PDF 第 34 頁
            t1 = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )
            cid = t1[1]
            # 第 2 輪：命中 DOCX 段落
            t2 = ctrl.handle_submit(
                sid, cid, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是期望值？",
            )

        stream_html = t2[6]
        # 兩輪各自有獨立的 <details class="sf-turn-sources">，不會互相覆蓋
        self.assertEqual(stream_html.count('<details class="sf-turn-sources">'), 2)
        self.assertIn("機率2025.pdf", stream_html)
        self.assertIn("第 34 頁", stream_html)
        self.assertIn("stat-pdf-1", stream_html)
        self.assertIn("統計補充講義.docx", stream_html)
        self.assertIn("stat-docx-2", stream_html)
        self.assertNotIn("FULL_TEXT_ONLY_SENTINEL_NEVER_RENDER_IN_HTML", stream_html)

        # 驗證預留網路來源渲染結構（無外部搜尋功能，僅結構驗證）
        web_html = _render_turn_sources_html([
            {
                "source_type": "web",
                "citation_label": "W1",
                "web_title": "Conditional Probability Reference",
                "domain": "example.edu",
                "url": "https://example.edu/prob",
                "snippet": "Reference definition.",
            }
        ])
        self.assertIn('data-source-type="web"', web_html)
        self.assertIn("https://example.edu/prob", web_html)
        self.assertIn("example.edu", web_html)

    def test_06_failed_request_retry_reuses_same_request_id_and_refuses_unsafe_retry(self):
        """測試 6: 失敗重試嚴格沿用原 request_id 不重複建 user_message；重載可恢復原請求且不假造新 request_id"""
        attempts = {"count": 0}

        def _flaky(captured):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("HTTP 503 temporary failure")
            return {
                "status": "gemini_success",
                "mode": captured["mode"],
                "ai_source": captured["ai_source"],
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "沿用原請求重試成功的教學回覆。",
                "sources": [],
            }

        fake_qa = _FakeQAService(responder=_flaky)
        ctrl = self._make_controller(qa_service=fake_qa)
        new_out = ctrl.handle_start_new_conversation("")
        sid, _, draft_cid, draft_rid = new_out[0], new_out[1], new_out[2], new_out[3]

        # 1. 首次失敗
        fail_out = ctrl.handle_submit(
            sid, None, draft_cid, draft_rid,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "什麼是貝氏定理？",
        )
        failed_state = fail_out[4]
        self.assertIsNotNone(failed_state)
        self.assertEqual(failed_state["conversation_id"], draft_cid)
        self.assertEqual(failed_state["request_id"], draft_rid)
        self.assertTrue(fail_out[8]["visible"])
        self.assertEqual(len(self.conv_service.get_messages(draft_cid)), 1)
        orig_uid = self.conv_service.get_messages(draft_cid)[0]["message_id"]

        # 2. 模擬重整後仍可從磁碟安全還原原 request_id
        reloaded = ctrl.handle_page_load("")
        reloaded_sid = reloaded[0]
        recovered_failed = reloaded[4]
        self.assertIsNotNone(recovered_failed)
        self.assertEqual(recovered_failed["request_id"], draft_rid)
        self.assertTrue(reloaded[8]["visible"])

        # 3. 執行重試 → 沿用相同 request_id 與 user_message_id，不建立重複 user_message
        retry_out = ctrl.handle_retry(
            reloaded_sid, recovered_failed,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
        )
        self.assertIsNone(retry_out[4])
        self.assertFalse(retry_out[8]["visible"])
        msgs = self.conv_service.get_messages(draft_cid)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["message_id"], orig_uid)
        self.assertEqual(msgs[1]["request_id"], draft_rid)

        # 4. 原請求已完成或條件不足時，明確拒絕重試且絕不假造新 request_id 呼叫 QAService
        calls_before = len(fake_qa.calls)
        refused_completed = ctrl.handle_retry(
            reloaded_sid, recovered_failed,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
        )
        refused_none = ctrl.handle_retry(
            reloaded_sid, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
        )
        self.assertEqual(len(fake_qa.calls), calls_before)
        self.assertIn("無法沿用原請求重試", refused_completed[7])
        self.assertIn("找不到可安全重試的原請求", refused_none[7])

    def test_07_stale_background_request_does_not_overwrite_switched_view(self):
        """測試 7: 長時間請求完成前若使用者已開新對話或切換對話，舊請求回傳 gr.skip() 不覆蓋新畫面且不中斷後端寫入"""
        ctrl = None

        def _slow_qa_with_user_switch(captured):
            # 模擬使用者在 QA 執行期間點了「＋ 提出新問題（開新對話）」
            ctrl.handle_start_new_conversation(sid)
            return {
                "status": "gemini_success",
                "mode": "hybrid_tutor",
                "ai_source": "platform",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "對話 A 背景完成後的回覆。",
                "sources": [],
            }

        fake_qa = _FakeQAService(responder=_slow_qa_with_user_switch)
        ctrl = self._make_controller(qa_service=fake_qa)
        init = ctrl.handle_start_new_conversation("")
        sid, _, cid_a, rid_a = init[0], init[1], init[2], init[3]

        stale_out = ctrl.handle_submit(
            sid, None, cid_a, rid_a,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 的慢速問題",
        )

        # 1. 後端寫入未被中斷，對話 A 完整保存在磁碟
        saved_a = self.conv_service.get_conversation(cid_a)
        self.assertIsNotNone(saved_a)
        self.assertEqual(len(saved_a["messages"]), 2)
        self.assertEqual(saved_a["messages"][1]["content"], "對話 A 背景完成後的回覆。")

        # 2. 過期事件不得覆蓋目前畫面（全部主視圖欄位回傳 Gradio 6 gr.skip()）
        skip_token = gr.skip()
        for idx in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11):
            self.assertEqual(stale_out[idx], skip_token, f"輸出索引 {idx} 應為 gr.skip() 避免覆蓋新畫面")
        self.assertIn("背景對話", stale_out[7])
        # Session 仍停留在開新對話的 None 狀態，未被拉回 cid_a
        self.assertIsNone(ctrl.sessions.get_state(sid)["active_conv_id"])

    def test_08_personal_key_never_stored_in_state_or_disk(self):
        """測試 8: personal_key 僅透傳當次請求，絕不進入 gr.State、HTML 或任何磁碟檔案"""
        secret_key = "sk-ui-personal-never-save-777888999"
        attempts = {"n": 0}

        def _qa_responder(captured):
            attempts["n"] += 1
            if attempts["n"] == 2:
                raise RuntimeError(f"HTTP 401 Authorization: Bearer {secret_key}")
            return {
                "status": "gemini_success",
                "mode": captured["mode"],
                "ai_source": captured["ai_source"],
                "provider": captured["provider"],
                "model": captured["model"],
                "used_gemini": True,
                "answer": "個人 AI 回答成功。",
                "sources": [],
            }

        fake_qa = _FakeQAService(responder=_qa_responder)
        ctrl = self._make_controller(qa_service=fake_qa)
        init = ctrl.handle_start_new_conversation("")
        sid, _, draft_cid, draft_rid = init[0], init[1], init[2], init[3]

        # 1. 成功新問題
        out1 = ctrl.handle_submit(
            sid, None, draft_cid, draft_rid,
            "統計學", "__ALL__", "hybrid_tutor", "personal", "openai", "gpt-4o", secret_key,
            "第一題個人 AI 提問",
        )
        cid = out1[1]
        # 2. 失敗追問（產生 failed_req_state）
        out2 = ctrl.handle_submit(
            sid, cid, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "personal", "openai", "gpt-4o", secret_key,
            "第二題失敗追問",
        )
        failed_state = out2[4]
        self.assertIsNotNone(failed_state)
        self.assertNotIn("personal_key", failed_state)

        # 3. 重試成功（重新由輸入框透傳 personal_key）
        out3 = ctrl.handle_retry(
            sid, failed_state,
            "統計學", "__ALL__", "hybrid_tutor", "personal", "openai", "gpt-4o", secret_key,
        )

        # 確認三次皆有透傳給 QAService
        self.assertEqual([c["personal_key"] for c in fake_qa.calls], [secret_key, secret_key, secret_key])

        # 確認任何回傳 State、HTML 與磁碟 JSON 皆完全不含 secret_key
        all_serialized = json.dumps([out1, out2, out3], ensure_ascii=False, default=str)
        disk_text = self._read_all_storage_text()
        self.assertNotIn(secret_key, all_serialized)
        self.assertNotIn(secret_key, disk_text)
        self.assertNotIn("personal_key", disk_text)

    def test_09_all_three_tutor_modes_passed_correctly(self):
        """測試 9: hybrid_tutor、material_only、free_tutor 三種教學模式皆正確傳遞與顯示"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")

        expected_labels = {
            "hybrid_tutor": "教材＋知識補充",
            "material_only": "教材優先",
            "free_tutor": "自由學習",
        }
        for mode, label in expected_labels.items():
            with self.subTest(mode=mode):
                out = ctrl.handle_submit(
                    sid, None, None, None,
                    "統計學" if mode != "free_tutor" else "",
                    "__ALL__", mode, "platform", "openai", "gpt-4o-mini", "",
                    f"測試 {mode} 模式問題",
                )
                self.assertEqual(fake_qa.calls[-1]["mode"], mode)
                self.assertIn(label, out[6])

    def test_10_platform_and_personal_ai_provider_model_params_accurate(self):
        """測試 10: 平台 AI 不誤傳個人下拉模型（model=None），個人 AI 正確傳遞 provider 與 model"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")

        # 1. 平台 AI：即使下拉框保留 gpt-4o-mini，應傳 model=None 讓後端自行決定平台預設模型
        ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "free_tutor", "platform", "openai", "gpt-4o-mini", "",
            "平台模式提問",
        )
        plat_call = fake_qa.calls[-1]
        self.assertEqual(plat_call["ai_source"], "platform")
        self.assertIsNone(plat_call["model"])
        self.assertIsNone(plat_call["personal_key"])

        # 2. 個人 AI（Anthropic）：正確傳遞 provider、model 與 personal_key
        ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "free_tutor", "personal", "anthropic", "claude-3-5-sonnet-latest",
            "sk-ant-temp-key-123456",
            "個人 Anthropic 模式提問",
        )
        pers_call = fake_qa.calls[-1]
        self.assertEqual(pers_call["ai_source"], "personal")
        self.assertEqual(pers_call["provider"], "anthropic")
        self.assertEqual(pers_call["model"], "claude-3-5-sonnet-latest")
        self.assertEqual(pers_call["personal_key"], "sk-ant-temp-key-123456")

    def test_11_gradio_blocks_build_app_constructs_cleanly(self):
        """測試 11: app.build_app() 可於 Gradio 6 正常建構且不破壞既有頁面"""
        import app as studyflow_app
        blocks = studyflow_app.build_app()
        self.assertIsInstance(blocks, gr.Blocks)

    def test_12_personal_ai_retry_after_reload_blocked_without_key_and_succeeds_with_key(self):
        """測試 12: 個人 AI 重整後未輸入金鑰會阻止重試（不降級、不建新 request_id）；重輸金鑰後沿用原條件重試成功"""
        secret_1 = "sk-ant-retry-secret-111222"
        secret_2 = "sk-ant-retry-secret-333444"
        attempts = {"count": 0}

        def _flaky_personal(captured):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("HTTP 503 personal upstream error")
            return {
                "status": "gemini_success",
                "mode": captured["mode"],
                "ai_source": captured["ai_source"],
                "provider": captured["provider"],
                "model": captured["model"],
                "used_gemini": True,
                "answer": "個人 AI 重試成功回覆。",
                "sources": [],
            }

        fake_qa = _FakeQAService(responder=_flaky_personal)
        ctrl = self._make_controller(qa_service=fake_qa)
        init = ctrl.handle_start_new_conversation("")
        sid, _, draft_cid, draft_rid = init[0], init[1], init[2], init[3]

        # 1. 個人 AI 首次提問失敗
        fail_out = ctrl.handle_submit(
            sid, None, draft_cid, draft_rid,
            "統計學", "stat-pdf-1", "material_only", "personal",
            "anthropic", "claude-3-5-sonnet-latest", secret_1,
            "請依講義說明條件機率",
        )
        failed_state = fail_out[4]
        expected_keys = {
            "conversation_id", "request_id", "question", "is_new_question",
            "mode", "subject", "material_id", "ai_source", "provider", "model",
        }
        self.assertEqual(set(failed_state.keys()), expected_keys)
        self.assertEqual(failed_state["ai_source"], "personal")
        self.assertEqual(failed_state["provider"], "anthropic")
        self.assertEqual(failed_state["model"], "claude-3-5-sonnet-latest")
        self.assertEqual(failed_state["mode"], "material_only")
        self.assertEqual(failed_state["subject"], "統計學")
        self.assertEqual(failed_state["material_id"], "stat-pdf-1")
        self.assertNotIn("personal_key", failed_state)

        # 2. 模擬瀏覽器 F5 重整（空白 session_id、輸入框金鑰歸空）
        reloaded = ctrl.handle_page_load("")
        reloaded_sid = reloaded[0]
        recovered = reloaded[4]
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered["request_id"], draft_rid)
        self.assertEqual(recovered["ai_source"], "personal")
        self.assertEqual(recovered["provider"], "anthropic")
        self.assertEqual(recovered["model"], "claude-3-5-sonnet-latest")
        self.assertEqual(recovered["material_id"], "stat-pdf-1")
        self.assertNotIn("personal_key", recovered)
        self.assertIn("重新輸入個人 API Key", reloaded[9])

        # 3. 未重新輸入金鑰即點擊重試（即使前端目前選在 platform 與其他下拉設定）→ 必須阻止重試
        blocked = ctrl.handle_retry(
            reloaded_sid, recovered,
            "資料結構", "ds-pdf-3", "free_tutor", "platform", "openai", "gpt-4o-mini", "",
        )
        self.assertEqual(len(fake_qa.calls), 1, "未輸入金鑰時絕不可呼叫 QAService 或降級")
        self.assertEqual(blocked[4], recovered, "阻止重試後應保留原重試條件供輸入金鑰後再試")
        self.assertTrue(blocked[8]["visible"])
        self.assertIn("不會自動降級", blocked[9])
        # 磁碟上不得建立新的 request_id 或重複 user_message
        conv_mid = self.conv_service.get_conversation(draft_cid)
        self.assertEqual(list(conv_mid["requests"].keys()), [draft_rid])
        self.assertEqual(len(conv_mid["messages"]), 1)
        orig_uid = conv_mid["messages"][0]["message_id"]

        # 4. 重新輸入個人金鑰後點擊重試 → 嚴格沿用原條件與原 request_id 成功完成
        retried = ctrl.handle_retry(
            reloaded_sid, blocked[4],
            "資料結構", "ds-pdf-3", "free_tutor", "platform", "openai", "gpt-4o-mini", secret_2,
        )
        self.assertEqual(len(fake_qa.calls), 2)
        retry_call = fake_qa.calls[1]
        self.assertEqual(retry_call["ai_source"], "personal")
        self.assertEqual(retry_call["provider"], "anthropic")
        self.assertEqual(retry_call["model"], "claude-3-5-sonnet-latest")
        self.assertEqual(retry_call["mode"], "material_only")
        self.assertEqual(retry_call["subject"], "統計學")
        self.assertEqual(retry_call["material_id"], "stat-pdf-1")
        self.assertEqual(retry_call["personal_key"], secret_2)

        self.assertIsNone(retried[4])
        self.assertFalse(retried[8]["visible"])
        msgs = self.conv_service.get_messages(draft_cid)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["message_id"], orig_uid)
        self.assertEqual(msgs[1]["request_id"], draft_rid)

        # 5. 金鑰絕不出現在任何回傳 State、HTML 或磁碟檔案
        all_out = json.dumps([fail_out, reloaded, blocked, retried], ensure_ascii=False, default=str)
        disk_text = self._read_all_storage_text()
        for sec in (secret_1, secret_2):
            self.assertNotIn(sec, all_out)
            self.assertNotIn(sec, disk_text)

    def test_13_personal_ai_retry_never_downgrades_to_local_retrieval_with_real_qa(self):
        """測試 13: 搭配真實 QAService，個人 AI 重試缺金鑰時絕不意外降級為本地教材檢索模式"""
        secret = "sk-real-qa-no-downgrade-555"
        orig_answer = QAService.answer_question
        call_idx = {"n": 0}

        def _controlled_answer(**kwargs):
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                raise RuntimeError("HTTP 503 simulated outage")
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        ctrl = self._make_controller(qa_service=QAService)
        init = ctrl.handle_start_new_conversation("")
        sid, _, draft_cid, draft_rid = init[0], init[1], init[2], init[3]

        with patch.object(QAService, "answer_question", side_effect=_controlled_answer), \
             patch("src.data.llm_client.LLMClient.generate", return_value="雲端個人 AI 恢復後的回答。"):
            ctrl.handle_submit(
                sid, None, draft_cid, draft_rid,
                "統計學", "__ALL__", "hybrid_tutor", "personal", "openai", "gpt-4o-mini", secret,
                "什麼是條件機率？",
            )
            reloaded = ctrl.handle_page_load("")
            # 未填金鑰重試 → 必須被擋在 QAService 之外，不可產生 fallback_no_key 本地教材檢索回覆
            ctrl.handle_retry(
                reloaded[0], reloaded[4],
                "統計學", "__ALL__", "hybrid_tutor", "personal", "openai", "gpt-4o-mini", "",
            )
            self.assertEqual(call_idx["n"], 1, "缺金鑰時不可進入 QAService 觸發本地檢索降級")
            self.assertEqual(len(self.conv_service.get_messages(draft_cid)), 1)

            # 補填金鑰重試 → 正常進入雲端 AI 並完成原請求
            ctrl.handle_retry(
                reloaded[0], reloaded[4],
                "統計學", "__ALL__", "hybrid_tutor", "personal", "openai", "gpt-4o-mini", secret,
            )

        self.assertEqual(call_idx["n"], 2)
        msgs = self.conv_service.get_messages(draft_cid)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[1]["response_status"], "cloud_ai_success")
        self.assertTrue(msgs[1]["used_cloud_ai"])
        self.assertEqual(msgs[1]["request_id"], draft_rid)
        self.assertNotIn(secret, self._read_all_storage_text())

    def test_14_platform_ai_retry_unaffected_by_ui_dropdown_changes(self):
        """測試 14: 平台 AI 重試嚴格沿用原本的 mode/subject/material_id，且不受個人 AI provider/model 選單影響"""
        attempts = {"n": 0}

        def _flaky_platform(captured):
            attempts["n"] += 1
            if attempts["n"] in (1, 3):
                raise RuntimeError("HTTP 503 platform temporary error")
            return {
                "status": "gemini_success",
                "mode": captured["mode"],
                "ai_source": captured["ai_source"],
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "平台 AI 重試成功。",
                "sources": [],
            }

        fake_qa = _FakeQAService(responder=_flaky_platform)
        ctrl = self._make_controller(qa_service=fake_qa)
        init = ctrl.handle_start_new_conversation("")
        sid, _, cid1, rid1 = init[0], init[1], init[2], init[3]

        # 情境 A：原為平台 AI + hybrid_tutor + 統計學 + stat-docx-2
        fail1 = ctrl.handle_submit(
            sid, None, cid1, rid1,
            "統計學", "stat-docx-2", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "請說明期望值",
        )
        # 重試時把畫面上所有設定全部亂改（含切換成 personal + anthropic + 填個人金鑰 + 改科目/教材/模式）
        ctrl.handle_retry(
            sid, fail1[4],
            "資料結構", "ds-pdf-3", "free_tutor", "personal",
            "anthropic", "claude-3-5-sonnet-latest", "sk-ignored-during-platform-retry-999",
        )
        c_retry1 = fake_qa.calls[1]
        self.assertEqual(c_retry1["ai_source"], "platform")
        self.assertIsNone(c_retry1["model"])
        self.assertIsNone(c_retry1["personal_key"])
        self.assertEqual(c_retry1["mode"], "hybrid_tutor")
        self.assertEqual(c_retry1["subject"], "統計學")
        self.assertEqual(c_retry1["material_id"], "stat-docx-2")

        # 情境 B：原為平台 AI + free_tutor + 空科目 + 全部教材 (material_id=None)
        init2 = ctrl.handle_start_new_conversation(sid)
        fail2 = ctrl.handle_submit(
            sid, None, init2[2], init2[3],
            "", "__ALL__", "free_tutor", "platform", "openai", "gpt-4o-mini", "",
            "什麼是時間複雜度？",
        )
        ctrl.handle_retry(
            sid, fail2[4],
            "統計學", "stat-pdf-1", "material_only", "personal", "openai", "gpt-4o", "sk-ignored-2",
        )
        c_retry2 = fake_qa.calls[3]
        self.assertEqual(c_retry2["ai_source"], "platform")
        self.assertIsNone(c_retry2["model"])
        self.assertIsNone(c_retry2["personal_key"])
        self.assertEqual(c_retry2["mode"], "free_tutor")
        self.assertEqual(c_retry2["subject"], "")
        self.assertIsNone(c_retry2["material_id"])

    def test_15_server_restart_without_retry_metadata_blocks_unsafe_downgrade(self):
        """測試 15: 伺服器完整重啟後無法確認原 AI 服務來源時，不猜測降級亦不假造新 request_id"""
        fake_qa = _FakeQAService(responder=lambda cap: (_ for _ in ()).throw(RuntimeError("HTTP 503")))
        ctrl = self._make_controller(qa_service=fake_qa)
        init = ctrl.handle_start_new_conversation("")
        sid, _, draft_cid, draft_rid = init[0], init[1], init[2], init[3]

        ctrl.handle_submit(
            sid, None, draft_cid, draft_rid,
            "統計學", "stat-pdf-1", "hybrid_tutor", "personal", "openai", "gpt-4o", "sk-restart-secret-888",
            "重啟前失敗的個人 AI 問題",
        )

        # 模擬全新 Python 程序重啟（全新 Controller，無程序記憶體中繼資料）
        fresh_repo = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        fresh_svc = ConversationService(repository=fresh_repo)
        fresh_ctrl = AIAssistantController(
            conversation_service=fresh_svc,
            material_service=self.fake_mat_svc,
            llm_client=LLMClient,
            qa_service=fake_qa,
        )
        reloaded = fresh_ctrl.handle_page_load("")
        self.assertIsNone(reloaded[4], "無法確認原 ai_source 時不得自動組出可能降級的重試狀態")
        self.assertFalse(reloaded[8]["visible"])
        self.assertIn("無法安全確認原請求的 AI 服務來源", reloaded[7])

        # 即便手動傳入缺少 ai_source 的 failed_req，handle_retry 亦明確阻止且不呼叫 QAService
        calls_before = len(fake_qa.calls)
        blocked = fresh_ctrl.handle_retry(
            reloaded[0],
            {"conversation_id": draft_cid, "request_id": draft_rid, "question": "重啟前失敗的個人 AI 問題"},
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
        )
        self.assertEqual(len(fake_qa.calls), calls_before)
        self.assertIn("無法安全確認原請求的 AI 服務來源", blocked[7])

    # ==================== Phase 1E-2 Step 1 測試 ====================

    def test_16_history_list_sorting_filter_and_metadata_display(self):
        """測試 16: 歷史列表依最新更新時間排序，顯示標題／摘要／科目／訊息數／時間，並支援狀態與科目篩選"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")

        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T08:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T08:00:00.000000Z"):
            c_old = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "最舊的統計問題",
            )[1]
        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T09:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T09:00:00.000000Z"):
            c_mid = ctrl.handle_submit(
                sid, None, None, None,
                "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "中間的資結問題",
            )[1]
        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T10:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T10:00:00.000000Z"):
            c_new = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "最新的統計問題",
            )[1]
        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T11:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T11:00:00.000000Z"):
            c_arc = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "已封存的統計問題",
            )[1]
            self.conv_service.archive_conversation(c_arc)

        # 1. 預設進行中列表：依更新時間降冪，排除已封存
        h_state, meta_html, radio_upd, load_more_upd, _ = ctrl.handle_refresh_history(
            sid, {"status": "active", "subject": "__ALL__", "visible_limit": 10}, c_new
        )
        choices = radio_upd["choices"]
        self.assertEqual([cid for _, cid in choices], [c_new, c_mid, c_old])
        self.assertEqual(radio_upd["value"], c_new)
        self.assertFalse(load_more_upd["visible"])
        self.assertIn("共 3 筆", meta_html)
        first_label = choices[0][0]
        self.assertIn("最新的統計問題", first_label)
        self.assertIn("統計學", first_label)
        self.assertIn("2 則", first_label)
        self.assertIn("2026-12-12 10:00", first_label)

        # 2. 切換至已封存列表：只顯示 c_arc
        _, _, arc_radio, _, _ = ctrl.handle_history_filter_change(sid, "archived", "__ALL__", c_new)
        self.assertEqual([cid for _, cid in arc_radio["choices"]], [c_arc])
        self.assertIsNone(arc_radio["value"])

        # 3. 依科目篩選（進行中 + 資料結構）：只顯示 c_mid
        _, _, ds_radio, _, _ = ctrl.handle_history_filter_change(sid, "active", "資料結構", c_new)
        self.assertEqual([cid for _, cid in ds_radio["choices"]], [c_mid])
        self.assertEqual(h_state["status"], "active")

    def test_17_cumulative_window_pagination_no_duplicates_after_reorder(self):
        """測試 17: 累加式分頁（每次 10 筆，從 offset=0 重查）在資料更新置頂後無重複亦無排序漂移"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")

        created_ids: List[str] = []
        for i in range(15):
            ts = f"2026-12-12T08:{i:02d}:00.000000Z"
            with patch("src.data.conversation_models.utc_now_iso", return_value=ts), \
                 patch("src.data.conversation_service.utc_now_iso", return_value=ts):
                cid = self.conv_service.create_conversation(
                    title=f"歷史對話 #{i:02d}", subject_hint="統計學"
                )["conversation"]["conversation_id"]
                created_ids.append(cid)

        # 第 1 頁：10 筆（#14 ～ #05）
        st1, _, radio1, more1, _ = ctrl.handle_refresh_history(
            sid, {"status": "active", "subject": "__ALL__", "visible_limit": 10}, None
        )
        ids_p1 = [cid for _, cid in radio1["choices"]]
        self.assertEqual(len(ids_p1), 10)
        self.assertEqual(ids_p1, list(reversed(created_ids))[:10])
        self.assertTrue(more1["visible"])

        # 模擬載入更多前，最舊的 #00 被更新並頂至最前面
        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T12:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T12:00:00.000000Z"):
            self.conv_service.add_user_message(created_ids[0], "最新補充提問")

        st2, _, radio2, more2, _ = ctrl.handle_history_load_more(sid, st1, created_ids[0])
        ids_p2 = [cid for _, cid in radio2["choices"]]
        self.assertEqual(st2["visible_limit"], 20)
        self.assertEqual(len(ids_p2), 15)
        self.assertEqual(len(set(ids_p2)), 15, "累加式分頁不可出現重複項目")
        self.assertEqual(ids_p2[0], created_ids[0], "剛更新的對話應正確排在第 1 筆")
        self.assertFalse(more2["visible"])

    def test_18_refresh_history_preserves_filter_and_handles_missing_selection(self):
        """測試 18: 重新整理保留篩選條件與有效選取，若選取項目已不存在則安全清空"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        c1 = self.conv_service.create_conversation(title="統計對話一", subject_hint="統計學")["conversation"]["conversation_id"]
        c2 = self.conv_service.create_conversation(title="資結對話二", subject_hint="資料結構")["conversation"]["conversation_id"]

        hist_st = {"status": "active", "subject": "統計學", "visible_limit": 20}
        st_out, _, radio_out, _, subj_out = ctrl.handle_refresh_history(sid, hist_st, c1)
        self.assertEqual(st_out, hist_st)
        self.assertEqual(subj_out["value"], "統計學")
        self.assertEqual(radio_out["value"], c1)

        # 將 c1 軟刪除後再重新整理 → 保留篩選條件但安全清空無效選取
        self.conv_service.soft_delete_conversation(c1)
        st_out2, _, radio_out2, _, subj_out2 = ctrl.handle_refresh_history(sid, hist_st, c1)
        self.assertEqual(st_out2["subject"], "統計學")
        self.assertEqual(st_out2["visible_limit"], 20)
        self.assertIsNone(radio_out2["value"])
        self.assertEqual(radio_out2["choices"], [])

        # 點選已不存在的對話 → 安全提示並刷新清單，不影響既有有效畫面
        sel_missing = ctrl.handle_select_conversation(sid, c1, {"status": "active", "subject": "__ALL__", "visible_limit": 10})
        self.assertIn("已不存在", sel_missing[7])
        self.assertEqual([cid for _, cid in sel_missing[14]["choices"]], [c2])
        self.assertIsNone(sel_missing[14]["value"])

    def test_19_switch_conversation_loads_messages_and_clears_foreign_retry_state(self):
        """測試 19: 切換對話載入正確完整訊息，並清除原對話的 draft 與 failed_req_state"""
        calls = {"n": 0}

        def _responder(cap):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("HTTP 503 failed on conv A turn 2")
            return {
                "status": "gemini_success",
                "mode": cap["mode"],
                "ai_source": cap["ai_source"],
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": f"回覆：{cap['question']}",
                "sources": [],
            }

        ctrl = self._make_controller(qa_service=_FakeQAService(responder=_responder))
        init = ctrl.handle_start_new_conversation("")
        sid = init[0]

        # 對話 A：第 1 輪成功，第 2 輪失敗（產生 failed_req_state）
        a1 = ctrl.handle_submit(
            sid, None, init[2], init[3],
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 第一題",
        )
        cid_a = a1[1]
        a2_fail = ctrl.handle_submit(
            sid, cid_a, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 第二題失敗",
        )
        self.assertIsNotNone(a2_fail[4])

        # 開新對話 B（成功）
        init_b = ctrl.handle_start_new_conversation(sid)
        b1 = ctrl.handle_submit(
            sid, None, init_b[2], init_b[3],
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 B 唯一問題",
        )
        cid_b = b1[1]

        # 開新草稿後切到對話 B → 驗證載入 B 的訊息，且無 draft 與無 A 的 failed_req
        ctrl.handle_start_new_conversation(sid)
        sw_b = ctrl.handle_select_conversation(sid, cid_b, {"status": "active", "subject": "__ALL__", "visible_limit": 10})
        self.assertEqual(sw_b[1], cid_b)
        self.assertIsNone(sw_b[2])
        self.assertIsNone(sw_b[3])
        self.assertIsNone(sw_b[4])
        self.assertFalse(sw_b[8]["visible"])
        self.assertIn("對話 B 唯一問題", sw_b[6])
        self.assertNotIn("對話 A 第一題", sw_b[6])

        # 切回對話 A → 載入 A 的訊息與 A 自己的失敗重試條件
        sw_a = ctrl.handle_select_conversation(sid, cid_a, {"status": "active", "subject": "__ALL__", "visible_limit": 10})
        self.assertEqual(sw_a[1], cid_a)
        self.assertIsNotNone(sw_a[4])
        self.assertEqual(sw_a[4]["conversation_id"], cid_a)
        self.assertIn("對話 A 第一題", sw_a[6])
        self.assertNotIn("對話 B 唯一問題", sw_a[6])

    def test_20_switched_conversations_sources_strictly_isolated(self):
        """測試 20: 切換不同對話時，各對話每輪教材來源完全隔離不混用"""
        orig_answer = QAService.answer_question

        def _patched_answer(**kwargs):
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        ctrl = self._make_controller(qa_service=QAService)
        sid = ctrl.sessions.ensure_session("")

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="教材回覆內容"), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            cid_stat = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )[1]
            ctrl.handle_start_new_conversation(sid)
            cid_ds = ctrl.handle_submit(
                sid, None, None, None,
                "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是 Stack 堆疊？",
            )[1]

        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}
        sw_stat = ctrl.handle_select_conversation(sid, cid_stat, hist_st)
        self.assertIn("機率2025.pdf", sw_stat[6])
        self.assertIn("第 34 頁", sw_stat[6])
        self.assertNotIn("Ch06-1_Stacks.pdf", sw_stat[6])

        sw_ds = ctrl.handle_select_conversation(sid, cid_ds, hist_st)
        self.assertIn("Ch06-1_Stacks.pdf", sw_ds[6])
        self.assertIn("第 2 頁", sw_ds[6])
        self.assertNotIn("機率2025.pdf", sw_ds[6])

    def test_21_followup_after_switch_continues_selected_conversation(self):
        """測試 21: 從歷史清單切換回舊對話後，後續提問確實延續該選取的對話且歷史隔離"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")

        cid_a = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A：條件機率定義",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_b = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 B：堆疊定義",
        )[1]

        # 切換回對話 A 並繼續追問
        sw_a = ctrl.handle_select_conversation(sid, cid_a, {"status": "active", "subject": "__ALL__", "visible_limit": 10})
        follow = ctrl.handle_submit(
            sid, sw_a[1], sw_a[2], sw_a[3],
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 追問：請舉一個生活例子",
        )

        self.assertEqual(follow[1], cid_a)
        self.assertEqual([h["user"] for h in fake_qa.calls[-1]["history"]], ["對話 A：條件機率定義"])
        self.assertEqual(len(self.conv_service.get_messages(cid_a)), 4)
        self.assertEqual(len(self.conv_service.get_messages(cid_b)), 2)

    def test_22_archived_conversation_readonly_viewable_but_blocks_submit_and_retry(self):
        """測試 22: 已封存對話可查看歷史訊息與教材來源，但停用輸入並阻擋 handle_submit 與 handle_retry"""
        orig_answer = QAService.answer_question
        call_count = {"n": 0}

        def _patched_answer(**kwargs):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise RuntimeError("HTTP 503 before archive")
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        ctrl = self._make_controller(qa_service=QAService)
        sid = ctrl.sessions.ensure_session("")

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="條件機率教學回覆"), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            r1 = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )
            cid = r1[1]
            r2_fail = ctrl.handle_submit(
                sid, cid, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "第二題失敗後將被封存",
            )
            saved_failed_req = r2_fail[4]
            self.assertIsNotNone(saved_failed_req)

            # 封存該對話
            self.conv_service.archive_conversation(cid)

            # 1. 載入封存對話 → 顯示已封存唯讀、可讀歷史訊息與來源、輸入與送出停用
            loaded_arc = ctrl.handle_select_conversation(
                sid, cid, {"status": "archived", "subject": "__ALL__", "visible_limit": 10}
            )
            self.assertEqual(loaded_arc[1], cid)
            self.assertIsNone(loaded_arc[4])
            self.assertIn("已封存（唯讀）", loaded_arc[5])
            self.assertIn("請先還原", loaded_arc[6])
            self.assertIn("什麼是條件機率？", loaded_arc[6])
            self.assertIn("機率2025.pdf", loaded_arc[6])
            self.assertIn("第 34 頁", loaded_arc[6])
            self.assertFalse(loaded_arc[8]["visible"])
            self.assertFalse(loaded_arc[10]["interactive"])
            self.assertFalse(loaded_arc[11]["interactive"])
            self.assertIn("已封存", loaded_arc[11]["value"])

            # 2. 直接呼叫 handle_submit() 試圖繞過 UI 停用 → 嚴格阻擋且不呼叫 QAService
            calls_before = call_count["n"]
            blocked_sub = ctrl.handle_submit(
                sid, cid, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "試圖對封存對話追問",
            )
            self.assertEqual(call_count["n"], calls_before)
            self.assertIn("已封存（唯讀）", blocked_sub[7])
            self.assertFalse(blocked_sub[10]["interactive"])
            self.assertFalse(blocked_sub[11]["interactive"])

            # 3. 直接呼叫 handle_retry() 試圖對封存對話重試舊請求 → 嚴格阻擋且不呼叫 QAService
            blocked_retry = ctrl.handle_retry(
                sid, saved_failed_req,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            )
            self.assertEqual(call_count["n"], calls_before)
            self.assertIn("已封存（唯讀）", blocked_retry[7])
            self.assertFalse(blocked_retry[8]["visible"])

            # 4. 離開封存對話改開新對話 → 輸入框與送出按鈕恢復可互動
            new_out = ctrl.handle_start_new_conversation(sid)
            self.assertTrue(new_out[10]["interactive"])
            self.assertTrue(new_out[11]["interactive"])

    def test_23_async_reply_vs_switch_conversation_race_protection(self):
        """測試 23: 對話 A 非同步回覆期間使用者切換至對話 B，舊回覆不覆蓋對話 B 且後端正常落盤"""
        ctrl = None
        cid_b = None
        sid = None

        def _slow_qa_switch_to_b(cap):
            # 模擬對話 A 執行期間，使用者從歷史清單點選切換至對話 B
            ctrl.handle_select_conversation(
                sid, cid_b, {"status": "active", "subject": "__ALL__", "visible_limit": 10}
            )
            return {
                "status": "gemini_success",
                "mode": "hybrid_tutor",
                "ai_source": "platform",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "對話 A 背景完成的追問回覆。",
                "sources": [],
            }

        setup_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=setup_qa)
        sid = ctrl.sessions.ensure_session("")
        cid_a = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 初始問題",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_b = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 B 初始問題",
        )[1]

        # 切回對話 A 準備送追問，並注入慢速切換模擬
        ctrl.handle_select_conversation(sid, cid_a, {"status": "active", "subject": "__ALL__", "visible_limit": 10})
        ctrl.qa_service = _FakeQAService(responder=_slow_qa_switch_to_b)

        stale_out = ctrl.handle_submit(
            sid, cid_a, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 慢速追問",
        )

        skip_token = gr.skip()
        for idx in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11):
            self.assertEqual(stale_out[idx], skip_token, f"索引 {idx} 必須為 gr.skip() 避免覆蓋對話 B")
        self.assertIn("背景對話", stale_out[7])
        self.assertEqual(ctrl.sessions.get_state(sid)["active_conv_id"], cid_b)
        # 驗證對話 A 的回覆仍完整落盤
        msgs_a = self.conv_service.get_messages(cid_a)
        self.assertEqual(len(msgs_a), 4)
        self.assertEqual(msgs_a[-1]["content"], "對話 A 背景完成的追問回覆。")

    def test_24_multi_session_ui_state_isolation(self):
        """測試 24: 不同 session_id 的 UI 檢視狀態與 view_epoch 完全隔離（不互相覆蓋）"""
        ctrl = None
        sid_1 = None
        sid_2 = None
        cid_b = None

        def _qa_while_other_session_switches(cap):
            # Session 2 切換至對話 B，不應影響 Session 1 正在執行的對話 A view_epoch
            ctrl.handle_select_conversation(
                sid_2, cid_b, {"status": "active", "subject": "__ALL__", "visible_limit": 10}
            )
            return {
                "status": "gemini_success",
                "mode": "hybrid_tutor",
                "ai_source": "platform",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "Session 1 正常完成的回覆。",
                "sources": [],
            }

        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid_1 = ctrl.sessions.ensure_session("")
        sid_2 = ctrl.sessions.ensure_session("")
        self.assertNotEqual(sid_1, sid_2)

        cid_a = self.conv_service.create_conversation(title="對話 A", subject_hint="統計學")["conversation"]["conversation_id"]
        cid_b = self.conv_service.create_conversation(title="對話 B", subject_hint="資料結構")["conversation"]["conversation_id"]

        ctrl.handle_select_conversation(sid_1, cid_a, {"status": "active", "subject": "__ALL__", "visible_limit": 10})
        ctrl.qa_service = _FakeQAService(responder=_qa_while_other_session_switches)

        out_s1 = ctrl.handle_submit(
            sid_1, cid_a, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "Session 1 在對話 A 提問",
        )

        # Session 1 畫面正常更新，未被 Session 2 的切換動作判定為過期
        self.assertEqual(out_s1[1], cid_a)
        self.assertIn("Session 1 正常完成的回覆。", out_s1[6])
        self.assertEqual(ctrl.sessions.get_state(sid_1)["active_conv_id"], cid_a)
        self.assertEqual(ctrl.sessions.get_state(sid_2)["active_conv_id"], cid_b)

    # ==================== Phase 1E-2 Step 2 測試 ====================

    def test_25_archive_active_conversation_switches_and_syncs_lists(self):
        """測試 25: 封存進行中對話後移除出進行中清單、出現在已封存清單，並安全切換至最近 active 或乾淨歡迎頁"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        hist_active = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T08:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T08:00:00.000000Z"):
            cid_a = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "對話 A 統計問題",
            )[1]
        ctrl.handle_start_new_conversation(sid)
        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T09:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T09:00:00.000000Z"):
            cid_b = ctrl.handle_submit(
                sid, None, None, None,
                "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "對話 B 資結問題",
            )[1]

        # 1. 封存目前正在查看的 cid_b → 應自動切至 cid_a
        arc_b = ctrl.handle_archive_conversation(sid, cid_b, hist_active)
        self.assertEqual(len(arc_b), 23)
        self.assertEqual(self.conv_service.get_conversation(cid_b)["conversation"]["status"], "archived")
        self.assertEqual(arc_b[1], cid_a, "封存後應切換至最近一筆其他 active 對話")
        self.assertIn("對話 A 統計問題", arc_b[6])
        self.assertNotIn("對話 B 資結問題", arc_b[6])
        self.assertIn("已封存對話", arc_b[7])
        # 進行中列表不再包含 cid_b，只剩 cid_a
        self.assertEqual([cid for _, cid in arc_b[14]["choices"]], [cid_a])
        self.assertEqual(arc_b[14]["value"], cid_a)
        # 頁首操作列：cid_a 為 active → 顯示 封存 / 刪除，隱藏 還原
        self.assertTrue(arc_b[17]["visible"])
        self.assertFalse(arc_b[18]["visible"])
        self.assertTrue(arc_b[19]["visible"])
        self.assertFalse(arc_b[20]["visible"])
        self.assertIsNone(arc_b[22])

        # 已封存列表應顯示 cid_b
        _, _, arc_radio, _, _ = ctrl.handle_history_filter_change(sid, "archived", "__ALL__", cid_a)
        self.assertEqual([cid for _, cid in arc_radio["choices"]], [cid_b])

        # 2. 封存最後一筆 active 對話 cid_a → 自動回到乾淨的新對話歡迎畫面
        arc_a = ctrl.handle_archive_conversation(sid, cid_a, hist_active)
        self.assertIsNone(arc_a[1], "無其他 active 對話時應回到新對話狀態")
        self.assertIsNotNone(arc_a[2])
        self.assertIsNotNone(arc_a[3])
        self.assertIsNone(arc_a[4])
        self.assertIn("sf-welcome-card", arc_a[6])
        self.assertIn("開始新的學習對話", arc_a[6])
        self.assertNotIn("對話 A 統計問題", arc_a[6])
        self.assertFalse(arc_a[8]["visible"])
        self.assertTrue(arc_a[10]["interactive"])
        self.assertTrue(arc_a[11]["interactive"])
        self.assertEqual(arc_a[11]["value"], "送出新問題")
        self.assertEqual(arc_a[14]["choices"], [])
        # 新對話歡迎頁：三個操作按鈕皆隱藏
        self.assertFalse(arc_a[17]["visible"])
        self.assertFalse(arc_a[18]["visible"])
        self.assertFalse(arc_a[19]["visible"])

    def test_26_restore_archived_conversation_unlocks_inputs_and_never_resurrects_stale_personal_retry(self):
        """測試 26: 還原已封存對話後恢復 active 與輸入能力、可繼續追問，且絕不復活封存前失效的個人 AI 重試狀態"""
        calls = {"n": 0}

        def _responder(cap):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("HTTP 503 personal AI failed before archive")
            return {
                "status": "gemini_success",
                "mode": cap["mode"],
                "ai_source": cap["ai_source"],
                "provider": cap["provider"],
                "model": cap["model"] or "gpt-4o-mini",
                "used_gemini": True,
                "answer": f"回覆：{cap['question']}",
                "sources": [],
            }

        fake_qa = _FakeQAService(responder=_responder)
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")
        hist_arc = {"status": "archived", "subject": "__ALL__", "visible_limit": 10}

        r1 = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "第一輪成功問題",
        )
        cid = r1[1]
        r2_fail = ctrl.handle_submit(
            sid, cid, None, None,
            "統計學", "stat-pdf-1", "hybrid_tutor", "personal", "openai", "gpt-4o", "sk-personal-secret-999",
            "第二輪個人 AI 失敗問題",
        )
        rid_fail = r2_fail[4]["request_id"]
        self.assertIsNotNone(ctrl._lookup_retry_metadata(cid, rid_fail))

        # 封存對話並確認重試中繼資料已清理
        ctrl.handle_archive_conversation(sid, cid, {"status": "active", "subject": "__ALL__", "visible_limit": 10})
        self.assertIsNone(ctrl._lookup_retry_metadata(cid, rid_fail))

        # 從已封存清單選取該對話 → 驗證唯讀與頁首按鈕（還原／刪除顯示、封存隱藏）
        sel_arc = ctrl.handle_select_conversation(sid, cid, hist_arc)
        self.assertFalse(sel_arc[10]["interactive"])
        self.assertFalse(sel_arc[11]["interactive"])
        act_arc = ctrl.handle_sync_action_bar(cid, None)
        self.assertFalse(act_arc[0]["visible"])
        self.assertTrue(act_arc[1]["visible"])
        self.assertTrue(act_arc[2]["visible"])

        # 還原對話
        restored = ctrl.handle_restore_conversation(sid, cid, hist_arc)
        self.assertEqual(len(restored), 23)
        self.assertEqual(self.conv_service.get_conversation(cid)["conversation"]["status"], "active")
        self.assertEqual(restored[1], cid)
        self.assertIn("已還原對話", restored[7])
        # 輸入框與送出按鈕恢復可互動
        self.assertTrue(restored[10]["interactive"])
        self.assertTrue(restored[11]["interactive"])
        self.assertEqual(restored[11]["value"], "送出追問")
        # 絕不恢復已失效的個人 AI 重試資訊
        self.assertIsNone(restored[4], "還原後不得復活封存前失效的個人 AI 重試狀態")
        self.assertFalse(restored[8]["visible"])
        # 頁首操作列切回 active 狀態（顯示封存／刪除，隱藏還原）
        self.assertTrue(restored[17]["visible"])
        self.assertFalse(restored[18]["visible"])
        self.assertTrue(restored[19]["visible"])
        # 已封存清單不再有該對話，進行中清單應重新顯示該對話
        self.assertEqual(restored[14]["choices"], [])
        _, _, active_radio, _, _ = ctrl.handle_history_filter_change(sid, "active", "__ALL__", cid)
        self.assertEqual([c for _, c in active_radio["choices"]], [cid])

        # 還原後追問必須正常延續原對話
        follow = ctrl.handle_submit(
            sid, cid, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "還原後的正式追問",
        )
        self.assertEqual(follow[1], cid)
        self.assertIn("回覆：還原後的正式追問", follow[6])

    def test_27_two_step_soft_delete_request_and_cancel_do_not_mutate_backend(self):
        """測試 27: 軟刪除第一步顯示目標標題、取消不異動後端，且切換對話會自動取消過期刪除確認"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        cid_a = self.conv_service.create_conversation(
            title="微積分期中複習", subject_hint="微積分"
        )["conversation"]["conversation_id"]
        cid_b = self.conv_service.create_conversation(
            title="線性代數重點", subject_hint="線性代數"
        )["conversation"]["conversation_id"]

        # Step 1：點擊「刪除」→ 僅顯示確認區域與目標標題，不得異動後端
        req_sid, pending_cid, confirm_row, confirm_html, notice = ctrl.handle_request_delete(sid, cid_a)
        self.assertEqual(req_sid, sid)
        self.assertEqual(pending_cid, cid_a)
        self.assertTrue(confirm_row["visible"])
        self.assertIn("微積分期中複習", confirm_html)
        self.assertEqual(notice, "")
        self.assertEqual(self.conv_service.get_conversation(cid_a)["conversation"]["status"], "active")

        # 取消刪除 → 收起確認區、清空待刪 ID，後端完全未變
        cancel_sid, after_cancel_pending, after_cancel_row, after_cancel_html = ctrl.handle_cancel_delete(sid)
        self.assertEqual(cancel_sid, sid)
        self.assertIsNone(after_cancel_pending)
        self.assertFalse(after_cancel_row["visible"])
        self.assertEqual(after_cancel_html, "")
        self.assertEqual(self.conv_service.get_conversation(cid_a)["conversation"]["status"], "active")

        # 防呆：若待刪除目標是 cid_a，但畫面已切到 cid_b → sync_action_bar 自動隱藏確認列，confirm_delete 拒絕誤刪
        sync_b = ctrl.handle_sync_action_bar(cid_b, cid_a)
        self.assertFalse(sync_b[3]["visible"])
        self.assertIsNone(sync_b[5])

        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}
        mismatch = ctrl.handle_confirm_delete(sid, cid_a, cid_b, hist_st)
        self.assertIn("已自動取消先前的刪除確認", mismatch[7])
        self.assertIsNotNone(self.conv_service.get_conversation(cid_a))
        self.assertIsNotNone(self.conv_service.get_conversation(cid_b))

    def test_28_confirm_soft_delete_active_and_archived_removes_from_all_lists_and_switches(self):
        """測試 28: 確認軟刪除後自進行中與已封存列表完全移除、無法再載入，並安全切換至其他 active 對話"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        hist_active = {"status": "active", "subject": "__ALL__", "visible_limit": 10}
        hist_arc = {"status": "archived", "subject": "__ALL__", "visible_limit": 10}

        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T08:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T08:00:00.000000Z"):
            cid_a = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "保留的統計對話 A",
            )[1]
        ctrl.handle_start_new_conversation(sid)
        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T09:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T09:00:00.000000Z"):
            cid_b = ctrl.handle_submit(
                sid, None, None, None,
                "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "待刪的進行中對話 B",
            )[1]
        ctrl.handle_start_new_conversation(sid)
        with patch("src.data.conversation_models.utc_now_iso", return_value="2026-12-12T10:00:00.000000Z"), \
             patch("src.data.conversation_service.utc_now_iso", return_value="2026-12-12T10:00:00.000000Z"):
            cid_c = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "待刪的已封存對話 C",
            )[1]
            self.conv_service.archive_conversation(cid_c)

        # 1. 軟刪除進行中對話 B → 切換至 cid_a，B 從進行中與已封存列表皆消失且不可載入
        _, pending_b, _, _, _ = ctrl.handle_request_delete(sid, cid_b)
        del_b = ctrl.handle_confirm_delete(sid, pending_b, cid_b, hist_active)
        self.assertIsNone(self.conv_service.get_conversation(cid_b))
        self.assertEqual(del_b[1], cid_a)
        self.assertIn("已刪除對話", del_b[7])
        self.assertEqual([cid for _, cid in del_b[14]["choices"]], [cid_a])
        self.assertFalse(del_b[20]["visible"])
        self.assertIsNone(del_b[22])

        _, _, arc_after_b, _, _ = ctrl.handle_history_filter_change(sid, "archived", "__ALL__", cid_a)
        self.assertEqual([cid for _, cid in arc_after_b["choices"]], [cid_c])

        # 嘗試重新載入已軟刪除的 cid_b → 被安全擋下
        reload_b = ctrl.handle_load_conversation(sid, cid_b)
        self.assertIn("找不到指定的對話", reload_b[7])

        # 2. 軟刪除已封存對話 C → 從已封存與進行中列表皆消失，並切回 cid_a
        _, pending_c, _, _, _ = ctrl.handle_request_delete(sid, cid_c)
        del_c = ctrl.handle_confirm_delete(sid, pending_c, cid_c, hist_arc)
        self.assertIsNone(self.conv_service.get_conversation(cid_c))
        self.assertEqual(del_c[1], cid_a)
        self.assertEqual(del_c[14]["choices"], [], "已封存清單應清空")
        _, _, active_after_c, _, _ = ctrl.handle_history_filter_change(sid, "active", "__ALL__", cid_a)
        self.assertEqual([cid for _, cid in active_after_c["choices"]], [cid_a])

    def test_29_confirm_soft_delete_last_active_returns_clean_welcome_state(self):
        """測試 29: 刪除最後一筆進行中對話後，畫面回到完全乾淨的新對話歡迎頁（無殘留訊息、來源或重試狀態）"""
        orig_answer = QAService.answer_question
        call_n = {"n": 0}

        def _patched_answer(**kwargs):
            call_n["n"] += 1
            if call_n["n"] == 2:
                raise RuntimeError("HTTP 503 before deleting last conv")
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        ctrl = self._make_controller(qa_service=QAService)
        sid = ctrl.sessions.ensure_session("")

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="條件機率詳細教學回覆"), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            r1 = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )
            cid = r1[1]
            r2_fail = ctrl.handle_submit(
                sid, cid, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "失敗的第二題",
            )
            self.assertIsNotNone(r2_fail[4])
            self.assertIn("機率2025.pdf", r1[6])

        _, pending_cid, _, _, _ = ctrl.handle_request_delete(sid, cid)
        del_last = ctrl.handle_confirm_delete(
            sid, pending_cid, cid, {"status": "active", "subject": "__ALL__", "visible_limit": 10}
        )
        self.assertIsNone(del_last[1])
        self.assertIsNotNone(del_last[2])
        self.assertIsNotNone(del_last[3])
        self.assertIsNone(del_last[4], "不得殘留 failed_req_state")
        self.assertIn("sf-welcome-card", del_last[6])
        self.assertIn("開始新的學習對話", del_last[6])
        self.assertNotIn("什麼是條件機率？", del_last[6])
        self.assertNotIn("機率2025.pdf", del_last[6], "不得殘留先前對話的教材來源")
        self.assertFalse(del_last[8]["visible"], "不得殘留重試列")
        self.assertTrue(del_last[10]["interactive"])
        self.assertTrue(del_last[11]["interactive"])
        self.assertEqual(del_last[11]["value"], "送出新問題")
        self.assertFalse(del_last[17]["visible"])
        self.assertFalse(del_last[18]["visible"])
        self.assertFalse(del_last[19]["visible"])
        self.assertFalse(del_last[20]["visible"])
        self.assertIsNone(del_last[22])

    def test_30_retry_metadata_cleaned_on_archive_and_soft_delete(self):
        """測試 30: 封存或軟刪除對話時，該對話的程序內重試中繼資料皆立即清理"""
        fake_qa = _FakeQAService(responder=lambda cap: (_ for _ in ()).throw(RuntimeError("HTTP 503")))
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        # 對話 1：平台 AI 失敗 → 封存時清理
        fail_1 = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "將被封存的失敗提問",
        )
        cid_1, rid_1 = fail_1[1], fail_1[4]["request_id"]
        self.assertIsNotNone(ctrl._lookup_retry_metadata(cid_1, rid_1))

        # 對話 2：個人 AI 失敗 → 軟刪除時清理
        ctrl.handle_start_new_conversation(sid)
        fail_2 = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "ds-pdf-1", "hybrid_tutor", "personal", "openai", "gpt-4o", "sk-clean-test-777",
            "將被軟刪的個人 AI 失敗提問",
        )
        cid_2, rid_2 = fail_2[1], fail_2[4]["request_id"]
        self.assertIsNotNone(ctrl._lookup_retry_metadata(cid_2, rid_2))

        ctrl.handle_archive_conversation(sid, cid_1, hist_st)
        self.assertIsNone(ctrl._lookup_retry_metadata(cid_1, rid_1))
        self.assertIsNotNone(ctrl._lookup_retry_metadata(cid_2, rid_2), "封存對話 1 不得誤刪對話 2 的重試資訊")

        _, pending_2, _, _, _ = ctrl.handle_request_delete(sid, cid_2)
        ctrl.handle_confirm_delete(sid, pending_2, cid_2, hist_st)
        self.assertIsNone(ctrl._lookup_retry_metadata(cid_2, rid_2))

    def test_31_inflight_ai_request_encountering_archive_does_not_overwrite_switched_view(self):
        """測試 31: AI 執行期間使用者封存目前對話，舊請求不得覆蓋新切換的畫面且後端保持 archived 一致"""
        ctrl = None
        sid = None
        cid_a = None
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        def _slow_qa_during_archive(cap):
            # 模擬 AI 執行期間使用者點擊「封存」對話 A（自動切換至對話 B）
            ctrl.handle_archive_conversation(sid, cid_a, hist_st)
            return {
                "status": "gemini_success",
                "mode": "hybrid_tutor",
                "ai_source": "platform",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "封存瞬間背景完成的回覆。",
                "sources": [],
            }

        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        cid_b = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "背景保留的對話 B",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_a = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "將在中途被封存的對話 A",
        )[1]

        ctrl.qa_service = _FakeQAService(responder=_slow_qa_during_archive)
        stale_out = ctrl.handle_submit(
            sid, cid_a, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 進行中追問",
        )

        skip_token = gr.skip()
        for idx in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11):
            self.assertEqual(stale_out[idx], skip_token, f"索引 {idx} 應為 gr.skip() 避免覆蓋已切換的對話 B")
        self.assertEqual(ctrl.sessions.get_state(sid)["active_conv_id"], cid_b)

        # 後端驗證：cid_a 維持 archived，且無殘留 pending 請求
        conv_a = self.conv_service.get_conversation(cid_a)
        self.assertEqual(conv_a["conversation"]["status"], "archived")
        self.assertTrue(all(r["status"] != "pending" for r in conv_a["requests"].values()))

        # 補充驗證：若背景請求在封存後失敗，亦不得將已封存對話重新寫入 _retry_metadata
        cid_c = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "測試封存中失敗的對話 C",
        )[1]

        def _slow_fail_during_archive(cap):
            ctrl.handle_archive_conversation(sid, cid_c, hist_st)
            raise RuntimeError("HTTP 503 after archive")

        ctrl.qa_service = _FakeQAService(responder=_slow_fail_during_archive)
        ctrl.handle_submit(
            sid, cid_c, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "封存中失敗追問",
        )
        conv_c = self.conv_service.get_conversation(cid_c)
        self.assertEqual(conv_c["conversation"]["status"], "archived")
        for rid in conv_c["requests"].keys():
            self.assertIsNone(ctrl._lookup_retry_metadata(cid_c, rid))

    def test_32_inflight_ai_request_encountering_soft_delete_aborts_safely_and_does_not_overwrite(self):
        """測試 32: AI 執行期間使用者軟刪除對話，舊請求不覆蓋切換後畫面，後端中止回覆並安全收尾為 failed"""
        ctrl = None
        sid = None
        cid_a = None
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        def _slow_qa_during_delete(cap):
            _, pending_cid, _, _, _ = ctrl.handle_request_delete(sid, cid_a)
            ctrl.handle_confirm_delete(sid, pending_cid, cid_a, hist_st)
            return {
                "status": "gemini_success",
                "mode": "hybrid_tutor",
                "ai_source": "platform",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "此回覆不應成為孤兒可見訊息。",
                "sources": [],
            }

        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        cid_b = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "留存對話 B",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_a = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "將在中途被軟刪的對話 A",
        )[1]

        ctrl.qa_service = _FakeQAService(responder=_slow_qa_during_delete)
        stale_out = ctrl.handle_submit(
            sid, cid_a, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 進行中追問（中途遭軟刪）",
        )

        skip_token = gr.skip()
        for idx in (1, 2, 3, 4, 5, 6, 8, 9, 10, 11):
            self.assertEqual(stale_out[idx], skip_token)
        self.assertEqual(ctrl.sessions.get_state(sid)["active_conv_id"], cid_b)
        self.assertIsNone(self.conv_service.get_conversation(cid_a))

        # 檢查底層磁碟狀態：RequestState 安全收尾為 failed，且沒有產生孤兒 assistant 回覆
        raw_a = self.conv_service.get_conversation(cid_a, include_deleted_conversation=True)
        self.assertIsNotNone(raw_a)
        self.assertTrue(all(r["status"] != "pending" for r in raw_a["requests"].values()))
        asst_contents = [m["content"] for m in raw_a["messages"] if m["role"] == "assistant"]
        self.assertNotIn("此回覆不應成為孤兒可見訊息。", asst_contents)

    def test_33_multi_session_isolation_during_archive_and_delete(self):
        """測試 33: Session 1 執行封存／刪除操作時，完全不影響 Session 2 正在檢視與提問的對話"""
        ctrl = None
        sid_1 = None
        sid_2 = None
        cid_a = None
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        def _qa_while_session1_deletes_a(cap):
            # Session 1 在背景封存並軟刪除 cid_a
            ctrl.handle_archive_conversation(sid_1, cid_a, hist_st)
            _, pend, _, _, _ = ctrl.handle_request_delete(sid_1, cid_a)
            ctrl.handle_confirm_delete(sid_1, pend, cid_a, hist_st)
            return {
                "status": "gemini_success",
                "mode": "hybrid_tutor",
                "ai_source": "platform",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "Session 2 在對話 B 正常完成的回覆。",
                "sources": [],
            }

        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid_1 = ctrl.sessions.ensure_session("")
        sid_2 = ctrl.sessions.ensure_session("")
        cid_a = self.conv_service.create_conversation(title="Session 1 的對話 A", subject_hint="統計學")["conversation"]["conversation_id"]
        cid_b = self.conv_service.create_conversation(title="Session 2 的對話 B", subject_hint="資料結構")["conversation"]["conversation_id"]

        ctrl.handle_select_conversation(sid_1, cid_a, hist_st)
        ctrl.handle_select_conversation(sid_2, cid_b, hist_st)
        ctrl.qa_service = _FakeQAService(responder=_qa_while_session1_deletes_a)

        out_s2 = ctrl.handle_submit(
            sid_2, cid_b, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "Session 2 追問",
        )
        self.assertEqual(out_s2[1], cid_b)
        self.assertIn("Session 2 在對話 B 正常完成的回覆。", out_s2[6])
        self.assertEqual(ctrl.sessions.get_state(sid_2)["active_conv_id"], cid_b)
        self.assertIsNone(self.conv_service.get_conversation(cid_a))
        self.assertIsNotNone(self.conv_service.get_conversation(cid_b))

    def test_34_header_actions_operate_strictly_on_currently_viewed_conversation(self):
        """測試 34: 頁首封存／還原／刪除只作用於目前正在查看的對話，絕不誤操作歷史列表中的其他項目"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        cid_a = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "目標對話 A",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_b = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "旁觀對話 B",
        )[1]

        # 驗證 sync_action_bar 針對三種狀態的按鈕顯示規則
        none_bar = ctrl.handle_sync_action_bar(None, None)
        self.assertEqual((none_bar[0]["visible"], none_bar[1]["visible"], none_bar[2]["visible"]), (False, False, False))

        active_bar = ctrl.handle_sync_action_bar(cid_a, None)
        self.assertEqual((active_bar[0]["visible"], active_bar[1]["visible"], active_bar[2]["visible"]), (True, False, True))

        # 切換檢視 cid_a 並封存 → 只有 cid_a 變 archived，cid_b 完全不受影響
        ctrl.handle_select_conversation(sid, cid_a, hist_st)
        ctrl.handle_archive_conversation(sid, cid_a, hist_st)
        self.assertEqual(self.conv_service.get_conversation(cid_a)["conversation"]["status"], "archived")
        self.assertEqual(self.conv_service.get_conversation(cid_b)["conversation"]["status"], "active")

        archived_bar = ctrl.handle_sync_action_bar(cid_a, None)
        self.assertEqual((archived_bar[0]["visible"], archived_bar[1]["visible"], archived_bar[2]["visible"]), (False, True, True))

        # 載入已封存的 cid_a 並兩步刪除 → 只有 cid_a 被軟刪除，cid_b 與其訊息完全保留
        ctrl.handle_select_conversation(sid, cid_a, {"status": "archived", "subject": "__ALL__", "visible_limit": 10})
        _, pend_a, _, _, _ = ctrl.handle_request_delete(sid, cid_a)
        ctrl.handle_confirm_delete(sid, pend_a, cid_a, {"status": "archived", "subject": "__ALL__", "visible_limit": 10})
        self.assertIsNone(self.conv_service.get_conversation(cid_a))
        conv_b = self.conv_service.get_conversation(cid_b)
        self.assertIsNotNone(conv_b)
        self.assertEqual(conv_b["conversation"]["status"], "active")
        self.assertEqual(len(conv_b["messages"]), 2)

    # ==================== Phase 1E-3 測試：右側浮動對話導覽 ====================

    def test_35_new_empty_conversation_shows_no_navigator_nodes(self):
        """測試 35: 新對話歡迎頁與無訊息對話不顯示任何導覽容器或無效節點"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        load_out = ctrl.handle_page_load("")
        parsed_load = _parse_nav_and_anchors(load_out[6])
        self.assertEqual(parsed_load.nav_attrs, {})
        self.assertEqual(parsed_load.mobile_attrs, {})
        self.assertEqual(parsed_load.desktop_nodes, [])
        self.assertEqual(parsed_load.mobile_nodes, [])

        new_out = ctrl.handle_start_new_conversation(load_out[0])
        parsed_new = _parse_nav_and_anchors(new_out[6])
        self.assertEqual(parsed_new.nav_attrs, {})
        self.assertEqual(parsed_new.desktop_nodes, [])

        # 空訊息對話（已建立但尚無任何提問）亦不得出現無效節點
        empty_cid = self.conv_service.create_conversation(
            title="空對話", subject_hint="統計學"
        )["conversation"]["conversation_id"]
        empty_data = self.conv_service.get_conversation(empty_cid)
        self.assertEqual(extract_conversation_nav_items(empty_data), [])
        self.assertEqual(_render_conversation_navigator_html(empty_data), "")

    def test_36_multiple_questions_node_count_anchor_targeting_and_titles(self):
        """測試 36: 多題對話的導覽節點數、穩定 message_id 錨點定位、標題正規化與 XSS 跳脫皆正確"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")

        q1 = "什麼是條件機率？請說明公式"
        q2 = "第一行問題\n   第二行補充說明：為什麼分母是 P(B) 而不是 P(A) 呢？"
        q3 = '請比較 <script>alert("x")</script> 與 "Stack" 堆疊'

        r1 = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            q1,
        )
        cid = r1[1]
        ctrl.handle_submit(
            sid, cid, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            q2,
        )
        r3 = ctrl.handle_submit(
            sid, cid, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            q3,
        )

        parsed = _parse_nav_and_anchors(r3[6])
        user_msgs = [m for m in self.conv_service.get_messages(cid) if m["role"] == "user"]
        self.assertEqual(len(user_msgs), 3)
        self.assertEqual(parsed.nav_attrs.get("data-conversation-id"), cid)
        self.assertEqual(parsed.nav_attrs.get("data-node-count"), "3")
        self.assertEqual(len(parsed.desktop_nodes), 3)
        self.assertEqual(len(parsed.mobile_nodes), 3)
        self.assertEqual(len(parsed.turn_anchors), 3)

        # 逐節點驗證：href、data-conv-nav-target、data-message-id、data-conversation-id 嚴格對應真實訊息區塊
        anchor_by_id = {a["id"]: a for a in parsed.turn_anchors}
        for idx, (u_msg, d_node, m_node) in enumerate(
            zip(user_msgs, parsed.desktop_nodes, parsed.mobile_nodes), start=1
        ):
            u_mid = u_msg["message_id"]
            expected_anchor = f"sf-turn-{u_mid}"
            self.assertEqual(d_node["data-message-id"], u_mid)
            self.assertEqual(d_node["data-conversation-id"], cid)
            self.assertEqual(d_node["data-conv-nav-target"], expected_anchor)
            self.assertEqual(d_node["href"], f"#{expected_anchor}")
            self.assertEqual(d_node["data-turn-index"], str(idx))
            self.assertEqual(m_node["data-message-id"], u_mid)
            self.assertEqual(m_node["data-conv-nav-target"], expected_anchor)
            self.assertIn(expected_anchor, anchor_by_id)
            self.assertEqual(anchor_by_id[expected_anchor]["data-message-id"], u_mid)
            self.assertEqual(anchor_by_id[expected_anchor]["data-conversation-id"], cid)

        # 驗證節點標題與對應問題一致（含空白壓縮與 HTML 安全跳脫）
        self.assertEqual(parsed.desktop_nodes[0]["tooltip_text"], q1)
        self.assertIn("第一行問題 第二行補充說明", parsed.desktop_nodes[1]["tooltip_text"])
        self.assertIn('<script>alert("x")</script>', parsed.desktop_nodes[2]["tooltip_text"])
        self.assertNotIn("<script>alert(", r3[6], "原始 HTML 不得含未跳脫的 script 標籤")

        # 驗證前端 JS 具備事件委派、平滑捲動、跨對話校驗與切換清理邏輯
        self.assertIn("data-conv-nav-target", CONVERSATION_NAVIGATOR_JS)
        self.assertIn('scrollIntoView({ behavior: "smooth", block: "start" })', CONVERSATION_NAVIGATOR_JS)
        self.assertIn("IntersectionObserver", CONVERSATION_NAVIGATOR_JS)
        self.assertIn("MutationObserver", CONVERSATION_NAVIGATOR_JS)

    def test_37_incremental_question_addition_updates_navigator_immediately(self):
        """測試 37: 對話每新增一題追問，導覽節點即時同步增加且保留原節點 message_id"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")

        r1 = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "什麼是 Stack？",
        )
        cid = r1[1]
        p1 = _parse_nav_and_anchors(r1[6])
        self.assertEqual(len(p1.desktop_nodes), 1)
        first_mid = p1.desktop_nodes[0]["data-message-id"]

        r2 = ctrl.handle_submit(
            sid, cid, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "Stack 的時間複雜度是多少？",
        )
        p2 = _parse_nav_and_anchors(r2[6])
        self.assertEqual(len(p2.desktop_nodes), 2)
        self.assertEqual(p2.desktop_nodes[0]["data-message-id"], first_mid)
        self.assertEqual(p2.desktop_nodes[1]["tooltip_text"], "Stack 的時間複雜度是多少？")

    def test_38_switch_history_conversation_updates_nodes_without_cross_leakage(self):
        """測試 38: 切換歷史對話後導覽節點完全更新為目標對話，絕不混入其他對話的節點"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        r_a1 = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 問題一：貝氏定理",
        )
        cid_a = r_a1[1]
        ctrl.handle_submit(
            sid, cid_a, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 問題二：全機率定理",
        )

        ctrl.handle_start_new_conversation(sid)
        r_b1 = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 B 唯一問題：二元搜尋樹",
        )
        cid_b = r_b1[1]

        mids_a = {m["message_id"] for m in self.conv_service.get_messages(cid_a) if m["role"] == "user"}
        mids_b = {m["message_id"] for m in self.conv_service.get_messages(cid_b) if m["role"] == "user"}

        # 切換至對話 A → 只出現對話 A 的 2 個節點
        sw_a = ctrl.handle_select_conversation(sid, cid_a, hist_st)
        pa = _parse_nav_and_anchors(sw_a[6])
        self.assertEqual(pa.nav_attrs.get("data-conversation-id"), cid_a)
        self.assertEqual({n["data-message-id"] for n in pa.desktop_nodes}, mids_a)
        self.assertTrue(all(n["data-conversation-id"] == cid_a for n in pa.desktop_nodes))
        self.assertNotIn("二元搜尋樹", sw_a[6])

        # 切換至對話 B → 只出現對話 B 的 1 個節點，絕不含對話 A 節點
        sw_b = ctrl.handle_select_conversation(sid, cid_b, hist_st)
        pb = _parse_nav_and_anchors(sw_b[6])
        self.assertEqual(pb.nav_attrs.get("data-conversation-id"), cid_b)
        self.assertEqual({n["data-message-id"] for n in pb.desktop_nodes}, mids_b)
        self.assertTrue(all(n["data-conversation-id"] == cid_b for n in pb.desktop_nodes))
        self.assertNotIn("貝氏定理", sw_b[6])

    def test_39_archived_conversation_keeps_navigator_while_staying_readonly(self):
        """測試 39: 已封存對話仍可使用右側導覽與手機目錄閱讀，且絕不解除唯讀限制"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")

        r1 = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "封存前第一題：常態分配",
        )
        cid = r1[1]
        ctrl.handle_submit(
            sid, cid, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "封存前第二題：Z 分數",
        )
        self.conv_service.archive_conversation(cid)

        sel_arc = ctrl.handle_select_conversation(
            sid, cid, {"status": "archived", "subject": "__ALL__", "visible_limit": 10}
        )
        parsed = _parse_nav_and_anchors(sel_arc[6])
        self.assertEqual(parsed.nav_attrs.get("data-conversation-id"), cid)
        self.assertEqual(parsed.nav_attrs.get("data-is-archived"), "true")
        self.assertEqual(len(parsed.desktop_nodes), 2)
        self.assertEqual(len(parsed.mobile_nodes), 2)
        self.assertEqual(parsed.desktop_nodes[0]["tooltip_text"], "封存前第一題：常態分配")
        self.assertEqual(parsed.desktop_nodes[1]["tooltip_text"], "封存前第二題：Z 分數")
        # 嚴格確認唯讀限制未解除
        self.assertFalse(sel_arc[10]["interactive"])
        self.assertFalse(sel_arc[11]["interactive"])

    def test_40_soft_deleted_conversation_leaves_no_navigator_nodes(self):
        """測試 40: 軟刪除對話後不會殘留已刪對話的導覽節點；刪除最後一筆後導覽完全消失"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        cid_keep = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "保留對話提問",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_del = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "將被軟刪的提問",
        )[1]

        # 刪除 cid_del → 畫面切到 cid_keep，導覽只含 cid_keep 的節點
        _, pend_1, _, _, _ = ctrl.handle_request_delete(sid, cid_del)
        del_out_1 = ctrl.handle_confirm_delete(sid, pend_1, cid_del, hist_st)
        p_after_1 = _parse_nav_and_anchors(del_out_1[6])
        self.assertEqual(p_after_1.nav_attrs.get("data-conversation-id"), cid_keep)
        self.assertEqual(len(p_after_1.desktop_nodes), 1)
        self.assertEqual(p_after_1.desktop_nodes[0]["tooltip_text"], "保留對話提問")
        self.assertNotIn("將被軟刪的提問", del_out_1[6])

        # 直接傳入底層已軟刪除對話資料亦不得產出節點
        raw_deleted = self.conv_service.get_conversation(cid_del, include_deleted_conversation=True)
        self.assertEqual(extract_conversation_nav_items(raw_deleted), [])
        self.assertEqual(_render_conversation_navigator_html(raw_deleted), "")

        # 刪除最後一筆 cid_keep → 回到歡迎頁且無任何導覽節點
        _, pend_2, _, _, _ = ctrl.handle_request_delete(sid, cid_keep)
        del_out_2 = ctrl.handle_confirm_delete(sid, pend_2, cid_keep, hist_st)
        p_after_2 = _parse_nav_and_anchors(del_out_2[6])
        self.assertEqual(p_after_2.nav_attrs, {})
        self.assertEqual(p_after_2.mobile_attrs, {})
        self.assertEqual(p_after_2.desktop_nodes, [])

    def test_41_page_reload_rebuilds_navigator_accurately(self):
        """測試 41: 重新載入（全新 Controller 實例）後由磁碟恢復對話並正確重建所有導覽節點"""
        ctrl_1 = self._make_controller(qa_service=_FakeQAService())
        sid_1 = ctrl_1.sessions.ensure_session("")
        cid = ctrl_1.handle_submit(
            sid_1, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "重整前第一題：二項分配",
        )[1]
        ctrl_1.handle_submit(
            sid_1, cid, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "重整前第二題：卜瓦松分配",
        )

        # 全新 Controller 模擬瀏覽器 F5 重整
        fresh_repo = JsonConversationRepository(storage_dir=self.storage_dir, auto_recover=True)
        fresh_svc = ConversationService(repository=fresh_repo)
        ctrl_2 = AIAssistantController(
            conversation_service=fresh_svc,
            material_service=self.fake_mat_svc,
            llm_client=LLMClient,
            qa_service=_FakeQAService(),
        )
        reloaded = ctrl_2.handle_page_load("")
        parsed = _parse_nav_and_anchors(reloaded[6])
        self.assertEqual(reloaded[1], cid)
        self.assertEqual(parsed.nav_attrs.get("data-conversation-id"), cid)
        self.assertEqual(len(parsed.desktop_nodes), 2)
        self.assertEqual(parsed.desktop_nodes[0]["tooltip_text"], "重整前第一題：二項分配")
        self.assertEqual(parsed.desktop_nodes[1]["tooltip_text"], "重整前第二題：卜瓦松分配")

    def test_42_rapid_switch_and_inflight_reply_never_show_stale_nodes(self):
        """測試 42: 快速連續切換對話與非同步長請求完成時，絕不顯示或覆蓋成舊對話節點"""
        ctrl = None
        sid = None
        cid_b = None
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        def _slow_qa_during_rapid_switch(cap):
            # 模擬請求進行中快速切換 A -> B -> A -> B，最後停留在 B
            ctrl.handle_select_conversation(sid, cid_b, hist_st)
            ctrl.handle_select_conversation(sid, cid_a, hist_st)
            ctrl.handle_select_conversation(sid, cid_b, hist_st)
            return {
                "status": "gemini_success",
                "mode": "hybrid_tutor",
                "ai_source": "platform",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": "對話 A 背景延遲回覆",
                "sources": [],
            }

        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        cid_a = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 舊節點問題",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_b = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 B 目標節點問題",
        )[1]

        ctrl.handle_select_conversation(sid, cid_a, hist_st)
        ctrl.qa_service = _FakeQAService(responder=_slow_qa_during_rapid_switch)
        stale_out = ctrl.handle_submit(
            sid, cid_a, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "對話 A 慢速追問",
        )

        # 舊請求必須回傳 gr.skip()，不覆蓋目前停留的對話 B（含其導覽節點）
        self.assertEqual(stale_out[6], gr.skip())
        self.assertEqual(ctrl.sessions.get_state(sid)["active_conv_id"], cid_b)

        # 驗證最後切到 B 的輸出只包含 B 的導覽節點
        final_b = ctrl.handle_select_conversation(sid, cid_b, hist_st)
        pb = _parse_nav_and_anchors(final_b[6])
        self.assertEqual(pb.nav_attrs.get("data-conversation-id"), cid_b)
        self.assertEqual(len(pb.desktop_nodes), 1)
        self.assertEqual(pb.desktop_nodes[0]["tooltip_text"], "對話 B 目標節點問題")

    def test_43_mobile_narrow_viewport_css_hides_fixed_rail_and_uses_non_blocking_touch_bar(self):
        """測試 43: 手機／窄螢幕 CSS 隱藏右側固定浮動列、改採不遮擋正文之流內觸控目錄，桌機預留右側間距"""
        # 1. CSS RWD 規則檢查
        self.assertIn("@media (max-width: 1080px)", CUSTOM_CSS)
        self.assertIn(".sf-conv-nav {\n        display: none !important;\n    }", CUSTOM_CSS)
        self.assertIn(".sf-conv-nav-mobile {\n        display: block;", CUSTOM_CSS)
        self.assertIn("@media (min-width: 1081px)", CUSTOM_CSS)
        self.assertIn(".sf-ai-assistant-page {\n        padding-right: 44px;\n    }", CUSTOM_CSS)

        # 2. 渲染 DOM 檢查手機版 <details id="sf-conv-nav-mobile"> 與觸控項目完整對應
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")
        r1 = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "窄螢幕測試問題",
        )
        parsed = _parse_nav_and_anchors(r1[6])
        self.assertEqual(parsed.mobile_attrs.get("id"), "sf-conv-nav-mobile")
        self.assertEqual(parsed.mobile_attrs.get("data-node-count"), "1")
        self.assertEqual(len(parsed.mobile_nodes), 1)
        self.assertEqual(parsed.mobile_nodes[0]["data-message-id"], parsed.desktop_nodes[0]["data-message-id"])

    def test_44_navigator_preserves_archive_restore_retry_and_soft_delete_flows(self):
        """測試 44: 整合右側導覽後，封存、還原、失敗重試與兩步軟刪除全流程皆不受影響且導覽全程同步"""
        calls = {"n": 0}

        def _responder(cap):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("HTTP 503 temporary error")
            return {
                "status": "gemini_success",
                "mode": cap["mode"],
                "ai_source": cap["ai_source"],
                "provider": "openai",
                "model": "gpt-4o-mini",
                "used_gemini": True,
                "answer": f"回覆：{cap['question']}",
                "sources": [],
            }

        ctrl = self._make_controller(qa_service=_FakeQAService(responder=_responder))
        sid = ctrl.sessions.ensure_session("")
        hist_active = {"status": "active", "subject": "__ALL__", "visible_limit": 10}
        hist_arc = {"status": "archived", "subject": "__ALL__", "visible_limit": 10}

        # 1. 第 1 題成功，第 2 題失敗 → 導覽包含 2 個節點且重試可用
        r1 = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "整合測試題一",
        )
        cid = r1[1]
        r2_fail = ctrl.handle_submit(
            sid, cid, None, None,
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "整合測試題二（首次失敗）",
        )
        self.assertIsNotNone(r2_fail[4])
        self.assertEqual(len(_parse_nav_and_anchors(r2_fail[6]).desktop_nodes), 2)

        # 2. 重試第 2 題成功 → 沿用原 user_message，導覽仍維持精確 2 節點（不重複建立）
        r2_retry = ctrl.handle_retry(
            sid, r2_fail[4],
            "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
        )
        self.assertIsNone(r2_retry[4])
        self.assertEqual(len(_parse_nav_and_anchors(r2_retry[6]).desktop_nodes), 2)

        # 3. 封存 → 無其他 active 回到歡迎頁（0 節點）；再切入已封存檢視（2 節點且唯讀）
        arc_out = ctrl.handle_archive_conversation(sid, cid, hist_active)
        self.assertEqual(_parse_nav_and_anchors(arc_out[6]).desktop_nodes, [])
        view_arc = ctrl.handle_select_conversation(sid, cid, hist_arc)
        self.assertEqual(len(_parse_nav_and_anchors(view_arc[6]).desktop_nodes), 2)
        self.assertFalse(view_arc[10]["interactive"])

        # 4. 還原 → 恢復可輸入與 2 個節點
        restored = ctrl.handle_restore_conversation(sid, cid, hist_arc)
        self.assertTrue(restored[10]["interactive"])
        self.assertEqual(len(_parse_nav_and_anchors(restored[6]).desktop_nodes), 2)

        # 5. 兩步確認軟刪除 → 取消無影響，確認後回到歡迎頁（0 節點）
        _, pend_cid, _, _, _ = ctrl.handle_request_delete(sid, cid)
        ctrl.handle_cancel_delete(sid)
        self.assertIsNotNone(self.conv_service.get_conversation(cid))
        _, pend_cid2, _, _, _ = ctrl.handle_request_delete(sid, cid)
        del_done = ctrl.handle_confirm_delete(sid, pend_cid2, cid, hist_active)
        self.assertIsNone(self.conv_service.get_conversation(cid))
        self.assertEqual(_parse_nav_and_anchors(del_done[6]).desktop_nodes, [])

    # ==================== Phase 1E-4A 測試：安全 Markdown 與科目／設定同步 ====================

    def test_45_safe_markdown_headings_emphasis_lists_quotes_hr_and_links(self):
        """測試 45: 安全 Markdown 正確渲染 H1-H3 標題、粗體／斜體、清單、段落換行、引用、分隔線與安全 HTTP(S) 連結"""
        md = (
            "# 第一章 條件機率\n\n"
            "## 核心定義\n"
            "條件機率是 **已知事件 B 發生** 下，*事件 A* 發生的機率，也支援 ***粗斜體***。\n"
            "變數名稱 `my_var_name` 與純文字 user_count_total 不得被誤轉成斜體。\n\n"
            "### 學習要點\n"
            "- 第一項重點\n"
            "- 第二項含 [參考文件](https://example.edu/prob?a=1&b=2)\n\n"
            "1. 確認樣本空間\n"
            "2. 套用乘法法則\n\n"
            "> 重要提示：分母 P(B) 必須大於 0。\n"
            "> 若 P(B) = 0 則無定義。\n\n"
            "---\n\n"
            "最後一段第一行\n"
            "最後一段第二行"
        )
        rendered = render_safe_markdown_html(md)

        self.assertIn('<h1 class="sf-md-h1">第一章 條件機率</h1>', rendered)
        self.assertIn('<h2 class="sf-md-h2">核心定義</h2>', rendered)
        self.assertIn('<h3 class="sf-md-h3">學習要點</h3>', rendered)
        self.assertIn("<strong>已知事件 B 發生</strong>", rendered)
        self.assertIn("<em>事件 A</em>", rendered)
        self.assertIn("<strong><em>粗斜體</em></strong>", rendered)
        self.assertIn('<code class="sf-md-inline-code">my_var_name</code>', rendered)
        self.assertIn("user_count_total", rendered)
        self.assertNotIn("<em>count</em>", rendered)
        self.assertIn('<ul class="sf-md-ul"><li>第一項重點</li>', rendered)
        self.assertIn(
            '<a href="https://example.edu/prob?a=1&amp;b=2" target="_blank" rel="noopener noreferrer" class="sf-md-link">參考文件</a>',
            rendered,
        )
        self.assertIn('<ol class="sf-md-ol"><li>確認樣本空間</li><li>套用乘法法則</li></ol>', rendered)
        self.assertIn('<blockquote class="sf-md-quote">重要提示：分母 P(B) 必須大於 0。<br>若 P(B) = 0 則無定義。</blockquote>', rendered)
        self.assertIn('<hr class="sf-md-hr">', rendered)
        self.assertIn('<p class="sf-md-p">最後一段第一行<br>最後一段第二行</p>', rendered)

    def test_46_safe_markdown_code_blocks_preserve_indentation_and_newlines(self):
        """測試 46: 圍欄程式碼區塊保留縮排與換行，且內部符號與 HTML 標籤不被二次解析"""
        md = (
            "範例程式：\n\n"
            "```python\n"
            "def push(stack, item):\n"
            "    # 這不是標題 **也不是粗體**\n"
            "    if len(stack) < 10:\n"
            "        stack.append(item)\n"
            "    return stack\n"
            "```\n\n"
            "行內程式：`**raw_stars**` 與 `<T>`"
        )
        rendered = render_safe_markdown_html(md)

        self.assertIn('<div class="sf-md-code-lang">python</div>', rendered)
        self.assertIn('<pre class="sf-md-pre"><code class="sf-md-code" data-lang="python">', rendered)
        expected_code = (
            "def push(stack, item):\n"
            "    # 這不是標題 **也不是粗體**\n"
            "    if len(stack) &lt; 10:\n"
            "        stack.append(item)\n"
            "    return stack"
        )
        self.assertIn(expected_code, rendered)
        self.assertNotIn("<h1>這不是標題", rendered)
        self.assertIn('<code class="sf-md-inline-code">**raw_stars**</code>', rendered)
        self.assertIn('<code class="sf-md-inline-code">&lt;T&gt;</code>', rendered)

    def test_47_safe_markdown_blocks_xss_html_and_javascript_urls(self):
        """測試 47: 惡意 HTML 標籤與 javascript:/data:/vbscript: 連結一律跳脫或降級，絕不執行"""
        evil_md = (
            '<script>alert("xss")</script>\n\n'
            '<img src="x" onerror="alert(1)">\n\n'
            '<svg onload="alert(2)"></svg>\n\n'
            '<iframe src="https://evil.example"></iframe>\n\n'
            '[危險連結一](javascript:alert(1))\n'
            '[危險連結二](JaVaScRiPt:alert(2))\n'
            '[危險連結三](data:text/html,<script>alert(3)</script>)\n'
            '[危險連結四](vbscript:msgbox(1))\n'
            '[屬性注入](https://example.com" onclick="alert(4))\n'
            '[合法連結](https://example.org/docs)'
        )
        rendered = render_safe_markdown_html(evil_md)

        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img ", rendered)
        self.assertNotIn("<svg ", rendered)
        self.assertNotIn("<iframe ", rendered)
        self.assertNotIn("javascript:", rendered.lower())
        self.assertNotIn("vbscript:", rendered.lower())
        self.assertNotIn("data:text/html", rendered.lower())
        self.assertNotIn('onclick="alert', rendered)
        # 應保留跳脫後文字與唯一合法 https 連結
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", rendered)
        self.assertIn("危險連結一", rendered)
        self.assertEqual(rendered.count("<a "), 1)
        self.assertIn('href="https://example.org/docs"', rendered)

    def test_48_markdown_reply_preserves_anchors_navigator_and_material_sources(self):
        """測試 48: AI Markdown 回覆渲染後，原有訊息錨點、右側導覽與教材來源區塊皆完整無損"""
        orig_answer = QAService.answer_question

        def _patched_answer(**kwargs):
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        rich_md_reply = (
            "## 條件機率重點\n\n"
            "已知 B 發生下，**A 發生的機率**為 `P(A|B) = P(A ∩ B) / P(B)`。\n\n"
            "- 樣本空間縮小至 B\n"
            "- 分母 `P(B)` 不得為 0\n\n"
            "```python\n"
            "p_a_given_b = p_a_and_b / p_b\n"
            "```"
        )
        ctrl = self._make_controller(qa_service=QAService)
        sid = ctrl.sessions.ensure_session("")

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value=rich_md_reply), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            out = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )

        stream_html = out[6]
        self.assertIn('class="sf-turn-assistant-body sf-md-body"', stream_html)
        self.assertIn('<h2 class="sf-md-h2">條件機率重點</h2>', stream_html)
        self.assertIn("<strong>A 發生的機率</strong>", stream_html)
        self.assertIn('<pre class="sf-md-pre"><code class="sf-md-code" data-lang="python">', stream_html)
        # 驗證導覽與錨點完整對應
        parsed = _parse_nav_and_anchors(stream_html)
        self.assertEqual(len(parsed.desktop_nodes), 1)
        self.assertEqual(len(parsed.turn_anchors), 1)
        self.assertEqual(parsed.desktop_nodes[0]["data-conv-nav-target"], parsed.turn_anchors[0]["id"])
        # 驗證教材來源區塊完整保留
        self.assertIn('<details class="sf-turn-sources">', stream_html)
        self.assertIn("機率2025.pdf", stream_html)
        self.assertIn("第 34 頁", stream_html)

    def test_49_unspecified_subject_default_and_submit_without_borrowing_first_subject(self):
        """測試 49: 預設為「不指定科目」，可直接提問且絕不偷套第一個科目或檢索其他科目教材"""
        orig_answer = QAService.answer_question
        captured_calls: List[Dict[str, Any]] = []

        def _patched_answer(**kwargs):
            captured_calls.append(dict(kwargs))
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        ctrl = self._make_controller(qa_service=QAService)

        # 1. 下拉選單首位必為「不指定科目」，且空狀態 page_load 預設選中它（絕非「統計學」）
        subj_choices = ctrl.get_subject_dropdown_choices()
        self.assertEqual(subj_choices[0], (SUBJECT_UNSPECIFIED_LABEL, SUBJECT_UNSPECIFIED_VALUE))
        empty_load = ctrl.handle_page_load("")
        self.assertEqual(empty_load[11]["value"], SUBJECT_UNSPECIFIED_VALUE)
        self.assertEqual(empty_load[12]["value"], "__ALL__")
        self.assertNotIn("stat-pdf-1", [v for _, v in empty_load[12]["choices"]])

        # 2. 不指定科目直接提問（即便刻意帶入殘留的 stat-pdf-1，亦必須強制清空 material_id 且不檢索任何他科教材）
        sid = empty_load[0]
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="## 一般教學回答\n條件機率表示在已知條件下的發生機率。"), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            out = ctrl.handle_submit(
                sid, None, empty_load[2], empty_load[3],
                SUBJECT_UNSPECIFIED_VALUE, "stat-pdf-1", "hybrid_tutor",
                "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )

        cid = out[1]
        self.assertIsNotNone(cid)
        self.assertEqual(len(captured_calls), 1)
        self.assertEqual(captured_calls[0]["subject"], "")
        self.assertIsNone(captured_calls[0]["material_id"])
        # 驗證未檢索到統計學或資料結構的任何教材
        conv_data = self.conv_service.get_conversation(cid)
        self.assertEqual(conv_data["conversation"].get("subject_hint", ""), "")
        self.assertEqual(conv_data["sources"], [])
        self.assertNotIn("機率2025.pdf", out[6])
        self.assertNotIn("Ch06-1_Stacks.pdf", out[6])

    def test_50_specified_subject_still_retrieves_subject_isolated_materials(self):
        """測試 50: 明確選擇科目與教材後，仍維持嚴格科目隔離與正常檢索"""
        orig_answer = QAService.answer_question

        def _patched_answer(**kwargs):
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        ctrl = self._make_controller(qa_service=QAService)
        sid = ctrl.sessions.ensure_session("")

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="已依據教材整理。"), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            out_stat = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "stat-pdf-1", "hybrid_tutor",
                "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )

        self.assertIn("機率2025.pdf", out_stat[6])
        self.assertIn("第 34 頁", out_stat[6])
        self.assertNotIn("Ch06-1_Stacks.pdf", out_stat[6])
        self.assertNotIn("統計補充講義.docx", out_stat[6])

    def test_51_switch_history_syncs_subject_and_material_across_different_subjects(self):
        """測試 51: 切換不同科目與無科目的歷史對話時，科目與教材選單正確同步且立即追問使用正確設定"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")
        hist_st = {"status": "active", "subject": "__ALL__", "visible_limit": 10}

        # 建立三個不同設定的對話：統計學(指定教材)、資料結構(全部教材)、無科目
        cid_stat = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "stat-pdf-1", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "統計問題",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_ds = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "資結問題",
        )[1]
        ctrl.handle_start_new_conversation(sid)
        cid_none = ctrl.handle_submit(
            sid, None, None, None,
            SUBJECT_UNSPECIFIED_VALUE, "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "通用問題",
        )[1]

        # 1. 切換至統計學對話 → 同步科目為「統計學」、教材為 stat-pdf-1（且僅含統計學教材）
        ctrl.handle_select_conversation(sid, cid_stat, hist_st)
        s_stat, m_stat = ctrl.handle_sync_settings_for_conversation(cid_stat)
        self.assertEqual(s_stat["value"], "統計學")
        self.assertEqual(m_stat["value"], "stat-pdf-1")
        self.assertIn("stat-pdf-1", [v for _, v in m_stat["choices"]])
        self.assertNotIn("ds-pdf-3", [v for _, v in m_stat["choices"]])

        # 2. 切換至資料結構對話 → 同步科目為「資料結構」、教材為 __ALL__，立即追問傳入正確科目
        ctrl.handle_select_conversation(sid, cid_ds, hist_st)
        s_ds, m_ds = ctrl.handle_sync_settings_for_conversation(cid_ds)
        self.assertEqual(s_ds["value"], "資料結構")
        self.assertEqual(m_ds["value"], "__ALL__")
        self.assertIn("ds-pdf-3", [v for _, v in m_ds["choices"]])
        self.assertNotIn("stat-pdf-1", [v for _, v in m_ds["choices"]])

        ctrl.handle_submit(
            sid, cid_ds, None, None,
            s_ds["value"], m_ds["value"], "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "資結追問",
        )
        self.assertEqual(fake_qa.calls[-1]["subject"], "資料結構")
        self.assertIsNone(fake_qa.calls[-1]["material_id"])

        # 3. 切換至無科目對話 → 顯示「不指定科目」，立即追問不帶任何科目或教材
        ctrl.handle_select_conversation(sid, cid_none, hist_st)
        s_none, m_none = ctrl.handle_sync_settings_for_conversation(cid_none)
        self.assertEqual(s_none["value"], SUBJECT_UNSPECIFIED_VALUE)
        self.assertEqual(m_none["value"], "__ALL__")
        ctrl.handle_submit(
            sid, cid_none, None, None,
            s_none["value"], m_none["value"], "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "通用追問",
        )
        self.assertEqual(fake_qa.calls[-1]["subject"], "")
        self.assertIsNone(fake_qa.calls[-1]["material_id"])

    def test_52_deleted_or_missing_material_safely_resets_without_substituting_other_material(self):
        """測試 52: 對話原選用教材已被刪除或整科教材移除時，安全歸位絕不誤套其他單一教材或他科教材"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")

        cid_stat = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "stat-pdf-1", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "使用 stat-pdf-1 的問題",
        )[1]

        # 情境 A：刪除 stat-pdf-1（僅剩 stat-docx-2）→ 不得誤選 stat-docx-2，安全退回 __ALL__
        self.mock_materials[:] = [m for m in self.mock_materials if m["material_id"] != "stat-pdf-1"]
        s1, m1 = ctrl.handle_sync_settings_for_conversation(cid_stat)
        self.assertEqual(s1["value"], "統計學")
        self.assertEqual(m1["value"], "__ALL__", "已刪教材不可誤套用其他單一教材")
        self.assertNotIn("stat-pdf-1", [v for _, v in m1["choices"]])

        # 情境 B：統計學全部教材皆已刪除（僅剩資料結構教材）→ 保留統計學標示，絕不套用資料結構教材
        self.mock_materials[:] = [m for m in self.mock_materials if m["subject"] != "統計學"]
        s2, m2 = ctrl.handle_sync_settings_for_conversation(cid_stat)
        self.assertEqual(s2["value"], "統計學")
        self.assertEqual(m2["value"], "__ALL__")
        self.assertEqual(m2["choices"], [("該科目尚無已上傳教材", "__ALL__")])
        self.assertNotIn("ds-pdf-3", [v for _, v in m2["choices"]])

    def test_53_new_conversation_and_history_settings_do_not_contaminate_each_other(self):
        """測試 53: 開新對話重置為「不指定科目」，新對話與歷史對話設定互不污染，切入頁面亦不強綁第一個科目"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")

        # 先建立有科目與單一教材的歷史對話 A
        cid_a = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "stat-pdf-1", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "統計歷史對話 A",
        )[1]

        # 點擊開新對話並同步設定 → 回到不指定科目，不受對話 A 污染
        new_view = ctrl.handle_start_new_conversation(sid)
        s_new, m_new = ctrl.handle_sync_settings_for_conversation(new_view[1])
        self.assertEqual(s_new["value"], SUBJECT_UNSPECIFIED_VALUE)
        self.assertEqual(m_new["value"], "__ALL__")

        # 送出新對話 B（沿用剛重置的設定）→ 建立無科目對話 B
        cid_b = ctrl.handle_submit(
            sid, None, new_view[2], new_view[3],
            s_new["value"], m_new["value"], "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "新對話 B 不指定科目",
        )[1]
        self.assertEqual(self.conv_service.get_conversation(cid_b)["conversation"].get("subject_hint", ""), "")
        self.assertEqual(fake_qa.calls[-1]["subject"], "")

        # 切回歷史對話 A → A 的科目與教材仍完整保持，未遭 B 污染
        s_a, m_a = ctrl.handle_sync_settings_for_conversation(cid_a)
        self.assertEqual(s_a["value"], "統計學")
        self.assertEqual(m_a["value"], "stat-pdf-1")

        # 驗證切入頁面（handle_nav_enter）保留不指定科目，不強綁第一個科目
        nav_s, nav_m = ctrl.handle_nav_enter("AI 學習助教", SUBJECT_UNSPECIFIED_VALUE, "__ALL__")
        self.assertEqual(nav_s["value"], SUBJECT_UNSPECIFIED_VALUE)
        self.assertEqual(nav_m["value"], "__ALL__")

    def test_54_archived_conversation_syncs_subject_while_keeping_readonly_intact(self):
        """測試 54: 切換至已封存對話時仍正確同步科目顯示，且嚴格維持唯讀限制"""
        ctrl = self._make_controller(qa_service=_FakeQAService())
        sid = ctrl.sessions.ensure_session("")

        cid_arc = ctrl.handle_submit(
            sid, None, None, None,
            "資料結構", "ds-pdf-3", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            "將被封存的資結對話",
        )[1]
        self.conv_service.archive_conversation(cid_arc)

        sel = ctrl.handle_select_conversation(
            sid, cid_arc, {"status": "archived", "subject": "__ALL__", "visible_limit": 10}
        )
        s_arc, m_arc = ctrl.handle_sync_settings_for_conversation(sel[1])
        self.assertEqual(s_arc["value"], "資料結構")
        self.assertEqual(m_arc["value"], "ds-pdf-3")
        # 嚴格確認唯讀限制不因同步設定而被解除
        self.assertFalse(sel[10]["interactive"])
        self.assertFalse(sel[11]["interactive"])

    # ==================== Phase 1E-4B 測試：首頁範例、AI 狀態、收合設定、來源呈現與名稱統一 ====================

    def test_55_welcome_sample_prompts_fill_input_only_and_never_auto_submit(self):
        """測試 55: 歡迎畫面三個範例問題點擊僅填入輸入框供修改，絕不自動送出，且有訊息後自動隱藏"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")

        self.assertEqual(len(WELCOME_SAMPLE_PROMPTS), 3)
        self.assertEqual(WELCOME_SAMPLE_PROMPTS[0][1], "幫我解釋什麼是邊際成本。")
        self.assertEqual(WELCOME_SAMPLE_PROMPTS[1][1], "幫我整理這份教材的重點。")
        self.assertEqual(WELCOME_SAMPLE_PROMPTS[2][1], "請一步一步解釋這題的解題過程。")

        # 逐一點擊三個範例：只回傳輸入框更新，不呼叫 QA、不建立任何對話
        for idx, (_, expected_text) in enumerate(WELCOME_SAMPLE_PROMPTS):
            upd = ctrl.handle_apply_sample_prompt(idx)
            self.assertEqual(upd["value"], expected_text)
        self.assertEqual(len(fake_qa.calls), 0)
        self.assertEqual(self.conv_service.list_active_conversations(), [])

        # 無對話時顯示範例；建立對話後隱藏；刪除最後對話回到歡迎頁時重新顯示
        self.assertTrue(ctrl.handle_sync_welcome_prompts(None)["visible"])
        cid = ctrl.handle_submit(
            sid, None, None, None,
            SUBJECT_UNSPECIFIED_VALUE, "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
            WELCOME_SAMPLE_PROMPTS[0][1],
        )[1]
        self.assertFalse(ctrl.handle_sync_welcome_prompts(cid)["visible"])

        _, pend, _, _, _ = ctrl.handle_request_delete(sid, cid)
        del_out = ctrl.handle_confirm_delete(
            sid, pend, cid, {"status": "active", "subject": "__ALL__", "visible_limit": 10}
        )
        self.assertIsNone(del_out[1])
        self.assertTrue(ctrl.handle_sync_welcome_prompts(del_out[1])["visible"])

    def test_56_ai_service_status_reflects_actual_platform_personal_and_fallback_states(self):
        """測試 56: AI 服務狀態列如實反映平台／個人 AI、未完成設定與本地備援狀態，絕不虛構連線成功或洩漏金鑰"""
        ctrl = self._make_controller(qa_service=QAService)
        sid = ctrl.sessions.ensure_session("")

        # 1. 平台 AI 已偵測環境金鑰（不宣稱已連線成功，只顯示環境設定已就緒）
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True):
            st_ready = ctrl.build_ai_service_status_html(
                ai_source="platform", selected_subject=SUBJECT_UNSPECIFIED_VALUE, selected_mode="hybrid_tutor"
            )
        self.assertIn('data-status-code="platform_configured"', st_ready)
        self.assertIn("平台 AI", st_ready)
        self.assertIn("環境設定已就緒", st_ready)
        self.assertNotIn("目前使用本地備援回答", st_ready)
        self.assertNotIn("連線成功", st_ready)

        # 2. 平台 AI 未設定金鑰
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="gemini"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=False):
            st_unconf = ctrl.build_ai_service_status_html(
                ai_source="platform", selected_subject="統計學", selected_mode="hybrid_tutor"
            )
        self.assertIn('data-status-code="platform_unconfigured"', st_unconf)
        self.assertIn("尚未完成必要設定", st_unconf)
        self.assertIn("科目：統計學", st_unconf)

        # 3. 個人 AI 尚未輸入金鑰
        st_pers_empty = ctrl.build_ai_service_status_html(
            ai_source="personal", provider="anthropic", model="claude-3-5-sonnet-latest", personal_key=""
        )
        self.assertIn('data-status-code="personal_unconfigured"', st_pers_empty)
        self.assertIn("個人 AI", st_pers_empty)
        self.assertIn("尚未完成必要設定", st_pers_empty)

        # 4. 個人 AI 已填入當次金鑰 → 不宣稱連線成功，且絕不洩漏金鑰
        secret_k = "sk-status-bar-never-expose-987654"
        st_pers_key = ctrl.build_ai_service_status_html(
            ai_source="personal", provider="openai", model="gpt-4o", personal_key=secret_k
        )
        self.assertIn('data-status-code="personal_key_provided"', st_pers_key)
        self.assertIn("未測試連線", st_pers_key)
        self.assertNotIn("連線成功", st_pers_key)
        self.assertNotIn(secret_k, st_pers_key)

        # 5. 實際觸發本地備援回覆（無金鑰）→ 明確顯示「目前使用本地備援回答」，絕不誤標為雲端 AI
        orig_answer = QAService.answer_question

        def _patched_answer(**kwargs):
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=False), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            fb_out = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )
            st_fb = ctrl.build_ai_service_status_html(
                ai_source="platform", selected_subject="統計學", selected_mode="hybrid_tutor", active_conv_id=fb_out[1]
            )
        self.assertIn('data-latest-reply="local_fallback"', st_fb)
        self.assertIn("目前使用本地備援回答", st_fb)
        self.assertNotIn("最近回覆：雲端 AI 回答", st_fb)

        # 6. 實際雲端 AI 回覆成功 → 顯示「最近回覆：雲端 AI 回答」，不出現本地備援標示
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="雲端 AI 教學回答。"), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            cloud_out = ctrl.handle_submit(
                sid, fb_out[1], None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "請再舉一個生活例子",
            )
            st_cloud = ctrl.build_ai_service_status_html(
                ai_source="platform", selected_subject="統計學", selected_mode="hybrid_tutor", active_conv_id=cloud_out[1]
            )
        self.assertIn('data-latest-reply="cloud_ai"', st_cloud)
        self.assertIn("最近回覆：雲端 AI 回答", st_cloud)
        self.assertNotIn("目前使用本地備援回答", st_cloud)

    def test_57_sources_display_distinguishes_material_general_and_hybrid_latest_vs_historical(self):
        """測試 57: 清楚區分有教材、無教材（一般知識）與教材＋一般知識混合回覆，且僅最新回答顯示精簡來源摘要"""
        sample_mat_src = [{
            "source_type": "material",
            "citation_label": "M1",
            "material_id": "stat-pdf-1",
            "material_title": "機率2025.pdf",
            "file_type": "pdf",
            "page": 34,
            "score": 4.2,
            "snippet": "條件機率定義為 P(A|B) = P(A ∩ B) / P(B)。",
        }]

        # 1. 有參考教材（material_only / 本地檢索，最新回答）
        mat_latest = _render_turn_sources_html(
            sample_mat_src, mode="material_only", response_status="cloud_ai_success", is_latest=True
        )
        self.assertIn('data-basis="material_grounded"', mat_latest)
        self.assertIn("已參考教材", mat_latest)
        self.assertIn("機率2025.pdf · 第 34 頁", mat_latest)

        # 2. 有使用教材且結合一般知識補充（hybrid_tutor + cloud_ai_success，最新回答）
        hybrid_latest = _render_turn_sources_html(
            sample_mat_src, mode="hybrid_tutor", response_status="cloud_ai_success", is_latest=True
        )
        self.assertIn('data-basis="material_and_general"', hybrid_latest)
        self.assertIn("教材＋一般知識補充", hybrid_latest)
        self.assertIn("可能結合一般知識進行補充說明", hybrid_latest)
        self.assertIn("機率2025.pdf · 第 34 頁", hybrid_latest)

        # 3. 沒有參考教材（一般知識回答）
        gen_only = _render_turn_sources_html(
            [], mode="free_tutor", response_status="cloud_ai_success", is_latest=True
        )
        self.assertIn('data-basis="general_knowledge"', gen_only)
        self.assertIn("主要依據一般知識說明", gen_only)
        self.assertNotIn("機率2025.pdf", gen_only)

        # 4. 沒有參考教材（本地備援無教材引導）
        local_no_mat = _render_turn_sources_html(
            [], mode="hybrid_tutor", response_status="no_key_no_material", is_latest=True
        )
        self.assertIn('data-basis="local_no_material"', local_no_mat)
        self.assertIn("未引用已上傳教材", local_no_mat)

        # 5. 多輪對話驗證：僅最新一輪渲染 sf-source-summary-strip，歷史輪次維持精簡可展開 <details>
        orig_answer = QAService.answer_question

        def _patched_answer(**kwargs):
            kwargs["materials_override"] = self.mock_materials
            kwargs["contents_override"] = self.mock_contents
            return orig_answer(**kwargs)

        ctrl = self._make_controller(qa_service=QAService)
        sid = ctrl.sessions.ensure_session("")
        with patch("src.data.llm_client.LLMClient.get_default_platform_provider", return_value="openai"), \
             patch("src.data.llm_client.LLMClient.is_configured", return_value=True), \
             patch("src.data.llm_client.LLMClient.generate", return_value="依據教材與白話補充說明。"), \
             patch.object(QAService, "answer_question", side_effect=_patched_answer):
            t1 = ctrl.handle_submit(
                sid, None, None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是條件機率？",
            )
            t2 = ctrl.handle_submit(
                sid, t1[1], None, None,
                "統計學", "__ALL__", "hybrid_tutor", "platform", "openai", "gpt-4o-mini", "",
                "什麼是期望值？",
            )

        self.assertEqual(t2[6].count('<details class="sf-turn-sources">'), 2)
        self.assertEqual(t2[6].count('class="sf-source-summary-strip"'), 1, "僅最新回答應顯示精簡來源摘要列")
        self.assertIn("統計補充講義.docx", t2[6])

    def test_58_settings_accordion_collapsed_single_new_conv_button_and_sample_bindings(self):
        """測試 58: 建構完整應用時，設定區預設收合、僅保留單一新增對話按鈕，且範例按鈕僅綁定輸入框"""
        import app

        demo = app.build_app()
        cfg = demo.get_config_file()
        comps = cfg.get("components", [])
        deps = cfg.get("dependencies", [])

        # 1. 設定 Accordion 預設收合，且清楚標示可展開調整
        settings_accs = [
            c for c in comps
            if c.get("type") == "accordion" and "教材設定" in str(c.get("props", {}).get("label", ""))
        ]
        self.assertEqual(len(settings_accs), 1)
        self.assertFalse(settings_accs[0]["props"].get("open"), "AI 設定區域預設必須為收合")

        # 2. 僅存在單一「＋ 新增對話」按鈕，無重複舊按鈕
        new_btns = [
            c for c in comps
            if c.get("type") == "button" and c.get("props", {}).get("value") == "＋ 新增對話"
        ]
        old_dup_btns = [
            c for c in comps
            if c.get("type") == "button" and "提出新問題（開新對話）" in str(c.get("props", {}).get("value", ""))
        ]
        self.assertEqual(len(new_btns), 1, "頁面上應只保留一個新增對話按鈕")
        self.assertEqual(len(old_dup_btns), 0, "不應再存在重複的新對話按鈕")

        # 3. 範例按鈕點擊僅輸出至 question_input，不會觸發送出
        q_inputs = [
            c for c in comps
            if c.get("type") == "textbox" and c.get("props", {}).get("label") == "輸入學習問題"
        ]
        self.assertEqual(len(q_inputs), 1)
        q_input_id = q_inputs[0]["id"]
        sample_btns = [
            c for c in comps
            if c.get("type") == "button" and "sf-sample-prompt-btn" in (c.get("props", {}).get("elem_classes") or [])
        ]
        self.assertEqual(len(sample_btns), 3)
        for sb in sample_btns:
            sb_deps = [
                d for d in deps
                for t in d.get("targets", [])
                if isinstance(t, (list, tuple)) and len(t) > 1 and t[0] == sb["id"] and t[1] == "click"
            ]
            self.assertEqual(len(sb_deps), 1)
            self.assertEqual(sb_deps[0].get("outputs"), [q_input_id], "範例按鈕只可填入輸入框，不可觸發送出")

    def test_59_unified_navigation_and_page_name_ai_learning_tutor(self):
        """測試 59: 側邊欄導覽與頁面預設名稱皆統一為「AI 學習助教」，不再混用「AI 學習輔助」"""
        import app

        self.assertIn("AI 學習助教", NAVIGATION_PAGES)
        self.assertNotIn("AI 學習輔助", NAVIGATION_PAGES)

        ctrl = self._make_controller(qa_service=_FakeQAService())
        ok_s, ok_m = ctrl.handle_nav_enter("AI 學習助教", SUBJECT_UNSPECIFIED_VALUE, "__ALL__")
        self.assertEqual(ok_s["value"], SUBJECT_UNSPECIFIED_VALUE)
        self.assertEqual(ok_m["value"], "__ALL__")

        skip_s, skip_m = ctrl.handle_nav_enter("AI 學習輔助", SUBJECT_UNSPECIFIED_VALUE, "__ALL__")
        self.assertEqual(skip_s, gr.skip())
        self.assertEqual(skip_m, gr.skip())

        demo = app.build_app()
        cfg = demo.get_config_file()
        nav_radios = [
            c for c in cfg.get("components", [])
            if c.get("type") == "radio" and "nav-radio" in (c.get("props", {}).get("elem_classes") or [])
        ]
        self.assertEqual(len(nav_radios), 1)
        nav_choices = nav_radios[0]["props"].get("choices") or []
        flat_labels = [item[0] if isinstance(item, (list, tuple)) else item for item in nav_choices]
        self.assertIn("AI 學習助教", flat_labels)
        self.assertNotIn("AI 學習輔助", flat_labels)

    def test_60_collapsed_settings_preserve_all_ai_and_material_controls(self):
        """測試 60: 設定區域預設收合不影響科目、教材、AI 來源、供應商模型切換與清除金鑰等原有功能"""
        fake_qa = _FakeQAService()
        ctrl = self._make_controller(qa_service=fake_qa)
        sid = ctrl.sessions.ensure_session("")

        mat_upd = ctrl.handle_subject_change("統計學")
        self.assertEqual(mat_upd["value"], "__ALL__")
        self.assertIn("stat-pdf-1", [v for _, v in mat_upd["choices"]])

        pers_vis, _ = ctrl.handle_ai_source_change("personal")
        self.assertTrue(pers_vis["visible"])
        mdl_upd, _ = ctrl.handle_provider_change("anthropic")
        self.assertIn("claude", str(mdl_upd["value"]).lower())

        out = ctrl.handle_submit(
            sid, None, None, None,
            "統計學", "stat-pdf-1", "material_only", "personal",
            "anthropic", mdl_upd["value"], "sk-collapsed-settings-ok",
            "收合設定後仍可正常使用個人 AI 與指定教材",
        )
        self.assertIsNotNone(out[1])
        self.assertEqual(fake_qa.calls[-1]["subject"], "統計學")
        self.assertEqual(fake_qa.calls[-1]["material_id"], "stat-pdf-1")
        self.assertEqual(fake_qa.calls[-1]["ai_source"], "personal")
        self.assertEqual(fake_qa.calls[-1]["provider"], "anthropic")

    def test_61_ai_tabs_select_guard_prevents_first_mount_duplicate_refresh(self):
        """測試 61: AI 學習助教子分頁守衛：同分頁重複事件略過、切換分頁按需載入、切回 QA 即時刷新不過期"""
        from types import SimpleNamespace
        from src.ui.pages.ai_assistant import _dispatch_ai_tab_select, _resolve_ai_tab_key

        self.assertEqual(_resolve_ai_tab_key(SimpleNamespace(index=0, value="AI 智能問答與對話")), "qa")
        self.assertEqual(_resolve_ai_tab_key(SimpleNamespace(index=1, value="教材重點整理與筆記")), "notes")
        self.assertEqual(_resolve_ai_tab_key(SimpleNamespace(index=2, value="個人化章節複習")), "review")
        self.assertEqual(_resolve_ai_tab_key(SimpleNamespace(index=None, value="教材重點整理與筆記")), "notes")
        self.assertEqual(_resolve_ai_tab_key(SimpleNamespace(index=None, value="個人化章節複習")), "review")
        self.assertEqual(_resolve_ai_tab_key(SimpleNamespace(index=None, value="AI 智能問答與對話")), "qa")

        qa_refresh_calls = []

        def _fake_refresh_qa():
            qa_refresh_calls.append(len(qa_refresh_calls) + 1)
            return ("subj_fresh", "mat_fresh", "status_fresh")

        # 1. 目前已在 qa 分頁時再次收到 qa select → 守衛略過，不可重複呼叫 _refresh_qa_tab
        dup_qa = _dispatch_ai_tab_select(SimpleNamespace(index=0, value="AI 智能問答與對話"), "qa", 0, 0, _fake_refresh_qa)
        self.assertEqual(dup_qa, (gr.skip(),) * 6)
        self.assertEqual(len(qa_refresh_calls), 0)

        # 2. 從 qa 切至 notes → 只更新 active_tab 為 notes 並遞增 notes_tab_token
        to_notes = _dispatch_ai_tab_select(SimpleNamespace(index=1, value="教材重點整理與筆記"), "qa", 0, 0, _fake_refresh_qa)
        self.assertEqual(to_notes[0], "notes")
        self.assertEqual(to_notes[1], gr.skip())
        self.assertEqual(to_notes[2], gr.skip())
        self.assertEqual(to_notes[3], gr.skip())
        self.assertEqual(to_notes[4], 1)
        self.assertEqual(to_notes[5], gr.skip())
        self.assertEqual(len(qa_refresh_calls), 0)

        # 3. 已在 notes 時重複收到 notes select → 守衛略過
        dup_notes = _dispatch_ai_tab_select(SimpleNamespace(index=1, value="教材重點整理與筆記"), "notes", 1, 0, _fake_refresh_qa)
        self.assertEqual(dup_notes, (gr.skip(),) * 6)

        # 4. 從 notes 切至 review → 只更新 active_tab 為 review 並遞增 review_tab_token
        to_review = _dispatch_ai_tab_select(SimpleNamespace(index=2, value="個人化章節複習"), "notes", 1, 0, _fake_refresh_qa)
        self.assertEqual(to_review[0], "review")
        self.assertEqual(to_review[4], gr.skip())
        self.assertEqual(to_review[5], 1)
        self.assertEqual(len(qa_refresh_calls), 0)

        # 5. 從 review 切回 qa → 立即呼叫 _refresh_qa_tab，不顯示過期資料
        back_qa = _dispatch_ai_tab_select(SimpleNamespace(index=0, value="AI 智能問答與對話"), "review", 1, 1, _fake_refresh_qa)
        self.assertEqual(back_qa, ("qa", "subj_fresh", "mat_fresh", "status_fresh", gr.skip(), gr.skip()))
        self.assertEqual(len(qa_refresh_calls), 1)

    def test_62_ai_tabs_wiring_uses_tabs_select_not_tabitem_select(self):
        """測試 62: AI 學習助教改以 gr.Tabs.select 取代 gr.Tab.select，避免首次掛載自動補發 tab_qa.select RPC"""
        import app

        demo = app.build_app()
        cfg = demo.get_config_file()
        comps = {c["id"]: c for c in cfg.get("components", [])}
        deps = cfg.get("dependencies", [])

        ai_tabs_comps = [
            c for c in comps.values()
            if c.get("type") == "tabs" and "sf-ai-assistant-tabs" in (c.get("props", {}).get("elem_classes") or [])
        ]
        self.assertEqual(len(ai_tabs_comps), 1)
        ai_tabs_id = ai_tabs_comps[0]["id"]

        # gr.Tabs 本身有且僅有 1 個 select 監聽器（僅於使用者實際點擊不同分頁時觸發）
        tabs_select_deps = [
            d for d in deps
            for t in d.get("targets", [])
            if isinstance(t, (list, tuple)) and len(t) > 1 and t[0] == ai_tabs_id and t[1] == "select"
        ]
        self.assertEqual(len(tabs_select_deps), 1)

        # AI 學習助教底下三個 TabItem（qa / notes / review）均不可綁定 tabitem.select，以徹底杜絕首次掛載自動觸發 RPC
        ai_tabitem_ids = {
            c["id"] for c in comps.values()
            if c.get("type") == "tabitem" and c.get("props", {}).get("id") in ("qa", "notes", "review")
        }
        self.assertEqual(len(ai_tabitem_ids), 3)
        tabitem_select_deps = [
            d for d in deps
            for t in d.get("targets", [])
            if isinstance(t, (list, tuple)) and len(t) > 1 and t[0] in ai_tabitem_ids and t[1] == "select"
        ]
        self.assertEqual(len(tabitem_select_deps), 0)


if __name__ == "__main__":
    unittest.main()
