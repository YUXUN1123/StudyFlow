"""StudyFlow 快速複習卡（Flashcards）自動化測試（涵蓋生成、翻面、CRUD、篩選、複習紀錄、手動保護與身分隔離）。"""

import json
import os
import tempfile
import unittest

from unittest.mock import patch

from src.data.flashcard_service import FlashcardService
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.user_storage_context import UserStorageContext, build_user_practice_stack
from src.ui.pages.flashcards_panel import _render_card_stage_html


class _FakeLLMClient:
    def __init__(self, cards_payload):
        self._payload = cards_payload

    def generate_text(self, prompt: str, ai_source: str = "platform"):
        return {"text": json.dumps(self._payload, ensure_ascii=False)}


class TestFlashcards(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-flash-a"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-flash-b"}
        self.guest_1 = {"is_authenticated": False, "guest_session_id": "guest-flash-001"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_crud_flip_render_and_review_tracking(self):
        c1 = FlashcardService.create_card(
            self.user_a,
            question="什麼是邊際成本？",
            answer="每多生產一單位產品所增加的總成本。",
            subject="經濟學",
            chapter="第四章 成本分析",
            base_data_dir=self.tmpdir.name,
        )
        self.assertTrue(c1["user_modified"])
        self.assertEqual(c1["review_status"], "new")
        self.assertEqual(c1["review_count"], 0)

        # 驗證翻面 HTML：正面只顯問題、反面顯答案
        front_html = _render_card_stage_html([c1], 0, flipped=False)
        self.assertIn("正面 — 問題", front_html)
        self.assertIn("什麼是邊際成本？", front_html)
        self.assertNotIn("每多生產一單位產品所增加的總成本。", front_html)

        back_html = _render_card_stage_html([c1], 0, flipped=True)
        self.assertIn("反面 — 參考答案", back_html)
        self.assertIn("每多生產一單位產品所增加的總成本。", back_html)

        # 編輯與複習紀錄
        updated = FlashcardService.update_card(
            self.user_a,
            c1["card_id"],
            answer="增加一單位產量所導致的總成本變動量（ΔTC / ΔQ）。",
            base_data_dir=self.tmpdir.name,
        )
        self.assertIn("ΔTC / ΔQ", updated["answer"])
        self.assertTrue(updated["user_modified"])

        rev = FlashcardService.record_review(
            self.user_a, c1["card_id"], "mastered", base_data_dir=self.tmpdir.name
        )
        self.assertEqual(rev["review_status"], "mastered")
        self.assertEqual(rev["review_count"], 1)
        self.assertIsNotNone(rev["last_reviewed_at"])

        # 刪除
        self.assertTrue(
            FlashcardService.delete_card(self.user_a, c1["card_id"], base_data_dir=self.tmpdir.name)
        )
        self.assertEqual(FlashcardService.list_cards(self.user_a, base_data_dir=self.tmpdir.name), [])

    def test_02_subject_and_chapter_filtering(self):
        FlashcardService.create_card(
            self.user_a, question="Q1", answer="A1", subject="統計學", chapter="Ch1", base_data_dir=self.tmpdir.name
        )
        FlashcardService.create_card(
            self.user_a, question="Q2", answer="A2", subject="統計學", chapter="Ch2", base_data_dir=self.tmpdir.name
        )
        FlashcardService.create_card(
            self.user_a, question="Q3", answer="A3", subject="微積分", chapter="Ch1", base_data_dir=self.tmpdir.name
        )

        opts = FlashcardService.list_filter_options(self.user_a, base_data_dir=self.tmpdir.name)
        self.assertEqual(opts["subjects"], ["微積分", "統計學"])

        stat_cards = FlashcardService.list_cards(self.user_a, subject="統計學", base_data_dir=self.tmpdir.name)
        self.assertEqual(len(stat_cards), 2)

        ch2_cards = FlashcardService.list_cards(
            self.user_a, subject="統計學", chapter="Ch2", base_data_dir=self.tmpdir.name
        )
        self.assertEqual(len(ch2_cards), 1)
        self.assertEqual(ch2_cards[0]["question"], "Q2")

    def test_03_generate_from_study_note_and_protect_user_modified_cards(self):
        note_id = "note-fc-001"
        sample_bundle = {
            "note": {
                "note_id": note_id,
                "title": "貝氏定理重點整理",
                "subject_name": "統計學",
                "chapter": "第三章 條件機率",
            },
            "content": {
                "summary": "貝氏定理：透過條件機率更新先驗信念。",
                "sections": [
                    {
                        "heading": "條件機率公式",
                        "content": "P(A|B) = P(A ∩ B) / P(B)，其中 P(B) > 0。",
                    }
                ],
            },
        }

        fake_llm = _FakeLLMClient(
            [
                {"question": "貝氏定理公式為何？", "answer": "P(A|B) = P(B|A)P(A)/P(B)", "chapter": "第三章 條件機率"},
                {"question": "條件機率分母限制？", "answer": "P(B) 必須大於 0", "chapter": "第三章 條件機率"},
            ]
        )
        with patch.object(JsonStudyNoteRepository, "load_note", return_value=sample_bundle):
            res1 = FlashcardService.generate_from_study_note(
                self.user_a, note_id, count=2, llm_client=fake_llm, base_data_dir=self.tmpdir.name
            )
        self.assertTrue(res1["success"])
        self.assertEqual(res1["added_count"], 2)

        # 使用者手動修改其中第 1 張卡片
        cards_before = FlashcardService.list_cards(self.user_a, base_data_dir=self.tmpdir.name)
        target_card = next(c for c in cards_before if c["dedup_key"] == f"note::{note_id}::0")
        FlashcardService.update_card(
            self.user_a,
            target_card["card_id"],
            answer="我自己的客製化筆記答案（不可被 AI 覆蓋）",
            base_data_dir=self.tmpdir.name,
        )

        # AI 再次從同一份 StudyNote 重新生成
        fake_llm_v2 = _FakeLLMClient(
            [
                {"question": "新 AI 覆蓋題 0", "answer": "不該覆蓋手動卡", "chapter": "第三章 條件機率"},
                {"question": "新 AI 更新題 1", "answer": "更新後的未修改 AI 卡", "chapter": "第三章 條件機率"},
            ]
        )
        with patch.object(JsonStudyNoteRepository, "load_note", return_value=sample_bundle):
            res2 = FlashcardService.generate_from_study_note(
                self.user_a, note_id, count=2, llm_client=fake_llm_v2, base_data_dir=self.tmpdir.name
            )
        self.assertTrue(res2["success"])
        self.assertEqual(res2["protected_user_modified_count"], 1)

        cards_after = FlashcardService.list_cards(self.user_a, base_data_dir=self.tmpdir.name)
        answers = [c["answer"] for c in cards_after]
        self.assertIn("我自己的客製化筆記答案（不可被 AI 覆蓋）", answers)
        self.assertNotIn("不該覆蓋手動卡", answers)
        self.assertIn("更新後的未修改 AI 卡", answers)

    def test_04_generate_from_wrong_questions(self):
        stack = build_user_practice_stack(self.user_a, base_data_dir=self.tmpdir.name)
        wq = stack["wrong_service"]
        wq.record_wrong_question(
            exam_id="ex-1",
            question_id="q-1",
            subject="統計學",
            topic="獨立事件",
            question_data={"stem": "計算兩獨立事件同時發生的機率。"},
            correct_answer="P(A) × P(B)",
            mistake_reason="誤用加法規則",
        )
        res = FlashcardService.generate_from_wrong_questions_and_diagnosis(
            self.user_a, subject="統計學", base_data_dir=self.tmpdir.name
        )
        self.assertTrue(res["success"])
        self.assertEqual(res["added_count"], 1)
        cards = FlashcardService.list_cards(self.user_a, base_data_dir=self.tmpdir.name)
        self.assertIn("錯題強化", cards[0]["question"])
        self.assertIn("P(A) × P(B)", cards[0]["answer"])

    def test_05_strict_user_and_guest_isolation(self):
        FlashcardService.create_card(
            self.user_a, question="User A Secret", answer="Ans A", subject="統計學", base_data_dir=self.tmpdir.name
        )
        FlashcardService.create_card(
            self.guest_1, question="Guest Secret", answer="Ans G", subject="微積分", base_data_dir=self.tmpdir.name
        )

        # User B 看不到 User A 或 Guest 的卡片
        self.assertEqual(FlashcardService.list_cards(self.user_b, base_data_dir=self.tmpdir.name), [])
        # Guest 看不到 User A 的卡片
        g_cards = FlashcardService.list_cards(self.guest_1, base_data_dir=self.tmpdir.name)
        self.assertEqual(len(g_cards), 1)
        self.assertEqual(g_cards[0]["question"], "Guest Secret")
        # 無效身分安全回傳空清單且拒絕寫入
        self.assertEqual(FlashcardService.list_cards(None, base_data_dir=self.tmpdir.name), [])
        with self.assertRaises(ValueError):
            FlashcardService.create_card(None, question="X", answer="Y", base_data_dir=self.tmpdir.name)


if __name__ == "__main__":
    unittest.main()
