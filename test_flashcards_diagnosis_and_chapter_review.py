"""StudyFlow P3：快速複習卡與個人弱點診斷及 ChapterReview 整合測試。"""

import os
import tempfile
import unittest
from typing import Any, Dict

from src.data.flashcard_service import FlashcardService


class _FakeDiagnosisService:
    def __init__(self, report: Dict[str, Any]):
        self._report = report

    def diagnose(self, **kwargs) -> Dict[str, Any]:
        return self._report


def _user_ident(uid: str) -> Dict[str, Any]:
    return {
        "is_authenticated": True,
        "user_id": uid,
        "guest_session_id": None,
        "email": f"{uid}@example.com",
        "name": uid,
    }


def _sample_chapter_review_bundle() -> Dict[str, Any]:
    return {
        "review": {
            "review_id": "rev-stat-ch3",
            "subject_name": "統計學",
            "chapter_name": "第三章 條件機率",
            "title": "條件機率與貝氏定理複習",
        },
        "content": {
            "core_concepts": [
                {
                    "title": "條件機率",
                    "definition": "在事件 B 已知發生的前提下，事件 A 發生的機率 P(A|B) = P(A∩B)/P(B)。",
                    "sources": [
                        {"material_id": "mat-1", "material_title": "統計學講義.pdf", "page": 12}
                    ],
                }
            ],
            "important_formulas_and_calculations": [
                {
                    "name": "貝氏定理",
                    "formula": "P(A|B) = P(B|A)P(A) / P(B)",
                    "when_to_use": "已知事後觀察結果 B，反推原因事件 A 的機率時使用。",
                    "sources": [
                        {"material_id": "mat-1", "material_title": "統計學講義.pdf", "page": 18}
                    ],
                }
            ],
            "common_misconceptions": [
                {
                    "title": "互斥與獨立的區別",
                    "clarification": "互斥事件代表交集為空（P(A∩B)=0），而獨立事件代表 P(A∩B)=P(A)P(B)，兩者不可混為一談。",
                    "sources": [
                        {"material_id": "mat-1", "material_title": "統計學講義.pdf", "page": 15}
                    ],
                }
            ],
        },
    }


class TestFlashcardsDiagnosisAndChapterReview(unittest.TestCase):
    def test_01_02_08_09_diagnosis_cards_dedup_and_user_modified_protection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ident_a = _user_ident("user-p3-a")
            fake_diag = _FakeDiagnosisService({
                "priority_review_items": [
                    {
                        "item_key": "concept::統計學::貝氏定理",
                        "subject": "統計學",
                        "chapter": "第三章 條件機率",
                        "concept": "貝氏定理",
                        "wrong_count": 3,
                        "accuracy_rate": 0.4,
                        "dominant_error_type_label": "公式或定義不熟悉",
                        "wrong_ids": ["w-1"],
                    }
                ],
                "repeated_weaknesses": [],
                "concept_performance": [],
                "chapter_performance": [],
                "evidence_store": {
                    "wrongs_by_id": {
                        "w-1": {"ai_explanation": "分母須包含所有互斥分割事件的總機率。"}
                    }
                },
            })

            # 1 & 2. 從弱點診斷取得弱點概念並建立卡片
            res1 = FlashcardService.generate_from_diagnosis(
                ident_a,
                diagnosis_service=fake_diag,
                base_data_dir=tmpdir,
            )
            self.assertTrue(res1["success"])
            self.assertEqual(res1["added_count"], 1)
            cards = FlashcardService.list_cards(ident_a, base_data_dir=tmpdir)
            self.assertEqual(len(cards), 1)
            c = cards[0]
            self.assertIn("貝氏定理", c["question"])
            self.assertIn("分母須包含所有互斥分割事件", c["answer"])
            self.assertEqual(c["subject"], "統計學")
            self.assertEqual(c["chapter"], "第三章 條件機率")
            self.assertEqual(c["source_type"], "diagnosis")
            self.assertTrue(c["created_at"])

            # 8. 重複產生不應造成重複卡片
            res2 = FlashcardService.generate_from_diagnosis(
                ident_a,
                diagnosis_service=fake_diag,
                base_data_dir=tmpdir,
            )
            self.assertTrue(res2["success"])
            self.assertEqual(len(FlashcardService.list_cards(ident_a, base_data_dir=tmpdir)), 1)

            # 9. 手動修改卡片後重新產生，絕不覆蓋手動修改的卡片
            card_id = FlashcardService.list_cards(ident_a, base_data_dir=tmpdir)[0]["card_id"]
            FlashcardService.update_card(
                ident_a,
                card_id,
                question="我的自訂貝氏定理問題",
                answer="我的自訂筆記答案",
                base_data_dir=tmpdir,
            )
            res3 = FlashcardService.generate_from_diagnosis(
                ident_a,
                diagnosis_service=fake_diag,
                base_data_dir=tmpdir,
            )
            self.assertEqual(res3["protected_user_modified_count"], 1)
            cards_after = FlashcardService.list_cards(ident_a, base_data_dir=tmpdir)
            self.assertEqual(len(cards_after), 1)
            self.assertEqual(cards_after[0]["question"], "我的自訂貝氏定理問題")
            self.assertTrue(cards_after[0]["user_modified"])

    def test_03_empty_diagnosis_returns_honest_empty_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ident = _user_ident("user-p3-empty")
            empty_diag = _FakeDiagnosisService({
                "priority_review_items": [],
                "repeated_weaknesses": [],
                "concept_performance": [],
                "chapter_performance": [],
                "evidence_store": {},
            })
            res = FlashcardService.generate_from_diagnosis(
                ident,
                diagnosis_service=empty_diag,
                base_data_dir=tmpdir,
            )
            self.assertFalse(res["success"])
            self.assertTrue(res["empty"])
            self.assertIn("尚無學習診斷弱點資料", res["error"])
            self.assertEqual(len(FlashcardService.list_cards(ident, base_data_dir=tmpdir)), 0)

    def test_04_multi_user_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ident_a = _user_ident("user-iso-a")
            ident_b = _user_ident("user-iso-b")
            fake_diag = _FakeDiagnosisService({
                "priority_review_items": [
                    {
                        "item_key": "concept::微積分::連鎖律",
                        "subject": "微積分",
                        "chapter": "第二章 微分",
                        "concept": "連鎖律",
                        "wrong_count": 2,
                        "accuracy_rate": 0.5,
                        "dominant_error_type_label": "計算錯誤",
                    }
                ],
                "evidence_store": {},
            })
            FlashcardService.generate_from_diagnosis(ident_a, diagnosis_service=fake_diag, base_data_dir=tmpdir)
            self.assertEqual(len(FlashcardService.list_cards(ident_a, base_data_dir=tmpdir)), 1)
            self.assertEqual(len(FlashcardService.list_cards(ident_b, base_data_dir=tmpdir)), 0)

    def test_05_06_07_08_09_chapter_review_extract_preview_edit_save_and_protect(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ident = _user_ident("user-cr-1")
            bundle = _sample_chapter_review_bundle()

            # 5 & 6. 萃取核心觀念、公式與易混淆觀念，並保留教材名稱與真實 PDF 頁碼
            cands = FlashcardService.extract_candidates_from_chapter_review(bundle)
            self.assertEqual(len(cands), 3)
            self.assertIn("統計學講義.pdf p.12", cands[0]["source_label"])
            self.assertIn("統計學講義.pdf p.18", cands[1]["source_label"])
            self.assertIn("統計學講義.pdf p.15", cands[2]["source_label"])

            # 7. 模擬使用者預覽並編輯第一張草稿後保存
            cands[0]["question"] = "【預覽修改】什麼是條件機率？"
            res = FlashcardService.save_chapter_review_cards(
                ident,
                "rev-stat-ch3",
                cands,
                base_data_dir=tmpdir,
            )
            self.assertTrue(res["success"])
            self.assertEqual(res["added_count"], 3)

            saved = FlashcardService.list_cards(ident, base_data_dir=tmpdir)
            self.assertEqual(len(saved), 3)
            self.assertTrue(any(c["question"] == "【預覽修改】什麼是條件機率？" for c in saved))

            # 8. 重複保存不會產生重複卡片
            FlashcardService.save_chapter_review_cards(ident, "rev-stat-ch3", cands, base_data_dir=tmpdir)
            self.assertEqual(len(FlashcardService.list_cards(ident, base_data_dir=tmpdir)), 3)

            # 9. 手動修改其中一張卡片後，再次從 ChapterReview 保存不會覆蓋
            current_cards = FlashcardService.list_cards(ident, base_data_dir=tmpdir)
            target_id = current_cards[0]["card_id"]
            FlashcardService.update_card(ident, target_id, answer="手動補充的記憶口訣", base_data_dir=tmpdir)
            res_again = FlashcardService.save_chapter_review_cards(ident, "rev-stat-ch3", cands, base_data_dir=tmpdir)
            self.assertEqual(res_again["protected_user_modified_count"], 1)
            final_cards = FlashcardService.list_cards(ident, base_data_dir=tmpdir)
            self.assertEqual(len(final_cards), 3)
            self.assertTrue(any(c["answer"] == "手動補充的記憶口訣" and c["user_modified"] for c in final_cards))


if __name__ == "__main__":
    unittest.main()
