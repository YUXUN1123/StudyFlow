"""StudyFlow P1：多選題完整作答與自動批改自動化測試（涵蓋 10 項必測情境，全離線零 LLM 呼叫）。"""

import tempfile
import unittest

from src.data.ai_grading_service import AIGradingService
from src.data.user_storage_context import build_user_practice_stack


def _sample_multi_q():
    return {
        "question_ref": "ai_set_ms1::q_ms_1",
        "question_type": "多選題",
        "subject": "統計學",
        "stem": "下列關於常態分配的敘述，哪些正確？（複選）",
        "options": [
            "(A) 圖形對稱於平均數",
            "(B) 變異數可以為負數",
            "(C) 總面積等於 1",
            "(D) 僅適用於離散隨機變數",
        ],
        "correct_answer": ["A", "C"],
        "explanation": "常態分配為連續機率分配，對稱於平均數且總面積為 1，變異數必大於等於 0。",
    }


class TestMultiSelectPractice(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.grader = AIGradingService()
        self.q = _sample_multi_q()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_all_correct(self):
        res = self.grader.grade_answer(self.q, ["(A) 圖形對稱於平均數", "(C) 總面積等於 1"])
        self.assertTrue(res["is_correct"])
        self.assertEqual(res["score"], res["max_score"])
        self.assertEqual(res["grading_method"], "deterministic_multi_select")
        self.assertIn("完全正確", res["feedback"])
        self.assertIn("解析：", res["feedback"])

    def test_02_missed_correct_option_gets_zero(self):
        res = self.grader.grade_answer(self.q, ["A"])
        self.assertFalse(res["is_correct"])
        self.assertEqual(res["score"], 0.0)
        self.assertTrue(any("漏選" in r and "C" in r for r in res["error_reasons"]))
        self.assertIn("全對才得分", res["feedback"])

    def test_03_wrong_extra_option_picked(self):
        res = self.grader.grade_answer(self.q, ["A", "B", "C"])
        self.assertFalse(res["is_correct"])
        self.assertEqual(res["score"], 0.0)
        self.assertTrue(any("錯誤選項" in r and "B" in r for r in res["error_reasons"]))

    def test_04_both_missed_and_wrong_option(self):
        res = self.grader.grade_answer(self.q, ["A", "B"])
        self.assertFalse(res["is_correct"])
        self.assertEqual(res["score"], 0.0)
        joined = " ".join(res["error_reasons"])
        self.assertIn("漏選", joined)
        self.assertIn("C", joined)
        self.assertIn("B", joined)

    def test_05_different_order_same_set_is_correct(self):
        res = self.grader.grade_answer(self.q, ["C", "A"])
        self.assertTrue(res["is_correct"])
        self.assertEqual(res["score"], res["max_score"])

    def test_06_blank_submission(self):
        res = self.grader.grade_answer(self.q, [])
        self.assertFalse(res["is_correct"])
        self.assertEqual(res["score"], 0.0)
        self.assertIn("未選擇任何選項", res["feedback"])

    def test_07_single_choice_and_true_false_regression(self):
        q_mcq = {
            "question_ref": "ai_set_r::q1",
            "question_type": "選擇題",
            "options": ["(A) 0.2", "(B) 0.5", "(C) 0.8"],
            "correct_answer": "A",
            "explanation": "P(A∩B)=0.2",
        }
        r_mcq = self.grader.grade_answer(q_mcq, "A")
        self.assertTrue(r_mcq["is_correct"])
        self.assertEqual(r_mcq["grading_method"], "deterministic_mcq")

        q_tf = {
            "question_ref": "ai_set_r::q2",
            "question_type": "是非題",
            "correct_answer": False,
            "explanation": "變異數不可為負。",
        }
        r_tf = self.grader.grade_answer(q_tf, "False")
        self.assertTrue(r_tf["is_correct"])
        self.assertEqual(r_tf["grading_method"], "deterministic_tf")

    def test_08_wrong_book_integration_and_user_isolation(self):
        ident_a = {"is_authenticated": True, "user_id": "usr-ms-a"}
        ident_b = {"is_authenticated": True, "user_id": "usr-ms-b"}
        stack_a = build_user_practice_stack(ident_a, base_data_dir=self.tmpdir.name)
        stack_b = build_user_practice_stack(ident_b, base_data_dir=self.tmpdir.name)

        res = self.grader.grade_answer(self.q, ["A", "B"])
        self.assertFalse(res["is_correct"])

        stack_a["wrong_service"].record_wrong_question(
            exam_id="ai_set_ms1",
            question_id="q_ms_1",
            subject="統計學",
            question_data=self.q,
            last_user_answer=["A", "B"],
            correct_answer="A、C",
            error_reasons=res["error_reasons"],
            mistake_reason="；".join(res["error_reasons"]),
        )
        wrongs_a = stack_a["wrong_service"].list_wrong_questions(subject="統計學")
        wrongs_b = stack_b["wrong_service"].list_wrong_questions(subject="統計學")
        self.assertEqual(len(wrongs_a), 1)
        self.assertEqual(len(wrongs_b), 0)

    def test_09_e2e_build_save_submit_list_and_string_formats(self):
        from src.data.ai_practice_models import build_ai_practice_question, build_grading_rubric

        ident = {"is_authenticated": True, "user_id": "usr-ms-e2e-1"}
        stack = build_user_practice_stack(ident, base_data_dir=self.tmpdir.name)
        ps = stack["practice_service"]
        repo = ps._get_ai_practice_repository()

        formats = [
            ("q_list", ["A", "B"]),
            ("q_comma", "A,B"),
            ("q_zh_comma", "A、B"),
            ("q_compact", "AB"),
        ]
        built_qs = []
        for idx, (qid, ans_val) in enumerate(formats, 1):
            q = build_ai_practice_question({
                "ai_question_id": qid,
                "set_id": "set-ms-e2e",
                "question_ref": f"ai_set_set-ms-e2e::{qid}",
                "index": idx,
                "subject": "統計學",
                "question_type": "多選題",
                "difficulty": "中等",
                "stem": f"多選格式測試 {qid}",
                "options": ["A. 選項一", "B. 選項二", "C. 選項三"],
                "correct_answer": ans_val,
                "answer_format": "multi_select",
                "explanation": "A 與 B 皆正確。",
                "grading_rubric": build_grading_rubric({}),
                "concepts": ["機率公理"],
                "material_citations": [
                    {
                        "material_id": "mat-stat-1",
                        "material_title": "統計學講義.pdf",
                        "file_type": "pdf",
                        "page": 1,
                        "section_index": 0,
                        "section_info": "第 1 頁",
                        "excerpt": "機率公理",
                    }
                ],
            })
            # 確保 list 不會被序列化成 "['A', 'B']"
            self.assertNotIn("['", q["correct_answer"])
            built_qs.append(q)

        repo.save_set({
            "schema_version": 1,
            "set_meta": {
                "set_id": "set-ms-e2e",
                "title": "多選端到端測試",
                "subject": "統計學",
                "workspace_id": None,
                "created_at": "2026-12-19T00:00:00Z",
                "updated_at": "2026-12-19T00:00:00Z",
                "status": "active",
            },
            "questions": built_qs,
        })

        for qid, _ in formats:
            out_ok = ps.submit_ai_answer("set-ms-e2e", qid, ["B", "A"], submission_id=f"ok-{qid}")
            self.assertEqual(out_ok["grading_result"]["status"], "graded")
            self.assertTrue(out_ok["grading_result"]["is_correct"])
            self.assertIsNone(out_ok["wrong_question"])

        # 不完整答案 -> 判錯、含解析並進入錯題本
        out_inc = ps.submit_ai_answer("set-ms-e2e", "q_list", ["A"], submission_id="inc-q_list")
        self.assertEqual(out_inc["grading_result"]["status"], "graded")
        self.assertFalse(out_inc["grading_result"]["is_correct"])
        self.assertIn("漏選", out_inc["grading_result"]["feedback"])
        self.assertIn("A 與 B 皆正確", out_inc["grading_result"]["feedback"])
        self.assertIsNotNone(out_inc["wrong_question"])

    def test_10_e2e_needs_review_fallback_zero_wrong_book_pollution(self):
        from src.data.ai_practice_models import build_ai_practice_question, build_grading_rubric

        ident = {"is_authenticated": True, "user_id": "usr-ms-e2e-nr"}
        stack = build_user_practice_stack(ident, base_data_dir=self.tmpdir.name)
        ps = stack["practice_service"]
        ws = stack["wrong_service"]
        repo = ps._get_ai_practice_repository()

        cit = [
            {
                "material_id": "mat-stat-1",
                "material_title": "統計學講義.pdf",
                "file_type": "pdf",
                "page": 1,
                "section_index": 0,
                "section_info": "第 1 頁",
                "excerpt": "機率公理",
            }
        ]
        # 1. 缺少標準答案直接評分 -> 安全降級 needs_review（不拋出 AttributeError）
        q_no_ans = build_ai_practice_question({
            "ai_question_id": "q_no_ans",
            "set_id": "set-ms-nr",
            "question_ref": "ai_set_set-ms-nr::q_no_ans",
            "index": 1,
            "subject": "統計學",
            "question_type": "多選題",
            "stem": "缺標準答案多選題",
            "options": ["A. 選項一", "B. 選項二"],
            "correct_answer": "",
            "answer_format": "multi_select",
            "explanation": "解析",
            "grading_rubric": build_grading_rubric({}),
            "concepts": ["機率公理"],
            "material_citations": cit,
        })
        r_direct = self.grader.grade_answer(q_no_ans, ["A"])
        self.assertEqual(r_direct["status"], "needs_review")
        self.assertIsNone(r_direct["is_correct"])
        self.assertFalse(r_direct["eligible_for_wrong_book"])

        # 2. 無法解析的標準答案 & 選項不完整經 save_set -> submit_ai_answer -> needs_review 且零污染錯題本
        q_unparseable = build_ai_practice_question({
            "ai_question_id": "q_unparseable",
            "set_id": "set-ms-nr",
            "question_ref": "ai_set_set-ms-nr::q_unparseable",
            "index": 1,
            "subject": "統計學",
            "question_type": "多選題",
            "stem": "無法解析標準答案多選題",
            "options": ["A. 選項一", "B. 選項二"],
            "correct_answer": "???",
            "answer_format": "multi_select",
            "explanation": "解析",
            "grading_rubric": build_grading_rubric({}),
            "concepts": ["機率公理"],
            "material_citations": cit,
        })
        q_bad_opts = build_ai_practice_question({
            "ai_question_id": "q_bad_opts",
            "set_id": "set-ms-nr",
            "question_ref": "ai_set_set-ms-nr::q_bad_opts",
            "index": 2,
            "subject": "統計學",
            "question_type": "多選題",
            "stem": "選項不完整多選題",
            "options": ["A. 唯一選項"],
            "correct_answer": ["A"],
            "answer_format": "multi_select",
            "explanation": "解析",
            "grading_rubric": build_grading_rubric({}),
            "concepts": ["機率公理"],
            "material_citations": cit,
        })
        repo.save_set({
            "schema_version": 1,
            "set_meta": {
                "set_id": "set-ms-nr",
                "title": "多選降級測試",
                "subject": "統計學",
                "workspace_id": None,
                "created_at": "2026-12-19T00:00:00Z",
                "updated_at": "2026-12-19T00:00:00Z",
                "status": "active",
            },
            "questions": [q_unparseable, q_bad_opts],
        })

        r_unp = ps.submit_ai_answer("set-ms-nr", "q_unparseable", ["A"], submission_id="nr-1")
        r_bad_opts = ps.submit_ai_answer("set-ms-nr", "q_bad_opts", ["A"], submission_id="nr-2")
        for r in (r_unp, r_bad_opts):
            self.assertEqual(r["grading_result"]["status"], "needs_review")
            self.assertIsNone(r["grading_result"]["is_correct"])
            self.assertFalse(r["grading_result"]["eligible_for_wrong_book"])
            self.assertIsNone(r["wrong_question"])

        self.assertEqual(len(ws.list_wrong_questions(subject="統計學")), 0)


if __name__ == "__main__":
    unittest.main()
