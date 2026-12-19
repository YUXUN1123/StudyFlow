"""StudyFlow P2：申論題獨立題型與 AI 評分測試。"""

import os
import tempfile
import unittest
from typing import Any, Dict, Optional

from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_models import (
    VALID_AI_QUESTION_TYPES,
    VALID_ANSWER_FORMATS,
    VALID_GRADING_METHODS,
    build_ai_practice_question,
    build_grading_rubric,
    validate_ai_grading_result,
    validate_ai_practice_question,
)
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_question_generator_service import AIQuestionGeneratorService
from src.data.llm_client import LLMJsonParseError
from src.data.practice_service import PracticeService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.practice import PracticeController, render_ai_grading_feedback_html


class _FakeLLMClient:
    def __init__(self, response: Any = None, exc: Optional[Exception] = None):
        self._response = response
        self._exc = exc
        self.calls = 0

    def resolve_runtime_config(self, **kwargs) -> Dict[str, Any]:
        return {
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "has_key": True,
        }

    def generate_json(self, prompt: str, **kwargs) -> Any:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return self._response


def _make_essay_question(
    *,
    set_id: str = "set-essay-1",
    qid: str = "q-essay-1",
    max_score: float = 100.0,
    passing_score: float = 60.0,
) -> Dict[str, Any]:
    return build_ai_practice_question({
        "ai_question_id": qid,
        "set_id": set_id,
        "question_ref": f"ai_set_{set_id}::{qid}",
        "index": 1,
        "subject": "經濟學",
        "question_type": "申論題",
        "difficulty": "進階",
        "stem": "請申論市場失靈的成因，並以資訊不對稱與外部性為例說明政府介入的合理性與限制。",
        "options": [],
        "correct_answer": "市場失靈指自由市場無法達成柏拉圖最適配置，常見成因包含外部性、公共財、自然獨占與資訊不對稱；政府可透過庇古稅、補貼或揭露規範介入，但須防範政府失靈。",
        "answer_format": "essay",
        "explanation": "完整申論應涵蓋市場失靈定義、外部性與資訊不對稱機制、政策工具及政府失靈風險。",
        "grading_rubric": build_grading_rubric({
            "key_points": ["市場失靈定義", "外部性與社會成本差異", "資訊不對稱（逆向選擇／道德風險）", "政府介入工具與限制"],
            "common_mistakes": ["混淆外部性與內部成本", "未討論政府失靈"],
            "criteria": [
                {"name": "核心觀念正確性", "max_score": 30.0, "description": "市場失靈與效率定義正確"},
                {"name": "論述完整性", "max_score": 25.0, "description": "同時涵蓋外部性、資訊不對稱與政府介入"},
                {"name": "邏輯與推理", "max_score": 25.0, "description": "因果推導清晰連貫"},
                {"name": "關鍵概念涵蓋程度", "max_score": 20.0, "description": "涵蓋關鍵術語與具體政策舉例"},
            ],
            "max_score": max_score,
            "passing_score": passing_score,
            "answer_requirements": "請分段作答並舉出具體政策工具。",
        }),
        "concepts": ["市場失靈", "外部性", "資訊不對稱"],
        "material_citations": [
            {
                "material_id": "mat-econ-1",
                "material_title": "個體經濟學講義",
                "file_type": "pdf",
                "page": 12,
                "section_index": 0,
                "section_info": "第 12 頁",
                "excerpt": "市場失靈與政府介入",
            }
        ],
    })


class TestEssayPractice(unittest.TestCase):
    def test_01_essay_model_and_generator_normalization(self):
        self.assertIn("申論題", VALID_AI_QUESTION_TYPES)
        self.assertIn("essay", VALID_ANSWER_FORMATS)
        self.assertIn("essay_llm", VALID_GRADING_METHODS)

        q = _make_essay_question()
        errs = validate_ai_practice_question(q)
        self.assertEqual(errs, [], errs)
        self.assertEqual(q["question_type"], "申論題")
        self.assertEqual(q["answer_format"], "essay")
        self.assertEqual(len(q["grading_rubric"]["criteria"]), 4)

        # Normalize raw essay question without explicit criteria -> gets 4 default criteria
        norm_q, _ = AIQuestionGeneratorService._normalize_candidate_question(
            {
                "question_type": "申論題",
                "difficulty": "進階",
                "stem": "請論述中央銀行貨幣政策傳導機制。",
                "correct_answer": "包含利率管道、信用管道與匯率管道。",
                "explanation": "需說明各管道如何影響總合需求。",
                "grading_rubric": {"key_points": ["利率管道", "信用管道"]},
                "concepts": ["貨幣政策"],
                "material_citations": [],
            },
            set_id="set-norm",
            index=1,
            subject="總體經濟學",
            workspace_id=None,
            style_ref={},
            chunk_lookup={},
        )
        self.assertEqual(norm_q["answer_format"], "essay")
        self.assertEqual(len(norm_q["grading_rubric"]["criteria"]), 4)
        self.assertEqual(norm_q["grading_rubric"]["max_score"], 100.0)
        self.assertEqual(norm_q["grading_rubric"]["passing_score"], 60.0)

    def test_02_long_form_ui_and_no_answer_leak_before_submit(self):
        q = _make_essay_question()
        ctrl = PracticeController()
        session = ctrl._build_ai_session(ai_set_id="set-essay-1", questions=[q], workspace_id=None)
        # Mock slot question resolution
        ctrl._resolve_slot_question = lambda slot, session=None: q
        view = ctrl.render_current_state(session, mode_label="AI 個人化練習")

        self.assertEqual(view["text_lines"], 10)
        self.assertIn("申論題", view["text_label"])
        self.assertFalse(view["is_mcq_or_tf"])
        self.assertFalse(view["is_multi_select"])
        # Ensure correct_answer and rubric are NOT leaked in question_html before submission
        self.assertNotIn("柏拉圖最適配置", view["question_html"])
        self.assertNotIn("庇古稅", view["question_html"])

    def test_03_and_04_ai_essay_grading_success_and_rubric_scores(self):
        q = _make_essay_question()
        fake_llm = _FakeLLMClient(response={
            "verdict": "correct",
            "confidence": "high",
            "score": 86.0,
            "feedback": "整體論述架構清晰，能正確區分外部性與資訊不對稱並提出政策工具。",
            "strengths": ["準確定義市場失靈", "能舉出庇古稅與資訊揭露規範"],
            "missing_key_points": [],
            "error_reasons": [],
            "improvement_suggestions": ["可進一步補充政府失靈的具體案例"],
            "grading_details": [
                {"criterion": "核心觀念正確性", "score": 27.0, "max_score": 30.0, "met": True, "comment": "定義正確"},
                {"criterion": "論述完整性", "score": 21.0, "max_score": 25.0, "met": True, "comment": "涵蓋主要面向"},
                {"criterion": "邏輯與推理", "score": 21.0, "max_score": 25.0, "met": True, "comment": "推導連貫"},
                {"criterion": "關鍵概念涵蓋程度", "score": 17.0, "max_score": 20.0, "met": True, "comment": "舉例具體"},
            ],
            "review_reason": "",
        })
        grader = AIGradingService(llm_client=fake_llm)
        long_answer = "市場失靈是指自由市場機制無法達成資源最有效率的配置。首先，外部性會造成私人成本與社會成本背離，政府可課徵庇古稅修正；其次，資訊不對稱會導致逆向選擇與道德風險，政府可要求資訊揭露。然而政府介入亦可能產生資訊不足與尋租等政府失靈問題。"
        res = grader.grade_answer(q, long_answer)

        self.assertEqual(res["status"], "graded")
        self.assertTrue(res["is_correct"])
        self.assertEqual(res["grading_method"], "essay_llm")
        self.assertEqual(res["score"], 86.0)
        self.assertEqual(len(res["grading_details"]), 4)
        self.assertEqual(res["grading_details"][0]["score"], 27.0)
        self.assertEqual(res["grading_details"][0]["max_score"], 30.0)
        self.assertAlmostEqual(res["grading_details"][0]["score_ratio"], 0.9, places=2)
        self.assertIn("準確定義市場失靈", res["strengths"])
        self.assertIn("可進一步補充政府失靈的具體案例", res["improvement_suggestions"])
        self.assertTrue(validate_ai_grading_result(res)["valid"])

        # Criterion score exceeding criterion max_score -> degraded to needs_review
        bad_crit_llm = _FakeLLMClient(response={
            "verdict": "correct",
            "confidence": "high",
            "score": 90.0,
            "feedback": "ok",
            "grading_details": [
                {"criterion": "核心觀念正確性", "score": 45.0, "max_score": 30.0, "met": True, "comment": "爆分"},
            ],
        })
        bad_res = AIGradingService(llm_client=bad_crit_llm).grade_answer(q, long_answer)
        self.assertEqual(bad_res["status"], "needs_review")
        self.assertIsNone(bad_res["is_correct"])

    def test_05_missing_points_and_misconceptions_feedback_html(self):
        q = _make_essay_question()
        fake_llm = _FakeLLMClient(response={
            "verdict": "incorrect",
            "confidence": "high",
            "score": 42.0,
            "feedback": "僅簡略提及外部性，遺漏資訊不對稱與政府介入限制。",
            "strengths": ["有提及外部性概念"],
            "missing_key_points": ["資訊不對稱（逆向選擇／道德風險）", "政府介入工具與限制"],
            "error_reasons": ["將外部性誤認為廠商內部固定成本"],
            "improvement_suggestions": ["補充逆向選擇與道德風險的區別", "加入政府失靈討論"],
            "grading_details": [
                {"criterion": "核心觀念正確性", "score": 12.0, "max_score": 30.0, "met": False, "comment": "觀念混淆"},
                {"criterion": "論述完整性", "score": 10.0, "max_score": 25.0, "met": False, "comment": "遺漏一半題意"},
                {"criterion": "邏輯與推理", "score": 10.0, "max_score": 25.0, "met": False, "comment": "推論跳躍"},
                {"criterion": "關鍵概念涵蓋程度", "score": 10.0, "max_score": 20.0, "met": False, "comment": "關鍵詞不足"},
            ],
        })
        res = AIGradingService(llm_client=fake_llm).grade_answer(q, "外部性就是廠商的固定成本太高，市場就會失靈。")
        self.assertEqual(res["status"], "graded")
        self.assertFalse(res["is_correct"])
        self.assertTrue(res["eligible_for_wrong_book"])

        html_out = render_ai_grading_feedback_html({
            "status": res["status"],
            "is_correct": res["is_correct"],
            "score": res["score"],
            "max_score": res["max_score"],
            "grading_result": res,
            "wrong_updated": True,
        })
        self.assertIn("各評分項目得分與評語", html_out)
        self.assertIn("核心觀念正確性", html_out)
        self.assertIn("12.0 / 30.0", html_out)
        self.assertIn("作答優點", html_out)
        self.assertIn("將外部性誤認為廠商內部固定成本", html_out)
        self.assertIn("具體改善建議", html_out)

    def test_06_and_07_format_error_and_timeout_return_needs_review(self):
        q = _make_essay_question()
        ans = "這是一段足夠長度的申論題作答內容，用來測試例外情境。"

        # 6a. LLMJsonParseError
        res_parse = AIGradingService(llm_client=_FakeLLMClient(exc=LLMJsonParseError("bad json"))).grade_answer(q, ans)
        self.assertEqual(res_parse["status"], "needs_review")
        self.assertIsNone(res_parse["is_correct"])
        self.assertIsNone(res_parse["score"])
        self.assertFalse(res_parse["eligible_for_wrong_book"])

        # 6b. Bare score without feedback or details (not explainable)
        res_bare = AIGradingService(llm_client=_FakeLLMClient(response={
            "verdict": "correct",
            "confidence": "high",
            "score": 80.0,
            "feedback": "",
            "grading_details": [],
        })).grade_answer(q, ans)
        self.assertEqual(res_bare["status"], "needs_review")

        # 7. TimeoutError
        res_timeout = AIGradingService(llm_client=_FakeLLMClient(exc=TimeoutError("timed out"))).grade_answer(q, ans)
        self.assertEqual(res_timeout["status"], "needs_review")
        self.assertIn("逾時", res_timeout["review_reason"])
        self.assertFalse(res_timeout["eligible_for_wrong_book"])

    def test_08_09_10_wrong_book_integration_zero_pollution_and_user_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # User A services
            dir_a = os.path.join(tmpdir, "user_a")
            repo_a = JsonAIPracticeRepository(storage_dir=os.path.join(dir_a, "ai_practice"))
            wrong_a = WrongQuestionService(storage_file=os.path.join(dir_a, "wrong_questions.json"))
            q = _make_essay_question(set_id="set-a", qid="q-essay-a")
            repo_a.save_set({
                "schema_version": 1,
                "set_meta": {
                    "set_id": "set-a",
                    "title": "經濟學申論練習",
                    "subject": "經濟學",
                    "workspace_id": None,
                    "created_at": "2026-12-19T00:00:00.000000Z",
                    "updated_at": "2026-12-19T00:00:00.000000Z",
                    "status": "active",
                },
                "questions": [q],
            })

            # 8. Timeout -> needs_review MUST NOT pollute wrong book
            ps_timeout = PracticeService(
                records_file=os.path.join(dir_a, "records.json"),
                answers_file=os.path.join(dir_a, "answers.json"),
                wrong_question_service=wrong_a,
                ai_practice_repository=repo_a,
                ai_grading_service=AIGradingService(llm_client=_FakeLLMClient(exc=TimeoutError("timeout"))),
            )
            out_nr = ps_timeout.submit_ai_answer("set-a", "q-essay-a", "市場失靈是因為各種因素造成資源浪費。", submission_id="sub-nr-1")
            self.assertEqual(out_nr["grading_result"]["status"], "needs_review")
            self.assertIsNone(out_nr["wrong_question"])
            self.assertEqual(len(wrong_a.list_wrong_questions()), 0)

            # 9. Failing essay -> written to wrong book with rubric details & AI comments
            fail_llm = _FakeLLMClient(response={
                "verdict": "incorrect",
                "confidence": "high",
                "score": 45.0,
                "feedback": "未說明資訊不對稱與政府失靈。",
                "strengths": ["提及外部性"],
                "missing_key_points": ["資訊不對稱", "政府失靈"],
                "error_reasons": ["推論不完整"],
                "improvement_suggestions": ["補充逆向選擇與道德風險"],
                "grading_details": [
                    {"criterion": "核心觀念正確性", "score": 15.0, "max_score": 30.0, "met": False, "comment": "部分正確"},
                ],
            })
            ps_fail = PracticeService(
                records_file=os.path.join(dir_a, "records.json"),
                answers_file=os.path.join(dir_a, "answers.json"),
                wrong_question_service=wrong_a,
                ai_practice_repository=repo_a,
                ai_grading_service=AIGradingService(llm_client=fail_llm),
            )
            out_fail = ps_fail.submit_ai_answer("set-a", "q-essay-a", "市場失靈是因為外部性。", submission_id="sub-fail-1")
            self.assertEqual(out_fail["grading_result"]["status"], "graded")
            self.assertFalse(out_fail["grading_result"]["is_correct"])
            self.assertIsNotNone(out_fail["wrong_question"])
            saved_items_a = wrong_a.list_wrong_questions()
            self.assertEqual(len(saved_items_a), 1)
            last_gr = saved_items_a[0].get("last_grading_result") or {}
            self.assertEqual(last_gr.get("score"), 45.0)
            self.assertEqual(len(last_gr.get("grading_details") or []), 1)
            self.assertIn("補充逆向選擇與道德風險", last_gr.get("improvement_suggestions") or [])

            # 10. Multi-user isolation: User B's wrong book must be completely empty
            dir_b = os.path.join(tmpdir, "user_b")
            wrong_b = WrongQuestionService(storage_file=os.path.join(dir_b, "wrong_questions.json"))
            self.assertEqual(len(wrong_b.list_wrong_questions()), 0)


if __name__ == "__main__":
    unittest.main()
