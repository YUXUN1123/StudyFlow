# test_ai_practice_integration.py
"""StudyFlow AI 個人化練習 Step 4 完整整合測試（練習紀錄、錯題管理、needs_review 零污染與 Workspace 隔離）

嚴格限制與保證：
- 全數使用 tempfile.mkdtemp() 隔離測試目錄，絕不觸碰或修改正式 data/ 目錄。
- 全數使用 Mock LLM，並以 urllib.request.urlopen 守衛確保 0 次真實雲端 API 呼叫。
- 完整覆蓋全部 15 項必測情境。
"""

import copy
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_models import (
    build_ai_practice_question,
    build_ai_practice_set_bundle,
    build_material_citation,
)
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.llm_client import LLMClient
from src.data.practice_service import (
    PracticeNotFoundError,
    PracticeService,
    PracticeValidationError,
)
from src.data.wrong_question_service import (
    WrongQuestionService,
    WrongQuestionValidationError,
)


def _make_sample_ai_bundle(
    *,
    set_id: str,
    subject: str = "統計學",
    workspace_id=None,
    generation_version: str = "gen_v2.1",
    style_profile_id: str = "style-prof-stat-01",
    style_profile_version: int = 3,
):
    cit_pdf = build_material_citation({
        "material_id": "mat-stat-01",
        "material_title": "機率與統計講義.pdf",
        "file_type": "pdf",
        "page": 34,
        "excerpt": "條件機率定義 P(A|B) = P(A∩B)/P(B)，其中 P(B) > 0。",
    })
    cit_docx = build_material_citation({
        "material_id": "mat-stat-02",
        "material_title": "統計重點整理.docx",
        "file_type": "docx",
        "section_index": 5,
        "section_info": "第三章 條件機率",
        "excerpt": "一般乘法法則與獨立事件比較。",
    })

    q_mcq = build_ai_practice_question({
        "ai_question_id": f"{set_id}-q-mcq",
        "set_id": set_id,
        "index": 1,
        "subject": subject,
        "workspace_id": workspace_id,
        "question_type": "選擇題",
        "difficulty": "基礎",
        "stem": "已知 P(B)=0.25 且 P(A|B)=0.40，求 P(A ∩ B) 為何？",
        "options": ["A) 0.10", "B) 0.40", "C) 0.65", "D) 0.15"],
        "correct_answer": "A",
        "answer_format": "mcq_option",
        "solution_steps": ["步驟 1：套用一般乘法法則 P(A∩B)=P(A|B)*P(B)=0.40*0.25=0.10"],
        "explanation": "依一般乘法法則，交集機率為條件機率乘以條件事件機率。",
        "grading_rubric": {
            "key_points": ["套用一般乘法法則"],
            "common_mistakes": ["誤選條件機率 0.40"],
            "acceptable_variants": ["A"],
        },
        "concepts": ["條件機率", "一般乘法法則"],
        "material_citations": [cit_pdf],
        "generation_version": generation_version,
        "style_profile_id": style_profile_id,
        "style_profile_version": style_profile_version,
    })

    q_tf = build_ai_practice_question({
        "ai_question_id": f"{set_id}-q-tf",
        "set_id": set_id,
        "index": 2,
        "subject": subject,
        "workspace_id": workspace_id,
        "question_type": "是非題",
        "difficulty": "基礎",
        "stem": "若兩正機率事件 A 與 B 互斥，則兩者必然同時為獨立事件。",
        "options": [],
        "correct_answer": "False",
        "answer_format": "boolean",
        "solution_steps": ["正機率互斥事件 P(A∩B)=0 ≠ P(A)P(B)，故不獨立。"],
        "explanation": "互斥事件代表交集為空，當兩事件機率皆大於 0 時不可能獨立。",
        "grading_rubric": {
            "key_points": ["區分互斥與獨立"],
            "common_mistakes": ["混淆互斥與獨立"],
            "acceptable_variants": ["False", "錯"],
        },
        "concepts": ["獨立事件", "互斥事件"],
        "material_citations": [cit_pdf, cit_docx],
        "generation_version": generation_version,
        "style_profile_id": style_profile_id,
        "style_profile_version": style_profile_version,
    })

    q_calc = build_ai_practice_question({
        "ai_question_id": f"{set_id}-q-calc",
        "set_id": set_id,
        "index": 3,
        "subject": subject,
        "workspace_id": workspace_id,
        "question_type": "計算題",
        "difficulty": "中等",
        "stem": "某感測器異常機率 P(H)=0.20；異常下閥門故障機率 P(F|H)=0.60。求 P(F^c ∩ H)。",
        "options": [],
        "correct_answer": "0.08",
        "answer_format": "numeric",
        "numeric_tolerance": 0.005,
        "solution_steps": [
            "步驟 1：P(F^c|H) = 1 - 0.60 = 0.40",
            "步驟 2：P(F^c ∩ H) = 0.40 * 0.20 = 0.08",
        ],
        "explanation": "先計算條件補事件機率再套用一般乘法法則。",
        "grading_rubric": {
            "key_points": ["求條件補事件機率 0.40", "乘以 P(H)=0.20 得 0.08"],
            "common_mistakes": ["忘記乘以 P(H)=0.20"],
            "acceptable_variants": ["8%", "2/25"],
        },
        "concepts": ["條件機率", "補事件"],
        "material_citations": [cit_pdf],
        "generation_version": generation_version,
        "style_profile_id": style_profile_id,
        "style_profile_version": style_profile_version,
    })

    q_short = build_ai_practice_question({
        "ai_question_id": f"{set_id}-q-short",
        "set_id": set_id,
        "index": 4,
        "subject": subject,
        "workspace_id": workspace_id,
        "question_type": "簡答題",
        "difficulty": "中等",
        "stem": "請解釋條件機率公式 P(A|B)=P(A∩B)/P(B) 為何要除以 P(B)，以及 P(B)=0 的意義。",
        "options": [],
        "correct_answer": "已知事件 B 發生後樣本空間縮小至 B，須除以 P(B) 重新正規化；若 P(B)=0 則分母為零無定義。",
        "answer_format": "text",
        "solution_steps": ["指出樣本空間縮小", "指出分母不可為零"],
        "explanation": "條件機率重新以事件 B 為基準樣本空間。",
        "grading_rubric": {
            "key_points": ["樣本空間縮小至事件 B", "P(B)=0 時分母為零無定義"],
            "common_mistakes": ["未說明樣本空間縮小"],
            "acceptable_variants": [],
        },
        "concepts": ["條件機率", "樣本空間"],
        "material_citations": [cit_pdf, cit_docx],
        "generation_version": generation_version,
        "style_profile_id": style_profile_id,
        "style_profile_version": style_profile_version,
    })

    meta = {
        "set_id": set_id,
        "title": f"{subject} AI 練習組 ({set_id})",
        "subject": subject,
        "workspace_id": workspace_id,
        "generation_version": generation_version,
        "material_scope": {"used_material_ids": ["mat-stat-01", "mat-stat-02"]},
        "style_reference": {
            "profile_id": style_profile_id,
            "profile_version": style_profile_version,
        },
    }
    return build_ai_practice_set_bundle(meta, questions=[q_mcq, q_tf, q_calc, q_short])


class TestAIPracticeIntegrationStep4(unittest.TestCase):
    def setUp(self):
        # 嚴格阻斷任何真實網路請求，確保 0 次真實雲端 API 呼叫
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Step 4 整合測試期間嚴禁呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_step4_test_")
        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice"),
            auto_recover=True,
        )
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.fake_llm = MagicMock()
        self.fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        self.grading_svc = AIGradingService(llm_client=self.fake_llm)

        # 準備一份隔離的原始考古題，供向後相容與分離統計測試使用
        self.sample_exams = [
            {
                "id": "exam-past-01",
                "subject": "統計學",
                "teacher": "王教授",
                "year": "113",
                "exam_type": "期中考",
                "filename": "113統計期中考.pdf",
            }
        ]
        self.sample_past_questions = {
            "exam-past-01": [
                {
                    "id": "past-q1",
                    "display_number": "1",
                    "question_type": "選擇題",
                    "stem": "下列何者為機率公理之一？",
                    "options": ["A) 機率介於 0 與 1 之間", "B) 機率可為負值"],
                },
                {
                    "id": "past-q2",
                    "display_number": "2",
                    "question_type": "計算題",
                    "stem": "請計算樣本平均數。",
                    "options": [],
                },
            ]
        }

        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=os.path.join(self.tmp_dir, "practice_records.json"),
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: copy.deepcopy(self.sample_exams),
            questions_loader=lambda eid: copy.deepcopy(self.sample_past_questions.get(eid, [])),
            ai_cache_file=os.path.join(self.tmp_dir, "ai_analysis_cache.json"),
            ai_practice_repository=self.ai_repo,
            ai_grading_service=self.grading_svc,
        )

    def tearDown(self):
        self._urlopen_patcher.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ==================== 情境 1 & 2：AI 題目建立練習紀錄、答對不進入錯題本 ====================

    def test_01_and_02_ai_practice_record_fields_and_correct_not_in_wrong_book(self):
        """情境 1 & 2：AI 題目成功建立完整練習紀錄，且答對絕不進入錯題本"""
        bundle = _make_sample_ai_bundle(set_id="set-global-01", workspace_id=None)
        self.ai_repo.create_set(bundle)

        drawn = self.practice_svc.draw_practice_questions(
            mode="ai_practice", ai_set_id="set-global-01"
        )
        self.assertEqual(len(drawn), 4)

        res = self.practice_svc.submit_ai_answer(
            "set-global-01",
            "set-global-01-q-mcq",
            "A",
            submission_id="sub-001",
            global_only=True,
        )
        self.assertFalse(res["duplicate_submission"])
        self.assertIsNone(res["wrong_question"])

        rec = res["record"]
        required_fields = (
            "practice_record_id",
            "ai_set_id",
            "ai_question_id",
            "question_ref",
            "subject",
            "workspace_id",
            "user_answer",
            "grading_result",
            "score",
            "max_score",
            "status",
            "created_at",
            "completed_at",
            "question_version",
            "teacher_style_id",
            "teacher_style_version",
            "material_citations",
        )
        for field in required_fields:
            self.assertIn(field, rec, f"AI 練習紀錄缺少欄位：{field}")

        self.assertEqual(rec["ai_set_id"], "set-global-01")
        self.assertEqual(rec["ai_question_id"], "set-global-01-q-mcq")
        self.assertEqual(rec["question_ref"], "ai_set_set-global-01::set-global-01-q-mcq")
        self.assertEqual(rec["subject"], "統計學")
        self.assertIsNone(rec["workspace_id"])
        self.assertEqual(rec["user_answer"], "A")
        self.assertEqual(rec["status"], "graded")
        self.assertEqual(rec["score"], 100.0)
        self.assertEqual(rec["max_score"], 100.0)
        self.assertTrue(rec["is_correct"])
        self.assertIsNotNone(rec["completed_at"])
        self.assertEqual(rec["question_version"], "gen_v2.1")
        self.assertEqual(rec["teacher_style_id"], "style-prof-stat-01")
        self.assertEqual(rec["teacher_style_version"], 3)
        self.assertEqual(len(rec["material_citations"]), 1)
        self.assertEqual(rec["material_citations"][0]["page"], 34)

        # 驗證答對不進入錯題本
        self.assertEqual(self.wrong_svc.list_wrong_questions(), [])
        # 驗證選擇題確定性批改 0 次 LLM 呼叫
        self.assertEqual(self.fake_llm.generate_json.call_count, 0)

    # ==================== 情境 3、4、5：答錯入錯題、重複答錯去重累計、重練答對推進狀態 ====================

    def test_03_04_05_wrong_book_entry_dedup_and_retry_progress(self):
        """情境 3, 4, 5：答錯進入錯題本（含完整欄位）、重複答錯不重複建筆、重練答對更新狀態不刪歷史"""
        bundle = _make_sample_ai_bundle(set_id="set-wrong-flow", workspace_id=None)
        self.ai_repo.create_set(bundle)

        # 模擬計算題 AI 批改判錯（附錯誤原因與缺少關鍵概念）
        self.fake_llm.generate_json.return_value = {
            "verdict": "incorrect",
            "confidence": "high",
            "score": 40.0,
            "final_answer_correct": False,
            "steps_complete": False,
            "alternative_valid_method": False,
            "question_ambiguity_detected": False,
            "feedback": "求出了條件補事件 0.40，但忘記乘以 P(H)=0.20。",
            "error_reasons": ["忘記乘以 P(H)=0.20"],
            "missing_key_points": ["乘以 P(H)=0.20 得 0.08"],
            "grading_details": [
                {"criterion": "求條件補事件機率 0.40", "met": True, "score_ratio": 1.0, "comment": "正確"},
                {"criterion": "乘以 P(H)=0.20 得 0.08", "met": False, "score_ratio": 0.0, "comment": "遺漏"},
            ],
            "review_reason": "",
        }

        # 第一次答錯
        res1 = self.practice_svc.submit_ai_answer(
            "set-wrong-flow",
            "set-wrong-flow-q-calc",
            "步驟1: 1-0.6=0.40\n答案: 0.40",
            submission_id="sub-wrong-1",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-secret-do-not-persist",
        )
        self.assertFalse(res1["record"]["is_correct"])
        w1 = res1["wrong_question"]
        self.assertIsNotNone(w1)
        self.assertEqual(w1["question_source"], "ai_generated")
        self.assertEqual(w1["ai_set_id"], "set-wrong-flow")
        self.assertEqual(w1["wrong_count"], 1)
        self.assertEqual(w1["status"], "待複習")
        self.assertEqual(w1["original_user_answer"], "步驟1: 1-0.6=0.40\n答案: 0.40")
        self.assertEqual(w1["correct_answer"], "0.08")
        self.assertTrue(bool(w1["ai_explanation"]))
        self.assertEqual(w1["error_reasons"], ["忘記乘以 P(H)=0.20"])
        self.assertEqual(w1["missing_key_points"], ["乘以 P(H)=0.20 得 0.08"])
        self.assertEqual(w1["concepts"], ["條件機率", "補事件"])
        self.assertEqual(len(w1["material_sources"]), 1)
        self.assertEqual(w1["question_version"], "gen_v2.1")
        self.assertEqual(w1["teacher_style_id"], "style-prof-stat-01")
        self.assertEqual(w1["teacher_style_version"], 3)
        self.assertTrue(bool(w1["last_practiced_at"]))
        self.assertEqual(w1["snapshot"]["stem"], bundle["questions"][2]["stem"])

        # 第二次不同 submission_id 再次答錯 -> 絕不產生重複錯題，僅累計 wrong_count=2
        res2 = self.practice_svc.submit_ai_answer(
            "set-wrong-flow",
            "set-wrong-flow-q-calc",
            "步驟1: 1-0.6=0.40, 答案 0.4",
            submission_id="sub-wrong-2",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-secret-do-not-persist",
        )
        all_wrongs = self.wrong_svc.list_wrong_questions()
        self.assertEqual(len(all_wrongs), 1)
        self.assertEqual(all_wrongs[0]["wrong_id"], w1["wrong_id"])
        self.assertEqual(all_wrongs[0]["wrong_count"], 2)
        self.assertEqual(all_wrongs[0]["status"], "待複習")
        self.assertEqual(res2["wrong_question"]["wrong_count"], 2)

        # 第三次錯題重練答對 -> 更新為「複習中」、retry_count/correct_retry_count 累加，且歷史紀錄皆保留
        self.fake_llm.generate_json.return_value = {
            "verdict": "correct",
            "confidence": "high",
            "score": 100.0,
            "final_answer_correct": True,
            "steps_complete": True,
            "alternative_valid_method": False,
            "question_ambiguity_detected": False,
            "feedback": "步驟完整且數值正確。",
            "error_reasons": [],
            "missing_key_points": [],
            "grading_details": [
                {"criterion": "求條件補事件機率 0.40", "met": True, "score_ratio": 1.0, "comment": "正確"},
                {"criterion": "乘以 P(H)=0.20 得 0.08", "met": True, "score_ratio": 1.0, "comment": "正確"},
            ],
            "review_reason": "",
        }
        retry_pool = self.practice_svc.draw_practice_questions(
            mode="wrong_retry", question_source="ai_generated"
        )
        self.assertEqual(len(retry_pool), 1)
        self.assertEqual(retry_pool[0]["ai_question_id"], "set-wrong-flow-q-calc")

        res3 = self.practice_svc.submit_ai_answer(
            "set-wrong-flow",
            "set-wrong-flow-q-calc",
            "P(F^c|H)=0.40, P(F^c∩H)=0.40*0.20=0.08",
            submission_id="sub-retry-ok",
            practice_mode="wrong_retry",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-secret-do-not-persist",
        )
        self.assertTrue(res3["record"]["is_correct"])
        w3 = res3["wrong_question"]
        self.assertEqual(w3["wrong_id"], w1["wrong_id"])
        self.assertEqual(w3["status"], "複習中")
        self.assertEqual(w3["wrong_count"], 2)
        self.assertEqual(w3["retry_count"], 1)
        self.assertEqual(w3["correct_retry_count"], 1)

        # 歷史紀錄共 3 筆，一筆都不會被刪除，且持久化 JSON 絕不包含個人金鑰
        all_recs = self.practice_svc.list_practice_records(ai_set_id="set-wrong-flow")
        self.assertEqual(len(all_recs), 3)
        for path in (self.practice_svc.records_file, self.wrong_svc.storage_file):
            with open(path, "r", encoding="utf-8") as f:
                raw_text = f.read()
            self.assertNotIn("sk-fake-secret-do-not-persist", raw_text)

        # 額外驗證 WrongQuestionService.record_ai_wrong_question 服務層三重守衛
        with self.assertRaises(WrongQuestionValidationError):
            self.wrong_svc.record_ai_wrong_question(
                question=bundle["questions"][0],
                grading_result={
                    "status": "graded",
                    "is_correct": True,
                    "eligible_for_wrong_book": False,
                },
            )
        with self.assertRaises(WrongQuestionValidationError):
            self.wrong_svc.record_ai_wrong_question(
                question=bundle["questions"][0],
                grading_result={
                    "status": "needs_review",
                    "is_correct": None,
                    "eligible_for_wrong_book": False,
                },
            )

    # ==================== 情境 6、7、8：needs_review 零污染與獨立查詢 ====================

    def test_06_07_08_needs_review_zero_pollution_and_separate_query(self):
        """情境 6, 7, 8：needs_review 不入錯題、不污染正確率、且可獨立查詢"""
        bundle = _make_sample_ai_bundle(set_id="set-nr-01", workspace_id=None)
        self.ai_repo.create_set(bundle)

        # 1 題答對 (MCQ)
        self.practice_svc.submit_ai_answer("set-nr-01", "set-nr-01-q-mcq", "A", submission_id="nr-s1")
        # 1 題答錯 (TF) -> 進入錯題本
        self.practice_svc.submit_ai_answer("set-nr-01", "set-nr-01-q-tf", "true", submission_id="nr-s2")
        self.assertEqual(len(self.wrong_svc.list_wrong_questions()), 1)

        # 1 題簡答題因 LLM 例外 -> needs_review
        self.fake_llm.generate_json.side_effect = RuntimeError("模擬 API 503 暫時不可用")
        nr_res = self.practice_svc.submit_ai_answer(
            "set-nr-01",
            "set-nr-01-q-short",
            "因為事件 B 已發生，樣本空間縮小到 B，所以除以 P(B)。",
            submission_id="nr-s3",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-nr",
        )
        self.assertEqual(nr_res["record"]["status"], "needs_review")
        self.assertIsNone(nr_res["record"]["is_correct"])
        self.assertIsNone(nr_res["record"]["score"])
        self.assertIsNone(nr_res["record"]["completed_at"])
        self.assertFalse(nr_res["record"]["counts_toward_accuracy"])
        self.assertFalse(nr_res["record"]["eligible_for_wrong_book"])
        self.assertTrue(bool(nr_res["record"]["review_reason"]))
        self.assertIsNone(nr_res["wrong_question"])

        # 再針對「已在錯題本中的 TF 題」送入模糊答案 -> needs_review，不可變動既有錯題的 wrong_count 與狀態
        nr_tf_res = self.practice_svc.submit_ai_answer(
            "set-nr-01",
            "set-nr-01-q-tf",
            "不太確定對還是錯",
            submission_id="nr-s4",
        )
        self.assertEqual(nr_tf_res["record"]["status"], "needs_review")
        self.assertIsNone(nr_tf_res["wrong_question"])
        wrongs = self.wrong_svc.list_wrong_questions()
        self.assertEqual(len(wrongs), 1)
        self.assertEqual(wrongs[0]["wrong_count"], 1)
        self.assertEqual(wrongs[0]["status"], "待複習")

        # 驗證統計：總作答 4、已完成批改 2（1 對 1 錯）、needs_review 2、正確率嚴格 50.0%（絕不把 needs_review 當分母！）
        stats = self.practice_svc.get_practice_stats(global_only=True)
        self.assertEqual(stats["total_attempts"], 4)
        self.assertEqual(stats["completed_graded_count"], 2)
        self.assertEqual(stats["needs_review_count"], 2)
        self.assertEqual(stats["correct_count"], 1)
        self.assertEqual(stats["wrong_count"], 1)
        self.assertEqual(stats["accuracy_rate"], 50.0)
        self.assertEqual(stats["by_source"]["ai_generated"]["completed_graded_count"], 2)
        self.assertEqual(stats["by_source"]["ai_generated"]["needs_review_count"], 2)
        self.assertEqual(stats["by_source"]["ai_generated"]["accuracy_rate"], 50.0)

        # 驗證獨立查詢 needs_review 與 graded 完全分離
        nr_list = self.practice_svc.list_needs_review_records(global_only=True)
        graded_list = self.practice_svc.list_practice_records(status="graded", global_only=True)
        self.assertEqual(len(nr_list), 2)
        self.assertEqual(len(graded_list), 2)
        self.assertTrue(all(r["status"] == "needs_review" for r in nr_list))
        self.assertTrue(all(r["status"] == "graded" for r in graded_list))
        self.assertIn(
            "因為事件 B 已發生，樣本空間縮小到 B，所以除以 P(B)。",
            [r["user_answer"] for r in nr_list],
        )

    # ==================== 情境 9 & 10：重複提交去重、原始學生作答原樣保留 ====================

    def test_09_and_10_duplicate_submission_idempotent_and_raw_user_answer_preserved(self):
        """情境 9 & 10：同 submission_id 重複提交不重寫紀錄／不重呼 LLM／不重複累計錯題；原樣保留學生作答"""
        bundle = _make_sample_ai_bundle(set_id="set-dedup-01", workspace_id=None)
        self.ai_repo.create_set(bundle)

        raw_multiline = "  步驟1：條件補機率 = 0.40  \n  步驟2：忘記乘 P(H) -> 0.40  "
        self.fake_llm.generate_json.return_value = {
            "verdict": "incorrect",
            "confidence": "high",
            "score": 45.0,
            "final_answer_correct": False,
            "steps_complete": False,
            "alternative_valid_method": False,
            "question_ambiguity_detected": False,
            "feedback": "未乘以 P(H)",
            "error_reasons": ["未乘以 P(H)"],
            "missing_key_points": ["乘以 P(H)=0.20 得 0.08"],
            "grading_details": [
                {"criterion": "乘以 P(H)=0.20 得 0.08", "met": False, "score_ratio": 0.0, "comment": "遺漏"},
            ],
            "review_reason": "",
        }

        first = self.practice_svc.submit_ai_answer(
            "set-dedup-01",
            "set-dedup-01-q-calc",
            raw_multiline,
            submission_id="dup-key-999",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-dedup",
        )
        second = self.practice_svc.submit_ai_answer(
            "set-dedup-01",
            "set-dedup-01-q-calc",
            raw_multiline,
            submission_id="dup-key-999",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-dedup",
        )

        self.assertFalse(first["duplicate_submission"])
        self.assertTrue(second["duplicate_submission"])
        self.assertEqual(first["record"]["practice_record_id"], second["record"]["practice_record_id"])
        # LLM 僅在第一次呼叫 1 次，重複提交不再呼叫
        self.assertEqual(self.fake_llm.generate_json.call_count, 1)
        # 練習紀錄僅 1 筆，錯題 wrong_count 僅 1 次
        recs = self.practice_svc.list_practice_records(ai_set_id="set-dedup-01")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["user_answer"], raw_multiline)
        wrongs = self.wrong_svc.list_wrong_questions()
        self.assertEqual(len(wrongs), 1)
        self.assertEqual(wrongs[0]["wrong_count"], 1)
        self.assertEqual(wrongs[0]["original_user_answer"], raw_multiline)

        # 另驗證是非題輸入字串 "false"（前後含空白）完整保留且正確判對
        tf_raw = "  false  "
        tf_res = self.practice_svc.submit_ai_answer(
            "set-dedup-01",
            "set-dedup-01-q-tf",
            tf_raw,
            submission_id="tf-raw-01",
        )
        self.assertTrue(tf_res["record"]["is_correct"])
        self.assertEqual(tf_res["record"]["user_answer"], tf_raw)

    # ==================== 情境 11：原始考古題練習不受影響且與 AI 統計來源分離 ====================

    def test_11_past_exam_practice_unaffected_and_source_separated_stats(self):
        """情境 11：原始考古題練習、答案鍵與錯題流程完全維持向後相容，統計清楚區分 past_exam 與 ai_generated"""
        # 1. 設定原始考古題已確認答案鍵並作答（1 題答錯）
        self.practice_svc.set_answer_key(
            "exam-past-01",
            "past-q1",
            "A",
            explanation="機率公理規定 0 <= P(E) <= 1。",
            is_verified=True,
        )
        past_res = self.practice_svc.submit_answer("exam-past-01", "past-q1", "B")
        self.assertEqual(past_res["grading_mode"], "auto_graded")
        self.assertFalse(past_res["is_correct"])
        self.assertIsNotNone(past_res["wrong_question"])
        self.assertEqual(past_res["wrong_question"]["question_source"], "past_exam")

        # 2. 原始計算題未評估
        past_un = self.practice_svc.submit_answer("exam-past-01", "past-q2", "平均=5")
        self.assertEqual(past_un["grading_mode"], "unassessed")

        # 3. 同科目下進行 AI 練習（1 題答對）
        bundle = _make_sample_ai_bundle(set_id="set-mix-01", workspace_id=None)
        self.ai_repo.create_set(bundle)
        ai_res = self.practice_svc.submit_ai_answer("set-mix-01", "set-mix-01-q-mcq", "A")
        self.assertTrue(ai_res["record"]["is_correct"])

        # 驗證來源分離統計
        stats = self.practice_svc.get_practice_stats(subject="統計學")
        self.assertEqual(stats["total_attempts"], 3)
        self.assertEqual(stats["completed_graded_count"], 2)
        self.assertEqual(stats["unassessed_count"], 1)
        self.assertEqual(stats["needs_review_count"], 0)
        self.assertEqual(stats["accuracy_rate"], 50.0)

        # by_source 嚴格分開
        self.assertEqual(stats["by_source"]["ai_generated"]["total_attempts"], 1)
        self.assertEqual(stats["by_source"]["ai_generated"]["correct_count"], 1)
        self.assertEqual(stats["by_source"]["ai_generated"]["accuracy_rate"], 100.0)

        self.assertEqual(stats["by_source"]["past_exam"]["total_attempts"], 2)
        self.assertEqual(stats["by_source"]["past_exam"]["completed_graded_count"], 1)
        self.assertEqual(stats["by_source"]["past_exam"]["wrong_count"], 1)
        self.assertEqual(stats["by_source"]["past_exam"]["accuracy_rate"], 0.0)

        # 錯題清單可依 question_source 精準篩選
        past_wrongs = self.wrong_svc.list_wrong_questions(question_source="past_exam")
        ai_wrongs = self.wrong_svc.list_wrong_questions(question_source="ai_generated")
        self.assertEqual(len(past_wrongs), 1)
        self.assertEqual(len(ai_wrongs), 0)

    # ==================== 情境 12 & 13：Workspace 嚴格隔離與全域／Workspace 統計分離 ====================

    def test_12_and_13_workspace_isolation_and_separated_stats(self):
        """情境 12 & 13：不同 Workspace 與全域之 AI 題組、作答、紀錄、錯題與統計嚴格隔離；空 Workspace 絕不回退全域"""
        b_global = _make_sample_ai_bundle(set_id="set-ws-global", workspace_id=None)
        b_ws_a = _make_sample_ai_bundle(set_id="set-ws-a", workspace_id="ws-alpha")
        b_ws_b = _make_sample_ai_bundle(set_id="set-ws-b", workspace_id="ws-beta")
        self.ai_repo.create_set(b_global)
        self.ai_repo.create_set(b_ws_a)
        self.ai_repo.create_set(b_ws_b)

        # 空 Workspace 抽題必須為空，絕不可回退全域題組
        empty_draw = self.practice_svc.draw_practice_questions(
            mode="ai_practice", workspace_id="ws-empty"
        )
        self.assertEqual(empty_draw, [])
        self.assertEqual(
            self.practice_svc.list_ai_practice_sets(workspace_id="ws-empty"), []
        )

        # 禁止跨 Workspace 作答，亦禁止全域模式作答 Workspace 題目
        with self.assertRaises(PracticeValidationError):
            self.practice_svc.submit_ai_answer(
                "set-ws-a", "set-ws-a-q-mcq", "A", workspace_id="ws-beta"
            )
        with self.assertRaises(PracticeValidationError):
            self.practice_svc.submit_ai_answer(
                "set-ws-a", "set-ws-a-q-mcq", "A", global_only=True
            )

        # 分別在三個空間作答不同結果：
        # Global: 1 對 (100%)
        self.practice_svc.submit_ai_answer("set-ws-global", "set-ws-global-q-mcq", "A", global_only=True)
        # ws-alpha: 1 錯 (0%) -> 1 筆錯題
        self.practice_svc.submit_ai_answer("set-ws-a", "set-ws-a-q-mcq", "B", workspace_id="ws-alpha")
        # ws-beta: 1 對 + 1 錯 (50%) -> 1 筆錯題
        self.practice_svc.submit_ai_answer("set-ws-b", "set-ws-b-q-mcq", "A", workspace_id="ws-beta")
        self.practice_svc.submit_ai_answer("set-ws-b", "set-ws-b-q-tf", "true", workspace_id="ws-beta")

        # 驗證練習紀錄嚴格隔離
        recs_global = self.practice_svc.list_practice_records(global_only=True)
        recs_a = self.practice_svc.list_practice_records(workspace_id="ws-alpha")
        recs_b = self.practice_svc.list_practice_records(workspace_id="ws-beta")
        recs_empty = self.practice_svc.list_practice_records(workspace_id="ws-empty")
        self.assertEqual(len(recs_global), 1)
        self.assertEqual(len(recs_a), 1)
        self.assertEqual(len(recs_b), 2)
        self.assertEqual(len(recs_empty), 0)

        # 驗證錯題嚴格隔離
        self.assertEqual(len(self.wrong_svc.list_wrong_questions(global_only=True)), 0)
        w_a = self.wrong_svc.list_wrong_questions(workspace_id="ws-alpha")
        w_b = self.wrong_svc.list_wrong_questions(workspace_id="ws-beta")
        self.assertEqual(len(w_a), 1)
        self.assertEqual(w_a[0]["workspace_id"], "ws-alpha")
        self.assertEqual(len(w_b), 1)
        self.assertEqual(w_b[0]["workspace_id"], "ws-beta")
        self.assertEqual(len(self.wrong_svc.list_wrong_questions(workspace_id="ws-empty")), 0)

        # 驗證統計嚴格分離（零洩漏）
        st_global = self.practice_svc.get_practice_stats(global_only=True)
        st_a = self.practice_svc.get_practice_stats(workspace_id="ws-alpha")
        st_b = self.practice_svc.get_practice_stats(workspace_id="ws-beta")
        st_empty = self.practice_svc.get_practice_stats(workspace_id="ws-empty")

        self.assertEqual(st_global["accuracy_rate"], 100.0)
        self.assertEqual(st_global["completed_graded_count"], 1)
        self.assertEqual(st_a["accuracy_rate"], 0.0)
        self.assertEqual(st_a["wrong_count"], 1)
        self.assertEqual(st_b["accuracy_rate"], 50.0)
        self.assertEqual(st_b["completed_graded_count"], 2)
        self.assertEqual(st_empty["total_attempts"], 0)
        self.assertIsNone(st_empty["accuracy_rate"])

    # ==================== 情境 14：版本與教材來源完整保存 + 原題組刪除後快照仍可重練 ====================

    def test_14_version_and_citations_preserved_even_after_ai_set_removed(self):
        """情境 14：版本與教材來源完整保存於練習紀錄與錯題，且刪除原 AI 題組檔案後仍可依快照重練"""
        bundle = _make_sample_ai_bundle(
            set_id="set-ver-01",
            workspace_id="ws-ver",
            generation_version="gen_v3.5",
            style_profile_id="style-prof-99",
            style_profile_version=7,
        )
        self.ai_repo.create_set(bundle)

        # 答錯進入錯題本
        res = self.practice_svc.submit_ai_answer(
            "set-ver-01",
            "set-ver-01-q-tf",
            "true",
            workspace_id="ws-ver",
        )
        rec = res["record"]
        wrong = res["wrong_question"]

        for holder, cite_key in ((rec, "material_citations"), (wrong, "material_sources")):
            self.assertEqual(holder["question_version"], "gen_v3.5")
            self.assertEqual(holder["teacher_style_id"], "style-prof-99")
            self.assertEqual(holder["teacher_style_version"], 7)
            self.assertEqual(len(holder[cite_key]), 2)
            self.assertEqual(holder[cite_key][0]["material_title"], "機率與統計講義.pdf")
            self.assertEqual(holder[cite_key][0]["page"], 34)
            self.assertEqual(holder[cite_key][1]["material_title"], "統計重點整理.docx")
            self.assertEqual(holder[cite_key][1]["section_index"], 5)

        # 實體移除 AI 題組檔案並重建索引，模擬原題組已不存在
        set_file = os.path.join(self.ai_repo.sets_dir, "set-ver-01.json")
        os.remove(set_file)
        self.ai_repo.rebuild_index()
        self.assertIsNone(self.practice_svc.get_ai_question("set-ver-01", "set-ver-01-q-tf"))

        # 仍可從錯題快照還原題目並完成重練答對
        retry_qs = self.practice_svc.draw_practice_questions(
            mode="wrong_retry", workspace_id="ws-ver", question_source="ai_generated"
        )
        self.assertEqual(len(retry_qs), 1)
        self.assertTrue(retry_qs[0]["using_snapshot"])
        self.assertEqual(retry_qs[0]["generation_version"], "gen_v3.5")

        retry_res = self.practice_svc.submit_ai_answer(
            "set-ver-01",
            "set-ver-01-q-tf",
            "False",
            practice_mode="wrong_retry",
            workspace_id="ws-ver",
        )
        self.assertTrue(retry_res["record"]["is_correct"])
        self.assertEqual(retry_res["record"]["question_version"], "gen_v3.5")
        self.assertEqual(retry_res["record"]["teacher_style_version"], 7)
        self.assertEqual(retry_res["wrong_question"]["status"], "複習中")

    # ==================== 情境 15：重新批改建立新紀錄，絕不覆寫歷史紀錄 ====================

    def test_15_regrade_preserves_historical_record_immutably(self):
        """情境 15：歷史練習紀錄不因重新批改（regrade_ai_practice_record）而被覆寫"""
        bundle = _make_sample_ai_bundle(set_id="set-regrade-01", workspace_id=None)
        self.ai_repo.create_set(bundle)

        # 初次作答因 LLM 失敗 -> needs_review
        self.fake_llm.generate_json.side_effect = RuntimeError("首次批改 API 逾時")
        orig_answer = "已知事件 B 發生後樣本空間縮小到 B，故除以 P(B)；P(B)=0 分母為零無定義。"
        first = self.practice_svc.submit_ai_answer(
            "set-regrade-01",
            "set-regrade-01-q-short",
            orig_answer,
            submission_id="rg-orig-1",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-rg",
        )
        orig_id = first["record"]["practice_record_id"]
        orig_snapshot = copy.deepcopy(first["record"])
        self.assertEqual(orig_snapshot["status"], "needs_review")

        # 稍後 LLM 恢復正常，對原紀錄執行重新批改
        self.fake_llm.generate_json.side_effect = None
        self.fake_llm.generate_json.return_value = {
            "verdict": "correct",
            "confidence": "high",
            "score": 95.0,
            "missing_key_points": [],
            "error_reasons": [],
            "question_ambiguity_detected": False,
            "feedback": "兩個關鍵概念皆完整說明，表述清楚。",
            "grading_details": [
                {"criterion": "樣本空間縮小至事件 B", "met": True, "score_ratio": 1.0, "comment": "清楚"},
                {"criterion": "P(B)=0 時分母為零無定義", "met": True, "score_ratio": 1.0, "comment": "清楚"},
            ],
            "review_reason": "",
        }

        regraded = self.practice_svc.regrade_ai_practice_record(
            orig_id,
            submission_id="rg-retry-1",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-rg",
        )
        self.assertFalse(regraded["duplicate_submission"])
        new_rec = regraded["record"]
        self.assertNotEqual(new_rec["practice_record_id"], orig_id)
        self.assertEqual(new_rec["regraded_from_record_id"], orig_id)
        self.assertEqual(new_rec["status"], "graded")
        self.assertTrue(new_rec["is_correct"])
        self.assertEqual(new_rec["score"], 95.0)
        self.assertEqual(new_rec["user_answer"], orig_answer)

        # 從磁碟重新讀取所有紀錄，確認原始歷史紀錄 100% 未被修改覆寫
        all_recs = self.practice_svc.list_practice_records(ai_set_id="set-regrade-01")
        self.assertEqual(len(all_recs), 2)
        persisted_orig = next(r for r in all_recs if r["practice_record_id"] == orig_id)
        persisted_new = next(r for r in all_recs if r["practice_record_id"] == new_rec["practice_record_id"])
        self.assertEqual(persisted_orig["status"], "needs_review")
        self.assertIsNone(persisted_orig["score"])
        self.assertEqual(persisted_orig["user_answer"], orig_answer)
        self.assertEqual(persisted_orig["review_reason"], orig_snapshot["review_reason"])
        self.assertEqual(persisted_new["regraded_from_record_id"], orig_id)
        self.assertEqual(persisted_new["status"], "graded")

        # 統計：總作答 2（1 筆歷史 needs_review + 1 筆重新批改 graded）、正確率 100.0%
        stats = self.practice_svc.get_practice_stats()
        self.assertEqual(stats["total_attempts"], 2)
        self.assertEqual(stats["completed_graded_count"], 1)
        self.assertEqual(stats["needs_review_count"], 1)
        self.assertEqual(stats["correct_count"], 1)
        self.assertEqual(stats["accuracy_rate"], 100.0)


if __name__ == "__main__":
    unittest.main()
