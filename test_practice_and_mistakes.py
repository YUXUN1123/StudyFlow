# test_practice_and_mistakes.py
"""StudyFlow Sprint 1 — Step 1 單元測試：WrongQuestionService 與 PracticeService"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.config import (
    PRACTICE_RECORDS_FILE,
    QUESTION_ANSWERS_FILE,
    WRONG_QUESTIONS_FILE,
)
from src.data.practice_service import (
    PracticeNotFoundError,
    PracticeService,
    PracticeValidationError,
)
from src.data.wrong_question_service import (
    WrongQuestionNotFoundError,
    WrongQuestionService,
    WrongQuestionValidationError,
    make_question_ref,
)


def _sample_exams_and_questions():
    exams = [
        {
            "id": "exam-stat-001",
            "filename": "113_1統計學(一)期中考.pdf",
            "subject": "統計學(一)",
            "teacher": "皮世明",
            "year": "113 學年度",
            "exam_type": "期中考",
        },
        {
            "id": "exam-ds-002",
            "filename": "113_1資料結構期中考.pdf",
            "subject": "資料結構",
            "teacher": "林教授",
            "year": "113 學年度",
            "exam_type": "期中考",
        },
    ]
    questions_map = {
        "exam-stat-001": [
            {
                "id": "q_1",
                "index": 1,
                "section": "一、選擇題(20 題，每題2 分，共40 分)",
                "number": "1",
                "display_number": "一、選擇題 - 第 1 題",
                "score": "",
                "stem": "If a person scored 60 points where mean=70 and sd=5, what is their z-score?",
                "options": ["a) 2.0", "b) -2.0", "c) 0.5", "d) -0.5"],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "選擇題",
                "page": 1,
                "raw_text": "1. If a person scored 60 ... b) -2.0",
            },
            {
                "id": "q_2",
                "index": 2,
                "section": "一、選擇題(20 題，每題2 分，共40 分)",
                "number": "2",
                "display_number": "一、選擇題 - 第 2 題",
                "score": "",
                "stem": "When two events are independent, P(A and B) is:",
                "options": [
                    "a) P(A)+P(B)",
                    "b) 1-(P(A)+P(B))",
                    "c) P(A)*P(B)",
                    "d) 1-P(A)*P(B)",
                ],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "選擇題",
                "page": 1,
                "raw_text": "2. When two events are independent ...",
            },
            {
                "id": "q_25",
                "index": 25,
                "section": "二、 計算題(11 題，共70 分)",
                "number": "5",
                "display_number": "二、 計算題 - 第 5 題 (10%)",
                "score": "(10%)",
                "stem": "Consider the return per $1000 for two types of investments.",
                "options": [],
                "sub_questions": [
                    {"sub_number": "(1)", "text": "Compute the covariance. (5%)", "score": "(5%)"},
                    {"sub_number": "(2)", "text": "Compute portfolio std dev. (5%)", "score": "(5%)"},
                ],
                "tables": [
                    {
                        "headers": ["Prob.", "Economic Condition", "Fund X", "Fund Y"],
                        "rows": [["0.3", "Recession", "$0", "$2"]],
                        "needs_review": False,
                    }
                ],
                "formulas": [],
                "question_type": "計算題",
                "page": 3,
                "raw_text": "5. (10%) Consider the return ...",
            },
        ],
        "exam-ds-002": [
            {
                "id": "q_1",  # 與 exam-stat-001 故意使用相同局部 ID q_1 驗證複合鍵隔離
                "index": 1,
                "section": "一、選擇題",
                "number": "1",
                "display_number": "一、選擇題 - 第 1 題",
                "score": "",
                "stem": "Which data structure follows LIFO?",
                "options": ["a) Queue", "b) Stack", "c) Tree", "d) Graph"],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "選擇題",
                "page": 1,
                "raw_text": "1. Which data structure follows LIFO?",
            },
            {
                "id": "q_2",
                "index": 2,
                "section": "二、是非題",
                "number": "2",
                "display_number": "二、是非題 - 第 2 題",
                "score": "",
                "stem": "A stack supports push and pop in O(1) time. (True/False)",
                "options": [],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "是非題",
                "page": 2,
                "raw_text": "2. A stack supports push and pop in O(1) time.",
            },
            {
                "id": "q_3",
                "index": 3,
                "section": "三、問答題",
                "number": "3",
                "display_number": "三、問答題 - 第 3 題",
                "score": "",
                "stem": "Explain the difference between Stack and Queue.",
                "options": [],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "問答題",
                "page": 2,
                "raw_text": "3. Explain the difference between Stack and Queue.",
            },
        ],
    }
    return exams, questions_map


class TestPracticeAndWrongQuestionServices(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_practice_test_")
        self.answers_file = os.path.join(self.temp_dir, "question_answers.json")
        self.wrong_file = os.path.join(self.temp_dir, "wrong_questions.json")
        self.records_file = os.path.join(self.temp_dir, "practice_records.json")
        self.ai_cache_file = os.path.join(self.temp_dir, "ai_analysis_cache.json")

        self.exams, self.questions_map = _sample_exams_and_questions()

        # 建立獨立測試用 AI 快取，驗證唯讀考點篩選
        with open(self.ai_cache_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "統計學(一)_皮世明_113 學年度_期中考_3_v3": {
                        "classified_questions": [
                            {
                                "display_number": "一、選擇題 - 第 1 題",
                                "primary_topic": "常態分配與 Z 分數",
                                "secondary_topics": ["平均數與標準差"],
                            },
                            {
                                "display_number": "二、 計算題 - 第 5 題 (10%)",
                                "primary_topic": "共變異數與投資組合標準差",
                                "secondary_topics": [],
                            },
                        ]
                    }
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        self.wrong_svc = WrongQuestionService(storage_file=self.wrong_file)
        self.practice_svc = PracticeService(
            answers_file=self.answers_file,
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: self.exams,
            questions_loader=lambda eid: self.questions_map.get(eid, []),
            ai_cache_file=self.ai_cache_file,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_01_cross_exam_query_and_composite_key_isolation(self):
        """測試 1: 題庫跨考卷查詢、科目／考卷／題型／考點篩選與 exam_id+question_id 複合鍵識別"""
        # 確保測試隔離，不觸碰正式檔案路徑
        self.assertNotEqual(self.wrong_svc.storage_file, os.path.abspath(WRONG_QUESTIONS_FILE))
        self.assertNotEqual(self.practice_svc.answers_file, os.path.abspath(QUESTION_ANSWERS_FILE))
        self.assertNotEqual(self.practice_svc.records_file, os.path.abspath(PRACTICE_RECORDS_FILE))

        # 兩份不同考卷都有 q_1，必須以複合鍵清楚區分
        q_stat = self.practice_svc.get_question("exam-stat-001", "q_1")
        q_ds = self.practice_svc.get_question("exam-ds-002", "q_1")
        self.assertIsNotNone(q_stat)
        self.assertIsNotNone(q_ds)
        self.assertNotEqual(q_stat["question_ref"], q_ds["question_ref"])
        self.assertEqual(q_stat["subject"], "統計學(一)")
        self.assertIn("z-score", q_stat["stem"])
        self.assertEqual(q_stat["primary_topic"], "常態分配與 Z 分數")
        self.assertEqual(q_ds["subject"], "資料結構")
        self.assertIn("LIFO", q_ds["stem"])

        # 篩選能力檢查
        self.assertEqual(self.practice_svc.list_available_subjects(), ["統計學(一)", "資料結構"])
        self.assertEqual(len(self.practice_svc.list_questions(subject="統計學(一)")), 3)
        self.assertEqual(len(self.practice_svc.list_questions(exam_id="exam-ds-002")), 3)
        self.assertEqual(len(self.practice_svc.list_questions(question_type="選擇題")), 3)
        self.assertEqual(len(self.practice_svc.list_questions(question_type="計算題")), 1)
        self.assertEqual(len(self.practice_svc.list_questions(topic="Z 分數")), 1)
        self.assertIsNone(self.practice_svc.get_question("exam-missing", "q_1"))

    def test_02_mcq_verified_answer_auto_grading(self):
        """測試 2: 單選題具備已確認標準答案（is_verified=True）時可自動判分並區分答對／答錯"""
        ans = self.practice_svc.set_answer_key(
            "exam-stat-001",
            "q_1",
            "b",
            explanation="Z = (60 - 70) / 5 = -2.0",
            answer_source="teacher_key",
            is_verified=True,
        )
        self.assertTrue(ans["is_verified"])

        # 不同合法選項格式（'B', 'b) -2.0'）均應判為答對
        r_ok1 = self.practice_svc.submit_answer("exam-stat-001", "q_1", "B")
        self.assertEqual(r_ok1["grading_mode"], "auto_graded")
        self.assertTrue(r_ok1["is_correct"])
        self.assertEqual(r_ok1["standard_answer"], "b")
        self.assertIn("-2.0", r_ok1["explanation"])
        self.assertIsNone(r_ok1["wrong_question"])

        r_ok2 = self.practice_svc.submit_answer("exam-stat-001", "q_1", "b) -2.0")
        self.assertEqual(r_ok2["grading_mode"], "auto_graded")
        self.assertTrue(r_ok2["is_correct"])

        # 答錯應自動判分並收錄錯題本
        r_bad = self.practice_svc.submit_answer(
            "exam-stat-001", "q_1", "a", mistake_reason="正負號看反"
        )
        self.assertEqual(r_bad["grading_mode"], "auto_graded")
        self.assertFalse(r_bad["is_correct"])
        self.assertIsNotNone(r_bad["wrong_question"])
        self.assertEqual(r_bad["wrong_question"]["wrong_count"], 1)
        self.assertEqual(r_bad["wrong_question"]["last_user_answer"], "a")

    def test_03_unverified_answer_never_auto_grades_or_acts_as_standard(self):
        """測試 3: 使用者自行填寫預設未確認（is_verified=False），絕不可自動判分或當作標準答案"""
        draft = self.practice_svc.set_answer_key(
            "exam-stat-001",
            "q_2",
            "c",
            explanation="個人猜測",
            answer_source="user_manual",
        )
        self.assertFalse(draft["is_verified"])

        q = self.practice_svc.get_question("exam-stat-001", "q_2")
        self.assertFalse(q["has_verified_answer"])
        self.assertFalse(q["can_auto_grade"])
        self.assertEqual(q["answer_status"], "unverified")

        # 即使作答與未確認答案相同，也絕不可自動判分或回傳為標準答案
        res = self.practice_svc.submit_answer("exam-stat-001", "q_2", "c")
        self.assertEqual(res["grading_mode"], "unassessed")
        self.assertIsNone(res["is_correct"])
        self.assertEqual(res["evaluation_status"], "pending_self_eval")
        self.assertIsNone(res["standard_answer"])
        self.assertFalse(res["record"]["answer_verified_used"])
        self.assertIsNone(self.wrong_svc.get_wrong_question("exam-stat-001", "q_2"))

        # 拒絕非 bool 型別的 is_verified
        with self.assertRaises(PracticeValidationError):
            self.practice_svc.set_answer_key("exam-stat-001", "q_2", "c", is_verified="true")

        # 明確確認後才允許自動判分
        self.practice_svc.verify_answer_key("exam-stat-001", "q_2", verified=True)
        res_verified = self.practice_svc.submit_answer("exam-stat-001", "q_2", "c")
        self.assertEqual(res_verified["grading_mode"], "auto_graded")
        self.assertTrue(res_verified["is_correct"])

    def test_04_no_answer_key_mcq_supports_pending_and_self_eval(self):
        """測試 4: 無答案鍵之單選題可先記為未評估，或由使用者自評（未評估不得誤判對錯）"""
        # 1. 不提供自評 -> unassessed（不加入錯題本、不計對錯）
        res_pending = self.practice_svc.submit_answer("exam-ds-002", "q_1", "a")
        self.assertEqual(res_pending["grading_mode"], "unassessed")
        self.assertIsNone(res_pending["is_correct"])
        self.assertEqual(res_pending["evaluation_status"], "pending_self_eval")
        self.assertIsNone(self.wrong_svc.get_wrong_question("exam-ds-002", "q_1"))

        # 2. 事後補交自評（答錯）-> 轉為 self_eval 並收錄錯題本
        eval_res = self.practice_svc.submit_self_evaluation(
            res_pending["record"]["record_id"],
            is_correct=False,
            mistake_reason="把 FIFO 和 LIFO 搞混",
            notes="Stack 是 LIFO",
        )
        self.assertEqual(eval_res["record"]["grading_mode"], "self_eval")
        self.assertFalse(eval_res["record"]["is_correct"])
        self.assertIsNotNone(eval_res["wrong_question"])
        self.assertEqual(eval_res["wrong_question"]["mistake_reason"], "把 FIFO 和 LIFO 搞混")

        # 3. 一次提交即帶自評（答對）
        res_direct = self.practice_svc.submit_answer(
            "exam-ds-002", "q_1", "b", self_eval_is_correct=True
        )
        self.assertEqual(res_direct["grading_mode"], "self_eval")
        self.assertTrue(res_direct["is_correct"])

    def test_05_calculation_question_always_self_eval_never_auto_graded(self):
        """測試 5: 計算題即使有已確認參考解答也永遠採使用者自評，絕不假裝自動／AI 批改"""
        self.practice_svc.set_answer_key(
            "exam-stat-001",
            "q_25",
            "Cov(X,Y)=9.6",
            explanation="先算 E(X)=4, E(Y)=6，再算 Cov(X,Y)",
            answer_source="teacher_key",
            is_verified=True,
        )
        q_calc = self.practice_svc.get_question("exam-stat-001", "q_25")
        self.assertFalse(q_calc["can_auto_grade"])

        # 未自評時必須維持 unassessed，但可提供已確認參考解析供使用者自行核對
        r_un = self.practice_svc.submit_answer("exam-stat-001", "q_25", "Cov=9.6")
        self.assertEqual(r_un["grading_mode"], "unassessed")
        self.assertIsNone(r_un["is_correct"])
        self.assertFalse(r_un["record"]["answer_verified_used"])
        self.assertEqual(r_un["standard_answer"], "Cov(X,Y)=9.6")

        # 計算題自評答錯 -> 收錄錯題本並保存子題與表格快照
        r_wrong = self.practice_svc.submit_answer(
            "exam-stat-001",
            "q_25",
            "算成 8.0",
            self_eval_is_correct=False,
            mistake_reason="忘記減去 E(X)E(Y)",
        )
        self.assertEqual(r_wrong["grading_mode"], "self_eval")
        self.assertFalse(r_wrong["is_correct"])
        wrong_item = r_wrong["wrong_question"]
        self.assertEqual(len(wrong_item["snapshot"]["sub_questions"]), 2)
        self.assertEqual(len(wrong_item["snapshot"]["tables"]), 1)

    def test_06_other_question_types_reliable_tf_vs_essay_self_eval(self):
        """測試 6: 其他題型僅在有已確認答案且判斷可靠（是非題）時自動判分；問答題一律自評"""
        self.practice_svc.set_answer_key("exam-ds-002", "q_2", "True", is_verified=True)
        self.practice_svc.set_answer_key("exam-ds-002", "q_3", "Stack=LIFO, Queue=FIFO", is_verified=True)

        r_tf_ok = self.practice_svc.submit_answer("exam-ds-002", "q_2", "對")
        self.assertEqual(r_tf_ok["grading_mode"], "auto_graded")
        self.assertTrue(r_tf_ok["is_correct"])

        r_tf_bad = self.practice_svc.submit_answer("exam-ds-002", "q_2", "X")
        self.assertEqual(r_tf_bad["grading_mode"], "auto_graded")
        self.assertFalse(r_tf_bad["is_correct"])

        # 問答題不可靠字串自動判分 -> 維持自評／未評估
        r_essay = self.practice_svc.submit_answer("exam-ds-002", "q_3", "Stack=LIFO, Queue=FIFO")
        self.assertEqual(r_essay["grading_mode"], "unassessed")
        self.assertIsNone(r_essay["is_correct"])

    def test_07_duplicate_wrong_answers_deduplicate_and_increment_wrong_count(self):
        """測試 7: 同一題重複答錯不產生重複紀錄，正確累加 wrong_count；跨考卷同 q_1 獨立保存"""
        self.practice_svc.set_answer_key("exam-stat-001", "q_1", "b", is_verified=True)
        self.practice_svc.set_answer_key("exam-ds-002", "q_1", "b", is_verified=True)

        # exam-stat-001::q_1 連錯 3 次
        w1 = self.practice_svc.submit_answer("exam-stat-001", "q_1", "a")["wrong_question"]
        w2 = self.practice_svc.submit_answer("exam-stat-001", "q_1", "c")["wrong_question"]
        w3 = self.practice_svc.submit_answer("exam-stat-001", "q_1", "d")["wrong_question"]

        self.assertEqual(w1["wrong_id"], w2["wrong_id"])
        self.assertEqual(w2["wrong_id"], w3["wrong_id"])
        self.assertEqual(w3["wrong_count"], 3)
        self.assertEqual(w3["last_user_answer"], "d")

        # exam-ds-002::q_1 答錯 1 次（不得與 exam-stat-001::q_1 混淆）
        w_ds = self.practice_svc.submit_answer("exam-ds-002", "q_1", "a")["wrong_question"]
        self.assertNotEqual(w_ds["wrong_id"], w1["wrong_id"])
        self.assertEqual(w_ds["wrong_count"], 1)

        all_wrongs = self.wrong_svc.list_wrong_questions()
        self.assertEqual(len(all_wrongs), 2)

    def test_08_wrong_question_status_notes_reason_update_and_delete(self):
        """測試 8: 錯題狀態（待複習／複習中／已掌握）、筆記與錯因修改，以及安全刪除"""
        res = self.wrong_svc.record_wrong_question(
            "exam-stat-001",
            "q_1",
            subject="統計學(一)",
            question_data=self.questions_map["exam-stat-001"][0],
            last_user_answer="a",
        )
        wid = res["item"]["wrong_id"]
        self.assertEqual(res["item"]["status"], "待複習")

        updated = self.wrong_svc.update_wrong_question(
            wid,
            mistake_reason="標準差代入錯誤",
            notes="複習第 12 頁公式",
            status="複習中",
        )
        self.assertEqual(updated["mistake_reason"], "標準差代入錯誤")
        self.assertEqual(updated["notes"], "複習第 12 頁公式")
        self.assertEqual(updated["status"], "複習中")

        mastered = self.wrong_svc.update_status(wid, "已掌握")
        self.assertEqual(mastered["status"], "已掌握")

        # 無效狀態必須拒絕
        with self.assertRaises(WrongQuestionValidationError):
            self.wrong_svc.update_status(wid, "不存在的狀態")

        # 若已掌握後再次答錯，應自動重開為「待複習」且 wrong_count=2
        reopened = self.wrong_svc.record_wrong_question(
            "exam-stat-001", "q_1", last_user_answer="c"
        )["item"]
        self.assertEqual(reopened["status"], "待複習")
        self.assertEqual(reopened["wrong_count"], 2)

        # 刪除錯題紀錄，不影響原題庫
        del_res = self.wrong_svc.delete_wrong_question(wid)
        self.assertTrue(del_res["deleted"])
        self.assertIsNone(self.wrong_svc.get_wrong_question_by_id(wid))
        self.assertIsNotNone(self.practice_svc.get_question("exam-stat-001", "q_1"))

        with self.assertRaises(WrongQuestionNotFoundError):
            self.wrong_svc.delete_wrong_question(wid)

    def test_09_practice_records_persistence_and_reload(self):
        """測試 9: 練習紀錄、答案鍵與錯題資料持久化至磁碟，重新建構 Service 後完整讀取"""
        self.practice_svc.set_answer_key(
            "exam-stat-001", "q_1", "b", explanation="Z=-2", is_verified=True
        )
        self.practice_svc.submit_answer("exam-stat-001", "q_1", "a")
        self.practice_svc.submit_answer("exam-stat-001", "q_1", "b")

        # 模擬程式重啟：全新實例讀取同一批 JSON 檔案
        reloaded_wrong = WrongQuestionService(storage_file=self.wrong_file)
        reloaded_practice = PracticeService(
            answers_file=self.answers_file,
            records_file=self.records_file,
            wrong_question_service=reloaded_wrong,
            exams_loader=lambda: self.exams,
            questions_loader=lambda eid: self.questions_map.get(eid, []),
            ai_cache_file=self.ai_cache_file,
        )

        # 兩次作答皆應獨立保留，不可互蓋
        recs = reloaded_practice.list_practice_records(
            question_ref=make_question_ref("exam-stat-001", "q_1")
        )
        self.assertEqual(len(recs), 2)
        self.assertTrue(reloaded_practice.get_answer_key("exam-stat-001", "q_1")["is_verified"])
        w_item = reloaded_wrong.get_wrong_question("exam-stat-001", "q_1")
        self.assertIsNotNone(w_item)
        self.assertEqual(w_item["wrong_count"], 1)

    def test_10_snapshot_fallback_when_original_exam_or_question_missing(self):
        """測試 10: 原始考卷或題目已被刪除時，仍可透過錯題保存之快照正常顯示與重新練習"""
        self.practice_svc.set_answer_key("exam-stat-001", "q_1", "b", is_verified=True)
        self.practice_svc.submit_answer("exam-stat-001", "q_1", "a")
        self.practice_svc.submit_answer(
            "exam-stat-001", "q_25", "算錯", self_eval_is_correct=False
        )

        # 建立原始考卷與題目已全部消失的 PracticeService
        orphan_practice = PracticeService(
            answers_file=self.answers_file,
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
            ai_cache_file=self.ai_cache_file,
        )

        # 原題查詢為 None，但 resolve_question_for_display 應自動啟用快照
        self.assertIsNone(orphan_practice.get_question("exam-stat-001", "q_1"))
        snap_q1 = orphan_practice.resolve_question_for_display("exam-stat-001", "q_1")
        self.assertIsNotNone(snap_q1)
        self.assertTrue(snap_q1["using_snapshot"])
        self.assertFalse(snap_q1["source_available"])
        self.assertIn("z-score", snap_q1["stem"])
        self.assertEqual(len(snap_q1["options"]), 4)
        self.assertEqual(snap_q1["page"], 1)
        self.assertEqual(snap_q1["display_number"], "一、選擇題 - 第 1 題")

        # 錯題重練抽題與作答皆可透過快照正常完成
        retry_pool = orphan_practice.draw_practice_questions(mode="wrong_retry")
        self.assertEqual(len(retry_pool), 2)
        self.assertTrue(all(q["using_snapshot"] for q in retry_pool))

        retry_res = orphan_practice.submit_answer(
            "exam-stat-001", "q_1", "b", practice_mode="wrong_retry"
        )
        self.assertEqual(retry_res["grading_mode"], "auto_graded")
        self.assertTrue(retry_res["is_correct"])
        self.assertTrue(retry_res["record"]["using_snapshot"])

    def test_11_wrong_retry_updates_wrong_record_and_status(self):
        """測試 11: 錯題重新練習後正確更新 retry_count、correct_retry_count、wrong_count 與複習狀態"""
        self.practice_svc.set_answer_key("exam-stat-001", "q_1", "b", is_verified=True)
        # 首次練習答錯 -> 加入錯題本（待複習, wrong_count=1）
        self.practice_svc.submit_answer("exam-stat-001", "q_1", "a")
        w0 = self.wrong_svc.get_wrong_question("exam-stat-001", "q_1")
        self.assertEqual(w0["status"], "待複習")
        self.assertEqual(w0["wrong_count"], 1)

        # 抽出錯題重練並答對 -> 推進為「複習中」、retry_count=1、correct_retry_count=1
        drawn = self.practice_svc.draw_practice_questions(mode="wrong_retry", subject="統計學(一)")
        self.assertEqual(len(drawn), 1)
        res_retry_ok = self.practice_svc.submit_answer(
            "exam-stat-001", "q_1", "b", practice_mode="wrong_retry"
        )
        self.assertTrue(res_retry_ok["is_correct"])
        w1 = res_retry_ok["wrong_question"]
        self.assertEqual(w1["status"], "複習中")
        self.assertEqual(w1["retry_count"], 1)
        self.assertEqual(w1["correct_retry_count"], 1)
        self.assertEqual(w1["wrong_count"], 1)

        # 再次重練又答錯 -> retry_count=2、wrong_count=2
        res_retry_bad = self.practice_svc.submit_answer(
            "exam-stat-001", "q_1", "c", practice_mode="wrong_retry"
        )
        w2 = res_retry_bad["wrong_question"]
        self.assertEqual(w2["retry_count"], 2)
        self.assertEqual(w2["wrong_count"], 2)

        # 練習紀錄應完整保存 3 筆獨立紀錄
        self.assertEqual(len(self.practice_svc.list_practice_records()), 3)

    def test_12_separated_statistics_auto_graded_vs_self_eval_vs_unassessed(self):
        """測試 12: 自動判分與自評統計分開計算，未評估題目不得計入答對、答錯或正確率分母"""
        self.practice_svc.set_answer_key("exam-stat-001", "q_1", "b", is_verified=True)

        # 3 筆自動判分（2 對 1 錯 -> 66.67%）
        self.practice_svc.submit_answer("exam-stat-001", "q_1", "b")
        self.practice_svc.submit_answer("exam-stat-001", "q_1", "B")
        self.practice_svc.submit_answer("exam-stat-001", "q_1", "a")

        # 2 筆使用者自評（1 對 1 錯 -> 50.0%）
        self.practice_svc.submit_answer("exam-stat-001", "q_25", "算對", self_eval_is_correct=True)
        self.practice_svc.submit_answer("exam-stat-001", "q_25", "算錯", self_eval_is_correct=False)

        # 2 筆未評估（無答案鍵單選 + 計算題未自評）
        self.practice_svc.submit_answer("exam-ds-002", "q_1", "b")
        self.practice_svc.submit_answer("exam-stat-001", "q_25", "先略過")

        stats = self.practice_svc.get_practice_stats()
        self.assertEqual(stats["total_attempts"], 7)
        self.assertEqual(stats["unassessed_count"], 2)

        self.assertEqual(stats["auto_graded"]["total"], 3)
        self.assertEqual(stats["auto_graded"]["correct"], 2)
        self.assertEqual(stats["auto_graded"]["wrong"], 1)
        self.assertAlmostEqual(stats["auto_graded"]["accuracy_rate"], 66.67, places=2)

        self.assertEqual(stats["self_eval"]["total"], 2)
        self.assertEqual(stats["self_eval"]["correct"], 1)
        self.assertEqual(stats["self_eval"]["wrong"], 1)
        self.assertAlmostEqual(stats["self_eval"]["accuracy_rate"], 50.0, places=2)

        # combined_evaluated 僅含已評估之 5 題（不含 2 筆未評估）
        self.assertEqual(stats["combined_evaluated"]["total"], 5)
        self.assertEqual(stats["combined_evaluated"]["correct"], 3)
        self.assertEqual(stats["combined_evaluated"]["wrong"], 2)
        self.assertAlmostEqual(stats["combined_evaluated"]["accuracy_rate"], 60.0, places=2)

    def test_13_corrupt_json_backup_recovery_and_write_failure_safety(self):
        """測試 13: JSON 損毀自動隔離備份與安全復原；寫入失敗與讀取權限錯誤皆不破壞原檔"""
        # 1. 三個檔案全寫入損毀內容 -> 讀取應自動備份壞檔並回復空預設結構
        for path in (self.wrong_file, self.answers_file, self.records_file):
            with open(path, "w", encoding="utf-8") as f:
                f.write("{broken-json!!!")

        self.assertEqual(self.wrong_svc.list_wrong_questions(), [])
        self.assertEqual(self.practice_svc.list_answer_keys(), [])
        self.assertEqual(self.practice_svc.list_practice_records(), [])

        self.assertIsNotNone(self.wrong_svc.last_corrupt_backup)
        self.assertTrue(os.path.exists(self.wrong_svc.last_corrupt_backup))
        self.assertIsNotNone(self.practice_svc.last_corrupt_backups["answers"])
        self.assertTrue(os.path.exists(self.practice_svc.last_corrupt_backups["answers"]))
        self.assertIsNotNone(self.practice_svc.last_corrupt_backups["records"])
        self.assertTrue(os.path.exists(self.practice_svc.last_corrupt_backups["records"]))

        # 2. 先成功寫入一筆正常資料，再模擬 os.replace 寫入失敗 -> 原檔完整保留且不殘留 .tmp.
        self.wrong_svc.record_wrong_question(
            "exam-stat-001", "q_1", subject="統計學(一)", last_user_answer="a"
        )
        with patch("src.data.wrong_question_service.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.wrong_svc.record_wrong_question(
                    "exam-stat-001", "q_2", subject="統計學(一)", last_user_answer="b"
                )

        # 驗證原檔完好無損（q_1 仍在）且無殘留 .tmp.
        self.assertEqual(len(self.wrong_svc.list_wrong_questions()), 1)
        self.assertIsNotNone(self.wrong_svc.get_wrong_question("exam-stat-001", "q_1"))
        leftover_tmps = [f for f in os.listdir(self.temp_dir) if ".tmp." in f]
        self.assertEqual(leftover_tmps, [])

        # 3. 讀取發生 PermissionError 時必須原樣拋出，絕不誤備份或刪除正常原檔
        with patch("builtins.open", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                self.wrong_svc.list_wrong_questions()
        self.assertTrue(os.path.exists(self.wrong_file))


if __name__ == "__main__":
    unittest.main()
