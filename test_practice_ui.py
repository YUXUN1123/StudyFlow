# test_practice_ui.py
"""StudyFlow Sprint 1 — Step 3 測試：個人化練習 UI、答案鍵管理與錯題精確重練閉環"""

import os
import shutil
import sys
import tempfile
import unittest

import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import app as studyflow_app
from src.data.practice_service import PracticeService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.mistakes import MistakesController
from src.ui.pages.practice import (
    ALL_EXAMS_LABEL,
    ALL_QTYPES_LABEL,
    ALL_SUBJECTS_LABEL,
    MODE_EXAM_LABEL,
    MODE_WRONG_LABEL,
    WRONG_FILTER_ACTIVE,
    WRONG_FILTER_PENDING,
    PracticeController,
    compute_session_summary,
    render_practice_page,
)


def _build_bank():
    exams = [
        {
            "id": "exam-stat-a",
            "filename": "113_1統計學(一)期中考.pdf",
            "subject": "統計學(一)",
            "teacher": "皮世明",
            "year": "113 學年度",
            "exam_type": "期中考",
            "created_at": "2026-11-29 20:48:31",
        },
        {
            "id": "exam-stat-b",
            "filename": "113_1統計學(一)期中考.pdf",  # 故意同名但不同科目與上傳日期，驗證考卷選單可區辨
            "subject": "統計學",
            "teacher": "皮世明",
            "year": "113 學年度",
            "exam_type": "期中考",
            "created_at": "2026-11-30 00:39:37",
        },
        {
            "id": "exam-ds-1",
            "filename": "113_1資料結構期中考.pdf",
            "subject": "資料結構",
            "teacher": "林教授",
            "year": "113 學年度",
            "exam_type": "期中考",
            "created_at": "2026-12-01 10:00:00",
        },
    ]
    q_map = {
        "exam-stat-a": [
            {
                "id": "q_1",
                "index": 1,
                "section": "一、選擇題",
                "number": "1",
                "display_number": "一、選擇題 - 第 1 題",
                "score": "(2%)",
                "stem": "If mean=70 and sd=5, what is the z-score of 60?",
                "options": ["a) 2.0", "b) -2.0", "c) 0.5", "d) -0.5"],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "選擇題",
                "page": 1,
            },
            {
                "id": "q_2",
                "index": 2,
                "section": "一、選擇題",
                "number": "2",
                "display_number": "一、選擇題 - 第 2 題",
                "score": "(2%)",
                "stem": "When A and B are independent, P(A and B) equals:",
                "options": ["a) P(A)+P(B)", "b) P(A)*P(B)", "c) 0", "d) 1"],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "選擇題",
                "page": 1,
            },
            {
                "id": "q_25",
                "index": 25,
                "section": "二、計算題",
                "number": "5",
                "display_number": "二、計算題 - 第 5 題 (10%)",
                "score": "(10%)",
                "stem": "Compute the covariance and portfolio standard deviation.",
                "options": [],
                "sub_questions": [
                    {"sub_number": "(1)", "text": "Compute covariance. (5%)", "score": "(5%)"},
                    {"sub_number": "(2)", "text": "Compute std dev. (5%)", "score": "(5%)"},
                ],
                "tables": [
                    {
                        "headers": ["Prob.", "Condition", "X", "Y"],
                        "rows": [["0.3", "Recession", "$0", "$2"]],
                        "needs_review": False,
                    }
                ],
                "formulas": [{"raw_text": "Cov(X,Y) = E[XY] - E[X]E[Y]", "note": ""}],
                "question_type": "計算題",
                "page": 3,
            },
        ],
        "exam-stat-b": [
            {
                "id": "q_1",
                "index": 1,
                "section": "一、選擇題",
                "number": "1",
                "display_number": "一、選擇題 - 第 1 題",
                "score": "(2%)",
                "stem": "Duplicate upload exam question 1.",
                "options": ["a) 1", "b) 2", "c) 3", "d) 4"],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "選擇題",
                "page": 1,
            }
        ],
        "exam-ds-1": [
            {
                "id": "q_1",
                "index": 1,
                "section": "一、選擇題",
                "number": "1",
                "display_number": "一、選擇題 - 第 1 題",
                "score": "(2%)",
                "stem": "Which data structure follows LIFO?",
                "options": ["a) Queue", "b) Stack", "c) Tree", "d) Graph"],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "選擇題",
                "page": 1,
            },
            {
                "id": "q_2",
                "index": 2,
                "section": "二、是非題",
                "number": "2",
                "display_number": "二、是非題 - 第 2 題",
                "score": "(2%)",
                "stem": "Stack push runs in O(1).",
                "options": [],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "是非題",
                "page": 2,
            },
        ],
    }
    return exams, q_map


class TestPracticeUI(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_practice_ui_")
        self.wrong_file = os.path.join(self.temp_dir, "wrong_questions.json")
        self.answers_file = os.path.join(self.temp_dir, "question_answers.json")
        self.records_file = os.path.join(self.temp_dir, "practice_records.json")

        self.exams, self.q_map = _build_bank()
        self.wrong_svc = WrongQuestionService(storage_file=self.wrong_file)
        self.practice_svc = PracticeService(
            answers_file=self.answers_file,
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: self.exams,
            questions_loader=lambda eid: self.q_map.get(eid, []),
            ai_cache_file=os.path.join(self.temp_dir, "no_cache.json"),
        )
        self.ctrl = PracticeController(
            practice_service=self.practice_svc,
            wrong_service=self.wrong_svc,
        )
        self.mistakes_ctrl = MistakesController(
            wrong_service=self.wrong_svc,
            practice_service=self.practice_svc,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_01_page_and_app_build_succeeds(self):
        """測試 1: 個人化練習頁面與 app.build_app() 皆可正常建構掛接"""
        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["首頁", "個人化練習", "錯題管理"], value="首頁")
            target_state = gr.State(value=None)
            container = render_practice_page(
                app_blocks=demo,
                nav_radio=nav,
                page_name="個人化練習",
                controller=self.ctrl,
                practice_target_state=target_state,
            )
            self.assertIsNotNone(container)

        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)

    def test_02_exam_practice_mode_filters_and_distinguishable_exam_labels(self):
        """測試 2: 考卷練習模式支援科目／指定考卷／題型／題數篩選，且同名考卷選單標籤清楚區辨"""
        opts = self.ctrl.get_filter_options()
        labels = [lbl for lbl, _ in opts["exam_choices"]]
        # 兩份同名統計考卷必須顯示不同科目與日期以供辨識
        stat_labels = [l for l in labels if "113_1統計學(一)期中考.pdf" in l]
        self.assertEqual(len(stat_labels), 2)
        self.assertNotEqual(stat_labels[0], stat_labels[1])
        self.assertTrue(any("[統計學(一)]" in l and "113 學年度" in l for l in stat_labels))
        self.assertTrue(any("[統計學]" in l and "2026-11-30" in l for l in stat_labels))

        # 依指定考卷＋題型＋題數抽題
        v = self.ctrl.start_exam_practice(
            subject_filter="統計學(一)",
            exam_id_filter="exam-stat-a",
            qtype_filter="選擇題",
            count_choice="1",
        )
        self.assertTrue(v["has_active_session"])
        self.assertEqual(len(v["session"]["slots"]), 1)
        self.assertEqual(v["session"]["slots"][0]["question_ref"], "exam-stat-a::q_1")

    def test_03_wrong_retry_mode_filters_and_skips_deleted_or_unresolvable(self):
        """測試 3: 錯題重練模式依科目與複習狀態抽題，保留原 exam_id+question_id 且略過已刪或空白無效錯題"""
        self.practice_svc.submit_answer("exam-stat-a", "q_1", "a", self_eval_is_correct=False)
        self.practice_svc.submit_answer("exam-ds-1", "q_1", "a", self_eval_is_correct=False)
        # 人為加入一筆無法解析的空白孤兒錯題（原題不存在且快照空白）
        self.wrong_svc.record_wrong_question(
            "exam-gone", "q_99", subject="統計學(一)", question_data={}
        )
        # 刪除 ds q_1 後不應再被抽到
        ds_wid = self.wrong_svc.get_wrong_question("exam-ds-1", "q_1")["wrong_id"]
        self.wrong_svc.delete_wrong_question(ds_wid)

        v = self.ctrl.start_wrong_retry(
            subject_filter="統計學(一)",
            status_filter_label=WRONG_FILTER_PENDING,
            count_choice="10",
        )
        self.assertTrue(v["has_active_session"])
        self.assertEqual(len(v["session"]["slots"]), 1)
        self.assertEqual(v["session"]["slots"][0]["exam_id"], "exam-stat-a")
        self.assertEqual(v["session"]["slots"][0]["question_id"], "q_1")

    def test_04_one_question_at_a_time_display_and_progress_indicator(self):
        """測試 4: 逐題顯示（含進度第 1 / 3 題、選項、子題、表格、公式），不一次塞入整份考卷"""
        v1 = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="全部")
        self.assertIn("第 1 / 3 題", v1["question_html"])
        self.assertIn("z-score of 60", v1["question_html"])
        self.assertNotIn("Compute the covariance", v1["question_html"])
        self.assertTrue(v1["is_mcq_or_tf"])
        self.assertEqual(len(v1["radio_choices"]), 4)

        # 切到第 3 題（計算題）確認子題、表格、公式與文字作答區
        v3 = self.ctrl.navigate_question(v1["session"], 2)
        self.assertIn("第 3 / 3 題", v3["question_html"])
        self.assertIn("Compute covariance", v3["question_html"])
        self.assertIn("Recession", v3["question_html"])
        self.assertIn("Cov(X,Y)", v3["question_html"])
        self.assertFalse(v3["is_mcq_or_tf"])

    def test_05_verified_answer_auto_grading_in_ui(self):
        """測試 5: 已確認答案之單選題自動判分（答對／答錯正確顯示結果與解析）"""
        self.practice_svc.set_answer_key(
            "exam-stat-a", "q_1", "b", explanation="Z=(60-70)/5=-2", is_verified=True
        )
        v = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="1")
        self.assertTrue(v["can_auto_grade"])
        self.assertTrue(v["show_auto_submit"])
        self.assertFalse(v["show_self_eval"])

        res = self.ctrl.submit_current_answer(v["session"], "b) -2.0", "", action="auto")
        self.assertIn("自動判分結果：答對", res["feedback_html"])
        self.assertIn("Z=(60-70)/5=-2", res["feedback_html"])
        self.assertTrue(res["already_evaluated"])
        self.assertFalse(res["show_auto_submit"])

    def test_06_unverified_answer_uses_self_eval_and_hides_draft_as_standard(self):
        """測試 6: 未確認答案之單選題改採自評，絕不自動判分或當作標準答案顯示"""
        self.practice_svc.set_answer_key(
            "exam-stat-a", "q_1", "b", explanation="未確認草稿", is_verified=False
        )
        v = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="1")
        self.assertFalse(v["can_auto_grade"])
        self.assertFalse(v["show_auto_submit"])
        self.assertTrue(v["show_self_eval"])
        self.assertIn("答案未確認", v["question_html"])

        res = self.ctrl.submit_current_answer(v["session"], "b) -2.0", "", action="self_correct")
        self.assertIn("使用者自評：我答對了", res["feedback_html"])
        self.assertNotIn("已確認參考解答", res["feedback_html"])
        recs = self.practice_svc.list_practice_records()
        self.assertEqual(recs[0]["grading_mode"], "self_eval")

    def test_07_calculation_question_uses_self_eval_never_auto_grades(self):
        """測試 7: 計算題永遠使用自評，即使有已確認參考解答也不假裝自動或 AI 批改"""
        self.practice_svc.set_answer_key(
            "exam-stat-a", "q_25", "Cov=9.6", explanation="依定義展開", is_verified=True
        )
        v = self.ctrl.start_exam_practice(
            exam_id_filter="exam-stat-a", qtype_filter="計算題", count_choice="1"
        )
        self.assertFalse(v["can_auto_grade"])
        self.assertTrue(v["show_self_eval"])
        self.assertFalse(v["show_auto_submit"])

        res = self.ctrl.submit_current_answer(
            v["session"], None, "算成 8.0", action="self_wrong", mistake_reason="減錯期望值"
        )
        self.assertIn("使用者自評：我答錯了", res["feedback_html"])
        self.assertIn("Cov=9.6", res["feedback_html"])
        w = self.wrong_svc.get_wrong_question("exam-stat-a", "q_25")
        self.assertIsNotNone(w)
        self.assertEqual(w["mistake_reason"], "減錯期望值")

    def test_08_unassessed_saves_record_without_adding_to_wrong_book(self):
        """測試 8: 暫不評估僅保存練習紀錄，不加入錯題本，亦不計入正確率"""
        v = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="1")
        res = self.ctrl.submit_current_answer(v["session"], "a) 2.0", "", action="unassessed")
        self.assertIn("暫不評估", res["feedback_html"])
        self.assertFalse(res["already_evaluated"])
        self.assertIsNone(self.wrong_svc.get_wrong_question("exam-stat-a", "q_1"))
        self.assertEqual(len(self.practice_svc.list_practice_records()), 1)
        self.assertIsNone(self.practice_svc.list_practice_records()[0]["is_correct"])

    def test_09_wrong_answer_automatically_added_and_deduplicated_in_wrong_book(self):
        """測試 9: 自動判分錯誤或自評答錯加入錯題本，重複答錯僅累加 wrong_count 不重複新增"""
        self.practice_svc.set_answer_key("exam-stat-a", "q_1", "b", is_verified=True)
        # 第一次練習答錯
        v1 = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="1")
        self.ctrl.submit_current_answer(v1["session"], "a) 2.0", "", action="auto")
        # 第二次新開練習再答錯同一題
        v2 = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="1")
        self.ctrl.submit_current_answer(v2["session"], "c) 0.5", "", action="auto")

        wrongs = self.wrong_svc.list_wrong_questions()
        self.assertEqual(len(wrongs), 1)
        self.assertEqual(wrongs[0]["wrong_count"], 2)

    def test_10_duplicate_submit_clicks_do_not_duplicate_practice_records(self):
        """測試 10: 同一題重複點擊提交（含自動判分、自評與暫不評估）絕不重複寫入作答紀錄"""
        self.practice_svc.set_answer_key("exam-stat-a", "q_1", "b", is_verified=True)
        v = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="2")

        # 1. 第 1 題自動判分連續點擊提交 3 次 -> 只應寫入 1 筆紀錄
        r1 = self.ctrl.submit_current_answer(v["session"], "a) 2.0", "", action="auto")
        r2 = self.ctrl.submit_current_answer(r1["session"], "a) 2.0", "", action="auto")
        r3 = self.ctrl.submit_current_answer(r2["session"], "b) -2.0", "", action="auto")
        self.assertEqual(len(self.practice_svc.list_practice_records()), 1)
        self.assertEqual(self.wrong_svc.get_wrong_question("exam-stat-a", "q_1")["wrong_count"], 1)
        self.assertIn("不重複保存", r3["feedback_html"])

        # 2. 第 2 題暫不評估連續點 2 次 -> 仍只寫入 1 筆；事後補評改為原位更新（總紀錄仍為 2 筆）
        v2 = self.ctrl.navigate_question(r3["session"], 1)
        u1 = self.ctrl.submit_current_answer(v2["session"], "a) P(A)+P(B)", "", action="unassessed")
        u2 = self.ctrl.submit_current_answer(u1["session"], "a) P(A)+P(B)", "", action="unassessed")
        self.assertEqual(len(self.practice_svc.list_practice_records()), 2)
        self.assertIn("不重複保存", u2["feedback_html"])

        u3 = self.ctrl.submit_current_answer(u2["session"], "a) P(A)+P(B)", "", action="self_wrong")
        self.assertEqual(len(self.practice_svc.list_practice_records()), 2)
        self.assertTrue(u3["already_evaluated"])

    def test_11_prev_next_navigation_and_finish_session(self):
        """測試 11: 上一題、下一題按鈕邊界狀態正確，且結束練習呈現摘要"""
        v1 = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="2")
        self.assertFalse(v1["can_prev"])
        self.assertTrue(v1["can_next"])

        v2 = self.ctrl.navigate_question(v1["session"], 1)
        self.assertTrue(v2["can_prev"])
        self.assertFalse(v2["can_next"])
        self.assertIn("第 2 / 2 題", v2["question_html"])

        v_back = self.ctrl.navigate_question(v2["session"], -1)
        self.assertIn("第 1 / 2 題", v_back["question_html"])

        v_done = self.ctrl.finish_session(v_back["session"])
        self.assertIn("本次練習摘要", v_done["summary_html"])

    def test_12_session_summary_keeps_auto_accuracy_and_self_eval_strictly_separate(self):
        """測試 12: 練習摘要將自動判分正確率、自評答對／答錯、待評估與更新錯題數分開計算"""
        self.practice_svc.set_answer_key("exam-stat-a", "q_1", "b", is_verified=True)
        self.practice_svc.set_answer_key("exam-ds-1", "q_2", "True", is_verified=True)

        # 建立 4 題綜合工作階段（2 自動判分、1 自評對、1 暫不評估）
        v = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="全部")
        # Q1: 自動判分答錯
        v = self.ctrl.submit_current_answer(v["session"], "a) 2.0", "", action="auto")
        # Q2: 無答案鍵 -> 暫不評估
        v = self.ctrl.navigate_question(v["session"], 1)
        v = self.ctrl.submit_current_answer(v["session"], "b) P(A)*P(B)", "", action="unassessed")
        # Q3 (計算題): 自評答對
        v = self.ctrl.navigate_question(v["session"], 1)
        v = self.ctrl.submit_current_answer(v["session"], None, "步驟完整", action="self_correct")

        done = self.ctrl.finish_session(v["session"])
        summary = compute_session_summary(done["session"])
        self.assertEqual(summary["total_questions"], 3)
        self.assertEqual(summary["answered_count"], 3)
        self.assertEqual(summary["auto_total"], 1)
        self.assertEqual(summary["auto_correct"], 0)
        self.assertEqual(summary["auto_accuracy"], 0.0)
        self.assertEqual(summary["self_correct"], 1)
        self.assertEqual(summary["self_wrong"], 0)
        self.assertEqual(summary["pending_count"], 1)
        self.assertEqual(summary["wrong_updated_count"], 1)
        self.assertIn("與自動判分分開統計", done["summary_html"])
        self.assertIn("自動判分正確率：0.0%", done["summary_html"])

    def test_13_targeted_wrong_retry_from_mistakes_page_loads_exact_question(self):
        """測試 13: 由錯題管理頁點擊重新練習，精確載入該指定錯題（不隨機抽題），答對後更新複習資訊"""
        self.practice_svc.set_answer_key("exam-stat-a", "q_1", "b", is_verified=True)
        self.practice_svc.submit_answer("exam-stat-a", "q_1", "a")
        self.practice_svc.submit_answer("exam-ds-1", "q_1", "a", self_eval_is_correct=False)

        ds_wid = self.wrong_svc.get_wrong_question("exam-ds-1", "q_1")["wrong_id"]
        target_info = self.mistakes_ctrl.prepare_retry_target(ds_wid)
        self.assertTrue(target_info["ok"])
        self.assertEqual(target_info["wrong_id"], ds_wid)

        # 精確啟動重練：必須只載入 exam-ds-1::q_1 這 1 題，不會混入 exam-stat-a::q_1
        v = self.ctrl.start_targeted_wrong_retry(target_info["wrong_id"])
        self.assertTrue(v["has_active_session"])
        self.assertEqual(v["mode_label"], MODE_WRONG_LABEL)
        self.assertEqual(len(v["session"]["slots"]), 1)
        self.assertEqual(v["session"]["slots"][0]["question_ref"], "exam-ds-1::q_1")
        self.assertIn("Which data structure follows LIFO?", v["question_html"])

        # 重練答對 -> 更新 retry_count 與狀態為「複習中」
        done_retry = self.ctrl.submit_current_answer(v["session"], "b) Stack", "", action="self_correct")
        self.assertTrue(done_retry["already_evaluated"])
        updated_wrong = self.wrong_svc.get_wrong_question("exam-ds-1", "q_1")
        self.assertEqual(updated_wrong["retry_count"], 1)
        self.assertEqual(updated_wrong["correct_retry_count"], 1)
        self.assertEqual(updated_wrong["status"], "複習中")

    def test_14_answer_key_edit_resets_verified_to_unverified_and_never_copies_user_answer(self):
        """測試 14: 答案鍵預設未確認、確認後才啟用自動判分、修改已確認答案會重設回未確認，且不自動帶入使用者作答"""
        v = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="1")
        self.assertEqual(v["ak_answer"], "")
        self.assertFalse(v["can_verify_ak"])

        # 1. 儲存答案鍵 -> 預設未確認
        v_saved = self.ctrl.save_current_answer_key(v["session"], "b", "公式推導", "teacher_key")
        self.assertFalse(v_saved["can_auto_grade"])
        self.assertTrue(v_saved["can_verify_ak"])
        self.assertFalse(self.practice_svc.get_answer_key("exam-stat-a", "q_1")["is_verified"])

        # 2. 明確確認 -> 啟用自動判分
        v_ver = self.ctrl.verify_current_answer_key(v_saved["session"])
        self.assertTrue(v_ver["can_auto_grade"])
        self.assertFalse(v_ver["can_verify_ak"])
        self.assertTrue(self.practice_svc.get_answer_key("exam-stat-a", "q_1")["is_verified"])

        # 3. 修改已確認答案鍵 -> 必須重設回未確認狀態，自動判分停用
        v_mod = self.ctrl.save_current_answer_key(v_ver["session"], "c", "更正說明", "user_manual")
        self.assertFalse(v_mod["can_auto_grade"])
        self.assertTrue(v_mod["can_verify_ak"])
        self.assertFalse(self.practice_svc.get_answer_key("exam-stat-a", "q_1")["is_verified"])

    def test_15_empty_question_bank_and_empty_wrong_book_states(self):
        """測試 15: 空題庫與空錯題本皆呈現清楚合理的空狀態提示"""
        empty_practice = PracticeService(
            answers_file=self.answers_file,
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
        )
        empty_ctrl = PracticeController(
            practice_service=empty_practice, wrong_service=self.wrong_svc
        )

        v_exam_empty = empty_ctrl.render_current_state(None, mode_label=MODE_EXAM_LABEL)
        self.assertIn("目前題庫尚無已切割之考題", v_exam_empty["question_html"])
        v_exam_start = empty_ctrl.start_exam_practice()
        self.assertFalse(v_exam_start["has_active_session"])

        v_wrong_empty = empty_ctrl.render_current_state(None, mode_label=MODE_WRONG_LABEL)
        self.assertIn("目前錯題本為空", v_wrong_empty["question_html"])
        self.assertIn("錯題管理", v_wrong_empty["question_html"])
        v_wrong_start = empty_ctrl.start_wrong_retry()
        self.assertFalse(v_wrong_start["has_active_session"])

    def test_16_switching_practice_mode_resets_session_without_cross_contamination(self):
        """測試 16: 切換練習模式會清空前一個工作階段，不混淆不同模式之題目或紀錄"""
        self.practice_svc.submit_answer("exam-ds-1", "q_1", "a", self_eval_is_correct=False)

        v_exam = self.ctrl.start_exam_practice(exam_id_filter="exam-stat-a", count_choice="2")
        self.assertEqual(v_exam["session"]["practice_mode"], "exam_practice")

        # 切換至錯題重練模式 -> 原考卷 session 必須清空
        v_switched = self.ctrl.switch_mode(MODE_WRONG_LABEL)
        self.assertIsNone(v_switched["session"])
        self.assertFalse(v_switched["has_active_session"])
        self.assertEqual(v_switched["mode_label"], MODE_WRONG_LABEL)

        # 啟動錯題重練並作答 -> practice_mode 應準確標記為 wrong_retry
        v_wrong = self.ctrl.start_wrong_retry()
        self.assertEqual(v_wrong["session"]["practice_mode"], "wrong_retry")
        self.ctrl.submit_current_answer(v_wrong["session"], "b) Stack", "", action="self_correct")

        latest_rec = self.practice_svc.list_practice_records()[0]
        self.assertEqual(latest_rec["practice_mode"], "wrong_retry")
        self.assertEqual(latest_rec["question_ref"], "exam-ds-1::q_1")

    def test_17_mode_radio_uses_input_event_and_theme_locks_light_mode(self):
        """測試 17: mode_radio 僅綁定 input（非 change）避免跨頁重練清空；全站主題鎖定亮色 Token"""
        from src.ui.styles import CUSTOM_CSS, LIGHT_MODE_HEAD, create_studyflow_theme

        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["首頁", "個人化練習", "錯題管理"], value="首頁")
            target_state = gr.State(value=None)
            render_practice_page(
                app_blocks=demo,
                nav_radio=nav,
                page_name="個人化練習",
                controller=self.ctrl,
                practice_target_state=target_state,
            )

        # 尋找練習模式 Radio 元件 ID，驗證其事件為 input 而非 change
        mode_radio_ids = [
            cid
            for cid, comp in demo.blocks.items()
            if isinstance(comp, gr.Radio) and getattr(comp, "label", "") == "練習模式"
        ]
        self.assertEqual(len(mode_radio_ids), 1)
        mode_id = mode_radio_ids[0]
        triggers_for_mode = [
            trig[1]
            for dep in demo.fns.values()
            for trig in getattr(dep, "targets", [])
            if isinstance(trig, tuple) and len(trig) >= 2 and trig[0] == mode_id
        ]
        self.assertIn("input", triggers_for_mode)
        self.assertNotIn("change", triggers_for_mode)

        # 驗證主題所有 *_dark Token 皆已對齊亮色值
        theme = create_studyflow_theme()
        mismatched = [
            attr
            for attr in vars(theme)
            if attr.endswith("_dark")
            and hasattr(theme, attr[:-5])
            and getattr(theme, attr) != getattr(theme, attr[:-5])
        ]
        self.assertEqual(mismatched, [])
        self.assertIn("color-scheme", LIGHT_MODE_HEAD)
        self.assertIn(".sf-main-content", CUSTOM_CSS)
        self.assertIn(".sf-exam-dropdown", CUSTOM_CSS)


if __name__ == "__main__":
    unittest.main()
