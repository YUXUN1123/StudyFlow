# test_mistakes_ui.py
"""StudyFlow Sprint 1 — Step 2 測試：錯題管理頁面與 MistakesController"""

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
from src.ui.pages.mistakes import (
    ALL_QTYPES_LABEL,
    ALL_STATUSES_LABEL,
    ALL_SUBJECTS_LABEL,
    MistakesController,
    render_mistakes_page,
)


def _build_mock_bank():
    exams = [
        {
            "id": "exam-stat-1",
            "filename": "113_1統計學(一)期中考.pdf",
            "subject": "統計學(一)",
            "teacher": "皮世明",
            "year": "113 學年度",
            "exam_type": "期中考",
        },
        {
            "id": "exam-ds-1",
            "filename": "113_1資料結構期中考.pdf",
            "subject": "資料結構",
            "teacher": "林教授",
            "year": "113 學年度",
            "exam_type": "期中考",
        },
    ]
    q_map = {
        "exam-stat-1": [
            {
                "id": "q_1",
                "index": 1,
                "section": "一、選擇題",
                "number": "1",
                "display_number": "一、選擇題 - 第 1 題",
                "score": "(2%)",
                "stem": "If mean=70 and sd=5, what is the z-score for 60? <script>alert(1)</script>",
                "options": ["a) 2.0", "b) -2.0", "c) 0.5", "d) -0.5"],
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
                "stem": "Consider the investment return distribution.",
                "options": [],
                "sub_questions": [
                    {"sub_number": "(1)", "text": "Compute covariance. (5%)", "score": "(5%)"},
                    {"sub_number": "(2)", "text": "Compute portfolio std dev. (5%)", "score": "(5%)"},
                ],
                "tables": [
                    {
                        "headers": ["Prob.", "Condition", "Fund X", "Fund Y"],
                        "rows": [["0.3", "Recession", "$0", "$2"]],
                        "needs_review": False,
                    }
                ],
                "formulas": [
                    {
                        "raw_text": "f(x) = { 0.3, 1 < x < 3 }",
                        "needs_review": True,
                        "note": "分段函數請核對原卷",
                    }
                ],
                "question_type": "計算題",
                "page": 3,
            },
        ],
        "exam-ds-1": [
            {
                "id": "q_1",
                "index": 1,
                "section": "一、選擇題",
                "number": "1",
                "display_number": "一、選擇題 - 第 1 題",
                "score": "(2%)",
                "stem": "Which data structure uses LIFO order?",
                "options": ["a) Queue", "b) Stack", "c) Tree", "d) Graph"],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "question_type": "選擇題",
                "page": 2,
            }
        ],
    }
    return exams, q_map


class TestMistakesUI(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_mistakes_ui_")
        self.wrong_file = os.path.join(self.temp_dir, "wrong_questions.json")
        self.answers_file = os.path.join(self.temp_dir, "question_answers.json")
        self.records_file = os.path.join(self.temp_dir, "practice_records.json")

        self.exams, self.q_map = _build_mock_bank()
        self.wrong_svc = WrongQuestionService(storage_file=self.wrong_file)
        self.practice_svc = PracticeService(
            answers_file=self.answers_file,
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: self.exams,
            questions_loader=lambda eid: self.q_map.get(eid, []),
            ai_cache_file=os.path.join(self.temp_dir, "no_cache.json"),
        )
        self.ctrl = MistakesController(
            wrong_service=self.wrong_svc,
            practice_service=self.practice_svc,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _seed_three_wrong_items(self):
        self.practice_svc.set_answer_key("exam-stat-1", "q_1", "b", is_verified=True)
        # q_1 答錯兩次 -> 應合併為 1 筆且 wrong_count = 2
        self.practice_svc.submit_answer("exam-stat-1", "q_1", "a", mistake_reason="符號搞反")
        self.practice_svc.submit_answer("exam-stat-1", "q_1", "c")
        self.wrong_svc.update_wrong_question(
            self.wrong_svc.get_wrong_question("exam-stat-1", "q_1")["wrong_id"],
            topic="常態分配與 Z 分數",
        )
        # q_25 計算題自評答錯
        self.practice_svc.submit_answer(
            "exam-stat-1", "q_25", "算錯", self_eval_is_correct=False, mistake_reason="共變異數公式錯"
        )
        # ds q_1 自評答錯並標為「已掌握」
        self.practice_svc.submit_answer(
            "exam-ds-1", "q_1", "a", self_eval_is_correct=False, mistake_reason="LIFO/FIFO 混淆"
        )
        ds_wid = self.wrong_svc.get_wrong_question("exam-ds-1", "q_1")["wrong_id"]
        self.wrong_svc.update_status(ds_wid, "已掌握")
        return {
            "stat_mcq": self.wrong_svc.get_wrong_question("exam-stat-1", "q_1")["wrong_id"],
            "stat_calc": self.wrong_svc.get_wrong_question("exam-stat-1", "q_25")["wrong_id"],
            "ds_mcq": ds_wid,
        }

    def test_01_page_and_app_build_succeeds(self):
        """測試 1: 錯題管理頁面與 app.build_app() 皆可於 Gradio 正常建立"""
        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["首頁", "錯題管理"], value="首頁")
            container = render_mistakes_page(
                app_blocks=demo,
                nav_radio=nav,
                page_name="錯題管理",
                controller=self.ctrl,
            )
            self.assertIsNotNone(container)

        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)

    def test_02_empty_wrong_book_shows_clean_empty_state(self):
        """測試 2: 空錯題本顯示合理空狀態且不報錯"""
        view = self.ctrl.refresh_view()
        self.assertEqual(view["table_rows"], [])
        self.assertEqual(view["visible_ids"], [])
        self.assertFalse(view["has_selection"])
        self.assertIn("目前尚無錯題紀錄", view["empty_notice_html"])
        self.assertIn("請從上方錯題列表選取一筆錯題", view["detail_html"])

    def test_03_wrong_list_displays_all_required_columns_without_duplicates(self):
        """測試 3: 錯題列表顯示完整 7 欄，同一題重複答錯僅顯示一筆並累計次數"""
        self._seed_three_wrong_items()
        view = self.ctrl.refresh_view()
        self.assertEqual(len(view["table_rows"]), 3)
        self.assertEqual(len(view["visible_ids"]), 3)
        self.assertEqual(view["empty_notice_html"], "")

        stat_mcq_row = next(
            r for r in view["table_rows"] if r[0] == "統計學(一)" and r[2] == "選擇題"
        )
        self.assertIn("一、選擇題 - 第 1 題", stat_mcq_row[1])
        self.assertEqual(stat_mcq_row[3], "常態分配與 Z 分數")
        self.assertEqual(stat_mcq_row[4], 2)  # 錯誤次數累計為 2
        self.assertEqual(stat_mcq_row[5], "待複習")
        self.assertNotEqual(stat_mcq_row[6], "—")

    def test_04_subject_filter_works_without_mutating_source_data(self):
        """測試 4: 依科目篩選正常且不修改原始錯題資料"""
        self._seed_three_wrong_items()
        before_all = self.wrong_svc.list_wrong_questions()

        v_stat = self.ctrl.refresh_view(subject_filter="統計學(一)")
        self.assertEqual(len(v_stat["table_rows"]), 2)
        self.assertTrue(all(r[0] == "統計學(一)" for r in v_stat["table_rows"]))

        v_ds = self.ctrl.refresh_view(subject_filter="資料結構")
        self.assertEqual(len(v_ds["table_rows"]), 1)
        self.assertEqual(v_ds["table_rows"][0][0], "資料結構")

        # 原始資料完全未受篩選影響
        self.assertEqual(self.wrong_svc.list_wrong_questions(), before_all)

    def test_05_status_filter_works_and_shows_empty_filter_notice(self):
        """測試 5: 依複習狀態篩選正常，無符合項目時顯示篩選空狀態提示"""
        self._seed_three_wrong_items()

        v_pending = self.ctrl.refresh_view(status_filter="待複習")
        self.assertEqual(len(v_pending["table_rows"]), 2)

        v_mastered = self.ctrl.refresh_view(status_filter="已掌握")
        self.assertEqual(len(v_mastered["table_rows"]), 1)
        self.assertEqual(v_mastered["table_rows"][0][0], "資料結構")

        v_reviewing = self.ctrl.refresh_view(status_filter="複習中")
        self.assertEqual(v_reviewing["table_rows"], [])
        self.assertIn("目前篩選條件下沒有符合的錯題", v_reviewing["empty_notice_html"])

    def test_06_question_type_filter_works(self):
        """測試 6: 依題型篩選正常"""
        self._seed_three_wrong_items()

        v_mcq = self.ctrl.refresh_view(qtype_filter="選擇題")
        self.assertEqual(len(v_mcq["table_rows"]), 2)
        self.assertTrue(all(r[2] == "選擇題" for r in v_mcq["table_rows"]))

        v_calc = self.ctrl.refresh_view(qtype_filter="計算題")
        self.assertEqual(len(v_calc["table_rows"]), 1)
        self.assertEqual(v_calc["table_rows"][0][2], "計算題")

    def test_07_select_wrong_question_displays_full_detail_and_metadata(self):
        """測試 7: 點選錯題顯示完整題幹、選項、子題、表格、公式、考卷名、題號與頁碼，且安全跳脫 HTML"""
        ids = self._seed_three_wrong_items()

        # 選擇題（含惡意 <script> 測試 HTML 跳脫）
        sel_mcq = self.ctrl.select_wrong_by_id(ids["stat_mcq"])
        self.assertTrue(sel_mcq["has_selection"])
        self.assertIn("113_1統計學(一)期中考.pdf", sel_mcq["detail_html"])
        self.assertIn("第 1 頁", sel_mcq["detail_html"])
        self.assertIn("b) -2.0", sel_mcq["detail_html"])
        self.assertNotIn("<script>alert(1)</script>", sel_mcq["detail_html"])
        self.assertIn("&lt;script&gt;", sel_mcq["detail_html"])
        self.assertNotIn("快照模式提示", sel_mcq["detail_html"])

        # 計算題（含子題、表格、公式）
        sel_calc = self.ctrl.select_wrong_by_id(ids["stat_calc"])
        self.assertIn("Compute covariance", sel_calc["detail_html"])
        self.assertIn("Recession", sel_calc["detail_html"])
        self.assertIn("f(x) = { 0.3, 1 &lt; x &lt; 3 }", sel_calc["detail_html"])
        self.assertIn("第 3 頁", sel_calc["detail_html"])

    def test_08_snapshot_mode_displays_cleanly_when_original_question_missing(self):
        """測試 8: 原始考卷或題目不存在時，正常以快照模式顯示並呈現提示，頁面不報錯"""
        ids = self._seed_three_wrong_items()

        orphan_practice = PracticeService(
            answers_file=self.answers_file,
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: [],
            questions_loader=lambda eid: [],
        )
        orphan_ctrl = MistakesController(
            wrong_service=self.wrong_svc,
            practice_service=orphan_practice,
        )

        sel_snap = orphan_ctrl.select_wrong_by_id(ids["stat_calc"])
        self.assertTrue(sel_snap["has_selection"])
        self.assertIn("快照模式提示", sel_snap["detail_html"])
        self.assertIn("Consider the investment return distribution.", sel_snap["detail_html"])
        self.assertIn("Compute covariance", sel_snap["detail_html"])
        self.assertIn("Recession", sel_snap["detail_html"])
        self.assertIn("第 3 頁", sel_snap["detail_html"])

    def test_09_edit_reason_and_notes_persists_across_reload(self):
        """測試 9: 編輯錯因與個人筆記透過後端服務持久化，重新建立控制器後仍可正確讀取"""
        ids = self._seed_three_wrong_items()
        res = self.ctrl.save_edit(
            selected_wrong_id=ids["stat_mcq"],
            status="複習中",
            mistake_reason="標準化公式分子順序寫反",
            notes="參考教材第 12 頁 Z=(X-μ)/σ",
            subject_filter=ALL_SUBJECTS_LABEL,
            status_filter=ALL_STATUSES_LABEL,
            qtype_filter=ALL_QTYPES_LABEL,
        )
        self.assertIn("已儲存", res["action_notice_html"])
        self.assertEqual(res["edit_reason"], "標準化公式分子順序寫反")
        self.assertEqual(res["edit_notes"], "參考教材第 12 頁 Z=(X-μ)/σ")

        # 重新建立 Service 與 Controller 模擬重新整理
        fresh_wrong = WrongQuestionService(storage_file=self.wrong_file)
        fresh_ctrl = MistakesController(wrong_service=fresh_wrong, practice_service=self.practice_svc)
        reloaded = fresh_ctrl.select_wrong_by_id(ids["stat_mcq"])
        self.assertEqual(reloaded["edit_reason"], "標準化公式分子順序寫反")
        self.assertEqual(reloaded["edit_notes"], "參考教材第 12 頁 Z=(X-μ)/σ")
        self.assertEqual(reloaded["edit_status"], "複習中")

    def test_10_update_review_status_persists_and_updates_summary(self):
        """測試 10: 修改複習狀態同步更新儲存資料與統計摘要"""
        ids = self._seed_three_wrong_items()
        res = self.ctrl.save_edit(
            selected_wrong_id=ids["stat_calc"],
            status="已掌握",
            mistake_reason="已熟記共變異數推導",
            notes="完成 3 題類似題",
            subject_filter=ALL_SUBJECTS_LABEL,
            status_filter=ALL_STATUSES_LABEL,
            qtype_filter=ALL_QTYPES_LABEL,
        )
        self.assertEqual(res["edit_status"], "已掌握")
        stats = self.wrong_svc.get_summary_stats()
        self.assertEqual(stats["by_status"]["已掌握"], 2)
        self.assertEqual(stats["by_status"]["待複習"], 1)

    def test_11_delete_wrong_question_preserves_original_questions_and_practice_records(self):
        """測試 11: 刪除錯題僅移除錯題本紀錄，絕不刪除原始考題與歷史練習紀錄"""
        ids = self._seed_three_wrong_items()
        records_before = len(self.practice_svc.list_practice_records())
        self.assertGreaterEqual(records_before, 4)

        # 第一步請求確認
        req = self.ctrl.request_delete(ids["stat_mcq"])
        self.assertTrue(req["show_confirm"])
        self.assertEqual(req["pending_delete_id"], ids["stat_mcq"])

        # 若使用者已切換到另一題，舊 pending_delete_id 不可誤刪
        mismatch = self.ctrl.confirm_delete(
            pending_delete_id=ids["stat_mcq"],
            selected_wrong_id=ids["stat_calc"],
            subject_filter=ALL_SUBJECTS_LABEL,
            status_filter=ALL_STATUSES_LABEL,
            qtype_filter=ALL_QTYPES_LABEL,
        )
        self.assertIn("已取消", mismatch["action_notice_html"])
        self.assertIsNotNone(self.wrong_svc.get_wrong_question_by_id(ids["stat_mcq"]))

        # 正確確認刪除
        deleted = self.ctrl.confirm_delete(
            pending_delete_id=ids["stat_mcq"],
            selected_wrong_id=ids["stat_mcq"],
            subject_filter=ALL_SUBJECTS_LABEL,
            status_filter=ALL_STATUSES_LABEL,
            qtype_filter=ALL_QTYPES_LABEL,
        )
        self.assertIn("已從錯題本移除", deleted["action_notice_html"])
        self.assertIsNone(self.wrong_svc.get_wrong_question_by_id(ids["stat_mcq"]))
        self.assertEqual(len(deleted["table_rows"]), 2)

        # 原始題庫與練習紀錄完全保留
        self.assertIsNotNone(self.practice_svc.get_question("exam-stat-1", "q_1"))
        self.assertEqual(len(self.practice_svc.list_practice_records()), records_before)

    def test_12_switching_between_wrong_questions_never_cross_contaminates_data(self):
        """測試 12: 切換不同錯題與儲存編輯時，絕不發生資料串錯或誤改其他錯題"""
        ids = self._seed_three_wrong_items()
        view = self.ctrl.refresh_view()
        visible_ids = view["visible_ids"]

        idx_a = visible_ids.index(ids["stat_mcq"])
        idx_b = visible_ids.index(ids["stat_calc"])

        # 先選 A，再切換選 B
        sel_a = self.ctrl.select_wrong_by_row(idx_a, visible_ids)
        self.assertEqual(sel_a["selected_wrong_id"], ids["stat_mcq"])
        self.assertEqual(sel_a["edit_reason"], "符號搞反")

        sel_b = self.ctrl.select_wrong_by_row(idx_b, visible_ids)
        self.assertEqual(sel_b["selected_wrong_id"], ids["stat_calc"])
        self.assertEqual(sel_b["edit_reason"], "共變異數公式錯")

        # 僅編輯 B 並儲存
        self.ctrl.save_edit(
            selected_wrong_id=sel_b["selected_wrong_id"],
            status="複習中",
            mistake_reason="已更新 B 的錯因",
            notes="已更新 B 的筆記",
            subject_filter=ALL_SUBJECTS_LABEL,
            status_filter=ALL_STATUSES_LABEL,
            qtype_filter=ALL_QTYPES_LABEL,
        )

        # 確認 A 完全未被改動，B 正確更新
        item_a = self.wrong_svc.get_wrong_question_by_id(ids["stat_mcq"])
        item_b = self.wrong_svc.get_wrong_question_by_id(ids["stat_calc"])
        self.assertEqual(item_a["mistake_reason"], "符號搞反")
        self.assertEqual(item_a["notes"], "")
        self.assertEqual(item_a["status"], "待複習")
        self.assertEqual(item_b["mistake_reason"], "已更新 B 的錯因")
        self.assertEqual(item_b["notes"], "已更新 B 的筆記")
        self.assertEqual(item_b["status"], "複習中")

    def test_13_retry_entry_prepares_exact_wrong_id_and_question_ref(self):
        """測試 13: 重新練習入口驗證目標錯題並正確帶出 wrong_id 與 question_ref 供個人化練習精確重練"""
        ids = self._seed_three_wrong_items()
        res = self.ctrl.prepare_retry_target(ids["stat_mcq"])
        self.assertTrue(res["ok"])
        self.assertEqual(res["wrong_id"], ids["stat_mcq"])
        self.assertEqual(res["question_ref"], "exam-stat-1::q_1")
        self.assertIn("個人化練習", res["notice_html"])

        # 未選取或不存在錯題不可誤導跳轉
        bad_none = self.ctrl.prepare_retry_target(None)
        self.assertFalse(bad_none["ok"])
        self.assertIsNone(bad_none["wrong_id"])

        bad_missing = self.ctrl.prepare_retry_target("missing-id")
        self.assertFalse(bad_missing["ok"])
        self.assertIsNone(bad_missing["wrong_id"])


if __name__ == "__main__":
    unittest.main()
