# test_mistakes_needs_review_full_isolation.py
"""StudyFlow 全平台錯題、待複核、練習與重新批改完整隔離整合測試（含真實 Gradio process_api 回呼序列）。"""

import asyncio
import logging
import os
import tempfile
import unittest
from unittest.mock import patch

import gradio as gr
from gradio.state_holder import SessionState

from app import build_app
from src.data.auth_service import AuthService
from src.data.user_storage_context import (
    UserStorageContext,
    build_user_practice_stack,
    describe_identity_for_log,
)
from src.ui.pages.mistakes import (
    ALL_CHAPTERS_VALUE,
    ALL_CONCEPTS_VALUE,
    ALL_QTYPES_LABEL,
    ALL_SOURCES_LABEL,
    ALL_STATUSES_LABEL,
    ALL_SUBJECTS_LABEL,
    CLS_EDIT_NONE_VALUE,
    SCOPE_ALL_VALUE,
    SOURCE_AI_LABEL,
    MistakesController,
)


def _extract_choice_values(choices):
    vals = []
    for c in choices or []:
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            vals.append(c[1])
        else:
            vals.append(c)
    return vals


def _assert_dropdown_update_valid(testcase, upd, name):
    if isinstance(upd, dict) and upd.get("__type__") == "update":
        if "choices" in upd and "value" in upd and upd["value"] is not None:
            valid_vals = _extract_choice_values(upd["choices"])
            testcase.assertIn(
                upd["value"],
                valid_vals,
                f"Dropdown {name} value {upd['value']!r} not in choices {valid_vals!r}",
            )


class TestMistakesNeedsReviewFullIsolation(unittest.TestCase):
    """驗證四種資料（正式錯題、待複核、一般練習、歷史重新批改）之完整使用者隔離與真實 Gradio 回呼順序。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base_dir = self.tmp.name

        # 建立全新 Google 帳號、既有 Google 帳號 A、另一 Google 帳號 B、兩個不同訪客身分
        self.ident_new_google = {
            "is_authenticated": True,
            "user_id": "usr-brandnew00001",
            "display_name": "New Google User",
            "email": "new@example.com",
            "guest_session_id": "",
        }
        self.ident_old_a = {
            "is_authenticated": True,
            "user_id": "usr-existingA0001",
            "display_name": "Existing User A",
            "email": "a@example.com",
            "guest_session_id": "",
        }
        self.ident_old_b = {
            "is_authenticated": True,
            "user_id": "usr-existingB0002",
            "display_name": "Existing User B",
            "email": "b@example.com",
            "guest_session_id": "",
        }
        self.ident_guest_1 = {
            "is_authenticated": False,
            "user_id": "",
            "display_name": "訪客",
            "email": "",
            "guest_session_id": AuthService.new_guest_session_id(),
        }
        self.ident_guest_2 = {
            "is_authenticated": False,
            "user_id": "",
            "display_name": "訪客",
            "email": "",
            "guest_session_id": AuthService.new_guest_session_id(),
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _seed_user_a_data(self):
        """在獨立測試暫存目錄為舊帳號 A 寫入：1 個 Workspace、1 題 AI 練習題組、1 筆答錯（正式錯題）與 1 筆待複核紀錄。"""
        stack_a = build_user_practice_stack(self.ident_old_a, base_data_dir=self.base_dir)
        self.assertIsNotNone(stack_a)
        ws = stack_a["workspace_service"].create_workspace(name="機率論A", description="User A 專屬")
        ws_id = (ws.get("workspace") or ws)["workspace_id"]

        # 建立 AI 題組（含一題單選、一題簡答）
        from src.data.ai_practice_models import build_ai_practice_question, build_ai_practice_set_bundle

        set_id = "set-user-a-001"
        q_mcq = build_ai_practice_question({
            "ai_question_id": "ai_q_001",
            "set_id": set_id,
            "index": 1,
            "subject": "統計學A",
            "workspace_id": ws_id,
            "question_type": "選擇題",
            "difficulty": "基礎",
            "stem": "已知 P(A)=0.4，P(B|A)=0.5，求 P(A∩B)？",
            "options": ["A. 0.1", "B. 0.2", "C. 0.4", "D. 0.9"],
            "correct_answer": "B",
            "answer_format": "mcq_option",
            "explanation": "由乘法規則 P(A∩B)=P(A)P(B|A)=0.2。",
            "solution_steps": ["套用乘法規則", "0.4 * 0.5 = 0.2"],
            "concepts": ["條件機率"],
            "grading_rubric": {"key_points": ["乘法規則"], "common_mistakes": [], "acceptable_variants": []},
            "material_citations": [{"material_id": "mat-a1", "material_title": "機率A.pdf", "file_type": "pdf", "page": 12}],
        })
        q_short = build_ai_practice_question({
            "ai_question_id": "ai_q_002",
            "set_id": set_id,
            "index": 2,
            "subject": "統計學A",
            "workspace_id": ws_id,
            "question_type": "簡答題",
            "difficulty": "進階",
            "stem": "請說明貝氏定理在實務上的應用條件。",
            "options": [],
            "correct_answer": "需具備事前機率與條件似然機率，且事件形成樣本空間分割。",
            "answer_format": "text",
            "explanation": "貝氏定理用於更新後驗機率。",
            "solution_steps": ["確認事前機率", "確認分割條件"],
            "concepts": ["貝氏定理"],
            "grading_rubric": {"key_points": ["事前機率", "樣本空間分割"], "common_mistakes": [], "acceptable_variants": []},
            "material_citations": [{"material_id": "mat-a1", "material_title": "機率A.pdf", "file_type": "pdf", "page": 47}],
        })
        bundle = build_ai_practice_set_bundle(
            {
                "set_id": set_id,
                "title": "統計學A 練習",
                "subject": "統計學A",
                "workspace_id": ws_id,
            },
            questions=[q_mcq, q_short],
        )
        stack_a["ai_practice_repository"].create_set(bundle)

        # 1) 答錯單選題 -> 寫入 User A 的 practice_records.json & wrong_questions.json
        res_wrong = stack_a["practice_service"].submit_ai_answer(
            ai_set_id=set_id,
            ai_question_id="ai_q_001",
            user_answer="A",
            submission_id="sub-a-wrong-1",
            workspace_id=ws_id,
            auto_add_to_wrong_book=True,
        )
        self.assertFalse(res_wrong["record"]["is_correct"])
        self.assertIsNotNone(res_wrong["wrong_question"])

        # 2) 簡答題無雲端 AI -> 產生 needs_review 待複核紀錄（寫入 User A 的 practice_records.json）
        from src.data.ai_practice_models import build_ai_grading_result
        nr_result = build_ai_grading_result({
            "status": "needs_review",
            "grading_mode": "needs_review",
            "verdict": "needs_review",
            "confidence": "low",
            "grading_method": "needs_review_guard",
            "is_correct": None,
            "score": None,
            "max_score": 100.0,
            "feedback": "需要人工複核。",
            "review_reason": "無雲端模型，暫列待複核",
        })
        with patch("src.data.ai_grading_service.AIGradingService.grade_answer", return_value=nr_result):
            res_nr = stack_a["practice_service"].submit_ai_answer(
                ai_set_id=set_id,
                ai_question_id="ai_q_002",
                user_answer="我覺得",
                submission_id="sub-a-nr-1",
                workspace_id=ws_id,
                auto_add_to_wrong_book=True,
            )
        self.assertEqual(res_nr["record"]["status"], "needs_review")
        return stack_a, set_id, res_wrong["wrong_question"]["wrong_id"], res_nr["record"]["practice_record_id"]

    def test_01_four_data_types_strictly_isolated_across_users_and_guests(self):
        """驗證四種資料（正式錯題、待複核、練習作答、歷史重新批改）在全新 Google、全新訪客與舊帳號 A/B 間完全隔離。"""
        stack_a, _set_id, wrong_id_a, nr_id_a = self._seed_user_a_data()

        # 1. 舊帳號 A 完整保留自己的資料
        self.assertEqual(len(stack_a["wrong_service"].list_wrong_questions()), 1)
        self.assertEqual(len(stack_a["practice_service"].list_needs_review_records()), 1)
        self.assertEqual(len(stack_a["practice_service"].list_practice_records()), 2)

        # 2. 全新 Google 帳號：四種資料均為空
        stack_new = build_user_practice_stack(self.ident_new_google, base_data_dir=self.base_dir)
        self.assertEqual(len(stack_new["wrong_service"].list_wrong_questions()), 0)
        self.assertEqual(len(stack_new["practice_service"].list_needs_review_records()), 0)
        self.assertEqual(len(stack_new["practice_service"].list_practice_records()), 0)
        self.assertEqual(len(stack_new["workspace_service"].list_workspaces()), 0)
        self.assertEqual(len(stack_new["ai_practice_repository"].list_set_ids()), 0)

        # 3. 全新訪客 1 與 2：四種資料均為空
        for g_ident in (self.ident_guest_1, self.ident_guest_2):
            stack_g = build_user_practice_stack(g_ident, base_data_dir=self.base_dir)
            self.assertEqual(len(stack_g["wrong_service"].list_wrong_questions()), 0)
            self.assertEqual(len(stack_g["practice_service"].list_needs_review_records()), 0)
            self.assertEqual(len(stack_g["practice_service"].list_practice_records()), 0)
            self.assertEqual(len(stack_g["workspace_service"].list_workspaces()), 0)

        # 4. 舊帳號 B：與 A 完全隔離
        stack_b = build_user_practice_stack(self.ident_old_b, base_data_dir=self.base_dir)
        self.assertEqual(len(stack_b["wrong_service"].list_wrong_questions()), 0)
        self.assertEqual(len(stack_b["practice_service"].list_needs_review_records()), 0)
        self.assertIsNone(stack_b["wrong_service"].get_wrong_question_by_id(wrong_id_a))

        # 5. 舊帳號 A 執行重新批改：歷史鏈僅新增於 A 的 practice_records.json，絕不外洩至新帳號／B／data/local
        from src.data.ai_practice_models import build_ai_grading_result
        regrade_result = build_ai_grading_result({
            "status": "needs_review",
            "grading_mode": "needs_review",
            "verdict": "needs_review",
            "confidence": "low",
            "grading_method": "needs_review_guard",
            "is_correct": None,
            "score": None,
            "max_score": 100.0,
            "feedback": "仍待複核。",
            "review_reason": "重批仍待人工確認",
        })
        with patch("src.data.ai_grading_service.AIGradingService.grade_answer", return_value=regrade_result):
            re_res = stack_a["practice_service"].regrade_ai_practice_record(
                nr_id_a,
                submission_id="sub-a-regrade-2",
                auto_add_to_wrong_book=True,
            )
        self.assertEqual(re_res["record"]["status"], "needs_review")
        self.assertEqual(len(stack_a["practice_service"].list_practice_records()), 3)
        # 新帳號與 B 仍為 0
        self.assertEqual(len(stack_new["practice_service"].list_practice_records()), 0)
        self.assertEqual(len(stack_b["practice_service"].list_practice_records()), 0)

        # 6. 缺失／無效身分回傳 None，絕不退回 data/local/
        self.assertIsNone(build_user_practice_stack(None, base_data_dir=self.base_dir))
        self.assertIsNone(build_user_practice_stack({}, base_data_dir=self.base_dir))
        self.assertIsNone(
            build_user_practice_stack({"is_authenticated": True, "user_id": "default"}, base_data_dir=self.base_dir)
        )

    def test_02_gradio_real_callback_sequence_and_dropdown_consistency(self):
        """透過真實 Gradio Blocks.process_api 驗證 page_enter、AI 題目篩選、待複核重批、帳號切換、重整與 Dropdown 一致性。"""
        stack_a, _set_id, _wrong_id_a, nr_id_a = self._seed_user_a_data()

        # 記錄 data/local/practice_records.json 修改時間與大小，確保測試與 callback 絕不寫入全域目錄
        local_rec_path = os.path.abspath(os.path.join("data", "local", "practice_records.json"))
        local_wrong_path = os.path.abspath(os.path.join("data", "local", "wrong_questions.json"))
        local_rec_mtime_before = os.path.getmtime(local_rec_path) if os.path.exists(local_rec_path) else None
        local_wrong_mtime_before = os.path.getmtime(local_wrong_path) if os.path.exists(local_wrong_path) else None

        orig_build_stack = build_user_practice_stack

        def _patched_build_stack(ident, *, base_data_dir=None):
            return orig_build_stack(ident, base_data_dir=self.base_dir)

        orig_from_ident = UserStorageContext.from_identity

        @classmethod
        def _patched_from_ident(cls, ident, *, base_data_dir=None):
            return orig_from_ident(ident, base_data_dir=self.base_dir)

        with patch("src.data.user_storage_context.build_user_practice_stack", side_effect=_patched_build_stack), \
             patch.object(UserStorageContext, "from_identity", _patched_from_ident):
            app = build_app()

            def _find_fn(name):
                matches = [(k, d) for k, d in app.fns.items() if getattr(d.fn, "__name__", "") == name]
                self.assertTrue(matches, f"Callback {name} not found in build_app()")
                return matches[0]

            idx_load, dep_load = _find_fn("_on_app_load_and_refresh")
            idx_enter, dep_enter = _find_fn("_on_mistakes_enter_with_filter")
            idx_filter, dep_filter = _find_fn("on_filter_or_refresh")
            idx_regrade, dep_regrade = _find_fn("on_regrade_nr")
            idx_diag_enter, _ = _find_fn("_on_page_enter_with_scope")

            auth_comp_id = dep_load.outputs[1]._id

            def _run_mistakes_enter(st, src=ALL_SOURCES_LABEL):
                inp = [
                    None,
                    src,
                    SCOPE_ALL_VALUE,
                    ALL_SUBJECTS_LABEL,
                    ALL_CHAPTERS_VALUE,
                    ALL_CONCEPTS_VALUE,
                    ALL_STATUSES_LABEL,
                    ALL_QTYPES_LABEL,
                    None,
                    None,
                    "",
                    None,
                ]
                return asyncio.run(app.process_api(idx_enter, inp, state=st, request=gr.Request()))

            def _run_mistakes_filter(st, src=SOURCE_AI_LABEL):
                inp = [
                    src,
                    SCOPE_ALL_VALUE,
                    ALL_SUBJECTS_LABEL,
                    ALL_CHAPTERS_VALUE,
                    ALL_CONCEPTS_VALUE,
                    ALL_STATUSES_LABEL,
                    ALL_QTYPES_LABEL,
                    None,
                    None,
                    "",
                    None,
                ]
                return asyncio.run(app.process_api(idx_filter, inp, state=st, request=gr.Request()))

            # 情境 1：身分尚未初始化（auth_identity_state = None）-> 絕不讀取 data/local/
            st_none = SessionState(app)
            st_none[auth_comp_id] = None
            res_none = _run_mistakes_enter(st_none)
            self.assertEqual(res_none["data"][8]["data"], [])  # mistakes_table empty
            self.assertEqual(res_none["data"][27]["data"], [])  # nr_table empty
            self.assertNotIn("統計學", str(res_none["data"][2]))  # scope_filter has no legacy 統計學
            self.assertNotIn("統計學", str(res_none["data"][3]))  # subject_filter has no legacy 統計學

            # 情境 2：全新 Google 帳號進入錯題管理 + 切換「AI 生成題目」篩選
            st_new = SessionState(app)
            st_new[auth_comp_id] = self.ident_new_google
            res_new = _run_mistakes_enter(st_new)
            self.assertEqual(res_new["data"][8]["data"], [])
            self.assertEqual(res_new["data"][27]["data"], [])
            self.assertNotIn("統計學", str(res_new["data"][2]))
            for idx_dd, nm in [(2, "scope"), (3, "subject"), (4, "chapter"), (5, "concept"), (7, "qtype")]:
                _assert_dropdown_update_valid(self, res_new["data"][idx_dd], nm)

            res_new_ai = _run_mistakes_filter(st_new, src=SOURCE_AI_LABEL)
            self.assertEqual(res_new_ai["data"][8]["data"], [])
            self.assertEqual(res_new_ai["data"][27]["data"], [])
            self.assertNotIn("統計學", str(res_new_ai["data"][3]))

            # 情境 3：既有 Google 帳號 A 進入錯題管理 -> 看到自己的 1 筆錯題與 1 筆待複核
            st_a = SessionState(app)
            st_a[auth_comp_id] = self.ident_old_a
            res_a = _run_mistakes_enter(st_a)
            self.assertEqual(len(res_a["data"][8]["data"]), 1)
            self.assertEqual(len(res_a["data"][27]["data"]), 1)
            self.assertIn("機率論A", str(res_a["data"][2]))
            for idx_dd, nm in [(2, "scope"), (3, "subject"), (4, "chapter"), (5, "concept"), (7, "qtype")]:
                _assert_dropdown_update_valid(self, res_a["data"][idx_dd], nm)

            # 情境 3B：既有帳號 A 透過真實 Gradio on_regrade_nr 重新批改 -> 僅寫入 A 的專屬紀錄檔
            from src.data.ai_practice_models import build_ai_grading_result
            re_res_obj = build_ai_grading_result({
                "status": "needs_review",
                "grading_mode": "needs_review",
                "verdict": "needs_review",
                "confidence": "low",
                "grading_method": "needs_review_guard",
                "is_correct": None,
                "score": None,
                "max_score": 100.0,
                "feedback": "重批測試仍待複核。",
                "review_reason": "重批後維持待複核",
            })
            before_a_cnt = len(stack_a["practice_service"].list_practice_records())
            with patch("src.data.ai_grading_service.AIGradingService.grade_answer", return_value=re_res_obj):
                regrade_inp = [
                    nr_id_a,
                    ALL_SOURCES_LABEL,
                    SCOPE_ALL_VALUE,
                    ALL_SUBJECTS_LABEL,
                    ALL_STATUSES_LABEL,
                    ALL_QTYPES_LABEL,
                    None,
                    "使用平台內建 AI（預設）",
                    "openai",
                    "gpt-6-luna",
                    "",
                    "",
                    None,
                ]
                # on_regrade_nr 是兩階段 generator，呼叫兩次（或消耗 generator）
                gen_fn = dep_regrade.fn
                outputs_list = list(gen_fn(*regrade_inp[:-1], self.ident_old_a))
                self.assertEqual(len(outputs_list), 2)
            after_a_cnt = len(stack_a["practice_service"].list_practice_records())
            self.assertEqual(after_a_cnt, before_a_cnt + 1)

            # 情境 3C：缺失身分時呼叫 on_regrade_nr -> 拒絕寫入，不修改任何紀錄
            outputs_none = list(gen_fn(*regrade_inp[:-1], None))
            self.assertEqual(len(outputs_none), 1)
            self.assertEqual(len(stack_a["practice_service"].list_practice_records()), after_a_cnt)

            # 情境 4：帳號 A 緊接著切換至新訪客（全新瀏覽器重整）-> 不殘留 A 的狀態，全部為空
            st_guest = SessionState(app)
            asyncio.run(app.process_api(idx_load, ["首頁"] + [0] * 11, state=st_guest, request=gr.Request()))
            guest_ident = st_guest[auth_comp_id]
            self.assertFalse(guest_ident["is_authenticated"])
            res_g = _run_mistakes_enter(st_guest)
            self.assertEqual(res_g["data"][8]["data"], [])
            self.assertEqual(res_g["data"][27]["data"], [])
            self.assertNotIn("機率論A", str(res_g["data"][2]))
            self.assertNotIn("統計學", str(res_g["data"][2]))

            # 情境 5：學習診斷（新 Google 帳號）-> 0 筆資料、不殘留 A 或 data/local/
            res_diag_new = asyncio.run(
                app.process_api(idx_diag_enter, [None, "__GLOBAL_ALL__", None, None], state=st_new, request=gr.Request())
            )
            self.assertNotIn("統計學", str(res_diag_new["data"][0]))
            self.assertNotIn("機率論A", str(res_diag_new["data"][0]))

        # 驗證真實 data/local/ 檔案完全未被修改
        if local_rec_mtime_before is not None:
            self.assertEqual(os.path.getmtime(local_rec_path), local_rec_mtime_before)
        if local_wrong_mtime_before is not None:
            self.assertEqual(os.path.getmtime(local_wrong_path), local_wrong_mtime_before)

    def test_03_diagnostic_log_never_leaks_sensitive_fields(self):
        """確認 describe_identity_for_log 絕不輸出 Token、Cookie、Email 或完整 user_id / guest_session_id。"""
        d_auth = describe_identity_for_log(self.ident_old_a)
        self.assertTrue(d_auth["identity_present"])
        self.assertEqual(d_auth["identity_type"], "authenticated")
        self.assertNotIn(self.ident_old_a["user_id"], str(d_auth))
        self.assertNotIn("a@example.com", str(d_auth))

        d_guest = describe_identity_for_log(self.ident_guest_1)
        self.assertTrue(d_guest["guest_session_valid"])
        self.assertNotIn(self.ident_guest_1["guest_session_id"], str(d_guest))

        d_none = describe_identity_for_log(None)
        self.assertFalse(d_none["identity_present"])
        self.assertEqual(d_none["identity_type"], "missing")


if __name__ == "__main__":
    unittest.main()
