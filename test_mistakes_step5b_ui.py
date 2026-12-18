# test_mistakes_step5b_ui.py
"""StudyFlow Step 5B 測試：錯題管理 UI 整合（AI 錯題、Workspace 隔離、快照重練與 needs_review 待複核管理）

全部使用 tempfile.mkdtemp() 隔離目錄與 Mock LLM，並封鎖 urllib.request.urlopen 確保 0 次真實雲端 API 呼叫，
絕不修改正式 data/ 目錄。完整覆蓋 Step 5B 全部 12 項必測場景。
"""

import copy
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import app as studyflow_app
from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_models import (
    build_ai_practice_question,
    build_ai_practice_set_bundle,
    build_material_citation,
)
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.llm_client import LLMClient
from src.data.practice_service import PracticeService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.mistakes import (
    AI_SOURCE_PERSONAL_LABEL,
    ALL_SOURCES_LABEL,
    ALL_STATUSES_LABEL,
    ALL_SUBJECTS_LABEL,
    SCOPE_ALL_VALUE,
    SCOPE_GLOBAL_VALUE,
    SOURCE_AI_LABEL,
    SOURCE_PAST_EXAM_LABEL,
    MistakesController,
    render_mistakes_page,
)
from src.ui.pages.practice import MODE_WRONG_LABEL, PracticeController


def _make_ai_bundle(
    *,
    set_id: str,
    subject: str = "統計學",
    workspace_id=None,
    generation_version: str = "gen_v2.4",
    style_profile_id: str = "style-stat-01",
    style_profile_version: int = 4,
):
    cit_pdf = build_material_citation({
        "material_id": "mat-stat-01",
        "material_title": "機率論講義.pdf",
        "file_type": "pdf",
        "page": 34,
        "excerpt": "條件機率定義 P(A|B) = P(A∩B)/P(B)。",
    })
    cit_docx = build_material_citation({
        "material_id": "mat-stat-02",
        "material_title": "統計重點整理.docx",
        "file_type": "docx",
        "section_index": 6,
        "section_info": "第三章 一般乘法法則",
        "excerpt": "P(A∩B) = P(A|B)*P(B)。",
    })
    qs = [
        build_ai_practice_question({
            "ai_question_id": f"{set_id}-q-calc",
            "set_id": set_id,
            "index": 1,
            "subject": subject,
            "workspace_id": workspace_id,
            "question_type": "計算題",
            "difficulty": "中等",
            "stem": "某農場系統出現水壓異常機率 P(H)=0.20；在異常下閥門故障機率 P(F|H)=0.60。求 P(F^c ∩ H)。",
            "options": [],
            "correct_answer": "0.08",
            "answer_format": "numeric",
            "numeric_tolerance": 0.005,
            "solution_steps": [
                "步驟 1：求條件補事件機率 P(F^c|H) = 1 - 0.60 = 0.40",
                "步驟 2：套用一般乘法法則 P(F^c ∩ H) = 0.40 * 0.20 = 0.08",
            ],
            "explanation": "先求條件補機率 0.40，再乘以 P(H)=0.20 即可得 0.08。",
            "grading_rubric": {
                "key_points": ["求條件補事件機率 0.40", "套用一般乘法法則乘以 P(H)=0.20 得 0.08"],
                "common_mistakes": ["忘記乘以 P(H)=0.20"],
                "acceptable_variants": ["8%", "2/25"],
            },
            "concepts": ["條件機率", "補事件"],
            "material_citations": [cit_pdf, cit_docx],
            "generation_version": generation_version,
            "style_profile_id": style_profile_id,
            "style_profile_version": style_profile_version,
        }),
        build_ai_practice_question({
            "ai_question_id": f"{set_id}-q-mcq",
            "set_id": set_id,
            "index": 2,
            "subject": subject,
            "workspace_id": workspace_id,
            "question_type": "選擇題",
            "difficulty": "基礎",
            "stem": "已知 P(B)=0.25 且 P(A|B)=0.40，求 P(A ∩ B) 為何？",
            "options": ["A) 0.10", "B) 0.40", "C) 0.65", "D) 0.15"],
            "correct_answer": "A",
            "answer_format": "mcq_option",
            "solution_steps": ["P(A∩B)=0.40*0.25=0.10"],
            "explanation": "依一般乘法法則計算交集機率。",
            "grading_rubric": {
                "key_points": ["套用一般乘法法則"],
                "common_mistakes": ["誤答條件機率 0.40"],
                "acceptable_variants": ["A"],
            },
            "concepts": ["條件機率", "一般乘法法則"],
            "material_citations": [cit_pdf],
            "generation_version": generation_version,
            "style_profile_id": style_profile_id,
            "style_profile_version": style_profile_version,
        }),
        build_ai_practice_question({
            "ai_question_id": f"{set_id}-q-short",
            "set_id": set_id,
            "index": 3,
            "subject": subject,
            "workspace_id": workspace_id,
            "question_type": "簡答題",
            "difficulty": "進階",
            "stem": "請解釋條件機率公式 P(A|B)=P(A∩B)/P(B) 為何要除以 P(B)，以及 P(B)=0 代表什麼意義？",
            "options": [],
            "correct_answer": "已知事件 B 發生後樣本空間縮小至 B，故須除以 P(B) 重新正規化；若 P(B)=0 則分母為零無定義。",
            "answer_format": "text",
            "solution_steps": ["指出樣本空間縮小至 B", "說明 P(B)=0 時分母為零無定義"],
            "explanation": "條件機率重新以事件 B 為基準樣本空間計算佔比。",
            "grading_rubric": {
                "key_points": ["樣本空間縮小至事件 B", "P(B)=0 時分母為零無定義"],
                "common_mistakes": ["僅重述公式"],
                "acceptable_variants": [],
            },
            "concepts": ["條件機率", "樣本空間"],
            "material_citations": [cit_pdf],
            "generation_version": generation_version,
            "style_profile_id": style_profile_id,
            "style_profile_version": style_profile_version,
        }),
    ]
    meta = {
        "set_id": set_id,
        "title": f"{subject} AI 題組",
        "subject": subject,
        "workspace_id": workspace_id,
        "generation_version": generation_version,
        "material_scope": {"used_material_ids": ["mat-stat-01", "mat-stat-02"]},
        "style_reference": {"profile_id": style_profile_id, "profile_version": style_profile_version},
    }
    return build_ai_practice_set_bundle(meta, questions=qs)


class TestMistakesStep5BUI(unittest.TestCase):
    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Step 5B 測試期間嚴禁呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_step5b_ui_")
        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice"),
            auto_recover=True,
        )
        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.tmp_dir, "workspaces"),
            auto_recover=True,
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.fake_llm = MagicMock()
        self.fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        self.fake_llm.get_provider.side_effect = LLMClient.get_provider
        self.grading_svc = AIGradingService(llm_client=self.fake_llm)

        self.sample_exams = [
            {
                "id": "exam-past-01",
                "filename": "113統計期中考.pdf",
                "subject": "統計學",
                "teacher": "皮世明",
                "year": "113",
                "exam_type": "期中考",
            }
        ]
        self.sample_exam_qs = {
            "exam-past-01": [
                {
                    "id": "past_q1",
                    "display_number": "第 1 題",
                    "question_type": "選擇題",
                    "stem": "下列何者為合法之機率值？",
                    "options": ["A) -0.5", "B) 0.5", "C) 1.5", "D) 2.0"],
                    "page": 1,
                }
            ]
        }

        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=os.path.join(self.tmp_dir, "practice_records.json"),
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: copy.deepcopy(self.sample_exams),
            questions_loader=lambda eid: copy.deepcopy(self.sample_exam_qs.get(eid, [])),
            ai_cache_file=os.path.join(self.tmp_dir, "ai_cache.json"),
            ai_practice_repository=self.ai_repo,
            ai_grading_service=self.grading_svc,
            workspace_service=self.ws_svc,
        )
        self.ctrl = MistakesController(
            wrong_service=self.wrong_svc,
            practice_service=self.practice_svc,
            workspace_service=self.ws_svc,
            llm_client=self.fake_llm,
        )
        self.practice_ctrl = PracticeController(
            practice_service=self.practice_svc,
            wrong_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            llm_client=self.fake_llm,
        )

    def tearDown(self):
        self._urlopen_patcher.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ==================== 測試 1, 2, 3：列表、來源分類與 Workspace 隔離 ====================

    def test_01_02_03_source_classification_workspace_isolation_and_page_build(self):
        """測試 1, 2, 3: 錯題列表正確分類 AI 與原始考古題、嚴格執行 Workspace 隔離且頁面可正常建構"""
        ws_a = self.ws_svc.create_workspace("期中統計資料夾")["workspace"]["workspace_id"]
        ws_empty = self.ws_svc.create_workspace("空白資料夾")["workspace"]["workspace_id"]

        # 1. 原始考古題答錯（全域）
        self.practice_svc.set_answer_key("exam-past-01", "past_q1", "B", is_verified=True)
        self.practice_svc.submit_answer("exam-past-01", "past_q1", "A")

        # 2. 全域 AI 題目答錯
        b_global = _make_ai_bundle(set_id="set-g-01", subject="統計學", workspace_id=None)
        self.ai_repo.create_set(b_global)
        self.practice_svc.submit_ai_answer("set-g-01", "set-g-01-q-mcq", "B", global_only=True)

        # 3. Workspace A 的 AI 題目答錯
        b_ws = _make_ai_bundle(set_id="set-ws-01", subject="機率進階", workspace_id=ws_a)
        self.ai_repo.create_set(b_ws)
        self.practice_svc.submit_ai_answer("set-ws-01", "set-ws-01-q-mcq", "C", workspace_id=ws_a)

        # 全部錯題：共 3 筆（2 AI + 1 考古題）
        v_all = self.ctrl.refresh_view(source_filter=ALL_SOURCES_LABEL, scope_filter=SCOPE_ALL_VALUE)
        self.assertEqual(len(v_all["table_rows"]), 3)
        self.assertIn("AI 2 · 考古題 1", v_all["summary_html"])

        # 僅 AI 生成題目：2 筆
        v_ai = self.ctrl.refresh_view(source_filter=SOURCE_AI_LABEL, scope_filter=SCOPE_ALL_VALUE)
        self.assertEqual(len(v_ai["table_rows"]), 2)
        self.assertTrue(all(r[7] == "AI 生成" for r in v_ai["table_rows"]))

        # 僅原始考古題：1 筆
        v_past = self.ctrl.refresh_view(source_filter=SOURCE_PAST_EXAM_LABEL, scope_filter=SCOPE_ALL_VALUE)
        self.assertEqual(len(v_past["table_rows"]), 1)
        self.assertEqual(v_past["table_rows"][0][7], "原始考古題")

        # 全域資料：2 筆（考古題 + 全域 AI），絕不含 Workspace A 資料
        v_global = self.ctrl.refresh_view(scope_filter=SCOPE_GLOBAL_VALUE)
        self.assertEqual(len(v_global["table_rows"]), 2)
        self.assertTrue(all(r[8] == "全域" for r in v_global["table_rows"]))

        # Workspace A：1 筆，絕不含全域資料
        v_wsa = self.ctrl.refresh_view(scope_filter=ws_a)
        self.assertEqual(len(v_wsa["table_rows"]), 1)
        self.assertEqual(v_wsa["table_rows"][0][8], "期中統計資料夾")

        # 空 Workspace：0 筆，絕不回退全域
        v_empty = self.ctrl.refresh_view(scope_filter=ws_empty)
        self.assertEqual(v_empty["table_rows"], [])

        # Gradio 頁面與全站 app.build_app() 建構正常
        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["首頁", "錯題管理", "個人化練習"], value="首頁")
            t_state = gr.State(value=None)
            c = render_mistakes_page(
                app_blocks=demo,
                nav_radio=nav,
                page_name="錯題管理",
                controller=self.ctrl,
                practice_target_state=t_state,
            )
            self.assertIsNotNone(c)

        self.assertIsInstance(studyflow_app.build_app(), gr.Blocks)

    # ==================== 測試 4：AI 錯題詳情完整層次呈現 ====================

    def test_04_ai_wrong_question_detail_displays_all_required_fields(self):
        """測試 4: AI 錯題詳情完整顯示題目、難度、原答、正解、解析、錯因、缺少概念、步驟、規準、教材頁碼與版本"""
        bundle = _make_ai_bundle(
            set_id="set-detail-01",
            subject="統計學",
            workspace_id=None,
            generation_version="gen_v2.4",
            style_profile_id="style-stat-01",
            style_profile_version=4,
        )
        self.ai_repo.create_set(bundle)

        self.fake_llm.generate_json.return_value = {
            "verdict": "incorrect",
            "confidence": "high",
            "score": 45.0,
            "final_answer_correct": False,
            "steps_complete": False,
            "alternative_valid_method": False,
            "question_ambiguity_detected": False,
            "feedback": "求出了條件補事件 0.40，但忘記乘以 P(H)=0.20。",
            "error_reasons": ["忘記乘以 P(H)=0.20"],
            "missing_key_points": ["套用一般乘法法則乘以 P(H)=0.20 得 0.08"],
            "grading_details": [],
            "review_reason": "",
        }
        res = self.practice_svc.submit_ai_answer(
            "set-detail-01",
            "set-detail-01-q-calc",
            "步驟1: 1-0.6=0.40\n結果: 0.40",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-detail",
        )
        wid = res["wrong_question"]["wrong_id"]
        sel = self.ctrl.select_wrong_by_id(wid)
        html_out = sel["detail_html"]

        for expected in (
            "AI 生成題目",
            "計算題",
            "難度：中等",
            "水壓異常機率",
            "步驟1: 1-0.6=0.40",
            "0.08",
            "先求條件補機率 0.40",
            "忘記乘以 P(H)=0.20",
            "套用一般乘法法則乘以 P(H)=0.20 得 0.08",
            "步驟 1：求條件補事件機率",
            "評分規準（關鍵要點）",
            "機率論講義.pdf",
            "第 34 頁",
            "統計重點整理.docx",
            "第三章 一般乘法法則",
            "gen_v2.4",
            "教師風格 v4",
            "累計答錯：</strong>1 次",
        ):
            self.assertIn(expected, html_out, f"錯題詳情缺少必要欄位：{expected}")
        self.assertNotIn("sk-fake-detail", html_out)

    # ==================== 測試 5 & 6：AI 題目快照重練、答對更新狀態並保留歷史 ====================

    def test_05_and_06_ai_wrong_snapshot_retry_updates_status_and_preserves_history(self):
        """測試 5 & 6: 刪除原 AI 題組後仍可用錯題快照進入練習頁重練，答對更新為複習中且完整保留歷史紀錄"""
        bundle = _make_ai_bundle(set_id="set-snap-retry", subject="統計學", workspace_id=None)
        self.ai_repo.create_set(bundle)

        # 初次答錯進錯題本
        sub1 = self.practice_svc.submit_ai_answer("set-snap-retry", "set-snap-retry-q-mcq", "B", global_only=True)
        wid = sub1["wrong_question"]["wrong_id"]
        self.assertEqual(sub1["wrong_question"]["status"], "待複習")

        # 實體刪除原 AI 題組並重建索引，模擬原題組已不存在
        os.remove(os.path.join(self.ai_repo.sets_dir, "set-snap-retry.json"))
        self.ai_repo.rebuild_index()
        self.assertIsNone(self.practice_svc.get_ai_question("set-snap-retry", "set-snap-retry-q-mcq"))

        # 1. 錯題管理詳情改用快照顯示且仍可發起重新練習
        sel_snap = self.ctrl.select_wrong_by_id(wid)
        self.assertIn("快照模式提示", sel_snap["detail_html"])
        target = self.ctrl.prepare_retry_target(wid)
        self.assertTrue(target["ok"])
        self.assertEqual(target["wrong_id"], wid)

        # 2. 個人化練習頁以快照啟動指定重練（走 AI 自動批改模式，非自評）
        retry_view = self.practice_ctrl.start_targeted_wrong_retry(target["wrong_id"])
        self.assertTrue(retry_view["has_active_session"])
        self.assertEqual(retry_view["mode_label"], MODE_WRONG_LABEL)
        self.assertTrue(retry_view["show_ai_submit"])
        self.assertFalse(retry_view["show_self_eval"])
        self.assertIn("快照模式", retry_view["question_html"])

        # 3. 重練答對 -> 狀態由「待複習」推進為「複習中」、歷史紀錄保留 2 筆
        done_retry = self.practice_ctrl.submit_ai_current_answer(retry_view["session"], "A) 0.10", "")
        self.assertIn("批改結果：答對", done_retry["feedback_html"])
        updated_wrong = self.wrong_svc.get_wrong_question_by_id(wid)
        self.assertEqual(updated_wrong["status"], "複習中")
        self.assertEqual(updated_wrong["retry_count"], 1)
        self.assertEqual(updated_wrong["correct_retry_count"], 1)
        self.assertEqual(len(self.practice_svc.list_practice_records(ai_set_id="set-snap-retry")), 2)

    # ==================== 測試 7, 8, 9, 10, 11：needs_review 獨立呈現、重新批改成功／失敗與歷史保留 ====================

    def test_07_to_11_needs_review_isolation_regrade_outcomes_and_immutable_history(self):
        """測試 7–11: needs_review 獨立呈現不入錯題、重批答對／答錯／仍待複核／失敗皆正確且完整保留歷史"""
        bundle = _make_ai_bundle(set_id="set-nr-mgr", subject="統計學", workspace_id=None)
        self.ai_repo.create_set(bundle)

        # 產生 2 筆 needs_review 紀錄（LLM 暫時 503）
        self.fake_llm.generate_json.side_effect = RuntimeError("模擬 API 503 暫時不可用")
        ans_short_1 = "事件 B 已發生故樣本空間縮小到 B，所以除以 P(B)；P(B)=0 分母為零無定義。"
        nr_1 = self.practice_svc.submit_ai_answer(
            "set-nr-mgr",
            "set-nr-mgr-q-short",
            ans_short_1,
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-nr-1",
        )
        ans_calc_2 = "步驟1: 1-0.6=0.40, 結果: 0.40"
        nr_2 = self.practice_svc.submit_ai_answer(
            "set-nr-mgr",
            "set-nr-mgr-q-calc",
            ans_calc_2,
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-nr-1",
        )
        nr1_id = nr_1["record"]["practice_record_id"]
        nr2_id = nr_2["record"]["practice_record_id"]

        # 測試 7 & 8：needs_review 獨立呈現於待複核清單，絕不進入正式錯題本
        v0 = self.ctrl.refresh_view()
        self.assertEqual(v0["table_rows"], [])
        self.assertEqual(v0["nr_active_count"], 2)
        self.assertEqual(len(v0["nr_table_rows"]), 2)
        self.assertEqual(self.wrong_svc.list_wrong_questions(), [])

        sel_nr1 = self.ctrl.select_needs_review_by_id(nr1_id)
        self.assertTrue(sel_nr1["has_nr_selection"])
        self.assertIn("待複核（非答錯）", sel_nr1["nr_detail_html"])
        self.assertIn(ans_short_1, sel_nr1["nr_detail_html"])
        self.assertIn("為何要除以 P(B)", sel_nr1["nr_detail_html"])

        # 測試 10：重新批改依然遇到 API 失敗 -> 絕不判成答錯、仍留在待複核清單、不洩漏金鑰
        secret_fail = "sk-fake-regrade-fail-secret"
        self.fake_llm.generate_json.side_effect = RuntimeError(f"連線逾時 key={secret_fail}")
        v_fail = self.ctrl.regrade_needs_review_record(
            nr1_id,
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key=secret_fail,
        )
        self.assertEqual(v_fail["nr_active_count"], 2)
        self.assertIn("仍為待複核", v_fail["nr_notice_html"])
        self.assertNotIn("批改完成：答錯", v_fail["nr_notice_html"])
        self.assertNotIn(secret_fail, v_fail["nr_notice_html"])
        self.assertEqual(self.wrong_svc.list_wrong_questions(), [])
        # 歷史紀錄已從 2 筆增至 3 筆（不覆寫原紀錄），且詳情顯示重批歷史鏈
        self.assertEqual(len(self.practice_svc.list_practice_records(ai_set_id="set-nr-mgr")), 3)
        self.assertIn("歷史紀錄鏈", v_fail["nr_detail_html"])
        latest_nr1_id = v_fail["selected_nr_id"]
        self.assertNotEqual(latest_nr1_id, nr1_id)

        # 測試 9a：重新批改 nr1 成功且判對 -> 自待複核清單移除、不入錯題本、保留全部歷史
        self.fake_llm.generate_json.side_effect = None
        self.fake_llm.generate_json.return_value = {
            "verdict": "correct",
            "confidence": "high",
            "score": 96.0,
            "missing_key_points": [],
            "error_reasons": [],
            "question_ambiguity_detected": False,
            "feedback": "兩個關鍵概念皆清楚完整。",
            "grading_details": [],
            "review_reason": "",
        }
        v_ok = self.ctrl.regrade_needs_review_record(
            latest_nr1_id,
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key="sk-fake-ok",
        )
        self.assertEqual(v_ok["nr_active_count"], 1)
        self.assertIn("重新批改完成：答對", v_ok["nr_notice_html"])
        self.assertEqual(self.wrong_svc.list_wrong_questions(), [])
        self.assertEqual(len(self.practice_svc.list_practice_records(ai_set_id="set-nr-mgr")), 4)

        # 測試 9b：重新批改 nr2 成功且確定答錯 -> 自待複核清單移除，並由服務層自動收錄正式錯題本
        self.fake_llm.generate_json.return_value = {
            "verdict": "incorrect",
            "confidence": "high",
            "score": 40.0,
            "final_answer_correct": False,
            "steps_complete": False,
            "alternative_valid_method": False,
            "question_ambiguity_detected": False,
            "feedback": "忘記乘以 P(H)=0.20。",
            "error_reasons": ["忘記乘以 P(H)=0.20"],
            "missing_key_points": ["套用一般乘法法則乘以 P(H)=0.20 得 0.08"],
            "grading_details": [],
            "review_reason": "",
        }
        v_wrong = self.ctrl.regrade_needs_review_record(
            nr2_id,
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            personal_key="sk-fake-wrong",
        )
        self.assertEqual(v_wrong["nr_active_count"], 0)
        self.assertIn("重新批改完成：答錯", v_wrong["nr_notice_html"])
        self.assertEqual(len(v_wrong["table_rows"]), 1)
        self.assertEqual(v_wrong["table_rows"][0][7], "AI 生成")
        self.assertEqual(len(self.wrong_svc.list_wrong_questions()), 1)

        # 測試 11：確認全部 5 筆歷史紀錄皆完好無損、絕無覆寫
        all_recs = self.practice_svc.list_practice_records(ai_set_id="set-nr-mgr")
        self.assertEqual(len(all_recs), 5)
        rec_by_id = {r["practice_record_id"]: r for r in all_recs}
        self.assertEqual(rec_by_id[nr1_id]["status"], "needs_review")
        self.assertEqual(rec_by_id[nr2_id]["status"], "needs_review")
        self.assertEqual(rec_by_id[latest_nr1_id]["status"], "needs_review")


if __name__ == "__main__":
    unittest.main()
