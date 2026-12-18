# test_teacher_style_ui_integration.py
"""StudyFlow Phase A Step 2：教師命題風格分析 UI 與個人化練習完整整合測試

測試原則：
1. 全面使用獨立暫存目錄與 Mock LLM，嚴格阻斷 urllib.request.urlopen（0 次真實雲端 API 呼叫）。
2. 不觸碰正式 data/ 目錄。
3. 驗證 10 項核心整合條件：
   - 教師與考卷選擇、不同教師嚴格隔離
   - 執行教師命題風格分析（statistical_only 與 llm_hybrid）
   - 誠實渲染後端實際欄位，缺資料顯示「資料不足」絕不捏造
   - 單份考卷／低樣本誠實警告
   - 快取命中、強制重新分析與新增考卷版本升級（v1 -> v2）及版本歷程
   - 個人化練習端對端真正讀取、選擇並將教師風格注入 AI 出題 Prompt（全域與同科目 Workspace）
   - 不選教師風格時個人化練習仍正常運作
   - 個人 API Key 零洩漏
   - 既有 exams.py 與 app.build_app() 完整相容無回歸
"""

import copy
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import gradio as gr

import app as studyflow_app
from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_question_generator_service import AIQuestionGeneratorService
from src.data.llm_client import LLMClient
from src.data.practice_service import PracticeService
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.data.teacher_style_service import TeacherStyleService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.exams import render_exams_page
from src.ui.pages.practice import (
    AI_NO_STYLE_VALUE,
    AI_SCOPE_GLOBAL_VALUE,
    AI_SOURCE_PERSONAL_LABEL,
    PracticeController,
)
from src.ui.pages.teacher_style_panel import (
    STYLE_AI_SOURCE_PERSONAL,
    STYLE_AI_SOURCE_PLATFORM,
    TeacherStyleUIController,
    render_teacher_style_panel,
)


def _make_sample_exams():
    return [
        {
            "id": "exam-stat-pi-113",
            "filename": "113統計學期中考_皮世明.pdf",
            "subject": "統計學",
            "teacher": "皮世明",
            "year": "113",
            "exam_type": "期中考",
            "created_at": "2026-11-10 09:00:00",
        },
        {
            "id": "exam-stat-pi-114",
            "filename": "114統計學期末考_皮世明.pdf",
            "subject": "統計學",
            "teacher": "皮世明",
            "year": "114",
            "exam_type": "期末考",
            "created_at": "2026-12-01 09:00:00",
        },
        {
            "id": "exam-stat-lin-113",
            "filename": "113統計學期中考_林教授.pdf",
            "subject": "統計學",
            "teacher": "林教授",
            "year": "113",
            "exam_type": "期中考",
            "created_at": "2026-11-15 10:00:00",
        },
    ]


def _make_sample_questions():
    return {
        "exam-stat-pi-113": [
            {
                "id": "q_1",
                "display_number": "第 1 題",
                "question_type": "選擇題",
                "stem": "Given P(A)=0.4, P(B)=0.5 and P(A|B)=0.6, compute P(A ∩ B).",
                "options": ["A) 0.20", "B) 0.30", "C) 0.24", "D) 0.50"],
                "score": 10,
                "page": 1,
            },
            {
                "id": "q_2",
                "display_number": "第 2 題",
                "question_type": "計算題",
                "stem": "Calculate the conditional probability P(B|A) from the contingency table below.",
                "options": [],
                "tables": [{"headers": ["", "B", "B^c"], "rows": [["A", "12", "8"]]}],
                "sub_questions": [{"label": "(a)", "text": "Find P(B|A)"}],
                "score": 20,
                "page": 2,
            },
        ],
        "exam-stat-pi-114": [
            {
                "id": "q_1",
                "display_number": "第 1 題",
                "question_type": "選擇題",
                "stem": "Which statement correctly distinguishes mutually exclusive and independent events?",
                "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
                "score": 10,
                "page": 1,
            },
            {
                "id": "q_2",
                "display_number": "第 2 題",
                "question_type": "計算題",
                "stem": "Use Bayes' theorem to find the posterior probability given a positive sensor reading.",
                "options": [],
                "score": 25,
                "page": 1,
            },
        ],
        "exam-stat-lin-113": [
            {
                "id": "q_1",
                "display_number": "第 1 題",
                "question_type": "簡答題",
                "stem": "請解釋中央極限定理的直觀意義與適用前提。",
                "options": [],
                "score": 15,
                "page": 1,
            },
        ],
    }


def _make_sample_materials():
    materials = [
        {
            "material_id": "mat-stat-01",
            "title": "機率與統計講義.pdf",
            "original_filename": "機率與統計講義.pdf",
            "subject": "統計學",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-ds-01",
            "title": "資料結構講義.pdf",
            "original_filename": "資料結構講義.pdf",
            "subject": "資料結構",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
    ]
    contents = {
        "mat-stat-01": {
            "pages": [
                {
                    "page": 12,
                    "text": (
                        "條件機率定義為 P(A|B) = P(A ∩ B) / P(B)，其中 P(B) > 0。"
                        "一般乘法法則為 P(A ∩ B) = P(A|B) * P(B)。"
                        "貝氏定理（Bayes' theorem）用於更新條件發生後之後驗機率。"
                    ),
                }
            ]
        },
        "mat-ds-01": {
            "pages": [
                {
                    "page": 5,
                    "text": "堆疊（Stack）採用後進先出（LIFO）原則，核心操作包含 Push 與 Pop。",
                }
            ]
        },
    }
    return materials, contents


def _mock_style_llm_response(guidance_tag: str = "偏好情境表格與貝氏條件機率計算"):
    return {
        "frequent_topics": [
            {"topic": "條件機率與乘法法則", "question_count": 2, "ratio": 0.5, "notes": "結合列聯表出題"}
        ],
        "question_type_patterns": [
            {"question_type": "計算題", "structure": "提供情境數據並拆分子題要求逐步推導"}
        ],
        "difficulty_distribution": {
            "basic": 0.25,
            "medium": 0.5,
            "advanced": 0.25,
            "notes": "以中階應用計算為主",
        },
        "wording_and_phrasing": {
            "language_style": "英文題幹搭配明確數學符號",
            "common_directives": ["Compute", "Calculate", "Find"],
            "notes": "題幹簡潔且強調公式條件",
        },
        "calculation_style": ["常搭配 2x2 列聯表與條件機率分步計算"],
        "mcq_distractor_patterns": ["常將條件機率 P(A|B) 與交集機率 P(A∩B) 混淆設為干擾項"],
        "common_traps": ["忽略樣本空間縮小至已知事件 B"],
        "confusable_concepts": [["互斥事件", "獨立事件"]],
        "cross_exam_trends": ["期中與期末皆持續測驗條件機率延伸至貝氏定理"],
        "prompt_guidance_summary": f"【風格指引】{guidance_tag}，命題請使用全新日常情境並避免複製原考題。",
    }


def _mock_practice_gen_llm_response():
    return {
        "questions": [
            {
                "question_type": "選擇題",
                "difficulty": "中等",
                "stem": "某咖啡廳統計顧客點冰飲機率 P(I)=0.50，在點冰飲條件下加點甜點的機率 P(D|I)=0.40，請問同時點冰飲與甜點之機率 P(I ∩ D) 為何？",
                "options": ["A) 0.20", "B) 0.40", "C) 0.50", "D) 0.90"],
                "correct_answer": "A",
                "answer_format": "mcq_option",
                "solution_steps": ["P(I ∩ D) = P(D|I) * P(I) = 0.40 * 0.50 = 0.20"],
                "explanation": "套用一般乘法法則即可求得交集機率為 0.20。",
                "grading_rubric": {
                    "key_points": ["正確套用一般乘法法則 P(I∩D)=P(D|I)*P(I)"],
                    "common_mistakes": ["直接選 0.40 混淆條件機率與交集機率"],
                    "acceptable_variants": ["A"],
                },
                "concepts": ["條件機率", "一般乘法法則"],
                "material_citations": [
                    {
                        "material_id": "mat-stat-01",
                        "material_title": "機率與統計講義.pdf",
                        "file_type": "pdf",
                        "page": 12,
                        "section_index": None,
                        "section_info": "第 12 頁",
                        "excerpt": "一般乘法法則為 P(A ∩ B) = P(A|B) * P(B)。",
                    }
                ],
            }
        ]
    }


class TestTeacherStyleUIIntegration(unittest.TestCase):
    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Phase A Step 2 測試期間禁止呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_teacher_style_ui_")
        self.exams = _make_sample_exams()
        self.exam_qs = _make_sample_questions()
        self.materials, self.contents = _make_sample_materials()

        self.style_repo = JsonTeacherStyleRepository(
            storage_dir=os.path.join(self.tmp_dir, "teacher_styles"),
            auto_recover=True,
        )
        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice"),
            auto_recover=True,
        )
        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.tmp_dir, "workspaces"),
            auto_recover=True,
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)

        self.fake_llm = MagicMock()
        self.fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        self.fake_llm.get_provider.side_effect = LLMClient.get_provider

        self.style_svc = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: copy.deepcopy(self.exams),
            questions_loader=lambda eid: copy.deepcopy(self.exam_qs.get(eid, [])),
            llm_client=self.fake_llm,
        )
        self.style_ui_ctrl = TeacherStyleUIController(
            teacher_style_service=self.style_svc,
            exams_loader=lambda: copy.deepcopy(self.exams),
            questions_loader=lambda eid: copy.deepcopy(self.exam_qs.get(eid, [])),
            llm_client=self.fake_llm,
        )

        self.gen_svc = AIQuestionGeneratorService(
            repository=self.ai_repo,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            llm_client=self.fake_llm,
            materials_loader=lambda: copy.deepcopy(self.materials),
            material_content_loader=lambda mid: copy.deepcopy(self.contents.get(mid, {})),
            exams_loader=lambda: copy.deepcopy(self.exams),
            questions_loader=lambda eid: copy.deepcopy(self.exam_qs.get(eid, [])),
        )
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.grading_svc = AIGradingService(llm_client=self.fake_llm)
        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=os.path.join(self.tmp_dir, "practice_records.json"),
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: copy.deepcopy(self.exams),
            questions_loader=lambda eid: copy.deepcopy(self.exam_qs.get(eid, [])),
            ai_cache_file=os.path.join(self.tmp_dir, "ai_cache.json"),
            ai_practice_repository=self.ai_repo,
            ai_grading_service=self.grading_svc,
            workspace_service=self.ws_svc,
        )
        self.practice_ctrl = PracticeController(
            practice_service=self.practice_svc,
            wrong_service=self.wrong_svc,
            ai_generator_service=self.gen_svc,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
            llm_client=self.fake_llm,
        )

    def tearDown(self):
        self._urlopen_patcher.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # 1. 選擇教師與考卷（不同教師嚴格隔離）
    def test_01_teacher_group_and_exam_selection_strictly_isolated(self):
        groups = self.style_ui_ctrl.get_teacher_group_choices()
        vals = [v for _, v in groups]
        self.assertIn("統計學 || 皮世明", vals)
        self.assertIn("統計學 || 林教授", vals)
        self.assertEqual(len(vals), 2)

        pi_info = self.style_ui_ctrl.get_exams_for_group("統計學 || 皮世明")
        pi_eids = [v for _, v in pi_info["exam_choices"]]
        self.assertEqual(set(pi_eids), {"exam-stat-pi-113", "exam-stat-pi-114"})
        self.assertNotIn("exam-stat-lin-113", pi_eids)

        lin_info = self.style_ui_ctrl.get_exams_for_group("統計學 || 林教授")
        lin_eids = [v for _, v in lin_info["exam_choices"]]
        self.assertEqual(lin_eids, ["exam-stat-lin-113"])

    # 2 & 3 & 4. 執行分析（statistical_only 誠實標示資料不足 + 單份考卷低樣本警告）
    def test_02_statistical_only_honesty_and_single_exam_warning(self):
        env_clean = {
            "OPENAI_API_KEY": "",
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
            "STUDYFLOW_PLATFORM_PROVIDER": "",
            "STUDYFLOW_PLATFORM_MODEL": "",
        }
        with patch.dict(os.environ, env_clean, clear=False):
            view = self.style_ui_ctrl.run_style_analysis(
                selected_group="統計學 || 皮世明",
                selected_exam_ids=["exam-stat-pi-113"],
                force_reanalyze=False,
                ai_source_label=STYLE_AI_SOURCE_PLATFORM,
            )

        bundle = view["profile_bundle"]
        self.assertIsNotNone(bundle)
        prof = bundle["profile"]
        self.assertEqual(prof["analysis_meta"]["analysis_mode"], "statistical_only")
        self.assertEqual(prof["sample_stats"]["exam_count"], 1)
        self.assertEqual(prof["sample_stats"]["total_questions"], 2)

        html_out = view["result_html"]
        # 驗證確定性統計與來源考卷追溯
        self.assertIn("第一層：確定性實際觀察統計", html_out)
        self.assertIn("113統計學期中考_皮世明.pdf", html_out)
        self.assertIn("選擇題", html_out)
        self.assertIn("計算題", html_out)
        # 驗證 AI 語意未啟用時誠實顯示資料不足，不捏造內容
        self.assertIn("資料不足", html_out)
        self.assertIn("statistical_only", html_out)
        # 驗證單份考卷／低樣本強制提醒
        self.assertIn("樣本有限提醒", html_out)
        self.assertIn("不可視為該教師長期固定的出題習慣", html_out)

    # 3 & 5. llm_hybrid 分析、快取命中與版本升級（v1 -> v2）與版本歷程
    def test_03_llm_hybrid_cache_hit_and_version_bump(self):
        self.fake_llm.generate_json.return_value = _mock_style_llm_response("初版條件機率風格")
        secret_key = "sk-fake-style-panel-secret-999"

        # 第一次以個人 AI 執行（單卷）-> v1
        v1 = self.style_ui_ctrl.run_style_analysis(
            selected_group="統計學 || 皮世明",
            selected_exam_ids=["exam-stat-pi-113"],
            force_reanalyze=False,
            ai_source_label=STYLE_AI_SOURCE_PERSONAL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key=secret_key,
        )
        self.assertEqual(v1["profile_bundle"]["profile"]["current_version"], 1)
        self.assertEqual(v1["profile_bundle"]["profile"]["analysis_meta"]["analysis_mode"], "llm_hybrid")
        self.assertIn("條件機率與乘法法則", v1["result_html"])
        self.assertIn("英文題幹搭配明確數學符號", v1["result_html"])
        self.assertIn("僅供學習與出題參考，非確定事實", v1["result_html"])
        # 單份試卷絕不推論跨考試趨勢
        self.assertIn("單份試卷或樣本不足，不推論跨考試趨勢", v1["result_html"])
        # Key 零洩漏
        self.assertNotIn(secret_key, v1["result_html"])
        self.assertNotIn(secret_key, v1["notice_html"])
        self.assertNotIn(secret_key, json.dumps(v1["profile_bundle"], ensure_ascii=False))

        # 相同考卷且 force_reanalyze=False -> 命中快取，維持 v1，不重複呼叫 LLM
        call_count_after_v1 = self.fake_llm.generate_json.call_count
        v1_cached = self.style_ui_ctrl.run_style_analysis(
            selected_group="統計學 || 皮世明",
            selected_exam_ids=["exam-stat-pi-113"],
            force_reanalyze=False,
            ai_source_label=STYLE_AI_SOURCE_PERSONAL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key=secret_key,
        )
        self.assertEqual(self.fake_llm.generate_json.call_count, call_count_after_v1)
        self.assertEqual(v1_cached["profile_bundle"]["profile"]["current_version"], 1)
        self.assertIn("沿用既有快取", v1_cached["result_html"])

        # 新增第二份考卷重新分析 -> 自動升級 v2 且保留 version_history
        self.fake_llm.generate_json.return_value = _mock_style_llm_response("雙卷貝氏與列聯表綜合風格")
        v2 = self.style_ui_ctrl.run_style_analysis(
            selected_group="統計學 || 皮世明",
            selected_exam_ids=["exam-stat-pi-113", "exam-stat-pi-114"],
            force_reanalyze=False,
            ai_source_label=STYLE_AI_SOURCE_PERSONAL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key=secret_key,
        )
        self.assertEqual(v2["profile_bundle"]["profile"]["current_version"], 2)
        self.assertEqual(len(v2["profile_bundle"]["version_history"]), 1)
        self.assertIn("已更新至 v2", v2["result_html"])
        self.assertIn("版本更新歷程", v2["result_html"])
        self.assertIn("114統計學期末考_皮世明.pdf", v2["result_html"])
        self.assertIn("期中與期末皆持續測驗條件機率延伸至貝氏定理", v2["result_html"])

        # 強制更新（force_reanalyze=True）-> v3
        v3 = self.style_ui_ctrl.run_style_analysis(
            selected_group="統計學 || 皮世明",
            selected_exam_ids=["exam-stat-pi-113", "exam-stat-pi-114"],
            force_reanalyze=True,
            ai_source_label=STYLE_AI_SOURCE_PERSONAL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key=secret_key,
        )
        self.assertEqual(v3["profile_bundle"]["profile"]["current_version"], 3)
        self.assertEqual(len(v3["profile_bundle"]["version_history"]), 2)

    # 6 & 7. 個人化練習端對端真正使用教師風格（含全域與 Workspace）＋不選風格仍可正常生成
    def test_04_practice_generation_truly_uses_teacher_style_and_works_without_it(self):
        # Step A: 在教師命題風格 UI 執行分析（皮世明）
        self.fake_llm.generate_json.return_value = _mock_style_llm_response("皮老師專屬列聯表風格標記XYZ")
        style_view = self.style_ui_ctrl.run_style_analysis(
            selected_group="統計學 || 皮世明",
            selected_exam_ids=["exam-stat-pi-113", "exam-stat-pi-114"],
            ai_source_label=STYLE_AI_SOURCE_PERSONAL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key="sk-fake-style-key",
        )
        pi_pid = style_view["profile_bundle"]["profile"]["profile_id"]

        # Step B: 在個人化練習全域設定中可直接看到並選取此風格
        global_opts = self.practice_ctrl.get_ai_setup_options(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            selected_subject="統計學",
            selected_style_id=pi_pid,
        )
        self.assertIn(pi_pid, [v for _, v in global_opts["style_choices"]])
        self.assertEqual(global_opts["style_value"], pi_pid)
        self.assertIn("皮世明", global_opts["style_info_html"])

        # Step C: 建立統計學 Workspace 與資料結構 Workspace，驗證嚴格同科同 Workspace 隔離（預設不參考，不跨科亦不混入全域或他資料夾）
        ws_stat = self.ws_svc.create_workspace("統計課程工作區")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_stat, "mat-stat-01")
        self.ws_svc.add_exam_to_workspace(ws_stat, "exam-stat-pi-113")
        ws_ds = self.ws_svc.create_workspace("資料結構工作區")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_ds, "mat-ds-01")

        # 尚未於 ws_stat 建立教師風格前，ws_stat 僅有「不參考」選項，不得看到全域 pi_pid
        ws_stat_before = self.practice_ctrl.get_ai_setup_options(
            scope_value=ws_stat,
            selected_subject="統計學",
        )
        self.assertFalse(ws_stat_before["has_applicable_styles"])
        self.assertNotIn(pi_pid, [v for _, v in ws_stat_before["style_choices"]])

        # 建立 ws_stat 專屬風格與另一個 Workspace 專屬風格（後者不得出現在 ws_stat）
        ws_stat_style_res = self.style_svc.analyze_or_update_style(
            subject="統計學",
            teacher="皮世明",
            source_exam_ids=["exam-stat-pi-113"],
            workspace_id=ws_stat,
            ai_source="personal",
            provider="openai",
            model="gpt-4o-mini",
            personal_key="sk-fake-style-key",
        )
        ws_stat_pid = ws_stat_style_res["profile"]["profile_id"]

        ws_other = self.ws_svc.create_workspace("其他統計班級")["workspace"]["workspace_id"]
        self.ws_svc.add_exam_to_workspace(ws_other, "exam-stat-lin-113")
        other_res = self.style_svc.analyze_or_update_style(
            subject="統計學",
            teacher="林教授",
            source_exam_ids=["exam-stat-lin-113"],
            workspace_id=ws_other,
            ai_source="platform",
        )
        other_ws_pid = other_res["profile"]["profile_id"]

        ws_stat_opts = self.practice_ctrl.get_ai_setup_options(
            scope_value=ws_stat,
            selected_subject="統計學",
            selected_style_id=ws_stat_pid,
        )
        ws_stat_pids = [v for _, v in ws_stat_opts["style_choices"]]
        self.assertIn(ws_stat_pid, ws_stat_pids)
        self.assertNotIn(pi_pid, ws_stat_pids)
        self.assertNotIn(other_ws_pid, ws_stat_pids)

        ws_ds_opts = self.practice_ctrl.get_ai_setup_options(
            scope_value=ws_ds,
            selected_subject="資料結構",
        )
        self.assertNotIn(pi_pid, [v for _, v in ws_ds_opts["style_choices"]])
        self.assertNotIn(ws_stat_pid, [v for _, v in ws_ds_opts["style_choices"]])

        # Step D: 實際於個人化練習選取皮世明風格生成 AI 題組 -> 驗證 LLM Prompt 確實收到風格指引！
        captured_prompts = []
        scenarios = [
            (
                "某咖啡廳統計顧客點冰飲機率 P(I)=0.50，在點冰飲條件下加點甜點的機率 P(D|I)=0.40，請問同時點冰飲與甜點之機率 P(I ∩ D) 為何？",
                ["A) 0.20", "B) 0.40", "C) 0.50", "D) 0.90"],
                "P(I ∩ D) = P(D|I) * P(I) = 0.40 * 0.50 = 0.20",
            ),
            (
                "某圖書館觀察讀者借閱科普書機率 P(K)=0.60，且借閱科普書的讀者同時預約討論室機率 P(R|K)=0.30，求兩者同時發生的機率 P(K ∩ R)。",
                ["A) 0.18", "B) 0.30", "C) 0.60", "D) 0.90"],
                "P(K ∩ R) = P(R|K) * P(K) = 0.30 * 0.60 = 0.18",
            ),
            (
                "某運動中心會員購買游泳票機率 P(S)=0.40，購買游泳票者加租置物櫃機率 P(L|S)=0.25，求同時購買游泳票與租借置物櫃之機率 P(S ∩ L)。",
                ["A) 0.10", "B) 0.25", "C) 0.40", "D) 0.65"],
                "P(S ∩ L) = P(L|S) * P(S) = 0.25 * 0.40 = 0.10",
            ),
        ]

        def _capture_gen_json(prompt_arg="", *args, **kwargs):
            prompt_text = prompt_arg if prompt_arg else kwargs.get("prompt", "")
            idx = len(captured_prompts)
            captured_prompts.append(prompt_text)
            stem, opts, step = scenarios[idx % len(scenarios)]
            resp = _mock_practice_gen_llm_response()
            resp["questions"][0]["stem"] = stem
            resp["questions"][0]["options"] = opts
            resp["questions"][0]["solution_steps"] = [step]
            return resp

        self.fake_llm.generate_json.side_effect = _capture_gen_json

        gen_view_with_style = self.practice_ctrl.generate_ai_practice_set(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            subject="統計學",
            unit_or_concept="條件機率",
            count_choice="1",
            difficulty_choice="中等",
            question_types=["選擇題"],
            material_ids=["mat-stat-01"],
            style_profile_id=pi_pid,
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key="sk-fake-practice-key",
        )
        self.assertTrue(
            gen_view_with_style["has_active_session"],
            msg=f"生成失敗訊息：{gen_view_with_style.get('status_notice_html')}",
        )
        self.assertGreaterEqual(len(captured_prompts), 1)
        self.assertIn("皮老師專屬列聯表風格標記XYZ", captured_prompts[0])
        self.assertIn("皮世明", captured_prompts[0])

        set_id_styled = gen_view_with_style["session"]["ai_set_id"]
        saved_styled = self.ai_repo.load_set(set_id_styled)
        self.assertTrue(saved_styled["set_meta"]["style_reference"]["used_style"])
        self.assertEqual(saved_styled["set_meta"]["style_reference"]["profile_id"], pi_pid)
        self.assertEqual(saved_styled["set_meta"]["style_reference"]["teacher"], "皮世明")

        # Step D2: 於統計學 Workspace 中選取同 Workspace 教師風格，成功生成並寫入正確 workspace_id
        ws_prompt_start = len(captured_prompts)
        gen_view_ws_style = self.practice_ctrl.generate_ai_practice_set(
            scope_value=ws_stat,
            subject="統計學",
            unit_or_concept="條件機率",
            count_choice="1",
            difficulty_choice="中等",
            question_types=["選擇題"],
            material_ids=["mat-stat-01"],
            style_profile_id=ws_stat_pid,
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key="sk-fake-practice-key",
        )
        self.assertTrue(
            gen_view_ws_style["has_active_session"],
            msg=f"Workspace 風格生成失敗：{gen_view_ws_style.get('status_notice_html')}",
        )
        self.assertIn("皮老師專屬列聯表風格標記XYZ", captured_prompts[ws_prompt_start])
        saved_ws_styled = self.ai_repo.load_set(gen_view_ws_style["session"]["ai_set_id"])
        self.assertEqual(saved_ws_styled["set_meta"]["workspace_id"], ws_stat)
        self.assertEqual(saved_ws_styled["set_meta"]["style_reference"]["profile_id"], ws_stat_pid)

        # Step E: 不選教師風格（AI_NO_STYLE_VALUE）仍可正常生成題目，且 Prompt 不含教師風格指引
        plain_prompt_start = len(captured_prompts)
        gen_view_no_style = self.practice_ctrl.generate_ai_practice_set(
            scope_value=AI_SCOPE_GLOBAL_VALUE,
            subject="統計學",
            unit_or_concept="條件機率",
            count_choice="1",
            difficulty_choice="中等",
            question_types=["選擇題"],
            material_ids=["mat-stat-01"],
            style_profile_id=AI_NO_STYLE_VALUE,
            ai_source_label=AI_SOURCE_PERSONAL_LABEL,
            provider="openai",
            model="gpt-4o-mini",
            personal_key="sk-fake-practice-key",
        )
        self.assertTrue(
            gen_view_no_style["has_active_session"],
            msg=f"無風格生成失敗：{gen_view_no_style.get('status_notice_html')}",
        )
        self.assertNotIn("皮老師專屬列聯表風格標記XYZ", captured_prompts[plain_prompt_start])
        saved_plain = self.ai_repo.load_set(gen_view_no_style["session"]["ai_set_id"])
        self.assertFalse(saved_plain["set_meta"]["style_reference"]["used_style"])
        self.assertIsNone(saved_plain["set_meta"]["style_reference"]["profile_id"])

    # 8. 不同教師嚴格隔離（不可把林教授考卷混入皮世明分析，且各自保有獨立檔案）
    def test_05_different_teachers_strictly_isolated_and_rejected_on_mismatch(self):
        # 嘗試把林教授的考卷傳給皮世明分組 -> 必須被後端拒絕
        bad_view = self.style_ui_ctrl.run_style_analysis(
            selected_group="統計學 || 皮世明",
            selected_exam_ids=["exam-stat-lin-113"],
            ai_source_label=STYLE_AI_SOURCE_PLATFORM,
        )
        self.assertIn("未完成", bad_view["notice_html"])
        self.assertIsNone(
            self.style_svc.get_profile_by_scope("統計學", "皮世明", workspace_id=None)
        )

        # 分別建立皮世明與林教授的風格檔案 -> 兩份檔案完全獨立不互相覆蓋
        v_pi = self.style_ui_ctrl.run_style_analysis(
            selected_group="統計學 || 皮世明",
            selected_exam_ids=["exam-stat-pi-113"],
            ai_source_label=STYLE_AI_SOURCE_PLATFORM,
        )
        v_lin = self.style_ui_ctrl.run_style_analysis(
            selected_group="統計學 || 林教授",
            selected_exam_ids=["exam-stat-lin-113"],
            ai_source_label=STYLE_AI_SOURCE_PLATFORM,
        )
        pid_pi = v_pi["profile_bundle"]["profile"]["profile_id"]
        pid_lin = v_lin["profile_bundle"]["profile"]["profile_id"]
        self.assertNotEqual(pid_pi, pid_lin)
        self.assertEqual(v_pi["profile_bundle"]["profile"]["teacher"], "皮世明")
        self.assertEqual(v_lin["profile_bundle"]["profile"]["teacher"], "林教授")
        self.assertEqual(len(self.style_ui_ctrl.get_saved_profile_choices()), 2)

    # 9 & 10. 既有考題頁向後相容渲染 + 完整 app.build_app() 整合無回歸
    def test_06_exams_page_and_full_app_build_without_regression(self):
        # 1. render_teacher_style_panel 獨立建構正常
        with gr.Blocks() as demo1:
            nav = gr.Radio(choices=["教師考題分析", "個人化練習"], value="教師考題分析")
            ctrl = render_teacher_style_panel(
                controller=self.style_ui_ctrl,
                nav_radio=nav,
                app_blocks=demo1,
                page_name="教師考題分析",
            )
            self.assertIs(ctrl, self.style_ui_ctrl)

        # 2. render_exams_page() 舊式無參數呼叫仍 100% 向後相容
        with gr.Blocks() as demo2:
            page_legacy = render_exams_page()
            self.assertIsNotNone(page_legacy)

        # 3. render_exams_page(...) 傳入完整參數正常建構且含教師命題風格分析按鈕
        with gr.Blocks() as demo3:
            nav3 = gr.Radio(choices=["教師考題分析", "個人化練習"], value="教師考題分析")
            page_wired = render_exams_page(
                app_blocks=demo3,
                nav_radio=nav3,
                page_name="教師考題分析",
                teacher_style_controller=self.style_ui_ctrl,
            )
            self.assertIsNotNone(page_wired)
        btn_values = [
            getattr(c, "value", "")
            for c in demo3.blocks.values()
            if isinstance(c, gr.Button)
        ]
        self.assertIn("執行教師命題風格分析", btn_values)
        self.assertIn("重新分析並更新版本", btn_values)
        self.assertIn("🤖 啟動 AI 考點與出題風格分析", btn_values)  # 既有考題分析功能完整保留

        # 4. 完整 app.build_app() 組裝正常
        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
