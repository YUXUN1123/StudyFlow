# test_platform_ai_integration.py
"""StudyFlow Platform AI Configuration — Step 3 跨模組整合與最終驗收測試

涵蓋範圍：
1. Gemini / OpenAI / Anthropic 三家平台 Provider 與 STUDYFLOW_PLATFORM_MODEL 一致傳遞。
2. 五大 AI 功能（AI 學習助教、AI 個人化出題、AI 自動批改、教師出題風格分析、教師考題分析）統一採用平台設定，且平台模式嚴格隔離殘留之個人 provider / model / personal_key。
3. 指定平台 Provider 缺少 Key 時絕不切換他家 Provider、零 API 呼叫。
4. 無效 STUDYFLOW_PLATFORM_PROVIDER / STUDYFLOW_PLATFORM_MODEL 採 fail-closed、零 API 呼叫，且 TeacherStyleService 維持 fail-fast。
5. Personal AI 完全不受平台環境變數（含無效值）影響。
6. AI 助教與個人化練習 UI 狀態列遇到無效設定不崩潰且誠實呈現。
7. 統一敏感資訊遮罩：個人 Key、全部平台環境金鑰、Bearer Token、sk-/AIza、完整敏感 URL 絕不外洩至回傳值、fallback_reason、review_reason 或磁碟檔案。
8. Workspace 教材隔離、教師風格隔離與 needs_review 零污染確認無回歸。

全部使用暫存目錄、隔離環境變數與 Mock，絕不呼叫真實雲端 API，亦不觸碰正式 data/。
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import src.data.ai_analysis_service as ai_analysis_module
from src.data.ai_analysis_service import AIAnalysisService
from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_question_generator_service import (
    AIPracticeValidationError,
    AIQuestionGeneratorService,
)
from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import ConversationService
from src.data.llm_client import (
    AnthropicProvider,
    GeminiProvider,
    LLMClient,
    OpenAIProvider,
)
from src.data.practice_service import PracticeService
from src.data.qa_service import QAService
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.data.teacher_style_service import (
    TeacherStyleService,
    TeacherStyleValidationError,
)
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.ai_assistant import AIAssistantController
from src.ui.pages.practice import PracticeController


def _make_provider_http_response(provider: str, text_content: str) -> MagicMock:
    if provider == "gemini":
        body = {"candidates": [{"content": {"parts": [{"text": text_content}]}}]}
    elif provider == "openai":
        body = {"choices": [{"message": {"content": text_content}}]}
    elif provider == "anthropic":
        body = {"content": [{"text": text_content}]}
    else:
        raise AssertionError(f"Unexpected provider: {provider}")
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    resp.read.return_value = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return resp


def _assert_http_request_matches(
    test_case: unittest.TestCase,
    req,
    expected_provider: str,
    expected_model: str,
) -> None:
    if expected_provider == "gemini":
        test_case.assertIn(f"/models/{expected_model}:generateContent", req.full_url)
    elif expected_provider == "openai":
        test_case.assertEqual(req.full_url, "https://api.openai.com/v1/chat/completions")
        sent = json.loads(req.data.decode("utf-8"))
        test_case.assertEqual(sent["model"], expected_model)
    elif expected_provider == "anthropic":
        test_case.assertEqual(req.full_url, "https://api.anthropic.com/v1/messages")
        sent = json.loads(req.data.decode("utf-8"))
        test_case.assertEqual(sent["model"], expected_model)


def _valid_generated_mcq_payload(material_id: str = "mat-stat-1", variant: int = 0) -> str:
    scenarios = [
        (
            "某汽車零件檢驗發現，樣本中屬於高溫測試組的比率為 0.4，同時屬於高溫組且通過耐久標準的比率為 0.16，請問在已知屬高溫測試組的前提下通過耐久標準的條件機率為何？",
            ["A) 0.20", "B) 0.40", "C) 0.56", "D) 0.64"],
            "B",
            "套用條件機率定義公式 P(A|B) = P(A ∩ B) / P(B) = 0.16 / 0.4 = 0.40。",
        ),
        (
            "某圖書館統計顯示，全體借閱者中借閱專業期刊者占 0.5，且同時借閱專業期刊並使用電子資料庫者占 0.3，請問在已知借閱專業期刊條件下使用電子資料庫的條件機率為何？",
            ["A) 0.15", "B) 0.50", "C) 0.60", "D) 0.80"],
            "C",
            "依條件機率公式 P(E|J) = P(E ∩ J) / P(J) = 0.3 / 0.5 = 0.60。",
        ),
        (
            "某氣象站紀錄指出，冬季午後出現強風的機率為 0.25，且午後同時出現強風與降雨的機率為 0.10，請問在已知午後出現強風的條件下發生降雨的條件機率為何？",
            ["A) 0.40", "B) 0.25", "C) 0.15", "D) 0.35"],
            "A",
            "依條件機率定義 P(R|W) = P(R ∩ W) / P(W) = 0.10 / 0.25 = 0.40。",
        ),
        (
            "某校園咖啡店調查顯示，點選燕麥奶飲品的顧客占 0.30，其中同時加購手工餅乾者占全體顧客的 0.12，請問已知顧客點選燕麥奶飲品時加購手工餅乾的條件機率為何？",
            ["A) 0.36", "B) 0.40", "C) 0.42", "D) 0.18"],
            "B",
            "套用條件機率定義 P(C|O) = P(C ∩ O) / P(O) = 0.12 / 0.30 = 0.40。",
        ),
    ]
    stem, options, ans, expl = scenarios[variant % len(scenarios)]
    return json.dumps(
        {
            "questions": [
                {
                    "question_type": "選擇題",
                    "difficulty": "中等",
                    "stem": stem,
                    "options": options,
                    "correct_answer": ans,
                    "answer_format": "mcq_option",
                    "solution_steps": [
                        "依據條件機率定義 P(A|B) = P(A ∩ B) / P(B)",
                        expl,
                    ],
                    "explanation": expl,
                    "grading_rubric": {
                        "key_points": ["條件機率定義 P(A|B) = P(A ∩ B) / P(B)"],
                        "common_mistakes": ["誤將交集機率直接當成條件機率"],
                        "acceptable_variants": [ans],
                    },
                    "concepts": ["條件機率"],
                    "material_citations": [
                        {
                            "material_id": material_id,
                            "page": 3,
                            "section_index": None,
                            "excerpt": "條件機率定義為 P(A|B) = P(A ∩ B) / P(B)",
                        }
                    ],
                }
            ]
        },
        ensure_ascii=False,
    )


def _valid_grading_payload(verdict: str = "correct", score: float = 95.0) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "confidence": "high",
            "score": score,
            "feedback": "核心概念完整且公式應用正確。",
            "error_reasons": [],
            "missing_key_points": [],
            "grading_details": [
                {"criterion": "核心定義正確", "met": True, "score_ratio": 1.0, "comment": "清楚說明樣本空間縮減"}
            ],
            "review_reason": "",
        },
        ensure_ascii=False,
    )


def _valid_teacher_style_payload() -> str:
    return json.dumps(
        {
            "frequent_topics": [{"topic": "條件機率", "ratio": 0.5, "question_count": 3, "notes": "常考定義與情境換算"}],
            "question_type_patterns": [{"question_type": "選擇題", "structure": "情境簡述加四選一"}],
            "difficulty_distribution": {"basic": 0.3, "medium": 0.5, "advanced": 0.2, "notes": "以中階應用為主"},
            "wording_and_phrasing": {"language_style": "中英夾雜", "common_directives": ["求", "Given"], "notes": "偏重條件敘述"},
            "mcq_distractor_patterns": ["顛倒條件與結論事件"],
            "calculation_style": ["分步驟列出公式與代入值"],
            "common_traps": ["忽略分母需為條件事件機率 P(B)"],
            "confusable_concepts": [["P(A|B)", "P(B|A)"]],
            "cross_exam_trends": [],
            "unconfirmed_trends": ["僅單份樣本，尚無法確認跨學年趨勢"],
            "prompt_guidance_summary": "側重條件機率觀念辨析與生活情境代入，避免直接重複原題數字。",
        },
        ensure_ascii=False,
    )


def _valid_exam_analysis_payload() -> str:
    return json.dumps(
        {
            "knowledge_points": [
                {
                    "name": "條件機率",
                    "description": "已知條件事件發生下之機率計算",
                    "matching_question_numbers": ["一、選擇題 - 第 1 題"],
                    "reasoning": "原題直接要求計算 P(A|B)",
                }
            ],
            "important_formulas": [
                {
                    "name": "條件機率公式",
                    "formula": "P(A|B) = P(A ∩ B) / P(B)",
                    "purpose": "計算事件 A 在 B 發生下之條件機率",
                    "matching_question_numbers": ["一、選擇題 - 第 1 題"],
                    "reasoning": "第 1 題直接代入計算",
                }
            ],
            "key_terms": [
                {
                    "term": "Conditional Probability",
                    "meaning": "條件機率",
                    "matching_question_numbers": ["一、選擇題 - 第 1 題"],
                    "reasoning": "核心測驗名詞",
                }
            ],
            "question_methods": [
                {"method_name": "公式計算", "matching_question_numbers": ["一、選擇題 - 第 1 題"]}
            ],
        },
        ensure_ascii=False,
    )


class TestPlatformAIIntegrationStep3(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_step3_platform_ai_")
        self.cache_file = os.path.join(self.tmp_dir, "ai_analysis_cache.json")
        self._cache_patch = patch.object(
            ai_analysis_module, "AI_ANALYSIS_STORAGE_FILE", self.cache_file
        )
        self._cache_patch.start()

        # 共用隔離儲存層
        self.conv_repo = JsonConversationRepository(storage_dir=os.path.join(self.tmp_dir, "conversations"))
        self.ws_repo = JsonWorkspaceRepository(storage_dir=os.path.join(self.tmp_dir, "workspaces"))
        self.ws_service = WorkspaceService(repository=self.ws_repo)
        self.conv_service = ConversationService(
            repository=self.conv_repo,
            workspace_material_ids_resolver=self.ws_service.resolve_allowed_material_ids,
        )
        self.style_repo = JsonTeacherStyleRepository(storage_dir=os.path.join(self.tmp_dir, "teacher_styles"))
        self.ai_practice_repo = JsonAIPracticeRepository(storage_dir=os.path.join(self.tmp_dir, "ai_practice"))
        self.wrong_service = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json"),
        )
        self.grading_service = AIGradingService()
        self.practice_service = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=os.path.join(self.tmp_dir, "practice_records.json"),
            wrong_question_service=self.wrong_service,
            ai_practice_repository=self.ai_practice_repo,
            ai_grading_service=self.grading_service,
            questions_loader=lambda eid: self.questions_by_exam.get(eid, []),
            exams_loader=lambda: self.sample_exams,
        )

        # 隔離教材、考卷與題目測試資料
        self.mock_materials = [
            {
                "material_id": "mat-stat-1",
                "title": "統計講義.pdf",
                "original_filename": "統計講義.pdf",
                "subject": "統計學",
                "file_type": "pdf",
            },
            {
                "material_id": "mat-os-1",
                "title": "作業系統講義.pdf",
                "original_filename": "作業系統講義.pdf",
                "subject": "作業系統",
                "file_type": "pdf",
            },
        ]
        self.mock_contents = {
            "mat-stat-1": {
                "file_type": "pdf",
                "pages": [
                    {
                        "page": 3,
                        "text": (
                            "條件機率（Conditional Probability）是指在已知事件 B 已經發生的前提下，事件 A 發生的機率。"
                            "公式定義為 P(A|B) = P(A ∩ B) / P(B)，其中分母 P(B) 必須大於 0。"
                            "幾何直覺上，已知 B 發生會使原本的樣本空間縮減為事件 B，因此需要除以 P(B) 重新正規化。"
                        ),
                    }
                ],
            },
            "mat-os-1": {
                "file_type": "pdf",
                "pages": [
                    {
                        "page": 1,
                        "text": "CPU 排程演算法包含 FCFS、SJF 與 Round Robin，行程狀態包含 Ready、Running 與 Waiting。",
                    }
                ],
            },
        }
        self.sample_exams = [
            {
                "id": "exam-stat-1",
                "subject": "統計學",
                "teacher": "王教授",
                "year": "113",
                "exam_type": "期中考",
                "filename": "113_stat_midterm.pdf",
            },
            {
                "id": "exam-os-1",
                "subject": "作業系統",
                "teacher": "陳教授",
                "year": "113",
                "exam_type": "期中考",
                "filename": "113_os_midterm.pdf",
            },
        ]
        self.questions_by_exam = {
            "exam-stat-1": [
                {
                    "number": "1",
                    "display_number": "一、選擇題 - 第 1 題",
                    "question_type": "選擇題",
                    "page": 1,
                    "exam_filename": "113_stat_midterm.pdf",
                    "stem": "Given P(A and B)=0.12 and P(B)=0.3, find P(A|B).",
                    "options": ["(A) 0.2", "(B) 0.4", "(C) 0.5", "(D) 0.6"],
                    "sub_questions": [],
                }
            ],
            "exam-os-1": [
                {
                    "number": "1",
                    "display_number": "一、選擇題 - 第 1 題",
                    "question_type": "選擇題",
                    "page": 1,
                    "exam_filename": "113_os_midterm.pdf",
                    "stem": "Which scheduling algorithm prevents starvation using aging?",
                    "options": ["(A) SJF", "(B) Priority with aging"],
                    "sub_questions": [],
                }
            ],
        }
        self.short_answer_question = {
            "ai_question_id": "aiq-short-1",
            "set_id": "set-short-1",
            "subject": "統計學",
            "question_type": "簡答題",
            "stem": "請解釋條件機率公式 P(A|B) = P(A ∩ B) / P(B) 為何要除以 P(B)。",
            "correct_answer": "因為已知事件 B 發生後，樣本空間縮小到事件 B，故須以 P(B) 作為新的總機率分母進行正規化。",
            "explanation": "樣本空間由 S 縮減為 B。",
            "grading_rubric": {
                "key_points": ["已知 B 發生使樣本空間縮小為 B", "除以 P(B) 進行正規化"],
                "common_mistakes": ["混淆 P(A|B) 與 P(A ∩ B)"],
                "acceptable_variants": ["以 B 作為新的樣本空間"],
            },
            "concepts": ["條件機率"],
        }

        self.style_service = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: self.sample_exams,
            questions_loader=lambda eid: self.questions_by_exam.get(eid, []),
        )
        self.generator_service = AIQuestionGeneratorService(
            repository=self.ai_practice_repo,
            teacher_style_service=self.style_service,
            workspace_service=self.ws_service,
            materials_loader=lambda: self.mock_materials,
            material_content_loader=lambda mid: self.mock_contents.get(mid, {}),
            exams_loader=lambda: self.sample_exams,
            questions_loader=lambda eid: self.questions_by_exam.get(eid, []),
        )

    def tearDown(self):
        self._cache_patch.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_all_five_ai_features_honor_platform_provider_and_model_and_ignore_residual_personal_params(self):
        """測試 1 & 2 & 3: 三家 Provider 與 STUDYFLOW_PLATFORM_MODEL 在五大 AI 功能完全一致，且平台模式嚴格隔離殘留個人參數"""
        matrix = [
            ("gemini", "GEMINI_API_KEY", "AIzaPlatGemKey0001", "gemini-3.8-flash", "openai", "gpt-4o"),
            ("openai", "OPENAI_API_KEY", "sk-plat-openai-0002", "gpt-4.1-mini", "gemini", "gemini-3.5-flash-lite"),
            ("anthropic", "ANTHROPIC_API_KEY", "sk-ant-plat-0003", "claude-3-5-sonnet-latest", "openai", "gpt-4o-mini"),
        ]

        for idx, (plat_prov, env_key_name, env_key_val, plat_model, residual_prov, residual_model) in enumerate(matrix):
            env = {
                "STUDYFLOW_PLATFORM_PROVIDER": plat_prov,
                "STUDYFLOW_PLATFORM_MODEL": plat_model,
                env_key_name: env_key_val,
                # 同時塞入其他供應商金鑰，驗證絕不誤切
                "OPENAI_API_KEY": env_key_val if env_key_name == "OPENAI_API_KEY" else "sk-other-unused-key",
                "GEMINI_API_KEY": env_key_val if env_key_name == "GEMINI_API_KEY" else "AIzaOtherUnusedKey99999",
                "ANTHROPIC_API_KEY": env_key_val if env_key_name == "ANTHROPIC_API_KEY" else "sk-ant-other-unused-key",
            }
            with self.subTest(provider=plat_prov, model=plat_model), patch.dict(os.environ, env, clear=True):
                # (1) AI 學習助教（ConversationService -> QAService -> LLMClient）
                with patch(
                    "urllib.request.urlopen",
                    return_value=_make_provider_http_response(
                        plat_prov, "條件機率是指在已知事件 B 發生時事件 A 發生的機率（統計講義.pdf 第 3 頁）。"
                    ),
                ) as mock_open:
                    qa_conv = self.conv_service.ask_new_question(
                        question="什麼是條件機率？",
                        subject="統計學",
                        mode="hybrid_tutor",
                        ai_source="platform",
                        # 刻意傳入殘留個人參數，驗證平台模式完全忽略
                        provider=residual_prov,
                        model=residual_model,
                        personal_key="sk-residual-personal-must-ignore",
                        materials_override=self.mock_materials,
                        contents_override=self.mock_contents,
                    )
                _assert_http_request_matches(self, mock_open.call_args[0][0], plat_prov, plat_model)
                asst_msg = qa_conv["assistant_message"]
                self.assertEqual(asst_msg["provider"], plat_prov)
                self.assertEqual(asst_msg["model"], plat_model)

                # (2) AI 個人化出題（AIQuestionGeneratorService）
                with patch(
                    "urllib.request.urlopen",
                    return_value=_make_provider_http_response(plat_prov, _valid_generated_mcq_payload(variant=idx)),
                ) as mock_open:
                    gen_res = self.generator_service.generate_practice_set(
                        subject="統計學",
                        material_ids=["mat-stat-1"],
                        count=1,
                        question_types=["選擇題"],
                        ai_source="platform",
                        provider=residual_prov,
                        model=residual_model,
                        personal_key="sk-residual-personal-must-ignore",
                        enable_independent_solver=False,
                    )
                self.assertEqual(gen_res["status"], "success")
                _assert_http_request_matches(self, mock_open.call_args[0][0], plat_prov, plat_model)
                gen_meta = gen_res["set_meta"]["llm_meta"]
                self.assertEqual(gen_meta["provider"], plat_prov)
                self.assertEqual(gen_meta["model"], plat_model)

                # (3) AI 自動批改（AIGradingService 簡答題）
                with patch(
                    "urllib.request.urlopen",
                    return_value=_make_provider_http_response(plat_prov, _valid_grading_payload()),
                ) as mock_open:
                    grade_res = self.grading_service.grade_answer(
                        self.short_answer_question,
                        "已知事件 B 發生會讓樣本空間縮減為 B，因此要除以 P(B) 來正規化。",
                        ai_source="platform",
                        provider=residual_prov,
                        model=residual_model,
                        personal_key="sk-residual-personal-must-ignore",
                    )
                self.assertEqual(grade_res["verdict"], "correct")
                _assert_http_request_matches(self, mock_open.call_args[0][0], plat_prov, plat_model)
                self.assertEqual(grade_res["llm_meta"]["provider"], plat_prov)
                self.assertEqual(grade_res["llm_meta"]["model"], plat_model)

                # (4) 教師出題風格分析（TeacherStyleService）
                with patch(
                    "urllib.request.urlopen",
                    return_value=_make_provider_http_response(plat_prov, _valid_teacher_style_payload()),
                ) as mock_open:
                    style_res = self.style_service.analyze_or_update_style(
                        subject="統計學",
                        teacher="王教授",
                        source_exam_ids=["exam-stat-1"],
                        ai_source="platform",
                        provider=residual_prov,
                        model=residual_model,
                        personal_key="sk-residual-personal-must-ignore",
                        force_reanalyze=True,
                    )
                self.assertEqual(style_res["analysis_mode"], "llm_hybrid")
                _assert_http_request_matches(self, mock_open.call_args[0][0], plat_prov, plat_model)
                s_meta = style_res["profile"]["analysis_meta"]
                self.assertEqual(s_meta["provider"], plat_prov)
                self.assertEqual(s_meta["model"], plat_model)

                # (5) 教師考題分析（AIAnalysisService）
                with patch(
                    "urllib.request.urlopen",
                    return_value=_make_provider_http_response(plat_prov, _valid_exam_analysis_payload()),
                ) as mock_open:
                    exam_res = AIAnalysisService.analyze_exam_ai(
                        subject="統計學",
                        teacher="王教授",
                        year="113",
                        exam_type="期中考",
                        questions=self.questions_by_exam["exam-stat-1"],
                        exam_count=1,
                        force_refresh=True,
                    )
                self.assertTrue(exam_res["success"])
                _assert_http_request_matches(self, mock_open.call_args[0][0], plat_prov, plat_model)
                self.assertEqual(exam_res["data"]["engine_type"], "gemini_ai")
                self.assertEqual(exam_res["data"]["provider"], plat_prov)
                self.assertEqual(exam_res["data"]["model"], plat_model)

    def test_02_missing_key_for_specified_platform_provider_never_switches_across_all_five_features(self):
        """測試 4: 指定平台 Provider 缺少 Key（但其他供應商有 Key）時，五大功能皆零 API 呼叫且絕不切換供應商"""
        env = {
            "STUDYFLOW_PLATFORM_PROVIDER": "anthropic",
            "OPENAI_API_KEY": "sk-openai-present-must-not-use",
            "GEMINI_API_KEY": "AIzaGeminiPresentMustNotUse99999",
        }
        with patch.dict(os.environ, env, clear=True), patch("urllib.request.urlopen") as mock_open:
            # 1. AI 學習助教
            qa_res = QAService.answer_question(
                question="什麼是條件機率？",
                subject="統計學",
                mode="hybrid_tutor",
                ai_source="platform",
                materials_override=self.mock_materials,
                contents_override=self.mock_contents,
            )
            self.assertEqual(qa_res["status"], "fallback_no_key")
            self.assertEqual(qa_res["provider"], "anthropic")

            # 2. AI 個人化出題
            gen_res = self.generator_service.generate_practice_set(
                subject="統計學",
                material_ids=["mat-stat-1"],
                count=1,
                ai_source="platform",
            )
            self.assertEqual(gen_res["status"], "ai_unavailable")

            # 3. AI 自動批改（降級 needs_review，絕不誤判為錯）
            grade_res = self.grading_service.grade_answer(
                self.short_answer_question,
                "已知事件 B 發生使樣本空間縮小到事件 B。",
                ai_source="platform",
            )
            self.assertEqual(grade_res["verdict"], "needs_review")

            # 4. 教師出題風格分析（缺少 Key 降級 statistical_only）
            style_res = self.style_service.analyze_or_update_style(
                subject="統計學",
                teacher="王教授",
                source_exam_ids=["exam-stat-1"],
                ai_source="platform",
                force_reanalyze=True,
            )
            self.assertEqual(style_res["analysis_mode"], "statistical_only")

            # 5. 教師考題分析（降級 local_rules）
            exam_res = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王教授",
                year="113",
                exam_type="期中考",
                questions=self.questions_by_exam["exam-stat-1"],
                exam_count=1,
                force_refresh=True,
            )
            self.assertEqual(exam_res["data"]["engine_type"], "local_rules")
            self.assertEqual(exam_res["data"]["provider"], "anthropic")

        mock_open.assert_not_called()

    def test_03_invalid_platform_provider_and_invalid_model_fail_closed_with_zero_api_calls(self):
        """測試 5 & 6: 無效 STUDYFLOW_PLATFORM_PROVIDER / STUDYFLOW_PLATFORM_MODEL 在五大功能皆 fail-closed、零 API 呼叫"""
        invalid_envs = [
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "unknown_llm",
                "OPENAI_API_KEY": "sk-must-not-be-called",
                "GEMINI_API_KEY": "AIzaMustNotBeCalled123456",
            },
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
                "STUDYFLOW_PLATFORM_MODEL": "../bad?key=1",
                "GEMINI_API_KEY": "AIzaMustNotBeCalled123456",
            },
        ]

        for bad_env in invalid_envs:
            with self.subTest(env=bad_env), patch.dict(os.environ, bad_env, clear=True), patch(
                "urllib.request.urlopen"
            ) as mock_open:
                # 1. AI 學習助教
                qa_res = QAService.answer_question(
                    question="什麼是條件機率？",
                    subject="統計學",
                    mode="hybrid_tutor",
                    ai_source="platform",
                    materials_override=self.mock_materials,
                    contents_override=self.mock_contents,
                )
                self.assertEqual(qa_res["status"], "fallback_api_error")
                self.assertIsNone(qa_res["provider"])
                self.assertIsNone(qa_res["model"])

                # 2. AI 個人化出題（fail-closed 拋驗證錯誤）
                with self.assertRaises(AIPracticeValidationError):
                    self.generator_service.generate_practice_set(
                        subject="統計學",
                        material_ids=["mat-stat-1"],
                        count=1,
                        ai_source="platform",
                    )

                # 3. AI 自動批改（轉交 needs_review，不污染正確率與錯題）
                grade_res = self.grading_service.grade_answer(
                    self.short_answer_question,
                    "已知事件 B 發生使樣本空間縮小到事件 B。",
                    ai_source="platform",
                )
                self.assertEqual(grade_res["verdict"], "needs_review")

                # 4. 教師出題風格分析（保留既有 fail-fast 語意）
                with self.assertRaises(TeacherStyleValidationError):
                    self.style_service.analyze_or_update_style(
                        subject="統計學",
                        teacher="王教授",
                        source_exam_ids=["exam-stat-1"],
                        ai_source="platform",
                        force_reanalyze=True,
                    )

                # 5. 教師考題分析（降級 local_rules）
                exam_res = AIAnalysisService.analyze_exam_ai(
                    subject="統計學",
                    teacher="王教授",
                    year="113",
                    exam_type="期中考",
                    questions=self.questions_by_exam["exam-stat-1"],
                    exam_count=1,
                    force_refresh=True,
                )
                self.assertEqual(exam_res["data"]["engine_type"], "local_rules")
                self.assertIsNone(exam_res["data"]["provider"])
                self.assertIsNone(exam_res["data"]["model"])

                mock_open.assert_not_called()

    def test_04_personal_ai_completely_isolated_from_platform_env_overrides_and_invalid_values(self):
        """測試 7: Personal AI 在平台環境設為他家覆寫或無效值時，五大功能皆完全不受干擾"""
        hostile_platform_env = {
            "STUDYFLOW_PLATFORM_PROVIDER": "invalid_provider_xyz",
            "STUDYFLOW_PLATFORM_MODEL": "../invalid model",
            "OPENAI_API_KEY": "sk-platform-should-not-interfere",
            "GEMINI_API_KEY": "AIzaPlatformShouldNotInterfere99",
        }
        with patch.dict(os.environ, hostile_platform_env, clear=True):
            # 1. AI 學習助教 Personal AI (Anthropic 自訂模型)
            with patch(
                "urllib.request.urlopen",
                return_value=_make_provider_http_response("anthropic", "個人 AI 回答條件機率。"),
            ) as mock_open:
                conv_res = self.conv_service.ask_new_question(
                    question="什麼是條件機率？",
                    subject="統計學",
                    mode="free_tutor",
                    ai_source="personal",
                    provider="anthropic",
                    model="claude-3-5-sonnet-latest",
                    personal_key="sk-ant-personal-key-0004",
                )
            _assert_http_request_matches(self, mock_open.call_args[0][0], "anthropic", "claude-3-5-sonnet-latest")
            self.assertEqual(conv_res["assistant_message"]["ai_source"], "personal")
            self.assertEqual(conv_res["assistant_message"]["provider"], "anthropic")
            self.assertEqual(conv_res["assistant_message"]["model"], "claude-3-5-sonnet-latest")

            # 2. AI 個人化出題 Personal AI (OpenAI)
            with patch(
                "urllib.request.urlopen",
                return_value=_make_provider_http_response("openai", _valid_generated_mcq_payload(variant=3)),
            ) as mock_open:
                gen_res = self.generator_service.generate_practice_set(
                    subject="統計學",
                    material_ids=["mat-stat-1"],
                    count=1,
                    question_types=["選擇題"],
                    ai_source="personal",
                    provider="openai",
                    model="gpt-4o",
                    personal_key="sk-openai-personal-key-0004",
                    enable_independent_solver=False,
                )
            self.assertEqual(gen_res["status"], "success")
            _assert_http_request_matches(self, mock_open.call_args[0][0], "openai", "gpt-4o")

            # 3. AI 自動批改 Personal AI (Gemini)
            with patch(
                "urllib.request.urlopen",
                return_value=_make_provider_http_response("gemini", _valid_grading_payload()),
            ) as mock_open:
                grade_res = self.grading_service.grade_answer(
                    self.short_answer_question,
                    "樣本空間縮小到事件 B，故除以 P(B)。",
                    ai_source="personal",
                    provider="gemini",
                    model="gemini-3.8-flash",
                    personal_key="AIzaPersonalGeminiKey0004",
                )
            self.assertEqual(grade_res["verdict"], "correct")
            _assert_http_request_matches(self, mock_open.call_args[0][0], "gemini", "gemini-3.8-flash")

            # 4. 教師風格分析 Personal AI (OpenAI)
            with patch(
                "urllib.request.urlopen",
                return_value=_make_provider_http_response("openai", _valid_teacher_style_payload()),
            ) as mock_open:
                style_res = self.style_service.analyze_or_update_style(
                    subject="統計學",
                    teacher="王教授",
                    source_exam_ids=["exam-stat-1"],
                    ai_source="personal",
                    provider="openai",
                    model="gpt-4o",
                    personal_key="sk-openai-personal-style-0004",
                    force_reanalyze=True,
                )
            self.assertEqual(style_res["analysis_mode"], "llm_hybrid")
            _assert_http_request_matches(self, mock_open.call_args[0][0], "openai", "gpt-4o")

            # 5. 教師考題分析 手動 Gemini Key
            with patch(
                "urllib.request.urlopen",
                return_value=_make_provider_http_response("gemini", _valid_exam_analysis_payload()),
            ) as mock_open:
                exam_res = AIAnalysisService.analyze_exam_ai(
                    subject="統計學",
                    teacher="王教授",
                    year="113",
                    exam_type="期中考",
                    questions=self.questions_by_exam["exam-stat-1"],
                    exam_count=1,
                    force_refresh=True,
                    api_key="AIzaManualExamKey0004",
                )
            self.assertEqual(exam_res["data"]["engine_type"], "gemini_ai")
            _assert_http_request_matches(
                self, mock_open.call_args[0][0], "gemini", GeminiProvider.DEFAULT_MODEL
            )

    def test_05_ui_status_bars_never_crash_on_invalid_platform_config_and_display_model(self):
        """測試 8: AI 助教與個人化練習 UI 狀態列面對正常、缺 Key、無效設定皆不崩潰，且正確顯示 Provider / Model"""
        ai_ctrl = AIAssistantController(conversation_service=self.conv_service)
        practice_ctrl = PracticeController(
            practice_service=self.practice_service,
            wrong_service=self.wrong_service,
            ai_generator_service=self.generator_service,
            teacher_style_service=self.style_service,
            workspace_service=self.ws_service,
            materials_loader=lambda: self.mock_materials,
        )

        # (A) 正常設定：兩者皆顯示實際 Provider 與 STUDYFLOW_PLATFORM_MODEL
        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
                "STUDYFLOW_PLATFORM_MODEL": "gemini-3.8-flash",
                "GEMINI_API_KEY": "AIzaUiStatusReadyKey0005",
            },
            clear=True,
        ):
            ai_html = ai_ctrl.build_ai_service_status_html(ai_source="platform")
            pr_opts = practice_ctrl.get_ai_setup_options()

        self.assertIn('data-status-code="platform_configured"', ai_html)
        self.assertIn("Google (Gemini) / gemini-3.8-flash", ai_html)
        self.assertNotIn("AIzaUiStatusReadyKey0005", ai_html)
        self.assertIn('data-status-code="platform_configured"', pr_opts["ai_status_html"])
        self.assertIn("gemini / gemini-3.8-flash", pr_opts["ai_status_html"])
        self.assertNotIn("AIzaUiStatusReadyKey0005", pr_opts["ai_status_html"])

        # (B) 無效 Provider / 無效 Model：兩者皆不崩潰且明確顯示平台設定無效
        for bad_env in (
            {"STUDYFLOW_PLATFORM_PROVIDER": "bad_prov_999"},
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "openai",
                "STUDYFLOW_PLATFORM_MODEL": "../inject?key=1",
                "OPENAI_API_KEY": "sk-secret-ui-must-not-leak",
            },
        ):
            with self.subTest(bad_env=bad_env), patch.dict(os.environ, bad_env, clear=True):
                ai_html_bad = ai_ctrl.build_ai_service_status_html(ai_source="platform")
                pr_opts_bad = practice_ctrl.get_ai_setup_options()

            self.assertIn('data-status-code="platform_config_invalid"', ai_html_bad)
            self.assertIn("平台設定無效", ai_html_bad)
            self.assertNotIn("sk-secret-ui-must-not-leak", ai_html_bad)

            self.assertIn('data-status-code="platform_config_invalid"', pr_opts_bad["ai_status_html"])
            self.assertIn("平台 AI 設定無效", pr_opts_bad["ai_status_html"])
            self.assertNotIn("sk-secret-ui-must-not-leak", pr_opts_bad["ai_status_html"])

    def test_06_unified_error_sanitization_protects_all_keys_and_urls(self):
        """測試 9: 錯誤訊息遮罩涵蓋個人 Key、全部平台環境金鑰（含非標準前綴）、Bearer、sk-/AIza 與完整 URL"""
        plat_custom_secret = "CUSTOM_PLATFORM_ENV_SECRET_XYZ_987"
        personal_secret = "PERSONAL_CUSTOM_SECRET_ABC_654"
        leaking_exc = RuntimeError(
            f"Request to https://generativelanguage.googleapis.com/v1beta/models/x:generateContent?key={plat_custom_secret} "
            f"failed with Authorization: Bearer {personal_secret} and sk-proj-leakedkey9999 AIzaLeakedKeyPattern12345"
        )

        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
                "GEMINI_API_KEY": plat_custom_secret,
            },
            clear=True,
        ):
            # 1. LLMClient 共用遮罩直接驗證
            cleaned = LLMClient.sanitize_error_message(leaking_exc, secret_key=personal_secret)
            for forbidden in (
                plat_custom_secret,
                personal_secret,
                "sk-proj-leakedkey9999",
                "AIzaLeakedKeyPattern12345",
                "generativelanguage.googleapis.com",
            ):
                self.assertNotIn(forbidden, cleaned)

            # 2. TeacherStyleService fallback_reason 與磁碟 JSON 不外洩
            with patch.object(LLMClient, "generate_json", side_effect=leaking_exc):
                style_res = self.style_service.analyze_or_update_style(
                    subject="統計學",
                    teacher="王教授",
                    source_exam_ids=["exam-stat-1"],
                    ai_source="platform",
                    force_reanalyze=True,
                )
            self.assertEqual(style_res["analysis_mode"], "statistical_only")
            style_blob = json.dumps(style_res, ensure_ascii=False)
            for forbidden in (plat_custom_secret, personal_secret, "generativelanguage.googleapis.com", "sk-proj-leakedkey9999"):
                self.assertNotIn(forbidden, style_blob)

            # 3. AIQuestionGeneratorService message 不外洩
            with patch.object(LLMClient, "generate_json", side_effect=leaking_exc):
                gen_res = self.generator_service.generate_practice_set(
                    subject="統計學",
                    material_ids=["mat-stat-1"],
                    count=1,
                    ai_source="platform",
                    enable_independent_solver=False,
                )
            self.assertEqual(gen_res["status"], "generation_failed")
            gen_blob = json.dumps(gen_res, ensure_ascii=False)
            for forbidden in (plat_custom_secret, personal_secret, "generativelanguage.googleapis.com", "sk-proj-leakedkey9999"):
                self.assertNotIn(forbidden, gen_blob)

            # 4. AIGradingService review_reason 不外洩
            with patch.object(LLMClient, "generate_json", side_effect=leaking_exc):
                grade_res = self.grading_service.grade_answer(
                    self.short_answer_question,
                    "已知 B 發生使樣本空間縮小到事件 B。",
                    ai_source="platform",
                )
            self.assertEqual(grade_res["verdict"], "needs_review")
            grade_blob = json.dumps(grade_res, ensure_ascii=False)
            for forbidden in (plat_custom_secret, personal_secret, "generativelanguage.googleapis.com", "sk-proj-leakedkey9999"):
                self.assertNotIn(forbidden, grade_blob)

    def test_07_workspace_isolation_teacher_isolation_and_needs_review_zero_pollution(self):
        """測試 10 & 四: 空 Workspace 不回退全域、跨 Workspace 隔離、教師風格隔離、needs_review 不污染錯題與正確率"""
        ws_empty = self.ws_service.create_workspace(name="空白資料夾")["workspace"]["workspace_id"]
        ws_a = self.ws_service.create_workspace(name="資料夾A")["workspace"]["workspace_id"]
        ws_b = self.ws_service.create_workspace(name="資料夾B")["workspace"]["workspace_id"]
        self.ws_service.add_material_to_workspace(ws_a, "mat-stat-1")
        self.ws_service.add_material_to_workspace(ws_b, "mat-os-1")

        # 1. 空 Workspace 白名單絕不回退全域教材（QAService + AIQuestionGeneratorService）
        chunks_empty = QAService.retrieve_relevant_chunks(
            question="條件機率公式",
            subject="統計學",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents,
            allowed_material_ids=[],
        )
        self.assertEqual(chunks_empty, [])

        gen_empty = self.generator_service.generate_practice_set(
            subject="統計學",
            workspace_id=ws_empty,
            count=1,
            ai_source="platform",
        )
        self.assertEqual(gen_empty["status"], "missing_material_basis")

        # 2. Workspace B 不可存取 Workspace A 的統計教材
        gen_cross = self.generator_service.generate_practice_set(
            subject="統計學",
            workspace_id=ws_b,
            material_ids=["mat-stat-1"],
            count=1,
            ai_source="platform",
        )
        self.assertEqual(gen_cross["status"], "missing_material_basis")

        # 3. TeacherStyleService 拒絕跨科目／跨教師混用
        with self.assertRaises(TeacherStyleValidationError):
            self.style_service.analyze_or_update_style(
                subject="統計學",
                teacher="王教授",
                source_exam_ids=["exam-stat-1", "exam-os-1"],
                ai_source="platform",
            )

        # 4. PracticeService + WrongQuestionService：無效平台設定觸發 needs_review，絕不寫入錯題本或污染正確率
        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "openai",
                "OPENAI_API_KEY": "sk-gen-ws-a-key-0007",
            },
            clear=True,
        ), patch(
            "urllib.request.urlopen",
            return_value=_make_provider_http_response("openai", _valid_generated_mcq_payload()),
        ):
            gen_a = self.generator_service.generate_practice_set(
                subject="統計學",
                workspace_id=ws_a,
                count=1,
                question_types=["選擇題"],
                ai_source="platform",
                enable_independent_solver=False,
            )
        self.assertEqual(gen_a["status"], "success")
        set_id = gen_a["set_meta"]["set_id"]
        q_id = gen_a["questions"][0]["ai_question_id"]

        # 於 ws_a 生成一道簡答題，並在無效平台設定下提交 -> 應標為 needs_review 且錯題本維持空
        short_gen_payload = json.dumps(
            {
                "questions": [
                    {
                        "question_type": "簡答題",
                        "difficulty": "中等",
                        "stem": "請用白話與集合觀點解釋條件機率公式 P(A|B) = P(A ∩ B) / P(B) 為何分母是 P(B)。",
                        "options": [],
                        "correct_answer": "因為已知事件 B 發生後樣本空間縮小為事件 B，故須除以 P(B) 正規化。",
                        "answer_format": "text",
                        "solution_steps": ["確認已知條件 B 縮小樣本空間", "以 P(B) 作為新分母計算交集佔比"],
                        "explanation": "樣本空間縮減為 B，因此分母為 P(B)。",
                        "grading_rubric": {
                            "key_points": ["樣本空間縮小為 B", "除以 P(B) 進行正規化"],
                            "common_mistakes": ["混淆條件機率與交集機率"],
                            "acceptable_variants": ["以 B 作為新的樣本空間"],
                        },
                        "concepts": ["條件機率"],
                        "material_citations": [
                            {
                                "material_id": "mat-stat-1",
                                "page": 3,
                                "section_index": None,
                                "excerpt": "已知 B 發生會使原本的樣本空間縮減為事件 B",
                            }
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        )
        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "openai",
                "OPENAI_API_KEY": "sk-gen-ws-a-key-0007",
            },
            clear=True,
        ), patch(
            "urllib.request.urlopen",
            return_value=_make_provider_http_response("openai", short_gen_payload),
        ):
            gen_nr = self.generator_service.generate_practice_set(
                subject="統計學",
                workspace_id=ws_a,
                count=1,
                question_types=["簡答題"],
                ai_source="platform",
                enable_independent_solver=False,
            )
        self.assertEqual(gen_nr["status"], "success")
        nr_set_id = gen_nr["set_meta"]["set_id"]
        nr_q_id = gen_nr["questions"][0]["ai_question_id"]

        with patch.dict(os.environ, {"STUDYFLOW_PLATFORM_PROVIDER": "invalid_x"}, clear=True):
            sub_res = self.practice_service.submit_ai_answer(
                nr_set_id,
                nr_q_id,
                "已知事件 B 發生後樣本空間縮減為事件 B。",
                workspace_id=ws_a,
                ai_source="platform",
            )
        self.assertEqual(sub_res["grading_result"]["verdict"], "needs_review")
        self.assertIsNone(sub_res["wrong_question"])
        self.assertEqual(len(self.wrong_service.list_wrong_questions()), 0)
        stats = self.practice_service.get_practice_stats(workspace_id=ws_a)
        self.assertEqual(stats["needs_review_count"], 1)
        self.assertEqual(stats["completed_graded_count"], 0)
        self.assertIsNone(stats["accuracy_rate"])
        self.assertEqual(stats["by_source"]["ai_generated"]["completed_graded_count"], 0)

        # 跨 Workspace 提交 ws_a 題目應被嚴格拒絕
        with self.assertRaises(Exception):
            self.practice_service.submit_ai_answer(
                set_id,
                q_id,
                "B",
                workspace_id=ws_b,
                ai_source="platform",
            )


if __name__ == "__main__":
    unittest.main()
