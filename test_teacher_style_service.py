# test_teacher_style_service.py
"""StudyFlow AI 個人化練習 Step 1 單元與整合測試

覆蓋範圍（全數使用暫存目錄與 Mock LLM，絕不呼叫真實雲端 API、絕不碰觸正式 data/）：
1. 共用資料模型白名單、遞迴敏感欄位（snake_case/camelCase/full_prompt）、bool/NaN 防護與 needs_review 不變量。
2. LLMClient 向後相容擴充：三家 Provider 既有相容、max_tokens 預設不變與指定傳遞、resolve_runtime_config 零金鑰回傳、parse_json_response / generate_json 容錯與異常處理。
3. TeacherStyleRepository 原子寫入、損毀備份、索引重建、幽靈／孤兒復原與權限錯誤保護。
4. TeacherStyleService：明確 source_exam_ids 強制檢查、找不到考卷報錯、跨科／跨教師／跨 Workspace 隔離、觀察統計 vs AI 推論 vs 未確認趨勢分離、低樣本強制降級、無 API 降級 statistical_only、快取重用、新增考卷版本遞增與 version_history、個人 API Key 絕不落盤與不洩漏。
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from io import BytesIO
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.config import AI_PRACTICE_DIR, TEACHER_STYLES_DIR
from src.data.ai_practice_models import (
    build_ai_grading_result,
    build_ai_practice_question,
    build_ai_practice_set_bundle,
    build_empty_style_dimensions,
    build_material_citation,
    build_teacher_style_bundle,
    find_forbidden_persistence_keys,
    make_ai_question_ref,
    validate_ai_grading_result,
    validate_ai_practice_set_bundle,
    validate_teacher_style_bundle,
)
from src.data.llm_client import (
    AnthropicProvider,
    GeminiProvider,
    LLMClient,
    LLMJsonParseError,
    OpenAIProvider,
)
from src.data.teacher_style_repository import (
    DEFAULT_TEACHER_STYLES_DIR,
    DuplicateTeacherStyleIdError,
    JsonTeacherStyleRepository,
)
from src.data.teacher_style_service import (
    TeacherStyleNotFoundError,
    TeacherStyleService,
    TeacherStyleValidationError,
)


def _mock_urlopen_response(body_dict: dict):
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(body_dict).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    return mock_resp


def _make_questions(count: int, *, prefix: str = "Q", calc_every: int = 3):
    qs = []
    for i in range(1, count + 1):
        is_calc = (i % calc_every == 0)
        if is_calc:
            qs.append({
                "id": f"{prefix}-q{i}",
                "number": str(i),
                "display_number": f"計算題第 {i} 題",
                "question_type": "計算題",
                "stem": f"Compute conditional probability scenario {prefix}-{i}.",
                "options": [],
                "sub_questions": [{"sub_number": "(1)", "text": "Compute P(A|B)", "score": "(5%)"}],
                "tables": [{"headers": ["X", "P"], "rows": [["1", "0.4"]]}] if i % 6 == 0 else [],
                "formulas": [{"raw_text": "P(A|B)=P(A∩B)/P(B)"}],
                "score": "(10%)",
                "section": "二、計算題",
            })
        else:
            qs.append({
                "id": f"{prefix}-q{i}",
                "number": str(i),
                "display_number": f"選擇題第 {i} 題",
                "question_type": "選擇題",
                "stem": f"Which statement is true for topic {prefix}-{i}?",
                "options": ["a) opt1", "b) opt2", "c) opt3", "d) opt4"],
                "sub_questions": [],
                "tables": [],
                "formulas": [],
                "score": "(3%)",
                "section": "一、選擇題",
            })
    return qs


def _sample_llm_style_payload():
    return {
        "frequent_topics": [
            {"topic": "條件機率與貝氏定理", "ratio": 0.35, "question_count": 7, "notes": "常結合醫療檢測情境"}
        ],
        "question_type_patterns": [
            {"question_type": "計算題", "structure": "常採 (1)(2) 兩段式子題遞進"}
        ],
        "difficulty_distribution": {
            "basic": 0.3,
            "medium": 0.5,
            "advanced": 0.2,
            "notes": "以中等情境應用為主",
        },
        "wording_and_phrasing": {
            "language_style": "英文題幹搭配中文大題說明",
            "common_directives": ["Compute", "Given that", "Which statement"],
            "notes": "題幹精簡明確",
        },
        "mcq_distractor_patterns": ["常設計條件反置作為干擾選項"],
        "calculation_style": ["要求寫出完整條件事件與公式代入步驟"],
        "common_traps": ["未宣告互斥卻直接相減或相加"],
        "confusable_concepts": [["獨立事件", "互斥事件"], ["二項分配", "超幾何分配"]],
        "cross_exam_trends": ["期中考偏重機率計算，期末考增加多子題整合"],
        "unconfirmed_trends": ["期末證明題比例尚需更多期末卷驗證"],
        "prompt_guidance_summary": "命題偏向實務情境條件機率與兩段子題計算，選項需含條件反置干擾項。",
    }


class TestAIPracticeStep1(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_step1_style_")
        self.styles_dir = os.path.join(self.temp_dir, "teacher_styles")
        self.repo = JsonTeacherStyleRepository(storage_dir=self.styles_dir, auto_recover=True)

        self.exams_db = [
            {
                "id": "exam-stat-wang-1",
                "filename": "112統計期中考.pdf",
                "subject": "統計學",
                "teacher": "王教授",
                "year": "112",
                "exam_type": "期中考",
            },
            {
                "id": "exam-stat-wang-2",
                "filename": "113統計小考1.pdf",
                "subject": "統計學",
                "teacher": "王教授",
                "year": "113",
                "exam_type": "平時測驗",
            },
            {
                "id": "exam-stat-wang-3",
                "filename": "113統計期末考.pdf",
                "subject": "統計學",
                "teacher": "王教授",
                "year": "113",
                "exam_type": "期末考",
            },
            {
                "id": "exam-stat-lee-1",
                "filename": "112統計期中_李.pdf",
                "subject": "統計學",
                "teacher": "李教授",
                "year": "112",
                "exam_type": "期中考",
            },
            {
                "id": "exam-ds-wang-1",
                "filename": "112資結期中.pdf",
                "subject": "資料結構",
                "teacher": "王教授",
                "year": "112",
                "exam_type": "期中考",
            },
            {
                "id": "exam-stat-wang-tiny",
                "filename": "113統計隨堂3題.pdf",
                "subject": "統計學",
                "teacher": "王教授",
                "year": "113",
                "exam_type": "隨堂測驗",
            },
        ]
        self.questions_db = {
            "exam-stat-wang-1": _make_questions(16, prefix="W1"),
            "exam-stat-wang-2": _make_questions(10, prefix="W2"),
            "exam-stat-wang-3": _make_questions(12, prefix="W3"),
            "exam-stat-lee-1": _make_questions(10, prefix="L1"),
            "exam-ds-wang-1": _make_questions(10, prefix="DS1"),
            "exam-stat-wang-tiny": _make_questions(3, prefix="TINY"),
        }

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_service(self, llm_mock=None, workspace_validator=None):
        return TeacherStyleService(
            repository=self.repo,
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
            llm_client=llm_mock if llm_mock is not None else LLMClient,
            workspace_validator=workspace_validator,
        )

    # ==================== 1. 資料模型白名單與敏感欄位攔截 ====================

    def test_01_models_whitelist_sensitive_keys_and_strict_types(self):
        """測試 1: 資料模型白名單、snake_case/camelCase 敏感欄位攔截、NaN/bool 防護與 needs_review 不變量"""
        self.assertEqual(os.path.abspath(DEFAULT_TEACHER_STYLES_DIR), os.path.abspath(TEACHER_STYLES_DIR))
        self.assertTrue(AI_PRACTICE_DIR.endswith(os.path.join("data", "local", "ai_practice")))

        # 遞迴攔截敏感欄位（snake_case、camelCase 與完整 Prompt）
        dirty = {
            "nested": [
                {"api_key": "sk-123", "personalKey": "sk-456", "raw_prompt": "secret prompt", "authorization": "Bearer x"}
            ]
        }
        hits = find_forbidden_persistence_keys(dirty)
        self.assertEqual(len(hits), 4)

        # 合法 TeacherStyle bundle 通過驗證
        valid_bundle = build_teacher_style_bundle({
            "profile_id": "prof-1",
            "subject": "統計學",
            "teacher": "王教授",
            "source_exam_ids": ["exam-1"],
            "sample_stats": {"exam_count": 1, "total_questions": 10},
            "confidence": {"level": "low", "label": "低", "reason": "僅單份考卷", "is_sufficient_for_trend": False},
            "style_dimensions": build_empty_style_dimensions(ai_semantic_available=False),
            "unconfirmed_trends": ["單份考卷不足以判斷趨勢"],
            "analysis_meta": {"analysis_mode": "statistical_only", "ai_source": "platform", "analyzed_question_count": 10},
        })
        self.assertTrue(validate_teacher_style_bundle(valid_bundle)["valid"])

        # bool 當 int / NaN / statistical_only 卻宣稱 ai_semantic_available=True / 敏感鍵皆遭攔截
        bad_bool = build_teacher_style_bundle(dict(valid_bundle["profile"], current_version=True))
        self.assertFalse(validate_teacher_style_bundle(bad_bool)["valid"])

        bad_nan = build_teacher_style_bundle(
            dict(valid_bundle["profile"], sample_stats={"exam_count": 1, "total_questions": 10, "ratio": float("nan")})
        )
        self.assertFalse(validate_teacher_style_bundle(bad_nan)["valid"])

        bad_inconsistent = build_teacher_style_bundle(
            dict(valid_bundle["profile"], style_dimensions=build_empty_style_dimensions(ai_semantic_available=True))
        )
        self.assertFalse(validate_teacher_style_bundle(bad_inconsistent)["valid"])

        bad_secret = build_teacher_style_bundle(
            dict(valid_bundle["profile"], analysis_meta=dict(valid_bundle["profile"]["analysis_meta"], apiKey="sk-leak"))
        )
        self.assertFalse(validate_teacher_style_bundle(bad_secret)["valid"])

        # 共用 AI 題目與批改模型（Step 2/3 基礎）
        q_ref = make_ai_question_ref("set-1", "q-1")
        self.assertEqual(q_ref, "ai_set_set-1::q-1")
        q = build_ai_practice_question({
            "ai_question_id": "q-1",
            "set_id": "set-1",
            "subject": "統計學",
            "question_type": "計算題",
            "difficulty": "中等",
            "stem": "求條件機率",
            "correct_answer": "0.25",
            "answer_format": "numeric",
            "numeric_tolerance": 0.01,
            "solution_steps": ["P(A|B)=0.1/0.4=0.25"],
            "explanation": "套用條件機率定義",
            "grading_rubric": {"key_points": ["正確設定分母 P(B)"]},
            "concepts": ["條件機率"],
            "material_citations": [
                build_material_citation({
                    "material_id": "mat-stat-1",
                    "material_title": "機率2025.pdf",
                    "file_type": "pdf",
                    "page": 34,
                    "section_info": "第 34 頁",
                })
            ],
        })
        set_bundle = build_ai_practice_set_bundle({"set_id": "set-1", "subject": "統計學"}, questions=[q])
        self.assertTrue(validate_ai_practice_set_bundle(set_bundle)["valid"])

        # needs_review 強制不變量：is_correct 必為 None
        ok_nr = build_ai_grading_result({
            "question_ref": q_ref,
            "question_type": "簡答題",
            "grading_mode": "needs_review",
            "verdict": "needs_review",
            "is_correct": None,
            "confidence": "low",
            "needs_review_reason": "API 暫時無法使用",
        })
        self.assertTrue(validate_ai_grading_result(ok_nr)["valid"])

        bad_nr = dict(ok_nr, is_correct=False)
        self.assertFalse(validate_ai_grading_result(bad_nr)["valid"])

    # ==================== 2. LLMClient 向後相容、max_tokens 與 JSON 解析 ====================

    def test_02_llm_json_parsing_and_error_handling(self):
        """測試 2: LLMClient.parse_json_response 支援純 JSON、圍欄、前後文字容錯，拒絕壞格式與 NaN"""
        self.assertEqual(LLMClient.parse_json_response('{"a": 1}', expected_type=dict), {"a": 1})
        self.assertEqual(
            LLMClient.parse_json_response('```json\n{"k": [1, 2]}\n```', expected_type=dict),
            {"k": [1, 2]},
        )
        self.assertEqual(
            LLMClient.parse_json_response('以下是分析結果：\n{"ok": true}\n以上供參考。', expected_type=dict),
            {"ok": True},
        )
        self.assertEqual(LLMClient.parse_json_response('[1, 2, 3]', expected_type=list), [1, 2, 3])

        for bad in ("", "   ", "not json at all", '{"a": NaN}', '{"a": Infinity}', "[1, 2]"):
            with self.assertRaises(LLMJsonParseError):
                LLMClient.parse_json_response(bad, expected_type=dict)

    @patch("urllib.request.urlopen")
    def test_03_llm_providers_backward_compatibility_and_max_tokens(self, mock_urlopen):
        """測試 3 & 4: 三家 Provider 既有呼叫相容、max_tokens 預設不變且顯式指定正確帶入"""
        # 1. Gemini 預設不帶 maxOutputTokens；指定 max_tokens 時帶入 maxOutputTokens
        mock_urlopen.return_value = _mock_urlopen_response({
            "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]
        })
        LLMClient.generate("hi", provider="gemini", api_key="fake-g")
        payload_g_default = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertNotIn("maxOutputTokens", payload_g_default["generationConfig"])

        parsed = LLMClient.generate_json("hi", provider="gemini", api_key="fake-g", max_tokens=4096)
        self.assertEqual(parsed, {"ok": True})
        payload_g_custom = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertEqual(payload_g_custom["generationConfig"]["maxOutputTokens"], 4096)

        # 2. OpenAI 預設不帶 max_tokens；指定時帶入
        mock_urlopen.return_value = _mock_urlopen_response({
            "choices": [{"message": {"content": '{"provider": "openai"}'}}]
        })
        LLMClient.generate("hi", provider="openai", api_key="fake-o")
        payload_o_default = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertNotIn("max_tokens", payload_o_default)

        LLMClient.generate_json("hi", provider="openai", api_key="fake-o", max_tokens=3000)
        payload_o_custom = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertEqual(payload_o_custom["max_tokens"], 3000)

        # 3. Anthropic 預設維持 2048；指定時改為指定值
        mock_urlopen.return_value = _mock_urlopen_response({
            "content": [{"text": '{"provider": "anthropic"}'}]
        })
        LLMClient.generate("hi", provider="anthropic", api_key="fake-a")
        payload_a_default = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertEqual(payload_a_default["max_tokens"], 2048)

        LLMClient.generate_json("hi", provider="anthropic", api_key="fake-a", max_tokens=4096)
        payload_a_custom = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertEqual(payload_a_custom["max_tokens"], 4096)

        # 4. 非法 max_tokens（bool / 0 / 負數）直接拒絕
        for bad_mt in (True, False, 0, -10):
            with self.assertRaises(ValueError):
                LLMClient.generate("hi", provider="openai", api_key="fake-o", max_tokens=bad_mt)

    def test_04_resolve_runtime_config_never_exposes_api_key(self):
        """測試 4b: resolve_runtime_config 嚴格不回傳任何金鑰字串，僅回傳安全中繼資料"""
        secret = "sk-test-personal-secret-99999"
        cfg = LLMClient.resolve_runtime_config(
            ai_source="personal",
            provider="openai",
            model="gpt-4o",
            personal_key=secret,
        )
        self.assertEqual(cfg, {
            "ai_source": "personal",
            "provider": "openai",
            "model": "gpt-4o",
            "has_key": True,
        })
        self.assertNotIn(secret, json.dumps(cfg))
        self.assertEqual(find_forbidden_persistence_keys(cfg), [])

        # 無個人金鑰時 has_key=False
        cfg_empty = LLMClient.resolve_runtime_config(ai_source="personal", provider="anthropic", personal_key="")
        self.assertFalse(cfg_empty["has_key"])
        self.assertEqual(cfg_empty["model"], AnthropicProvider.DEFAULT_MODEL)

    # ==================== 3. 教師風格分析、持久化、快取與版本遞增 ====================

    def test_05_style_analysis_persistence_cache_reuse_and_version_history(self):
        """測試 5, 6, 7, 8: 教師風格分析持久化、相同考卷重用快取、新增考卷版本遞增與 version_history"""
        fake_llm = MagicMock()
        fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        fake_llm.generate_json.return_value = _sample_llm_style_payload()

        svc = self._make_service(llm_mock=fake_llm)

        # v1: 先分析 1 份考卷（16 題）
        r1 = svc.analyze_or_update_style(
            subject="統計學",
            teacher="王教授",
            source_exam_ids=["exam-stat-wang-1"],
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-key-v1",
        )
        self.assertFalse(r1["reused_cache"])
        self.assertFalse(r1["version_bumped"])
        self.assertEqual(r1["analysis_mode"], "llm_hybrid")
        self.assertEqual(r1["profile"]["current_version"], 1)
        self.assertEqual(r1["profile"]["confidence"]["level"], "low")
        # 單份考卷即使 LLM 回傳 cross_exam_trends 也強制清空，不得偽造跨考試趨勢
        self.assertEqual(r1["profile"]["style_dimensions"]["cross_exam_trends"], [])
        self.assertTrue(r1["profile"]["unconfirmed_trends"])
        self.assertEqual(fake_llm.generate_json.call_count, 1)

        # 同批考卷再次分析 -> 重用快取，不重呼叫 LLM
        r1_cached = svc.analyze_or_update_style(
            subject="統計學",
            teacher="王教授",
            source_exam_ids=["exam-stat-wang-1"],
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-key-v1",
        )
        self.assertTrue(r1_cached["reused_cache"])
        self.assertEqual(r1_cached["profile"]["current_version"], 1)
        self.assertEqual(fake_llm.generate_json.call_count, 1)

        # v2: 新增第 2 份考卷（共 2 份 26 題 -> moderate）
        r2 = svc.analyze_or_update_style(
            subject="統計學",
            teacher="王教授",
            source_exam_ids=["exam-stat-wang-1", "exam-stat-wang-2"],
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-key-v2",
        )
        self.assertFalse(r2["reused_cache"])
        self.assertTrue(r2["version_bumped"])
        self.assertEqual(r2["profile"]["current_version"], 2)
        self.assertEqual(r2["profile"]["confidence"]["level"], "moderate")
        self.assertTrue(r2["profile"]["confidence"]["is_sufficient_for_trend"])
        self.assertEqual(len(r2["profile"]["style_dimensions"]["cross_exam_trends"]), 1)
        self.assertEqual(len(r2["version_history"]), 1)
        self.assertEqual(r2["version_history"][0]["version"], 1)
        self.assertEqual(r2["version_history"][0]["added_exam_ids"], ["exam-stat-wang-2"])

        # v3: 新增第 3 份考卷（共 3 份 38 題 -> high）
        r3 = svc.analyze_or_update_style(
            subject="統計學",
            teacher="王教授",
            source_exam_ids=["exam-stat-wang-1", "exam-stat-wang-2", "exam-stat-wang-3"],
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-key-v3",
        )
        self.assertEqual(r3["profile"]["current_version"], 3)
        self.assertEqual(r3["profile"]["confidence"]["level"], "high")
        self.assertEqual(len(r3["version_history"]), 2)
        self.assertEqual([h["version"] for h in r3["version_history"]], [1, 2])

        # 重新建立 Repository 驗證持久化可跨重啟完整載入
        reloaded_repo = JsonTeacherStyleRepository(storage_dir=self.styles_dir, auto_recover=True)
        reloaded_svc = TeacherStyleService(repository=reloaded_repo)
        loaded = reloaded_svc.get_profile(r3["profile"]["profile_id"])
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["profile"]["current_version"], 3)
        self.assertEqual(len(loaded["version_history"]), 2)

    # ==================== 4. 低樣本可信度與無 API 降級 statistical_only ====================

    def test_06_low_sample_confidence_and_statistical_only_fallback_and_upgrade(self):
        """測試 9 & 10: 樣本極少強制標示 insufficient；無 API 降級 statistical_only 不偽造 AI 結果；有金鑰後可自動升級"""
        fake_llm = MagicMock()
        fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        fake_llm.generate_json.return_value = _sample_llm_style_payload()

        svc = self._make_service(llm_mock=fake_llm)

        # 僅 3 題且無個人金鑰 -> insufficient + statistical_only，絕不呼叫 LLM
        r_no_key = svc.analyze_or_update_style(
            subject="統計學",
            teacher="王教授",
            source_exam_ids=["exam-stat-wang-tiny"],
            ai_source="personal",
            provider="openai",
            personal_key="",
        )
        self.assertEqual(r_no_key["analysis_mode"], "statistical_only")
        self.assertEqual(r_no_key["profile"]["confidence"]["level"], "insufficient")
        self.assertFalse(r_no_key["profile"]["confidence"]["is_sufficient_for_trend"])
        self.assertFalse(r_no_key["profile"]["style_dimensions"]["ai_semantic_available"])
        self.assertEqual(r_no_key["profile"]["style_dimensions"]["mcq_distractor_patterns"], [])
        self.assertEqual(r_no_key["profile"]["sample_stats"]["total_questions"], 3)
        self.assertEqual(fake_llm.generate_json.call_count, 0)

        # 同批考卷再次於無金鑰執行 -> 重用 statistical_only 快取
        r_still_no_key = svc.analyze_or_update_style(
            subject="統計學",
            teacher="王教授",
            source_exam_ids=["exam-stat-wang-tiny"],
            ai_source="personal",
            provider="openai",
            personal_key="",
        )
        self.assertTrue(r_still_no_key["reused_cache"])

        # 同批考卷補上有效金鑰 -> 自動從 statistical_only 升級為 llm_hybrid 並遞增版本
        r_upgraded = svc.analyze_or_update_style(
            subject="統計學",
            teacher="王教授",
            source_exam_ids=["exam-stat-wang-tiny"],
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-upgrade",
        )
        self.assertFalse(r_upgraded["reused_cache"])
        self.assertTrue(r_upgraded["version_bumped"])
        self.assertEqual(r_upgraded["analysis_mode"], "llm_hybrid")
        self.assertEqual(r_upgraded["profile"]["current_version"], 2)
        self.assertEqual(r_upgraded["profile"]["confidence"]["level"], "insufficient")
        self.assertEqual(r_upgraded["profile"]["style_dimensions"]["cross_exam_trends"], [])

    # ==================== 5. 明確考卷檢查與跨科目／跨教師／跨 Workspace 隔離 ====================

    def test_07_explicit_source_exams_and_cross_subject_teacher_workspace_isolation(self):
        """測試 11: 明確 source_exam_ids 驗證、找不到考卷報錯、禁混他科／他師、以及跨科目／跨教師／跨 Workspace 隔離"""
        svc = self._make_service()

        # 1. 空清單／字串／找不到指定考卷皆報錯
        with self.assertRaises(TeacherStyleValidationError):
            svc.analyze_or_update_style(subject="統計學", teacher="王教授", source_exam_ids=[])
        with self.assertRaises(TeacherStyleValidationError):
            svc.analyze_or_update_style(subject="統計學", teacher="王教授", source_exam_ids="exam-stat-wang-1")  # type: ignore[arg-type]
        with self.assertRaises(TeacherStyleNotFoundError):
            svc.analyze_or_update_style(subject="統計學", teacher="王教授", source_exam_ids=["exam-nonexistent"])

        # 2. 同科目但混入不同教師考卷 -> 嚴格拒絕
        with self.assertRaises(TeacherStyleValidationError):
            svc.analyze_or_update_style(
                subject="統計學",
                teacher="王教授",
                source_exam_ids=["exam-stat-wang-1", "exam-stat-lee-1"],
            )

        # 3. 同教師但混入不同科目考卷 -> 嚴格拒絕
        with self.assertRaises(TeacherStyleValidationError):
            svc.analyze_or_update_style(
                subject="統計學",
                teacher="王教授",
                source_exam_ids=["exam-stat-wang-1", "exam-ds-wang-1"],
            )

        # 4. 建立四個彼此隔離的風格檔案（全域王統計、全域李統計、全域王資結、Workspace-A 王統計）
        p_global_wang_stat = svc.analyze_or_update_style(
            subject="統計學", teacher="王教授", source_exam_ids=["exam-stat-wang-1"],
            ai_source="personal", personal_key="",
        )["profile"]
        p_global_lee_stat = svc.analyze_or_update_style(
            subject="統計學", teacher="李教授", source_exam_ids=["exam-stat-lee-1"],
            ai_source="personal", personal_key="",
        )["profile"]
        p_global_wang_ds = svc.analyze_or_update_style(
            subject="資料結構", teacher="王教授", source_exam_ids=["exam-ds-wang-1"],
            ai_source="personal", personal_key="",
        )["profile"]
        p_ws_a_wang_stat = svc.analyze_or_update_style(
            subject="統計學", teacher="王教授", source_exam_ids=["exam-stat-wang-1"],
            workspace_id="ws-midterm-a", ai_source="personal", personal_key="",
        )["profile"]

        ids = {
            p_global_wang_stat["profile_id"],
            p_global_lee_stat["profile_id"],
            p_global_wang_ds["profile_id"],
            p_ws_a_wang_stat["profile_id"],
        }
        self.assertEqual(len(ids), 4)

        # 篩選查詢嚴格隔離
        self.assertEqual(len(svc.list_profiles(subject="統計學", teacher="王教授", global_only=True)), 1)
        self.assertEqual(len(svc.list_profiles(subject="統計學", workspace_id="ws-midterm-a")), 1)
        self.assertEqual(len(svc.list_profiles(subject="資料結構")), 1)

        # 軟刪除風格檔案不影響其他檔案，也不動原始考卷資料
        del_res = svc.delete_profile(p_ws_a_wang_stat["profile_id"])
        self.assertFalse(del_res["already_deleted"])
        self.assertIsNone(svc.get_profile(p_ws_a_wang_stat["profile_id"]))
        self.assertIsNotNone(svc.get_profile(p_global_wang_stat["profile_id"]))
        self.assertEqual(len(self.exams_db), 6)

    # ==================== 6. 個人 API Key 絕不落盤、不洩漏 ====================

    def test_08_personal_api_key_never_persisted_or_leaked_on_success_or_error(self):
        """測試 12: 無論成功或 API 報錯，個人 API Key 與完整 Prompt 絕不出現在磁碟 JSON 或錯誤訊息中"""
        secret_key = "sk-proj-super-secret-teacher-style-987654321"

        # 情境 A: LLM 成功
        fake_ok = MagicMock()
        fake_ok.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        fake_ok.generate_json.return_value = _sample_llm_style_payload()
        svc_ok = self._make_service(llm_mock=fake_ok)
        svc_ok.analyze_or_update_style(
            subject="統計學",
            teacher="王教授",
            source_exam_ids=["exam-stat-wang-1"],
            ai_source="personal",
            provider="openai",
            personal_key=secret_key,
        )

        # 情境 B: LLM 拋出內含金鑰的異常 -> 安全降級且遮罩金鑰
        fake_err = MagicMock()
        fake_err.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        fake_err.generate_json.side_effect = RuntimeError(f"upstream failed with key={secret_key}")
        svc_err = self._make_service(llm_mock=fake_err)
        res_err = svc_err.analyze_or_update_style(
            subject="統計學",
            teacher="李教授",
            source_exam_ids=["exam-stat-lee-1"],
            ai_source="personal",
            provider="openai",
            personal_key=secret_key,
        )
        self.assertEqual(res_err["analysis_mode"], "statistical_only")
        self.assertNotIn(secret_key, res_err["profile"]["analysis_meta"]["fallback_reason"])

        # 全面掃描磁碟所有檔案內容：絕不可含 secret_key 或 <EXAM_QUESTIONS_DATA>（Prompt 內容）
        for root, _, files in os.walk(self.styles_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                self.assertNotIn(secret_key, content, f"檔案 {fname} 洩漏個人 API Key")
                self.assertNotIn("<EXAM_QUESTIONS_DATA>", content, f"檔案 {fname} 不應保存完整 Prompt")

    # ==================== 7. Repository 損毀復原與權限錯誤保護 ====================

    def test_09_repository_corrupt_backup_orphan_ghost_and_permission_preservation(self):
        """測試 13: TeacherStyleRepository 壞檔備份、孤兒補建、幽靈移除、權限錯誤保留原檔"""
        svc = self._make_service()
        p1 = svc.analyze_or_update_style(
            subject="統計學", teacher="王教授", source_exam_ids=["exam-stat-wang-1"],
            ai_source="personal", personal_key="",
        )["profile"]

        # 塞入損毀主檔與殘留暫存檔
        corrupt_path = os.path.join(self.repo.profiles_dir, "prof-broken.json")
        with open(corrupt_path, "w", encoding="utf-8") as f:
            f.write("{corrupt-json!!!")
        stale_tmp = os.path.join(self.repo.profiles_dir, ".prof-stale.json.tmp.99.abc")
        with open(stale_tmp, "w", encoding="utf-8") as f:
            f.write("{}")

        # 塞入幽靈索引
        with open(self.repo.index_file, "r", encoding="utf-8") as f:
            idx = json.load(f)
        idx["profiles"]["prof-ghost"] = {"profile_id": "prof-ghost", "status": "active"}
        with open(self.repo.index_file, "w", encoding="utf-8") as f:
            json.dump(idx, f, ensure_ascii=False)

        report = self.repo.verify_and_recover_index()
        self.assertIn("prof-ghost", report["removed_ghosts"])
        self.assertEqual(len(report["corrupt_files"]), 1)
        self.assertEqual(len(report["cleaned_temp_files"]), 1)
        self.assertFalse(os.path.exists(corrupt_path))
        self.assertTrue(os.path.exists(report["corrupt_files"][0]))

        # 重複 profile_id 建立拒絕
        bundle_p1 = self.repo.load_profile(p1["profile_id"])
        with self.assertRaises(DuplicateTeacherStyleIdError):
            self.repo.create_profile(bundle_p1)

        # 權限錯誤保留原檔不誤備份
        orig_read = self.repo._read_raw_json

        def _raise_perm(path):
            if p1["profile_id"] in path:
                raise PermissionError("access denied")
            return orig_read(path)

        with patch.object(self.repo, "_read_raw_json", side_effect=_raise_perm):
            perm_report = self.repo.verify_and_recover_index()
        self.assertEqual(len(perm_report["unreadable_files"]), 1)
        self.assertTrue(self.repo.profile_exists(p1["profile_id"]))


if __name__ == "__main__":
    unittest.main()
