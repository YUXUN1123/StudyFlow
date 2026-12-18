# test_ai_analysis_service.py
"""AIAnalysisService Step 2B 單元與整合測試（全隔離暫存快取 + Mock，絕不呼叫真實雲端 API）"""

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import src.data.ai_analysis_service as ai_analysis_module
from src.data.ai_analysis_service import AIAnalysisService
from src.data.llm_client import GeminiProvider, OpenAIProvider, AnthropicProvider


def _make_mock_urlopen_response(body_dict: dict) -> MagicMock:
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    resp.read.return_value = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
    return resp


def _sample_ai_json_payload() -> dict:
    return {
        "knowledge_points": [
            {
                "name": "常態分配與 Z 分數",
                "description": "測驗標準化分數換算",
                "matching_question_numbers": ["一、選擇題 - 第 1 題", "一、選擇題 - 第 1 題", "不存在的第 99 題"],
                "reasoning": "題目給定平均數 70 與標準差 5 求 z-score",
            }
        ],
        "important_formulas": [
            {
                "name": "Z 分數公式",
                "formula": "Z = (X - μ) / σ",
                "purpose": "將原始分數轉換為標準分數",
                "matching_question_numbers": ["一、選擇題 - 第 1 題"],
                "reasoning": "第 1 題直接代入計算",
            }
        ],
        "key_terms": [
            {
                "term": "Z-Score",
                "meaning": "距離平均數的標準差倍數",
                "matching_question_numbers": ["一、選擇題 - 第 1 題"],
                "reasoning": "原題出現 z-score",
            }
        ],
        "question_methods": [
            {
                "method_name": "公式計算",
                "matching_question_numbers": ["一、選擇題 - 第 1 題", "一、選擇題 - 第 2 題"],
            }
        ],
    }


class TestAIAnalysisServiceStep2B(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_ai_analysis_test_")
        self.cache_file = os.path.join(self.tmp_dir, "ai_analysis_cache.json")
        self._cache_patch = patch.object(
            ai_analysis_module, "AI_ANALYSIS_STORAGE_FILE", self.cache_file
        )
        self._cache_patch.start()

        self.sample_questions = [
            {
                "number": "1",
                "display_number": "一、選擇題 - 第 1 題",
                "question_type": "選擇題",
                "page": 1,
                "exam_filename": "113_stat_midterm.pdf",
                "stem": "If the mean score was 70 and the standard deviation was 5, what is the z-score for 60?",
                "options": ["(A) -2", "(B) 2", "(C) -1", "(D) 1"],
                "sub_questions": [],
            },
            {
                "number": "2",
                "display_number": "一、選擇題 - 第 2 題",
                "question_type": "選擇題",
                "page": 1,
                "exam_filename": "113_stat_midterm.pdf",
                "stem": "A factory produces 5,000 toys each month and 3% are defective. What is the variance?",
                "options": ["(A) 145.5", "(B) 150", "(C) 120", "(D) 100"],
                "sub_questions": [],
            },
        ]

    def tearDown(self):
        self._cache_patch.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_platform_gemini_default_and_legacy_fields_compatibility(self):
        """測試 1 & 10 & 11: 無手動 Key 時使用平台 Gemini 設定、舊回傳欄位與 engine_type 相容、且題號不誤配"""
        ai_json_text = json.dumps(_sample_ai_json_payload(), ensure_ascii=False)
        gemini_resp = {"candidates": [{"content": {"parts": [{"text": ai_json_text}]}}]}

        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
                "GEMINI_API_KEY": "AIzaPlatformGeminiKeyTest0001",
            },
            clear=True,
        ), patch("urllib.request.urlopen", return_value=_make_mock_urlopen_response(gemini_resp)) as mock_open:
            res = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
            )

        self.assertTrue(res["success"])
        self.assertFalse(res["cached"])
        self.assertIn("message", res)
        data = res["data"]
        # 舊欄位相容性
        self.assertEqual(data["engine_type"], "gemini_ai")
        self.assertIn("data_sufficiency_notice", data)
        # 新增欄位正確性
        self.assertEqual(data["provider"], "gemini")
        self.assertEqual(data["model"], GeminiProvider.DEFAULT_MODEL)
        self.assertEqual(data["ai_source"], "platform")
        # 驗證實際請求 URL 與預設模型一致
        req = mock_open.call_args[0][0]
        self.assertIn(f"/models/{GeminiProvider.DEFAULT_MODEL}:generateContent", req.full_url)
        # 驗證題目關聯正確（去重 + 忽略虛構題號，不誤配至其他題目）
        kp = data["knowledge_points"][0]
        self.assertEqual(kp["frequency"], 1)
        self.assertEqual(len(kp["questions"]), 1)
        self.assertEqual(kp["questions"][0]["display_number"], "一、選擇題 - 第 1 題")
        self.assertEqual(kp["questions"][0]["exam_filename"], "113_stat_midterm.pdf")
        # 驗證出題方式統計欄位齊全
        qm = data["question_methods"][0]
        self.assertEqual(qm["frequency"], 2)
        self.assertEqual(qm["count"], 2)
        self.assertEqual(qm["percentage"], 100.0)

    def test_02_platform_openai_provider(self):
        """測試 2: 平台指定 OpenAI 時，正確透過 OpenAIProvider 呼叫並回傳正確 provider/model"""
        ai_json_text = json.dumps(_sample_ai_json_payload(), ensure_ascii=False)
        openai_resp = {"choices": [{"message": {"content": ai_json_text}}]}

        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "openai",
                "OPENAI_API_KEY": "sk-platform-openai-test-0002",
                "GEMINI_API_KEY": "AIzaUnusedGeminiKey0002",
            },
            clear=True,
        ), patch("urllib.request.urlopen", return_value=_make_mock_urlopen_response(openai_resp)) as mock_open:
            res = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=2,
            )

        self.assertTrue(res["success"])
        data = res["data"]
        self.assertEqual(data["engine_type"], "gemini_ai")
        self.assertEqual(data["provider"], "openai")
        self.assertEqual(data["model"], OpenAIProvider.DEFAULT_MODEL)
        req = mock_open.call_args[0][0]
        self.assertEqual(req.full_url, "https://api.openai.com/v1/chat/completions")
        sent_payload = json.loads(req.data.decode("utf-8"))
        self.assertEqual(sent_payload["model"], OpenAIProvider.DEFAULT_MODEL)

    def test_03_platform_anthropic_provider(self):
        """測試 3: 平台指定 Anthropic 時，正確透過 AnthropicProvider 呼叫"""
        ai_json_text = json.dumps(_sample_ai_json_payload(), ensure_ascii=False)
        anthropic_resp = {"content": [{"text": ai_json_text}]}

        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "anthropic",
                "ANTHROPIC_API_KEY": "sk-ant-platform-test-0003",
            },
            clear=True,
        ), patch("urllib.request.urlopen", return_value=_make_mock_urlopen_response(anthropic_resp)) as mock_open:
            res = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="林老師",
                year="113",
                exam_type="期末考",
                questions=self.sample_questions,
                exam_count=1,
            )

        self.assertTrue(res["success"])
        data = res["data"]
        self.assertEqual(data["engine_type"], "gemini_ai")
        self.assertEqual(data["provider"], "anthropic")
        self.assertEqual(data["model"], AnthropicProvider.DEFAULT_MODEL)
        req = mock_open.call_args[0][0]
        self.assertEqual(req.full_url, "https://api.anthropic.com/v1/messages")
        sent_payload = json.loads(req.data.decode("utf-8"))
        self.assertEqual(sent_payload["model"], AnthropicProvider.DEFAULT_MODEL)

    def test_04_platform_model_override_forwarded(self):
        """測試 4: STUDYFLOW_PLATFORM_MODEL 覆寫確實傳入實際請求並記錄於回傳資料"""
        ai_json_text = json.dumps(_sample_ai_json_payload(), ensure_ascii=False)
        gemini_resp = {"candidates": [{"content": {"parts": [{"text": ai_json_text}]}}]}

        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
                "STUDYFLOW_PLATFORM_MODEL": "gemini-3.8-flash",
                "GEMINI_API_KEY": "AIzaPlatformGeminiKeyTest0004",
            },
            clear=True,
        ), patch("urllib.request.urlopen", return_value=_make_mock_urlopen_response(gemini_resp)) as mock_open:
            res = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
            )

        self.assertTrue(res["success"])
        self.assertEqual(res["data"]["provider"], "gemini")
        self.assertEqual(res["data"]["model"], "gemini-3.8-flash")
        req = mock_open.call_args[0][0]
        self.assertIn("/models/gemini-3.8-flash:generateContent", req.full_url)

    def test_05_manual_gemini_api_key_unaffected_by_platform_overrides(self):
        """測試 5: 手動輸入 Gemini Key 時不受 STUDYFLOW_PLATFORM_PROVIDER（含無效值）與 STUDYFLOW_PLATFORM_MODEL 影響"""
        ai_json_text = json.dumps(_sample_ai_json_payload(), ensure_ascii=False)
        gemini_resp = {"candidates": [{"content": {"parts": [{"text": ai_json_text}]}}]}
        manual_key = "AIzaManualUserSecretKey99999"

        for platform_provider in ("openai", "invalid_xyz"):
            with patch.dict(
                os.environ,
                {
                    "STUDYFLOW_PLATFORM_PROVIDER": platform_provider,
                    "STUDYFLOW_PLATFORM_MODEL": "gpt-4o",
                    "OPENAI_API_KEY": "sk-openai-should-not-be-used",
                },
                clear=True,
            ), patch("urllib.request.urlopen", return_value=_make_mock_urlopen_response(gemini_resp)) as mock_open:
                res = AIAnalysisService.analyze_exam_ai(
                    subject="統計學",
                    teacher="王老師",
                    year="113",
                    exam_type="期中考",
                    questions=self.sample_questions,
                    exam_count=1,
                    force_refresh=True,
                    api_key=manual_key,
                )

            self.assertTrue(res["success"])
            data = res["data"]
            self.assertEqual(data["engine_type"], "gemini_ai")
            self.assertEqual(data["provider"], "gemini")
            self.assertEqual(data["model"], GeminiProvider.DEFAULT_MODEL)
            self.assertEqual(data["ai_source"], "personal")
            req = mock_open.call_args[0][0]
            self.assertIn(f"/models/{GeminiProvider.DEFAULT_MODEL}:generateContent", req.full_url)
            self.assertNotIn("key=", req.full_url)
            self.assertNotIn(manual_key, req.full_url)
            self.assertEqual(req.get_header("X-goog-api-key"), manual_key)

    def test_06_invalid_provider_invalid_model_and_missing_key_never_switch_provider(self):
        """測試 6: 無效供應商、無效模型或指定供應商缺 Key 時 fail-closed，不切換供應商、零 API 呼叫、降級本機"""
        # 6A: 指定 openai 但只有 GEMINI_API_KEY -> 不可偷切換至 gemini
        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "openai",
                "GEMINI_API_KEY": "AIzaShouldNeverBeUsed0006",
            },
            clear=True,
        ), patch("urllib.request.urlopen") as mock_open:
            res_missing = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
                force_refresh=True,
            )
        mock_open.assert_not_called()
        self.assertTrue(res_missing["success"])
        self.assertEqual(res_missing["data"]["engine_type"], "local_rules")
        self.assertEqual(res_missing["data"]["provider"], "openai")
        self.assertEqual(res_missing["data"]["model"], OpenAIProvider.DEFAULT_MODEL)
        self.assertIn("本機規則專家引擎", res_missing["data"]["api_notice"])

        # 6B: 無效 STUDYFLOW_PLATFORM_PROVIDER -> fail-closed，provider/model 為 None
        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "deepseek",
                "OPENAI_API_KEY": "sk-should-not-be-used-0006",
                "GEMINI_API_KEY": "AIzaShouldNotBeUsed0006",
            },
            clear=True,
        ), patch("urllib.request.urlopen") as mock_open:
            res_invalid_prov = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
                force_refresh=True,
            )
        mock_open.assert_not_called()
        self.assertEqual(res_invalid_prov["data"]["engine_type"], "local_rules")
        self.assertIsNone(res_invalid_prov["data"]["provider"])
        self.assertIsNone(res_invalid_prov["data"]["model"])
        self.assertIn("平台 AI 設定無效", res_invalid_prov["data"]["api_notice"])

        # 6C: 無效 STUDYFLOW_PLATFORM_MODEL -> fail-closed
        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
                "STUDYFLOW_PLATFORM_MODEL": "../bad?key=1",
                "GEMINI_API_KEY": "AIzaValidKeyButBadModel0006",
            },
            clear=True,
        ), patch("urllib.request.urlopen") as mock_open:
            res_invalid_model = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
                force_refresh=True,
            )
        mock_open.assert_not_called()
        self.assertEqual(res_invalid_model["data"]["engine_type"], "local_rules")
        self.assertIsNone(res_invalid_model["data"]["provider"])
        self.assertIsNone(res_invalid_model["data"]["model"])
        self.assertIn("平台 AI 設定無效", res_invalid_model["data"]["api_notice"])

    def test_07_api_failure_degrades_safely_to_local_rules(self):
        """測試 7: 雲端 API 發生 503 / 網路錯誤時安全降級至本機規則分析，絕不偽裝成 AI 成功"""
        http_503 = urllib.error.HTTPError(
            url="https://api.openai.com/v1/chat/completions",
            code=503,
            msg="Service Unavailable",
            hdrs=None,
            fp=io.BytesIO(b"unavailable"),
        )
        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "openai",
                "OPENAI_API_KEY": "sk-openai-secret-503-test",
            },
            clear=True,
        ), patch("urllib.request.urlopen", side_effect=http_503):
            res = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
            )

        self.assertTrue(res["success"])
        data = res["data"]
        self.assertEqual(data["engine_type"], "local_rules")
        self.assertEqual(data["provider"], "openai")
        self.assertEqual(data["model"], OpenAIProvider.DEFAULT_MODEL)
        self.assertIn("HTTP 503", data["api_notice"])
        self.assertIn("本機規則專家引擎", data["api_notice"])
        self.assertNotIn("sk-openai-secret-503-test", json.dumps(res, ensure_ascii=False))

    def test_08_json_parse_failure_and_bad_schema_degrade_safely(self):
        """測試 8: AI 回應非法 JSON 或缺少欄位結構時安全降級至本機規則分析"""
        bad_outputs = [
            "這不是合法的 JSON 格式，無法解析",
            '{"knowledge_points": NaN}',
            '{"unrelated_key": 123}',
            '{"knowledge_points": "should_be_list"}',
        ]
        for raw_text in bad_outputs:
            gemini_resp = {"candidates": [{"content": {"parts": [{"text": raw_text}]}}]}
            with patch.dict(
                os.environ,
                {
                    "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
                    "GEMINI_API_KEY": "AIzaJsonFailureKeyTest0008",
                },
                clear=True,
            ), patch("urllib.request.urlopen", return_value=_make_mock_urlopen_response(gemini_resp)):
                res = AIAnalysisService.analyze_exam_ai(
                    subject="統計學",
                    teacher="王老師",
                    year="113",
                    exam_type="期中考",
                    questions=self.sample_questions,
                    exam_count=1,
                    force_refresh=True,
                )
            self.assertTrue(res["success"])
            self.assertEqual(res["data"]["engine_type"], "local_rules")
            self.assertIn("JSON 解析失敗", res["data"]["api_notice"])

    def test_09_existing_v3_cache_compatibility_and_force_refresh(self):
        """測試 9: 既有 ai_analysis_cache.json 舊版快取可直接讀取不重跑 API，且 force_refresh=True 可重新分析"""
        cache_key = f"統計學_王老師_113_期中考_{len(self.sample_questions)}_v3"
        legacy_cached_entry = {
            "engine": "Gemini 1.5 Flash 智慧語意分析",
            "engine_type": "gemini_ai",
            "knowledge_points": [{"name": "舊快取考點", "frequency": 1, "questions": []}],
            "important_formulas": [],
            "key_terms": [],
            "question_methods": [],
            "data_sufficiency_notice": {"is_single_exam": True, "notice_badge": "單份", "notice_text": "舊快取"},
        }
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump({cache_key: legacy_cached_entry}, f, ensure_ascii=False)

        with patch.dict(os.environ, {}, clear=True), patch("urllib.request.urlopen") as mock_open:
            res_cached = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
            )
        mock_open.assert_not_called()
        self.assertTrue(res_cached["success"])
        self.assertTrue(res_cached["cached"])
        self.assertEqual(res_cached["data"]["knowledge_points"][0]["name"], "舊快取考點")

        # force_refresh=True 應略過快取重新執行分析
        ai_json_text = json.dumps(_sample_ai_json_payload(), ensure_ascii=False)
        openai_resp = {"choices": [{"message": {"content": ai_json_text}}]}
        with patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "openai",
                "OPENAI_API_KEY": "sk-force-refresh-test-0009",
            },
            clear=True,
        ), patch("urllib.request.urlopen", return_value=_make_mock_urlopen_response(openai_resp)) as mock_open:
            res_fresh = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
                force_refresh=True,
            )
        mock_open.assert_called_once()
        self.assertFalse(res_fresh["cached"])
        self.assertEqual(res_fresh["data"]["provider"], "openai")
        self.assertEqual(res_fresh["data"]["knowledge_points"][0]["name"], "常態分配與 Z 分數")

    def test_10_error_message_never_leaks_api_key_or_sensitive_url(self):
        """測試 12: 即使底層例外包含 API Key、Bearer Token 或完整敏感 URL，錯誤訊息與快取檔皆絕不洩漏"""
        secret_key = "AIzaUltraSecretManualKey123456"
        leaking_exc = RuntimeError(
            f"Connection failed for https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={secret_key} "
            f"with Authorization: Bearer sk-another-secret-token"
        )

        with patch.dict(os.environ, {}, clear=True), patch(
            "src.data.ai_analysis_service.LLMClient.generate_json", side_effect=leaking_exc
        ):
            res = AIAnalysisService.analyze_exam_ai(
                subject="統計學",
                teacher="王老師",
                year="113",
                exam_type="期中考",
                questions=self.sample_questions,
                exam_count=1,
                api_key=secret_key,
            )

        self.assertTrue(res["success"])
        self.assertEqual(res["data"]["engine_type"], "local_rules")
        serialized = json.dumps(res, ensure_ascii=False)
        self.assertNotIn(secret_key, serialized)
        self.assertNotIn("sk-another-secret-token", serialized)
        self.assertNotIn("generativelanguage.googleapis.com", serialized)
        self.assertIn("[REDACTED", res["data"]["api_notice"])

        # 同步驗證持久化快取檔案亦未寫入任何金鑰或敏感 URL
        with open(self.cache_file, "r", encoding="utf-8") as f:
            disk_text = f.read()
        self.assertNotIn(secret_key, disk_text)
        self.assertNotIn("sk-another-secret-token", disk_text)
        self.assertNotIn("generativelanguage.googleapis.com", disk_text)


if __name__ == "__main__":
    unittest.main()
