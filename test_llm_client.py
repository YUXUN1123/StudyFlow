# test_llm_client.py
"""Multi-Provider LLMClient 單元測試（全數使用 Mock 與環境變數隔離，絕不呼叫真實雲端 API）"""

import json
import os
import sys
import unittest
import urllib.error
from io import BytesIO
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.conversation_models import build_message, validate_message
from src.data.llm_client import (
    AnthropicProvider,
    GeminiProvider,
    LLMClient,
    OpenAIProvider,
    validate_model_name,
)


def _mock_urlopen_response(body_dict: dict):
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(body_dict).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    return mock_resp


class TestLLMClient(unittest.TestCase):
    def setUp(self):
        # 嚴格隔離本機作業系統環境變數，避免受到開發者電腦既有金鑰或設定污染
        self._env_patcher = patch.dict(os.environ, {}, clear=True)
        self._env_patcher.start()

    def tearDown(self):
        self._env_patcher.stop()

    # ==================== 既有 Multi-Provider 核心協定測試 ====================

    @patch("urllib.request.urlopen")
    def test_01_gemini_provider_request_and_response(self, mock_urlopen):
        """測試 1: GeminiProvider 正確組裝請求格式並解析回應（含合法自訂模型名稱）"""
        mock_urlopen.return_value = _mock_urlopen_response({
            "candidates": [{"content": {"parts": [{"text": "Gemini 回答"}]}}]
        })
        out = LLMClient.generate("Hello", provider="gemini", api_key="fake-gem-key", model="gemini-3.8-flash")
        self.assertEqual(out, "Gemini 回答")
        req = mock_urlopen.call_args[0][0]
        self.assertEqual(
            req.full_url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
        )
        self.assertNotIn("key=", req.full_url)
        self.assertEqual(req.get_header("X-goog-api-key"), "fake-gem-key")

    @patch("urllib.request.urlopen")
    def test_02_openai_provider_request_and_response(self, mock_urlopen):
        """測試 2: OpenAIProvider 正確組裝 Bearer Header 與 Chat Completions 格式"""
        mock_urlopen.return_value = _mock_urlopen_response({
            "choices": [{"message": {"content": "OpenAI 回答"}}]
        })
        out = LLMClient.generate("Hello", provider="openai", api_key="fake-oa-key", model="gpt-4o-mini")
        self.assertEqual(out, "OpenAI 回答")
        req = mock_urlopen.call_args[0][0]
        self.assertEqual(req.full_url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer fake-oa-key")

    @patch("urllib.request.urlopen")
    def test_03_anthropic_provider_request_and_response(self, mock_urlopen):
        """測試 3: AnthropicProvider 正確組裝 x-api-key 與 Messages 格式"""
        mock_urlopen.return_value = _mock_urlopen_response({
            "content": [{"text": "Claude 回答"}]
        })
        out = LLMClient.generate("Hello", provider="anthropic", api_key="fake-ant-key")
        self.assertEqual(out, "Claude 回答")
        req = mock_urlopen.call_args[0][0]
        self.assertEqual(req.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(req.get_header("X-api-key"), "fake-ant-key")
        self.assertEqual(req.get_header("Anthropic-version"), "2023-06-01")

    @patch("urllib.request.urlopen")
    def test_04_http_401_429_503_error_classification_without_key_leak(self, mock_urlopen):
        """測試 4: 401/429/503 錯誤分類正確且絕不洩漏 API Key"""
        secret_key = "sk-super-secret-do-not-leak-12345"
        for code, expected_kw in [(401, "無效"), (429, "額度不足"), (503, "暫時無法使用")]:
            mock_urlopen.side_effect = urllib.error.HTTPError(
                url="https://api.openai.com/v1/chat/completions",
                code=code,
                msg="Error",
                hdrs=None,
                fp=BytesIO(b""),
            )
            with self.assertRaises(RuntimeError) as ctx:
                LLMClient.generate("Hello", provider="openai", api_key=secret_key)
            err_msg = str(ctx.exception)
            self.assertIn(expected_kw, err_msg)
            self.assertNotIn(secret_key, err_msg, "錯誤訊息絕不可包含 API Key")

    @patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Network down"))
    def test_05_network_error_safe_message(self, mock_urlopen):
        """測試 5: 網路錯誤回傳安全訊息"""
        res = LLMClient.test_connection(provider="anthropic", api_key="fake-key")
        self.assertFalse(res["ok"])
        self.assertIn("網路連線失敗", res["message"])
        self.assertNotIn("fake-key", res["message"])

    @patch("urllib.request.urlopen")
    def test_06_test_connection_success(self, mock_urlopen):
        """測試 6: test_connection 成功回傳結構"""
        mock_urlopen.return_value = _mock_urlopen_response({
            "choices": [{"message": {"content": "OK"}}]
        })
        res = LLMClient.test_connection(provider="openai", api_key="fake-oa-key", model="gpt-4o")
        self.assertTrue(res["ok"])
        self.assertEqual(res["provider"], "openai")
        self.assertEqual(res["model"], "gpt-4o")

    # ==================== Step 1 新增測試：平台供應商、模型覆寫與安全驗證 ====================

    def test_07_gemini_updated_default_and_available_models(self):
        """測試 7: Gemini 新預設模型與可用模型清單正確，不含已淘汰的 gemini-1.5 或 gemini-2.0"""
        self.assertEqual(GeminiProvider.DEFAULT_MODEL, "gemini-3.5-flash-lite")
        self.assertEqual(LLMClient.DEFAULT_MODEL, "gemini-3.5-flash-lite")
        self.assertEqual(
            GeminiProvider.AVAILABLE_MODELS,
            ["gemini-3.5-flash-lite", "gemini-3.8-flash"],
        )
        for m in GeminiProvider.AVAILABLE_MODELS:
            self.assertFalse(m.startswith("gemini-1.5"))
            self.assertFalse(m.startswith("gemini-2.0"))

    def test_08_explicit_platform_provider_overrides_auto_detection_with_case_and_whitespace(self):
        """測試 8: 同時存在多家 API Key 時，STUDYFLOW_PLATFORM_PROVIDER（含大小寫與前後空白）優先"""
        os.environ["OPENAI_API_KEY"] = "sk-fake-openai"
        os.environ["GEMINI_API_KEY"] = "AIza-fake-gemini"
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-fake"

        for raw_val, expected_prov, expected_model in [
            ("  GeMiNi  ", "gemini", GeminiProvider.DEFAULT_MODEL),
            (" ANTHROPIC\t", "anthropic", AnthropicProvider.DEFAULT_MODEL),
            (" OpenAI ", "openai", OpenAIProvider.DEFAULT_MODEL),
        ]:
            os.environ["STUDYFLOW_PLATFORM_PROVIDER"] = raw_val
            self.assertEqual(LLMClient.get_default_platform_provider(), expected_prov)
            cfg = LLMClient.resolve_runtime_config(ai_source="platform")
            self.assertEqual(cfg, {
                "ai_source": "platform",
                "provider": expected_prov,
                "model": expected_model,
                "has_key": True,
            })

    def test_09_explicit_platform_provider_missing_key_never_switches_to_other_provider(self):
        """測試 9: 指定供應商無對應 Key 時回傳 has_key=False，絕不切換到其他已設 Key 的供應商"""
        os.environ["OPENAI_API_KEY"] = "sk-fake-openai"
        os.environ["GEMINI_API_KEY"] = "AIza-fake-gemini"
        os.environ["STUDYFLOW_PLATFORM_PROVIDER"] = "anthropic"

        self.assertEqual(LLMClient.get_default_platform_provider(), "anthropic")
        cfg = LLMClient.resolve_runtime_config(ai_source="platform")
        self.assertEqual(cfg["provider"], "anthropic")
        self.assertFalse(cfg["has_key"])

        # 指定 gemini 但僅設 OPENAI_API_KEY 時亦不可切到 openai
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ["STUDYFLOW_PLATFORM_PROVIDER"] = "gemini"
        cfg_g = LLMClient.resolve_runtime_config(ai_source="platform")
        self.assertEqual(cfg_g["provider"], "gemini")
        self.assertFalse(cfg_g["has_key"])

    def test_10_invalid_platform_provider_fails_closed_without_secret_leak(self):
        """測試 10: 無效 STUDYFLOW_PLATFORM_PROVIDER 採 fail-closed，絕不靜默回退且不洩漏敏感資訊"""
        secret_like = "sk-secret-accidentally-pasted-into-provider"
        os.environ["OPENAI_API_KEY"] = "sk-fake-openai-123"
        os.environ["GEMINI_API_KEY"] = "AIza-fake-gemini-456"

        for bad_val in ("gemni", "mistral", "   ", secret_like):
            os.environ["STUDYFLOW_PLATFORM_PROVIDER"] = bad_val
            with self.assertRaises(ValueError) as ctx:
                LLMClient.get_default_platform_provider()
            err_msg = str(ctx.exception)
            self.assertNotIn(secret_like, err_msg)
            self.assertNotIn("sk-fake-openai-123", err_msg)
            self.assertNotIn("AIza-fake-gemini-456", err_msg)

            with self.assertRaises(ValueError) as ctx2:
                LLMClient.resolve_runtime_config(ai_source="platform")
            self.assertNotIn(secret_like, str(ctx2.exception))

        # 確認個人 AI 不受無效平台設定阻斷
        personal_cfg = LLMClient.resolve_runtime_config(
            ai_source="personal",
            provider="openai",
            model="gpt-4o",
            personal_key="sk-personal-ok",
        )
        self.assertTrue(personal_cfg["has_key"])
        self.assertEqual(personal_cfg["provider"], "openai")
        self.assertEqual(personal_cfg["model"], "gpt-4o")

    def test_11_auto_detection_order_when_platform_provider_unset(self):
        """測試 11: 未指定 STUDYFLOW_PLATFORM_PROVIDER 時，依 OpenAI -> Gemini -> Anthropic 順序偵測；皆無 Key 預設 gemini 且 has_key=False"""
        # 1. 全無 Key -> 預設 gemini 且 has_key=False
        self.assertEqual(LLMClient.get_default_platform_provider(), "gemini")
        cfg_none = LLMClient.resolve_runtime_config(ai_source="platform")
        self.assertEqual(cfg_none["provider"], "gemini")
        self.assertFalse(cfg_none["has_key"])

        # 2. 僅有 Anthropic -> anthropic
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-only"
        self.assertEqual(LLMClient.get_default_platform_provider(), "anthropic")
        self.assertTrue(LLMClient.resolve_runtime_config(ai_source="platform")["has_key"])

        # 3. 加入 Gemini (或 GOOGLE_API_KEY) -> gemini 優先於 anthropic
        os.environ["GOOGLE_API_KEY"] = "AIza-compat-key"
        self.assertEqual(LLMClient.get_default_platform_provider(), "gemini")

        # 4. 加入 OpenAI -> openai 優先於 gemini 與 anthropic
        os.environ["OPENAI_API_KEY"] = "sk-oa-top"
        self.assertEqual(LLMClient.get_default_platform_provider(), "openai")

    @patch("urllib.request.urlopen")
    def test_12_platform_model_override_affects_platform_only_not_personal_ai(self, mock_urlopen):
        """測試 12: STUDYFLOW_PLATFORM_MODEL 僅覆寫平台 AI 模型，絕不影響個人 AI 預設或自訂模型"""
        os.environ["GEMINI_API_KEY"] = "AIza-platform-key"
        os.environ["STUDYFLOW_PLATFORM_PROVIDER"] = "gemini"
        os.environ["STUDYFLOW_PLATFORM_MODEL"] = "  gemini-3.8-flash  "

        # 1. 平台組態與平台 generate 呼叫均使用覆寫模型
        plat_cfg = LLMClient.resolve_runtime_config(ai_source="platform")
        self.assertEqual(plat_cfg, {
            "ai_source": "platform",
            "provider": "gemini",
            "model": "gemini-3.8-flash",
            "has_key": True,
        })

        mock_urlopen.return_value = _mock_urlopen_response({
            "candidates": [{"content": {"parts": [{"text": "平台回答"}]}}]
        })
        LLMClient.generate("Hello", provider="gemini")
        req_plat = mock_urlopen.call_args[0][0]
        self.assertIn("gemini-3.8-flash:generateContent", req_plat.full_url)

        # 2. 個人 AI（未指定 model）仍使用供應商 DEFAULT_MODEL，不受 STUDYFLOW_PLATFORM_MODEL 影響
        personal_default = LLMClient.resolve_runtime_config(
            ai_source="personal",
            provider="gemini",
            personal_key="AIza-personal-key",
        )
        self.assertEqual(personal_default["model"], GeminiProvider.DEFAULT_MODEL)

        LLMClient.generate("Hello", provider="gemini", api_key="AIza-personal-key")
        req_personal_def = mock_urlopen.call_args[0][0]
        self.assertIn(f"{GeminiProvider.DEFAULT_MODEL}:generateContent", req_personal_def.full_url)

        # 3. 個人 AI（自訂 model）完全不受平台覆寫影響
        personal_custom = LLMClient.resolve_runtime_config(
            ai_source="personal",
            provider="openai",
            model="gpt-4o",
            personal_key="sk-personal-oa",
        )
        self.assertEqual(personal_custom["model"], "gpt-4o")

    @patch("urllib.request.urlopen", side_effect=AssertionError("非法模型名稱在發起 HTTP 請求前就必須被攔截"))
    def test_13_model_name_security_validation_rejects_malicious_inputs(self, _mock_urlopen):
        """測試 13: 拒絕空字串、空白、控制字元、路徑穿越與 URL 注入等非法模型名稱"""
        bad_models = [
            "",
            "   ",
            "gpt 4o",
            "gemini-3.5-flash-lite\n",
            "gemini-3.5-flash-lite\x00",
            "../other-endpoint",
            "models/gemini-3.8-flash",
            "foo\\bar",
            "gemini-3.5-flash-lite?key=stolen",
            "gemini-3.5-flash-lite#fragment",
            "gemini-3.5-flash-lite&alt=json",
            "user@host",
            "bad=model",
        ]
        for bad in bad_models:
            with self.assertRaises(ValueError, msg=f"應拒絕非法模型名稱：{bad!r}"):
                validate_model_name(bad)
            with self.assertRaises(ValueError, msg=f"generate 應拒絕非法模型名稱：{bad!r}"):
                LLMClient.generate("hi", provider="gemini", api_key="fake-k", model=bad)
            with self.assertRaises(ValueError, msg=f"resolve_runtime_config 應拒絕非法模型名稱：{bad!r}"):
                LLMClient.resolve_runtime_config(
                    ai_source="personal", provider="gemini", model=bad, personal_key="fake-k"
                )

        # 環境變數 STUDYFLOW_PLATFORM_MODEL 設為非法值亦 fail-closed
        os.environ["GEMINI_API_KEY"] = "AIza-fake"
        for bad_env in ("   ", "../evil", "gemini-3.8-flash?x=1", "model with space"):
            os.environ["STUDYFLOW_PLATFORM_MODEL"] = bad_env
            with self.assertRaises(ValueError):
                LLMClient.resolve_runtime_config(ai_source="platform")

    @patch("urllib.request.urlopen")
    def test_14_legitimate_custom_models_and_legacy_history_compatibility(self, mock_urlopen):
        """測試 14: 合法自訂模型（含 OpenAI 微調、Anthropic 版本號與自訂 Gemini）可使用；歷史資料舊模型名稱相容"""
        # 1. 合法自訂模型通過驗證與呼叫
        custom_cases = [
            ("openai", "ft:gpt-4o-mini:my-org:studyflow:9abc", {"choices": [{"message": {"content": "ok"}}]}),
            ("anthropic", "claude-3-7-sonnet-20250219", {"content": [{"text": "ok"}]}),
            ("gemini", "gemini-2.5-flash-lite", {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
            ("gemini", "gemini-1.5-pro", {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
        ]
        for prov, custom_model, resp_body in custom_cases:
            mock_urlopen.return_value = _mock_urlopen_response(resp_body)
            cfg = LLMClient.resolve_runtime_config(
                ai_source="personal",
                provider=prov,
                model=custom_model,
                personal_key="fake-custom-key",
            )
            self.assertEqual(cfg["model"], custom_model)
            out = LLMClient.generate("hi", provider=prov, api_key="fake-custom-key", model=custom_model)
            self.assertEqual(out, "ok")

        # 2. 既有歷史資料中保存之舊模型名稱（如 gemini-1.5-flash、gemini-2.0-flash）仍完全相容不受拒絕
        for legacy_model in ("gemini-1.5-flash", "gemini-2.0-flash"):
            msg = build_message({
                "conversation_id": "conv-legacy-01",
                "sequence_no": 1,
                "role": "assistant",
                "content": "歷史回覆內容",
                "ai_source": "platform",
                "provider": "gemini",
                "model": legacy_model,
                "used_cloud_ai": True,
                "response_status": "cloud_ai_success",
            })
            self.assertEqual(validate_message(msg), [])
            self.assertEqual(msg["model"], legacy_model)


if __name__ == "__main__":
    unittest.main()
