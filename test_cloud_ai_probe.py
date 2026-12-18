# test_cloud_ai_probe.py
"""真實雲端 AI 最小探針、模型能力退役標記、最新官方定價、Usage Metadata 與預算守衛測試（全離線隔離 Mock）"""

import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from src.data.llm_client import (
    LLMCallBudgetExceededError,
    LLMCallBudgetGuard,
    LLMClient,
    RECOMMENDED_ACTIVE_MODELS,
)
from src.data.material_knowledge_models import build_material_knowledge_pack
from scripts.cloud_ai_probe import run_minimal_probe


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestCloudAIProbeAndBudgetControls(unittest.TestCase):
    def test_01_recommended_models_exclude_deprecated_and_prioritize_gemini_3_8_flash(self):
        """推薦模型清單僅含現行活躍模型、優先推薦 gemini-3.8-flash，絕不含已退役或 Deprecated 模型"""
        rec = LLMClient.get_recommended_models()
        self.assertEqual(rec["gemini"][0], "gemini-3.8-flash")
        all_rec = [m for models in rec.values() for m in models]
        for deprecated_id in (
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gpt-4o-mini",
            "gpt-4.1-mini",
            "gpt-4o",
            "claude-3-5-sonnet-latest",
            "claude-3-5-haiku-latest",
        ):
            self.assertNotIn(deprecated_id, all_rec)

        # 逐一確認 is_deprecated 與 is_recommended 標記
        cap_g38 = LLMClient.get_model_capability("gemini", "gemini-3.8-flash")
        self.assertTrue(cap_g38["is_known_model"])
        self.assertFalse(cap_g38["is_deprecated"])
        self.assertTrue(cap_g38["is_recommended"])
        self.assertTrue(cap_g38["supports_vision"])
        self.assertTrue(cap_g38["supports_json_mode"])
        self.assertEqual(cap_g38["price_input_per_1m_usd"], 0.75)
        self.assertEqual(cap_g38["price_output_per_1m_usd"], 3.75)

        for prov, dep_model in (
            ("gemini", "gemini-2.5-flash"),
            ("openai", "gpt-4o-mini"),
            ("openai", "gpt-4.1-mini"),
            ("openai", "gpt-5"),
            ("anthropic", "claude-3-5-haiku-latest"),
        ):
            cap = LLMClient.get_model_capability(prov, dep_model)
            self.assertTrue(cap["is_deprecated"], f"{prov}/{dep_model} 應標記為 is_deprecated=True")
            self.assertFalse(cap["is_recommended"], f"{prov}/{dep_model} 不得標記為 is_recommended")
            self.assertTrue(bool(cap["deprecation_note"]))

        # 確認 OpenAI / Anthropic 現行活躍模型定價
        cap_luna = LLMClient.get_model_capability("openai", "gpt-6-luna")
        self.assertFalse(cap_luna["is_deprecated"])
        self.assertTrue(cap_luna["is_recommended"])
        self.assertEqual(cap_luna["price_input_per_1m_usd"], 0.10)
        self.assertEqual(cap_luna["price_output_per_1m_usd"], 0.50)

        cap_haiku55 = LLMClient.get_model_capability("anthropic", "claude-haiku-5-5")
        self.assertFalse(cap_haiku55["is_deprecated"])
        self.assertTrue(cap_haiku55["is_recommended"])
        self.assertEqual(cap_haiku55["price_input_per_1m_usd"], 0.10)
        self.assertEqual(cap_haiku55["price_output_per_1m_usd"], 0.50)

    def test_02_usage_metadata_extraction_and_cost_estimation_all_three_providers(self):
        """三家供應商都能擷取實際 usage metadata，且 OpenAI reasoning_tokens 不重複加計"""
        # 1. Gemini (candidatesTokenCount + thoughtsTokenCount 皆計入輸出費用)
        gemini_resp = {
            "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
            "usageMetadata": {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 400,
                "thoughtsTokenCount": 200,
                "totalTokenCount": 1600,
            },
        }
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(gemini_resp)):
            res_g = LLMClient.generate_json_with_usage(
                "hi",
                provider="gemini",
                model="gemini-3.8-flash",
                api_key="test-key-gem",
                response_json_mode=True,
            )
        self.assertTrue(res_g["usage"]["usage_available"])
        self.assertEqual(res_g["usage"]["prompt_token_count"], 1000)
        self.assertEqual(res_g["usage"]["candidates_token_count"], 400)
        self.assertEqual(res_g["usage"]["thoughts_token_count"], 200)
        self.assertEqual(res_g["usage"]["total_token_count"], 1600)
        # 1000 * 0.75 / 1e6 + (400+200) * 3.75 / 1e6 = 0.00075 + 0.00225 = 0.003
        self.assertAlmostEqual(res_g["estimated_cost_usd"], 0.003, places=6)

        # 2. OpenAI (completion_tokens 已包含 reasoning_tokens，不得重複加計)
        openai_resp = {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 500,
                "total_tokens": 2500,
                "completion_tokens_details": {"reasoning_tokens": 300},
            },
        }
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(openai_resp)):
            res_o = LLMClient.generate_json_with_usage(
                "hi",
                provider="openai",
                model="gpt-6-luna",
                api_key="sk-test-openai",
                response_json_mode=True,
            )
        self.assertEqual(res_o["usage"]["prompt_token_count"], 2000)
        self.assertEqual(res_o["usage"]["candidates_token_count"], 500)
        self.assertEqual(res_o["usage"]["thoughts_token_count"], 300)
        # 2000 * 0.10 / 1e6 + 500 * 0.50 / 1e6 = 0.0002 + 0.00025 = 0.00045
        self.assertAlmostEqual(res_o["estimated_cost_usd"], 0.00045, places=6)

        # 3. Anthropic
        anthropic_resp = {
            "content": [{"type": "text", "text": '{"ok": true}'}],
            "usage": {"input_tokens": 1000, "output_tokens": 400},
        }
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(anthropic_resp)):
            res_a = LLMClient.generate_json_with_usage(
                "hi",
                provider="anthropic",
                model="claude-haiku-5-5",
                api_key="sk-ant-test",
                response_json_mode=False,
            )
        self.assertEqual(res_a["usage"]["prompt_token_count"], 1000)
        self.assertEqual(res_a["usage"]["candidates_token_count"], 400)
        # 1000 * 0.10 / 1e6 + 400 * 0.50 / 1e6 = 0.0001 + 0.0002 = 0.0003
        self.assertAlmostEqual(res_a["estimated_cost_usd"], 0.0003, places=6)

    def test_03_budget_guard_enforces_max_calls_and_clamps_max_tokens(self):
        """LLMCallBudgetGuard 強制限制呼叫次數上限、鉗制單次輸出 Token 上限並彙總 usage"""
        captured_payloads = []

        def fake_urlopen(req, timeout=20):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse({
                "candidates": [{"content": {"parts": [{"text": '{"n": 1}'}]}}],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "candidatesTokenCount": 50,
                    "thoughtsTokenCount": 10,
                    "totalTokenCount": 180,
                },
            })

        guard = LLMCallBudgetGuard(max_calls=2, max_output_tokens_per_call=512, max_retries=1)
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            # 要求 4096 應被硬鉗制為 512
            guard.generate_json("p1", provider="gemini", model="gemini-3.8-flash", api_key="k1", max_tokens=4096, label="c1")
            guard.generate_json("p2", provider="gemini", model="gemini-3.8-flash", api_key="k1", max_tokens=200, label="c2")
            with self.assertRaises(LLMCallBudgetExceededError):
                guard.generate_json("p3", provider="gemini", model="gemini-3.8-flash", api_key="k1", max_tokens=100, label="c3")

        self.assertEqual(len(captured_payloads), 2)
        self.assertEqual(captured_payloads[0]["generationConfig"]["maxOutputTokens"], 512)
        self.assertEqual(captured_payloads[1]["generationConfig"]["maxOutputTokens"], 200)
        summary = guard.summary()
        self.assertEqual(summary["calls_made"], 2)
        self.assertEqual(summary["total_prompt_tokens"], 240)
        self.assertEqual(summary["total_candidates_tokens"], 100)
        self.assertEqual(summary["total_thoughts_tokens"], 20)
        self.assertEqual(summary["total_tokens"], 360)
        self.assertGreater(summary["total_estimated_cost_usd"], 0.0)

    def test_04_probe_refuses_deprecated_model_and_missing_key_with_zero_network_calls(self):
        """探針腳本預設拒絕 Deprecated 模型，且缺 Key 時安全退出（0 次網路呼叫）"""
        with patch("urllib.request.urlopen") as mock_open:
            r_dep = run_minimal_probe(provider="gemini", model="gemini-2.5-flash")
            self.assertFalse(r_dep["ok"])
            self.assertEqual(r_dep["stage"], "preflight_model_check")
            self.assertIn("gemini-3.8-flash", r_dep["recommended_models"])

            r_dep_oai = run_minimal_probe(provider="openai", model="gpt-4o-mini")
            self.assertFalse(r_dep_oai["ok"])
            self.assertEqual(r_dep_oai["stage"], "preflight_model_check")

            with patch.dict(os.environ, {}, clear=True):
                r_nokey = run_minimal_probe(provider="gemini", model="gemini-3.8-flash")
                self.assertFalse(r_nokey["ok"])
                self.assertEqual(r_nokey["stage"], "preflight_key_check")
                self.assertEqual(r_nokey["calls_made"], 0)
            mock_open.assert_not_called()

    def test_05_probe_two_call_mocked_flow_verifies_vision_payload_and_zero_key_leak(self):
        """模擬 2 次探針完整流程（文字 JSON + 堆疊.pdf 第 5 頁截圖）：驗證 endpoint、inlineData、JSON Mode、usage 與零金鑰洩漏"""
        secret_key = "AIzaSyFakeProbeSecretKey1234567890"
        seen_urls = []
        seen_payloads = []
        responses = [
            {
                "candidates": [{
                    "content": {
                        "parts": [
                            {"thought": True, "text": "internal thought"},
                            {"text": '{"status": "ok", "model_ack": "確認收到", "supports_traditional_chinese": true}'},
                        ]
                    }
                }],
                "usageMetadata": {
                    "promptTokenCount": 72,
                    "candidatesTokenCount": 24,
                    "thoughtsTokenCount": 30,
                    "totalTokenCount": 126,
                },
            },
            {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "page_topic": "Java Stack 介面定義",
                                "image_readable": True,
                                "detected_language_or_construct": "Java interface Stack<E>",
                                "extracted_methods_or_operations": ["size", "isEmpty", "push", "top", "pop"],
                                "brief_explanation": "本頁展示堆疊抽象資料型別的 Java 介面與五個核心操作。",
                            }, ensure_ascii=False)
                        }]
                    }
                }],
                "usageMetadata": {
                    "promptTokenCount": 520,
                    "candidatesTokenCount": 145,
                    "thoughtsTokenCount": 80,
                    "totalTokenCount": 745,
                },
            },
        ]

        def fake_urlopen(req, timeout=20):
            seen_urls.append(req.full_url)
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse(responses[len(seen_urls) - 1])

        fake_render = {
            "success": True,
            "mime_type": "image/png",
            "base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
            "width": 1024,
            "height": 768,
            "byte_size": 207471,
        }

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
            dummy_pdf = tf.name
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": secret_key}, clear=False), \
                 patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                 patch("src.data.parser_service.DocumentParserService.render_page_png_base64", return_value=fake_render):
                report = run_minimal_probe(
                    provider="gemini",
                    model="gemini-3.8-flash",
                    max_output_tokens=1024,
                    max_retries=1,
                    stacks_pdf_path=dummy_pdf,
                )
        finally:
            if os.path.exists(dummy_pdf):
                os.remove(dummy_pdf)

        self.assertTrue(report["ok"])
        self.assertEqual(len(seen_urls), 2)
        # 驗證 Gemini REST endpoint 與模型 ID
        self.assertIn("https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent", seen_urls[0])
        self.assertIn("https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent", seen_urls[1])
        # 驗證探針 1 & 2 的 maxOutputTokens 與 responseMimeType
        self.assertEqual(seen_payloads[0]["generationConfig"]["maxOutputTokens"], 256)
        self.assertEqual(seen_payloads[0]["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(seen_payloads[1]["generationConfig"]["maxOutputTokens"], 1024)
        self.assertEqual(seen_payloads[1]["generationConfig"]["responseMimeType"], "application/json")
        # 驗證探針 2 的 camelCase inlineData 圖片格式
        p2_parts = seen_payloads[1]["contents"][0]["parts"]
        inline_parts = [p for p in p2_parts if isinstance(p, dict) and "inlineData" in p]
        self.assertEqual(len(inline_parts), 1)
        self.assertEqual(inline_parts[0]["inlineData"]["mimeType"], "image/png")
        self.assertTrue(inline_parts[0]["inlineData"]["data"])
        # 驗證預算彙總與真實 usage
        summary = report["budget_summary"]
        self.assertEqual(summary["calls_made"], 2)
        self.assertEqual(summary["total_prompt_tokens"], 592)
        self.assertEqual(summary["total_candidates_tokens"], 169)
        self.assertEqual(summary["total_thoughts_tokens"], 110)
        self.assertGreater(summary["total_estimated_cost_usd"], 0.0)
        # 驗證整個報告絕對不含 API Key
        serialized = json.dumps(report, ensure_ascii=False)
        self.assertNotIn(secret_key, serialized)

    def test_06_mkp_model_persists_usage_summary(self):
        """MaterialKnowledgePack 正確建構與保存 generation.usage_summary，同時仍剝除敏感字串 token"""
        pack = build_material_knowledge_pack({
            "pack_id": "mkp-test-usage",
            "subject_name": "資料結構",
            "material_ids": ["m1"],
            "auth_token": "secret-bearer-token-should-be-stripped",
            "generation": {
                "mode": "cloud_ai",
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "model_profile_used": {
                    "effective_input_budget": 45000,
                    "max_output_tokens": 6144,
                    "supports_vision": True,
                },
                "usage_summary": {
                    "calls_count": 3,
                    "prompt_token_count": 12000,
                    "candidates_token_count": 3200,
                    "thoughts_token_count": 800,
                    "total_token_count": 16000,
                    "estimated_cost_usd": 0.024,
                },
            },
        })
        serialized = json.dumps(pack, ensure_ascii=False)
        self.assertNotIn("secret-bearer-token", serialized)
        restored = build_material_knowledge_pack(json.loads(serialized))
        self.assertEqual(restored["generation"]["model_profile_used"]["max_output_tokens"], 6144)
        self.assertEqual(restored["generation"]["usage_summary"]["calls_count"], 3)
        self.assertEqual(restored["generation"]["usage_summary"]["prompt_token_count"], 12000)
        self.assertEqual(restored["generation"]["usage_summary"]["candidates_token_count"], 3200)
        self.assertEqual(restored["generation"]["usage_summary"]["thoughts_token_count"], 800)
        self.assertEqual(restored["generation"]["usage_summary"]["total_token_count"], 16000)
        self.assertEqual(restored["generation"]["usage_summary"]["estimated_cost_usd"], 0.024)


if __name__ == "__main__":
    unittest.main()
