"""StudyFlow P0.2：Stage B LLM JSON 解析修復、有限次格式重試與備援切換測試。"""

import os
import unittest
from unittest.mock import patch

from src.data.llm_client import GeminiProvider, LLMClient, LLMJsonParseError


class TestLLMJsonRepairAndFallback(unittest.TestCase):
    def test_01_normal_json(self):
        out = LLMClient.parse_json_response('{"title": "條件機率", "concepts": ["貝氏定理"]}', expected_type=dict)
        self.assertEqual(out["title"], "條件機率")

    def test_02_markdown_code_fence_json(self):
        raw = '```json\n{"title": "母體與樣本", "ok": true}\n```'
        out = LLMClient.parse_json_response(raw, expected_type=dict)
        self.assertEqual(out["title"], "母體與樣本")

    def test_03_extra_text_latex_backslash_and_trailing_comma(self):
        raw = (
            '以下是整理結果：\n'
            '{"formula": "P(A|B) = \\frac{P(A \\cap B)}{P(B)}", "sum": "\\sum x_i", "items": [1, 2,],}\n'
            '希望對您有幫助！'
        )
        out = LLMClient.parse_json_response(raw, expected_type=dict)
        self.assertIn("cap", out["formula"])
        self.assertEqual(out["items"], [1, 2])

    def test_04_truncated_json_raises_error_without_fabricating(self):
        with self.assertRaises(LLMJsonParseError):
            LLMClient.parse_json_response('{"title": "未閉合的截斷回應', expected_type=dict)

    def test_05_schema_type_mismatch_fails_fast_without_retry(self):
        calls = {"n": 0}

        def fake_gen(**kwargs):
            calls["n"] += 1
            return '["not", "a", "dict"]'

        with patch.object(LLMClient, "generate", side_effect=fake_gen):
            with self.assertRaises(LLMJsonParseError):
                LLMClient.generate_json("prompt", provider="gemini", model="gemini-3.5-flash-lite", expected_type=dict)
        self.assertEqual(calls["n"], 1)

    def test_06_empty_response_raises_parse_error(self):
        with self.assertRaises(LLMJsonParseError):
            LLMClient.parse_json_response("   ", expected_type=dict)

    def test_07_primary_format_error_repairs_on_bounded_retry(self):
        calls = {"n": 0}

        def fake_gen(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return '{"truncated": '
            return '{"narrative_markdown": "修復成功", "concepts": []}'

        with patch.object(LLMClient, "generate", side_effect=fake_gen):
            out = LLMClient.generate_json(
                "Stage B prompt",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                expected_type=dict,
                response_json_mode=True,
            )
        self.assertEqual(calls["n"], 2)
        self.assertEqual(out["narrative_markdown"], "修復成功")

    def test_08_and_09_repair_failure_switches_to_fallback_preserving_images(self):
        seen = []

        def fake_gen(**kwargs):
            seen.append((kwargs.get("model"), len(kwargs.get("images") or []), kwargs.get("response_json_mode"), kwargs.get("max_tokens")))
            if kwargs.get("model") == "gemini-3.5-flash-lite":
                return '{"broken": '
            return '{"narrative_markdown": "備援模型成功", "concepts": []}'

        fake_imgs = [{"mime_type": "image/png", "data": "iVBORw0KGgo=", "label": "page_2"}]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaTestKeyJsonFb123456"}, clear=False), \
             patch.object(LLMClient, "generate", side_effect=fake_gen):
            out = LLMClient.generate_json(
                "Stage B prompt",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                expected_type=dict,
                images=fake_imgs,
                response_json_mode=True,
                max_tokens=2048,
            )
        self.assertEqual(out["narrative_markdown"], "備援模型成功")
        self.assertEqual(seen, [
            ("gemini-3.5-flash-lite", 1, True, 2048),
            ("gemini-3.5-flash-lite", 1, True, 2048),
            ("gemini-3.8-flash", 1, True, 6144),
        ])

    def test_10_literal_newline_inside_json_string_parsed_cleanly(self):
        raw = '{"narrative_markdown": "第一行說明\n第二行公式：P(A|B) = P(A∩B)/P(B)", "concepts": []}'
        out = LLMClient.parse_json_response(raw, expected_type=dict)
        self.assertIn("第二行公式", out["narrative_markdown"])

    def test_11_max_tokens_truncation_bumps_retry_and_fallback_budget(self):
        from src.data.llm_client import _set_last_usage

        seen = []

        def fake_gen(**kwargs):
            seen.append((kwargs.get("model"), kwargs.get("max_tokens"), len(kwargs.get("images") or [])))
            _set_last_usage({
                "provider": "gemini",
                "model": kwargs.get("model"),
                "usage_available": True,
                "candidates_token_count": kwargs.get("max_tokens"),
                "finish_reason": "MAX_TOKENS" if kwargs.get("model") == "gemini-3.5-flash-lite" else "STOP",
            })
            if kwargs.get("model") == "gemini-3.5-flash-lite":
                return '{"narrative_markdown": "被截斷的長文...'
            return '{"narrative_markdown": "完整輸出", "concepts": []}'

        fake_imgs = [{"mime_type": "image/png", "data": "iVBORw0KGgo=", "label": "page_2"}]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaTestKeyTrunc123456"}, clear=False), \
             patch.object(LLMClient, "generate", side_effect=fake_gen):
            out = LLMClient.generate_json(
                "Stage B Unit 2",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                expected_type=dict,
                images=fake_imgs,
                response_json_mode=True,
                max_tokens=4096,
            )
        self.assertEqual(out["narrative_markdown"], "完整輸出")
        self.assertEqual(seen, [
            ("gemini-3.5-flash-lite", 4096, 1),
            ("gemini-3.5-flash-lite", 8192, 1),
            ("gemini-3.8-flash", 8192, 1),
        ])


if __name__ == "__main__":
    unittest.main()
