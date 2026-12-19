"""StudyFlow Gemini 多 API Key 自動備援機制單元測試。"""

import os
import unittest
from unittest.mock import patch

from src.data.llm_client import GeminiProvider, LLMClient


PRIMARY_KEY = "AIzaPrimaryFakeKey111122223333"
FALLBACK_KEY = "AQ.Ab8RN6FallbackFakeKey444455556666"


class TestLLMMultiKeyFallback(unittest.TestCase):
    def test_01_primary_key_succeeds_does_not_call_fallback_key(self):
        seen_keys = []

        def fake_generate(**kwargs):
            seen_keys.append(kwargs["api_key"])
            return "OK"

        with patch.dict(os.environ, {"GEMINI_API_KEY": PRIMARY_KEY, "GEMINI_API_KEY_FALLBACK": FALLBACK_KEY}, clear=False), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            out = LLMClient.generate("hi", provider="gemini", model="gemini-3.5-flash-lite")
        self.assertEqual(out, "OK")
        self.assertEqual(seen_keys, [PRIMARY_KEY])

    def test_02_primary_503_switches_to_fallback_key_same_model(self):
        seen = []

        def fake_generate(**kwargs):
            seen.append((kwargs["api_key"], kwargs["model"], len(kwargs.get("images") or []), kwargs.get("response_json_mode")))
            if kwargs["api_key"] == PRIMARY_KEY:
                raise RuntimeError("gemini 服務暫時無法使用 (HTTP 503)")
            return '{"ok": true}'

        fake_img = [{"mime_type": "image/png", "data": "iVBORw0KGgo=", "label": "p1"}]
        with patch.dict(os.environ, {"GEMINI_API_KEY": PRIMARY_KEY, "GEMINI_API_KEY_FALLBACK": FALLBACK_KEY}, clear=False), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            out = LLMClient.generate(
                "hi",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                images=fake_img,
                response_json_mode=True,
            )
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(seen, [
            (PRIMARY_KEY, "gemini-3.5-flash-lite", 1, True),
            (FALLBACK_KEY, "gemini-3.5-flash-lite", 1, True),
        ])

    def test_03_primary_429_switches_to_fallback_key(self):
        seen = []

        def fake_generate(**kwargs):
            seen.append((kwargs["api_key"], kwargs["model"]))
            if kwargs["api_key"] == PRIMARY_KEY:
                raise RuntimeError("gemini API 額度不足或請求過於頻繁 (HTTP 429)")
            return "OK_429_FALLBACK"

        with patch.dict(os.environ, {"GEMINI_API_KEY": PRIMARY_KEY, "GEMINI_API_KEY_FALLBACK": FALLBACK_KEY}, clear=False), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            out = LLMClient.generate("hi", provider="gemini", model="gemini-3.5-flash-lite")
        self.assertEqual(out, "OK_429_FALLBACK")
        self.assertEqual(seen, [
            (PRIMARY_KEY, "gemini-3.5-flash-lite"),
            (FALLBACK_KEY, "gemini-3.5-flash-lite"),
        ])

    def test_04_primary_401_does_not_blindly_switch(self):
        seen = []

        def fake_generate(**kwargs):
            seen.append(kwargs["api_key"])
            raise RuntimeError("gemini 金鑰無效或權限不足 (HTTP 401)")

        with patch.dict(os.environ, {"GEMINI_API_KEY": PRIMARY_KEY, "GEMINI_API_KEY_FALLBACK": FALLBACK_KEY}, clear=False), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            with self.assertRaises(RuntimeError):
                LLMClient.generate("hi", provider="gemini", model="gemini-3.5-flash-lite")
        self.assertEqual(seen, [PRIMARY_KEY])

    def test_05_fallback_key_also_fails_then_falls_back_to_secondary_model(self):
        seen = []

        def fake_generate(**kwargs):
            seen.append((kwargs["api_key"], kwargs["model"]))
            if kwargs["model"] == "gemini-3.5-flash-lite":
                raise RuntimeError("gemini 服務暫時無法使用 (HTTP 503)")
            return "OK_SECONDARY_MODEL"

        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": PRIMARY_KEY,
                "GEMINI_API_KEY_FALLBACK": FALLBACK_KEY,
                "STUDYFLOW_PLATFORM_FALLBACK_MODELS": "gemini:gemini-3.8-flash",
            },
            clear=False,
        ), patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            out = LLMClient.generate("hi", provider="gemini", model="gemini-3.5-flash-lite")
        self.assertEqual(out, "OK_SECONDARY_MODEL")
        self.assertEqual(seen, [
            (PRIMARY_KEY, "gemini-3.5-flash-lite"),
            (FALLBACK_KEY, "gemini-3.5-flash-lite"),
            (PRIMARY_KEY, "gemini-3.8-flash"),
        ])

    def test_06_no_fallback_key_or_identical_key_keeps_single_key_behavior(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": PRIMARY_KEY, "GEMINI_API_KEY_FALLBACK": ""}, clear=False):
            self.assertEqual(LLMClient.get_fallback_api_keys("gemini"), [])
        with patch.dict(os.environ, {"GEMINI_API_KEY": PRIMARY_KEY, "GEMINI_API_KEY_FALLBACK": PRIMARY_KEY}, clear=False):
            self.assertEqual(LLMClient.get_fallback_api_keys("gemini"), [])

    def test_07_keys_never_leak_in_logs_or_error_messages(self):
        def fake_generate(**kwargs):
            raise RuntimeError(f"gemini 服務暫時無法使用 (HTTP 503) p={PRIMARY_KEY} f={FALLBACK_KEY}")

        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": PRIMARY_KEY,
                "GEMINI_API_KEY_FALLBACK": FALLBACK_KEY,
                "STUDYFLOW_PLATFORM_FALLBACK_MODELS": "openai:gpt-6-luna",
            },
            clear=False,
        ), patch.object(LLMClient, "get_api_key", side_effect=lambda provider="gemini": PRIMARY_KEY if provider == "gemini" else ""), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            with self.assertLogs("src.data.llm_client", level="WARNING") as logs:
                with self.assertRaises(RuntimeError) as ctx:
                    LLMClient.generate("hi", provider="gemini", model="gemini-3.5-flash-lite")
            all_text = "\n".join(logs.output) + "\n" + str(ctx.exception)
            self.assertNotIn(PRIMARY_KEY, all_text)
            self.assertNotIn(FALLBACK_KEY, all_text)
            self.assertIn("key_slot=fallback_1", all_text)


if __name__ == "__main__":
    unittest.main()
