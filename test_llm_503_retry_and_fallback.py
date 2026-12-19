"""StudyFlow P0：雲端 AI HTTP 503／429 重試與模型備援機制測試。"""

import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from src.data.llm_client import GeminiProvider, LLMClient


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _make_http_error(code: int, headers: dict = None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://example.invalid/v1",
        code=code,
        msg=f"HTTP {code}",
        hdrs=headers or {},
        fp=io.BytesIO(b"{}"),
    )


class TestLLM503RetryAndFallback(unittest.TestCase):
    def test_01_http_503_first_fail_then_retry_succeeds(self):
        calls = {"n": 0}

        def fake_urlopen(req, timeout=20):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _make_http_error(503)
            return _FakeHTTPResponse({"ok": True})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep") as mock_sleep:
            out = GeminiProvider._post_json(
                "https://example.invalid/v1",
                payload={"a": 1},
                headers={},
                max_retries=2,
                retry_backoff_base=0.1,
            )
        self.assertEqual(out, {"ok": True})
        self.assertEqual(calls["n"], 2)
        self.assertEqual(mock_sleep.call_count, 1)

    def test_02_http_503_retries_exhausted(self):
        calls = {"n": 0}

        def fake_urlopen(req, timeout=20):
            calls["n"] += 1
            raise _make_http_error(503)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                GeminiProvider._post_json(
                    "https://example.invalid/v1",
                    payload={"a": 1},
                    headers={},
                    max_retries=2,
                    retry_backoff_base=0.1,
                )
        self.assertEqual(calls["n"], 3)
        self.assertIn("503", str(ctx.exception))

    def test_03_http_429_respects_retry_after(self):
        calls = {"n": 0}

        def fake_urlopen(req, timeout=20):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _make_http_error(429, headers={"Retry-After": "2"})
            return _FakeHTTPResponse({"ok": True})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep") as mock_sleep:
            out = GeminiProvider._post_json(
                "https://example.invalid/v1",
                payload={"a": 1},
                headers={},
                max_retries=2,
                retry_backoff_base=0.1,
            )
        self.assertEqual(out, {"ok": True})
        self.assertEqual(calls["n"], 2)
        mock_sleep.assert_called_once_with(2.0)

    def test_04_primary_503_switches_to_fallback_preserving_images_and_json_mode(self):
        seen_calls = []

        def fake_generate(**kwargs):
            seen_calls.append((kwargs["model"], len(kwargs.get("images") or []), kwargs.get("response_json_mode")))
            if kwargs["model"] == "gemini-3.5-flash-lite":
                raise RuntimeError("gemini 服務暫時無法服務 (HTTP 503)")
            return '{"ok": true}'

        fake_img = [{"mime_type": "image/png", "data": "iVBORw0KGgo=", "label": "p1"}]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaSecretTestKey1234567890", "STUDYFLOW_PLATFORM_FALLBACK_MODELS": "gemini:gemini-3.8-flash"}), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            out = LLMClient.generate(
                "整理教材",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                images=fake_img,
                response_json_mode=True,
            )
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(seen_calls, [
            ("gemini-3.5-flash-lite", 1, True),
            ("gemini-3.8-flash", 1, True),
        ])

    def test_05_no_fallback_available_and_no_secret_leak(self):
        secret = "AIzaVerySecretKey999988887777"

        def fake_generate(**kwargs):
            raise RuntimeError(f"gemini 服務暫時無法服務 (HTTP 503) key={secret}")

        with patch.dict(os.environ, {"GEMINI_API_KEY": secret, "STUDYFLOW_PLATFORM_FALLBACK_MODELS": "openai:gpt-6-luna"}, clear=False), \
             patch.object(LLMClient, "get_api_key", side_effect=lambda provider="gemini": secret if provider == "gemini" else ""), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            with self.assertLogs("src.data.llm_client", level="WARNING") as logs:
                with self.assertRaises(RuntimeError):
                    LLMClient.generate("hello", provider="gemini", model="gemini-3.5-flash-lite")
            joined_logs = "\n".join(logs.output)
            self.assertNotIn(secret, joined_logs)
            self.assertIn("no configured fallback available", joined_logs)

    def test_06_non_transient_401_does_not_retry_or_fallback(self):
        calls = {"n": 0}

        def fake_generate(**kwargs):
            calls["n"] += 1
            raise RuntimeError("gemini 金鑰無效或權限不足 (HTTP 401)")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaTestKey000011112222", "STUDYFLOW_PLATFORM_FALLBACK_MODELS": "gemini:gemini-3.8-flash"}), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            with self.assertRaises(RuntimeError):
                LLMClient.generate("hello", provider="gemini", model="gemini-3.5-flash-lite")
        self.assertEqual(calls["n"], 1)

    def test_07_stage_b_call_llm_json_triggers_fallback_with_images_intact(self):
        from src.data.material_knowledge_service import MaterialKnowledgeService

        seen = []

        def fake_generate(**kwargs):
            seen.append((
                kwargs["model"],
                len(kwargs.get("images") or []),
                kwargs.get("response_json_mode"),
                kwargs.get("max_tokens"),
                kwargs.get("timeout"),
            ))
            if kwargs["model"] == "gemini-3.5-flash-lite":
                raise RuntimeError("gemini 服務暫時無法使用 (HTTP 503)")
            return '{"narrative_markdown": "ok", "concepts": []}'

        svc = MaterialKnowledgeService(llm_client=LLMClient)
        fake_imgs = [{"mime_type": "image/png", "data": "iVBORw0KGgo=", "label": "page_2"}]
        cap = {"supports_json_mode": True, "max_output_tokens": 2048, "default_timeout": 60}

        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaTestKeyStageB123456"}, clear=False), \
             patch.object(GeminiProvider, "generate", side_effect=fake_generate):
            parsed = svc._call_llm_json(
                "Stage B prompt",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                api_key=None,
                capability=cap,
                images=fake_imgs,
            )

        self.assertEqual(parsed, {"narrative_markdown": "ok", "concepts": []})
        self.assertEqual(seen, [
            ("gemini-3.5-flash-lite", 1, True, 2048, 60),
            ("gemini-3.8-flash", 1, True, 2048, 60),
        ])

        # 當主要與備援皆 503 時，明確回報兩者皆暫時無法完成
        def fake_both_503(**kwargs):
            raise RuntimeError("gemini 服務暫時無法使用 (HTTP 503)")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaTestKeyStageB123456"}, clear=False), \
             patch.object(GeminiProvider, "generate", side_effect=fake_both_503):
            with self.assertRaises(RuntimeError) as ctx:
                svc._call_llm_json(
                    "Stage B prompt",
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    api_key=None,
                    capability=cap,
                    images=fake_imgs,
                )
        self.assertIn("gemini/gemini-3.5-flash-lite", str(ctx.exception))
        self.assertIn("gemini/gemini-3.8-flash", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
