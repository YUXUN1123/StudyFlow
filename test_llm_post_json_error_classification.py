"""單元測試：BaseLLMProvider._post_json() 例外分類與零機密洩漏保護。"""

import io
import json
import ssl
import unittest
import urllib.error
from unittest.mock import patch

from src.data.llm_client import GeminiProvider


class _FakeResp:
    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self._body


class TestLLMPostJsonErrorClassification(unittest.TestCase):
    def test_timeout_error_message_and_no_secret_leak(self):
        secret = "AIzaSyFAKE_SECRET_KEY_123456"
        with patch("urllib.request.urlopen", side_effect=TimeoutError(f"timed out with {secret}")):
            with self.assertRaises(RuntimeError) as ctx:
                GeminiProvider._post_json(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
                    payload={"contents": []},
                    headers={"x-goog-api-key": secret},
                    timeout=30,
                )
        msg = str(ctx.exception)
        self.assertIn("gemini 請求逾時", msg)
        self.assertIn("30", msg)
        self.assertNotIn(secret, msg)

    def test_json_decode_error_message_and_no_secret_leak(self):
        secret = "AIzaSyFAKE_SECRET_KEY_999999"
        with patch("urllib.request.urlopen", return_value=_FakeResp(b"<html>not json</html>")):
            with self.assertRaises(RuntimeError) as ctx:
                GeminiProvider._post_json(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
                    payload={"contents": []},
                    headers={"x-goog-api-key": secret},
                    timeout=20,
                )
        msg = str(ctx.exception)
        self.assertIn("gemini 回應非合法 JSON 格式", msg)
        self.assertNotIn(secret, msg)

    def test_generic_exception_preserves_safe_type_name_only(self):
        secret = "AIzaSyFAKE_SECRET_KEY_888888"
        with patch("urllib.request.urlopen", side_effect=ssl.SSLError(f"bad cert {secret}")):
            with self.assertRaises(RuntimeError) as ctx:
                GeminiProvider._post_json(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
                    payload={"contents": []},
                    headers={"x-goog-api-key": secret},
                    timeout=20,
                )
        msg = str(ctx.exception)
        self.assertEqual(msg, "gemini 回應處理異常 (SSLError)")
        self.assertNotIn(secret, msg)

    def test_http_error_and_url_error_preserved(self):
        http_err = urllib.error.HTTPError(
            url="https://example.com",
            code=404,
            msg="Not Found",
            hdrs={},
            fp=io.BytesIO(b"{}"),
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(RuntimeError) as ctx:
                GeminiProvider._post_json("https://example.com", payload={}, headers={}, max_retries=0)
        self.assertIn("HTTP 404", str(ctx.exception))

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("dns failed")):
            with self.assertRaises(RuntimeError) as ctx2:
                GeminiProvider._post_json("https://example.com", payload={}, headers={}, max_retries=0)
        self.assertIn("gemini 網路連線失敗", str(ctx2.exception))


if __name__ == "__main__":
    unittest.main()
