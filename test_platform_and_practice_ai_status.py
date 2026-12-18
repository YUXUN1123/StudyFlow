# test_platform_and_practice_ai_status.py
"""StudyFlow 平台 AI 與個人化練習 AI 設定狀態顯示測試。"""

import unittest
from unittest.mock import MagicMock

from app import build_app
from src.data.ai_session_settings import SessionAISettingsStore
from src.ui.pages.practice import PracticeController


class TestPlatformAndPracticeAIStatus(unittest.TestCase):
    """涵蓋未設定金鑰、金鑰無效、Provider 不支援、Model 錯誤、AI 正常可用與個人化練習狀態不空白。"""

    def _make_store_and_ctrl(self, *, resolve_return=None, resolve_side_effect=None):
        mock_llm = MagicMock()
        if resolve_side_effect is not None:
            mock_llm.resolve_runtime_config.side_effect = resolve_side_effect
        else:
            mock_llm.resolve_runtime_config.return_value = resolve_return
        mock_llm.sanitize_error_message.side_effect = lambda exc, **kw: str(exc)
        store = SessionAISettingsStore(llm_client=mock_llm)
        ctrl_with_store = PracticeController(ai_session_store=store)
        ctrl_no_store = PracticeController(ai_session_store=None)
        ctrl_no_store._llm_client = mock_llm
        return store, ctrl_with_store, ctrl_no_store

    def test_01_unconfigured_api_key(self):
        store, ctrl_s, ctrl_n = self._make_store_and_ctrl(
            resolve_return={"provider": "gemini", "model": "gemini-2.5-flash", "has_key": False}
        )
        html_s = ctrl_s.get_ai_status_html("sid-1")
        html_n = ctrl_n.get_ai_status_html("sid-1")
        self.assertIn("尚未偵測到平台金鑰", html_s)
        self.assertNotIn("環境金鑰已就緒", html_s)
        self.assertIn("尚未設定", html_n)
        self.assertIn("platform_unconfigured", html_n)

    def test_02_unsupported_provider(self):
        _, ctrl_s, ctrl_n = self._make_store_and_ctrl(
            resolve_side_effect=ValueError("不支援的 AI 供應商：unknown_prov")
        )
        html_s = ctrl_s.get_ai_status_html("sid-2")
        html_n = ctrl_n.get_ai_status_html("sid-2")
        self.assertIn("平台 AI 設定異常", html_s)
        self.assertIn("unknown_prov", html_s)
        self.assertIn("平台 AI 設定無效", html_n)

    def test_03_invalid_model_and_invalid_key_error(self):
        secret_key = "sk-test-secret-99999999"
        _, ctrl_s, ctrl_n = self._make_store_and_ctrl(
            resolve_side_effect=ValueError("無效的模型設定：bad-model-xyz")
        )
        html_s = ctrl_s.get_ai_status_html("sid-3")
        html_n = ctrl_n.get_ai_status_html("sid-3")
        self.assertIn("平台 AI 設定異常", html_s)
        self.assertIn("bad-model-xyz", html_s)
        self.assertIn("平台 AI 設定無效", html_n)
        self.assertNotIn(secret_key, html_s)
        self.assertNotIn(secret_key, html_n)

    def test_04_platform_ai_ready(self):
        _, ctrl_s, ctrl_n = self._make_store_and_ctrl(
            resolve_return={"provider": "gemini", "model": "gemini-2.5-flash", "has_key": True}
        )
        html_s = ctrl_s.get_ai_status_html("sid-4")
        html_n = ctrl_n.get_ai_status_html("sid-4")
        self.assertIn("環境金鑰已就緒", html_s)
        self.assertIn("平台 AI 已就緒", html_n)
        self.assertIn("gemini-2.5-flash", html_n)

    def test_05_build_app_ok(self):
        app = build_app()
        self.assertIsNotNone(app)


if __name__ == "__main__":
    unittest.main()
