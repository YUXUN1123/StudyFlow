import unittest
from unittest.mock import patch

from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.study_note_models import build_study_note_bundle
from src.data.learning_document_renderer import render_study_note_document_html


class _DummyHttpError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class TestMKPErrorTracking(unittest.TestCase):
    def test_01_safe_error_summary_401_429_timeout_unknown_and_no_secret_leak(self):
        secret = "AIzaSySecretTestKey12345"

        # 1. HTTP 401
        err_401 = _DummyHttpError(f"401 Unauthorized for key={secret} Bearer {secret}", 401)
        s401 = MaterialKnowledgeService._build_safe_error_summary(
            err_401, stage="Stage A", provider="gemini", model="gemini-3.5-flash-lite", secret_key=secret
        )
        self.assertEqual(s401["exception_type"], "_DummyHttpError")
        self.assertEqual(s401["http_status"], 401)
        self.assertEqual(s401["provider"], "gemini")
        self.assertEqual(s401["model"], "gemini-3.5-flash-lite")
        self.assertEqual(s401["stage"], "Stage A")
        self.assertNotIn(secret, s401["summary"])

        # 2. HTTP 429
        err_429 = _DummyHttpError("Resource exhausted (429): quota exceeded", 429)
        s429 = MaterialKnowledgeService._build_safe_error_summary(
            err_429, stage="Stage B", provider="gemini", model="gemini-3.5-flash-lite", secret_key=secret
        )
        self.assertEqual(s429["http_status"], 429)
        self.assertEqual(s429["stage"], "Stage B")
        self.assertNotIn(secret, s429["summary"])

        # 3. Timeout
        err_to = TimeoutError(f"Read timed out while calling API with {secret}")
        sto = MaterialKnowledgeService._build_safe_error_summary(
            err_to, stage="Stage A", provider="openai", model="gpt-4.1", secret_key=secret
        )
        self.assertEqual(sto["exception_type"], "TimeoutError")
        self.assertIsNone(sto["http_status"])
        self.assertNotIn(secret, sto["summary"])

        # 4. 一般未知例外
        err_unk = RuntimeError(f"Unexpected failure using {secret}")
        sunk = MaterialKnowledgeService._build_safe_error_summary(
            err_unk, stage="Stage C", provider="anthropic", model="claude-sonnet", secret_key=secret
        )
        self.assertEqual(sunk["exception_type"], "RuntimeError")
        self.assertIsNone(sunk["http_status"])
        self.assertEqual(sunk["stage"], "Stage C")
        self.assertNotIn(secret, sunk["summary"])

    def test_02_fallback_reason_and_ui_rendering_without_leaking_key(self):
        bundle = build_study_note_bundle(
            {
                "note_id": "note-test-err01",
                "owner_user_id": "u1",
                "subject_name": "資訊安全",
                "material_ids": ["mat-1"],
                "title": "SQL Injection 測試",
                "generation_mode": "local_rule_fallback",
                "generation_status": "local_fallback_api_error",
                "fallback_reason": "[Stage A] gemini/gemini-3.5-flash-lite（HTTP 429）：請求過於頻繁或額度已滿",
            },
            structured_content={},
        )
        self.assertEqual(
            bundle["note"]["fallback_reason"],
            "[Stage A] gemini/gemini-3.5-flash-lite（HTTP 429）：請求過於頻繁或額度已滿",
        )
        html = render_study_note_document_html(bundle, for_pdf=True)
        self.assertIn("HTTP 429", html)

        # 無詳細錯誤時顯示「無法取得詳細錯誤」
        bundle_empty = build_study_note_bundle(
            {
                "note_id": "note-test-err02",
                "owner_user_id": "u1",
                "subject_name": "資訊安全",
                "material_ids": ["mat-1"],
                "title": "SQL Injection 測試",
                "generation_mode": "local_rule_fallback",
                "generation_status": "local_fallback_api_error",
            },
            structured_content={},
        )
        html_empty = render_study_note_document_html(bundle_empty, for_pdf=True)
        self.assertIn("無法取得詳細錯誤", html_empty)


if __name__ == "__main__":
    unittest.main()
