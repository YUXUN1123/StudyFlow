# test_ai_settings_and_p0_security.py
"""StudyFlow API Key／AI 服務設定升級：P0 安全修正與集中式共用設定完整測試。

涵蓋項目（全離線、零真實雲端請求、不碰觸正式 data/）：
1. P0-1：個人 AI 測試連線嚴格隔離（留空絕不讀取平台環境金鑰，平台測試絕不讀取個人金鑰）。
2. P0-2：Gemini API Key 改由 HTTP Header x-goog-api-key 傳遞，URL 不含金鑰且錯誤訊息絕不洩漏金鑰。
3. P0-3：Gemini / OpenAI / Anthropic 模型清單與能力表同步，不含已退役預設模型，保留自訂模型相容。
4. P0-4：標準函式庫 .env 載入不覆寫既有系統環境變數，.env.example 僅含空白範本且 .gitignore 忽略 .env。
5. Phase 2：SessionAISettingsStore 工作階段隔離、換供應商自動清舊 Key、絕不回顯明文 Key、集中設定頁可正常建立。
6. 跨頁共用：AI 助教、StudyNote、章節複習、個人化練習、錯題待複核重批、教師風格分析六大核心功能共用單一設定並安全還原。
"""

import io
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

import gradio as gr

from src.config import BASE_DIR, load_local_env
from src.data.ai_session_settings import SessionAISettingsStore, mask_api_key_hint
from src.data.llm_client import (
    AnthropicProvider,
    GeminiProvider,
    LLMClient,
    OpenAIProvider,
    RECOMMENDED_ACTIVE_MODELS,
)
from src.ui.pages.ai_assistant import AIAssistantController
from src.ui.pages.chapter_review_panel import ChapterReviewUIController
from src.ui.pages.mistakes import MistakesController
from src.ui.pages.practice import PracticeController
from src.ui.pages.settings import AISettingsUIController, render_settings_page
from src.ui.pages.study_notes_panel import StudyNotesUIController
from src.ui.pages.teacher_style_panel import TeacherStyleUIController


class _FakeHTTPResp:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestP0SecurityAndModels(unittest.TestCase):
    """P0-1 ~ P0-4 安全與可靠性修正測試"""

    def test_p0_1_personal_test_connection_never_falls_back_to_platform_env_key(self):
        env = {
            "GEMINI_API_KEY": "AIzaSyPlatformSecretKey1234567890",
            "OPENAI_API_KEY": "sk-platform-secret-1234567890abcdef",
            "ANTHROPIC_API_KEY": "sk-ant-platform-secret-1234567890",
            "STUDYFLOW_PLATFORM_PROVIDER": "gemini",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("urllib.request.urlopen") as mock_open:
                for prov in ("gemini", "openai", "anthropic"):
                    res = LLMClient.test_connection(
                        provider=prov,
                        api_key="",
                        model=None,
                        ai_source="personal",
                    )
                    self.assertFalse(res["ok"], f"{prov} 個人測試留空必須回傳失敗")
                    self.assertIn("未提供個人", res["message"])
                    self.assertNotIn("AIzaSyPlatform", res["message"])
                    self.assertNotIn("sk-platform", res["message"])
                mock_open.assert_not_called()

    def test_p0_1_platform_test_connection_strictly_ignores_personal_key(self):
        with patch.dict(os.environ, {"STUDYFLOW_PLATFORM_PROVIDER": "gemini"}, clear=True):
            with patch("urllib.request.urlopen") as mock_open:
                res = LLMClient.test_connection(
                    provider="openai",
                    api_key="sk-personal-should-be-ignored-12345",
                    model="gpt-6-luna",
                    ai_source="platform",
                )
                self.assertFalse(res["ok"])
                self.assertEqual(res["provider"], "gemini")
                self.assertNotIn("sk-personal", res["message"])
                mock_open.assert_not_called()

    def test_p0_1_ai_assistant_handle_test_connection_uses_personal_isolation(self):
        env = {"OPENAI_API_KEY": "sk-platform-openai-must-not-be-used-999"}
        ctrl = AIAssistantController(conversation_service=MagicMock())
        with patch.dict(os.environ, env, clear=True):
            with patch("urllib.request.urlopen") as mock_open:
                notice = ctrl.handle_test_connection("openai", "gpt-6-luna", "")
                self.assertIn("未提供個人", notice)
                self.assertNotIn("sk-platform", notice)
                mock_open.assert_not_called()

    def test_p0_2_gemini_sends_key_in_header_not_query_string_and_redacts_errors(self):
        secret = "AIzaSySuperSecretGeminiKey987654321"
        captured_reqs = []

        def _fake_urlopen(req, timeout=30):
            captured_reqs.append(req)
            return _FakeHTTPResp(
                {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}
            )

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            text = GeminiProvider.generate(
                prompt="hello",
                api_key=secret,
                model="gemini-3.8-flash",
            )

        self.assertEqual(text, "OK")
        self.assertEqual(len(captured_reqs), 1)
        req = captured_reqs[0]
        self.assertNotIn("key=", req.full_url)
        self.assertNotIn(secret, req.full_url)
        self.assertEqual(req.get_header("X-goog-api-key"), secret)

        # 模擬 HTTP 錯誤回應中夾帶 header / key，test_connection 與 _post_json 必須完全脫敏
        err_body = f"x-goog-api-key: {secret} invalid ?key={secret}".encode("utf-8")
        http_err = urllib.error.HTTPError(
            url="https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
            code=403,
            msg="Forbidden",
            hdrs={},
            fp=io.BytesIO(err_body),
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            err_res = LLMClient.test_connection(
                provider="gemini",
                api_key=secret,
                model="gemini-3.8-flash",
                ai_source="personal",
            )
        self.assertFalse(err_res["ok"])
        self.assertNotIn(secret, err_res["message"])

        sanitized = LLMClient.sanitize_error_message(
            f"Request failed with x-goog-api-key={secret} and Bearer sk-proj-abc1234567890"
        )
        self.assertNotIn(secret, sanitized)
        self.assertNotIn("sk-proj-abc1234567890", sanitized)

    def test_p0_3_model_lists_synced_with_official_active_models(self):
        deprecated_prefixes = ("gpt-4o", "gpt-4.1", "gemini-1.5", "gemini-2.0", "gemini-2.5", "claude-3-5")
        for prov_name, cls in (
            ("gemini", GeminiProvider),
            ("openai", OpenAIProvider),
            ("anthropic", AnthropicProvider),
        ):
            self.assertIn(cls.DEFAULT_MODEL, cls.AVAILABLE_MODELS)
            self.assertGreaterEqual(len(cls.AVAILABLE_MODELS), 2)
            for m in cls.AVAILABLE_MODELS:
                for bad in deprecated_prefixes:
                    self.assertFalse(
                        m.startswith(bad),
                        f"{prov_name} 預設清單不應再包含舊模型 {m}",
                    )
                cap = LLMClient.get_model_capability(prov_name, m)
                self.assertTrue(cap["is_known_model"], f"{prov_name}/{m} 應為已知模型")
                self.assertFalse(cap["is_deprecated"], f"{prov_name}/{m} 不應為已退役模型")
                self.assertTrue(cap["is_recommended"], f"{prov_name}/{m} 應標示推薦")
                self.assertIn(m, RECOMMENDED_ACTIVE_MODELS[prov_name])

        # 向後相容：使用者仍可驗證合法自訂模型字串
        self.assertEqual(LLMClient.validate_model_name("gpt-4o-mini"), "gpt-4o-mini")
        self.assertEqual(LLMClient.validate_model_name("gemini-3.8-flash"), "gemini-3.8-flash")

    def test_p0_4_load_local_env_does_not_overwrite_existing_os_env_and_example_is_safe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = os.path.join(tmpdir, ".env")
            with open(env_file, "w", encoding="utf-8") as f:
                f.write(
                    "# StudyFlow test env\n"
                    "STUDYFLOW_PLATFORM_PROVIDER=gemini\n"
                    'GEMINI_API_KEY="AIzaFromDotEnvValue1234567890"\n'
                    "export OPENAI_API_KEY='sk-from-dotenv-1234567890'\n"
                    "EMPTY_VAL=\n"
                )

            with patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "AIzaFromSystemEnvKeepMe999999"},
                clear=True,
            ):
                loaded = load_local_env(env_file)
                self.assertTrue(loaded["loaded"])
                self.assertEqual(loaded["keys_applied"], 2)
                self.assertEqual(os.environ["GEMINI_API_KEY"], "AIzaFromSystemEnvKeepMe999999")
                self.assertEqual(os.environ["STUDYFLOW_PLATFORM_PROVIDER"], "gemini")
                self.assertEqual(os.environ["OPENAI_API_KEY"], "sk-from-dotenv-1234567890")
                self.assertNotIn("EMPTY_VAL", os.environ)

        # 驗證專案根目錄 .env.example 存在且無任何明文金鑰值
        example_path = os.path.join(BASE_DIR, ".env.example")
        self.assertTrue(os.path.isfile(example_path), ".env.example 必須存在")
        with open(example_path, "r", encoding="utf-8") as f:
            example_content = f.read()
        for key_name in (
            "STUDYFLOW_PLATFORM_PROVIDER",
            "STUDYFLOW_PLATFORM_MODEL",
            "GEMINI_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
        ):
            self.assertIn(f"{key_name}=", example_content)
        for line in example_content.splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip().endswith("_API_KEY"):
                self.assertEqual(v.strip(), "", f".env.example 中的 {k} 必須留空")

        gitignore_path = os.path.join(BASE_DIR, ".gitignore")
        with open(gitignore_path, "r", encoding="utf-8") as f:
            gitignore_lines = [ln.strip() for ln in f.readlines()]
        self.assertIn(".env", gitignore_lines)


class TestCentralizedSessionSettingsAndCrossPageSharing(unittest.TestCase):
    """Phase 2 集中式工作階段 AI 設定與六大核心功能跨頁共用測試"""

    def test_session_isolation_provider_switch_and_never_echo_plaintext_key(self):
        store = SessionAISettingsStore()
        sid_a = store.new_session_id()
        sid_b = store.new_session_id()
        secret_openai = "sk-proj-secret-openai-key-ABCD9876"

        # Session A 設定個人 OpenAI Key
        st_a = store.update_settings(
            sid_a,
            ai_source="personal",
            provider="openai",
            model="gpt-6.1-terra",
            personal_key=secret_openai,
        )
        self.assertEqual(st_a["ai_source"], "personal")
        self.assertEqual(st_a["provider"], "openai")
        self.assertEqual(st_a["model"], "gpt-6.1-terra")
        self.assertTrue(st_a["has_personal_key"])
        self.assertEqual(st_a["personal_key_hint"], mask_api_key_hint(secret_openai))
        self.assertNotIn(secret_openai, json.dumps(st_a, ensure_ascii=False))

        # Session B 完全隔離，仍為預設平台模式且無個人 Key
        st_b = store.get_public_status(sid_b)
        self.assertEqual(st_b["ai_source"], "platform")
        self.assertFalse(st_b["has_personal_key"])
        params_b = store.resolve_call_params(sid_b)
        self.assertEqual(params_b["ai_source"], "platform")
        self.assertIsNone(params_b["personal_key"])

        # Session A 更換供應商至 anthropic 但不給新 Key -> 立即清除舊 OpenAI Key
        st_a2 = store.update_settings(
            sid_a,
            ai_source="personal",
            provider="anthropic",
            model="claude-sonnet-5-5",
            personal_key="",
        )
        self.assertFalse(st_a2["has_personal_key"])
        params_a2 = store.resolve_call_params(sid_a)
        self.assertEqual(params_a2["provider"], "anthropic")
        self.assertIsNone(params_a2["personal_key"])

        # UI Controller 儲存設定後必須清空密碼輸入框，且任何輸出 HTML 絕不出現明文 Key
        ui_ctrl = AISettingsUIController(session_store=store)
        overview_html, plat_html, pers_html, cleared_key_val, notice_html = ui_ctrl.handle_save_settings(
            sid_a,
            "personal",
            "gemini",
            "gemini-3.8-flash",
            "AIzaSyMyPrivateKeyXYZ7788",
        )
        self.assertEqual(cleared_key_val, "")
        combined_html = overview_html + plat_html + pers_html + notice_html
        self.assertNotIn("AIzaSyMyPrivateKeyXYZ7788", combined_html)
        self.assertIn("****7788", combined_html)

        # 清除個人設定 -> 立即退回平台 AI 並清空記憶體 Key
        overview2, plat2, pers2, src_label, prov_upd, mdl_upd, key_val, notice2 = ui_ctrl.handle_clear_personal(sid_a)
        self.assertIn("平台", src_label)
        self.assertEqual(key_val, "")
        self.assertFalse(store.get_public_status(sid_a)["has_personal_key"])
        self.assertEqual(store.resolve_call_params(sid_a)["ai_source"], "platform")

    def test_cross_page_shared_settings_propagate_across_all_six_core_controllers(self):
        store = SessionAISettingsStore()
        sid = store.new_session_id()
        secret = "sk-ant-shared-session-secret-5566"

        store.update_settings(
            sid,
            ai_source="personal",
            provider="anthropic",
            model="claude-sonnet-5-5",
            personal_key=secret,
        )

        # 1. AI 學習助教
        mock_conv = MagicMock()
        mock_conv.ask_new_question.return_value = {
            "status": "completed",
            "request_id": "req-1",
            "conversation": {"conversation_id": "conv-1", "title": "測試", "status": "active"},
        }
        mock_conv.get_conversation.return_value = {
            "conversation": {"conversation_id": "conv-1", "title": "測試", "status": "active", "message_count": 2},
            "messages": [],
            "sources_by_message": {},
            "requests": {},
        }
        ai_ctrl = AIAssistantController(conversation_service=mock_conv, ai_session_store=store)
        status_bar = ai_ctrl.build_ai_service_status_html(ai_session_id=sid)
        self.assertIn("claude-sonnet-5-5", status_bar)
        self.assertIn("****5566", status_bar)
        self.assertNotIn(secret, status_bar)
        ai_ctrl.handle_submit(
            session_id="s1",
            active_conv_id=None,
            draft_conv_id="conv-1",
            draft_req_id="req-1",
            selected_subject="__UNSPECIFIED__",
            selected_material="__ALL__",
            selected_mode="hybrid_tutor",
            selected_source="platform",
            selected_provider="openai",
            selected_model="gpt-6-luna",
            personal_key="",
            question="什麼是條件機率？",
            ai_session_id=sid,
        )
        kw = mock_conv.ask_new_question.call_args.kwargs
        self.assertEqual(kw["ai_source"], "personal")
        self.assertEqual(kw["provider"], "anthropic")
        self.assertEqual(kw["model"], "claude-sonnet-5-5")
        self.assertEqual(kw["personal_key"], secret)

        # 2. StudyNote / MKP 教材重點整理
        mock_note_svc = MagicMock()
        mock_note_svc.generate_and_save_note.return_value = {
            "note_id": "note-1",
            "bundle": {
                "note": {
                    "note_id": "note-1",
                    "title": "筆記",
                    "subject_name": "統計學",
                    "generation_mode": "cloud_ai",
                }
            },
            "used_cloud_ai": True,
            "generation_mode": "cloud_ai",
            "fallback_reason": "",
            "warnings": [],
        }
        mock_note_svc.list_notes.return_value = []
        mock_note_svc.get_note.return_value = None
        fake_materials = [{"material_id": "mat-1", "subject": "統計學", "title": "機率講義", "file_type": "pdf"}]
        notes_ctrl = StudyNotesUIController(
            study_note_service=mock_note_svc,
            materials_loader=lambda: fake_materials,
            ai_session_store=store,
        )
        notes_status = notes_ctrl.render_shared_ai_banner_html(sid)
        self.assertIn("claude-sonnet-5-5", notes_status)
        self.assertNotIn(secret, notes_status)
        notes_ctrl.handle_generate_note(
            scope_value="__GLOBAL__",
            selected_subject="統計學",
            selected_material_ids=["mat-1"],
            scope_mode="full",
            selected_chapter_id="__NONE__",
            ai_session_id=sid,
        )
        n_kw = mock_note_svc.generate_and_save_note.call_args.kwargs
        self.assertEqual(n_kw["ai_source"], "personal")
        self.assertEqual(n_kw["provider"], "anthropic")
        self.assertEqual(n_kw["model"], "claude-sonnet-5-5")
        self.assertEqual(n_kw["personal_key"], secret)

        # 3. 個人化章節複習
        mock_rev_svc = MagicMock()
        mock_rev_svc.generate_chapter_review.return_value = {
            "review": {
                "review_id": "rev-1",
                "title": "複習",
                "subject_name": "統計學",
                "generation_mode": "cloud_ai",
            },
            "used_cloud_ai": True,
            "generation_mode": "cloud_ai",
            "fallback_reason": "",
            "warnings": [],
        }
        mock_rev_svc.list_reviews.return_value = []
        mock_rev_svc.get_review.return_value = None
        rev_ctrl = ChapterReviewUIController(
            chapter_review_service=mock_rev_svc,
            materials_loader=lambda: fake_materials,
            ai_session_store=store,
        )
        rev_status = rev_ctrl.render_shared_ai_banner_html(sid)
        self.assertIn("claude-sonnet-5-5", rev_status)
        self.assertNotIn(secret, rev_status)
        rev_ctrl.handle_generate_review(
            scope_value="__GLOBAL__",
            gen_subject="統計學",
            chapter_id_val="__NONE__",
            selected_material_ids=["mat-1"],
            include_saved_notes=True,
            custom_title="",
            ai_session_id=sid,
        )
        r_kw = mock_rev_svc.generate_chapter_review.call_args.kwargs
        self.assertEqual(r_kw["ai_source"], "personal")
        self.assertEqual(r_kw["provider"], "anthropic")
        self.assertEqual(r_kw["model"], "claude-sonnet-5-5")
        self.assertEqual(r_kw["personal_key"], secret)

        # 4. AI 個人化練習（出題 + 自動批改）
        mock_gen = MagicMock()
        mock_gen.generate_practice_set.return_value = {
            "status": "ai_unavailable",
            "message": "模擬回覆",
        }
        mock_prac_svc = MagicMock()
        mock_prac_svc.list_available_exams.return_value = []
        mock_prac_svc.list_ai_practice_sets.return_value = []
        mock_prac_svc.get_ai_question.return_value = {
            "set_id": "set-1",
            "ai_question_id": "q-1",
            "question_id": "q-1",
            "question_ref": "ai_set_set-1::q-1",
            "question_source": "ai_generated",
            "question_type": "簡答題",
            "stem": "請解釋貝氏定理",
        }
        mock_prac_svc.submit_ai_answer.return_value = {
            "record": {
                "practice_record_id": "pr-1",
                "question_ref": "ai_set_set-1::q-1",
                "user_answer": "答",
                "status": "graded",
                "is_correct": True,
                "score": 100.0,
                "max_score": 100.0,
            },
            "grading_result": {"status": "graded", "is_correct": True, "score": 100.0},
        }
        mock_wrong_svc = MagicMock()
        mock_wrong_svc.list_wrong_questions.return_value = []
        prac_ctrl = PracticeController(
            practice_service=mock_prac_svc,
            wrong_service=mock_wrong_svc,
            ai_generator_service=mock_gen,
            materials_loader=lambda: [],
            ai_session_store=store,
        )
        p_opts = prac_ctrl.get_ai_setup_options(ai_session_id=sid)
        self.assertIn("claude-sonnet-5-5", p_opts["ai_status_html"])
        self.assertNotIn(secret, p_opts["ai_status_html"])

        prac_ctrl.generate_ai_practice_set(
            scope_value="__GLOBAL__",
            subject="統計學",
            ai_session_id=sid,
        )
        g_kw = mock_gen.generate_practice_set.call_args.kwargs
        self.assertEqual(g_kw["ai_source"], "personal")
        self.assertEqual(g_kw["provider"], "anthropic")
        self.assertEqual(g_kw["model"], "claude-sonnet-5-5")
        self.assertEqual(g_kw["personal_key"], secret)

        fake_sess = {
            "practice_mode": "ai_practice",
            "workspace_id": None,
            "slots": [
                {
                    "ai_set_id": "set-1",
                    "ai_question_id": "q-1",
                    "exam_id": "ai_set_set-1",
                    "question_id": "q-1",
                    "question_ref": "ai_set_set-1::q-1",
                    "is_ai_question": True,
                    "submission_id": "sub-1",
                }
            ],
            "current_index": 0,
            "drafts": {},
            "submissions": {},
        }
        prac_ctrl.submit_ai_current_answer(fake_sess, None, "我的作答", ai_session_id=sid)
        sub_kw = mock_prac_svc.submit_ai_answer.call_args.kwargs
        self.assertEqual(sub_kw["ai_source"], "personal")
        self.assertEqual(sub_kw["provider"], "anthropic")
        self.assertEqual(sub_kw["model"], "claude-sonnet-5-5")
        self.assertEqual(sub_kw["personal_key"], secret)

        # 5. 錯題管理（待複核重批）
        mock_prac_svc.list_practice_records.return_value = []
        mock_prac_svc.regrade_ai_practice_record.return_value = {
            "record": {
                "practice_record_id": "pr-2",
                "status": "graded",
                "is_correct": True,
                "score": 100.0,
                "max_score": 100.0,
            },
            "wrong_question": None,
        }
        mock_wrong_svc.get_summary_stats.return_value = {"total": 0, "by_status": {}}
        mistakes_ctrl = MistakesController(
            wrong_service=mock_wrong_svc,
            practice_service=mock_prac_svc,
            ai_session_store=store,
        )
        m_view = mistakes_ctrl.regrade_needs_review_record("nr-1", ai_session_id=sid)
        self.assertIn("claude-sonnet-5-5", m_view["nr_ai_status_html"])
        self.assertNotIn(secret, m_view["nr_ai_status_html"])
        rg_kw = mock_prac_svc.regrade_ai_practice_record.call_args.kwargs
        self.assertEqual(rg_kw["ai_source"], "personal")
        self.assertEqual(rg_kw["provider"], "anthropic")
        self.assertEqual(rg_kw["model"], "claude-sonnet-5-5")
        self.assertEqual(rg_kw["personal_key"], secret)

        # 6. 教師命題風格分析
        mock_style_svc = MagicMock()
        mock_style_svc.analyze_or_update_style.return_value = {
            "profile_id": "prof-1",
            "profile": {
                "profile_id": "prof-1",
                "subject": "統計學",
                "teacher": "王教授",
                "current_version": 1,
                "sample_stats": {"exam_count": 1, "total_questions": 5},
                "confidence": {"level": "low", "reason": "樣本有限"},
                "analysis_meta": {"analysis_mode": "llm_hybrid"},
            },
            "reused_cache": False,
            "version_bumped": True,
        }
        mock_style_svc.list_profiles.return_value = []
        mock_style_svc.get_profile.return_value = None
        style_ctrl = TeacherStyleUIController(
            teacher_style_service=mock_style_svc,
            ai_session_store=store,
        )
        st_status = style_ctrl.get_platform_status_html(sid)
        self.assertIn("claude-sonnet-5-5", st_status)
        self.assertNotIn(secret, st_status)
        style_ctrl.run_style_analysis(
            selected_group="統計學 || 王教授",
            selected_exam_ids=["exam-1"],
            force_reanalyze=True,
            ai_session_id=sid,
        )
        ts_kw = mock_style_svc.analyze_or_update_style.call_args.kwargs
        self.assertEqual(ts_kw["ai_source"], "personal")
        self.assertEqual(ts_kw["provider"], "anthropic")
        self.assertEqual(ts_kw["model"], "claude-sonnet-5-5")
        self.assertEqual(ts_kw["personal_key"], secret)

        # 清除個人設定後，六大功能同步退回平台 AI（provider/model/personal_key 皆為 None）
        store.clear_personal_settings(sid)
        notes_ctrl.handle_generate_note(
            scope_value="__GLOBAL__",
            selected_subject="統計學",
            selected_material_ids=["mat-1"],
            scope_mode="full",
            selected_chapter_id="__NONE__",
            ai_session_id=sid,
        )
        n_kw_after = mock_note_svc.generate_and_save_note.call_args.kwargs
        self.assertEqual(n_kw_after["ai_source"], "platform")
        self.assertIsNone(n_kw_after["provider"])
        self.assertIsNone(n_kw_after["model"])
        self.assertIsNone(n_kw_after["personal_key"])

    def test_settings_page_and_app_build_cleanly(self):
        import app as studyflow_app

        demo = studyflow_app.build_app()
        self.assertIsInstance(demo, gr.Blocks)
        cfg = demo.get_config_file()
        raw_cfg = json.dumps(cfg, ensure_ascii=False, default=str)
        self.assertIn("個人設定與 AI 服務中心", raw_cfg)
        self.assertIn("測試平台 AI 連線", raw_cfg)
        self.assertIn("測試個人 AI 連線", raw_cfg)
        self.assertNotIn("「個人設定」功能頁面建置中", raw_cfg)

    def test_auto_switch_to_personal_on_key_save_and_status_consistency(self):
        """預設平台模式下輸入非空個人 API Key 並套用，必須自動切為 personal 且同步畫面 Radio 與狀態卡"""
        store = SessionAISettingsStore()
        sid = store.new_session_id()
        ui_ctrl = AISettingsUIController(session_store=store)
        secret = "AIzaSyAutoSwitchPersonalKey998877"

        # 1. source_radio 仍為預設平台 AI 時輸入個人 Key 並按下套用設定
        overview, plat_h, pers_h, cleared_key, notice_h, radio_val = ui_ctrl.handle_save_settings_with_source(
            sid,
            "平台 AI（由系統環境提供，免填金鑰）",
            "gemini",
            "gemini-3.8-flash",
            secret,
        )
        self.assertEqual(cleared_key, "")
        self.assertIn("個人 AI", radio_val)
        self.assertIn("已啟用個人 AI", pers_h)
        self.assertIn("已啟用個人 AI", notice_h)
        self.assertNotIn(secret, overview + plat_h + pers_h + notice_h)

        params = store.resolve_call_params(sid)
        self.assertEqual(params["ai_source"], "personal")
        self.assertEqual(params["provider"], "gemini")
        self.assertEqual(params["model"], "gemini-3.8-flash")
        self.assertEqual(params["personal_key"], secret)

        # 2. 若明確切回平台 AI（未輸入新 Key），不可再顯示綠色「已啟用」狀態
        overview2, plat_h2, pers_h2, _, _, radio_val2 = ui_ctrl.handle_save_settings_with_source(
            sid,
            "平台 AI（由系統環境提供，免填金鑰）",
            "gemini",
            "gemini-3.8-flash",
            "",
        )
        self.assertIn("平台 AI", radio_val2)
        self.assertIn("目前未啟用", pers_h2)
        self.assertNotIn("已啟用個人 AI", pers_h2)
        self.assertNotIn(secret, overview2 + plat_h2 + pers_h2)

        # StudyNote 橫幅也應誠實提醒有暫存金鑰但目前未啟用
        notes_ctrl = StudyNotesUIController(materials_loader=lambda: [], ai_session_store=store)
        banner_inactive = notes_ctrl.render_shared_ai_banner_html(sid)
        self.assertIn("本地基礎文字草稿", banner_inactive)
        self.assertIn("已暫存個人 API Key", banner_inactive)

        # 3. 儲存非預設模型後，handle_refresh() 不得重置模型選單
        store.update_settings(
            sid,
            ai_source="personal",
            provider="openai",
            model="gpt-6.1-terra",
            personal_key="sk-proj-test-keep-model-1234",
        )
        _, _, _, _, prov_upd, mdl_upd, _ = ui_ctrl.handle_refresh(sid)
        self.assertEqual(prov_upd["value"], "openai")
        self.assertEqual(mdl_upd["value"], "gpt-6.1-terra")

    def test_studynote_generation_banner_and_retry_use_personal_ai_without_key_leak(self):
        """StudyNote 生成流程、引擎橫幅、ai_info 與失敗批次重試皆正確套用個人 AI 且絕不洩漏 Key"""
        from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
        from src.data.material_knowledge_service import MaterialKnowledgeService
        from src.data.study_note_models import build_study_note_bundle
        from src.data.study_note_repository import JsonStudyNoteRepository
        from src.data.study_note_service import StudyNoteService

        store = SessionAISettingsStore()
        sid = store.new_session_id()
        secret = "AIzaSyStudyNotePersonalSecret123456"
        store.update_settings(
            sid,
            ai_source="personal",
            provider="gemini",
            model="gemini-3.8-flash",
            personal_key=secret,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            sample_mat = {
                "material_id": "mat-sn-pers-01",
                "title": "堆疊講義.pdf",
                "original_filename": "堆疊講義.pdf",
                "subject": "資料結構",
                "file_type": "PDF",
                "page_count": 1,
                "section_count": 1,
                "parse_status": "已解析",
            }
            sample_content = {
                "material_id": "mat-sn-pers-01",
                "file_type": "PDF",
                "page_count": 1,
                "pages": [
                    {
                        "page": 1,
                        "text": "堆疊 Stack\n後進先出 (LIFO) 資料結構，支援 push 與 pop 操作，時間複雜度 O(1)。",
                        "char_count": 60,
                    }
                ],
            }

            class _FakePersonalLLM:
                def __init__(self):
                    self.calls = []
                    self.fail_next = False

                def resolve_runtime_config(self, **kwargs):
                    return LLMClient.resolve_runtime_config(**kwargs)

                def get_model_capability(self, provider, model):
                    return LLMClient.get_model_capability(provider, model)

                def sanitize_error_message(self, raw_error, **kwargs):
                    return LLMClient.sanitize_error_message(raw_error, **kwargs)

                def get_last_usage(self):
                    return {"prompt_token_count": 100, "candidates_token_count": 80, "total_token_count": 180}

                def generate_json(self, prompt, **kwargs):
                    self.calls.append(dict(kwargs))
                    if self.fail_next:
                        raise RuntimeError(f"429 quota exceeded api_key={secret}")
                    if "全域知識藍圖" in prompt or "skipped_noise_unit_ids" in prompt:
                        return {
                            "title": "堆疊核心概念",
                            "executive_summary": "介紹堆疊 LIFO 特性與基本操作。",
                            "learning_objectives": ["理解 LIFO"],
                            "prerequisites": [],
                            "glossary": [],
                            "skipped_noise_unit_ids": [],
                            "units": [
                                {
                                    "unit_id": "ku-1",
                                    "title": "堆疊基礎與操作",
                                    "why_it_matters": "LIFO 是函式呼叫與括號配對的基礎。",
                                    "source_unit_ids": ["U:mat-sn-pers-01:p1"],
                                }
                            ],
                        }
                    if "全域跨單元統整" in prompt:
                        return {"executive_summary": "堆疊完整整理。", "comparisons": [], "knowledge_graph_edges": []}
                    return {
                        "narrative_markdown": "堆疊支援 push 與 pop 操作，時間複雜度為 O(1) [第 1 頁]。",
                        "key_points": ["後進先出 LIFO", "push / pop 皆為 O(1)"],
                        "concepts": [
                            {
                                "name": "堆疊（Stack）",
                                "definition": "遵循後進先出（LIFO）的線性資料結構。",
                                "core_principle": "所有插入與刪除都在同一端（top）進行，因此最後放入者最先取出。",
                                "provenance": "material_direct",
                                "source_unit_ids": ["U:mat-sn-pers-01:p1"],
                            }
                        ],
                        "formulas": [],
                        "worked_examples": [],
                        "comparisons": [],
                        "misconceptions": [],
                    }

            fake_llm = _FakePersonalLLM()
            kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(tmpdir, "kp"))
            note_repo = JsonStudyNoteRepository(storage_dir=os.path.join(tmpdir, "notes"))
            mkp_svc = MaterialKnowledgeService(
                repository=kp_repo,
                materials_loader=lambda: [sample_mat],
                content_loader=lambda mid: sample_content if mid == "mat-sn-pers-01" else None,
                file_path_resolver=lambda mid: None,
                llm_client=fake_llm,
            )
            note_svc = StudyNoteService(
                repository=note_repo,
                knowledge_service=mkp_svc,
                materials_loader=lambda: [sample_mat],
                content_loader=lambda mid: sample_content if mid == "mat-sn-pers-01" else None,
                llm_client=fake_llm,
            )
            notes_ctrl = StudyNotesUIController(
                study_note_service=note_svc,
                materials_loader=lambda: [sample_mat],
                ai_session_store=store,
            )

            # 1. 引擎橫幅正確顯示個人 AI；設定無效時顯示 config_error（不可誤判為 no_key）
            banner_ok = notes_ctrl.render_shared_ai_banner_html(sid)
            self.assertIn('data-engine-ready="true"', banner_ok)
            self.assertIn("gemini-3.8-flash", banner_ok)
            self.assertNotIn(secret, banner_ok)
            with patch.object(LLMClient, "resolve_runtime_config", side_effect=ValueError(f"bad model key={secret}")):
                banner_cfg_err = notes_ctrl.render_shared_ai_banner_html(sid)
                self.assertIn('data-engine-reason="config_error"', banner_cfg_err)
                self.assertNotIn('data-engine-reason="no_key"', banner_cfg_err)
                self.assertNotIn(secret, banner_cfg_err)

            # 2. StudyNote 生成確實收到 personal provider / model / key，且 ai_info 正確記錄
            view = notes_ctrl.handle_generate_note(
                scope_value="__GLOBAL__",
                selected_subject="資料結構",
                selected_material_ids=["mat-sn-pers-01"],
                ai_session_id=sid,
            )
            bundle = view["bundle"]
            self.assertEqual(bundle["note"]["generation_mode"], "cloud_ai")
            self.assertEqual(bundle["note"]["ai_info"]["ai_source"], "personal")
            self.assertEqual(bundle["note"]["ai_info"]["provider"], "gemini")
            self.assertEqual(bundle["note"]["ai_info"]["model"], "gemini-3.8-flash")
            self.assertTrue(bundle["note"]["ai_info"]["used_cloud_ai"])
            self.assertGreaterEqual(bundle["note"]["ai_info"]["batch_count"], 1)
            self.assertGreaterEqual(len(fake_llm.calls), 1)
            for call_kw in fake_llm.calls:
                self.assertEqual(call_kw.get("provider"), "gemini")
                self.assertEqual(call_kw.get("model"), "gemini-3.8-flash")
                self.assertEqual(call_kw.get("api_key"), secret)
            self.assertNotIn(secret, json.dumps(bundle, ensure_ascii=False))

            # 3. 失敗批次重試也必須使用個人 AI（不可寫死 platform），且例外訊息絕不洩漏 Key
            partial_bundle = build_study_note_bundle(
                {
                    "note_id": "note-retry-pers-1",
                    "owner_user_id": None,
                    "workspace_id": None,
                    "subject_name": "資料結構",
                    "material_ids": ["mat-sn-pers-01"],
                    "scope_type": "full_material",
                    "scope_label": "整份教材：堆疊講義.pdf",
                    "title": "堆疊重試測試",
                    "status": "active",
                    "generation_mode": "cloud_ai_partial",
                    "generation_status": "partial_completed",
                    "generation_notice": "部分完成",
                    "ai_info": {
                        "ai_source": "personal",
                        "provider": "gemini",
                        "model": "gemini-3.8-flash",
                        "used_cloud_ai": True,
                        "batch_count": 1,
                        "successful_batches": 0,
                        "failed_batches": 1,
                        "failed_batch_details": [{"batch_index": 1, "unit_range": "第 1 頁", "error": "timeout"}],
                        "batch_checkpoints": [{"batch_index": 1, "status": "failed", "unit_ids": ["U:mat-sn-pers-01:p1"], "unit_range": "第 1 頁"}],
                    },
                    "current_version": 1,
                },
                structured_content={"material_info": [], "section_highlights": []},
            )
            note_repo.create_note(partial_bundle)

            fake_llm.calls.clear()
            fake_llm.fail_next = True
            with patch.dict(os.environ, {}, clear=True):
                err_view = notes_ctrl.handle_retry_failed_batches(
                    scope_value="__GLOBAL__",
                    gen_subject="資料結構",
                    filter_subject="__ALL__",
                    note_id="note-retry-pers-1",
                    ai_session_id=sid,
                )
            self.assertEqual(len(fake_llm.calls), 1)
            self.assertEqual(fake_llm.calls[0].get("api_key"), secret)
            self.assertNotIn(secret, err_view["notice_html"])
            self.assertIn("失敗批次重試仍未成功", err_view["notice_html"])



if __name__ == "__main__":
    unittest.main()
