"""StudyFlow 教材重點整理錯誤處理與身分缺失提示自動化測試（全 Mock，不呼叫真實 Gemini API）。"""

import unittest
from unittest.mock import MagicMock, patch

from src.data.study_note_service import StudyNoteServiceError
from src.ui.pages.study_notes_panel import (
    StudyNotesUIController,
    _classify_study_note_exception,
)


class _DummyNoteService:
    def __init__(self, side_effect=None, return_value=None):
        self._side_effect = side_effect
        self._return_value = return_value

    def list_notes(self, **_kwargs):
        return []

    def generate_and_save_note(self, **_kwargs):
        if self._side_effect is not None:
            raise self._side_effect
        return self._return_value


def _make_controller(note_service):
    mats = [
        {
            "material_id": "m1",
            "title": "lecture9-Flask-二乙 (1).pdf",
            "original_filename": "lecture9-Flask-二乙 (1).pdf",
            "subject": "網程",
            "file_type": "pdf",
        }
    ]
    ctrl = StudyNotesUIController(
        materials_loader=lambda: mats,
        owner_user_id="usr-test-note",
    )
    ctrl.note_service = note_service
    ctrl._resolve_ai_params = lambda _sid=None: {
        "ai_source": "platform",
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "personal_key": None,
    }
    return ctrl


class TestStudyNotesErrorHandling(unittest.TestCase):
    def test_01_study_note_service_error_shown_in_notice(self):
        ctrl = _make_controller(_DummyNoteService(side_effect=StudyNoteServiceError("教材內容不足")))
        view = ctrl.handle_generate_note(selected_material_ids=["m1"])
        self.assertIn("教材重點整理失敗：教材內容不足", view["notice_html"])

    def test_02_runtime_error_caught_logged_and_never_leaks_secret(self):
        ctrl = _make_controller(
            _DummyNoteService(side_effect=RuntimeError("AIzaSySECRET_DO_NOT_LEAK upstream error"))
        )
        with patch("src.ui.pages.study_notes_panel.logger.exception") as mock_log:
            view = ctrl.handle_generate_note(selected_material_ids=["m1"])
        mock_log.assert_called_once()
        self.assertIn("教材重點整理失敗", view["notice_html"])
        self.assertIn("RuntimeError", view["notice_html"])
        self.assertNotIn("AIzaSySECRET_DO_NOT_LEAK", view["notice_html"])

    def test_03_timeout_error_shows_clear_guidance(self):
        ctrl = _make_controller(_DummyNoteService(side_effect=TimeoutError("read timed out")))
        view = ctrl.handle_generate_note(selected_material_ids=["m1"])
        self.assertIn("逾時", view["notice_html"])
        self.assertIn("指定頁碼範圍", view["notice_html"])

    def test_04_save_failure_oserror_shows_clear_message(self):
        ctrl = _make_controller(_DummyNoteService(side_effect=OSError("disk full")))
        view = ctrl.handle_generate_note(selected_material_ids=["m1"])
        self.assertIn("筆記保存失敗", view["notice_html"])

    def test_05_data_format_error_classification(self):
        msg = _classify_study_note_exception(ValueError("bad json schema"))
        self.assertIn("資料格式異常", msg)

    def test_06_normal_generation_success_preserved(self):
        fake_res = {
            "note_id": "note-ok-1",
            "bundle": {
                "note": {
                    "note_id": "note-ok-1",
                    "title": "Flask 整理筆記",
                    "generation_mode": "cloud_ai",
                    "generation_status": "completed",
                    "generation_notice": "",
                },
                "structured_content": {"quality_report": {"passed": True}},
            },
        }
        svc = _DummyNoteService(return_value=fake_res)
        svc.get_note_bundle = lambda _nid: fake_res["bundle"]
        ctrl = _make_controller(svc)
        view = ctrl.handle_generate_note(selected_material_ids=["m1"])
        self.assertIn("已完成雲端 AI 教材深度整理並保存筆記", view["notice_html"])
        self.assertIn("Flask 整理筆記", view["notice_html"])

    def test_07_missing_identity_shows_explicit_error_notice(self):
        import gradio as gr
        from src.ui.pages.study_notes_panel import render_study_notes_panel

        captured = {}
        orig_click = gr.Button.click

        def _spy_click(self_btn, fn=None, *args, **kwargs):
            if getattr(self_btn, "value", "") == "開始整理教材重點" and fn is not None:
                captured["on_generate"] = fn
            return orig_click(self_btn, fn=fn, *args, **kwargs)

        with patch.object(gr.Button, "click", _spy_click):
            with gr.Blocks():
                render_study_notes_panel(controller=_make_controller(_DummyNoteService()))

        self.assertIn("on_generate", captured)
        out = captured["on_generate"](["m1"], "full", None, "", None, None, "", None, None, None)
        joined = " ".join(str(x) for x in out if isinstance(x, str))
        self.assertIn("使用者身分初始化失敗，請重新整理頁面後再試", joined)

    def test_08_large_note_generate_payload_significantly_reduced(self):
        big_md = ("## 章節重點\n\n" + ("Flask 路由與 Blueprint 架構說明與範例程式碼。\n" * 60)) * 20
        big_bundle = {
            "note": {
                "note_id": "note-big-1",
                "title": "大型 Flask 講義",
                "subject_name": "網程",
                "generation_mode": "cloud_ai",
                "generation_status": "completed",
                "generation_notice": "",
                "has_pending_refresh": False,
                "ai_info": {"failed_batches": 0},
                "versions": [{"version": 1, "created_at": "2026-12-19T15:00:00Z"}],
            },
            "structured_content": {
                "markdown_snapshot": big_md,
                "quality_report": {"passed": True},
                "overview": "完整摘要",
                "key_concepts": [{"name": f"概念 {i}", "explanation": "說明內容" * 20} for i in range(15)],
            },
            "user_edited_content": None,
        }
        svc = _DummyNoteService(return_value={"note_id": "note-big-1", "bundle": big_bundle})
        svc.list_notes = lambda **_kw: [big_bundle["note"]]
        svc.get_note = lambda _nid, **_kw: big_bundle
        ctrl = _make_controller(svc)

        # 1. 整理完成後走輕量回傳（include_editor_payload=False）
        light_view = ctrl.handle_generate_note(selected_material_ids=["m1"])
        # 2. 完整回傳（include_editor_payload=True）
        full_view = ctrl.build_panel_view(
            selected_material_ids=["m1"],
            selected_note_id="note-big-1",
            include_editor_payload=True,
        )

        def _payload_size(v):
            return sum(
                len(str(v.get(k) or ""))
                for k in ("handout_html", "detail_html", "edit_markdown", "editor_surface_html")
            )

        light_sz = _payload_size(light_view)
        full_sz = _payload_size(full_view)
        self.assertGreater(full_sz, 20000)
        self.assertLess(light_sz, full_sz * 0.55)
        self.assertEqual(light_view["edit_markdown"], "")
        self.assertEqual(light_view["selected_note_id"], "note-big-1")
        self.assertIn("已完成雲端 AI 教材深度整理並保存筆記", light_view["notice_html"])

        # 3. 點擊編輯器分頁／按鈕時延遲載入完整內容
        ed = ctrl.handle_load_editor("note-big-1")
        self.assertTrue(ed["has_note"])
        self.assertEqual(ed["edit_title"], "大型 Flask 講義")
        self.assertIn("Flask 路由與 Blueprint", ed["edit_markdown"])
        self.assertIn("Flask 路由與 Blueprint", ed["editor_surface_html"])


if __name__ == "__main__":
    unittest.main()
