"""StudyFlow 最終修正：教材重點整理直接教材架構、自動科目驗證、使用者隔離與 Gradio 介面驗收測試。"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr

from app import build_app
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService, material_storage_scope
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService, StudyNoteValidationError
from src.data.user_storage_context import UserStorageContext, user_storage_scopes
from src.ui.pages.study_notes_panel import (
    SCOPE_MODE_FULL,
    StudyNotesUIController,
    render_study_notes_panel,
)


def _seed_user_materials(base_data: Path, ident: dict, metas: list, contents: dict) -> Path:
    ctx = UserStorageContext.from_identity(ident, base_data_dir=str(base_data))
    mat_dir = Path(ctx.get_path("materials", ensure_dir=True))
    (mat_dir / "materials_metadata.json").write_text(json.dumps(metas, ensure_ascii=False), encoding="utf-8")
    (mat_dir / "materials_content.json").write_text(json.dumps(contents, ensure_ascii=False), encoding="utf-8")
    return mat_dir


class TestStudyNotesDirectMaterialArchitecture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_data = Path(self._tmp.name) / "data"
        self.base_data.mkdir(parents=True, exist_ok=True)
        self.guest_ident = {"is_authenticated": False, "guest_session_id": "guest-notes-test-0001"}
        self.user_a_ident = {"is_authenticated": True, "user_id": "usr_notes_alpha_01"}
        self.user_b_ident = {"is_authenticated": True, "user_id": "usr_notes_beta_02"}

    def tearDown(self):
        self._tmp.cleanup()

    def _clean_ai_env(self):
        return patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "",
                "STUDYFLOW_PLATFORM_MODEL": "",
                "OPENAI_API_KEY": "",
                "GEMINI_API_KEY": "",
                "GOOGLE_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
            },
            clear=False,
        )

    def test_01_guest_and_google_user_material_isolation_and_refresh(self):
        """1, 2, 3: 訪客只能看到自己工作階段教材；Google 使用者只能看到自己教材；重新整理教材清單即時反映新教材。"""
        guest_metas = [{
            "material_id": "g-mat-1",
            "title": "訪客統計講義",
            "subject": "統計學",
            "file_type": "PDF",
            "status": "approved",
            "upload_time": "2026-12-16T01:00:00Z",
        }]
        user_a_metas = [{
            "material_id": "a-mat-1",
            "title": "Alpha 線代講義",
            "subject": "線性代數",
            "file_type": "PDF",
            "status": "approved",
            "upload_time": "2026-12-16T01:00:00Z",
        }]
        user_b_metas = [{
            "material_id": "b-mat-1",
            "title": "Beta 演算法講義",
            "subject": "演算法",
            "file_type": "PDF",
            "status": "approved",
            "upload_time": "2026-12-16T01:00:00Z",
        }]
        _seed_user_materials(self.base_data, self.guest_ident, guest_metas, {})
        mat_dir_a = _seed_user_materials(self.base_data, self.user_a_ident, user_a_metas, {})
        _seed_user_materials(self.base_data, self.user_b_ident, user_b_metas, {})

        root_ctrl = StudyNotesUIController()

        # 訪客只能看到 g-mat-1
        c_guest = root_ctrl.bind_for_identity(self.guest_ident, base_data_dir=str(self.base_data))
        with user_storage_scopes(self.guest_ident, base_data_dir=str(self.base_data)):
            v_g = c_guest.build_panel_view()
        self.assertEqual([v for _, v in v_g["material_choices"]], ["g-mat-1"])

        # Google 使用者 A 只能看到 a-mat-1
        c_a = root_ctrl.bind_for_identity(self.user_a_ident, base_data_dir=str(self.base_data))
        with user_storage_scopes(self.user_a_ident, base_data_dir=str(self.base_data)):
            v_a1 = c_a.build_panel_view()
        self.assertEqual([v for _, v in v_a1["material_choices"]], ["a-mat-1"])

        # 使用者 A 上傳第二份教材後重新整理清單 -> 立即出現
        user_a_metas.append({
            "material_id": "a-mat-2",
            "title": "Alpha 線代習題",
            "subject": "線性代數",
            "file_type": "DOCX",
            "status": "approved",
            "upload_time": "2026-12-16T02:00:00Z",
        })
        (mat_dir_a / "materials_metadata.json").write_text(json.dumps(user_a_metas, ensure_ascii=False), encoding="utf-8")
        with user_storage_scopes(self.user_a_ident, base_data_dir=str(self.base_data)):
            v_a2 = c_a.build_panel_view()
        self.assertEqual(set(v for _, v in v_a2["material_choices"]), {"a-mat-1", "a-mat-2"})

        # Google 使用者 B 只能看到 b-mat-1（絕不洩漏 A 或訪客）
        c_b = root_ctrl.bind_for_identity(self.user_b_ident, base_data_dir=str(self.base_data))
        with user_storage_scopes(self.user_b_ident, base_data_dir=str(self.base_data)):
            v_b = c_b.build_panel_view()
        self.assertEqual([v for _, v in v_b["material_choices"]], ["b-mat-1"])

    def test_02_auto_subject_validation_no_filename_guessing_and_e2e_note_mkp_version_protection(self):
        """4, 5, 6, 7, 8, 9, 10: 單選／多選同科可整理、不同科與未分類混選被阻止、不用檔名猜科目、PDF/DOCX 來源與版本保護與 MKP 快取皆正常。"""
        metas = [
            {
                "material_id": "m-stat-1",
                "title": "資料庫講義檔名但科目其實是統計.pdf",  # 故意設混淆檔名，驗證絕不從檔名猜科目
                "subject": "統計學",
                "taxonomy": {"subject_id": "sub-stat", "subject_name": "統計學"},
                "file_type": "PDF",
                "status": "approved",
                "upload_time": "2026-12-16T01:00:00Z",
            },
            {
                "material_id": "m-stat-2",
                "title": "統計學補充講義.docx",
                "subject": "統計學",  # 無 subject_id 但同科目名稱 -> 應相容
                "file_type": "DOCX",
                "status": "approved",
                "upload_time": "2026-12-16T01:01:00Z",
            },
            {
                "material_id": "m-algo-1",
                "title": "演算法導論.pdf",
                "subject": "演算法",
                "file_type": "PDF",
                "status": "approved",
                "upload_time": "2026-12-16T01:02:00Z",
            },
            {
                "material_id": "m-unclass-1",
                "title": "統計學未分類筆記.pdf",  # 檔名含統計學但中繼資料無科目 -> 不可靠檔名猜測成統計學
                "subject": "",
                "file_type": "PDF",
                "status": "approved",
                "upload_time": "2026-12-16T01:03:00Z",
            },
        ]
        contents = {
            "m-stat-1": {
                "file_type": "PDF",
                "page_count": 20,
                "pages": [
                    {"page": 7, "text": "條件機率定義：P(A|B) = P(A∩B) / P(B)，其中 P(B) > 0。"},
                ],
            },
            "m-stat-2": {
                "file_type": "DOCX",
                "sections": [
                    {"type": "heading", "index": 1, "text": "貝氏定理應用"},
                    {"type": "paragraph", "index": 2, "text": "貝氏定理可用於根據新證據更新事件發生的後驗機率。"},
                ],
            },
            "m-algo-1": {
                "file_type": "PDF",
                "page_count": 10,
                "pages": [{"page": 3, "text": "動態規劃具備最佳子結構與重疊子問題兩大性質。"}],
            },
            "m-unclass-1": {
                "file_type": "PDF",
                "page_count": 5,
                "pages": [{"page": 2, "text": "未設定科目之教材內容。"}],
            },
        }
        _seed_user_materials(self.base_data, self.user_a_ident, metas, contents)
        root_ctrl = StudyNotesUIController()
        ctrl = root_ctrl.bind_for_identity(self.user_a_ident, base_data_dir=str(self.base_data))

        with user_storage_scopes(self.user_a_ident, base_data_dir=str(self.base_data)), self._clean_ai_env():
            # 1) 混選不同科目（統計學 + 演算法）-> Controller 與 Service 皆阻止
            v_mix = ctrl.handle_generate_note(selected_material_ids=["m-stat-1", "m-algo-1"])
            self.assertIn("不同科目的教材不可混合整理", v_mix["notice_html"])
            with self.assertRaises(StudyNoteValidationError):
                ctrl.note_service.generate_and_save_note(
                    workspace_id=None,
                    owner_user_id=ctrl.owner_user_id,
                    material_ids=["m-stat-1", "m-algo-1"],
                )

            # 2) 混選已分類（統計學）+ 未設定科目（檔名含「統計學」但無科目中繼資料）-> 絕不用檔名猜測，必須阻止！
            v_mix_unclass = ctrl.handle_generate_note(selected_material_ids=["m-stat-1", "m-unclass-1"])
            self.assertIn("不同科目的教材不可混合整理", v_mix_unclass["notice_html"])

            # 3) 同科目多選（m-stat-1 + m-stat-2，即使檔名混淆）-> 自動辨識為「統計學」並成功生成筆記
            v_ok = ctrl.handle_generate_note(
                selected_material_ids=["m-stat-1", "m-stat-2"],
                scope_mode=SCOPE_MODE_FULL,
                custom_title="統計雙教材筆記",
            )
            self.assertIsNotNone(v_ok["bundle"])
            note = v_ok["bundle"]["note"]
            self.assertEqual(note["subject_name"], "統計學")
            self.assertEqual(note["title"], "統計雙教材筆記")
            # 驗證 PDF 真實頁碼（第 7 頁）與 DOCX 段落來源（無虛構頁碼）
            citations = v_ok["bundle"]["structured_content"]["source_citations"]
            pdf_cits = [c for c in citations if c.get("file_type") == "pdf"]
            docx_cits = [c for c in citations if c.get("file_type") == "docx"]
            self.assertTrue(any(c.get("page") == 7 for c in pdf_cits))
            self.assertTrue(docx_cits)
            self.assertTrue(all(c.get("page") is None for c in docx_cits))

            # 4) MKP 快取命中驗證：相同教材再建立一份筆記應命中 MKP 快取（不重複解析）
            v_ok2 = ctrl.handle_generate_note(
                selected_material_ids=["m-stat-1", "m-stat-2"],
                custom_title="統計雙教材筆記二",
            )
            self.assertTrue(v_ok2["bundle"]["note"]["ai_info"].get("mkp_cache_hit"))

            # 5) 版本保護：使用者編輯 -> v2，再重整 -> 產生 pending_refresh 保留 v2 不覆蓋
            nid = v_ok["selected_note_id"]
            v_ed = ctrl.handle_save_edit(
                note_id=nid,
                edit_title="我的統計自訂筆記",
                edit_markdown="# 我的統計自訂筆記\n重點補充",
            )
            self.assertEqual(v_ed["bundle"]["note"]["current_version"], 2)
            v_ref = ctrl.handle_refresh_note(note_id=nid)
            self.assertTrue(v_ref["has_pending_refresh"])
            self.assertEqual(v_ref["bundle"]["note"]["current_version"], 2)

    def test_03_gradio_ui_has_no_legacy_scope_or_subject_dropdowns_and_build_app_ok(self):
        """11 & 12 & 介面驗收：Gradio 元件樹完全移除「選擇範圍」「全域個人教材」「選擇科目」，且 build_app() 無 callback 錯誤。"""
        with gr.Blocks() as panel_demo:
            render_study_notes_panel()
        cfg = panel_demo.get_config_file()
        comps = cfg.get("components", [])
        all_labels = [str(c.get("props", {}).get("label") or "") for c in comps]
        all_values = [str(c.get("props", {}).get("value") or "") for c in comps]
        all_choices = [str(c.get("props", {}).get("choices") or "") for c in comps]
        joined_text = "\n".join(all_labels + all_values + all_choices)

        # 不可再出現任何舊分類 UI 文字
        self.assertNotIn("選擇範圍", joined_text)
        self.assertNotIn("全域個人教材", joined_text)
        self.assertNotIn("選擇科目", joined_text)
        self.assertNotIn("依科目篩選筆記", joined_text)

        # 必要功能元件完整保留
        self.assertTrue(any("勾選要整理的教材" in lbl for lbl in all_labels))
        self.assertTrue(any("重新整理教材清單" == val for val in all_values))
        self.assertTrue(any("開始整理教材重點" == val for val in all_values))
        self.assertTrue(any("自訂筆記標題" in lbl for lbl in all_labels))

        # 驗證所有 Gradio dependency 引用的元件 ID 皆存在（無殘留／懸空元件）
        valid_ids = {c["id"] for c in comps}
        for dep in cfg.get("dependencies", []):
            for cid in dep.get("inputs", []):
                self.assertIn(cid, valid_ids)
            for cid in dep.get("outputs", []):
                self.assertIn(cid, valid_ids)

        # 驗證全平台 build_app()（含其他頁面的 Workspace 與科目功能）完全正常
        full_app = build_app()
        self.assertIsNotNone(full_app)


if __name__ == "__main__":
    unittest.main()
