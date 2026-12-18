import os
import tempfile
import unittest
from typing import Any, Dict
from unittest.mock import patch

import gradio as gr

from app import build_app
from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import ChapterReviewService
from src.data.material_service import MaterialService, material_storage_scope
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_service import TaxonomyService
from src.data.user_storage_context import UserStorageContext, build_user_practice_stack
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.ui.pages.chapter_review_panel import (
    CHAPTER_NONE_VAL,
    ChapterReviewUIController,
    SCOPE_GLOBAL_VAL,
    SUBJECT_ALL_FILTER_VAL,
    render_chapter_review_panel,
)


def _collect_wired_callbacks(blocks: gr.Blocks) -> Dict[str, Any]:
    found: Dict[str, Any] = {}
    fns = getattr(blocks, "fns", {}) or {}
    for _, dep in fns.items():
        fn = getattr(dep, "fn", None)
        if callable(fn):
            name = getattr(fn, "__name__", "")
            if name:
                found[name] = fn
    return found


def _seed_user_material(ctx: UserStorageContext, *, title: str, subject: str, content: str) -> str:
    """在指定使用者的 materials 目錄建立一份可解析 PDF 教材並回傳 material_id。"""
    import pymupdf

    mat_dir = ctx.get_path("materials", ensure_dir=True)
    raw_file = os.path.join(mat_dir, f"{title}.pdf")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), content)
    doc.save(raw_file)
    doc.close()
    with material_storage_scope(mat_dir):
        res = MaterialService.save_material(
            temp_file_path=raw_file,
            subject=subject,
            auto_parse=True,
            max_sync_ocr_pages=0,
            start_background_ocr=False,
        )
        assert res.get("success"), f"save_material failed: {res}"
        mats = MaterialService.get_all_materials()
        assert mats, "material not saved"
        return mats[0]["material_id"]


class TestChapterReviewUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_data_dir = os.path.join(self.tmpdir.name, "isolated_data")
        self.sentinel_global_dir = os.path.join(self.tmpdir.name, "sentinel_global")
        os.makedirs(self.base_data_dir, exist_ok=True)
        os.makedirs(self.sentinel_global_dir, exist_ok=True)

        # 建立含「統計學（owner_user_id=None）」的模擬全域單例服務
        self.global_ws_svc = WorkspaceService(
            repository=JsonWorkspaceRepository(
                storage_dir=os.path.join(self.sentinel_global_dir, "workspaces")
            )
        )
        self.global_ws = self.global_ws_svc.create_workspace(
            name="統計學",
            description="舊版全域統計學資料夾",
        )["workspace"]
        self.global_tax_svc = TaxonomyService(
            repository=JsonTaxonomyRepository(
                storage_dir=os.path.join(self.sentinel_global_dir, "taxonomy")
            ),
            workspace_validator=self.global_ws_svc.is_active_workspace,
        )
        self.global_review_svc = ChapterReviewService(
            repository=JsonChapterReviewRepository(
                storage_dir=os.path.join(self.sentinel_global_dir, "chapter_reviews")
            ),
            workspace_service=self.global_ws_svc,
            taxonomy_service=self.global_tax_svc,
        )

        self.guest_1 = {"is_authenticated": False, "guest_session_id": "guest-cr1111"}
        self.guest_2 = {"is_authenticated": False, "guest_session_id": "guest-cr2222"}
        self.user_a = {"is_authenticated": True, "user_id": "usr-cr-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-cr-b02"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def _build_wired_panel(self):
        ctrl = ChapterReviewUIController(
            chapter_review_service=self.global_review_svc,
            workspace_service=self.global_ws_svc,
            taxonomy_service=self.global_tax_svc,
            base_data_dir=self.base_data_dir,
        )
        with gr.Blocks() as demo:
            ident_state = gr.State(value=None)
            enter_tok = gr.State(value=0)
            ai_sid = gr.State(value="")
            render_chapter_review_panel(
                controller=ctrl,
                page_enter_token=enter_tok,
                ai_session_id_state=ai_sid,
                auth_identity_state=ident_state,
            )
        cbs = _collect_wired_callbacks(demo)
        return demo, ctrl, cbs

    def test_01_build_time_and_new_guest_never_see_legacy_global_statistics_workspace(self):
        demo, ctrl, cbs = self._build_wired_panel()

        # 建構期初始 scope_dd 不得出現全域「學習資料夾：統計學」
        scope_dds = [
            b for b in demo.blocks.values()
            if isinstance(b, gr.Dropdown) and getattr(b, "label", "") == "學習範圍（全域／學習資料夾）"
        ]
        self.assertEqual(len(scope_dds), 1)
        init_labels = [lbl for lbl, _ in (scope_dds[0].choices or [])]
        self.assertNotIn("學習資料夾：統計學", init_labels)
        self.assertEqual(scope_dds[0].value, SCOPE_GLOBAL_VAL)

        # 新訪客進入頁面：絕不可看到全域「統計學」資料夾
        enter_res = cbs["_on_page_enter_with_ident"](
            SCOPE_GLOBAL_VAL, None, SUBJECT_ALL_FILTER_VAL, None, None, "", self.guest_1
        )
        scope_upd = enter_res[0]
        scope_labels = [lbl for lbl, _ in scope_upd["choices"]]
        self.assertEqual(scope_labels, ["全域教材與紀錄（不限定資料夾）"])
        self.assertEqual(scope_upd["value"], SCOPE_GLOBAL_VAL)
        self.assertEqual(enter_res[1]["choices"], [])  # 科目為空
        self.assertEqual(enter_res[7]["choices"], [])  # 歷史複習為空

        # 範圍切換與重新整理同樣看不到全域「統計學」
        sc_res = cbs["_scoped_scope_change"](self.global_ws["workspace_id"], self.guest_1)
        self.assertEqual([lbl for lbl, _ in sc_res[0]["choices"]], ["全域教材與紀錄（不限定資料夾）"])
        self.assertEqual(sc_res[0]["value"], SCOPE_GLOBAL_VAL)

        ref_res = cbs["_scoped_refresh_list"](
            SCOPE_GLOBAL_VAL, None, SUBJECT_ALL_FILTER_VAL, None, None, self.guest_1
        )
        self.assertEqual([lbl for lbl, _ in ref_res[0]["choices"]], ["全域教材與紀錄（不限定資料夾）"])

    def test_02_guest_and_google_users_see_only_own_workspaces_and_never_pollute_singleton(self):
        _, ctrl, cbs = self._build_wired_panel()
        orig_rev = ctrl._review_service
        orig_ws = ctrl.workspace_service
        orig_tax = ctrl.taxonomy_service
        orig_owner = ctrl.owner_user_id

        # Guest 1 與 Google User A 各自建立專屬資料夾
        stack_g1 = build_user_practice_stack(self.guest_1, base_data_dir=self.base_data_dir)
        ws_g1 = stack_g1["workspace_service"].create_workspace(name="訪客微積分", owner_user_id="guest-cr1111")["workspace"]

        stack_a = build_user_practice_stack(self.user_a, base_data_dir=self.base_data_dir)
        ws_a = stack_a["workspace_service"].create_workspace(name="Alice 線性代數", owner_user_id="usr-cr-a01")["workspace"]

        # Guest 1 僅看到「訪客微積分」
        g1_enter = cbs["_on_page_enter_with_ident"](
            SCOPE_GLOBAL_VAL, None, SUBJECT_ALL_FILTER_VAL, None, None, "", self.guest_1
        )
        g1_labels = [lbl for lbl, _ in g1_enter[0]["choices"]]
        self.assertIn("學習資料夾：訪客微積分", g1_labels)
        self.assertNotIn("學習資料夾：統計學", g1_labels)
        self.assertNotIn("學習資料夾：Alice 線性代數", g1_labels)

        # Guest 2 什麼資料夾都看不到
        g2_enter = cbs["_on_page_enter_with_ident"](
            ws_g1["workspace_id"], None, SUBJECT_ALL_FILTER_VAL, None, None, "", self.guest_2
        )
        self.assertEqual([lbl for lbl, _ in g2_enter[0]["choices"]], ["全域教材與紀錄（不限定資料夾）"])

        # Google User A 僅看到「Alice 線性代數」
        a_enter = cbs["_on_page_enter_with_ident"](
            SCOPE_GLOBAL_VAL, None, SUBJECT_ALL_FILTER_VAL, None, None, "", self.user_a
        )
        a_labels = [lbl for lbl, _ in a_enter[0]["choices"]]
        self.assertIn("學習資料夾：Alice 線性代數", a_labels)
        self.assertNotIn("學習資料夾：統計學", a_labels)
        self.assertNotIn("學習資料夾：訪客微積分", a_labels)

        # Google User B 看不到 Alice 的資料夾，也看不到全域「統計學」
        b_enter = cbs["_on_page_enter_with_ident"](
            ws_a["workspace_id"], None, SUBJECT_ALL_FILTER_VAL, None, None, "", self.user_b
        )
        self.assertEqual([lbl for lbl, _ in b_enter[0]["choices"]], ["全域教材與紀錄（不限定資料夾）"])

        # 共享單例屬性完全未被覆寫
        self.assertIs(ctrl._review_service, orig_rev)
        self.assertIs(ctrl.workspace_service, orig_ws)
        self.assertIs(ctrl.taxonomy_service, orig_tax)
        self.assertEqual(ctrl.owner_user_id, orig_owner)

    def test_03_generate_practice_submit_delete_strictly_isolated_per_identity(self):
        _, ctrl, cbs = self._build_wired_panel()

        # 為 Google User A 準備教材（存入 data/users/usr-cr-a01/materials/）
        ctx_a = UserStorageContext.from_identity(self.user_a, base_data_dir=self.base_data_dir)
        mid_a = _seed_user_material(
            ctx_a,
            title="econ_ch1",
            subject="經濟學",
            content="Consumer surplus is the difference between willingness to pay and actual price. Marginal utility diminishes as consumption increases.",
        )

        # 1. User A 產生章節複習（離線本地規則模式，絕不呼叫真實雲端 API）
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}, clear=False):
            gen_res = cbs["_scoped_generate_review"](
                SCOPE_GLOBAL_VAL,
                "經濟學",
                CHAPTER_NONE_VAL,
                "Consumer surplus",
                [mid_a],
                "",
                "",
                "經濟學第一章複習",
                True,
                SUBJECT_ALL_FILTER_VAL,
                "",
                self.user_a,
            )
        review_id_a = gen_res[7]["value"]
        self.assertTrue(bool(review_id_a))
        # 確認寫入 User A 專屬目錄，而非全域 sentinel
        self.assertTrue(
            os.path.isdir(os.path.join(self.base_data_dir, "users", "usr-cr-a01", "chapter_reviews"))
        )
        self.assertEqual(len(self.global_review_svc.list_reviews()), 0)

        # User B 無法看到、預覽或刪除 User A 的複習
        b_enter = cbs["_on_page_enter_with_ident"](
            SCOPE_GLOBAL_VAL, None, SUBJECT_ALL_FILTER_VAL, review_id_a, None, "", self.user_b
        )
        self.assertEqual(b_enter[7]["choices"], [])
        self.assertIsNone(b_enter[7]["value"])

        b_doc_status, b_doc_html = cbs["_scoped_render_learning_document"](
            SCOPE_GLOBAL_VAL, review_id_a, self.user_b
        )
        self.assertIn("無法載入", b_doc_status)
        self.assertEqual(b_doc_html, "")

        b_del_req = cbs["_scoped_request_delete"](SCOPE_GLOBAL_VAL, review_id_a, self.user_b)
        self.assertFalse(b_del_req[0]["visible"])

        # 2. User A 產生頁內複習練習題並作答（寫入 User A 專屬 ai_practice / practice，離線不呼真 API）
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}, clear=False):
            prac_res = cbs["_scoped_generate_practice"](
                SCOPE_GLOBAL_VAL, review_id_a, 2, "基礎", ["選擇題"], "", self.user_a
            )
            prac_state_a = prac_res[0]
            self.assertEqual(prac_state_a.get("review_id"), review_id_a)
            questions_a = prac_state_a.get("questions") or []
            if questions_a:
                first_q = questions_a[0]
                first_opt = (first_q.get("options") or ["A"])[0]
                sub_res = cbs["_scoped_submit_answer"](
                    SCOPE_GLOBAL_VAL, prac_state_a, first_opt, None, "", "", self.user_a
                )
                self.assertIn("已完成批改", str(sub_res[2]))

            # User B 嘗試以 User A 的 review_id 產生練習題必須被拒絕
            prac_b = cbs["_scoped_generate_practice"](
                SCOPE_GLOBAL_VAL, review_id_a, 2, "基礎", ["選擇題"], "", self.user_b
            )
            self.assertEqual(prac_b[0].get("questions"), [])

        # 3. User A 執行兩步刪除
        req_del_a = cbs["_scoped_request_delete"](SCOPE_GLOBAL_VAL, review_id_a, self.user_a)
        self.assertTrue(req_del_a[0]["visible"])
        self.assertEqual(req_del_a[2], review_id_a)

        conf_del_a = cbs["_scoped_confirm_delete"](
            SCOPE_GLOBAL_VAL, "經濟學", SUBJECT_ALL_FILTER_VAL, review_id_a, self.user_a
        )
        self.assertEqual(conf_del_a[7]["choices"], [])

    def test_04_invalid_identity_returns_safe_empty_and_never_reads_or_writes_global(self):
        _, ctrl, cbs = self._build_wired_panel()
        invalid_idents = [
            None,
            {},
            {"is_authenticated": True, "user_id": ""},
            {"is_authenticated": True, "user_id": "default"},
            {"is_authenticated": False, "guest_session_id": ""},
            {"is_authenticated": False, "guest_session_id": "../local"},
        ]
        for bad in invalid_idents:
            ent = cbs["_on_page_enter_with_ident"](
                self.global_ws["workspace_id"], None, SUBJECT_ALL_FILTER_VAL, None, None, "", bad
            )
            self.assertEqual([lbl for lbl, _ in ent[0]["choices"]], ["全域教材與紀錄（不限定資料夾）"])
            self.assertEqual(ent[1]["choices"], [])
            self.assertEqual(ent[7]["choices"], [])

            gen = cbs["_scoped_generate_review"](
                SCOPE_GLOBAL_VAL, "統計學", CHAPTER_NONE_VAL, "ch1", [], "", "", "", True, SUBJECT_ALL_FILTER_VAL, "", bad
            )
            self.assertIn("尚未完成使用者身分確認", str(gen[8]))

            prac = cbs["_scoped_generate_practice"](
                SCOPE_GLOBAL_VAL, "any-id", 2, "基礎", ["選擇題"], "", bad
            )
            self.assertIn("尚未完成使用者身分確認", str(prac[2]))

            req_del = cbs["_scoped_request_delete"](SCOPE_GLOBAL_VAL, "any-id", bad)
            self.assertFalse(req_del[0]["visible"])
            self.assertIn("尚未完成使用者身分確認", str(req_del[3]))

            doc_st, doc_html = cbs["_scoped_render_learning_document"](SCOPE_GLOBAL_VAL, "any-id", bad)
            self.assertIn("尚未完成使用者身分確認", doc_st)
            self.assertEqual(doc_html, "")

            pdf_st, pdf_file = cbs["_scoped_export_pdf"](SCOPE_GLOBAL_VAL, "any-id", bad)
            self.assertIn("尚未完成使用者身分確認", pdf_st)
            self.assertFalse(pdf_file["visible"])

        self.assertEqual(len(self.global_review_svc.list_reviews()), 0)

    def test_05_build_app_intact_and_all_chapter_review_callbacks_wired(self):
        app_blocks = build_app()
        self.assertIsNotNone(app_blocks)
        cbs = _collect_wired_callbacks(app_blocks)
        for fn_name in (
            "_scoped_scope_change",
            "_scoped_subject_change",
            "_scoped_generate_review",
            "_scoped_filter_subject",
            "_scoped_select_review",
            "_scoped_refresh_list",
            "_scoped_request_delete",
            "_scoped_confirm_delete",
            "_scoped_generate_practice",
            "_scoped_load_linked_practice",
            "_scoped_navigate_prev",
            "_scoped_navigate_next",
            "_scoped_submit_answer",
            "_scoped_render_learning_document",
            "_scoped_export_pdf",
        ):
            self.assertIn(fn_name, cbs)


if __name__ == "__main__":
    unittest.main()
