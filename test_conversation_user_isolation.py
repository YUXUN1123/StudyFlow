import os
import tempfile
import unittest
from typing import Any, Dict, List

import gradio as gr

from app import build_app
from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import ConversationService
from src.data.guest_cleanup_service import delete_guest_session_data
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_service import TaxonomyService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.ui.pages.ai_assistant import (
    AIAssistantController,
    HISTORY_PAGE_SIZE,
    SUBJECT_UNSPECIFIED_VALUE,
    render_ai_assistant_page,
)


class _FakeQAService:
    """離線模擬 QAService：可控制成功或失敗，不呼叫任何真實雲端 API。"""

    def __init__(self) -> None:
        self.should_fail = False
        self.calls: List[Dict[str, Any]] = []

    def answer_question(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self.should_fail:
            raise RuntimeError("模擬暫時性失敗")
        q = str(kwargs.get("question") or "").strip()
        return {
            "status": "gemini_success",
            "mode": kwargs.get("mode", "free_tutor"),
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": kwargs.get("provider") or "gemini",
            "model": kwargs.get("model") or "mock-model",
            "intent": {"question_types": ["concept"]},
            "quality_check": {"overall_status": "pass"},
            "used_gemini": True,
            "answer": f"模擬回答：{q}",
            "sources": [],
        }


def _collect_wired_callbacks(blocks: gr.Blocks) -> Dict[str, Any]:
    """從 Gradio Blocks 抽出所有已註冊之 Python callback（依函式名稱索引）。"""
    found: Dict[str, Any] = {}
    fns = getattr(blocks, "fns", {}) or {}
    for _, dep in fns.items():
        fn = getattr(dep, "fn", None)
        if callable(fn):
            name = getattr(fn, "__name__", "")
            if name:
                found[name] = fn
    return found


class TestConversationUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_data_dir = os.path.join(self.tmpdir.name, "isolated_data")
        self.global_sentinel_dir = os.path.join(self.tmpdir.name, "sentinel_global")
        os.makedirs(self.base_data_dir, exist_ok=True)
        os.makedirs(self.global_sentinel_dir, exist_ok=True)

        # 建立帶有舊資料的「模擬全域 ConversationService / WorkspaceService / TaxonomyService」
        # 用以嚴格驗證：任何使用者／訪客／無效身分皆絕不可讀取或寫入此全域實例，也不得修改其屬性
        self.global_conv_dir = os.path.join(self.global_sentinel_dir, "conversations")
        self.global_ws_dir = os.path.join(self.global_sentinel_dir, "workspaces")
        self.global_tax_dir = os.path.join(self.global_sentinel_dir, "taxonomy")
        self.global_conv_svc = ConversationService(
            repository=JsonConversationRepository(storage_dir=self.global_conv_dir)
        )
        self.global_ws_svc = WorkspaceService(
            repository=JsonWorkspaceRepository(storage_dir=self.global_ws_dir),
            conversation_service=self.global_conv_svc,
        )
        self.global_tax_svc = TaxonomyService(
            repository=JsonTaxonomyRepository(storage_dir=self.global_tax_dir),
            workspace_validator=self.global_ws_svc.is_active_workspace,
        )
        self.global_conv_svc.set_taxonomy_service(self.global_tax_svc)
        sentinel = self.global_conv_svc.create_conversation(title="全域舊對話：邊際成本")
        self.sentinel_cid = sentinel["conversation"]["conversation_id"]

        self.fake_qa = _FakeQAService()
        self.user_a = {"is_authenticated": True, "user_id": "usr-conv-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-conv-b02"}
        self.guest_1 = {"is_authenticated": False, "guest_session_id": "guest-gid1111"}
        self.guest_2 = {"is_authenticated": False, "guest_session_id": "guest-gid2222"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def _build_wired_page(self):
        ctrl = AIAssistantController(
            conversation_service=self.global_conv_svc,
            workspace_service=self.global_ws_svc,
            taxonomy_service=self.global_tax_svc,
            qa_service=self.fake_qa,
            base_data_dir=self.base_data_dir,
        )
        with gr.Blocks() as demo:
            ident_state = gr.State(value=None)
            enter_tok = gr.State(value=0)
            ai_sid = gr.State(value="")
            render_ai_assistant_page(
                app_blocks=demo,
                controller=ctrl,
                page_enter_token=enter_tok,
                ai_session_id_state=ai_sid,
                auth_identity_state=ident_state,
            )
        cbs = _collect_wired_callbacks(demo)
        return demo, ctrl, cbs

    @staticmethod
    def _default_hist_state():
        return {
            "status": "active",
            "subject": "__ALL__",
            "visible_limit": HISTORY_PAGE_SIZE,
        }

    def test_01_guest_gid1_writes_own_dir_and_never_global_or_data_local(self):
        demo, ctrl, cbs = self._build_wired_page()
        # 確認已移除未帶身分的 _on_app_load_all，app_blocks.load 絕不在身分未解析前讀取全域對話
        self.assertNotIn("_on_app_load_all", cbs)

        submit_fn = cbs["_scoped_submit"]
        res = submit_fn(
            "",
            None,
            None,
            None,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "free_tutor",
            "platform",
            "openai",
            None,
            "",
            "訪客 GID-1 的提問",
            "",
            self.guest_1,
        )
        gid1_cid = res[1]
        self.assertTrue(bool(gid1_cid))
        self.assertIn("訪客 GID-1 的提問", res[6])
        self.assertIn("模擬回答：訪客 GID-1 的提問", res[6])

        # 1. 資料寫入 GID-1 專屬目錄
        gid1_conv_dir = os.path.join(
            self.base_data_dir, "guest_sessions", "guest-gid1111", "conversations"
        )
        self.assertTrue(os.path.isdir(gid1_conv_dir))
        gid1_repo = JsonConversationRepository(storage_dir=gid1_conv_dir)
        self.assertIsNotNone(gid1_repo.load_thread(gid1_cid))

        # 2. 全域 sentinel 目錄完全未被寫入，且共享單例未被覆寫
        self.assertEqual(len(self.global_conv_svc.list_conversations()), 1)
        self.assertIsNone(self.global_conv_svc.get_conversation(gid1_cid))
        self.assertIs(ctrl.conv_service, self.global_conv_svc)
        self.assertIs(ctrl.workspace_service, self.global_ws_svc)
        self.assertIs(ctrl.workspace_service._conversation_service, self.global_conv_svc)

    def test_02_guest_refresh_rotation_to_gid2_and_cleanup_never_reloads_gid1(self):
        _, ctrl, cbs = self._build_wired_page()
        submit_fn = cbs["_scoped_submit"]
        page_enter_fn = cbs["_on_ai_page_enter_with_ident"]
        refresh_hist_fn = cbs["_scoped_refresh_history"]

        # GID-1 建立對話
        res1 = submit_fn(
            "",
            None,
            None,
            None,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "free_tutor",
            "platform",
            "openai",
            None,
            "",
            "GID-1 專屬問題",
            "",
            self.guest_1,
        )
        gid1_cid = res1[1]
        self.assertTrue(bool(gid1_cid))

        # 3. 模擬瀏覽器重整輪換至 GID-2（同時清理 GID-1 目錄）
        cleanup = delete_guest_session_data("guest-gid1111", base_data_dir=self.base_data_dir)
        self.assertTrue(cleanup["deleted"])

        # GID-2 進入 AI 助教（即使前端殘留舊 conv_id 也必須完整重設為空白歡迎畫面）
        enter_gid2 = page_enter_fn(
            "qa",
            0,
            0,
            res1[0],
            self._default_hist_state(),
            None,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "platform",
            "openai",
            None,
            "",
            "free_tutor",
            gid1_cid,
            "",
            self.guest_2,
        )
        self.assertEqual(len(enter_gid2), 29)
        self.assertIsNone(enter_gid2[1])  # active_conv_id_state 重設為 None
        self.assertNotIn("GID-1 專屬問題", str(enter_gid2[6]))  # stream_html 不含舊對話
        self.assertNotIn("全域舊對話", str(enter_gid2[6]))
        self.assertEqual(enter_gid2[19]["choices"], [])  # history_list_radio 清空
        self.assertFalse(enter_gid2[22]["visible"])  # archive_btn 隱藏
        self.assertFalse(enter_gid2[23]["visible"])  # restore_btn 隱藏
        self.assertFalse(enter_gid2[24]["visible"])  # delete_btn 隱藏
        self.assertTrue(enter_gid2[28]["visible"])  # sample_prompts_box 恢復顯示

        # 4. GID-1 清理後，即使重查 GID-1 也不會從記憶體快取還原舊對話
        hist_after_cleanup = refresh_hist_fn("", self._default_hist_state(), None, self.guest_1)
        self.assertEqual(hist_after_cleanup[2]["choices"], [])
        enter_gid1_after_cleanup = page_enter_fn(
            "qa",
            0,
            0,
            "",
            self._default_hist_state(),
            None,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "platform",
            "openai",
            None,
            "",
            "free_tutor",
            gid1_cid,
            "",
            self.guest_1,
        )
        self.assertIsNone(enter_gid1_after_cleanup[1])
        self.assertEqual(enter_gid1_after_cleanup[19]["choices"], [])

    def test_03_google_user_a_persists_after_refresh_and_isolated_from_user_b(self):
        _, ctrl, cbs = self._build_wired_page()
        submit_fn = cbs["_scoped_submit"]
        page_enter_fn = cbs["_on_ai_page_enter_with_ident"]
        select_fn = cbs["_scoped_select_conversation"]
        refresh_hist_fn = cbs["_scoped_refresh_history"]

        # Google 帳號 A 建立對話
        res_a = submit_fn(
            "",
            None,
            None,
            None,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "free_tutor",
            "platform",
            "openai",
            None,
            "",
            "Alice 的機率問題",
            "",
            self.user_a,
        )
        cid_a = res_a[1]
        self.assertTrue(bool(cid_a))
        self.assertTrue(
            os.path.isdir(os.path.join(self.base_data_dir, "users", "usr-conv-a01", "conversations"))
        )

        # 5. 模擬 Google 帳號 A 重新整理瀏覽器（全新 DOM、active_conv_id=None）
        _, _, cbs_reloaded = self._build_wired_page()
        enter_a = cbs_reloaded["_on_ai_page_enter_with_ident"](
            "qa",
            0,
            0,
            "",
            self._default_hist_state(),
            None,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "platform",
            "openai",
            None,
            "",
            "free_tutor",
            None,
            "",
            self.user_a,
        )
        self.assertEqual(enter_a[1], cid_a)
        self.assertIn("Alice 的機率問題", str(enter_a[6]))
        self.assertIn("模擬回答：Alice 的機率問題", str(enter_a[6]))
        self.assertEqual(len(enter_a[19]["choices"]), 1)
        self.assertTrue(enter_a[22]["visible"])  # archive_btn 顯示
        self.assertFalse(enter_a[28]["visible"])  # 有對話時隱藏範例提示

        # 6. Google 帳號 B 無法讀取 A 的對話
        enter_b = page_enter_fn(
            "qa",
            0,
            0,
            "",
            self._default_hist_state(),
            None,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "platform",
            "openai",
            None,
            "",
            "free_tutor",
            cid_a,
            "",
            self.user_b,
        )
        self.assertIsNone(enter_b[1])
        self.assertNotIn("Alice 的機率問題", str(enter_b[6]))
        self.assertEqual(enter_b[19]["choices"], [])

        hist_b = refresh_hist_fn("", self._default_hist_state(), cid_a, self.user_b)
        self.assertEqual(hist_b[2]["choices"], [])

        sel_b = select_fn("", cid_a, self._default_hist_state(), self.user_b)
        self.assertIn("已不存在或已被移除", str(sel_b[7]))

    def test_04_invalid_or_missing_identity_never_falls_back_to_global(self):
        _, ctrl, cbs = self._build_wired_page()
        invalid_idents = [
            None,
            {},
            {"is_authenticated": True, "user_id": ""},
            {"is_authenticated": True, "user_id": "default"},
            {"is_authenticated": False, "guest_session_id": ""},
            {"is_authenticated": False, "guest_session_id": "../local"},
        ]

        for bad_ident in invalid_idents:
            enter_res = cbs["_on_ai_page_enter_with_ident"](
                "qa",
                0,
                0,
                "",
                self._default_hist_state(),
                None,
                SUBJECT_UNSPECIFIED_VALUE,
                "__ALL__",
                "platform",
                "openai",
                None,
                "",
                "free_tutor",
                self.sentinel_cid,
                "",
                bad_ident,
            )
            self.assertIsNone(enter_res[1])
            self.assertNotIn("全域舊對話", str(enter_res[6]))
            self.assertEqual(enter_res[19]["choices"], [])
            self.assertFalse(enter_res[22]["visible"])
            self.assertTrue(enter_res[28]["visible"])

            sub_res = cbs["_scoped_submit"](
                "",
                None,
                None,
                None,
                SUBJECT_UNSPECIFIED_VALUE,
                "__ALL__",
                "free_tutor",
                "platform",
                "openai",
                None,
                "",
                "不應寫入全域的問題",
                "",
                bad_ident,
            )
            self.assertIsNone(sub_res[1])
            self.assertIn("尚未完成使用者身分確認", str(sub_res[7]))

            hist_res = cbs["_scoped_refresh_history"](
                "", self._default_hist_state(), self.sentinel_cid, bad_ident
            )
            self.assertEqual(hist_res[2]["choices"], [])

            sel_res = cbs["_scoped_select_conversation"](
                "", self.sentinel_cid, self._default_hist_state(), bad_ident
            )
            self.assertIsNone(sel_res[1])
            self.assertNotIn("全域舊對話", str(sel_res[6]))

        # 全域 sentinel 對話數仍為 1，完全未遭寫入或修改
        self.assertEqual(len(self.global_conv_svc.list_conversations()), 1)

    def test_05_submit_retry_archive_restore_delete_history_all_scoped(self):
        _, ctrl, cbs = self._build_wired_page()

        # 1) 失敗提交 → 觸發 retry_btn 流程（嚴格於 user_a 範圍內重試）
        self.fake_qa.should_fail = True
        fail_res = cbs["_scoped_submit"](
            "",
            None,
            None,
            None,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "free_tutor",
            "platform",
            "openai",
            None,
            "",
            "需要重試的問題",
            "",
            self.user_a,
        )
        sid_a = fail_res[0]
        cid_a = fail_res[1]
        failed_req = fail_res[4]
        self.assertTrue(bool(cid_a))
        self.assertIsNotNone(failed_req)

        self.fake_qa.should_fail = False
        retry_res = cbs["_scoped_retry"](
            sid_a,
            failed_req,
            SUBJECT_UNSPECIFIED_VALUE,
            "__ALL__",
            "free_tutor",
            "platform",
            "openai",
            None,
            "",
            "",
            self.user_a,
        )
        self.assertEqual(retry_res[1], cid_a)
        self.assertIn("模擬回答：需要重試的問題", str(retry_res[6]))

        # 確認 user_b 看不到這筆重試結果
        hist_b = cbs["_scoped_refresh_history"]("", self._default_hist_state(), None, self.user_b)
        self.assertEqual(hist_b[2]["choices"], [])

        # 2) 封存（archive）→ 查詢已封存（history filter）→ 還原（restore）
        arch_res = cbs["_scoped_archive_conversation"](
            sid_a, cid_a, self._default_hist_state(), self.user_a
        )
        # 封存後 active 列表為空
        self.assertEqual(arch_res[14]["choices"], [])
        archived_hist = cbs["_scoped_history_filter_change"](
            sid_a, "archived", "__ALL__", None, self.user_a
        )
        self.assertEqual(len(archived_hist[2]["choices"]), 1)

        # 選取已封存對話並還原
        sel_arch = cbs["_scoped_select_conversation"](
            sid_a, cid_a, archived_hist[0], self.user_a
        )
        self.assertEqual(sel_arch[1], cid_a)

        rest_res = cbs["_scoped_restore_conversation"](
            sid_a, cid_a, archived_hist[0], self.user_a
        )
        self.assertEqual(rest_res[1], cid_a)
        active_hist = cbs["_scoped_history_filter_change"](
            sid_a, "active", "__ALL__", cid_a, self.user_a
        )
        self.assertEqual(len(active_hist[2]["choices"]), 1)

        # 3) 兩步軟刪除（request_delete → confirm_delete）
        req_del = cbs["_scoped_request_delete"](sid_a, cid_a, self.user_a)
        self.assertEqual(req_del[1], cid_a)
        self.assertTrue(req_del[2]["visible"])

        # user_b 嘗試刪除 user_a 的對話：必須失敗且不影響 user_a
        b_del = cbs["_scoped_confirm_delete"](
            "", cid_a, cid_a, self._default_hist_state(), self.user_b
        )
        self.assertEqual(b_del[14]["choices"], [])
        still_exists_a = cbs["_scoped_refresh_history"](
            sid_a, self._default_hist_state(), cid_a, self.user_a
        )
        self.assertEqual(len(still_exists_a[2]["choices"]), 1)

        # user_a 正式確認刪除
        conf_del = cbs["_scoped_confirm_delete"](
            sid_a, cid_a, cid_a, self._default_hist_state(), self.user_a
        )
        self.assertIsNone(conf_del[1])
        self.assertEqual(conf_del[14]["choices"], [])

        # 4) 確認 load_more 也在身分範圍內正常執行
        lm_res = cbs["_scoped_history_load_more"](
            sid_a, self._default_hist_state(), None, self.user_a
        )
        self.assertEqual(lm_res[2]["choices"], [])

        # 全域 sentinel 對話完全未受任何操作影響
        self.assertIsNotNone(self.global_conv_svc.get_conversation(self.sentinel_cid))
        self.assertEqual(len(self.global_conv_svc.list_conversations()), 1)

    def test_06_multi_user_interleaved_operations_never_mutate_shared_services(self):
        _, ctrl, cbs = self._build_wired_page()
        orig_conv_svc = ctrl.conv_service
        orig_ws_svc = ctrl.workspace_service
        orig_tax_svc = ctrl.taxonomy_service
        orig_ws_attached = orig_ws_svc._conversation_service

        identities = [self.guest_1, self.user_a, self.guest_2, self.user_b]
        created_by_owner: Dict[str, str] = {}

        for idx, ident in enumerate(identities):
            owner = ident.get("user_id") or ident.get("guest_session_id")
            res = cbs["_scoped_submit"](
                "",
                None,
                None,
                None,
                SUBJECT_UNSPECIFIED_VALUE,
                "__ALL__",
                "free_tutor",
                "platform",
                "openai",
                None,
                "",
                f"交錯提問 #{idx} ({owner})",
                "",
                ident,
            )
            created_by_owner[owner] = res[1]

        # 驗證共享單例服務物件與其內部參照完全未被覆寫
        self.assertIs(ctrl.conv_service, orig_conv_svc)
        self.assertIs(ctrl.workspace_service, orig_ws_svc)
        self.assertIs(ctrl.taxonomy_service, orig_tax_svc)
        self.assertIs(orig_ws_svc._conversation_service, orig_ws_attached)

        # 驗證四個身分的歷史清單各自僅有自己的 1 筆對話，互不污染
        for ident in identities:
            owner = ident.get("user_id") or ident.get("guest_session_id")
            hist = cbs["_scoped_refresh_history"]("", self._default_hist_state(), None, ident)
            cids = [val for _, val in hist[2]["choices"]]
            self.assertEqual(cids, [created_by_owner[owner]])

    def test_07_build_app_intact_and_no_unscoped_ai_load(self):
        app_blocks = build_app()
        self.assertIsNotNone(app_blocks)
        cbs = _collect_wired_callbacks(app_blocks)
        self.assertNotIn("_on_app_load_all", cbs)
        self.assertIn("_on_ai_page_enter_with_ident", cbs)
        self.assertIn("_scoped_submit", cbs)
        self.assertIn("_scoped_retry", cbs)
        self.assertIn("_scoped_archive_conversation", cbs)
        self.assertIn("_scoped_restore_conversation", cbs)
        self.assertIn("_scoped_confirm_delete", cbs)
        self.assertIn("_scoped_refresh_history", cbs)


if __name__ == "__main__":
    unittest.main()
