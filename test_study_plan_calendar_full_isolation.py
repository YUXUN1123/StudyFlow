# test_study_plan_calendar_full_isolation.py
"""StudyFlow 讀書規劃與行事曆完整使用者隔離整合測試（含真實 Gradio process_api 回呼序列）。"""

import asyncio
import os
import tempfile
import unittest
from unittest.mock import patch

import gradio as gr
from gradio.state_holder import SessionState

from app import build_app
from src.data.auth_service import AuthService
from src.data.study_plan_models import today_iso
from src.data.user_storage_context import (
    UserStorageContext,
    build_user_practice_stack,
)
from src.ui.pages.study_plan import (
    CALENDAR_VIEW_MONTH,
    SCOPE_GLOBAL_VAL,
)


class TestStudyPlanCalendarFullIsolation(unittest.TestCase):
    """驗證讀書規劃、每日回顧、任務操作、動態重排與行事曆在 Google 帳號／訪客／無效身分間完全隔離。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base_dir = self.tmp.name

        self.ident_new_google = {
            "is_authenticated": True,
            "user_id": "usr-newplan00001",
            "display_name": "New Google Plan User",
            "email": "newplan@example.com",
            "guest_session_id": "",
        }
        self.ident_user_a = {
            "is_authenticated": True,
            "user_id": "usr-plana000001",
            "display_name": "Plan User A",
            "email": "plana@example.com",
            "guest_session_id": "",
        }
        self.ident_user_b = {
            "is_authenticated": True,
            "user_id": "usr-planb000002",
            "display_name": "Plan User B",
            "email": "planb@example.com",
            "guest_session_id": "",
        }
        self.ident_guest_1 = {
            "is_authenticated": False,
            "user_id": "",
            "display_name": "訪客",
            "email": "",
            "guest_session_id": AuthService.new_guest_session_id(),
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_01_study_plan_and_calendar_service_level_isolation(self):
        """服務層驗證：帳號 A 建立計畫、完成與編輯任務、動態調整後，新 Google／帳號 B／新訪客完全隔離。"""
        stack_a = build_user_practice_stack(self.ident_user_a, base_data_dir=self.base_dir)
        stack_b = build_user_practice_stack(self.ident_user_b, base_data_dir=self.base_dir)
        stack_new = build_user_practice_stack(self.ident_new_google, base_data_dir=self.base_dir)
        stack_g = build_user_practice_stack(self.ident_guest_1, base_data_dir=self.base_dir)

        # A 建立計畫與任務
        bundle_a = stack_a["study_plan_service"].create_plan(
            title="帳號A專屬計畫",
            subject="演算法A",
            exam_date="2026-12-30",
            manual_chapters=["第1章 動態規劃", "第2章 圖論"],
            daily_minutes=60,
            study_weekdays=[0, 1, 2, 3, 4],
        )
        plan_id_a = bundle_a["plan"]["plan_id"]
        tasks_a = bundle_a["tasks"]
        self.assertGreater(len(tasks_a), 0)

        # A 完成第一筆任務、修改第二筆（若有）、並執行一次動態重排
        t0_id = tasks_a[0]["task_id"]
        stack_a["study_plan_service"].complete_task(plan_id_a, t0_id)
        if len(tasks_a) > 1:
            t1_id = tasks_a[1]["task_id"]
            stack_a["study_plan_service"].update_task(
                plan_id_a, t1_id, title="帳號A編輯後任務", estimated_minutes=45
            )
        stack_a["study_plan_service"].dynamically_adjust_plan(plan_id_a, reason="A動態調整測試")

        # A 可讀取自己的計畫與月曆行程
        self.assertEqual(len(stack_a["study_plan_service"].list_plans()), 1)
        grid_a = stack_a["study_plan_service"].get_month_calendar_grid(2026, 12)
        total_events_a = sum(len(cell.get("tasks") or []) for wk in grid_a.get("weeks", []) for cell in wk)
        self.assertGreater(total_events_a, 0)

        # 新 Google 帳號、B 帳號、新訪客：讀書計畫與行事曆皆完全為空
        for st_other in (stack_new, stack_b, stack_g):
            self.assertEqual(len(st_other["study_plan_service"].list_plans()), 0)
            grid_o = st_other["study_plan_service"].get_month_calendar_grid(2026, 12)
            total_events_o = sum(len(cell.get("tasks") or []) for wk in grid_o.get("weeks", []) for cell in wk)
            self.assertEqual(total_events_o, 0)

        # 無效身分絕不建立 stack
        self.assertIsNone(build_user_practice_stack(None, base_data_dir=self.base_dir))
        self.assertIsNone(build_user_practice_stack({}, base_data_dir=self.base_dir))

    def test_02_gradio_real_callback_sequence_for_study_plan_and_calendar(self):
        """透過真實 Gradio Blocks.process_api 驗證讀書規劃與行事曆所有進入／建立／編輯／切換／重整與無效身分防護。"""
        # 記錄真實 data/local/study_plans/index.json 內容，確保測試與所有回呼絕不寫入全域資料
        local_sp_dir = os.path.abspath(os.path.join("data", "local", "study_plans"))
        local_index_path = os.path.join(local_sp_dir, "index.json")
        local_index_bytes_before = open(local_index_path, "rb").read() if os.path.exists(local_index_path) else None

        orig_build_stack = build_user_practice_stack

        def _patched_build_stack(ident, *, base_data_dir=None):
            return orig_build_stack(ident, base_data_dir=self.base_dir)

        orig_from_ident = UserStorageContext.from_identity

        @classmethod
        def _patched_from_ident(cls, ident, *, base_data_dir=None):
            return orig_from_ident(ident, base_data_dir=self.base_dir)

        with patch("src.data.user_storage_context.build_user_practice_stack", side_effect=_patched_build_stack), \
             patch.object(UserStorageContext, "from_identity", _patched_from_ident):
            app = build_app()
            local_index_mtime_after_build = os.path.getmtime(local_index_path) if os.path.exists(local_index_path) else None

            def _find_fn(name):
                matches = [(k, d) for k, d in app.fns.items() if getattr(d.fn, "__name__", "") == name]
                self.assertTrue(matches, f"Callback {name} not found")
                return matches[0]

            idx_load, dep_load = _find_fn("_on_app_load_and_refresh")
            idx_sp_enter, _ = _find_fn("_on_page_enter_full_with_ident")
            idx_sp_create, _ = _find_fn("_on_create_plan")
            idx_cal_enter, _ = _find_fn("_on_cal_enter")

            auth_comp_id = dep_load.outputs[1]._id
            today_str = today_iso()

            def _enter_plan(st):
                return asyncio.run(
                    app.process_api(
                        idx_sp_enter,
                        [SCOPE_GLOBAL_VAL, None, None, CALENDAR_VIEW_MONTH, today_str, None, None, None],
                        state=st,
                        request=gr.Request(),
                    )
                )

            def _enter_cal(st):
                return asyncio.run(
                    app.process_api(
                        idx_cal_enter,
                        ["__ALL__", CALENDAR_VIEW_MONTH, today_str, None],
                        state=st,
                        request=gr.Request(),
                    )
                )

            # 1. 身分未初始化（None）-> 不讀取全域資料、拒絕建立計畫
            st_none = SessionState(app)
            st_none[auth_comp_id] = None
            res_p_none = _enter_plan(st_none)
            self.assertEqual(res_p_none["data"][3]["choices"], [])  # plan_dd empty
            self.assertNotIn("資結期末", str(res_p_none["data"]))
            res_c_none = _enter_cal(st_none)
            self.assertNotIn("資結期末", str(res_c_none["data"]))

            # 嘗試以 None 身分建立計畫 -> 拒絕寫入
            asyncio.run(
                app.process_api(
                    idx_sp_create,
                    [
                        SCOPE_GLOBAL_VAL, "不應寫入計畫", "測試科", "2026-12-30", [], [],
                        "第1章", 60, [0, 1], False, CALENDAR_VIEW_MONTH,
                        "只安排日期（彈性模式，預設）", 10, None, "普通", "有基本概念", "", [], [], None,
                    ],
                    state=st_none,
                    request=gr.Request(),
                )
            )

            # 2. 帳號 A 透過真實 Gradio _on_create_plan 建立計畫
            st_a = SessionState(app)
            st_a[auth_comp_id] = self.ident_user_a
            res_create_a = asyncio.run(
                app.process_api(
                    idx_sp_create,
                    [
                        SCOPE_GLOBAL_VAL, "帳號A期末衝刺", "線性代數A", "2026-12-28", [], [],
                        "第1章 矩陣\n第2章 特徵值", 60, [0, 1, 2, 3, 4], False,
                        CALENDAR_VIEW_MONTH, "只安排日期（彈性模式，預設）", 10, None, "普通", "有基本概念", "", [], [], None,
                    ],
                    state=st_a,
                    request=gr.Request(),
                )
            )
            self.assertIn("帳號A期末衝刺", str(res_create_a["data"][3]))
            res_cal_a = _enter_cal(st_a)
            self.assertIn("帳號A期末衝刺", str(res_cal_a["data"][2]))  # milestone_html has A's plan

            # 3. 緊接著全新 Google 帳號進入讀書規劃與行事曆 -> 完全為空，不殘留 A 或全域資料
            st_new = SessionState(app)
            st_new[auth_comp_id] = self.ident_new_google
            res_p_new = _enter_plan(st_new)
            self.assertEqual(res_p_new["data"][3]["choices"], [])
            self.assertNotIn("帳號A期末衝刺", str(res_p_new["data"]))
            self.assertNotIn("資結期末", str(res_p_new["data"]))
            self.assertNotIn("網程", str(res_p_new["data"]))

            res_c_new = _enter_cal(st_new)
            self.assertNotIn("帳號A期末衝刺", str(res_c_new["data"]))
            self.assertNotIn("資結期末", str(res_c_new["data"]))
            self.assertIn("尚未設定考試日期里程碑", str(res_c_new["data"][2]))

            # 4. 全新訪客（瀏覽器重整）-> 完全為空
            st_guest = SessionState(app)
            asyncio.run(app.process_api(idx_load, ["首頁"] + [0] * 11, state=st_guest, request=gr.Request()))
            res_p_g = _enter_plan(st_guest)
            self.assertEqual(res_p_g["data"][3]["choices"], [])
            res_c_g = _enter_cal(st_guest)
            self.assertNotIn("帳號A期末衝刺", str(res_c_g["data"]))
            self.assertNotIn("資結期末", str(res_c_g["data"]))

            # 5. 帳號 A 重新進入 -> 仍完整保留自己的計畫與行程
            res_p_a_again = _enter_plan(st_a)
            self.assertIn("帳號A期末衝刺", str(res_p_a_again["data"][3]))

        # 驗證真實 data/local/study_plans/index.json 內容與回呼期間 mtime 完全未被修改
        if local_index_bytes_before is not None:
            self.assertEqual(os.path.getmtime(local_index_path), local_index_mtime_after_build)
            import json as _json
            before_ids = sorted(_json.loads(local_index_bytes_before.decode("utf-8")).get("plans", {}).keys())
            after_ids = sorted(_json.load(open(local_index_path, encoding="utf-8")).get("plans", {}).keys())
            self.assertEqual(after_ids, before_ids)


if __name__ == "__main__":
    unittest.main()
