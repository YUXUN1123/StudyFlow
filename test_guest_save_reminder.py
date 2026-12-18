import unittest
from typing import Any, Dict

import gradio as gr

from app import build_app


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


class TestGuestSaveReminder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = build_app()
        cls.cbs = _collect_wired_callbacks(cls.app)

    def test_01_all_reminder_callbacks_wired_in_build_app(self):
        for fn_name in (
            "_on_guest_data_saved",
            "_on_dismiss_guest_reminder",
            "_on_create_plan",
            "on_create_course",
            "_on_ws_mat_upload",
            "_on_ws_exam_upload",
            "_on_upload_material_with_reminder",
            "_on_upload_exam_with_reminder",
        ):
            self.assertIn(fn_name, self.cbs, f"缺少已接線之 callback：{fn_name}")

    def test_02_guest_first_save_shows_once_and_never_repeats_in_same_session(self):
        on_saved = self.cbs["_on_guest_data_saved"]
        on_dismiss = self.cbs["_on_dismiss_guest_reminder"]

        guest_1 = {
            "is_authenticated": False,
            "guest_session_id": "guest-rem111",
            "guest_handoff_token": "signed-handoff-tok-1",
        }

        # 1. 訪客首次成功建立讀書計畫 → 顯示提醒並立即記錄 shown_gid
        box1, html1, shown1 = on_saved(guest_1, "")
        self.assertTrue(box1["visible"])
        self.assertIn("你的學習資料目前暫存在本次訪客工作階段中", html1)
        self.assertIn("使用 Google 帳號登入", html1)
        self.assertIn("/auth/google/login?guest_token=signed-handoff-tok-1", html1)
        self.assertEqual(shown1, "guest-rem111")

        # 2. 即使未按「稍後再說」，同一訪客再次建立課程／上傳教材／上傳考卷 → 不重複顯示
        box2, html2, shown2 = on_saved(guest_1, shown1)
        self.assertEqual(box2, gr.skip())
        self.assertEqual(html2, gr.skip())
        self.assertEqual(shown2, "guest-rem111")

        # 3. 按「稍後再說」立即隱藏，後續再觸發仍不顯示
        box_dis, shown_dis = on_dismiss(guest_1, shown2)
        self.assertFalse(box_dis["visible"])
        self.assertEqual(shown_dis, "guest-rem111")

        box3, html3, shown3 = on_saved(guest_1, shown_dis)
        self.assertEqual(box3, gr.skip())
        self.assertEqual(html3, gr.skip())
        self.assertEqual(shown3, "guest-rem111")

    def test_03_google_user_and_invalid_identity_never_see_reminder(self):
        on_saved = self.cbs["_on_guest_data_saved"]
        google_user = {
            "is_authenticated": True,
            "user_id": "usr-google-01",
            "guest_session_id": "",
        }
        for ident in (google_user, None, {}, {"is_authenticated": False, "guest_session_id": ""}):
            box, _, _ = on_saved(ident, "")
            self.assertFalse(box["visible"])

    def test_04_new_guest_session_after_refresh_can_see_reminder_once(self):
        on_saved = self.cbs["_on_guest_data_saved"]
        guest_2 = {
            "is_authenticated": False,
            "guest_session_id": "guest-rem222",
            "guest_handoff_token": "signed-handoff-tok-2",
        }
        # F5 產生新 guest_session_id 後（即使帶入舊 shown_gid 或清空），新 Session 允許顯示一次
        box_new, html_new, shown_new = on_saved(guest_2, "guest-rem111")
        self.assertTrue(box_new["visible"])
        self.assertIn("/auth/google/login?guest_token=signed-handoff-tok-2", html_new)
        self.assertEqual(shown_new, "guest-rem222")

        # 新 Session 第二次不再顯示
        box_new2, _, _ = on_saved(guest_2, shown_new)
        self.assertEqual(box_new2, gr.skip())


if __name__ == "__main__":
    unittest.main()
