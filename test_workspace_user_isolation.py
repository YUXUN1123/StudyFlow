import os
import tempfile
import unittest

from src.ui.pages.courses import CoursesWorkspaceController


class TestWorkspaceUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-alice01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-bob0002"}
        self.guest_a = {"is_authenticated": False, "guest_session_id": "guest-aaaa1111"}
        self.guest_b = {"is_authenticated": False, "guest_session_id": "guest-bbbb2222"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_authenticated_users_isolated_and_persisted(self):
        ctrl = CoursesWorkspaceController()
        ws_a, owner_a = ctrl.resolve_workspace_context(self.user_a, base_data_dir=self.tmpdir.name)
        ws_b, owner_b = ctrl.resolve_workspace_context(self.user_b, base_data_dir=self.tmpdir.name)

        created = ws_a.create_workspace(name="Alice 的演算法", owner_user_id=owner_a)
        wid = created["workspace"]["workspace_id"]

        self.assertEqual(len(ws_a.list_workspaces(owner_user_id=owner_a)), 1)
        self.assertEqual(len(ws_b.list_workspaces(owner_user_id=owner_b)), 0)

        # 模擬重新載入（新建 controller）後仍可讀取與修改、刪除自己的 Workspace
        ctrl2 = CoursesWorkspaceController()
        ws_a2, owner_a2 = ctrl2.resolve_workspace_context(self.user_a, base_data_dir=self.tmpdir.name)
        items = ws_a2.list_workspaces(owner_user_id=owner_a2)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["workspace_id"], wid)

        ws_a2.rename_workspace(wid, new_name="Alice 演算法進階")
        self.assertEqual(ws_a2.get_workspace(wid)["name"], "Alice 演算法進階")

        ws_a2.delete_workspace(wid)
        self.assertEqual(len(ws_a2.list_workspaces(owner_user_id=owner_a2)), 0)

    def test_02_guests_isolated_and_cannot_see_each_other(self):
        ctrl = CoursesWorkspaceController()
        g_a, oid_a = ctrl.resolve_workspace_context(self.guest_a, base_data_dir=self.tmpdir.name)
        g_b, oid_b = ctrl.resolve_workspace_context(self.guest_b, base_data_dir=self.tmpdir.name)

        g_a.create_workspace(name="訪客 A 課程", owner_user_id=oid_a)
        self.assertEqual(len(g_a.list_workspaces(owner_user_id=oid_a)), 1)
        self.assertEqual(len(g_b.list_workspaces(owner_user_id=oid_b)), 0)
        self.assertTrue(os.path.isdir(os.path.join(self.tmpdir.name, "guest_sessions", "guest-aaaa1111", "workspaces")))


if __name__ == "__main__":
    unittest.main()
