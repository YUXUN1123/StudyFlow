import os
import tempfile
import unittest

from src.data.user_storage_context import UserStorageContext


class TestUserStorageContext(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_authenticated_users_isolated_and_deterministic(self):
        ctx_a1 = UserStorageContext.from_identity(
            {"is_authenticated": True, "user_id": "usr-aaa111"},
            base_data_dir=self.tmpdir.name,
        )
        ctx_a2 = UserStorageContext.from_identity(
            {"is_authenticated": True, "user_id": "usr-aaa111"},
            base_data_dir=self.tmpdir.name,
        )
        ctx_b = UserStorageContext.from_identity(
            {"is_authenticated": True, "user_id": "usr-bbb222"},
            base_data_dir=self.tmpdir.name,
        )
        self.assertEqual(ctx_a1.user_type, "authenticated")
        self.assertEqual(ctx_a1.effective_owner_id, "usr-aaa111")
        self.assertEqual(ctx_a1.root_dir, ctx_a2.root_dir)
        self.assertNotEqual(ctx_a1.root_dir, ctx_b.root_dir)
        self.assertTrue(ctx_a1.root_dir.endswith(os.path.join("users", "usr-aaa111")))

    def test_02_guests_isolated_from_each_other_and_authenticated_users(self):
        g1 = UserStorageContext.from_identity(
            {"is_authenticated": False, "guest_session_id": "guest-1111aaaa"},
            base_data_dir=self.tmpdir.name,
        )
        g2 = UserStorageContext.from_identity(
            {"is_authenticated": False, "guest_session_id": "guest-2222bbbb"},
            base_data_dir=self.tmpdir.name,
        )
        u1 = UserStorageContext.from_identity(
            {"is_authenticated": True, "user_id": "usr-1111aaaa"},
            base_data_dir=self.tmpdir.name,
        )
        self.assertEqual(g1.user_type, "guest")
        self.assertNotEqual(g1.root_dir, g2.root_dir)
        self.assertNotEqual(g1.root_dir, u1.root_dir)
        self.assertTrue(g1.root_dir.endswith(os.path.join("guest_sessions", "guest-1111aaaa")))

    def test_03_missing_or_invalid_identity_rejected_no_default_fallback(self):
        for bad in (
            None,
            {},
            {"is_authenticated": True, "user_id": ""},
            {"is_authenticated": True, "user_id": "default"},
            {"is_authenticated": True, "user_id": "../escape"},
            {"is_authenticated": False, "guest_session_id": ""},
            {"is_authenticated": False, "guest_session_id": "not-a-guest"},
            {"is_authenticated": False, "guest_session_id": "guest-../bad"},
        ):
            with self.assertRaises(ValueError):
                UserStorageContext.from_identity(bad, base_data_dir=self.tmpdir.name)

    def test_04_path_traversal_rejected_and_existing_files_preserved(self):
        ctx = UserStorageContext.from_identity(
            {"is_authenticated": True, "user_id": "usr-safe01"},
            base_data_dir=self.tmpdir.name,
        )
        notes_dir = ctx.get_path("study_notes", ensure_dir=True)
        marker = os.path.join(notes_dir, "keep.txt")
        with open(marker, "w", encoding="utf-8") as f:
            f.write("keep-me")

        # 重建同身分 Context 不得刪除或覆蓋既有檔案
        ctx_again = UserStorageContext.from_identity(
            {"is_authenticated": True, "user_id": "usr-safe01"},
            base_data_dir=self.tmpdir.name,
        )
        self.assertTrue(os.path.exists(marker))
        with open(marker, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "keep-me")

        # 路徑穿越與越界路徑必須拒絕
        with self.assertRaises(ValueError):
            ctx_again.get_path("..", "other")
        with self.assertRaises(ValueError):
            ctx_again.ensure_within_root(os.path.join(self.tmpdir.name, "users", "usr-other"))


if __name__ == "__main__":
    unittest.main()
