import os
import tempfile
import unittest

from src.data.material_knowledge_models import build_material_knowledge_pack
from src.data.study_note_models import build_study_note_bundle
from src.data.chapter_review_models import build_chapter_review_bundle
from src.data.study_note_service import StudyNoteNotFoundError
from src.data.chapter_review_service import ChapterReviewNotFoundError
from src.ui.pages.study_notes_panel import StudyNotesUIController
from src.ui.pages.chapter_review_panel import ChapterReviewUIController


class TestLearningContentUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-lc-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-lc-b02"}
        self.guest_a = {"is_authenticated": False, "guest_session_id": "guest-lca1111"}
        self.guest_b = {"is_authenticated": False, "guest_session_id": "guest-lcb2222"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_study_notes_and_mkp_isolated_across_users_and_guests(self):
        ctrl = StudyNotesUIController()
        svc_a, oid_a = ctrl.resolve_user_services(self.user_a, base_data_dir=self.tmpdir.name)
        svc_b, oid_b = ctrl.resolve_user_services(self.user_b, base_data_dir=self.tmpdir.name)

        # 儲存 StudyNote 與 MKP 至使用者 A
        note_a = build_study_note_bundle(
            {
                "note_id": "note-a001",
                "owner_user_id": oid_a,
                "subject_name": "資安",
                "material_ids": ["m1"],
                "title": "Alice Note",
            },
            structured_content={},
        )
        svc_a.repository.save_note(note_a)

        mkp_a = build_material_knowledge_pack(
            {
                "pack_id": "mkp-a001",
                "owner_user_id": oid_a,
                "subject_name": "資安",
                "material_ids": ["m1"],
            }
        )
        svc_a._knowledge_service.repository.save_pack(mkp_a)

        # 使用者 A 重新載入仍可取得
        ctrl2 = StudyNotesUIController()
        svc_a2, oid_a2 = ctrl2.resolve_user_services(self.user_a, base_data_dir=self.tmpdir.name)
        self.assertEqual(len(svc_a2.list_notes(owner_user_id=oid_a2)), 1)
        self.assertTrue(os.path.exists(os.path.join(self.tmpdir.name, "users", "usr-lc-a01", "knowledge_packs", "packs", "mkp-a001.json")))

        # 使用者 B 看不到也無法透過 ID 讀取
        self.assertEqual(len(svc_b.list_notes(owner_user_id=oid_b)), 0)
        with self.assertRaises(StudyNoteNotFoundError):
            svc_b.get_note("note-a001")
        self.assertFalse(os.path.exists(os.path.join(self.tmpdir.name, "users", "usr-lc-b02", "knowledge_packs", "packs", "mkp-a001.json")))

        # 訪客 A、B 隔離
        svc_ga, oid_ga = ctrl.resolve_user_services(self.guest_a, base_data_dir=self.tmpdir.name)
        svc_gb, oid_gb = ctrl.resolve_user_services(self.guest_b, base_data_dir=self.tmpdir.name)
        note_ga = build_study_note_bundle(
            {
                "note_id": "note-ga01",
                "owner_user_id": oid_ga,
                "subject_name": "網程",
                "material_ids": ["m2"],
                "title": "Guest A Note",
            },
            structured_content={},
        )
        svc_ga.repository.save_note(note_ga)
        self.assertEqual(len(svc_ga.list_notes(owner_user_id=oid_ga)), 1)
        self.assertEqual(len(svc_gb.list_notes(owner_user_id=oid_gb)), 0)

    def test_02_chapter_review_isolated_across_users(self):
        ctrl = ChapterReviewUIController()
        cr_a, oid_a = ctrl.resolve_user_services(self.user_a, base_data_dir=self.tmpdir.name)
        cr_b, oid_b = ctrl.resolve_user_services(self.user_b, base_data_dir=self.tmpdir.name)

        rec_a = build_chapter_review_bundle(
            {
                "review_id": "rev-a001",
                "owner_user_id": oid_a,
                "subject_name": "資安",
                "chapter_name": "SQLi",
                "material_ids": ["m1"],
            }
        )
        cr_a.repository.save_review(rec_a)

        self.assertEqual(len(cr_a.list_reviews(owner_user_id=oid_a)), 1)
        self.assertEqual(len(cr_b.list_reviews(owner_user_id=oid_b)), 0)
        with self.assertRaises(ChapterReviewNotFoundError):
            cr_b.get_review("rev-a001")
        self.assertTrue(os.path.isdir(os.path.join(self.tmpdir.name, "users", "usr-lc-a01", "chapter_reviews")))


if __name__ == "__main__":
    unittest.main()
