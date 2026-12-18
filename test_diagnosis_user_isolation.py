import os
import tempfile
import unittest

from app import build_app
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.ui.pages.diagnosis import LearningDiagnosisController
from src.data.practice_service import PracticeService
from src.data.user_storage_context import UserStorageContext
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService


class TestDiagnosisUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-dg-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-dg-b02"}
        self.guest_a = {"is_authenticated": False, "guest_session_id": "guest-dga111"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_diag(self, identity):
        ctx = UserStorageContext.from_identity(identity, base_data_dir=self.tmpdir.name)
        ws = WorkspaceService(repository=JsonWorkspaceRepository(storage_dir=ctx.get_path("workspaces", ensure_dir=True)))
        p_dir = ctx.get_path("practice", ensure_dir=True)
        w = WrongQuestionService(storage_file=os.path.join(p_dir, "wrong_questions.json"))
        p = PracticeService(
            answers_file=os.path.join(p_dir, "question_answers.json"),
            records_file=os.path.join(p_dir, "practice_records.json"),
            wrong_question_service=w,
            ai_practice_repository=JsonAIPracticeRepository(storage_dir=ctx.get_path("ai_practice", ensure_dir=True)),
            workspace_service=ws,
        )
        from src.data.learning_diagnosis_service import LearningDiagnosisService
        return LearningDiagnosisController(
            diagnosis_service=LearningDiagnosisService(
                practice_service=p, wrong_question_service=w, workspace_service=ws
            )
        ), w

    def test_01_new_user_and_guest_diagnosis_zero_and_isolated(self):
        diag_a, wrong_a = self._make_diag(self.user_a)
        diag_b, _ = self._make_diag(self.user_b)
        diag_g, _ = self._make_diag(self.guest_a)

        wrong_a.record_wrong_question("ex-1", "q-1", subject="統計學", last_user_answer="B")

        rep_b = str(diag_b.build_view())
        rep_g = str(diag_g.build_view())
        self.assertNotIn("統計學", rep_b)
        self.assertNotIn("統計學", rep_g)

        rep_a = str(diag_a.build_view())
        self.assertIn("統計學", rep_a)

    def test_02_build_app_intact(self):
        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
