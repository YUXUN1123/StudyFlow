import os
import tempfile
import unittest

from app import build_app
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.practice_service import PracticeService
from src.data.user_storage_context import UserStorageContext
from src.data.wrong_question_service import WrongQuestionService


class TestPracticeMistakesUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-pr-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-pr-b02"}
        self.guest_a = {"is_authenticated": False, "guest_session_id": "guest-pra111"}
        self.guest_b = {"is_authenticated": False, "guest_session_id": "guest-prb222"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_services(self, identity):
        ctx = UserStorageContext.from_identity(identity, base_data_dir=self.tmpdir.name)
        p_dir = ctx.get_path("practice", ensure_dir=True)
        ai_dir = ctx.get_path("ai_practice", ensure_dir=True)
        w_svc = WrongQuestionService(storage_file=os.path.join(p_dir, "wrong_questions.json"))
        ai_repo = JsonAIPracticeRepository(storage_dir=ai_dir)
        p_svc = PracticeService(
            answers_file=os.path.join(p_dir, "question_answers.json"),
            records_file=os.path.join(p_dir, "practice_records.json"),
            wrong_question_service=w_svc,
            ai_practice_repository=ai_repo,
        )
        return p_svc, w_svc, ai_repo

    def test_01_practice_answers_ai_and_wrong_questions_isolated_across_users(self):
        p_a, w_a, ai_a = self._make_services(self.user_a)
        p_b, w_b, ai_b = self._make_services(self.user_b)

        p_a.set_answer_key(exam_id="ex-1", question_id="q-1", correct_answer="A", is_verified=True)
        w_a.record_wrong_question(
            exam_id="ex-1",
            question_id="q-1",
            subject="資安",
            last_user_answer="B",
        )
        self.assertIsNotNone(p_a.get_answer_key("ex-1", "q-1"))
        self.assertEqual(len(w_a.list_wrong_questions()), 1)

        # 使用者 B 看不到使用者 A 的答案鍵與錯題
        self.assertIsNone(p_b.get_answer_key("ex-1", "q-1"))
        self.assertEqual(len(w_b.list_wrong_questions()), 0)

        # 使用者 A 重新建立 Service 後仍可讀取
        p_a2, w_a2, _ = self._make_services(self.user_a)
        self.assertIsNotNone(p_a2.get_answer_key("ex-1", "q-1"))
        self.assertEqual(len(w_a2.list_wrong_questions()), 1)

    def test_02_guests_isolated_and_build_app(self):
        _, w_ga, _ = self._make_services(self.guest_a)
        _, w_gb, _ = self._make_services(self.guest_b)
        w_ga.record_wrong_question(
            exam_id="ex-g",
            question_id="q-g1",
            subject="網程",
            last_user_answer="B",
        )
        self.assertEqual(len(w_ga.list_wrong_questions()), 1)
        self.assertEqual(len(w_gb.list_wrong_questions()), 0)
        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
