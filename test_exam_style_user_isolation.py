import os
import tempfile
import unittest
import pymupdf

from app import build_app
from src.data.exam_service import ExamService, exam_storage_scope
from src.data.question_service import QuestionService
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.ui.pages.exams import resolve_exam_and_style_dirs


class TestExamStyleUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-ex-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-ex-b02"}
        self.guest_a = {"is_authenticated": False, "guest_session_id": "guest-exa111"}
        self.guest_b = {"is_authenticated": False, "guest_session_id": "guest-exb222"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def _dummy_pdf(self, name="exam.pdf"):
        p = os.path.join(self.tmpdir.name, name)
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "1. What is SQL Injection? (A) Attack (B) Defense")
        doc.save(p)
        doc.close()
        return p

    def test_01_exam_and_teacher_style_isolated_across_users(self):
        dirs_a = resolve_exam_and_style_dirs(self.user_a, base_data_dir=self.tmpdir.name)
        dirs_b = resolve_exam_and_style_dirs(self.user_b, base_data_dir=self.tmpdir.name)

        src = self._dummy_pdf("alice_exam.pdf")
        with exam_storage_scope(dirs_a["exams_dir"]):
            res = ExamService.save_uploaded_exams(
                file_paths=[src],
                subject="資安",
                teacher="王老師",
                year="113",
                exam_type="期中考",
            )
            self.assertTrue(len(res) >= 1)
            self.assertEqual(len(ExamService.get_all_exams()), 1)

        # 使用者 B 看不到使用者 A 的考卷與題目
        with exam_storage_scope(dirs_b["exams_dir"]):
            self.assertEqual(len(ExamService.get_all_exams()), 0)
            self.assertEqual(len(QuestionService.get_questions_by_exam_id("exam-test-01")), 0)

        # QuestionService 題目隔離驗證
        with exam_storage_scope(dirs_a["exams_dir"]):
            QuestionService.identify_and_save_exam_questions("exam-test-01", "1. SQL Injection 測試題\n(A) 攻擊\n(B) 防禦")
            self.assertTrue(len(QuestionService.get_questions_by_exam_id("exam-test-01")) >= 1)
        with exam_storage_scope(dirs_b["exams_dir"]):
            self.assertEqual(len(QuestionService.get_questions_by_exam_id("exam-test-01")), 0)

        # 使用者 A 重新解析目錄後仍可讀取
        dirs_a2 = resolve_exam_and_style_dirs(self.user_a, base_data_dir=self.tmpdir.name)
        with exam_storage_scope(dirs_a2["exams_dir"]):
            self.assertEqual(len(ExamService.get_all_exams()), 1)

        # 教師風格 Repository 隔離
        ts_a = JsonTeacherStyleRepository(storage_dir=dirs_a["teacher_styles_dir"])
        ts_b = JsonTeacherStyleRepository(storage_dir=dirs_b["teacher_styles_dir"])
        self.assertNotEqual(dirs_a["teacher_styles_dir"], dirs_b["teacher_styles_dir"])
        self.assertEqual(len(ts_a.list_profile_ids()), 0)
        self.assertEqual(len(ts_b.list_profile_ids()), 0)

    def test_02_guests_isolated_and_build_app(self):
        dirs_ga = resolve_exam_and_style_dirs(self.guest_a, base_data_dir=self.tmpdir.name)
        dirs_gb = resolve_exam_and_style_dirs(self.guest_b, base_data_dir=self.tmpdir.name)
        src = self._dummy_pdf("guest_exam.pdf")
        with exam_storage_scope(dirs_ga["exams_dir"]):
            ExamService.save_uploaded_exams(file_paths=[src], subject="網程", teacher="李老師", year="113", exam_type="小考")
            self.assertEqual(len(ExamService.get_all_exams()), 1)
        with exam_storage_scope(dirs_gb["exams_dir"]):
            self.assertEqual(len(ExamService.get_all_exams()), 0)
        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
