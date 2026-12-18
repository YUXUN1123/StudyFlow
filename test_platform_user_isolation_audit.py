import os
import tempfile
import unittest

from app import build_app
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_session_settings import load_user_ai_preferences, save_user_ai_preferences
from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import ChapterReviewService
from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import ConversationService
from src.data.exam_service import ExamService, exam_storage_scope
from src.data.guest_import_service import GuestImportService
from src.data.home_dashboard_service import HomeDashboardService
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_service import MaterialService, material_storage_scope
from src.data.practice_service import PracticeService
from src.data.question_service import QuestionService
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.data.study_plan_repository import JsonStudyPlanRepository
from src.data.study_plan_service import StudyPlanService
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.data.user_storage_context import UserStorageContext
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService


class TestPlatformUserIsolationAudit(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-audit-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-audit-b02"}
        self.guest = {"is_authenticated": False, "guest_session_id": "guest-audit111"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def _build_all_for(self, identity):
        ctx = UserStorageContext.from_identity(identity, base_data_dir=self.tmpdir.name)
        ws = WorkspaceService(repository=JsonWorkspaceRepository(storage_dir=ctx.get_path("workspaces", ensure_dir=True)))
        conv = ConversationService(repository=JsonConversationRepository(storage_dir=ctx.get_path("conversations", ensure_dir=True)))
        notes = StudyNoteService(repository=JsonStudyNoteRepository(storage_dir=ctx.get_path("study_notes", ensure_dir=True)), workspace_service=ws)
        mkp_repo = JsonMaterialKnowledgeRepository(storage_dir=ctx.get_path("knowledge_packs", ensure_dir=True))
        cr = ChapterReviewService(repository=JsonChapterReviewRepository(storage_dir=ctx.get_path("chapter_reviews", ensure_dir=True)), workspace_service=ws)
        plans = StudyPlanService(repository=JsonStudyPlanRepository(storage_dir=ctx.get_path("study_plans", ensure_dir=True)))
        p_dir = ctx.get_path("practice", ensure_dir=True)
        wrong = WrongQuestionService(storage_file=os.path.join(p_dir, "wrong_questions.json"))
        prac = PracticeService(
            answers_file=os.path.join(p_dir, "question_answers.json"),
            records_file=os.path.join(p_dir, "practice_records.json"),
            wrong_question_service=wrong,
            ai_practice_repository=JsonAIPracticeRepository(storage_dir=ctx.get_path("ai_practice", ensure_dir=True)),
            workspace_service=ws,
        )
        ts_repo = JsonTeacherStyleRepository(storage_dir=ctx.get_path("teacher_styles", ensure_dir=True))
        mat_dir = ctx.get_path("materials", ensure_dir=True)
        ex_dir = ctx.get_path("exams", ensure_dir=True)

        class _ScopedMat:
            @staticmethod
            def list_materials():
                with material_storage_scope(mat_dir):
                    return MaterialService.get_all_materials()

        dash = HomeDashboardService(
            workspace_service=ws,
            material_service=_ScopedMat(),
            study_note_service=notes,
            study_plan_service=plans,
            practice_service=prac,
            wrong_question_service=wrong,
        )
        return {
            "ctx": ctx,
            "ws": ws,
            "conv": conv,
            "notes": notes,
            "mkp_repo": mkp_repo,
            "cr": cr,
            "plans": plans,
            "wrong": wrong,
            "prac": prac,
            "ts_repo": ts_repo,
            "mat_dir": mat_dir,
            "ex_dir": ex_dir,
            "dash": dash,
        }

    def test_01_new_account_all_zero_and_isolated_from_existing_and_guest(self):
        a = self._build_all_for(self.user_a)
        b = self._build_all_for(self.user_b)
        g = self._build_all_for(self.guest)

        # 帳號 A 與訪客各自建立資料
        oid_a = a["ctx"].effective_owner_id
        a["ws"].create_workspace(name="A 的資安課", owner_user_id=oid_a)
        a["conv"].create_conversation(title="A 的對話")
        a["wrong"].record_wrong_question("ex-1", "q-1", subject="資安", last_user_answer="B")
        save_user_ai_preferences(self.user_a, ai_source="personal", provider="gemini", model="gemini-3.5-flash-lite", base_data_dir=self.tmpdir.name)

        g["ws"].create_workspace(name="訪客課程", owner_user_id=g["ctx"].effective_owner_id)

        # 全新帳號 B 所有個人資料必須為 0
        oid_b = b["ctx"].effective_owner_id
        self.assertEqual(len(b["ws"].list_workspaces(owner_user_id=oid_b)), 0)
        self.assertEqual(len(b["conv"].list_conversations()), 0)
        self.assertEqual(len(b["notes"].list_notes(owner_user_id=oid_b)), 0)
        self.assertEqual(len(b["cr"].list_reviews(owner_user_id=oid_b)), 0)
        self.assertEqual(len(b["plans"].list_plans()), 0)
        self.assertEqual(len(b["wrong"].list_wrong_questions()), 0)
        self.assertEqual(len(b["ts_repo"].list_profile_ids()), 0)
        self.assertIsNone(load_user_ai_preferences(self.user_b, base_data_dir=self.tmpdir.name))
        with material_storage_scope(b["mat_dir"]):
            self.assertEqual(len(MaterialService.get_all_materials()), 0)
        with exam_storage_scope(b["ex_dir"]):
            self.assertEqual(len(ExamService.get_all_exams()), 0)
            self.assertEqual(len(QuestionService.get_questions_by_exam_id("ex-1")), 0)

        # 首頁統計與各模組清單數量一致（全為 0）
        d_b = b["dash"].get_dashboard_data(owner_user_id=oid_b)
        self.assertEqual(d_b["course_progress"]["workspace_count"], 0)
        self.assertEqual(d_b["course_progress"]["material_count"], 0)
        self.assertEqual(d_b["learning_stats"]["wrong_count"], 0)
        self.assertFalse(d_b["learning_stats"]["has_practice_data"])

        # 帳號 A 仍保留自己的資料
        d_a = a["dash"].get_dashboard_data(owner_user_id=oid_a)
        self.assertEqual(d_a["course_progress"]["workspace_count"], 1)
        self.assertEqual(d_a["learning_stats"]["wrong_count"], 1)

        # 只有明確選擇匯入才會轉入
        imp = GuestImportService(base_data_dir=self.tmpdir.name)
        b_with_handoff = dict(self.user_b, handoff_guest_session_id=self.guest["guest_session_id"])
        self.assertIsNotNone(imp.get_pending_import_summary(b_with_handoff))
        res = imp.import_guest_data(b_with_handoff)
        self.assertTrue(res["success"])
        ws_items_dir = os.path.join(b["ctx"].get_path("workspaces"), "items")
        self.assertEqual(len([f for f in os.listdir(ws_items_dir) if f.endswith(".json")]), 1)

    def test_02_build_app_all_pages_load_without_error(self):
        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
