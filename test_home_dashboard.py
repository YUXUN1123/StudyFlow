import unittest
import gradio as gr

from src.data.home_dashboard_service import HomeDashboardService
from src.ui.pages.home import build_home_dashboard_html, render_home_page


class _FakeWsSvc:
    def __init__(self, items):
        self._items = items

    def list_workspaces(self, owner_user_id="default"):
        return [w for w in self._items if w.get("owner_user_id", "default") == owner_user_id]


class _FakeMatSvc:
    def __init__(self, items):
        self._items = items

    def list_materials(self):
        return self._items


class _FakeNoteSvc:
    def __init__(self, items):
        self._items = items

    def list_notes(self, owner_user_id="default"):
        return [n for n in self._items if n.get("owner_user_id", "default") == owner_user_id]


class _FakePlanSvc:
    def __init__(self, items):
        self._items = items

    def list_plans(self):
        return self._items


class _FakePracticeSvc:
    def __init__(self, records, stats):
        self._records = records
        self._stats = stats

    def list_practice_records(self):
        return self._records

    def get_practice_stats(self):
        return self._stats


class _FakeWrongSvc:
    def __init__(self, stats):
        self._stats = stats

    def get_summary_stats(self):
        return self._stats


class TestHomeDashboard(unittest.TestCase):
    def test_01_empty_state_no_crash_and_no_fake_numbers(self):
        svc = HomeDashboardService(
            workspace_service=_FakeWsSvc([]),
            material_service=_FakeMatSvc([]),
            study_note_service=_FakeNoteSvc([]),
            study_plan_service=_FakePlanSvc([]),
            practice_service=_FakePracticeSvc([], {"graded_count": 0, "accuracy_rate": None}),
            wrong_question_service=_FakeWrongSvc({"unresolved_count": 0, "needs_review_count": 3}),
        )
        data = svc.get_dashboard_data(owner_user_id="user_a", today="2026-12-15")
        self.assertFalse(data["learning_stats"]["has_practice_data"])
        self.assertIsNone(data["learning_stats"]["accuracy_rate"])
        self.assertEqual(data["learning_stats"]["wrong_count"], 0)
        html_out = build_home_dashboard_html(data)
        self.assertIn("尚無資料", html_out)
        self.assertIn("尚無足夠學習紀錄", html_out)

    def test_02_real_data_aggregation_and_user_isolation(self):
        svc = HomeDashboardService(
            workspace_service=_FakeWsSvc([
                {"workspace_id": "ws-1", "name": "網路程式設計", "owner_user_id": "user_a", "material_ids": ["m1", "m2"]},
                {"workspace_id": "ws-2", "name": "其他人的課", "owner_user_id": "user_b", "material_ids": ["m3"]},
            ]),
            material_service=_FakeMatSvc([{"material_id": "m1"}, {"material_id": "m2"}]),
            study_note_service=_FakeNoteSvc([
                {"note_id": "n1", "owner_user_id": "user_a", "created_at": "2026-12-15T10:00:00Z"},
                {"note_id": "n2", "owner_user_id": "user_b", "created_at": "2026-12-15T11:00:00Z"},
            ]),
            study_plan_service=_FakePlanSvc([
                {
                    "plan_id": "p1",
                    "owner_user_id": "user_a",
                    "workspace_id": "ws-1",
                    "subject_name": "網程",
                    "tasks": [
                        {"title": "複習 SQLi", "scheduled_date": "2026-12-15", "status": "completed"},
                        {"title": "練習題", "scheduled_date": "2026-12-15", "status": "pending"},
                        {"title": "逾期任務", "scheduled_date": "2026-12-14", "status": "pending"},
                    ],
                }
            ]),
            practice_service=_FakePracticeSvc(
                [{"created_at": "2026-12-15T09:00:00Z"}],
                {"graded_count": 10, "accuracy_rate": 0.8},
            ),
            wrong_question_service=_FakeWrongSvc({"unresolved_count": 2, "needs_review_count": 1}),
        )
        data = svc.get_dashboard_data(owner_user_id="user_a", today="2026-12-15")
        self.assertEqual(data["course_progress"]["workspace_count"], 1)
        self.assertEqual(data["today_summary"]["completed_tasks_today"], 1)
        self.assertEqual(data["today_summary"]["notes_generated_today"], 1)
        self.assertEqual(len(data["today_tasks"]["overdue"]), 1)
        self.assertEqual(data["learning_stats"]["accuracy_rate"], 80.0)
        self.assertEqual(data["learning_stats"]["wrong_count"], 2)

        html_out = build_home_dashboard_html(data)
        self.assertIn("網路程式設計", html_out)
        self.assertNotIn("其他人的課", html_out)
        self.assertIn("80.0%", html_out)

    def test_03_render_home_page_with_token(self):
        svc = HomeDashboardService(
            workspace_service=_FakeWsSvc([]),
            material_service=_FakeMatSvc([]),
            study_note_service=_FakeNoteSvc([]),
            study_plan_service=_FakePlanSvc([]),
            practice_service=_FakePracticeSvc([], {}),
            wrong_question_service=_FakeWrongSvc({}),
        )
        with gr.Blocks():
            tok = gr.Number(value=0, visible=False)
            col = render_home_page(page_enter_token=tok, dashboard_service=svc)
            self.assertIsNotNone(col)


if __name__ == "__main__":
    unittest.main()
