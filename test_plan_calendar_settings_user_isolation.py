import json
import os
import tempfile
import unittest

from app import build_app
from src.data.ai_session_settings import (
    SessionAISettingsStore,
    load_user_ai_preferences,
    save_user_ai_preferences,
)
from src.data.study_plan_repository import JsonStudyPlanRepository
from src.data.study_plan_service import StudyPlanService
from src.data.user_storage_context import UserStorageContext


class TestPlanCalendarSettingsUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-pl-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-pl-b02"}
        self.guest_a = {"is_authenticated": False, "guest_session_id": "guest-pla111"}
        self.guest_b = {"is_authenticated": False, "guest_session_id": "guest-plb222"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_plan_svc(self, identity):
        ctx = UserStorageContext.from_identity(identity, base_data_dir=self.tmpdir.name)
        p_dir = ctx.get_path("study_plans", ensure_dir=True)
        return StudyPlanService(repository=JsonStudyPlanRepository(storage_dir=p_dir))

    def test_01_study_plans_isolated_across_users_and_guests(self):
        svc_a = self._make_plan_svc(self.user_a)
        svc_b = self._make_plan_svc(self.user_b)

        svc_a.repository.save_plan({
            "plan": {
                "plan_id": "plan-a01",
                "title": "Alice 資安計畫",
                "subject_name": "資安",
                "target_date": "2026-12-30",
                "status": "active",
            },
            "tasks": [{"task_id": "t1", "title": "複習 SQLi", "scheduled_date": "2026-12-15", "status": "pending"}],
        })
        self.assertEqual(len(svc_a.list_plans()), 1)
        self.assertEqual(len(svc_b.list_plans()), 0)

        # 同一使用者重新建立 Service 後仍可讀取
        svc_a2 = self._make_plan_svc(self.user_a)
        self.assertEqual(len(svc_a2.list_plans()), 1)

        # 訪客隔離
        svc_ga = self._make_plan_svc(self.guest_a)
        svc_gb = self._make_plan_svc(self.guest_b)
        svc_ga.repository.save_plan({
            "plan": {
                "plan_id": "plan-ga1",
                "title": "Guest A 計畫",
                "subject_name": "網程",
                "target_date": "2026-12-30",
                "status": "active",
            },
            "tasks": [],
        })
        self.assertEqual(len(svc_ga.list_plans()), 1)
        self.assertEqual(len(svc_gb.list_plans()), 0)

    def test_02_ai_preferences_isolated_and_never_store_api_key(self):
        saved = save_user_ai_preferences(
            self.user_a,
            ai_source="personal",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            base_data_dir=self.tmpdir.name,
        )
        self.assertTrue(saved)
        self.assertIsNotNone(load_user_ai_preferences(self.user_a, base_data_dir=self.tmpdir.name))
        self.assertIsNone(load_user_ai_preferences(self.user_b, base_data_dir=self.tmpdir.name))

        # 訪客不寫入持久化檔
        self.assertFalse(
            save_user_ai_preferences(
                self.guest_a,
                ai_source="personal",
                provider="openai",
                model="gpt-4.1",
                base_data_dir=self.tmpdir.name,
            )
        )

        # 確認 JSON 內不含 API Key 欄位
        pref_path = os.path.join(self.tmpdir.name, "users", "usr-pl-a01", "ai_preferences.json")
        with open(pref_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.assertNotIn("api_key", raw)
        self.assertNotIn("personal_key", raw)

        # SessionAISettingsStore 僅於記憶體暫存金鑰
        store = SessionAISettingsStore()
        sid = store.new_session_id()
        store.update_settings(sid, ai_source="personal", provider="gemini", model="gemini-3.5-flash-lite", personal_key="AIzaTestSecret")
        pub = store.get_public_status(sid)
        self.assertNotIn("AIzaTestSecret", json.dumps(pub))

    def test_03_build_app_intact(self):
        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
