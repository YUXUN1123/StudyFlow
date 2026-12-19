"""StudyFlow：學習診斷觸發 study_plans/index.json WinError 5 修復測試。"""

import os
import tempfile
import threading
import unittest
from unittest.mock import patch

from src.data.learning_diagnosis_service import LearningDiagnosisService
from src.data.study_plan_models import build_study_plan_bundle
from src.data.study_plan_repository import JsonStudyPlanRepository
from src.data.user_storage_context import build_user_practice_stack


def _sample_bundle(plan_id: str, title: str = "統計學讀書計畫") -> dict:
    return build_study_plan_bundle(
        {
            "plan_id": plan_id,
            "title": title,
            "subject": "統計學",
            "start_date": "2026-12-19",
            "exam_date": "2026-12-30",
            "target_end_date": "2026-12-29",
            "daily_minutes": 60,
            "status": "active",
        },
        tasks=[],
    )


class TestStudyPlanWinError5Fix(unittest.TestCase):
    def test_01_repeated_diagnosis_and_repo_init_do_not_write_index_unnecessarily(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_dir = os.path.join(tmp, "study_plans")
            # 空目錄初始化不應無故寫入 index.json
            repo1 = JsonStudyPlanRepository(storage_dir=plan_dir)
            self.assertFalse(os.path.exists(repo1.index_file))
            self.assertEqual(repo1.list_index_entries(), [])

            # 建立計畫後，後續重複初始化與診斷不應再次覆寫已一致的 index.json
            repo1.create_plan(_sample_bundle("plan-a"))
            self.assertTrue(os.path.exists(repo1.index_file))
            with patch.object(JsonStudyPlanRepository, "_atomic_write_json", side_effect=AssertionError("不應無故寫入")) as mock_w:
                for _ in range(5):
                    r = JsonStudyPlanRepository(storage_dir=plan_dir)
                    self.assertEqual(len(r.list_index_entries()), 1)
                self.assertEqual(mock_w.call_count, 0)

            # 連續執行多次學習診斷不觸發任何索引衝突
            ident = {"is_authenticated": False, "user_id": None, "guest_session_id": "guest-diag-test"}
            for _ in range(5):
                stack = build_user_practice_stack(ident, base_data_dir=tmp)
                diag = LearningDiagnosisService(
                    practice_service=stack["practice_service"],
                    wrong_question_service=stack["wrong_service"],
                )
                rep = diag.diagnose(subject="統計學")
                self.assertIsInstance(rep, dict)

    def test_02_transient_winerror5_retries_and_succeeds_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = JsonStudyPlanRepository(storage_dir=os.path.join(tmp, "study_plans"))
            real_replace = os.replace
            calls = {"n": 0}

            def flaky_replace(src, dst):
                calls["n"] += 1
                if calls["n"] <= 2:
                    err = PermissionError(13, "存取被拒。", src, 5, dst)
                    err.winerror = 5
                    raise err
                return real_replace(src, dst)

            with patch("os.replace", side_effect=flaky_replace), patch("time.sleep"):
                repo.create_plan(_sample_bundle("plan-win5"))

            # plans/plan-win5.json 重試 2 次於第 3 次成功 + index.json 1 次成功 = 共 4 次 os.replace
            self.assertEqual(calls["n"], 4)
            loaded = repo.load_plan("plan-win5")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["plan"]["plan_id"], "plan-win5")

    def test_03_persistent_winerror5_cleans_tmp_and_reraises(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_dir = os.path.join(tmp, "study_plans")
            repo = JsonStudyPlanRepository(storage_dir=plan_dir)

            def always_fail(src, dst):
                err = PermissionError(13, "存取被拒。", src, 5, dst)
                err.winerror = 5
                raise err

            with patch("os.replace", side_effect=always_fail), patch("time.sleep"):
                with self.assertRaises(PermissionError):
                    repo._atomic_write_json(repo.index_file, {"plans": {}})

            # 確保暫存檔已清理，不殘留 .tmp
            leftovers = [f for f in os.listdir(plan_dir) if ".tmp." in f]
            self.assertEqual(leftovers, [])

    def test_04_concurrent_repo_instances_do_not_lose_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_dir = os.path.join(tmp, "study_plans")
            errors = []

            def worker(idx: int):
                try:
                    r = JsonStudyPlanRepository(storage_dir=plan_dir)
                    r.create_plan(_sample_bundle(f"plan-conc-{idx}", title=f"計畫 {idx}"))
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            final_repo = JsonStudyPlanRepository(storage_dir=plan_dir)
            entries = final_repo.list_index_entries()
            self.assertEqual(len(entries), 6)


if __name__ == "__main__":
    unittest.main()
