# test_study_plan.py
"""StudyFlow Phase A Step 4：AI 個人化讀書規劃與行事曆完整測試

測試原則：
1. 全程使用獨立暫存目錄，絕不觸碰正式 data/ 目錄。
2. 嚴格阻斷 urllib.request.urlopen（0 次真實雲端 API 呼叫，驗證免 AI 即可完整排程與動態調整）。
3. 覆蓋全部 13 項驗收情境：
   - 建立讀書計畫
   - 無考試日期／無教材／無診斷資料仍可建立一般讀書計畫
   - 依每日可用時間與可讀書星期排程（含緩衝、絕不無限制堆疊同一天）
   - 依教材章節自動安排閱讀／整理／練習
   - 依 LearningDiagnosisService 弱點與錯題調整優先順序
   - 依 TeacherStyleService 教師命題風格提升重點章節優先度並帶入題型指引
   - 標記任務完成並永久保留歷史
   - 延遲／逾期任務重新排程（已完成保留、未完成均衡順延）
   - 練習表現不佳自動新增補強任務，弱點改善自動調降優先度，練習達標自動同步進度
   - 保留原計畫版本與調整歷程（moved / added / deprioritized / preserved_completed_count）
   - 不同課程工作區（Workspace）計畫嚴格隔離
   - 重啟後資料與調整歷程完整持久化
   - 學習診斷一鍵建立弱點任務、月／週行事曆與 app.build_app() 完整建構
"""

import copy
import json
import os
import shutil
import tempfile
import unittest
from collections import defaultdict
from unittest.mock import MagicMock, patch

import gradio as gr

import app as studyflow_app
from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.learning_diagnosis_service import LearningDiagnosisService
from src.data.llm_client import LLMClient
from src.data.practice_service import PracticeService
from src.data.study_plan_models import parse_iso_date
from src.data.study_plan_repository import JsonStudyPlanRepository
from src.data.study_plan_service import StudyPlanService
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.data.teacher_style_service import TeacherStyleService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.diagnosis import LearningDiagnosisController
from src.ui.pages.study_plan import (
    CALENDAR_VIEW_MONTH,
    CALENDAR_VIEW_WEEK,
    StudyPlanUIController,
    render_calendar_page,
    render_study_plan_page,
)


def _sample_materials():
    return [
        {
            "material_id": "mat-ch1",
            "title": "統計學 Ch1.pdf",
            "original_filename": "統計學 Ch1.pdf",
            "subject": "統計學",
            "chapter": "第一章 敘述統計",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-ch2",
            "title": "統計學 Ch2.pdf",
            "original_filename": "統計學 Ch2.pdf",
            "subject": "統計學",
            "chapter": "第二章 條件機率",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-ch3",
            "title": "統計學 Ch3.pdf",
            "original_filename": "統計學 Ch3.pdf",
            "subject": "統計學",
            "chapter": "第三章 隨機變數",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-ds1",
            "title": "資料結構 Ch1.pdf",
            "original_filename": "資料結構 Ch1.pdf",
            "subject": "資料結構",
            "chapter": "第一章 堆疊與佇列",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
    ]


def _append_records(records_file: str, recs):
    os.makedirs(os.path.dirname(records_file), exist_ok=True)
    if os.path.exists(records_file):
        with open(records_file, "r", encoding="utf-8") as f:
            doc = json.load(f)
    else:
        doc = {"schema_version": 1, "updated_at": "2026-12-13T00:00:00Z", "records": []}
    doc["records"].extend(recs)
    with open(records_file, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)


def _mk_rec(
    rec_id: str,
    q_ref: str,
    *,
    subject: str = "統計學",
    workspace_id=None,
    is_correct: bool = True,
    concepts=None,
    material_id: str = "mat-ch2",
    error_reasons=None,
    answered_at: str = "2026-12-12T10:00:00Z",
):
    return {
        "practice_record_id": rec_id,
        "record_id": rec_id,
        "question_source": "ai_generated",
        "ai_set_id": "s1",
        "ai_question_id": q_ref.split("::")[-1],
        "exam_id": q_ref.split("::")[0],
        "question_id": q_ref.split("::")[-1],
        "question_ref": q_ref,
        "subject": subject,
        "workspace_id": workspace_id,
        "question_type": "選擇題",
        "practice_mode": "ai_practice",
        "user_answer": "A",
        "status": "graded",
        "grading_mode": "auto_graded",
        "is_correct": is_correct,
        "evaluation_status": "evaluated",
        "counts_toward_accuracy": True,
        "eligible_for_wrong_book": (not is_correct),
        "concepts": list(concepts or []),
        "material_citations": [{"material_id": material_id, "page": 5}] if material_id else [],
        "grading_result": {
            "status": "graded",
            "is_correct": is_correct,
            "error_reasons": list(error_reasons or []),
            "missing_key_points": [],
            "concepts": list(concepts or []),
        },
        "answered_at": answered_at,
        "created_at": answered_at,
        "completed_at": answered_at,
    }


class TestStudyPlanStep4(unittest.TestCase):
    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("讀書規劃測試禁止呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_study_plan_")
        self.materials = _sample_materials()

        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.tmp_dir, "workspaces"), auto_recover=True
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)

        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.records_file = os.path.join(self.tmp_dir, "practice_records.json")
        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice"), auto_recover=True
        )
        self.fake_llm = MagicMock()
        self.fake_llm.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        self.fake_llm.get_provider.side_effect = LLMClient.get_provider

        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: [],
            questions_loader=lambda _eid: [],
            ai_practice_repository=self.ai_repo,
            ai_grading_service=AIGradingService(llm_client=self.fake_llm),
            workspace_service=self.ws_svc,
        )
        self.diag_svc = LearningDiagnosisService(
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
        )
        self.style_repo = JsonTeacherStyleRepository(
            storage_dir=os.path.join(self.tmp_dir, "teacher_styles"), auto_recover=True
        )
        self.sample_exams = [
            {
                "id": "ex-1",
                "filename": "113統計期中.pdf",
                "subject": "統計學",
                "teacher": "皮世明",
                "year": "113",
                "exam_type": "期中考",
            }
        ]
        self.sample_exam_qs = {
            "ex-1": [
                {"id": "q1", "question_type": "計算題", "stem": "Compute P(A|B).", "page": 1},
                {"id": "q2", "question_type": "選擇題", "stem": "Select valid probability.", "page": 1},
            ]
        }
        self.style_svc = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: copy.deepcopy(self.sample_exams),
            questions_loader=lambda eid: copy.deepcopy(self.sample_exam_qs.get(eid, [])),
            llm_client=self.fake_llm,
        )

        self.plan_dir = os.path.join(self.tmp_dir, "study_plans")
        self.plan_repo = JsonStudyPlanRepository(storage_dir=self.plan_dir, auto_recover=True)
        self.plan_svc = StudyPlanService(
            repository=self.plan_repo,
            workspace_service=self.ws_svc,
            diagnosis_service=self.diag_svc,
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            teacher_style_service=self.style_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
        )
        self.ui_ctrl = StudyPlanUIController(study_plan_service=self.plan_svc)

    def tearDown(self):
        self._urlopen_patcher.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # 1 & 2. 建立讀書計畫（含無考試日期、無教材、無診斷資料仍可建立一般計畫）
    def test_01_create_plan_with_and_without_exam_date_or_diagnosis(self):
        # 2a. 完全沒有考試日期、沒有教材、沒有診斷資料、沒有教師風格 -> 仍須正常建立一般計畫
        plain_svc = StudyPlanService(
            repository=self.plan_repo,
            workspace_service=self.ws_svc,
            diagnosis_service=self.diag_svc,
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            teacher_style_service=self.style_svc,
            materials_loader=lambda: [],
        )
        b_no_exam = plain_svc.create_plan(
            subject="經濟學",
            start_date="2026-12-14",
            exam_date=None,
            daily_minutes=60,
        )
        self.assertFalse(b_no_exam["plan"]["has_exam_date"])
        self.assertIsNone(b_no_exam["plan"]["exam_date"])
        self.assertEqual(b_no_exam["plan"]["target_end_date"], "2026-12-27")
        self.assertGreaterEqual(len(b_no_exam["tasks"]), 6)

        # 1b. 有考試日期 -> 包含考前總複習且排於考前最後可讀書日
        b_exam = self.plan_svc.create_plan(
            subject="統計學",
            start_date="2026-12-14",
            exam_date="2026-12-24",
            scope_chapters=["第一章 敘述統計", "第二章 條件機率"],
            daily_minutes=90,
        )
        self.assertTrue(b_exam["plan"]["has_exam_date"])
        task_types = {t["task_type"] for t in b_exam["tasks"]}
        self.assertIn("material_reading", task_types)
        self.assertIn("key_summary", task_types)
        self.assertIn("personalized_practice", task_types)
        self.assertIn("exam_sprint_review", task_types)

    # 3 & 4. 根據每日可用時間與可讀書星期 ＋ 教材章節自動安排任務
    def test_02_daily_capacity_weekdays_and_material_chapters(self):
        ws_id = self.ws_svc.create_workspace("統計學課程")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_id, "mat-ch1")
        self.ws_svc.add_material_to_workspace(ws_id, "mat-ch2")

        # 僅週一(0)、週三(2)、週五(4)讀書，每日 60 分鐘
        bundle = self.plan_svc.create_plan(
            workspace_id=ws_id,
            start_date="2026-12-14",  # 週一
            exam_date="2026-12-30",
            daily_minutes=60,
            study_weekdays=[0, 2, 4],
        )
        self.assertEqual(set(bundle["plan"]["scope_chapters"]), {"第一章 敘述統計", "第二章 條件機率"})

        mins_by_day = defaultdict(int)
        for t in bundle["tasks"]:
            d = parse_iso_date(t["scheduled_date"])
            self.assertIn(d.weekday(), (0, 2, 4), msg=f"排到非可讀書日：{t['scheduled_date']} (wd={d.weekday()})")
            mins_by_day[t["scheduled_date"]] += int(t["estimated_minutes"])

        # 絕不超過每日硬上限 60 分鐘
        for ds, total_m in mins_by_day.items():
            self.assertLessEqual(total_m, 60, msg=f"{ds} 排程超過每日上限：{total_m} 分鐘")

    # 5 & 6. 使用學習診斷弱點、錯題與教師命題風格調整優先順序
    def test_03_diagnosis_weakness_wrong_book_and_teacher_style_integration(self):
        ws_id = self.ws_svc.create_workspace("統計實戰班")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_id, "mat-ch1")
        self.ws_svc.add_material_to_workspace(ws_id, "mat-ch2")

        # 1) 準備教師命題風格（含常見考點「條件機率」與題型）
        self.fake_llm.generate_json.return_value = {
            "frequent_topics": [{"topic": "條件機率", "question_count": 2, "ratio": 1.0}],
            "question_type_patterns": [],
            "difficulty_distribution": {"basic": 0.5, "medium": 0.5, "advanced": 0.0},
            "wording_and_phrasing": {"language_style": "中英夾雜", "common_directives": ["Compute"]},
            "calculation_style": [],
            "mcq_distractor_patterns": [],
            "common_traps": [],
            "confusable_concepts": [],
            "cross_exam_trends": [],
            "prompt_guidance_summary": "著重條件機率計算",
        }
        style_res = self.style_svc.analyze_or_update_style(
            subject="統計學",
            teacher="皮世明",
            source_exam_ids=["ex-1"],
            ai_source="personal",
            provider="openai",
            model="gpt-4o-mini",
            personal_key="sk-fake-plan-style",
        )
        style_pid = style_res["profile"]["profile_id"]

        # 2) 在 ws_id 製造「第二章 條件機率」的真實弱點紀錄（3 題錯 2 題）＋ 未掌握錯題
        _append_records(
            self.records_file,
            [
                _mk_rec("w1", "s::1", workspace_id=ws_id, is_correct=False, concepts=["條件機率"], material_id="mat-ch2", error_reasons=["公式分母代錯"]),
                _mk_rec("w2", "s::1", workspace_id=ws_id, is_correct=False, concepts=["條件機率"], material_id="mat-ch2", error_reasons=["公式分母代錯"]),
                _mk_rec("w3", "s::2", workspace_id=ws_id, is_correct=True, concepts=["條件機率"], material_id="mat-ch2"),
            ],
        )
        self.wrong_svc.record_wrong_question(
            "s", "1", subject="統計學", workspace_id=ws_id, question_source="ai_generated",
            concepts=["條件機率"], error_reasons=["公式分母代錯"], status="待複習",
        )

        # 3) 建立計畫 -> 應參考教師風格、診斷弱點與錯題本
        bundle = self.plan_svc.create_plan(
            workspace_id=ws_id,
            subject="統計學",
            start_date="2026-12-14",
            exam_date="2026-12-24",
            daily_minutes=60,
            teacher_style_id=style_pid,
            use_diagnosis=True,
        )
        self.assertTrue(bundle["plan"]["diagnosis_used"])
        self.assertIn("皮世明", bundle["plan"]["teacher_style_summary"])
        self.assertIn("計算題", bundle["plan"]["teacher_style_summary"])

        # 驗證「第二章 條件機率」任務獲得高優先，排得比「第一章 敘述統計」更優先，且產生概念複習與錯題複習任務
        ch2_tasks = [t for t in bundle["tasks"] if t.get("chapter") == "第二章 條件機率"]
        ch1_tasks = [t for t in bundle["tasks"] if t.get("chapter") == "第一章 敘述統計"]
        self.assertTrue(all(t["priority"] == "high" for t in ch2_tasks))
        self.assertTrue(all(t["priority"] == "medium" for t in ch1_tasks))
        self.assertLessEqual(
            min(t["scheduled_date"] for t in ch2_tasks),
            min(t["scheduled_date"] for t in ch1_tasks),
        )
        self.assertTrue(any(t["task_type"] == "concept_review" and t["concept"] == "條件機率" for t in bundle["tasks"]))
        self.assertTrue(any(t["task_type"] == "mistake_review" and len(t["related_wrong_ids"]) == 1 for t in bundle["tasks"]))
        self.assertTrue(any("計算題" in t["learning_goal"] for t in bundle["tasks"] if t["task_type"] == "personalized_practice"))

    # 7, 8, 10. 標記完成、延遲任務重新排程、保留已完成紀錄與調整歷程
    def test_04_complete_delay_and_reschedule_preserves_history(self):
        bundle = self.plan_svc.create_plan(
            subject="統計學",
            start_date="2026-12-14",
            exam_date="2026-12-22",
            scope_chapters=["第二章 條件機率", "第三章 隨機變數"],
            daily_minutes=75,
        )
        pid = bundle["plan"]["plan_id"]
        # 找到第一天排定的閱讀任務與練習任務
        read_task = next(t for t in bundle["tasks"] if t["task_type"] == "material_reading" and t["chapter"] == "第二章 條件機率")
        prac_task = next(t for t in bundle["tasks"] if t["task_type"] == "personalized_practice" and t["chapter"] == "第二章 條件機率")

        # 1) 使用者完成閱讀任務
        after_comp = self.plan_svc.complete_task(pid, read_task["task_id"], notes="已精讀完成")
        comp_saved = next(t for t in after_comp["tasks"] if t["task_id"] == read_task["task_id"])
        self.assertEqual(comp_saved["status"], "completed")
        self.assertIsNotNone(comp_saved["completed_at"])

        # 2) 使用者將練習任務延後（自動動態重排）
        old_prac_date = prac_task["scheduled_date"]
        after_delay = self.plan_svc.delay_task(
            pid,
            prac_task["task_id"],
            reason="今天只來得及做完閱讀",
            today="2026-12-14",
            auto_reschedule=True,
        )
        moved_prac = next(t for t in after_delay["tasks"] if t["task_id"] == prac_task["task_id"])
        still_comp = next(t for t in after_delay["tasks"] if t["task_id"] == read_task["task_id"])

        # 已完成任務 100% 保留不被修改或刪除
        self.assertEqual(still_comp["status"], "completed")
        self.assertEqual(still_comp["scheduled_date"], read_task["scheduled_date"])
        # 延後任務已安全移往較晚日期，不留在原日期
        self.assertGreater(moved_prac["scheduled_date"], old_prac_date)
        self.assertGreaterEqual(after_delay["plan"]["version"], 2)
        self.assertGreaterEqual(len(after_delay["adjustment_history"]), 1)
        last_adj = after_delay["adjustment_history"][-1]
        self.assertEqual(last_adj["preserved_completed_count"], 1)
        self.assertTrue(any(m["task_id"] == prac_task["task_id"] for m in last_adj["moved_tasks"]))

        # 驗證重排後單日任務負荷未超量堆疊
        day_mins = defaultdict(int)
        for t in after_delay["tasks"]:
            if t["status"] in ("pending", "delayed"):
                day_mins[t["scheduled_date"]] += int(t["estimated_minutes"])
        for ds, m in day_mins.items():
            self.assertLessEqual(m, 75, msg=f"重排後 {ds} 超過每日上限：{m} 分")

    # 9. 練習表現不佳自動增排補強、弱點改善調降優先度、練習表現佳自動同步進度
    def test_05_dynamic_adjust_on_poor_practice_and_mastered_improvement(self):
        ws_id = self.ws_svc.create_workspace("動態調整課程")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_id, "mat-ch2")
        self.ws_svc.add_material_to_workspace(ws_id, "mat-ch3")

        bundle = self.plan_svc.create_plan(
            workspace_id=ws_id,
            subject="統計學",
            start_date="2026-12-14",
            exam_date="2026-12-26",
            daily_minutes=60,
            use_diagnosis=False,
        )
        pid = bundle["plan"]["plan_id"]

        # 手動把第三章的閱讀先設為 high 優先，並模擬第三章已有 3 題全對（mastered），而第二章 3 題全錯（weakness）
        ch3_read = next(t for t in bundle["tasks"] if t["chapter"] == "第三章 隨機變數" and t["task_type"] == "material_reading")
        self.plan_svc.update_task(pid, ch3_read["task_id"], priority="high")

        # 寫入「計畫建立後」的最新練習紀錄
        _append_records(
            self.records_file,
            [
                # 第二章（貝氏定理）表現極差：3 題錯 3 題
                _mk_rec("bad1", "s::b1", workspace_id=ws_id, is_correct=False, concepts=["貝氏定理"], material_id="mat-ch2", error_reasons=["公式代入錯誤"], answered_at="2099-01-01T10:00:00Z"),
                _mk_rec("bad2", "s::b2", workspace_id=ws_id, is_correct=False, concepts=["貝氏定理"], material_id="mat-ch2", error_reasons=["公式代入錯誤"], answered_at="2099-01-01T10:05:00Z"),
                _mk_rec("bad3", "s::b3", workspace_id=ws_id, is_correct=False, concepts=["貝氏定理"], material_id="mat-ch2", error_reasons=["公式代入錯誤"], answered_at="2099-01-01T10:10:00Z"),
                # 第三章（隨機變數）明顯改善：3 題全對
                _mk_rec("ok1", "s::o1", workspace_id=ws_id, is_correct=True, concepts=["隨機變數"], material_id="mat-ch3", answered_at="2099-01-01T11:00:00Z"),
                _mk_rec("ok2", "s::o2", workspace_id=ws_id, is_correct=True, concepts=["隨機變數"], material_id="mat-ch3", answered_at="2099-01-01T11:05:00Z"),
                _mk_rec("ok3", "s::o3", workspace_id=ws_id, is_correct=True, concepts=["隨機變數"], material_id="mat-ch3", answered_at="2099-01-01T11:10:00Z"),
            ],
        )

        res = self.plan_svc.dynamically_adjust_plan(
            pid, today="2026-12-15", sync_diagnosis=True, sync_practice=True
        )
        self.assertTrue(res["changed"])
        # 1) 表現不佳的「貝氏定理」應自動新增補強複習任務
        self.assertTrue(any("貝氏定理" in a["title"] for a in res["added_tasks"]))
        # 2) 已明顯改善的「第三章 隨機變數」高優先任務應被調降為 low
        self.assertTrue(any(d["task_id"] == ch3_read["task_id"] and d["new_priority"] == "low" for d in res["deprioritized_tasks"]))
        # 3) 第三章練習表現全對（3/3 >= 80%）自動同步標記對應練習任務為已完成
        self.assertTrue(any("第三章 隨機變數" in c["title"] for c in res["auto_completed_tasks"]))

    # 11 & 12. 不同課程工作區計畫嚴格隔離 ＋ 重啟後持久化資料完整保留
    def test_06_workspace_isolation_and_restart_persistence(self):
        ws_a = self.ws_svc.create_workspace("課程 A")["workspace"]["workspace_id"]
        ws_b = self.ws_svc.create_workspace("課程 B")["workspace"]["workspace_id"]

        pa = self.plan_svc.create_plan(workspace_id=ws_a, subject="統計學", start_date="2026-12-14", exam_date="2026-12-20")
        pb = self.plan_svc.create_plan(workspace_id=ws_b, subject="資料結構", start_date="2026-12-14", exam_date="2026-12-22")
        pg = self.plan_svc.create_plan(workspace_id=None, subject="英文", start_date="2026-12-14")

        t0 = pa["tasks"][0]["task_id"]
        self.plan_svc.complete_task(pa["plan"]["plan_id"], t0)

        # 嚴格隔離查詢
        self.assertEqual([x["plan_id"] for x in self.plan_svc.list_plans(workspace_id=ws_a)], [pa["plan"]["plan_id"]])
        self.assertEqual([x["plan_id"] for x in self.plan_svc.list_plans(workspace_id=ws_b)], [pb["plan"]["plan_id"]])
        self.assertEqual([x["plan_id"] for x in self.plan_svc.list_plans(global_only=True)], [pg["plan"]["plan_id"]])

        # 模擬重啟：建立全新 Repository 與 Service 實例（含 index 重建）
        os.remove(os.path.join(self.plan_dir, "index.json"))
        restarted_repo = JsonStudyPlanRepository(storage_dir=self.plan_dir, auto_recover=True)
        restarted_svc = StudyPlanService(
            repository=restarted_repo,
            workspace_service=self.ws_svc,
            diagnosis_service=self.diag_svc,
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            teacher_style_service=self.style_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
        )
        loaded_a = restarted_svc.get_plan(pa["plan"]["plan_id"])
        self.assertIsNotNone(loaded_a)
        reloaded_t0 = next(t for t in loaded_a["tasks"] if t["task_id"] == t0)
        self.assertEqual(reloaded_t0["status"], "completed")
        self.assertEqual(len(restarted_svc.list_plans(workspace_id=ws_a)), 1)
        self.assertEqual(len(restarted_svc.list_plans(workspace_id=ws_b)), 1)

    # 13. 從學習診斷建立針對性讀書任務、月／週行事曆、UI 建構與 app.build_app() 無回歸
    def test_07_diagnosis_handoff_calendar_views_and_full_app_build(self):
        ws_id = self.ws_svc.create_workspace("統計衝刺班")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_id, "mat-ch2")
        _append_records(
            self.records_file,
            [
                _mk_rec("d1", "s::d1", workspace_id=ws_id, is_correct=False, concepts=["條件機率"], material_id="mat-ch2", error_reasons=["概念混淆"]),
                _mk_rec("d2", "s::d2", workspace_id=ws_id, is_correct=False, concepts=["條件機率"], material_id="mat-ch2", error_reasons=["概念混淆"]),
                _mk_rec("d3", "s::d3", workspace_id=ws_id, is_correct=True, concepts=["條件機率"], material_id="mat-ch2"),
            ],
        )

        # 從 LearningDiagnosisController 準備弱點 payload -> 交給 StudyPlanUIController 自動建立補強任務
        diag_ctrl = LearningDiagnosisController(diagnosis_service=self.diag_svc)
        sc_enc = diag_ctrl.encode_workspace_scope(ws_id)
        diag_v = diag_ctrl.build_view(scope_value=sc_enc)
        weak_key = diag_v["report"]["priority_review_items"][0]["item_key"]
        prep = diag_ctrl.prepare_study_plan_target(sc_enc, weak_key)
        self.assertTrue(prep["ok"])

        plan_v = self.ui_ctrl.apply_weakness_task_handoff(prep["payload"])
        self.assertIsNotNone(plan_v["selected_plan_id"])
        self.assertIn("弱點針對補強：條件機率", plan_v["notice_html"])
        self.assertIn("條件機率", plan_v["task_detail_html"])

        # 驗證月檢視與週檢視皆正確渲染
        v_month = self.ui_ctrl.build_plan_view(
            scope_value=ws_id, selected_plan_id=plan_v["selected_plan_id"], calendar_mode=CALENDAR_VIEW_MONTH
        )
        v_week = self.ui_ctrl.build_plan_view(
            scope_value=ws_id, selected_plan_id=plan_v["selected_plan_id"], calendar_mode=CALENDAR_VIEW_WEEK
        )
        self.assertIn("sf-month-calendar", v_month["calendar_html"])
        self.assertIn("sf-week-calendar", v_week["calendar_html"])

        # 驗證獨立行事曆頁面與完整 app.build_app() 建構
        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["讀書規劃", "行事曆"], value="讀書規劃")
            s1 = gr.State(value=None)
            s2 = gr.State(value=None)
            p1 = render_study_plan_page(
                app_blocks=demo,
                nav_radio=nav,
                controller=self.ui_ctrl,
                study_plan_scope_state=s1,
                study_plan_weakness_state=s2,
            )
            p2 = render_calendar_page(
                app_blocks=demo,
                nav_radio=nav,
                controller=self.ui_ctrl,
            )
            self.assertIsNotNone(p1)
            self.assertIsNotNone(p2)

        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
