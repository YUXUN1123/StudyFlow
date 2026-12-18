# test_learning_diagnosis.py
"""StudyFlow Phase A Step 3：學習診斷與知識弱點分析單元與跨頁整合測試

測試原則：
1. 全面隔離於暫存目錄，絕不觸碰正式 data/ 目錄。
2. 嚴格阻斷 urllib.request.urlopen（0 次真實雲端 API 呼叫，驗證免 AI 亦可完整運作）。
3. 完整覆蓋全部 11 項需求：
   - 無作答紀錄與未作答教材章節不判為弱點
   - 少量作答（< 3 題）之樣本不足提示，以及 needs_review / unassessed 零污染
   - 不同章節之答對率計算與未標記章節「待分類」處理
   - 知識概念統計與複合優先排序（驗證絕不只依錯題數排序）
   - 六大錯誤類型規則分類（含無明確證據時誠實標記「尚未確認」）
   - 重複出錯概念辨識與近期表現變化（insufficient_data / improving / declining）
   - 不同課程工作區（Workspace）與全域資料嚴格隔離
   - 新增練習後診斷資料即時更新
   - 錯題紀錄與診斷項目關聯及跳轉「錯題管理」
   - 弱點傳遞至「個人化練習」作為出題範圍
   - 學習診斷頁面與 app.build_app() 完整建構無回歸
"""

import copy
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import gradio as gr

import app as studyflow_app
from src.config import NAVIGATION_PAGES
from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_models import (
    build_ai_practice_question,
    build_ai_practice_set_bundle,
    build_material_citation,
)
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.learning_diagnosis_service import (
    LearningDiagnosisService,
    MIN_SAMPLES_FOR_DIAGNOSIS,
    UNCLASSIFIED_CHAPTER,
    UNCLASSIFIED_CONCEPT,
    classify_error_type,
)
from src.data.practice_service import PracticeService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.diagnosis import (
    LearningDiagnosisController,
    SCOPE_GLOBAL_ALL,
    render_diagnosis_page,
)
from src.ui.pages.mistakes import MistakesController
from src.ui.pages.practice import MODE_AI_LABEL, PracticeController


def _make_materials():
    return [
        {
            "material_id": "mat-ch2",
            "title": "機率講義 Ch2.pdf",
            "original_filename": "機率講義 Ch2.pdf",
            "subject": "統計學",
            "chapter": "第二章 條件機率與貝氏定理",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-ch3",
            "title": "機率講義 Ch3.pdf",
            "original_filename": "機率講義 Ch3.pdf",
            "subject": "統計學",
            "chapter": "第三章 隨機變數與期望值",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-ch4-unattempted",
            "title": "機率講義 Ch4.pdf",
            "original_filename": "機率講義 Ch4.pdf",
            "subject": "統計學",
            "chapter": "第四章 常態分配",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
        {
            "material_id": "mat-ds-ch1",
            "title": "資料結構 Ch1.pdf",
            "original_filename": "資料結構 Ch1.pdf",
            "subject": "資料結構",
            "chapter": "第一章 堆疊與佇列",
            "file_type": "pdf",
            "parse_status": "已解析",
        },
    ]


def _append_raw_records(records_file: str, records):
    os.makedirs(os.path.dirname(records_file), exist_ok=True)
    if os.path.exists(records_file):
        with open(records_file, "r", encoding="utf-8") as f:
            doc = json.load(f)
    else:
        doc = {"schema_version": 1, "updated_at": "2026-12-13T00:00:00Z", "records": []}
    doc["records"].extend(records)
    with open(records_file, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)


def _make_ai_record(
    *,
    rec_id: str,
    q_ref: str,
    subject: str = "統計學",
    workspace_id=None,
    is_correct=True,
    status: str = "graded",
    grading_mode: str = "auto_graded",
    question_type: str = "選擇題",
    concepts=None,
    material_id: str = "mat-ch2",
    error_reasons=None,
    missing_key_points=None,
    answered_at: str = "2026-12-10T10:00:00Z",
    counts_toward_accuracy: bool = True,
):
    cits = (
        [
            {
                "material_id": material_id,
                "material_title": f"{material_id}.pdf",
                "file_type": "pdf",
                "page": 10,
                "section_info": "第 10 頁",
                "excerpt": "教材摘錄",
            }
        ]
        if material_id
        else []
    )
    return {
        "practice_record_id": rec_id,
        "record_id": rec_id,
        "question_source": "ai_generated",
        "ai_set_id": "set-demo",
        "ai_question_id": q_ref.split("::")[-1],
        "exam_id": q_ref.split("::")[0],
        "question_id": q_ref.split("::")[-1],
        "question_ref": q_ref,
        "subject": subject,
        "workspace_id": workspace_id,
        "question_type": question_type,
        "practice_mode": "ai_practice",
        "user_answer": "A",
        "status": status,
        "grading_mode": grading_mode,
        "is_correct": is_correct,
        "evaluation_status": "evaluated" if status == "graded" else "needs_review",
        "counts_toward_accuracy": counts_toward_accuracy,
        "eligible_for_wrong_book": bool(status == "graded" and is_correct is False),
        "concepts": list(concepts) if concepts is not None else [],
        "material_citations": cits,
        "grading_result": {
            "status": status,
            "is_correct": is_correct,
            "error_reasons": list(error_reasons or []),
            "missing_key_points": list(missing_key_points or []),
            "concepts": list(concepts) if concepts is not None else [],
            "feedback": "",
        },
        "answered_at": answered_at,
        "created_at": answered_at,
        "completed_at": answered_at if status == "graded" else None,
    }


class TestLearningDiagnosisStep3(unittest.TestCase):
    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("學習診斷測試嚴禁呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_diagnosis_")
        self.materials = _make_materials()

        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.tmp_dir, "workspaces"),
            auto_recover=True,
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)

        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice"),
            auto_recover=True,
        )
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.records_file = os.path.join(self.tmp_dir, "practice_records.json")
        self.fake_llm = MagicMock()
        self.grading_svc = AIGradingService(llm_client=self.fake_llm)
        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=self.records_file,
            wrong_question_service=self.wrong_svc,
            exams_loader=lambda: [],
            questions_loader=lambda _eid: [],
            ai_cache_file=os.path.join(self.tmp_dir, "ai_cache.json"),
            ai_practice_repository=self.ai_repo,
            ai_grading_service=self.grading_svc,
            workspace_service=self.ws_svc,
        )
        self.diag_svc = LearningDiagnosisService(
            practice_service=self.practice_svc,
            wrong_question_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
        )
        self.diag_ctrl = LearningDiagnosisController(diagnosis_service=self.diag_svc)

    def tearDown(self):
        self._urlopen_patcher.stop()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # 1. 無作答紀錄時的狀態 ＋ 未作答教材章節絕不判為弱點
    def test_01_empty_records_and_unattempted_chapters_not_weaknesses(self):
        report = self.diag_svc.diagnose(subject="統計學", global_only=True)
        self.assertEqual(report["overview"]["completed_graded_count"], 0)
        self.assertIsNone(report["overview"]["accuracy_rate"])
        self.assertEqual(report["overview"]["confidence_level"], "none")
        self.assertEqual(report["priority_review_items"], [])
        self.assertEqual(report["chapter_performance"], [])
        self.assertEqual(report["concept_performance"], [])
        self.assertEqual(report["recent_trend"]["status"], "insufficient_data")

        # 教材中三個統計學章節均應出現在 unattempted_material_chapters，但絕不進入弱點
        unatt_chs = {u["chapter"] for u in report["unattempted_material_chapters"]}
        self.assertIn("第四章 常態分配", unatt_chs)
        self.assertIn("第二章 條件機率與貝氏定理", unatt_chs)

        view = self.diag_ctrl.build_view(scope_value=SCOPE_GLOBAL_ALL)
        self.assertIn("尚無已完成批改的練習紀錄", view["overview_html"])
        self.assertIn("不判定為弱點", view["boundaries_html"])
        self.assertFalse(view["can_jump_practice"])
        self.assertFalse(view["can_jump_mistakes"])

    # 2. 少量作答（< 3 題）之樣本不足提示 ＋ needs_review / unassessed 零污染
    def test_02_insufficient_samples_and_zero_pollution_guard(self):
        _append_raw_records(
            self.records_file,
            [
                _make_ai_record(
                    rec_id="r1",
                    q_ref="ai_set_s1::q1",
                    is_correct=False,
                    concepts=["條件機率"],
                    material_id="mat-ch2",
                    error_reasons=["公式分母代錯"],
                    answered_at="2026-12-10T10:00:00Z",
                ),
                _make_ai_record(
                    rec_id="r2",
                    q_ref="ai_set_s1::q2",
                    is_correct=True,
                    concepts=["條件機率"],
                    material_id="mat-ch2",
                    answered_at="2026-12-10T10:05:00Z",
                ),
                # needs_review 絕不得計入有效作答或答對率
                _make_ai_record(
                    rec_id="r3-nr",
                    q_ref="ai_set_s1::q3",
                    is_correct=None,
                    status="needs_review",
                    grading_mode="needs_review",
                    concepts=["條件機率"],
                    material_id="mat-ch2",
                    counts_toward_accuracy=False,
                    answered_at="2026-12-10T10:10:00Z",
                ),
                # unassessed 亦不得計入
                {
                    "record_id": "r4-unassessed",
                    "question_ref": "exam1::q9",
                    "exam_id": "exam1",
                    "question_id": "q9",
                    "subject": "統計學",
                    "question_type": "計算題",
                    "grading_mode": "unassessed",
                    "is_correct": None,
                    "evaluation_status": "pending_self_eval",
                    "answered_at": "2026-12-10T10:15:00Z",
                },
            ],
        )

        report = self.diag_svc.diagnose(subject="統計學", global_only=True)
        ov = report["overview"]
        self.assertEqual(ov["completed_graded_count"], 2)
        self.assertEqual(ov["accuracy_rate"], 50.0)
        self.assertEqual(ov["needs_review_excluded"], 1)
        self.assertEqual(ov["unassessed_excluded"], 1)
        self.assertFalse(ov["is_sufficient_sample"])
        self.assertEqual(ov["confidence_level"], "insufficient")

        # 僅 2 筆有效作答 (< MIN_SAMPLES_FOR_DIAGNOSIS=3)，不可進入確定優先弱點，應進入 insufficient_data_items
        self.assertEqual(report["priority_review_items"], [])
        self.assertGreaterEqual(len(report["insufficient_data_items"]), 1)
        cond_item = next(c for c in report["concept_performance"] if c["concept"] == "條件機率")
        self.assertEqual(cond_item["diagnosis_status"], "insufficient")
        self.assertIn("資料不足", cond_item["confidence_label"])

    # 3 & 4. 不同章節答對率、未標記章節／概念「待分類」、複合優先排序（絕不只依錯題數排序）
    def test_03_chapter_accuracy_unclassified_and_composite_priority_ranking(self):
        recs = []
        # 概念 A（條件機率，第二章）：3 題錯 2 題（答對率 33.3%），同一題重複錯且尚待複習 -> 高優先弱點
        recs.extend([
            _make_ai_record(
                rec_id="ca1", q_ref="ai_set_a::q1", is_correct=False, concepts=["條件機率"],
                material_id="mat-ch2", error_reasons=["將條件機率與交集機率混淆"], answered_at="2026-12-10T09:00:00Z",
            ),
            _make_ai_record(
                rec_id="ca2", q_ref="ai_set_a::q1", is_correct=False, concepts=["條件機率"],
                material_id="mat-ch2", error_reasons=["將條件機率與交集機率混淆"], answered_at="2026-12-10T09:10:00Z",
            ),
            _make_ai_record(
                rec_id="ca3", q_ref="ai_set_a::q2", is_correct=True, concepts=["條件機率"],
                material_id="mat-ch2", answered_at="2026-12-10T09:20:00Z",
            ),
        ])
        self.wrong_svc.record_wrong_question(
            "ai_set_a", "q1", subject="統計學", question_source="ai_generated",
            concepts=["條件機率"], error_reasons=["將條件機率與交集機率混淆"], status="待複習",
        )
        self.wrong_svc.record_wrong_question(
            "ai_set_a", "q1", subject="統計學", question_source="ai_generated",
            concepts=["條件機率"], error_reasons=["將條件機率與交集機率混淆"], status="待複習",
        )

        # 概念 B（期望值，第三章）：10 題錯 3 題（答對率 70.0%，錯題總數 3 > 概念 A 的 2，但後期全對且錯題已掌握）
        for i in range(3):
            recs.append(_make_ai_record(
                rec_id=f"cb_w{i}", q_ref=f"ai_set_b::qw{i}", is_correct=False, concepts=["期望值"],
                material_id="mat-ch3", error_reasons=["數值計算錯誤"], answered_at=f"2026-12-09T0{i}:00:00Z",
            ))
            self.wrong_svc.record_wrong_question(
                "ai_set_b", f"qw{i}", subject="統計學", question_source="ai_generated",
                concepts=["期望值"], error_reasons=["數值計算錯誤"], status="已掌握",
            )
        for i in range(7):
            recs.append(_make_ai_record(
                rec_id=f"cb_c{i}", q_ref=f"ai_set_b::qc{i}", is_correct=True, concepts=["期望值"],
                material_id="mat-ch3", answered_at=f"2026-12-11T0{i}:00:00Z",
            ))

        # 未標記章節與概念的考古題紀錄 -> 必須誠實歸類為待分類，不可捏造
        recs.append({
            "record_id": "past_uncls_1",
            "question_ref": "exam_legacy::q1",
            "exam_id": "exam_legacy",
            "question_id": "q1",
            "subject": "統計學",
            "question_type": "選擇題",
            "grading_mode": "auto_graded",
            "is_correct": False,
            "evaluation_status": "evaluated",
            "answered_at": "2026-12-10T08:00:00Z",
        })
        _append_raw_records(self.records_file, recs)

        report = self.diag_svc.diagnose(subject="統計學", global_only=True)

        # 驗證各章節答對率精確計算
        ch_map = {c["chapter"]: c for c in report["chapter_performance"]}
        self.assertEqual(ch_map["第二章 條件機率與貝氏定理"]["accuracy_rate"], 33.3)
        self.assertEqual(ch_map["第三章 隨機變數與期望值"]["accuracy_rate"], 70.0)
        self.assertIn(UNCLASSIFIED_CHAPTER, ch_map)
        self.assertFalse(ch_map[UNCLASSIFIED_CHAPTER]["is_classified"])

        # 驗證待分類概念存在於 unclassified_items
        uncls_names = {u["concept"] or u["chapter"] for u in report["unclassified_items"]}
        self.assertIn(UNCLASSIFIED_CONCEPT, uncls_names)
        self.assertIn(UNCLASSIFIED_CHAPTER, uncls_names)

        # 驗證複合優先排序：條件機率（錯 2 次、33.3%、重複未掌握）必須排在期望值（錯 3 次、70%、已掌握）前面！
        prio = report["priority_review_items"]
        self.assertGreaterEqual(len(prio), 2)
        self.assertEqual(prio[0]["concept"], "條件機率")
        self.assertEqual(prio[1]["concept"], "期望值")
        self.assertGreater(prio[0]["priority_score"], prio[1]["priority_score"])
        self.assertEqual(prio[0]["diagnosis_status"], "weakness")

        # 驗證重複出錯辨識
        rep_names = [r["concept"] for r in report["repeated_weaknesses"]]
        self.assertIn("條件機率", rep_names)

    # 5. 六大錯誤類型分類與證據可解釋性
    def test_04_error_type_classification_all_six_categories(self):
        cases = [
            (
                _make_ai_record(rec_id="e1", q_ref="s::1", is_correct=False, error_reasons=["混淆互斥事件與獨立事件"]),
                "concept_confusion",
            ),
            (
                _make_ai_record(rec_id="e2", q_ref="s::2", is_correct=False, error_reasons=["忘記套用條件機率公式分母 P(B)"]),
                "formula_or_definition",
            ),
            (
                _make_ai_record(rec_id="e3", q_ref="s::3", is_correct=False, question_type="計算題", error_reasons=["最後百分比小數點計算錯誤"]),
                "calculation_error",
            ),
            (
                _make_ai_record(rec_id="e4", q_ref="s::4", is_correct=False, error_reasons=["看錯題意，忽略題目問的是不發生的機率"]),
                "question_misreading",
            ),
            (
                _make_ai_record(rec_id="e5", q_ref="s::5", is_correct=False, missing_key_points=["未說明樣本空間縮小之核心觀念"]),
                "conceptual_gap",
            ),
            (
                # 僅有單選題一般選項不符，無具體錯因 -> 必須誠實標示為 unconfirmed
                _make_ai_record(rec_id="e6", q_ref="s::6", is_correct=False, error_reasons=["所選選項 B 與標準答案 A 不符。"]),
                "unconfirmed",
            ),
        ]
        for rec, expected_type in cases:
            res = classify_error_type(rec)
            self.assertEqual(res["error_type"], expected_type, msg=f"record={rec['record_id']} got={res}")

        _append_raw_records(self.records_file, [r for r, _ in cases])
        report = self.diag_svc.diagnose(subject="統計學", global_only=True)
        found_types = {e["error_type"]: e["count"] for e in report["error_type_summary"]}
        for _, expected_type in cases:
            self.assertEqual(found_types.get(expected_type), 1)

    # 6. 近期學習表現變化（進步 vs 下滑）
    def test_05_recent_trend_improving_and_declining(self):
        # 前 3 題全錯 -> 後 3 題全對 => improving (+100%)
        ws_imp = self.ws_svc.create_workspace("進步測試課程")["workspace"]["workspace_id"]
        _append_raw_records(
            self.records_file,
            [
                _make_ai_record(rec_id=f"imp_{i}", q_ref=f"s::imp_{i}", workspace_id=ws_imp, is_correct=(i >= 3),
                                concepts=["條件機率"], answered_at=f"2026-12-0{i+1}T10:00:00Z")
                for i in range(6)
            ],
        )
        rep_imp = self.diag_svc.diagnose(workspace_id=ws_imp)
        self.assertEqual(rep_imp["recent_trend"]["status"], "improving")
        self.assertEqual(rep_imp["recent_trend"]["delta_pct"], 100.0)

        # 前 3 題全對 -> 後 3 題全錯 => declining (-100%)
        ws_dec = self.ws_svc.create_workspace("下滑測試課程")["workspace"]["workspace_id"]
        _append_raw_records(
            self.records_file,
            [
                _make_ai_record(rec_id=f"dec_{i}", q_ref=f"s::dec_{i}", workspace_id=ws_dec, is_correct=(i < 3),
                                concepts=["條件機率"], answered_at=f"2026-12-0{i+1}T10:00:00Z")
                for i in range(6)
            ],
        )
        rep_dec = self.diag_svc.diagnose(workspace_id=ws_dec)
        self.assertEqual(rep_dec["recent_trend"]["status"], "declining")
        self.assertEqual(rep_dec["recent_trend"]["delta_pct"], -100.0)

    # 7. 課程工作區之間與全域之嚴格隔離
    def test_06_strict_course_workspace_isolation(self):
        ws_stat = self.ws_svc.create_workspace("統計學課程")["workspace"]["workspace_id"]
        ws_ds = self.ws_svc.create_workspace("資料結構課程")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_stat, "mat-ch2")
        self.ws_svc.add_material_to_workspace(ws_ds, "mat-ds-ch1")

        _append_raw_records(
            self.records_file,
            [
                # ws_stat 3 題
                _make_ai_record(rec_id="s1", q_ref="s::1", subject="統計學", workspace_id=ws_stat, is_correct=False, concepts=["條件機率"], material_id="mat-ch2"),
                _make_ai_record(rec_id="s2", q_ref="s::2", subject="統計學", workspace_id=ws_stat, is_correct=False, concepts=["條件機率"], material_id="mat-ch2"),
                _make_ai_record(rec_id="s3", q_ref="s::3", subject="統計學", workspace_id=ws_stat, is_correct=True, concepts=["條件機率"], material_id="mat-ch2"),
                # ws_ds 3 題
                _make_ai_record(rec_id="d1", q_ref="d::1", subject="資料結構", workspace_id=ws_ds, is_correct=True, concepts=["堆疊 Stack"], material_id="mat-ds-ch1"),
                _make_ai_record(rec_id="d2", q_ref="d::2", subject="資料結構", workspace_id=ws_ds, is_correct=True, concepts=["堆疊 Stack"], material_id="mat-ds-ch1"),
                _make_ai_record(rec_id="d3", q_ref="d::3", subject="資料結構", workspace_id=ws_ds, is_correct=True, concepts=["堆疊 Stack"], material_id="mat-ds-ch1"),
                # 全域 1 題
                _make_ai_record(rec_id="g1", q_ref="g::1", subject="統計學", workspace_id=None, is_correct=True, concepts=["全域專屬概念"], material_id="mat-ch3"),
            ],
        )

        r_stat = self.diag_svc.diagnose(workspace_id=ws_stat)
        r_ds = self.diag_svc.diagnose(workspace_id=ws_ds)
        r_global = self.diag_svc.diagnose(global_only=True)

        self.assertEqual(r_stat["overview"]["completed_graded_count"], 3)
        self.assertEqual({c["concept"] for c in r_stat["concept_performance"]}, {"條件機率"})

        self.assertEqual(r_ds["overview"]["completed_graded_count"], 3)
        self.assertEqual({c["concept"] for c in r_ds["concept_performance"]}, {"堆疊 Stack"})
        self.assertEqual(r_ds["overview"]["accuracy_rate"], 100.0)

        self.assertEqual(r_global["overview"]["completed_graded_count"], 1)
        self.assertEqual({c["concept"] for c in r_global["concept_performance"]}, {"全域專屬概念"})

    # 8, 9, 10. 新增練習後即時更新診斷 ＋ 錯題關聯跳轉 ＋ 弱點傳遞至個人化練習
    def test_07_live_practice_updates_diagnosis_and_cross_page_handoffs(self):
        ws_id = self.ws_svc.create_workspace("大二統計實戰")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_id, "mat-ch2")

        # 建立一組 3 題 AI 選擇題並透過真實 PracticeService.submit_ai_answer() 作答
        cit = build_material_citation({
            "material_id": "mat-ch2",
            "material_title": "機率講義 Ch2.pdf",
            "file_type": "pdf",
            "page": 12,
            "excerpt": "條件機率定義 P(A|B) = P(A∩B)/P(B)",
        })
        qs = [
            build_ai_practice_question({
                "ai_question_id": f"q{i}",
                "set_id": "set-live-1",
                "index": i,
                "subject": "統計學",
                "workspace_id": ws_id,
                "question_type": "選擇題",
                "difficulty": "基礎",
                "stem": f"第 {i} 題：已知條件下求交集機率。",
                "options": ["A) 0.20", "B) 0.40", "C) 0.50", "D) 0.80"],
                "correct_answer": "A",
                "answer_format": "mcq_option",
                "solution_steps": ["套用一般乘法法則得 0.20"],
                "explanation": "依據一般乘法法則計算。",
                "grading_rubric": {
                    "key_points": ["套用一般乘法法則"],
                    "common_mistakes": ["混淆條件機率與交集機率"],
                    "acceptable_variants": ["A"],
                },
                "concepts": ["貝氏與條件機率"],
                "material_citations": [cit],
            })
            for i in (1, 2, 3)
        ]
        bundle = build_ai_practice_set_bundle(
            {
                "set_id": "set-live-1",
                "title": "條件機率練習組",
                "subject": "統計學",
                "workspace_id": ws_id,
                "generation_version": "gen_v1",
                "material_scope": {"used_material_ids": ["mat-ch2"]},
                "style_reference": {"used_style": False, "profile_id": None, "profile_version": None},
            },
            questions=qs,
        )
        self.ai_repo.create_set(bundle)

        # 作答前：0 題
        scope_val = self.diag_ctrl.encode_workspace_scope(ws_id)
        before = self.diag_ctrl.build_view(scope_value=scope_val)
        self.assertEqual(before["report"]["overview"]["completed_graded_count"], 0)

        # 實際透過 PracticeService 提交 3 題（錯 2 題、對 1 題）
        self.practice_svc.submit_ai_answer("set-live-1", "q1", "B", workspace_id=ws_id)
        self.practice_svc.submit_ai_answer("set-live-1", "q2", "B", workspace_id=ws_id)
        self.practice_svc.submit_ai_answer("set-live-1", "q3", "A", workspace_id=ws_id)

        # 作答後：診斷資料即時更新，出現優先弱點「貝氏與條件機率」，且關聯 2 筆錯題
        after = self.diag_ctrl.build_view(scope_value=scope_val)
        rep = after["report"]
        self.assertEqual(rep["overview"]["completed_graded_count"], 3)
        self.assertEqual(rep["overview"]["accuracy_rate"], 33.3)
        self.assertEqual(rep["overview"]["wrong_book_total"], 2)
        self.assertEqual(len(rep["priority_review_items"]), 1)
        weak_item = rep["priority_review_items"][0]
        self.assertEqual(weak_item["concept"], "貝氏與條件機率")
        self.assertEqual(weak_item["chapter"], "第二章 條件機率與貝氏定理")
        self.assertEqual(len(weak_item["related_wrong_ids"]), 2)

        # 驗證點擊弱點 -> 傳遞至「錯題管理」並精準篩選與選中錯題
        m_prep = self.diag_ctrl.prepare_mistakes_target(scope_val, weak_item["item_key"])
        self.assertTrue(m_prep["ok"])
        mistakes_ctrl = MistakesController(
            wrong_service=self.wrong_svc,
            practice_service=self.practice_svc,
            workspace_service=self.ws_svc,
        )
        m_view = mistakes_ctrl.apply_diagnosis_filter_target(m_prep["payload"])
        self.assertEqual(m_view["scope_value"], ws_id)
        self.assertEqual(m_view["subject_value"], "統計學")
        self.assertIn(m_view["selected_wrong_id"], weak_item["related_wrong_ids"])
        self.assertIn("學習診斷", m_view["action_notice_html"])

        # 驗證點擊弱點 -> 傳遞至「個人化練習」作為 AI 出題範圍
        p_prep = self.diag_ctrl.prepare_practice_target(scope_val, weak_item["item_key"])
        self.assertTrue(p_prep["ok"])
        practice_ctrl = PracticeController(
            practice_service=self.practice_svc,
            wrong_service=self.wrong_svc,
            workspace_service=self.ws_svc,
            materials_loader=lambda: copy.deepcopy(self.materials),
            llm_client=self.fake_llm,
        )
        p_applied = practice_ctrl.apply_weakness_practice_target(p_prep["payload"])
        self.assertEqual(p_applied["ai_opts"]["scope_value"], ws_id)
        self.assertEqual(p_applied["ai_opts"]["subject_value"], "統計學")
        self.assertEqual(p_applied["unit_or_concept"], "貝氏與條件機率")
        self.assertEqual(p_applied["view"]["mode_label"], MODE_AI_LABEL)
        self.assertIn("貝氏與條件機率", p_applied["view"]["status_notice_html"])

    # 11. 學習診斷 UI 頁面建構、導覽註冊與完整 app.build_app() 無回歸
    def test_08_diagnosis_ui_page_and_full_app_build(self):
        self.assertIn("學習診斷", NAVIGATION_PAGES)

        with gr.Blocks() as demo:
            nav = gr.Radio(choices=NAVIGATION_PAGES, value="學習診斷")
            pw_state = gr.State(value=None)
            mf_state = gr.State(value=None)
            ds_state = gr.State(value=None)
            page = render_diagnosis_page(
                app_blocks=demo,
                nav_radio=nav,
                page_name="學習診斷",
                controller=self.diag_ctrl,
                practice_weakness_state=pw_state,
                mistakes_filter_state=mf_state,
                diagnosis_scope_state=ds_state,
            )
            self.assertIsNotNone(page)

        btn_labels = [
            getattr(c, "value", "")
            for c in demo.blocks.values()
            if isinstance(c, gr.Button)
        ]
        self.assertIn("針對此弱點建立個人化練習", btn_labels)
        self.assertIn("前往「錯題管理」檢視相關錯題", btn_labels)

        full_app = studyflow_app.build_app()
        self.assertIsInstance(full_app, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
