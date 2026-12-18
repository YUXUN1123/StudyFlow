# test_chapter_review_quality_upgrade.py
"""StudyFlow 個人化章節複習品質重新設計 — 長期回歸驗收測試

涵蓋 10 大驗收標準（全隔離 temp 目錄，絕不寫入正式 data/，不呼叫真實雲端 API）：
1. 知識架構不再逐頁堆疊，跨整份教材（65 頁統計學、24 頁資料結構）語意聚類。
2. 排除投影片雜訊（講師姓名、練習頁、Example/Note、雙欄錯位亂碼、純標題圖片頁）。
3. 公式 5 分流（真正數學公式 / 符號定義 / 事件定義 / 待確認不完整公式 / 例題算式）。
4. 完整例題解析與誠實解答來源（material_original / ai_derived / unsolved_in_material）。
5. 實證概念比較（嚴格過濾「容易忽略前提條件」等空泛套話）。
6. 個人錯題深度教學（真實統計學兩筆錯題：案例 A 排列與組合、案例 B 邊際機率 — 本地權威輔導與雲端 AI 深度輔導＋新相似練習題）。
7. 正確保留 PDF 真實頁碼與 DOCX 段落來源，不虛構頁碼。
8. 使用者手動編輯之 StudyNote 內容完整被讀取、尊重並呈現。
9. Workspace 與教材／跨使用者嚴格隔離不洩漏。
10. 雲端 AI 與本地規則模式誠實區分能力與限制，且 UI HTML 渲染正確完整。
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.chapter_review_models import validate_chapter_review_bundle
from src.data.chapter_review_quality import (
    classify_chapter_formula_candidate,
    is_generic_chapter_comparison,
    validate_and_sanitize_chapter_review,
)
from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import ChapterReviewService, ChapterReviewValidationError
from src.data.learning_diagnosis_service import LearningDiagnosisService
from src.data.material_service import MaterialService
from src.data.practice_service import PracticeService
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.chapter_review_panel import _render_six_sections_html


STAT_MATERIAL_ID = "5db73ee2-305c-4b01-914a-9f2631646215"
DS_MATERIAL_ID = "e00be44c-9073-40fa-8b46-28988ea8ced7"


class _FakeCloudLLMClient:
    """模擬平台雲端 AI（不呼叫真實雲端 API），驗證 Map + Synthesis + 個人錯題專責教學完整資料流"""

    def __init__(self, map_payload, synth_payload=None):
        self.map_payload = map_payload
        self.synth_payload = synth_payload
        self.prompts = []

    def resolve_runtime_config(self, ai_source="platform", **kwargs):
        return {
            "provider": "gemini",
            "model": "gemini-2.5-flash-lite",
            "has_key": True,
            "config_error": "",
        }

    def sanitize_error_message(self, exc, default_message="error"):
        return str(exc) or default_message

    def generate_json(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if "跨頁統一知識架構" in prompt and self.synth_payload is not None:
            return self.synth_payload
        return self.map_payload


class TestChapterReviewQualityUpgrade(unittest.TestCase):
    """個人化章節複習品質重新設計驗收測試"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.review_repo = JsonChapterReviewRepository(storage_dir=str(self.tmp_dir / "reviews"))
        self.note_repo = JsonStudyNoteRepository(storage_dir=str(self.tmp_dir / "notes"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_formula_five_way_classifier_and_generic_comparison_gate(self):
        """測試 1: 公式 5 分流（真正公式 / 符號 / 事件 / 不完整待確認 / 例題算式）與空泛比較過濾"""
        # 真正數學公式
        f1 = classify_chapter_formula_candidate("P(A or B) = P(A) + P(B) - P(A and B)")
        self.assertEqual(f1["kind"], "verified_formula")

        f2 = classify_chapter_formula_candidate("執行每個操作的時間為 O(1)")
        self.assertEqual(f2["kind"], "verified_formula")
        self.assertEqual(f2["formula"], "O(1)")

        # 事件定義絕不可當數學公式
        e1 = classify_chapter_formula_candidate("A = Planned to Purchase")
        self.assertEqual(e1["kind"], "event_def")
        self.assertEqual(e1["symbol"], "A")

        # 符號／變數定義
        s1 = classify_chapter_formula_candidate("P(A) = marginal probability of A")
        self.assertEqual(s1["kind"], "symbol_def")
        s2 = classify_chapter_formula_candidate("為t = -1代表空的堆疊)")
        self.assertEqual(s2["kind"], "symbol_def")
        self.assertEqual(s2["symbol"], "t")

        # PDF 斷裂下標／殘缺分式必須標為待確認（絕不補造）
        inc1 = classify_chapter_formula_candidate("P(A) = P(A and B ) + P(A and B ) +  + P(A an d B )  1  2  k")
        self.assertEqual(inc1["kind"], "incomplete_formula")
        inc2 = classify_chapter_formula_candidate("P(A | B )P(B )")
        self.assertEqual(inc2["kind"], "incomplete_formula")

        # 具體例題算式不混入一般公式
        ex1 = classify_chapter_formula_candidate("P(Red or Ace) = P(Red) + P(Ace) - P(Red and Ace)")
        self.assertEqual(ex1["kind"], "example_equation")
        ex2 = classify_chapter_formula_candidate("= 26/52 + 4/52 - 2/52 = 28/52")
        self.assertEqual(ex2["kind"], "example_equation")

        # 嚴格拒絕空泛套話比較（即使 concept_a / concept_b 有值）
        self.assertTrue(
            is_generic_chapter_comparison({
                "concept_a": "排列",
                "concept_b": "組合",
                "difference": "容易忽略前提條件",
                "common_error": "注意前提條件",
            })
        )
        self.assertFalse(
            is_generic_chapter_comparison({
                "concept_a": "排列",
                "concept_b": "組合",
                "key_dimension": "順序是否影響結果",
                "difference": "排列將選取順序視為不同結果，組合則不計先後順序。",
                "how_to_distinguish": "交換兩元素位置若屬不同排法用排列，否則用組合。",
            })
        )

    def test_02_real_65p_statistics_material_and_two_real_wrong_questions_local_mode(self):
        """測試 2: 65 頁真實統計學教材（機率2025 (3).pdf）與兩筆真實統計學錯題完整驗收（本地規則模式）"""
        if not MaterialService.get_material_content(STAT_MATERIAL_ID):
            self.skipTest("工作區未包含真實統計學教材 5db73ee2-305c-4b01-914a-9f2631646215")

        with patch.dict(os.environ, {
            "STUDYFLOW_PLATFORM_PROVIDER": "",
            "STUDYFLOW_PLATFORM_MODEL": "",
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "OPENAI_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
        }):
            svc = ChapterReviewService(
                repository=self.review_repo,
                study_note_service=StudyNoteService(),
                wrong_question_service=WrongQuestionService(),
                practice_service=PracticeService(),
                diagnosis_service=LearningDiagnosisService(),
            )
            bundle = svc.generate_chapter_review(
                subject="統計學",
                material_ids=[STAT_MATERIAL_ID],
            )

        val = validate_chapter_review_bundle(bundle)
        self.assertTrue(val["valid"], f"主檔驗證失敗：{val['errors']}")

        rev = bundle["review"]
        rc = bundle["review_content"]
        st = rc["chapter_learning_structure"]
        qr = rc["quality_report"]

        # 1. 誠實揭露本地規則模式與限制
        self.assertEqual(rev["generation_mode"], "local_rule_fallback")
        self.assertEqual(qr["capability_mode"], "local_rule_fallback")
        self.assertIn("本地規則模式", qr["capability_disclosure"])
        self.assertTrue(len(qr["limitations"]) >= 2)

        # 2. 知識架構不再逐頁堆疊，覆蓋整份 65 頁（包含後半段條件機率、貝氏定理、計次／排列／組合），且不含純練習頁
        hier = st["knowledge_hierarchy"]
        self.assertGreaterEqual(len(hier), 6)
        self.assertLessEqual(len(hier), 14)
        all_hier_pages = sorted({s["page"] for m in hier for s in m["sources"] if s.get("page")})
        self.assertGreaterEqual(max(all_hier_pages), 58, "應覆蓋 65 頁後半段計次／排列／組合，不可截斷於前 15 頁")
        for m in hier:
            self.assertNotIn(m["core_concept"].strip(), ("練習", "Example", "Note", "Exercise"))

        # 3. 嚴格公式 5 分流：真正公式無事件定義與斷裂公式，待確認公式與事件定義獨立列出
        formulas = rc["important_formulas_and_calculations"]
        self.assertGreaterEqual(len(formulas), 4)
        for f in formulas:
            self.assertEqual(f["verification_status"], "verified")
            self.assertNotIn("Planned to Purchase", f["formula"])
            self.assertNotIn("an d", f["formula"])
            self.assertNotIn("Red or Ace", f["formula"])
        self.assertGreaterEqual(len(rc["event_definitions"]), 3, "應正確分離事件定義（如 A = Planned to Purchase）")
        self.assertGreaterEqual(len(rc["incomplete_or_unverified_formulas"]), 2, "PDF 斷裂下標公式應誠實標示待確認")

        # 4. 概念比較具實證區分維度且無空泛套話
        comps = rc["common_misconceptions"]
        self.assertGreaterEqual(len(comps), 2)
        comp_text = " ".join(f"{c['similar_concepts']} {c['key_dimension']} {c['how_to_distinguish']}" for c in comps)
        self.assertIn("順序", comp_text)
        for c in comps:
            self.assertNotEqual(c.get("overlooked_conditions"), "容易忽略前提條件")

        # 5. 多頁例題完整合併並誠實標示 answer_source
        examples = rc["examples_and_applications"]
        self.assertGreaterEqual(len(examples), 5)
        for ex in examples:
            self.assertIn(ex["answer_source"], ("material_original", "ai_derived", "unsolved_in_material"))
            self.assertTrue(len(ex["sources"]) >= 1)

        # 6. 兩筆真實統計學錯題逐題深度輔導（案例 A 排列 7 選 3 = 210；案例 B 邊際機率 = 0.38）
        pw = rc["personal_weakness_focus"]
        self.assertEqual(pw["personalization_mode"], "personalized")
        tuts = pw["wrong_question_tutorials"]
        self.assertGreaterEqual(len(tuts), 2)

        perm_tut = next((t for t in tuts if "排列" in t["concept_focus"] or "Permutation" in t["concept_focus"]), None)
        marg_tut = next((t for t in tuts if "邊際機率" in t["concept_focus"] or "Marginal" in t["concept_focus"]), None)
        self.assertIsNotNone(perm_tut, "應包含真實錯題案例 A：排列 (Permutations)")
        self.assertIsNotNone(marg_tut, "應包含真實錯題案例 B：邊際機率 (Marginal probability)")

        # 案例 A 驗收：保留原題、學生錯答 35、正確答案 210、順序判斷與 7×6×5=210 步驟
        self.assertIn("35", perm_tut["user_answer"])
        self.assertIn("210", perm_tut["correct_answer"])
        self.assertIn("順序", perm_tut["correct_concept"] + " ".join(perm_tut["step_by_step_solution"]))
        self.assertTrue(any("210" in s for s in perm_tut["step_by_step_solution"]))
        self.assertEqual(perm_tut["similar_practice_question"]["source_type"], "unavailable_in_local_mode")

        # 案例 B 驗收：保留原題、學生錯答、正確答案 0.38、未降雨 0.70 與 0.80×0.30 + 0.20×0.70 = 0.38
        self.assertTrue(bool(marg_tut["user_answer"]))
        self.assertIn("0.38", marg_tut["correct_answer"])
        joined_marg = marg_tut["error_analysis"] + " " + " ".join(marg_tut["step_by_step_solution"]) + " " + " ".join(marg_tut["pitfalls_to_avoid"])
        self.assertIn("0.70", joined_marg)
        self.assertIn("0.38", joined_marg)

        # 7. UI HTML 安全渲染完整涵蓋能力揭露、公式分流與個人錯題輔導卡片
        html_out = _render_six_sections_html(bundle)
        self.assertIn("sf-review-capability-box", html_out)
        self.assertIn("事件定義（非數學公式）", html_out)
        self.assertIn("不完整或待核對公式", html_out)
        self.assertIn("sf-wrong-tutorial-card", html_out)
        self.assertIn("210", html_out)
        self.assertIn("0.38", html_out)

    def test_03_real_24p_data_structures_material_local_mode(self):
        """測試 3: 24 頁真實資料結構教材（堆疊.pdf）驗收（去雜訊、無雙欄錯位、複雜度公式、應用例題）"""
        if not MaterialService.get_material_content(DS_MATERIAL_ID):
            self.skipTest("工作區未包含真實資料結構教材 e00be44c-9073-40fa-8b46-28988ea8ced7")

        with patch.dict(os.environ, {
            "STUDYFLOW_PLATFORM_PROVIDER": "",
            "STUDYFLOW_PLATFORM_MODEL": "",
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "OPENAI_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
        }):
            svc = ChapterReviewService(
                repository=self.review_repo,
                study_note_service=StudyNoteService(),
                wrong_question_service=WrongQuestionService(),
                practice_service=PracticeService(),
                diagnosis_service=LearningDiagnosisService(),
            )
            bundle = svc.generate_chapter_review(
                subject="資料結構",
                material_ids=[DS_MATERIAL_ID],
            )

        val = validate_chapter_review_bundle(bundle)
        self.assertTrue(val["valid"], f"主檔驗證失敗：{val['errors']}")

        rc = bundle["review_content"]
        st = rc["chapter_learning_structure"]
        hier = st["knowledge_hierarchy"]

        # 模組收斂合理，不逐頁輸出 24 頁，涵蓋至結尾括號／標籤配對
        self.assertGreaterEqual(len(hier), 4)
        self.assertLessEqual(len(hier), 10)
        all_pages = sorted({s["page"] for m in hier for s in m["sources"] if s.get("page")})
        self.assertGreaterEqual(max(all_pages), 21)

        # 核心概念無雙欄錯位亂碼
        concepts = rc["core_concepts"]
        self.assertGreaterEqual(len(concepts), 4)
        for c in concepts:
            self.assertNotIn("插入一個 出是否在stack", c["definition"])
            self.assertNotIn("的範例(程)", c["definition"])

        # 複雜度公式正確辨識，變數 t = -1 歸類於 symbol_definitions 而非待確認公式
        f_strs = [f["formula"] for f in rc["important_formulas_and_calculations"]]
        self.assertIn("O(1)", f_strs)
        self.assertEqual(len(rc["incomplete_or_unverified_formulas"]), 0)
        self.assertTrue(any(sd["symbol"] == "t" for sd in rc["symbol_definitions"]))

        # 應用與演算法範例不再為 0 筆，且不會將 for 迴圈當作數值答案
        examples = rc["examples_and_applications"]
        self.assertGreaterEqual(len(examples), 4)
        for ex in examples:
            self.assertNotIn("for i = 0", ex["final_answer"])

    def test_04_cloud_ai_map_synthesis_personalized_mistake_tutoring_and_ai_derived_badge(self):
        """測試 4: 雲端 AI 模式完整流程 — 跨批知識統整、AI 推導例題標示、個人錯題深度教學與全新相似練習題"""
        mock_mats = [{
            "material_id": "mat-stat-cloud",
            "title": "機率統計講義.pdf",
            "subject": "統計學",
            "file_type": "pdf",
        }]
        mock_content = {
            "file_type": "pdf",
            "pages": [
                {"page": 46, "text": "邊際機率\nP(A) = P(A|B1)P(B1) + P(A|B2)P(B2)\n全機率法則將樣本空間分割為互斥且窮盡的事件。"},
                {"page": 63, "text": "排列與組合\n排列 P(n,r) = n! / (n-r)! 考慮順序。\n組合 C(n,r) = n! / (r!(n-r)!) 不考慮順序。\n例題：從 5 人中選 2 人擔任班長與副班長，有幾種選法？"},
            ],
        }
        wrong_svc = WrongQuestionService(storage_file=str(self.tmp_dir / "wrongs.json"))
        practice_svc = PracticeService(
            answers_file=str(self.tmp_dir / "answers.json"),
            records_file=str(self.tmp_dir / "practice.json"),
            wrong_question_service=wrong_svc,
        )
        # 寫入兩筆標準驗收錯題（與真實統計學錯題相同情境）
        w1 = wrong_svc.record_wrong_question(
            "ai_set_test",
            "q_perm",
            subject="統計學",
            question_source="ai_generated",
            topic="排列 (Permutations)",
            last_user_answer="A) 35",
            mistake_reason="將依序擺設誤用組合 C(7,3)=35",
            correct_answer="B) 210",
            ai_explanation="依序展示代表順序重要，使用排列 P(7,3)=7×6×5=210。",
            solution_steps=["步驟 1：判斷順序重要，採排列公式 P(7,3)=7!/4! = 210。"],
            concepts=["排列 (Permutations)"],
            question_data={
                "stem": "從 7 本不同小說中挑選 3 本依序展示在展示架上，共有幾種排列方式？",
                "options": ["A) 35", "B) 210", "C) 343", "D) 5040"],
                "correct_answer": "B) 210",
                "concepts": ["排列 (Permutations)"],
                "explanation": "依序展示代表順序重要，使用排列 P(7,3)=7×6×5=210。",
                "solution_steps": ["步驟 1：判斷順序重要，採排列公式 P(7,3)=7!/4! = 210。"],
                "grading_rubric": {"common_mistakes": ["誤用組合 C(7,3)=35"]},
                "material_citations": [{"material_id": "mat-stat-cloud", "page": 63}],
            },
        )
        w2 = wrong_svc.record_wrong_question(
            "ai_set_test",
            "q_marg",
            subject="統計學",
            question_source="ai_generated",
            topic="邊際機率 (Marginal probability)",
            last_user_answer="A) 0.24",
            mistake_reason="只算下雨情況 0.8×0.3=0.24，漏掉沒下雨 0.2×0.7",
            correct_answer="B) 0.38",
            ai_explanation="依全機率公式加總降雨與未降雨兩互斥路徑：0.8×0.3+0.2×0.7=0.38。",
            solution_steps=["P(塞車) = 0.8×0.3 + 0.2×0.7 = 0.24 + 0.14 = 0.38"],
            concepts=["邊際機率 (Marginal probability)"],
            question_data={
                "stem": "已知降雨機率 0.3，降雨時塞車機率 0.8，未降雨時塞車機率 0.2，求塞車邊際機率。",
                "options": ["A) 0.24", "B) 0.38", "C) 0.50", "D) 0.74"],
                "correct_answer": "B) 0.38",
                "concepts": ["邊際機率 (Marginal probability)"],
                "explanation": "依全機率公式加總降雨與未降雨兩互斥路徑：0.8×0.3+0.2×0.7=0.38。",
                "solution_steps": ["P(塞車) = 0.8×0.3 + 0.2×0.7 = 0.24 + 0.14 = 0.38"],
                "grading_rubric": {"common_mistakes": ["只計算 0.8×0.3 漏掉未降雨路徑"]},
                "material_citations": [{"material_id": "mat-stat-cloud", "page": 46}],
            },
        )

        map_payload = {
            "chapter_learning_structure": {
                "chapter_theme": "機率法則與計數原理",
                "overview": "本章涵蓋全機率邊際計算與排列組合計數判斷。",
                "prerequisites": ["樣本空間與事件互斥"],
                "application_scenarios": ["交通擁塞風險評估", "有序展示排列計數"],
                "source_unit_ids": ["U1", "U2"],
                "knowledge_hierarchy": [{
                    "core_concept": "全機率與邊際機率",
                    "sub_concepts": ["條件機率加權", "互斥窮盡分割"],
                    "prerequisites": ["條件機率"],
                    "application_scenarios": ["情境機率匯總"],
                    "summary": "將所有互斥條件路徑加總求總發生率。",
                    "source_unit_ids": ["U1"],
                }],
                "learning_sequence": [{"topic": "全機率與邊際機率", "summary": "理解分割加總", "source_unit_ids": ["U1"]}],
                "concept_relationships": [{"from_concept": "條件機率", "to_concept": "邊際機率", "relationship": "對各互斥條件加權加總即得邊際機率", "source_unit_ids": ["U1"]}],
            },
            "core_concepts": [{
                "term": "排列 (Permutations)",
                "definition": "從 n 個相異物選 r 個並依序排成一列的方法數。",
                "why_needed": "計算順序有區別之情境總數。",
                "core_principle": "每選一個位置可選數量遞減 1，共連乘 r 項。",
                "applicable_scenarios": "幹部職務分配、櫥窗依序展示、密碼順序。",
                "problem_solving_cue": "互換兩個被選物件的位置若視為不同結果即用排列。",
                "related_concepts": ["組合 (Combinations)"],
                "source_unit_ids": ["U2"],
            }],
            "important_formulas_and_calculations": [
                {
                    "formula": "P(n, r) = n! / (n - r)!",
                    "symbol_notes": "n 為總物件數，r 為依序選取數",
                    "conditions": "物件相異且不重複選取，順序重要",
                    "applicability": "有序排列計數",
                    "when_to_use": "題目出現依序、排成一列、指定名次或不同職務",
                    "calculation_steps": ["確認總數 n 與選取數 r", "由 n 往下連乘 r 項"],
                    "worked_example": "P(7,3) = 7×6×5 = 210",
                    "verification_status": "verified",
                    "source_unit_ids": ["U2"],
                },
                # 故意混入事件定義，驗證品質閘門會將其移至 event_definitions
                {
                    "formula": "A = 交通大塞車事件",
                    "verification_status": "verified",
                    "source_unit_ids": ["U1"],
                },
            ],
            "common_misconceptions": [
                {
                    "concept_a": "排列",
                    "concept_b": "組合",
                    "definition_a": "考慮先後順序的選取方法數",
                    "definition_b": "不考慮先後順序的選取方法數",
                    "key_dimension": "順序是否影響結果",
                    "difference": "排列計入順序差異，組合將同組不同序視為相同。",
                    "how_to_distinguish": "檢查題幹是否指定位置、名次或依序展示。",
                    "formula_difference": "P(n,r) = C(n,r) × r!",
                    "concrete_example": "7 本書選 3 本依序展示為 P(7,3)=210；僅借回家閱讀為 C(7,3)=35。",
                    "common_mistakes": ["看到『選出』就直接套組合公式而忽略『依序』"],
                    "source_unit_ids": ["U2"],
                },
                # 故意混入空泛套話，驗證品質閘門會過濾掉
                {
                    "concept_a": "甲",
                    "concept_b": "乙",
                    "difference": "容易忽略前提條件",
                    "common_error": "注意前提條件",
                    "source_unit_ids": ["U1"],
                },
            ],
            "examples_and_applications": [{
                "title": "班長與副班長選法",
                "problem_statement": "從 5 人中選 2 人擔任班長與副班長，有幾種選法？",
                "given_conditions": "總人數 n=5，不同職務數 r=2",
                "question_goal": "求總選法數",
                "solving_concept": "排列（順序重要）",
                "why_choose_formula": "班長與副班長職務不同，互換兩人結果不同，故選 P(n,r)",
                "solution_steps": ["辨識 n=5, r=2", "計算 P(5,2) = 5 × 4 = 20"],
                "final_answer": "20 種",
                "answer_source": "ai_derived",
                "common_mistakes": "誤用 C(5,2)=10 忽略職務差異",
                "source_unit_ids": ["U2"],
            }],
        }
        synth_payload = {
            "chapter_learning_structure": map_payload["chapter_learning_structure"],
            "wrong_question_tutorials": [
                {
                    "wrong_id": w1["item"]["wrong_id"],
                    "concept_focus": "排列 (Permutations)",
                    "error_analysis": "題目要求將 3 本書『依序展示』，但您誤用不計順序的組合 C(7,3)=35。",
                    "correct_concept": "當選出的物件放在有先後順序的展示位置時，互換兩本書算不同擺法，應採排列 P(n,r)。",
                    "step_by_step_solution": ["辨識 n=7, r=3 且順序重要", "套用 P(7,3) = 7×6×5 = 210"],
                    "pitfalls_to_avoid": ["看到『挑選』忽略後方的『依序擺設』條件"],
                    "similar_practice_question": {
                        "stem": "從 6 位候選人中選出 3 人分別擔任會長、副會長與總務，共有幾種安排方式？",
                        "options": ["A) 20", "B) 120", "C) 216", "D) 720"],
                        "answer": "B) 120",
                        "explanation": "三個職務不同代表順序重要，P(6,3) = 6 × 5 × 4 = 120。",
                    },
                    "source_unit_ids": ["U2"],
                },
                {
                    "wrong_id": w2["item"]["wrong_id"],
                    "concept_focus": "邊際機率 (Marginal probability)",
                    "error_analysis": "您僅計算降雨時的聯合機率 0.8×0.3=0.24，漏掉未降雨（機率 0.7）時仍可能塞車的 0.2×0.7=0.14。",
                    "correct_concept": "邊際機率必須利用全機率法則，加總所有互斥且窮盡情境（降雨與未降雨）的聯合機率。",
                    "step_by_step_solution": ["算出未降雨機率 1 - 0.3 = 0.7", "計算 0.8×0.3 + 0.2×0.7 = 0.24 + 0.14 = 0.38"],
                    "pitfalls_to_avoid": ["漏算互補情境 1 - P(B1) 導致低估總機率"],
                    "similar_practice_question": {
                        "stem": "工廠甲線佔產量 60%（不良率 5%），乙線佔 40%（不良率 10%），隨機抽一件為不良品的邊際機率為何？",
                        "options": ["A) 0.03", "B) 0.07", "C) 0.15", "D) 0.04"],
                        "answer": "B) 0.07",
                        "explanation": "依全機率法則：0.60×0.05 + 0.40×0.10 = 0.03 + 0.04 = 0.07。",
                    },
                    "source_unit_ids": ["U1"],
                },
            ],
        }

        fake_llm = _FakeCloudLLMClient(map_payload, synth_payload)
        svc = ChapterReviewService(
            repository=self.review_repo,
            wrong_question_service=wrong_svc,
            practice_service=practice_svc,
            materials_loader=lambda: mock_mats,
            content_loader=lambda mid: mock_content if mid == "mat-stat-cloud" else None,
            llm_client=fake_llm,
        )
        bundle = svc.generate_chapter_review(subject="統計學", material_ids=["mat-stat-cloud"])
        self.assertTrue(validate_chapter_review_bundle(bundle)["valid"])

        rc = bundle["review_content"]
        # 驗證品質閘門成功將事件定義移出公式、過濾空泛比較、保留 AI 推導標記
        self.assertEqual(len(rc["important_formulas_and_calculations"]), 1)
        self.assertEqual(len(rc["event_definitions"]), 1)
        self.assertEqual(len(rc["common_misconceptions"]), 1)
        self.assertEqual(rc["examples_and_applications"][0]["answer_source"], "ai_derived")
        self.assertIn("雲端 AI", rc["quality_report"]["capability_disclosure"])

        # 驗證兩筆錯題都具備完整教學與全新相似練習題
        tuts = rc["personal_weakness_focus"]["wrong_question_tutorials"]
        self.assertEqual(len(tuts), 2)
        for t in tuts:
            self.assertEqual(t["tutorial_mode"], "cloud_ai_personalized")
            sim = t["similar_practice_question"]
            self.assertEqual(sim["source_type"], "cloud_ai_generated")
            self.assertTrue(bool(sim["stem"]) and bool(sim["answer"]) and bool(sim["explanation"]))

        html_out = _render_six_sections_html(bundle)
        self.assertIn("AI 推導解答（非教材原解）", html_out)
        self.assertIn("相似新練習題（AI 生成）", html_out)
        self.assertIn("120", html_out)
        self.assertIn("0.07", html_out)

    def test_05_respects_user_edited_study_note_and_enforces_workspace_isolation(self):
        """測試 5: 完整尊重使用者手動編輯之 StudyNote，並嚴格維持 Workspace 與教材隔離"""
        ws_repo = JsonWorkspaceRepository(storage_dir=str(self.tmp_dir / "ws"))
        ws_svc = WorkspaceService(repository=ws_repo)
        ws_a = ws_svc.create_workspace(name="統計學空間 A")["workspace"]["workspace_id"]
        ws_b = ws_svc.create_workspace(name="資料結構空間 B")["workspace"]["workspace_id"]

        mock_mats = [
            {"material_id": "mat-a", "title": "統計講義A.pdf", "subject": "統計學", "file_type": "pdf"},
            {"material_id": "mat-b", "title": "資結講義B.pdf", "subject": "資料結構", "file_type": "pdf"},
        ]
        mock_contents = {
            "mat-a": {"file_type": "pdf", "pages": [{"page": 1, "text": "條件機率\n條件機率(Conditional Probability)：在已知 B 發生的前提下，A 發生的機率。\nP(A | B) = P(A and B) / P(B)"}]},
            "mat-b": {"file_type": "pdf", "pages": [{"page": 1, "text": "堆疊\n堆疊(Stack)：後進先出（LIFO）的線性資料結構。"}]},
        }
        ws_svc.add_material_to_workspace(ws_a, "mat-a")
        ws_svc.add_material_to_workspace(ws_b, "mat-b")

        note_svc = StudyNoteService(
            repository=self.note_repo,
            workspace_service=ws_svc,
            materials_loader=lambda: mock_mats,
            content_loader=lambda mid: mock_contents.get(mid),
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "", "STUDYFLOW_PLATFORM_PROVIDER": ""}):
            created_note = note_svc.generate_and_save_note(
                workspace_id=ws_a,
                subject="統計學",
                material_ids=["mat-a"],
            )
            nid = (created_note.get("bundle") or created_note)["note"]["note_id"]
            user_marker = "【期中考必背口訣】條件機率分母永遠是「已知事件」的機率 P(B)！"
            note_svc.edit_note(
                nid,
                workspace_id=ws_a,
                edited_markdown=user_marker,
                edit_note="補充期中考老師特別強調口訣",
            )

            cr_svc = ChapterReviewService(
                repository=self.review_repo,
                workspace_service=ws_svc,
                study_note_service=note_svc,
                materials_loader=lambda: mock_mats,
                content_loader=lambda mid: mock_contents.get(mid),
            )
            rev_a = cr_svc.generate_chapter_review(
                workspace_id=ws_a,
                subject="統計學",
                material_ids=["mat-a"],
                include_saved_notes=True,
            )

            # 1. 使用者手動編輯內容必須完整保留並出現在 Chapter Review 的 user_note_supplements 與渲染輸出中
            supps = rev_a["review_content"]["user_note_supplements"]
            self.assertEqual(len(supps), 1)
            self.assertIn(user_marker, supps[0]["content"])
            self.assertIn(user_marker, rev_a["review_content"]["markdown_snapshot"])
            self.assertIn(user_marker, _render_six_sections_html(rev_a))

            # 2. 原 StudyNote 手動編輯內容未被覆寫
            reloaded_note = note_svc.get_note(nid, workspace_id=ws_a)
            self.assertIn(user_marker, reloaded_note["user_edited_content"]["markdown"])

            # 3. Workspace 嚴格隔離：不可在 ws_a 使用 ws_b 的教材，亦不可在 ws_b 看到 ws_a 的手動筆記
            with self.assertRaises(ChapterReviewValidationError):
                cr_svc.generate_chapter_review(workspace_id=ws_a, subject="統計學", material_ids=["mat-b"])

            rev_b = cr_svc.generate_chapter_review(
                workspace_id=ws_b,
                subject="資料結構",
                material_ids=["mat-b"],
                include_saved_notes=True,
            )
            self.assertEqual(rev_b["review_content"]["user_note_supplements"], [])
            self.assertNotIn(user_marker, rev_b["review_content"]["markdown_snapshot"])


if __name__ == "__main__":
    unittest.main()
