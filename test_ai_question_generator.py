# test_ai_question_generator.py
"""StudyFlow AI 個人化練習 Step 2 單元與整合測試

嚴格使用暫存目錄與 Mock LLM，絕不呼叫真實雲端 API、絕不碰觸正式 data/。
涵蓋全部 18 項核心驗收情境：
1. 教材單獨出題。
2. 教材＋教師風格出題（含低可信度弱參考、statistical_only 與跨師／跨科／跨資料夾隔離）。
3. 只有教師考題、無教材時回傳 missing_material_basis。
4. 未指定部分條件時自動規劃並記錄 effective_config。
5. 選擇題、是非題、計算題、簡答題四題型結構驗證。
6. 不存在的教材頁碼與無概念支持的頁碼引用必須拒絕。
7. 不允許的 material_id 必須拒絕。
8. 原始考古題高度相似（直接複製／選項重排）與教材逐字改寫必須拒絕。
9. 只換數字的偽新題能被去數字骨架＋情境重疊攔截。
10. 相同概念但不同情境的合理新題不被誤殺。
11. 計算題安全 AST 確定性驗算（禁 eval）與獨立求解交叉驗證。
12. 條件不足（solvable=False）或多解（unique_answer=False）不得通過。
13. Workspace 空白清單嚴格 fail-closed，絕不回退全域同科教材。
14. 不同 Workspace 之間完全隔離。
15. 無 API Key 誠實回傳 ai_unavailable。
16. 生成中斷不留半成品、最多 1 輪局部補生、不足題數誠實回報 partial_success。
17. AIPracticeRepository 題組與 question_ref 索引跨重啟恢復與壞檔備份。
18. 原始考古題資料零異動，且個人 API Key 與完整 Prompt 絕不落盤或洩漏。
"""

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.ai_practice_repository import (
    DuplicateAIPracticeSetIdError,
    JsonAIPracticeRepository,
)
from src.data.ai_question_generator_service import (
    AIPracticeValidationError,
    AIQuestionGeneratorService,
    AIQuestionValidator,
    SafeMathEvaluator,
)
from src.data.llm_client import LLMClient
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.data.teacher_style_service import TeacherStyleService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService


def _build_test_materials():
    materials = [
        {
            "material_id": "mat-stat-1",
            "title": "機率2025.pdf",
            "original_filename": "機率2025.pdf",
            "subject": "統計學",
            "file_type": "PDF",
        },
        {
            "material_id": "mat-stat-2",
            "title": "假設檢定講義.pdf",
            "original_filename": "假設檢定講義.pdf",
            "subject": "統計學",
            "file_type": "PDF",
        },
        {
            "material_id": "mat-ds-1",
            "title": "Ch06-1_Stacks_堆疊.pdf",
            "original_filename": "Ch06-1_Stacks_堆疊.pdf",
            "subject": "資料結構",
            "file_type": "PDF",
        },
    ]
    contents = {
        "mat-stat-1": {
            "file_type": "PDF",
            "pages": [
                {
                    "page": 34,
                    "text": (
                        "條件機率 (Conditional Probability) 定義："
                        "在事件 B 已發生的條件下，事件 A 發生的條件機率定義為 P(A|B) = P(A ∩ B) / P(B)，其中 P(B) > 0。"
                        "由此可得一般乘法法則 P(A ∩ B) = P(A|B) * P(B) 與貝氏定理 (Bayes' Theorem)。"
                    ),
                },
                {
                    "page": 40,
                    "text": (
                        "獨立事件 (Independent Events) 與互斥事件 (Mutually Exclusive Events) 比較："
                        "獨立事件滿足 P(A ∩ B) = P(A)P(B)，互斥事件滿足 P(A ∩ B) = 0。"
                    ),
                },
            ],
        },
        "mat-stat-2": {
            "file_type": "PDF",
            "pages": [
                {
                    "page": 10,
                    "text": (
                        "型一錯誤 (Type I Error) 與顯著水準 α：在虛無假設為真時卻拒絕虛無假設之機率。"
                    ),
                }
            ],
        },
        "mat-ds-1": {
            "file_type": "PDF",
            "pages": [
                {
                    "page": 2,
                    "text": (
                        "堆疊 (Stack) 是一種後進先出 (LIFO, Last-In First-Out) 的線性資料結構，"
                        "主要操作包含 push（推入頂端）與 pop（自頂端彈出）。"
                    ),
                }
            ],
        },
    }
    return materials, contents


def _build_valid_four_type_candidates(material_id: str = "mat-stat-1", page: int = 34):
    """建立四類合規且情境全新的測試候選題（選擇、是非、計算、簡答）"""
    return [
        {
            "question_type": "選擇題",
            "difficulty": "基礎",
            "stem": "某診所統計發現，在所有發燒就診病患中，確診流感的比例為 40%；且所有就診者中有 25% 發燒。試問隨機抽一位就診者，同時出現發燒且確診流感的機率為何？",
            "options": ["A) 0.10", "B) 0.40", "C) 0.65", "D) 0.15"],
            "correct_answer": "A",
            "answer_format": "mcq_option",
            "solution_steps": [
                "令 F 為發燒事件、I 為流感事件，已知 P(F)=0.25、P(I|F)=0.40",
                "套用一般乘法法則 P(I ∩ F) = P(I|F) * P(F) = 0.40 * 0.25 = 0.10",
            ],
            "explanation": "依據一般乘法法則，交集機率等於條件機率乘以條件事件機率，故正確答案為 A (0.10)。",
            "grading_rubric": {
                "key_points": ["正確套用一般乘法法則 P(I∩F)=P(I|F)P(F)"],
                "common_mistakes": ["誤將 P(I|F)=0.40 直接當作交集機率"],
                "acceptable_variants": ["A"],
            },
            "concepts": ["條件機率", "一般乘法法則"],
            "material_citations": [
                {"material_id": material_id, "page": page, "section_index": None, "excerpt": "P(A∩B)=P(A|B)*P(B)"}
            ],
        },
        {
            "question_type": "是非題",
            "difficulty": "基礎",
            "stem": "若兩非空事件 A 與 B 的機率皆大於 0 且彼此互斥，則事件 A 與 B 必然同時也是獨立事件。",
            "options": [],
            "correct_answer": "False",
            "answer_format": "boolean",
            "solution_steps": ["互斥表示 P(A∩B)=0，但 P(A)P(B)>0，因此 P(A∩B) ≠ P(A)P(B)，兩者不獨立"],
            "explanation": "當 P(A)>0 且 P(B)>0 時，互斥代表兩事件無法同時發生，反而呈現高度相依，故敘述錯誤。",
            "grading_rubric": {
                "key_points": ["區分互斥 P(A∩B)=0 與獨立 P(A∩B)=P(A)P(B)"],
                "common_mistakes": ["混淆互斥與獨立定義"],
                "acceptable_variants": ["否", "錯"],
            },
            "concepts": ["獨立事件", "互斥事件"],
            "material_citations": [
                {"material_id": material_id, "page": 40, "section_index": None, "excerpt": "獨立事件與互斥事件比較"}
            ],
        },
        {
            "question_type": "計算題",
            "difficulty": "中等",
            "stem": "某智慧農業溫室中，A 感測器偵測到濕度異常時，灌溉閥門實際故障的條件機率為 0.60；已知整體運轉期間出現濕度異常的機率為 0.20。請計算該溫室同時發生濕度異常且閥門未故障的機率。",
            "options": [],
            "correct_answer": "0.08",
            "answer_format": "numeric",
            "numeric_tolerance": 0.005,
            "verification_expression": "(1 - 0.60) * 0.20",
            "solution_steps": [
                "令 H=濕度異常、F=閥門故障，已知 P(H)=0.20、P(F|H)=0.60",
                "在濕度異常條件下未故障機率 P(F^c|H) = 1 - 0.60 = 0.40",
                "依條件機率乘法法則 P(F^c ∩ H) = 0.40 * 0.20 = 0.08",
            ],
            "explanation": "先利用條件補事件求得 P(F^c|H)=0.40，再乘以條件事件機率 P(H)=0.20 得交集機率 0.08。",
            "grading_rubric": {
                "key_points": ["求得條件補機率 0.40", "乘以 P(H)=0.20 得 0.08"],
                "common_mistakes": ["忘記乘以 P(H)=0.20"],
                "acceptable_variants": ["8%", "2/25"],
            },
            "concepts": ["條件機率", "一般乘法法則"],
            "material_citations": [
                {"material_id": material_id, "page": page, "section_index": None, "excerpt": "條件機率定義與乘法法則"}
            ],
        },
        {
            "question_type": "簡答題",
            "difficulty": "中等",
            "stem": "請簡要說明為何條件機率公式 P(A|B) = P(A ∩ B) / P(B) 要求 P(B) > 0，並從樣本空間縮小的角度解釋分母的意義。",
            "options": [],
            "correct_answer": "已知事件 B 發生後，樣本空間由原全體縮小為事件 B，因此須以 P(B) 作為新的機率分母重新正規化；若 P(B)=0 則分母為零使比值無定義。",
            "answer_format": "text",
            "solution_steps": ["說明樣本空間縮小至 B", "解釋分母不可為 0"],
            "explanation": "條件機率衡量事件 A 在 B 已經發生的子空間中所占比例，故必須除以 P(B) 且要求 P(B) > 0。",
            "grading_rubric": {
                "key_points": ["指出樣本空間縮小到事件 B", "說明除以 P(B) 為重新正規化且分母不可為 0"],
                "common_mistakes": ["僅寫出公式未解釋樣本空間意義"],
                "acceptable_variants": [],
            },
            "concepts": ["條件機率"],
            "material_citations": [
                {"material_id": material_id, "page": page, "section_index": None, "excerpt": "P(A|B)=P(A∩B)/P(B), P(B)>0"}
            ],
        },
    ]


class TestAIQuestionGeneratorStep2(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="studyflow_step2_gen_")
        self.practice_dir = os.path.join(self.temp_dir, "ai_practice")
        self.styles_dir = os.path.join(self.temp_dir, "teacher_styles")
        self.ws_dir = os.path.join(self.temp_dir, "workspaces")

        self.practice_repo = JsonAIPracticeRepository(storage_dir=self.practice_dir, auto_recover=True)
        self.style_repo = JsonTeacherStyleRepository(storage_dir=self.styles_dir, auto_recover=True)
        self.ws_repo = JsonWorkspaceRepository(storage_dir=self.ws_dir, auto_recover=True)
        self.ws_svc = WorkspaceService(repository=self.ws_repo)

        self.materials_db, self.contents_db = _build_test_materials()
        self.exams_db = [
            {
                "id": "exam-stat-1",
                "filename": "112統計期中.pdf",
                "subject": "統計學",
                "teacher": "王教授",
                "year": "112",
                "exam_type": "期中考",
            },
            {
                "id": "exam-stat-lee",
                "filename": "112統計期中_李.pdf",
                "subject": "統計學",
                "teacher": "李教授",
                "year": "112",
                "exam_type": "期中考",
            },
        ]
        self.questions_db = {
            "exam-stat-1": [
                {
                    "id": "orig-q16",
                    "question_type": "選擇題",
                    "stem": (
                        "According to a survey of American households, the probability that the residents own 2 cars "
                        "if annual household income is over $50,000 is 80%. Of the households surveyed, 60% had incomes "
                        "over $50,000 and 70% had 2 cars. The probability that the residents of a household do not own "
                        "2 cars and have an income over $50,000 a year is:"
                    ),
                    "options": ["a) 0.12", "b) 0.18", "c) 0.48", "d) 0.20"],
                }
            ],
            "exam-stat-lee": [
                {
                    "id": "lee-q1",
                    "question_type": "選擇題",
                    "stem": "Compute the sample variance of [2, 4, 6, 8].",
                    "options": ["a) 5", "b) 6.67", "c) 4", "d) 2.5"],
                }
            ],
        }
        self.style_svc = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: copy.deepcopy(self.exams_db),
            questions_loader=lambda eid: copy.deepcopy(self.questions_db.get(eid, [])),
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_generator(self, llm_mock, *, materials_override=None):
        mats = self.materials_db if materials_override is None else materials_override
        return AIQuestionGeneratorService(
            repository=self.practice_repo,
            teacher_style_service=self.style_svc,
            workspace_service=self.ws_svc,
            llm_client=llm_mock,
            materials_loader=lambda: copy.deepcopy(mats),
            material_content_loader=lambda mid: copy.deepcopy(self.contents_db.get(mid)),
            exams_loader=lambda: copy.deepcopy(self.exams_db),
            questions_loader=lambda eid: copy.deepcopy(self.questions_db.get(eid, [])),
        )

    @staticmethod
    def _make_mock_llm(gen_responses, solver_responses=None):
        fake = MagicMock()
        fake.resolve_runtime_config.side_effect = LLMClient.resolve_runtime_config
        call_seq = list(gen_responses)
        solver_seq = list(solver_responses or [])

        def _dispatch(prompt, **kwargs):
            if "<QUESTION_TO_SOLVE>" in prompt:
                if solver_seq:
                    nxt = solver_seq.pop(0)
                    if isinstance(nxt, Exception):
                        raise nxt
                    return nxt
                return {
                    "solvable": True,
                    "unique_answer": True,
                    "independent_answer": "0.08",
                    "verification_expression": "(1 - 0.60) * 0.20",
                    "ambiguity_notes": "",
                }
            if not call_seq:
                raise RuntimeError("unexpected extra generation call")
            nxt = call_seq.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        fake.generate_json.side_effect = _dispatch
        return fake

    # ==================== 1. 教材單獨出題 & 四題型 & 未指定條件自動規劃 ====================

    def test_01_material_only_generation_four_types_and_auto_planning(self):
        """測試 1, 4, 5: 教材單獨出題、四類題型完整通過驗證、未指定部分條件自動規劃並記錄 effective_config"""
        orig_exams_before = copy.deepcopy(self.exams_db)
        orig_qs_before = copy.deepcopy(self.questions_db)

        fake_llm = self._make_mock_llm([{"questions": _build_valid_four_type_candidates()}])
        gen = self._make_generator(fake_llm)

        # 未指定 difficulty、question_types、unit_or_concept，由系統自動規劃
        res = gen.generate_practice_set(
            subject="統計學",
            material_ids=["mat-stat-1"],
            count=4,
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-gen-key-111",
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(len(res["questions"]), 4)
        self.assertEqual(
            {q["question_type"] for q in res["questions"]},
            {"選擇題", "是非題", "計算題", "簡答題"},
        )
        # 驗證 question_ref 格式與有效設定紀錄
        sid = res["set_meta"]["set_id"]
        for idx, q in enumerate(res["questions"], start=1):
            self.assertEqual(q["index"], idx)
            self.assertEqual(q["question_ref"], f"ai_set_{sid}::{q['ai_question_id']}")
            self.assertEqual(q["validation_status"], "verified")
            self.assertTrue(q["material_citations"])
        self.assertEqual(res["set_meta"]["effective_config"]["difficulty_planned_by"], "auto")
        self.assertEqual(res["set_meta"]["effective_config"]["unit_planned_by"], "auto")
        self.assertFalse(res["set_meta"]["style_reference"]["used_style"])

        # 確認原始考古題資料零異動，且磁碟不含個人金鑰或完整 Prompt
        self.assertEqual(self.exams_db, orig_exams_before)
        self.assertEqual(self.questions_db, orig_qs_before)
        for root, _, files in os.walk(self.practice_dir):
            for fname in files:
                with open(os.path.join(root, fname), "r", encoding="utf-8") as f:
                    raw = f.read()
                self.assertNotIn("sk-fake-gen-key-111", raw)
                self.assertNotIn("<MATERIAL_CONTEXT>", raw)

    # ==================== 2. 教材＋教師風格出題 & 僅考題缺教材 & 無金鑰 ====================

    def test_02_material_plus_teacher_style_and_missing_material_and_no_key(self):
        """測試 2, 3, 15: 教材＋教師風格整合（含低可信度弱參考／statistical_only）、無教材回報 missing_material_basis、無金鑰回報 ai_unavailable"""
        # 先建立一份王教授（statistical_only，單份考卷）與一份李教授風格
        wang_style = self.style_svc.analyze_or_update_style(
            subject="統計學", teacher="王教授", source_exam_ids=["exam-stat-1"],
            ai_source="personal", personal_key="",
        )["profile"]
        lee_style = self.style_svc.analyze_or_update_style(
            subject="統計學", teacher="李教授", source_exam_ids=["exam-stat-lee"],
            ai_source="personal", personal_key="",
        )["profile"]

        # 情境 A：只有教師風格，沒有任何教材 -> 回傳 missing_material_basis，絕不呼叫 LLM
        fake_no_call = self._make_mock_llm([])
        gen_no_mat = self._make_generator(fake_no_call, materials_override=[])
        res_missing = gen_no_mat.generate_practice_set(
            subject="統計學",
            style_profile_id=wang_style["profile_id"],
            count=2,
            ai_source="personal",
            personal_key="sk-fake-key",
        )
        self.assertEqual(res_missing["status"], "missing_material_basis")
        self.assertEqual(res_missing["questions"], [])
        self.assertEqual(fake_no_call.generate_json.call_count, 0)
        self.assertEqual(self.practice_repo.list_index_entries(), [])

        # 情境 B：有教材但沒有可用 API Key -> 誠實回報 ai_unavailable，不寫盤
        gen_ok_mat = self._make_generator(fake_no_call)
        res_no_key = gen_ok_mat.generate_practice_set(
            subject="統計學",
            material_ids=["mat-stat-1"],
            count=2,
            ai_source="personal",
            personal_key="",
        )
        self.assertEqual(res_no_key["status"], "ai_unavailable")
        self.assertEqual(self.practice_repo.list_index_entries(), [])

        # 情境 C：教材＋教師風格（statistical_only -> 明確標記 statistical_only_weak，不假裝有 AI 語意風格）
        fake_with_style = self._make_mock_llm([{"questions": _build_valid_four_type_candidates()[:2]}])
        gen_styled = self._make_generator(fake_with_style)
        res_styled = gen_styled.generate_practice_set(
            subject="統計學",
            material_ids=["mat-stat-1"],
            count=2,
            style_profile_id=wang_style["profile_id"],
            teacher="王教授",
            ai_source="personal",
            provider="openai",
            personal_key="sk-fake-key",
        )
        self.assertEqual(res_styled["status"], "success")
        sref = res_styled["set_meta"]["style_reference"]
        self.assertTrue(sref["used_style"])
        self.assertEqual(sref["profile_id"], wang_style["profile_id"])
        self.assertEqual(sref["usage_strength"], "statistical_only_weak")
        # 確認傳入 Prompt 包含 statistical_only 提醒而非偽造語意
        sent_prompt = fake_with_style.generate_json.call_args_list[0][0][0]
        self.assertIn("statistical_only", sent_prompt)

        # 情境 D：不同教師風格不可混用（傳李教授 profile 但指定 teacher='王教授'）
        with self.assertRaises(AIPracticeValidationError):
            gen_styled.generate_practice_set(
                subject="統計學",
                material_ids=["mat-stat-1"],
                style_profile_id=lee_style["profile_id"],
                teacher="王教授",
                ai_source="personal",
                personal_key="sk-fake-key",
            )

    # ==================== 3. 閘門 1 & 閘門 2：結構與教材引用驗證 ====================

    def test_03_gate1_structure_and_gate2_citation_hallucination_rejected(self):
        """測試 5, 6, 7: 結構缺漏、不存在頁碼、未授權 material_id、概念不支持頁碼皆被拒絕"""
        cands = _build_valid_four_type_candidates()
        # 壞題 1：選擇題選項重複（閘門 1 拒絕）
        bad_dup_opt = copy.deepcopy(cands[0])
        bad_dup_opt["options"] = ["A) 0.10", "B) 0.10", "C) 0.65", "D) 0.15"]

        # 壞題 2：計算題缺少評分規準 key_points（閘門 1 拒絕）
        bad_no_rubric = copy.deepcopy(cands[2])
        bad_no_rubric["grading_rubric"] = {"key_points": [], "common_mistakes": [], "acceptable_variants": []}

        # 壞題 3：虛構不存在的頁碼 page=999（閘門 2 拒絕）
        bad_page = copy.deepcopy(cands[0])
        bad_page["material_citations"] = [{"material_id": "mat-stat-1", "page": 999, "section_index": None}]

        # 壞題 4：越權引用未在允許範圍內的 mat-ds-1（閘門 2 拒絕）
        bad_unauth_mat = copy.deepcopy(cands[0])
        bad_unauth_mat["material_citations"] = [{"material_id": "mat-ds-1", "page": 2, "section_index": None}]

        # 壞題 5：引用真實存在的 page=40（獨立與互斥頁），但題目概念為完全無關的「常態分配 Z-Score」（閘門 2 概念不支持拒絕）
        bad_unsup_concept = copy.deepcopy(cands[3])
        bad_unsup_concept["concepts"] = ["常態分配", "Z分數"]
        bad_unsup_concept["material_citations"] = [{"material_id": "mat-stat-1", "page": 40, "section_index": None}]

        fake_llm = self._make_mock_llm([
            {"questions": [bad_dup_opt, bad_no_rubric, bad_page, bad_unauth_mat, bad_unsup_concept]},
            {"questions": [bad_page]},  # 局部補生輪次依然不合法 -> 最終 0 題不建檔
        ])
        gen = self._make_generator(fake_llm)
        res = gen.generate_practice_set(
            subject="統計學",
            material_ids=["mat-stat-1"],
            count=2,
            ai_source="personal",
            personal_key="sk-fake",
        )
        self.assertEqual(res["status"], "generation_failed")
        self.assertEqual(res["questions"], [])
        self.assertEqual(res["quality_report"]["retried_rounds"], 1)
        reasons_joined = "\n".join(res["quality_report"]["rejection_reasons"])
        self.assertIn("gate1_structure", reasons_joined)
        self.assertIn("gate2_citations", reasons_joined)
        # 確認沒有留下任何半成品正式題組
        self.assertEqual(self.practice_repo.list_index_entries(), [])

    # ==================== 4. 閘門 3：防複製、只換數字攔截與同概念不同情境放行 ====================

    def test_04_gate3_anti_copy_number_swap_and_same_concept_distinct_scenario(self):
        """測試 8, 9, 10: 直接複製、只換數字、只換選項順序皆攔截；同概念但不同情境之合理新題不被誤殺"""
        orig_qs = self.questions_db["exam-stat-1"]
        cited_texts = [self.contents_db["mat-stat-1"]["pages"][0]["text"]]

        # 1. 直接複製原考古題 -> 拒絕
        direct_copy = copy.deepcopy(_build_valid_four_type_candidates()[0])
        direct_copy["stem"] = orig_qs[0]["stem"]
        ok, errs, _ = AIQuestionValidator.validate_gate3_anti_copy_and_dedup(
            direct_copy,
            original_exam_questions=orig_qs,
            existing_ai_questions=[],
            batch_accepted_questions=[],
            cited_chunk_texts=cited_texts,
        )
        self.assertFalse(ok)
        self.assertTrue(any("copy_direct" in e for e in errs))

        # 2. 只換數字的偽新題（$50,000 -> $80,000, 80% -> 75%, 60% -> 50%）-> 攔截
        num_swap = copy.deepcopy(_build_valid_four_type_candidates()[0])
        num_swap["stem"] = (
            "According to a survey of American households, the probability that the residents own 2 cars "
            "if annual household income is over $80,000 is 75%. Of the households surveyed, 50% had incomes "
            "over $80,000 and 65% had 2 cars. The probability that the residents of a household do not own "
            "2 cars and have an income over $80,000 a year is:"
        )
        ok_swap, errs_swap, _ = AIQuestionValidator.validate_gate3_anti_copy_and_dedup(
            num_swap,
            original_exam_questions=orig_qs,
            existing_ai_questions=[],
            batch_accepted_questions=[],
            cited_chunk_texts=cited_texts,
        )
        self.assertFalse(ok_swap)
        self.assertTrue(any("copy_number_swap" in e or "copy_direct" in e for e in errs_swap))

        # 3. 只重排選項順序的選擇題 -> 攔截
        opt_reorder = copy.deepcopy(_build_valid_four_type_candidates()[0])
        opt_reorder["stem"] = "In an American households survey on income over $50,000 and owning 2 cars, compute the probability:"
        opt_reorder["options"] = ["A) 0.20", "B) 0.48", "C) 0.12", "D) 0.18"]
        ok_reord, errs_reord, _ = AIQuestionValidator.validate_gate3_anti_copy_and_dedup(
            opt_reorder,
            original_exam_questions=orig_qs,
            existing_ai_questions=[],
            batch_accepted_questions=[],
            cited_chunk_texts=cited_texts,
        )
        self.assertFalse(ok_reord)
        self.assertTrue(any("copy_option_reorder" in e or "ambiguous_similarity_risk" in e for e in errs_reord))

        # 4. 同樣考「條件機率＋補事件交集」，但使用全新智慧農業溫室情境的合理計算新題 -> 不應誤殺！
        fresh_same_concept = _build_valid_four_type_candidates()[2]
        ok_fresh, errs_fresh, _ = AIQuestionValidator.validate_gate3_anti_copy_and_dedup(
            fresh_same_concept,
            original_exam_questions=orig_qs,
            existing_ai_questions=[],
            batch_accepted_questions=[],
            cited_chunk_texts=cited_texts,
        )
        self.assertTrue(ok_fresh, f"合理新題不應被誤殺：{errs_fresh}")

    # ==================== 5. 閘門 4：計算題安全 AST 驗算與條件不足／多解攔截 ====================

    def test_05_gate4_safe_math_ast_and_unsolvable_or_multi_answer_rejected(self):
        """測試 11 & 12: SafeMathEvaluator 嚴禁任意程式碼；算錯、條件不足、多解題目皆拒絕"""
        # SafeMathEvaluator 安全測試（嚴禁 __import__ / 變數 / 屬性存取 / 超大次方）
        self.assertAlmostEqual(SafeMathEvaluator.evaluate("(1 - 0.6) * 0.2"), 0.08, places=6)
        self.assertAlmostEqual(SafeMathEvaluator.evaluate("comb(5, 2) / 2**5"), 10 / 32, places=6)
        for malicious in (
            "__import__('os').system('echo hacked')",
            "open('secret.txt').read()",
            "(lambda x: x)(1)",
            "2 ** 999999",
            "1 / 0",
        ):
            self.assertIsNone(SafeMathEvaluator.evaluate(malicious))

        calc_q = _build_valid_four_type_candidates()[2]

        # 1. 確定性算式算錯（答案寫 0.12 但算式為 0.08）-> 立即拒絕
        wrong_calc = copy.deepcopy(calc_q)
        wrong_calc["correct_answer"] = "0.12"
        ok_w, errs_w, _ = AIQuestionValidator.validate_gate4_answer_and_math(
            wrong_calc,
            verification_expression="(1 - 0.60) * 0.20",
        )
        self.assertFalse(ok_w)
        self.assertTrue(any("deterministic_math_mismatch" in e for e in errs_w))

        # 2. 獨立求解判定條件不足（solvable=False）-> 拒絕
        ok_insuff, errs_insuff, _ = AIQuestionValidator.validate_gate4_answer_and_math(
            calc_q,
            verification_expression="(1 - 0.60) * 0.20",
            independent_solver_fn=lambda q: {
                "solvable": False,
                "unique_answer": False,
                "independent_answer": "",
                "ambiguity_notes": "缺少事件發生總機率",
            },
        )
        self.assertFalse(ok_insuff)
        self.assertTrue(any("insufficient_conditions" in e for e in errs_insuff))

        # 3. 獨立求解判定存在多解（unique_answer=False）-> 拒絕
        ok_multi, errs_multi, _ = AIQuestionValidator.validate_gate4_answer_and_math(
            calc_q,
            verification_expression="(1 - 0.60) * 0.20",
            independent_solver_fn=lambda q: {
                "solvable": True,
                "unique_answer": False,
                "independent_answer": "0.08 或 0.12",
                "ambiguity_notes": "未說明是否互斥導致多解",
            },
        )
        self.assertFalse(ok_multi)
        self.assertTrue(any("multiple_or_ambiguous_answers" in e for e in errs_multi))

        # 4. 既無確定性算式也無獨立求解器確認 -> 不可憑模型草稿單方宣稱放行
        ok_unver, errs_unver, _ = AIQuestionValidator.validate_gate4_answer_and_math(
            calc_q,
            verification_expression=None,
            independent_solver_fn=None,
        )
        self.assertFalse(ok_unver)
        self.assertTrue(any("unverified_calculation_answer" in e for e in errs_unver))

    # ==================== 6. Workspace 空清單 fail-closed 與跨資料夾隔離 ====================

    def test_06_workspace_empty_fail_closed_and_cross_workspace_isolation(self):
        """測試 13 & 14: 空 Workspace 嚴格 fail-closed 不回退全域；Workspace A 與 B 完全隔離"""
        ws_empty = self.ws_svc.create_workspace(name="空資料夾")["workspace"]["workspace_id"]
        ws_a = self.ws_svc.create_workspace(name="資料夾A_條件機率")["workspace"]["workspace_id"]
        ws_b = self.ws_svc.create_workspace(name="資料夾B_堆疊")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_a, "mat-stat-1")
        self.ws_svc.add_material_to_workspace(ws_b, "mat-ds-1")

        # 1. 空資料夾即使傳入 subject='統計學' 也嚴格 fail-closed -> missing_material_basis
        fake_no_call = self._make_mock_llm([])
        gen = self._make_generator(fake_no_call)
        res_empty = gen.generate_practice_set(
            subject="統計學",
            workspace_id=ws_empty,
            count=2,
            ai_source="personal",
            personal_key="sk-fake",
        )
        self.assertEqual(res_empty["status"], "missing_material_basis")
        self.assertEqual(fake_no_call.generate_json.call_count, 0)

        # 2. 資料夾 A 若嘗試請求屬於資料夾 B 的 mat-ds-1 -> 交集為空 -> missing_material_basis
        res_cross = gen.generate_practice_set(
            workspace_id=ws_a,
            material_ids=["mat-ds-1"],
            count=2,
            ai_source="personal",
            personal_key="sk-fake",
        )
        self.assertEqual(res_cross["status"], "missing_material_basis")

        # 3. 資料夾 A 正常出題僅能看到 mat-stat-1（絕不包含 mat-stat-2 或 mat-ds-1）
        fake_ws_a = self._make_mock_llm([{"questions": _build_valid_four_type_candidates()[:2]}])
        gen_a = self._make_generator(fake_ws_a)
        res_a = gen_a.generate_practice_set(
            workspace_id=ws_a,
            count=2,
            ai_source="personal",
            personal_key="sk-fake",
        )
        self.assertEqual(res_a["status"], "success")
        self.assertEqual(res_a["set_meta"]["workspace_id"], ws_a)
        self.assertEqual(res_a["set_meta"]["material_scope"]["used_material_ids"], ["mat-stat-1"])
        sent_prompt_a = fake_ws_a.generate_json.call_args_list[0][0][0]
        self.assertIn("mat-stat-1", sent_prompt_a)
        self.assertNotIn("mat-stat-2", sent_prompt_a)
        self.assertNotIn("mat-ds-1", sent_prompt_a)

        # 4. 索引依 workspace_id 查詢完全隔離
        self.assertEqual(len(self.practice_repo.list_index_entries(workspace_id=ws_a)), 1)
        self.assertEqual(len(self.practice_repo.list_index_entries(workspace_id=ws_b)), 0)
        self.assertEqual(len(self.practice_repo.list_index_entries(global_only=True)), 0)

    # ==================== 7. 生成中斷不留半成品、局部補生與 partial_success ====================

    def test_07_interrupted_generation_no_partial_file_and_local_regeneration_partial_success(self):
        """測試 16: LLM 中斷不留下半成品；單題失敗觸發最多 1 輪補生；最終不足原題數回報 partial_success"""
        # 情境 A: LLM 第一輪即中斷拋錯 -> generation_failed，磁碟零題組
        fake_crash = self._make_mock_llm([RuntimeError("upstream 503 with key=sk-secret-crash-999")])
        gen_crash = self._make_generator(fake_crash)
        res_crash = gen_crash.generate_practice_set(
            subject="統計學",
            material_ids=["mat-stat-1"],
            count=2,
            ai_source="personal",
            personal_key="sk-secret-crash-999",
        )
        self.assertEqual(res_crash["status"], "generation_failed")
        self.assertNotIn("sk-secret-crash-999", res_crash["message"])
        self.assertEqual(self.practice_repo.list_index_entries(), [])

        # 情境 B: 要求 3 題，第 1 輪 1 題合格 + 1 題頁碼虛構被拒；補生輪（最多 1 輪）再給 1 題合格 + 1 題重複被拒
        #         -> 最終通過 2 / 3 題 -> partial_success，明確告知實際 2 題
        valid_pool = _build_valid_four_type_candidates()
        bad_cit = copy.deepcopy(valid_pool[0])
        bad_cit["material_citations"] = [{"material_id": "mat-stat-1", "page": 888, "section_index": None}]

        fake_partial = self._make_mock_llm([
            {"questions": [valid_pool[0], bad_cit]},
            {"questions": [valid_pool[1], valid_pool[0]]},  # valid_pool[0] 與同批重複將被閘門 3 剔除
        ])
        gen_partial = self._make_generator(fake_partial)
        res_partial = gen_partial.generate_practice_set(
            subject="統計學",
            material_ids=["mat-stat-1"],
            count=3,
            ai_source="personal",
            personal_key="sk-fake",
        )
        self.assertEqual(res_partial["status"], "partial_success")
        self.assertEqual(len(res_partial["questions"]), 2)
        self.assertEqual(res_partial["quality_report"]["requested_count"], 3)
        self.assertEqual(res_partial["quality_report"]["accepted_count"], 2)
        self.assertEqual(res_partial["quality_report"]["retried_rounds"], 1)
        self.assertIn("2 題", res_partial["message"])

    # ==================== 8. Repository 重啟恢復、question_ref 反查與壞檔備份 ====================

    def test_08_repository_recovery_question_ref_lookup_and_corrupt_backup(self):
        """測試 17: 重建 Repository 後題組與 question_ref 索引完整恢復，並安全備份壞檔與保留權限錯誤檔"""
        fake_llm = self._make_mock_llm([{"questions": _build_valid_four_type_candidates()[:2]}])
        gen = self._make_generator(fake_llm)
        res = gen.generate_practice_set(
            subject="統計學",
            material_ids=["mat-stat-1"],
            count=2,
            ai_source="personal",
            personal_key="sk-fake",
        )
        sid = res["set_meta"]["set_id"]
        q0_ref = res["questions"][0]["question_ref"]

        # 刪除 index.json、塞入損毀主檔與殘留暫存檔，重啟新 Repository 驗證全量重建
        os.remove(self.practice_repo.index_file)
        broken_set = os.path.join(self.practice_repo.sets_dir, "set-broken.json")
        with open(broken_set, "w", encoding="utf-8") as f:
            f.write("{broken-json")
        stale_tmp = os.path.join(self.practice_repo.sets_dir, ".set-tmp.json.tmp.123.abc")
        with open(stale_tmp, "w", encoding="utf-8") as f:
            f.write("{}")

        reloaded_repo = JsonAIPracticeRepository(storage_dir=self.practice_dir, auto_recover=True)
        self.assertTrue(reloaded_repo.last_recovery_report["rebuilt_full"])
        self.assertEqual(len(reloaded_repo.last_recovery_report["corrupt_files"]), 1)
        self.assertEqual(len(reloaded_repo.last_recovery_report["cleaned_temp_files"]), 1)

        # 透過 question_ref O(1) 反查恢復成功
        found_q = reloaded_repo.get_question_by_ref(q0_ref)
        self.assertIsNotNone(found_q)
        self.assertEqual(found_q["question_ref"], q0_ref)
        self.assertEqual(found_q["set_id"], sid)

        # 重複建立相同 set_id 遭拒
        loaded_bundle = reloaded_repo.load_set(sid)
        with self.assertRaises(DuplicateAIPracticeSetIdError):
            reloaded_repo.create_set(loaded_bundle)

        # 權限錯誤保留原檔不誤備份
        orig_read = reloaded_repo._read_raw_json

        def _raise_perm(path):
            if sid in path:
                raise PermissionError("access denied")
            return orig_read(path)

        with patch.object(reloaded_repo, "_read_raw_json", side_effect=_raise_perm):
            perm_rep = reloaded_repo.verify_and_recover_index()
        self.assertEqual(len(perm_rep["unreadable_files"]), 1)
        self.assertTrue(reloaded_repo.set_exists(sid))


if __name__ == "__main__":
    unittest.main()
