# test_mkp_study_note_chapter_review_integration.py
"""Phase 3 整合測試：StudyNote 與 ChapterReview 共用 MaterialKnowledgePack（MKP）、
使用者編輯不覆寫原始 MKP、以及真實錯題場景之個人化弱點融入再教學。
全部測試使用隔離暫存目錄與受控 Mock，絕不呼叫真實雲端 API、絕不修改正式 data/。
"""

import json
import os
import sys
import tempfile
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import ChapterReviewService
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.parser_service import TEXTBOOK_PARSER_VERSION
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService


class _FakeWrongQuestionService:
    def __init__(self, wrongs):
        self._wrongs = list(wrongs)

    def list_wrong_questions(self, **kwargs):
        return list(self._wrongs)


class _ScriptedSharedLLM:
    def __init__(self, responses, *, has_key=True):
        self._responses = list(responses)
        self._has_key = has_key
        self.calls = []

    def resolve_runtime_config(self, **kwargs):
        return {
            "ai_source": "platform",
            "provider": "gemini",
            "model": "gemini-3.8-flash",
            "has_key": self._has_key,
        }

    def get_model_capability(self, provider, model):
        return {
            "provider": provider,
            "model": model,
            "max_context_tokens": 1000000,
            "effective_input_budget": 45000,
            "max_output_tokens": 6144,
            "default_timeout": 120,
            "supports_vision": True,
            "supports_json_mode": True,
            "is_known_model": True,
        }

    def generate_json(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        if not self._responses:
            raise RuntimeError("腳本回應已用盡")
        nxt = self._responses.pop(0)
        return nxt(prompt, kwargs) if callable(nxt) else nxt


class TestPhase3MKPSharedIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp"))
        self.note_repo = JsonStudyNoteRepository(storage_dir=os.path.join(self._tmp.name, "notes"))
        self.rev_repo = JsonChapterReviewRepository(storage_dir=os.path.join(self._tmp.name, "reviews"))

        self.metas = [{
            "material_id": "mat-stat-1",
            "original_filename": "機率2025 (3).pdf",
            "file_type": "PDF",
            "subject": "統計學",
            "chapter": "機率論",
            "page_count": 3,
        }]
        self.contents = {
            "mat-stat-1": {
                "file_type": "PDF",
                "parser_version": TEXTBOOK_PARSER_VERSION,
                "page_count": 3,
                "pages": [
                    {
                        "page": 1,
                        "text": "條件機率與全機率定理：P(A) = P(A|B1)P(B1) + P(A|B2)P(B2)。計算邊際機率必須納入所有互斥且窮盡的情境並以先驗機率加權。",
                        "raw_text": "條件機率與全機率定理",
                        "clean_text": "條件機率與全機率定理：P(A) = P(A|B1)P(B1) + P(A|B2)P(B2)。",
                        "image_count": 0, "drawing_count": 0, "pua_char_count": 0,
                        "suspected_formula_encoding_loss": False, "visual_signals": [], "visual_priority": 0,
                    },
                    {
                        "page": 2,
                        "text": "排列與組合：排列 P(n,r) = n!/(n-r)! 重視選取順序；組合 C(n,r) = n!/(r!(n-r)!) 不計順序。",
                        "raw_text": "排列與組合",
                        "clean_text": "排列與組合：排列 P(n,r) = n!/(n-r)! 重視選取順序；組合 C(n,r) = n!/(r!(n-r)!) 不計順序。",
                        "image_count": 0, "drawing_count": 0, "pua_char_count": 0,
                        "suspected_formula_encoding_loss": False, "visual_signals": [], "visual_priority": 0,
                    },
                ],
            }
        }
        self.real_like_wrongs = [
            {
                "wrong_id": "wq-perm-01",
                "subject": "統計學",
                "chapter": "機率論",
                "concept": "排列",
                "question_text": "從 7 本不同的書中挑選 3 本排成一列，共有幾種排法？",
                "user_answer": "A) 35",
                "correct_answer": "B) 210",
                "wrong_count": 1,
                "review_status": "unreviewed",
            },
            {
                "wrong_id": "wq-marg-01",
                "subject": "統計學",
                "chapter": "機率論",
                "concept": "邊際機率",
                "question_text": "某地下雨機率為 0.3，下雨時塞車機率為 0.8，不下雨時塞車機率為 0.2，求塞車的邊際機率。",
                "user_answer": "C) 0.50",
                "correct_answer": "B) 0.38",
                "wrong_count": 1,
                "review_status": "unreviewed",
            },
        ]

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_study_note_and_chapter_review_share_single_mkp_and_weave_real_wrongs(self):
        """StudyNote 與 ChapterReview 共享同一份 MKP（不重跑教材理解）；編輯筆記不污染 MKP；個人錯題融入單元教學"""
        llm = _ScriptedSharedLLM([
            # 1. MKP Stage A: Blueprint
            {
                "title": "機率論：全機率定理與排列組合",
                "executive_summary": "掌握全機率定理加權計算與排列組合之順序判別。",
                "learning_objectives": ["正確使用全機率公式求邊際機率", "分辨排列與組合"],
                "prerequisites": ["集合運算"],
                "glossary": [],
                "skipped_noise_unit_ids": [],
                "units": [
                    {"unit_id": "ku-1", "title": "條件機率與全機率定理（邊際機率）", "why_it_matters": "整合多情境機率", "source_unit_ids": ["U:mat-stat-1:p1"]},
                    {"unit_id": "ku-2", "title": "排列與組合計數法則", "why_it_matters": "區分順序是否影響結果", "source_unit_ids": ["U:mat-stat-1:p2"]},
                ],
            },
            # 2. MKP Stage B - Unit 1
            {
                "narrative_markdown": "## 1. 條件機率與全機率定理\n\n求邊際機率時必須把所有互斥且窮盡的情境依先驗機率加權相加 [第 1 頁]。",
                "key_points": ["邊際機率需納入所有互斥情境與各自先驗機率"],
                "concepts": [{"name": "邊際機率與全機率定理", "definition": "跨互斥分割情境加權後的總機率", "intuitive_explanation": "把下雨與不下雨兩條路徑各自機率算完再加總", "when_to_use_or_recognize": "題目給定條件機率與先驗機率求總發生率", "importance": "high", "source_unit_ids": ["U:mat-stat-1:p1"]}],
                "formulas": [{"name": "全機率定理", "formula_latex": "P(A) = \\sum_{i=1}^k P(A\\mid B_i)P(B_i)", "formula_plain": "P(A) = P(A|B1)P(B1) + P(A|B2)P(B2)", "variables": [{"symbol": "B_i", "meaning": "互斥且窮盡的情境"}], "when_to_use": "求目標事件跨多情境的邊際機率", "common_mistakes": "忘記乘上 P(B_i) 直接平均", "formula_type": "statistical_formula", "source_unit_ids": ["U:mat-stat-1:p1"]}],
                "worked_examples": [],
                "misconceptions": [],
            },
            # 3. MKP Stage B - Unit 2
            {
                "narrative_markdown": "## 2. 排列與組合\n\n當『排成一列』或有職務先後時，交換順序算不同結果，必須使用排列 P(n,r) [第 2 頁]。",
                "key_points": ["排列重視順序 P(n,r)，組合不計順序 C(n,r)"],
                "concepts": [{"name": "排列 (Permutation)", "definition": "從 n 個相異物取 r 個依序排列的方法數", "intuitive_explanation": "書本排書架，AB 與 BA 是兩種不同擺法", "when_to_use_or_recognize": "出現排成一列、名次、密碼等字眼", "importance": "high", "source_unit_ids": ["U:mat-stat-1:p2"]}],
                "formulas": [{"name": "排列公式", "formula_latex": "P(n,r)=\\frac{n!}{(n-r)!}", "formula_plain": "P(n,r) = n! / (n-r)!", "variables": [{"symbol": "n", "meaning": "總物件數"}, {"symbol": "r", "meaning": "取出並排序的個數"}], "when_to_use": "選取且順序有差異時", "common_mistakes": "誤除以 r! 算成組合 C(n,r)", "formula_type": "statistical_formula", "source_unit_ids": ["U:mat-stat-1:p2"]}],
                "worked_examples": [],
                "misconceptions": [],
            },
            # 4. MKP Stage C - Comparisons
            {
                "comparisons": [{
                    "title": "排列 vs. 組合",
                    "items": ["排列 P(n,r)", "組合 C(n,r)"],
                    "dimensions": [{"dimension": "順序是否重要", "values": ["重要（對調算不同）", "不重要（對調算相同）"]}],
                    "decision_rule": "把選出的兩樣東西對調位置，若結果不同就用排列。",
                    "source_unit_ids": ["U:mat-stat-1:p2"],
                }],
                "edges": [{"from": "ku-1", "to": "ku-2", "relation": "prerequisite"}],
            },
            # 5. ChapterReview 專屬：雲端 AI 個人錯題深度再教學（僅 1 次額外呼叫，教材本身 0 重跑！）
            {
                "tutorials": [
                    {
                        "wrong_id": "wq-perm-01",
                        "concept_name": "排列與組合辨析",
                        "question_summary": "7 本不同書挑 3 本排成一列",
                        "student_mistake": "誤選 A) 35（套用組合 C(7,3)）",
                        "error_cause": "你計算了 C(7,3)=35，忽略了題目要求『排成一列』代表順序不同算不同排法。",
                        "correct_concept": "排列重視順序：第 1 格有 7 種、第 2 格有 6 種、第 3 格有 5 種，不可再除以 3!。",
                        "step_by_step_solution": ["步驟 1：確認題意『排成一列』順序重要，選用排列 P(7,3)", "步驟 2：計算 P(7,3) = 7 × 6 × 5 = 210"],
                        "pitfalls_to_avoid": ["看到挑選就習慣性除以 r!", "未檢查題目是否含排成一列／名次字眼"],
                        "similar_practice_question": {
                            "stem": "從 6 位候選人中選出 3 位分別擔任會長、副會長與財務長，共有幾種可能？",
                            "options": ["A) 20", "B) 120", "C) 60", "D) 216"],
                            "answer": "B) 120",
                            "explanation": "職位不同代表順序重要，使用排列 P(6,3) = 6 × 5 × 4 = 120。",
                            "source_type": "ai_generated_similar",
                        },
                    },
                    {
                        "wrong_id": "wq-marg-01",
                        "concept_name": "邊際機率與全機率定理",
                        "question_summary": "下雨 0.3、下雨塞車 0.8、不下雨塞車 0.2，求塞車邊際機率",
                        "student_mistake": "誤選 C) 0.50（直接把 0.8 與 0.2 平均）",
                        "error_cause": "直接將兩個條件機率取算術平均 (0.8+0.2)/2=0.50，忽略了『下雨(0.3)』與『不下雨(0.7)』發生機率並不相等。",
                        "correct_concept": "邊際機率必須納入所有互斥且窮盡情境，並乘上各自先驗機率後加總。",
                        "step_by_step_solution": ["步驟 1：求不下雨先驗機率 P(不下雨) = 1 - 0.3 = 0.7", "步驟 2：P(塞車) = P(塞車|下雨)P(下雨) + P(塞車|不下雨)P(不下雨) = 0.8×0.3 + 0.2×0.7 = 0.24 + 0.14 = 0.38"],
                        "pitfalls_to_avoid": ["不可把條件機率直接相加或平均", "記得先確認各情境先驗機率總和為 1"],
                        "similar_practice_question": {
                            "stem": "工廠甲線佔產量 40%（不良率 5%），乙線佔 60%（不良率 2%），隨機抽一件為不良品的機率為何？",
                            "options": ["A) 0.035", "B) 0.032", "C) 0.070", "D) 0.020"],
                            "answer": "B) 0.032",
                            "explanation": "套用全機率定理：0.4×0.05 + 0.6×0.02 = 0.020 + 0.012 = 0.032。",
                            "source_type": "ai_generated_similar",
                        },
                    },
                ]
            },
        ])

        mkp_svc = MaterialKnowledgeService(
            repository=self.kp_repo,
            materials_loader=lambda: self.metas,
            content_loader=lambda mid: self.contents.get(mid),
            file_path_resolver=lambda mid: None,
            llm_client=llm,
        )
        note_svc = StudyNoteService(
            repository=self.note_repo,
            knowledge_service=mkp_svc,
            materials_loader=lambda: self.metas,
            content_loader=lambda mid: self.contents.get(mid),
            llm_client=llm,
        )
        rev_svc = ChapterReviewService(
            repository=self.rev_repo,
            knowledge_service=mkp_svc,
            study_note_service=note_svc,
            wrong_question_service=_FakeWrongQuestionService(self.real_like_wrongs),
            materials_loader=lambda: self.metas,
            content_loader=lambda mid: self.contents.get(mid),
            llm_client=llm,
        )

        # Step 1: 建立 StudyNote → 建構 MKP（消耗 4 次 LLM 呼叫）
        note_res = note_svc.generate_and_save_note(
            subject="統計學",
            chapter_name="機率論",
            material_ids=["mat-stat-1"],
        )
        note_bundle = note_res["bundle"]
        pack_id = note_bundle["structured_content"]["knowledge_pack_id"]
        self.assertTrue(pack_id.startswith("mkp-"))
        self.assertEqual(len(llm.calls), 4)
        self.assertEqual(len(note_bundle["structured_content"]["document_sections"]), 2)

        # Step 2: 使用者手動編輯筆記（加入個人口訣）→ 驗證原始 MKP 完全未被改寫！
        pack_before_edit = self.kp_repo.load_pack(pack_id)
        note_svc.edit_note(
            note_res["note_id"],
            edited_markdown="# 個人筆記\n口訣：對調算不同用排列 P，對調算相同用組合 C！",
            edit_note="補充排列組合口訣",
        )
        pack_after_edit = self.kp_repo.load_pack(pack_id)
        self.assertEqual(pack_before_edit, pack_after_edit, "使用者編輯筆記絕對不可覆寫原始 MKP")

        # Step 3: 建立 ChapterReview → 命中同一份 MKP（0 次教材重跑，僅 1 次個人化弱點再教學！）
        rev_bundle = rev_svc.generate_chapter_review(
            subject="統計學",
            chapter_name="機率論",
            material_ids=["mat-stat-1"],
        )
        self.assertEqual(len(llm.calls), 5)  # 4 (MKP) + 1 (個人弱點教學)，教材解析零重跑！
        self.assertEqual(rev_bundle["review"]["ai_info"]["knowledge_pack_id"], pack_id)
        self.assertTrue(rev_bundle["review"]["ai_info"]["mkp_cache_hit"])
        self.assertTrue(rev_bundle["review"]["ai_info"]["personalized_ai_tutorials"])

        rc = rev_bundle["review_content"]
        self.assertEqual(rc["knowledge_pack_id"], pack_id)
        # 驗證使用者手動編輯的口訣被 ChapterReview 尊重呈現
        self.assertEqual(len(rc["user_note_supplements"]), 1)
        self.assertIn("對調算不同用排列", rc["user_note_supplements"][0]["content"])
        # 驗證兩筆真實錯題都有深度教學與同型變式練習題
        tuts = rc["personal_weakness_focus"]["wrong_question_tutorials"]
        self.assertEqual(len(tuts), 2)
        self.assertIn("210", " ".join(tuts[0]["step_by_step_solution"]))
        self.assertIn("0.38", " ".join(tuts[1]["step_by_step_solution"]))
        self.assertTrue(bool(tuts[0]["similar_practice_question"]["stem"]))
        # 驗證弱點已直接融入對應知識單元的 document_sections
        all_callouts = [c for ds in rc["document_sections"] for c in ds.get("weakness_callouts", [])]
        self.assertGreaterEqual(len(all_callouts), 2)

    def test_02_local_fallback_mkp_chapter_review_builds_wrong_question_tutorials(self):
        """本地規則模式下（無雲端 AI 金鑰）使用 MKP 管線產生章節複習時，可正常產出錯題個人化教學且不觸發參數錯誤"""
        class _NoKeyLLM:
            def resolve_runtime_config(self, **kwargs):
                return {"ai_source": "platform", "provider": "gemini", "model": "gemini-3.8-flash", "has_key": False}

            def get_model_capability(self, provider, model):
                return {
                    "provider": provider, "model": model, "max_context_tokens": 1000000,
                    "effective_input_budget": 45000, "max_output_tokens": 6144,
                    "default_timeout": 120, "supports_vision": True, "supports_json_mode": True, "is_known_model": True,
                }

        local_wrongs = [
            {
                "wrong_id": "wq-perm-01",
                "question_ref": "ai:set1:q1",
                "subject": "統計學",
                "chapter": "機率論",
                "concepts": ["排列"],
                "stem_preview": "從 7 本不同的書中挑選 3 本排成一列，共有幾種排法？",
                "full_stem": "從 7 本不同的書中挑選 3 本排成一列，共有幾種排法？",
                "user_answer": "A) 35",
                "correct_answer": "B) 210",
                "explanation": "排成一列代表順序不同視為不同排法，應使用排列 P(7,3)。",
                "solution_steps": ["步驟 1：判斷順序重要，使用排列 P(7,3)", "步驟 2：7 × 6 × 5 = 210"],
                "wrong_count": 1,
                "review_status": "unreviewed",
            },
            {
                "wrong_id": "wq-marg-01",
                "question_ref": "ai:set1:q2",
                "subject": "統計學",
                "chapter": "機率論",
                "concepts": ["邊際機率"],
                "stem_preview": "某地下雨機率為 0.3，下雨時塞車機率為 0.8，不下雨時塞車機率為 0.2，求塞車的邊際機率。",
                "full_stem": "某地下雨機率為 0.3，下雨時塞車機率為 0.8，不下雨時塞車機率為 0.2，求塞車的邊際機率。",
                "user_answer": "C) 0.50",
                "correct_answer": "B) 0.38",
                "wrong_count": 1,
                "review_status": "unreviewed",
            },
        ]

        no_key_llm = _NoKeyLLM()
        mkp_svc = MaterialKnowledgeService(
            repository=self.kp_repo,
            materials_loader=lambda: self.metas,
            content_loader=lambda mid: self.contents.get(mid),
            file_path_resolver=lambda mid: None,
            llm_client=no_key_llm,
        )
        rev_svc = ChapterReviewService(
            repository=self.rev_repo,
            knowledge_service=mkp_svc,
            wrong_question_service=_FakeWrongQuestionService(local_wrongs),
            materials_loader=lambda: self.metas,
            content_loader=lambda mid: self.contents.get(mid),
            llm_client=no_key_llm,
        )

        rev_bundle = rev_svc.generate_chapter_review(
            subject="統計學",
            chapter_name="機率論",
            material_ids=["mat-stat-1"],
        )
        self.assertEqual(rev_bundle["review"]["generation_mode"], "local_rule_fallback")
        self.assertFalse(rev_bundle["review"]["ai_info"]["personalized_ai_tutorials"])

        tuts = rev_bundle["review_content"]["personal_weakness_focus"]["wrong_question_tutorials"]
        self.assertEqual(len(tuts), 2)
        self.assertEqual(tuts[0]["tutorial_mode"], "local_verified_record")
        self.assertEqual(tuts[0]["wrong_id"], "wq-perm-01")
        self.assertIn("A) 35", tuts[0]["error_analysis"])
        self.assertIn("排列", tuts[0]["correct_concept"])
        self.assertEqual(tuts[1]["wrong_id"], "wq-marg-01")
        self.assertIn("C) 0.50", tuts[1]["error_analysis"])
        # 第二題無 explanation 時，應能匹配教材定義或帶出科目／章節脈絡提示
        self.assertTrue(bool(tuts[1]["correct_concept"]))

    def test_03_cache_version_invalidation_formula_split_and_symbol_definitions_projection(self):
        """舊版 mkp-prompt-v1.0 快取自動失效不誤命中；ChapterReview 嚴格分流已驗證／待確認／未知狀態公式並投影符號定義"""
        from src.data.material_knowledge_models import MKP_PROMPT_VERSION, build_material_knowledge_pack
        from src.data.material_knowledge_service import project_mkp_to_chapter_review_content

        # 1. 預置一筆舊版 mkp-prompt-v1.0 快取（0 概念、0 公式）
        legacy_pack = build_material_knowledge_pack({
            "pack_id": "mkp-legacyv1000001",
            "subject_name": "統計學",
            "material_ids": ["mat-stat-1"],
            "scope": {"scope_type": "chapter", "chapter_name": "機率論"},
            "cache_keys": {
                "material_content_fingerprint": "sha256:dummy",
                "parser_version": TEXTBOOK_PARSER_VERSION,
                "provider": "local",
                "model": "local-rules",
                "prompt_version": "mkp-prompt-v1.0",
            },
            "generation": {"mode": "local_rule_fallback", "status": "local_fallback_no_key", "provider": "local", "model": "local-rules"},
            "knowledge_units": [{"unit_id": "ku-1", "title": "舊單元", "covered_pages": [1]}],
            "concepts": [],
            "formulas": [],
        })
        self.kp_repo.save_pack(legacy_pack)

        no_key_llm = _ScriptedSharedLLM([], has_key=False)
        mkp_svc = MaterialKnowledgeService(
            repository=self.kp_repo,
            materials_loader=lambda: self.metas,
            content_loader=lambda mid: self.contents.get(mid),
            file_path_resolver=lambda mid: None,
            llm_client=no_key_llm,
        )
        # 首次呼叫應略過 v1.0 舊快取並以新版 MKP_PROMPT_VERSION 重建
        r1 = mkp_svc.get_or_build_pack(
            material_ids=["mat-stat-1"],
            subject_name="統計學",
            chapter_name="機率論",
            force_refresh=False,
        )
        self.assertFalse(r1["cache_hit"])
        self.assertNotEqual(r1["pack"]["pack_id"], "mkp-legacyv1000001")
        self.assertEqual(r1["pack"]["cache_keys"]["prompt_version"], MKP_PROMPT_VERSION)
        # 舊檔仍可正常讀取（不破壞舊資料相容性、不刪除舊檔）
        self.assertIsNotNone(self.kp_repo.load_pack("mkp-legacyv1000001"))

        # 第二次呼叫應命中新版快取
        r2 = mkp_svc.get_or_build_pack(
            material_ids=["mat-stat-1"],
            subject_name="統計學",
            chapter_name="機率論",
            force_refresh=False,
        )
        self.assertTrue(r2["cache_hit"])
        self.assertEqual(r2["pack"]["pack_id"], r1["pack"]["pack_id"])

        # 2. 驗證 project_mkp_to_chapter_review_content 嚴格公式分流與符號定義投影
        sample_src = [{"material_id": "mat-stat-1", "material_title": "機率2025 (3).pdf", "file_type": "pdf", "page": 30, "location_label": "第 30 頁", "verified": True}]
        raw_pack = {
            "pack_id": "mkp-proj-test01",
            "subject_name": "統計學",
            "document_meta": {"title": "機率論"},
            "knowledge_units": [{"unit_id": "ku-1", "title": "加法與條件機率", "covered_pages": [30, 34], "sources": sample_src, "citation_status": "cited"}],
            "concepts": [{"name": "加法規則", "definition": "聯集機率計算", "unit_id": "ku-1", "sources": sample_src, "citation_status": "cited"}],
            "formulas": [
                {
                    "name": "加法規則",
                    "formula_plain": "P(A or B) = P(A) + P(B) - P(A and B)",
                    "formula_latex": r"P(A \cup B) = P(A) + P(B) - P(A \cap B)",
                    "formula_status": "verified",
                    "when_to_use": "兩事件非互斥時",
                    "calculation_steps": ["先求個別機率", "減去交集機率"],
                    "sources": sample_src,
                    "citation_status": "cited",
                },
                {
                    "name": "條件機率",
                    "formula_plain": "（待確認：原頁公式含特殊符號）",
                    "formula_latex": "",
                    "formula_status": "pending_confirmation",
                    "when_to_use": "已知事件 B 發生時",
                    "sources": sample_src,
                    "citation_status": "cited",
                },
                {
                    "name": "缺少狀態公式",
                    "formula_plain": "X = Y + Z",
                    "sources": sample_src,
                    "citation_status": "cited",
                },
                {
                    "name": "未知狀態公式",
                    "formula_plain": "W = U / V",
                    "formula_status": "unknown_draft",
                    "sources": sample_src,
                    "citation_status": "cited",
                },
            ],
            "symbol_definitions": [
                {"symbol": "P(A and B)", "meaning": "joint probability of A and B", "category": "symbol", "sources": sample_src, "citation_status": "cited"},
            ],
            "worked_examples": [],
            "comparisons": [],
            "misconceptions": [],
            "generation": {"mode": "local_rule_fallback", "vision_summary": {}},
            "quality_report": {"score": 50, "status": "limited_local_fallback", "issues": []},
        }
        proj = project_mkp_to_chapter_review_content(raw_pack, self.metas, personal_context={})
        self.assertEqual(len(proj["important_formulas_and_calculations"]), 1)
        self.assertEqual(proj["important_formulas_and_calculations"][0]["verification_status"], "verified")
        self.assertIn(r"\cup", proj["important_formulas_and_calculations"][0]["formula_latex"])
        self.assertEqual(len(proj["important_formulas_and_calculations"][0]["calculation_steps"]), 2)

        # pending_confirmation、缺少狀態、未知狀態全部進入 incomplete_or_unverified_formulas，絕不當成已驗證
        self.assertEqual(len(proj["incomplete_or_unverified_formulas"]), 3)
        self.assertTrue(all(x["verification_status"] == "pending_confirmation" for x in proj["incomplete_or_unverified_formulas"]))

        # 符號定義完整投影且不混入公式
        self.assertEqual(len(proj["symbol_definitions"]), 1)
        self.assertEqual(proj["symbol_definitions"][0]["symbol"], "P(A and B)")
        self.assertEqual(proj["symbol_definitions"][0]["sources"][0]["page"], 30)


if __name__ == "__main__":
    unittest.main()
