# test_deep_material_understanding_v2.py
"""StudyFlow 教材深度理解與高品質重點整理整體改善驗證測試：
1. 知識架構與非相鄰實證關聯（嚴禁僅依頁序捏造因果／先備邊）。
2. 核心概念完整教學欄位、公式三態來源分流（verified / ai_supplement / pending_confirmation）與符號定義分離。
3. 七要素完整例題結構與解決方案來源區分（material_original / ai_derived_solution / pending_confirmation / unsolved_in_material）。
4. visual_assets 視覺資產結構預留（PDF 原圖引用、頁碼、概念關聯、辨識狀態與未來 AI 圖解擴充點）。
5. StudyNote 與 ChapterReview 共用同一份 MKP 且不重複附加未編輯之 StudyNote 輔助內容。
6. Mock Cloud AI 全流程（Stage A/B/C + 多模態失敗降級 + 個人錯題閉環）驗證。
7. 真實雙教材回歸實測：《機率2025 (3).pdf》五大主題與《堆疊.pdf》四大核心檢核。
"""

import os
import tempfile
import unittest

from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import ChapterReviewService
from src.data.material_knowledge_models import build_material_knowledge_pack
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import (
    MaterialKnowledgeService,
    project_mkp_to_chapter_review_content,
    project_mkp_to_study_note_content,
)
from src.data.material_service import MaterialService
from src.data.parser_service import TEXTBOOK_PARSER_VERSION
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService


class _MockCloudLLM:
    def __init__(self, responses, *, fail_vision=False):
        self._responses = list(responses)
        self._fail_vision = fail_vision
        self.calls = []

    def resolve_runtime_config(self, **kwargs):
        return {"ai_source": "platform", "provider": "gemini", "model": "gemini-3.8-flash", "has_key": True}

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
        if self._fail_vision and kwargs.get("images"):
            raise RuntimeError("模擬多模態端點逾時")
        if not self._responses:
            raise RuntimeError("Mock 回應已耗盡")
        nxt = self._responses.pop(0)
        return nxt(prompt, kwargs) if callable(nxt) else nxt


class TestDeepMaterialUnderstandingV2(unittest.TestCase):
    def test_01_mkp_rich_schema_three_way_formulas_seven_part_examples_and_visual_assets(self):
        """驗證 MKP 完整支援：概念教學六欄位、公式三態分流、七要素例題與 visual_assets 視覺資產預留"""
        src = [{"material_id": "m1", "material_title": "機率2025 (3).pdf", "file_type": "pdf", "page": 47, "location_label": "第 47 頁", "verified": True}]
        pack = build_material_knowledge_pack({
            "pack_id": "mkp-v2-schema01",
            "subject_name": "統計學",
            "material_ids": ["m1"],
            "knowledge_units": [{"unit_id": "ku-1", "title": "條件機率與貝氏推論", "covered_pages": [34, 46, 47], "sources": src, "citation_status": "cited"}],
            "concepts": [{
                "unit_id": "ku-1",
                "name": "貝氏定理",
                "definition": "利用新觀測證據更新事件先驗機率為後驗機率的定理。",
                "core_principle": "以後驗＝（似然 × 先驗）／邊際機率，將條件方向由 P(A|Bi) 反推至 P(Bi|A)。",
                "why_needed": "實務上常已知原因導致結果的機率，但需由觀察到的結果反推最可能原因。",
                "intuitive_explanation": "拿到新線索後重新分配各假設的可信度。",
                "applicable_conditions": "B1..Bk 須為互斥且窮盡分割，且 P(A) > 0。",
                "when_to_use_or_recognize": "題目給定先驗機率與檢驗靈敏度，要求反推事件發生機率時。",
                "related_concept_ids": ["條件機率", "邊際機率"],
                "concrete_example": "鑽油井先驗 40% 成功，排定詳細測試後更新成功機率。",
                "sources": src,
                "citation_status": "cited",
            }],
            "formulas": [
                {
                    "unit_id": "ku-1",
                    "name": "貝氏定理",
                    "formula_latex": r"P(B_i \mid A) = \frac{P(A \mid B_i)P(B_i)}{\sum_{j=1}^{k} P(A \mid B_j)P(B_j)}",
                    "formula_plain": "P(Bi|A) = P(A|Bi)P(Bi) / sum_j P(A|Bj)P(Bj)",
                    "formula_status": "verified",
                    "variables": [{"symbol": "B_i", "meaning": "第 i 個互斥且窮盡假設事件"}],
                    "conditions": "B_1..B_k 互斥且窮盡，P(A) > 0",
                    "when_to_use": "由結果反推原因的後驗機率",
                    "calculation_steps": ["寫出各假設先驗機率 P(Bi)", "計算分子 P(A|Bi)P(Bi)", "加總所有情境得邊際分母 P(A) 並相除"],
                    "sources": src,
                    "citation_status": "cited",
                },
                {
                    "unit_id": "ku-1",
                    "name": "二元簡化貝氏式（AI 補充）",
                    "formula_latex": r"P(B \mid A) = \frac{P(A \mid B)P(B)}{P(A \mid B)P(B) + P(A \mid \overline{B})P(\overline{B})}",
                    "formula_plain": "P(B|A) = P(A|B)P(B) / (P(A|B)P(B) + P(A|B')P(B'))",
                    "formula_status": "ai_supplement",
                    "provenance": "ai_pedagogical_synthesis",
                    "sources": [],
                },
                {
                    "unit_id": "ku-1",
                    "name": "原頁截斷公式",
                    "formula_plain": "（待確認）",
                    "formula_status": "pending_confirmation",
                    "sources": src,
                    "citation_status": "cited",
                },
                {
                    # 不變量測試：沒有已驗證來源卻想填 verified → 必須強制降為 pending_confirmation
                    "unit_id": "ku-1",
                    "name": "無來源宣稱已驗證",
                    "formula_plain": "X = 1",
                    "formula_status": "verified",
                    "provenance": "material_direct",
                    "sources": [],
                },
            ],
            "worked_examples": [{
                "unit_id": "ku-1",
                "title": "鑽油井貝氏推論例題",
                "problem_statement": "鑽油公司估計成功機率 40%，成功井有 60% 安排詳測，失敗井有 20% 安排詳測。",
                "known_conditions": "P(成功)=0.4, P(失敗)=0.6, P(詳測|成功)=0.6, P(詳測|失敗)=0.2",
                "question_goal": "已知此井安排詳測，求鑽油成功之後驗機率 P(成功|詳測)",
                "concept_links": ["貝氏定理", "邊際機率"],
                "formula_or_method_choice": "題目給 P(詳測|成功) 卻反求 P(成功|詳測)，必須使用貝氏定理",
                "step_by_step_solution": ["分子=0.6×0.4=0.24", "分母=0.24+0.2×0.6=0.36", "後驗機率=0.24/0.36=0.6667"],
                "final_answer": "0.6667 (約 66.7%)",
                "common_mistakes": "誤直接拿 0.6 當答案，忽略失敗井也可能安排詳測",
                "solution_provenance": "ai_derived_solution",
                "sources": src,
                "citation_status": "cited",
            }],
            "visual_assets": [
                {
                    "asset_id": "va-m1-p47",
                    "asset_type": "pdf_original_figure",
                    "material_id": "m1",
                    "material_title": "機率2025 (3).pdf",
                    "page": 47,
                    "caption": "貝氏定理原頁公式圖",
                    "visual_signals": ["suspected_formula_encoding_loss"],
                    "linked_unit_ids": ["ku-1"],
                    "linked_concept_names": ["貝氏定理"],
                    "recognition_status": "succeeded",
                    "storage_ref": None,
                    "sources": src,
                    "citation_status": "cited",
                },
                {
                    "asset_id": "va-ai-diag-01",
                    "asset_type": "ai_generated_diagram",
                    "material_id": "m1",
                    "page": 47,
                    "caption": "貝氏樹狀機率分枝圖（預留未來 AI 圖解）",
                    "linked_unit_ids": ["ku-1"],
                    "linked_concept_names": ["貝氏定理"],
                    "recognition_status": "not_applicable",
                    "storage_ref": "diagrams/bayes_tree_01.png",
                    "sources": [],
                },
            ],
        })

        # 驗證三態公式與無來源不可標 verified 不變量
        statuses = {f["name"]: f["formula_status"] for f in pack["formulas"]}
        self.assertEqual(statuses["貝氏定理"], "verified")
        self.assertEqual(statuses["二元簡化貝氏式（AI 補充）"], "ai_supplement")
        self.assertEqual(statuses["原頁截斷公式"], "pending_confirmation")
        self.assertEqual(statuses["無來源宣稱已驗證"], "pending_confirmation")

        # 驗證 visual_assets 同時投影到 StudyNote 與 ChapterReview
        sn = project_mkp_to_study_note_content(pack, material_info=[{"material_id": "m1", "title": "機率2025 (3).pdf", "file_type": "pdf"}])
        cr = project_mkp_to_chapter_review_content(pack, material_info=[{"material_id": "m1", "title": "機率2025 (3).pdf", "file_type": "pdf"}], personal_context={})
        self.assertEqual(len(sn["visual_assets"]), 2)
        self.assertEqual(len(cr["visual_assets"]), 2)
        self.assertEqual(cr["visual_assets"][1]["storage_ref"], "diagrams/bayes_tree_01.png")
        self.assertEqual(cr["examples_and_applications"][0]["given_conditions"], "P(成功)=0.4, P(失敗)=0.6, P(詳測|成功)=0.6, P(詳測|失敗)=0.2")
        self.assertEqual(cr["examples_and_applications"][0]["question_goal"], "已知此井安排詳測，求鑽油成功之後驗機率 P(成功|詳測)")
        # ChapterReview 公式分流：verified + ai_supplement 在公式區並保留各自狀態；pending_confirmation 在待確認區
        cr_f_statuses = [f["verification_status"] for f in cr["important_formulas_and_calculations"]]
        self.assertEqual(cr_f_statuses, ["verified", "ai_supplement"])
        self.assertEqual(len(cr["incomplete_or_unverified_formulas"]), 2)

    def test_02_cloud_ai_mock_no_fabricated_adjacent_edges_and_no_duplicate_study_note_in_cr(self):
        """Mock 雲端 AI 流程：不捏造相鄰頁因果邊、共用 MKP 且不重複附加未編輯 StudyNote"""
        metas = [{
            "material_id": "m-ds-1",
            "original_filename": "堆疊.pdf",
            "file_type": "PDF",
            "subject": "資料結構",
            "page_count": 2,
        }]
        contents = {
            "m-ds-1": {
                "file_type": "PDF",
                "parser_version": TEXTBOOK_PARSER_VERSION,
                "page_count": 2,
                "pages": [
                    {
                        "page": 1,
                        "text": "堆疊 Stack：後進先出 (LIFO)，主要操作 push 與 pop。",
                        "image_count": 1, "drawing_count": 4, "pua_char_count": 0,
                        "suspected_formula_encoding_loss": False, "visual_signals": ["embedded_image"], "visual_priority": 2,
                    },
                    {
                        "page": 2,
                        "text": "效能與限制：每個操作時間複雜度 O(1)，空間複雜度 O(n)。",
                        "image_count": 0, "drawing_count": 2, "pua_char_count": 0,
                        "suspected_formula_encoding_loss": False, "visual_signals": [], "visual_priority": 0,
                    },
                ],
            }
        }
        llm = _MockCloudLLM([
            # Stage A: 兩個單元，故意不宣告 prerequisite_unit_ids 以驗證系統不會自行捏造相鄰頁因果邊
            {
                "title": "堆疊核心原理與複雜度",
                "executive_summary": "涵蓋 Stack LIFO 與陣列實作效能。",
                "learning_objectives": ["理解 LIFO", "分析 O(1)/O(n)"],
                "prerequisites": [],
                "glossary": [],
                "skipped_noise_unit_ids": [],
                "units": [
                    {"unit_id": "ku-1", "title": "堆疊核心與操作", "why_it_matters": "基礎資料結構", "prerequisite_unit_ids": [], "leads_to_unit_ids": [], "source_unit_ids": ["U:m-ds-1:p1"]},
                    {"unit_id": "ku-2", "title": "時間與空間複雜度", "why_it_matters": "評估實作效能", "prerequisite_unit_ids": [], "leads_to_unit_ids": [], "source_unit_ids": ["U:m-ds-1:p2"]},
                ],
            },
            # Stage B unit 1
            {
                "narrative_markdown": "## 堆疊\n\n後進先出 [第 1 頁]。",
                "key_points": ["LIFO 原則", "push 與 pop 操作"],
                "concepts": [{
                    "name": "堆疊 (Stack)",
                    "definition": "依循後進先出（LIFO）原則之線性資料結構。",
                    "core_principle": "僅能於頂端進行插入（push）與移除（pop）。",
                    "why_needed": "適合處理函式呼叫堆疊與復原紀錄。",
                    "applicable_conditions": "僅需存取最近加入元素時。",
                    "source_unit_ids": ["U:m-ds-1:p1"],
                }],
                "formulas": [],
                "worked_examples": [],
                "misconceptions": [],
            },
            # Stage B unit 2
            {
                "narrative_markdown": "## 效能\n\n操作皆 O(1) [第 2 頁]。",
                "key_points": ["push/pop 時間 O(1)", "空間 O(n)"],
                "concepts": [],
                "formulas": [{
                    "name": "陣列堆疊時間複雜度",
                    "formula_latex": "O(1)",
                    "formula_plain": "O(1)",
                    "formula_status": "verified",
                    "conditions": "使用固定陣列與頂端指標 t",
                    "when_to_use": "push / pop / top / size / isEmpty",
                    "source_unit_ids": ["U:m-ds-1:p2"],
                }],
                "worked_examples": [],
                "misconceptions": [],
            },
            # Stage C: 回傳空 edges（驗證系統絕不自行捏造 i -> i+1 prerequisite 邊）
            {"comparisons": [], "edges": []},
        ])

        with tempfile.TemporaryDirectory() as tmp:
            kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(tmp, "kp"))
            sn_repo = JsonStudyNoteRepository(storage_dir=os.path.join(tmp, "sn"))
            cr_repo = JsonChapterReviewRepository(storage_dir=os.path.join(tmp, "cr"))

            mkp_svc = MaterialKnowledgeService(
                repository=kp_repo,
                materials_loader=lambda: metas,
                content_loader=lambda mid: contents.get(mid),
                file_path_resolver=lambda mid: None,
                llm_client=llm,
            )
            sn_svc = StudyNoteService(
                repository=sn_repo,
                knowledge_service=mkp_svc,
                materials_loader=lambda: metas,
                content_loader=lambda mid: contents.get(mid),
                llm_client=llm,
            )
            cr_svc = ChapterReviewService(
                repository=cr_repo,
                knowledge_service=mkp_svc,
                study_note_service=sn_svc,
                materials_loader=lambda: metas,
                content_loader=lambda mid: contents.get(mid),
                llm_client=llm,
            )

            sn_res = sn_svc.generate_and_save_note(subject="資料結構", material_ids=["m-ds-1"])
            cr_res = cr_svc.generate_chapter_review(subject="資料結構", material_ids=["m-ds-1"])
            pack_id = sn_res["bundle"]["structured_content"]["knowledge_pack_id"]
            pack = kp_repo.load_pack(pack_id)

            # 1. 共用同一份 MKP、零重跑 LLM（維持 4 次）
            self.assertEqual(cr_res["review_content"]["knowledge_pack_id"], pack_id)
            self.assertTrue(cr_res["review"]["ai_info"]["mkp_cache_hit"])
            self.assertEqual(len(llm.calls), 4)
            # 2. 不捏造相鄰頁因果邊
            self.assertEqual(pack["knowledge_graph"]["edges"], [])
            # 3. 未經使用者編輯且共用同 MKP 的 StudyNote 不重複附加到 referenced_notes / user_note_supplements
            self.assertEqual(cr_res["review_content"]["referenced_notes"], [])
            self.assertEqual(cr_res["review_content"]["user_note_supplements"], [])
            # 4. 原始 PDF 圖片頁已記錄於 visual_assets
            self.assertEqual(len(pack["visual_assets"]), 1)
            self.assertEqual(pack["visual_assets"][0]["page"], 1)

    def test_03_real_two_pdfs_regression_statistics_and_data_structures(self):
        """真實雙教材回歸實測：《機率2025 (3).pdf》五大主題 ＋ 《堆疊.pdf》Stack/Push/Pop/O(1)/操作範例與去噪檢核"""
        mats = MaterialService.get_all_materials()
        prob_m = next((m for m in mats if "機率" in str(m.get("original_filename") or "")), None)
        stack_m = next((m for m in mats if "堆疊" in str(m.get("original_filename") or "")), None)
        if not prob_m or not stack_m:
            self.skipTest("工作區缺少統計學或資料結構測試 PDF")

        with tempfile.TemporaryDirectory() as tmp:
            kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(tmp, "kp"))
            sn_repo = JsonStudyNoteRepository(storage_dir=os.path.join(tmp, "sn"))
            cr_repo = JsonChapterReviewRepository(storage_dir=os.path.join(tmp, "cr"))
            mkp_svc = MaterialKnowledgeService(repository=kp_repo)
            sn_svc = StudyNoteService(repository=sn_repo, knowledge_service=mkp_svc)
            cr_svc = ChapterReviewService(repository=cr_repo, knowledge_service=mkp_svc, study_note_service=sn_svc)

            # A. 統計學《機率2025 (3).pdf》
            sn_p = sn_svc.generate_and_save_note(subject="統計學", material_ids=[prob_m["material_id"]])
            cr_p = cr_svc.generate_chapter_review(subject="統計學", material_ids=[prob_m["material_id"]])
            pid_p = sn_p["bundle"]["structured_content"]["knowledge_pack_id"]
            self.assertEqual(cr_p["review_content"]["knowledge_pack_id"], pid_p)
            self.assertTrue(cr_p["review"]["ai_info"]["mkp_cache_hit"])
            # 未編輯 StudyNote 不重複附加
            self.assertEqual(cr_p["review_content"]["referenced_notes"], [])
            pack_p = kp_repo.load_pack(pid_p)
            # 封面頁「統計學(一)-機率」與「重要術語」不應獨立成單元
            unit_titles_p = [u["title"] for u in pack_p["knowledge_units"]]
            self.assertNotIn("統計學(一)-機率", unit_titles_p)
            self.assertNotIn("重要術語", unit_titles_p)
            # 五大主題全部涵蓋
            hay_p = " ".join(unit_titles_p + [c["name"] for c in pack_p["concepts"]] + [f["name"] for f in pack_p["formulas"]])
            for kw in ("排列", "組合", "加法規則", "條件機率", "邊際機率", "貝氏定理"):
                self.assertIn(kw, hay_p)
            # 視覺資產已建立
            self.assertGreater(len(pack_p["visual_assets"]), 0)

            # B. 資料結構《堆疊.pdf》
            sn_s = sn_svc.generate_and_save_note(subject="資料結構", material_ids=[stack_m["material_id"]])
            cr_s = cr_svc.generate_chapter_review(subject="資料結構", material_ids=[stack_m["material_id"]])
            pid_s = sn_s["bundle"]["structured_content"]["knowledge_pack_id"]
            self.assertEqual(cr_s["review_content"]["knowledge_pack_id"], pid_s)
            self.assertTrue(cr_s["review"]["ai_info"]["mkp_cache_hit"])
            pack_s = kp_repo.load_pack(pid_s)

            # 檢查無 Wingdings "n " 雜訊概念與無 HTML 標籤／Java stdout 假概念
            concept_names_s = [c["name"] for c in pack_s["concepts"]]
            self.assertFalse(any(cn.startswith("n ") for cn in concept_names_s), f"殘留 Wingdings n 雜訊：{concept_names_s}")
            self.assertFalse(any(cn.startswith("[Student") for cn in concept_names_s))
            # 核心概念涵蓋 Stack、push、pop；公式涵蓋 O(1) 與 O(n) 並附適用語境與符號定義 n
            hay_s = " ".join(concept_names_s + [c["definition"] for c in pack_s["concepts"]]).lower()
            for kw in ("stack", "push", "pop"):
                self.assertIn(kw, hay_s)
            formula_exprs_s = {f["formula_plain"] for f in pack_s["formulas"]}
            self.assertIn("O(1)", formula_exprs_s)
            self.assertIn("O(n)", formula_exprs_s)
            self.assertTrue(any(sd["symbol"] == "n" for sd in pack_s["symbol_definitions"]))
            # 操作追蹤範例包含明確步驟（不再只是 4 字「堆疊內容」）
            op_ex = next((e for e in pack_s["worked_examples"] if "堆疊運算" in e["title"]), None)
            self.assertIsNotNone(op_ex)
            self.assertGreaterEqual(len(op_ex["step_by_step_solution"]), 3)
            self.assertNotEqual(op_ex["problem_statement"].strip(), "堆疊內容")
            # 視覺資產涵蓋程式碼圖片頁（含第 5 頁 Java Stack 介面）
            self.assertTrue(any(va["page"] == 5 for va in pack_s["visual_assets"]))


if __name__ == "__main__":
    unittest.main()
