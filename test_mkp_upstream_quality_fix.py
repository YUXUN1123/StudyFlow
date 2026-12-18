# test_mkp_upstream_quality_fix.py
"""StudyFlow MKP 教材理解品質全面修正 — 針對性回歸驗收測試

涵蓋：
1. 軟換行段落重組（中英文完整句還原、結構邊界精確切斷、頁尾去重不黏併）。
2. 雜訊概念阻擋（程式執行輸出、列聯表原始單元格、圖表碎片、折行程式碼範例、Example/Note/重要術語）。
3. 公式與符號定義分離（0 ≤ P(A) ≤ 1 不誤判為 P(A)=1 符號定義、O(n)/O(1) 具備區分名稱與語境、殘缺公式誠實標示 pending_confirmation）。
4. 例題完整性（保留 [頁內結構化表格] 解析為時序追蹤步驟、問答算式分離、原始 HTML 段落不偽裝例題、刻意未配對括號範例不誤判 [SYM?]）。
5. 概念比較有共同基礎（嚴禁「使用陣列建立的堆疊 vs. 泛型型別」無關配對；正確產出 ADT/介面 vs 陣列實作、pop vs top、條件機率 vs 邊際機率等）。
6. 雲端 AI 模式 Stage A / B / C 跨頁上下文傳遞（Mock LLM 驗證：Stage A 保留表格與加寬預覽、Stage B 含全章藍圖與前序單元摘要、Stage C 含概念定義與公式而非僅名稱）。
7. 兩份真實回歸教材（機率2025 (3).pdf、Ch06-1_Stacks_堆疊.pdf）端對端本地模式驗收（全隔離暫存庫，不碰正式 data/）。
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.chapter_review_quality import (
    _structure_example_lines,
    classify_chapter_formula_candidate,
    cluster_units_into_knowledge_modules,
    extract_concept_comparisons_local,
)
from src.data.material_knowledge_models import MKP_PROMPT_VERSION, validate_material_knowledge_pack
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import (
    MaterialKnowledgeService,
    project_mkp_to_study_note_content,
)
from src.data.material_service import MaterialService
from src.data.study_note_quality import (
    classify_equation_candidate,
    is_noise_concept_term,
    normalize_material_text,
    reassemble_slide_paragraphs,
)

STAT_MATERIAL_ID = "5db73ee2-305c-4b01-914a-9f2631646215"
DS_MATERIAL_ID = "e00be44c-9073-40fa-8b46-28988ea8ced7"


class _CapturingMockLLMClient:
    """Mock 雲端 LLM，記錄 Stage A / B / C 實際收到的 prompt，驗證跨頁上下文完整傳遞（不呼叫真實 API）。"""

    def __init__(self):
        self.prompts = []
        self.stage_a_prompts = []
        self.stage_b_prompts = []
        self.stage_c_prompts = []

    def resolve_runtime_config(self, ai_source="platform", **kwargs):
        return {
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "has_key": True,
            "config_error": "",
        }

    def get_model_capability(self, provider, model):
        return {
            "effective_input_budget": 16000,
            "max_output_tokens": 4096,
            "supports_vision": False,
        }

    def generate_json(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if "全域知識藍圖" in prompt:
            self.stage_a_prompts.append(prompt)
            return {
                "title": "堆疊與應用完整講義",
                "executive_summary": "本章介紹堆疊 LIFO 特性、ADT 規格、陣列實作與配對應用。",
                "learning_objectives": ["理解 LIFO 原則", "區分 ADT 介面與陣列實作"],
                "prerequisites": ["陣列基礎"],
                "glossary": [{"term": "LIFO", "brief": "後進先出原則"}],
                "skipped_noise_unit_ids": [],
                "units": [
                    {
                        "unit_id": "ku-1",
                        "title": "堆疊核心定義與 ADT",
                        "why_it_matters": "建立抽象操作契約",
                        "prerequisite_unit_ids": [],
                        "leads_to_unit_ids": ["ku-2"],
                        "source_unit_ids": ["U:m1:p1"],
                    },
                    {
                        "unit_id": "ku-2",
                        "title": "陣列實作與複雜度",
                        "why_it_matters": "掌握固定容量陣列實作與複雜度限制",
                        "prerequisite_unit_ids": ["ku-1"],
                        "leads_to_unit_ids": [],
                        "source_unit_ids": ["U:m1:p2"],
                    },
                ],
            }
        if "跨單元的『具體概念比較表" in prompt:
            self.stage_c_prompts.append(prompt)
            return {
                "comparisons": [
                    {
                        "title": "Stack ADT vs. 陣列實作",
                        "items": ["Stack ADT", "陣列實作"],
                        "dimensions": [
                            {"dimension": "抽象層級", "values": ["僅定義操作與錯誤契約", "以固定長度陣列與頂端索引實作"]},
                            {"dimension": "容量限制", "values": ["無固定容量限制", "滿載拋出 FullStackException"]},
                        ],
                        "decision_rule": "討論規範看 ADT，實作與空間上限看陣列實作。",
                        "concrete_example": "陣列容量為 N=100 時，第 101 次 push 觸發 FullStackException。",
                        "common_mistakes": ["誤以為 FullStackException 屬於 Stack ADT 本身規範"],
                        "provenance": "ai_pedagogical_synthesis",
                        "source_unit_ids": ["U:m1:p1", "U:m1:p2"],
                    }
                ],
                "edges": [
                    {
                        "from": "ku-1",
                        "to": "ku-2",
                        "relation": "prerequisite",
                        "evidence": "ku-2 的陣列實作必須滿足 ku-1 定義的 Stack ADT 介面操作。",
                    }
                ],
            }
        self.stage_b_prompts.append(prompt)
        if "正在撰寫知識單元「堆疊核心定義與 ADT」" in prompt:
            return {
                "narrative_markdown": "## 堆疊核心定義與 ADT\n堆疊採 LIFO 原則 [第 1 頁]。",
                "key_points": ["堆疊採 LIFO 原則"],
                "concepts": [
                    {
                        "name": "Stack ADT",
                        "definition": "定義 push、pop、top 等後進先出操作契約的抽象資料型態。",
                        "core_principle": "僅允許在頂端插入與移除。",
                        "why_needed": "隱藏底層資料結構實作細節。",
                        "intuitive_explanation": "如同一疊盤子，最後放的最先拿。",
                        "applicable_conditions": "需要反轉順序或巢狀結構追蹤時。",
                        "when_to_use_or_recognize": "遇到括號配對、函式呼叫堆疊或復原功能時。",
                        "related_concept_ids": ["LIFO"],
                        "concrete_example": "瀏覽器上一頁紀錄。",
                        "importance": "high",
                        "provenance": "material_direct",
                        "source_unit_ids": ["U:m1:p1"],
                    }
                ],
                "formulas": [],
                "worked_examples": [],
                "misconceptions": [],
            }
        return {
            "narrative_markdown": "## 陣列實作與複雜度\n陣列實作每操作 O(1)，空間 O(n) [第 2 頁]。",
            "key_points": ["每個操作時間複雜度 O(1)"],
            "concepts": [
                {
                    "name": "陣列實作",
                    "definition": "使用固定大小陣列 S[0..N-1] 與索引 t 實作堆疊。",
                    "core_principle": "push 遞增 t、pop 遞減 t。",
                    "why_needed": "實作簡單且存取快速。",
                    "intuitive_explanation": "用固定格子依序往上疊。",
                    "applicable_conditions": "元素上限 N 事先已知時。",
                    "when_to_use_or_recognize": "記憶體固定且追求 O(1) 存取。",
                    "related_concept_ids": ["Stack ADT"],
                    "concrete_example": "初始 t=-1 代表空堆疊。",
                    "importance": "high",
                    "provenance": "material_direct",
                    "source_unit_ids": ["U:m1:p2"],
                }
            ],
            "formulas": [
                {
                    "name": "陣列堆疊操作時間複雜度",
                    "formula_latex": "O(1)",
                    "formula_plain": "O(1)",
                    "formula_status": "verified",
                    "variables": [{"symbol": "n", "meaning": "堆疊中元素個數"}],
                    "conditions": "陣列實作之 push/pop/top/size/isEmpty",
                    "when_to_use": "評估單次堆疊操作效率",
                    "calculation_steps": ["單次索引加減與陣列讀寫皆為常數時間"],
                    "common_mistakes": "誤以為陣列滿載自動擴充仍是嚴格最壞 O(1)",
                    "formula_type": "complexity_expression",
                    "provenance": "material_direct",
                    "source_unit_ids": ["U:m1:p2"],
                }
            ],
            "worked_examples": [],
            "misconceptions": [],
        }


class TestMKPUpstreamQualityFix(unittest.TestCase):
    """MKP 上游教材理解品質修正回歸測試"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.mkp_repo = JsonMaterialKnowledgeRepository(storage_dir=str(self.tmp_dir / "mkp"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_paragraph_reassembly_and_structural_boundaries(self):
        """測試 1: 軟換行完整重組中英文句子，且在子標題／複雜度／數值等式處精確切斷"""
        ds_lines = [
            "堆疊Stack",
            "Stack是最簡單也是最重要的",
            "一種資料結構，可儲存任意",
            "物件",
            "插入與刪除操作依循後進先",
            "出(last-in first-out, LIFO) 的",
            "原則",
            "堆疊的主要操作",
            "• object pop()：移除並傳回",
            "最後插入的元素",
            "輔助的堆疊操作：",
            "• object top()：傳回堆疊",
            "頂端的元素，但是不移",
            "除它",
        ]
        rebuilt = reassemble_slide_paragraphs(ds_lines, preserve_first_line=True)
        self.assertIn("Stack是最簡單也是最重要的一種資料結構，可儲存任意物件", rebuilt)
        self.assertIn("插入與刪除操作依循後進先出(last-in first-out, LIFO) 的原則", rebuilt)
        # 絕不把「輔助的堆疊操作：」誤併入 object pop()
        self.assertIn("• object pop()：移除並傳回最後插入的元素", rebuilt)
        self.assertIn("輔助的堆疊操作：", rebuilt)
        self.assertIn("• object top()：傳回堆疊頂端的元素，但是不移除它", rebuilt)

        # 複雜度結尾 O(1) 後方的「限制」子標與數值等式 = 360 後方的 n! 皆不應被黏併
        perf_lines = ["效能與限制", "• 執行每個操作的時間為 O(1)", "限制", "• 堆疊的最大容量必須預先定義好"]
        rebuilt_perf = reassemble_slide_paragraphs(perf_lines, preserve_first_line=True)
        self.assertIn("• 執行每個操作的時間為 O(1)", rebuilt_perf)
        self.assertFalse(any("O(1)" in x and "限制" in x for x in rebuilt_perf))

        perm_lines = [
            "排列(permutations)",
            "• 例如：有6個人，但是只有4個座位，請問總共會有多少種排",
            "列的方法？6!/(6-4)!=(6*5*4*3*2*1)/(2*1)=360",
            "n!",
        ]
        rebuilt_perm = reassemble_slide_paragraphs(perm_lines, preserve_first_line=True)
        self.assertIn("• 例如：有6個人，但是只有4個座位，請問總共會有多少種排列的方法？6!/(6-4)!=(6*5*4*3*2*1)/(2*1)=360", rebuilt_perm)
        self.assertFalse(any("360 n!" in x for x in rebuilt_perm))

        # 英文軟換行完整重組
        eng_lines = ["樣本空間", "The Sample Space is the collection of all", "possible events"]
        rebuilt_eng = reassemble_slide_paragraphs(eng_lines, preserve_first_line=True)
        self.assertIn("The Sample Space is the collection of all possible events", rebuilt_eng)

        # Wingdings 'w ' 子項目符號正規化
        self.assertIn("• order buy(stock, shares, price)", normalize_material_text("w order buy(stock, shares, price)"))

    def test_02_noise_concept_and_formula_inequality_separation(self):
        """測試 2: 雜訊概念過濾（程式輸出／列聯表／圖表碎片）與不等式公式 0 ≤ P(A) ≤ 1 正確分類"""
        self.assertTrue(is_noise_concept_term("泛型類別", "The output of the execution of this method is shown below: [height, 36]"))
        self.assertTrue(is_noise_concept_term("泛型類別", "[Student(ID: A5976, Name: Sue, Age: 19), 9.5]"))
        self.assertTrue(is_noise_concept_term("Contingency Tables", "Full Deck of 52 Cards Ace Not Ace Total Black 2 24 26 Red 2 24 26 Total 4 48 52"))
        self.assertTrue(is_noise_concept_term("決策樹", "no AC:"))
        self.assertTrue(is_noise_concept_term("Example", "Something"))
        self.assertTrue(is_noise_concept_term("Note", "Something"))

        # 0 ≤ P(A) ≤ 1 必須歸為公式，絕不可被誤拆成 symbol_def P(A) = 1 For any event A
        eq = classify_equation_candidate("0 ≤ P(A) ≤ 1 For any event A")
        self.assertEqual(eq["kind"], "formula")
        self.assertEqual(eq["formula"], "0 ≤ P(A) ≤ 1")

        ch_eq = classify_chapter_formula_candidate("0 ≤ P(A) ≤ 1 For any event A")
        self.assertEqual(ch_eq["kind"], "verified_formula")
        self.assertEqual(ch_eq["formula"], "0 ≤ P(A) ≤ 1")

        # 單側不等式亦不得誤判為 symbol_def
        ineq_only = classify_equation_candidate("P(A) ≤ 1 For any event A")
        self.assertNotEqual(ineq_only["kind"], "symbol_def")

    def test_03_worked_example_table_trace_html_filter_and_brackets(self):
        """測試 3: 操作追蹤表依序解析、HTML 原文不偽裝例題、未配對括號測試不誤判 [SYM?]"""
        src = [{"material_id": "m1", "material_title": "ds.pdf", "file_type": "pdf", "page": 3, "verified": True}]
        ex_trace = _structure_example_lines(
            title="堆疊運算的範例",
            lines=[
                "[頁內結構化表格]",
                "| 運算 | 輸出 | 堆疊內容 | 運算 | 輸出 | 堆疊內容 |",
                "| --- | --- | --- | --- | --- | --- |",
                "| push(5) | - | (5) | push(3) | - | (9,7,3) |",
                "| push(3) | - | (5,3) | pop() | 3 | (9,7) |",
                "| pop() | 3 | (5) | pop() | 9 | () |",
            ],
            sources=src,
            concept_hint="堆疊",
        )
        self.assertIsNotNone(ex_trace)
        self.assertEqual(ex_trace["answer_source"], "material_original")
        # 左欄優先、右欄接續，保持真實時序
        self.assertEqual(ex_trace["solution_steps"][0], "執行 push(5) → 輸出：-，狀態：(5)")
        self.assertEqual(ex_trace["solution_steps"][1], "執行 push(3) → 輸出：-，狀態：(5,3)")
        self.assertEqual(ex_trace["solution_steps"][2], "執行 pop() → 輸出：3，狀態：(5)")
        self.assertEqual(ex_trace["solution_steps"][-1], "執行 pop() → 輸出：9，狀態：()")

        # 原始 HTML 示範段落絕不可變成偽造解題步驟
        ex_html = _structure_example_lines(
            title="HTML標籤配對",
            lines=[
                "<body>",
                "<center>",
                "<h1> The Little Boat </h1>",
                "</center>",
                "<p> The storm tossed the little boat like a cheap sneaker. </p>",
                "</body>",
            ],
            sources=src,
            concept_hint="標籤配對",
        )
        self.assertIsNone(ex_html)

        # 刻意示範未配對括號（如 不正確：({[ ])}）絕不可誤觸 MathType [SYM?] 警告
        ex_bracket = _structure_example_lines(
            title="括號配對",
            lines=[
                "每個圓括號「(」和「)」、大括號「{」和「}」、或中括號「[」和「]」，都必須左右配成對。",
                "正確：( )(( )){([( )])}",
                "不正確：({[ ])}",
                "不正確：(",
            ],
            sources=src,
            concept_hint="括號配對",
        )
        self.assertIsNotNone(ex_bracket)
        self.assertNotIn("嵌入方程式", ex_bracket["final_answer"])

        # 問句與算式同行的例題正確切分題幹與解答
        ex_perm = _structure_example_lines(
            title="排列 — 範例",
            lines=["有6個人，但是只有4個座位，請問總共會有多少種排列的方法？6!/(6-4)! = (6*5*4*3*2*1)/(2*1) = 360"],
            sources=src,
            concept_hint="排列",
        )
        self.assertIsNotNone(ex_perm)
        self.assertEqual(ex_perm["problem_statement"], "有6個人，但是只有4個座位，請問總共會有多少種排列的方法？")
        self.assertEqual(ex_perm["answer_source"], "material_original")
        self.assertIn("360", ex_perm["final_answer"])

    def test_04_grounded_comparisons_no_invalid_array_vs_generic(self):
        """測試 4: 嚴禁無共同基礎之「使用陣列建立的堆疊 vs. 泛型型別」比較；正確建立有根據之比較"""
        src_a = [{"material_id": "m1", "material_title": "ds.pdf", "file_type": "pdf", "page": 4, "verified": True}]
        src_b = [{"material_id": "m1", "material_title": "ds.pdf", "file_type": "pdf", "page": 8, "verified": True}]
        src_c = [{"material_id": "m1", "material_title": "ds.pdf", "file_type": "pdf", "page": 12, "verified": True}]
        src_p = [{"material_id": "m1", "material_title": "ds.pdf", "file_type": "pdf", "page": 2, "verified": True}]
        concepts = [
            {"term": "抽象資料型態(ADT)", "definition": "抽象資料型態(ADT) 是資料結構的一種抽象化表示法", "sources": src_a},
            {"term": "使用陣列建立的堆疊", "definition": "使用固定大小陣列與索引 t 實作 Stack ADT，陣列滿時拋出 FullStackException", "sources": src_b},
            {"term": "泛型型別", "definition": "在編譯時期尚未定義的型別，在執行期間才會被完全指定。", "sources": src_c},
            {"term": "object pop()", "definition": "移除並傳回最後插入的元素", "sources": src_p},
            {"term": "object top()", "definition": "傳回堆疊頂端的元素，但是不移除它", "sources": src_p},
        ]
        comps = extract_concept_comparisons_local(concepts, [], [])
        pairs = {(c["concept_a"], c["concept_b"]) for c in comps}
        for a, b in pairs:
            self.assertFalse(
                ("泛型" in a and "陣列" in b) or ("陣列" in a and "泛型" in b),
                f"不應出現無共同比較基礎的配對：{a} vs. {b}",
            )
        self.assertTrue(any("ADT" in c["similar_concepts"] and "陣列" in c["similar_concepts"] for c in comps))
        self.assertTrue(any("pop" in c["similar_concepts"] and "top" in c["similar_concepts"] for c in comps))

    def test_05_cloud_ai_cross_page_context_and_table_preservation(self):
        """測試 5: 雲端 AI 模式完整傳遞 [頁內結構化表格]、全章藍圖、前序單元摘要與 Stage C 完整概念定義"""
        mock_llm = _CapturingMockLLMClient()
        mock_mats = [{"material_id": "m1", "original_filename": "stacks.pdf", "subject": "資料結構", "file_type": "pdf"}]
        mock_content = {
            "file_type": "pdf",
            "parser_version": "textbook-v2.0",
            "pages": [
                {
                    "page": 1,
                    "clean_text": "堆疊Stack\n後進先出 LIFO",
                    "text": "堆疊Stack\n後進先出 LIFO\n\n[頁內結構化表格]\n| 運算 | 輸出 | 堆疊內容 |\n| --- | --- | --- |\n| push(5) | - | (5) |",
                },
                {
                    "page": 2,
                    "clean_text": "使用陣列建立的堆疊\n每個操作 O(1)",
                    "text": "使用陣列建立的堆疊\n每個操作 O(1)",
                },
            ],
        }
        svc = MaterialKnowledgeService(
            repository=self.mkp_repo,
            llm_client=mock_llm,
            materials_loader=lambda: mock_mats,
            content_loader=lambda mid: mock_content,
        )
        pack = svc.get_or_build_pack(
            material_ids=["m1"],
            subject_name="資料結構",
            ai_source="platform",
            force_refresh=True,
        )["pack"]
        self.assertEqual(pack["generation"]["mode"], "cloud_ai")
        self.assertEqual(pack["cache_keys"]["prompt_version"], MKP_PROMPT_VERSION)
        val_errs = validate_material_knowledge_pack(pack)
        self.assertEqual(val_errs, [], f"MKP 驗證失敗：{val_errs}")

        # Stage A 必須真的收到 [頁內結構化表格]（不可被 clean_text 丟棄）
        self.assertEqual(len(mock_llm.stage_a_prompts), 1)
        self.assertIn("[頁內結構化表格]", mock_llm.stage_a_prompts[0])
        self.assertIn("| push(5) | - | (5) |", mock_llm.stage_a_prompts[0])

        # Stage B 第二單元必須收到全章知識藍圖脈絡與先前單元已建立概念（Stack ADT）
        self.assertEqual(len(mock_llm.stage_b_prompts), 2)
        self.assertIn("【全章知識藍圖脈絡】", mock_llm.stage_b_prompts[1])
        self.assertIn("ku-1 堆疊核心定義與 ADT → ku-2 陣列實作與複雜度", mock_llm.stage_b_prompts[1])
        self.assertIn("已建立概念：Stack ADT", mock_llm.stage_b_prompts[1])

        # Stage C 必須收到概念定義與公式（而非僅名稱列表），並保存 concrete_example 與 common_mistakes
        self.assertEqual(len(mock_llm.stage_c_prompts), 1)
        self.assertIn("定義 push、pop、top 等後進先出操作契約", mock_llm.stage_c_prompts[0])
        self.assertIn("陣列堆疊操作時間複雜度", mock_llm.stage_c_prompts[0])
        self.assertTrue(len(pack["comparisons"]) >= 1)
        self.assertIn("FullStackException", pack["comparisons"][0]["concrete_example"])
        self.assertTrue(len(pack["comparisons"][0]["common_mistakes"]) >= 1)

    def test_06_real_pdfs_end_to_end_local_quality_regression(self):
        """測試 6: 兩份真實回歸教材（機率2025 (3).pdf 與 Ch06-1_Stacks_堆疊.pdf）端對端品質驗收"""
        has_stat = bool(MaterialService.get_material_content(STAT_MATERIAL_ID))
        has_ds = bool(MaterialService.get_material_content(DS_MATERIAL_ID))
        if not (has_stat and has_ds):
            self.skipTest("工作區未包含兩份真實回歸測試 PDF 教材")

        with patch.dict(os.environ, {
            "STUDYFLOW_PLATFORM_PROVIDER": "",
            "STUDYFLOW_PLATFORM_MODEL": "",
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "OPENAI_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
        }):
            svc = MaterialKnowledgeService(repository=self.mkp_repo)

            # A. 統計學：機率2025 (3).pdf（65 頁）
            stat_pack = svc.get_or_build_pack(
                material_ids=[STAT_MATERIAL_ID],
                subject_name="統計學",
                force_refresh=True,
            )["pack"]
            self.assertEqual(validate_material_knowledge_pack(stat_pack), [])
            stat_unit_titles = [u["title"] for u in stat_pack["knowledge_units"]]
            self.assertNotIn("統計學", stat_unit_titles, "不應將開頭重要術語頁建成裸科目名單元")
            self.assertIn("統計獨立", stat_unit_titles)
            self.assertIn("乘法規則", stat_unit_titles)
            self.assertFalse(any(t.startswith("Counting Rules Are Often Useful") for t in stat_unit_titles))

            stat_concepts = {c["name"]: c["definition"] for c in stat_pack["concepts"]}
            self.assertIn("The Sample Space is the collection of all possible events", stat_concepts.get("樣本空間", ""))
            self.assertNotIn("決策樹", stat_concepts)
            self.assertNotIn("Contingency Tables", stat_concepts)

            stat_f_plains = [f["formula_plain"] for f in stat_pack["formulas"]]
            self.assertIn("0 ≤ P(A) ≤ 1", stat_f_plains)
            stat_sym_pairs = {(s["symbol"], s["meaning"]) for s in stat_pack.get("symbol_definitions") or []}
            self.assertFalse(any(sym == "P(A)" and "1 For any event" in mean for sym, mean in stat_sym_pairs))

            # 6 人 4 座位例題完整切分與解答 360
            perm_ex = next((e for e in stat_pack["worked_examples"] if "6個人" in e.get("problem_statement", "")), None)
            self.assertIsNotNone(perm_ex)
            self.assertEqual(perm_ex["solution_provenance"], "material_original")
            self.assertIn("360", perm_ex["final_answer"])

            # 條件機率 vs. 邊際機率正確配對
            stat_cmp_titles = [c["title"] for c in stat_pack["comparisons"]]
            self.assertTrue(any("條件機率" in t and "邊際機率" in t and "聯合與" not in t for t in stat_cmp_titles))

            # B. 資料結構：Ch06-1_Stacks_堆疊.pdf（24 頁）
            ds_pack = svc.get_or_build_pack(
                material_ids=[DS_MATERIAL_ID],
                subject_name="資料結構",
                force_refresh=True,
            )["pack"]
            self.assertEqual(validate_material_knowledge_pack(ds_pack), [])
            self.assertLessEqual(len(ds_pack["knowledge_units"]), 10)
            ds_concepts = {c["name"]: c["definition"] for c in ds_pack["concepts"]}
            self.assertIn("後進先出(last-in first-out, LIFO) 的原則", ds_concepts.get("堆疊Stack", ""))
            self.assertEqual(ds_concepts.get("object pop()"), "移除並傳回最後插入的元素")
            self.assertEqual(ds_concepts.get("泛型型別"), "在編譯時期尚未定義的型別，在執行期間才會被完全指定。")
            self.assertNotIn("堆疊", ds_concepts.get("boolean isEmpty()", ""))
            for cname, cdef in ds_concepts.items():
                self.assertNotIn("The output of the execution", cdef)
                self.assertNotIn("[height, 36]", cdef)
                self.assertNotIn("Student(ID:", cdef)

            # 複雜度公式具備區分名稱與語境，無「限制」黏連
            ds_f_names = [f["name"] for f in ds_pack["formulas"]]
            self.assertTrue(any("空間複雜度" in n for n in ds_f_names))
            self.assertTrue(any("時間複雜度" in n for n in ds_f_names))
            for f in ds_pack["formulas"]:
                self.assertNotIn("O(1) 限制", f.get("when_to_use", ""))

            # 堆疊操作追蹤範例具備時序步驟，且不含 HTML 偽例題或程式輸出偽例題
            trace_ex = next((e for e in ds_pack["worked_examples"] if "堆疊運算" in e.get("title", "")), None)
            self.assertIsNotNone(trace_ex)
            self.assertGreaterEqual(len(trace_ex["step_by_step_solution"]), 5)
            self.assertIn("push(5)", trace_ex["step_by_step_solution"][0])
            for ex in ds_pack["worked_examples"]:
                self.assertNotIn("The storm tossed", ex.get("problem_statement", "") + " ".join(ex.get("step_by_step_solution") or []))
                self.assertNotIn("[height, 36]", ex.get("problem_statement", ""))

            # 嚴禁「使用陣列建立的堆疊 vs. 泛型型別」無關比較
            for cmp in ds_pack["comparisons"]:
                self.assertFalse("陣列" in cmp["title"] and "泛型" in cmp["title"], f"不應出現無關比較：{cmp['title']}")

            # 投影至 StudyNote 保留來源頁碼
            projected = project_mkp_to_study_note_content(ds_pack)
            self.assertTrue(len(projected.get("core_concepts") or []) >= 6)
            self.assertTrue(all(c.get("sources") for c in projected.get("core_concepts") or []))


if __name__ == "__main__":
    unittest.main()
