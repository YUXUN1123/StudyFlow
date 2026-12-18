# test_mapping_service.py
"""MappingService 驗證測試腳本

測試目標：
1. 常態分配與 Z 分數題目對應到 PDF 第 1 頁（常態分配章節）
2. 二項分配題目對應到 PDF 第 2 頁（二項分配章節）
3. 卜瓦松分配題目對應到 PDF 第 3 頁（卜瓦松分配章節）
4. 過度廣泛詞彙（如「統計」「機率」「資料」）不會觸發「高度相關」
5. 詞頻上限測試：同一關鍵字重複出現多次時，不會無限制累加分數
6. 跨科目隔離測試：統計學考題不會對應到「作業系統」教材
7. PDF 真實頁碼與 DOCX 結構定位驗證：PDF 保留頁碼，DOCX 使用段落/表格標籤，嚴禁偽造頁碼
8. 負向測試：教材中完全未提及的冷門概念應被判定為「未找到」
9. 多教材與多頁同時回傳：同一考點出現在多份教材或多頁時，能按相關度依序回傳
10. 冪等性測試：多次執行整份考卷對應不會在 mapping 檔案中產生重複考卷記錄
11. 真實 31 題對應測試：驗證與現有快取/考題整合
"""

import os
import sys
import json
import unittest

# 設定路徑
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.mapping_service import MappingService, STOP_WORDS


class TestMappingService(unittest.TestCase):
    def setUp(self):
        # 建立模擬測試教材 (PDF 與 DOCX)
        self.mock_materials = [
            {
                "material_id": "mat-stat-pdf-01",
                "original_filename": "統計學第四章_離散與連續機率分配.pdf",
                "title": "統計學第四章_離散與連續機率分配.pdf",
                "subject": "統計學(一)",
                "file_type": "pdf",
            },
            {
                "material_id": "mat-stat-docx-02",
                "original_filename": "統計學核心概念筆記.docx",
                "title": "統計學核心概念筆記.docx",
                "subject": "統計學",
                "file_type": "docx",
            },
            {
                "material_id": "mat-os-docx-03",
                "original_filename": "作業系統概論.docx",
                "title": "作業系統概論.docx",
                "subject": "作業系統",
                "file_type": "docx",
            }
        ]

        self.mock_contents = {
            "mat-stat-pdf-01": {
                "pages": [
                    {
                        "page": 1,
                        "char_count": 120,
                        "text": "Chapter 4 Continuous Distributions: Normal distribution is a bell-shaped curve. The standard normal distribution has mean 0 and variance 1. Z score is calculated as z = (x - mu) / sigma. 常態分配與標準常態分配應用廣泛。"
                    },
                    {
                        "page": 2,
                        "char_count": 130,
                        "text": "Chapter 4 Discrete Distributions: Binomial distribution models n independent trials with probability of success p. P(X=k) = C(n, k) * p^k * (1-p)^(n-k). 二項分配適用於成功次數之機率計算。"
                    },
                    {
                        "page": 3,
                        "char_count": 125,
                        "text": "Poisson distribution models the number of events occurring in a fixed interval of time or space. Mean lambda and variance lambda. 卜瓦松分配用於稀有事件機率。"
                    },
                    {
                        "page": 4,
                        "char_count": 80,
                        "text": "統計資料分析總論：統計學是一門收集、分析資料的科學。機率計算與資料統計在各種領域都十分重要。"
                    }
                ]
            },
            "mat-stat-docx-02": {
                "sections": [
                    {
                        "type": "heading",
                        "index": 0,
                        "style": "Heading 1",
                        "text": "第一節 中央極限定理與常態逼近"
                    },
                    {
                        "type": "paragraph",
                        "index": 1,
                        "style": "Normal",
                        "text": "當樣本數充分大時，樣本平均數之抽樣分配會近似常態分配 (Normal distribution)，並可透過 Z分數 (z score) 計算機率。"
                    },
                    {
                        "type": "table",
                        "index": 2,
                        "style": "Table Grid",
                        "text": "常態分配 Z 表 (Normal distribution z-score table)"
                    }
                ]
            },
            "mat-os-docx-03": {
                "sections": [
                    {
                        "type": "paragraph",
                        "index": 0,
                        "style": "Normal",
                        "text": "Operating Systems: Process scheduling, virtual memory, paging, normal execution of threads, and deadlock detection."
                    }
                ]
            }
        }

    def test_01_normal_distribution_matching(self):
        """測試 1: 常態分配與 Z 分數題目對應到 PDF 第 1 頁"""
        question = {
            "primary_topic": "常態分配",
            "secondary_topics": ["Z分數", "標準常態"],
            "formulas_used": ["z = (x - mu) / sigma"],
            "key_evidence": "normal distribution, z score",
        }
        matches = MappingService.match_question_to_materials(
            question,
            exam_subject="統計學",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents
        )
        self.assertTrue(len(matches) > 0, "應能找到常態分配之匹配教材")
        best = matches[0]
        self.assertEqual(best["material_id"], "mat-stat-pdf-01")
        self.assertEqual(best["page"], 1, "常態分配應對應到 PDF 第 1 頁")
        self.assertEqual(best["relevance"], "高度相關")
        self.assertIn("命中主要考點「常態分配」", "".join(best["match_reasons"]))

    def test_02_binomial_distribution_matching(self):
        """測試 2: 二項分配題目對應到 PDF 第 2 頁"""
        question = {
            "primary_topic": "二項分配",
            "secondary_topics": ["獨立試驗"],
            "formulas_used": ["P(X=k) = C(n, k) * p^k * (1-p)^(n-k)"],
            "key_evidence": "binomial distribution, n independent trials",
        }
        matches = MappingService.match_question_to_materials(
            question,
            exam_subject="統計學(一)",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents
        )
        self.assertTrue(len(matches) > 0)
        best = matches[0]
        self.assertEqual(best["material_id"], "mat-stat-pdf-01")
        self.assertEqual(best["page"], 2, "二項分配應對應到 PDF 第 2 頁")
        self.assertEqual(best["relevance"], "高度相關")

    def test_03_poisson_distribution_matching(self):
        """測試 3: 卜瓦松分配題目對應到 PDF 第 3 頁"""
        question = {
            "primary_topic": "卜瓦松分配",
            "secondary_topics": ["單位時間發生次數"],
            "formulas_used": ["P(X=x) = (lambda^x * e^-lambda) / x!"],
            "key_evidence": "poisson distribution, fixed interval",
        }
        matches = MappingService.match_question_to_materials(
            question,
            exam_subject="統計學",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents
        )
        self.assertTrue(len(matches) > 0)
        best = matches[0]
        self.assertEqual(best["material_id"], "mat-stat-pdf-01")
        self.assertEqual(best["page"], 3, "卜瓦松分配應對應到 PDF 第 3 頁")
        self.assertEqual(best["relevance"], "高度相關")

    def test_04_overbroad_terms_do_not_trigger_high_relevance(self):
        """測試 4: 過度廣泛詞彙（如「統計」「機率」「資料」）不會觸發高度相關"""
        question = {
            "primary_topic": "資料統計",
            "secondary_topics": ["機率分析", "資料計算"],
            "formulas_used": [],
            "key_evidence": "統計, 機率, 資料, 數據",
        }
        # 測試在純泛指頁面 (PDF 第 4 頁)
        matches = MappingService.match_question_to_materials(
            question,
            exam_subject="統計學",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents
        )
        # 不應有任何高度相關
        high_matches = [m for m in matches if m["relevance"] == "高度相關"]
        self.assertEqual(len(high_matches), 0, "過度廣泛詞彙絕對不可被判定為高度相關")

    def test_05_term_frequency_capping(self):
        """測試 5: 詞頻上限測試：同一關鍵字重複出現多次不會無限制累加分數"""
        question = {
            "primary_topic": "常態分配",
            "secondary_topics": [],
            "formulas_used": [],
            "key_evidence": "",
        }
        kw_info = MappingService.extract_search_keywords(question)
        repeated_text = "常態分配 " * 50  # 重複 50 次
        score, reasons, snippet = MappingService._score_text_content(repeated_text, kw_info)
        # 上限應為 5.0 + 0.5 = 5.5，絕不能超過 6.0
        self.assertLessEqual(score, 5.5, f"頻次上限封頂失敗，得分: {score}")

    def test_06_cross_subject_isolation(self):
        """測試 6: 跨科目隔離測試：統計學考題不會對應到作業系統教材"""
        question = {
            "primary_topic": "常態分配",
            "secondary_topics": ["行程管理"],
            "formulas_used": [],
            "key_evidence": "normal, execution, process",
        }
        matches = MappingService.match_question_to_materials(
            question,
            exam_subject="統計學",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents
        )
        matched_mat_ids = {m["material_id"] for m in matches}
        self.assertNotIn("mat-os-docx-03", matched_mat_ids, "跨科目隔離失敗：統計學考題匹配到了作業系統教材")

    def test_07_pdf_and_docx_location_integrity(self):
        """測試 7: PDF 真實頁碼與 DOCX 結構定位驗證"""
        question = {
            "primary_topic": "常態分配",
            "secondary_topics": ["Z分數"],
            "formulas_used": [],
            "key_evidence": "z score",
        }
        matches = MappingService.match_question_to_materials(
            question,
            exam_subject="統計學",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents
        )
        pdf_match = next((m for m in matches if m["file_type"] == "pdf"), None)
        docx_match = next((m for m in matches if m["file_type"] == "docx"), None)

        self.assertIsNotNone(pdf_match)
        self.assertIsNotNone(docx_match)

        # PDF 必須有真實頁碼
        self.assertIsInstance(pdf_match["page"], int)
        self.assertIn("第 1 頁", pdf_match["section_info"])

        # DOCX page 必須為 None，且有 section_index 與 location_type
        self.assertIsNone(docx_match["page"], "DOCX 嚴禁偽造頁碼")
        self.assertIn(docx_match["location_type"], ["paragraph", "table", "heading"])
        self.assertIsInstance(docx_match["section_index"], int)

    def test_08_negative_test_not_found(self):
        """測試 8: 負向測試：教材中完全未提及的冷門概念應為空匹配（未找到）"""
        question = {
            "primary_topic": "量子力學薛丁格波動方程",
            "secondary_topics": ["哈密頓量", "波函數坍縮"],
            "formulas_used": ["i h_bar d/dt psi = H psi"],
            "key_evidence": "wave function, quantum mechanics",
        }
        matches = MappingService.match_question_to_materials(
            question,
            exam_subject="統計學",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents
        )
        self.assertEqual(len(matches), 0, "教材中無提及之概念應被判定為未找到 (空列表)")

    def test_09_multi_material_and_multi_page_ordering(self):
        """測試 9: 多教材與多頁同時回傳並按分數排序"""
        question = {
            "primary_topic": "常態分配",
            "secondary_topics": ["Z分數"],
            "formulas_used": ["z = (x - mu) / sigma"],
            "key_evidence": "normal distribution, z score",
        }
        matches = MappingService.match_question_to_materials(
            question,
            exam_subject="統計學",
            materials_override=self.mock_materials,
            contents_override=self.mock_contents
        )
        # 應能同時回傳 PDF 考點 (Page 1) 與 DOCX 考點 (Paragraph 1 / Table 2)
        material_ids = [m["material_id"] for m in matches]
        self.assertIn("mat-stat-pdf-01", material_ids)
        self.assertIn("mat-stat-docx-02", material_ids)
        # 排序驗證：分數應為降冪或按優先級
        scores = [m["score"] for m in matches]
        for i in range(len(scores) - 1):
            if matches[i]["relevance"] == matches[i+1]["relevance"]:
                self.assertGreaterEqual(scores[i], scores[i+1], "同相關度下應依分數由高至低排列")

    def test_10_idempotency_of_exam_mappings(self):
        """測試 10: 冪等性測試：多次執行不會產生重複記錄"""
        test_exam_id = "test-exam-id-001"
        MappingService.map_exam_topics_to_materials(
            exam_id=test_exam_id,
            subject="統計學",
            teacher="測試教師"
        )
        # 再次執行
        MappingService.map_exam_topics_to_materials(
            exam_id=test_exam_id,
            subject="統計學",
            teacher="測試教師"
        )
        records = MappingService.get_all_mappings()
        matching_records = [r for r in records if r["exam_id"] == test_exam_id]
        self.assertEqual(len(matching_records), 1, "多次執行同一考卷對應應覆蓋更新，不得出現重複紀錄")

        # 清理測試紀錄
        records = [r for r in records if r["exam_id"] != test_exam_id]
        with open(MappingService.STORAGE_FILE, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    def test_11_formula_whitespace_and_formatting_normalization(self):
        """測試 11: 相同公式但空格與符號不同，應能正常比對成功"""
        # 教材文本：P(A and B) = P(A|B)P(B)
        material_text = "Multiplication rule: P(A and B) = P(A|B)P(B)."
        # 考題公式：含有不同空格與交集符號 P(A ∩ B) = P(A | B) * P(B)
        exam_formula = "P(A ∩ B) = P(A | B) * P(B)"
        matched, m_type = MappingService.match_formula_in_text(exam_formula, material_text)
        self.assertTrue(matched, "空格與交集符號差異之乘法法則公式應能成功匹配")

    def test_12_formula_different_variable_names_same_structure(self):
        """測試 12: 相同數學結構但情境變數不同（貝氏定理），應能結構化辨識成功"""
        # 教材文本（石油鑽井例題）：
        material_text = "Apply Bayes' Theorem: P(S|D) = P(D|S)P(S) / [P(D|S)P(S) + P(D|U)P(U)]"
        # 考題公式（金礦調查例題）：
        exam_formula = "P(Gold | Survey) = [ P(Survey | Gold) * P(Gold) ] / P(Survey)"
        matched, m_type = MappingService.match_formula_in_text(exam_formula, material_text)
        self.assertTrue(matched, "金礦情境之貝氏定理應能結構化辨識出教材之貝氏定理")
        self.assertEqual(m_type, "bayes_theorem")

    def test_13_bayes_vs_conditional_probability_no_confusion(self):
        """測試 13: 貝氏定理與一般條件機率不能混淆"""
        # 一般條件機率定義文本
        cond_text = "Conditional probability definition: P(A|B) = P(A and B) / P(B)"
        # 貝氏定理公式
        bayes_formula = "P(Disease^c | Positive) = [ P(Pos | Dis^c) * P(Dis^c) ] / P(Pos)"
        
        # 檢查型態辨識
        self.assertEqual(MappingService.identify_formula_type(bayes_formula), "bayes_theorem")
        self.assertEqual(MappingService.identify_formula_type("P(A|B) = P(A and B) / P(B)"), "conditional_probability")
        
        # 貝氏定理公式不應在僅有一般條件機率定義的文字中被誤認為貝氏定理公式
        matched, m_type = MappingService.match_formula_in_text(bayes_formula, cond_text)
        self.assertFalse(matched, "一般條件機率文字不能被誤判為貝氏定理公式")

    def test_14_conditional_probability_direction_sensitivity(self):
        """測試 14: 條件機率方向不能顛倒，P(A|B) 與 P(B|A) 不應直接視為相同"""
        # 專門定義 P(B|A) 的文本
        p_b_given_a_text = "P(B | A) = P(A and B) / P(A) is probability of B given that A has occurred."
        # 要求 P(A|B) 的特定公式
        p_a_given_b_formula = "P(A | B) = P(A and B) / P(B)"
        
        # 正規化直接匹配應不成立
        norm_formula = MappingService.normalize_math_text(p_a_given_b_formula)
        norm_text = MappingService.normalize_math_text(p_b_given_a_text)
        self.assertNotIn(norm_formula, norm_text, "P(A|B) 不可在字串正規化上直接等同 P(B|A)")

    def test_15_complement_formula_not_confused_with_intersection(self):
        """測試 15: 補集公式不能與一般交集/乘法公式混淆"""
        comp_formula = "P(Not Defective | New) = 1 - P(Defective | New)"
        mul_text = "Multiplication rule: P(A and B) = P(A|B)P(B)"
        
        self.assertEqual(MappingService.identify_formula_type(comp_formula), "complement_probability")
        matched, m_type = MappingService.match_formula_in_text(comp_formula, mul_text)
        self.assertFalse(matched, "補集公式絕不能匹配到一般乘法法則文字")

    def test_16_unrecognized_incomplete_formula_retained_as_unrecognized(self):
        """測試 16: 無法判斷或結構不完整的公式應保留未確認 (unrecognized)，不強行配對"""
        incomplete_formula_1 = "P = Q"
        incomplete_formula_2 = "P(A) + P(B)"
        incomplete_formula_3 = "X / Y"
        
        self.assertEqual(MappingService.identify_formula_type(incomplete_formula_1), "unrecognized")
        self.assertEqual(MappingService.identify_formula_type(incomplete_formula_2), "unrecognized")
        self.assertEqual(MappingService.identify_formula_type(incomplete_formula_3), "unrecognized")
        
        dummy_text = "There is a table where P = Q and X / Y is calculated."
        matched, m_type = MappingService.match_formula_in_text(incomplete_formula_1, dummy_text)
        self.assertFalse(matched, "結構不完整之無效公式不能被結構化匹配")

    def test_17_multiplication_symbol_preserved(self):
        """測試 17: x * y 不等於 xy"""
        self.assertNotEqual(
            MappingService.normalize_math_text("x * y"),
            MappingService.normalize_math_text("xy"),
            "乘法符號不可直接刪除，x * y 必須與 xy 區分"
        )
        self.assertEqual(
            MappingService.normalize_math_text("x × y"),
            MappingService.normalize_math_text("x · y"),
            "不同乘法符號應統一為 *"
        )

    def test_18_intersection_symbol_not_confused_with_and(self):
        """測試 18: P(and) 不等於 P(∩)"""
        self.assertNotEqual(
            MappingService.normalize_math_text("P(and) = 0.5"),
            MappingService.normalize_math_text("P(∩) = 0.5"),
            "交集符號不可轉換為 and，以免與英文單字混淆"
        )

    def test_19_case_sensitive_math_variables(self):
        """測試 19: 保留大小寫敏感的數學變數（N != n, K != k）"""
        f_upper = "P(X = k) = [ C(K, k) * C(N - K, n - k) ] / C(N, n)"
        f_lower = "P(X = k) = [ C(k, k) * C(n - k, n - k) ] / C(n, n)"
        self.assertNotEqual(
            MappingService.normalize_math_text(f_upper),
            MappingService.normalize_math_text(f_lower),
            "超幾何分配母體參數 N, K 與樣本參數 n, k 必須保留大小寫區別"
        )

    def test_20_expected_value_not_matched_with_variance(self):
        """測試 20: 期望值公式不應與變異數公式互相配對"""
        exp_formula = "E(X) = Σ x * P(X=x)"
        var_text = "Variance formula: Var(X) = E(X^2) - (E(X))^2"
        self.assertEqual(MappingService.identify_formula_type(exp_formula), "expected_value")
        self.assertEqual(MappingService.identify_formula_type(var_text), "variance")
        matched, _ = MappingService.match_formula_in_text(exp_formula, var_text)
        self.assertFalse(matched, "期望值公式不應與變異數公式互相配對")

    def test_21_variance_not_matched_with_covariance(self):
        """測試 21: 變異數公式不應與共變異數公式互相配對"""
        var_formula = "Var(X) = E(X^2) - (E(X))^2"
        cov_text = "Covariance formula: Cov(X, Y) = Σ [ P(s) * (X_s - E(X)) * (Y_s - E(Y)) ]"
        self.assertEqual(MappingService.identify_formula_type(var_formula), "variance")
        self.assertEqual(MappingService.identify_formula_type(cov_text), "covariance")
        matched, _ = MappingService.match_formula_in_text(var_formula, cov_text)
        self.assertFalse(matched, "變異數公式不應與共變異數公式互相配對")

    def test_22_page_content_classification_all_five_types(self):
        """測試 22: 五種頁面內容類型都能正確分類，且無法確定時預設為 keyword_mention"""
        self.assertEqual(
            MappingService.classify_page_content("重要術語：互斥事件 (Mutually exclusive events) 是不會同時發生的事件。")[0],
            "core_concept"
        )
        self.assertEqual(
            MappingService.classify_page_content("條件機率公式：P(A | B) = P(A and B) / P(B)")[0],
            "formula_explanation"
        )
        self.assertEqual(
            MappingService.classify_page_content("貝氏定理的例子：Apply Bayes' Theorem: P(S|D) = (.6)(.4)/.36 = .667")[0],
            "worked_example"
        )
        self.assertEqual(
            MappingService.classify_page_content("練習：Which of the following is true? a) A b) B c) C d) D")[0],
            "exercise"
        )
        self.assertEqual(
            MappingService.classify_page_content("這是一段沒有特定教學結構的一般文字。")[0],
            "keyword_mention"
        )
        self.assertEqual(
            MappingService.classify_page_content("")[0],
            "keyword_mention"
        )

    def test_23_ranking_core_and_formula_above_exercise_and_keyword(self):
        """測試 23: 同分時核心概念與公式講解優先於練習題與僅提及關鍵字；不同分數仍以分數優先"""
        mats = [
            {"material_id": "m1", "title": "test.pdf", "subject": "統計學", "file_type": "pdf"},
            {"material_id": "m2", "title": "notes.docx", "subject": "統計學", "file_type": "docx"},
        ]
        contents = {
            "m1": {
                "pages": [
                    {"page": 1, "text": "練習：What is the conditional probability? a) 0.1 b) 0.2"},  # exercise, 5.0
                    {"page": 2, "text": "條件機率一般提及。"},  # keyword_mention, 5.0
                    {"page": 3, "text": "條件機率公式：P(A | B) = P(A and B) / P(B)"},  # formula_explanation, 5.0
                ]
            },
            "m2": {
                "sections": [
                    {"type": "paragraph", "index": 0, "style": "Normal", "text": "定義：條件機率 (Conditional probability) 的核心概念。"}
                ]
            }
        }
        q = {"primary_topic": "條件機率", "secondary_topics": [], "formulas_used": [], "key_evidence": ""}
        matches = MappingService.match_question_to_materials(q, "統計學", materials_override=mats, contents_override=contents)
        self.assertEqual(len(matches), 4)
        # 前兩名應為 formula_explanation (PDF p.3) 與 core_concept (DOCX idx 0)，且皆在 exercise (p.1) 與 keyword_mention (p.2) 之前
        top_types = [m["content_type"] for m in matches[:2]]
        self.assertIn("formula_explanation", top_types)
        self.assertIn("core_concept", top_types)
        self.assertEqual(matches[2]["content_type"], "exercise")
        self.assertEqual(matches[3]["content_type"], "keyword_mention")
        # 確認 PDF 頁碼與 DOCX 區塊位置正確
        docx_m = next(m for m in matches if m["file_type"] == "docx")
        self.assertIsNone(docx_m["page"])
        self.assertEqual(docx_m["section_index"], 0)

    def test_24_secondary_topic_bilingual_synonyms(self):
        """測試 24: 次要知識點中英文同義詞可成功對應，且保留原本計分規則"""
        q = {
            "primary_topic": "條件機率",
            "secondary_topics": ["聯合機率", "全機率定理"],
            "formulas_used": [],
            "key_evidence": "",
        }
        kw = MappingService.extract_search_keywords(q)
        text = "Conditional probability uses joint probability and law of total probability."
        score, reasons, _ = MappingService._score_text_content(text, kw)
        # 主要考點 +5.0，兩個次要考點各 +2.0 = 9.0
        self.assertEqual(score, 9.0)
        self.assertTrue(any("聯合機率" in r for r in reasons))
        self.assertTrue(any("全機率定理" in r for r in reasons))

    def test_25_total_probability_not_confused_with_bayes(self):
        """測試 25: 全機率定理不會被錯認成貝氏定理"""
        q = {
            "primary_topic": "全機率定理",
            "secondary_topics": [],
            "formulas_used": [],
            "key_evidence": "",
        }
        kw = MappingService.extract_search_keywords(q)
        self.assertEqual(kw["primary_canonical"], "全機率定理")
        bayes_only_text = "Bayes' theorem is used for posterior probability."
        score, _, _ = MappingService._score_text_content(bayes_only_text, kw)
        self.assertEqual(score, 0.0, "全機率定理不應匹配到僅有貝氏定理的文字")

    def test_26_mutually_exclusive_not_confused_with_independent(self):
        """測試 26: 互斥事件不會被錯認成獨立事件"""
        q = {
            "primary_topic": "互斥事件",
            "secondary_topics": [],
            "formulas_used": [],
            "key_evidence": "",
        }
        kw = MappingService.extract_search_keywords(q)
        indep_text = "Two events are independent events when P(A|B) = P(A)."
        score, _, _ = MappingService._score_text_content(indep_text, kw)
        self.assertEqual(score, 0.0, "互斥事件與獨立事件是不同概念，不可互相匹配")

    def test_27_intersection_union_and_broad_words_guard(self):
        """測試 27: 事件交集與聯集能正確辨識，且一般單字不會單獨造成高相關"""
        q_int = {"primary_topic": "事件交集", "secondary_topics": ["事件聯集"], "formulas_used": [], "key_evidence": ""}
        kw = MappingService.extract_search_keywords(q_int)
        score, _, _ = MappingService._score_text_content("The intersection and union of sets.", kw)
        self.assertEqual(score, 7.0)

        # 一般單字 probability, event 不應觸發高相關
        q_broad = {"primary_topic": "probability", "secondary_topics": ["event"], "formulas_used": [], "key_evidence": ""}
        kw_broad = MappingService.extract_search_keywords(q_broad)
        score_broad, _, _ = MappingService._score_text_content("probability event", kw_broad)
        self.assertLess(score_broad, 6.5, "一般單字不可單獨觸發高相關")

    def test_28_bilingual_splitting_and_explanatory_guard(self):
        """測試 28: 通用雙語名稱拆解 (/, (), （）) 且不將長篇補充說明當成同義詞"""
        self.assertEqual(
            MappingService._split_bilingual_terms("Stack / 堆疊"),
            ["Stack / 堆疊", "Stack", "堆疊"]
        )
        self.assertEqual(
            MappingService._split_bilingual_terms("Binary Search Tree（二元搜尋樹）"),
            ["Binary Search Tree（二元搜尋樹）", "Binary Search Tree", "二元搜尋樹"]
        )
        self.assertEqual(
            MappingService._split_bilingual_terms("Primary Key（主鍵）"),
            ["Primary Key（主鍵）", "Primary Key", "主鍵"]
        )
        # 補充說明不應被當成獨立同義詞
        terms = MappingService._split_bilingual_terms("Stack（後進先出資料結構）")
        self.assertNotIn("後進先出資料結構", terms)
        self.assertIn("Stack", terms)

    def test_29_short_english_acronym_word_boundary(self):
        """測試 29: 短英文縮寫 (SQL, CRUD, AVL, BFS, DFS, AI, OS) 使用單字邊界比對"""
        self.assertTrue(MappingService._term_in_text("SQL", "using sql database")[0])
        self.assertTrue(MappingService._term_in_text("AVL", "avl tree rotation")[0])
        self.assertTrue(MappingService._term_in_text("CRUD", "basic crud operations")[0])
        self.assertTrue(MappingService._term_in_text("BFS", "bfs and dfs traversal")[0])
        # 不可誤中其他單字內部
        self.assertFalse(MappingService._term_in_text("AI", "this string contains main detail")[0])
        self.assertFalse(MappingService._term_in_text("OS", "the cost of the host system")[0])

    def test_30_cross_subject_ds_and_db_matching(self):
        """測試 30: 資料結構、資料庫、統計學跨科目雙語對應與概念隔離"""
        mats = [
            {"material_id": "ds", "title": "DS.pdf", "subject": "資料結構", "file_type": "pdf"},
            {"material_id": "db", "title": "DB.pdf", "subject": "資料庫", "file_type": "pdf"},
        ]
        contents = {
            "ds": {
                "pages": [
                    {"page": 1, "text": "Stack is a LIFO structure. Queue is FIFO."},
                    {"page": 2, "text": "Binary Search Tree and AVL Tree and Hash Table."},
                ]
            },
            "db": {
                "pages": [
                    {"page": 1, "text": "SQL database supports CRUD operations."},
                    {"page": 2, "text": "Primary Key uniquely identifies rows; Foreign Key references another table; Normalization."},
                ]
            },
        }
        # 資料結構：Stack / 堆疊 + 次要 Queue / 佇列 -> 命中 DS p.1，不誤中 DB
        q_ds = {"primary_topic": "Stack / 堆疊", "secondary_topics": ["Queue / 佇列"], "formulas_used": [], "key_evidence": ""}
        m_ds = MappingService.match_question_to_materials(q_ds, "資料結構", materials_override=mats, contents_override=contents)
        self.assertEqual(len(m_ds), 1)
        self.assertEqual(m_ds[0]["material_id"], "ds")
        self.assertEqual(m_ds[0]["page"], 1)
        self.assertEqual(m_ds[0]["relevance"], "高度相關")

        # 資料庫：Primary Key / 主鍵 + Foreign Key / 外鍵 + Normalization / 正規化 -> 命中 DB p.2
        q_db = {"primary_topic": "Primary Key / 主鍵", "secondary_topics": ["Foreign Key / 外鍵", "Normalization / 正規化"], "formulas_used": [], "key_evidence": ""}
        m_db = MappingService.match_question_to_materials(q_db, "資料庫", materials_override=mats, contents_override=contents)
        self.assertEqual(len(m_db), 1)
        self.assertEqual(m_db[0]["material_id"], "db")
        self.assertEqual(m_db[0]["page"], 2)
        self.assertEqual(m_db[0]["relevance"], "高度相關")

    def test_31_footer_noise_and_title_only_page_filtered(self):
        """測試 31: 頁尾章節名稱與純封面頁不會單獨造成命中，且泛型頁不會因頁尾誤配"""
        mats = [{"material_id": "ds_f", "title": "Stack.pdf", "subject": "資料結構", "file_type": "pdf"}]
        contents = {
            "ds_f": {
                "pages": [
                    {"page": 1, "text": "--- [第 1 頁 / 共 24 頁] ---\n【考題內容】\n堆疊\n                   堆疊                                    1"},
                    {"page": 12, "text": "--- [第 12 頁 / 共 24 頁] ---\n【考題內容】\n泛型型別（Generic Type）\n泛型型別：在編譯時期尚未定義的型別。\n                     堆疊                                   12"},
                    {"page": 2, "text": "--- [第 2 頁 / 共 24 頁] ---\n【考題內容】\n堆疊Stack\nStack是最簡單也是最重要的一種資料結構。\n                     堆疊                                    2"},
                ]
            }
        }
        q = {"primary_topic": "Stack / 堆疊", "secondary_topics": [], "formulas_used": [], "key_evidence": ""}
        matches = MappingService.match_question_to_materials(q, "資料結構", materials_override=mats, contents_override=contents)
        self.assertEqual(len(matches), 1, "僅第 2 頁應命中，第 1 頁封面與第 12 頁泛型頁不應因頁尾命中")
        self.assertEqual(matches[0]["page"], 2)
        self.assertEqual(matches[0]["content_type"], "core_concept")

    def test_32_cache_subject_compatibility_and_v1_v2_priority(self):
        """測試 32: 統計學(一) 可相容命中統計 v2 快取，且 v1 舊快取不會覆蓋 v2"""
        mock_cache = {
            "統計學(一)_皮世明_113_期中_31": {"classified_questions": [{"primary_topic": "舊版v1"}]},
            "統計_皮世明_113_期中_31_v2": {"classified_questions": [{"primary_topic": "新版v2", "exam_filename": "midterm.pdf"}]},
        }
        qs = MappingService._resolve_exam_classified_questions(
            exam_id="exam-123",
            real_subject="統計學(一)",
            real_teacher="皮世明",
            target_filename="midterm.pdf",
            cache_override=mock_cache,
        )
        self.assertEqual(len(qs), 1)
        self.assertEqual(qs[0]["primary_topic"], "新版v2")

    def test_33_cache_exam_id_isolation_prevents_collision(self):
        """測試 33: 同教師、年度、題數但不同 exam_id/檔名之考卷不可共用錯誤快取"""
        mock_cache = {
            "exam-A_統計_皮世明_v2": {"exam_id": "exam-A", "classified_questions": [{"primary_topic": "考卷A", "exam_filename": "examA.pdf"}]},
            "統計_皮世明_113_期中_31_v2": {"classified_questions": [{"primary_topic": "考卷A", "exam_filename": "examA.pdf"}]},
        }
        # 查詢 exam-B (不同 exam_id 且不同檔名) 不應命中 exam-A 的快取
        qs_b = MappingService._resolve_exam_classified_questions(
            exam_id="exam-B",
            real_subject="統計學(一)",
            real_teacher="皮世明",
            target_filename="examB.pdf",
            cache_override=mock_cache,
        )
        self.assertEqual(qs_b, [], "不同 exam_id 與檔名之考卷不可錯誤命中其他考卷快取")

    def test_34_v3_cache_priority_over_v2_and_v1(self):
        """測試 34: v3 快取優先於 v2 與 v1"""
        mock_cache = {
            "統計_皮世明_113_期中_31": {"classified_questions": [{"primary_topic": "舊版v1", "exam_filename": "midterm.pdf"}]},
            "統計_皮世明_113_期中_31_v2": {"classified_questions": [{"primary_topic": "舊版v2", "exam_filename": "midterm.pdf"}]},
            "統計_皮世明_113_期中_31_v3": {"classified_questions": [{"primary_topic": "新版v3", "exam_filename": "midterm.pdf"}]},
        }
        qs = MappingService._resolve_exam_classified_questions(
            exam_id="exam-123",
            real_subject="統計學(一)",
            real_teacher="皮世明",
            target_filename="midterm.pdf",
            cache_override=mock_cache,
        )
        self.assertEqual(len(qs), 1)
        self.assertEqual(qs[0]["primary_topic"], "新版v3")

    def test_35_no_duplicate_scoring_between_primary_and_secondary_canonical(self):
        """測試 35: 主要考點與次要考點屬於相同 canonical concept 時，不可重複計分"""
        q = {
            "primary_topic": "條件機率逆推補事件交集 (Joint Probability via Conditional & Complement)",
            "secondary_topics": ["條件機率乘法法則 (Conditional Multiplication)", "補事件機率 (Complement Rule)"],
            "formulas_used": [],
            "key_evidence": "",
        }
        kw = MappingService.extract_search_keywords(q)
        # 僅出現一次 conditional probability 的頁面，應只得 5.0 分 (部分相關)，不可得 7.0 分
        score_single, reasons, _ = MappingService._score_text_content("d) Conditional probability", kw)
        self.assertEqual(score_single, 5.0)
        self.assertEqual(len(reasons), 1)

        # 若同時出現不同 canonical concept (補事件)，則可正常累加至 7.0 分
        score_both, reasons_both, _ = MappingService._score_text_content("Conditional probability and complement rule", kw)
        self.assertEqual(score_both, 7.0)
        self.assertEqual(len(reasons_both), 2)

    def test_36_content_quality_relevance_upgrade(self):
        """測試 36: 方案 B 內容品質判斷 - 高品質教學頁 (5.0分+主要考點) 升級為高度相關，練習題與關鍵字頁維持部分相關"""
        self.assertEqual(MappingService._determine_relevance(5.0, "high", ["命中主要考點「條件機率」"]), "高度相關")
        self.assertEqual(MappingService._determine_relevance(5.0, "medium", ["命中主要考點「條件機率」"]), "部分相關")
        self.assertEqual(MappingService._determine_relevance(5.0, "low", ["命中主要考點「條件機率」"]), "部分相關")
        # 若未命中主要考點，即使 content_quality 為 high 也不升級
        self.assertEqual(MappingService._determine_relevance(5.0, "high", ["命中公式「...」(+3.5分)", "命中關鍵證據「...」(+1.5分)"]), "部分相關")

    def test_37_cd_abbreviation_and_chapter_summary_classification(self):
        """測試 37: (CD) 不可誤判為選擇題選項 d)，且 Chapter Summary 頁應歸類為 keyword_mention"""
        p36_like = "--- [第 36 頁 / 共 65 頁] ---\n【考題內容】\n條件機率的例子\nOf the cars on a used car lot, 70% have air conditioning (AC) and 40% have a CD player (CD). What is the probability..."
        self.assertEqual(MappingService.classify_page_content(p36_like)[0], "worked_example")

        p65_like = "--- [第 65 頁 / 共 65 頁] ---\n【考題內容】\nChapter Summary\nIn this chapter we covered:\nUsing conditional probability.\nUsing Bayes' theorem."
        self.assertEqual(MappingService.classify_page_content(p65_like)[0], "keyword_mention")


if __name__ == "__main__":
    unittest.main()
