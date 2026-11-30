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


if __name__ == "__main__":
    unittest.main()
