# test_qa_retrieval_b1.py
"""StudyFlow Phase B — Step B1：AI 問題理解與教材檢索品質升級測試

涵蓋 12 項核心驗證場景（全程離線／Mock LLM，嚴禁呼叫真實雲端 API，不碰正式 data/）：
1. Stack 與 tech stack 的語意與檢索消歧義。
2. 一般機率教材檢索（有教材正確檢索定義頁、無教材平滑 fallback）。
3. 科目相同但單元不同（不可因同科或寬泛詞誤引無關單元）。
4. 不同科目出現相同關鍵字（Public/Private Key vs Primary/Foreign Key、Decision Tree vs Binary Tree、Normal Form vs Normal Distribution）。
5. 問題包含多個子問題（拆解、Prompt 要求逐一回答、遺漏偵測）。
6. 使用者追問前一輪問題（繼承前輪主題、檢索對應教材）。
7. 教材有完整答案（高度相關、保留 PDF 頁碼與 DOCX 段落）。
8. 教材只有部分答案（部分相關、明確指出缺漏概念且不硬塞無關頁）。
9. 教材完全沒有答案（不編造分類，無法推斷時標示「未知」，平滑 fallback）。
10. 不相關教材不得成為引用來源，且模型捏造頁碼會被驗證攔截提醒。
11. Workspace 與科目隔離維持嚴格不破口。
12. hybrid_tutor / material_only / free_tutor 三種模式與 fallback 無退化。
"""

import os
import unittest
from unittest.mock import patch

from src.data.qa_service import QAService


class TestQARetrievalPhaseB1(unittest.TestCase):
    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Phase B1 測試嚴禁呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.materials = [
            {
                "material_id": "mat-stat-prob",
                "title": "機率2025.pdf",
                "original_filename": "機率2025.pdf",
                "subject": "統計學",
                "chapter": "第四章 機率",
                "file_type": "pdf",
            },
            {
                "material_id": "mat-stat-docx",
                "title": "統計補充講義.docx",
                "original_filename": "統計補充講義.docx",
                "subject": "統計學",
                "chapter": "期望值",
                "file_type": "docx",
            },
            {
                "material_id": "mat-ds-stack",
                "title": "Ch06-1_Stacks_堆疊.pdf",
                "original_filename": "Ch06-1_Stacks_堆疊.pdf",
                "subject": "資料結構",
                "chapter": "第六章 堆疊",
                "file_type": "pdf",
            },
            {
                "material_id": "mat-ds-tree",
                "title": "Ch08_BinaryTree.pdf",
                "original_filename": "Ch08_BinaryTree.pdf",
                "subject": "資料結構",
                "chapter": "第八章 二元樹",
                "file_type": "pdf",
            },
            {
                "material_id": "mat-web-stack",
                "title": "Web_Architecture_TechStack.pdf",
                "original_filename": "Web_Architecture_TechStack.pdf",
                "subject": "網頁程式設計",
                "chapter": "第一章 系統架構與技術堆疊",
                "file_type": "pdf",
            },
            {
                "material_id": "mat-db-keys",
                "title": "DB_Keys_And_Normalization.pdf",
                "original_filename": "DB_Keys_And_Normalization.pdf",
                "subject": "資料庫",
                "chapter": "關聯式鍵值與正規化",
                "file_type": "pdf",
            },
            {
                "material_id": "mat-sec-crypto",
                "title": "Crypto_PublicKey.pdf",
                "original_filename": "Crypto_PublicKey.pdf",
                "subject": "資訊安全",
                "chapter": "非對稱加密與金鑰",
                "file_type": "pdf",
            },
            {
                "material_id": "mat-ml-dtree",
                "title": "ML_DecisionTree.pdf",
                "original_filename": "ML_DecisionTree.pdf",
                "subject": "機器學習",
                "chapter": "決策樹分類",
                "file_type": "pdf",
            },
        ]

        self.contents = {
            "mat-stat-prob": {
                "pages": [
                    {
                        "page": 2,
                        "text": (
                            "--- [第 2 頁 / 共 65 頁] ---\n"
                            "重要術語\n"
                            "機率(Probability) – 不確定事件發生的機會 (always between 0 and 1)\n"
                            "丟一個公正的骰子，大於 4 點的機率為 2/6。"
                        ),
                    },
                    {
                        "page": 3,
                        "text": (
                            "--- [第 3 頁 / 共 65 頁] ---\n"
                            "機率的評估\n"
                            "There are three approaches to assessing the probability of an uncertain event:\n"
                            "1. 先驗古典機率(a priori probability) 2. 經驗機率 3. 主觀機率"
                        ),
                    },
                    {
                        "page": 34,
                        "text": (
                            "--- [第 34 頁 / 共 65 頁] ---\n"
                            "條件機率(在B事件已經發生的情況下又發生A事件的機率)\n"
                            "A conditional probability is P(A|B) = P(A and B)/P(B)."
                        ),
                    },
                    {
                        "page": 47,
                        "text": (
                            "--- [第 47 頁 / 共 65 頁] ---\n"
                            "貝氏定理(Bayes' Theorem)\n"
                            "P(B|A) = P(A|B)P(B) / P(A)."
                        ),
                    },
                ]
            },
            "mat-stat-docx": {
                "sections": [
                    {"type": "heading", "index": 0, "text": "第一章 期望值"},
                    {
                        "type": "paragraph",
                        "index": 1,
                        "text": "期望值 (Expected Value) 定義為隨機變數所有可能值以其機率加權的長期平均值。",
                    },
                ]
            },
            "mat-ds-stack": {
                "pages": [
                    {
                        "page": 2,
                        "text": (
                            "--- [第 2 頁 / 共 24 頁] ---\n"
                            "堆疊 Stack 是最簡單也是最重要的一種資料結構，插入與刪除操作依循後進先出 (LIFO, last-in first-out)。\n"
                            "主要操作包含 push() 與 pop()，以及輔助操作 top()。"
                        ),
                    },
                    {
                        "page": 5,
                        "text": (
                            "--- [第 5 頁 / 共 24 頁] ---\n"
                            "Stack ADT 的 Java 介面定義與 EmptyStackException 處理。"
                        ),
                    },
                ]
            },
            "mat-ds-tree": {
                "pages": [
                    {
                        "page": 10,
                        "text": (
                            "--- [第 10 頁 / 共 30 頁] ---\n"
                            "二元搜尋樹 (Binary Search Tree, BST) 是一種樹狀資料結構，左子樹皆小於根節點，中序走訪 (inorder) 可得排序結果。"
                        ),
                    }
                ]
            },
            "mat-web-stack": {
                "pages": [
                    {
                        "page": 4,
                        "text": (
                            "--- [第 4 頁 / 共 20 頁] ---\n"
                            "什麼是 Tech Stack（技術堆疊）？\n"
                            "Tech Stack 指開發與維運一個軟體專案所使用的完整技術組合，包含前端框架、後端語言、資料庫與部署工具。"
                        ),
                    }
                ]
            },
            "mat-db-keys": {
                "pages": [
                    {
                        "page": 8,
                        "text": (
                            "--- [第 8 頁 / 共 25 頁] ---\n"
                            "主鍵 (Primary Key) 用於唯一識別資料表中的每一筆紀錄，不可重複且不可為 NULL。"
                        ),
                    },
                    {
                        "page": 14,
                        "text": (
                            "--- [第 14 頁 / 共 25 頁] ---\n"
                            "資料庫正規化（Normalization，包含 1NF、2NF、3NF）透過消除重複與功能相依異常來提升關聯式資料庫一致性。"
                        ),
                    },
                ]
            },
            "mat-sec-crypto": {
                "pages": [
                    {
                        "page": 6,
                        "text": (
                            "--- [第 6 頁 / 共 18 頁] ---\n"
                            "非對稱加密使用一對公鑰 (Public Key) 與私鑰 (Private Key)：公鑰可公開用於加密或驗證簽章，私鑰必須嚴格保密。"
                        ),
                    }
                ]
            },
            "mat-ml-dtree": {
                "pages": [
                    {
                        "page": 11,
                        "text": (
                            "--- [第 11 頁 / 共 22 頁] ---\n"
                            "決策樹 (Decision Tree) 依據資訊獲利 (Information Gain) 或 Gini 不純度逐層切分特徵以進行分類或迴歸。"
                        ),
                    }
                ]
            },
        }

    def tearDown(self):
        self._urlopen_patcher.stop()

    # 1. Stack 與 tech stack 概念區分
    def test_01_stack_vs_tech_stack_disambiguation(self):
        # A. 問「什麼是 Stack？」-> 辨識為資料結構 Stack，即使在混科 Workspace 中也不誤引 Web tech stack
        intent_ds = QAService.analyze_question_intent("什麼是 Stack？")
        self.assertEqual(intent_ds["inferred_subject"], "資料結構")
        self.assertIn("Stack (堆疊)", intent_ds["inferred_concepts"])
        self.assertEqual(intent_ds["disambiguation"]["resolved_sense"], "data_structure_stack")

        chunks_ds, assess_ds = QAService.retrieve_relevant_chunks(
            "什麼是 Stack？",
            allowed_material_ids=["mat-ds-stack", "mat-web-stack"],
            materials_override=self.materials,
            contents_override=self.contents,
            intent=intent_ds,
            return_diagnostics=True,
        )
        self.assertTrue(len(chunks_ds) >= 1)
        self.assertEqual(chunks_ds[0]["material_id"], "mat-ds-stack")
        self.assertEqual(chunks_ds[0]["page"], 2)
        self.assertEqual(chunks_ds[0]["relevance_tier"], "high")
        self.assertFalse(any(c["material_id"] == "mat-web-stack" for c in chunks_ds))
        self.assertEqual(assess_ds["level"], "high")

        # B. 問「什麼是 tech stack？」-> 辨識為軟體技術組合，絕不可把資料結構 Stack 當答案依據
        intent_web = QAService.analyze_question_intent("什麼是 tech stack？")
        self.assertEqual(intent_web["inferred_subject"], "軟體工程／網頁開發")
        self.assertEqual(intent_web["disambiguation"]["resolved_sense"], "software_tech_stack")
        self.assertNotIn("stack", [k.lower() for k in QAService.extract_question_keywords("什麼是 tech stack？")])

        # 僅有資料結構教材時 -> 嚴格回傳空清單（不可誤引 Ch06-1_Stacks）
        chunks_only_ds, assess_only_ds = QAService.retrieve_relevant_chunks(
            "什麼是 tech stack？",
            subject="資料結構",
            materials_override=self.materials,
            contents_override=self.contents,
            intent=intent_web,
            return_diagnostics=True,
        )
        self.assertEqual(chunks_only_ds, [])
        self.assertEqual(assess_only_ds["level"], "none")
        self.assertGreaterEqual(assess_only_ds["filtered_irrelevant_count"], 1)

        # 當 Workspace 同時包含資料結構 Stack 與 Web Tech Stack 教材 -> 只命中 Web 教材，絕不命中資料結構
        chunks_ws_web, assess_ws_web = QAService.retrieve_relevant_chunks(
            "什麼是 tech stack？",
            allowed_material_ids=["mat-ds-stack", "mat-web-stack"],
            materials_override=self.materials,
            contents_override=self.contents,
            intent=intent_web,
            return_diagnostics=True,
        )
        self.assertEqual(len(chunks_ws_web), 1)
        self.assertEqual(chunks_ws_web[0]["material_id"], "mat-web-stack")
        self.assertEqual(chunks_ws_web[0]["page"], 4)
        self.assertEqual(chunks_ws_web[0]["relevance_tier"], "high")
        self.assertEqual(assess_ws_web["level"], "high")

    # 2. 一般機率教材檢索（有教材正確檢索，無教材 fallback）
    def test_02_general_probability_retrieval_and_no_material_fallback(self):
        q = "一般機率的基本概念是什麼？"
        intent = QAService.analyze_question_intent(q, available_materials=self.materials)
        self.assertEqual(intent["inferred_subject"], "統計學")
        self.assertEqual(intent["inferred_unit"], "機率基礎概念")
        self.assertIn("一般機率", intent["inferred_concepts"])

        chunks, assess = QAService.retrieve_relevant_chunks(
            q,
            subject="統計學",
            materials_override=self.materials,
            contents_override=self.contents,
            intent=intent,
            return_diagnostics=True,
        )
        self.assertGreaterEqual(len(chunks), 2)
        top_pages = [c["page"] for c in chunks[:2]]
        self.assertIn(2, top_pages, "應檢索到機率定義第 2 頁")
        self.assertIn(3, top_pages, "應檢索到機率評估／古典機率第 3 頁")
        self.assertEqual(chunks[0]["relevance_tier"], "high")
        self.assertEqual(assess["level"], "high")

        # 若該範圍完全沒有機率教材 -> 退回適當 fallback，不可虛構頁碼
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            res_empty = QAService.answer_question(
                q,
                subject="資料結構",
                mode="hybrid_tutor",
                materials_override=self.materials,
                contents_override=self.contents,
            )
        self.assertEqual(res_empty["status"], "no_key_no_material")
        self.assertEqual(res_empty["sources"], [])
        self.assertEqual(res_empty["retrieval_assessment"]["level"], "none")

    # 3. 科目相同但單元不同
    def test_03_same_subject_different_unit_not_falsely_cited(self):
        # 統計學教材只有一般機率、條件機率與貝氏定理，沒有常態分配
        q = "什麼是常態分配？"
        intent = QAService.analyze_question_intent(q)
        self.assertEqual(intent["inferred_subject"], "統計學")
        self.assertIn("常態分配", intent["inferred_concepts"])

        chunks, assess = QAService.retrieve_relevant_chunks(
            q,
            subject="統計學",
            materials_override=self.materials,
            contents_override=self.contents,
            intent=intent,
            return_diagnostics=True,
        )
        self.assertEqual(chunks, [], "統計學沒有常態分配頁面時，不可因同科或『機率』硬塞條件機率或貝氏定理頁")
        self.assertEqual(assess["level"], "none")

    # 4. 不同科目出現相同關鍵字（Key / Tree / Normal）
    def test_04_different_subjects_same_keyword_disambiguated(self):
        all_ids = [m["material_id"] for m in self.materials]

        # Key: 密碼學 Public/Private Key 不應命中資料庫 Primary Key
        chunks_crypto = QAService.retrieve_relevant_chunks(
            "請說明公鑰 (Public Key) 與私鑰 (Private Key) 的用途",
            allowed_material_ids=all_ids,
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual([c["material_id"] for c in chunks_crypto], ["mat-sec-crypto"])

        # Tree: 機器學習決策樹不應命中資料結構二元搜尋樹
        chunks_ml = QAService.retrieve_relevant_chunks(
            "什麼是決策樹 (Decision Tree)？",
            allowed_material_ids=all_ids,
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual([c["material_id"] for c in chunks_ml], ["mat-ml-dtree"])

        # Normal: 資料庫正規化不應誤把統計學當來源
        chunks_db = QAService.retrieve_relevant_chunks(
            "什麼是資料庫正規化（3NF）？",
            allowed_material_ids=all_ids,
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual([c["material_id"] for c in chunks_db], ["mat-db-keys"])
        self.assertEqual(chunks_db[0]["page"], 14)

    # 5. 問題包含多個子問題
    def test_05_multiple_subquestions_decomposed_prompted_and_validated(self):
        q = "什麼是條件機率？為什麼公式要除以 P(B)？如果 P(B) 等於 0 又代表什麼？"
        intent = QAService.analyze_question_intent(q)
        self.assertEqual(len(intent["sub_questions"]), 3)

        chunks = QAService.retrieve_relevant_chunks(
            q, subject="統計學", materials_override=self.materials, contents_override=self.contents
        )
        prompt = QAService._build_tutor_prompt(q, chunks, mode="hybrid_tutor", intent=intent)
        self.assertIn("請逐一完整回答以下子問題（不可遺漏）", prompt)
        for sq in intent["sub_questions"]:
            self.assertIn(sq, prompt)

        # 若回答漏掉 P(B)=0，驗證應標記 needs_attention；全部回答則 passed
        partial_resp = "【教材依據】根據機率2025.pdf 第 34 頁，條件機率為 P(A|B)=P(A and B)/P(B)。除以 P(B) 是因為樣本空間縮小為事件 B。"
        chk_partial = QAService.validate_tutor_response(partial_resp, intent, chunks, mode="hybrid_tutor")
        self.assertEqual(chk_partial["checks"]["sub_question_coverage"]["status"], "needs_attention")

        full_resp = partial_resp + "\n【AI 助教解釋與補充】當 P(B) = 0 時分母為 0，條件機率無定義。"
        chk_full = QAService.validate_tutor_response(full_resp, intent, chunks, mode="hybrid_tutor")
        self.assertEqual(chk_full["checks"]["sub_question_coverage"]["status"], "passed")

    # 6. 使用者追問前一輪問題
    def test_06_followup_question_inherits_previous_topic_and_retrieves_material(self):
        history = [
            {
                "user": "什麼是條件機率？",
                "assistant": "條件機率是在事件 B 已發生前提下，事件 A 發生的機率。",
            }
        ]
        followup_q = "可以舉一個生活例子嗎？"
        intent = QAService.analyze_question_intent(followup_q, history=history)
        self.assertTrue(intent["needs_history_context"])
        self.assertEqual(intent["context_topic"], "條件機率")
        self.assertIn("條件機率", intent["inferred_concepts"])
        self.assertEqual(intent["inferred_subject"], "統計學")

        chunks, assess = QAService.retrieve_relevant_chunks(
            followup_q,
            subject="統計學",
            history=history,
            intent=intent,
            materials_override=self.materials,
            contents_override=self.contents,
            return_diagnostics=True,
        )
        self.assertTrue(len(chunks) >= 1, "追問問題應繼承上一輪主題並檢索到條件機率教材")
        self.assertEqual(chunks[0]["page"], 34)
        self.assertEqual(assess["level"], "high")

    # 7. 教材有完整答案（PDF 頁碼與 DOCX 段落保留）
    def test_07_full_answer_pdf_and_docx_citations_preserved(self):
        chunks_docx, assess_docx = QAService.retrieve_relevant_chunks(
            "請問期望值的定義是什麼？",
            subject="統計學",
            materials_override=self.materials,
            contents_override=self.contents,
            return_diagnostics=True,
        )
        self.assertTrue(len(chunks_docx) >= 1)
        self.assertEqual(chunks_docx[0]["file_type"], "docx")
        self.assertIsNone(chunks_docx[0]["page"])
        self.assertEqual(chunks_docx[0]["section_index"], 1)
        self.assertEqual(chunks_docx[0]["relevance_tier"], "high")
        self.assertEqual(assess_docx["level"], "high")

    # 8. 教材只有部分答案（多概念僅涵蓋其一）
    def test_08_partial_material_coverage_marked_partial_and_disclosed(self):
        # 資料庫教材只有「主鍵 (Primary Key)」，沒有「外鍵 (Foreign Key)」
        q = "主鍵 (Primary Key) 和外鍵 (Foreign Key) 有什麼差別？"
        intent = QAService.analyze_question_intent(q)
        chunks, assess = QAService.retrieve_relevant_chunks(
            q,
            subject="資料庫",
            materials_override=self.materials,
            contents_override=self.contents,
            intent=intent,
            return_diagnostics=True,
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page"], 8)
        self.assertEqual(chunks[0]["relevance_tier"], "partial")
        self.assertEqual(chunks[0]["relevance_label"], "部分相關")
        self.assertEqual(assess["level"], "partial")
        self.assertIn("主鍵 (Primary Key)", assess["covered_concepts"])
        self.assertIn("外鍵 (Foreign Key)", assess["missing_concepts"])

        prompt = QAService._build_tutor_prompt(
            q, chunks, mode="hybrid_tutor", intent=intent, retrieval_assessment=assess
        )
        self.assertIn("部分相關", prompt)
        self.assertIn("外鍵 (Foreign Key)", prompt)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            fb = QAService.answer_question(
                q,
                subject="資料庫",
                mode="hybrid_tutor",
                materials_override=self.materials,
                contents_override=self.contents,
            )
        self.assertEqual(fb["status"], "fallback_no_key")
        self.assertEqual(fb["retrieval_assessment"]["level"], "partial")
        self.assertIn("部分相關", fb["answer"])

    # 9. 教材完全沒有答案與未知科目誠實標示
    def test_09_no_answer_and_unknown_subject_never_fabricated(self):
        q = "量子糾纏現象與貝爾不等式的關係是什麼？"
        intent = QAService.analyze_question_intent(q)
        self.assertEqual(intent["inferred_subject"], "未知")
        self.assertEqual(intent["inferred_unit"], "未知")
        self.assertEqual(intent["subject_confidence"], "low")

        res_mat_only = QAService.answer_question(
            q,
            subject="統計學",
            mode="material_only",
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual(res_mat_only["status"], "no_evidence")
        self.assertEqual(res_mat_only["sources"], [])
        self.assertEqual(res_mat_only["retrieval_assessment"]["level"], "none")

    # 10. 不相關教材不得成為引用來源，且幻覺頁碼被驗證捕捉
    @patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key", "STUDYFLOW_PLATFORM_PROVIDER": "gemini"}, clear=False)
    @patch("src.data.qa_service.LLMClient.generate")
    def test_10_irrelevant_excluded_and_hallucinated_page_flagged(self, mock_gen):
        mock_gen.return_value = "【教材依據】根據機率2025.pdf 第 34 頁與第 99 頁，條件機率定義為 P(A|B)=P(A∩B)/P(B)。"
        res = QAService.answer_question(
            "什麼是條件機率？",
            subject="統計學",
            mode="hybrid_tutor",
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual(res["status"], "gemini_success")
        # 來源僅含真正相關頁（第 34 頁），絕不含第 47 頁（貝氏定理）
        pages = [s["page"] for s in res["sources"]]
        self.assertIn(34, pages)
        self.assertNotIn(47, pages)
        # 第 99 頁為捏造頁碼 -> quality_check 攔截並附上核對提醒
        src_ver = res["quality_check"]["checks"]["source_verification"]
        self.assertFalse(src_ver["page_existence_verified"])
        self.assertIn(99, src_ver["invalid_cited_pages"])
        self.assertIn("來源核對提醒", res["answer"])

    # 11. Workspace 與科目隔離
    def test_11_workspace_and_subject_isolation_strictly_enforced(self):
        # 全域科目隔離：統計學不可撈到資料結構 Stack
        self.assertEqual(
            QAService.retrieve_relevant_chunks(
                "什麼是 Stack？",
                subject="統計學",
                materials_override=self.materials,
                contents_override=self.contents,
            ),
            [],
        )
        # 全域未指定科目嚴格回傳空
        self.assertEqual(
            QAService.retrieve_relevant_chunks(
                "什麼是 Stack？",
                subject="",
                materials_override=self.materials,
                contents_override=self.contents,
            ),
            [],
        )
        # Workspace 空白名單絕不回退全域
        self.assertEqual(
            QAService.retrieve_relevant_chunks(
                "什麼是 Stack？",
                subject="資料結構",
                allowed_material_ids=[],
                materials_override=self.materials,
                contents_override=self.contents,
            ),
            [],
        )
        # Workspace 越權 material_id 請求會取交集剔除
        self.assertEqual(
            QAService.retrieve_relevant_chunks(
                "什麼是 Stack？",
                material_id="mat-ds-stack",
                allowed_material_ids=["mat-stat-prob"],
                materials_override=self.materials,
                contents_override=self.contents,
            ),
            [],
        )

    # 12. 三種助教模式與 fallback 不退化
    @patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key", "STUDYFLOW_PLATFORM_PROVIDER": "gemini"}, clear=False)
    @patch("src.data.qa_service.LLMClient.generate")
    def test_12_three_tutor_modes_and_fallback_integrity(self, mock_gen):
        # A. hybrid_tutor
        mock_gen.return_value = "【教材依據】Ch06-1_Stacks_堆疊.pdf 第 2 頁說明堆疊為後進先出 (LIFO)。\n【AI 助教解釋與補充】就像疊盤子一樣。"
        r_hyb = QAService.answer_question(
            "什麼是 Stack？",
            subject="資料結構",
            mode="hybrid_tutor",
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual(r_hyb["status"], "gemini_success")
        self.assertEqual(r_hyb["sources"][0]["page"], 2)
        self.assertEqual(r_hyb["retrieval_assessment"]["level"], "high")

        # B. material_only（有教材成功；無教材拒答）
        r_mat = QAService.answer_question(
            "什麼是 Stack？",
            subject="資料結構",
            mode="material_only",
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual(r_mat["status"], "gemini_success")
        r_mat_none = QAService.answer_question(
            "什麼是 tech stack？",
            subject="資料結構",
            mode="material_only",
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual(r_mat_none["status"], "no_evidence")
        self.assertEqual(r_mat_none["sources"], [])

        # C. free_tutor（不檢索教材、不附來源）
        mock_gen.return_value = "Tech Stack 指專案所採用的前端、後端與資料庫技術組合。"
        r_free = QAService.answer_question(
            "什麼是 tech stack？",
            subject="",
            mode="free_tutor",
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual(r_free["status"], "gemini_success")
        self.assertEqual(r_free["sources"], [])

        # D. API 失敗降級 fallback
        mock_gen.side_effect = RuntimeError("503 Unavailable")
        r_fb = QAService.answer_question(
            "什麼是 Stack？",
            subject="資料結構",
            mode="hybrid_tutor",
            materials_override=self.materials,
            contents_override=self.contents,
        )
        self.assertEqual(r_fb["status"], "fallback_api_error")
        self.assertFalse(r_fb["used_gemini"])
        self.assertEqual(r_fb["sources"][0]["page"], 2)


if __name__ == "__main__":
    unittest.main()
