# test_taxonomy_content_qa_b23.py
"""StudyFlow Phase B — Step B2-3 內容層與 QA 層整合測試（14 項核心驗收情境）

嚴格隔離原則：
- 全部使用 tempfile.TemporaryDirectory 與 Mock，絕不觸碰正式 data/，絕不呼叫真實雲端 API。
"""

import json
import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import ConversationService, ConversationValidationError
from src.data.llm_client import LLMClient
from src.data.mapping_service import MappingService
from src.data.material_scope_resolver import MaterialScopeResolver
from src.data.material_service import MaterialService
from src.data.qa_service import QAService
from src.data.taxonomy_ai_suggester import TaxonomyAISuggester
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_resolver import TaxonomyResolver
from src.data.taxonomy_service import TaxonomyService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.ui.pages.ai_assistant import AIAssistantController


class _MockLLM:
    def __init__(self, payload: Any = None, *, has_key: bool = True, raise_error: Optional[Exception] = None):
        self.payload = payload
        self.has_key = has_key
        self.raise_error = raise_error
        self.prompts: List[str] = []

    def resolve_runtime_config(self, **kwargs: Any) -> Dict[str, Any]:
        return {
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "has_key": self.has_key,
        }

    def generate_json(self, **kwargs: Any) -> Any:
        self.prompts.append(kwargs.get("prompt", ""))
        if self.raise_error is not None:
            raise self.raise_error
        if callable(self.payload):
            return self.payload(kwargs)
        return self.payload

    @staticmethod
    def sanitize_error_message(raw_error: Any, **kwargs: Any) -> str:
        return LLMClient.sanitize_error_message(raw_error, **kwargs)


class TestTaxonomyContentAndQAIntegrationB23(unittest.TestCase):
    """完整涵蓋 Step B2-3 所要求之 14 項整合與隔離測試"""

    def setUp(self):
        self._urlopen_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Step B2-3 測試嚴禁呼叫真實雲端 API"),
        )
        self._urlopen_patcher.start()

        self.tmp = tempfile.TemporaryDirectory(prefix="studyflow_b23_")
        self.mat_uploads = os.path.join(self.tmp.name, "materials")
        self.mat_meta_file = os.path.join(self.tmp.name, "materials_metadata.json")
        self.mat_content_file = os.path.join(self.tmp.name, "materials_content.json")
        self.tax_dir = os.path.join(self.tmp.name, "taxonomy")
        self.ws_dir = os.path.join(self.tmp.name, "workspaces")
        self.conv_dir = os.path.join(self.tmp.name, "conversations")

        os.makedirs(self.mat_uploads, exist_ok=True)

        # 隔離 MaterialService 儲存路徑，絕不碰觸正式 data/
        self._mat_patches = [
            patch("src.data.material_service.MATERIAL_UPLOADS_DIR", self.mat_uploads),
            patch("src.data.material_service.MATERIAL_METADATA_FILE", self.mat_meta_file),
            patch("src.data.material_service.MATERIAL_CONTENT_FILE", self.mat_content_file),
            patch("src.data.qa_service.MATERIAL_CONTENT_FILE", self.mat_content_file),
        ]
        for p in self._mat_patches:
            p.start()

        self.tax_repo = JsonTaxonomyRepository(storage_dir=self.tax_dir)
        self.conv_repo = JsonConversationRepository(storage_dir=self.conv_dir)
        self.ws_repo = JsonWorkspaceRepository(storage_dir=self.ws_dir)

        self.conv_svc = ConversationService(repository=self.conv_repo)
        self.ws_svc = WorkspaceService(repository=self.ws_repo, conversation_service=self.conv_svc)
        self.tax_svc = TaxonomyService(
            repository=self.tax_repo,
            workspace_validator=self.ws_svc.is_active_workspace,
        )
        self.conv_svc.set_taxonomy_service(self.tax_svc)
        self.resolver = TaxonomyResolver(self.tax_svc)

    def tearDown(self):
        for p in self._mat_patches:
            p.stop()
        self._urlopen_patcher.stop()
        self.tmp.cleanup()

    def _create_dummy_pdf_file(self, filename: str) -> str:
        path = os.path.join(self.tmp.name, filename)
        with open(path, "wb") as f:
            f.write(b"%PDF-1.4\n%dummy\n")
        return path

    def _save_mock_parsed_material(
        self,
        filename: str,
        pages: List[Dict[str, Any]],
        **save_kwargs: Any,
    ) -> Dict[str, Any]:
        dummy_pdf = self._create_dummy_pdf_file(filename)
        fake_parse = {
            "success": True,
            "page_count": len(pages),
            "char_count": sum(len(p.get("text", "")) for p in pages),
            "pages": pages,
        }
        with patch("src.data.material_service.DocumentParserService.parse_material_file", return_value=fake_parse):
            res = MaterialService.save_material(dummy_pdf, auto_parse=True, **save_kwargs)
        return res

    # 1. simple 模式下教材不需要章節與概念
    def test_01_simple_mode_material_needs_no_chapter_or_concept(self):
        s_simple = self.tax_svc.create_subject("統計學", taxonomy_depth="simple")["subject"]
        res = self._save_mock_parsed_material(
            "機率基礎.pdf",
            [{"page": 1, "text": "條件機率 P(A|B) = P(A∩B)/P(B)。"}],
            subject_id=s_simple["subject_id"],
            taxonomy_service=self.tax_svc,
        )
        self.assertTrue(res["success"])
        mat = res["data"]
        self.assertEqual(mat["subject"], "統計學")
        self.assertEqual(mat["chapter"], "")
        self.assertEqual(mat["taxonomy"]["subject_id"], s_simple["subject_id"])
        self.assertIsNone(mat["taxonomy"]["chapter_id"])
        self.assertEqual(mat["taxonomy"]["concept_ids"], [])

        # simple 模式下請求 AI 建議不應強迫產生章節或概念
        mock_llm = _MockLLM(payload={"should_not_run": True})
        suggester = TaxonomyAISuggester(
            taxonomy_service=self.tax_svc,
            workspace_service=self.ws_svc,
            llm_client=mock_llm,
        )
        sugg_res = MaterialService.request_material_taxonomy_suggestion(
            mat["material_id"],
            suggester=suggester,
        )
        self.assertEqual(sugg_res["status"], "no_suggestion")
        self.assertEqual(len(mock_llm.prompts), 0)

    # 2. chapter 模式下不會強制要求概念
    def test_02_chapter_mode_does_not_require_concepts(self):
        s_ch = self.tax_svc.create_subject("資料結構", taxonomy_depth="chapter")["subject"]
        ch = self.tax_svc.create_chapter(s_ch["subject_id"], "Ch06 堆疊")["chapter"]

        res = self._save_mock_parsed_material(
            "Ch06_Stacks.pdf",
            [{"page": 1, "text": "Ch06 堆疊 (Stack) 為後進先出資料結構。"}],
            subject_id=s_ch["subject_id"],
            chapter_id=ch["chapter_id"],
            taxonomy_service=self.tax_svc,
        )
        self.assertTrue(res["success"])
        self.assertEqual(res["data"]["taxonomy"]["chapter_id"], ch["chapter_id"])
        self.assertEqual(res["data"]["taxonomy"]["concept_ids"], [])

    # 3. full 模式可正確使用三層分類，且禁止跨科目綁定
    def test_03_full_mode_three_layers_and_cross_subject_guard(self):
        s_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        s_db = self.tax_svc.create_subject("資料庫", taxonomy_depth="full")["subject"]
        ch_stat = self.tax_svc.create_chapter(s_stat["subject_id"], "第三章 條件機率")["chapter"]
        co_stat = self.tax_svc.create_concept(s_stat["subject_id"], "條件機率", chapter_id=ch_stat["chapter_id"])["concept"]
        ch_db = self.tax_svc.create_chapter(s_db["subject_id"], "第五章 正規化")["chapter"]

        ok = self._save_mock_parsed_material(
            "cond_prob.pdf",
            [{"page": 1, "text": "第三章 條件機率定義。"}],
            subject_id=s_stat["subject_id"],
            chapter_id=ch_stat["chapter_id"],
            concept_ids=[co_stat["concept_id"]],
            taxonomy_service=self.tax_svc,
        )
        self.assertTrue(ok["success"])
        self.assertEqual(ok["data"]["taxonomy"]["chapter_id"], ch_stat["chapter_id"])
        self.assertEqual(ok["data"]["taxonomy"]["concept_ids"], [co_stat["concept_id"]])

        # 禁止把資料庫的 chapter_id 綁到統計學教材
        bad = self._save_mock_parsed_material(
            "cross_bad.pdf",
            [{"page": 1, "text": "測試內容"}],
            subject_id=s_stat["subject_id"],
            chapter_id=ch_db["chapter_id"],
            taxonomy_service=self.tax_svc,
        )
        self.assertFalse(bad["success"])
        self.assertIn("禁止跨科目", bad["message"])

    # 4. 使用者手動確認的分類優先於 AI 建議，且 AI 建議僅建立 pending
    def test_04_user_confirmed_classification_overrides_ai_and_pending_only(self):
        s_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        mat_res = self._save_mock_parsed_material(
            "prob_ch3.pdf",
            [{"page": 1, "text": "第三章 條件機率定義：P(A|B)=P(A∩B)/P(B)。"}],
            subject_id=s_stat["subject_id"],
            taxonomy_service=self.tax_svc,
        )
        mid = mat_res["data"]["material_id"]

        # A. 未鎖定時：AI 建議只建立 pending，絕不改寫教材 metadata
        mock_llm = _MockLLM(
            payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "統計學",
                "proposed_chapters": [
                    {
                        "name": "第三章 條件機率",
                        "confidence": 0.9,
                        "evidence_refs": [{"source_type": "material", "material_id": mid, "page": 1, "excerpt": "第三章 條件機率"}],
                    }
                ],
                "proposed_concepts": [
                    {
                        "name": "條件機率",
                        "chapter_name_ref": "第三章 條件機率",
                        "confidence": 0.92,
                        "evidence_refs": [{"source_type": "material", "material_id": mid, "page": 1, "excerpt": "條件機率定義"}],
                    }
                ],
                "overall_confidence": 0.91,
                "evidence_refs": [{"source_type": "material", "material_id": mid, "page": 1, "excerpt": "第三章 條件機率"}],
            }
        )
        suggester = TaxonomyAISuggester(taxonomy_service=self.tax_svc, llm_client=mock_llm)
        sugg_res = MaterialService.request_material_taxonomy_suggestion(mid, suggester=suggester)
        self.assertEqual(sugg_res["status"], "suggested")
        self.assertEqual(sugg_res["suggestion"]["status"], "pending")
        # 教材正式 metadata 尚未被修改
        self.assertEqual(MaterialService.get_material_by_id(mid)["chapter"], "")

        # B. 使用者手動更新並鎖定分類 -> 之後 AI 建議被跳過，且不覆蓋
        ch_user = self.tax_svc.create_chapter(s_stat["subject_id"], "自訂章節：機率基礎")["chapter"]
        upd = MaterialService.update_material_metadata(
            mid,
            chapter_id=ch_user["chapter_id"],
            taxonomy_service=self.tax_svc,
            is_user_locked=True,
        )
        self.assertTrue(upd["success"])
        self.assertTrue(upd["data"]["taxonomy"]["is_user_locked"])

        skipped = MaterialService.request_material_taxonomy_suggestion(mid, suggester=suggester)
        self.assertEqual(skipped["status"], "skipped_user_locked")
        # 既有 pending 建議嘗試直接 accepted 亦受鎖定保護
        blocked_apply = MaterialService.apply_reviewed_taxonomy_suggestion(
            mid,
            sugg_res["suggestion"]["suggestion_id"],
            "accepted",
            taxonomy_service=self.tax_svc,
        )
        self.assertFalse(blocked_apply["success"])
        self.assertEqual(MaterialService.get_material_by_id(mid)["taxonomy"]["chapter_id"], ch_user["chapter_id"])

    # 5. 沒有分類的教材仍可正常檢索與提問
    def test_05_unclassified_material_can_be_retrieved_and_questioned(self):
        un_res = self._save_mock_parsed_material(
            "unsorted_notes.pdf",
            [{"page": 1, "text": "雜湊表 (Hash Table) 透過雜湊函數將鍵值映射到陣列索引，平均查詢時間為 O(1)。"}],
            subject="",
            allow_unclassified=True,
        )
        self.assertTrue(un_res["success"])
        mid = un_res["data"]["material_id"]

        # 顯式指定此未分類教材進行檢索與提問 -> 必須正常命中，且不洩漏其他已分類科目教材
        other_res = self._save_mock_parsed_material(
            "stat_other.pdf",
            [{"page": 1, "text": "統計學雜湊與抽樣。"}],
            subject="統計學",
        )
        chunks, assess = QAService.retrieve_relevant_chunks(
            "請問什麼是雜湊表 Hash Table？",
            subject="",
            material_id=mid,
            return_diagnostics=True,
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["material_id"], mid)
        self.assertNotEqual(chunks[0]["material_id"], other_res["data"]["material_id"])
        self.assertNotEqual(assess["level"], "none")

        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            ans = QAService.answer_question(
                "請問什麼是雜湊表 Hash Table？",
                subject="",
                material_id=mid,
                mode="material_only",
            )
        self.assertEqual(ans["status"], "fallback_no_key")
        self.assertEqual(len(ans["sources"]), 1)
        self.assertEqual(ans["sources"][0]["material_id"], mid)

    # 6. AI 助教能使用既有分類輔助檢索
    def test_06_qa_uses_confirmed_taxonomy_to_boost_retrieval(self):
        s_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        ch3 = self.tax_svc.create_chapter(s_stat["subject_id"], "第三章 條件機率")["chapter"]
        ch4 = self.tax_svc.create_chapter(s_stat["subject_id"], "第四章 期望值")["chapter"]

        m_ch3 = self._save_mock_parsed_material(
            "stat_ch3.pdf",
            [{"page": 1, "text": "條件機率定義為已知事件 B 發生下事件 A 發生的機率 P(A|B)=P(A∩B)/P(B)。"}],
            subject_id=s_stat["subject_id"],
            chapter_id=ch3["chapter_id"],
            taxonomy_service=self.tax_svc,
        )["data"]
        m_ch4 = self._save_mock_parsed_material(
            "stat_ch4.pdf",
            [{"page": 1, "text": "條件機率定義為已知事件 B 發生下事件 A 發生的機率 P(A|B)=P(A∩B)/P(B)。"}],
            subject_id=s_stat["subject_id"],
            chapter_id=ch4["chapter_id"],
            taxonomy_service=self.tax_svc,
        )["data"]

        chunks = QAService.retrieve_relevant_chunks(
            "請解釋條件機率定義",
            subject_id=s_stat["subject_id"],
            chapter_id=ch3["chapter_id"],
            taxonomy_service=self.tax_svc,
        )
        self.assertEqual(len(chunks), 2)
        # 命中指定 chapter_id 的教材必須排在第一位（同時保留同科另一份教材不硬排除）
        self.assertEqual(chunks[0]["material_id"], m_ch3["material_id"])
        self.assertGreater(chunks[0]["score"], chunks[1]["score"])
        self.assertEqual(chunks[1]["material_id"], m_ch4["material_id"])

    # 7. 使用者明確指定科目時，不會被 AI／規則推測覆蓋
    def test_07_explicit_user_subject_not_overridden_by_rule_inference(self):
        # 問題含「正規化」（本機規則預設猜資料庫），但使用者明確指定「線性代數」
        intent = QAService.analyze_question_intent(
            "請問向量的正規化（Normalization）要怎麼計算？",
            subject_hint="線性代數",
        )
        self.assertEqual(intent["inferred_subject"], "線性代數")
        self.assertEqual(intent["subject_source"], "user_selected")
        self.assertEqual(intent["subject_confidence"], "high")
        self.assertEqual(intent["rule_inferred_subject"], "資料庫")

    # 8. 不同 Workspace 的教材不可互相檢索，且 ConversationService / AIAssistantController 嚴格隔離
    def test_08_workspace_isolation_and_fail_closed_without_resolver(self):
        ws_a = self.ws_svc.create_workspace("課程 A")["workspace"]["workspace_id"]
        ws_b = self.ws_svc.create_workspace("課程 B")["workspace"]["workspace_id"]

        m_a = self._save_mock_parsed_material(
            "ws_a_stack.pdf",
            [{"page": 1, "text": "堆疊 (Stack) 為後進先出 LIFO 資料結構，支援 push 與 pop。"}],
            subject="資料結構",
        )["data"]
        m_b = self._save_mock_parsed_material(
            "ws_b_stack.pdf",
            [{"page": 1, "text": "堆疊 (Stack) 專屬於課程 B 的講義內容，支援 push 與 pop。"}],
            subject="資料結構",
        )["data"]
        self.ws_svc.add_material_to_workspace(ws_a, m_a["material_id"])
        self.ws_svc.add_material_to_workspace(ws_b, m_b["material_id"])

        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            res_a = self.conv_svc.ask_new_question(
                question="什麼是 Stack 堆疊？",
                subject="資料結構",
                workspace_id=ws_a,
                mode="material_only",
            )
        self.assertEqual([s["material_id"] for s in res_a["sources"]], [m_a["material_id"]])
        self.assertNotIn(m_b["material_id"], [s["material_id"] for s in res_a["sources"]])

        # 跨 Workspace 追問必須被直接拒絕
        with self.assertRaises(ConversationValidationError):
            self.conv_svc.ask_followup(
                conversation_id=res_a["conversation"]["conversation_id"],
                question="再舉一個例子",
                workspace_id=ws_b,
            )

        # Fail-closed 測試：若建立裸 ConversationService 未掛載 WorkspaceService，對既有 Workspace 對話追問絕不可退回全域洩漏教材
        bare_conv_svc = ConversationService(repository=self.conv_repo)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            bare_followup = bare_conv_svc.ask_followup(
                conversation_id=res_a["conversation"]["conversation_id"],
                question="什麼是 Stack 堆疊？",
                mode="material_only",
            )
        self.assertEqual(bare_followup["sources"], [])
        self.assertEqual(bare_followup["assistant_message"]["response_status"], "no_evidence")

        # AIAssistantController 注入 workspace_service 後可自動接上白名單並隔離歷史
        ctrl_a = AIAssistantController(
            conversation_service=bare_conv_svc,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            workspace_id=ws_a,
        )
        hist_a = ctrl_a.conv_service.list_conversations_with_display_mode(workspace_id=ws_a)
        hist_b = ctrl_a.conv_service.list_conversations_with_display_mode(workspace_id=ws_b)
        self.assertEqual(len(hist_a["items"]), 1)
        self.assertEqual(len(hist_b["items"]), 0)

    # 9. 不同科目的對話歷史不可混用
    def test_09_different_subjects_conversation_history_isolated(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            c_math = self.conv_svc.ask_new_question("什麼是微積分？", subject="數學", mode="free_tutor")
            c_disc = self.conv_svc.ask_new_question("什麼是圖論？", subject="離散數學", mode="free_tutor")

        math_list = self.conv_svc.list_conversations(subject="數學", global_only=True)
        disc_list = self.conv_svc.list_conversations(subject="離散數學", global_only=True)
        self.assertEqual([c["conversation_id"] for c in math_list], [c_math["conversation"]["conversation_id"]])
        self.assertEqual([c["conversation_id"] for c in disc_list], [c_disc["conversation"]["conversation_id"]])

    # 10. 舊資料不會因新分類系統而遺失或被靜默改寫
    def test_10_legacy_materials_preserved_without_mutation(self):
        legacy_list = [
            {
                "material_id": "legacy-mat-1",
                "original_filename": "機率2025 (3).pdf",
                "file_type": "PDF",
                "subject": "統計學",
                "teacher": "",
                "chapter": "",
                "week": "",
                "parse_status": "已解析",
            }
        ]
        with open(self.mat_meta_file, "w", encoding="utf-8") as f:
            json.dump(legacy_list, f, ensure_ascii=False, indent=2)
        with open(self.mat_content_file, "w", encoding="utf-8") as f:
            json.dump(
                {"legacy-mat-1": {"file_type": "PDF", "pages": [{"page": 34, "text": "條件機率 P(A|B)=P(A∩B)/P(B)。"}]}},
                f,
                ensure_ascii=False,
            )

        with open(self.mat_meta_file, "r", encoding="utf-8") as f:
            before_raw = f.read()
        tax_view = MaterialService.get_material_taxonomy("legacy-mat-1", taxonomy_service=self.tax_svc)
        self.assertTrue(tax_view["is_legacy_virtual"])
        self.assertEqual(tax_view["binding"]["subject_name"], "統計學")

        chunks = QAService.retrieve_relevant_chunks("什麼是條件機率？", subject="統計學", taxonomy_service=self.tax_svc)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page"], 34)
        # 確認舊資料檔位元組層級 0 更動
        with open(self.mat_meta_file, "r", encoding="utf-8") as f:
            after_raw = f.read()
        self.assertEqual(before_raw, after_raw)

    # 11. MappingService 不再發生 substring 錯誤匹配，歧義簡稱回傳待確認
    def test_11_mapping_service_no_unsafe_substring_matching(self):
        self.assertFalse(MappingService.is_subject_compatible("數學", "離散數學"))
        self.assertFalse(MappingService.is_subject_compatible("數學", "工程數學"))
        self.assertFalse(MappingService.is_subject_compatible("程式", "程式設計"))
        self.assertFalse(MappingService.is_subject_compatible("程式設計", "網頁程式設計"))

        # 未建立別名時，「統計」與「統計學」不可靜默合併，評估結果回傳 ambiguous_pending
        verdict = MappingService.evaluate_subject_compatibility("統計", "統計學")
        self.assertFalse(verdict["matched"])
        self.assertEqual(verdict["status"], "ambiguous_pending")

        # 舊資料同科目學期序號仍唯讀相容
        self.assertTrue(MappingService.is_subject_compatible("統計學(一)", "統計學"))

        # 使用者明確建立別名後，透過 TaxonomyService 精準相容
        s_stat = self.tax_svc.create_subject("統計學", aliases=["統計", "Statistics"])["subject"]
        self.assertTrue(
            MappingService.is_subject_compatible(
                "統計", "Statistics", taxonomy_service=self.tax_svc
            )
        )
        self.assertEqual(
            self.resolver.resolve_subject("Statistics")["subject_id"],
            s_stat["subject_id"],
        )

    # 12. 中英文教材與分類別名能合理對應
    def test_12_bilingual_material_and_taxonomy_aliases_alignment(self):
        s_ds = self.tax_svc.create_subject("資料結構", aliases=["Data Structures"], taxonomy_depth="full")["subject"]
        ch6 = self.tax_svc.create_chapter(s_ds["subject_id"], "Ch06 堆疊", aliases=["Chapter 6 Stacks"])["chapter"]
        co_stack = self.tax_svc.create_concept(
            s_ds["subject_id"],
            "堆疊",
            chapter_id=ch6["chapter_id"],
            aliases=["Stack", "LIFO"],
        )["concept"]

        # 純英文教材（使用別名科目 "Data Structures" 與英文原文 "Stack"）
        m_en = self._save_mock_parsed_material(
            "ch06_en.pdf",
            [{"page": 3, "text": "A Stack is a LIFO linear data structure supporting push and pop operations."}],
            subject="Data Structures",
            taxonomy_service=self.tax_svc,
        )["data"]

        # 使用中文科目「資料結構」+ 中文提問「堆疊」，透過別名應精準檢索到純英文教材！
        chunks = QAService.retrieve_relevant_chunks(
            "請問堆疊有哪些操作？",
            subject="資料結構",
            concept_ids=[co_stack["concept_id"]],
            taxonomy_service=self.tax_svc,
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["material_id"], m_en["material_id"])
        self.assertEqual(chunks[0]["page"], 3)

        # AI 建議閘門：英文教材僅寫 "Stack"，建議中文既有關聯概念「堆疊」（已登錄別名 Stack）或雙語「堆疊 (Stack)」應通過驗證
        mock_llm = _MockLLM(
            payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "資料結構",
                "proposed_chapters": [],
                "proposed_concepts": [
                    {
                        "name": "堆疊 (Stack)",
                        "confidence": 0.9,
                        "evidence_refs": [
                            {"source_type": "material", "material_id": m_en["material_id"], "page": 3, "excerpt": "A Stack is a LIFO linear data structure"}
                        ],
                    }
                ],
                "overall_confidence": 0.9,
                "evidence_refs": [
                    {"source_type": "material", "material_id": m_en["material_id"], "page": 3, "excerpt": "A Stack is a LIFO linear data structure"}
                ],
            }
        )
        suggester = TaxonomyAISuggester(taxonomy_service=self.tax_svc, llm_client=mock_llm)
        sugg_res = MaterialService.request_material_taxonomy_suggestion(
            m_en["material_id"],
            suggester=suggester,
            subject_id=s_ds["subject_id"],
        )
        self.assertEqual(sugg_res["status"], "suggested")
        self.assertEqual(sugg_res["suggestion"]["proposed_concepts"][0]["name"], "堆疊 (Stack)")

    # 13. 大型教材抽樣不會只依賴前段內容
    def test_13_large_material_stratified_sampling_covers_late_chapters(self):
        s_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        pages: List[Dict[str, Any]] = []
        for pno in range(1, 61):
            if pno == 1:
                txt = "課程大綱與目錄 Table of Contents:\nChapter 1 敘述統計\nChapter 5 假設檢定\nChapter 9 迴歸分析"
            elif pno == 15:
                txt = "Chapter 1 敘述統計：平均數與變異數定義。"
            elif pno == 35:
                txt = "Chapter 5 假設檢定：虛無假設與 p-value 檢定流程。"
            elif pno == 55:
                txt = "Chapter 9 迴歸分析：最小平方法 (Ordinary Least Squares) 與決定係數 R^2。"
            else:
                txt = f"一般補充推導與練習題說明（頁次 {pno}）。"
            pages.append({"page": pno, "text": txt})

        mat_res = self._save_mock_parsed_material(
            "stats_60pages.pdf",
            pages,
            subject_id=s_stat["subject_id"],
            taxonomy_service=self.tax_svc,
        )
        mid = mat_res["data"]["material_id"]

        mock_llm = _MockLLM(
            payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "統計學",
                "proposed_chapters": [
                    {
                        "name": "Chapter 9 迴歸分析",
                        "confidence": 0.92,
                        "evidence_refs": [
                            {"source_type": "material", "material_id": mid, "page": 55, "excerpt": "Chapter 9 迴歸分析：最小平方法"}
                        ],
                    }
                ],
                "proposed_concepts": [
                    {
                        "name": "最小平方法",
                        "chapter_name_ref": "Chapter 9 迴歸分析",
                        "confidence": 0.90,
                        "evidence_refs": [
                            {"source_type": "material", "material_id": mid, "page": 55, "excerpt": "最小平方法 (Ordinary Least Squares)"}
                        ],
                    }
                ],
                "overall_confidence": 0.91,
                "evidence_refs": [
                    {"source_type": "material", "material_id": mid, "page": 55, "excerpt": "Chapter 9 迴歸分析"}
                ],
            }
        )
        suggester = TaxonomyAISuggester(taxonomy_service=self.tax_svc, llm_client=mock_llm)
        sugg_res = MaterialService.request_material_taxonomy_suggestion(mid, suggester=suggester)

        self.assertEqual(sugg_res["status"], "suggested")
        # 驗證送入 LLM 的 Prompt 確實涵蓋目錄頁第 1 頁與後段第 55 頁（不只前 12 頁）
        sent_prompt = mock_llm.prompts[0]
        self.assertIn("Table of Contents", sent_prompt)
        self.assertIn("Chapter 9 迴歸分析", sent_prompt)
        summary = sugg_res["sampling_summary"][mid]
        self.assertEqual(summary["total_units"], 60)
        self.assertLessEqual(summary["sampled_units"], 12)
        self.assertGreaterEqual(summary["coverage_span"][1], 55)

    # 14. AI API 失敗時仍能使用原本的檢索流程正常回答
    def test_14_ai_api_failure_still_uses_retrieval_fallback(self):
        s_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="simple")["subject"]
        self._save_mock_parsed_material(
            "prob_fallback.pdf",
            [{"page": 12, "text": "條件機率定義為已知事件 B 發生下事件 A 發生的機率 P(A|B) = P(A∩B)/P(B)。"}],
            subject_id=s_stat["subject_id"],
            taxonomy_service=self.tax_svc,
        )

        with patch.object(LLMClient, "resolve_runtime_config", return_value={"ai_source": "platform", "provider": "gemini", "model": "gemini-3.5-flash-lite", "has_key": True}), \
             patch.object(LLMClient, "generate", side_effect=RuntimeError("gemini 服務暫時無法使用 (HTTP 503)")):
            ans = QAService.answer_question(
                "請問什麼是條件機率？",
                subject="統計學",
                subject_id=s_stat["subject_id"],
                taxonomy_service=self.tax_svc,
                mode="hybrid_tutor",
            )
        self.assertEqual(ans["status"], "fallback_api_error")
        self.assertEqual(len(ans["sources"]), 1)
        self.assertEqual(ans["sources"][0]["page"], 12)
        self.assertTrue(bool(ans["answer"].strip()))


if __name__ == "__main__":
    unittest.main()
