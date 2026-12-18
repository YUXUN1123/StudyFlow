# test_taxonomy_ai_suggestions.py
"""StudyFlow Phase B — Step B2-2 AI 分類建議生成器與防幻覺證據閘門隔離測試

嚴格隔離原則：
- 全部使用 tempfile.TemporaryDirectory 與 Mock LLMClient，絕不觸碰正式 data/，絕不呼叫真實雲端 API。
"""

import tempfile
import unittest
from typing import Any, Dict, List, Optional

from src.data.llm_client import LLMClient, LLMJsonParseError
from src.data.taxonomy_ai_suggester import TaxonomyAISuggester
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_resolver import TaxonomyResolver
from src.data.taxonomy_service import TaxonomyService


class _FakeLLMClient:
    """離線可控 Mock LLMClient（完整模擬 resolve_runtime_config / generate_json / sanitize_error_message）"""

    def __init__(
        self,
        *,
        has_key: bool = True,
        provider: str = "gemini",
        model: str = "gemini-3.5-flash-lite",
        response_payload: Any = None,
        raise_error: Optional[Exception] = None,
    ) -> None:
        self.has_key = has_key
        self.provider = provider
        self.model = model
        self.response_payload = response_payload
        self.raise_error = raise_error
        self.resolve_calls: List[Dict[str, Any]] = []
        self.generate_calls: List[Dict[str, Any]] = []

    def resolve_runtime_config(self, **kwargs: Any) -> Dict[str, Any]:
        self.resolve_calls.append(dict(kwargs))
        return {
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": kwargs.get("provider") or self.provider,
            "model": kwargs.get("model") or self.model,
            "has_key": self.has_key,
        }

    def generate_json(self, **kwargs: Any) -> Any:
        self.generate_calls.append(dict(kwargs))
        if self.raise_error is not None:
            raise self.raise_error
        if callable(self.response_payload):
            return self.response_payload(kwargs)
        return self.response_payload

    @staticmethod
    def sanitize_error_message(raw_error: Any, **kwargs: Any) -> str:
        return LLMClient.sanitize_error_message(raw_error, **kwargs)


class _FakeWorkspaceService:
    """隔離模擬 WorkspaceService（控制活躍狀態與教材／考卷白名單）"""

    def __init__(self) -> None:
        self.active: set = {"ws-alpha", "ws-beta"}
        self.materials: Dict[str, List[str]] = {
            "ws-alpha": ["mat-stat-pdf"],
            "ws-beta": ["mat-web-pdf"],
        }
        self.exams: Dict[str, List[str]] = {
            "ws-alpha": ["exam-stat-1"],
            "ws-beta": ["exam-web-1"],
        }

    def is_active_workspace(self, workspace_id: str) -> bool:
        return workspace_id in self.active

    def resolve_allowed_material_ids(self, workspace_id: str) -> List[str]:
        return list(self.materials.get(workspace_id, []))

    def resolve_allowed_exam_ids(self, workspace_id: str) -> List[str]:
        return list(self.exams.get(workspace_id, []))


class TestTaxonomyAISuggester(unittest.TestCase):
    """完整驗證 AI 分類建議、防幻覺證據閘門、深度尊重、隔離與抑制重複機制"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="studyflow_tax_ai_")
        self.repo = JsonTaxonomyRepository(storage_dir=self.tmp.name)
        self.ws_svc = _FakeWorkspaceService()
        self.tax_svc = TaxonomyService(
            repository=self.repo,
            workspace_validator=self.ws_svc.is_active_workspace,
        )
        self.resolver = TaxonomyResolver(self.tax_svc)

        self.materials_meta: Dict[str, Dict[str, Any]] = {
            "mat-stat-pdf": {
                "material_id": "mat-stat-pdf",
                "original_filename": "機率與條件機率.pdf",
                "file_type": "PDF",
                "subject": "統計學",
            },
            "mat-ds-docx": {
                "material_id": "mat-ds-docx",
                "original_filename": "Ch06_Stacks.docx",
                "file_type": "DOCX",
                "subject": "資料結構",
            },
            "mat-web-pdf": {
                "material_id": "mat-web-pdf",
                "original_filename": "lecture8_SQL_Injection.pdf",
                "file_type": "PDF",
                "subject": "網程",
            },
        }
        self.materials_content: Dict[str, Dict[str, Any]] = {
            "mat-stat-pdf": {
                "file_type": "PDF",
                "page_count": 2,
                "pages": [
                    {
                        "page": 1,
                        "text": "第三章 條件機率與貝氏定理：Conditional Probability 定義為 P(A|B) = P(A∩B)/P(B)。",
                    },
                    {
                        "page": 2,
                        "text": "貝氏定理 (Bayes Theorem) 用於在已知結果 B 發生下更新先驗機率。",
                    },
                ],
            },
            "mat-ds-docx": {
                "file_type": "DOCX",
                "sections": [
                    {
                        "index": 0,
                        "type": "paragraph",
                        "text": "Ch06 堆疊 (Stack) 是一種後進先出 (LIFO) 的線性資料結構，支援 push 與 pop。",
                    }
                ],
            },
            "mat-web-pdf": {
                "file_type": "PDF",
                "page_count": 1,
                "pages": [
                    {
                        "page": 1,
                        "text": "SQL Injection 攻擊原理與 Prepared Statement 參數化查詢防禦機制。",
                    }
                ],
            },
        }
        self.exams_meta: Dict[str, Dict[str, Any]] = {
            "exam-stat-1": {
                "id": "exam-stat-1",
                "filename": "113統計期中考.pdf",
                "subject": "統計學",
            },
            "exam-web-1": {
                "id": "exam-web-1",
                "filename": "113網程期末考.pdf",
                "subject": "網程",
            },
        }
        self.exams_questions: Dict[str, List[Dict[str, Any]]] = {
            "exam-stat-1": [
                {
                    "question_id": "q1",
                    "display_number": "1",
                    "content": "已知 P(B)=0.4 且 P(A∩B)=0.1，請利用條件機率公式求 P(A|B)。",
                }
            ],
            "exam-web-1": [
                {
                    "question_id": "q1",
                    "display_number": "1",
                    "content": "請說明如何防禦 SQL Injection 攻擊。",
                }
            ],
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _make_suggester(self, fake_llm: _FakeLLMClient) -> TaxonomyAISuggester:
        return TaxonomyAISuggester(
            taxonomy_service=self.tax_svc,
            taxonomy_resolver=self.resolver,
            workspace_service=self.ws_svc,
            material_lookup=lambda mid: self.materials_meta.get(mid),
            material_content_lookup=lambda mid: self.materials_content.get(mid),
            exam_lookup=lambda eid: self.exams_meta.get(eid),
            exam_questions_lookup=lambda eid: self.exams_questions.get(eid, []),
            llm_client=fake_llm,
        )

    def test_valid_material_evidence_creates_pending_suggestion_and_supports_review(self):
        subj = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        fake_llm = _FakeLLMClient(
            response_payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "統計學",
                "proposed_chapters": [
                    {
                        "name": "第三章 條件機率與貝氏定理",
                        "confidence": 0.92,
                        "evidence_refs": [
                            {
                                "source_type": "material",
                                "material_id": "mat-stat-pdf",
                                "page": 1,
                                "excerpt": "第三章 條件機率與貝氏定理",
                            }
                        ],
                    }
                ],
                "proposed_concepts": [
                    {
                        "name": "條件機率",
                        "chapter_name_ref": "第三章 條件機率與貝氏定理",
                        "confidence": 0.95,
                        "evidence_refs": [
                            {
                                "source_type": "material",
                                "material_id": "mat-stat-pdf",
                                "page": 1,
                                "excerpt": "Conditional Probability 定義為 P(A|B)",
                            }
                        ],
                    },
                    {
                        "name": "貝氏定理",
                        "chapter_name_ref": "第三章 條件機率與貝氏定理",
                        "confidence": 0.90,
                        "evidence_refs": [
                            {
                                "source_type": "material",
                                "material_id": "mat-stat-pdf",
                                "page": 2,
                                "excerpt": "貝氏定理 (Bayes Theorem)",
                            }
                        ],
                    },
                ],
                "overall_confidence": 0.92,
                "rationale": "依教材第 1–2 頁明確定義辨識",
                "evidence_refs": [
                    {"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "第三章 條件機率與貝氏定理"}
                ],
            }
        )
        suggester = self._make_suggester(fake_llm)
        res = suggester.suggest_for_material("mat-stat-pdf", subject_id=subj["subject_id"])

        self.assertEqual(res["status"], "suggested")
        self.assertEqual(res["effective_depth"], "full")
        sugg = res["suggestion"]
        self.assertEqual(sugg["status"], "pending")
        self.assertEqual(len(sugg["proposed_chapters"]), 1)
        self.assertEqual(len(sugg["proposed_concepts"]), 2)

        # 未審核前絕不污染正式分類節點
        self.assertEqual(self.tax_svc.list_chapters(subj["subject_id"]), [])
        self.assertEqual(self.tax_svc.list_concepts(subj["subject_id"]), [])

        # 使用者接受後才寫入正式節點
        reviewed = suggester.review_suggestion(sugg["suggestion_id"], "accepted")
        self.assertEqual(reviewed["confirmed_binding"]["classification_status"], "confirmed")
        self.assertEqual(len(self.tax_svc.list_chapters(subj["subject_id"])), 1)
        self.assertEqual(len(self.tax_svc.list_concepts(subj["subject_id"])), 2)

    def test_exam_chapter_mode_strips_concepts_and_question_text_evidence_works(self):
        subj = self.tax_svc.create_subject("統計學", taxonomy_depth="chapter")["subject"]
        # 即使 LLM 在 chapter 模式多回傳 proposed_concepts，閘門也必須強制剝除，不強迫更深層
        fake_llm = _FakeLLMClient(
            response_payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "統計學",
                "proposed_chapters": [
                    {
                        "name": "條件機率",
                        "confidence": 0.88,
                        "evidence_refs": [
                            {"source_type": "exam", "exam_id": "exam-stat-1", "question_id": "q1", "excerpt": "利用條件機率公式求 P(A|B)"}
                        ],
                    }
                ],
                "proposed_concepts": [
                    {
                        "name": "條件機率",
                        "confidence": 0.90,
                        "evidence_refs": [
                            {"source_type": "exam", "exam_id": "exam-stat-1", "question_id": "q1", "excerpt": "條件機率公式"}
                        ],
                    }
                ],
                "overall_confidence": 0.88,
                "evidence_refs": [
                    {"source_type": "exam", "exam_id": "exam-stat-1", "question_id": "q1", "excerpt": "利用條件機率公式求 P(A|B)"}
                ],
            }
        )
        suggester = self._make_suggester(fake_llm)
        res = suggester.suggest_for_exam("exam-stat-1", question_id="q1", subject_id=subj["subject_id"])
        self.assertEqual(res["status"], "suggested")
        self.assertEqual(len(res["suggestion"]["proposed_chapters"]), 1)
        self.assertEqual(res["suggestion"]["proposed_concepts"], [])

        # 明確提問來源測試（無指定科目、simple 深度 -> 只建議科目）
        fake_llm_q = _FakeLLMClient(
            response_payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "統計學",
                "proposed_chapters": [
                    {"name": "條件機率", "confidence": 0.9, "evidence_refs": [{"source_type": "question_text", "excerpt": "條件機率"}]}
                ],
                "proposed_concepts": [
                    {"name": "條件機率", "confidence": 0.9, "evidence_refs": [{"source_type": "question_text", "excerpt": "條件機率"}]}
                ],
                "overall_confidence": 0.85,
                "evidence_refs": [{"source_type": "question_text", "excerpt": "統計學中的條件機率"}],
            }
        )
        suggester_q = self._make_suggester(fake_llm_q)
        q_res = suggester_q.suggest_for_question(
            "conv-101",
            "請問統計學中的條件機率為什麼要除以 P(B)？",
            target_depth="simple",
        )
        self.assertEqual(q_res["status"], "suggested")
        self.assertEqual(q_res["suggestion"]["proposed_subject_name"], "統計學")
        # simple 模式絕不強迫產出章節或概念
        self.assertEqual(q_res["suggestion"]["proposed_chapters"], [])
        self.assertEqual(q_res["suggestion"]["proposed_concepts"], [])

    def test_simple_mode_with_existing_subject_does_not_force_deeper_layers(self):
        subj = self.tax_svc.create_subject("統計學", taxonomy_depth="simple")["subject"]
        fake_llm = _FakeLLMClient(response_payload={"should_not_be_called": True})
        suggester = self._make_suggester(fake_llm)

        res = suggester.suggest_for_material("mat-stat-pdf", subject_id=subj["subject_id"])
        self.assertEqual(res["status"], "no_suggestion")
        self.assertIsNone(res["suggestion"])
        self.assertEqual(len(fake_llm.generate_calls), 0)

    def test_insufficient_evidence_and_low_confidence_return_no_suggestion(self):
        subj = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]

        # 1. 提問內容過短 -> 不呼叫 LLM，直接回傳無建議
        fake_llm = _FakeLLMClient(response_payload={"should_not_run": True})
        suggester = self._make_suggester(fake_llm)
        short_res = suggester.suggest_for_question("conv-short", "什麼？", subject_id=subj["subject_id"])
        self.assertEqual(short_res["status"], "no_suggestion")
        self.assertEqual(len(fake_llm.generate_calls), 0)

        # 2. LLM 主動回報證據不足
        fake_llm_insuff = _FakeLLMClient(
            response_payload={
                "has_sufficient_evidence": False,
                "overall_confidence": 0.0,
                "proposed_chapters": [],
                "proposed_concepts": [],
                "evidence_refs": [],
            }
        )
        res_insuff = self._make_suggester(fake_llm_insuff).suggest_for_material(
            "mat-stat-pdf", subject_id=subj["subject_id"]
        )
        self.assertEqual(res_insuff["status"], "no_suggestion")

        # 3. 信心度低於門檻（0.45 < 0.65）-> 維持待分類不強行建議
        fake_llm_low = _FakeLLMClient(
            response_payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "統計學",
                "proposed_chapters": [
                    {
                        "name": "第三章 條件機率",
                        "confidence": 0.45,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "條件機率"}],
                    }
                ],
                "proposed_concepts": [],
                "overall_confidence": 0.45,
                "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "條件機率"}],
            }
        )
        res_low = self._make_suggester(fake_llm_low).suggest_for_material(
            "mat-stat-pdf", subject_id=subj["subject_id"]
        )
        self.assertEqual(res_low["status"], "no_suggestion")
        self.assertEqual(self.tax_svc.list_suggestions(global_only=True), [])

    def test_fabricated_page_source_id_excerpt_and_hallucinated_concepts_rejected(self):
        subj_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        subj_ds = self.tax_svc.create_subject("資料結構", taxonomy_depth="full")["subject"]

        # 案例 A：虛構頁碼（page=99）、虛構 material_id、捏造概念（馬可夫鏈 / Conditional Entropy）與偽造節錄
        fake_llm_halluc = _FakeLLMClient(
            response_payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "統計學",
                "proposed_chapters": [
                    {
                        "name": "第 99 章 馬可夫鏈",
                        "confidence": 0.95,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 99, "excerpt": "馬可夫鏈"}],
                    },
                    {
                        "name": "隨機過程",
                        "confidence": 0.95,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-fake-999", "page": 1, "excerpt": "隨機過程"}],
                    },
                ],
                "proposed_concepts": [
                    {
                        "name": "馬可夫鏈",
                        "confidence": 0.95,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "條件機率"}],
                    },
                    {
                        "name": "Conditional Entropy",
                        "confidence": 0.95,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "Conditional Probability"}],
                    },
                    {
                        "name": "條件機率",
                        "confidence": 0.95,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "這是一段教材完全沒寫過的虛構引文內容"}],
                    },
                ],
                "overall_confidence": 0.95,
                "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "條件機率"}],
            }
        )
        res_bad = self._make_suggester(fake_llm_halluc).suggest_for_material(
            "mat-stat-pdf", subject_id=subj_stat["subject_id"]
        )
        self.assertEqual(res_bad["status"], "no_suggestion")
        self.assertIsNone(res_bad["suggestion"])
        self.assertTrue(len(res_bad["rejected_reasons"]) >= 4)

        # 案例 B：DOCX 教材不可捏造 PDF 頁碼；部分字眼碰瓷（「線性回歸」對「線性資料結構」）必須被拒
        fake_llm_docx = _FakeLLMClient(
            response_payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "資料結構",
                "proposed_chapters": [
                    {
                        "name": "Ch06 堆疊",
                        "confidence": 0.9,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-ds-docx", "page": 1, "excerpt": "Ch06 堆疊"}],
                    }
                ],
                "proposed_concepts": [
                    {
                        "name": "線性回歸",
                        "confidence": 0.9,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-ds-docx", "section_index": 0, "excerpt": "線性資料結構"}],
                    },
                    {
                        "name": "堆疊",
                        "confidence": 0.92,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-ds-docx", "section_index": 0, "excerpt": "Ch06 堆疊 (Stack)"}],
                    },
                ],
                "overall_confidence": 0.91,
                "evidence_refs": [{"source_type": "material", "material_id": "mat-ds-docx", "section_index": 0, "excerpt": "Ch06 堆疊 (Stack)"}],
            }
        )
        res_docx = self._make_suggester(fake_llm_docx).suggest_for_material(
            "mat-ds-docx", subject_id=subj_ds["subject_id"]
        )
        self.assertEqual(res_docx["status"], "suggested")
        # 虛構 DOCX 頁碼的章節與碰瓷的「線性回歸」必須被剔除，僅留下真實有依據的「堆疊」
        self.assertEqual(res_docx["suggestion"]["proposed_chapters"], [])
        self.assertEqual([c["name"] for c in res_docx["suggestion"]["proposed_concepts"]], ["堆疊"])

    def test_cross_subject_and_cross_workspace_evidence_rejected(self):
        stat_global = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        stat_ws_a = self.tax_svc.create_subject("統計學", workspace_id="ws-alpha", taxonomy_depth="full")["subject"]

        fake_llm = _FakeLLMClient(response_payload={"should_not_run": True})
        suggester = self._make_suggester(fake_llm)

        # 1. 跨科目：目標科目為統計學，但給的是網程教材
        r_cross_subj = suggester.suggest_for_material("mat-web-pdf", subject_id=stat_global["subject_id"])
        self.assertEqual(r_cross_subj["status"], "rejected_invalid_scope")
        self.assertIn("跨科目", r_cross_subj["reason"])

        # 2. 跨 Workspace：ws-alpha 試圖引用只屬於 ws-beta 的教材與考卷
        r_cross_ws_mat = suggester.suggest_for_material(
            "mat-web-pdf", workspace_id="ws-alpha", subject_id=stat_ws_a["subject_id"]
        )
        self.assertEqual(r_cross_ws_mat["status"], "rejected_invalid_scope")
        self.assertIn("跨資料夾", r_cross_ws_mat["reason"])

        r_cross_ws_exam = suggester.suggest_for_exam(
            "exam-web-1", workspace_id="ws-alpha", subject_id=stat_ws_a["subject_id"]
        )
        self.assertEqual(r_cross_ws_exam["status"], "rejected_invalid_scope")
        self.assertIn("跨資料夾", r_cross_ws_exam["reason"])

        # 3. 不存在的 workspace_id / material_id / exam_id 必須被拒
        self.assertEqual(
            suggester.suggest_for_material("mat-stat-pdf", workspace_id="ws-ghost")["status"],
            "rejected_invalid_scope",
        )
        self.assertEqual(
            suggester.suggest_for_material("mat-nonexistent")["status"],
            "rejected_invalid_scope",
        )
        self.assertEqual(
            suggester.suggest_for_exam("exam-nonexistent")["status"],
            "rejected_invalid_scope",
        )

        # 4. 跨範圍 subject_id（全域科目用在 ws-alpha）必須被拒
        self.assertEqual(
            suggester.suggest_for_material(
                "mat-stat-pdf", workspace_id="ws-alpha", subject_id=stat_global["subject_id"]
            )["status"],
            "rejected_invalid_scope",
        )

        # 5. LLM 回應嘗試引用跨科教材 ID 或回報不同科目名稱必須被閘門攔截
        fake_llm_inject = _FakeLLMClient(
            response_payload={
                "has_sufficient_evidence": True,
                "proposed_subject_name": "網程",
                "proposed_chapters": [
                    {
                        "name": "SQL Injection",
                        "confidence": 0.9,
                        "evidence_refs": [{"source_type": "material", "material_id": "mat-web-pdf", "page": 1, "excerpt": "SQL Injection"}],
                    }
                ],
                "proposed_concepts": [],
                "overall_confidence": 0.9,
                "evidence_refs": [{"source_type": "material", "material_id": "mat-web-pdf", "page": 1, "excerpt": "SQL Injection"}],
            }
        )
        r_inject = self._make_suggester(fake_llm_inject).suggest_for_material(
            "mat-stat-pdf", subject_id=stat_global["subject_id"]
        )
        self.assertEqual(r_inject["status"], "no_suggestion")
        self.assertIsNone(r_inject["suggestion"])

    def test_user_locked_priority_and_ai_failure_graceful_degradation(self):
        subj = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]

        # 1. 使用者手動鎖定分類優先於 AI 建議
        fake_llm = _FakeLLMClient(response_payload={"should_not_run": True})
        suggester = self._make_suggester(fake_llm)
        locked_res = suggester.suggest_for_material(
            "mat-stat-pdf",
            subject_id=subj["subject_id"],
            existing_binding={"is_user_locked": True, "subject_id": subj["subject_id"]},
        )
        self.assertEqual(locked_res["status"], "skipped_user_locked")
        self.assertTrue(locked_res["can_continue_normally"])
        self.assertEqual(len(fake_llm.generate_calls), 0)

        # 2. 無 API Key -> 安全回傳 ai_unavailable，不影響主流程
        no_key_llm = _FakeLLMClient(has_key=False)
        res_nokey = self._make_suggester(no_key_llm).suggest_for_material(
            "mat-stat-pdf",
            subject_id=subj["subject_id"],
            ai_source="platform",
            provider="openai",  # platform 模式不應被呼叫端殘留 personal provider 覆蓋
            model="gpt-4o",
        )
        self.assertEqual(res_nokey["status"], "ai_unavailable")
        self.assertTrue(res_nokey["can_continue_normally"])
        # 確認 resolve_runtime_config(ai_source="platform") 未帶入殘留 personal provider/model
        self.assertEqual(no_key_llm.resolve_calls[0], {"ai_source": "platform"})

        # 3. AI 服務拋出錯誤（含敏感金鑰）-> 安全吞錯並遮罩金鑰，不崩潰、不污染分類
        err_llm = _FakeLLMClient(
            raise_error=RuntimeError("API failed with key sk-testsecret987654321 at https://api.example.com/v1")
        )
        res_err = self._make_suggester(err_llm).suggest_for_material(
            "mat-stat-pdf",
            subject_id=subj["subject_id"],
            ai_source="personal",
            provider="openai",
            personal_key="sk-testsecret987654321",
        )
        self.assertEqual(res_err["status"], "ai_unavailable")
        self.assertTrue(res_err["can_continue_normally"])
        self.assertNotIn("sk-testsecret987654321", res_err["reason"])
        self.assertNotIn("https://api.example.com", res_err["reason"])

        # 4. JSON 解析錯誤 -> 安全降級
        parse_err_llm = _FakeLLMClient(raise_error=LLMJsonParseError("bad json"))
        res_parse = self._make_suggester(parse_err_llm).suggest_for_material(
            "mat-stat-pdf", subject_id=subj["subject_id"]
        )
        self.assertEqual(res_parse["status"], "ai_unavailable")
        self.assertTrue(res_parse["can_continue_normally"])

    def test_rejected_suggestion_is_suppressed_and_pending_is_deduplicated(self):
        subj = self.tax_svc.create_subject("統計學", taxonomy_depth="full")["subject"]
        payload_cond = {
            "has_sufficient_evidence": True,
            "proposed_subject_name": "統計學",
            "proposed_chapters": [],
            "proposed_concepts": [
                {
                    "name": "條件機率",
                    "confidence": 0.9,
                    "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "條件機率"}],
                }
            ],
            "overall_confidence": 0.9,
            "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 1, "excerpt": "條件機率"}],
        }
        fake_llm = _FakeLLMClient(response_payload=payload_cond)
        suggester = self._make_suggester(fake_llm)

        # 第 1 次：正常建立 pending 建議
        first = suggester.suggest_for_material("mat-stat-pdf", subject_id=subj["subject_id"])
        self.assertEqual(first["status"], "suggested")
        first_id = first["suggestion"]["suggestion_id"]

        # 第 2 次（尚未審核）：回傳 duplicate_pending，不建立重複待審項目
        dup = suggester.suggest_for_material("mat-stat-pdf", subject_id=subj["subject_id"])
        self.assertEqual(dup["status"], "duplicate_pending")
        self.assertEqual(dup["suggestion"]["suggestion_id"], first_id)
        self.assertEqual(len(self.tax_svc.list_suggestions(global_only=True)), 1)

        # 使用者拒絕該建議
        suggester.review_suggestion(first_id, "rejected", resolution_note="暫不需要細分概念")
        self.assertEqual(self.tax_svc.list_concepts(subj["subject_id"]), [])

        # 第 3 次（相同來源與相同分類情境）：自動抑制，不再重複產生
        suppressed = suggester.suggest_for_material("mat-stat-pdf", subject_id=subj["subject_id"])
        self.assertEqual(suppressed["status"], "suppressed_rejected")
        self.assertIsNone(suppressed["suggestion"])
        self.assertEqual(suppressed["previous_suggestion_id"], first_id)
        self.assertEqual(len(self.tax_svc.list_suggestions(global_only=True)), 1)

        # 若針對同一教材辨識出全新不同概念（貝氏定理），仍可正常建議
        fake_llm.response_payload = {
            "has_sufficient_evidence": True,
            "proposed_subject_name": "統計學",
            "proposed_chapters": [],
            "proposed_concepts": [
                {
                    "name": "貝氏定理",
                    "confidence": 0.91,
                    "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 2, "excerpt": "貝氏定理"}],
                }
            ],
            "overall_confidence": 0.91,
            "evidence_refs": [{"source_type": "material", "material_id": "mat-stat-pdf", "page": 2, "excerpt": "貝氏定理"}],
        }
        new_one = suggester.suggest_for_material("mat-stat-pdf", subject_id=subj["subject_id"])
        self.assertEqual(new_one["status"], "suggested")
        self.assertEqual([c["name"] for c in new_one["suggestion"]["proposed_concepts"]], ["貝氏定理"])


if __name__ == "__main__":
    unittest.main()
