# test_chapter_review_service.py
"""StudyFlow AI 學習助教 Stage 2A：個人化章節複習後端核心 — 15 項隔離單元與端到端串接測試

所有測試皆執行於 tempfile.TemporaryDirectory 隔離目錄，並透過 patch 封鎖真實網路呼叫，
絕不觸碰正式 data/ 目錄、絕不呼叫真實雲端 API。
"""

import copy
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_question_generator_service import AIQuestionGeneratorService
from src.data.chapter_review_models import validate_chapter_review_bundle
from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import (
    ChapterReviewNotFoundError,
    ChapterReviewService,
    ChapterReviewValidationError,
)
from src.data.learning_diagnosis_service import LearningDiagnosisService
from src.data.llm_client import LLMClient
from src.data.practice_service import PracticeService
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_service import TaxonomyService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService


def _make_fake_llm(
    *,
    has_key: bool = True,
    config_error: str = "",
    provider: str = "gemini",
    model: str = "gemini-2.5-flash",
    responses=None,
):
    """建立不呼叫網路之隔離假 LLMClient（支援成功、部分失敗、全失敗、無 Key 與無效設定）"""
    call_log = []
    resp_list = list(responses) if responses is not None else []

    class _FakeLLM:
        calls = call_log

        @classmethod
        def resolve_runtime_config(cls, ai_source="platform", **kwargs):
            return {
                "ai_source": ai_source,
                "provider": provider,
                "model": model,
                "has_key": has_key and not config_error,
                "config_error": config_error or None,
            }

        @classmethod
        def sanitize_error_message(cls, msg, secret_key=None, **kwargs):
            return LLMClient.sanitize_error_message(msg, secret_key=secret_key)

        @classmethod
        def generate_json(
            cls,
            prompt,
            *,
            temperature=0.2,
            model=None,
            timeout=30,
            provider="gemini",
            api_key=None,
            max_tokens=None,
            expected_type=dict,
        ):
            call_log.append({
                "prompt": prompt,
                "provider": provider,
                "model": model,
                "api_key": api_key,
                "max_tokens": max_tokens,
            })
            idx = len(call_log) - 1
            if idx < len(resp_list):
                item = resp_list[idx]
                if isinstance(item, Exception):
                    raise item
                return item
            return {
                "chapter_learning_structure": {
                    "overview": "本章節建立條件機率與貝氏定理的完整推理架構。",
                    "source_unit_ids": ["U1"],
                    "learning_sequence": [
                        {"topic": "條件機率定義", "summary": "在事件 B 發生條件下求事件 A 機率", "source_unit_ids": ["U1"]},
                    ],
                    "concept_relationships": [
                        {
                            "from_concept": "條件機率",
                            "to_concept": "貝氏定理",
                            "relationship": "貝氏定理以條件機率與全機率法則進行事後機率更新",
                            "source_unit_ids": ["U1"],
                        }
                    ],
                },
                "core_concepts": [
                    {
                        "term": "條件機率",
                        "definition": "P(A|B) = P(A∩B) / P(B)，其中 P(B) > 0。",
                        "key_understanding": "樣本空間縮小為事件 B。",
                        "source_unit_ids": ["U1"],
                    }
                ],
                "important_formulas_and_calculations": [
                    {
                        "formula": "P(A|B) = P(A∩B) / P(B)",
                        "symbol_notes": "P(B) 為條件事件機率，必須大於 0",
                        "applicability": "已知事件 B 已發生時",
                        "calculation_example": "若 P(A∩B)=0.2, P(B)=0.5，則 P(A|B)=0.4",
                        "source_unit_ids": ["U1"],
                    }
                ],
                "common_misconceptions": [
                    {
                        "similar_concepts": "互斥事件 vs 獨立事件",
                        "difference": "互斥表示交集為空；獨立表示發生互不影響",
                        "common_error": "誤將互斥事件當成獨立事件",
                        "overlooked_conditions": "忽略 P(B) > 0 條件",
                        "source_unit_ids": ["U1"],
                    }
                ],
                "examples_and_applications": [
                    {
                        "title": "醫學篩檢陽性率範例",
                        "scenario": "已知盛行率與偽陽性率，求檢測陽性時真正患病機率",
                        "connection_to_concept": "直接套用貝氏定理更新事後機率",
                        "source_unit_ids": ["U1"],
                    }
                ],
                "weakness_guidance": [
                    {
                        "topic": "貝氏定理分母全機率拆解",
                        "reason": "錯題常漏算假陽性分支",
                        "suggested_action": "畫出樹狀圖再寫出分母兩項和",
                        "source_unit_ids": ["U1"],
                    }
                ],
            }

    return _FakeLLM


class TestChapterReviewService(unittest.TestCase):
    """Stage 2A 章節複習後端核心完整 15 項測試"""

    def setUp(self):
        self._net_patcher = patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("測試期間嚴禁發出任何真實網路／雲端 API 請求"),
        )
        self._net_patcher.start()

        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

        # 建立完整隔離的底層服務
        self.ws_repo = JsonWorkspaceRepository(os.path.join(self.root, "workspaces"))
        self.ws_service = WorkspaceService(repository=self.ws_repo)

        self.tax_repo = JsonTaxonomyRepository(os.path.join(self.root, "taxonomy"))
        self.tax_service = TaxonomyService(repository=self.tax_repo)

        self.wrong_service = WrongQuestionService(
            storage_file=os.path.join(self.root, "wrong_questions.json"),
            taxonomy_service=self.tax_service,
        )
        self.ai_practice_repo = JsonAIPracticeRepository(os.path.join(self.root, "ai_practice"))
        self.grading_service = AIGradingService()
        self.practice_service = PracticeService(
            answers_file=os.path.join(self.root, "question_answers.json"),
            records_file=os.path.join(self.root, "practice_records.json"),
            wrong_question_service=self.wrong_service,
            ai_practice_repository=self.ai_practice_repo,
            ai_grading_service=self.grading_service,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            exams_loader=lambda: [],
            questions_loader=lambda _eid: [],
        )
        self.diagnosis_service = LearningDiagnosisService(
            practice_service=self.practice_service,
            wrong_question_service=self.wrong_service,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: self.materials,
        )
        self.note_repo = JsonStudyNoteRepository(os.path.join(self.root, "study_notes"))
        self.review_repo = JsonChapterReviewRepository(os.path.join(self.root, "chapter_reviews"))

        # 建立標準測試科目與章節（全域 + full 深度）
        self.subj_stat = self.tax_service.create_subject(
            "統計學", workspace_id=None, taxonomy_depth="full"
        )["subject"]
        self.chap_prob = self.tax_service.create_chapter(
            self.subj_stat["subject_id"], "第4章 條件機率與貝氏定理"
        )["chapter"]
        self.concept_bayes = self.tax_service.create_concept(
            self.subj_stat["subject_id"],
            "貝氏定理",
            chapter_id=self.chap_prob["chapter_id"],
        )["concept"]

        # 教材中繼資料與解析內容（嚴格模擬 PDF 真實頁碼與 DOCX 段落／表格）
        self.materials = [
            {
                "material_id": "mat-pdf-stat-ch4",
                "title": "統計學第四章講義.pdf",
                "file_type": "pdf",
                "subject": "統計學",
                "chapter": "第4章 條件機率與貝氏定理",
                "taxonomy": {
                    "subject_id": self.subj_stat["subject_id"],
                    "subject_name": "統計學",
                    "chapter_id": self.chap_prob["chapter_id"],
                    "chapter_name": "第4章 條件機率與貝氏定理",
                },
            },
            {
                "material_id": "mat-docx-stat-ch4",
                "title": "貝氏定理補充筆記.docx",
                "file_type": "docx",
                "subject": "統計學",
                "chapter": "第4章 條件機率與貝氏定理",
                "taxonomy": {
                    "subject_id": self.subj_stat["subject_id"],
                    "subject_name": "統計學",
                    "chapter_id": self.chap_prob["chapter_id"],
                    "chapter_name": "第4章 條件機率與貝氏定理",
                },
            },
        ]
        self.contents = {
            "mat-pdf-stat-ch4": {
                "material_id": "mat-pdf-stat-ch4",
                "file_type": "pdf",
                "pages": [
                    {
                        "page": 12,
                        "text": "條件機率定義：P(A|B) = P(A∩B) / P(B)，前提條件為 P(B) > 0。注意不可混淆互斥與獨立事件。",
                    },
                    {
                        "page": 25,
                        "text": "貝氏定理：P(A|B) = P(B|A)P(A) / P(B)。範例：已知疾病盛行率 1%，檢測敏感度 95%，求陽性時患病機率。",
                    },
                    {
                        "page": 41,
                        "text": "全機率法則：P(B) = P(B|A)P(A) + P(B|A')P(A')。常見錯誤是忘記計算假陽性分支。",
                    },
                ],
            },
            "mat-docx-stat-ch4": {
                "material_id": "mat-docx-stat-ch4",
                "file_type": "docx",
                "sections": [
                    {"type": "heading", "index": 2, "style": "Heading 1", "text": "貝氏定理實務應用"},
                    {
                        "type": "paragraph",
                        "index": 5,
                        "text": "應用重點：先列出事前機率與條件機率，再計算分母全機率 P(B)。",
                    },
                    {
                        "type": "table",
                        "index": 9,
                        "rows": [["事件", "事前機率", "陽性條件機率"], ["患病 A", "0.01", "0.95"], ["未患病 A'", "0.99", "0.05"]],
                    },
                ],
            },
        }

    def tearDown(self):
        self._net_patcher.stop()
        self._tmp.cleanup()

    def _build_note_service(self, llm_cls=None):
        return StudyNoteService(
            repository=self.note_repo,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: self.materials,
            content_loader=lambda mid: self.contents.get(mid),
            llm_client=llm_cls or _make_fake_llm(has_key=False),
        )

    def _build_review_service(
        self,
        *,
        llm_cls=None,
        note_service=None,
        ai_gen_service=None,
        batch_char_limit=6000,
        max_units_per_batch=8,
        workspace_service="DEFAULT",
    ):
        ws_svc = self.ws_service if workspace_service == "DEFAULT" else workspace_service
        return ChapterReviewService(
            repository=self.review_repo,
            workspace_service=ws_svc,
            taxonomy_service=self.tax_service,
            study_note_service=note_service,
            wrong_question_service=self.wrong_service,
            practice_service=self.practice_service,
            diagnosis_service=self.diagnosis_service,
            ai_question_generator_service=ai_gen_service,
            materials_loader=lambda: self.materials,
            content_loader=lambda mid: self.contents.get(mid),
            llm_client=llm_cls or _make_fake_llm(),
            batch_char_limit=batch_char_limit,
            max_units_per_batch=max_units_per_batch,
        )

    # ==================== 1. 一般章節複習生成（6 大區塊＋原子儲存與復原） ====================
    def test_01_general_chapter_review_six_sections_and_persistence(self):
        svc = self._build_review_service(llm_cls=_make_fake_llm())
        bundle = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        rev = bundle["review"]
        rc = bundle["review_content"]

        self.assertEqual(rev["generation_mode"], "cloud_ai")
        self.assertEqual(rev["generation_status"], "completed")
        self.assertTrue(validate_chapter_review_bundle(bundle)["valid"])

        # 驗證 6 大必要區塊齊備
        self.assertTrue(rc["chapter_learning_structure"]["overview"])
        self.assertGreaterEqual(len(rc["chapter_learning_structure"]["learning_sequence"]), 1)
        self.assertGreaterEqual(len(rc["chapter_learning_structure"]["concept_relationships"]), 1)
        self.assertGreaterEqual(len(rc["core_concepts"]), 1)
        self.assertGreaterEqual(len(rc["important_formulas_and_calculations"]), 1)
        self.assertGreaterEqual(len(rc["common_misconceptions"]), 1)
        self.assertGreaterEqual(len(rc["examples_and_applications"]), 1)
        self.assertIn("personalization_mode", rc["personal_weakness_focus"])
        self.assertIn("## 1. 章節學習架構", rc["markdown_snapshot"])
        self.assertIn("## 6. 個人弱點加強", rc["markdown_snapshot"])

        # 驗證重新載入與損毀 index.json 自動復原
        reloaded = svc.get_review(rev["review_id"])
        self.assertEqual(reloaded["review"]["review_id"], rev["review_id"])

        with open(self.review_repo.index_file, "w", encoding="utf-8") as f:
            f.write("{corrupt-json")
        report = self.review_repo.verify_and_recover_index()
        self.assertTrue(report["repaired"])
        self.assertEqual(report["indexed_count"], 1)
        listed = svc.list_reviews(global_only=True)
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["review_id"], rev["review_id"])

    # ==================== 2. PDF 來源引用（嚴格採用真實頁碼） ====================
    def test_02_pdf_real_page_citations_never_array_index(self):
        fake_llm = _make_fake_llm(
            responses=[
                {
                    "chapter_learning_structure": {"overview": "涵蓋第 12、25、41 頁重點", "source_unit_ids": ["U1", "U2", "U3"]},
                    "core_concepts": [
                        {"term": "條件機率", "definition": "P(A|B)=P(A∩B)/P(B)", "source_unit_ids": ["U1"]},
                        {"term": "貝氏定理", "definition": "事後機率更新", "source_unit_ids": ["U2"]},
                        {"term": "全機率法則", "definition": "事件分割總和", "source_unit_ids": ["U3"]},
                    ],
                }
            ]
        )
        svc = self._build_review_service(llm_cls=fake_llm)
        bundle = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        pages = sorted(s["page"] for s in bundle["review_content"]["source_citations"])
        # 真實頁碼應為 12, 25, 41，絕不可是陣列索引 1, 2, 3
        self.assertEqual(pages, [12, 25, 41])
        self.assertTrue(all(s["verified"] is True for s in bundle["review_content"]["source_citations"]))

    # ==================== 3. DOCX 來源引用（段落／表格索引，絕不虛構頁碼） ====================
    def test_03_docx_section_citations_never_fabricate_page(self):
        fake_llm = _make_fake_llm(
            responses=[
                {
                    "chapter_learning_structure": {"overview": "DOCX 貝氏實務講義", "source_unit_ids": ["U1", "U2"]},
                    "core_concepts": [
                        {"term": "事前與事後機率", "definition": "依表格列示事前與陽性條件機率", "source_unit_ids": ["U2", "U3"]},
                    ],
                }
            ]
        )
        svc = self._build_review_service(llm_cls=fake_llm)
        bundle = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-docx-stat-ch4"],
        )
        cites = bundle["review_content"]["source_citations"]
        self.assertEqual(len(cites), 3)
        for s in cites:
            self.assertEqual(s["file_type"], "docx")
            self.assertIsNone(s["page"])
            self.assertIn(s["section_type"], ("heading", "paragraph", "table"))
            self.assertIn(s["section_index"], (2, 5, 9))
            self.assertNotIn("第", s["location_label"].replace("第 ", "").split("頁")[0] if "頁" in s["location_label"] else "")
            self.assertNotIn("頁", s["location_label"])

    # ==================== 4. 多份教材整合（PDF + DOCX 同時保留各自來源） ====================
    def test_04_multi_material_pdf_and_docx_integration(self):
        fake_llm = _make_fake_llm(
            responses=[
                {
                    "chapter_learning_structure": {"overview": "整合 PDF 與 DOCX", "source_unit_ids": ["U1", "U4"]},
                    "core_concepts": [
                        {"term": "條件機率公式", "definition": "來自 PDF p.12", "source_unit_ids": ["U1"]},
                        {"term": "實務機率表", "definition": "來自 DOCX 表格", "source_unit_ids": ["U6"]},
                    ],
                }
            ]
        )
        svc = self._build_review_service(llm_cls=fake_llm)
        bundle = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4", "mat-docx-stat-ch4"],
        )
        rc = bundle["review_content"]
        mat_ids = {m["material_id"] for m in rc["material_info"]}
        self.assertEqual(mat_ids, {"mat-pdf-stat-ch4", "mat-docx-stat-ch4"})

        cite_types = {s["file_type"] for s in rc["source_citations"]}
        self.assertEqual(cite_types, {"pdf", "docx"})
        pdf_pages = [s["page"] for s in rc["source_citations"] if s["file_type"] == "pdf"]
        docx_pages = [s["page"] for s in rc["source_citations"] if s["file_type"] == "docx"]
        self.assertEqual(pdf_pages, [12])
        self.assertTrue(all(p is None for p in docx_pages))

    # ==================== 5. 既有教材重點筆記整合（唯讀參考、不覆寫原筆記） ====================
    def test_05_saved_study_note_readonly_auxiliary_integration(self):
        note_svc = self._build_note_service()
        created_note = note_svc.generate_and_save_note(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
            title="我自訂的統計第四章筆記",
        )
        note_id = created_note["note_id"]
        note_svc.edit_note(
            note_id,
            title="我自訂的統計第四章筆記（已編輯）",
            edited_markdown="# 個人補充：貝氏一定要畫樹狀圖",
        )
        before_note = note_svc.get_note(note_id)

        fake_llm = _make_fake_llm()
        review_svc = self._build_review_service(llm_cls=fake_llm, note_service=note_svc)
        bundle = review_svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )

        # 驗證既有筆記已納入參考並送入 Prompt 輔助區塊
        ref_notes = bundle["review_content"]["referenced_notes"]
        self.assertEqual(len(ref_notes), 1)
        self.assertEqual(ref_notes[0]["note_id"], note_id)
        self.assertEqual(ref_notes[0]["version"], 2)
        self.assertTrue(ref_notes[0]["is_user_edited"])
        self.assertIn(note_id, bundle["review"]["referenced_note_ids"])
        self.assertIn("<AUXILIARY_STUDY_NOTES>", fake_llm.calls[0]["prompt"])
        self.assertIn("我自訂的統計第四章筆記（已編輯）", fake_llm.calls[0]["prompt"])

        # 驗證原筆記完全未被修改或覆寫
        after_note = note_svc.get_note(note_id)
        self.assertEqual(before_note["note"]["current_version"], after_note["note"]["current_version"])
        self.assertEqual(before_note["note"]["updated_at"], after_note["note"]["updated_at"])
        self.assertEqual(
            before_note["user_edited_content"]["markdown"],
            after_note["user_edited_content"]["markdown"],
        )

    # ==================== 6. 個人錯題整合（活動錯題納入，已掌握錯題排除） ====================
    def test_06_personal_wrong_question_integration(self):
        w_active = self.wrong_service.record_wrong_question(
            "ex-stat-01",
            "q-bayes-1",
            subject="統計學",
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            chapter_name="第4章 條件機率與貝氏定理",
            concept_ids=[self.concept_bayes["concept_id"]],
            concepts=["貝氏定理"],
            question_data={"stem": "已知盛行率 1%，檢測陽性時患病機率為何？"},
            topic="貝氏定理",
            mistake_reason="分母忘記加上假陽性分支",
        )["item"]
        w_mastered = self.wrong_service.record_wrong_question(
            "ex-stat-01",
            "q-cond-2",
            subject="統計學",
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            chapter_name="第4章 條件機率與貝氏定理",
            question_data={"stem": "基本條件機率公式定義"},
            topic="條件機率定義",
        )["item"]
        self.wrong_service.update_status(w_mastered["question_ref"], "已掌握")

        fake_llm = _make_fake_llm()
        svc = self._build_review_service(llm_cls=fake_llm)
        bundle = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        pw = bundle["review_content"]["personal_weakness_focus"]
        self.assertEqual(pw["personalization_mode"], "personalized")
        self.assertEqual(pw["learning_data_status"], "sufficient")
        self.assertEqual(len(pw["related_wrong_questions"]), 1)
        self.assertEqual(pw["related_wrong_questions"][0]["wrong_id"], w_active["wrong_id"])
        self.assertTrue(any("貝氏定理" in pt["topic"] for pt in pw["priority_topics"]))
        self.assertIn("分母忘記加上假陽性分支", fake_llm.calls[0]["prompt"])

    # ==================== 7. 學習診斷弱點整合 ====================
    def test_07_learning_diagnosis_weakness_integration(self):
        # 寫入 4 筆同章節練習紀錄（3 錯 1 對 -> LearningDiagnosisService 判定 weakness）
        doc = self.practice_service._load_records_doc()
        for idx in range(4):
            is_ok = idx == 0
            doc["records"].append({
                "record_id": f"rec-diag-{idx}",
                "exam_id": "ai_set_diag1",
                "question_id": f"q-{idx}",
                "question_ref": f"ai_set_diag1::q-{idx}",
                "question_source": "ai_generated",
                "practice_mode": "ai_practice",
                "grading_mode": "auto_graded",
                "status": "graded",
                "subject": "統計學",
                "subject_id": self.subj_stat["subject_id"],
                "chapter_id": self.chap_prob["chapter_id"],
                "chapter_name": "第4章 條件機率與貝氏定理",
                "chapter": "第4章 條件機率與貝氏定理",
                "concept_ids": [self.concept_bayes["concept_id"]],
                "concept_names": ["貝氏定理"],
                "concepts": ["貝氏定理"],
                "topic": "貝氏定理",
                "question_type": "mcq",
                "is_correct": is_ok,
                "score": 1.0 if is_ok else 0.0,
                "max_score": 1.0,
                "workspace_id": None,
                "answered_at": f"2026-12-10T10:0{idx}:00.000000Z",
                "created_at": f"2026-12-10T10:0{idx}:00.000000Z",
                "grading_result": {
                    "grading_status": "graded",
                    "error_analysis": "混淆條件機率與交集機率" if not is_ok else "",
                },
            })
        self.practice_service._save_records_doc(doc)

        svc = self._build_review_service(llm_cls=_make_fake_llm())
        bundle = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        pw = bundle["review_content"]["personal_weakness_focus"]
        self.assertEqual(pw["personalization_mode"], "personalized")
        self.assertGreaterEqual(len(pw["diagnosis_weaknesses"]), 1)
        self.assertTrue(any(d["diagnosis_status"] == "weakness" for d in pw["diagnosis_weaknesses"]))
        self.assertTrue(any(d["label"] == "貝氏定理" for d in pw["diagnosis_weaknesses"]))
        self.assertEqual(pw["chapter_stats"]["graded_attempt_count"], 4)
        self.assertEqual(pw["chapter_stats"]["accuracy_rate"], 25.0)

    # ==================== 8. 無錯題／資料不足／未作答誠實一般模式（絕不假稱精熟） ====================
    def test_08_no_wrong_unattempted_and_insufficient_data_honest_general_mode(self):
        svc = self._build_review_service(llm_cls=_make_fake_llm(has_key=False))

        # 情境 A：完全未作答
        b_unattempted = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        pw_a = b_unattempted["review_content"]["personal_weakness_focus"]
        self.assertEqual(pw_a["personalization_mode"], "general_review")
        self.assertEqual(pw_a["learning_data_status"], "unattempted")
        self.assertFalse(pw_a["chapter_stats"]["mastery_claimed"])

        # 情境 B：僅 2 筆有效作答 + 1 筆 needs_review（needs_review 不可算入有效樣本或正確率）
        doc = self.practice_service._load_records_doc()
        for idx in range(2):
            doc["records"].append({
                "record_id": f"rec-insuff-{idx}",
                "exam_id": "ai_set_insuff",
                "question_id": f"q-{idx}",
                "question_ref": f"ai_set_insuff::q-{idx}",
                "question_source": "ai_generated",
                "practice_mode": "ai_practice",
                "grading_mode": "auto_graded",
                "status": "graded",
                "subject": "統計學",
                "subject_id": self.subj_stat["subject_id"],
                "chapter_id": self.chap_prob["chapter_id"],
                "is_correct": True,
                "workspace_id": None,
            })
        doc["records"].append({
            "record_id": "rec-nr-1",
            "exam_id": "ai_set_insuff",
            "question_id": "q-nr",
            "question_ref": "ai_set_insuff::q-nr",
            "question_source": "ai_generated",
            "practice_mode": "ai_practice",
            "grading_mode": "needs_review",
            "status": "needs_review",
            "subject": "統計學",
            "subject_id": self.subj_stat["subject_id"],
            "chapter_id": self.chap_prob["chapter_id"],
            "is_correct": None,
            "workspace_id": None,
        })
        self.practice_service._save_records_doc(doc)

        b_insuff = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        pw_b = b_insuff["review_content"]["personal_weakness_focus"]
        self.assertEqual(pw_b["personalization_mode"], "general_review")
        self.assertEqual(pw_b["learning_data_status"], "insufficient_data")
        self.assertEqual(pw_b["chapter_stats"]["graded_attempt_count"], 2)
        self.assertEqual(pw_b["chapter_stats"]["needs_review_count"], 1)
        self.assertFalse(pw_b["chapter_stats"]["mastery_claimed"])

        # 情境 C：滿 3 筆全對且無錯題 -> 仍絕不可宣稱已精熟
        doc["records"].append({
            "record_id": "rec-ok-3",
            "exam_id": "ai_set_insuff",
            "question_id": "q-3",
            "question_ref": "ai_set_insuff::q-3",
            "question_source": "ai_generated",
            "practice_mode": "ai_practice",
            "grading_mode": "auto_graded",
            "status": "graded",
            "subject": "統計學",
            "subject_id": self.subj_stat["subject_id"],
            "chapter_id": self.chap_prob["chapter_id"],
            "is_correct": True,
            "workspace_id": None,
        })
        self.practice_service._save_records_doc(doc)

        b_no_wrong = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        pw_c = b_no_wrong["review_content"]["personal_weakness_focus"]
        self.assertEqual(pw_c["personalization_mode"], "general_review")
        self.assertEqual(pw_c["learning_data_status"], "no_wrong_but_not_mastered")
        self.assertFalse(pw_c["chapter_stats"]["mastery_claimed"])
        self.assertIn("不會僅因無錯題", pw_c["status_notice"])

    # ==================== 9. 彈性分類深度相容（simple / chapter / full 與跨科目守衛） ====================
    def test_09_taxonomy_depths_simple_chapter_full_and_cross_subject_guard(self):
        # simple 深度科目（不建立任何 chapter）
        subj_simple = self.tax_service.create_subject("線性代數", workspace_id=None, taxonomy_depth="simple")["subject"]
        # chapter 深度科目
        subj_chap = self.tax_service.create_subject("作業系統", workspace_id=None, taxonomy_depth="chapter")["subject"]
        chap_os = self.tax_service.create_chapter(subj_chap["subject_id"], "第3章 行程排程")["chapter"]

        self.materials.extend([
            {
                "material_id": "mat-la-simple",
                "title": "線性代數向量空間.pdf",
                "file_type": "pdf",
                "subject": "線性代數",
                "taxonomy": {"subject_id": subj_simple["subject_id"], "subject_name": "線性代數"},
            },
            {
                "material_id": "mat-os-ch3",
                "title": "作業系統排程.pdf",
                "file_type": "pdf",
                "subject": "作業系統",
                "chapter": "第3章 行程排程",
                "taxonomy": {
                    "subject_id": subj_chap["subject_id"],
                    "subject_name": "作業系統",
                    "chapter_id": chap_os["chapter_id"],
                    "chapter_name": "第3章 行程排程",
                },
            },
        ])
        self.contents["mat-la-simple"] = {
            "material_id": "mat-la-simple",
            "file_type": "pdf",
            "pages": [{"page": 3, "text": "向量空間定義：需滿足加法封閉性與純量乘法封閉性。"}],
        }
        self.contents["mat-os-ch3"] = {
            "material_id": "mat-os-ch3",
            "file_type": "pdf",
            "pages": [{"page": 7, "text": "Round Robin 排程：每個行程輪流獲得固定時間片 quantum。"}],
        }

        svc = self._build_review_service(llm_cls=_make_fake_llm(has_key=False))

        # simple 模式：無 chapter_id 也能順利生成
        b_simple = svc.generate_chapter_review(subject_id=subj_simple["subject_id"])
        self.assertEqual(b_simple["review"]["taxonomy_depth"], "simple")
        self.assertIsNone(b_simple["review"]["chapter_id"])

        # chapter 模式：正確綁定 chapter_id
        b_chap = svc.generate_chapter_review(
            subject_id=subj_chap["subject_id"],
            chapter_id=chap_os["chapter_id"],
        )
        self.assertEqual(b_chap["review"]["taxonomy_depth"], "chapter")
        self.assertEqual(b_chap["review"]["chapter_id"], chap_os["chapter_id"])

        # 跨科目 chapter_id 必須被拒絕
        with self.assertRaises(ChapterReviewValidationError):
            svc.generate_chapter_review(
                subject_id=subj_chap["subject_id"],
                chapter_id=self.chap_prob["chapter_id"],
            )

    # ==================== 10. Workspace 隔離測試 ====================
    def test_10_workspace_isolation_blocks_cross_workspace_access(self):
        ws_a = self.ws_service.create_workspace("統計課程 A")["workspace"]["workspace_id"]
        ws_b = self.ws_service.create_workspace("空課程 B")["workspace"]["workspace_id"]
        self.ws_service.add_material_to_workspace(
            ws_a, "mat-pdf-stat-ch4", material_exists_validator=lambda mid: mid in self.contents
        )

        svc = self._build_review_service(llm_cls=_make_fake_llm(has_key=False))

        # 1. 空 Workspace 拒絕生成
        with self.assertRaises(ChapterReviewValidationError):
            svc.generate_chapter_review(workspace_id=ws_b, subject="統計學")

        # 2. 跨 Workspace 夾帶未連結教材必須拒絕
        with self.assertRaises(ChapterReviewValidationError):
            svc.generate_chapter_review(
                workspace_id=ws_a,
                subject="統計學",
                material_ids=["mat-docx-stat-ch4"],
            )

        # 3. 缺少 WorkspaceService 時指定 workspace_id 必須 fail-closed
        svc_no_ws = self._build_review_service(workspace_service=None)
        with self.assertRaises(ChapterReviewValidationError):
            svc_no_ws.generate_chapter_review(workspace_id=ws_a, subject="統計學")

        # 4. ws_a 建立的複習不可由 ws_b 或全域讀取／刪除
        b_a = svc.generate_chapter_review(workspace_id=ws_a, subject="統計學")
        rid = b_a["review"]["review_id"]
        with self.assertRaises(ChapterReviewNotFoundError):
            svc.get_review(rid, workspace_id=ws_b)
        with self.assertRaises(ChapterReviewNotFoundError):
            svc.get_review(rid, workspace_id=None)
        with self.assertRaises(ChapterReviewNotFoundError):
            svc.delete_review(rid, workspace_id=ws_b)
        self.assertEqual(len(svc.list_reviews(workspace_id=ws_b)), 0)
        self.assertEqual(len(svc.list_reviews(global_only=True)), 0)
        self.assertEqual(len(svc.list_reviews(workspace_id=ws_a)), 1)

    # ==================== 11. 多使用者（owner_user_id）隔離測試 ====================
    def test_11_multi_user_owner_isolation(self):
        svc = self._build_review_service(llm_cls=_make_fake_llm(has_key=False))

        # Alice 建立全域章節複習
        b_alice = svc.generate_chapter_review(
            owner_user_id="user-alice",
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        rid_alice = b_alice["review"]["review_id"]

        # Bob 看不到、讀不到、刪不掉 Alice 的章節複習
        self.assertEqual(len(svc.list_reviews(global_only=True, owner_user_id="user-bob")), 0)
        self.assertEqual(len(svc.list_reviews(global_only=True, owner_user_id="user-alice")), 1)
        with self.assertRaises(ChapterReviewNotFoundError):
            svc.get_review(rid_alice, owner_user_id="user-bob")
        with self.assertRaises(ChapterReviewNotFoundError):
            svc.delete_review(rid_alice, owner_user_id="user-bob")
        with self.assertRaises(ChapterReviewNotFoundError):
            svc.generate_review_practice(rid_alice, owner_user_id="user-bob")

        # 驗證 Bob 存取 Alice 擁有的 Workspace 亦被阻擋
        ws_alice = self.ws_service.create_workspace("Alice 專屬統計資料夾")["workspace"]["workspace_id"]
        self.ws_service.add_material_to_workspace(
            ws_alice, "mat-pdf-stat-ch4", material_exists_validator=lambda mid: mid in self.contents
        )
        ws_bundle = self.ws_repo.load_workspace(ws_alice)
        ws_bundle["workspace"]["owner_user_id"] = "user-alice"
        self.ws_repo.save_workspace(ws_bundle)

        with self.assertRaises(ChapterReviewValidationError):
            svc.generate_chapter_review(
                workspace_id=ws_alice,
                owner_user_id="user-bob",
                subject="統計學",
            )

    # ==================== 12. 練習題生成與章節對應＋AI 不可用誠實回報 ====================
    def test_12_generate_review_practice_matches_chapter_and_honest_ai_unavailable(self):
        captured_calls = []

        class _StubAIGen:
            def __init__(self, mode="ok"):
                self.mode = mode

            def generate_practice_set(self, **kwargs):
                captured_calls.append(kwargs)
                if self.mode == "unavailable":
                    return {
                        "status": "ai_unavailable",
                        "message": "平台尚未設定雲端 AI 金鑰，無法產生 AI 練習題",
                        "set_meta": None,
                        "questions": [],
                    }
                return {
                    "status": "completed",
                    "message": "已成功生成 2 題章節複習練習題",
                    "set_meta": {"ai_set_id": "aiset-rev-001", "subject": kwargs["subject"]},
                    "questions": [
                        {"ai_question_id": "aq-1", "question_type": "mcq", "stem": "條件機率題"},
                        {"ai_question_id": "aq-2", "question_type": "mcq", "stem": "貝氏定理題"},
                    ],
                    "quality_report": {"accepted_count": 2},
                }

        # 先加入一筆錯題確認焦點與難度傳遞
        self.wrong_service.record_wrong_question(
            "ex-1",
            "q-1",
            subject="統計學",
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            topic="貝氏定理",
            question_data={"stem": "貝氏定理求事後機率"},
        )

        svc_ok = self._build_review_service(llm_cls=_make_fake_llm(), ai_gen_service=_StubAIGen("ok"))
        rev_bundle = svc_ok.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        rid = rev_bundle["review"]["review_id"]

        prac = svc_ok.generate_review_practice(rid, count=2, question_types=["mcq"])
        self.assertEqual(prac["status"], "completed")
        self.assertEqual(prac["ai_set_id"], "aiset-rev-001")
        self.assertEqual(len(prac["questions"]), 2)

        # 驗證傳給 AIQuestionGeneratorService 的科目、章節、教材與弱點焦點完全一致
        self.assertEqual(captured_calls[0]["subject_id"], self.subj_stat["subject_id"])
        self.assertEqual(captured_calls[0]["chapter_id"], self.chap_prob["chapter_id"])
        self.assertEqual(captured_calls[0]["material_ids"], ["mat-pdf-stat-ch4"])
        self.assertEqual(captured_calls[0]["ai_source"], "platform")
        self.assertIn("貝氏定理", captured_calls[0]["unit_or_concept"])

        # 驗證 linked_practice_sets 已持久化進主檔
        reloaded = svc_ok.get_review(rid)
        self.assertEqual(len(reloaded["linked_practice_sets"]), 1)
        self.assertEqual(reloaded["linked_practice_sets"][0]["ai_set_id"], "aiset-rev-001")

        # 驗證 AI 不可用時誠實回傳 ai_unavailable 且提供既有錯題重練資訊（絕不假造題目）
        svc_unavail = self._build_review_service(
            llm_cls=_make_fake_llm(has_key=False),
            ai_gen_service=_StubAIGen("unavailable"),
        )
        prac_unavail = svc_unavail.generate_review_practice(rid, count=2)
        self.assertEqual(prac_unavail["status"], "ai_unavailable")
        self.assertIsNone(prac_unavail["ai_set_id"])
        self.assertEqual(prac_unavail["questions"], [])
        self.assertEqual(len(prac_unavail["fallback_wrong_questions"]), 1)

    # ==================== 13. 作答端到端連動：PracticeService + WrongQuestionService + LearningDiagnosisService ====================
    def test_13_end_to_end_practice_answer_links_wrong_book_and_diagnosis(self):
        # 建立真實 AIQuestionGeneratorService（注入 mock LLMClient 回傳可通過四重驗證閘門的單選題）
        valid_q_payload = {
            "questions": [
                {
                    "question_type": "選擇題",
                    "difficulty": "中等",
                    "stem": "某課堂調查顯示 P(A∩B) = 0.20 且 P(B) = 0.50，試問條件機率 P(A|B) 之值為何？",
                    "options": ["A) 0.10", "B) 0.40", "C) 0.50", "D) 0.70"],
                    "correct_answer": "B",
                    "answer_format": "mcq_option",
                    "solution_steps": [
                        "寫出條件機率公式 P(A|B) = P(A∩B) / P(B)",
                        "代入 0.20 / 0.50 = 0.40，故正確答案為 B",
                    ],
                    "explanation": "依講義第 12 頁公式 P(A|B) = P(A∩B)/P(B) = 0.20 / 0.50 = 0.40。",
                    "grading_rubric": {
                        "key_points": ["正確套用條件機率公式 P(A|B)=P(A∩B)/P(B)", "求得 0.40"],
                        "common_mistakes": ["誤把交集與條件機率相乘"],
                        "acceptable_variants": ["B"],
                    },
                    "concepts": ["條件機率"],
                    "material_citations": [
                        {
                            "material_id": "mat-pdf-stat-ch4",
                            "page": 12,
                            "section_index": None,
                            "excerpt": "條件機率定義：P(A|B) = P(A∩B) / P(B)",
                        }
                    ],
                }
            ]
        }

        class _GenLLM:
            @classmethod
            def resolve_runtime_config(cls, ai_source="platform", **kwargs):
                return {"ai_source": ai_source, "provider": "gemini", "model": "gemini-2.5-flash", "has_key": True}

            @classmethod
            def generate_json(cls, prompt, **kwargs):
                if "<QUESTION_TO_SOLVE>" in prompt:
                    return {
                        "solvable": True,
                        "unique_answer": True,
                        "independent_answer": "B",
                        "verification_expression": "0.20 / 0.50",
                        "ambiguity_notes": "",
                    }
                return copy.deepcopy(valid_q_payload)

            @classmethod
            def sanitize_error_message(cls, msg, **kwargs):
                return LLMClient.sanitize_error_message(msg)

        real_gen = AIQuestionGeneratorService(
            repository=self.ai_practice_repo,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: self.materials,
            material_content_loader=lambda mid: self.contents.get(mid),
            exams_loader=lambda: [],
            questions_loader=lambda _eid: [],
            llm_client=_GenLLM,
        )

        svc = self._build_review_service(llm_cls=_make_fake_llm(), ai_gen_service=real_gen)
        rev_bundle = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        rid = rev_bundle["review"]["review_id"]

        prac = svc.generate_review_practice(
            rid,
            count=1,
            difficulty="中等",
            question_types=["選擇題"],
        )
        self.assertIn(prac["status"], ("success", "completed", "partial"))
        ai_set_id = prac["ai_set_id"]
        ai_qid = prac["questions"][0]["ai_question_id"]

        # 拒絕未綁定於此章節複習的 ai_set_id
        with self.assertRaises(ChapterReviewValidationError):
            svc.submit_review_practice_answer(rid, "aiset-unrelated-999", ai_qid, "A")

        # 學生故意答錯（選 A，正確為 B）-> 驗證自動批改、寫入練習紀錄、自動加入錯題本、並反映在學習診斷
        sub = svc.submit_review_practice_answer(rid, ai_set_id, ai_qid, "A")
        self.assertFalse(sub["record"]["is_correct"])
        self.assertIsNotNone(sub.get("wrong_question"))

        records = self.practice_service.list_practice_records(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            global_only=True,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["ai_set_id"], ai_set_id)
        self.assertFalse(records[0]["is_correct"])

        wrongs = self.wrong_service.list_wrong_questions(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            global_only=True,
        )
        self.assertEqual(len(wrongs), 1)
        self.assertEqual(wrongs[0]["chapter_id"], self.chap_prob["chapter_id"])

        diag = self.diagnosis_service.diagnose(
            subject_id=self.subj_stat["subject_id"],
            global_only=True,
        )
        self.assertEqual(diag["overview"]["completed_graded_count"], 1)
        self.assertEqual(diag["overview"]["wrong_book_total"], 1)
        self.assertEqual(diag["overview"]["wrong_count"], 1)

    # ==================== 14. AI 部分失敗／全失敗／無效設定／防虛構來源／密鑰遮罩 ====================
    def test_14_ai_partial_failure_full_failure_invalid_config_and_secret_redaction(self):
        # A. 部分批次失敗（3 頁拆 3 批，第 2 批拋出含 API Key 的例外）+ 虛構 source_unit_ids=["U999"]
        secret_err = RuntimeError("Bearer sk-secret-token-1234567890 upstream 503 timeout")
        partial_llm = _make_fake_llm(
            responses=[
                {
                    "chapter_learning_structure": {"overview": "第一批摘要", "source_unit_ids": ["U1"]},
                    "core_concepts": [
                        {"term": "虛構來源項目", "definition": "應被標為 unverified", "source_unit_ids": ["U999"]},
                    ],
                },
                secret_err,
                {
                    "chapter_learning_structure": {"overview": "第三批摘要", "source_unit_ids": ["U3"]},
                },
            ]
        )
        svc_partial = self._build_review_service(llm_cls=partial_llm, max_units_per_batch=1)
        b_partial = svc_partial.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        self.assertEqual(b_partial["review"]["generation_mode"], "cloud_ai_partial")
        self.assertEqual(b_partial["review"]["generation_status"], "partial_completed")
        self.assertEqual(b_partial["review"]["ai_info"]["failed_batches"], 1)
        self.assertIn("部分完成", b_partial["review"]["generation_notice"])
        # 驗證 API Key 已被遮罩，絕未寫入磁碟或錯誤詳情
        dumped = json.dumps(b_partial, ensure_ascii=False)
        self.assertNotIn("sk-secret-token-1234567890", dumped)
        # 驗證虛構 U999 被降為 unverified 且 sources 為空
        hallucinated = b_partial["review_content"]["core_concepts"][0]
        self.assertEqual(hallucinated["citation_status"], "unverified")
        self.assertEqual(hallucinated["sources"], [])
        self.assertGreaterEqual(b_partial["review_content"]["unverified_items_count"], 1)

        # B. 全部批次失敗 -> 本地規則降級（清楚標示，絕不冒充雲端 AI）
        all_fail_llm = _make_fake_llm(responses=[RuntimeError("500"), RuntimeError("500"), RuntimeError("500")])
        svc_fail = self._build_review_service(llm_cls=all_fail_llm, max_units_per_batch=1)
        b_fail = svc_fail.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        self.assertEqual(b_fail["review"]["generation_mode"], "local_rule_fallback")
        self.assertEqual(b_fail["review"]["generation_status"], "local_fallback_api_error")
        self.assertFalse(b_fail["review"]["ai_info"]["used_cloud_ai"])
        self.assertIn("本地規則章節複習", b_fail["review"]["generation_notice"])

        # C. 無效平台設定 -> fail-closed（絕不呼叫 generate_json）
        bad_cfg_llm = _make_fake_llm(config_error="無效的 STUDYFLOW_PLATFORM_PROVIDER: unknown")
        svc_bad = self._build_review_service(llm_cls=bad_cfg_llm)
        b_bad = svc_bad.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        self.assertEqual(b_bad["review"]["generation_status"], "local_fallback_config_error")
        self.assertEqual(len(bad_cfg_llm.calls), 0)

    # ==================== 15. 缺少教材／空白內容錯誤處理＋刪除複習不影響原教材與筆記 ====================
    def test_15_missing_empty_material_error_and_delete_preserves_materials_and_notes(self):
        self.materials.append({
            "material_id": "mat-empty-pdf",
            "title": "空白掃描講義.pdf",
            "file_type": "pdf",
            "subject": "統計學",
            "taxonomy": {"subject_id": self.subj_stat["subject_id"], "subject_name": "統計學"},
        })
        self.contents["mat-empty-pdf"] = {
            "material_id": "mat-empty-pdf",
            "file_type": "pdf",
            "pages": [{"page": 1, "text": "   "}],
        }

        note_svc = self._build_note_service()
        saved_note = note_svc.generate_and_save_note(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        svc = self._build_review_service(llm_cls=_make_fake_llm(has_key=False), note_service=note_svc)

        # 不存在的教材 ID
        with self.assertRaises(ChapterReviewValidationError):
            svc.generate_chapter_review(subject_id=self.subj_stat["subject_id"], material_ids=["mat-nonexistent"])

        # 空白未解析教材（不可憑空編造複習）
        with self.assertRaises(ChapterReviewValidationError):
            svc.generate_chapter_review(subject_id=self.subj_stat["subject_id"], material_ids=["mat-empty-pdf"])

        # 無效頁碼範圍
        with self.assertRaises(ChapterReviewValidationError):
            svc.generate_chapter_review(
                subject_id=self.subj_stat["subject_id"],
                material_ids=["mat-pdf-stat-ch4"],
                page_range=(30, 10),
            )
        self.assertEqual(len(svc.list_reviews(global_only=True)), 0)

        # 建立後刪除章節複習：軟刪除成功，但原始教材清單與既有 StudyNote 完好無缺
        mats_before = copy.deepcopy(self.materials)
        created = svc.generate_chapter_review(
            subject_id=self.subj_stat["subject_id"],
            chapter_id=self.chap_prob["chapter_id"],
            material_ids=["mat-pdf-stat-ch4"],
        )
        rid = created["review"]["review_id"]
        del_res = svc.delete_review(rid)
        self.assertTrue(del_res["deleted"])
        with self.assertRaises(ChapterReviewNotFoundError):
            svc.get_review(rid)
        self.assertEqual(self.materials, mats_before)
        self.assertEqual(note_svc.get_note(saved_note["note_id"])["note"]["status"], "active")


if __name__ == "__main__":
    unittest.main()
