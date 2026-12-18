# test_taxonomy_downstream_b24.py
"""StudyFlow Phase B — Step B2-4 下游學習模組彈性分類整合測試套件

嚴格隔離規範：
1. 所有測試均於 TemporaryDirectory 隔離環境執行，絕不碰觸正式 data/ 目錄。
2. 全面以 Mock LLM + 攔截 urllib.request.urlopen 確保零雲端 API 呼叫。
3. 完整驗證 18 項核心場景（同名章節不碰撞、Workspace 隔離、simple/chapter/full 深度、
   使用者優先、未分類相容、錯題繼承與歷程、診斷正式 ID、讀書計畫無誤改他科任務、
   舊資料零遺失相容、無 API Key 離線流程、教師風格預設不參考與嚴格範圍守衛）。
"""

import json
import os
import tempfile
import unittest
from datetime import date, timedelta
from unittest.mock import patch

from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.ai_question_generator_service import (
    AIQuestionGeneratorError,
    AIQuestionGeneratorService,
)
from src.data.learning_diagnosis_service import (
    LearningDiagnosisService,
    UNCLASSIFIED_CHAPTER,
    UNCLASSIFIED_CONCEPT,
)
from src.data.practice_service import PracticeService
from src.data.study_plan_models import build_study_task
from src.data.study_plan_repository import JsonStudyPlanRepository
from src.data.study_plan_service import StudyPlanService, StudyPlanValidationError
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_service import TaxonomyService
from src.data.teacher_style_repository import JsonTeacherStyleRepository
from src.data.teacher_style_service import (
    TeacherStyleService,
    TeacherStyleValidationError,
)
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import (
    WrongQuestionService,
    WrongQuestionValidationError,
)


def _block_network(*args, **kwargs):
    raise AssertionError("測試期間禁止呼叫真實雲端網路 API (urllib.request.urlopen)")


def _make_mock_llm_for_questions(questions_payload):
    """建立回傳固定 JSON 題組的 Mock LLMClient（零真實網路呼叫）"""

    class _MockLLM:
        @staticmethod
        def resolve_runtime_config(
            *,
            ai_source="platform",
            provider=None,
            model=None,
            personal_key="",
            custom_model="",
        ):
            return {
                "has_key": True,
                "ai_source": ai_source,
                "provider": "gemini",
                "model": "mock-gemini-flash",
                "api_key": "mock-key-never-persisted",
                "error": None,
            }

        @staticmethod
        def generate_json(*args, **kwargs):
            return {"questions": questions_payload}

        @staticmethod
        def generate(*args, **kwargs):
            return json.dumps({"questions": questions_payload}, ensure_ascii=False)

    return _MockLLM


class TestTaxonomyDownstreamB24(unittest.TestCase):
    """Phase B — Step B2-4 六大下游模組彈性分類與 Workspace 隔離整合測試"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self._net_patcher = patch("urllib.request.urlopen", side_effect=_block_network)
        self._net_patcher.start()

        # 1. Workspace Service
        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.root, "workspaces"),
            auto_recover=False,
        )
        self.ws_service = WorkspaceService(repository=self.ws_repo)

        # 2. Taxonomy Service
        self.tax_repo = JsonTaxonomyRepository(
            storage_dir=os.path.join(self.root, "taxonomy"),
            auto_recover=False,
        )
        self.tax_service = TaxonomyService(
            repository=self.tax_repo,
            workspace_validator=self.ws_service.is_active_workspace,
        )

        # 3. 模擬記憶體內教材與考題資料庫（絕不碰觸 data/）
        self.materials_db = []
        self.material_contents_db = {}
        self.exams_db = []
        self.questions_db = {}

        # 4. TeacherStyleService
        self.style_repo = JsonTeacherStyleRepository(
            storage_dir=os.path.join(self.root, "teacher_styles"),
            auto_recover=False,
        )
        self.style_service = TeacherStyleService(
            repository=self.style_repo,
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
            workspace_exam_ids_resolver=self.ws_service.resolve_allowed_exam_ids,
            taxonomy_service=self.tax_service,
        )

        # 5. AIPracticeRepository
        self.ai_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.root, "ai_practice"),
            auto_recover=False,
        )

        # 6. WrongQuestionService & PracticeService
        self.wrong_service = WrongQuestionService(
            storage_file=os.path.join(self.root, "wrong_questions.json"),
            taxonomy_service=self.tax_service,
        )
        self.grading_service = AIGradingService()
        self.practice_service = PracticeService(
            answers_file=os.path.join(self.root, "question_answers.json"),
            records_file=os.path.join(self.root, "practice_records.json"),
            wrong_question_service=self.wrong_service,
            ai_practice_repository=self.ai_repo,
            ai_grading_service=self.grading_service,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
        )

        # 7. LearningDiagnosisService
        self.diag_service = LearningDiagnosisService(
            practice_service=self.practice_service,
            wrong_question_service=self.wrong_service,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: list(self.materials_db),
        )

        # 8. StudyPlanService
        self.plan_repo = JsonStudyPlanRepository(
            storage_dir=os.path.join(self.root, "study_plans"),
            auto_recover=False,
        )
        self.plan_service = StudyPlanService(
            repository=self.plan_repo,
            workspace_service=self.ws_service,
            diagnosis_service=self.diag_service,
            practice_service=self.practice_service,
            wrong_question_service=self.wrong_service,
            teacher_style_service=self.style_service,
            taxonomy_service=self.tax_service,
            materials_loader=lambda: list(self.materials_db),
            material_content_loader=lambda mid: dict(self.material_contents_db.get(mid, {})),
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
        )

    def tearDown(self) -> None:
        self._net_patcher.stop()
        self._tmp.cleanup()

    def _add_material(
        self,
        *,
        material_id,
        subject,
        title,
        chapter="",
        text_content,
        subject_id=None,
        chapter_id=None,
        workspace_id=None,
    ):
        mat = {
            "material_id": material_id,
            "subject": subject,
            "subject_id": subject_id,
            "chapter": chapter,
            "chapter_id": chapter_id,
            "title": title,
            "original_filename": f"{title}.pdf",
            "stored_filename": f"{material_id}.pdf",
            "page_count": 2,
            "file_type": "pdf",
        }
        self.materials_db.append(mat)
        self.material_contents_db[material_id] = {
            "pages": [
                {"page": 1, "text": text_content},
                {"page": 2, "text": f"{text_content} 補充說明與範例推導。"},
            ]
        }
        if workspace_id:
            self.ws_service.add_material_to_workspace(workspace_id, material_id)
        return mat

    def _add_exam(self, *, exam_id, subject, teacher, questions, workspace_id=None, year="113", exam_type="期中考"):
        ex = {
            "id": exam_id,
            "subject": subject,
            "teacher": teacher,
            "year": year,
            "exam_type": exam_type,
            "filename": f"{exam_id}.pdf",
            "question_count": len(questions),
        }
        norm_qs = []
        for q in questions:
            q_copy = dict(q)
            qid = str(q_copy.get("id") or q_copy.get("question_id") or "").strip()
            if qid:
                q_copy["id"] = qid
                q_copy["question_id"] = qid
            norm_qs.append(q_copy)
        self.exams_db.append(ex)
        self.questions_db[exam_id] = norm_qs
        if workspace_id:
            self.ws_service.add_exam_to_workspace(workspace_id, exam_id)
        return ex

    def _make_generator(self, questions_payload):
        return AIQuestionGeneratorService(
            repository=self.ai_repo,
            teacher_style_service=self.style_service,
            workspace_service=self.ws_service,
            taxonomy_service=self.tax_service,
            llm_client=_make_mock_llm_for_questions(questions_payload),
            materials_loader=lambda: list(self.materials_db),
            material_content_loader=lambda mid: dict(self.material_contents_db.get(mid, {})),
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
        )

    def _sample_mcq_payload(self, *, stem, concepts, material_id, page=1, excerpt="條件機率與正規化基本概念"):
        return [
            {
                "question_type": "選擇題",
                "difficulty": "中等",
                "stem": stem,
                "options": ["A. 正確選項敘述", "B. 干擾選項一", "C. 干擾選項二", "D. 干擾選項三"],
                "correct_answer": "A",
                "explanation": "依據教材定義與核心推導可得正確答案為 A。",
                "solution_steps": ["確認題幹條件", "對照教材核心公式", "驗證選項 A 符合定義"],
                "concepts": list(concepts),
                "material_citations": [
                    {
                        "material_id": material_id,
                        "title": "講義",
                        "page": page,
                        "excerpt": excerpt,
                    }
                ],
                "answer_format": "mcq_option",
            }
        ]

    # ==================== 測試 1：不同科目同名章節／概念不碰撞 ====================

    def test_01_same_named_chapters_across_subjects_never_collide(self):
        s_prob = self.tax_service.create_subject("機率與統計", taxonomy_depth="full")["subject"]
        ch_prob = self.tax_service.create_chapter(s_prob["subject_id"], "第一章")["chapter"]
        co_prob = self.tax_service.create_concept(
            s_prob["subject_id"], "基本概念", chapter_id=ch_prob["chapter_id"]
        )["concept"]

        s_db = self.tax_service.create_subject("資料庫系統", taxonomy_depth="full")["subject"]
        ch_db = self.tax_service.create_chapter(s_db["subject_id"], "第一章")["chapter"]
        co_db = self.tax_service.create_concept(
            s_db["subject_id"], "基本概念", chapter_id=ch_db["chapter_id"]
        )["concept"]

        # 教材中兩個科目都有「第一章」，但只作答機率與統計的「第一章」
        self._add_material(
            material_id="m_prob_1",
            subject="機率與統計",
            subject_id=s_prob["subject_id"],
            chapter="第一章",
            chapter_id=ch_prob["chapter_id"],
            title="機率第一章",
            text_content="機率基本概念與樣本空間定義。",
        )
        self._add_material(
            material_id="m_db_1",
            subject="資料庫系統",
            subject_id=s_db["subject_id"],
            chapter="第一章",
            chapter_id=ch_db["chapter_id"],
            title="資料庫第一章",
            text_content="資料庫關聯模式與主鍵基本概念。",
        )

        # 建立考題與作答：機率與統計 第一章 3 題全錯；資料庫系統 第一章 3 題全對（另測未作答分離）
        self._add_exam(
            exam_id="ex_prob",
            subject="機率與統計",
            teacher="陳老師",
            questions=[
                {"question_id": f"p{i}", "stem": f"機率基本概念題 {i}", "question_type": "選擇題", "options": ["A", "B"]}
                for i in range(1, 4)
            ],
        )
        self._add_exam(
            exam_id="ex_db",
            subject="資料庫系統",
            teacher="林老師",
            questions=[
                {"question_id": f"d{i}", "stem": f"資料庫基本概念題 {i}", "question_type": "選擇題", "options": ["A", "B"]}
                for i in range(1, 4)
            ],
        )
        for i in range(1, 4):
            self.practice_service.set_answer_key("ex_prob", f"p{i}", "A", is_verified=True)
            self.practice_service.submit_answer(
                "ex_prob",
                f"p{i}",
                user_answer="B",
                subject_id=s_prob["subject_id"],
                chapter_id=ch_prob["chapter_id"],
                chapter_name="第一章",
                concept_ids=[co_prob["concept_id"]],
            )

        # 1) 先檢查：僅作答機率與統計「第一章」時，資料庫系統「第一章」仍在 unattempted_material_chapters！
        diag_before_db = self.diag_service.diagnose(global_only=True)
        unattempted_pairs = {(u["subject"], u["chapter"]) for u in diag_before_db["unattempted_material_chapters"]}
        self.assertIn(("資料庫系統", "第一章"), unattempted_pairs)
        self.assertNotIn(("機率與統計", "第一章"), unattempted_pairs)

        # 2) 接著讓資料庫系統「第一章」3 題全對，確認兩個同名章節／概念各自獨立計算答對率（0% vs 100%）
        for i in range(1, 4):
            self.practice_service.set_answer_key("ex_db", f"d{i}", "A", is_verified=True)
            self.practice_service.submit_answer(
                "ex_db",
                f"d{i}",
                user_answer="A",
                subject_id=s_db["subject_id"],
                chapter_id=ch_db["chapter_id"],
                chapter_name="第一章",
                concept_ids=[co_db["concept_id"]],
            )

        diag_both = self.diag_service.diagnose(global_only=True)
        ch_by_cid = {c["chapter_id"]: c for c in diag_both["chapter_performance"]}
        self.assertIn(ch_prob["chapter_id"], ch_by_cid)
        self.assertIn(ch_db["chapter_id"], ch_by_cid)
        self.assertEqual(ch_by_cid[ch_prob["chapter_id"]]["accuracy_rate"], 0.0)
        self.assertEqual(ch_by_cid[ch_db["chapter_id"]]["accuracy_rate"], 100.0)

        co_by_cid = {c["concept_id"]: c for c in diag_both["concept_performance"]}
        self.assertIn(co_prob["concept_id"], co_by_cid)
        self.assertIn(co_db["concept_id"], co_by_cid)
        self.assertEqual(co_by_cid[co_prob["concept_id"]]["accuracy_rate"], 0.0)
        self.assertEqual(co_by_cid[co_db["concept_id"]]["accuracy_rate"], 100.0)

        # 3) WrongQuestionService 以 chapter_id 篩選只拿到機率與統計的錯題
        wrongs_prob = self.wrong_service.list_wrong_questions(chapter_id=ch_prob["chapter_id"])
        wrongs_db = self.wrong_service.list_wrong_questions(chapter_id=ch_db["chapter_id"])
        self.assertEqual(len(wrongs_prob), 3)
        self.assertEqual(len(wrongs_db), 0)

    # ==================== 測試 2：不同 Workspace 教師風格嚴格隔離 ====================

    def test_02_teacher_style_workspace_isolation_and_exam_allowlist(self):
        ws_a = self.ws_service.create_workspace("課程 A")["workspace"]["workspace_id"]
        ws_b = self.ws_service.create_workspace("課程 B")["workspace"]["workspace_id"]

        s_a = self.tax_service.create_subject("統計學", workspace_id=ws_a)["subject"]
        s_b = self.tax_service.create_subject("統計學", workspace_id=ws_b)["subject"]

        qs = [
            {"question_id": f"q{i}", "stem": f"計算機率題目 {i}", "question_type": "計算題"}
            for i in range(1, 6)
        ]
        self._add_exam(exam_id="ex_ws_a", subject="統計學", teacher="王教授", questions=qs, workspace_id=ws_a)
        self._add_exam(exam_id="ex_ws_b", subject="統計學", teacher="王教授", questions=qs, workspace_id=ws_b)
        self._add_exam(exam_id="ex_other_subj", subject="作業系統", teacher="王教授", questions=qs, workspace_id=ws_a)

        # 跨 Workspace 考卷必須被拒
        with self.assertRaises(TeacherStyleValidationError):
            self.style_service.analyze_or_update_style(
                subject="統計學",
                subject_id=s_a["subject_id"],
                teacher="王教授",
                source_exam_ids=["ex_ws_b"],
                workspace_id=ws_a,
            )

        # 跨科目考卷必須被拒
        with self.assertRaises(TeacherStyleValidationError):
            self.style_service.analyze_or_update_style(
                subject="統計學",
                subject_id=s_a["subject_id"],
                teacher="王教授",
                source_exam_ids=["ex_other_subj"],
                workspace_id=ws_a,
            )

        # 各自建立風格後嚴格隔離
        prof_a = self.style_service.analyze_or_update_style(
            subject="統計學",
            subject_id=s_a["subject_id"],
            teacher="王教授",
            source_exam_ids=["ex_ws_a"],
            workspace_id=ws_a,
        )["profile"]
        prof_b = self.style_service.analyze_or_update_style(
            subject="統計學",
            subject_id=s_b["subject_id"],
            teacher="王教授",
            source_exam_ids=["ex_ws_b"],
            workspace_id=ws_b,
        )["profile"]

        list_a = self.style_service.list_profiles(workspace_id=ws_a)
        list_b = self.style_service.list_profiles(workspace_id=ws_b)
        list_global = self.style_service.list_profiles(global_only=True)

        self.assertEqual([p["profile_id"] for p in list_a], [prof_a["profile_id"]])
        self.assertEqual([p["profile_id"] for p in list_b], [prof_b["profile_id"]])
        self.assertEqual(list_global, [])

    # ==================== 測試 3：練習紀錄保存三層分類與 Workspace ====================

    def test_03_practice_records_save_three_layer_taxonomy_and_workspace(self):
        ws_id = self.ws_service.create_workspace("機率統計工作區")["workspace"]["workspace_id"]
        subj = self.tax_service.create_subject("機率論", workspace_id=ws_id, taxonomy_depth="full")["subject"]
        chap = self.tax_service.create_chapter(subj["subject_id"], "第二章 條件機率")["chapter"]
        conc = self.tax_service.create_concept(
            subj["subject_id"], "貝氏定理", chapter_id=chap["chapter_id"]
        )["concept"]

        self._add_material(
            material_id="m_bayes",
            subject="機率論",
            subject_id=subj["subject_id"],
            chapter="第二章 條件機率",
            chapter_id=chap["chapter_id"],
            title="貝氏定理講義",
            text_content="條件機率與貝氏定理公式推導，已知事件發生後更新後驗機率。",
            workspace_id=ws_id,
        )

        payload = self._sample_mcq_payload(
            stem="依貝氏定理，已知檢驗陽性時求實際患病機率應使用哪個公式？",
            concepts=["貝氏定理"],
            material_id="m_bayes",
            excerpt="條件機率與貝氏定理公式推導",
        )
        gen = self._make_generator(payload)
        res = gen.generate_practice_set(
            subject="機率論",
            subject_id=subj["subject_id"],
            chapter_id=chap["chapter_id"],
            concept_ids=[conc["concept_id"]],
            workspace_id=ws_id,
            count=1,
            question_types=["選擇題"],
        )
        q = res["questions"][0]
        sub_res = self.practice_service.submit_ai_answer(
            res["set_meta"]["set_id"],
            q["ai_question_id"],
            user_answer="A",
        )
        rec = sub_res["record"]
        self.assertEqual(rec["workspace_id"], ws_id)
        self.assertEqual(rec["subject_id"], subj["subject_id"])
        self.assertEqual(rec["chapter_id"], chap["chapter_id"])
        self.assertEqual(rec["chapter_name"], "第二章 條件機率")
        self.assertEqual(rec["concept_ids"], [conc["concept_id"]])
        self.assertIsInstance(rec.get("taxonomy"), dict)

        filtered = self.practice_service.list_practice_records(
            workspace_id=ws_id,
            subject_id=subj["subject_id"],
            chapter_id=chap["chapter_id"],
            concept_id=conc["concept_id"],
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["practice_record_id"], rec["practice_record_id"])

    # ==================== 測試 4：simple 模式無需章節與概念即可正常建立練習 ====================

    def test_04_simple_mode_practice_without_chapters_or_concepts(self):
        subj = self.tax_service.create_subject("線性代數", taxonomy_depth="simple")["subject"]
        self._add_material(
            material_id="m_la",
            subject="線性代數",
            subject_id=subj["subject_id"],
            title="線性代數導論",
            text_content="向量空間與線性獨立的基本性質與定義說明。",
        )
        payload = self._sample_mcq_payload(
            stem="關於線性獨立向量的敘述，下列何者正確？",
            concepts=["線性獨立"],
            material_id="m_la",
            excerpt="向量空間與線性獨立的基本性質",
        )
        gen = self._make_generator(payload)
        res = gen.generate_practice_set(
            subject="線性代數",
            subject_id=subj["subject_id"],
            count=1,
            question_types=["選擇題"],
        )
        self.assertEqual(res["set_meta"]["taxonomy_depth"], "simple")
        self.assertEqual(res["set_meta"]["subject_id"], subj["subject_id"])
        self.assertIsNone(res["set_meta"].get("chapter_id"))
        self.assertEqual(res["set_meta"].get("concept_ids") or [], [])
        q = res["questions"][0]
        self.assertEqual(q["subject_id"], subj["subject_id"])
        self.assertIsNone(q.get("chapter_id"))
        self.assertEqual(q.get("concept_ids") or [], [])

    # ==================== 測試 5：chapter 模式支援章節且不強迫概念 ====================

    def test_05_chapter_mode_practice_without_forcing_concepts(self):
        subj = self.tax_service.create_subject("微積分", taxonomy_depth="chapter")["subject"]
        chap = self.tax_service.create_chapter(subj["subject_id"], "第三章 導數與微分")["chapter"]
        self._add_material(
            material_id="m_calc",
            subject="微積分",
            subject_id=subj["subject_id"],
            chapter="第三章 導數與微分",
            chapter_id=chap["chapter_id"],
            title="導數講義",
            text_content="導數定義、連鎖律與隱函數微分的核心推導。",
        )
        payload = self._sample_mcq_payload(
            stem="依連鎖律計算合成函數導數時應遵守何種規則？",
            concepts=["連鎖律"],
            material_id="m_calc",
            excerpt="導數定義、連鎖律與隱函數微分",
        )
        gen = self._make_generator(payload)
        res = gen.generate_practice_set(
            subject="微積分",
            subject_id=subj["subject_id"],
            chapter_id=chap["chapter_id"],
            count=1,
            question_types=["選擇題"],
        )
        self.assertEqual(res["set_meta"]["taxonomy_depth"], "chapter")
        self.assertEqual(res["set_meta"]["chapter_id"], chap["chapter_id"])
        self.assertEqual(res["set_meta"].get("concept_ids") or [], [])
        q = res["questions"][0]
        self.assertEqual(q["chapter_id"], chap["chapter_id"])
        self.assertEqual(q.get("concept_ids") or [], [])

    # ==================== 測試 6：full 模式完整使用三層分類 ====================

    def test_06_full_mode_uses_all_three_layers(self):
        subj = self.tax_service.create_subject("資料結構", taxonomy_depth="full")["subject"]
        chap = self.tax_service.create_chapter(subj["subject_id"], "第四章 樹狀結構")["chapter"]
        conc = self.tax_service.create_concept(
            subj["subject_id"], "二元搜尋樹", chapter_id=chap["chapter_id"]
        )["concept"]
        self._add_material(
            material_id="m_ds",
            subject="資料結構",
            subject_id=subj["subject_id"],
            chapter="第四章 樹狀結構",
            chapter_id=chap["chapter_id"],
            title="二元搜尋樹講義",
            text_content="二元搜尋樹的中序走訪結果必為由小到大排序序列。",
        )
        payload = self._sample_mcq_payload(
            stem="對一棵二元搜尋樹執行中序走訪，輸出序列具有何種特性？",
            concepts=["二元搜尋樹"],
            material_id="m_ds",
            excerpt="二元搜尋樹的中序走訪結果必為由小到大排序",
        )
        gen = self._make_generator(payload)
        res = gen.generate_practice_set(
            subject="資料結構",
            subject_id=subj["subject_id"],
            chapter_id=chap["chapter_id"],
            concept_ids=[conc["concept_id"]],
            count=1,
            question_types=["選擇題"],
        )
        self.assertEqual(res["set_meta"]["taxonomy_depth"], "full")
        self.assertEqual(res["set_meta"]["subject_id"], subj["subject_id"])
        self.assertEqual(res["set_meta"]["chapter_id"], chap["chapter_id"])
        self.assertEqual(res["set_meta"]["concept_ids"], [conc["concept_id"]])
        q = res["questions"][0]
        self.assertEqual(q["subject_id"], subj["subject_id"])
        self.assertEqual(q["chapter_id"], chap["chapter_id"])
        self.assertEqual(q["concept_ids"], [conc["concept_id"]])

    # ==================== 測試 7：使用者指定分類優先於 AI 推測 ====================

    def test_07_user_selected_classification_overrides_ai_speculation(self):
        subj = self.tax_service.create_subject("作業系統", taxonomy_depth="full")["subject"]
        ch_user = self.tax_service.create_chapter(subj["subject_id"], "第五章 CPU排程")["chapter"]
        co_user = self.tax_service.create_concept(
            subj["subject_id"], "輪詢排程", chapter_id=ch_user["chapter_id"]
        )["concept"]
        self._add_material(
            material_id="m_os",
            subject="作業系統",
            subject_id=subj["subject_id"],
            chapter="第五章 CPU排程",
            chapter_id=ch_user["chapter_id"],
            title="排程演算法",
            text_content="輪詢排程（Round Robin）使用固定時間配額避免飢餓問題。",
        )
        # Mock LLM 故意回傳教材中的另一個詞彙，系統正式分類仍應鎖定使用者指定 ID
        payload = self._sample_mcq_payload(
            stem="輪詢排程使用固定時間配額的主要目的為何？",
            concepts=["時間配額"],
            material_id="m_os",
            excerpt="輪詢排程（Round Robin）使用固定時間配額",
        )
        gen = self._make_generator(payload)
        res = gen.generate_practice_set(
            subject="作業系統",
            subject_id=subj["subject_id"],
            chapter_id=ch_user["chapter_id"],
            concept_ids=[co_user["concept_id"]],
            count=1,
            question_types=["選擇題"],
        )
        q = res["questions"][0]
        self.assertEqual(q["subject_id"], subj["subject_id"])
        self.assertEqual(q["chapter_id"], ch_user["chapter_id"])
        self.assertEqual(q["concept_ids"], [co_user["concept_id"]])
        self.assertTrue(q["taxonomy"]["is_user_locked"])
        self.assertEqual(q["taxonomy"]["classification_source"], "user")

    # ==================== 測試 8：未分類題目可正常生成與練習，不強迫建立分類 ====================

    def test_08_unclassified_questions_practice_without_requiring_taxonomy(self):
        # 完全未建立任何 Taxonomy 科目／章節／概念
        self._add_material(
            material_id="m_free",
            subject="自然語言處理",
            title="NLP導論",
            text_content="詞嵌入將離散文字轉換為連續低維向量表示。",
        )
        payload = self._sample_mcq_payload(
            stem="詞嵌入（Word Embedding）的核心作用為何？",
            concepts=["詞嵌入"],
            material_id="m_free",
            excerpt="詞嵌入將離散文字轉換為連續低維向量表示",
        )
        gen = self._make_generator(payload)
        res = gen.generate_practice_set(
            subject="自然語言處理",
            count=1,
            question_types=["選擇題"],
        )
        q = res["questions"][0]
        self.assertIsNone(q.get("subject_id"))
        self.assertIsNone(q.get("chapter_id"))
        self.assertEqual(q.get("concept_ids") or [], [])

        sub = self.practice_service.submit_ai_answer(
            res["set_meta"]["set_id"], q["ai_question_id"], user_answer="A"
        )
        self.assertTrue(sub["record"]["is_correct"])

    # ==================== 測試 9：錯題繼承已確認分類並保留手動修改歷程 ====================

    def test_09_wrong_question_inherits_classification_and_tracks_history(self):
        subj = self.tax_service.create_subject("計算機組織", taxonomy_depth="full")["subject"]
        ch1 = self.tax_service.create_chapter(subj["subject_id"], "第一章 管線化")["chapter"]
        ch2 = self.tax_service.create_chapter(subj["subject_id"], "第二章 快取記憶體")["chapter"]
        co1 = self.tax_service.create_concept(subj["subject_id"], "資料危障", chapter_id=ch1["chapter_id"])["concept"]
        co2 = self.tax_service.create_concept(subj["subject_id"], "快取失誤", chapter_id=ch2["chapter_id"])["concept"]

        other_subj = self.tax_service.create_subject("經濟學", taxonomy_depth="chapter")["subject"]
        other_ch = self.tax_service.create_chapter(other_subj["subject_id"], "第一章 供需")["chapter"]

        self._add_material(
            material_id="m_co",
            subject="計算機組織",
            subject_id=subj["subject_id"],
            chapter="第一章 管線化",
            chapter_id=ch1["chapter_id"],
            title="管線化講義",
            text_content="管線化中的資料危障可透過前遞技術（Forwarding）緩解。",
        )
        payload = self._sample_mcq_payload(
            stem="管線化處理器遇到資料危障時可採用何種硬體技術？",
            concepts=["資料危障"],
            material_id="m_co",
            excerpt="管線化中的資料危障可透過前遞技術",
        )
        gen = self._make_generator(payload)
        res = gen.generate_practice_set(
            subject="計算機組織",
            subject_id=subj["subject_id"],
            chapter_id=ch1["chapter_id"],
            concept_ids=[co1["concept_id"]],
            count=1,
            question_types=["選擇題"],
        )
        q = res["questions"][0]

        # 答錯 -> 錯題自動繼承原題分類
        sub = self.practice_service.submit_ai_answer(
            res["set_meta"]["set_id"], q["ai_question_id"], user_answer="B"
        )
        wrong_item = sub["wrong_question"]
        self.assertEqual(wrong_item["subject_id"], subj["subject_id"])
        self.assertEqual(wrong_item["chapter_id"], ch1["chapter_id"])
        self.assertEqual(wrong_item["concept_ids"], [co1["concept_id"]])

        # 禁止跨科目章節綁定
        with self.assertRaises(WrongQuestionValidationError):
            self.wrong_service.update_wrong_classification(
                wrong_item["wrong_id"],
                subject_id=subj["subject_id"],
                chapter_id=other_ch["chapter_id"],
            )

        # 使用者手動修改分類 -> 記錄 classification_history 並鎖定
        updated = self.wrong_service.update_wrong_classification(
            wrong_item["wrong_id"],
            subject_id=subj["subject_id"],
            chapter_id=ch2["chapter_id"],
            concept_ids=[co2["concept_id"]],
        )
        self.assertEqual(updated["chapter_id"], ch2["chapter_id"])
        self.assertEqual(updated["concept_ids"], [co2["concept_id"]])
        self.assertTrue(updated["taxonomy"]["is_user_locked"])
        self.assertEqual(len(updated["classification_history"]), 1)
        hist = updated["classification_history"][0]
        self.assertEqual(hist["before"]["chapter_id"], ch1["chapter_id"])
        self.assertEqual(hist["after"]["chapter_id"], ch2["chapter_id"])
        self.assertEqual(hist["source"], "user")

        # 重複答錯同一題時，不得覆蓋使用者手動鎖定的分類！
        dup = self.wrong_service.record_wrong_question(
            wrong_item["exam_id"],
            wrong_item["question_id"],
            subject="計算機組織",
            subject_id=subj["subject_id"],
            chapter_id=ch1["chapter_id"],
            concept_ids=[co1["concept_id"]],
            last_user_answer="C",
        )["item"]
        self.assertEqual(dup["wrong_count"], 2)
        self.assertEqual(dup["chapter_id"], ch2["chapter_id"])
        self.assertEqual(dup["concept_ids"], [co2["concept_id"]])

    # ==================== 測試 10：未分類錯題維持未分類，絕不錯誤歸類 ====================

    def test_10_unclassified_wrong_questions_stay_unclassified(self):
        self._add_exam(
            exam_id="ex_uncls",
            subject="",
            teacher="無名",
            questions=[{"question_id": "q1", "stem": "無標籤練習題", "question_type": "選擇題", "options": ["A", "B"]}],
        )
        self.practice_service.set_answer_key("ex_uncls", "q1", "A", is_verified=True)
        res = self.practice_service.submit_answer("ex_uncls", "q1", user_answer="B")
        w_item = res["wrong_question"]
        self.assertIsNone(w_item.get("subject_id"))
        self.assertIsNone(w_item.get("chapter_id"))
        self.assertEqual(w_item.get("concept_ids"), [])
        self.assertIsNone(w_item.get("taxonomy"))

        diag = self.diag_service.diagnose(global_only=True)
        self.assertTrue(any(it["chapter"] == UNCLASSIFIED_CHAPTER for it in diag["unclassified_items"]))
        self.assertTrue(any(it["concept"] == UNCLASSIFIED_CONCEPT for it in diag["unclassified_items"]))
        self.assertEqual(diag["priority_review_items"], [])

    # ==================== 測試 11：學習診斷以正式 ID 計算並支援 simple 模式 ====================

    def test_11_learning_diagnosis_formal_id_accuracy_and_simple_mode(self):
        s_simple = self.tax_service.create_subject("普通物理", taxonomy_depth="simple")["subject"]
        self._add_exam(
            exam_id="ex_phy",
            subject="普通物理",
            teacher="張老師",
            questions=[
                {"question_id": f"q{i}", "stem": f"力學題 {i}", "question_type": "選擇題", "options": ["A", "B"]}
                for i in range(1, 5)
            ],
        )
        # 4 題中對 1 題、錯 3 題（無任何章節與概念）-> 答對率 25%
        for i, ans in enumerate(["A", "B", "B", "B"], start=1):
            self.practice_service.set_answer_key("ex_phy", f"q{i}", "A", is_verified=True)
            self.practice_service.submit_answer(
                "ex_phy",
                f"q{i}",
                user_answer=ans,
                subject_id=s_simple["subject_id"],
            )

        diag = self.diag_service.diagnose(subject_id=s_simple["subject_id"], global_only=True)
        self.assertEqual(len(diag["subject_breakdown"]), 1)
        sb = diag["subject_breakdown"][0]
        self.assertEqual(sb["subject_id"], s_simple["subject_id"])
        self.assertEqual(sb["taxonomy_depth"], "simple")
        self.assertEqual(sb["accuracy_rate"], 25.0)
        self.assertEqual(sb["diagnosis_status"], "weakness")
        # simple 模式下，priority_review_items 自動以科目層級提供複習建議（不強迫建立章節或概念）
        self.assertEqual(len(diag["priority_review_items"]), 1)
        self.assertEqual(diag["priority_review_items"][0]["item_type"], "subject")
        self.assertEqual(diag["priority_review_items"][0]["subject_id"], s_simple["subject_id"])

    # ==================== 測試 12：學習診斷跨 Workspace 與跨科目嚴格隔離 ====================

    def test_12_learning_diagnosis_workspace_and_subject_isolation(self):
        ws_a = self.ws_service.create_workspace("工作區 A")["workspace"]["workspace_id"]
        ws_b = self.ws_service.create_workspace("工作區 B")["workspace"]["workspace_id"]
        s_a = self.tax_service.create_subject("統計學", workspace_id=ws_a, taxonomy_depth="chapter")["subject"]
        s_b = self.tax_service.create_subject("統計學", workspace_id=ws_b, taxonomy_depth="chapter")["subject"]
        ch_a = self.tax_service.create_chapter(s_a["subject_id"], "第一章")["chapter"]
        ch_b = self.tax_service.create_chapter(s_b["subject_id"], "第一章")["chapter"]

        self._add_exam(
            exam_id="ex_iso_a",
            subject="統計學",
            teacher="T1",
            questions=[{"question_id": f"a{i}", "stem": f"A{i}", "question_type": "選擇題", "options": ["A", "B"]} for i in range(1, 4)],
            workspace_id=ws_a,
        )
        self._add_exam(
            exam_id="ex_iso_b",
            subject="統計學",
            teacher="T2",
            questions=[{"question_id": f"b{i}", "stem": f"B{i}", "question_type": "選擇題", "options": ["A", "B"]} for i in range(1, 4)],
            workspace_id=ws_b,
        )
        for i in range(1, 4):
            self.practice_service.set_answer_key("ex_iso_a", f"a{i}", "A", is_verified=True)
            self.practice_service.submit_answer(
                "ex_iso_a", f"a{i}", user_answer="B",
                workspace_id=ws_a, subject_id=s_a["subject_id"], chapter_id=ch_a["chapter_id"], chapter_name="第一章",
            )
            self.practice_service.set_answer_key("ex_iso_b", f"b{i}", "A", is_verified=True)
            self.practice_service.submit_answer(
                "ex_iso_b", f"b{i}", user_answer="A",
                workspace_id=ws_b, subject_id=s_b["subject_id"], chapter_id=ch_b["chapter_id"], chapter_name="第一章",
            )

        diag_a = self.diag_service.diagnose(workspace_id=ws_a)
        diag_b = self.diag_service.diagnose(workspace_id=ws_b)
        diag_g = self.diag_service.diagnose(global_only=True)

        self.assertEqual(diag_a["overview"]["accuracy_rate"], 0.0)
        self.assertEqual(diag_b["overview"]["accuracy_rate"], 100.0)
        self.assertEqual(diag_g["overview"]["completed_graded_count"], 0)
        self.assertEqual(diag_a["chapter_performance"][0]["chapter_id"], ch_a["chapter_id"])
        self.assertEqual(diag_b["chapter_performance"][0]["chapter_id"], ch_b["chapter_id"])

    # ==================== 測試 13：讀書計畫任務依 simple/chapter/full 綁定正式 ID ====================

    def test_13_study_plan_respects_simple_chapter_full_depths(self):
        today = date.today()
        exam_d = (today + timedelta(days=10)).strftime("%Y-%m-%d")
        start_d = today.strftime("%Y-%m-%d")

        # 1) simple 模式：不強迫章節與概念
        s_sim = self.tax_service.create_subject("行銷管理", taxonomy_depth="simple")["subject"]
        p_sim = self.plan_service.create_plan(
            subject="行銷管理",
            subject_id=s_sim["subject_id"],
            start_date=start_d,
            exam_date=exam_d,
            daily_minutes=60,
        )
        self.assertEqual(p_sim["plan"]["subject_id"], s_sim["subject_id"])
        self.assertEqual(p_sim["plan"]["taxonomy_depth"], "simple")
        self.assertTrue(len(p_sim["tasks"]) >= 4)
        for t in p_sim["tasks"]:
            self.assertEqual(t["subject_id"], s_sim["subject_id"])
            self.assertIsNone(t["chapter_id"])
            self.assertEqual(t["concept_ids"], [])

        # 2) chapter 模式：綁定 chapter_id，不強迫 concept_ids
        s_ch = self.tax_service.create_subject("會計學", taxonomy_depth="chapter")["subject"]
        ch1 = self.tax_service.create_chapter(s_ch["subject_id"], "第一章 分錄與過帳")["chapter"]
        p_ch = self.plan_service.create_plan(
            subject="會計學",
            subject_id=s_ch["subject_id"],
            chapter_ids=[ch1["chapter_id"]],
            start_date=start_d,
            exam_date=exam_d,
            daily_minutes=60,
        )
        self.assertEqual(p_ch["plan"]["taxonomy_depth"], "chapter")
        ch_tasks = [t for t in p_ch["tasks"] if t["chapter"] == "第一章 分錄與過帳"]
        self.assertTrue(len(ch_tasks) >= 3)
        for t in ch_tasks:
            self.assertEqual(t["chapter_id"], ch1["chapter_id"])
            self.assertEqual(t["concept_ids"], [])

        # 3) full 模式：綁定 subject_id + chapter_id + concept_ids
        s_full = self.tax_service.create_subject("離散數學", taxonomy_depth="full")["subject"]
        ch_f = self.tax_service.create_chapter(s_full["subject_id"], "第一章 命題邏輯")["chapter"]
        co_f = self.tax_service.create_concept(s_full["subject_id"], "真值表", chapter_id=ch_f["chapter_id"])["concept"]
        p_full = self.plan_service.create_plan(
            subject="離散數學",
            subject_id=s_full["subject_id"],
            chapter_ids=[ch_f["chapter_id"]],
            concept_ids=[co_f["concept_id"]],
            start_date=start_d,
            exam_date=exam_d,
            daily_minutes=60,
        )
        self.assertEqual(p_full["plan"]["taxonomy_depth"], "full")
        full_tasks = [t for t in p_full["tasks"] if t["chapter_id"] == ch_f["chapter_id"]]
        self.assertTrue(len(full_tasks) >= 3)
        for t in full_tasks:
            self.assertEqual(t["subject_id"], s_full["subject_id"])
            self.assertEqual(t["chapter_id"], ch_f["chapter_id"])
            self.assertEqual(t["concept_ids"], [co_f["concept_id"]])

        # 4) 跨科目 chapter_id 必須被拒
        with self.assertRaises(StudyPlanValidationError):
            self.plan_service.create_plan(
                subject="離散數學",
                subject_id=s_full["subject_id"],
                chapter_ids=[ch1["chapter_id"]],
                start_date=start_d,
                exam_date=exam_d,
            )

    # ==================== 測試 14：動態調整絕不誤改他科同名章節並保留已完成任務 ====================

    def test_14_study_plan_dynamic_adjustment_never_touches_other_subject_same_chapter(self):
        today = date.today()
        today_str = today.strftime("%Y-%m-%d")
        exam_str = (today + timedelta(days=10)).strftime("%Y-%m-%d")

        ws_id = self.ws_service.create_workspace("跨科考前衝刺資料夾")["workspace"]["workspace_id"]
        s_math = self.tax_service.create_subject("微積分", workspace_id=ws_id, taxonomy_depth="chapter")["subject"]
        ch_math = self.tax_service.create_chapter(s_math["subject_id"], "第一章")["chapter"]

        s_cs = self.tax_service.create_subject("演算法", workspace_id=ws_id, taxonomy_depth="chapter")["subject"]
        ch_cs = self.tax_service.create_chapter(s_cs["subject_id"], "第一章")["chapter"]

        # 僅微積分「第一章」有 3 題全錯紀錄（構成診斷弱點）
        self._add_exam(
            exam_id="ex_calc_w",
            subject="微積分",
            teacher="T",
            questions=[{"question_id": f"c{i}", "stem": f"極限題 {i}", "question_type": "選擇題", "options": ["A", "B"]} for i in range(1, 4)],
            workspace_id=ws_id,
        )
        for i in range(1, 4):
            self.practice_service.set_answer_key("ex_calc_w", f"c{i}", "A", is_verified=True)
            self.practice_service.submit_answer(
                "ex_calc_w",
                f"c{i}",
                user_answer="B",
                workspace_id=ws_id,
                subject_id=s_math["subject_id"],
                chapter_id=ch_math["chapter_id"],
                chapter_name="第一章",
            )

        # 建立工作區綜合計畫，內含：微積分第一章（pending, low）、演算法第一章（pending, low）、已完成任務
        bundle = self.plan_service.create_plan(
            title="跨科綜合衝刺",
            workspace_id=ws_id,
            start_date=today_str,
            exam_date=exam_str,
            manual_chapters=["第一章"],
            daily_minutes=90,
            use_diagnosis=False,
        )
        pid = bundle["plan"]["plan_id"]
        t_math = build_study_task({
            "plan_id": pid,
            "title": "概念複習：第一章",
            "task_type": "concept_review",
            "subject": "微積分",
            "subject_id": s_math["subject_id"],
            "chapter": "第一章",
            "chapter_id": ch_math["chapter_id"],
            "scheduled_date": today_str,
            "priority": "low",
            "priority_score": 40.0,
            "status": "pending",
        }, plan_id=pid)
        t_cs = build_study_task({
            "plan_id": pid,
            "title": "概念複習：第一章",
            "task_type": "concept_review",
            "subject": "演算法",
            "subject_id": s_cs["subject_id"],
            "chapter": "第一章",
            "chapter_id": ch_cs["chapter_id"],
            "scheduled_date": (today + timedelta(days=2)).strftime("%Y-%m-%d"),
            "priority": "low",
            "priority_score": 40.0,
            "schedule_reasons": ["演算法原定進度"],
            "status": "pending",
        }, plan_id=pid)
        t_done = build_study_task({
            "plan_id": pid,
            "title": "已完成歷史任務",
            "task_type": "material_reading",
            "subject": "微積分",
            "subject_id": s_math["subject_id"],
            "chapter": "第一章",
            "chapter_id": ch_math["chapter_id"],
            "scheduled_date": today_str,
            "status": "completed",
        }, plan_id=pid)

        bundle["tasks"] = [t_math, t_cs, t_done]
        bundle["plan"]["subject"] = bundle["plan"]["workspace_name"]  # 工作區綜合計畫
        bundle["plan"]["subject_id"] = None
        self.plan_repo.save_plan(bundle)

        # 執行滾動式動態調整
        adj_res = self.plan_service.dynamically_adjust_plan(
            pid,
            today=today_str,
            sync_diagnosis=True,
            sync_practice=True,
        )
        tasks_by_id = {t["task_id"]: t for t in adj_res["bundle"]["tasks"]}

        # 微積分第一章被提升為 high；演算法第一章（同名）維持 low 且不被加上微積分弱點理由！
        self.assertEqual(tasks_by_id[t_math["task_id"]]["priority"], "high")
        self.assertEqual(tasks_by_id[t_cs["task_id"]]["priority"], "low")
        self.assertEqual(tasks_by_id[t_cs["task_id"]]["schedule_reasons"], ["演算法原定進度"])
        # 已完成任務完整保留
        self.assertEqual(tasks_by_id[t_done["task_id"]]["status"], "completed")

        # 再驗證 preview_daily_review_reschedule 同樣絕不誤觸他科同名章節
        preview = self.plan_service.preview_daily_review_reschedule(
            pid,
            review_items=[{"task_id": t_math["task_id"], "review_status": "not_started"}],
            review_date=today_str,
            include_diagnosis=True,
        )
        cand_by_id = {t["task_id"]: t for t in preview["after_tasks"]}
        self.assertEqual(cand_by_id[t_cs["task_id"]]["priority"], "low")
        self.assertEqual(cand_by_id[t_cs["task_id"]]["schedule_reasons"], ["演算法原定進度"])

    # ==================== 測試 15：舊資料（無 taxonomy/subject_id）向後相容零遺失 ====================

    def test_15_legacy_json_compatibility_zero_data_loss(self):
        # 1) 舊版 wrong_questions.json
        legacy_wrong_doc = {
            "schema_version": 1,
            "updated_at": "2026-01-01T00:00:00.000000Z",
            "items": {
                "old_ex::q1": {
                    "wrong_id": "w-legacy-1",
                    "question_ref": "old_ex::q1",
                    "exam_id": "old_ex",
                    "question_id": "q1",
                    "subject": "舊版統計學",
                    "topic": "常態分布",
                    "wrong_count": 2,
                    "status": "待複習",
                    "snapshot": {"stem": "舊題目", "question_type": "單選題"},
                    "created_at": "2026-01-01T00:00:00.000000Z",
                    "updated_at": "2026-01-01T00:00:00.000000Z",
                }
            },
        }
        with open(self.wrong_service.storage_file, "w", encoding="utf-8") as f:
            json.dump(legacy_wrong_doc, f, ensure_ascii=False)

        # 2) 舊版 practice_records.json
        legacy_rec_doc = {
            "schema_version": 1,
            "updated_at": "2026-01-01T00:00:00.000000Z",
            "records": [
                {
                    "record_id": f"rec-legacy-{i}",
                    "question_ref": f"old_ex::q{i}",
                    "exam_id": "old_ex",
                    "question_id": f"q{i}",
                    "subject": "舊版統計學",
                    "question_type": "單選題",
                    "is_correct": False,
                    "grading_mode": "auto_verified",
                    "concepts": ["常態分布"],
                    "answered_at": f"2026-01-0{i}T00:00:00.000000Z",
                }
                for i in range(1, 4)
            ],
        }
        with open(self.practice_service.records_file, "w", encoding="utf-8") as f:
            json.dump(legacy_rec_doc, f, ensure_ascii=False)

        wrongs = self.wrong_service.list_wrong_questions(subject="舊版統計學")
        self.assertEqual(len(wrongs), 1)
        self.assertEqual(wrongs[0]["wrong_id"], "w-legacy-1")
        self.assertEqual(wrongs[0]["wrong_count"], 2)

        recs = self.practice_service.list_practice_records(subject="舊版統計學")
        self.assertEqual(len(recs), 3)

        diag = self.diag_service.diagnose(subject="舊版統計學", global_only=True)
        self.assertEqual(diag["overview"]["completed_graded_count"], 3)
        self.assertEqual(diag["overview"]["accuracy_rate"], 0.0)
        self.assertEqual(diag["concept_performance"][0]["concept"], "常態分布")

    # ==================== 測試 16：無 API Key 完整離線流程 ====================

    def test_16_no_api_key_full_offline_flow(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not any(tok in k.upper() for tok in ("API_KEY", "STUDYFLOW_PLATFORM"))
        }
        with patch.dict(os.environ, clean_env, clear=True):
            subj = self.tax_service.create_subject("工程數學", taxonomy_depth="chapter")["subject"]
            ch = self.tax_service.create_chapter(subj["subject_id"], "第一章 ODE")["chapter"]
            self._add_exam(
                exam_id="ex_em",
                subject="工程數學",
                teacher="李教授",
                questions=[
                    {"question_id": f"e{i}", "stem": f"求解一階微分方程 {i}", "question_type": "計算題"}
                    for i in range(1, 5)
                ],
            )
            # 1) 教師風格統計模式（不需 API Key）
            st_res = self.style_service.analyze_or_update_style(
                subject="工程數學",
                subject_id=subj["subject_id"],
                teacher="李教授",
                source_exam_ids=["ex_em"],
            )
            self.assertEqual(st_res["analysis_mode"], "statistical_only")

            # 2) 考古題練習 + 錯題 + 診斷 + 讀書計畫 + 動態調整全離線
            self.practice_service.set_answer_key("ex_em", "e1", "y=Ce^x", is_verified=True)
            self.practice_service.submit_answer(
                "ex_em", "e1", user_answer="wrong",
                self_eval_is_correct=False,
                subject_id=subj["subject_id"], chapter_id=ch["chapter_id"], chapter_name="第一章 ODE",
            )
            diag = self.diag_service.diagnose(subject_id=subj["subject_id"], global_only=True)
            self.assertEqual(diag["overview"]["completed_graded_count"], 1)

            today = date.today()
            plan = self.plan_service.create_plan(
                subject="工程數學",
                subject_id=subj["subject_id"],
                chapter_ids=[ch["chapter_id"]],
                start_date=today.strftime("%Y-%m-%d"),
                exam_date=(today + timedelta(days=7)).strftime("%Y-%m-%d"),
            )
            self.assertEqual(plan["plan"]["subject_id"], subj["subject_id"])
            adj = self.plan_service.dynamically_adjust_plan(
                plan["plan"]["plan_id"], today=today.strftime("%Y-%m-%d")
            )
            self.assertIn("bundle", adj)

    # ==================== 測試 17：教師風格預設「不參考」且嚴格限制同科目同 Workspace ====================

    def test_17_teacher_style_practice_default_none_and_strict_scope(self):
        ws_a = self.ws_service.create_workspace("資料夾甲")["workspace"]["workspace_id"]
        ws_b = self.ws_service.create_workspace("資料夾乙")["workspace"]["workspace_id"]
        s_a = self.tax_service.create_subject("統計學", workspace_id=ws_a, taxonomy_depth="simple")["subject"]
        s_b = self.tax_service.create_subject("統計學", workspace_id=ws_b, taxonomy_depth="simple")["subject"]
        s_other = self.tax_service.create_subject("經濟學", workspace_id=ws_a, taxonomy_depth="simple")["subject"]

        qs = [{"question_id": f"q{i}", "stem": f"考題 {i}", "question_type": "選擇題"} for i in range(1, 4)]
        self._add_exam(exam_id="ex_a_stat", subject="統計學", teacher="周老師", questions=qs, workspace_id=ws_a)
        self._add_exam(exam_id="ex_b_stat", subject="統計學", teacher="吳老師", questions=qs, workspace_id=ws_b)
        self._add_exam(exam_id="ex_g_stat", subject="統計學", teacher="全域老師", questions=qs, workspace_id=None)

        prof_a = self.style_service.analyze_or_update_style(
            subject="統計學", subject_id=s_a["subject_id"], teacher="周老師",
            source_exam_ids=["ex_a_stat"], workspace_id=ws_a,
        )["profile"]
        prof_b = self.style_service.analyze_or_update_style(
            subject="統計學", subject_id=s_b["subject_id"], teacher="吳老師",
            source_exam_ids=["ex_b_stat"], workspace_id=ws_b,
        )["profile"]
        prof_g = self.style_service.analyze_or_update_style(
            subject="統計學", teacher="全域老師",
            source_exam_ids=["ex_g_stat"], workspace_id=None,
        )["profile"]

        # 1) get_applicable_profiles_for_practice 預設為 "none" 且僅回傳同科目同 Workspace
        app_a = self.style_service.get_applicable_profiles_for_practice(
            subject="統計學", subject_id=s_a["subject_id"], workspace_id=ws_a
        )
        self.assertEqual(app_a["default_reference_mode"], "none")
        self.assertTrue(app_a["has_applicable_profiles"])
        self.assertEqual([p["profile_id"] for p in app_a["profiles"]], [prof_a["profile_id"]])

        # 同 Workspace 不同科目沒有可用風格 -> 空清單
        app_other = self.style_service.get_applicable_profiles_for_practice(
            subject="經濟學", subject_id=s_other["subject_id"], workspace_id=ws_a
        )
        self.assertEqual(app_other["default_reference_mode"], "none")
        self.assertFalse(app_other["has_applicable_profiles"])
        self.assertEqual(app_other["profiles"], [])

        # 2) AIQuestionGeneratorService 預設不參考教師風格
        self._add_material(
            material_id="m_stat_a",
            subject="統計學",
            subject_id=s_a["subject_id"],
            title="統計講義",
            text_content="樣本平均數與變異數的無偏估計量證明。",
            workspace_id=ws_a,
        )
        payload = self._sample_mcq_payload(
            stem="樣本變異數分母除以 n-1 的主要目的為何？",
            concepts=["無偏估計量"],
            material_id="m_stat_a",
            excerpt="樣本平均數與變異數的無偏估計量",
        )
        gen = self._make_generator(payload)

        res_default = gen.generate_practice_set(
            subject="統計學",
            subject_id=s_a["subject_id"],
            workspace_id=ws_a,
            count=1,
            question_types=["選擇題"],
        )
        self.assertFalse(res_default["set_meta"]["style_reference"]["used_style"])
        self.assertIsNone(res_default["set_meta"]["style_reference"].get("profile_id"))

        # 3) 明確啟用 reference_teacher_style=True -> 僅採用同科目同 Workspace 的 prof_a（使用新題幹避免防重閘門攔截）
        payload_ref = self._sample_mcq_payload(
            stem="下列哪一項最正確描述樣本平均數作為母體平均數無偏估計量的定義？",
            concepts=["無偏估計量"],
            material_id="m_stat_a",
            excerpt="樣本平均數與變異數的無偏估計量",
        )
        gen_ref = self._make_generator(payload_ref)
        res_ref = gen_ref.generate_practice_set(
            subject="統計學",
            subject_id=s_a["subject_id"],
            workspace_id=ws_a,
            reference_teacher_style=True,
            count=1,
            question_types=["選擇題"],
        )
        self.assertTrue(res_ref["set_meta"]["style_reference"]["used_style"])
        self.assertEqual(res_ref["set_meta"]["style_reference"].get("profile_id"), prof_a["profile_id"])

        # 4) 嘗試強制套用他 Workspace (prof_b) 或在全域模式套用 Workspace 私有風格 (prof_a) -> 嚴格拒絕
        with self.assertRaises(AIQuestionGeneratorError):
            gen.generate_practice_set(
                subject="統計學",
                subject_id=s_a["subject_id"],
                workspace_id=ws_a,
                style_profile_id=prof_b["profile_id"],
                count=1,
                question_types=["選擇題"],
            )
        with self.assertRaises(AIQuestionGeneratorError):
            gen.generate_practice_set(
                subject="統計學",
                workspace_id=None,
                style_profile_id=prof_a["profile_id"],
                count=1,
                question_types=["選擇題"],
            )

    # ==================== 測試 18：PracticeService 考古題抽題 Workspace 隔離 ====================

    def test_18_practice_service_workspace_exam_isolation(self):
        ws_a = self.ws_service.create_workspace("考題隔離甲")["workspace"]["workspace_id"]
        ws_b = self.ws_service.create_workspace("考題隔離乙")["workspace"]["workspace_id"]

        self._add_exam(
            exam_id="ex_only_a",
            subject="計概",
            teacher="A",
            questions=[{"question_id": "qa1", "stem": "A 題", "question_type": "選擇題", "options": ["A", "B"]}],
            workspace_id=ws_a,
        )
        self._add_exam(
            exam_id="ex_only_b",
            subject="計概",
            teacher="B",
            questions=[{"question_id": "qb1", "stem": "B 題", "question_type": "選擇題", "options": ["A", "B"]}],
            workspace_id=ws_b,
        )

        qs_a = self.practice_service.list_questions(workspace_id=ws_a)
        qs_b = self.practice_service.list_questions(workspace_id=ws_b)
        self.assertEqual([q["exam_id"] for q in qs_a], ["ex_only_a"])
        self.assertEqual([q["exam_id"] for q in qs_b], ["ex_only_b"])

        drawn_a = self.practice_service.draw_practice_questions(
            mode="exam_practice", workspace_id=ws_a, count=5
        )
        self.assertEqual([q["exam_id"] for q in drawn_a], ["ex_only_a"])


if __name__ == "__main__":
    unittest.main()
