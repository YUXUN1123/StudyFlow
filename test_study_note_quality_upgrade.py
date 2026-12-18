# test_study_note_quality_upgrade.py
"""StudyFlow 教材重點整理完整品質升級 — 單元與跨領域實測整合測試

涵蓋：
1. PUA 符號正規化、雜訊標題／教師資訊／選擇題片段過濾。
2. 公式 vs 事件／變數符號定義分離、多行公式重組、O(n) 複雜度與 P(A|B) 完整性。
3. 保存前 8 項品質檢核閘門（去噪、重分類、去重、空泛比較過濾、未驗證來源、誠實本地備援標示）。
4. 雲端 AI Map-Reduce 滾動上下文、單批失敗自動重試、retry_failed_batches() 與手動編輯 pending_refresh 保護。
5. support_type（material_direct / ai_extension / unverified）嚴格區分與 UI 渲染。
6. 依教材篩選（material_id）、UI Controller 失敗批次重試與品質卡片渲染。
7. 共用 StudyNoteService.get_auxiliary_notes_context() 與 ChapterReviewService 整合（含錯題教學級補充解釋）。
8. 舊版正式筆記 JSON（note-2ecede5ede444bec.json 唯讀複本）向後相容驗證。
9. 真實 65 頁統計學教材（機率2025.pdf）＋真實 24 頁資料結構教材（堆疊.pdf）跨領域泛化與品質驗收（嚴格唯讀輸入、隔離暫存輸出，絕不污染 data/）。
10. 空 Workspace fail-closed、跨 Workspace 隔離與 API Key 零洩漏。
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.chapter_review_repository import JsonChapterReviewRepository
from src.data.chapter_review_service import ChapterReviewService
from src.data.llm_client import LLMClient
from src.data.study_note_models import (
    render_structured_note_markdown,
    validate_study_note_bundle,
)
from src.data.study_note_quality import (
    classify_equation_candidate,
    is_exercise_slide,
    is_generic_misconception,
    is_noise_concept_term,
    is_noise_heading,
    normalize_material_text,
    reconstruct_multiline_equations,
    validate_and_sanitize_note_content,
)
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService, StudyNoteValidationError
from src.ui.pages.study_notes_panel import (
    MATERIAL_ALL_FILTER_VAL,
    SCOPE_GLOBAL_VAL,
    SCOPE_MODE_FULL,
    SUBJECT_ALL_FILTER_VAL,
    StudyNotesUIController,
    render_note_detail_html,
)


PROJECT_ROOT = Path(__file__).resolve().parent
REAL_META_PATH = PROJECT_ROOT / "data" / "uploads" / "materials_metadata.json"
REAL_CONTENT_PATH = PROJECT_ROOT / "data" / "uploads" / "materials_content.json"
REAL_LEGACY_NOTE_PATH = (
    PROJECT_ROOT / "data" / "local" / "study_notes" / "notes" / "note-2ecede5ede444bec.json"
)
REAL_WRONG_Q_PATH = PROJECT_ROOT / "data" / "local" / "wrong_questions.json"

STAT_PDF_ID = "5db73ee2-305c-4b01-914a-9f2631646215"
DS_PDF_ID = "e00be44c-9073-40fa-8b46-28988ea8ced7"


class _InMemoryMaterialService:
    def __init__(self, metas, contents):
        self._metas = list(metas)
        self._contents = dict(contents)

    def list_materials(self):
        return list(self._metas)

    def get_material_metadata(self, material_id):
        for m in self._metas:
            if m.get("material_id") == material_id:
                return dict(m)
        return None

    def get_material_content(self, material_id):
        return self._contents.get(material_id)


class _InMemoryWorkspaceService:
    def __init__(self, workspaces=None):
        self._workspaces = dict(workspaces or {})

    def list_workspaces(self, include_deleted=False, include_archived=False, owner_user_id="default_user"):
        return list(self._workspaces.values())

    def is_active_workspace(self, workspace_id):
        return workspace_id in self._workspaces

    def resolve_allowed_material_ids(self, workspace_id):
        ws = self._workspaces.get(workspace_id)
        if not ws:
            return []
        return list(ws.get("material_ids") or [])


class _StaticWrongQuestionService:
    def __init__(self, rows):
        self._rows = list(rows)

    def list_wrong_questions(self, **kwargs):
        subj = kwargs.get("subject")
        if subj:
            return [r for r in self._rows if str(r.get("subject") or "") == str(subj)]
        return list(self._rows)


class TestStudyNoteQualityUpgrade(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_note_quality_")
        self.repo = JsonStudyNoteRepository(storage_dir=os.path.join(self.tmp_dir, "study_notes"))

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    @staticmethod
    def _clean_ai_env():
        return patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "",
                "STUDYFLOW_PLATFORM_MODEL": "",
                "GEMINI_API_KEY": "",
                "GOOGLE_API_KEY": "",
                "OPENAI_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
            },
            clear=False,
        )

    # 1. PUA 正規化、雜訊過濾、公式與符號定義分離
    def test_01_pua_normalization_noise_filter_and_formula_vs_symbol_classification(self):
        raw_slide = (
            "Chap 4-1\n"
            "主講人：中原大學資管系皮世明\n"
            "\uf06e P(A|B) \uf03d P(A \uf0c7 B) / P(B)\n"
            "    n 樣本空間(Sample Space) – 所有可能結果的集合\n"
            "Copyright © 2015 Pearson Education\n"
        )
        norm = normalize_material_text(raw_slide)
        self.assertIn("P(A|B) = P(A ∩ B) / P(B)", norm)
        self.assertIn("• 樣本空間(Sample Space)", norm)
        self.assertNotIn("主講人", norm)
        self.assertNotIn("Copyright", norm)
        self.assertNotIn("Chap 4-1", norm)

        # 雜訊標題與雜訊名詞必擋
        for bad_h in ("主講人：王小明", "Example:", "Note:", "Exercise 4.2", "Chap 4-12", "12 / 65"):
            self.assertTrue(is_noise_heading(bad_h), f"應識別為雜訊標題：{bad_h}")
        for bad_t in ("主講人", "Example", "Note", "Exercise", "What", "公式", "Non-Ace 24 24 48"):
            self.assertTrue(is_noise_concept_term(bad_t, "說明文字"), f"應識別為雜訊名詞：{bad_t}")

        # 選擇題練習頁必識別
        self.assertTrue(
            is_exercise_slide([
                "隨堂練習：已知 P(A)=0.4，請問 P(A') 為何？",
                "a) 0.2",
                "b) 0.4",
                "c) 0.6",
                "d) 0.8",
            ])
        )

        # 真實公式保留完整，事件／符號定義嚴格分離，迴圈與雜訊忽略
        c_cond = classify_equation_candidate("P(A|B) = P(A ∩ B) / P(B)")
        self.assertEqual(c_cond["kind"], "formula")
        self.assertEqual(c_cond["formula_type"], "statistical_formula")
        self.assertIn("P(A|B)", c_cond["formula"])

        c_comp = classify_equation_candidate("此演算法時間複雜度為O(n)")
        self.assertEqual(c_comp["kind"], "formula")
        self.assertEqual(c_comp["formula_type"], "complexity_expression")
        self.assertEqual(c_comp["formula"], "O(n)")

        c_evt = classify_equation_candidate("A = Planned to Purchase")
        self.assertEqual(c_evt["kind"], "symbol_def")
        self.assertEqual(c_evt["symbol"], "A")

        c_sym = classify_equation_candidate("P(A) = marginal probability of A")
        self.assertEqual(c_sym["kind"], "symbol_def")
        self.assertEqual(c_sym["symbol"], "P(A)")

        for bad_eq in ("i = 0 to n-1 do", "push(5)", "= + =", "P(A) = 0.25"):
            cls_bad = classify_equation_candidate(bad_eq)
            self.assertIn(cls_bad["kind"], ("ignore", "numeric_instance"), f"不應視為公式：{bad_eq} -> {cls_bad}")

        # 多行分數公式重組
        reconstructed = reconstruct_multiline_equations([
            "P(A|B) =",
            "P(A and B)",
            "P(B)",
        ])
        self.assertTrue(any("P(A|B)" in ln and "/" in ln for ln in reconstructed), reconstructed)

        # 空泛易混淆過濾
        self.assertTrue(
            is_generic_misconception(
                "常見錯誤",
                "容易忽略教材提及的前提條件或相似名詞差異，作答時請注意。",
            )
        )
        self.assertFalse(
            is_generic_misconception(
                "排列 vs 組合",
                "排列重視順序，組合不重視順序。",
                "排列",
                "組合",
            )
        )

    # 2. 品質檢核閘門（8 項檢查、重分類、去重、未驗證來源、誠實本地標示）
    def test_02_quality_validation_gate_sanitizes_and_reports_honestly(self):
        src_p5 = {
            "material_id": "m1",
            "material_title": "講義.pdf",
            "file_type": "pdf",
            "page": 5,
            "location_label": "第 5 頁",
            "excerpt": "條件機率定義",
        }
        raw = {
            "chapter_outline": [
                {"heading": "主講人：陳老師", "summary": "noise", "sources": [src_p5], "citation_status": "cited"},
                {"heading": "條件機率", "summary": "基礎定義", "sources": [src_p5], "citation_status": "cited"},
                {"heading": "條件機率", "summary": "基礎定義與乘法律完整整理", "sources": [src_p5], "citation_status": "cited"},
            ],
            "section_highlights": [],
            "core_concepts": [
                {"term": "Example", "definition": "壞名詞", "sources": [src_p5], "citation_status": "cited"},
                {"term": "條件機率", "definition": "已知事件 B 發生時，事件 A 發生的機率。", "plain_explanation": "把樣本空間縮小到 B。", "sources": [src_p5], "citation_status": "cited"},
                {"term": "條件機率", "definition": "短定義", "sources": [src_p5], "citation_status": "cited"},
            ],
            "important_formulas": [
                {"formula": "A = Planned to Purchase", "sources": [src_p5], "citation_status": "cited"},
                {"formula": "P(A|B) = P(A ∩ B) / P(B)", "calculation_steps": ["先求交集", "再除條件事件機率"], "sources": [src_p5], "citation_status": "cited"},
            ],
            "symbol_definitions": [],
            "examples_and_applications": [
                {"title": "AI 補充生活例題", "description": "以撲克牌說明條件機率與一般機率的差異。", "support_type": "ai_extension", "sources": [], "citation_status": "unverified"},
            ],
            "common_misconceptions": [
                {"misconception": "提醒", "clarification": "容易忽略教材提及的前提條件或相似名詞差異。", "sources": [src_p5], "citation_status": "cited"},
                {"concept_a": "P(A|B)", "concept_b": "P(B|A)", "misconception": "條件方向互換", "clarification": "分母分別為 P(B) 與 P(A)，一般不相等。", "sources": [src_p5], "citation_status": "cited"},
            ],
        }
        cleaned, report = validate_and_sanitize_note_content(raw, generation_mode="cloud_ai")
        # 雜訊與重複皆被移除
        self.assertEqual(len(cleaned["chapter_outline"]), 1)
        self.assertEqual(cleaned["chapter_outline"][0]["heading"], "條件機率")
        self.assertEqual(len(cleaned["core_concepts"]), 1)
        # 事件定義被安全轉移到 symbol_definitions，且不留在 important_formulas
        self.assertEqual(len(cleaned["important_formulas"]), 1)
        self.assertIn("P(A|B)", cleaned["important_formulas"][0]["formula"])
        self.assertEqual(len(cleaned["symbol_definitions"]), 1)
        self.assertEqual(cleaned["symbol_definitions"][0]["symbol"], "A")
        # 空泛套話被移除，具象比較保留
        self.assertEqual(len(cleaned["common_misconceptions"]), 1)
        self.assertEqual(cleaned["common_misconceptions"][0]["concept_a"], "P(A|B)")
        # ai_extension 不應拉低來源驗證率
        self.assertEqual(report["checks"]["verified_citation_ratio"], 1.0)
        self.assertEqual(report["status"], "passed")
        self.assertTrue(report["passed"])

        # 本地規則模式必須誠實標示 limited_local_fallback（且評分受誠實上限約束）
        _, report_local = validate_and_sanitize_note_content(raw, generation_mode="local_rule_fallback")
        self.assertEqual(report_local["status"], "limited_local_fallback")
        self.assertLessEqual(report_local["score"], 72)

    # 3. 雲端 AI 滾動上下文、單批失敗自動重試、retry_failed_batches() 與手動編輯 pending_refresh 保護 + 金鑰零洩漏
    def test_03_cloud_rolling_context_batch_retry_and_manual_edit_protection(self):
        metas = [
            {
                "material_id": "mat-multi-batch",
                "title": "作業系統核心講義.pdf",
                "original_filename": "os.pdf",
                "file_type": "pdf",
                "subject": "作業系統",
                "page_count": 3,
                "parse_status": "已解析",
            }
        ]
        contents = {
            "mat-multi-batch": {
                "file_type": "PDF",
                "page_count": 3,
                "pages": [
                    {"page": 1, "text": "行程管理\n行程(Process)：正在執行中的程式實例。", "char_count": 35},
                    {"page": 2, "text": "執行緒管理\n執行緒(Thread)：CPU 排程的基本單位。", "char_count": 35},
                    {"page": 3, "text": "死結條件\n互斥與循環等待是死結的必要條件。", "char_count": 35},
                ],
            }
        }
        mat_svc = _InMemoryMaterialService(metas, contents)
        svc = StudyNoteService(
            repository=self.repo,
            materials_loader=mat_svc.list_materials,
            content_loader=mat_svc.get_material_content,
            max_units_per_batch=1,
            max_batch_retries=1,
        )
        secret_key = "sk-test-secret-do-not-leak-99999"
        seen_prompts = []
        progress_events = []
        fail_batch2_permanently = True

        def _mock_llm(prompt, **kwargs):
            seen_prompts.append(prompt)
            if "<BATCH_SUMMARIES>" in prompt:
                return {
                    "chapter_outline": [
                        {"heading": "行程與執行緒", "summary": "核心概念整合", "source_unit_ids": ["U1", "U2", "U3"]}
                    ],
                    "section_highlights": [
                        {
                            "section_title": "行程與死結",
                            "points": [
                                {"text": "行程擁有獨立位址空間，執行緒共享位址空間。", "source_unit_ids": ["U1", "U2"]},
                                {"text": "死結需同時滿足四個必要條件。", "source_unit_ids": ["U3"]},
                            ],
                        }
                    ],
                    "core_concepts": [
                        {"term": "行程 (Process)", "definition": "正在執行中的程式實例。", "plain_explanation": "載入記憶體跑起來的程式。", "source_unit_ids": ["U1"]},
                        {"term": "執行緒 (Thread)", "definition": "CPU 排程的基本單位。", "plain_explanation": "行程內的輕量執行流。", "source_unit_ids": ["U2"]},
                    ],
                    "important_formulas": [],
                    "symbol_definitions": [],
                    "examples_and_applications": [
                        {
                            "title": "AI 補充類比",
                            "description": "把行程比喻成獨立辦公室，執行緒比喻成同辦公室內的協作人員。",
                            "support_type": "ai_extension",
                            "source_unit_ids": [],
                        }
                    ],
                    "common_misconceptions": [
                        {
                            "concept_a": "行程",
                            "concept_b": "執行緒",
                            "misconception": "兩者記憶體共享方式",
                            "clarification": "行程彼此隔離，同行程之執行緒共享記憶體。",
                            "source_unit_ids": ["U1", "U2"],
                        }
                    ],
                }

            if "[UNIT U2 " in prompt and fail_batch2_permanently:
                raise RuntimeError(f"Upstream timeout using key {secret_key}")

            import re as _re
            uid = _re.findall(r"\[UNIT (U\d+)\b", prompt)[0]
            if uid == "U1":
                term, defn = "行程 (Process)", "正在執行中的程式實例。"
            elif uid == "U2":
                term, defn = "執行緒 (Thread)", "CPU 排程的基本單位。"
            else:
                term, defn = "死結", "互斥與循環等待是死結的必要條件。"
            return {
                "chapter_outline": [{"heading": f"單元_{uid}", "summary": defn, "source_unit_ids": [uid]}],
                "section_highlights": [{"section_title": f"單元_{uid}", "points": [{"text": defn, "source_unit_ids": [uid]}]}],
                "core_concepts": [{"term": term, "definition": defn, "plain_explanation": defn, "source_unit_ids": [uid]}],
                "important_formulas": [],
                "symbol_definitions": [],
                "examples_and_applications": [],
                "common_misconceptions": [],
            }

        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": secret_key},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_mock_llm):
            res = svc.generate_and_save_note(
                subject="作業系統",
                material_ids=["mat-multi-batch"],
                progress_callback=lambda step, total, d: progress_events.append((step, total, d)),
            )

        note = res["bundle"]["note"]
        nid = res["note_id"]
        self.assertEqual(note["generation_mode"], "cloud_ai_partial")
        self.assertEqual(note["ai_info"]["failed_batches"], 1)
        self.assertGreaterEqual(note["ai_info"]["total_retries"], 1)
        self.assertEqual(len(note["ai_info"]["batch_checkpoints"]), 3)
        self.assertTrue(len(progress_events) >= 3)
        # 驗證滾動上下文：後續批次 prompt 應收到前批概念（行程）
        u3_prompts = [p for p in seen_prompts if "[UNIT U3 " in p]
        self.assertTrue(u3_prompts)
        self.assertIn("行程 (Process)", u3_prompts[0])
        # 嚴格確認 API Key 絕不殘留於任何欄位或 checkpoint
        self.assertNotIn(secret_key, json.dumps(res["bundle"], ensure_ascii=False))

        # 使用者手動編輯此部分完成筆記
        svc.edit_note(
            nid,
            title="我的作業系統手寫版",
            edited_markdown="# 我的作業系統手寫版\n- 手動補充重點",
            edit_note="手動補充",
        )

        # 修正雲端異常後，只重試失敗批次（應只呼叫 U2＋彙整，不重跑 U1/U3，且因有手動編輯進入 pending_refresh！）
        fail_batch2_permanently = False
        seen_prompts.clear()
        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": secret_key},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_mock_llm):
            retry_res = svc.retry_failed_batches(nid, overwrite_user_edits=False)

        self.assertTrue(retry_res["retried"])
        self.assertTrue(retry_res["requires_confirmation"])
        self.assertEqual(retry_res["bundle"]["user_edited_content"]["title"], "我的作業系統手寫版")
        # 確認沒有重跑成功的 U1 與 U3 批次
        self.assertFalse(any("[UNIT U1 " in p for p in seen_prompts))
        self.assertFalse(any("[UNIT U3 " in p for p in seen_prompts))
        self.assertTrue(any("[UNIT U2 " in p for p in seen_prompts))

        # 套用待確認版本 -> 成為 v3 cloud_ai，且 ai_extension 在 HTML 明確標示
        applied = svc.apply_pending_refresh(nid)
        self.assertEqual(applied["bundle"]["note"]["generation_mode"], "cloud_ai")
        self.assertEqual(applied["bundle"]["note"]["ai_info"]["failed_batches"], 0)
        html_out = render_note_detail_html(applied["bundle"])
        self.assertIn("AI 延伸補充（非教材原文）", html_out)
        self.assertIn("sf-note-quality-card", html_out)

    # 4. 依教材篩選（Service + UI Controller）與空 Workspace fail-closed
    def test_04_material_filter_and_empty_workspace_isolation(self):
        metas = [
            {"material_id": "m-a", "title": "線性代數一.pdf", "file_type": "pdf", "subject": "線性代數", "page_count": 1, "parse_status": "已解析"},
            {"material_id": "m-b", "title": "線性代數二.pdf", "file_type": "pdf", "subject": "線性代數", "page_count": 1, "parse_status": "已解析"},
        ]
        contents = {
            "m-a": {"file_type": "PDF", "page_count": 1, "pages": [{"page": 1, "text": "向量空間\n向量空間：對加法與純量乘法封閉的集合。", "char_count": 30}]},
            "m-b": {"file_type": "PDF", "page_count": 1, "pages": [{"page": 1, "text": "特徵值\n特徵值：滿足 A v = λ v 的純量 λ。", "char_count": 30}]},
        }
        ws_svc = _InMemoryWorkspaceService({
            "ws-empty": {"workspace_id": "ws-empty", "name": "空資料夾", "material_ids": []},
            "ws-la": {"workspace_id": "ws-la", "name": "線代專區", "material_ids": ["m-a"]},
        })
        mat_svc = _InMemoryMaterialService(metas, contents)
        svc = StudyNoteService(
            repository=self.repo,
            workspace_service=ws_svc,
            materials_loader=mat_svc.list_materials,
            content_loader=mat_svc.get_material_content,
        )
        ctrl = StudyNotesUIController(
            study_note_service=svc,
            workspace_service=ws_svc,
            materials_loader=mat_svc.list_materials,
        )

        with self._clean_ai_env():
            n1 = svc.generate_and_save_note(subject="線性代數", material_ids=["m-a"])["note_id"]
            n2 = svc.generate_and_save_note(subject="線性代數", material_ids=["m-b"])["note_id"]

            # 依 material_id 篩選精準隔離
            only_a = svc.list_notes(global_only=True, material_id="m-a")
            self.assertEqual([x["note_id"] for x in only_a], [n1])
            view_b = ctrl.build_panel_view(
                scope_value=SCOPE_GLOBAL_VAL,
                filter_subject=SUBJECT_ALL_FILTER_VAL,
                filter_material_id="m-b",
            )
            self.assertEqual([v for _, v in view_b["note_choices"]], [n2])

            # 空 Workspace 嚴格 fail-closed，不可存取全域教材
            with self.assertRaises(StudyNoteValidationError):
                svc.generate_and_save_note(workspace_id="ws-empty", subject="線性代數", material_ids=["m-a"])

    # 5. 舊版正式筆記 JSON 向後相容實測（嚴格唯讀，絕不修改原檔）
    def test_05_legacy_saved_note_backward_compatibility(self):
        if not REAL_LEGACY_NOTE_PATH.exists():
            self.skipTest("工作區不存在舊版正式筆記檔，略過")

        raw_legacy = json.loads(REAL_LEGACY_NOTE_PATH.read_text(encoding="utf-8"))
        # 1. 通過新模型驗證
        validate_study_note_bundle(raw_legacy)
        # 2. 複製到隔離暫存 repo 後完整讀取、渲染 Markdown 與 HTML 皆零錯誤
        tmp_notes_dir = Path(self.tmp_dir) / "legacy_repo" / "notes"
        tmp_notes_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REAL_LEGACY_NOTE_PATH, tmp_notes_dir / REAL_LEGACY_NOTE_PATH.name)

        legacy_repo = JsonStudyNoteRepository(storage_dir=str(Path(self.tmp_dir) / "legacy_repo"))
        legacy_repo.verify_and_recover_index()
        entries = legacy_repo.list_index_entries()
        self.assertEqual(len(entries), 1)
        loaded = legacy_repo.load_note(entries[0]["note_id"])
        self.assertIsNotNone(loaded)

        md = render_structured_note_markdown(loaded["structured_content"], title=loaded["note"]["title"])
        html_out = render_note_detail_html(loaded)
        self.assertTrue(len(md) > 100)
        self.assertIn("sf-note-detail", html_out)
        self.assertIn(loaded["note"]["title"], html_out)

    # 6. 真實 65 頁統計學教材 + 真實 24 頁資料結構教材 + 真實錯題整合品質驗收（唯讀輸入、隔離輸出）
    def test_06_real_65p_statistics_and_24p_data_structures_and_wrong_question_review(self):
        if not (REAL_META_PATH.exists() and REAL_CONTENT_PATH.exists()):
            self.skipTest("工作區不存在真實上傳教材檔，略過")

        all_metas = json.loads(REAL_META_PATH.read_text(encoding="utf-8"))
        all_contents = json.loads(REAL_CONTENT_PATH.read_text(encoding="utf-8"))
        mat_svc = _InMemoryMaterialService(all_metas, all_contents)
        note_svc = StudyNoteService(
            repository=self.repo,
            materials_loader=mat_svc.list_materials,
            content_loader=mat_svc.get_material_content,
        )

        # --- A. 65 頁統計學教材（機率2025.pdf）品質驗收 ---
        if STAT_PDF_ID in all_contents:
            with self._clean_ai_env():
                stat_res = note_svc.generate_and_save_note(subject="統計學", material_ids=[STAT_PDF_ID])
            sc = stat_res["bundle"]["structured_content"]
            qr = sc.get("quality_report") or {}

            # 1) 誠實標示本地規則備援，不偽裝雲端 AI
            self.assertEqual(stat_res["bundle"]["note"]["generation_mode"], "local_rule_fallback")
            self.assertEqual(qr.get("status"), "limited_local_fallback")

            # 2) 無教師姓名、Example、Note、Exercise、選擇題片段污染 core_concepts
            terms = [c["term"] for c in sc["core_concepts"]]
            self.assertGreaterEqual(len(terms), 6, f"應擷取足夠的真實核心概念：{terms}")
            for t in terms:
                self.assertNotIn("主講人", t)
                self.assertNotIn("皮世明", t)
                self.assertNotRegex(t, r"(?i)^(example|note|exercise|what|公式)$")
                self.assertNotIn("a)", t.lower())

            # 3) 重要公式不含事件定義、P(A|B) 完整未截斷，事件定義正確分流至 symbol_definitions
            formulas = [f["formula"] for f in sc["important_formulas"]]
            self.assertGreaterEqual(len(formulas), 5, f"應擷取真實統計公式：{formulas}")
            for f in formulas:
                self.assertNotIn("Planned to Purchase", f)
                self.assertNotIn("Actually Purchased", f)
                self.assertNotIn("marginal probability", f.lower())
            self.assertTrue(
                any("P(A|B)" in f.replace(" ", "") for f in formulas),
                f"條件機率公式 P(A|B) 應完整保留：{formulas}",
            )
            self.assertGreaterEqual(len(sc["symbol_definitions"]), 5, "事件／符號定義應獨立收納至 symbol_definitions")

            # 4) 絕不輸出空泛易混淆套話
            for mc in sc["common_misconceptions"]:
                self.assertNotIn("容易忽略教材提及的前提條件", str(mc.get("clarification") or ""))

            # 5) 來源為真實 PDF 頁碼且 100% 已驗證
            self.assertEqual(qr["checks"]["verified_citation_ratio"], 1.0)
            pages_cited = {s["page"] for s in sc["source_citations"] if s.get("page")}
            self.assertTrue(all(1 <= p <= 65 for p in pages_cited))

            # 6) 共用輔助上下文可正確供 ChapterReviewService 讀取（零欄位失配）
            ref_notes, aux_prompt_text = note_svc.get_auxiliary_notes_context(
                subject_name="統計學",
                material_ids=[STAT_PDF_ID],
            )
            self.assertEqual(len(ref_notes), 1)
            self.assertIn("核心概念", aux_prompt_text)
            self.assertIn("重要公式", aux_prompt_text)

            # 7) 真實錯題整合至 ChapterReviewService：產出具體教學級補充解釋與真實頁碼
            if REAL_WRONG_Q_PATH.exists():
                raw_wq = json.loads(REAL_WRONG_Q_PATH.read_text(encoding="utf-8"))
                wq_items = raw_wq.get("items") if isinstance(raw_wq, dict) else raw_wq
                real_wrongs = list(wq_items.values()) if isinstance(wq_items, dict) else list(wq_items or [])
                cr_repo = JsonChapterReviewRepository(storage_dir=os.path.join(self.tmp_dir, "chapter_reviews"))
                cr_svc = ChapterReviewService(
                    repository=cr_repo,
                    study_note_service=note_svc,
                    wrong_question_service=_StaticWrongQuestionService(real_wrongs),
                    materials_loader=mat_svc.list_materials,
                    content_loader=mat_svc.get_material_content,
                )
                with self._clean_ai_env():
                    cr_res = cr_svc.generate_chapter_review(
                        subject="統計學",
                        material_ids=[STAT_PDF_ID],
                    )
                cr_content = cr_res["review_content"]
                # 驗證已透過共用 get_auxiliary_notes_context 讀入輔助筆記
                ref_ids = [r.get("note_id") for r in (cr_content.get("referenced_notes") or [])]
                self.assertIn(stat_res["note_id"], ref_ids)
                # 驗證錯題補充解釋包含真實錯因分析、教材定義對照與真實 PDF 頁碼來源
                pwf = cr_content.get("personal_weakness_focus") or {}
                pts = pwf.get("priority_topics") or []
                self.assertTrue(pts, "應針對真實錯題產生個人化優先複習主題")
                pt_texts = " ".join(
                    f"{p.get('topic')} {p.get('reason')} {p.get('suggested_action')}"
                    for p in pts
                )
                self.assertIn("錯題診斷焦點", pt_texts)
                self.assertIn("教材定義對照", pt_texts)
                self.assertTrue(any(p.get("citation_status") == "cited" for p in pts))

        # --- B. 24 頁資料結構教材（堆疊.pdf）跨領域泛化驗證 ---
        if DS_PDF_ID in all_contents:
            with self._clean_ai_env():
                ds_res = note_svc.generate_and_save_note(subject="資料結構", material_ids=[DS_PDF_ID])
            ds_sc = ds_res["bundle"]["structured_content"]
            ds_formulas = [f["formula"] for f in ds_sc["important_formulas"]]
            # 不得包含偽代碼迴圈或函式呼叫雜訊
            for f in ds_formulas:
                self.assertNotIn("to n-1 do", f.lower())
                self.assertNotIn("push(5)", f.lower())
            # 應能正確辨識演算法複雜度 O(n) / O(1)
            self.assertTrue(
                any("O(" in f for f in ds_formulas),
                f"資料結構教材應能通用辨識複雜度表示式：{ds_formulas}",
            )
            # 不得將普通英文句子 "but not" 誤當比較對
            for mc in ds_sc["common_misconceptions"]:
                self.assertNotIn("but not", str(mc.get("concept_a") or "").lower())


if __name__ == "__main__":
    unittest.main()
