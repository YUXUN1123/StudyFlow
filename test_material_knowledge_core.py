# test_material_knowledge_core.py
"""Phase 2 測試：MaterialKnowledgePack（MKP）資料模型不變量、5 維隔離快取、三階段深度引擎與誠實降級。
所有測試使用隔離暫存目錄與受控 Mock，絕不呼叫真實雲端 API，絕不修改正式 data/ 資料。
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.material_knowledge_models import (
    build_material_knowledge_pack,
    validate_material_knowledge_pack,
)
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import (
    MaterialKnowledgeService,
    MaterialKnowledgeValidationError,
    project_mkp_to_study_note_content,
)
from src.data.parser_service import DocumentParserService, TEXTBOOK_PARSER_VERSION


class _FakeWorkspaceService:
    def __init__(self, allowed_map):
        self._allowed = allowed_map

    def is_active_workspace(self, ws_id):
        return ws_id in self._allowed

    def resolve_allowed_material_ids(self, ws_id):
        return list(self._allowed.get(ws_id, []))


class _ScriptedLLM:
    """受控劇本 LLM（記錄呼叫參數，支援測試 Stage A/B/C、視覺失敗降級、單單元重試與分段藍圖）。"""

    def __init__(self, responses, *, provider="gemini", model="gemini-3.8-flash", capability=None, has_key=True):
        self._responses = list(responses)
        self._provider = provider
        self._model = model
        self._capability = capability or {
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
        self._has_key = has_key
        self.calls = []

    def resolve_runtime_config(self, **kwargs):
        return {
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": self._provider,
            "model": self._model,
            "has_key": self._has_key,
        }

    def get_model_capability(self, provider, model):
        return dict(self._capability)

    def generate_json(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        if not self._responses:
            raise RuntimeError("腳本回應已用盡")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        if callable(nxt):
            return nxt(prompt, kwargs)
        return nxt


class TestPhase2MaterialKnowledgeCore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp"))

    def tearDown(self):
        self._tmp.cleanup()

    def _make_sample_materials(self):
        metas = [{
            "material_id": "mat-prob-01",
            "original_filename": "機率測試講義.pdf",
            "file_type": "PDF",
            "subject": "統計學",
            "page_count": 4,
        }]
        contents = {
            "mat-prob-01": {
                "file_type": "PDF",
                "parser_version": TEXTBOOK_PARSER_VERSION,
                "page_count": 4,
                "pages": [
                    {
                        "page": 1,
                        "text": "樣本空間與互斥事件：若兩個事件不可能同時發生，則 P(A ∩ B) = 0。A = Planned to Purchase 僅為例題事件符號。",
                        "raw_text": "樣本空間與互斥事件：若兩個事件不可能同時發生，則 P(A ∩ B) = 0。",
                        "clean_text": "樣本空間與互斥事件：若兩個事件不可能同時發生，則 P(A ∩ B) = 0。",
                        "image_count": 0,
                        "drawing_count": 2,
                        "pua_char_count": 0,
                        "suspected_formula_encoding_loss": False,
                        "visual_signals": [],
                        "visual_priority": 0,
                    },
                    {
                        "page": 2,
                        "text": "條件機率與獨立事件：P(A|B) = P(A ∩ B) / P(B)。若獨立則 P(A ∩ B) = P(A)P(B)。",
                        "raw_text": "條件機率與獨立事件：P(A|B) = P(A ∩ B) / P(B)。",
                        "clean_text": "條件機率與獨立事件：P(A|B) = P(A ∩ B) / P(B)。",
                        "image_count": 0,
                        "drawing_count": 2,
                        "pua_char_count": 0,
                        "suspected_formula_encoding_loss": False,
                        "visual_signals": [],
                        "visual_priority": 0,
                    },
                    {
                        "page": 3,
                        "text": "全機率定理與貝氏定理：P(A) = P(A|B1)P(B1) + P(A|B2)P(B2)。範例：下雨機率 0.3，下雨塞車 0.8，不下雨塞車 0.2。",
                        "raw_text": "全機率定理與貝氏定理 [SYM?]",
                        "clean_text": "全機率定理與貝氏定理：P(A) = P(A|B1)P(B1) + P(A|B2)P(B2)。",
                        "image_count": 1,
                        "drawing_count": 30,
                        "pua_char_count": 2,
                        "suspected_formula_encoding_loss": True,
                        "visual_signals": ["suspected_formula_encoding_loss", "complex_vector_diagram"],
                        "visual_priority": 160,
                    },
                    {
                        "page": 4,
                        "text": "排列與組合：7 本不同書籍挑 3 本排成一列有順序性，故使用排列 P(7,3) = 7*6*5 = 210；若不計順序則用組合 C(7,3) = 35。",
                        "raw_text": "排列與組合：7 本不同書籍挑 3 本排成一列有順序性，故使用排列 P(7,3) = 210。",
                        "clean_text": "排列與組合：7 本不同書籍挑 3 本排成一列有順序性，故使用排列 P(7,3) = 210。",
                        "image_count": 0,
                        "drawing_count": 0,
                        "pua_char_count": 0,
                        "suspected_formula_encoding_loss": False,
                        "visual_signals": [],
                        "visual_priority": 0,
                    },
                ],
            }
        }
        return metas, contents

    # ==================== 1. MKP 資料模型不變量 ====================

    def test_01_mkp_model_enforces_zero_fake_citations_and_strips_secrets(self):
        """無已驗證來源絕不可標記為 cited；敏感欄位自動剝除；竄改後被 validate 拒絕"""
        built = build_material_knowledge_pack({
            "workspace_id": "ws-1",
            "owner_user_id": "user-a",
            "subject_name": "統計學",
            "material_ids": ["mat-1"],
            "api_key": "sk-must-be-stripped",
            "concepts": [
                {
                    "name": "無來源概念",
                    "definition": "測試定義",
                    "sources": [],
                    "citation_status": "cited",  # 故意請求 cited，應被強制降為 unverified
                },
                {
                    "name": "有真實來源概念",
                    "definition": "測試定義",
                    "sources": [{
                        "material_id": "mat-1",
                        "material_title": "講義.pdf",
                        "file_type": "pdf",
                        "page": 3,
                        "verified": True,
                    }],
                    "citation_status": "cited",
                },
            ],
        })
        self.assertNotIn("api_key", json.dumps(built))
        self.assertEqual(built["concepts"][0]["citation_status"], "unverified")
        self.assertEqual(built["concepts"][1]["citation_status"], "cited")
        self.assertEqual(validate_material_knowledge_pack(built), [])

        # 若外部強制篡改無來源項目為 cited，validate 必須拒絕
        tampered = json.loads(json.dumps(built))
        tampered["concepts"][0]["citation_status"] = "cited"
        errs = validate_material_knowledge_pack(tampered)
        self.assertTrue(any("禁止標記為 cited" in e for e in errs))

    # ==================== 2. 雲端三階段管線、去噪閘門與五維快取隔離 ====================

    def test_02_cloud_3stage_pipeline_quality_gate_and_5d_isolated_cache(self):
        """三階段深度理解正確過濾符號定義與空泛雜訊、命中 5 維快取、並嚴格隔離 Workspace 與使用者"""
        metas, contents = self._make_sample_materials()
        ws_svc = _FakeWorkspaceService({"ws-a": ["mat-prob-01"], "ws-b": ["mat-prob-01"]})

        scripted = _ScriptedLLM([
            # Stage A: 全域知識藍圖（刻意漏掉第 4 頁，測試 Coverage Gate 自動補回！）
            {
                "title": "機率論核心架構",
                "executive_summary": "從互斥事件、條件機率到全機率與排列組合的完整脈絡。",
                "learning_objectives": ["區分互斥與獨立", "正確計算全機率與排列"],
                "prerequisites": ["基本集合運算"],
                "glossary": [{"term": "全機率定理", "brief": "加權合併各互斥情境之條件機率"}],
                "skipped_noise_unit_ids": [],
                "units": [
                    {
                        "unit_id": "ku-1",
                        "title": "事件關係與條件機率",
                        "why_it_matters": "建立條件與獨立判斷基礎",
                        "prerequisite_unit_ids": [],
                        "leads_to_unit_ids": ["ku-2"],
                        "source_unit_ids": ["U:mat-prob-01:p1", "U:mat-prob-01:p2"],
                    },
                    {
                        "unit_id": "ku-2",
                        "title": "全機率定理與排列組合",
                        "why_it_matters": "掌握邊際機率加權與計數順序",
                        "prerequisite_unit_ids": ["ku-1"],
                        "leads_to_unit_ids": [],
                        "source_unit_ids": ["U:mat-prob-01:p3"],  # p4 故意遺漏以驗證 Coverage Gate
                    },
                ],
            },
            # Stage B - Unit 1（故意混入雜訊概念與符號定義公式，驗證確定性閘門剔除）
            {
                "narrative_markdown": "## 1. 事件關係與條件機率\n\n互斥代表交集為空 [第 1 頁]；獨立代表互不影響 [第 2 頁]。",
                "key_points": ["互斥事件 P(A∩B)=0", "獨立事件 P(A∩B)=P(A)P(B)"],
                "concepts": [
                    {"name": "主講人: 王老師", "definition": "課程講者", "source_unit_ids": ["U:mat-prob-01:p1"]},
                    {"name": "互斥事件", "definition": "兩事件不可同時發生，交集為空集合。", "intuitive_explanation": "硬幣不能同時正反面", "when_to_use_or_recognize": "題目說不可同時發生", "importance": "high", "source_unit_ids": ["U:mat-prob-01:p1"]},
                ],
                "formulas": [
                    {"name": "符號A", "formula_plain": "A = Planned to Purchase", "when_to_use": "定義符號", "source_unit_ids": ["U:mat-prob-01:p1"]},
                    {"name": "條件機率公式", "formula_latex": "P(A\\mid B) = \\frac{P(A \\cap B)}{P(B)}", "formula_plain": "P(A|B) = P(A ∩ B) / P(B)", "variables": [{"symbol": "P(B)", "meaning": "條件事件機率且大於0"}], "when_to_use": "已知事件 B 發生求 A 的機率", "common_mistakes": "分母誤放 P(A)", "formula_type": "statistical_formula", "source_unit_ids": ["U:mat-prob-01:p2"]},
                ],
                "worked_examples": [],
                "misconceptions": [
                    {"trap": "把互斥當獨立", "why_wrong": "若兩事件機率皆大於0，互斥代表交集為0，絕不等於乘積。", "how_to_avoid": "先檢查 P(A∩B) 是 0 還是 P(A)P(B)", "source_unit_ids": ["U:mat-prob-01:p1", "U:mat-prob-01:p2"]},
                ],
            },
            # Stage B - Unit 2（應自動收到 p4！）
            lambda prompt, kwargs: {
                "narrative_markdown": "## 2. 全機率定理與排列組合\n\n計算邊際機率需納入所有互斥情境並以先驗機率加權 [第 3 頁]；排列重視順序 [第 4 頁]。",
                "key_points": ["邊際機率須加權全部互斥情境", "排列重視順序 P(n,r)，組合不重順序 C(n,r)"],
                "concepts": [
                    {"name": "排列 (Permutation)", "definition": "從 n 個相異物取 r 個排成有順序的序列。", "intuitive_explanation": "名次或座位對調算不同結果", "when_to_use_or_recognize": "題目強調排成一列、順序不同視為不同", "importance": "high", "source_unit_ids": ["U:mat-prob-01:p4"]},
                ],
                "formulas": [
                    {"name": "全機率定理", "formula_latex": "P(A)=\\sum_{i=1}^{k}P(A\\mid B_i)P(B_i)", "formula_plain": "P(A) = P(A|B1)P(B1) + P(A|B2)P(B2)", "variables": [{"symbol": "B_i", "meaning": "互斥且窮盡的分割事件"}], "when_to_use": "求跨多種互斥情境的邊際總機率", "common_mistakes": "忘記乘上各情境先驗機率 P(B_i)", "formula_type": "statistical_formula", "source_unit_ids": ["U:mat-prob-01:p3"]},
                ],
                "worked_examples": [
                    {
                        "title": "下雨與塞車邊際機率",
                        "problem_statement": "下雨機率 0.3，下雨塞車 0.8，不下雨塞車 0.2，求塞車總機率。",
                        "formula_or_method_choice": "情境互斥且窮盡（下雨／不下雨），套用全機率定理。",
                        "step_by_step_solution": ["P(不下雨)=1-0.3=0.7", "P(塞車)=0.8×0.3+0.2×0.7=0.24+0.14=0.38"],
                        "final_answer": "0.38",
                        "key_takeaway": "不可直接平均 0.8 與 0.2，必須以先驗機率加權。",
                        "solution_provenance": "ai_derived_solution",
                        "source_unit_ids": ["U:mat-prob-01:p3"],
                    }
                ],
                "misconceptions": [],
            },
            # Stage C: 全域比較與知識圖譜
            {
                "comparisons": [
                    {
                        "title": "排列 vs. 組合",
                        "items": ["排列 P(n,r)", "組合 C(n,r)"],
                        "dimensions": [{"dimension": "順序影響", "values": ["交換順序算不同結果", "交換順序算同一結果"]}],
                        "decision_rule": "將選出的兩個項目對調，若意義不同就是排列。",
                        "source_unit_ids": ["U:mat-prob-01:p4"],
                    }
                ],
                "edges": [{"from": "ku-1", "to": "ku-2", "relation": "prerequisite"}],
            },
        ])

        svc = MaterialKnowledgeService(
            repository=self.repo,
            workspace_service=ws_svc,
            materials_loader=lambda: metas,
            content_loader=lambda mid: contents.get(mid),
            file_path_resolver=lambda mid: None,  # 無實體 PDF → p3 誠實記錄 failed_pages
            llm_client=scripted,
        )

        # 第 1 次建構（Workspace A, user-1）
        res1 = svc.get_or_build_pack(
            material_ids=["mat-prob-01"],
            subject_name="統計學",
            workspace_id="ws-a",
            owner_user_id="user-1",
        )
        self.assertFalse(res1["cache_hit"])
        pack1 = res1["pack"]
        self.assertEqual(pack1["generation"]["mode"], "cloud_ai")
        self.assertEqual(len(scripted.calls), 4)  # Stage A + 2 Units + Stage C

        # Coverage Gate 確實把漏掉的 p4 補入 ku-2！
        self.assertIn(4, pack1["knowledge_units"][1]["covered_pages"])
        # 去噪閘門：剔除「主講人」與「A = Planned to Purchase」
        concept_names = [c["name"] for c in pack1["concepts"]]
        self.assertNotIn("主講人: 王老師", concept_names)
        self.assertIn("互斥事件", concept_names)
        formula_plains = [f["formula_plain"] for f in pack1["formulas"]]
        self.assertFalse(any("Planned to Purchase" in x for x in formula_plains))
        self.assertEqual(len(formula_plains), 2)
        # 例題區分 AI 補解
        self.assertEqual(pack1["worked_examples"][0]["solution_provenance"], "ai_derived_solution")
        # 找不到實體 PDF 時，p3 誠實記錄於 failed_pages 且單元帶 vision_warnings
        self.assertEqual([fp["page"] for fp in pack1["generation"]["vision_summary"]["failed_pages"]], [3])
        self.assertTrue(bool(pack1["knowledge_units"][1]["vision_warnings"]))

        # 第 2 次相同條件 → 100% 命中快取，0 額外 LLM 呼叫
        res2 = svc.get_or_build_pack(
            material_ids=["mat-prob-01"],
            subject_name="統計學",
            workspace_id="ws-a",
            owner_user_id="user-1",
        )
        self.assertTrue(res2["cache_hit"])
        self.assertEqual(res2["pack"]["pack_id"], pack1["pack_id"])
        self.assertEqual(len(scripted.calls), 4)

        # 不同 Workspace（ws-b）或不同使用者（user-2）絕不可命中 ws-a / user-1 快取
        cached_other_ws = self.repo.find_by_cache_key(
            pack1["cache_keys"]["composite_cache_key"],
            workspace_id="ws-b",
            owner_user_id="user-1",
        )
        self.assertIsNone(cached_other_ws)
        cached_other_user = self.repo.find_by_cache_key(
            pack1["cache_keys"]["composite_cache_key"],
            workspace_id="ws-a",
            owner_user_id="user-2",
        )
        self.assertIsNone(cached_other_user)

        # StudyNote 投影相容性檢查
        sn_content = project_mkp_to_study_note_content(pack1, metas)
        self.assertEqual(sn_content["knowledge_pack_id"], pack1["pack_id"])
        self.assertEqual(len(sn_content["document_sections"]), 2)
        self.assertEqual(len(sn_content["concept_comparisons"]), 1)

    # ==================== 3. 單單元失敗保留與獨立重試 ====================

    def test_03_single_unit_failure_partial_and_independent_retry(self):
        """單單元失敗時保留成功單元並標記 partial；retry_failed_units 僅補跑失敗單元"""
        metas, contents = self._make_sample_materials()
        scripted = _ScriptedLLM([
            # Stage A
            {
                "title": "機率基礎",
                "executive_summary": "摘要",
                "units": [
                    {"unit_id": "ku-1", "title": "單元一", "source_unit_ids": ["U:mat-prob-01:p1", "U:mat-prob-01:p2"]},
                    {"unit_id": "ku-2", "title": "單元二", "source_unit_ids": ["U:mat-prob-01:p3", "U:mat-prob-01:p4"]},
                ],
            },
            # Unit 1 成功
            {
                "narrative_markdown": "## 1. 單元一完整教學",
                "key_points": ["核心重點1"],
                "concepts": [{"name": "樣本空間", "definition": "所有可能結果之集合", "source_unit_ids": ["U:mat-prob-01:p1"]}],
                "formulas": [],
                "worked_examples": [],
                "misconceptions": [],
            },
            # Unit 2 首次失敗（模擬 503 逾時）
            RuntimeError("gemini 服務暫時無法使用 (HTTP 503)"),
            # Stage C
            {"comparisons": [], "edges": []},
            # retry_failed_units() 只重跑 Unit 2！
            {
                "narrative_markdown": "## 2. 單元二補完完整教學",
                "key_points": ["全機率與排列核心重點"],
                "concepts": [{"name": "全機率定理", "definition": "以分割事件機率加權求總機率", "source_unit_ids": ["U:mat-prob-01:p3"]}],
                "formulas": [],
                "worked_examples": [],
                "misconceptions": [],
            },
        ])

        svc = MaterialKnowledgeService(
            repository=self.repo,
            materials_loader=lambda: metas,
            content_loader=lambda mid: contents.get(mid),
            file_path_resolver=lambda mid: None,
            llm_client=scripted,
        )
        r1 = svc.get_or_build_pack(material_ids=["mat-prob-01"], subject_name="統計學")
        p_partial = r1["pack"]
        self.assertEqual(p_partial["generation"]["mode"], "cloud_ai_partial")
        self.assertEqual(p_partial["generation"]["status"], "partial_completed")
        self.assertEqual(p_partial["generation"]["unit_execution_status"][0]["status"], "completed")
        self.assertEqual(p_partial["generation"]["unit_execution_status"][1]["status"], "failed")
        calls_before_retry = len(scripted.calls)

        # 獨立重試失敗單元
        r_retry = svc.retry_failed_units(p_partial["pack_id"])
        self.assertEqual(r_retry["retried_count"], 1)
        self.assertEqual(r_retry["remaining_failed"], 0)
        self.assertEqual(len(scripted.calls), calls_before_retry + 1)  # 嚴格只補打 1 次！
        p_done = r_retry["pack"]
        self.assertEqual(p_done["generation"]["mode"], "cloud_ai")
        self.assertEqual(p_done["generation"]["status"], "completed")
        self.assertIn("單元二補完完整教學", p_done["knowledge_units"][1]["narrative_markdown"])
        # Unit 1 內容完整保留
        self.assertIn("單元一完整教學", p_done["knowledge_units"][0]["narrative_markdown"])

    # ==================== 4. 模型能力感知分段藍圖 ====================

    def test_04_small_model_budget_triggers_segmented_blueprint(self):
        """當實際模型 effective_input_budget 小於教材 token 數時，自動切換為分段掃描藍圖"""
        metas, contents = self._make_sample_materials()
        # 故意放長每頁文字並設極小模型預算，觸發分段藍圖
        for p in contents["mat-prob-01"]["pages"]:
            p["text"] = p["text"] * 120
            p["clean_text"] = p["text"]

        small_cap = {
            "provider": "openai",
            "model": "custom-small-model",
            "max_context_tokens": 8000,
            "effective_input_budget": 1200,
            "max_output_tokens": 2048,
            "default_timeout": 60,
            "supports_vision": False,
            "supports_json_mode": False,
            "is_known_model": False,
        }
        scripted = _ScriptedLLM(
            [
                # 區段掃描 1..N + 合併藍圖 + 單元 1 + Stage C（用動態函式回應）
                lambda prompt, kwargs: {
                    "title": "長文測試",
                    "executive_summary": "分段藍圖摘要",
                    "units": [{"unit_id": "ku-1", "title": "核心單元", "source_unit_ids": ["U:mat-prob-01:p1", "U:mat-prob-01:p2", "U:mat-prob-01:p3", "U:mat-prob-01:p4"]}],
                }
            ] * 10,
            provider="openai",
            model="custom-small-model",
            capability=small_cap,
        )
        svc = MaterialKnowledgeService(
            repository=self.repo,
            materials_loader=lambda: metas,
            content_loader=lambda mid: contents.get(mid),
            file_path_resolver=lambda mid: None,
            llm_client=scripted,
        )
        res = svc.get_or_build_pack(material_ids=["mat-prob-01"], subject_name="統計學")
        pack = res["pack"]
        self.assertEqual(pack["generation"]["strategy_used"], "segmented_blueprint_then_unit_deep_write")
        # 模型不支援視覺 → p3 誠實列於 skipped_budget_pages，絕不假裝視覺成功
        self.assertEqual(pack["generation"]["vision_summary"]["succeeded_pages"], [])
        self.assertIn(3, pack["generation"]["vision_summary"]["skipped_budget_pages"])

    # ==================== 5. 無金鑰誠實本地降級（絕不冒充雲端 AI） ====================

    def test_05_no_api_key_builds_honest_local_fallback_never_labeled_cloud_ai(self):
        """無雲端 API Key 時誠實標記 local_rule_fallback 與 limited_local_fallback，並回報未解析視覺頁"""
        metas, contents = self._make_sample_materials()
        no_key_llm = _ScriptedLLM([], has_key=False)
        svc = MaterialKnowledgeService(
            repository=self.repo,
            materials_loader=lambda: metas,
            content_loader=lambda mid: contents.get(mid),
            file_path_resolver=lambda mid: None,
            llm_client=no_key_llm,
        )
        res = svc.get_or_build_pack(material_ids=["mat-prob-01"], subject_name="統計學")
        pack = res["pack"]
        self.assertEqual(pack["generation"]["mode"], "local_rule_fallback")
        self.assertEqual(pack["generation"]["status"], "local_fallback_no_key")
        self.assertEqual(pack["quality_report"]["status"], "limited_local_fallback")
        self.assertIn(3, pack["quality_report"]["unprocessed_vision_pages"])
        self.assertEqual(len(no_key_llm.calls), 0)
        # 不得將 A = Planned to Purchase 混入公式區
        self.assertFalse(any("Planned to Purchase" in f["formula_plain"] for f in pack["formulas"]))


if __name__ == "__main__":
    unittest.main()
