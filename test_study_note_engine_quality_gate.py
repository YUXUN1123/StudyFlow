# test_study_note_engine_quality_gate.py
"""StudyFlow — StudyNote 教材理解與重點整理引擎升級之隔離驗證測試。

測試涵蓋三份真實教材（嚴格唯讀讀取 data/uploads，所有輸出寫入暫存目錄）：
1. lecture8_3-SQL Injection攻擊-二乙.pdf（12 頁，含行政封面／聯絡頁與大量低字數截圖頁）
2. 機率2025 (3).pdf（65 頁，統計學／數學公式與例題）
3. Ch06-1_Stacks_堆疊.pdf（24 頁，資料結構／程式碼與複雜度）

測試情境：
- 本地基礎文字草稿模式（無雲端 AI）：雜訊過濾、定義與原理不重複複製、7 維度檢查閘門、行政頁不計入視覺分母、閱讀頁與 PDF 保留草稿警示且無技術中繼資料外洩。
- Mock 視覺雲端流程測試（明確僅驗證程式資料流、Coverage Gate、Visual Triage 行政頁降權、images 傳遞與結構化閘門，不宣稱取代真實雲端 AI 語意品質驗證）。
- 雲端 API 失敗降級模式（Stage A 與 Stage B 失敗皆明確區分為 local_fallback_api_error，保留脫敏失敗原因、零金鑰洩漏）。
- 生成前引擎狀態顯示與 7 維度品質報告 UI 渲染。
- 短篇教材公平性（不因概念少單獨判不合格）與舊版快取相容性。
"""

import json
import os
import re
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from src.config import BASE_DIR
from src.data.learning_document_renderer import render_study_note_document_html
from src.data.llm_client import LLMClient
from src.data.material_knowledge_models import (
    MKP_PROMPT_VERSION,
    build_material_knowledge_pack,
    compute_composite_cache_key,
)
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService
from src.data.pdf_export_service import PdfExportService
from src.data.study_note_quality import (
    evaluate_study_note_quality_gate,
    is_administrative_page,
)
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import StudyNoteService
from src.ui.pages.study_notes_panel import (
    SCOPE_GLOBAL_VAL,
    StudyNotesUIController,
    _render_quality_report_html,
)


def _load_real_materials_readonly():
    meta_path = os.path.join(BASE_DIR, "data", "uploads", "materials_metadata.json")
    if not os.path.exists(meta_path):
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        all_meta = json.load(f)
    found = {}
    for m in all_meta:
        fn = str(m.get("original_filename") or "")
        fp = str(m.get("file_path") or "")
        if not fp or not os.path.exists(fp):
            continue
        if "SQL Injection" in fn and "sql" not in found:
            found["sql"] = m
        elif "機率2025" in fn and "prob" not in found:
            found["prob"] = m
        elif "堆疊" in fn and "stack" not in found:
            found["stack"] = m
    return found


class _NoKeyLLM:
    def resolve_runtime_config(self, **kwargs):
        return {
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "has_key": False,
            "config_error": None,
        }

    def get_model_capability(self, provider, model):
        return LLMClient.get_model_capability(provider, model)


class _MockVisionPipelineLLM:
    """Mock 多模態 LLM：僅用於驗證 Coverage Gate、Visual Triage 與 images 傳遞流程，
    絕不宣稱可驗證真實雲端 AI 之語意理解品質。
    """

    def __init__(self, *, fail_stage_a: bool = False, fail_stage_b: bool = False, leak_secret: str = ""):
        self.fail_stage_a = fail_stage_a
        self.fail_stage_b = fail_stage_b
        self.leak_secret = leak_secret
        self.calls = []

    def resolve_runtime_config(self, **kwargs):
        return {
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "has_key": True,
            "config_error": None,
        }

    def get_model_capability(self, provider, model):
        return {
            "provider": provider,
            "model": model,
            "effective_input_budget": 100000,
            "max_output_tokens": 8192,
            "supports_vision": True,
            "supports_json_mode": True,
            "default_timeout": 90,
        }

    def get_last_usage(self):
        return {"prompt_token_count": 1200, "candidates_token_count": 600, "total_token_count": 1800}

    def generate_json(self, **kwargs):
        prompt = str(kwargs.get("prompt") or "")
        images = list(kwargs.get("images") or [])
        self.calls.append({"prompt": prompt, "images_count": len(images), "images": images})

        if "全域知識藍圖" in prompt or "skipped_noise_unit_ids" in prompt:
            if self.fail_stage_a:
                raise RuntimeError(f"HTTP 503 Service Unavailable (api_key={self.leak_secret})")
            # 從藍圖 prompt 抓取實際 unit_id，刻意漏掉低字數圖片頁 p4 與 p6，驗證 Coverage Gate 自動補回！
            all_uids = re.findall(r"(U:[^\s|\]]+)", prompt)
            uid_by_page = {}
            for u in all_uids:
                pm = re.search(r":p(\d+)$", u)
                if pm:
                    uid_by_page[int(pm.group(1))] = u
            return {
                "title": "SQL Injection 攻防原理與實務防護講義",
                "executive_summary": "本講義整合 SQL Injection 攻擊成因、登入繞過與刪表手法、參數化查詢與前端驗證防禦，以及 Tomcat 編譯快取除錯要點。",
                "learning_objectives": [
                    "理解字串拼接 SQL 造成語法注入的根本成因",
                    "能以 PreparedStatement 與輸入驗證阻斷 SQL Injection",
                ],
                "prerequisites": ["基本 SQL 查詢語法", "JSP 與資料庫連線流程"],
                "glossary": [
                    {"term": "SQL Injection", "brief": "將惡意 SQL 片段透過輸入注入查詢指令的攻擊手法"},
                    {"term": "PreparedStatement", "brief": "JDBC 預編譯參數化查詢介面"},
                ],
                "skipped_noise_unit_ids": [uid_by_page[p] for p in (1, 2) if p in uid_by_page],
                "units": [
                    {
                        "unit_id": "ku-1",
                        "title": "SQL Injection 攻擊成因與實務手法",
                        "why_it_matters": "未經參數化的字串拼接會讓外部輸入改變 SQL 語法結構，導致認證繞過與資料毀損。",
                        "source_unit_ids": [uid_by_page[p] for p in (3, 5, 7, 8) if p in uid_by_page],
                        "prerequisite_unit_ids": [],
                        "leads_to_unit_ids": ["ku-2"],
                    },
                    {
                        "unit_id": "ku-2",
                        "title": "防禦對策、前後端參數傳遞與 Tomcat 除錯",
                        "why_it_matters": "結合後端 PreparedStatement 與前端驗證，並掌握 JSP 部署快取排錯，方能落實網站安全。",
                        "source_unit_ids": [uid_by_page[p] for p in (9, 10, 11, 12) if p in uid_by_page],
                        "prerequisite_unit_ids": ["ku-1"],
                        "leads_to_unit_ids": [],
                    },
                ],
            }

        if "全域跨單元統整" in prompt or "comparisons" in prompt and "正在撰寫知識單元" not in prompt:
            return {
                "executive_summary": "本講義系統整理 SQL Injection 攻防機制與 Tomcat 實務除錯要點。",
                "comparisons": [],
                "knowledge_graph_edges": [
                    {"from": "ku-1", "to": "ku-2", "relation": "prerequisite", "evidence": "先理解注入成因再學習參數化查詢防禦"}
                ],
            }

        if self.fail_stage_b:
            raise RuntimeError(f"HTTP 429 Quota Exceeded key={self.leak_secret}")

        # Stage B：從允許清單解析真實 unit_ids
        allowed_m = re.search(r"允許的代碼中選取：(\[[^\]]+\])", prompt)
        allowed_ids = json.loads(allowed_m.group(1)) if allowed_m else []
        first_uid = allowed_ids[0] if allowed_ids else ""
        second_uid = allowed_ids[1] if len(allowed_ids) > 1 else first_uid

        if "正在撰寫知識單元「SQL Injection 攻擊成因" in prompt:
            return {
                "narrative_markdown": (
                    "SQL Injection 發生於後端以字串直接拼接使用者輸入來組合 SQL 指令時。"
                    "當輸入包含單引號與邏輯永真條件（如 `' OR 1 = 1`），資料庫會將原本的資料值誤解為可執行的 SQL 語句，"
                    "進而造成登入繞過或執行 `DROP TABLE` 等破壞性操作。"
                ),
                "key_points": [
                    "字串拼接式 SQL 讓使用者輸入直接改寫查詢條件與語法結構",
                    "透過 check.jsp 輸出實際 SQL 字串可直觀觀察語法被注入的過程",
                ],
                "concepts": [
                    {
                        "name": "SQL Injection（SQL 隱碼攻擊）",
                        "definition": "攻擊者透過網頁表單或參數注入惡意 SQL 片段，操控後端資料庫執行非預期指令的安全漏洞。",
                        "core_principle": "根本成因是「資料（Data）」與「指令（Code）」未分離，導致資料庫直譯器將外部字串當作 SQL 語法解析。",
                        "why_needed": "理解漏洞成因才能選擇正確的後端防禦機制。",
                        "intuitive_explanation": "就像在空白支票上直接把使用者填寫的文字接在指令後面，讓對方改寫整句命令。",
                        "applicable_conditions": "使用動態字串串接 SQL 語句之 Web 後端（如 JSP Statement）。",
                        "when_to_use_or_recognize": "檢查程式碼是否直接用 `+` 拼接 `request.getParameter(...)` 進入 SQL。",
                        "concrete_example": "輸入密碼 `' OR 1 = 1; drop table members; #` 使查詢永真並串接刪表指令。",
                        "importance": "high",
                        "provenance": "material_direct",
                        "source_unit_ids": [first_uid, second_uid] if first_uid else [],
                    },
                    {
                        "name": "最小權限原則（補充概念）",
                        "definition": "Web 應用程式連線資料庫的帳號應僅具備業務所需之最低權限，避免擁有 DROP TABLE 等高風險權限。",
                        "core_principle": "即使程式層出現注入漏洞，受限的資料庫帳號仍能縮減破壞半徑（縱深防禦）。",
                        "why_needed": "補充教材外的安全架構最佳實務。",
                        "intuitive_explanation": "只給櫃檯人員開收銀機的鑰匙，而不是整間金庫的主鑰匙。",
                        "importance": "medium",
                        "provenance": "ai_pedagogical_synthesis",
                        "source_unit_ids": [],
                    },
                ],
                "formulas": [],
                "worked_examples": [
                    {
                        "title": "登入驗證 SQL 繞過分析",
                        "problem_statement": "後端以字串拼接密碼欄位查詢 members 資料表，輸入 `' OR 1 = 1; #` 會如何改變 SQL？",
                        "known_conditions": "原查詢以單引號包覆輸入值並以 `#` 註解後續字元。",
                        "question_goal": "推導拼接後的實際 SQL 語義與安全風險。",
                        "concept_links": ["SQL Injection（SQL 隱碼攻擊）"],
                        "formula_or_method_choice": "逐字元還原 SQL 語法樹並檢視單引號閉合位置。",
                        "step_by_step_solution": [
                            "輸入開頭的單引號提前關閉原本的密碼字串常數。",
                            "`OR 1 = 1` 使 WHERE 子句恆為真，回傳資料表第一筆帳號。",
                            "`#` 註解掉原始查詢結尾多餘的單引號以避免語法錯誤。",
                        ],
                        "final_answer": "攻擊者無需正確密碼即可登入系統。",
                        "common_mistakes": "誤以為只有帳號欄位會被注入，忽略密碼與其他隱藏參數同樣危險。",
                        "key_takeaway": "任何來自用戶端的字串皆不可直接串接至 SQL。",
                        "solution_provenance": "material_original",
                        "source_unit_ids": [first_uid] if first_uid else [],
                    }
                ],
                "comparisons": [
                    {
                        "title": "Statement 字串拼接 vs. PreparedStatement 參數化查詢",
                        "items": ["Statement 字串拼接", "PreparedStatement 參數化查詢"],
                        "dimensions": [
                            {"dimension": "SQL 編譯時機", "values": ["每次執行時連同輸入一起解析", "先預編譯語法結構，再綁定純資料參數"]},
                            {"dimension": "防禦 SQL Injection 能力", "values": ["弱（易遭單引號與註解繞過）", "強（輸入一律視為純值，無法改寫語法）"]},
                        ],
                        "decision_rule": "凡涉及外部參數之資料庫查詢，一律改用 PreparedStatement。",
                        "provenance": "material_direct",
                        "source_unit_ids": [first_uid] if first_uid else [],
                    }
                ],
                "misconceptions": [
                    {
                        "trap": "以為只做前端 JavaScript 驗證就足以防範 SQL Injection",
                        "why_wrong": "攻擊者可直接繞過瀏覽器或修改 HTTP 請求送出惡意字串。",
                        "how_to_avoid": "必須在後端使用 PreparedStatement，前端驗證僅作輔助體驗。",
                        "provenance": "material_direct",
                        "source_unit_ids": [first_uid] if first_uid else [],
                    }
                ],
            }

        if "正在撰寫知識單元「防禦對策" in prompt:
            return {
                "narrative_markdown": (
                    "防禦 SQL Injection 的核心是在後端改用 `PreparedStatement` 搭配 `?` 佔位符綁定參數，"
                    "並輔以前端欄位格式檢查。此外，在 JSP／Tomcat 開發環境中若修改程式卻看到舊行為，"
                    "需清除 Tomcat 的 work 編譯快取目錄並重啟伺服器，確保前後端參數傳遞與最新程式碼同步。"
                ),
                "key_points": [
                    "後端以 PreparedStatement 將查詢語法與參數值徹底分離",
                    "前端驗證可阻擋一般誤輸入，但無法取代後端參數化查詢",
                    "Tomcat 出現舊畫面或異常行為時，檢查並清理 work 編譯快取目錄",
                ],
                "concepts": [
                    {
                        "name": "PreparedStatement（預編譯參數化查詢）",
                        "definition": "JDBC 提供的預編譯 SQL 介面，透過佔位符 `?` 與型別化 setter 傳入參數，防止注入攻擊。",
                        "core_principle": "資料庫引擎先固定 SQL 語法樹再填入參數值，使任何特殊字元僅作為純資料處理而無法改變指令結構。",
                        "why_needed": "是防堵 SQL Injection 最可靠且標準的後端解法。",
                        "intuitive_explanation": "先畫好固定格子的表格，再把資料填進格子裡，資料再怎麼寫都改不了表格欄位。",
                        "applicable_conditions": "所有接受外部輸入的 SQL 查詢、新增、更新與刪除操作。",
                        "importance": "high",
                        "provenance": "material_direct",
                        "source_unit_ids": [first_uid] if first_uid else [],
                    }
                ],
                "formulas": [],
                "worked_examples": [],
                "comparisons": [],
                "misconceptions": [],
            }

        # Coverage Gate 自動補回之低字數圖片頁單元（例如 p4 新聞截圖、p6 check.jsp 執行畫面）
        return {
            "narrative_markdown": (
                "本補充單元整理低文字密度圖片頁之視覺重點：第 4 頁呈現真實新聞事件截圖，"
                "第 6 頁展示 `check.jsp` 輸出使用者輸入字串與對應 SQL 查詢之實作畫面。"
            ),
            "key_points": [
                "第 4 頁新聞截圖佐證 SQL Injection 在實務網站上造成的個資外洩衝擊",
                "第 6 頁 check.jsp 畫面示範透過印出組合後 SQL 字串來觀察漏洞行為",
            ],
            "concepts": [],
            "formulas": [],
            "worked_examples": [],
            "comparisons": [],
            "misconceptions": [],
        }


class TestStudyNoteEngineQualityGate(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.export_dir = os.path.join(self._tmp.name, "exports")
        os.makedirs(self.export_dir, exist_ok=True)
        self.real_mats = _load_real_materials_readonly()

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_local_draft_three_real_textbooks_noise_dedup_7d_gate_and_pdf_warning(self):
        """實測三份真實教材（SQL Injection、機率2025、堆疊）本地草稿模式：雜訊零混入、7 維度閘門、PDF 保留草稿警示"""
        if len(self.real_mats) < 3:
            self.skipTest(f"缺少三份真實測試教材（目前僅找到：{list(self.real_mats.keys())}）")

        targets = [self.real_mats["sql"], self.real_mats["prob"], self.real_mats["stack"]]
        kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp_local"))
        note_repo = JsonStudyNoteRepository(storage_dir=os.path.join(self._tmp.name, "notes_local"))
        no_key = _NoKeyLLM()

        mkp_svc = MaterialKnowledgeService(
            repository=kp_repo,
            materials_loader=lambda: targets,
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            file_path_resolver=MaterialService.get_material_file_path,
            llm_client=no_key,
        )
        note_svc = StudyNoteService(
            repository=note_repo,
            knowledge_service=mkp_svc,
            materials_loader=lambda: targets,
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            llm_client=no_key,
        )

        # 1. SQL Injection (12 頁，含 2 頁行政封面／聯絡頁 + 10 頁有效截圖／教學頁)
        sql_mat = self.real_mats["sql"]
        sql_res = note_svc.generate_and_save_note(subject=sql_mat["subject"], material_ids=[sql_mat["material_id"]])
        sql_bundle = sql_res["bundle"]
        sql_note = sql_bundle["note"]
        sql_sc = sql_bundle["structured_content"]
        sql_qr = sql_sc["quality_report"]

        self.assertEqual(sql_note["generation_mode"], "local_rule_fallback")
        self.assertEqual(sql_note["generation_status"], "local_fallback_no_key")
        self.assertIn("本地基礎文字草稿", sql_note["generation_notice"])
        self.assertFalse(sql_qr["passed"], "本地草稿絕不可回報 passed=True")
        self.assertEqual(sql_qr["status"], "limited_local_fallback")

        # 驗證 7 個維度全部存在且具完整結構
        expected_7d = {
            "noise_ratio",
            "duplication_ratio",
            "concept_completeness",
            "chapter_structure_coherence",
            "definition_principle_distinctness",
            "source_traceability",
            "visual_and_formula_completeness",
        }
        checks = sql_qr.get("checks") or {}
        self.assertTrue(expected_7d.issubset(set(checks.keys())))
        for dim_k in expected_7d:
            d = checks[dim_k]
            self.assertIsInstance(d, dict)
            for req_f in ("actual", "threshold", "status", "evaluation_type", "reason"):
                self.assertIn(req_f, d, f"維度 {dim_k} 缺少欄位 {req_f}")
        # 本地模式語意維度必須誠實標記 unverified（絕不標成 passed）
        self.assertEqual(checks["concept_completeness"]["status"], "unverified")
        self.assertEqual(checks["definition_principle_distinctness"]["status"], "unverified")

        # 驗證視覺分母已排除行政頁 p01、p02（10 頁有效圖片頁，非 12 頁）
        vis_dim = checks["visual_and_formula_completeness"]
        self.assertEqual(sorted(vis_dim["admin_pages_excluded"]), [1, 2])
        self.assertEqual(vis_dim["effective_visual_candidate_count"], 10)
        self.assertEqual(vis_dim["resolved_visual_pages"], 0)

        # 驗證雜訊零混入 core_concepts，且無 definition == core_principle 機械複製
        for c in sql_sc.get("core_concepts") or []:
            term = str(c.get("term") or "")
            defn = str(c.get("definition") or "")
            prin = str(c.get("core_principle") or "")
            self.assertNotIn("@", term)
            self.assertNotIn("@", defn)
            self.assertNotIn(term.lower(), {"http", "https", "ftp"})
            self.assertNotIn("助教", term)
            self.assertNotIn("授課教師", term)
            self.assertNotIn("新聞事件", term)
            if defn and prin:
                self.assertNotEqual(defn.strip(), prin.strip(), f"概念 {term} 仍將 definition 機械複製到 core_principle")

        # 驗證實務案例／除錯內容未被誤刪（SQL Injection、Tomcat 除錯、前後端仍保留於講義中）
        full_sql_dump = json.dumps(sql_sc, ensure_ascii=False).lower()
        self.assertIn("sql injection", full_sql_dump)
        self.assertIn("tomcat", full_sql_dump)

        # 驗證閱讀頁與正式 PDF（clean_export=True）皆保留草稿警示，且無內部技術字串外洩
        reading_html = render_study_note_document_html(sql_bundle, for_pdf=False, clean_export=False)
        self.assertIn("sf-doc-draft-warning", reading_html)
        self.assertIn("本地基礎文字草稿", reading_html)

        pdf_res = PdfExportService.export_study_note_pdf(sql_bundle, output_dir=self.export_dir)
        self.assertTrue(pdf_res["success"] and pdf_res["format"] == "pdf")
        doc = pymupdf.open(pdf_res["file_path"])
        try:
            pdf_text = "\n".join(p.get_text("text") for p in doc)
        finally:
            doc.close()
        self.assertIn("草稿警示", pdf_text)
        self.assertIn("本地基礎文字草稿", pdf_text)
        for forbidden in ("local_rule_fallback", "mkp-", "note-", "cache_hit"):
            self.assertNotIn(forbidden, pdf_text)

        # 2. 機率2025 (65p) 與 Ch06-1 堆疊 (24p) 同樣驗證無機械複製、無雜訊與 7 維度完整
        for key_name in ("prob", "stack"):
            mat = self.real_mats[key_name]
            res = note_svc.generate_and_save_note(subject=mat["subject"], material_ids=[mat["material_id"]])
            sc = res["bundle"]["structured_content"]
            qr = sc["quality_report"]
            self.assertFalse(qr["passed"])
            self.assertTrue(expected_7d.issubset(set((qr.get("checks") or {}).keys())))
            self.assertGreater(len(sc.get("core_concepts") or []), 0)
            for c in sc.get("core_concepts") or []:
                self.assertNotIn("@", str(c.get("term") or ""))
                if c.get("definition") and c.get("core_principle"):
                    self.assertNotEqual(c["definition"].strip(), c["core_principle"].strip())

    def test_02_mock_vision_cloud_pipeline_low_text_image_pages_and_admin_demotion(self):
        """Mock 視覺雲端流程驗證（僅驗證管線資料流、Coverage Gate、行政頁降權、images 傳遞與 7 維度閘門，不代表真實雲端 AI 語意品質）"""
        if "sql" not in self.real_mats:
            self.skipTest("缺少 lecture8_3-SQL Injection攻擊-二乙.pdf")

        sql_mat = self.real_mats["sql"]
        kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp_mock_vis"))
        note_repo = JsonStudyNoteRepository(storage_dir=os.path.join(self._tmp.name, "notes_mock_vis"))
        mock_llm = _MockVisionPipelineLLM()

        mkp_svc = MaterialKnowledgeService(
            repository=kp_repo,
            materials_loader=lambda: [sql_mat],
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            file_path_resolver=MaterialService.get_material_file_path,
            llm_client=mock_llm,
        )
        note_svc = StudyNoteService(
            repository=note_repo,
            knowledge_service=mkp_svc,
            materials_loader=lambda: [sql_mat],
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            llm_client=mock_llm,
        )

        res = note_svc.generate_and_save_note(subject=sql_mat["subject"], material_ids=[sql_mat["material_id"]])
        bundle = res["bundle"]
        note = bundle["note"]
        sc = bundle["structured_content"]
        qr = sc["quality_report"]

        self.assertEqual(note["generation_mode"], "cloud_ai")
        self.assertEqual(note["generation_status"], "completed")
        self.assertTrue(qr["passed"], f"Mock 雲端完整輸出應通過 7 維度閘門，實際 issues={qr.get('issues')}")
        self.assertEqual(qr["status"], "passed")

        # 驗證視覺頁選取：行政頁 p01、p02 已排除，低字數截圖頁 p04、p06 等實際進入 Stage B images 參數
        vis_sum = sc.get("vision_summary") or {}
        succeeded_pages = sorted(vis_sum.get("succeeded_pages") or [])
        self.assertNotIn(1, succeeded_pages, "行政封面頁 p01 不應消耗視覺額度")
        self.assertNotIn(2, succeeded_pages, "行政聯絡頁 p02 不應消耗視覺額度")
        self.assertIn(4, succeeded_pages, "低字數截圖頁 p04（4 字）必須納入視覺解析")
        self.assertIn(6, succeeded_pages, "低字數截圖頁 p06（26 字）必須納入視覺解析")

        # 驗證 Coverage Gate 已補回 Stage A 未列出的 p04 與 p06，且 Stage B 真的收到圖片 payload
        covered_all = set()
        for ds in sc.get("document_sections") or []:
            covered_all.update(ds.get("covered_pages") or [])
        self.assertIn(4, covered_all, "Coverage Gate 必須補回低字數圖片頁 p04")
        self.assertIn(6, covered_all, "Coverage Gate 必須補回低字數圖片頁 p06")
        total_images_sent = sum(c["images_count"] for c in mock_llm.calls)
        self.assertGreaterEqual(total_images_sent, 6, "Stage B 必須實際夾帶算繪圖片至多模態請求")

        # 驗證教材直接引用與 AI 延伸補充清楚區隔
        concepts = sc.get("core_concepts") or []
        support_types = {c.get("support_type") for c in concepts}
        self.assertIn("material_direct", support_types)
        self.assertIn("ai_extension", support_types)

        # 驗證正式通過品質檢查的雲端講義不含本地草稿警示
        doc_html = render_study_note_document_html(bundle, for_pdf=False, clean_export=True)
        self.assertNotIn("sf-doc-draft-warning", doc_html)
        self.assertIn("AI 延伸補充", doc_html)

        # 驗證實體檔缺失時，視覺失敗頁碼與原因誠實保留，不偽裝成功
        kp_repo_fail = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp_vis_fail"))
        mkp_vis_fail = MaterialKnowledgeService(
            repository=kp_repo_fail,
            materials_loader=lambda: [sql_mat],
            content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
            file_path_resolver=lambda mid: None,  # 模擬找不到實體 PDF
            llm_client=_MockVisionPipelineLLM(),
        )
        out_fail = mkp_vis_fail.get_or_build_pack(
            material_ids=[sql_mat["material_id"]],
            subject_name=sql_mat["subject"],
            force_refresh=True,
        )
        failed_vis_list = (out_fail["pack"]["generation"]["vision_summary"] or {}).get("failed_pages") or []
        self.assertGreater(len(failed_vis_list), 0)
        self.assertTrue(all(isinstance(fp.get("page"), int) and fp.get("reason") for fp in failed_vis_list))
        self.assertFalse(out_fail["pack"]["quality_report"]["passed"])

    def test_03_cloud_api_failure_fallback_distinguished_from_no_key_and_zero_secret_leak(self):
        """雲端 API 失敗降級（Stage A 與 Stage B）必須標示 local_fallback_api_error、保留脫敏原因且絕不洩漏金鑰"""
        if "sql" not in self.real_mats:
            self.skipTest("缺少 lecture8_3-SQL Injection攻擊-二乙.pdf")
        sql_mat = self.real_mats["sql"]
        fake_secret = "AIzaSyFAKEKEY999999999SECRET"

        for case_name, fail_a, fail_b in (
            ("stage_a_error", True, False),
            ("stage_b_all_failed", False, True),
        ):
            kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, f"kp_{case_name}"))
            note_repo = JsonStudyNoteRepository(storage_dir=os.path.join(self._tmp.name, f"notes_{case_name}"))
            failing_llm = _MockVisionPipelineLLM(fail_stage_a=fail_a, fail_stage_b=fail_b, leak_secret=fake_secret)
            mkp_svc = MaterialKnowledgeService(
                repository=kp_repo,
                materials_loader=lambda: [sql_mat],
                content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
                file_path_resolver=MaterialService.get_material_file_path,
                llm_client=failing_llm,
            )
            note_svc = StudyNoteService(
                repository=note_repo,
                knowledge_service=mkp_svc,
                materials_loader=lambda: [sql_mat],
                content_loader=lambda mid: MaterialService.get_material_content_v2(mid, persist_upgrade=False),
                llm_client=failing_llm,
            )
            ctrl = StudyNotesUIController(
                study_note_service=note_svc,
                materials_loader=lambda: [sql_mat],
            )
            view = ctrl.handle_generate_note(
                scope_value=SCOPE_GLOBAL_VAL,
                selected_subject=sql_mat["subject"],
                selected_material_ids=[sql_mat["material_id"]],
            )
            bundle = view["bundle"]
            note = bundle["note"]
            self.assertEqual(note["generation_mode"], "local_rule_fallback")
            self.assertEqual(note["generation_status"], "local_fallback_api_error", f"{case_name} 應標示 local_fallback_api_error")
            self.assertIn("雲端 AI 呼叫失敗", note["generation_notice"])
            self.assertFalse(bundle["structured_content"]["quality_report"]["passed"])
            self.assertIn('data-level="error"', view["notice_html"])
            # 確保 API Key 絕不外洩至 notice、quality_report 或 UI HTML
            dumped = json.dumps(bundle, ensure_ascii=False) + view["notice_html"] + view["detail_html"]
            self.assertNotIn(fake_secret, dumped)

    def test_04_pre_generation_engine_banner_and_7d_quality_ui_rendering(self):
        """生成前必須明確顯示本次實際引擎／供應商／模型，無雲端 AI 時明確警示將產生本地基礎文字草稿"""
        ctrl = StudyNotesUIController(materials_loader=lambda: [])

        # 1. 無金鑰狀態
        with patch.object(
            LLMClient,
            "resolve_runtime_config",
            return_value={"ai_source": "platform", "provider": "gemini", "model": "gemini-2.5-flash", "has_key": False, "config_error": None},
        ):
            html_no_key = ctrl.render_shared_ai_banner_html(None)
            self.assertIn('data-engine-ready="false"', html_no_key)
            self.assertIn("本地基礎文字草稿", html_no_key)
            self.assertIn("不具備圖片", html_no_key)

        # 2. 雲端就緒狀態
        with patch.object(
            LLMClient,
            "resolve_runtime_config",
            return_value={"ai_source": "platform", "provider": "gemini", "model": "gemini-2.5-flash", "has_key": True, "config_error": None},
        ):
            html_ready = ctrl.render_shared_ai_banner_html(None)
            self.assertIn('data-engine-ready="true"', html_ready)
            self.assertIn("gemini", html_ready)
            self.assertIn("gemini-2.5-flash", html_ready)

        # 3. 設定異常狀態
        with patch.object(
            LLMClient,
            "resolve_runtime_config",
            return_value={"ai_source": "platform", "provider": "invalid", "model": "", "has_key": False, "config_error": "不支援的平台 AI 供應商設定"},
        ):
            html_err = ctrl.render_shared_ai_banner_html(None)
            self.assertIn('data-engine-reason="config_error"', html_err)
            self.assertIn("不支援的平台 AI 供應商設定", html_err)

        # 4. 7 維度品質報告 UI 呈現「未驗證」與「程式客觀檢查 / 需語意判斷」
        sample_qr = evaluate_study_note_quality_gate(
            units=[{"file_type": "pdf", "page": 1, "raw_text": "條件機率定義與範例", "text": "條件機率定義與範例"}],
            knowledge_units=[{"unit_id": "ku-1", "title": "條件機率", "why_it_matters": "計算已知條件下的機率", "key_points": ["條件機率公式"], "covered_pages": [1], "citation_status": "cited"}],
            concepts=[{"name": "條件機率", "definition": "在事件 B 已發生的前提下，事件 A 發生的機率。", "core_principle": "", "citation_status": "cited"}],
            generation_mode="local_rule_fallback",
            generation_status="local_fallback_no_key",
        )
        qr_html = _render_quality_report_html(sample_qr)
        self.assertIn("7 維度品質檢查明細", qr_html)
        self.assertIn("未驗證", qr_html)
        self.assertIn("程式客觀檢查", qr_html)
        self.assertIn("需語意判斷", qr_html)

    def test_05_short_textbook_fairness_and_legacy_cache_compatibility(self):
        """短篇有效教材不因概念數量少而被判不合格；舊版 mkp-prompt-v1.3 快取仍可相容讀取且新版本自然區隔快取鍵"""
        # 1. 短篇 2 概念有效教材（雲端模式）應通過品質閘門
        short_qr = evaluate_study_note_quality_gate(
            units=[
                {"file_type": "pdf", "page": 1, "raw_text": "授課教師：王教授\nwang@univ.edu.tw", "text": "授課教師：王教授\nwang@univ.edu.tw"},
                {"file_type": "pdf", "page": 2, "raw_text": "雜湊表基本概念與碰撞處理", "text": "雜湊表基本概念與碰撞處理"},
            ],
            knowledge_units=[
                {
                    "unit_id": "ku-1",
                    "title": "雜湊表與碰撞處理",
                    "why_it_matters": "在平均 O(1) 時間內完成鍵值查詢。",
                    "narrative_markdown": "雜湊表透過雜湊函式將鍵映射到陣列索引，並透過鏈結法或開放定址法處理碰撞。",
                    "key_points": ["雜湊函式決定索引位置", "碰撞處理包含鏈結法與線性探測"],
                    "covered_pages": [2],
                    "citation_status": "cited",
                }
            ],
            concepts=[
                {
                    "name": "雜湊函式（Hash Function）",
                    "definition": "將任意鍵值轉換為固定範圍陣列索引的決定性函式。",
                    "core_principle": "透過均勻分散輸入鍵值降低索引碰撞機率，進而維持常數時間查找效率。",
                    "citation_status": "cited",
                },
                {
                    "name": "碰撞（Collision）",
                    "definition": "兩個不同鍵值經雜湊函式計算後對應到同一個儲存桶位置的情況。",
                    "core_principle": "因鍵值空間遠大於陣列槽位數，依鴿籠原理必然發生，需靠鏈結或探測解決。",
                    "citation_status": "cited",
                },
            ],
            vis_summary={"succeeded_pages": [], "failed_pages": [], "skipped_budget_pages": []},
            generation_mode="cloud_ai",
            generation_status="completed",
        )
        self.assertTrue(short_qr["passed"], f"短篇有效 2 概念教材不應因概念少判不合格：{short_qr}")
        self.assertEqual(short_qr["admin_pages_excluded"], [1])
        self.assertTrue(is_administrative_page("授課教師：王教授\nwang@univ.edu.tw", page_number=1))

        # 2. 舊版 mkp-prompt-v1.3 快取可安全載入，且新版 MKP_PROMPT_VERSION 自然產生不同快取鍵（不刪舊檔）
        self.assertEqual(MKP_PROMPT_VERSION, "mkp-prompt-v1.4")
        legacy_pack = build_material_knowledge_pack({
            "pack_id": "mkp-legacy13000001",
            "subject_name": "網路程式設計",
            "material_ids": ["mat-legacy-1"],
            "cache_keys": {
                "material_content_fingerprint": "fp-1",
                "parser_version": "textbook-v2.0",
                "provider": "local",
                "model": "local-rules",
                "prompt_version": "mkp-prompt-v1.3",
                "vision_config_hash": "vis-1",
            },
            "quality_report": {
                "status": "limited_local_fallback",
                "score": 45,
                "issues": ["舊版快取測試"],
            },
        })
        repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp_legacy"))
        repo.save_pack(legacy_pack)
        loaded = repo.load_pack("mkp-legacy13000001")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["cache_keys"]["prompt_version"], "mkp-prompt-v1.3")

        new_key = compute_composite_cache_key(
            workspace_id=None,
            owner_user_id="local_default",
            material_ids=["mat-legacy-1"],
            scope_hash=legacy_pack["scope"]["scope_hash"],
            material_content_fingerprint="fp-1",
            parser_version="textbook-v2.0",
            provider="local",
            model="local-rules",
            prompt_version=MKP_PROMPT_VERSION,
            vision_config_hash="vis-1",
        )
        self.assertNotEqual(new_key, legacy_pack["cache_keys"]["composite_cache_key"])
        self.assertIsNone(repo.find_by_cache_key(new_key, workspace_id=None, owner_user_id="local_default"))

    def test_06_internal_id_sanitization_bilingual_dedup_provenance_and_no_dup_comparisons(self):
        """驗證：(1) 內部 ID 正規化與品質閘門攔截、(2) 中英文別名去重且不誤併不同概念、(3) misconceptions 去重、(4) provenance 與 support_type 一致、(5) comparisons 不重複投影"""
        from src.data.material_knowledge_service import project_mkp_to_study_note_content
        from src.data.learning_document_renderer import render_study_note_document_html

        # 1. 品質閘門：正文殘留內部 ID 或重複概念別名時，必須攔截（passed=False）
        leaked_qr = evaluate_study_note_quality_gate(
            units=[{"file_type": "pdf", "page": 5, "raw_text": "SQL Injection 原理", "text": "SQL Injection 原理"}],
            knowledge_units=[
                {
                    "unit_id": "ku-1",
                    "title": "SQL Injection 原理",
                    "why_it_matters": "理解字串拼接漏洞",
                    "narrative_markdown": "字串拼接導致漏洞 [U:43cfce14-1fda-4239-b486-93fb2af3584d:p5]。",
                    "key_points": ["字串拼接導致漏洞"],
                    "covered_pages": [5],
                    "citation_status": "cited",
                }
            ],
            concepts=[
                {"name": "SQL Injection (資料隱碼攻擊)", "definition": "透過輸入注入惡意 SQL 指令的漏洞。", "core_principle": "資料與指令未分離。", "citation_status": "cited"},
                {"name": "SQL Injection", "definition": "注入惡意 SQL 指令的漏洞。", "core_principle": "字串拼接造成。", "citation_status": "cited"},
            ],
            generation_mode="cloud_ai",
            generation_status="completed",
        )
        self.assertFalse(leaked_qr["passed"])
        self.assertEqual(leaked_qr["checks"]["noise_ratio"]["status"], "failed")
        self.assertGreaterEqual(leaked_qr["checks"]["noise_ratio"]["internal_id_leak_count"], 1)
        self.assertEqual(leaked_qr["checks"]["duplication_ratio"]["status"], "failed")
        self.assertGreaterEqual(leaked_qr["checks"]["duplication_ratio"]["duplicate_concept_count"], 1)

        # 2. _sanitize_unit_output() 將可確認頁碼之 [U:...:pN] 正規化為 [第 N 頁]，無法確認時不猜測頁碼
        kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp_norm"))
        svc = MaterialKnowledgeService(repository=kp_repo, materials_loader=lambda: [], content_loader=lambda mid: None)
        unit_src_map = {
            "U:43cfce14-1fda-4239-b486-93fb2af3584d:p5": {
                "material_id": "43cfce14-1fda-4239-b486-93fb2af3584d",
                "material_title": "lecture8_3.pdf",
                "file_type": "pdf",
                "page": 5,
                "location_label": "第 5 頁",
                "excerpt": "SQL Injection",
                "verified": True,
            }
        }
        norm_text = svc._normalize_narrative_unit_ids(
            "漏洞說明 [U:43cfce14-1fda-4239-b486-93fb2af3584d:p5] 與未知 [U:99999999-aaaa-bbbb-cccc-111111111111:p99]。",
            unit_source_map=unit_src_map,
        )
        self.assertIn("[第 5 頁]", norm_text)
        self.assertNotIn("43cfce14-1fda-4239-b486-93fb2af3584d", norm_text)
        self.assertNotIn("p99", norm_text)
        self.assertNotIn("第 99 頁", norm_text)

        # 3. 雲端 Stage B->C Reduce：中英文別名合併、不同概念不誤併、misconceptions 去重、provenance 與 comparisons 投影正確
        pack = build_material_knowledge_pack({
            "pack_id": "mkp-test0600000001",
            "subject_name": "網程",
            "material_ids": ["43cfce14-1fda-4239-b486-93fb2af3584d"],
            "knowledge_units": [
                {
                    "unit_id": "ku-1",
                    "title": "SQL Injection 原理與防禦",
                    "why_it_matters": "區分資料與指令",
                    "narrative_markdown": "使用 PreparedStatement 防禦 [第 9 頁]。",
                    "key_points": ["PreparedStatement 預編譯參數"],
                    "covered_pages": [5, 9],
                    "sources": [unit_src_map["U:43cfce14-1fda-4239-b486-93fb2af3584d:p5"]],
                    "citation_status": "cited",
                }
            ],
            "concepts": [
                {
                    "name": "PreparedStatement",
                    "definition": "Java JDBC 預編譯參數化查詢介面。",
                    "core_principle": "先編譯 SQL 結構再綁定參數。",
                    "provenance": "material_direct",
                    "sources": [unit_src_map["U:43cfce14-1fda-4239-b486-93fb2af3584d:p5"]],
                    "citation_status": "cited",
                },
                {
                    "name": "Stored Procedure",
                    "definition": "儲存於資料庫內的預編譯 SQL 程序。",
                    "core_principle": "由資料庫端封裝查詢與交易邏輯。",
                    "provenance": "ai_pedagogical_synthesis",
                    "sources": [unit_src_map["U:43cfce14-1fda-4239-b486-93fb2af3584d:p5"]],
                    "citation_status": "cited",
                },
            ],
            "comparisons": [
                {
                    "title": "PreparedStatement vs. Stored Procedure",
                    "items": ["PreparedStatement", "Stored Procedure"],
                    "dimensions": [{"dimension": "位置", "values": ["Java 應用層", "資料庫端"]}],
                    "decision_rule": "一般查詢用 PreparedStatement",
                    "provenance": "ai_pedagogical_synthesis",
                    "sources": [],
                    "citation_status": "unverified",
                }
            ],
            "misconceptions": [
                {
                    "trap": "以為前端 JS 檢查即可防禦 SQL Injection",
                    "why_wrong": "攻擊者可直接繞過瀏覽器送出 HTTP 請求。",
                    "how_to_avoid": "必須在後端使用 PreparedStatement。",
                    "provenance": "ai_pedagogical_synthesis",
                    "sources": [unit_src_map["U:43cfce14-1fda-4239-b486-93fb2af3584d:p5"]],
                    "citation_status": "cited",
                }
            ],
        })
        projected = project_mkp_to_study_note_content(pack)
        # 不同概念不被誤併
        self.assertEqual(len(projected["core_concepts"]), 2)
        # provenance == "ai_pedagogical_synthesis" 即使附有教材來源，support_type 仍必須為 ai_extension
        sp_concept = next(c for c in projected["core_concepts"] if c["term"] == "Stored Procedure")
        self.assertEqual(sp_concept["support_type"], "ai_extension")
        self.assertEqual(projected["common_misconceptions"][0]["support_type"], "ai_extension")
        # comparisons 不再重複塞入 common_misconceptions
        self.assertEqual(len(projected["concept_comparisons"]), 1)
        self.assertEqual(len(projected["common_misconceptions"]), 1)
        self.assertNotIn("PreparedStatement vs. Stored Procedure", [m["misconception"] for m in projected["common_misconceptions"]])

        # 渲染講義清楚顯示「AI 延伸補充」而非混為教材直接內容
        rendered = render_study_note_document_html({"note": {"title": "測試講義", "generation_mode": "cloud_ai"}, "structured_content": projected})
        self.assertIn("AI 延伸補充", rendered)

    def test_07_expanded_id_cleanup_safe_paren_dedup_and_example_provenance(self):
        """驗證：(1) why_it_matters/concepts/worked_examples 內部 ID 清理、(2) Stack (Array) vs Stack (Linked List) 不誤併且 SQL Injection 中英文別名可合併、(3) worked_examples provenance 與舊版相容"""
        from src.data.material_knowledge_service import project_mkp_to_study_note_content

        kp_repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self._tmp.name, "kp_t07"))
        svc = MaterialKnowledgeService(repository=kp_repo, materials_loader=lambda: [], content_loader=lambda mid: None)
        uid_5 = "U:43cfce14-1fda-4239-b486-93fb2af3584d:p5"
        unit_src_map = {
            uid_5: {
                "material_id": "43cfce14-1fda-4239-b486-93fb2af3584d",
                "material_title": "lecture8_3.pdf",
                "file_type": "pdf",
                "page": 5,
                "location_label": "第 5 頁",
                "excerpt": "SQL Injection",
                "verified": True,
            }
        }
        unit_sources = [{"unit_id": uid_5, "page": 5, "source_ref": unit_src_map[uid_5]}]

        # 1. _sanitize_unit_output() 清理 why_it_matters、concepts.definition 與 worked_examples 各文字欄位
        sanitized = svc._sanitize_unit_output(
            unit_plan={"unit_id": "ku-1", "title": "測試單元", "why_it_matters": f"動機 [{uid_5}]"},
            unit_sources=unit_sources,
            raw_res={
                "narrative_markdown": f"正文 [{uid_5}]",
                "key_points": ["重點"],
                "concepts": [
                    {
                        "name": "SQL Injection",
                        "definition": f"定義 [{uid_5}]",
                        "core_principle": "原理",
                        "source_unit_ids": [uid_5],
                    }
                ],
                "worked_examples": [
                    {
                        "title": "例題一",
                        "problem_statement": f"題幹 [{uid_5}]",
                        "step_by_step_solution": [f"步驟一 [{uid_5}]"],
                        "final_answer": f"答案 [{uid_5}]",
                        "common_mistakes": f"易錯 [{uid_5}]",
                        "key_takeaway": f"結論 [{uid_5}]",
                        "source_unit_ids": [uid_5],
                    }
                ],
            },
            unit_source_map=unit_src_map,
            unit_vision_warnings=[],
            vision_used_pages=set(),
        )
        self.assertEqual(sanitized["unit"]["why_it_matters"], "動機 [第 5 頁]")
        self.assertEqual(sanitized["concepts"][0]["definition"], "定義 [第 5 頁]")
        ex = sanitized["worked_examples"][0]
        self.assertEqual(ex["problem_statement"], "題幹 [第 5 頁]")
        self.assertEqual(ex["step_by_step_solution"], ["步驟一 [第 5 頁]"])
        self.assertEqual(ex["final_answer"], "答案 [第 5 頁]")
        self.assertEqual(ex["common_mistakes"], "易錯 [第 5 頁]")
        self.assertEqual(ex["key_takeaway"], "結論 [第 5 頁]")

        # 2. 品質閘門：Stack (Array) vs Stack (Linked List) 不可誤併，SQL Injection vs SQL Injection (資料隱碼攻擊) 應偵測重複
        qr_stack = evaluate_study_note_quality_gate(
            units=[{"file_type": "pdf", "page": 1, "raw_text": "堆疊實作", "text": "堆疊實作"}],
            knowledge_units=[{"unit_id": "ku-1", "title": "堆疊實作", "why_it_matters": "比較陣列與鏈結實作", "key_points": ["兩種實作方式"], "covered_pages": [1], "citation_status": "cited"}],
            concepts=[
                {"name": "Stack (Array)", "definition": "以固定大小陣列實作堆疊。", "core_principle": "利用 top 索引移動。", "citation_status": "cited"},
                {"name": "Stack (Linked List)", "definition": "以鏈結串列節點實作堆疊。", "core_principle": "動態配置節點指標。", "citation_status": "cited"},
            ],
            generation_mode="cloud_ai",
            generation_status="completed",
        )
        self.assertTrue(qr_stack["passed"], f"Stack (Array) 與 Stack (Linked List) 不應被誤判重複：{qr_stack}")
        self.assertEqual(qr_stack["checks"]["duplication_ratio"]["duplicate_concept_count"], 0)

        qr_sql = evaluate_study_note_quality_gate(
            units=[{"file_type": "pdf", "page": 5, "raw_text": "SQL Injection", "text": "SQL Injection"}],
            knowledge_units=[{"unit_id": "ku-1", "title": "SQL Injection", "why_it_matters": "資安漏洞", "key_points": ["字串拼接"], "covered_pages": [5], "citation_status": "cited"}],
            concepts=[
                {"name": "SQL Injection", "definition": "注入惡意 SQL。", "core_principle": "資料與指令混淆。", "citation_status": "cited"},
                {"name": "SQL Injection (資料隱碼攻擊)", "definition": "透過輸入操控 SQL。", "core_principle": "字串拼接導致。", "citation_status": "cited"},
            ],
            generation_mode="cloud_ai",
            generation_status="completed",
        )
        self.assertFalse(qr_sql["passed"])
        self.assertEqual(qr_sql["checks"]["duplication_ratio"]["duplicate_concept_count"], 1)

        # 3. worked_examples provenance == ai_pedagogical_synthesis 與舊版無 provenance 相容性
        pack = build_material_knowledge_pack({
            "pack_id": "mkp-test0700000001",
            "subject_name": "網程",
            "material_ids": ["43cfce14-1fda-4239-b486-93fb2af3584d"],
            "worked_examples": [
                {
                    "unit_id": "ku-1",
                    "title": "AI 延伸例題",
                    "problem_statement": "延伸練習",
                    "provenance": "ai_pedagogical_synthesis",
                    "solution_provenance": "ai_derived_solution",
                    "sources": [unit_src_map[uid_5]],
                    "citation_status": "cited",
                },
                {
                    "unit_id": "ku-1",
                    "title": "舊版例題（無 provenance）",
                    "problem_statement": "教材原題",
                    "solution_provenance": "material_original",
                    "sources": [unit_src_map[uid_5]],
                    "citation_status": "cited",
                },
            ],
        })
        projected = project_mkp_to_study_note_content(pack)
        self.assertEqual(projected["examples_and_applications"][0]["support_type"], "ai_extension")
        self.assertEqual(projected["examples_and_applications"][1]["support_type"], "material_direct")


if __name__ == "__main__":
    unittest.main()
