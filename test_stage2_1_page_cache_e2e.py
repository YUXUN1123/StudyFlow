"""StudyFlow Stage 2.1：逐頁解析快取端到端流程驗證（Mock 視覺模型，不呼叫雲端 API）。"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz

from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService, material_storage_scope


class _MockVisionLLMClient:
    """可控的 Mock 多模態 LLM：記錄每次是否攜帶圖片，並支援指定頁碼模擬失敗。"""

    def __init__(self, fail_on_vision_pages=None):
        self.fail_on_vision_pages = set(fail_on_vision_pages or [])
        self.vision_calls = []  # list of list[int] (pages sent as images)
        self.text_prompts = []

    def resolve_runtime_config(self, **kwargs):
        return {"provider": "gemini", "model": "gemini-2.5-flash", "has_key": True}

    def get_model_capability(self, provider, model):
        return {
            "supports_vision": True,
            "supports_json_mode": True,
            "max_output_tokens": 4096,
            "default_timeout": 30,
            "effective_input_budget": 16000,
        }

    def get_last_usage(self):
        return {"prompt_token_count": 100, "candidates_token_count": 50, "total_token_count": 150}

    def generate_json(self, **kwargs):
        prompt = str(kwargs.get("prompt") or "")
        images = kwargs.get("images") or []
        self.text_prompts.append(prompt)

        if images:
            pages = [int(img["page"]) for img in images]
            self.vision_calls.append(pages)
            if any(p in self.fail_on_vision_pages for p in pages):
                raise RuntimeError(f"Simulated vision timeout on pages {pages}")

        # Stage A: Global Blueprint
        if "全域知識藍圖" in prompt:
            units = []
            # 依 prompt 中出現的 unit_id 建立獨立單元，方便測試部分成功／部分失敗
            import re
            uids = re.findall(r"### (U:[^\s|]+)", prompt)
            for idx, uid in enumerate(uids, start=1):
                units.append({
                    "unit_id": f"ku-{idx}",
                    "title": f"單元 {idx}",
                    "why_it_matters": "核心概念",
                    "prerequisite_unit_ids": [],
                    "leads_to_unit_ids": [],
                    "source_unit_ids": [uid],
                })
            return {
                "title": "測試教材",
                "executive_summary": "測試導讀",
                "learning_objectives": ["目標1"],
                "prerequisites": [],
                "glossary": [],
                "skipped_noise_unit_ids": [],
                "units": units,
            }

        # Stage C: Global Synthesis
        if "跨單元的『具體概念比較表" in prompt:
            return {"comparisons": [], "edges": []}

        # Stage B: Unit Deep Write
        vis_tag = f"（視覺解析頁：{sorted(int(i['page']) for i in images)}）" if images else "（純文字／快取路徑）"
        return {
            "narrative_markdown": f"## 深度解析 {vis_tag}\n這是完整的單元教學內容。",
            "key_points": [f"核心重點 {vis_tag}"],
            "concepts": [],
            "formulas": [],
            "worked_examples": [],
            "misconceptions": [],
        }


def _create_test_pdf(path: Path, pages_spec):
    """建立真實 PDF：每頁可為純文字或低文字掃描／圖表頁。"""
    doc = fitz.open()
    for spec in pages_spec:
        page = doc.new_page()
        if spec.get("text"):
            page.insert_text((72, 72), spec["text"], fontsize=11)
        if spec.get("draw_chart"):
            # 畫出複雜向量圖讓 triage 判定需要視覺解析
            for i in range(30):
                page.draw_line((50, 100 + i * 4), (300, 100 + i * 4))
    doc.save(str(path))
    doc.close()


def _seed_material(mat_dir: Path, material_id: str, pdf_path: Path, pages_data):
    """在指定使用者的 material_storage_scope 目錄寫入 metadata 與 content。"""
    mat_dir.mkdir(parents=True, exist_ok=True)
    meta = [
        {
            "material_id": material_id,
            "filename": pdf_path.name,
            "title": "測試 PDF",
            "subject": "演算法",
            "file_type": "PDF",
            "file_path": str(pdf_path),
            "status": "approved",
            "workspace_id": None,
            "upload_time": "2026-12-16T00:00:00Z",
        }
    ]
    content = {
        material_id: {
            "file_type": "PDF",
            "parser_version": "v2",
            "pages": pages_data,
        }
    }
    (mat_dir / "materials_metadata.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (mat_dir / "materials_content.json").write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


class TestStage21PageCacheE2E(unittest.TestCase):
    def test_first_parse_writes_cache_and_second_parse_skips_vision(self):
        """1 & 2 & 8: 首次解析呼叫 Mock 視覺模型並寫入 materials_content.json；第二次命中快取不再呼叫視覺模型，且 StudyNote/ChapterReview 共用；檔案 mtime 變更後失效重算。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mat_dir = root / "user_a_materials"
            mkp_dir = root / "user_a_mkp"
            pdf_path = root / "sample.pdf"
            _create_test_pdf(pdf_path, [
                {"text": "Page 1 pure text content " * 15, "draw_chart": False},
                {"text": "Fig 1", "draw_chart": True},
            ])
            mid = "mat-e2e-1"
            pages_data = [
                {"page": 1, "text": "Page 1 pure text content " * 15, "image_count": 0, "drawing_count": 0},
                {"page": 2, "text": "Fig 1", "image_count": 1, "drawing_count": 30, "visual_signals": ["low_text_image_page"], "visual_priority": 80},
            ]
            _seed_material(mat_dir, mid, pdf_path, pages_data)

            mock_llm = _MockVisionLLMClient()
            repo = JsonMaterialKnowledgeRepository(storage_dir=str(mkp_dir))
            svc = MaterialKnowledgeService(
                repository=repo,
                llm_client=mock_llm,
                materials_loader=lambda: MaterialService.get_all_materials(),
                content_loader=lambda m: MaterialService.get_material_content(m),
                file_path_resolver=lambda m: str(pdf_path),
            )

            with material_storage_scope(str(mat_dir)):
                # 首次解析（模擬 StudyNote 呼叫）
                res1 = svc.get_or_build_pack(
                    material_ids=[mid],
                    subject_name="演算法",
                    owner_user_id="user_a",
                    scope_type="full_material",
                )
                self.assertFalse(res1["cache_hit"])
                # Mock 視覺模型應被呼叫 1 次（處理第 2 頁）
                self.assertEqual(mock_llm.vision_calls, [[2]])

                # 驗證 materials_content.json 確實持久化了第 1 頁（純文字）與第 2 頁（視覺）的 page_cache
                raw_json = json.loads((mat_dir / "materials_content.json").read_text(encoding="utf-8"))
                pc = raw_json[mid].get("page_cache") or {}
                self.assertIn("1", pc)
                self.assertEqual(pc["1"]["extraction_source"], "text_layer")
                self.assertEqual(pc["1"]["extraction_status"], "succeeded")
                self.assertIn("2", pc)
                self.assertEqual(pc["2"]["extraction_source"], "cloud_vision")
                self.assertEqual(pc["2"]["extraction_status"], "succeeded")
                self.assertTrue(pc["2"]["vision_caption"])

                # 第二次呼叫（模擬 ChapterReview 以不同 scope_type 呼叫同一教材，繞過 MKP 整包快取）
                mock_llm.vision_calls.clear()
                mock_llm.text_prompts.clear()
                res2 = svc.get_or_build_pack(
                    material_ids=[mid],
                    subject_name="演算法",
                    owner_user_id="user_a",
                    scope_type="chapter",
                    chapter_name="Ch1",
                )
                self.assertFalse(res2["cache_hit"])
                # 逐頁快取命中：不應再呼叫 Mock 視覺模型！
                self.assertEqual(mock_llm.vision_calls, [])
                # Stage B prompt 應自動注入 cached_vision_caption
                self.assertTrue(
                    any("【已快取之原頁視覺解析】" in p for p in mock_llm.text_prompts),
                    "快取命中頁的 vision_caption 必須注入 Stage B prompt",
                )

                # 檔案更新（mtime 改變）→ content_hash 失效 → 重新觸發視覺解析
                new_mtime = os.path.getmtime(pdf_path) + 10.0
                os.utime(pdf_path, (new_mtime, new_mtime))
                res3 = svc.get_or_build_pack(
                    material_ids=[mid],
                    subject_name="演算法",
                    owner_user_id="user_a",
                    scope_type="full_material",
                    force_refresh=True,
                )
                self.assertFalse(res3["cache_hit"])
                self.assertEqual(mock_llm.vision_calls, [[2]])

    def test_partial_success_preserves_succeeded_and_retries_failed_only(self):
        """5 & 6: 部分成功時保留已成功頁，單頁失敗標記 failed 且下次僅重試失敗頁。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mat_dir = root / "user_p_materials"
            mkp_dir = root / "user_p_mkp"
            pdf_path = root / "partial.pdf"
            _create_test_pdf(pdf_path, [
                {"text": "Fig A", "draw_chart": True},
                {"text": "Fig B", "draw_chart": True},
            ])
            mid = "mat-partial-1"
            pages_data = [
                {"page": 1, "text": "Fig A", "image_count": 1, "drawing_count": 30, "visual_signals": ["low_text_image_page"], "visual_priority": 80},
                {"page": 2, "text": "Fig B", "image_count": 1, "drawing_count": 30, "visual_signals": ["low_text_image_page"], "visual_priority": 80},
            ]
            _seed_material(mat_dir, mid, pdf_path, pages_data)

            # 第 1 頁成功，第 2 頁模擬視覺失敗
            mock_llm = _MockVisionLLMClient(fail_on_vision_pages=[2])
            repo = JsonMaterialKnowledgeRepository(storage_dir=str(mkp_dir))
            svc = MaterialKnowledgeService(
                repository=repo,
                llm_client=mock_llm,
                materials_loader=lambda: MaterialService.get_all_materials(),
                content_loader=lambda m: MaterialService.get_material_content(m),
                file_path_resolver=lambda m: str(pdf_path),
            )

            with material_storage_scope(str(mat_dir)):
                svc.get_or_build_pack(
                    material_ids=[mid],
                    subject_name="演算法",
                    owner_user_id="user_p",
                    scope_type="full_material",
                )
                pc1 = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc1[1]["extraction_status"], "succeeded")
                self.assertTrue(pc1[1]["vision_caption"])
                self.assertEqual(pc1[2]["extraction_status"], "failed")

                # 修復第 2 頁錯誤後重跑：第 1 頁命中快取不重跑，只重試第 2 頁
                mock_llm.fail_on_vision_pages.clear()
                mock_llm.vision_calls.clear()
                svc.get_or_build_pack(
                    material_ids=[mid],
                    subject_name="演算法",
                    owner_user_id="user_p",
                    scope_type="full_material",
                    force_refresh=True,
                )
                self.assertEqual(mock_llm.vision_calls, [[2]])
                pc2 = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc2[1]["extraction_status"], "succeeded")
                self.assertEqual(pc2[2]["extraction_status"], "succeeded")
                self.assertTrue(pc2[2]["vision_caption"])

    def test_text_only_cache_fills_vision_and_cross_user_isolation(self):
        """3 & 4 & 7: 僅文字快取時補做視覺；不同使用者完全隔離。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mat_a = root / "user_a_mat"
            mat_b = root / "user_b_mat"
            mkp_a = root / "user_a_mkp"
            pdf_path = root / "iso.pdf"
            _create_test_pdf(pdf_path, [{"text": "Formula X", "draw_chart": True}])
            mid = "mat-iso-1"
            pages_data = [{"page": 1, "text": "Formula X", "image_count": 1, "drawing_count": 30, "visual_signals": ["suspected_formula_encoding_loss"], "visual_priority": 90}]
            _seed_material(mat_a, mid, pdf_path, pages_data)
            _seed_material(mat_b, mid, pdf_path, pages_data)

            mtime = float(os.path.getmtime(pdf_path))
            h1 = MaterialService.compute_page_content_hash(
                1, "Formula X", image_count=1, drawing_count=30, file_mtime=mtime
            )

            # User A 預先只有文字快取（partial）
            with material_storage_scope(str(mat_a)):
                MaterialService.upsert_page_parse_cache(mid, [{
                    "page_num": 1,
                    "text_content": "Formula X",
                    "extraction_source": "text_layer",
                    "extraction_status": "partial",
                    "content_hash": h1,
                }])
                mock_llm = _MockVisionLLMClient()
                svc = MaterialKnowledgeService(
                    repository=JsonMaterialKnowledgeRepository(storage_dir=str(mkp_a)),
                    llm_client=mock_llm,
                    materials_loader=lambda: MaterialService.get_all_materials(),
                    content_loader=lambda m: MaterialService.get_material_content(m),
                    file_path_resolver=lambda m: str(pdf_path),
                )
                svc.get_or_build_pack(
                    material_ids=[mid],
                    subject_name="統計學",
                    owner_user_id="user_a",
                    scope_type="full_material",
                )
                # 應只補做視覺
                self.assertEqual(mock_llm.vision_calls, [[1]])
                pc_a = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc_a[1]["extraction_status"], "succeeded")
                self.assertEqual(pc_a[1]["text_content"], "Formula X")
                self.assertTrue(pc_a[1]["vision_caption"])

            # User B 看不到 User A 的 page_cache
            with material_storage_scope(str(mat_b)):
                pc_b = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc_b, {})


if __name__ == "__main__":
    unittest.main()
