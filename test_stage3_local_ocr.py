"""StudyFlow 階段 3：本機 OCR（RapidOCR）整合測試（使用合成 PDF 與 Mock OCR，不碰真實 data/）。"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import fitz

from src.data.local_ocr_service import LocalOCRService
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService, material_storage_scope


class _MockOCREngine:
    """可控 Mock OCR 引擎：記錄呼叫次數並支援指定呼叫失敗。"""

    def __init__(self, fail_on_calls=None, text_prefix="本機OCR辨識內容"):
        self.fail_on_calls = set(fail_on_calls or [])
        self.text_prefix = text_prefix
        self.call_count = 0

    def __call__(self, image_bytes: bytes):
        self.call_count += 1
        if self.call_count in self.fail_on_calls:
            raise RuntimeError(f"Simulated OCR failure on call {self.call_count}")
        return ([[[[0, 0], [10, 0], [10, 10], [0, 10]], f"{self.text_prefix} #{self.call_count}", 0.98]], [0.05])


class _MockTextLLMClient:
    """Mock LLM：記錄傳入的 prompt，驗證 StudyNote / ChapterReview 取得 OCR 文字。"""

    def __init__(self):
        self.prompts = []

    def resolve_runtime_config(self, **kwargs):
        return {"provider": "gemini", "model": "gemini-2.5-flash", "has_key": True}

    def get_model_capability(self, provider, model):
        return {
            "supports_vision": False,
            "supports_json_mode": True,
            "max_output_tokens": 4096,
            "default_timeout": 30,
            "effective_input_budget": 16000,
        }

    def get_last_usage(self):
        return {"prompt_token_count": 50, "candidates_token_count": 30, "total_token_count": 80}

    def generate_json(self, **kwargs):
        prompt = str(kwargs.get("prompt") or "")
        self.prompts.append(prompt)
        if "全域知識藍圖" in prompt:
            import re
            uids = re.findall(r"### (U:[^\s|]+)", prompt)
            return {
                "title": "OCR 測試教材",
                "executive_summary": "導讀",
                "learning_objectives": ["目標1"],
                "prerequisites": [],
                "glossary": [],
                "skipped_noise_unit_ids": [],
                "units": [{
                    "unit_id": "ku-1",
                    "title": "核心單元",
                    "why_it_matters": "重要",
                    "prerequisite_unit_ids": [],
                    "leads_to_unit_ids": [],
                    "source_unit_ids": uids or ["U:mat:p1"],
                }],
            }
        if "跨單元的『具體概念比較表" in prompt:
            return {"comparisons": [], "edges": []}
        return {
            "narrative_markdown": "## 整理結果\n已整合 OCR 內容。",
            "key_points": ["重點1"],
            "concepts": [],
            "formulas": [],
            "worked_examples": [],
            "misconceptions": [],
        }


def _create_pdf(path: Path, num_pages: int):
    doc = fitz.open()
    for i in range(num_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Synthetic Page {i + 1}", fontsize=12)
    doc.save(str(path))
    doc.close()


def _seed_material(mat_dir: Path, material_id: str, pdf_path: Path, pages_data):
    mat_dir.mkdir(parents=True, exist_ok=True)
    meta = [{
        "material_id": material_id,
        "filename": pdf_path.name,
        "title": "掃描教材.pdf",
        "subject": "線性代數",
        "file_type": "PDF",
        "file_path": str(pdf_path),
        "status": "approved",
        "workspace_id": None,
        "upload_time": "2026-12-16T00:00:00Z",
    }]
    content = {
        material_id: {
            "file_type": "PDF",
            "parser_version": "v2",
            "pages": pages_data,
        }
    }
    (mat_dir / "materials_metadata.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (mat_dir / "materials_content.json").write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


class TestStage3LocalOCR(unittest.TestCase):
    def test_01_trigger_conditions_and_cache_reuse_and_shared_mkp(self):
        """1, 2, 3, 6, 7, 9: 掃描頁觸發 OCR、一般文字頁不觸發、快取命中不重複辨識、保留頁碼與來源、StudyNote/ChapterReview 共用。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mat_dir = root / "u1_mat"
            mkp_dir = root / "u1_mkp"
            pdf_path = root / "mixed.pdf"
            _create_pdf(pdf_path, 2)
            mid = "mat-ocr-001"
            pages_data = [
                # 第 1 頁：一般文字頁（>= 80 字）→ 不應觸發 OCR
                {"page": 1, "text": "線性代數向量空間定義與基本性質說明。" * 10, "image_count": 0, "drawing_count": 0},
                # 第 2 頁：無文字掃描頁（含圖片）→ 必須觸發 OCR
                {"page": 2, "text": "", "image_count": 1, "drawing_count": 0, "visual_signals": ["low_text_image_page"]},
            ]
            _seed_material(mat_dir, mid, pdf_path, pages_data)

            mock_ocr = _MockOCREngine(text_prefix="特徵值與特徵向量定義")
            mock_llm = _MockTextLLMClient()
            svc = MaterialKnowledgeService(
                repository=JsonMaterialKnowledgeRepository(storage_dir=str(mkp_dir)),
                llm_client=mock_llm,
                materials_loader=lambda: MaterialService.get_all_materials(),
                content_loader=lambda m: MaterialService.get_material_content(m),
                file_path_resolver=lambda m: str(pdf_path),
                ocr_engine=mock_ocr,
            )

            with material_storage_scope(str(mat_dir)):
                # StudyNote 首次呼叫
                svc.get_or_build_pack(
                    material_ids=[mid],
                    subject_name="線性代數",
                    owner_user_id="u1",
                    scope_type="full_material",
                )
                # 只針對第 2 頁呼叫 1 次 OCR（第 1 頁一般文字頁不觸發）
                self.assertEqual(mock_ocr.call_count, 1)

                # 驗證 page_cache 結構與來源標示
                pc = MaterialService.get_page_parse_cache(mid)
                self.assertIn(2, pc)
                self.assertEqual(pc[2]["page_num"], 2)
                self.assertEqual(pc[2]["extraction_source"], "local_ocr")
                self.assertEqual(pc[2]["extraction_status"], "succeeded")
                self.assertIn("特徵值與特徵向量定義", pc[2]["ocr_text"])
                self.assertTrue(pc[2]["content_hash"])
                self.assertTrue(pc[2]["updated_at"])

                # 驗證送入 LLM 的文字明確標示 [本機 OCR 辨識文字]（不冒充原生文字層）
                self.assertTrue(any("[本機 OCR 辨識文字]" in p and "特徵值與特徵向量定義" in p for p in mock_llm.prompts))

                # ChapterReview 以不同 scope 呼叫同一教材 → 命中 OCR 快取，不再重複辨識
                mock_llm.prompts.clear()
                svc.get_or_build_pack(
                    material_ids=[mid],
                    subject_name="線性代數",
                    owner_user_id="u1",
                    scope_type="chapter",
                    chapter_name="Ch2",
                )
                self.assertEqual(mock_ocr.call_count, 1)
                self.assertTrue(any("特徵值與特徵向量定義" in p for p in mock_llm.prompts))

    def test_02_partial_failure_and_retry(self):
        """4 & 5: 部分頁面 OCR 成功不影響其他頁；失敗頁標記 failed 且下次可重試成功。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mat_dir = root / "u2_mat"
            mkp_dir = root / "u2_mkp"
            pdf_path = root / "two_scans.pdf"
            _create_pdf(pdf_path, 2)
            mid = "mat-ocr-002"
            pages_data = [
                {"page": 1, "text": "", "image_count": 1, "drawing_count": 0},
                {"page": 2, "text": "", "image_count": 1, "drawing_count": 0},
            ]
            _seed_material(mat_dir, mid, pdf_path, pages_data)

            # 第 1 次成功（第 1 頁），第 2 次失敗（第 2 頁）
            mock_ocr = _MockOCREngine(fail_on_calls=[2], text_prefix="掃描頁文字")
            svc = MaterialKnowledgeService(
                repository=JsonMaterialKnowledgeRepository(storage_dir=str(mkp_dir)),
                llm_client=_MockTextLLMClient(),
                materials_loader=lambda: MaterialService.get_all_materials(),
                content_loader=lambda m: MaterialService.get_material_content(m),
                file_path_resolver=lambda m: str(pdf_path),
                ocr_engine=mock_ocr,
            )

            with material_storage_scope(str(mat_dir)):
                _, _, units1, _, _ = svc._load_scoped_materials_and_units(material_ids=[mid])
                self.assertEqual(mock_ocr.call_count, 2)
                self.assertIn("掃描頁文字 #1", units1[0]["text"])
                self.assertEqual(units1[1]["ocr_text"], "")

                pc1 = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc1[1]["extraction_status"], "succeeded")
                self.assertEqual(pc1[2]["extraction_status"], "failed")

                # 第二次載入：第 1 頁命中快取不重跑，只重試第 2 頁且成功
                mock_ocr.fail_on_calls.clear()
                _, _, units2, _, _ = svc._load_scoped_materials_and_units(material_ids=[mid])
                self.assertEqual(mock_ocr.call_count, 3)
                self.assertIn("掃描頁文字 #3", units2[1]["text"])
                pc2 = MaterialService.get_page_parse_cache(mid)
                self.assertEqual(pc2[1]["extraction_status"], "succeeded")
                self.assertEqual(pc2[2]["extraction_status"], "succeeded")

    def test_03_cross_user_isolation_and_legacy_material_compatibility(self):
        """8 & 10: 不同使用者 OCR 快取完全隔離；舊教材無 page_cache 仍可正常載入。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mat_a = root / "user_a"
            mat_b = root / "user_b"
            pdf_path = root / "legacy.pdf"
            _create_pdf(pdf_path, 1)
            mid = "mat-iso-ocr"
            pages_data = [{"page": 1, "text": "", "image_count": 1, "drawing_count": 0}]
            _seed_material(mat_a, mid, pdf_path, pages_data)
            _seed_material(mat_b, mid, pdf_path, [{"page": 1, "text": "舊教材純文字內容 " * 15, "image_count": 0, "drawing_count": 0}])

            svc = MaterialKnowledgeService(
                repository=JsonMaterialKnowledgeRepository(storage_dir=str(root / "mkp")),
                materials_loader=lambda: MaterialService.get_all_materials(),
                content_loader=lambda m: MaterialService.get_material_content(m),
                file_path_resolver=lambda m: str(pdf_path),
                ocr_engine=_MockOCREngine(text_prefix="UserA專屬OCR"),
            )

            with material_storage_scope(str(mat_a)):
                svc._load_scoped_materials_and_units(material_ids=[mid])
                self.assertIn("UserA專屬OCR", MaterialService.get_page_parse_cache(mid)[1]["ocr_text"])

            with material_storage_scope(str(mat_b)):
                # User B 看不到 User A 的 OCR 快取，且舊純文字教材正常載入
                self.assertEqual(MaterialService.get_page_parse_cache(mid), {})
                _, _, units_b, _, _ = svc._load_scoped_materials_and_units(material_ids=[mid])
                self.assertEqual(len(units_b), 1)
                self.assertIn("舊教材純文字內容", units_b[0]["text"])
                self.assertEqual(units_b[0]["text_source"], "text_layer")


if __name__ == "__main__":
    unittest.main()
