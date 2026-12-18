# test_stage1_dynamic_dpi_and_vision_budget.py
"""StudyFlow 教材解析階段 1：動態圖片解析度、自適應視覺頁面預算與 vision_summary 透明度測試。"""

import os
import tempfile
import unittest
from unittest.mock import patch

from app import build_app
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.parser_service import DocumentParserService


class TestStage1DynamicDpiAndVisionBudget(unittest.TestCase):
    """涵蓋一般文字頁、公式／表格高解析度、長篇掃描頁預算、pinned 優先、超出預算紀錄、不支援 Vision 模型與 build_app。"""

    def test_01_dynamic_render_profile_selection(self):
        # 1. 一般文字投影片 -> 120 DPI / 1024
        p_text = DocumentParserService.recommend_page_render_profile({
            "page": 1,
            "raw_text": "這是一頁單純的課程簡介與文字說明，沒有公式或密集表格。",
            "visual_signals": [],
            "image_count": 0,
            "drawing_count": 2,
        })
        self.assertEqual(p_text["dpi"], 120)
        self.assertEqual(p_text["max_dimension"], 1024)
        self.assertEqual(p_text["profile"], "standard")

        # 2. 公式密集頁 -> 192 DPI / 1600
        p_formula = DocumentParserService.recommend_page_render_profile({
            "page": 5,
            "raw_text": "Bayes Theorem: P(A|B) = P(B|A)P(A) / P(B), ∑ P(A_i) = 1",
            "visual_signals": ["suspected_formula_encoding_loss"],
            "image_count": 1,
            "drawing_count": 20,
        })
        self.assertEqual(p_formula["dpi"], 192)
        self.assertEqual(p_formula["max_dimension"], 1600)
        self.assertEqual(p_formula["profile"], "high_detail_formula_table")

        # 3. 表格密集頁 -> 192 DPI / 1600
        p_table = DocumentParserService.recommend_page_render_profile({
            "page": 8,
            "raw_text": "X | 0 | 1 | 2 | 3 | 4 | 5 | 總計",
            "visual_signals": [],
            "image_count": 0,
            "drawing_count": 5,
        })
        self.assertEqual(p_table["dpi"], 192)
        self.assertEqual(p_table["max_dimension"], 1600)

        # 4. 掃描低文字圖片頁 -> 160 DPI / 1400
        p_scan = DocumentParserService.recommend_page_render_profile({
            "page": 10,
            "raw_text": "圖 3.1",
            "visual_signals": ["low_text_image_page"],
            "image_count": 1,
            "drawing_count": 0,
        })
        self.assertEqual(p_scan["dpi"], 160)
        self.assertEqual(p_scan["max_dimension"], 1400)
        self.assertEqual(p_scan["profile"], "scan_enhanced")

    def test_02_adaptive_vision_budget_for_long_scanned_pdf(self):
        # 40 頁長篇掃描教材（80% 為低文字高圖頁）-> 預設 16 擴增至 28，且受 hard_cap=36 保護
        pages = [
            {
                "page": i,
                "raw_text": "" if i <= 32 else "純文字結語段落" * 20,
                "visual_signals": ["low_text_image_page"] if i <= 32 else [],
                "image_count": 1 if i <= 32 else 0,
                "visual_priority": 80 if i <= 32 else 0,
            }
            for i in range(1, 41)
        ]
        b_info = DocumentParserService.compute_adaptive_vision_budget(pages, base_budget=16, hard_cap=36)
        self.assertEqual(b_info["effective_budget"], 28)
        self.assertEqual(b_info["reason"], "long_scanned_pdf_expanded")
        self.assertLessEqual(b_info["effective_budget"], 36)

    def test_03_prepare_visual_assets_pinned_budget_and_unsupported_model(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        # 35 頁混合教材（30 頁掃描／公式頁，5 頁純文字頁）
        units = []
        for i in range(1, 36):
            is_formula = i in (3, 7, 12)
            is_scan = (i <= 30) and not is_formula
            units.append({
                "material_id": "mat-1",
                "material_title": "統計學.pdf",
                "file_type": "pdf",
                "page": i,
                "raw_text": "P(A|B)=P(B|A)P(A)/P(B)" if is_formula else ("" if is_scan else "一般說明文字" * 30),
                "image_count": 1 if (is_scan or is_formula) else 0,
                "drawing_count": 20 if is_formula else 0,
                "visual_signals": (
                    ["suspected_formula_encoding_loss"]
                    if is_formula
                    else (["low_text_image_page"] if is_scan else [])
                ),
                "visual_priority": 90 if is_formula else (70 if is_scan else 0),
            })

        svc = MaterialKnowledgeService(
            repository=JsonMaterialKnowledgeRepository(storage_dir=tmp.name),
            file_path_resolver=lambda mid: os.path.join(tmp.name, "fake.pdf"),
        )

        # 情境 A：模型不支援 Vision -> 絕不標記為已辨識，誠實列於 model_unsupported_pages
        rmap_no_vis, vs_no_vis = svc._prepare_visual_assets(
            units, supports_vision=False, max_vision_pages=16, pinned_vision_pages=[35]
        )
        self.assertEqual(rmap_no_vis, {})
        self.assertEqual(vs_no_vis["succeeded_pages"], [])
        self.assertIn(35, vs_no_vis["model_unsupported_pages"])
        self.assertGreater(len(vs_no_vis["model_unsupported_pages"]), 0)

        # 情境 B：模型支援 Vision，pinned=[35] 必須優先，超出預算頁明確記錄，單頁失敗不中斷其餘頁
        dpi_used = {}

        def _fake_render(fp, pnum, *, dpi=120, max_dimension=1024):
            dpi_used[pnum] = (dpi, max_dimension)
            if pnum == 7:
                return {"success": False, "error": "模擬單頁算繪失敗"}
            return {"success": True, "mime_type": "image/png", "base64": "ZmFrZQ=="}

        with patch.object(DocumentParserService, "render_page_png_base64", side_effect=_fake_render):
            rmap, vs = svc._prepare_visual_assets(
                units, supports_vision=True, max_vision_pages=16, pinned_vision_pages=[35]
            )

        self.assertIn(35, vs["succeeded_pages"])
        self.assertEqual(dpi_used[3], (192, 1600))  # 公式頁採高解析度
        self.assertEqual(dpi_used[35], (120, 1024))  # 純文字 pinned 頁維持標準解析度
        self.assertEqual([f["page"] for f in vs["failed_pages"]], [7])  # 單頁失敗不中斷其餘頁
        self.assertEqual(vs["effective_vision_budget"], 28)  # 長篇掃描自動擴增至 28
        self.assertGreater(len(vs["skipped_budget_pages"]), 0)  # 超出 28 頁部分明確紀錄
        self.assertEqual(vs["model_unsupported_pages"], [])
        self.assertGreater(vs["not_needed_count"], 0)

    def test_04_build_app_ok(self):
        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
