# test_stage2_per_page_parse_cache.py
"""StudyFlow 教材解析階段 2：逐頁解析快取（Per-Page Parse Cache）單元與整合測試。"""

import os
import tempfile
import unittest
from unittest.mock import patch

from app import build_app
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import MaterialKnowledgeService
from src.data.material_service import MaterialService, material_storage_scope
from src.data.parser_service import DocumentParserService


class TestStage2PerPageParseCache(unittest.TestCase):
    """涵蓋首次寫入、快取命中、補做缺少視覺、失敗重試、部分保留、內容變更失效、跨使用者隔離、舊資料相容與 build_app。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir_u1 = os.path.join(self.tmp.name, "user_1", "materials")
        self.dir_u2 = os.path.join(self.tmp.name, "user_2", "materials")
        self.mkp_dir = os.path.join(self.tmp.name, "user_1", "knowledge_packs")
        os.makedirs(self.dir_u1, exist_ok=True)
        os.makedirs(self.dir_u2, exist_ok=True)
        os.makedirs(self.mkp_dir, exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_01_write_hit_partial_fill_retry_and_invalidation(self):
        with material_storage_scope(self.dir_u1):
            mid = "mat-cache-001"
            h1 = MaterialService.compute_page_content_hash(1, "第 1 頁公式文字", image_count=1, drawing_count=10)
            h2 = MaterialService.compute_page_content_hash(2, "第 2 頁掃描圖", image_count=1, drawing_count=0)

            # 1. 首次寫入逐頁快取（第 1 頁僅文字、第 2 頁失敗）
            MaterialService.upsert_page_parse_cache(mid, [
                {
                    "page_num": 1,
                    "text_content": "第 1 頁公式文字",
                    "ocr_text": "",
                    "vision_caption": "",
                    "extraction_source": "text_layer",
                    "extraction_status": "partial",
                    "content_hash": h1,
                },
                {
                    "page_num": 2,
                    "text_content": "",
                    "ocr_text": "",
                    "vision_caption": "",
                    "extraction_source": "cloud_vision",
                    "extraction_status": "failed",
                    "content_hash": h2,
                },
            ])
            cache = MaterialService.get_page_parse_cache(mid)
            self.assertEqual(cache[1]["page_num"], 1)
            self.assertEqual(cache[1]["text_content"], "第 1 頁公式文字")
            self.assertEqual(cache[2]["extraction_status"], "failed")

            # 2. 缺少 vision 時：text_hit=True，vision_hit=False，只補做 vision
            hit1_before = MaterialService.check_page_cache_hit(cache[1], expected_hash=h1, require_vision=True)
            self.assertTrue(hit1_before["text_hit"])
            self.assertFalse(hit1_before["vision_hit"])
            self.assertTrue(hit1_before["needs_retry"])

            # 3. 補寫第 1 頁 vision_caption（保留既有 text_content），並重試第 2 頁成功
            MaterialService.upsert_page_parse_cache(mid, [
                {
                    "page_num": 1,
                    "vision_caption": "貝氏定理圖示與公式 P(A|B)=P(B|A)P(A)/P(B)",
                    "extraction_source": "cloud_vision",
                    "extraction_status": "succeeded",
                    "content_hash": h1,
                },
                {
                    "page_num": 2,
                    "vision_caption": "第 2 頁樹狀圖解說",
                    "extraction_source": "cloud_vision",
                    "extraction_status": "succeeded",
                    "content_hash": h2,
                },
            ])
            cache2 = MaterialService.get_page_parse_cache(mid)
            self.assertEqual(cache2[1]["text_content"], "第 1 頁公式文字")
            self.assertIn("貝氏定理", cache2[1]["vision_caption"])
            hit1_after = MaterialService.check_page_cache_hit(cache2[1], expected_hash=h1, require_vision=True)
            self.assertTrue(hit1_after["vision_hit"])
            self.assertFalse(hit1_after["needs_retry"])

            # 4. 教材第 1 頁內容改變 -> h1_new != h1，快取自動失效，但不影響第 2 頁
            h1_new = MaterialService.compute_page_content_hash(1, "第 1 頁已修改新版文字", image_count=1, drawing_count=10)
            hit1_stale = MaterialService.check_page_cache_hit(cache2[1], expected_hash=h1_new, require_vision=True)
            self.assertFalse(hit1_stale["hash_valid"])
            self.assertFalse(hit1_stale["vision_hit"])
            self.assertTrue(hit1_stale["needs_retry"])
            hit2_still_valid = MaterialService.check_page_cache_hit(cache2[2], expected_hash=h2, require_vision=True)
            self.assertTrue(hit2_still_valid["vision_hit"])

    def test_02_mkp_reuses_page_cache_and_skips_duplicate_render(self):
        mid = "mat-mkp-001"
        units = [
            {
                "material_id": mid,
                "material_title": "機率論.pdf",
                "file_type": "pdf",
                "page": 1,
                "raw_text": "P(A|B)=P(B|A)P(A)/P(B)",
                "image_count": 1,
                "drawing_count": 20,
                "visual_signals": ["suspected_formula_encoding_loss"],
                "visual_priority": 90,
            },
            {
                "material_id": mid,
                "material_title": "機率論.pdf",
                "file_type": "pdf",
                "page": 2,
                "raw_text": "",
                "image_count": 1,
                "drawing_count": 0,
                "visual_signals": ["low_text_image_page"],
                "visual_priority": 80,
            },
        ]
        h1 = MaterialService.compute_page_content_hash(1, units[0]["raw_text"], image_count=1, drawing_count=20)

        with material_storage_scope(self.dir_u1):
            # 預先寫入第 1 頁有效視覺快取；第 2 頁尚未快取
            MaterialKnowledgeService.save_page_parse_results(mid, [{
                "page_num": 1,
                "text_content": units[0]["raw_text"],
                "vision_caption": "已快取之第 1 頁公式視覺解說",
                "extraction_source": "cloud_vision",
                "extraction_status": "succeeded",
                "content_hash": h1,
            }])

            svc = MaterialKnowledgeService(
                repository=JsonMaterialKnowledgeRepository(storage_dir=self.mkp_dir),
                file_path_resolver=lambda m: os.path.join(self.dir_u1, "fake.pdf"),
            )
            rendered_pages = []

            def _fake_render(fp, pnum, *, dpi=120, max_dimension=1024):
                rendered_pages.append(pnum)
                return {"success": True, "mime_type": "image/png", "base64": "ZmFrZQ=="}

            with patch.object(DocumentParserService, "render_page_png_base64", side_effect=_fake_render):
                rmap, vs = svc._prepare_visual_assets(units, supports_vision=True)

            # 第 1 頁命中快取不重繪；僅第 2 頁執行算繪
            self.assertEqual(vs["cache_hit_pages"], [1])
            self.assertEqual(rendered_pages, [2])
            self.assertIn(1, vs["succeeded_pages"])
            self.assertIn(2, vs["succeeded_pages"])
            self.assertEqual(units[0]["cached_vision_caption"], "已快取之第 1 頁公式視覺解說")

        # 跨使用者隔離：User 2 完全讀不到 User 1 的逐頁快取
        with material_storage_scope(self.dir_u2):
            self.assertEqual(MaterialService.get_page_parse_cache(mid), {})

    def test_03_legacy_material_without_page_cache_and_build_app(self):
        # 舊資料無 page_cache 欄位時，回傳空字典不報錯
        with material_storage_scope(self.dir_u2):
            self.assertEqual(MaterialService.get_page_parse_cache("legacy-mat-999"), {})
        self.assertIsNotNone(build_app())


if __name__ == "__main__":
    unittest.main()
