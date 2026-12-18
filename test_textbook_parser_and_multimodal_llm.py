# test_textbook_parser_and_multimodal_llm.py
"""Phase 1 測試：教材專用 PDF 解析器（textbook-v2.0）、Visual Page Triage、頁面 PNG 算繪與多模態 LLMClient。
全部測試均不呼叫真實雲端 API，亦不修改正式 data/ 資料。
"""

import base64
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from io import BytesIO
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.data.llm_client import LLMClient
from src.data.material_service import MaterialService
from src.data.parser_service import DocumentParserService, TEXTBOOK_PARSER_VERSION


def _mock_urlopen_response(body_dict: dict):
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps(body_dict).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    return mock_resp


def _find_real_material_path(keyword: str):
    meta_path = os.path.join(BASE_DIR, "data", "uploads", "materials_metadata.json")
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        for m in meta:
            if keyword in str(m.get("original_filename") or ""):
                fp = m.get("file_path")
                if fp and os.path.exists(fp):
                    return fp
    except Exception:
        return None
    return None


class TestPhase1TextbookParserAndMultimodalLLM(unittest.TestCase):
    def setUp(self):
        self._env_patcher = patch.dict(os.environ, {}, clear=True)
        self._env_patcher.start()

    def tearDown(self):
        self._env_patcher.stop()

    # ==================== 1. 真實 PDF 唯讀解析驗收 ====================

    def test_01_real_probability_pdf_parsing_pua_preservation_and_triage(self):
        """實測 65 頁統計學《機率2025 (3).pdf》：無考題標籤、保留原始 PUA、精準辨識公式與圖表視覺頁"""
        pdf_path = _find_real_material_path("機率2025")
        if not pdf_path:
            self.skipTest("找不到真實統計學 PDF")

        res = DocumentParserService.extract_textbook_pdf(pdf_path, max_vision_pages=16)
        self.assertTrue(res["success"])
        self.assertEqual(res["parser_version"], TEXTBOOK_PARSER_VERSION)
        self.assertEqual(res["page_count"], 65)

        pages = res["pages"]
        # 1. 絕不再出現考卷標籤
        exam_tag_pages = [p["page"] for p in pages if "【考題內容】" in p["text"]]
        self.assertEqual(exam_tag_pages, [])

        # 2. 原始 raw_text 保留原始 PUA 字元，非項目符號之 PUA 於 clean_text 以 [SYM?] 顯式保留而非靜默刪除
        p46 = pages[45]
        self.assertEqual(p46["page"], 46)
        self.assertGreater(p46["pua_char_count"], 0)
        self.assertGreater(p46["non_bullet_pua_count"], 0)
        self.assertTrue(p46["suspected_formula_encoding_loss"])
        self.assertIn("[SYM?]", p46["clean_text"])
        self.assertTrue(any(0xE000 <= ord(ch) <= 0xF8FF for ch in p46["raw_text"]))

        # 3. 關鍵公式破損／圖片公式／向量樹狀圖／文氏圖頁被納入候選，且超過上限時誠實回報
        triage = res["visual_triage"]
        selected_nums = {item["page"] for item in triage["selected_pages"]}
        all_candidate_nums = selected_nums | {item["page"] for item in triage["skipped_budget_pages"]}
        for must_detect in (9, 21, 39, 40, 46, 47, 50, 55, 57, 58, 59):
            self.assertIn(must_detect, all_candidate_nums, f"第 {must_detect} 頁應被 Visual Triage 偵測為視覺候選")
        # 預設 16 頁配額應優先納入核心公式圖頁（如 57, 59, 46, 47, 50）
        for core_p in (46, 47, 50, 57, 59):
            self.assertIn(core_p, selected_nums, f"第 {core_p} 頁應進入預設 16 頁優先視覺清單")

    def test_02_real_stacks_pdf_two_column_order_and_code_screenshot_triage(self):
        """實測 24 頁資料結構《堆疊.pdf》：雙欄正確排序不左右互黏、精準選出程式碼截圖與追蹤表頁"""
        pdf_path = _find_real_material_path("堆疊")
        if not pdf_path:
            self.skipTest("找不到真實資料結構 PDF")

        res = DocumentParserService.extract_textbook_pdf(pdf_path, max_vision_pages=16)
        self.assertTrue(res["success"])
        self.assertEqual(res["page_count"], 24)
        pages = res["pages"]

        # 1. 第 2 頁與第 4 頁雙欄閱讀順序正確：左欄完整在右欄之前
        p2 = pages[1]
        self.assertTrue(p2["is_two_column"])
        self.assertLess(p2["clean_text"].find("堆疊的主要操作"), p2["clean_text"].find("輔助的堆疊操作"))
        self.assertNotIn("Stack是最簡單也是最重要的  輔助的堆疊操作", p2["clean_text"])

        p4 = pages[3]
        self.assertTrue(p4["is_two_column"])
        self.assertLess(p4["clean_text"].find("ADT會指出"), p4["clean_text"].find("範例：模型化一個簡單的股票交易"))

        # 2. 第 3 頁操作追蹤表被表格抽取與視覺分流偵測
        p3 = pages[2]
        self.assertGreaterEqual(p3["table_count"], 1)
        self.assertIn("complex_vector_diagram", p3["visual_signals"])

        # 3. 程式碼截圖頁（第 5, 6, 8-11, 15-20 頁）入選視覺清單，且封面第 1 頁不會擠掉核心程式碼頁
        selected_nums = {item["page"] for item in res["visual_triage"]["selected_pages"]}
        for code_p in (5, 6, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20):
            self.assertIn(code_p, selected_nums, f"堆疊第 {code_p} 頁程式碼截圖應入選視覺清單")

        # 4. 頁面 PNG 算繪與失敗邊界檢查
        png_ok = DocumentParserService.render_page_png_base64(pdf_path, 5, dpi=120)
        self.assertTrue(png_ok["success"])
        self.assertEqual(png_ok["mime_type"], "image/png")
        raw_bytes = base64.b64decode(png_ok["base64"])
        self.assertTrue(raw_bytes.startswith(b"\x89PNG"))

        png_oob = DocumentParserService.render_page_png_base64(pdf_path, 999)
        self.assertFalse(png_oob["success"])
        self.assertIn("超出", png_oob["error"])

        png_missing = DocumentParserService.render_page_png_base64("nonexistent_file_xyz.pdf", 1)
        self.assertFalse(png_missing["success"])

    def test_03_triage_configurable_budget_and_user_pinned_pages(self):
        """Visual Triage 上限可調整，使用者手動指定的 pinned_pages 永遠最優先且誠實回報 skipped"""
        fake_pages = [
            {"page": i, "visual_signals": ["low_text_image"] if i % 2 == 0 else [], "visual_priority": 100 if i % 2 == 0 else 0}
            for i in range(1, 21)
        ]
        # 使用者手動指定第 3 頁與第 19 頁（原本無自動訊號），且上限設為 4
        triage = DocumentParserService.triage_visual_pages(
            fake_pages,
            max_vision_pages=4,
            pinned_pages=[19, 3, 999],
        )
        self.assertEqual(triage["max_vision_pages"], 4)
        self.assertEqual(triage["pinned_pages"], [19, 3])
        selected_pages = [x["page"] for x in triage["selected_pages"]]
        self.assertEqual(selected_pages[:2], [3, 19])  # pinned 優先（同分依頁碼排序）
        self.assertEqual(len(selected_pages), 4)
        self.assertTrue(triage["exceeded_budget"])
        self.assertGreater(len(triage["skipped_budget_pages"]), 0)

        with self.assertRaises(ValueError):
            DocumentParserService.triage_visual_pages(fake_pages, max_vision_pages=-1)
        with self.assertRaises(ValueError):
            DocumentParserService.triage_visual_pages(fake_pages, max_vision_pages=True)

    def test_04_material_service_v2_upgrades_legacy_content_readonly_without_mutating_disk(self):
        """MaterialService.get_material_content_v2 讀取舊版 PDF 快取時即時升級且預設不改寫磁碟"""
        pdf_path = _find_real_material_path("堆疊")
        if not pdf_path:
            self.skipTest("找不到真實資料結構 PDF")

        legacy_meta = [{
            "material_id": "mat-legacy-1",
            "original_filename": "Ch06-1_Stacks_堆疊.pdf",
            "file_path": pdf_path,
            "file_type": "PDF",
        }]
        legacy_contents = {
            "mat-legacy-1": {
                "file_type": "PDF",
                "page_count": 24,
                "pages": [{"page": 1, "text": "【考題內容】舊版快取", "char_count": 10}],
            }
        }
        save_mock = MagicMock()
        with patch.object(MaterialService, "_load_metadata", return_value=legacy_meta), \
             patch.object(MaterialService, "_load_contents", return_value=legacy_contents), \
             patch.object(MaterialService, "_save_contents", save_mock):
            v2 = MaterialService.get_material_content_v2("mat-legacy-1", persist_upgrade=False)
            self.assertIsNotNone(v2)
            self.assertEqual(v2["parser_version"], TEXTBOOK_PARSER_VERSION)
            self.assertEqual(v2["page_count"], 24)
            self.assertIn("raw_text", v2["pages"][0])
            save_mock.assert_not_called()

    # ==================== 2. 多模態 LLMClient、能力表與重試測試 ====================

    @patch("urllib.request.urlopen")
    def test_05_multimodal_payloads_and_json_mode_all_three_providers(self, mock_urlopen):
        """Gemini / OpenAI / Anthropic 正確組裝多模態圖片與結構化 JSON 請求格式"""
        fake_b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")
        imgs = [{"mime_type": "image/png", "data": fake_b64, "label": "[第 5 頁截圖]"}]

        # 1. Gemini
        mock_urlopen.return_value = _mock_urlopen_response({
            "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]
        })
        out_g = LLMClient.generate_json(
            "請解析圖片",
            provider="gemini",
            api_key="AIza-test",
            model="gemini-3.8-flash",
            images=imgs,
            response_json_mode=True,
            max_tokens=4096,
        )
        self.assertEqual(out_g, {"ok": True})
        req_g = mock_urlopen.call_args[0][0]
        body_g = json.loads(req_g.data.decode("utf-8"))
        self.assertEqual(body_g["generationConfig"]["responseMimeType"], "application/json")
        self.assertEqual(body_g["generationConfig"]["maxOutputTokens"], 4096)
        parts_g = body_g["contents"][0]["parts"]
        self.assertTrue(any("inlineData" in p and p["inlineData"]["data"] == fake_b64 for p in parts_g))

        # 2. OpenAI
        mock_urlopen.return_value = _mock_urlopen_response({
            "choices": [{"message": {"content": '{"ok": "openai"}'}}]
        })
        out_o = LLMClient.generate_json(
            "請解析圖片",
            provider="openai",
            api_key="sk-test",
            model="gpt-4o",
            images=imgs,
            response_json_mode=True,
        )
        self.assertEqual(out_o, {"ok": "openai"})
        req_o = mock_urlopen.call_args[0][0]
        body_o = json.loads(req_o.data.decode("utf-8"))
        self.assertEqual(body_o["response_format"], {"type": "json_object"})
        content_o = body_o["messages"][0]["content"]
        self.assertIsInstance(content_o, list)
        self.assertTrue(any(item.get("type") == "image_url" and fake_b64 in item["image_url"]["url"] for item in content_o))

        # 3. Anthropic
        mock_urlopen.return_value = _mock_urlopen_response({
            "content": [{"text": '{"ok": "claude"}'}]
        })
        out_a = LLMClient.generate_json(
            "請解析圖片",
            provider="anthropic",
            api_key="sk-ant-test",
            model="claude-3-5-sonnet-latest",
            images=imgs,
            response_json_mode=True,
            max_tokens=6144,
        )
        self.assertEqual(out_a, {"ok": "claude"})
        req_a = mock_urlopen.call_args[0][0]
        body_a = json.loads(req_a.data.decode("utf-8"))
        self.assertEqual(body_a["max_tokens"], 6144)
        content_a = body_a["messages"][0]["content"]
        self.assertIsInstance(content_a, list)
        self.assertTrue(any(item.get("type") == "image" and item["source"]["data"] == fake_b64 for item in content_a))

    @patch("time.sleep", return_value=None)
    @patch("urllib.request.urlopen")
    def test_06_finite_retry_on_429_and_503_never_retries_401_and_no_secret_leak(self, mock_urlopen, mock_sleep):
        """HTTP 429/503 有限次退避重試可恢復；401 立即失敗不重試；錯誤訊息絕不洩漏金鑰"""
        secret_key = "sk-ultra-secret-retry-99999"
        err_429 = urllib.error.HTTPError("https://api.openai.com/v1/chat/completions", 429, "Too Many Requests", None, BytesIO(b""))
        err_503 = urllib.error.HTTPError("https://api.openai.com/v1/chat/completions", 503, "Unavailable", None, BytesIO(b""))
        ok_resp = _mock_urlopen_response({"choices": [{"message": {"content": "recovered"}}]})

        # 前兩次失敗（429 -> 503），第 3 次成功
        mock_urlopen.side_effect = [err_429, err_503, ok_resp]
        out = LLMClient.generate("hi", provider="openai", api_key=secret_key, max_retries=2, retry_backoff_base=0.01)
        self.assertEqual(out, "recovered")
        self.assertEqual(mock_urlopen.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

        # 401 絕不重試
        mock_urlopen.reset_mock()
        mock_sleep.reset_mock()
        mock_urlopen.side_effect = urllib.error.HTTPError("https://api.openai.com/v1/chat/completions", 401, "Unauthorized", None, BytesIO(b""))
        with self.assertRaises(RuntimeError) as ctx:
            LLMClient.generate("hi", provider="openai", api_key=secret_key, max_retries=2, retry_backoff_base=0.01)
        self.assertEqual(mock_urlopen.call_count, 1)
        self.assertNotIn(secret_key, str(ctx.exception))

    def test_07_model_capability_profiles_and_conservative_unknown_default(self):
        """依實際模型回傳合理能力表；未知自訂模型採保守預設（不假設支援長上下文或視覺）"""
        cap_strong = LLMClient.get_model_capability("gemini", "gemini-3.8-flash")
        self.assertTrue(cap_strong["is_known_model"])
        self.assertTrue(cap_strong["supports_vision"])
        self.assertGreaterEqual(cap_strong["effective_input_budget"], 40000)

        cap_lite = LLMClient.get_model_capability("gemini", "gemini-3.5-flash-lite")
        self.assertTrue(cap_lite["is_known_model"])
        self.assertLess(cap_lite["effective_input_budget"], cap_strong["effective_input_budget"])

        cap_unknown = LLMClient.get_model_capability("openai", "ft:my-custom-text-model-v1")
        self.assertFalse(cap_unknown["is_known_model"])
        self.assertFalse(cap_unknown["supports_vision"])
        self.assertEqual(cap_unknown["effective_input_budget"], 16000)

        # 環境變數微調預算
        os.environ["STUDYFLOW_MODEL_INPUT_BUDGET"] = "20000"
        cap_override = LLMClient.get_model_capability("gemini", "gemini-3.8-flash")
        self.assertEqual(cap_override["effective_input_budget"], 20000)

    def test_08_invalid_image_input_rejected_before_network(self):
        """非法圖片 MIME 或空 base64 在送出網路前被安全攔截"""
        with self.assertRaises(ValueError):
            LLMClient.generate("hi", provider="gemini", api_key="fake", images=[{"mime_type": "image/svg+xml", "data": "abc"}])
        with self.assertRaises(ValueError):
            LLMClient.generate("hi", provider="gemini", api_key="fake", images=[{"mime_type": "image/png", "data": ""}])


if __name__ == "__main__":
    unittest.main()
