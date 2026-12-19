"""StudyFlow P0.6：MKP 多單元受控併發（max_workers=3）自動化測試與 Mock 效能比較。"""

import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from src.data.llm_client import LLMClient
from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
from src.data.material_knowledge_service import (
    MKP_UNIT_MAX_WORKERS,
    MaterialKnowledgeService,
)


class _ConcurrencyTrackingLLM:
    """Mock LLM：追蹤最大併發數、模擬不同單元耗時、單一單元 429 Rate Limit 與 usage 統計。"""

    def __init__(self, *, unit_delays=None, fail_unit_title=None):
        self._lock = threading.Lock()
        self.active_calls = 0
        self.max_concurrent_seen = 0
        self.total_calls = 0
        self.unit_delays = unit_delays or {}
        self.fail_unit_title = fail_unit_title
        self._tls = threading.local()

    def get_last_usage(self):
        return getattr(self._tls, "last_usage", None)

    def resolve_runtime_config(self, **kwargs):
        return {
            "ai_source": "platform",
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "api_key": "fake-key",
            "has_key": True,
            "config_error": None,
        }

    def get_model_capability(self, provider: str, model: str):
        return LLMClient.get_model_capability(provider, model)

    def generate_json(self, **kwargs):
        prompt = str(kwargs.get("prompt") or "")
        with self._lock:
            self.total_calls += 1

        # Stage A 藍圖
        if "全域知識藍圖" in prompt or ("executive_summary" in prompt and "source_unit_ids" in prompt and "本單元" not in prompt):
            self._tls.last_usage = {"prompt_token_count": 100, "candidates_token_count": 80, "total_token_count": 180}
            return {
                "executive_summary": "六單元測試講義總覽",
                "glossary": [],
                "units": [
                    {
                        "unit_id": f"ku-{i}",
                        "title": f"單元 {i}",
                        "why_it_matters": f"單元 {i} 重要性",
                        "source_unit_ids": [f"U:m1:p{i}"],
                    }
                    for i in range(1, 7)
                ],
            }

        # Stage C 整合（若有呼叫）
        if "跨單元" in prompt and "exam_focus" in prompt:
            self._tls.last_usage = {"prompt_token_count": 50, "candidates_token_count": 50, "total_token_count": 100}
            return {"exam_focus": [], "cross_unit_links": [], "study_sequence": []}

        # Stage B 單單元深度理解
        with self._lock:
            self.active_calls += 1
            if self.active_calls > self.max_concurrent_seen:
                self.max_concurrent_seen = self.active_calls
        try:
            matched_idx = None
            for i in range(1, 7):
                if f"本單元：單元 {i}" in prompt:
                    matched_idx = i
                    break
            delay = float(self.unit_delays.get(matched_idx, 0.08))
            time.sleep(delay)

            if self.fail_unit_title and f"本單元：{self.fail_unit_title}" in prompt:
                raise RuntimeError("HTTP 429 Too Many Requests: Rate limit exceeded")

            self._tls.last_usage = {"prompt_token_count": 120, "candidates_token_count": 150, "total_token_count": 270}
            return {
                "narrative_markdown": f"單元 {matched_idx} 詳細內容說明（第 {matched_idx} 頁）。",
                "key_points": [f"單元 {matched_idx} 核心重點"],
                "concepts": [{"name": f"概念_{matched_idx}", "definition": f"定義 {matched_idx}", "source_unit_ids": [f"U:m1:p{matched_idx}"]}],
                "formulas": [],
                "worked_examples": [],
                "misconceptions": [],
            }
        finally:
            with self._lock:
                self.active_calls -= 1


def _make_6page_material():
    mats = [
        {
            "material_id": "m1",
            "title": "flask_6p.pdf",
            "original_filename": "flask_6p.pdf",
            "subject": "網程",
            "file_type": "pdf",
        }
    ]
    content = {
        "pages": [
            {"page": i, "text": f"第 {i} 頁教材內容：介紹單元 {i} 的核心概念與實作細節。" * 4}
            for i in range(1, 7)
        ]
    }
    return mats, content


class TestMKPConcurrentUnits(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mats, self.content = _make_6page_material()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _build_service(self, llm, *, sub_dir="mkp"):
        repo = JsonMaterialKnowledgeRepository(storage_dir=os.path.join(self.tmpdir.name, sub_dir))
        return MaterialKnowledgeService(
            repository=repo,
            materials_loader=lambda: self.mats,
            content_loader=lambda _mid: self.content,
            file_path_resolver=lambda _mid: None,
            llm_client=llm,
        )

    def test_01_concurrency_cap_3_order_preserved_speedup_and_usage_thread_safe(self):
        # 刻意讓後面的單元比前面的單元更快完成，驗證最終順序仍嚴格為 ku-1..ku-6
        delays = {1: 0.30, 2: 0.28, 3: 0.25, 4: 0.15, 5: 0.12, 6: 0.10}
        llm = _ConcurrencyTrackingLLM(unit_delays=delays)
        svc = self._build_service(llm, sub_dir="mkp_concurrent")

        t0 = time.perf_counter()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False):
            res = svc.get_or_build_pack(
                subject_name="網程",
                material_ids=["m1"],
                owner_user_id="usr-conc-1",
                ai_source="platform",
                provider="gemini",
                model="gemini-3.5-flash-lite",
            )
        elapsed_concurrent = time.perf_counter() - t0
        serial_expected = sum(delays.values())  # 1.20s
        print(f"\n[P0.6 Benchmark] 6 units serial_expected={serial_expected:.2f}s vs concurrent_actual={elapsed_concurrent:.2f}s (max_concurrent={llm.max_concurrent_seen})")

        pack = res["pack"]
        units = pack.get("knowledge_units") or []
        self.assertEqual([u["unit_id"] for u in units], [f"ku-{i}" for i in range(1, 7)])
        self.assertLessEqual(llm.max_concurrent_seen, MKP_UNIT_MAX_WORKERS)
        self.assertGreaterEqual(llm.max_concurrent_seen, 2)
        self.assertLess(elapsed_concurrent, serial_expected)

        # 驗證 usage log 完整累計（無競態遺漏）
        usage = svc._summarize_run_usage()
        self.assertGreaterEqual(usage["calls_count"], 7)  # 1 blueprint + 6 units

        # 驗證快取命中時不重複呼叫 LLM
        calls_before = llm.total_calls
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False):
            res_hit = svc.get_or_build_pack(
                subject_name="網程",
                material_ids=["m1"],
                owner_user_id="usr-conc-1",
                ai_source="platform",
                provider="gemini",
                model="gemini-3.5-flash-lite",
            )
        self.assertTrue(res_hit["cache_hit"])
        self.assertEqual(llm.total_calls, calls_before)

    def test_02_single_unit_rate_limit_failure_isolated_and_no_infinite_retry(self):
        llm = _ConcurrencyTrackingLLM(
            unit_delays={i: 0.02 for i in range(1, 7)},
            fail_unit_title="單元 3",
        )
        svc = self._build_service(llm, sub_dir="mkp_fail")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False):
            res = svc.get_or_build_pack(
                subject_name="網程",
                material_ids=["m1"],
                owner_user_id="usr-conc-fail",
                ai_source="platform",
                provider="gemini",
                model="gemini-3.5-flash-lite",
            )
        pack = res["pack"]
        units = pack.get("knowledge_units") or []
        self.assertEqual([u["unit_id"] for u in units], [f"ku-{i}" for i in range(1, 7)])
        # 單元 3 失敗不影響其他 5 個單元成功
        u3 = next(u for u in units if u["unit_id"] == "ku-3")
        self.assertIn("失敗", u3["narrative_markdown"])
        u1 = next(u for u in units if u["unit_id"] == "ku-1")
        self.assertIn("單元 1 詳細內容", u1["narrative_markdown"])
        # 確認沒有無限重試（總呼叫數應在合理上限內）
        self.assertLessEqual(llm.total_calls, 15)

    def test_03_multi_user_isolation_no_cross_contamination(self):
        llm_a = _ConcurrencyTrackingLLM(unit_delays={i: 0.01 for i in range(1, 7)})
        svc = self._build_service(llm_a, sub_dir="mkp_iso")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False):
            res_a = svc.get_or_build_pack(
                subject_name="網程",
                material_ids=["m1"],
                owner_user_id="usr-iso-a",
                ai_source="platform",
                provider="gemini",
                model="gemini-3.5-flash-lite",
            )
            calls_after_a = llm_a.total_calls
            res_b = svc.get_or_build_pack(
                subject_name="網程",
                material_ids=["m1"],
                owner_user_id="usr-iso-b",
                ai_source="platform",
                provider="gemini",
                model="gemini-3.5-flash-lite",
            )
        self.assertFalse(res_a["cache_hit"])
        self.assertFalse(res_b["cache_hit"])
        self.assertGreater(llm_a.total_calls, calls_after_a)
        self.assertNotEqual(res_a["pack"]["pack_id"], res_b["pack"]["pack_id"])


if __name__ == "__main__":
    unittest.main()
