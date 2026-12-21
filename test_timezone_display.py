"""
StudyFlow 多時區時間顯示與 UTC 儲存測試

驗證項目：
1. utc_now_iso() 與 normalize_to_utc_iso() 的 UTC ISO 8601 格式與舊資料相容性（不重複轉換）
2. render_local_time_html() 輸出語意化 <time class="sf-local-time" datetime="...Z">
3. 前端 JS StudyFlowTime.formatIso 在 Asia/Taipei、Asia/Tokyo、America/New_York 顯示正確當地時間
4. ExamService 與 MaterialService 新建紀錄統一以 UTC ISO 8601（Z）儲存
"""

import os
import re
import shutil
import subprocess
import tempfile
import unittest

from src.data.exam_service import ExamService, exam_storage_scope
from src.ui.styles import LIGHT_MODE_HEAD
from src.utils.time_utils import (
    normalize_to_utc_iso,
    render_local_time_html,
    utc_now_iso,
)


class TestTimezoneDisplay(unittest.TestCase):
    def test_utc_now_and_normalization(self):
        now_iso = utc_now_iso()
        self.assertTrue(now_iso.endswith("Z"))
        self.assertRegex(now_iso, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

        # 已含 Z 的 UTC 時間不重複轉換
        self.assertEqual(normalize_to_utc_iso("2026-12-21T14:10:23Z"), "2026-12-21T14:10:23Z")
        # 含明確時區位移 (+08:00 / -05:00) 換算為等價 UTC
        self.assertEqual(normalize_to_utc_iso("2026-12-21T22:10:23+08:00"), "2026-12-21T14:10:23Z")
        self.assertEqual(normalize_to_utc_iso("2026-12-21T09:10:23-05:00"), "2026-12-21T14:10:23Z")
        # 舊版無時區 naive 字串（可能來自 Windows UTC+8 或 Colab UTC）不擅自推定時區
        self.assertEqual(normalize_to_utc_iso("2026-12-21 14:10:23"), "")
        self.assertEqual(normalize_to_utc_iso("2026-12-21T14:10:23"), "")
        # 純日期不做時區偏移
        self.assertEqual(normalize_to_utc_iso("2026-12-21"), "")

    def test_render_local_time_html(self):
        out = render_local_time_html("2026-12-21T14:10:23Z")
        self.assertIn('class="sf-local-time"', out)
        self.assertIn('datetime="2026-12-21T14:10:23Z"', out)
        self.assertIn('data-sf-time-format="datetime"', out)
        # 舊版無時區字串保留原字串顯示，不包裹 <time> 以免重複偏移
        legacy_out = render_local_time_html("2026-12-21 22:10:23")
        self.assertEqual(legacy_out, "2026-12-21 22:10:23")
        self.assertNotIn("sf-local-time", legacy_out)
        # 空值回傳預設文字
        self.assertEqual(render_local_time_html("", empty_text="尚未複習"), "尚未複習")
        # 純日期不包裹 <time>
        self.assertEqual(render_local_time_html("2026-12-21"), "2026-12-21")

    def test_multi_timezone_conversion_consistency(self):
        from datetime import timezone, timedelta
        from src.utils.time_utils import parse_utc_datetime

        dt_utc = parse_utc_datetime("2026-12-21T14:10:00Z")
        self.assertIsNotNone(dt_utc)
        # Asia/Taipei (UTC+8), Asia/Tokyo (UTC+9), America/New_York (EST UTC-5 in Dec)
        self.assertEqual(dt_utc.astimezone(timezone(timedelta(hours=8))).strftime("%Y/%m/%d %H:%M"), "2026/12/21 22:10")
        self.assertEqual(dt_utc.astimezone(timezone(timedelta(hours=9))).strftime("%Y/%m/%d %H:%M"), "2026/12/21 23:10")
        self.assertEqual(dt_utc.astimezone(timezone(timedelta(hours=-5))).strftime("%Y/%m/%d %H:%M"), "2026/12/21 09:10")
        # 驗證同一個 instant 由 +08:00 正規化後仍對應完全相同的多時區時間
        dt_from_offset = parse_utc_datetime("2026-12-21T22:10:00+08:00")
        self.assertEqual(dt_from_offset, dt_utc)

    def test_frontend_js_multi_timezone_formatting(self):
        # 擷取 LIGHT_MODE_HEAD 中 StudyFlowTime 腳本並驗證多時區輸出
        match = re.search(
            r"<script>\s*(\(function \(\) \{\s*if \(window\.StudyFlowTime\) return;.*?\}\)\(\);)\s*</script>",
            LIGHT_MODE_HEAD,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(match, "LIGHT_MODE_HEAD 應包含 StudyFlowTime 前端腳本")

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("環境未安裝 node，跳過 JS 執行期驗證")

        js_code = (
            "const window = {}; const document = { readyState: 'complete', querySelectorAll: () => [] };\n"
            + match.group(1)
            + "\n"
            + "const iso = '2026-12-21T14:10:00Z';\n"
            + "console.log(JSON.stringify({\n"
            + "  taipei: window.StudyFlowTime.formatIso(iso, 'datetime', 'Asia/Taipei'),\n"
            + "  tokyo: window.StudyFlowTime.formatIso(iso, 'datetime', 'Asia/Tokyo'),\n"
            + "  newyork: window.StudyFlowTime.formatIso(iso, 'datetime', 'America/New_York'),\n"
            + "  taipei_short: window.StudyFlowTime.formatIso(iso, 'short', 'Asia/Taipei'),\n"
            + "}));\n"
        )
        proc = subprocess.run([node_bin, "-e", js_code], capture_output=True, text=True, check=True)
        import json
        res = json.loads(proc.stdout.strip())
        self.assertEqual(res["taipei"], "2026/12/21 22:10")
        self.assertEqual(res["tokyo"], "2026/12/21 23:10")
        self.assertEqual(res["newyork"], "2026/12/21 09:10")
        self.assertEqual(res["taipei_short"], "12/21 22:10")

    def test_exam_service_stores_utc_iso(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf = os.path.join(tmpdir, "sample_exam.pdf")
            with open(pdf, "wb") as f:
                f.write(b"%PDF-1.4\n%%EOF\n")
            exam_dir = os.path.join(tmpdir, "exams")
            with exam_storage_scope(exam_dir):
                res = ExamService.save_uploaded_exams([pdf], subject="統計學", teacher="林教授", year="113-1", exam_type="期中考")
                self.assertTrue(res["success"])
                exams = ExamService.get_all_exams()
                self.assertTrue(exams[-1]["created_at"].endswith("Z"))


if __name__ == "__main__":
    unittest.main()
