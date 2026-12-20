"""
教師考題分析：「選擇分析目標 (科目 - 授課教師)」下拉選單資料載入與事件連動測試
"""

import os
import tempfile
import unittest

import gradio as gr

from src.data.analysis_service import AnalysisService
from src.data.exam_service import ExamService, exam_storage_scope
from src.data.user_storage_context import UserStorageContext
from src.ui.pages.exams import render_exams_page


class TestExamsTeacherDropdown(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.base_data_dir = os.path.join(self.tmpdir.name, "data")
        os.makedirs(self.base_data_dir, exist_ok=True)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_dummy_pdf(self, name: str) -> str:
        p = os.path.join(self.tmpdir.name, name)
        with open(p, "wb") as f:
            f.write(b"%PDF-1.4\n%dummy\n%%EOF\n")
        return p

    def test_guest_and_google_user_subject_teacher_groups_isolated(self):
        guest_ident = {"is_authenticated": False, "guest_session_id": "guest-111111111111111111111111"}
        user_ident = {"is_authenticated": True, "user_id": "usr-2222222222222222"}

        guest_dir = UserStorageContext.from_identity(guest_ident, base_data_dir=self.base_data_dir).get_path("exams", ensure_dir=True)
        user_dir = UserStorageContext.from_identity(user_ident, base_data_dir=self.base_data_dir).get_path("exams", ensure_dir=True)

        # 1. 空狀態：尚無考題時應回傳空清單
        with exam_storage_scope(guest_dir):
            self.assertEqual(AnalysisService.get_subject_teacher_groups(), [])

        # 2. 訪客上傳考題（含科目與授課教師）
        pdf1 = self._make_dummy_pdf("113_1統計學_期中考.pdf")
        with exam_storage_scope(guest_dir):
            res = ExamService.save_uploaded_exams([pdf1], subject="統計學", teacher="林教授", year="113-1", exam_type="期中考")
            self.assertTrue(res["success"])
            groups = AnalysisService.get_subject_teacher_groups()
            self.assertEqual([g["label"] for g in groups], ["統計學 - 林教授"])
            opts = AnalysisService.get_filter_options("統計學", "林教授")
            self.assertIn("113-1", opts["years"])
            self.assertIn("期中考", opts["exam_types"])

        # 3. Google 使用者不應看到訪客資料，且可讀取自己的科目與教師
        pdf2 = self._make_dummy_pdf("113_2線性代數_期末考.pdf")
        with exam_storage_scope(user_dir):
            self.assertEqual(AnalysisService.get_subject_teacher_groups(), [])
            res2 = ExamService.save_uploaded_exams([pdf2], subject="線性代數", teacher="陳教授", year="113-2", exam_type="期末考")
            self.assertTrue(res2["success"])
            groups_u = AnalysisService.get_subject_teacher_groups()
            self.assertEqual([g["label"] for g in groups_u], ["線性代數 - 陳教授"])

        # 4. 修改科目與教師後，群組選項即時反映新值
        with exam_storage_scope(guest_dir):
            rec = ExamService.get_all_exams()[0]
            upd = ExamService.update_exam_metadata(
                record_id=rec["id"],
                subject="機率論",
                teacher="王教授",
                year="113-2",
                exam_type="期末考",
            )
            self.assertTrue(upd["success"])
            groups_after = AnalysisService.get_subject_teacher_groups()
            self.assertEqual([g["label"] for g in groups_after], ["機率論 - 王教授"])
            opts_after = AnalysisService.get_filter_options("機率論", "王教授")
            self.assertIn("113-2", opts_after["years"])
            self.assertIn("期末考", opts_after["exam_types"])

    def test_build_exams_page_wires_target_dropdown_and_empty_hint(self):
        with gr.Blocks() as demo:
            tok = gr.State(value=0)
            ident = gr.State(value={})
            render_exams_page(page_enter_token=tok, auth_identity_state=ident)

        # 找到「選擇分析目標 (科目 - 授課教師) *」下拉元件
        target_dd = None
        for block in demo.blocks.values():
            if getattr(block, "label", None) == "選擇分析目標 (科目 - 授課教師) *":
                target_dd = block
                break

        self.assertIsNotNone(target_dd, "應存在分析目標下拉選單元件")
        self.assertIn("上傳考卷", getattr(target_dd, "info", "") or "")

        # 確認至少有 4 個事件會更新此下拉選單（page_enter, upload, save_meta, delete）
        updating_deps = [
            dep for dep in demo.fns.values()
            if target_dd in getattr(dep, "outputs", []) or target_dd._id in getattr(dep, "outputs", [])
        ]
        self.assertGreaterEqual(
            len(updating_deps),
            4,
            f"分析目標下拉選單應於進入頁面、上傳、儲存基本資訊、刪除時皆更新，目前僅 {len(updating_deps)} 個事件",
        )


if __name__ == "__main__":
    unittest.main()
