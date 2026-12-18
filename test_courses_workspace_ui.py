# test_courses_workspace_ui.py
"""StudyFlow Phase A — Step 1：我的課程（My Courses）與 Learning Workspace 單元與 UI 測試

驗證重點：
1. 建立課程與自主學習主題（不強迫學校／教師／學期）、名稱唯一性驗證。
2. 修改課程名稱與說明，且不遺失既有關聯教材與考卷。
3. 兩步確認刪除課程：對話安全移回全域、既有教材與考卷完整保留不遺失。
4. 建立與切換不同 Workspace，標頭與資源嚴格隔離、絕不混入他課程教材／考卷／對話。
5. Workspace exam_links 完整生命週期、舊主檔向後相容與 prune_exam_links。
6. 課程工作區內直接提問與追問：AI 對話正確歸屬該課程，並強制套用工作區教材白名單隔離。
7. 透過工作區快速上傳教材與考卷並自動關聯（使用 Mock saver，不碰正式 data/）。
8. app.build_app() 與 render_courses_page() 完整 UI 建構無誤，不影響任何既有頁面。
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict, List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import app as studyflow_app
from src.data.ai_practice_repository import JsonAIPracticeRepository
from src.data.conversation_repository import JsonConversationRepository
from src.data.conversation_service import ConversationService
from src.data.practice_service import PracticeService
from src.data.workspace_models import build_workspace, validate_workspace_bundle
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService
from src.ui.pages.courses import CoursesWorkspaceController, render_courses_page


class _FakeQAService:
    """離線 Mock QAService，記錄實際收到的 allowed_material_ids 與 history"""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def answer_question(self, **kwargs) -> Dict[str, Any]:
        self.calls.append(dict(kwargs))
        allowed = kwargs.get("allowed_material_ids")
        return {
            "status": "gemini_success",
            "mode": kwargs.get("mode", "hybrid_tutor"),
            "ai_source": kwargs.get("ai_source", "platform"),
            "provider": "openai",
            "model": "gpt-4o-mini",
            "intent": {"question_types": ["concept"], "sub_questions": [kwargs["question"]]},
            "quality_check": {"overall_status": "pass"},
            "used_gemini": True,
            "answer": f"課程工作區回覆：{kwargs['question']}（允許教材數={len(allowed) if allowed is not None else 'global'}）",
            "sources": [],
        }


class TestCoursesAndLearningWorkspaceStep1(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="studyflow_phase_a_step1_")
        self.ws_repo = JsonWorkspaceRepository(storage_dir=os.path.join(self.tmp_dir, "workspaces"))
        self.conv_repo = JsonConversationRepository(storage_dir=os.path.join(self.tmp_dir, "conversations"))
        self.conv_svc = ConversationService(repository=self.conv_repo)
        self.ws_svc = WorkspaceService(
            repository=self.ws_repo,
            conversation_service=self.conv_svc,
        )
        self.wrong_svc = WrongQuestionService(
            storage_file=os.path.join(self.tmp_dir, "wrong_questions.json")
        )
        self.ai_practice_repo = JsonAIPracticeRepository(
            storage_dir=os.path.join(self.tmp_dir, "ai_practice")
        )
        self.practice_svc = PracticeService(
            answers_file=os.path.join(self.tmp_dir, "question_answers.json"),
            records_file=os.path.join(self.tmp_dir, "practice_records.json"),
            wrong_question_service=self.wrong_svc,
            ai_practice_repository=self.ai_practice_repo,
            workspace_service=self.ws_svc,
            exams_loader=lambda: list(self.exams_db),
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
        )
        self.fake_qa = _FakeQAService()

        # 模擬既有教材與考卷（驗證舊資料完整保留不遺失）
        self.materials_db: List[Dict[str, Any]] = [
            {
                "material_id": "mat-stat-1",
                "original_filename": "機率2025.pdf",
                "title": "機率2025.pdf",
                "subject": "統計學",
                "file_type": "PDF",
                "page_count": 65,
                "section_count": 65,
                "parse_status": "已解析",
            },
            {
                "material_id": "mat-py-1",
                "original_filename": "Python_Basics.docx",
                "title": "Python_Basics.docx",
                "subject": "Python 自學",
                "file_type": "DOCX",
                "page_count": None,
                "section_count": 24,
                "parse_status": "已解析",
            },
        ]
        self.exams_db: List[Dict[str, Any]] = [
            {
                "id": "exam-stat-113",
                "filename": "113_stat_midterm.pdf",
                "subject": "統計學",
                "teacher": "王教授",
                "year": "113",
                "exam_type": "期中考",
            },
            {
                "id": "exam-eng-113",
                "filename": "toeic_mock_01.pdf",
                "subject": "英文",
                "teacher": "未指定",
                "year": "未註明",
                "exam_type": "模擬考",
            },
        ]
        self.questions_db: Dict[str, List[Dict[str, Any]]] = {
            "exam-stat-113": [{"number": "1", "display_number": "第 1 題", "stem": "Find P(A|B)."}],
            "exam-eng-113": [{"number": "1", "display_number": "第 1 題", "stem": "Choose the best word."}],
        }

        self.ctrl = CoursesWorkspaceController(
            workspace_service=self.ws_svc,
            conversation_service=self.conv_svc,
            practice_service=self.practice_svc,
            wrong_service=self.wrong_svc,
            materials_loader=lambda: list(self.materials_db),
            material_saver=self._mock_save_material,
            exams_loader=lambda: list(self.exams_db),
            exam_saver=self._mock_save_exams,
            questions_loader=lambda eid: list(self.questions_db.get(eid, [])),
            qa_service=self.fake_qa,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _mock_save_material(
        self,
        *,
        temp_file_path: str,
        subject: str,
        chapter: str = "",
        auto_parse: bool = True,
    ) -> Dict[str, Any]:
        new_id = f"mat-up-{len(self.materials_db) + 1}"
        rec = {
            "material_id": new_id,
            "original_filename": os.path.basename(temp_file_path),
            "title": os.path.basename(temp_file_path),
            "subject": subject,
            "chapter": chapter,
            "file_type": "PDF",
            "page_count": 10,
            "section_count": 10,
            "parse_status": "已解析",
        }
        self.materials_db.append(rec)
        return {"success": True, "message": "ok", "data": rec}

    def _mock_save_exams(
        self,
        *,
        file_paths: List[str],
        subject: str,
        teacher: str = "",
        year: str = "",
        exam_type: str = "期中考",
    ) -> Dict[str, Any]:
        for fp in file_paths:
            eid = f"exam-up-{len(self.exams_db) + 1}"
            self.exams_db.append({
                "id": eid,
                "filename": os.path.basename(fp),
                "subject": subject,
                "teacher": teacher or "未指定",
                "year": year or "未註明",
                "exam_type": exam_type,
            })
        return {"success": True, "message": "ok", "saved_count": len(file_paths)}

    def test_01_create_update_and_delete_courses_for_school_and_self_study(self):
        """測試 1: 建立學校課程與自主進修主題（不須填學校／教師／學期）、修改名稱與說明、兩步安全刪除"""
        # 建立學校課程與自主進修主題
        v1 = self.ctrl.create_course("統計學", "大二統計期中與期末整理")
        self.assertIn('data-level="success"', v1["notice_html"])
        ws_stat_id = v1["active_workspace_id"]
        self.assertIsNotNone(ws_stat_id)
        self.assertIn("統計學", v1["workspace_header_html"])

        v2 = self.ctrl.create_course("Python 自學", "")
        ws_py_id = v2["active_workspace_id"]
        self.assertEqual(len(v2["course_rows"]), 2)
        self.assertIn("Python 自學", v2["workspace_header_html"])

        # 重複名稱（忽略大小寫與前後空白）應拒絕
        v_dup = self.ctrl.create_course("  python 自學  ", "重複")
        self.assertIn('data-level="warning"', v_dup["notice_html"])
        self.assertEqual(len(v_dup["course_rows"]), 2)

        # 修改課程名稱與說明（不遺失既有關聯資料）
        self.ctrl.add_existing_material(ws_py_id, "mat-py-1")
        self.ctrl.add_existing_exam(ws_py_id, "exam-eng-113")
        v_upd = self.ctrl.update_course(ws_py_id, "Python 進階自學", "專注資料分析與自動化")
        self.assertIn('data-level="success"', v_upd["notice_html"])
        self.assertEqual(v_upd["edit_name"], "Python 進階自學")
        self.assertEqual(v_upd["edit_desc"], "專注資料分析與自動化")
        self.assertEqual(len(v_upd["ws_material_rows"]), 1)
        self.assertEqual(len(v_upd["ws_exam_rows"]), 1)

        # 兩步刪除：請求確認 -> 取消 -> 再確認刪除，且原教材與考卷資料零遺失
        v_req = self.ctrl.request_delete_course(ws_py_id)
        self.assertEqual(v_req["pending_delete_ws_id"], ws_py_id)
        self.assertIn("確認刪除", v_req["delete_confirm_html"])

        v_cancel = self.ctrl.cancel_delete_course(ws_py_id)
        self.assertIsNone(v_cancel["pending_delete_ws_id"])
        self.assertEqual(len(v_cancel["course_rows"]), 2)

        v_del = self.ctrl.confirm_delete_course(ws_py_id)
        self.assertIn('data-level="success"', v_del["notice_html"])
        self.assertEqual(len(v_del["course_rows"]), 1)
        self.assertEqual(v_del["active_workspace_id"], ws_stat_id)
        # 既有教材與考卷完整保留
        self.assertEqual(len(self.materials_db), 2)
        self.assertEqual(len(self.exams_db), 2)

    def test_02_strict_isolation_across_courses_for_materials_exams_and_switching(self):
        """測試 2: 切換不同課程工作區時，教材與考卷嚴格隔離不混淆；移出關聯不刪除原始資料"""
        ws_a = self.ctrl.create_course("統計學")["active_workspace_id"]
        ws_b = self.ctrl.create_course("英文")["active_workspace_id"]

        self.ctrl.add_existing_material(ws_a, "mat-stat-1")
        self.ctrl.add_existing_exam(ws_a, "exam-stat-113")

        self.ctrl.add_existing_material(ws_b, "mat-py-1")
        self.ctrl.add_existing_exam(ws_b, "exam-eng-113")

        # 檢視課程 A：只見統計學教材與考卷
        view_a = self.ctrl.build_page_view(selected_workspace_id=ws_a)
        self.assertEqual([r[0] for r in view_a["ws_material_rows"]], ["機率2025.pdf"])
        self.assertEqual([r[0] for r in view_a["ws_exam_rows"]], ["113_stat_midterm.pdf"])
        self.assertIn("統計學", view_a["workspace_header_html"])

        # 切換至課程 B：只見課程 B 教材與考卷，絕不混入課程 A
        view_b = self.ctrl.build_page_view(selected_workspace_id=ws_b)
        self.assertEqual([r[0] for r in view_b["ws_material_rows"]], ["Python_Basics.docx"])
        self.assertEqual([r[0] for r in view_b["ws_exam_rows"]], ["toeic_mock_01.pdf"])
        self.assertIn("英文", view_b["workspace_header_html"])

        # 移出教材與考卷：僅解除關聯，原始教材與考卷仍在全站清單可供再次加入
        view_a_after = self.ctrl.remove_material(ws_a, "mat-stat-1")
        self.assertEqual(view_a_after["ws_material_rows"], [])
        self.assertEqual(len(self.materials_db), 2)
        view_a_after = self.ctrl.remove_exam(ws_a, "exam-stat-113")
        self.assertEqual(view_a_after["ws_exam_rows"], [])
        self.assertEqual(len(self.exams_db), 2)

    def test_03_workspace_ai_conversations_belong_to_course_and_enforce_material_allowlist(self):
        """測試 3: 在課程工作區提問與追問，AI 對話正確歸屬課程、隔離他課程對話、套用工作區教材白名單，刪除課程安全解綁對話"""
        ws_a = self.ctrl.create_course("統計學")["active_workspace_id"]
        ws_b = self.ctrl.create_course("Python 自學")["active_workspace_id"]
        self.ctrl.add_existing_material(ws_a, "mat-stat-1")
        self.ctrl.add_existing_material(ws_b, "mat-py-1")

        # 在課程 A 建立 AI 對話並追問
        v_ask_a = self.ctrl.ask_in_workspace(
            ws_a, "請解釋條件機率公式", mode="hybrid_tutor", start_new_conversation=True
        )
        self.assertIn('data-level="success"', v_ask_a["notice_html"])
        cid_a = v_ask_a["selected_conv_id"]
        self.assertIsNotNone(cid_a)
        self.assertEqual(len(v_ask_a["ws_conv_rows"]), 1)
        self.assertEqual(self.fake_qa.calls[-1]["allowed_material_ids"], ["mat-stat-1"])

        v_follow_a = self.ctrl.ask_in_workspace(
            ws_a, "那分母為什麼不能為 0？", mode="hybrid_tutor", selected_conv_id=cid_a, start_new_conversation=False
        )
        self.assertEqual(v_follow_a["selected_conv_id"], cid_a)
        self.assertEqual(len(v_follow_a["ws_conv_rows"]), 1)
        self.assertEqual(self.fake_qa.calls[-1]["allowed_material_ids"], ["mat-stat-1"])
        self.assertEqual(len(self.fake_qa.calls[-1]["history"]), 1)

        # 切換到課程 B：不可看到課程 A 的對話；在課程 B 提問只看得到 mat-py-1
        v_b = self.ctrl.build_page_view(selected_workspace_id=ws_b)
        self.assertEqual(v_b["ws_conv_rows"], [])

        v_ask_b = self.ctrl.ask_in_workspace(
            ws_b, "什麼是 list comprehension？", mode="hybrid_tutor", start_new_conversation=True
        )
        self.assertEqual(len(v_ask_b["ws_conv_rows"]), 1)
        self.assertEqual(self.fake_qa.calls[-1]["allowed_material_ids"], ["mat-py-1"])

        # 將既有全域對話歸入課程 B，再移回全域
        g_conv = self.conv_svc.create_conversation(title="原本的全域提問")["conversation"]
        gcid = g_conv["conversation_id"]
        v_moved = self.ctrl.move_global_conversation_in(ws_b, gcid)
        self.assertEqual(len(v_moved["ws_conv_rows"]), 2)
        v_detached = self.ctrl.detach_conversation_to_global(ws_b, gcid)
        self.assertEqual(len(v_detached["ws_conv_rows"]), 1)

        # 刪除課程 A：原歸屬對話安全移回全域清單，對話與訊息零遺失
        self.ctrl.confirm_delete_course(ws_a)
        loaded_a = self.conv_svc.get_conversation(cid_a)
        self.assertIsNotNone(loaded_a)
        self.assertIsNone(loaded_a["conversation"]["workspace_id"])
        self.assertEqual(len(loaded_a["messages"]), 4)

    def test_04_upload_material_and_exam_directly_into_workspace_and_legacy_bundle_compat(self):
        """測試 4: 在工作區快速上傳教材與考卷自動關聯，並驗證不含 exam_links 舊主檔向後相容與 prune_exam_links"""
        ws_id = self.ctrl.create_course("資料結構")["active_workspace_id"]

        # 快速上傳教材與考卷（不強迫填寫教師或學年度）
        dummy_mat = os.path.join(self.tmp_dir, "ch01_arrays.pdf")
        dummy_exam = os.path.join(self.tmp_dir, "ds_quiz1.pdf")
        with open(dummy_mat, "wb") as f:
            f.write(b"%PDF-1.4")
        with open(dummy_exam, "wb") as f:
            f.write(b"%PDF-1.4")

        v_mat = self.ctrl.upload_and_link_material(ws_id, dummy_mat, subject_override="", chapter="Ch1")
        self.assertIn('data-level="success"', v_mat["notice_html"])
        self.assertEqual([r[0] for r in v_mat["ws_material_rows"]], ["ch01_arrays.pdf"])
        self.assertEqual(self.materials_db[-1]["subject"], "資料結構")

        v_ex = self.ctrl.upload_and_link_exam(ws_id, [dummy_exam], subject_override="", teacher="", year="", exam_type="小考")
        self.assertIn('data-level="success"', v_ex["notice_html"])
        self.assertEqual([r[0] for r in v_ex["ws_exam_rows"]], ["ds_quiz1.pdf"])
        self.assertEqual(self.exams_db[-1]["subject"], "資料結構")

        # 驗證 prune_exam_links 清理失效考卷關聯
        new_eid = self.exams_db[-1]["id"]
        prune_res = self.ws_svc.prune_exam_links(new_eid)
        self.assertEqual(prune_res["pruned_count"], 1)
        self.assertEqual(self.ws_svc.resolve_allowed_exam_ids(ws_id), [])

        # 驗證舊版（無 exam_links 鍵）Workspace JSON 主檔完全向後相容
        legacy_wid = "ws-legacy-no-exam-links"
        legacy_ws = build_workspace({"workspace_id": legacy_wid, "name": "舊版資料夾"})
        legacy_bundle = {
            "schema_version": 1,
            "workspace": legacy_ws,
            "material_links": [],
        }
        self.assertTrue(validate_workspace_bundle(legacy_bundle)["valid"])
        legacy_path = os.path.join(self.ws_repo.items_dir, f"{legacy_wid}.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump(legacy_bundle, f, ensure_ascii=False)
        loaded = self.ws_repo.load_workspace(legacy_wid)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["exam_links"], [])

    def test_05_ui_render_and_full_app_build_without_breaking_existing_pages(self):
        """測試 5: render_courses_page() 與 app.build_app() 完整建構成功，不影響既有頁面"""
        import gradio as gr

        with gr.Blocks() as demo:
            nav = gr.Radio(choices=["首頁", "我的課程", "AI 學習助教", "個人化練習", "錯題管理"], value="我的課程")
            container = render_courses_page(
                app_blocks=demo,
                nav_radio=nav,
                page_name="我的課程",
                controller=self.ctrl,
            )
            self.assertIsNotNone(container)

        full_app = studyflow_app.build_app()
        self.assertIsNotNone(full_app)


if __name__ == "__main__":
    unittest.main()
