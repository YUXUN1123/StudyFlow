# test_study_note_service.py
"""StudyFlow AI 學習助教 Stage 1A：教材重點整理後端核心測試

全程使用 tempfile.TemporaryDirectory 隔離並阻斷外部網路（絕不觸碰正式 data/、絕不呼叫真實雲端 API），
完整驗證 12 項核心行為：
1. 筆記建立、查詢、編輯、軟刪除與敏感欄位／非法數值防護。
2. JSON 原子寫入、殘留暫存檔清理、損毀檔案備份與索引復原（且不誤刪權限錯誤主檔）。
3. Workspace 隔離與跨科目隔離（含 fail-closed）。
4. 多份教材整合整理並保留各自來源。
5. 長篇 PDF 分批整理、階層式彙整、真實非連續頁碼保留（非陣列索引）與頁碼／章節範圍過濾。
6. DOCX 標題／段落／表格來源引用（嚴格不虛構頁碼）。
7. 每個重點的來源追蹤與防幻覺閘門（虛構來源剔除且標示 unverified，絕不標示 cited）。
8. AI 部分批次失敗、階層彙整失敗與全部批次失敗（誠實標示與密鑰遮罩）。
9. 無 API Key 與無效平台設定之本地規則備援（明確標示本地規則整理）。
10. 使用者編輯後重新整理之版本保護（pending_refresh、確認套用與歷史版本還原）。
11. 刪除筆記絕不刪除或更動原始教材實體檔、中繼資料與解析內容。
12. 不同使用者（owner_user_id）與不同 Workspace 的筆記嚴格隔離、不可互相讀取或修改。
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from src.data.llm_client import LLMClient, LLMJsonParseError
from src.data.study_note_models import (
    build_source_ref,
    build_study_note_bundle,
    validate_study_note_bundle,
)
from src.data.study_note_repository import JsonStudyNoteRepository
from src.data.study_note_service import (
    StudyNoteNotFoundError,
    StudyNoteService,
    StudyNoteValidationError,
)
from src.data.taxonomy_repository import JsonTaxonomyRepository
from src.data.taxonomy_service import TaxonomyService
from src.data.workspace_repository import JsonWorkspaceRepository
from src.data.workspace_service import WorkspaceService


def _block_network(*args, **kwargs):
    raise AssertionError("Stage 1A 測試嚴禁發出任何真實網路或雲端 API 請求")


class TestStudyNoteStage1A(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="studyflow_stage1a_notes_")
        self.root = self._tmp.name
        self._net_patcher = patch("urllib.request.urlopen", side_effect=_block_network)
        self._net_patcher.start()

        self.ws_repo = JsonWorkspaceRepository(
            storage_dir=os.path.join(self.root, "workspaces"), auto_recover=False
        )
        self.ws_svc = WorkspaceService(repository=self.ws_repo)
        self.tax_repo = JsonTaxonomyRepository(
            storage_dir=os.path.join(self.root, "taxonomy"), auto_recover=False
        )
        self.tax_svc = TaxonomyService(
            repository=self.tax_repo, workspace_validator=self.ws_svc.is_active_workspace
        )
        self.note_repo = JsonStudyNoteRepository(
            storage_dir=os.path.join(self.root, "study_notes"), auto_recover=True
        )

        # 隔離假教材資料（不觸碰 data/uploads/）
        self.materials = [
            {
                "material_id": "mat-stat-pdf",
                "title": "機率與統計講義.pdf",
                "original_filename": "機率與統計講義.pdf",
                "file_type": "PDF",
                "subject": "統計學",
                "chapter": "第四章 條件機率",
                "page_count": 3,
                "section_count": 3,
                "parse_status": "已解析",
            },
            {
                "material_id": "mat-stat-docx",
                "title": "統計補充講義.docx",
                "original_filename": "統計補充講義.docx",
                "file_type": "DOCX",
                "subject": "統計學",
                "chapter": "第四章 條件機率",
                "page_count": None,
                "section_count": 4,
                "parse_status": "已解析",
            },
            {
                "material_id": "mat-db-pdf",
                "title": "資料庫正規化.pdf",
                "original_filename": "資料庫正規化.pdf",
                "file_type": "PDF",
                "subject": "資料庫",
                "chapter": "第五章 正規化",
                "page_count": 2,
                "section_count": 2,
                "parse_status": "已解析",
            },
        ]
        self.contents = {
            "mat-stat-pdf": {
                "file_type": "PDF",
                "page_count": 3,
                "pages": [
                    {
                        "page": 15,
                        "text": (
                            "條件機率基礎\n"
                            "條件機率：在事件 B 已發生的前提下，事件 A 發生的機率。\n"
                            "P(A|B) = P(A ∩ B) / P(B)，其中 P(B) > 0。\n"
                            "注意：P(A|B) 與 P(B|A) 不同，切勿混淆方向。"
                        ),
                        "char_count": 110,
                    },
                    {
                        "page": 18,
                        "text": (
                            "生活範例與獨立事件\n"
                            "例如抽撲克牌時已知抽到紅心，抽到 A 的條件機率為 1/13。\n"
                            "獨立事件：若 P(A|B) = P(A)，則事件 A 與事件 B 互相獨立。"
                        ),
                        "char_count": 90,
                    },
                ],
            },
            "mat-stat-docx": {
                "file_type": "DOCX",
                "paragraph_count": 3,
                "table_count": 1,
                "sections": [
                    {"type": "heading", "index": 1, "style": "Heading 1", "text": "貝氏定理補充"},
                    {
                        "type": "paragraph",
                        "index": 2,
                        "style": "Normal",
                        "text": "貝氏定理：利用先驗機率與似然度更新後驗機率。P(B|A) = P(A|B)P(B)/P(A)。",
                    },
                    {
                        "type": "table",
                        "index": 1,
                        "rows": [["名詞", "意義"], ["先驗機率", "觀察資料前的機率"], ["後驗機率", "觀察資料後的更新機率"]],
                        "text": "名詞 | 意義\n先驗機率 | 觀察資料前的機率\n後驗機率 | 觀察資料後的更新機率",
                    },
                    {
                        "type": "paragraph",
                        "index": 3,
                        "style": "Normal",
                        "text": "例如醫療篩檢陽性後計算真正患病機率，切勿忽略基礎盛行率。",
                    },
                ],
            },
            "mat-db-pdf": {
                "file_type": "PDF",
                "page_count": 2,
                "pages": [
                    {
                        "page": 7,
                        "text": "第一正規化 (1NF)\n第一正規化：每個欄位的值都必須是不可再分割的原子值。",
                        "char_count": 45,
                    },
                    {
                        "page": 9,
                        "text": "第二正規化 (2NF)\n第二正規化：消除非主鍵屬性對複合主鍵的部分函數相依。",
                        "char_count": 45,
                    },
                ],
            },
        }

        self.svc = StudyNoteService(
            repository=self.note_repo,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials),
            content_loader=lambda mid: self.contents.get(mid),
        )

    def tearDown(self) -> None:
        self._net_patcher.stop()
        self._tmp.cleanup()

    def _clean_ai_env(self):
        return patch.dict(
            os.environ,
            {
                "STUDYFLOW_PLATFORM_PROVIDER": "",
                "STUDYFLOW_PLATFORM_MODEL": "",
                "OPENAI_API_KEY": "",
                "GEMINI_API_KEY": "",
                "GOOGLE_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
            },
            clear=False,
        )

    # 1. 筆記建立、查詢、編輯、刪除與安全模型驗證
    def test_01_note_crud_lifecycle_and_sensitive_field_stripping(self):
        with self._clean_ai_env():
            created = self.svc.generate_and_save_note(
                subject="統計學",
                material_ids=["mat-stat-pdf"],
                title="條件機率自訂標題",
            )
        nid = created["note_id"]
        bundle = created["bundle"]
        note = bundle["note"]

        # 驗證必要欄位齊全並持久化至磁碟
        self.assertEqual(note["note_id"], nid)
        self.assertEqual(note["title"], "條件機率自訂標題")
        self.assertEqual(note["subject_name"], "統計學")
        self.assertEqual(note["material_ids"], ["mat-stat-pdf"])
        self.assertEqual(note["current_version"], 1)
        self.assertTrue(os.path.isfile(os.path.join(self.note_repo.notes_dir, f"{nid}.json")))

        # 查詢單筆與列表
        loaded = self.svc.get_note(nid)
        self.assertEqual(loaded["note"]["note_id"], nid)
        listed = self.svc.list_notes(subject_name="統計學")
        self.assertEqual([e["note_id"] for e in listed], [nid])

        # 編輯筆記（保留原 AI/本地內容並獨立儲存 user_edited_content + 版本歷程）
        edited = self.svc.edit_note(
            nid,
            title="條件機率期中精修筆記",
            edited_markdown="# 條件機率期中精修筆記\n- 我自己補充的重點",
            edit_note="補充老師口頭強調考點",
        )
        self.assertEqual(edited["version"], 2)
        self.assertTrue(edited["bundle"]["note"]["is_user_edited"])
        self.assertEqual(
            edited["bundle"]["user_edited_content"]["markdown"],
            "# 條件機率期中精修筆記\n- 我自己補充的重點",
        )
        self.assertEqual(len(edited["bundle"]["version_history"]), 2)
        self.assertEqual(edited["bundle"]["version_history"][1]["change_type"], "user_edit")

        # 軟刪除筆記 -> 不再出現在預設查詢中
        del_res = self.svc.delete_note(nid)
        self.assertTrue(del_res["deleted"])
        self.assertEqual(self.svc.list_notes(subject_name="統計學"), [])
        with self.assertRaises(StudyNoteNotFoundError):
            self.svc.get_note(nid)

        # 驗證敏感欄位清除與非法數值拒絕
        dirty_bundle = build_study_note_bundle(
            {
                "note_id": "note-safe-check",
                "title": "安全測試",
                "api_key": "sk-secret-123456",
                "personalKey": "AIzaSecret999999",
                "material_ids": ["m1"],
            },
            structured_content={"full_text": "不應保存全文"},
        )
        raw_str = json.dumps(dirty_bundle, ensure_ascii=False)
        self.assertNotIn("sk-secret-123456", raw_str)
        self.assertNotIn("AIzaSecret999999", raw_str)
        self.assertNotIn("full_text", raw_str)
        self.assertTrue(validate_study_note_bundle(dirty_bundle)["valid"])

        with self.assertRaises(ValueError):
            build_study_note_bundle({"note_id": "note-bad-nan", "current_version": True})
        with self.assertRaises(ValueError):
            build_study_note_bundle({"note_id": "note-bad-float", "extra": float("nan")})

    # 2. JSON 原子寫入與損毀復原
    def test_02_repository_atomic_write_corrupt_backup_and_index_recovery(self):
        with self._clean_ai_env():
            n1 = self.svc.generate_and_save_note(subject="統計學", material_ids=["mat-stat-pdf"])["note_id"]
            n2 = self.svc.generate_and_save_note(subject="資料庫", material_ids=["mat-db-pdf"])["note_id"]

        # 確認原子寫入不留 .tmp. 暫存檔
        for d in (self.note_repo.storage_dir, self.note_repo.notes_dir):
            self.assertFalse(any(".tmp." in fn for fn in os.listdir(d)))

        # 模擬故障：殘留暫存檔 + 損毀筆記主檔 + 損毀 index.json
        stale_tmp = os.path.join(self.note_repo.notes_dir, ".note-x.json.tmp.999.abcdef")
        with open(stale_tmp, "w", encoding="utf-8") as f:
            f.write("partial write")
        corrupt_note = os.path.join(self.note_repo.notes_dir, "note-broken.json")
        with open(corrupt_note, "w", encoding="utf-8") as f:
            f.write("{not valid json")
        with open(self.note_repo.index_file, "w", encoding="utf-8") as f:
            f.write("{corrupt index")

        report = self.note_repo.verify_and_recover_index()
        self.assertTrue(report["repaired"])
        self.assertFalse(os.path.exists(stale_tmp))
        self.assertFalse(os.path.exists(corrupt_note))
        self.assertGreaterEqual(len(report["corrupt_files"]), 2)
        self.assertEqual(report["indexed_count"], 2)

        # 確認原有兩筆健康筆記完好無損，且測試孤兒檔與幽靈索引復原
        entries = self.note_repo.list_index_entries()
        self.assertEqual({e["note_id"] for e in entries}, {n1, n2})

        # 植入幽靈索引項目並移除 n1（孤兒），再次復原
        with open(self.note_repo.index_file, "r", encoding="utf-8") as f:
            idx_doc = json.load(f)
        idx_doc["notes"].pop(n1, None)
        idx_doc["notes"]["note-ghost"] = {"note_id": "note-ghost", "status": "active", "updated_at": ""}
        with open(self.note_repo.index_file, "w", encoding="utf-8") as f:
            json.dump(idx_doc, f)

        report2 = self.note_repo.verify_and_recover_index()
        self.assertIn(n1, report2["orphan_ids"])
        self.assertIn("note-ghost", report2["ghost_ids"])
        self.assertEqual({e["note_id"] for e in self.note_repo.list_index_entries()}, {n1, n2})

    # 3. Workspace 隔離與跨科目隔離
    def test_03_workspace_and_cross_subject_isolation(self):
        ws_a = self.ws_svc.create_workspace("資料夾 A")["workspace"]["workspace_id"]
        ws_b = self.ws_svc.create_workspace("資料夾 B")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_a, "mat-stat-pdf")
        self.ws_svc.add_material_to_workspace(ws_b, "mat-db-pdf")

        with self._clean_ai_env():
            # 1) ws_a 不可整理 ws_b 的教材
            with self.assertRaises(StudyNoteValidationError):
                self.svc.generate_and_save_note(workspace_id=ws_a, material_ids=["mat-db-pdf"])

            # 2) 全域模式不可混用不同科目教材
            with self.assertRaises(StudyNoteValidationError):
                self.svc.generate_and_save_note(material_ids=["mat-stat-pdf", "mat-db-pdf"])

            # 3) ws_a 正常建立筆記
            res_a = self.svc.generate_and_save_note(workspace_id=ws_a, material_ids=["mat-stat-pdf"])
            nid_a = res_a["note_id"]

            # 4) 跨 Workspace 與全域皆不可讀取、編輯或刪除 ws_a 的筆記
            with self.assertRaises(StudyNoteNotFoundError):
                self.svc.get_note(nid_a, workspace_id=ws_b)
            with self.assertRaises(StudyNoteNotFoundError):
                self.svc.get_note(nid_a, workspace_id=None)
            with self.assertRaises(StudyNoteNotFoundError):
                self.svc.edit_note(nid_a, title="越權修改", workspace_id=ws_b)
            with self.assertRaises(StudyNoteNotFoundError):
                self.svc.delete_note(nid_a, workspace_id=ws_b)

            # 5) list_notes 嚴格隔離
            self.assertEqual([e["note_id"] for e in self.svc.list_notes(workspace_id=ws_a)], [nid_a])
            self.assertEqual(self.svc.list_notes(workspace_id=ws_b), [])
            self.assertEqual(self.svc.list_notes(global_only=True), [])

            # 6) 沒有 WorkspaceService 時指定 workspace_id 必須 fail-closed
            svc_no_ws = StudyNoteService(
                repository=self.note_repo,
                workspace_service=None,
                materials_loader=lambda: list(self.materials),
                content_loader=lambda mid: self.contents.get(mid),
            )
            with self.assertRaises(StudyNoteValidationError):
                svc_no_ws.generate_and_save_note(workspace_id=ws_a, material_ids=["mat-stat-pdf"])

    # 4. 多份教材整理
    def test_04_multi_material_summarization_preserves_each_source(self):
        with self._clean_ai_env():
            res = self.svc.generate_and_save_note(
                subject="統計學",
                material_ids=["mat-stat-pdf", "mat-stat-docx"],
            )
        bundle = res["bundle"]
        note = bundle["note"]
        sc = bundle["structured_content"]

        self.assertEqual(note["scope_type"], "multi_material")
        self.assertEqual(set(note["material_ids"]), {"mat-stat-pdf", "mat-stat-docx"})
        self.assertEqual(len(sc["material_info"]), 2)

        cited_mids = {s["material_id"] for s in sc["source_citations"]}
        self.assertEqual(cited_mids, {"mat-stat-pdf", "mat-stat-docx"})
        # PDF 保留真實頁碼 15 / 18，DOCX 保留段落／表格索引且 page=None
        pdf_pages = {s["page"] for s in sc["source_citations"] if s["file_type"] == "pdf"}
        self.assertEqual(pdf_pages, {15, 18})
        docx_refs = [s for s in sc["source_citations"] if s["file_type"] == "docx"]
        self.assertTrue(docx_refs)
        self.assertTrue(all(s["page"] is None for s in docx_refs))

    # 5. 長篇 PDF 分批整理、階層式彙整與非連續真實頁碼
    def test_05_long_pdf_batching_hierarchical_synthesis_and_real_page_numbers(self):
        # 構造 12 頁長篇 PDF，真實頁碼故意從 10 起跳且跳號（10, 12, 14, ..., 32），確保不誤用陣列索引 1..12
        long_pages = []
        for idx in range(12):
            real_page = 10 + idx * 2
            long_pages.append({
                "page": real_page,
                "text": (
                    f"第 {idx + 1} 節 主題_{real_page}\n"
                    f"概念_{real_page}：這是出現在真實第 {real_page} 頁的核心定義與公式說明。"
                    + ("補充說明文字內容。" * 18)
                ),
                "char_count": 220,
            })
        self.materials.append({
            "material_id": "mat-long-pdf",
            "title": "長篇演算法講義.pdf",
            "original_filename": "長篇演算法講義.pdf",
            "file_type": "PDF",
            "subject": "演算法",
            "chapter": "全書總整理",
            "page_count": 32,
            "section_count": 12,
            "parse_status": "已解析",
        })
        self.contents["mat-long-pdf"] = {
            "file_type": "PDF",
            "page_count": 32,
            "pages": long_pages,
        }

        small_batch_svc = StudyNoteService(
            repository=self.note_repo,
            workspace_service=self.ws_svc,
            taxonomy_service=self.tax_svc,
            materials_loader=lambda: list(self.materials),
            content_loader=lambda mid: self.contents.get(mid),
            batch_char_limit=700,
            max_units_per_batch=3,
            synthesis_group_size=3,
        )

        recorded_prompts = []

        def _fake_generate_json(prompt, **kwargs):
            recorded_prompts.append(prompt)
            if "<MATERIAL_BATCH>" in prompt:
                # 抓出本批全部真實 UNIT 代號，每批產出一筆涵蓋首尾單元的重點
                import re as _re
                uids = _re.findall(r"\[UNIT (U\d+)\b", prompt)
                return {
                    "chapter_outline": [{"heading": f"批次大綱 {uids[0]}-{uids[-1]}", "summary": "本批摘要", "source_unit_ids": [uids[0]]}],
                    "section_highlights": [
                        {
                            "section_title": f"段落 {uids[0]}～{uids[-1]}",
                            "points": [
                                {"text": f"重點來自 {uids[0]}", "source_unit_ids": [uids[0]]},
                                {"text": f"重點來自 {uids[-1]}", "source_unit_ids": [uids[-1]]},
                            ],
                        }
                    ],
                    "core_concepts": [{"term": f"概念_{uids[-1]}", "definition": "定義內容", "source_unit_ids": [uids[-1]]}],
                    "important_formulas": [],
                    "examples_and_applications": [],
                    "common_misconceptions": [],
                }
            # Reduce 階層式彙整呼叫：忠實合併來源
            import re as _re
            all_uids = list(dict.fromkeys(_re.findall(r'"(U\d+)"', prompt)))
            return {
                "chapter_outline": [{"heading": f"彙整大綱 ({all_uids[0]}..{all_uids[-1]})", "summary": "跨批統整", "source_unit_ids": [all_uids[0], all_uids[-1]]}],
                "section_highlights": [
                    {
                        "section_title": "全書彙整重點",
                        "points": [
                            {"text": f"涵蓋開頭 {all_uids[0]}", "source_unit_ids": [all_uids[0]]},
                            {"text": f"涵蓋結尾 {all_uids[-1]}", "source_unit_ids": [all_uids[-1]]},
                        ],
                    }
                ],
                "core_concepts": [{"term": "全書核心", "definition": "已涵蓋最後一頁", "source_unit_ids": [all_uids[-1]]}],
                "important_formulas": [],
                "examples_and_applications": [],
                "common_misconceptions": [],
            }

        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": "AIzaFakeKeyForUnitTestOnly12345"},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_fake_generate_json):
            res = small_batch_svc.generate_and_save_note(
                subject="演算法",
                material_ids=["mat-long-pdf"],
            )

        note = res["bundle"]["note"]
        sc = res["bundle"]["structured_content"]

        # 12 頁且每批最多 3 單元 -> 至少 4 個 Map 批次 + 中繼/最終 Reduce 階層彙整
        self.assertEqual(note["generation_mode"], "cloud_ai")
        self.assertEqual(note["generation_status"], "completed")
        self.assertGreaterEqual(note["ai_info"]["batch_count"], 4)
        self.assertEqual(note["ai_info"]["successful_batches"], note["ai_info"]["batch_count"])
        self.assertEqual(note["ai_info"]["failed_batches"], 0)
        self.assertTrue(note["ai_info"]["synthesis_used_cloud_ai"])
        # 確認確實有超過 1 層 Reduce（4 批 > synthesis_group_size=3 -> 中繼層 + 最終層）
        synth_calls = [p for p in recorded_prompts if "<BATCH_SUMMARIES>" in p]
        self.assertGreaterEqual(len(synth_calls), 2)

        # 確認保留了真實開頭頁碼 10 與結尾頁碼 32（非陣列索引 1 或 12）
        cited_pages = {s["page"] for s in sc["source_citations"]}
        self.assertIn(10, cited_pages)
        self.assertIn(32, cited_pages)
        self.assertNotIn(1, cited_pages)

        # 測試 page_range 過濾（僅整理真實第 20～24 頁：20, 22, 24）
        with self._clean_ai_env():
            pr_res = small_batch_svc.generate_and_save_note(
                subject="演算法",
                material_ids=["mat-long-pdf"],
                page_range=(20, 24),
            )
        pr_pages = {s["page"] for s in pr_res["bundle"]["structured_content"]["source_citations"]}
        self.assertEqual(pr_pages, {20, 22, 24})

    # 6. DOCX 段落與表格來源引用（絕不虛構頁碼）
    def test_06_docx_paragraph_heading_table_citations_never_fabricate_page(self):
        with self._clean_ai_env():
            res = self.svc.generate_and_save_note(
                subject="統計學",
                material_ids=["mat-stat-docx"],
            )
        sc = res["bundle"]["structured_content"]
        citations = sc["source_citations"]
        self.assertTrue(citations)

        sec_types = {c["section_type"] for c in citations}
        self.assertIn("heading", sec_types)
        self.assertIn("paragraph", sec_types)
        self.assertIn("table", sec_types)

        for c in citations:
            self.assertEqual(c["file_type"], "docx")
            self.assertIsNone(c["page"])
            self.assertIsInstance(c["section_index"], int)
            self.assertNotIn("第 ", c["location_label"])  # 不得出現「第 X 頁」

        # 確認表格來源標籤格式正確
        table_refs = [c for c in citations if c["section_type"] == "table"]
        self.assertEqual(table_refs[0]["location_label"], "表格 #1")

        # 確認資料模型硬性拒絕為 DOCX 設定 page
        with self.assertRaises(ValueError):
            build_source_ref({
                "material_id": "mat-stat-docx",
                "material_title": "統計補充講義.docx",
                "file_type": "docx",
                "page": 3,
                "section_type": "paragraph",
                "section_index": 2,
                "verified": True,
            })

    # 7. 每個重點的來源追蹤與防幻覺閘門
    def test_07_per_point_source_tracking_and_unverified_citation_guard(self):
        def _hallucinating_llm(prompt, **kwargs):
            return {
                "chapter_outline": [
                    {"heading": "條件機率", "summary": "真實大綱", "source_unit_ids": ["U1"]},
                    {"heading": "虛構章節", "summary": "模型亂填不存在單元", "source_unit_ids": ["U999"]},
                ],
                "section_highlights": [
                    {
                        "section_title": "核心條目",
                        "points": [
                            {"text": "條件機率定義", "source_unit_ids": ["U1"]},
                            {"text": "混入假單元的重點", "source_unit_ids": ["U2", "U777"]},
                            {"text": "無來源佐證之推論", "source_unit_ids": ["U888"]},
                        ],
                    }
                ],
                "core_concepts": [
                    {"term": "無來源概念", "definition": "沒有對應單元", "source_unit_ids": []},
                ],
                "important_formulas": [
                    {"formula": "P(A|B)=P(A∩B)/P(B)", "symbol_notes": "P(B)>0", "applicability": "條件事件非零", "source_unit_ids": ["U1"]},
                ],
                "examples_and_applications": [],
                "common_misconceptions": [],
            }

        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": "AIzaFakeKeyForUnitTestOnly12345"},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_hallucinating_llm):
            res = self.svc.generate_and_save_note(
                subject="統計學",
                material_ids=["mat-stat-pdf"],
            )

        sc = res["bundle"]["structured_content"]
        # 1) 驗證真實大綱 cited，虛構大綱強制 unverified 且 sources 為空
        outline_real, outline_fake = sc["chapter_outline"]
        self.assertEqual(outline_real["citation_status"], "cited")
        self.assertEqual(outline_real["sources"][0]["page"], 15)
        self.assertEqual(outline_fake["citation_status"], "unverified")
        self.assertEqual(outline_fake["sources"], [])

        # 2) 驗證每個重點獨立追蹤來源：U1 -> p.15、U2+U777 -> 僅保留 p.18、U888 -> unverified
        pts = sc["section_highlights"][0]["points"]
        self.assertEqual(pts[0]["citation_status"], "cited")
        self.assertEqual([s["page"] for s in pts[0]["sources"]], [15])
        self.assertEqual(pts[1]["citation_status"], "cited")
        self.assertEqual([s["page"] for s in pts[1]["sources"]], [18])
        self.assertEqual(pts[2]["citation_status"], "unverified")
        self.assertEqual(pts[2]["sources"], [])

        # 3) 空來源概念強制為 unverified，絕不得標為 cited
        self.assertEqual(sc["core_concepts"][0]["citation_status"], "unverified")
        self.assertGreaterEqual(sc["unverified_items_count"], 3)

    # 8. AI 批次失敗、部分失敗與階層彙整失敗
    def test_08_partial_batch_failure_synthesis_failure_and_full_failure(self):
        # 建立 3 批素材（每批 1 頁）
        self.contents["mat-3p"] = {
            "file_type": "PDF",
            "page_count": 3,
            "pages": [
                {"page": 1, "text": "第一章\n概念A：第一頁核心定義。", "char_count": 20},
                {"page": 2, "text": "第二章\n概念B：第二頁核心定義。", "char_count": 20},
                {"page": 3, "text": "第三章\n概念C：第三頁核心定義。", "char_count": 20},
            ],
        }
        self.materials.append({
            "material_id": "mat-3p",
            "title": "三頁講義.pdf",
            "original_filename": "三頁講義.pdf",
            "file_type": "PDF",
            "subject": "測試科目",
            "chapter": "",
            "page_count": 3,
            "section_count": 3,
            "parse_status": "已解析",
        })
        svc_1u = StudyNoteService(
            repository=self.note_repo,
            workspace_service=self.ws_svc,
            materials_loader=lambda: list(self.materials),
            content_loader=lambda mid: self.contents.get(mid),
            max_units_per_batch=1,
        )

        # Case A：第 2 批逾時（且例外夾帶敏感金鑰）-> 必須標示 partial_completed 且遮罩金鑰
        call_counter = {"n": 0}
        secret_key = "AIzaSuperSecretTestKey987654321"

        def _partial_fail_llm(prompt, **kwargs):
            call_counter["n"] += 1
            if "<MATERIAL_BATCH>" in prompt and "批次：第 2 / 3 批" in prompt:
                raise RuntimeError(f"timeout calling https://example.com?key={secret_key}")
            import re as _re
            uids = _re.findall(r"(?:\[UNIT |\"|\b)(U\d+)", prompt)
            uid = uids[0] if uids else "U1"
            return {
                "chapter_outline": [{"heading": f"大綱_{call_counter['n']}", "summary": "摘要", "source_unit_ids": [uid]}],
                "section_highlights": [{"section_title": f"重點_{call_counter['n']}", "points": [{"text": "條目", "source_unit_ids": [uid]}]}],
                "core_concepts": [],
                "important_formulas": [],
                "examples_and_applications": [],
                "common_misconceptions": [],
            }

        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": secret_key},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_partial_fail_llm):
            res_partial = svc_1u.generate_and_save_note(subject="測試科目", material_ids=["mat-3p"])

        n_part = res_partial["bundle"]["note"]
        self.assertEqual(n_part["generation_mode"], "cloud_ai_partial")
        self.assertEqual(n_part["generation_status"], "partial_completed")
        self.assertEqual(n_part["ai_info"]["successful_batches"], 2)
        self.assertEqual(n_part["ai_info"]["failed_batches"], 1)
        self.assertEqual(n_part["ai_info"]["failed_batch_details"][0]["batch_index"], 2)
        self.assertIn("部分完成", n_part["generation_notice"])
        # 嚴格確認筆記與錯誤訊息絕不洩漏金鑰
        dumped_partial = json.dumps(res_partial["bundle"], ensure_ascii=False)
        self.assertNotIn(secret_key, dumped_partial)

        # Case B：Map 全部成功，但階層彙整失敗 -> 保留各批內容且誠實標示 cloud_ai_partial
        def _synth_fail_llm(prompt, **kwargs):
            if "<BATCH_SUMMARIES>" in prompt:
                raise LLMJsonParseError("無法解析彙整 JSON")
            import re as _re
            uids = _re.findall(r"\[UNIT (U\d+)\b", prompt)
            return {
                "chapter_outline": [{"heading": f"批次_{uids[0]}", "summary": "s", "source_unit_ids": [uids[0]]}],
                "section_highlights": [{"section_title": f"段落_{uids[0]}", "points": [{"text": f"重點_{uids[0]}", "source_unit_ids": [uids[0]]}]}],
                "core_concepts": [],
                "important_formulas": [],
                "examples_and_applications": [],
                "common_misconceptions": [],
            }

        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": secret_key},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=_synth_fail_llm):
            res_syn_fail = svc_1u.generate_and_save_note(subject="測試科目", material_ids=["mat-3p"])

        n_sf = res_syn_fail["bundle"]["note"]
        self.assertEqual(n_sf["generation_mode"], "cloud_ai_partial")
        self.assertEqual(n_sf["generation_status"], "partial_completed")
        self.assertFalse(n_sf["ai_info"]["synthesis_used_cloud_ai"])
        self.assertIsNotNone(n_sf["ai_info"]["synthesis_error"])
        # 3 批內容皆完整保留未被丟棄
        self.assertEqual(len(res_syn_fail["bundle"]["structured_content"]["section_highlights"]), 3)

        # Case C：全部批次失敗 -> 降級為 local_rule_fallback / local_fallback_api_error
        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "gemini", "GEMINI_API_KEY": secret_key},
            clear=False,
        ), patch.object(LLMClient, "generate_json", side_effect=RuntimeError("HTTP 503")):
            res_all_fail = svc_1u.generate_and_save_note(subject="測試科目", material_ids=["mat-3p"])

        n_af = res_all_fail["bundle"]["note"]
        self.assertEqual(n_af["generation_mode"], "local_rule_fallback")
        self.assertEqual(n_af["generation_status"], "local_fallback_api_error")
        self.assertFalse(n_af["ai_info"]["used_cloud_ai"])
        self.assertIn("本地規則整理", n_af["generation_notice"])

    # 9. 無 API 時與無效平台設定的本地備援
    def test_09_no_api_key_and_invalid_platform_config_local_fallback(self):
        with self._clean_ai_env(), patch.object(LLMClient, "generate_json") as mock_llm:
            res = self.svc.generate_and_save_note(subject="統計學", material_ids=["mat-stat-pdf"])
            mock_llm.assert_not_called()

        note = res["bundle"]["note"]
        sc = res["bundle"]["structured_content"]
        self.assertEqual(note["generation_mode"], "local_rule_fallback")
        self.assertEqual(note["generation_status"], "local_fallback_no_key")
        self.assertFalse(note["ai_info"]["used_cloud_ai"])
        self.assertIn("本地規則整理", note["generation_notice"])
        self.assertIn("非雲端 AI", note["generation_notice"])
        # 本地規則仍能正確抽取結構化內容與真實來源頁碼
        self.assertTrue(sc["chapter_outline"])
        self.assertTrue(sc["section_highlights"])
        self.assertTrue(sc["core_concepts"])
        self.assertTrue(sc["important_formulas"])
        self.assertTrue(sc["examples_and_applications"])
        self.assertTrue(sc["common_misconceptions"])
        self.assertEqual({s["page"] for s in sc["source_citations"]}, {15, 18})

        # 無效 STUDYFLOW_PLATFORM_PROVIDER -> fail-closed 零雲端呼叫
        with patch.dict(
            os.environ,
            {"STUDYFLOW_PLATFORM_PROVIDER": "invalid_xyz", "OPENAI_API_KEY": "sk-test-123456"},
            clear=False,
        ), patch.object(LLMClient, "generate_json") as mock_llm_bad:
            res_bad = self.svc.generate_and_save_note(subject="統計學", material_ids=["mat-stat-pdf"])
            mock_llm_bad.assert_not_called()
        self.assertEqual(res_bad["bundle"]["note"]["generation_status"], "local_fallback_config_error")
        self.assertIn("本地規則整理", res_bad["bundle"]["note"]["generation_notice"])

    # 10. 使用者編輯後重新整理的版本保護與歷史還原
    def test_10_user_edit_refresh_version_protection_and_restore(self):
        with self._clean_ai_env():
            nid = self.svc.generate_and_save_note(subject="統計學", material_ids=["mat-stat-pdf"])["note_id"]

            # 使用者編輯 -> v2
            self.svc.edit_note(
                nid,
                title="我的手寫重點",
                edited_markdown="# 我的手寫重點\n- 必考：P(A|B) 分母不可為 0",
                edit_note="加入期末考重點標註",
            )

            # 預設 refresh_note(overwrite_user_edits=False) 絕不可無聲覆蓋使用者編輯
            ref_safe = self.svc.refresh_note(nid)
            self.assertFalse(ref_safe["applied_immediately"])
            self.assertTrue(ref_safe["preserved_user_edits"])
            self.assertTrue(ref_safe["requires_confirmation"])
            self.assertEqual(ref_safe["version"], 2)

            b_after_safe = self.svc.get_note(nid)
            self.assertTrue(b_after_safe["note"]["is_user_edited"])
            self.assertTrue(b_after_safe["note"]["has_pending_refresh"])
            self.assertIsNotNone(b_after_safe["pending_refresh"])
            self.assertEqual(
                b_after_safe["user_edited_content"]["markdown"],
                "# 我的手寫重點\n- 必考：P(A|B) 分母不可為 0",
            )

            # 使用者確認套用待更新版本 -> v3，同時 v2 使用者編輯版本完整保留於 version_history
            applied = self.svc.apply_pending_refresh(nid)
            self.assertEqual(applied["version"], 3)
            self.assertFalse(applied["bundle"]["note"]["has_pending_refresh"])
            v2_snap = next(h for h in applied["bundle"]["version_history"] if h["version"] == 2)
            self.assertEqual(
                v2_snap["user_edited_content"]["markdown"],
                "# 我的手寫重點\n- 必考：P(A|B) 分母不可為 0",
            )

            # 使用者可隨時從版本歷程還原 v2 編輯內容 -> v4
            restored = self.svc.restore_version(nid, 2)
            self.assertEqual(restored["version"], 4)
            self.assertTrue(restored["bundle"]["note"]["is_user_edited"])
            self.assertEqual(
                restored["bundle"]["user_edited_content"]["markdown"],
                "# 我的手寫重點\n- 必考：P(A|B) 分母不可為 0",
            )

    # 11. 原始教材不受筆記刪除影響
    def test_11_deleting_note_never_deletes_or_mutates_original_material(self):
        # 建立隔離的實體教材檔、metadata 與 content JSON
        mat_dir = os.path.join(self.root, "fake_materials")
        os.makedirs(mat_dir, exist_ok=True)
        phys_file = os.path.join(mat_dir, "orig.pdf")
        with open(phys_file, "wb") as f:
            f.write(b"%PDF-1.4 dummy material bytes")
        meta_file = os.path.join(mat_dir, "meta.json")
        content_file = os.path.join(mat_dir, "content.json")

        orig_meta = [{
            "material_id": "mat-orig-1",
            "title": "原始講義.pdf",
            "original_filename": "原始講義.pdf",
            "file_path": phys_file,
            "file_type": "PDF",
            "subject": "統計學",
            "chapter": "第一章",
            "page_count": 1,
            "section_count": 1,
            "parse_status": "已解析",
        }]
        orig_content = {
            "mat-orig-1": {
                "file_type": "PDF",
                "page_count": 1,
                "pages": [{"page": 1, "text": "第一章\n樣本空間：所有可能結果的集合。", "char_count": 22}],
            }
        }
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(orig_meta, f, ensure_ascii=False)
        with open(content_file, "w", encoding="utf-8") as f:
            json.dump(orig_content, f, ensure_ascii=False)

        def _load_meta():
            with open(meta_file, "r", encoding="utf-8") as mf:
                return json.load(mf)

        def _load_content(mid):
            with open(content_file, "r", encoding="utf-8") as cf:
                return json.load(cf).get(mid)

        svc_iso = StudyNoteService(
            repository=self.note_repo,
            materials_loader=_load_meta,
            content_loader=_load_content,
        )
        with self._clean_ai_env():
            nid = svc_iso.generate_and_save_note(subject="統計學", material_ids=["mat-orig-1"])["note_id"]
            svc_iso.delete_note(nid)

        # 實體檔、中繼資料與解析內容皆 100% 完好未動
        self.assertTrue(os.path.isfile(phys_file))
        with open(phys_file, "rb") as f:
            self.assertEqual(f.read(), b"%PDF-1.4 dummy material bytes")
        with open(meta_file, "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f), orig_meta)
        with open(content_file, "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f), orig_content)

    # 12. 不同使用者與不同 Workspace 筆記嚴格隔離
    def test_12_multi_user_and_workspace_note_access_isolation(self):
        ws_alice = self.ws_svc.create_workspace("Alice 課程")["workspace"]["workspace_id"]
        self.ws_svc.add_material_to_workspace(ws_alice, "mat-stat-pdf")

        with self._clean_ai_env():
            n_alice_global = self.svc.generate_and_save_note(
                owner_user_id="user-alice",
                subject="統計學",
                material_ids=["mat-stat-pdf"],
            )["note_id"]
            n_bob_global = self.svc.generate_and_save_note(
                owner_user_id="user-bob",
                subject="統計學",
                material_ids=["mat-stat-pdf"],
            )["note_id"]
            n_alice_ws = self.svc.generate_and_save_note(
                owner_user_id="user-alice",
                workspace_id=ws_alice,
                material_ids=["mat-stat-pdf"],
            )["note_id"]

            # 列表查詢嚴格按 owner_user_id 與 workspace_id 隔離
            self.assertEqual(
                [e["note_id"] for e in self.svc.list_notes(owner_user_id="user-alice")],
                [n_alice_global],
            )
            self.assertEqual(
                [e["note_id"] for e in self.svc.list_notes(owner_user_id="user-bob")],
                [n_bob_global],
            )
            self.assertEqual(
                [e["note_id"] for e in self.svc.list_notes(owner_user_id="user-alice", workspace_id=ws_alice)],
                [n_alice_ws],
            )
            self.assertEqual(
                self.svc.list_notes(owner_user_id="user-bob", workspace_id=ws_alice),
                [],
            )

            # Bob 不可讀取、編輯、重新整理或刪除 Alice 的任何筆記
            for target_nid, ws_arg in [(n_alice_global, None), (n_alice_ws, ws_alice)]:
                with self.assertRaises(StudyNoteNotFoundError):
                    self.svc.get_note(target_nid, workspace_id=ws_arg, owner_user_id="user-bob")
                with self.assertRaises(StudyNoteNotFoundError):
                    self.svc.edit_note(target_nid, title="越權", workspace_id=ws_arg, owner_user_id="user-bob")
                with self.assertRaises(StudyNoteNotFoundError):
                    self.svc.refresh_note(target_nid, workspace_id=ws_arg, owner_user_id="user-bob")
                with self.assertRaises(StudyNoteNotFoundError):
                    self.svc.delete_note(target_nid, workspace_id=ws_arg, owner_user_id="user-bob")

            # 未帶 owner_user_id 亦不可讀取屬於特定使用者的筆記
            with self.assertRaises(StudyNoteNotFoundError):
                self.svc.get_note(n_alice_global, owner_user_id=None)

            # 指定章節整理（DOCX 章節過濾）
            s_stat = self.tax_svc.create_subject("統計學", taxonomy_depth="chapter")["subject"]
            ch_bayes = self.tax_svc.create_chapter(s_stat["subject_id"], "貝氏定理補充")["chapter"]
            ch_res = self.svc.generate_and_save_note(
                owner_user_id="user-alice",
                subject_id=s_stat["subject_id"],
                chapter_id=ch_bayes["chapter_id"],
                material_ids=["mat-stat-docx"],
            )
            self.assertEqual(ch_res["bundle"]["note"]["scope_type"], "chapter")
            self.assertEqual(ch_res["bundle"]["note"]["chapter_id"], ch_bayes["chapter_id"])
            self.assertEqual(ch_res["bundle"]["note"]["subject_id"], s_stat["subject_id"])

    # 13. 權限 I/O 錯誤不誤判損毀 + 單頁超長內容切分保留真實頁碼
    def test_13_permission_error_preserves_note_and_oversized_single_page_splits(self):
        with self._clean_ai_env():
            nid = self.svc.generate_and_save_note(subject="統計學", material_ids=["mat-stat-pdf"])["note_id"]

        target_path = self.note_repo._note_path(nid)
        orig_read = self.note_repo._read_raw_json

        def _deny_target(path):
            if os.path.abspath(path) == os.path.abspath(target_path):
                raise PermissionError("access denied")
            return orig_read(path)

        with patch.object(self.note_repo, "_read_raw_json", side_effect=_deny_target):
            rep = self.note_repo.verify_and_recover_index()
        self.assertTrue(rep["io_errors"])
        self.assertEqual(rep["corrupt_files"], [])
        self.assertTrue(os.path.exists(target_path))  # 絕不被誤判損毀而搬走

        # 單頁超長內容（> batch_char_limit）切分為多單元且全部保留真實頁碼 42
        huge_text = "超長單頁標題\n" + ("重要觀念說明與推導內容，確保每個片段都能完整保留於整理結果。\n" * 60)
        self.materials.append({
            "material_id": "mat-huge-page",
            "title": "超長單頁講義.pdf",
            "original_filename": "超長單頁講義.pdf",
            "file_type": "PDF",
            "subject": "微積分",
            "chapter": "第一章",
            "page_count": 50,
            "section_count": 1,
            "parse_status": "已解析",
        })
        self.contents["mat-huge-page"] = {
            "file_type": "PDF",
            "page_count": 50,
            "pages": [{"page": 42, "text": huge_text, "char_count": len(huge_text)}],
        }
        svc_small = StudyNoteService(
            repository=self.note_repo,
            materials_loader=lambda: list(self.materials),
            content_loader=lambda mid: self.contents.get(mid),
            batch_char_limit=700,
            max_units_per_batch=2,
        )
        with self._clean_ai_env():
            res_huge = svc_small.generate_and_save_note(subject="微積分", material_ids=["mat-huge-page"])
        self.assertGreaterEqual(res_huge["bundle"]["note"]["ai_info"]["batch_count"], 2)
        cited_pages = {s["page"] for s in res_huge["bundle"]["structured_content"]["source_citations"]}
        self.assertEqual(cited_pages, {42})


if __name__ == "__main__":
    unittest.main()
