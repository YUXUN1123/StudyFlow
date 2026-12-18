# test_taxonomy_core.py
"""StudyFlow Phase B — Step B2-1 彈性科目分類系統核心隔離單元測試

嚴格隔離原則：
- 全部使用 tempfile.TemporaryDirectory，絕不觸碰正式 data/ 目錄。
- 絕不呼叫任何真實雲端 API。
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from src.data.taxonomy_models import (
    GLOBAL_SCOPE_KEY,
    build_chapter_node,
    build_concept_node,
    build_subject_bundle,
    build_subject_node,
    build_taxonomy_binding,
    build_taxonomy_suggestion,
    normalize_canonical_key,
    normalize_legacy_subject_key,
    sanitize_nested_value,
    validate_concept_node,
    validate_subject_bundle,
    validate_subject_node,
    validate_taxonomy_binding,
    validate_taxonomy_suggestion,
)
from src.data.taxonomy_repository import (
    CorruptTaxonomyJsonError,
    DuplicateTaxonomyIdError,
    JsonTaxonomyRepository,
)
from src.data.taxonomy_resolver import TaxonomyResolver
from src.data.taxonomy_service import (
    TaxonomyConflictError,
    TaxonomyNotFoundError,
    TaxonomyService,
    TaxonomyValidationError,
)


class TestTaxonomyModelsAndValidation(unittest.TestCase):
    """驗證資料模型白名單、數值嚴格檢核、敏感欄位過濾與階層合法性"""

    def test_subject_defaults_to_simple_and_rejects_bad_values(self):
        subj = build_subject_node({"name": "  統計學  "})
        self.assertEqual(subj["name"], "統計學")
        self.assertEqual(subj["taxonomy_depth"], "simple")
        self.assertIsNone(subj["workspace_id"])
        self.assertEqual(validate_subject_node(subj), [])

        # bool 不可當作 int，無效深度與系統佔位詞必須被拒
        bad_subj = dict(subj)
        bad_subj["sort_order"] = True
        bad_subj["taxonomy_depth"] = "ultra"
        bad_subj["name"] = "未分類科目"
        bad_subj["extra_hack"] = 123
        errs = validate_subject_node(bad_subj)
        self.assertTrue(any("sort_order" in e for e in errs))
        self.assertTrue(any("taxonomy_depth" in e for e in errs))
        self.assertTrue(any("佔位詞" in e for e in errs))
        self.assertTrue(any("未允許欄位" in e for e in errs))

    def test_concept_allows_null_chapter_and_bundle_rejects_cross_subject_chapter(self):
        subj = build_subject_node({"subject_id": "subj-1", "name": "統計學"})
        conc_no_chap = build_concept_node({
            "concept_id": "conc-1",
            "subject_id": "subj-1",
            "chapter_id": None,
            "name": "條件機率",
        })
        self.assertEqual(validate_concept_node(conc_no_chap), [])

        bundle_ok = build_subject_bundle(subj, chapters=[], concepts=[conc_no_chap])
        self.assertTrue(validate_subject_bundle(bundle_ok)["valid"])

        # 指向不存在於本科目的 chapter_id 必須驗證失敗
        conc_bad_chap = build_concept_node({
            "concept_id": "conc-2",
            "subject_id": "subj-1",
            "chapter_id": "chap-from-other-subject",
            "name": "貝氏定理",
        })
        bundle_bad = build_subject_bundle(subj, chapters=[], concepts=[conc_bad_chap])
        check = validate_subject_bundle(bundle_bad)
        self.assertFalse(check["valid"])
        self.assertTrue(any("不存在於本科目" in e for e in check["errors"]))

    def test_suggestion_validation_and_sensitive_sanitization(self):
        cleaned = sanitize_nested_value({
            "excerpt": "第 12 頁定義",
            "api_key": "sk-secret",
            "apiKey": "sk-secret-2",
            "full_text": "very long text",
            "nested": [{"personalKey": "xyz", "page": 12}],
        })
        self.assertEqual(cleaned, {"excerpt": "第 12 頁定義", "nested": [{"page": 12}]})

        sugg = build_taxonomy_suggestion({
            "target_type": "material",
            "target_id": "mat-1",
            "proposed_subject_name": "統計學",
            "overall_confidence": 0.85,
            "evidence_refs": [{"page": 12, "api_key": "must-strip"}],
        })
        self.assertEqual(validate_taxonomy_suggestion(sugg), [])
        self.assertNotIn("api_key", sugg["evidence_refs"][0])

        # NaN / Infinity / bool confidence 必須被拒絕
        for bad_conf in (True, float("nan"), float("inf"), 1.5, -0.1):
            bad = dict(sugg, overall_confidence=bad_conf)
            errs = validate_taxonomy_suggestion(bad)
            self.assertTrue(any("overall_confidence" in e for e in errs), f"failed for {bad_conf!r}")

    def test_taxonomy_binding_validation(self):
        b = build_taxonomy_binding({
            "subject_id": "subj-1",
            "subject_name": "資料結構",
            "chapter_id": None,
            "concept_ids": ["conc-1"],
            "concept_names": ["Stack"],
        })
        self.assertEqual(b["classification_status"], "confirmed")
        self.assertEqual(validate_taxonomy_binding(b), [])


class TestTaxonomyRepositoryPersistenceAndRecovery(unittest.TestCase):
    """驗證原子寫入、索引重建、損毀檔案備份與權限錯誤保護"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="studyflow_tax_repo_")
        self.repo = JsonTaxonomyRepository(storage_dir=self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_create_duplicate_rejected_and_reload_persists(self):
        subj = build_subject_node({"subject_id": "subj-a", "name": "統計學"})
        bundle = build_subject_bundle(subj)
        res = self.repo.create_subject_bundle(bundle)
        self.assertTrue(res["main_saved"])
        self.assertTrue(res["index_updated"])

        with self.assertRaises(DuplicateTaxonomyIdError):
            self.repo.create_subject_bundle(bundle)

        loaded = self.repo.load_subject_bundle("subj-a")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["subject"]["name"], "統計學")

    def test_verify_and_recover_corrupt_files_and_orphan_index(self):
        # 寫入一筆正常科目
        subj = build_subject_node({"subject_id": "subj-good", "name": "線性代數"})
        self.repo.create_subject_bundle(build_subject_bundle(subj))

        # 寫入一筆損毀科目 JSON 與殘留暫存檔，並毀損 index.json
        corrupt_subj_path = os.path.join(self.repo.subjects_dir, "subj-broken.json")
        with open(corrupt_subj_path, "w", encoding="utf-8") as f:
            f.write("{broken json")

        stale_tmp = os.path.join(self.repo.subjects_dir, ".subj-good.json.tmp.99999.abcdef")
        with open(stale_tmp, "w", encoding="utf-8") as f:
            f.write("partial")

        with open(self.repo.index_file, "w", encoding="utf-8") as f:
            f.write("not json!")

        # 重新啟動倉儲觸發自動復原
        reloaded_repo = JsonTaxonomyRepository(storage_dir=self.tmp.name, auto_recover=True)
        rep = reloaded_repo.last_recovery_report
        self.assertIsNotNone(rep)
        self.assertTrue(rep["rebuilt"])
        self.assertEqual(rep["subject_count"], 1)
        self.assertEqual(len(rep["cleaned_temp_files"]), 1)
        self.assertGreaterEqual(len(rep["corrupt_backups"]), 2)
        self.assertFalse(os.path.exists(stale_tmp))
        self.assertFalse(os.path.exists(corrupt_subj_path))

        entries = reloaded_repo.list_subject_index_entries()
        self.assertEqual([e["subject_id"] for e in entries], ["subj-good"])

    def test_unreadable_file_preserved_on_permission_error(self):
        subj = build_subject_node({"subject_id": "subj-perm", "name": "演算法"})
        self.repo.create_subject_bundle(build_subject_bundle(subj))
        target_path = os.path.join(self.repo.subjects_dir, "subj-perm.json")

        orig_read = self.repo._read_raw_json

        def fake_read(path):
            if os.path.abspath(path) == os.path.abspath(target_path):
                raise PermissionError("access denied")
            return orig_read(path)

        with patch.object(self.repo, "_read_raw_json", side_effect=fake_read):
            rep = self.repo.rebuild_index()
        self.assertEqual(len(rep["unreadable_files"]), 1)
        self.assertTrue(os.path.exists(target_path))


class TestTaxonomyServiceAndDepthRules(unittest.TestCase):
    """驗證三種分類深度無損切換、無章節直屬概念、跨科與跨 Workspace 隔離、AI 建議隔離"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="studyflow_tax_svc_")
        self.repo = JsonTaxonomyRepository(storage_dir=self.tmp.name)
        self.active_workspaces = {"ws-alpha", "ws-beta"}
        self.svc = TaxonomyService(
            repository=self.repo,
            workspace_validator=lambda wid: wid in self.active_workspaces,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_independent_subject_depths_and_lossless_switching(self):
        s_simple = self.svc.create_subject("通識美學")["subject"]
        s_chap = self.svc.create_subject("線性代數", taxonomy_depth="chapter")["subject"]
        s_full = self.svc.create_subject("統計學", taxonomy_depth="full")["subject"]

        self.assertEqual(s_simple["taxonomy_depth"], "simple")
        self.assertEqual(s_chap["taxonomy_depth"], "chapter")
        self.assertEqual(s_full["taxonomy_depth"], "full")

        ch1 = self.svc.create_chapter(s_full["subject_id"], "第三章 機率")["chapter"]
        co1 = self.svc.create_concept(s_full["subject_id"], "條件機率", chapter_id=ch1["chapter_id"])["concept"]
        co2 = self.svc.create_concept(s_full["subject_id"], "獨立事件", chapter_id=None)["concept"]

        # 降級為 simple 再切回 full：所有章節與概念必須 100% 保留
        downgraded = self.svc.set_taxonomy_depth(s_full["subject_id"], "simple")
        self.assertEqual(downgraded["subject"]["taxonomy_depth"], "simple")
        self.assertEqual(downgraded["preserved_chapter_count"], 1)
        self.assertEqual(downgraded["preserved_concept_count"], 2)

        upgraded = self.svc.set_taxonomy_depth(s_full["subject_id"], "full")
        self.assertEqual(upgraded["subject"]["taxonomy_depth"], "full")
        self.assertEqual(len(self.svc.list_chapters(s_full["subject_id"])), 1)
        concepts = self.svc.list_concepts(s_full["subject_id"])
        self.assertEqual({c["concept_id"] for c in concepts}, {co1["concept_id"], co2["concept_id"]})

    def test_concept_without_chapter_assign_detach_and_chapter_delete_safety(self):
        subj = self.svc.create_subject("資料結構")["subject"]
        # 不建章節直接建立概念
        conc = self.svc.create_concept(subj["subject_id"], "堆疊", chapter_id=None, aliases=["Stack"])["concept"]
        self.assertIsNone(conc["chapter_id"])
        self.assertEqual(len(self.svc.list_concepts(subj["subject_id"], unassigned_only=True)), 1)

        # 後續建立章節並歸位
        chap = self.svc.create_chapter(subj["subject_id"], "Ch06 堆疊與佇列")["chapter"]
        assigned = self.svc.assign_concept_chapter(subj["subject_id"], conc["concept_id"], chap["chapter_id"])
        self.assertEqual(assigned["concept"]["chapter_id"], chap["chapter_id"])

        # 刪除章節時，概念必須安全解綁回 chapter_id=None，絕不被連帶刪除
        del_res = self.svc.delete_chapter(subj["subject_id"], chap["chapter_id"])
        self.assertEqual(del_res["detached_concept_ids"], [conc["concept_id"]])
        remaining = self.svc.list_concepts(subj["subject_id"])
        self.assertEqual(len(remaining), 1)
        self.assertIsNone(remaining[0]["chapter_id"])

    def test_cross_subject_and_cross_workspace_isolation(self):
        # 兩個不同科目建立完全同名的章節與概念 -> 各自獨立 ID，互不衝突
        stat = self.svc.create_subject("統計學")["subject"]
        db = self.svc.create_subject("資料庫")["subject"]

        stat_ch = self.svc.create_chapter(stat["subject_id"], "第一章")["chapter"]
        db_ch = self.svc.create_chapter(db["subject_id"], "第一章")["chapter"]
        self.assertNotEqual(stat_ch["chapter_id"], db_ch["chapter_id"])

        stat_co = self.svc.create_concept(stat["subject_id"], "正規化", chapter_id=stat_ch["chapter_id"])["concept"]
        db_co = self.svc.create_concept(db["subject_id"], "正規化", chapter_id=db_ch["chapter_id"])["concept"]
        self.assertNotEqual(stat_co["concept_id"], db_co["concept_id"])

        # 禁止將統計學的概念掛到資料庫的章節
        with self.assertRaises(TaxonomyValidationError):
            self.svc.create_concept(stat["subject_id"], "常態分配", chapter_id=db_ch["chapter_id"])

        # 全域、Workspace Alpha、Workspace Beta 可各自擁有「統計學」且嚴格隔離
        ws_a_stat = self.svc.create_subject("統計學", workspace_id="ws-alpha")["subject"]
        ws_b_stat = self.svc.create_subject("統計學", workspace_id="ws-beta")["subject"]
        self.assertEqual(len({stat["subject_id"], ws_a_stat["subject_id"], ws_b_stat["subject_id"]}), 3)

        # 同範圍內重名必須被拒
        with self.assertRaises(TaxonomyConflictError):
            self.svc.create_subject("統計學", workspace_id="ws-alpha")

        # 停用或不存在的 Workspace 必須被拒
        with self.assertRaises(TaxonomyValidationError):
            self.svc.create_subject("統計學", workspace_id="ws-nonexistent")

        self.assertEqual(len(self.svc.list_subjects(global_only=True)), 2)
        self.assertEqual([s["subject_id"] for s in self.svc.list_subjects(workspace_id="ws-alpha")], [ws_a_stat["subject_id"]])
        self.assertEqual([s["subject_id"] for s in self.svc.list_subjects(workspace_id="ws-beta")], [ws_b_stat["subject_id"]])

        with self.assertRaises(TaxonomyValidationError):
            self.svc.list_subjects(workspace_id="ws-alpha", global_only=True)

    def test_pending_suggestion_isolation_and_review_workflow(self):
        # 建立 pending 建議不可污染正式科目列表
        created = self.svc.create_suggestion({
            "target_type": "material",
            "target_id": "mat-stat-1",
            "proposed_subject_name": "統計學",
            "proposed_chapters": [{"name": "第三章 條件機率"}],
            "proposed_concepts": [{"name": "貝氏定理", "chapter_name_ref": "第三章 條件機率"}],
            "overall_confidence": 0.88,
            "evidence_refs": [{"material_id": "mat-stat-1", "page": 12, "excerpt": "Bayes' Theorem"}],
        })
        sugg_id = created["suggestion"]["suggestion_id"]
        self.assertEqual(self.svc.list_subjects(global_only=True), [])

        # 拒絕建議後，正式分類依然為空
        sugg_rej = self.svc.create_suggestion({
            "target_type": "conversation",
            "target_id": "conv-1",
            "proposed_subject_name": "量子力學",
            "overall_confidence": 0.72,
        })["suggestion"]
        rej_out = self.svc.review_suggestion(sugg_rej["suggestion_id"], "rejected", resolution_note="分類錯誤")
        self.assertEqual(rej_out["suggestion"]["status"], "rejected")
        self.assertIsNone(rej_out["confirmed_binding"])
        self.assertEqual(self.svc.list_subjects(global_only=True), [])

        # 修改後接受第一個建議 -> 正式寫入確認節點並回傳 confirmed binding
        mod_out = self.svc.review_suggestion(
            sugg_id,
            "modified",
            subject_name_override="機率與統計",
            chapter_names_override=["Ch3 條件機率"],
            concept_names_override=["貝氏定理", "全機率法則"],
        )
        self.assertEqual(mod_out["suggestion"]["status"], "modified")
        binding = mod_out["confirmed_binding"]
        self.assertEqual(binding["classification_status"], "confirmed")
        self.assertTrue(binding["is_user_locked"])
        self.assertEqual(binding["subject_name"], "機率與統計")
        self.assertEqual(len(binding["concept_ids"]), 2)

        subjects = self.svc.list_subjects(global_only=True)
        self.assertEqual(len(subjects), 1)
        self.assertEqual(subjects[0]["name"], "機率與統計")
        self.assertEqual(subjects[0]["chapter_count"], 1)
        self.assertEqual(subjects[0]["concept_count"], 2)


class TestTaxonomyResolverAndLegacyCompatibility(unittest.TestCase):
    """驗證廢除子字串碰撞、舊資料讀取期無損相容、整併預覽／原子套用與教師風格範圍篩選"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="studyflow_tax_res_")
        self.repo = JsonTaxonomyRepository(storage_dir=self.tmp.name)
        self.svc = TaxonomyService(repository=self.repo)
        self.resolver = TaxonomyResolver(taxonomy_service=self.svc)

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_unsafe_substring_matching_and_no_silent_merge(self):
        # 舊資料完全未登記時：絕不可因為子字串重疊而誤判為同科目
        self.assertFalse(self.resolver.is_subject_match("數學", "離散數學"))
        self.assertFalse(self.resolver.is_subject_match("數學", "工程數學"))
        self.assertFalse(self.resolver.is_subject_match("程式", "程式設計"))
        self.assertFalse(self.resolver.is_subject_match("程式設計", "網頁程式設計"))
        self.assertFalse(self.resolver.is_subject_match("數學", "離散數學", allow_legacy_seq_compat=True))

        # 預設不靜默合併「統計學(一)」與「統計學」
        self.assertFalse(self.resolver.is_subject_match("統計學(一)", "統計學"))
        self.assertFalse(self.resolver.is_subject_match("統計學", "統計"))

        # 僅在顯式開啟舊序號相容時，「統計學(一)」與「統計學」可做唯讀相容比對，但仍不誤併「數學」
        self.assertTrue(self.resolver.is_subject_match("統計學(一)", "統計學", allow_legacy_seq_compat=True))
        self.assertFalse(self.resolver.is_subject_match("統計學", "統計", allow_legacy_seq_compat=True))

    def test_guided_consolidation_preview_then_atomic_apply(self):
        legacy_names = ["統計學(一)", "統計學", "統計", "數學", "離散數學", "網程"]
        preview = self.svc.preview_subject_consolidation(legacy_names)
        self.assertTrue(preview["read_only_preview"])
        # 預覽嚴格唯讀：磁碟上不應建立任何科目
        self.assertEqual(self.svc.list_subjects(global_only=True), [])

        # 只有統計學三變體被分到同一建議群組；數學與離散數學各自獨立
        self.assertEqual(len(preview["candidate_groups"]), 1)
        group = preview["candidate_groups"][0]
        variant_names = {v["name"] for v in group["variants"]}
        self.assertEqual(variant_names, {"統計學(一)", "統計學", "統計"})
        standalone_names = {s["suggested_canonical_name"] for s in preview["standalone_subjects"]}
        self.assertEqual(standalone_names, {"數學", "離散數學", "網程"})

        # 使用者明確確認套用合併後，三種舊名稱皆解析為同一個 subject_id
        applied = self.svc.apply_subject_consolidation(
            canonical_name="統計學",
            source_names=["統計學(一)", "統計"],
        )
        stat_id = applied["subject"]["subject_id"]
        self.assertTrue(self.resolver.is_subject_match("統計學(一)", "統計"))
        self.assertTrue(self.resolver.is_subject_match("統計學", "統計學(一)"))
        self.assertEqual(self.resolver.resolve_subject("統計")["subject_id"], stat_id)
        self.assertEqual(self.resolver.resolve_subject("統計學(一)")["subject_id"], stat_id)

    def test_rename_subject_preserves_legacy_resolution(self):
        created = self.svc.create_subject("網程")["subject"]
        sid = created["subject_id"]
        self.svc.update_subject(sid, name="網路程式設計")

        # 舊名「網程」與新名「網路程式設計」皆能精準對應至同一個 subject_id
        r_old = self.resolver.resolve_subject("網程")
        r_new = self.resolver.resolve_subject("網路程式設計")
        self.assertEqual(r_old["subject_id"], sid)
        self.assertEqual(r_old["match_type"], "explicit_alias")
        self.assertEqual(r_new["subject_id"], sid)
        self.assertEqual(r_new["match_type"], "exact_name")

    def test_lazy_read_time_legacy_records_non_destructive(self):
        # 模擬真實 data/uploads/materials_metadata.json（無 taxonomy、chapter=""）
        legacy_material = {
            "material_id": "5db73ee2-305c-4b01-914a-9f2631646215",
            "original_filename": "機率2025 (3).pdf",
            "subject": "統計學",
            "chapter": "",
            "week": "",
        }
        original_snapshot = json.dumps(legacy_material, sort_keys=True, ensure_ascii=False)

        resolved = self.resolver.resolve_legacy_record(legacy_material, record_type="material")
        # 絕不修改原 dict、絕不寫入磁碟
        self.assertEqual(json.dumps(legacy_material, sort_keys=True, ensure_ascii=False), original_snapshot)
        self.assertEqual(self.svc.list_subjects(global_only=True), [])

        binding = resolved["binding"]
        self.assertTrue(resolved["is_legacy_virtual"])
        self.assertEqual(resolved["effective_depth"], "simple")
        self.assertEqual(binding["subject_name"], "統計學")
        self.assertIsNone(binding["subject_id"])
        self.assertIsNone(binding["chapter_id"])
        self.assertEqual(binding["classification_status"], "confirmed")

        # 未分類紀錄（佔位字串或空字串）亦正常回傳 unclassified，不拋例外
        unclassified_rec = {"subject": "未分類科目", "topic": "未標註考點"}
        res_un = self.resolver.resolve_legacy_record(unclassified_rec, record_type="wrong_question")
        self.assertEqual(res_un["binding"]["classification_status"], "unclassified")
        self.assertEqual(res_un["binding"]["subject_name"], "")
        self.assertEqual(res_un["binding"]["concept_names"], [])

    def test_scoped_keys_and_teacher_style_scope_filtering(self):
        stat_global = self.svc.create_subject("統計學")["subject"]
        db_global = self.svc.create_subject("資料庫")["subject"]
        stat_ws = self.svc.create_subject("統計學", workspace_id="ws-1")["subject"]

        k_stat_norm = self.resolver.make_scoped_key(
            workspace_id=None, subject_id=stat_global["subject_id"], concept_name="正規化"
        )
        k_db_norm = self.resolver.make_scoped_key(
            workspace_id=None, subject_id=db_global["subject_id"], concept_name="正規化"
        )
        k_ws_stat_norm = self.resolver.make_scoped_key(
            workspace_id="ws-1", subject_id=stat_ws["subject_id"], concept_name="正規化"
        )
        self.assertEqual(len({k_stat_norm, k_db_norm, k_ws_stat_norm}), 3)

        # 教師風格分析跨科目與跨 Workspace 嚴格篩選
        teacher_profiles = [
            {"profile_id": "p1", "subject": "統計學", "teacher": "皮世明", "workspace_id": None},
            {"profile_id": "p2", "subject": "統計學", "teacher": "皮世明", "workspace_id": "ws-1"},
            {"profile_id": "p3", "subject": "資料庫", "teacher": "皮世明", "workspace_id": None},
            {"profile_id": "p4", "subject": "離散數學", "teacher": "林老師", "workspace_id": None},
            {"profile_id": "p5", "subject": "數學", "teacher": "林老師", "workspace_id": None},
        ]

        global_stat = self.resolver.filter_records_by_scope(
            teacher_profiles, global_only=True, subject_name="統計學", teacher="皮世明"
        )
        self.assertEqual([p["profile_id"] for p in global_stat], ["p1"])

        ws1_stat = self.resolver.filter_records_by_scope(
            teacher_profiles, workspace_id="ws-1", subject_name="統計學", teacher="皮世明"
        )
        self.assertEqual([p["profile_id"] for p in ws1_stat], ["p2"])

        global_math = self.resolver.filter_records_by_scope(
            teacher_profiles, global_only=True, subject_name="數學", teacher="林老師"
        )
        # 絕不把「離散數學」混入「數學」
        self.assertEqual([p["profile_id"] for p in global_math], ["p5"])

    def test_cross_workspace_subject_id_cannot_leak_and_chapter_alias_resolution(self):
        ws_subj = self.svc.create_subject("統計學", workspace_id="ws-secret")["subject"]
        # 用 ws-secret 的 subject_id 在全域或其他 workspace 查詢必須拒絕匹配
        res_global = self.resolver.resolve_subject("", subject_id=ws_subj["subject_id"], workspace_id=None)
        self.assertFalse(res_global["matched"])
        self.assertIsNone(res_global["subject_id"])

        res_other_ws = self.resolver.resolve_subject("", subject_id=ws_subj["subject_id"], workspace_id="ws-other")
        self.assertFalse(res_other_ws["matched"])

        # 章節改名後保留舊別名並支援排序
        ch1 = self.svc.create_chapter(ws_subj["subject_id"], "Ch1")["chapter"]
        ch2 = self.svc.create_chapter(ws_subj["subject_id"], "Ch2")["chapter"]
        self.svc.update_chapter(ws_subj["subject_id"], ch1["chapter_id"], name="第一章 敘述統計")
        self.svc.reorder_chapters(ws_subj["subject_id"], [ch2["chapter_id"], ch1["chapter_id"]])

        ordered = self.svc.list_chapters(ws_subj["subject_id"])
        self.assertEqual([c["chapter_id"] for c in ordered], [ch2["chapter_id"], ch1["chapter_id"]])

        r_ch = self.resolver.resolve_chapter("Ch1", subject_id=ws_subj["subject_id"], workspace_id="ws-secret")
        self.assertTrue(r_ch["matched"])
        self.assertEqual(r_ch["chapter_id"], ch1["chapter_id"])
        self.assertEqual(r_ch["match_type"], "explicit_alias")

    def test_archive_restore_conflict_and_soft_delete_reuse_name(self):
        s1 = self.svc.create_subject("演算法")["subject"]
        self.svc.archive_subject(s1["subject_id"])
        # 封存後可建立同名新進行中科目
        s2 = self.svc.create_subject("演算法")["subject"]
        # 若此時嘗試還原 s1，因名稱衝突必須被拒
        with self.assertRaises(TaxonomyConflictError):
            self.svc.restore_subject(s1["subject_id"])
        # 軟刪除 s2 後即可順利還原 s1
        self.svc.delete_subject(s2["subject_id"])
        restored = self.svc.restore_subject(s1["subject_id"])
        self.assertEqual(restored["subject"]["status"], "active")


if __name__ == "__main__":
    unittest.main()
