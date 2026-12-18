# src/data/taxonomy_resolver.py
"""統一分類解析器與舊資料讀取期相容層（Phase B — Step B2-1）

職責：
1. 作為全站單一的科目／章節／概念比對與解析入口，逐步取代原本 4 套互相衝突的正規化規則。
2. 嚴格廢除「長度 >= 2 任意子字串模糊配對」（徹底避免「數學」誤配「離散數學」、「程式」誤配「網頁程式設計」）。
3. 提供「讀取期非破壞性相容（Lazy Read-Time Resolution）」：
   - 既有教材、考題、練習紀錄、錯題、對話、教師風格與讀書計畫 JSON 即使完全不含 taxonomy／subject_id，
     仍可即時解析為標準化的 TaxonomyBinding 視圖，絕不寫入亦不破壞舊檔。
4. 提供跨模組無碰撞的複合分組鍵（含 workspace_id + subject_id/key），防範不同科目或不同 Workspace 同名章節／概念碰撞。
5. 提供教師風格分析與其他模組可共用的範圍篩選輔助函式，確保跨科目與跨資料夾零混用。
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.data.taxonomy_models import (
    GLOBAL_SCOPE_KEY,
    build_taxonomy_binding,
    is_placeholder_label,
    make_scope_key,
    normalize_canonical_key,
    normalize_display_name,
    normalize_legacy_subject_key,
)
from src.data.taxonomy_service import TaxonomyService


class TaxonomyResolver:
    """彈性科目分類系統之跨模組統一解析器（唯讀、無副作用）"""

    def __init__(self, taxonomy_service: Optional[TaxonomyService] = None) -> None:
        self._taxonomy_service = taxonomy_service

    @property
    def taxonomy_service(self) -> Optional[TaxonomyService]:
        return self._taxonomy_service

    # ==================== 1. 科目／章節／概念解析 ====================

    def resolve_subject(
        self,
        subject_name: str = "",
        *,
        subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """於指定範圍內（全域或特定 Workspace）解析科目。
        解析順序（絕不靜默合併、絕不做子字串模糊匹配）：
        1. 若提供 subject_id：精準查表並驗證其歸屬範圍（workspace_id）一致。
        2. 若提供 subject_name：於同範圍內以 canonical_key 精準比對 active 科目之 name 或顯式 aliases。
        3. 若皆未命中：回傳讀取期相容之虛擬舊科目視圖（is_legacy_virtual=True，不落盤）。
        """
        clean_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None
        target_scope = make_scope_key(clean_ws)
        clean_name = normalize_display_name(subject_name)
        if is_placeholder_label(clean_name):
            clean_name = ""

        # Priority 1: 依 subject_id 精準查表（強制檢查範圍隔離）
        clean_sid = str(subject_id or "").strip() or None
        if clean_sid and self._taxonomy_service is not None:
            subj = self._taxonomy_service.get_subject(clean_sid)
            if subj is not None and make_scope_key(subj.get("workspace_id")) == target_scope:
                return {
                    "matched": True,
                    "match_type": "subject_id",
                    "is_legacy_virtual": False,
                    "subject_id": subj["subject_id"],
                    "subject_name": subj["name"],
                    "canonical_key": subj["canonical_key"],
                    "aliases": list(subj.get("aliases") or []),
                    "taxonomy_depth": subj.get("taxonomy_depth", "simple"),
                    "workspace_id": subj.get("workspace_id"),
                    "scope_key": target_scope,
                    "classification_status": "confirmed",
                }

        # Priority 2: 依同範圍內之精準 name 或顯式 aliases 比對
        ck = normalize_canonical_key(clean_name)
        if ck and self._taxonomy_service is not None:
            entries = self._taxonomy_service.list_subjects(
                workspace_id=clean_ws,
                global_only=(clean_ws is None),
                include_archived=False,
                include_deleted=False,
            )
            for e in entries:
                if normalize_canonical_key(e.get("canonical_key") or e.get("name")) == ck:
                    return {
                        "matched": True,
                        "match_type": "exact_name",
                        "is_legacy_virtual": False,
                        "subject_id": e["subject_id"],
                        "subject_name": e["name"],
                        "canonical_key": e["canonical_key"],
                        "aliases": list(e.get("aliases") or []),
                        "taxonomy_depth": e.get("taxonomy_depth", "simple"),
                        "workspace_id": e.get("workspace_id"),
                        "scope_key": target_scope,
                        "classification_status": "confirmed",
                    }
            for e in entries:
                alias_keys = {normalize_canonical_key(a) for a in (e.get("aliases") or [])}
                if ck in alias_keys:
                    return {
                        "matched": True,
                        "match_type": "explicit_alias",
                        "is_legacy_virtual": False,
                        "subject_id": e["subject_id"],
                        "subject_name": e["name"],
                        "canonical_key": e["canonical_key"],
                        "aliases": list(e.get("aliases") or []),
                        "taxonomy_depth": e.get("taxonomy_depth", "simple"),
                        "workspace_id": e.get("workspace_id"),
                        "scope_key": target_scope,
                        "classification_status": "confirmed",
                    }

        # Priority 3: 讀取期相容虛擬舊科目（零寫入、不強制建立節點、不限制功能）
        return {
            "matched": False,
            "match_type": "legacy_virtual" if clean_name else "unclassified",
            "is_legacy_virtual": bool(clean_name),
            "subject_id": None,
            "subject_name": clean_name,
            "canonical_key": ck,
            "aliases": [],
            "taxonomy_depth": "simple",
            "workspace_id": clean_ws,
            "scope_key": target_scope,
            "classification_status": "confirmed" if clean_name else "unclassified",
        }

    def resolve_chapter(
        self,
        chapter_name: str = "",
        *,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """嚴格在單一 subject_id（與對應 workspace_id）範圍內解析章節，絕不跨科目比對"""
        clean_name = normalize_display_name(chapter_name)
        if is_placeholder_label(clean_name):
            clean_name = ""
        ck = normalize_canonical_key(clean_name)
        clean_sid = str(subject_id or "").strip() or None
        clean_cid = str(chapter_id or "").strip() or None
        clean_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None

        if clean_sid and self._taxonomy_service is not None:
            bundle = self._taxonomy_service.get_subject_bundle(clean_sid)
            if bundle is not None and make_scope_key(bundle["subject"].get("workspace_id")) == make_scope_key(clean_ws):
                active_chapters = [
                    c for c in bundle.get("chapters") or [] if c.get("status") == "active"
                ]
                if clean_cid:
                    hit = next((c for c in active_chapters if c.get("chapter_id") == clean_cid), None)
                    if hit is not None:
                        return {
                            "matched": True,
                            "match_type": "chapter_id",
                            "chapter_id": hit["chapter_id"],
                            "chapter_name": hit["name"],
                            "subject_id": clean_sid,
                        }
                if ck:
                    for ch in active_chapters:
                        if ch.get("canonical_key") == ck:
                            return {
                                "matched": True,
                                "match_type": "exact_name",
                                "chapter_id": ch["chapter_id"],
                                "chapter_name": ch["name"],
                                "subject_id": clean_sid,
                            }
                    for ch in active_chapters:
                        if ck in {normalize_canonical_key(a) for a in (ch.get("aliases") or [])}:
                            return {
                                "matched": True,
                                "match_type": "explicit_alias",
                                "chapter_id": ch["chapter_id"],
                                "chapter_name": ch["name"],
                                "subject_id": clean_sid,
                            }

        return {
            "matched": False,
            "match_type": "legacy_virtual" if clean_name else "unassigned",
            "chapter_id": None,
            "chapter_name": clean_name,
            "subject_id": clean_sid,
        }

    def resolve_concept(
        self,
        concept_name: str = "",
        *,
        subject_id: Optional[str] = None,
        concept_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """嚴格在單一 subject_id（與對應 workspace_id）範圍內解析知識概念，徹底隔離跨科同名概念"""
        clean_name = normalize_display_name(concept_name)
        if is_placeholder_label(clean_name):
            clean_name = ""
        ck = normalize_canonical_key(clean_name)
        clean_sid = str(subject_id or "").strip() or None
        clean_coid = str(concept_id or "").strip() or None
        clean_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None

        if clean_sid and self._taxonomy_service is not None:
            bundle = self._taxonomy_service.get_subject_bundle(clean_sid)
            if bundle is not None and make_scope_key(bundle["subject"].get("workspace_id")) == make_scope_key(clean_ws):
                active_concepts = [
                    c for c in bundle.get("concepts") or [] if c.get("status") == "active"
                ]
                if clean_coid:
                    hit = next((c for c in active_concepts if c.get("concept_id") == clean_coid), None)
                    if hit is not None:
                        return {
                            "matched": True,
                            "match_type": "concept_id",
                            "concept_id": hit["concept_id"],
                            "concept_name": hit["name"],
                            "chapter_id": hit.get("chapter_id"),
                            "subject_id": clean_sid,
                        }
                if ck:
                    for co in active_concepts:
                        if co.get("canonical_key") == ck:
                            return {
                                "matched": True,
                                "match_type": "exact_name",
                                "concept_id": co["concept_id"],
                                "concept_name": co["name"],
                                "chapter_id": co.get("chapter_id"),
                                "subject_id": clean_sid,
                            }
                    for co in active_concepts:
                        if ck in {normalize_canonical_key(a) for a in (co.get("aliases") or [])}:
                            return {
                                "matched": True,
                                "match_type": "explicit_alias",
                                "concept_id": co["concept_id"],
                                "concept_name": co["name"],
                                "chapter_id": co.get("chapter_id"),
                                "subject_id": clean_sid,
                            }

        return {
            "matched": False,
            "match_type": "legacy_virtual" if clean_name else "unassigned",
            "concept_id": None,
            "concept_name": clean_name,
            "chapter_id": None,
            "subject_id": clean_sid,
        }

    # ==================== 2. 嚴格比對（廢除子字串碰撞） ====================

    def is_subject_match(
        self,
        subject_a: str = "",
        subject_b: str = "",
        *,
        subject_id_a: Optional[str] = None,
        subject_id_b: Optional[str] = None,
        workspace_id: Optional[str] = None,
        allow_legacy_seq_compat: bool = False,
    ) -> bool:
        """判斷兩個科目參照在同範圍內是否屬於同一科目。
        - 已登記科目：以 subject_id 精準比對（透過顯式 aliases 支援已確認整併）。
        - 未登記舊資料：預設僅允許 canonical_key 精準相等；僅當明確開啟 allow_legacy_seq_compat=True 時，
          才允許去除尾端括號序號如 (一)/(1) 後之完整相等。
        - 嚴格禁止任何子字串比對（確保「數學」永遠不匹配「離散數學」或「工程數學」）。
        """
        res_a = self.resolve_subject(subject_a, subject_id=subject_id_a, workspace_id=workspace_id)
        res_b = self.resolve_subject(subject_b, subject_id=subject_id_b, workspace_id=workspace_id)

        if res_a["subject_id"] and res_b["subject_id"]:
            return res_a["subject_id"] == res_b["subject_id"]

        # 若其中一方已登記為正式科目且另一方未匹配其 name / aliases，不可靜默合併
        if res_a["subject_id"] or res_b["subject_id"]:
            return False

        if not res_a["canonical_key"] or not res_b["canonical_key"]:
            return False

        if res_a["canonical_key"] == res_b["canonical_key"]:
            return True

        if allow_legacy_seq_compat:
            return normalize_legacy_subject_key(res_a["subject_name"]) == normalize_legacy_subject_key(
                res_b["subject_name"]
            )
        return False

    # ==================== 3. 舊資料讀取期無損相容解析 ====================

    def resolve_legacy_record(
        self,
        record: Dict[str, Any],
        *,
        record_type: str = "generic",
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """唯讀解析既有各模組 JSON 紀錄（Material / Exam / Practice / WrongQuestion / Conversation / StudyPlan / TeacherStyle）。
        - 不修改原 dict、不寫入磁碟。
        - 即使舊資料完全沒有 taxonomy / chapter / concepts，也能穩定回傳標準化視圖。
        """
        rec = record if isinstance(record, dict) else {}
        existing_tax = rec.get("taxonomy") if isinstance(rec.get("taxonomy"), dict) else None

        eff_ws = workspace_id
        if eff_ws is None:
            eff_ws = (
                existing_tax.get("workspace_id")
                if existing_tax and existing_tax.get("workspace_id") is not None
                else rec.get("workspace_id")
            )
        clean_ws = str(eff_ws).strip() if eff_ws is not None and str(eff_ws).strip() else None

        raw_subj_id = existing_tax.get("subject_id") if existing_tax else rec.get("subject_id")
        raw_subj_name = (
            (existing_tax.get("subject_name") if existing_tax else None)
            or rec.get("subject")
            or rec.get("subject_hint")
            or ""
        )
        subj_res = self.resolve_subject(
            str(raw_subj_name or ""),
            subject_id=raw_subj_id,
            workspace_id=clean_ws,
        )

        # 章節擷取（相容 chapter / unit / week）
        raw_chap_id = existing_tax.get("chapter_id") if existing_tax else rec.get("chapter_id")
        raw_chap_name = (
            (existing_tax.get("chapter_name") if existing_tax else None)
            or rec.get("chapter")
            or rec.get("unit")
            or ""
        )
        chap_res = self.resolve_chapter(
            str(raw_chap_name or ""),
            subject_id=subj_res["subject_id"],
            chapter_id=raw_chap_id,
            workspace_id=clean_ws,
        )

        # 概念擷取（相容 concepts[] / concept / topic / primary_topic）
        raw_concept_ids = list(existing_tax.get("concept_ids") or []) if existing_tax else []
        raw_concept_names: List[str] = []
        if existing_tax and isinstance(existing_tax.get("concept_names"), list):
            raw_concept_names.extend(str(x) for x in existing_tax["concept_names"])
        if isinstance(rec.get("concepts"), list):
            raw_concept_names.extend(str(x) for x in rec["concepts"])
        for single_field in ("concept", "topic", "primary_topic"):
            val = rec.get(single_field)
            if isinstance(val, str) and val.strip():
                raw_concept_names.append(val)

        resolved_concept_ids: List[str] = []
        resolved_concept_names: List[str] = []
        seen_cn: set = set()

        for cid in raw_concept_ids:
            cres = self.resolve_concept("", subject_id=subj_res["subject_id"], concept_id=cid, workspace_id=clean_ws)
            if cres["concept_id"] and cres["concept_id"] not in resolved_concept_ids:
                resolved_concept_ids.append(cres["concept_id"])
                ck = normalize_canonical_key(cres["concept_name"])
                if ck and ck not in seen_cn:
                    seen_cn.add(ck)
                    resolved_concept_names.append(cres["concept_name"])

        for cname in raw_concept_names:
            cres = self.resolve_concept(cname, subject_id=subj_res["subject_id"], workspace_id=clean_ws)
            if cres["concept_id"]:
                if cres["concept_id"] not in resolved_concept_ids:
                    resolved_concept_ids.append(cres["concept_id"])
                ck = normalize_canonical_key(cres["concept_name"])
                if ck and ck not in seen_cn:
                    seen_cn.add(ck)
                    resolved_concept_names.append(cres["concept_name"])
            elif cres["concept_name"]:
                ck = normalize_canonical_key(cres["concept_name"])
                if ck and ck not in seen_cn:
                    seen_cn.add(ck)
                    resolved_concept_names.append(cres["concept_name"])

        status = (
            existing_tax.get("classification_status")
            if existing_tax and existing_tax.get("classification_status")
            else subj_res["classification_status"]
        )
        source = (
            existing_tax.get("classification_source")
            if existing_tax and existing_tax.get("classification_source")
            else ("rule_migrated" if subj_res["subject_name"] else "unclassified")
        )

        binding = build_taxonomy_binding({
            "workspace_id": clean_ws,
            "subject_id": subj_res["subject_id"],
            "subject_name": subj_res["subject_name"],
            "chapter_id": chap_res["chapter_id"],
            "chapter_name": chap_res["chapter_name"],
            "concept_ids": resolved_concept_ids,
            "concept_names": resolved_concept_names,
            "classification_status": status,
            "classification_source": source,
            "is_user_locked": bool(existing_tax.get("is_user_locked", False)) if existing_tax else False,
            "pending_suggestion_id": existing_tax.get("pending_suggestion_id") if existing_tax else None,
        })

        return {
            "record_type": record_type,
            "binding": binding,
            "has_explicit_binding": existing_tax is not None,
            "is_legacy_virtual": subj_res["is_legacy_virtual"],
            "effective_depth": subj_res["taxonomy_depth"],
            "scope_key": subj_res["scope_key"],
        }

    # ==================== 4. 無碰撞複合分組鍵與範圍篩選 ====================

    def make_scoped_key(
        self,
        *,
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        subject_name: str = "",
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
        concept_id: Optional[str] = None,
        concept_name: str = "",
    ) -> Tuple[str, ...]:
        """建立嚴格隔離 Workspace 與科目的分組鍵，杜絕跨科／跨資料夾同名章節與概念碰撞"""
        scope_part = make_scope_key(workspace_id)
        subj_res = self.resolve_subject(subject_name, subject_id=subject_id, workspace_id=workspace_id)
        subj_part = (
            f"id:{subj_res['subject_id']}"
            if subj_res["subject_id"]
            else f"name:{subj_res['canonical_key'] or '__UNCLASSIFIED__'}"
        )

        parts: List[str] = [scope_part, subj_part]

        if chapter_id or chapter_name:
            ch_res = self.resolve_chapter(
                chapter_name,
                subject_id=subj_res["subject_id"],
                chapter_id=chapter_id,
                workspace_id=workspace_id,
            )
            ch_part = (
                f"chap_id:{ch_res['chapter_id']}"
                if ch_res["chapter_id"]
                else f"chap_name:{normalize_canonical_key(ch_res['chapter_name']) or '__NONE__'}"
            )
            parts.append(ch_part)

        if concept_id or concept_name:
            co_res = self.resolve_concept(
                concept_name,
                subject_id=subj_res["subject_id"],
                concept_id=concept_id,
                workspace_id=workspace_id,
            )
            co_part = (
                f"conc_id:{co_res['concept_id']}"
                if co_res["concept_id"]
                else f"conc_name:{normalize_canonical_key(co_res['concept_name']) or '__NONE__'}"
            )
            parts.append(co_part)

        return tuple(parts)

    def filter_records_by_scope(
        self,
        records: Iterable[Dict[str, Any]],
        *,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        subject_id: Optional[str] = None,
        subject_name: Optional[str] = None,
        teacher: Optional[str] = None,
        allow_legacy_seq_compat: bool = False,
    ) -> List[Dict[str, Any]]:
        """供教師風格分析、教材、考題、錯題、練習與診斷共用的嚴格範圍篩選器。
        確保跨科目與跨 Workspace（或全域 vs Workspace）絕不混用。
        """
        if global_only and workspace_id is not None and str(workspace_id).strip():
            raise ValueError("不可同時指定 global_only=True 與 workspace_id")

        clean_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None
        clean_teacher = normalize_canonical_key(teacher) if teacher is not None and str(teacher).strip() else None
        has_subject_filter = bool((subject_id and str(subject_id).strip()) or (subject_name and str(subject_name).strip()))

        results: List[Dict[str, Any]] = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            resolved = self.resolve_legacy_record(rec)
            binding = resolved["binding"]
            rec_ws = binding.get("workspace_id")

            # 嚴格 Workspace 隔離
            if global_only:
                if rec_ws is not None:
                    continue
            elif clean_ws is not None:
                if rec_ws != clean_ws:
                    continue

            # 嚴格科目篩選（在同範圍下比對，支援 subject_id 與顯式別名，絕不做子字串配對）
            if has_subject_filter:
                matched_subj = self.is_subject_match(
                    subject_a=str(subject_name or ""),
                    subject_b=str(binding.get("subject_name") or ""),
                    subject_id_a=subject_id,
                    subject_id_b=binding.get("subject_id"),
                    workspace_id=rec_ws,
                    allow_legacy_seq_compat=allow_legacy_seq_compat,
                )
                if not matched_subj:
                    continue

            # 可選教師篩選（供教師風格分析使用）
            if clean_teacher is not None:
                rec_teacher = normalize_canonical_key(rec.get("teacher"))
                if rec_teacher != clean_teacher:
                    continue

            results.append(rec)
        return results
