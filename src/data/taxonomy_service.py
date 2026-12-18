# src/data/taxonomy_service.py
"""彈性科目分類系統核心服務層（Phase B — Step B2-1）

職責：
1. SubjectNode / ChapterNode / ConceptNode 完整 CRUD、別名管理、狀態機與軟刪除。
2. 科目級獨立分類深度設定（simple / chapter / full，預設 simple），切換深度 100% 無損。
3. ConceptNode 明確允許 chapter_id = None（無章節直屬概念），日後可自由歸入同科目章節。
4. 嚴格範圍隔離：
   - 科目唯一性僅限同 (owner_user_id, workspace_id_or_global) 範圍。
   - 章節與概念唯一性僅限同 subject_id 範圍；跨科目、跨 Workspace 同名節點完全獨立。
5. AI 待確認建議（TaxonomySuggestion）與正式分類物理隔離：
   - 建立 pending 建議絕不更動正式節點。
   - 僅在使用者明確執行 accept / modify 後才晉升為已確認分類節點。
6. 使用者主導的舊科目整併流程（preview_subject_consolidation 嚴格唯讀；apply_subject_consolidation 明確確認後原子寫入）。
"""

import copy
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from src.data.taxonomy_models import (
    GLOBAL_SCOPE_KEY,
    MAX_DESCRIPTION_LENGTH,
    MAX_NAME_LENGTH,
    VALID_NODE_SOURCES,
    VALID_NODE_STATUSES,
    VALID_SUGGESTION_STATUSES,
    VALID_TAXONOMY_DEPTHS,
    build_chapter_node,
    build_concept_node,
    build_subject_bundle,
    build_subject_node,
    build_taxonomy_binding,
    build_taxonomy_suggestion,
    is_placeholder_label,
    is_valid_taxonomy_id,
    is_valid_workspace_id,
    make_scope_key,
    new_taxonomy_id,
    normalize_aliases,
    normalize_canonical_key,
    normalize_display_name,
    normalize_legacy_subject_key,
    utc_now_iso,
)
from src.data.taxonomy_repository import (
    BaseTaxonomyRepository,
    DuplicateTaxonomyIdError,
    JsonTaxonomyRepository,
)

_UNSET = object()


class TaxonomyServiceError(Exception):
    """TaxonomyService 基底例外"""


class TaxonomyValidationError(TaxonomyServiceError):
    """分類參數驗證、深度規則或跨科目／跨 Workspace 邊界檢查失敗"""


class TaxonomyNotFoundError(TaxonomyServiceError):
    """找不到指定的科目、章節、概念或建議"""


class TaxonomyConflictError(TaxonomyServiceError):
    """同範圍內名稱、別名或 ID 衝突"""


class TaxonomyService:
    """彈性科目分類管理服務層"""

    def __init__(
        self,
        repository: Optional[BaseTaxonomyRepository] = None,
        workspace_validator: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self._repository: BaseTaxonomyRepository = (
            repository if repository is not None else JsonTaxonomyRepository()
        )
        self._workspace_validator: Optional[Callable[[str], bool]] = workspace_validator
        self._lock = threading.RLock()

    @property
    def repository(self) -> BaseTaxonomyRepository:
        return self._repository

    def set_workspace_validator(self, validator: Optional[Callable[[str], bool]]) -> None:
        """透過依賴注入設定活躍 Workspace 驗證函式（避免與 WorkspaceService 循環匯入）"""
        with self._lock:
            self._workspace_validator = validator

    # ==================== 內部驗證與範圍守衛 ====================

    def _validate_workspace_scope(self, workspace_id: Optional[str]) -> Optional[str]:
        if workspace_id is None:
            return None
        wid = str(workspace_id).strip()
        if not wid:
            return None
        if not is_valid_workspace_id(wid):
            raise TaxonomyValidationError(f"無效或不安全的 workspace_id：{workspace_id!r}")
        if self._workspace_validator is not None and not self._workspace_validator(wid):
            raise TaxonomyValidationError(f"目標學習資料夾不存在或已停用：{wid}")
        return wid

    @staticmethod
    def _validate_name(raw_name: Any, label: str = "名稱") -> str:
        clean = normalize_display_name(raw_name)
        if not clean:
            raise TaxonomyValidationError(f"{label}不得為空")
        if len(clean) > MAX_NAME_LENGTH:
            raise TaxonomyValidationError(f"{label}長度不得超過 {MAX_NAME_LENGTH} 字元")
        if is_placeholder_label(clean):
            raise TaxonomyValidationError(f"{label}不可使用系統佔位詞：{clean!r}")
        return clean

    @staticmethod
    def _validate_description(raw_desc: Any) -> str:
        clean = str(raw_desc or "").strip()
        if len(clean) > MAX_DESCRIPTION_LENGTH:
            raise TaxonomyValidationError(f"說明長度不得超過 {MAX_DESCRIPTION_LENGTH} 字元")
        return clean

    @staticmethod
    def _validate_depth(raw_depth: Any) -> str:
        depth = str(raw_depth or "simple").strip().lower()
        if depth not in VALID_TAXONOMY_DEPTHS:
            raise TaxonomyValidationError(
                f"無效的分類深度：{raw_depth!r}（僅支援 {', '.join(VALID_TAXONOMY_DEPTHS)}）"
            )
        return depth

    @staticmethod
    def _subject_all_keys(entry: Dict[str, Any]) -> Set[str]:
        keys: Set[str] = set()
        ck = normalize_canonical_key(entry.get("canonical_key") or entry.get("name"))
        if ck:
            keys.add(ck)
        for al in (entry.get("aliases") or []):
            ak = normalize_canonical_key(al)
            if ak:
                keys.add(ak)
        return keys

    def _ensure_subject_names_unique_in_scope(
        self,
        candidate_name: str,
        candidate_aliases: List[str],
        *,
        workspace_id: Optional[str],
        owner_user_id: Optional[str] = None,
        exclude_subject_id: Optional[str] = None,
    ) -> None:
        """確保同 (owner_user_id, scope_key) 內，新科目名稱與別名皆不與現有 active 科目衝突"""
        target_scope = make_scope_key(workspace_id)
        candidate_keys = {normalize_canonical_key(candidate_name)} | {
            normalize_canonical_key(a) for a in candidate_aliases if normalize_canonical_key(a)
        }
        entries = self._repository.list_subject_index_entries(include_deleted=False)
        for entry in entries:
            if entry.get("status") != "active":
                continue
            if exclude_subject_id and entry.get("subject_id") == exclude_subject_id:
                continue
            if entry.get("owner_user_id") != owner_user_id:
                continue
            if make_scope_key(entry.get("workspace_id")) != target_scope:
                continue
            existing_keys = self._subject_all_keys(entry)
            overlap = candidate_keys & existing_keys
            if overlap:
                raise TaxonomyConflictError(
                    f"相同範圍內已存在同名或別名重疊之進行中科目：「{entry.get('name')}」"
                )

    def _load_active_bundle_or_raise(
        self,
        subject_id: str,
        *,
        allow_archived: bool = False,
    ) -> Dict[str, Any]:
        sid = str(subject_id or "").strip()
        if not is_valid_taxonomy_id(sid):
            raise TaxonomyValidationError(f"無效的 subject_id：{subject_id!r}")
        bundle = self._repository.load_subject_bundle(sid)
        if bundle is None:
            raise TaxonomyNotFoundError(f"找不到科目：{sid}")
        status = bundle["subject"].get("status")
        if status == "deleted" or bundle["subject"].get("deleted_at"):
            raise TaxonomyValidationError("該科目已刪除，無法進行此操作")
        if status == "archived" and not allow_archived:
            raise TaxonomyValidationError("該科目已封存，請先還原後再操作")
        return copy.deepcopy(bundle)

    # ==================== 1. Subject CRUD 與深度管理 ====================

    def create_subject(
        self,
        name: str,
        *,
        workspace_id: Optional[str] = None,
        taxonomy_depth: str = "simple",
        aliases: Optional[List[str]] = None,
        description: str = "",
        sort_order: int = 0,
        subject_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """建立獨立科目節點（預設簡單模式 simple，不強制建立章節或概念）"""
        clean_name = self._validate_name(name, "科目名稱")
        clean_ws = self._validate_workspace_scope(workspace_id)
        clean_depth = self._validate_depth(taxonomy_depth)
        clean_desc = self._validate_description(description)
        clean_aliases = normalize_aliases(aliases, exclude_name=clean_name)

        if not isinstance(sort_order, int) or isinstance(sort_order, bool):
            raise TaxonomyValidationError(f"sort_order 必須為整數：{sort_order!r}")

        sid = (subject_id or new_taxonomy_id("subj")).strip()
        if not is_valid_taxonomy_id(sid):
            raise TaxonomyValidationError(f"無效或不安全的 subject_id：{subject_id!r}")

        owner_clean = (
            str(owner_user_id).strip()
            if owner_user_id is not None and str(owner_user_id).strip()
            else None
        )

        with self._lock:
            self._ensure_subject_names_unique_in_scope(
                clean_name,
                clean_aliases,
                workspace_id=clean_ws,
                owner_user_id=owner_clean,
            )
            now = utc_now_iso()
            subj = build_subject_node({
                "subject_id": sid,
                "workspace_id": clean_ws,
                "owner_user_id": owner_clean,
                "name": clean_name,
                "aliases": clean_aliases,
                "taxonomy_depth": clean_depth,
                "description": clean_desc,
                "sort_order": sort_order,
                "status": "active",
                "created_at": now,
                "updated_at": now,
            })
            bundle = build_subject_bundle(subj, chapters=[], concepts=[])
            try:
                save_info = self._repository.create_subject_bundle(bundle)
            except DuplicateTaxonomyIdError as exc:
                raise TaxonomyConflictError(str(exc)) from exc
            except ValueError as exc:
                raise TaxonomyValidationError(str(exc)) from exc

        return {
            "subject": copy.deepcopy(bundle["subject"]),
            "save_info": save_info,
        }

    def get_subject(
        self,
        subject_id: str,
        *,
        include_deleted: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """查詢單一科目節點"""
        bundle = self.get_subject_bundle(subject_id, include_deleted=include_deleted)
        if bundle is None:
            return None
        return copy.deepcopy(bundle["subject"])

    def get_subject_bundle(
        self,
        subject_id: str,
        *,
        include_deleted: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """查詢完整科目主檔（含 chapters 與 concepts）"""
        sid = str(subject_id or "").strip()
        if not is_valid_taxonomy_id(sid):
            return None
        bundle = self._repository.load_subject_bundle(sid)
        if bundle is None:
            return None
        subj = bundle["subject"]
        if not include_deleted and (subj.get("status") == "deleted" or subj.get("deleted_at")):
            return None
        return copy.deepcopy(bundle)

    def list_subjects(
        self,
        *,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        include_archived: bool = False,
        include_deleted: bool = False,
        status: Optional[str] = None,
        owner_user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """列出指定範圍的科目摘要清單（嚴格區分全域與 Workspace）"""
        if global_only and workspace_id is not None and str(workspace_id).strip():
            raise TaxonomyValidationError("不可同時指定 global_only=True 與 workspace_id")

        if status is not None and status not in VALID_NODE_STATUSES:
            raise TaxonomyValidationError(f"無效的 status 篩選：{status!r}")

        clean_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None
        if clean_ws is not None and not is_valid_workspace_id(clean_ws):
            raise TaxonomyValidationError(f"無效或不安全的 workspace_id：{workspace_id!r}")

        entries = self._repository.list_subject_index_entries(
            include_deleted=include_deleted or (status == "deleted")
        )

        if status is not None:
            entries = [e for e in entries if e.get("status") == status]
        else:
            allowed = {"active"}
            if include_archived:
                allowed.add("archived")
            if include_deleted:
                allowed.add("deleted")
            entries = [e for e in entries if e.get("status") in allowed]

        if global_only:
            entries = [e for e in entries if e.get("workspace_id") is None]
        elif clean_ws is not None:
            entries = [e for e in entries if e.get("workspace_id") == clean_ws]

        if owner_user_id is not None:
            entries = [e for e in entries if e.get("owner_user_id") == owner_user_id]

        return [copy.deepcopy(e) for e in entries]

    def update_subject(
        self,
        subject_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        aliases: Optional[List[str]] = None,
        taxonomy_depth: Optional[str] = None,
        sort_order: Optional[int] = None,
        preserve_old_name_as_alias: bool = True,
    ) -> Dict[str, Any]:
        """更新科目資訊（改名預設保留舊名為別名，避免舊資料斷鏈；改深度不刪除既有下層節點）"""
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            subj = bundle["subject"]

            old_name = subj["name"]
            new_name = self._validate_name(name, "科目名稱") if name is not None else old_name
            new_desc = self._validate_description(description) if description is not None else subj.get("description", "")
            new_depth = self._validate_depth(taxonomy_depth) if taxonomy_depth is not None else subj["taxonomy_depth"]

            if sort_order is not None:
                if not isinstance(sort_order, int) or isinstance(sort_order, bool):
                    raise TaxonomyValidationError(f"sort_order 必須為整數：{sort_order!r}")
                new_sort = sort_order
            else:
                new_sort = subj.get("sort_order", 0)

            base_aliases = list(aliases) if aliases is not None else list(subj.get("aliases") or [])
            if (
                name is not None
                and preserve_old_name_as_alias
                and normalize_canonical_key(old_name) != normalize_canonical_key(new_name)
            ):
                base_aliases.append(old_name)
            new_aliases = normalize_aliases(base_aliases, exclude_name=new_name)

            self._ensure_subject_names_unique_in_scope(
                new_name,
                new_aliases,
                workspace_id=subj.get("workspace_id"),
                owner_user_id=subj.get("owner_user_id"),
                exclude_subject_id=subj["subject_id"],
            )

            subj["name"] = new_name
            subj["canonical_key"] = normalize_canonical_key(new_name)
            subj["aliases"] = new_aliases
            subj["description"] = new_desc
            subj["taxonomy_depth"] = new_depth
            subj["sort_order"] = new_sort
            subj["updated_at"] = utc_now_iso()

            updated_bundle = build_subject_bundle(
                subj,
                chapters=bundle.get("chapters"),
                concepts=bundle.get("concepts"),
            )
            save_info = self._repository.save_subject_bundle(updated_bundle)

        active_ch_count = sum(1 for c in updated_bundle["chapters"] if c.get("status") == "active")
        active_co_count = sum(1 for c in updated_bundle["concepts"] if c.get("status") == "active")
        return {
            "subject": copy.deepcopy(updated_bundle["subject"]),
            "preserved_chapter_count": active_ch_count,
            "preserved_concept_count": active_co_count,
            "save_info": save_info,
        }

    def set_taxonomy_depth(self, subject_id: str, taxonomy_depth: str) -> Dict[str, Any]:
        """切換單一科目的分類深度（simple / chapter / full），100% 無損保留所有既有章節與概念"""
        return self.update_subject(subject_id, taxonomy_depth=taxonomy_depth)

    def add_subject_alias(self, subject_id: str, alias: str) -> Dict[str, Any]:
        """為科目新增一個別名（不可與同範圍其他科目衝突）"""
        clean_alias = self._validate_name(alias, "科目別名")
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            existing = list(bundle["subject"].get("aliases") or [])
            existing.append(clean_alias)
            return self.update_subject(subject_id, aliases=existing)

    def remove_subject_alias(self, subject_id: str, alias: str) -> Dict[str, Any]:
        """移除科目指定別名"""
        target_key = normalize_canonical_key(alias)
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            remaining = [
                a for a in (bundle["subject"].get("aliases") or [])
                if normalize_canonical_key(a) != target_key
            ]
            return self.update_subject(subject_id, aliases=remaining)

    def archive_subject(self, subject_id: str) -> Dict[str, Any]:
        """封存科目（保留所有章節與概念）"""
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id, allow_archived=True)
            subj = bundle["subject"]
            if subj.get("status") == "archived" and subj.get("archived_at"):
                return {"subject": copy.deepcopy(subj), "save_info": None}
            now = utc_now_iso()
            subj["status"] = "archived"
            subj["archived_at"] = now
            subj["deleted_at"] = None
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=bundle["chapters"], concepts=bundle["concepts"])
            save_info = self._repository.save_subject_bundle(updated)
            return {"subject": copy.deepcopy(updated["subject"]), "save_info": save_info}

    def restore_subject(self, subject_id: str) -> Dict[str, Any]:
        """還原已封存科目（還原前重新檢核同範圍名稱與別名唯一性）"""
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id, allow_archived=True)
            subj = bundle["subject"]
            if subj.get("status") == "active":
                return {"subject": copy.deepcopy(subj), "save_info": None}
            self._ensure_subject_names_unique_in_scope(
                subj["name"],
                list(subj.get("aliases") or []),
                workspace_id=subj.get("workspace_id"),
                owner_user_id=subj.get("owner_user_id"),
                exclude_subject_id=subj["subject_id"],
            )
            now = utc_now_iso()
            subj["status"] = "active"
            subj["archived_at"] = None
            subj["deleted_at"] = None
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=bundle["chapters"], concepts=bundle["concepts"])
            save_info = self._repository.save_subject_bundle(updated)
            return {"subject": copy.deepcopy(updated["subject"]), "save_info": save_info}

    def delete_subject(self, subject_id: str) -> Dict[str, Any]:
        """非破壞性軟刪除科目（絕不刪除實體教材、考卷、對話或練習紀錄）"""
        with self._lock:
            sid = str(subject_id or "").strip()
            if not is_valid_taxonomy_id(sid):
                raise TaxonomyValidationError(f"無效的 subject_id：{subject_id!r}")
            bundle = self._repository.load_subject_bundle(sid)
            if bundle is None:
                raise TaxonomyNotFoundError(f"找不到科目：{sid}")
            bundle = copy.deepcopy(bundle)
            subj = bundle["subject"]
            if subj.get("status") == "deleted" and subj.get("deleted_at"):
                return {"subject": copy.deepcopy(subj), "save_info": None}
            now = utc_now_iso()
            subj["status"] = "deleted"
            subj["deleted_at"] = now
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=bundle["chapters"], concepts=bundle["concepts"])
            save_info = self._repository.save_subject_bundle(updated)
            return {"subject": copy.deepcopy(updated["subject"]), "save_info": save_info}

    # ==================== 2. Chapter CRUD（Layer 2，可選） ====================

    def create_chapter(
        self,
        subject_id: str,
        name: str,
        *,
        aliases: Optional[List[str]] = None,
        order_index: Optional[int] = None,
        description: str = "",
        linked_material_ids: Optional[List[str]] = None,
        source: str = "user",
        chapter_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """在指定科目下建立章節節點（不強迫改變科目深度；同科目內名稱唯一）"""
        clean_name = self._validate_name(name, "章節名稱")
        clean_desc = self._validate_description(description)
        clean_aliases = normalize_aliases(aliases, exclude_name=clean_name)
        clean_source = str(source or "user").strip().lower()
        if clean_source not in VALID_NODE_SOURCES:
            raise TaxonomyValidationError(f"無效的 source：{source!r}")

        cid = (chapter_id or new_taxonomy_id("chap")).strip()
        if not is_valid_taxonomy_id(cid):
            raise TaxonomyValidationError(f"無效或不安全的 chapter_id：{chapter_id!r}")

        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            subj = bundle["subject"]
            chapters = bundle["chapters"]

            target_key = normalize_canonical_key(clean_name)
            for existing in chapters:
                if existing.get("chapter_id") == cid:
                    raise TaxonomyConflictError(f"chapter_id 已存在：{cid}")
                if existing.get("status") == "active" and existing.get("canonical_key") == target_key:
                    raise TaxonomyConflictError(
                        f"科目「{subj['name']}」中已存在同名章節：「{clean_name}」"
                    )

            if order_index is None:
                active_orders = [
                    int(c.get("order_index", 0)) for c in chapters if c.get("status") == "active"
                ]
                computed_order = (max(active_orders) + 1) if active_orders else 1
            else:
                if not isinstance(order_index, int) or isinstance(order_index, bool):
                    raise TaxonomyValidationError(f"order_index 必須為整數：{order_index!r}")
                computed_order = order_index

            now = utc_now_iso()
            chap = build_chapter_node({
                "chapter_id": cid,
                "subject_id": subj["subject_id"],
                "workspace_id": subj.get("workspace_id"),
                "name": clean_name,
                "aliases": clean_aliases,
                "order_index": computed_order,
                "description": clean_desc,
                "linked_material_ids": linked_material_ids or [],
                "source": clean_source,
                "status": "active",
                "created_at": now,
                "updated_at": now,
            })
            chapters.append(chap)
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=chapters, concepts=bundle["concepts"])
            save_info = self._repository.save_subject_bundle(updated)

        return {"chapter": copy.deepcopy(chap), "save_info": save_info}

    def list_chapters(
        self,
        subject_id: str,
        *,
        include_deleted: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出指定科目底下的章節（依 order_index 排序）"""
        bundle = self.get_subject_bundle(subject_id, include_deleted=include_deleted)
        if bundle is None:
            return []
        items = [
            copy.deepcopy(c)
            for c in bundle.get("chapters") or []
            if include_deleted or (c.get("status") != "deleted" and not c.get("deleted_at"))
        ]
        items.sort(key=lambda c: (int(c.get("order_index", 0)), str(c.get("created_at", "")), c.get("chapter_id", "")))
        return items

    def update_chapter(
        self,
        subject_id: str,
        chapter_id: str,
        *,
        name: Optional[str] = None,
        aliases: Optional[List[str]] = None,
        order_index: Optional[int] = None,
        description: Optional[str] = None,
        linked_material_ids: Optional[List[str]] = None,
        preserve_old_name_as_alias: bool = True,
    ) -> Dict[str, Any]:
        """更新指定章節名稱、別名、排序或關聯教材"""
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            subj = bundle["subject"]
            chapters = bundle["chapters"]
            target = next((c for c in chapters if c.get("chapter_id") == chapter_id), None)
            if target is None or target.get("status") == "deleted":
                raise TaxonomyNotFoundError(f"找不到章節：{chapter_id}")

            old_name = target["name"]
            new_name = self._validate_name(name, "章節名稱") if name is not None else old_name
            new_ck = normalize_canonical_key(new_name)
            for other in chapters:
                if other.get("chapter_id") == chapter_id or other.get("status") != "active":
                    continue
                if other.get("canonical_key") == new_ck:
                    raise TaxonomyConflictError(f"同科目已存在同名章節：「{new_name}」")

            base_aliases = list(aliases) if aliases is not None else list(target.get("aliases") or [])
            if (
                name is not None
                and preserve_old_name_as_alias
                and normalize_canonical_key(old_name) != new_ck
            ):
                base_aliases.append(old_name)
            target["name"] = new_name
            target["canonical_key"] = new_ck
            target["aliases"] = normalize_aliases(base_aliases, exclude_name=new_name)

            if order_index is not None:
                if not isinstance(order_index, int) or isinstance(order_index, bool):
                    raise TaxonomyValidationError(f"order_index 必須為整數：{order_index!r}")
                target["order_index"] = order_index
            if description is not None:
                target["description"] = self._validate_description(description)
            if linked_material_ids is not None:
                target["linked_material_ids"] = list(linked_material_ids)

            now = utc_now_iso()
            target["updated_at"] = now
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=chapters, concepts=bundle["concepts"])
            save_info = self._repository.save_subject_bundle(updated)

        updated_ch = next(c for c in updated["chapters"] if c["chapter_id"] == chapter_id)
        return {"chapter": copy.deepcopy(updated_ch), "save_info": save_info}

    def reorder_chapters(self, subject_id: str, ordered_chapter_ids: List[str]) -> Dict[str, Any]:
        """重新排列科目下章節的順序"""
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            subj = bundle["subject"]
            chapters = bundle["chapters"]
            order_map = {cid: idx + 1 for idx, cid in enumerate(ordered_chapter_ids)}
            next_order = len(ordered_chapter_ids) + 1
            now = utc_now_iso()
            for ch in chapters:
                if ch.get("status") != "active":
                    continue
                cid = ch["chapter_id"]
                if cid in order_map:
                    ch["order_index"] = order_map[cid]
                else:
                    ch["order_index"] = next_order
                    next_order += 1
                ch["updated_at"] = now
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=chapters, concepts=bundle["concepts"])
            save_info = self._repository.save_subject_bundle(updated)
        return {"chapters": self.list_chapters(subject_id), "save_info": save_info}

    def delete_chapter(
        self,
        subject_id: str,
        chapter_id: str,
        *,
        detach_concepts: bool = True,
    ) -> Dict[str, Any]:
        """軟刪除章節；預設將原本歸屬於該章節的概念安全解綁為 chapter_id=None（絕不連帶刪除概念）"""
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            subj = bundle["subject"]
            chapters = bundle["chapters"]
            concepts = bundle["concepts"]
            target = next((c for c in chapters if c.get("chapter_id") == chapter_id), None)
            if target is None:
                raise TaxonomyNotFoundError(f"找不到章節：{chapter_id}")

            now = utc_now_iso()
            target["status"] = "deleted"
            target["deleted_at"] = now
            target["updated_at"] = now

            detached_concept_ids: List[str] = []
            if detach_concepts:
                for co in concepts:
                    if co.get("chapter_id") == chapter_id and co.get("status") != "deleted":
                        co["chapter_id"] = None
                        co["updated_at"] = now
                        detached_concept_ids.append(co["concept_id"])

            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=chapters, concepts=concepts)
            save_info = self._repository.save_subject_bundle(updated)

        return {
            "chapter": copy.deepcopy(target),
            "detached_concept_ids": detached_concept_ids,
            "save_info": save_info,
        }

    # ==================== 3. Concept CRUD（Layer 3，允許 chapter_id=None） ====================

    def create_concept(
        self,
        subject_id: str,
        name: str,
        *,
        chapter_id: Optional[str] = None,
        aliases: Optional[List[str]] = None,
        description: str = "",
        source: str = "user",
        concept_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """在指定科目下建立知識概念（明確允許 chapter_id=None；禁止掛到其他科目的章節）"""
        clean_name = self._validate_name(name, "知識概念名稱")
        clean_desc = self._validate_description(description)
        clean_aliases = normalize_aliases(aliases, exclude_name=clean_name)
        clean_source = str(source or "user").strip().lower()
        if clean_source not in VALID_NODE_SOURCES:
            raise TaxonomyValidationError(f"無效的 source：{source!r}")

        coid = (concept_id or new_taxonomy_id("conc")).strip()
        if not is_valid_taxonomy_id(coid):
            raise TaxonomyValidationError(f"無效或不安全的 concept_id：{concept_id!r}")

        clean_chap_id = str(chapter_id).strip() if chapter_id is not None and str(chapter_id).strip() else None

        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            subj = bundle["subject"]
            chapters = bundle["chapters"]
            concepts = bundle["concepts"]

            if clean_chap_id is not None:
                ch_obj = next(
                    (c for c in chapters if c.get("chapter_id") == clean_chap_id and c.get("status") == "active"),
                    None,
                )
                if ch_obj is None:
                    raise TaxonomyValidationError(
                        f"章節 {clean_chap_id!r} 不存在於科目「{subj['name']}」中或已停用（禁止跨科目掛載）"
                    )

            target_key = normalize_canonical_key(clean_name)
            for existing in concepts:
                if existing.get("concept_id") == coid:
                    raise TaxonomyConflictError(f"concept_id 已存在：{coid}")
                if existing.get("status") == "active" and existing.get("canonical_key") == target_key:
                    raise TaxonomyConflictError(
                        f"科目「{subj['name']}」中已存在同名知識概念：「{clean_name}」"
                    )

            now = utc_now_iso()
            conc = build_concept_node({
                "concept_id": coid,
                "subject_id": subj["subject_id"],
                "chapter_id": clean_chap_id,
                "workspace_id": subj.get("workspace_id"),
                "name": clean_name,
                "aliases": clean_aliases,
                "description": clean_desc,
                "source": clean_source,
                "status": "active",
                "created_at": now,
                "updated_at": now,
            })
            concepts.append(conc)
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=chapters, concepts=concepts)
            save_info = self._repository.save_subject_bundle(updated)

        return {"concept": copy.deepcopy(conc), "save_info": save_info}

    def list_concepts(
        self,
        subject_id: str,
        *,
        chapter_id: Optional[str] = None,
        unassigned_only: bool = False,
        include_deleted: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出指定科目底下的知識概念（可篩選特定章節或僅查無章節直屬概念）"""
        if unassigned_only and chapter_id is not None:
            raise TaxonomyValidationError("不可同時指定 unassigned_only=True 與 chapter_id")
        bundle = self.get_subject_bundle(subject_id, include_deleted=include_deleted)
        if bundle is None:
            return []
        items = [
            copy.deepcopy(c)
            for c in bundle.get("concepts") or []
            if include_deleted or (c.get("status") != "deleted" and not c.get("deleted_at"))
        ]
        if unassigned_only:
            items = [c for c in items if c.get("chapter_id") is None]
        elif chapter_id is not None:
            items = [c for c in items if c.get("chapter_id") == chapter_id]
        items.sort(key=lambda c: (str(c.get("canonical_key", "")), c.get("concept_id", "")))
        return items

    def update_concept(
        self,
        subject_id: str,
        concept_id: str,
        *,
        name: Optional[str] = None,
        chapter_id: Any = _UNSET,
        aliases: Optional[List[str]] = None,
        description: Optional[str] = None,
        preserve_old_name_as_alias: bool = True,
    ) -> Dict[str, Any]:
        """更新知識概念（傳入 chapter_id=None 可顯式解除章節歸屬，保留為科目直屬概念）"""
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            subj = bundle["subject"]
            chapters = bundle["chapters"]
            concepts = bundle["concepts"]

            target = next((c for c in concepts if c.get("concept_id") == concept_id), None)
            if target is None or target.get("status") == "deleted":
                raise TaxonomyNotFoundError(f"找不到知識概念：{concept_id}")

            old_name = target["name"]
            new_name = self._validate_name(name, "知識概念名稱") if name is not None else old_name
            new_ck = normalize_canonical_key(new_name)
            for other in concepts:
                if other.get("concept_id") == concept_id or other.get("status") != "active":
                    continue
                if other.get("canonical_key") == new_ck:
                    raise TaxonomyConflictError(f"同科目已存在同名知識概念：「{new_name}」")

            if chapter_id is not _UNSET:
                if chapter_id is None or not str(chapter_id).strip():
                    target["chapter_id"] = None
                else:
                    clean_chap = str(chapter_id).strip()
                    ch_obj = next(
                        (c for c in chapters if c.get("chapter_id") == clean_chap and c.get("status") == "active"),
                        None,
                    )
                    if ch_obj is None:
                        raise TaxonomyValidationError(
                            f"章節 {clean_chap!r} 不存在於科目「{subj['name']}」中或已停用"
                        )
                    target["chapter_id"] = clean_chap

            base_aliases = list(aliases) if aliases is not None else list(target.get("aliases") or [])
            if (
                name is not None
                and preserve_old_name_as_alias
                and normalize_canonical_key(old_name) != new_ck
            ):
                base_aliases.append(old_name)
            target["name"] = new_name
            target["canonical_key"] = new_ck
            target["aliases"] = normalize_aliases(base_aliases, exclude_name=new_name)

            if description is not None:
                target["description"] = self._validate_description(description)

            now = utc_now_iso()
            target["updated_at"] = now
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=chapters, concepts=concepts)
            save_info = self._repository.save_subject_bundle(updated)

        updated_co = next(c for c in updated["concepts"] if c["concept_id"] == concept_id)
        return {"concept": copy.deepcopy(updated_co), "save_info": save_info}

    def assign_concept_chapter(
        self,
        subject_id: str,
        concept_id: str,
        chapter_id: Optional[str],
    ) -> Dict[str, Any]:
        """將概念指派至同科目章節，或傳入 None 解綁為科目直屬概念"""
        return self.update_concept(subject_id, concept_id, chapter_id=chapter_id)

    def delete_concept(self, subject_id: str, concept_id: str) -> Dict[str, Any]:
        """軟刪除知識概念"""
        with self._lock:
            bundle = self._load_active_bundle_or_raise(subject_id)
            subj = bundle["subject"]
            concepts = bundle["concepts"]
            target = next((c for c in concepts if c.get("concept_id") == concept_id), None)
            if target is None:
                raise TaxonomyNotFoundError(f"找不到知識概念：{concept_id}")
            now = utc_now_iso()
            target["status"] = "deleted"
            target["deleted_at"] = now
            target["updated_at"] = now
            subj["updated_at"] = now
            updated = build_subject_bundle(subj, chapters=bundle["chapters"], concepts=concepts)
            save_info = self._repository.save_subject_bundle(updated)
        return {"concept": copy.deepcopy(target), "save_info": save_info}

    # ==================== 4. AI 建議管理（與正式分類物理隔離） ====================

    def create_suggestion(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """保存待確認 AI 分類建議（status 強制為 pending；絕不自動修改任何已確認分類節點）"""
        if not isinstance(data, dict):
            raise TaxonomyValidationError("建議資料必須為 dict")
        payload = dict(data)
        payload["status"] = "pending"
        payload["resolved_at"] = None
        if payload.get("workspace_id") is not None:
            payload["workspace_id"] = self._validate_workspace_scope(payload.get("workspace_id"))

        sugg = build_taxonomy_suggestion(payload)
        with self._lock:
            try:
                save_info = self._repository.save_suggestion(sugg, create_only=True)
            except DuplicateTaxonomyIdError as exc:
                raise TaxonomyConflictError(str(exc)) from exc
            except ValueError as exc:
                raise TaxonomyValidationError(str(exc)) from exc
        return {"suggestion": copy.deepcopy(sugg), "save_info": save_info}

    def get_suggestion(self, suggestion_id: str) -> Optional[Dict[str, Any]]:
        sid = str(suggestion_id or "").strip()
        if not is_valid_taxonomy_id(sid):
            return None
        sugg = self._repository.load_suggestion(sid)
        return copy.deepcopy(sugg) if sugg is not None else None

    def list_suggestions(
        self,
        *,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        status: Optional[str] = None,
        target_type: Optional[str] = None,
        target_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """列出符合條件之 AI 分類建議摘要"""
        if global_only and workspace_id is not None and str(workspace_id).strip():
            raise TaxonomyValidationError("不可同時指定 global_only=True 與 workspace_id")
        if status is not None and status not in VALID_SUGGESTION_STATUSES:
            raise TaxonomyValidationError(f"無效的 suggestion status：{status!r}")

        clean_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None
        entries = self._repository.list_suggestion_index_entries()
        if global_only:
            entries = [e for e in entries if e.get("workspace_id") is None]
        elif clean_ws is not None:
            entries = [e for e in entries if e.get("workspace_id") == clean_ws]
        if status is not None:
            entries = [e for e in entries if e.get("status") == status]
        if target_type is not None:
            tt = str(target_type).strip().lower()
            entries = [e for e in entries if e.get("target_type") == tt]
        if target_id is not None:
            tid = str(target_id).strip()
            entries = [e for e in entries if e.get("target_id") == tid]
        return [copy.deepcopy(e) for e in entries]

    def review_suggestion(
        self,
        suggestion_id: str,
        decision: str,
        *,
        target_subject_id: Optional[str] = None,
        subject_name_override: Optional[str] = None,
        chapter_names_override: Optional[List[str]] = None,
        concept_names_override: Optional[List[str]] = None,
        resolution_note: str = "",
    ) -> Dict[str, Any]:
        """人工審核 AI 分類建議（accepted / modified / rejected）。
        - rejected：不建立亦不修改任何科目、章節或概念節點。
        - accepted / modified：將使用者確認之節點寫入正式分類並回傳 confirmed TaxonomyBinding。
        """
        dec = str(decision or "").strip().lower()
        if dec not in ("accepted", "modified", "rejected"):
            raise TaxonomyValidationError(f"無效的審核決策：{decision!r}（僅支援 accepted / modified / rejected）")

        with self._lock:
            sugg = self._repository.load_suggestion(suggestion_id)
            if sugg is None:
                raise TaxonomyNotFoundError(f"找不到分類建議：{suggestion_id}")
            sugg = copy.deepcopy(sugg)
            if sugg.get("status") != "pending":
                raise TaxonomyValidationError(f"該建議已處理完成（目前狀態：{sugg.get('status')}）")

            now = utc_now_iso()
            if dec == "rejected":
                sugg["status"] = "rejected"
                sugg["resolved_at"] = now
                sugg["updated_at"] = now
                sugg["resolution_note"] = str(resolution_note or "").strip()
                save_info = self._repository.save_suggestion(sugg)
                return {
                    "suggestion": copy.deepcopy(sugg),
                    "confirmed_binding": None,
                    "created_nodes": {"subject_id": None, "chapter_ids": [], "concept_ids": []},
                    "save_info": save_info,
                }

            # accepted 或 modified：解析／建立目標科目、章節與概念
            node_source = "user" if dec == "modified" else "ai_confirmed"
            ws_id = sugg.get("workspace_id")
            created_subject_id: Optional[str] = None
            created_chapter_ids: List[str] = []
            created_concept_ids: List[str] = []

            subj_bundle = self._resolve_or_create_subject_for_review(
                ws_id=ws_id,
                target_subject_id=target_subject_id or sugg.get("proposed_subject_id"),
                subject_name=subject_name_override or sugg.get("proposed_subject_name") or "",
            )
            subj_obj = subj_bundle["subject"]
            if subj_bundle.get("_just_created"):
                created_subject_id = subj_obj["subject_id"]

            # 處理確認的章節清單
            raw_chapters = (
                [{"name": n} for n in chapter_names_override]
                if chapter_names_override is not None
                else list(sugg.get("proposed_chapters") or [])
            )
            confirmed_chapter_id: Optional[str] = None
            confirmed_chapter_name = ""
            chapter_name_to_id: Dict[str, str] = {
                c["canonical_key"]: c["chapter_id"]
                for c in self.list_chapters(subj_obj["subject_id"])
            }
            for item in raw_chapters:
                cname = normalize_display_name(item.get("name") if isinstance(item, dict) else item)
                ckey = normalize_canonical_key(cname)
                if not ckey or is_placeholder_label(cname):
                    continue
                if ckey in chapter_name_to_id:
                    cid = chapter_name_to_id[ckey]
                else:
                    res = self.create_chapter(subj_obj["subject_id"], cname, source=node_source)
                    cid = res["chapter"]["chapter_id"]
                    chapter_name_to_id[ckey] = cid
                    created_chapter_ids.append(cid)
                if confirmed_chapter_id is None:
                    confirmed_chapter_id = cid
                    confirmed_chapter_name = cname

            # 處理確認的概念清單（允許 chapter_id = None）
            raw_concepts = (
                [{"name": n} for n in concept_names_override]
                if concept_names_override is not None
                else list(sugg.get("proposed_concepts") or [])
            )
            existing_concepts = {
                c["canonical_key"]: c
                for c in self.list_concepts(subj_obj["subject_id"])
            }
            confirmed_concept_ids: List[str] = []
            confirmed_concept_names: List[str] = []
            for item in raw_concepts:
                if isinstance(item, dict):
                    con_name = normalize_display_name(item.get("name"))
                    ch_ref_name = normalize_display_name(item.get("chapter_name_ref"))
                    target_ch_id = chapter_name_to_id.get(normalize_canonical_key(ch_ref_name)) or confirmed_chapter_id
                else:
                    con_name = normalize_display_name(item)
                    target_ch_id = confirmed_chapter_id
                con_key = normalize_canonical_key(con_name)
                if not con_key or is_placeholder_label(con_name):
                    continue
                if con_key in existing_concepts:
                    cobj = existing_concepts[con_key]
                else:
                    res = self.create_concept(
                        subj_obj["subject_id"],
                        con_name,
                        chapter_id=target_ch_id,
                        source=node_source,
                    )
                    cobj = res["concept"]
                    existing_concepts[con_key] = cobj
                    created_concept_ids.append(cobj["concept_id"])
                if cobj["concept_id"] not in confirmed_concept_ids:
                    confirmed_concept_ids.append(cobj["concept_id"])
                    confirmed_concept_names.append(cobj["name"])

            sugg["status"] = dec
            sugg["resolved_at"] = now
            sugg["updated_at"] = now
            sugg["resolution_note"] = str(resolution_note or "").strip()
            save_info = self._repository.save_suggestion(sugg)

            binding = build_taxonomy_binding({
                "workspace_id": ws_id,
                "subject_id": subj_obj["subject_id"],
                "subject_name": subj_obj["name"],
                "chapter_id": confirmed_chapter_id,
                "chapter_name": confirmed_chapter_name,
                "concept_ids": confirmed_concept_ids,
                "concept_names": confirmed_concept_names,
                "classification_status": "confirmed",
                "classification_source": "user" if dec == "modified" else "ai_confirmed",
                "is_user_locked": dec == "modified",
                "pending_suggestion_id": None,
                "updated_at": now,
            })

            return {
                "suggestion": copy.deepcopy(sugg),
                "confirmed_binding": binding,
                "created_nodes": {
                    "subject_id": created_subject_id,
                    "chapter_ids": created_chapter_ids,
                    "concept_ids": created_concept_ids,
                },
                "save_info": save_info,
            }

    def _resolve_or_create_subject_for_review(
        self,
        *,
        ws_id: Optional[str],
        target_subject_id: Optional[str],
        subject_name: str,
    ) -> Dict[str, Any]:
        if target_subject_id:
            existing = self.get_subject_bundle(target_subject_id)
            if existing is not None:
                if existing["subject"].get("workspace_id") != ws_id:
                    raise TaxonomyValidationError("目標科目不屬於建議所屬的學習資料夾／全域範圍")
                return existing

        clean_name = self._validate_name(subject_name, "目標科目名稱")
        ck = normalize_canonical_key(clean_name)
        entries = self.list_subjects(
            workspace_id=ws_id,
            global_only=(ws_id is None),
            include_archived=False,
            include_deleted=False,
        )
        for e in entries:
            if ck in self._subject_all_keys(e):
                found = self.get_subject_bundle(e["subject_id"])
                if found is not None:
                    return found

        created = self.create_subject(clean_name, workspace_id=ws_id, taxonomy_depth="simple")
        bundle = self.get_subject_bundle(created["subject"]["subject_id"])
        assert bundle is not None
        bundle["_just_created"] = True
        return bundle

    # ==================== 5. 使用者主導之舊科目整併（預覽 → 原子套用） ====================

    def preview_subject_consolidation(
        self,
        legacy_subject_names: Iterable[str],
        *,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """嚴格唯讀：掃描既有科目名稱，提出建議整併之同名異體群組供使用者確認。
        - 僅依去除尾端學期序號（如「統計學(一)」與「統計學」）及精確詞根（如「統計學」與「統計」）分組提示。
        - 絕不執行任何磁碟寫入，絕不自動合併「數學」與「離散數學」。
        """
        clean_ws = self._validate_workspace_scope(workspace_id)
        counts: Dict[str, int] = {}
        display_by_key: Dict[str, str] = {}
        for raw in legacy_subject_names:
            name = normalize_display_name(raw)
            ck = normalize_canonical_key(name)
            if not ck or is_placeholder_label(name):
                continue
            counts[ck] = counts.get(ck, 0) + 1
            if ck not in display_by_key:
                display_by_key[ck] = name

        # 依去除尾端序號鍵 + 單字尾「學」字（僅限去除「學」後完全相等，避免「數學」與「離散數學」碰撞）分群
        clusters: Dict[str, List[str]] = {}
        for ck, disp in display_by_key.items():
            seq_key = normalize_legacy_subject_key(disp)
            root_key = seq_key[:-1] if (len(seq_key) >= 3 and seq_key.endswith("學")) else seq_key
            clusters.setdefault(root_key, []).append(disp)

        existing_subjects = self.list_subjects(
            workspace_id=clean_ws,
            global_only=(clean_ws is None),
        )
        existing_by_key: Dict[str, Dict[str, Any]] = {}
        for e in existing_subjects:
            for k in self._subject_all_keys(e):
                existing_by_key[k] = e

        candidate_groups: List[Dict[str, Any]] = []
        standalone_subjects: List[Dict[str, Any]] = []

        for root_key, names in sorted(clusters.items()):
            unique_names = sorted(names, key=lambda s: (-counts[normalize_canonical_key(s)], len(s), s))
            matched_existing = None
            for n in unique_names:
                hit = existing_by_key.get(normalize_canonical_key(n))
                if hit is not None:
                    matched_existing = hit
                    break

            # 挑選建議主名稱：優先已登記科目名，其次不帶括號序號且具「學」字之完整名稱
            suggested_canonical = (
                matched_existing["name"]
                if matched_existing is not None
                else sorted(
                    unique_names,
                    key=lambda s: (
                        "(" in s or "（" in s,
                        -len(s),
                        -counts[normalize_canonical_key(s)],
                    ),
                )[0]
            )
            item_info = {
                "cluster_key": root_key,
                "suggested_canonical_name": suggested_canonical,
                "existing_subject_id": matched_existing["subject_id"] if matched_existing else None,
                "variants": [
                    {"name": n, "record_count": counts[normalize_canonical_key(n)]}
                    for n in unique_names
                ],
                "total_records": sum(counts[normalize_canonical_key(n)] for n in unique_names),
                "requires_user_confirmation": True,
            }
            if len(unique_names) > 1:
                candidate_groups.append(item_info)
            else:
                standalone_subjects.append(item_info)

        return {
            "workspace_id": clean_ws,
            "scope_key": make_scope_key(clean_ws),
            "read_only_preview": True,
            "candidate_groups": candidate_groups,
            "standalone_subjects": standalone_subjects,
        }

    def apply_subject_consolidation(
        self,
        canonical_name: str,
        source_names: List[str],
        *,
        workspace_id: Optional[str] = None,
        target_subject_id: Optional[str] = None,
        taxonomy_depth: str = "simple",
    ) -> Dict[str, Any]:
        """使用者明確確認後，以原子寫入建立或更新單一 SubjectNode，並將確認的異體名稱登錄為 aliases。
        - 不修改亦不刪除任何既有舊資料檔；回傳權威 subject_id 與別名對照表供後續按需綁定。
        """
        clean_canonical = self._validate_name(canonical_name, "合併後科目名稱")
        clean_ws = self._validate_workspace_scope(workspace_id)
        clean_depth = self._validate_depth(taxonomy_depth)
        merged_aliases = normalize_aliases(source_names, exclude_name=clean_canonical)

        with self._lock:
            existing_target = None
            if target_subject_id:
                existing_target = self.get_subject_bundle(target_subject_id)
                if existing_target is None:
                    raise TaxonomyNotFoundError(f"找不到目標科目：{target_subject_id}")
                if existing_target["subject"].get("workspace_id") != clean_ws:
                    raise TaxonomyValidationError("目標科目與指定 Workspace 範圍不一致")
            else:
                ck = normalize_canonical_key(clean_canonical)
                for e in self.list_subjects(workspace_id=clean_ws, global_only=(clean_ws is None)):
                    if ck in self._subject_all_keys(e):
                        existing_target = self.get_subject_bundle(e["subject_id"])
                        break

            if existing_target is not None:
                subj = existing_target["subject"]
                combined_aliases = list(subj.get("aliases") or []) + merged_aliases
                res = self.update_subject(
                    subj["subject_id"],
                    name=clean_canonical,
                    aliases=combined_aliases,
                    preserve_old_name_as_alias=True,
                )
                subject_out = res["subject"]
                save_info = res["save_info"]
                action = "updated_existing_subject"
            else:
                res = self.create_subject(
                    clean_canonical,
                    workspace_id=clean_ws,
                    taxonomy_depth=clean_depth,
                    aliases=merged_aliases,
                )
                subject_out = res["subject"]
                save_info = res["save_info"]
                action = "created_consolidated_subject"

        return {
            "action": action,
            "subject": subject_out,
            "registered_aliases": list(subject_out.get("aliases") or []),
            "save_info": save_info,
        }
