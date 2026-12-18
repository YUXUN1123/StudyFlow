# src/data/workspace_service.py
"""學習資料夾（Learning Workspace）核心服務層（Phase 1F-1）

職責：
1. Workspace 建立、查詢、列表、重新命名、預留封存／還原與安全軟刪除。
2. 名稱唯一性規則：
   - 去除前後空白，不允許空名稱或純空白名稱。
   - 進行中（active）資料夾名稱不可重複（忽略大小寫，同 owner_user_id 範圍內唯一）。
   - 已刪除（deleted）與已封存（archived）資料夾不阻擋新進行中資料夾使用該名稱；
     未來還原已封存資料夾時，亦會再次檢核是否與現有 active 資料夾重名以維持一致性。
3. 可恢復、可重試的非破壞性刪除流程（嚴格先解綁全部關聯對話 → 確認歸零 → 最後標記 Workspace 為 deleted）：
   - 絕不刪除任何 Conversation 主檔或 Material 實體檔案。
   - 若中途發生例外，已解綁對話安全保留於全域清單，Workspace 維持未刪除狀態，重試 delete_workspace() 可續跑完成。
4. 採依賴注入（conversation_service）與反向註冊 validator，避免與 ConversationService 產生循環匯入。
"""

import copy
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional

from src.data.workspace_models import (
    MAX_EXAM_LINK_NOTE_LENGTH,
    MAX_MATERIAL_LINK_NOTE_LENGTH,
    MAX_WORKSPACE_DESCRIPTION_LENGTH,
    MAX_WORKSPACE_NAME_LENGTH,
    VALID_WORKSPACE_STATUSES,
    build_exam_link,
    build_material_link,
    build_workspace,
    build_workspace_bundle,
    is_valid_exam_id,
    is_valid_material_id,
    is_valid_workspace_id,
    new_workspace_id,
    normalize_workspace_name,
    utc_now_iso,
    workspace_name_key,
)
from src.data.workspace_repository import (
    BaseWorkspaceRepository,
    DuplicateWorkspaceIdError,
    JsonWorkspaceRepository,
)


class WorkspaceServiceError(Exception):
    """WorkspaceService 基底例外"""


class WorkspaceValidationError(WorkspaceServiceError):
    """Workspace 參數驗證或狀態守衛失敗"""


class WorkspaceNotFoundError(WorkspaceServiceError):
    """找不到指定的 Workspace"""


class WorkspaceConflictError(WorkspaceServiceError):
    """Workspace 名稱重複或 ID 衝突"""


class WorkspaceDeleteIncompleteError(WorkspaceServiceError):
    """刪除 Workspace 過程中解綁對話尚未全部完成，可安全重試"""


class WorkspaceService:
    """學習資料夾管理服務層"""

    def __init__(
        self,
        repository: Optional[BaseWorkspaceRepository] = None,
        conversation_service: Optional[Any] = None,
        material_exists_validator: Optional[Callable[[str], bool]] = None,
        exam_exists_validator: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self._repository: BaseWorkspaceRepository = (
            repository if repository is not None else JsonWorkspaceRepository()
        )
        self._conversation_service = conversation_service
        self._material_exists_validator: Optional[Callable[[str], bool]] = material_exists_validator
        self._exam_exists_validator: Optional[Callable[[str], bool]] = exam_exists_validator
        self._lock = threading.RLock()

        # 若注入 ConversationService，自動註冊活躍資料夾驗證器、鎖協調器與教材白名單解析器（避免循環匯入）
        self._register_conversation_service_guards(self._conversation_service)

    @property
    def repository(self) -> BaseWorkspaceRepository:
        return self._repository

    def set_material_exists_validator(self, validator: Optional[Callable[[str], bool]]) -> None:
        """透過依賴注入設定教材存在性驗證函式（選配，避免與 MaterialService 緊耦合）"""
        with self._lock:
            self._material_exists_validator = validator

    def set_exam_exists_validator(self, validator: Optional[Callable[[str], bool]]) -> None:
        """透過依賴注入設定考卷存在性驗證函式（選配，避免與 ExamService 緊耦合）"""
        with self._lock:
            self._exam_exists_validator = validator

    def _register_conversation_service_guards(self, conversation_service: Any) -> None:
        if conversation_service is None:
            return
        if hasattr(conversation_service, "set_workspace_validator"):
            conversation_service.set_workspace_validator(self.is_active_workspace)
        if hasattr(conversation_service, "set_workspace_lock_provider"):
            conversation_service.set_workspace_lock_provider(self.hold_workspace_lock)
        if hasattr(conversation_service, "set_workspace_material_ids_resolver"):
            conversation_service.set_workspace_material_ids_resolver(self.resolve_allowed_material_ids)

    @contextmanager
    def hold_workspace_lock(self) -> Iterator[None]:
        """提供跨服務單向加鎖協調：嚴格遵守 WorkspaceService._lock → ConversationService._conversation_locks"""
        with self._lock:
            yield

    def attach_conversation_service(self, conversation_service: Any) -> None:
        """事後注入 ConversationService 並註冊 Workspace 驗證器與操作鎖協調器"""
        with self._lock:
            self._conversation_service = conversation_service
            self._register_conversation_service_guards(conversation_service)

    # ==================== 內部檢查與輔助 ====================

    @staticmethod
    def _validate_name(raw_name: Any) -> str:
        clean = normalize_workspace_name(raw_name)
        if not clean:
            raise WorkspaceValidationError("資料夾名稱不得為空")
        if len(clean) > MAX_WORKSPACE_NAME_LENGTH:
            raise WorkspaceValidationError(
                f"資料夾名稱不得超過 {MAX_WORKSPACE_NAME_LENGTH} 字元"
            )
        return clean

    @staticmethod
    def _validate_description(raw_desc: Any) -> str:
        clean = str(raw_desc or "").strip()
        if len(clean) > MAX_WORKSPACE_DESCRIPTION_LENGTH:
            raise WorkspaceValidationError(
                f"資料夾說明不得超過 {MAX_WORKSPACE_DESCRIPTION_LENGTH} 字元"
            )
        return clean

    def _ensure_active_name_unique(
        self,
        clean_name: str,
        *,
        exclude_workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
    ) -> None:
        """檢核進行中（active）資料夾名稱唯一性（去前後空白、忽略大小寫；不含 archived／deleted）"""
        target_key = workspace_name_key(clean_name)
        entries = self._repository.list_index_entries(include_deleted=False)
        for entry in entries:
            if entry.get("status") != "active":
                continue
            if exclude_workspace_id and entry.get("workspace_id") == exclude_workspace_id:
                continue
            if entry.get("owner_user_id") != owner_user_id:
                continue
            if workspace_name_key(entry.get("name")) == target_key:
                raise WorkspaceConflictError(f"進行中的資料夾名稱已存在：「{clean_name}」")

    def is_active_workspace(self, workspace_id: Optional[str]) -> bool:
        """供 ConversationService 驗證目標資料夾是否存在且為 active（受 WorkspaceService._lock 序列化保護）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            return False
        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                return False
            ws = bundle["workspace"]
            return ws.get("status") == "active" and not ws.get("deleted_at")

    # ==================== CRUD 與生命週期 ====================

    def create_workspace(
        self,
        name: str,
        description: str = "",
        sort_order: int = 0,
        workspace_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """建立新的學習資料夾（第一版不支援子資料夾）"""
        clean_name = self._validate_name(name)
        clean_desc = self._validate_description(description)
        if not isinstance(sort_order, int) or isinstance(sort_order, bool):
            raise WorkspaceValidationError(f"sort_order 必須為整數：{sort_order!r}")

        wid = (workspace_id or new_workspace_id()).strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效或不安全的 workspace_id：{workspace_id!r}")

        owner_clean = str(owner_user_id).strip() if owner_user_id is not None and str(owner_user_id).strip() else None

        with self._lock:
            self._ensure_active_name_unique(clean_name, owner_user_id=owner_clean)
            now = utc_now_iso()
            ws = build_workspace({
                "workspace_id": wid,
                "name": clean_name,
                "description": clean_desc,
                "owner_user_id": owner_clean,
                "parent_workspace_id": None,
                "sort_order": sort_order,
                "status": "active",
                "created_at": now,
                "updated_at": now,
            })
            bundle = build_workspace_bundle(ws)
            try:
                save_info = self._repository.create_workspace(bundle)
            except DuplicateWorkspaceIdError as exc:
                raise WorkspaceConflictError(str(exc)) from exc
            except ValueError as exc:
                raise WorkspaceValidationError(str(exc)) from exc

        return {
            "workspace": copy.deepcopy(bundle["workspace"]),
            "save_info": save_info,
        }

    def get_workspace(
        self,
        workspace_id: str,
        include_deleted: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """查詢單一學習資料夾（預設排除已軟刪除資料夾）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            return None
        bundle = self._repository.load_workspace(wid)
        if bundle is None:
            return None
        ws = bundle["workspace"]
        if not include_deleted and (ws.get("status") == "deleted" or ws.get("deleted_at")):
            return None
        return copy.deepcopy(ws)

    def list_workspaces(
        self,
        include_deleted: bool = False,
        include_archived: bool = False,
        status: Optional[str] = None,
        owner_user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """列出學習資料夾（預設僅列出進行中 active 資料夾，依 sort_order／updated_at 穩定排序）"""
        if status is not None and status not in VALID_WORKSPACE_STATUSES:
            raise WorkspaceValidationError(f"無效的 workspace status 篩選：{status!r}")

        entries = self._repository.list_index_entries(
            include_deleted=include_deleted or (status == "deleted")
        )

        if status is not None:
            entries = [e for e in entries if e.get("status") == status]
        else:
            allowed_statuses = {"active"}
            if include_archived:
                allowed_statuses.add("archived")
            if include_deleted:
                allowed_statuses.add("deleted")
            entries = [e for e in entries if e.get("status") in allowed_statuses]

        if owner_user_id is not None:
            entries = [e for e in entries if e.get("owner_user_id") == owner_user_id]

        return [copy.deepcopy(e) for e in entries]

    def rename_workspace(
        self,
        workspace_id: str,
        new_name: str,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """重新命名進行中之學習資料夾（保留唯一性檢核，允許自身大小寫調整）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")
        clean_name = self._validate_name(new_name)
        clean_desc = self._validate_description(description) if description is not None else None

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")

            ws = copy.deepcopy(bundle["workspace"])
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceValidationError("資料夾已刪除，無法重新命名")
            if ws.get("status") == "archived":
                raise WorkspaceValidationError("資料夾已封存，請先還原後再重新命名")

            self._ensure_active_name_unique(
                clean_name,
                exclude_workspace_id=wid,
                owner_user_id=ws.get("owner_user_id"),
            )

            changed = (ws.get("name") != clean_name) or (
                clean_desc is not None and ws.get("description", "") != clean_desc
            )
            if not changed:
                return {"workspace": ws, "save_info": None}

            ws["name"] = clean_name
            if clean_desc is not None:
                ws["description"] = clean_desc
            ws["updated_at"] = utc_now_iso()

            updated_bundle = build_workspace_bundle(
                ws,
                material_links=bundle.get("material_links"),
                exam_links=bundle.get("exam_links"),
            )
            try:
                save_info = self._repository.save_workspace(updated_bundle)
            except ValueError as exc:
                raise WorkspaceValidationError(str(exc)) from exc

            return {
                "workspace": copy.deepcopy(updated_bundle["workspace"]),
                "save_info": save_info,
            }

    def update_workspace(
        self,
        workspace_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """更新課程／學習工作區名稱與說明（支援只更新說明或同時更新名稱與說明）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")
        with self._lock:
            existing = self.get_workspace(wid, include_deleted=False)
            if existing is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")
            target_name = existing["name"] if name is None else name
            return self.rename_workspace(wid, target_name, description=description)

    def archive_workspace(self, workspace_id: str) -> Dict[str, Any]:
        """預留封存資料夾能力（第一版 UI 不開放，後端維持完整狀態機一致性）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")
            ws = copy.deepcopy(bundle["workspace"])
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceValidationError("資料夾已刪除，無法封存")
            if ws.get("status") == "archived" and ws.get("archived_at"):
                return {"workspace": ws, "save_info": None}

            now = utc_now_iso()
            ws["status"] = "archived"
            ws["archived_at"] = now
            ws["deleted_at"] = None
            ws["updated_at"] = now
            updated_bundle = build_workspace_bundle(
                ws,
                material_links=bundle.get("material_links"),
                exam_links=bundle.get("exam_links"),
            )
            save_info = self._repository.save_workspace(updated_bundle)
            return {
                "workspace": copy.deepcopy(updated_bundle["workspace"]),
                "save_info": save_info,
            }

    def restore_workspace(self, workspace_id: str) -> Dict[str, Any]:
        """預留還原已封存資料夾能力（還原前再次檢核 active 名稱唯一性）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")
            ws = copy.deepcopy(bundle["workspace"])
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceValidationError("已刪除的資料夾不可直接還原")
            if ws.get("status") == "active":
                return {"workspace": ws, "save_info": None}

            self._ensure_active_name_unique(
                ws["name"],
                exclude_workspace_id=wid,
                owner_user_id=ws.get("owner_user_id"),
            )

            now = utc_now_iso()
            ws["status"] = "active"
            ws["archived_at"] = None
            ws["deleted_at"] = None
            ws["updated_at"] = now
            updated_bundle = build_workspace_bundle(
                ws,
                material_links=bundle.get("material_links"),
                exam_links=bundle.get("exam_links"),
            )
            save_info = self._repository.save_workspace(updated_bundle)
            return {
                "workspace": copy.deepcopy(updated_bundle["workspace"]),
                "save_info": save_info,
            }

    def delete_workspace(
        self,
        workspace_id: str,
        conversation_service: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """可恢復、可重試的非破壞性刪除資料夾流程

        嚴格執行順序（保護既有對話與教材，絕不產生「已刪除資料夾仍有關聯對話」狀態）：
        1. 找出所有關聯到此 workspace_id 的 Conversation（含 active、archived、deleted）。
        2. 逐筆將關聯 Conversation 的 workspace_id 設為 None（保留原訊息、來源、分類與封存／刪除狀態，絕不刪除檔案）。
        3. 重新驗證所有關聯對話皆已完全解綁（remaining == 0）；若有遺留則中止並拋出 WorkspaceDeleteIncompleteError。
        4. 確認全部解綁完成後，最後才將 Workspace 標記為 status='deleted' 並原子寫入。

        若於步驟 2、3 或 4 前中斷，重試呼叫 delete_workspace(workspace_id) 即可從未完成處安全續跑至完成。
        """
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")

        conv_svc = conversation_service if conversation_service is not None else self._conversation_service

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")

            ws = copy.deepcopy(bundle["workspace"])
            already_deleted = bool(ws.get("status") == "deleted" and ws.get("deleted_at"))
            detached_ids: List[str] = []

            if conv_svc is not None:
                conv_repo = getattr(conv_svc, "repository", None)

                def _reconcile_conv_index() -> None:
                    if conv_repo is not None and hasattr(conv_repo, "verify_and_recover_index"):
                        rec_report = conv_repo.verify_and_recover_index()
                        unreadable = (rec_report or {}).get("unreadable_files") or []
                        if unreadable:
                            raise WorkspaceDeleteIncompleteError(
                                f"刪除資料夾 {wid} 中斷：有 {len(unreadable)} 個對話主檔暫時無法讀取，"
                                "無法確認是否仍有關聯對話，資料夾尚未標記為刪除，可安全重試。"
                            )

                # Step 1 前先以對話主檔（threads/*.json）為唯一權威來源核對並修復 index.json，避免落後索引漏抓關聯對話
                _reconcile_conv_index()

                # Step 1: 找出所有仍指向此 workspace_id 的對話（含 active / archived / deleted）
                linked = conv_svc.list_conversations(
                    include_deleted=True,
                    workspace_id=wid,
                )

                # Step 2: 逐筆呼叫內部系統解綁方法（絕不刪除任何對話主檔，亦不更動封存／刪除狀態與其時間戳）
                failed_cids: List[str] = []
                for entry in linked:
                    cid = entry.get("conversation_id")
                    if not cid:
                        continue
                    try:
                        res = conv_svc._detach_conversation_from_workspace_for_deletion(
                            cid,
                            expected_workspace_id=wid,
                        )
                        if res.get("detached"):
                            detached_ids.append(cid)
                    except Exception:
                        failed_cids.append(cid)

                if failed_cids:
                    raise WorkspaceDeleteIncompleteError(
                        f"刪除資料夾 {wid} 中斷：尚有 {len(failed_cids)} 筆對話解綁失敗（{failed_cids}），"
                        "資料夾尚未標記為刪除，可安全重試。"
                    )

                # Step 3: 再次依對話主檔核對索引，強制確認已無任何關聯對話指向此資料夾
                _reconcile_conv_index()
                remaining = conv_svc.list_conversations(
                    include_deleted=True,
                    workspace_id=wid,
                )
                if remaining:
                    rem_ids = [e.get("conversation_id") for e in remaining]
                    raise WorkspaceDeleteIncompleteError(
                        f"刪除資料夾 {wid} 驗證未通過：仍有 {len(rem_ids)} 筆關聯對話未完成解綁（{rem_ids}），"
                        "資料夾尚未標記為刪除，可安全重試。"
                    )

            if already_deleted:
                return {
                    "workspace": ws,
                    "detached_conversation_ids": detached_ids,
                    "already_deleted": True,
                    "save_info": None,
                }

            # Step 4: 確認全部關聯對話已安全解綁後，最後才將 Workspace 標記為 deleted
            now = utc_now_iso()
            ws["status"] = "deleted"
            ws["deleted_at"] = now
            ws["archived_at"] = None
            ws["updated_at"] = now
            updated_bundle = build_workspace_bundle(
                ws,
                material_links=bundle.get("material_links"),
                exam_links=bundle.get("exam_links"),
            )
            try:
                save_info = self._repository.save_workspace(updated_bundle)
            except ValueError as exc:
                raise WorkspaceValidationError(str(exc)) from exc

            return {
                "workspace": copy.deepcopy(updated_bundle["workspace"]),
                "detached_conversation_ids": detached_ids,
                "already_deleted": False,
                "save_info": save_info,
            }

    # ==================== Phase 1F-3 Step 0：Workspace ↔ 教材多對多引用關聯 ====================

    @staticmethod
    def _validate_material_id_param(material_id: Any) -> str:
        mid = str(material_id or "").strip() if isinstance(material_id, str) else ""
        if not is_valid_material_id(mid):
            raise WorkspaceValidationError(f"無效或不安全的 material_id：{material_id!r}")
        return mid

    @staticmethod
    def _validate_link_note(note: Any) -> str:
        clean = str(note or "").strip()
        if len(clean) > MAX_MATERIAL_LINK_NOTE_LENGTH:
            raise WorkspaceValidationError(
                f"教材關聯備註不得超過 {MAX_MATERIAL_LINK_NOTE_LENGTH} 字元"
            )
        return clean

    def add_material_to_workspace(
        self,
        workspace_id: str,
        material_id: str,
        *,
        note: str = "",
        material_exists_validator: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, Any]:
        """將現有教材加入指定進行中學習資料夾（採引用制，絕不複製實體檔案；支援同一教材多資料夾共用）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")
        mid = self._validate_material_id_param(material_id)
        clean_note = self._validate_link_note(note)

        validator = (
            material_exists_validator
            if material_exists_validator is not None
            else self._material_exists_validator
        )
        if validator is not None and not validator(mid):
            raise WorkspaceValidationError(f"找不到指定教材，無法加入學習資料夾：{mid}")

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")

            ws = copy.deepcopy(bundle["workspace"])
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceValidationError("資料夾已刪除，無法加入教材")
            if ws.get("status") == "archived":
                raise WorkspaceValidationError("資料夾已封存，請先還原後再加入教材")

            links: List[Dict[str, Any]] = copy.deepcopy(bundle.get("material_links") or [])
            existing_idx = next(
                (idx for idx, item in enumerate(links) if item.get("material_id") == mid),
                None,
            )
            if existing_idx is not None:
                # 冪等處理：若已關聯則不重複建立連結
                if clean_note and links[existing_idx].get("note", "") != clean_note:
                    now = utc_now_iso()
                    links[existing_idx]["note"] = clean_note
                    ws["updated_at"] = now
                    updated_bundle = build_workspace_bundle(
                        ws,
                        material_links=links,
                        exam_links=bundle.get("exam_links"),
                    )
                    save_info = self._repository.save_workspace(updated_bundle)
                    return {
                        "added": False,
                        "already_linked": True,
                        "note_updated": True,
                        "workspace_id": wid,
                        "material_id": mid,
                        "material_ids": [x["material_id"] for x in updated_bundle["material_links"]],
                        "material_links": copy.deepcopy(updated_bundle["material_links"]),
                        "save_info": save_info,
                    }
                return {
                    "added": False,
                    "already_linked": True,
                    "note_updated": False,
                    "workspace_id": wid,
                    "material_id": mid,
                    "material_ids": [x["material_id"] for x in links],
                    "material_links": copy.deepcopy(links),
                    "save_info": None,
                }

            now = utc_now_iso()
            links.append(build_material_link(mid, added_at=now, note=clean_note))
            ws["updated_at"] = now
            updated_bundle = build_workspace_bundle(
                ws,
                material_links=links,
                exam_links=bundle.get("exam_links"),
            )
            try:
                save_info = self._repository.save_workspace(updated_bundle)
            except ValueError as exc:
                raise WorkspaceValidationError(str(exc)) from exc

            return {
                "added": True,
                "already_linked": False,
                "note_updated": False,
                "workspace_id": wid,
                "material_id": mid,
                "material_ids": [x["material_id"] for x in updated_bundle["material_links"]],
                "material_links": copy.deepcopy(updated_bundle["material_links"]),
                "save_info": save_info,
            }

    def remove_material_from_workspace(
        self,
        workspace_id: str,
        material_id: str,
    ) -> Dict[str, Any]:
        """從指定進行中學習資料夾移除教材引用（僅解除關聯，絕不刪除原始教材實體檔案）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")
        mid = self._validate_material_id_param(material_id)

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")

            ws = copy.deepcopy(bundle["workspace"])
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceValidationError("資料夾已刪除，無法移除教材")
            if ws.get("status") == "archived":
                raise WorkspaceValidationError("資料夾已封存，請先還原後再移除教材")

            links: List[Dict[str, Any]] = copy.deepcopy(bundle.get("material_links") or [])
            new_links = [item for item in links if item.get("material_id") != mid]
            if len(new_links) == len(links):
                return {
                    "removed": False,
                    "workspace_id": wid,
                    "material_id": mid,
                    "material_ids": [x["material_id"] for x in links],
                    "material_links": copy.deepcopy(links),
                    "save_info": None,
                }

            ws["updated_at"] = utc_now_iso()
            updated_bundle = build_workspace_bundle(
                ws,
                material_links=new_links,
                exam_links=bundle.get("exam_links"),
            )
            try:
                save_info = self._repository.save_workspace(updated_bundle)
            except ValueError as exc:
                raise WorkspaceValidationError(str(exc)) from exc

            return {
                "removed": True,
                "workspace_id": wid,
                "material_id": mid,
                "material_ids": [x["material_id"] for x in updated_bundle["material_links"]],
                "material_links": copy.deepcopy(updated_bundle["material_links"]),
                "save_info": save_info,
            }

    def list_workspace_materials(
        self,
        workspace_id: str,
        *,
        include_archived: bool = False,
    ) -> List[Dict[str, Any]]:
        """取得指定資料夾之教材關聯清單（依加入順序保存）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")
            ws = bundle["workspace"]
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceNotFoundError(f"學習資料夾已刪除：{wid}")
            if not include_archived and ws.get("status") == "archived":
                raise WorkspaceValidationError("資料夾已封存，無法以進行中模式查詢教材清單")
            return copy.deepcopy(bundle.get("material_links") or [])

    def get_workspace_material_ids(
        self,
        workspace_id: str,
        *,
        include_archived: bool = False,
    ) -> List[str]:
        """取得指定資料夾允許使用的教材 ID 列表"""
        links = self.list_workspace_materials(workspace_id, include_archived=include_archived)
        return [str(item["material_id"]) for item in links if item.get("material_id")]

    def resolve_allowed_material_ids(self, workspace_id: Optional[str]) -> List[str]:
        """供檢索層（QAService / ConversationService / AI 練習）呼叫之 fail-closed 白名單解析器

        - 若 workspace 為 active，回傳該資料夾實際關聯之 material_ids（可能為空串列 []）。
        - 若 workspace 不存在、已封存、已刪除或格式無效，嚴格回傳空串列 []，絕不放寬成全域檢索。
        """
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            return []
        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                return []
            ws = bundle["workspace"]
            if ws.get("status") != "active" or ws.get("deleted_at"):
                return []
            links = bundle.get("material_links") or []
            return [
                str(item["material_id"]).strip()
                for item in links
                if isinstance(item, dict) and str(item.get("material_id") or "").strip()
            ]

    def list_workspaces_using_material(
        self,
        material_id: str,
        *,
        include_archived: bool = False,
        include_deleted: bool = False,
    ) -> List[Dict[str, Any]]:
        """反向查詢引用指定教材的所有學習資料夾摘要（預設僅回傳 active 資料夾）"""
        mid = self._validate_material_id_param(material_id)
        entries = self.list_workspaces(
            include_deleted=include_deleted,
            include_archived=include_archived,
        )
        matched: List[Dict[str, Any]] = []
        for entry in entries:
            mids = entry.get("material_ids") or []
            if mid in mids:
                matched.append(copy.deepcopy(entry))
        return matched

    def prune_material_links(self, material_id: str) -> Dict[str, Any]:
        """當全域教材被刪除時，清理所有非刪除資料夾中對該 material_id 的引用連結

        - 進行中（active）資料夾：移除連結並更新 updated_at。
        - 已封存（archived）資料夾：移除失效連結但維持封存狀態且不改動 updated_at／archived_at。
        - 已軟刪除（deleted）資料夾：不更動歷史紀錄。
        """
        mid = self._validate_material_id_param(material_id)
        pruned_wids: List[str] = []

        with self._lock:
            entries = self._repository.list_index_entries(include_deleted=False)
            for entry in entries:
                wid = entry.get("workspace_id")
                if not wid:
                    continue
                bundle = self._repository.load_workspace(wid)
                if bundle is None:
                    continue
                ws = copy.deepcopy(bundle["workspace"])
                if ws.get("status") == "deleted" or ws.get("deleted_at"):
                    continue
                links = copy.deepcopy(bundle.get("material_links") or [])
                new_links = [item for item in links if item.get("material_id") != mid]
                if len(new_links) == len(links):
                    continue
                if ws.get("status") == "active":
                    ws["updated_at"] = utc_now_iso()
                updated_bundle = build_workspace_bundle(
                    ws,
                    material_links=new_links,
                    exam_links=bundle.get("exam_links"),
                )
                self._repository.save_workspace(updated_bundle)
                pruned_wids.append(wid)

        return {
            "material_id": mid,
            "pruned_workspace_ids": pruned_wids,
            "pruned_count": len(pruned_wids),
        }

    # ==================== Phase A Step 1：Workspace ↔ 考卷多對多引用關聯 ====================

    @staticmethod
    def _validate_exam_id_param(exam_id: Any) -> str:
        eid = str(exam_id or "").strip() if isinstance(exam_id, str) else ""
        if not is_valid_exam_id(eid):
            raise WorkspaceValidationError(f"無效或不安全的 exam_id：{exam_id!r}")
        return eid

    @staticmethod
    def _validate_exam_link_note(note: Any) -> str:
        clean = str(note or "").strip()
        if len(clean) > MAX_EXAM_LINK_NOTE_LENGTH:
            raise WorkspaceValidationError(
                f"考卷關聯備註不得超過 {MAX_EXAM_LINK_NOTE_LENGTH} 字元"
            )
        return clean

    def add_exam_to_workspace(
        self,
        workspace_id: str,
        exam_id: str,
        *,
        note: str = "",
        exam_exists_validator: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, Any]:
        """將既有考卷加入指定進行中學習工作區（採引用制，絕不複製實體檔案；支援多工作區共用）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")
        eid = self._validate_exam_id_param(exam_id)
        clean_note = self._validate_exam_link_note(note)

        validator = (
            exam_exists_validator
            if exam_exists_validator is not None
            else self._exam_exists_validator
        )
        if validator is not None and not validator(eid):
            raise WorkspaceValidationError(f"找不到指定考卷，無法加入學習工作區：{eid}")

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")

            ws = copy.deepcopy(bundle["workspace"])
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceValidationError("資料夾已刪除，無法加入考卷")
            if ws.get("status") == "archived":
                raise WorkspaceValidationError("資料夾已封存，請先還原後再加入考卷")

            elinks: List[Dict[str, Any]] = copy.deepcopy(bundle.get("exam_links") or [])
            existing_idx = next(
                (idx for idx, item in enumerate(elinks) if item.get("exam_id") == eid),
                None,
            )
            if existing_idx is not None:
                if clean_note and elinks[existing_idx].get("note", "") != clean_note:
                    now = utc_now_iso()
                    elinks[existing_idx]["note"] = clean_note
                    ws["updated_at"] = now
                    updated_bundle = build_workspace_bundle(
                        ws,
                        material_links=bundle.get("material_links"),
                        exam_links=elinks,
                    )
                    save_info = self._repository.save_workspace(updated_bundle)
                    return {
                        "added": False,
                        "already_linked": True,
                        "note_updated": True,
                        "workspace_id": wid,
                        "exam_id": eid,
                        "exam_ids": [x["exam_id"] for x in updated_bundle["exam_links"]],
                        "exam_links": copy.deepcopy(updated_bundle["exam_links"]),
                        "save_info": save_info,
                    }
                return {
                    "added": False,
                    "already_linked": True,
                    "note_updated": False,
                    "workspace_id": wid,
                    "exam_id": eid,
                    "exam_ids": [x["exam_id"] for x in elinks],
                    "exam_links": copy.deepcopy(elinks),
                    "save_info": None,
                }

            now = utc_now_iso()
            elinks.append(build_exam_link(eid, added_at=now, note=clean_note))
            ws["updated_at"] = now
            updated_bundle = build_workspace_bundle(
                ws,
                material_links=bundle.get("material_links"),
                exam_links=elinks,
            )
            try:
                save_info = self._repository.save_workspace(updated_bundle)
            except ValueError as exc:
                raise WorkspaceValidationError(str(exc)) from exc

            return {
                "added": True,
                "already_linked": False,
                "note_updated": False,
                "workspace_id": wid,
                "exam_id": eid,
                "exam_ids": [x["exam_id"] for x in updated_bundle["exam_links"]],
                "exam_links": copy.deepcopy(updated_bundle["exam_links"]),
                "save_info": save_info,
            }

    def remove_exam_from_workspace(
        self,
        workspace_id: str,
        exam_id: str,
    ) -> Dict[str, Any]:
        """從指定進行中學習工作區移除考卷引用（僅解除關聯，絕不刪除原始考卷實體檔案）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")
        eid = self._validate_exam_id_param(exam_id)

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")

            ws = copy.deepcopy(bundle["workspace"])
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceValidationError("資料夾已刪除，無法移除考卷")
            if ws.get("status") == "archived":
                raise WorkspaceValidationError("資料夾已封存，請先還原後再移除考卷")

            elinks: List[Dict[str, Any]] = copy.deepcopy(bundle.get("exam_links") or [])
            new_elinks = [item for item in elinks if item.get("exam_id") != eid]
            if len(new_elinks) == len(elinks):
                return {
                    "removed": False,
                    "workspace_id": wid,
                    "exam_id": eid,
                    "exam_ids": [x["exam_id"] for x in elinks],
                    "exam_links": copy.deepcopy(elinks),
                    "save_info": None,
                }

            ws["updated_at"] = utc_now_iso()
            updated_bundle = build_workspace_bundle(
                ws,
                material_links=bundle.get("material_links"),
                exam_links=new_elinks,
            )
            try:
                save_info = self._repository.save_workspace(updated_bundle)
            except ValueError as exc:
                raise WorkspaceValidationError(str(exc)) from exc

            return {
                "removed": True,
                "workspace_id": wid,
                "exam_id": eid,
                "exam_ids": [x["exam_id"] for x in updated_bundle["exam_links"]],
                "exam_links": copy.deepcopy(updated_bundle["exam_links"]),
                "save_info": save_info,
            }

    def list_workspace_exams(
        self,
        workspace_id: str,
        *,
        include_archived: bool = False,
    ) -> List[Dict[str, Any]]:
        """取得指定工作區之考卷關聯清單（依加入順序保存）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            raise WorkspaceValidationError(f"無效的 workspace_id：{workspace_id!r}")

        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                raise WorkspaceNotFoundError(f"找不到學習資料夾：{wid}")
            ws = bundle["workspace"]
            if ws.get("status") == "deleted" or ws.get("deleted_at"):
                raise WorkspaceNotFoundError(f"學習資料夾已刪除：{wid}")
            if not include_archived and ws.get("status") == "archived":
                raise WorkspaceValidationError("資料夾已封存，無法以進行中模式查詢考卷清單")
            return copy.deepcopy(bundle.get("exam_links") or [])

    def get_workspace_exam_ids(
        self,
        workspace_id: str,
        *,
        include_archived: bool = False,
    ) -> List[str]:
        """取得指定工作區允許使用的考卷 ID 列表"""
        links = self.list_workspace_exams(workspace_id, include_archived=include_archived)
        return [str(item["exam_id"]) for item in links if item.get("exam_id")]

    def resolve_allowed_exam_ids(self, workspace_id: Optional[str]) -> List[str]:
        """fail-closed 考卷白名單解析器（無效、封存或已刪除工作區一律回傳 []）"""
        wid = str(workspace_id or "").strip()
        if not is_valid_workspace_id(wid):
            return []
        with self._lock:
            bundle = self._repository.load_workspace(wid)
            if bundle is None:
                return []
            ws = bundle["workspace"]
            if ws.get("status") != "active" or ws.get("deleted_at"):
                return []
            links = bundle.get("exam_links") or []
            return [
                str(item["exam_id"]).strip()
                for item in links
                if isinstance(item, dict) and str(item.get("exam_id") or "").strip()
            ]

    def prune_exam_links(self, exam_id: str) -> Dict[str, Any]:
        """當全域考卷被刪除時，清理所有非刪除工作區中對該 exam_id 的引用連結"""
        eid = self._validate_exam_id_param(exam_id)
        pruned_wids: List[str] = []

        with self._lock:
            entries = self._repository.list_index_entries(include_deleted=False)
            for entry in entries:
                wid = entry.get("workspace_id")
                if not wid:
                    continue
                bundle = self._repository.load_workspace(wid)
                if bundle is None:
                    continue
                ws = copy.deepcopy(bundle["workspace"])
                if ws.get("status") == "deleted" or ws.get("deleted_at"):
                    continue
                elinks = copy.deepcopy(bundle.get("exam_links") or [])
                new_elinks = [item for item in elinks if item.get("exam_id") != eid]
                if len(new_elinks) == len(elinks):
                    continue
                if ws.get("status") == "active":
                    ws["updated_at"] = utc_now_iso()
                updated_bundle = build_workspace_bundle(
                    ws,
                    material_links=bundle.get("material_links"),
                    exam_links=new_elinks,
                )
                self._repository.save_workspace(updated_bundle)
                pruned_wids.append(wid)

        return {
            "exam_id": eid,
            "pruned_workspace_ids": pruned_wids,
            "pruned_count": len(pruned_wids),
        }
