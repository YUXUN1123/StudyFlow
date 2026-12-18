# src/data/guest_import_service.py
"""StudyFlow 訪客資料安全匯入服務（Phase 4）。

安全與完整性原則：
1. 來源僅能是經伺服器端 Session Token 驗證的 handoff_guest_session_id。
2. 目的地僅能是目前已登入使用者的 UserStorageContext 根目錄。
3. 以各模組穩定 ID 去重，絕不覆蓋登入者既有資料。
4. 絕不匯入 API Key、Session Token、OAuth 憑證等敏感資料。
5. 先複製並驗證寫入，最後才標記 completed；失敗時標記 partial 並保留原訪客資料，支援安全重試。
"""

import json
import os
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.data.user_storage_context import UserStorageContext


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _read_json(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


class GuestImportService:
    """管理訪客資料統計、使用者確認、去重匯入與狀態追蹤。"""

    def __init__(self, *, base_data_dir: Optional[str] = None) -> None:
        self._base_data_dir = base_data_dir

    def _resolve_contexts(
        self, auth_identity: Optional[Dict[str, Any]]
    ) -> Optional[Tuple[UserStorageContext, UserStorageContext]]:
        if not isinstance(auth_identity, dict) or not auth_identity.get("is_authenticated"):
            return None
        hgid = str(auth_identity.get("handoff_guest_session_id") or "").strip()
        if not hgid.startswith("guest-"):
            return None
        user_ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=self._base_data_dir)
        guest_ctx = UserStorageContext.from_identity(
            {"is_authenticated": False, "guest_session_id": hgid},
            base_data_dir=self._base_data_dir,
        )
        return guest_ctx, user_ctx

    @staticmethod
    def _status_file(user_ctx: UserStorageContext) -> str:
        return user_ctx.get_path("guest_imports.json")

    def _load_import_records(self, user_ctx: UserStorageContext) -> Dict[str, Dict[str, Any]]:
        data = _read_json(self._status_file(user_ctx), {})
        return data if isinstance(data, dict) else {}

    def _save_import_record(
        self,
        user_ctx: UserStorageContext,
        guest_id: str,
        record: Dict[str, Any],
    ) -> None:
        records = self._load_import_records(user_ctx)
        records[guest_id] = record
        _atomic_write_json(self._status_file(user_ctx), records)

    def get_import_status(self, auth_identity: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        pair = self._resolve_contexts(auth_identity)
        if not pair:
            return None
        guest_ctx, user_ctx = pair
        records = self._load_import_records(user_ctx)
        return records.get(guest_ctx.effective_owner_id)

    @staticmethod
    def _count_dir_json_items(folder: str, sub: str) -> int:
        target = os.path.join(folder, sub)
        if not os.path.isdir(target):
            return 0
        return sum(1 for fn in os.listdir(target) if fn.endswith(".json") and not fn.startswith("."))

    def count_guest_data(self, guest_ctx: UserStorageContext) -> Dict[str, int]:
        """統計訪客各模組真實資料數量。"""
        root = guest_ctx.root_dir
        mats = _read_json(os.path.join(root, "materials", "materials_metadata.json"), [])
        exams = _read_json(os.path.join(root, "exams", "exams_metadata.json"), [])
        prac_recs = _read_json(os.path.join(root, "practice", "practice_records.json"), [])
        wrongs = _read_json(os.path.join(root, "practice", "wrong_questions.json"), [])
        ai_pref_exists = 1 if os.path.isfile(os.path.join(root, "ai_preferences.json")) else 0

        counts = {
            "workspaces": self._count_dir_json_items(os.path.join(root, "workspaces"), "items"),
            "materials": len(mats) if isinstance(mats, list) else 0,
            "conversations": self._count_dir_json_items(os.path.join(root, "conversations"), "threads"),
            "study_notes": self._count_dir_json_items(os.path.join(root, "study_notes"), "notes"),
            "knowledge_packs": self._count_dir_json_items(os.path.join(root, "knowledge_packs"), "packs"),
            "chapter_reviews": self._count_dir_json_items(os.path.join(root, "chapter_reviews"), "reviews"),
            "exams": len(exams) if isinstance(exams, list) else 0,
            "teacher_styles": self._count_dir_json_items(os.path.join(root, "teacher_styles"), "profiles"),
            "practice_records": (len(prac_recs) if isinstance(prac_recs, list) else 0)
            + self._count_dir_json_items(os.path.join(root, "ai_practice"), "sets"),
            "wrong_questions": len(wrongs) if isinstance(wrongs, list) else 0,
            "study_plans": self._count_dir_json_items(os.path.join(root, "study_plans"), "plans"),
            "ai_preferences": ai_pref_exists,
        }
        return counts

    def get_pending_import_summary(self, auth_identity: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """若目前登入者有尚未處理且非空的訪客資料，回傳統計摘要；否則回傳 None。"""
        pair = self._resolve_contexts(auth_identity)
        if not pair:
            return None
        guest_ctx, user_ctx = pair
        records = self._load_import_records(user_ctx)
        existing = records.get(guest_ctx.effective_owner_id)
        if existing and existing.get("status") in ("completed", "declined"):
            return None

        counts = self.count_guest_data(guest_ctx)
        total = sum(counts.values())
        if total <= 0:
            return None
        return {
            "guest_session_id": guest_ctx.effective_owner_id,
            "user_id": user_ctx.effective_owner_id,
            "status": existing.get("status") if existing else "pending",
            "counts": counts,
            "total": total,
        }

    def decline_import(self, auth_identity: Optional[Dict[str, Any]]) -> bool:
        """記錄使用者選擇不匯入，避免重複詢問（不刪除原訪客資料）。"""
        pair = self._resolve_contexts(auth_identity)
        if not pair:
            return False
        guest_ctx, user_ctx = pair
        self._save_import_record(
            user_ctx,
            guest_ctx.effective_owner_id,
            {
                "guest_session_id": guest_ctx.effective_owner_id,
                "user_id": user_ctx.effective_owner_id,
                "status": "declined",
                "updated_at": _utc_now_iso(),
            },
        )
        return True

    @staticmethod
    def _copy_missing_files(src_dir: str, dst_dir: str) -> int:
        if not os.path.isdir(src_dir):
            return 0
        os.makedirs(dst_dir, exist_ok=True)
        copied = 0
        for fn in os.listdir(src_dir):
            src_f = os.path.join(src_dir, fn)
            dst_f = os.path.join(dst_dir, fn)
            if os.path.isfile(src_f) and not os.path.exists(dst_f):
                shutil.copy2(src_f, dst_f)
                copied += 1
        return copied

    @staticmethod
    def _merge_json_list_by_id(src_file: str, dst_file: str, id_key: str) -> int:
        src_list = _read_json(src_file, [])
        if not isinstance(src_list, list) or not src_list:
            return 0
        dst_list = _read_json(dst_file, [])
        if not isinstance(dst_list, list):
            dst_list = []
        existing_ids = {str(item.get(id_key)) for item in dst_list if isinstance(item, dict) and item.get(id_key)}
        added = 0
        for item in src_list:
            if not isinstance(item, dict):
                continue
            iid = str(item.get(id_key) or "")
            if iid and iid in existing_ids:
                continue
            dst_list.append(item)
            if iid:
                existing_ids.add(iid)
            added += 1
        if added > 0:
            _atomic_write_json(dst_file, dst_list)
        return added

    @staticmethod
    def _merge_json_dict_by_key(src_file: str, dst_file: str) -> int:
        src_dict = _read_json(src_file, {})
        if not isinstance(src_dict, dict) or not src_dict:
            return 0
        dst_dict = _read_json(dst_file, {})
        if not isinstance(dst_dict, dict):
            dst_dict = {}
        added = 0
        for k, v in src_dict.items():
            if k not in dst_dict:
                dst_dict[k] = v
                added += 1
        if added > 0:
            _atomic_write_json(dst_file, dst_dict)
        return added

    @staticmethod
    def _merge_indexed_items_dir(src_mod_dir: str, dst_mod_dir: str, sub_dir: str) -> int:
        src_items = os.path.join(src_mod_dir, sub_dir)
        dst_items = os.path.join(dst_mod_dir, sub_dir)
        copied = GuestImportService._copy_missing_files(src_items, dst_items)

        src_idx = _read_json(os.path.join(src_mod_dir, "index.json"), {})
        dst_idx_path = os.path.join(dst_mod_dir, "index.json")
        dst_idx = _read_json(dst_idx_path, {})
        if isinstance(src_idx, dict) and isinstance(dst_idx, dict):
            changed = False
            for k, v in src_idx.items():
                if k not in dst_idx:
                    dst_idx[k] = v
                    changed = True
                elif isinstance(v, dict) and isinstance(dst_idx[k], dict):
                    for ik, iv in v.items():
                        if ik not in dst_idx[k]:
                            dst_idx[k][ik] = iv
                            changed = True
            if changed:
                _atomic_write_json(dst_idx_path, dst_idx)
        return copied

    def import_guest_data(self, auth_identity: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """依安全順序匯入訪客資料至目前登入使用者目錄，支援去重與斷點重試。"""
        pair = self._resolve_contexts(auth_identity)
        if not pair:
            return {"success": False, "status": "invalid_identity", "error": "無有效的登入身分或訪客交接紀錄"}
        guest_ctx, user_ctx = pair
        gid = guest_ctx.effective_owner_id
        uid = user_ctx.effective_owner_id

        records = self._load_import_records(user_ctx)
        prev = records.get(gid) or {}
        if prev.get("status") == "completed":
            return {"success": True, "status": "completed", "already_imported": True, "imported": prev.get("imported", {})}

        completed_modules: List[str] = list(prev.get("completed_modules") or [])
        imported_counts: Dict[str, int] = dict(prev.get("imported") or {})

        self._save_import_record(
            user_ctx,
            gid,
            {
                "guest_session_id": gid,
                "user_id": uid,
                "status": "in_progress",
                "completed_modules": completed_modules,
                "imported": imported_counts,
                "updated_at": _utc_now_iso(),
            },
        )

        g_root = guest_ctx.root_dir
        u_root = user_ctx.root_dir

        def _run_step(name: str, fn) -> None:
            if name in completed_modules:
                return
            cnt = int(fn() or 0)
            imported_counts[name] = cnt
            completed_modules.append(name)

        try:
            # 1. Materials（先複製實體檔，再合併 metadata & content）
            def _imp_materials():
                self._copy_missing_files(os.path.join(g_root, "materials", "files"), os.path.join(u_root, "materials", "files"))
                self._merge_json_dict_by_key(
                    os.path.join(g_root, "materials", "materials_content.json"),
                    os.path.join(u_root, "materials", "materials_content.json"),
                )
                return self._merge_json_list_by_id(
                    os.path.join(g_root, "materials", "materials_metadata.json"),
                    os.path.join(u_root, "materials", "materials_metadata.json"),
                    "material_id",
                )

            _run_step("materials", _imp_materials)

            # 2. Exams & Questions
            def _imp_exams():
                self._copy_missing_files(os.path.join(g_root, "exams", "files"), os.path.join(u_root, "exams", "files"))
                self._merge_json_dict_by_key(
                    os.path.join(g_root, "exams", "exam_questions.json"),
                    os.path.join(u_root, "exams", "exam_questions.json"),
                )
                return self._merge_json_list_by_id(
                    os.path.join(g_root, "exams", "exams_metadata.json"),
                    os.path.join(u_root, "exams", "exams_metadata.json"),
                    "exam_id",
                )

            _run_step("exams", _imp_exams)

            # 3. Teacher Styles
            _run_step(
                "teacher_styles",
                lambda: self._merge_indexed_items_dir(os.path.join(g_root, "teacher_styles"), os.path.join(u_root, "teacher_styles"), "profiles"),
            )
            # 4. MKP（先於 StudyNote）
            _run_step(
                "knowledge_packs",
                lambda: self._merge_indexed_items_dir(os.path.join(g_root, "knowledge_packs"), os.path.join(u_root, "knowledge_packs"), "packs"),
            )
            # 5. StudyNotes
            _run_step(
                "study_notes",
                lambda: self._merge_indexed_items_dir(os.path.join(g_root, "study_notes"), os.path.join(u_root, "study_notes"), "notes"),
            )
            # 6. ChapterReviews
            _run_step(
                "chapter_reviews",
                lambda: self._merge_indexed_items_dir(os.path.join(g_root, "chapter_reviews"), os.path.join(u_root, "chapter_reviews"), "reviews"),
            )
            # 7. Workspaces
            _run_step(
                "workspaces",
                lambda: self._merge_indexed_items_dir(os.path.join(g_root, "workspaces"), os.path.join(u_root, "workspaces"), "items"),
            )
            # 8. Conversations
            _run_step(
                "conversations",
                lambda: self._merge_indexed_items_dir(os.path.join(g_root, "conversations"), os.path.join(u_root, "conversations"), "threads"),
            )
            # 9. Practice, AI Practice & WrongQuestions
            def _imp_practice():
                c1 = self._merge_json_dict_by_key(
                    os.path.join(g_root, "practice", "question_answers.json"),
                    os.path.join(u_root, "practice", "question_answers.json"),
                )
                c2 = self._merge_json_list_by_id(
                    os.path.join(g_root, "practice", "practice_records.json"),
                    os.path.join(u_root, "practice", "practice_records.json"),
                    "record_id",
                )
                c3 = self._merge_json_list_by_id(
                    os.path.join(g_root, "practice", "wrong_questions.json"),
                    os.path.join(u_root, "practice", "wrong_questions.json"),
                    "wrong_id",
                )
                c4 = self._merge_indexed_items_dir(os.path.join(g_root, "ai_practice"), os.path.join(u_root, "ai_practice"), "sets")
                return c1 + c2 + c3 + c4

            _run_step("practice", _imp_practice)

            # 10. StudyPlans
            _run_step(
                "study_plans",
                lambda: self._merge_indexed_items_dir(os.path.join(g_root, "study_plans"), os.path.join(u_root, "study_plans"), "plans"),
            )

            # 11. AI Preferences（僅非敏感偏好，不覆蓋登入者既有設定，絕不含 API Key）
            def _imp_ai_pref():
                src_p = os.path.join(g_root, "ai_preferences.json")
                dst_p = os.path.join(u_root, "ai_preferences.json")
                if os.path.isfile(src_p) and not os.path.exists(dst_p):
                    raw = _read_json(src_p, {})
                    if isinstance(raw, dict):
                        safe = {
                            "ai_source": "personal" if str(raw.get("ai_source")).strip().lower() == "personal" else "platform",
                            "personal_provider": str(raw.get("personal_provider") or "").strip()[:40],
                            "personal_model": str(raw.get("personal_model") or "").strip()[:120],
                        }
                        _atomic_write_json(dst_p, safe)
                        return 1
                return 0

            _run_step("ai_preferences", _imp_ai_pref)

            # 全部成功後才標記 completed
            self._save_import_record(
                user_ctx,
                gid,
                {
                    "guest_session_id": gid,
                    "user_id": uid,
                    "status": "completed",
                    "completed_modules": completed_modules,
                    "imported": imported_counts,
                    "updated_at": _utc_now_iso(),
                },
            )
            return {
                "success": True,
                "status": "completed",
                "already_imported": False,
                "imported": imported_counts,
            }
        except Exception as exc:
            self._save_import_record(
                user_ctx,
                gid,
                {
                    "guest_session_id": gid,
                    "user_id": uid,
                    "status": "partial",
                    "completed_modules": completed_modules,
                    "imported": imported_counts,
                    "error": str(exc)[:200],
                    "updated_at": _utc_now_iso(),
                },
            )
            return {
                "success": False,
                "status": "partial",
                "completed_modules": completed_modules,
                "imported": imported_counts,
                "error": f"匯入過程發生錯誤，可重試：{str(exc)[:120]}",
            }
