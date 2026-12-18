# src/data/user_storage_context.py
"""StudyFlow 統一使用者資料儲存上下文（UserStorageContext）。

Phase 3 - Step 1：
- 僅依據伺服器端已驗證的 auth_identity_state 建立專屬資料根目錄。
- 登入使用者：data/users/<user_id>/
- 訪客：data/guest_sessions/<guest_session_id>/
- 嚴格防止路徑穿越、拒絕無效或缺失身分（絕不默默退回 "default"）。
"""

import os
import re
from typing import Any, Dict, Optional

from src.config import BASE_DIR

_SAFE_USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$")
_SAFE_GUEST_ID_RE = re.compile(r"^guest-[A-Za-z0-9_-]{4,64}$")


class UserStorageContext:
    """管理單一已驗證使用者或訪客的專屬資料根目錄與安全路徑解析。"""

    def __init__(
        self,
        *,
        user_type: str,
        effective_owner_id: str,
        root_dir: str,
    ) -> None:
        self._user_type = user_type
        self._effective_owner_id = effective_owner_id
        self._root_dir = os.path.abspath(root_dir)
        os.makedirs(self._root_dir, exist_ok=True)

    @classmethod
    def from_identity(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> "UserStorageContext":
        """從伺服器端 auth_identity_state 建立 UserStorageContext（缺少或無效身分時明確拒絕）。"""
        if not isinstance(identity, dict):
            raise ValueError("缺少有效的身分狀態，拒絕建立資料儲存上下文")

        data_root = os.path.abspath(base_data_dir or os.path.join(BASE_DIR, "data"))
        is_auth = bool(identity.get("is_authenticated"))

        if is_auth:
            uid = str(identity.get("user_id") or "").strip()
            if not uid or uid.lower() == "default" or not _SAFE_USER_ID_RE.match(uid):
                raise ValueError("無效的已登入 user_id，拒絕建立資料儲存上下文")
            user_root = os.path.abspath(os.path.join(data_root, "users", uid))
            if os.path.commonpath([data_root, user_root]) != data_root:
                raise ValueError("使用者資料路徑越界")
            return cls(user_type="authenticated", effective_owner_id=uid, root_dir=user_root)

        gid = str(identity.get("guest_session_id") or "").strip()
        if not gid or not _SAFE_GUEST_ID_RE.match(gid):
            raise ValueError("缺少或無效的 guest_session_id，拒絕建立資料儲存上下文")
        guest_root = os.path.abspath(os.path.join(data_root, "guest_sessions", gid))
        if os.path.commonpath([data_root, guest_root]) != data_root:
            raise ValueError("訪客資料路徑越界")
        return cls(user_type="guest", effective_owner_id=gid, root_dir=guest_root)

    @property
    def user_type(self) -> str:
        return self._user_type

    @property
    def effective_owner_id(self) -> str:
        return self._effective_owner_id

    @property
    def root_dir(self) -> str:
        return self._root_dir

    def ensure_within_root(self, target_path: str) -> str:
        """驗證目標路徑嚴格位於目前使用者資料根目錄內，否則拋出 ValueError。"""
        if not str(target_path or "").strip():
            raise ValueError("目標路徑不可為空")
        resolved = os.path.abspath(target_path)
        if os.path.commonpath([self._root_dir, resolved]) != self._root_dir:
            raise ValueError(f"路徑越界：禁止存取使用者根目錄以外的位置 ({resolved})")
        return resolved

    def get_path(self, *parts: str, ensure_dir: bool = False) -> str:
        """取得模組專屬資料路徑，並確保不發生路徑穿越。"""
        clean_parts = []
        for p in parts:
            s = str(p or "").strip()
            if not s or s in (".", "..") or os.path.isabs(s) or ".." in s.replace("\\", "/").split("/"):
                raise ValueError(f"不合法的路徑片段：{p!r}")
            clean_parts.append(s)
        target = self.ensure_within_root(os.path.join(self._root_dir, *clean_parts))
        if ensure_dir:
            os.makedirs(target, exist_ok=True)
        return target


from contextlib import contextmanager as _cm


@_cm
def user_storage_scopes(identity: Optional[Dict[str, Any]], *, base_data_dir: Optional[str] = None):
    """同時將 MaterialService、ExamService 與 QuestionService 切換至目前使用者的專屬目錄。"""
    if not identity:
        yield None
        return
    ctx = UserStorageContext.from_identity(identity, base_data_dir=base_data_dir)
    from src.data.material_service import material_storage_scope
    from src.data.exam_service import exam_storage_scope
    from src.data.guest_cleanup_service import GLOBAL_GUEST_REGISTRY

    mat_dir = ctx.get_path("materials", ensure_dir=True)
    ex_dir = ctx.get_path("exams", ensure_dir=True)
    is_guest = ctx.user_type == "guest"
    if is_guest:
        GLOBAL_GUEST_REGISTRY.begin_operation(ctx.effective_owner_id)
    try:
        with material_storage_scope(mat_dir):
            with exam_storage_scope(ex_dir):
                yield ctx
    finally:
        if is_guest:
            GLOBAL_GUEST_REGISTRY.end_operation(ctx.effective_owner_id)


def describe_identity_for_log(identity: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """產出不含敏感資訊（無 Token／Cookie／完整 ID／Email）的身分診斷摘要。"""
    if not isinstance(identity, dict) or not identity:
        return {
            "identity_present": False,
            "identity_type": "missing",
            "guest_session_valid": False,
            "user_id_valid": False,
            "storage_scope": "none",
        }
    is_auth = bool(identity.get("is_authenticated"))
    if is_auth:
        uid = str(identity.get("user_id") or "").strip()
        uid_ok = bool(uid and uid.lower() != "default" and _SAFE_USER_ID_RE.match(uid))
        return {
            "identity_present": True,
            "identity_type": "authenticated",
            "guest_session_valid": False,
            "user_id_valid": uid_ok,
            "storage_scope": f"users/{uid[:6]}***" if uid_ok else "invalid_user",
        }
    gid = str(identity.get("guest_session_id") or "").strip()
    gid_ok = bool(gid and _SAFE_GUEST_ID_RE.match(gid))
    return {
        "identity_present": True,
        "identity_type": "guest",
        "guest_session_valid": gid_ok,
        "user_id_valid": False,
        "storage_scope": f"guest_sessions/{gid[:10]}***" if gid_ok else "invalid_guest",
    }


def build_user_practice_stack(
    identity: Optional[Dict[str, Any]],
    *,
    base_data_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """依已驗證身分建立完全隔離且獨立的練習／錯題／診斷／工作區／分類服務堆疊。

    若身分缺失或無效，明確回傳 None，絕不退回全域 data/local/。
    """
    if not isinstance(identity, dict) or not identity:
        return None
    try:
        ctx = UserStorageContext.from_identity(identity, base_data_dir=base_data_dir)
    except ValueError:
        return None

    from src.data.ai_practice_repository import JsonAIPracticeRepository
    from src.data.ai_question_generator_service import AIQuestionGeneratorService
    from src.data.learning_diagnosis_service import LearningDiagnosisService
    from src.data.practice_service import PracticeService
    from src.data.study_plan_repository import JsonStudyPlanRepository
    from src.data.study_plan_service import StudyPlanService
    from src.data.taxonomy_repository import JsonTaxonomyRepository
    from src.data.taxonomy_service import TaxonomyService
    from src.data.teacher_style_repository import JsonTeacherStyleRepository
    from src.data.teacher_style_service import TeacherStyleService
    from src.data.workspace_repository import JsonWorkspaceRepository
    from src.data.workspace_service import WorkspaceService
    from src.data.wrong_question_service import WrongQuestionService

    ws_dir = ctx.get_path("workspaces", ensure_dir=True)
    tax_dir = ctx.get_path("taxonomy", ensure_dir=True)
    p_dir = ctx.get_path("practice", ensure_dir=True)
    ai_dir = ctx.get_path("ai_practice", ensure_dir=True)
    ex_dir = ctx.get_path("exams", ensure_dir=True)
    ts_dir = ctx.get_path("teacher_styles", ensure_dir=True)
    sp_dir = ctx.get_path("study_plans", ensure_dir=True)

    wrong_file = os.path.join(p_dir, "wrong_questions.json")
    answers_file = os.path.join(p_dir, "question_answers.json")
    records_file = os.path.join(p_dir, "practice_records.json")
    ai_cache_file = os.path.join(ex_dir, "ai_analysis_cache.json")

    ws_svc = WorkspaceService(repository=JsonWorkspaceRepository(storage_dir=ws_dir))
    tax_svc = TaxonomyService(
        repository=JsonTaxonomyRepository(storage_dir=tax_dir),
        workspace_validator=ws_svc.is_active_workspace,
    )
    wrong_svc = WrongQuestionService(
        storage_file=wrong_file,
        taxonomy_service=tax_svc,
    )
    ai_repo = JsonAIPracticeRepository(storage_dir=ai_dir)
    ts_svc = TeacherStyleService(
        repository=JsonTeacherStyleRepository(storage_dir=ts_dir),
        workspace_exam_ids_resolver=ws_svc.resolve_allowed_exam_ids,
        taxonomy_service=tax_svc,
    )
    practice_svc = PracticeService(
        answers_file=answers_file,
        records_file=records_file,
        wrong_question_service=wrong_svc,
        ai_cache_file=ai_cache_file,
        ai_practice_repository=ai_repo,
        workspace_service=ws_svc,
        taxonomy_service=tax_svc,
    )
    ai_gen_svc = AIQuestionGeneratorService(
        repository=ai_repo,
        teacher_style_service=ts_svc,
        workspace_service=ws_svc,
        taxonomy_service=tax_svc,
    )
    diag_svc = LearningDiagnosisService(
        practice_service=practice_svc,
        wrong_question_service=wrong_svc,
        workspace_service=ws_svc,
        taxonomy_service=tax_svc,
    )
    study_plan_svc = StudyPlanService(
        repository=JsonStudyPlanRepository(storage_dir=sp_dir, auto_recover=True),
        workspace_service=ws_svc,
        diagnosis_service=diag_svc,
        practice_service=practice_svc,
        wrong_question_service=wrong_svc,
        teacher_style_service=ts_svc,
        taxonomy_service=tax_svc,
    )
    return {
        "ctx": ctx,
        "workspace_service": ws_svc,
        "taxonomy_service": tax_svc,
        "wrong_service": wrong_svc,
        "ai_practice_repository": ai_repo,
        "teacher_style_service": ts_svc,
        "practice_service": practice_svc,
        "ai_generator_service": ai_gen_svc,
        "diagnosis_service": diag_svc,
        "study_plan_service": study_plan_svc,
        "paths": {
            "workspaces_dir": ws_dir,
            "taxonomy_dir": tax_dir,
            "practice_dir": p_dir,
            "wrong_file": wrong_file,
            "answers_file": answers_file,
            "records_file": records_file,
            "ai_practice_dir": ai_dir,
            "exams_dir": ex_dir,
            "teacher_styles_dir": ts_dir,
            "study_plans_dir": sp_dir,
        },
    }
