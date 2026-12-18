# src/data/study_plan_service.py
"""StudyFlow — AI 個人化讀書規劃與動態排程核心服務層（Phase A Step 4 + Step 4.1）

核心能力：
1. AI 科目難度初步分析（analyze_subject_difficulty / reanalyze_plan_difficulty / confirm_plan_difficulty）：
   - 依序根據：已上傳教材內容 > 已上傳考古題 > 手動考試範圍 > 科目名稱與一般學科知識。
   - 明確區分資料來源與信心程度，絕不假裝已分析未提供之教材或考題。
   - 支援選配 LLMClient 輔助評估，無 API Key 時以確定性規則引擎運作。
   - 嚴格保留使用者最終確認權（user_confirmed_difficulty），動態調整與重新分析絕不擅自覆蓋。
   - 科目難度與個人熟悉程度（personal_familiarity）嚴格分開。
2. 三種無門檻建立方式（教材與範圍皆選填）：
   - materials：使用已上傳教材章節（可與手動範圍共存）。
   - manual_scope：無教材但手動輸入章節／單元。
   - general_study：無教材亦無指定範圍，僅憑科目與時間建立明確標示「通用讀書安排」的計畫。
3. 雙模式排程精細程度：
   - date_only（預設）：只安排日期與每日預估分鐘數（絕不虛構起訖時鐘時間）。
   - date_and_time：依每週各日獨立可讀書時段（支援單日多時段）分配具體起訖時間、自動拆分長任務、
     插入不計入學習時數之休息間隔、嚴禁重疊與超時段。
4. 整合考試緊迫度、科目難度、個人熟悉度、學習診斷弱點、錯題與教師命題風格，並輸出每筆任務之排程理由。
5. 滾動式動態調整（dynamically_adjust_plan）：完整保留已完成任務、使用者確認難度、時段設定與調整歷程。
"""

import calendar
import copy
import re
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.data.exam_service import ExamService
from src.data.learning_diagnosis_service import (
    LearningDiagnosisService,
    UNCLASSIFIED_CHAPTER,
    UNCLASSIFIED_CONCEPT,
)
from src.data.llm_client import LLMClient
from src.data.material_service import MaterialService
from src.data.practice_service import PracticeService, _is_completed_graded_record
from src.data.question_service import QuestionService
from src.data.study_plan_models import (
    DAILY_REVIEW_STATUS_LABELS,
    DEFAULT_WEEKLY_TIME_SLOTS,
    DIFFICULTY_CONFIDENCE_LABELS,
    DIFFICULTY_SOURCE_LABELS,
    PRIORITY_LABELS,
    SCOPE_MODE_LABELS,
    TASK_STATUS_LABELS,
    TASK_TYPE_LABELS,
    TIME_PRESSURE_LABELS,
    URGENCY_LABELS,
    VALID_DAILY_REVIEW_STATUSES,
    VALID_DIFFICULTIES,
    VALID_FAMILIARITY_LEVELS,
    VALID_REVIEW_DECISIONS,
    VALID_SCHEDULE_MODES,
    VALID_TASK_PRIORITIES,
    VALID_TASK_STATUSES,
    VALID_TASK_TYPES,
    WEEKDAY_LABELS,
    build_adjustment_record,
    build_daily_review_item,
    build_daily_review_record,
    build_study_plan_bundle,
    build_study_task,
    format_hhmm,
    format_iso_date,
    new_uuid,
    normalize_study_weekdays,
    normalize_weekly_time_slots,
    parse_hhmm,
    parse_iso_date,
    today_iso,
    utc_now_iso,
    validate_weekly_time_slots_detailed,
)
from src.data.study_plan_repository import JsonStudyPlanRepository
from src.data.taxonomy_models import build_taxonomy_binding, normalize_canonical_key
from src.data.taxonomy_resolver import TaxonomyResolver
from src.data.teacher_style_service import TeacherStyleService
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService


class StudyPlanServiceError(Exception):
    """StudyPlanService 基底例外"""


class StudyPlanValidationError(StudyPlanServiceError):
    """讀書計畫參數驗證失敗"""


class StudyPlanNotFoundError(StudyPlanServiceError):
    """找不到指定讀書計畫或任務"""


_DEFAULT_DURATION_BY_TYPE: Dict[str, int] = {
    "material_reading": 35,
    "key_summary": 25,
    "concept_review": 25,
    "personalized_practice": 30,
    "mistake_review": 25,
    "exam_sprint_review": 40,
}

_DIFFICULTY_DURATION_MULT: Dict[str, float] = {
    "簡單": 0.8,
    "普通": 1.0,
    "困難": 1.25,
    "非常困難": 1.4,
}

_PRIORITY_RANK: Dict[str, int] = {"high": 0, "medium": 1, "low": 2}
_TYPE_PHASE_ORDER: Dict[str, int] = {
    "material_reading": 1,
    "concept_review": 2,
    "key_summary": 3,
    "personalized_practice": 4,
    "mistake_review": 5,
    "exam_sprint_review": 9,
}

# 一般學科知識暫定難度參考（僅於無教材與無考題時提供低信心初步參考）
_VERY_HARD_SUBJECT_CUES = (
    "量子", "實分析", "複變", "偏微分", "拓撲", "編譯器", "作業系統", "演算法",
    "機器學習", "深度學習", "微積分", "有機化學", "電磁學", "熱力學", "數理統計",
)
_HARD_SUBJECT_CUES = (
    "統計", "機率", "線性代數", "離散數學", "資料結構", "計組", "計算機組織",
    "資料庫", "網路", "經濟學", "會計", "財務", "物理", "工程數學", "訊號", "電路",
)
_EASY_SUBJECT_CUES = (
    "通識", "導論", "概論", "入門", "基礎英語", "閱讀欣賞", "生活", "體育",
)

_MATH_SYMBOL_RE = re.compile(r"[∑∫√∂∞≈≠≤≥±∩∪∈∀∃]|P\([^)]+\)|\b(?:lim|sin|cos|log|exp|matrix|integral|bayes)\b", re.IGNORECASE)


def _clean_str(val: Any) -> str:
    return str(val or "").strip()


def _dedup_reasons(reasons: Sequence[str], max_items: int = 6) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for r in reasons:
        s = _clean_str(r)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
        if len(out) >= max_items:
            break
    return out


class StudyPlanService:
    """個人化讀書規劃與動態排程服務層（Step 4 + Step 4.1 完整升級）"""

    def __init__(
        self,
        *,
        repository: Optional[JsonStudyPlanRepository] = None,
        workspace_service: Optional[WorkspaceService] = None,
        diagnosis_service: Optional[LearningDiagnosisService] = None,
        practice_service: Optional[PracticeService] = None,
        wrong_question_service: Optional[WrongQuestionService] = None,
        teacher_style_service: Optional[TeacherStyleService] = None,
        taxonomy_service: Optional[Any] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        material_content_loader: Optional[Callable[[str], Dict[str, Any]]] = None,
        exams_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        questions_loader: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        llm_client: Optional[Any] = None,
    ) -> None:
        self.repository = (
            repository if repository is not None else JsonStudyPlanRepository(auto_recover=True)
        )
        self.workspace_service = (
            workspace_service if workspace_service is not None else WorkspaceService()
        )
        self._taxonomy_service = (
            taxonomy_service
            if taxonomy_service is not None
            else (
                getattr(diagnosis_service, "_taxonomy_service", None)
                or getattr(practice_service, "_taxonomy_service", None)
            )
        )
        self.wrong_service = (
            wrong_question_service
            if wrong_question_service is not None
            else (
                practice_service.wrong_question_service
                if practice_service is not None
                else WrongQuestionService(taxonomy_service=self._taxonomy_service)
            )
        )
        self.practice_service = (
            practice_service
            if practice_service is not None
            else PracticeService(
                wrong_question_service=self.wrong_service,
                workspace_service=self.workspace_service,
                taxonomy_service=self._taxonomy_service,
            )
        )
        self.diagnosis_service = (
            diagnosis_service
            if diagnosis_service is not None
            else LearningDiagnosisService(
                practice_service=self.practice_service,
                wrong_question_service=self.wrong_service,
                workspace_service=self.workspace_service,
                taxonomy_service=self._taxonomy_service,
                materials_loader=materials_loader,
            )
        )
        self.teacher_style_service = (
            teacher_style_service
            if teacher_style_service is not None
            else TeacherStyleService(taxonomy_service=self._taxonomy_service)
        )
        self._materials_loader = (
            materials_loader if materials_loader is not None else MaterialService.get_all_materials
        )
        self._material_content_loader = (
            material_content_loader
            if material_content_loader is not None
            else MaterialService.get_material_content
        )
        self._exams_loader = exams_loader if exams_loader is not None else ExamService.get_all_exams
        self._questions_loader = (
            questions_loader
            if questions_loader is not None
            else QuestionService.get_questions_by_exam_id
        )
        self._llm_client = llm_client if llm_client is not None else LLMClient

    def set_taxonomy_service(self, taxonomy_service: Optional[Any]) -> None:
        """設定或替換共用 TaxonomyService（供 Phase B2-4 讀書計畫彈性分類與無碰撞調度使用）"""
        self._taxonomy_service = taxonomy_service

    # ==================== 內部輔助：彈性分類解析與無碰撞任務比對 ====================

    def _resolve_plan_taxonomy(
        self,
        *,
        workspace_id: Optional[str],
        subject: str,
        subject_id: Optional[str],
        chapter_ids: Optional[List[str]],
        concept_ids: Optional[List[str]],
    ) -> Dict[str, Any]:
        """解析並驗證讀書計畫之正式分類資訊（支援 simple / chapter / full 深度，嚴格阻擋跨 Workspace／跨科目綁定）"""
        clean_ws = _clean_str(workspace_id) or None
        clean_subj = _clean_str(subject)
        clean_sid = _clean_str(subject_id) or None
        raw_chids = [_clean_str(x) for x in (chapter_ids or []) if _clean_str(x)]
        raw_coids = [_clean_str(x) for x in (concept_ids or []) if _clean_str(x)]
        resolver = TaxonomyResolver(self._taxonomy_service)

        subj_bundle: Optional[Dict[str, Any]] = None
        if self._taxonomy_service is not None:
            if clean_sid:
                subj_bundle = self._taxonomy_service.get_subject_bundle(clean_sid)
                if subj_bundle is None or subj_bundle["subject"].get("status") != "active":
                    raise StudyPlanValidationError(f"找不到有效科目（subject_id={clean_sid}）")
                if subj_bundle["subject"].get("workspace_id") != clean_ws:
                    raise StudyPlanValidationError(
                        f"科目（{clean_sid}）不屬於目前工作區範圍（{clean_ws!r}），禁止跨 Workspace 建立讀書計畫"
                    )
                clean_subj = _clean_str(subj_bundle["subject"].get("name")) or clean_subj
            elif clean_subj:
                s_res = resolver.resolve_subject(clean_subj, workspace_id=clean_ws)
                if s_res.get("subject_id"):
                    clean_sid = s_res["subject_id"]
                    clean_subj = s_res["subject_name"] or clean_subj
                    subj_bundle = self._taxonomy_service.get_subject_bundle(clean_sid)
        elif raw_chids or raw_coids:
            # 無 TaxonomyService 時不阻擋，但仍保留 ID 供測試／向後相容
            pass

        taxonomy_depth = (
            str(subj_bundle["subject"].get("taxonomy_depth") or "simple")
            if subj_bundle is not None
            else "simple"
        )

        active_chapters_by_id: Dict[str, Dict[str, Any]] = {}
        chapter_id_by_key: Dict[str, str] = {}
        active_concepts_by_id: Dict[str, Dict[str, Any]] = {}
        concept_name_by_id: Dict[str, str] = {}
        if subj_bundle is not None:
            for ch in subj_bundle.get("chapters") or []:
                if ch.get("status") == "active":
                    active_chapters_by_id[ch["chapter_id"]] = ch
                    ck = normalize_canonical_key(ch.get("name"))
                    if ck:
                        chapter_id_by_key[ck] = ch["chapter_id"]
                    for al in (ch.get("aliases") or []):
                        ak = normalize_canonical_key(al)
                        if ak:
                            chapter_id_by_key[ak] = ch["chapter_id"]
            for co in subj_bundle.get("concepts") or []:
                if co.get("status") == "active":
                    active_concepts_by_id[co["concept_id"]] = co
                    concept_name_by_id[co["concept_id"]] = _clean_str(co.get("name"))

        validated_chapter_ids: List[str] = []
        validated_chapter_names: List[str] = []
        if raw_chids:
            if self._taxonomy_service is not None:
                if not clean_sid or subj_bundle is None:
                    raise StudyPlanValidationError("指定 chapter_ids 時必須對應有效科目（subject_id）")
                for chid in raw_chids:
                    ch_obj = active_chapters_by_id.get(chid)
                    if ch_obj is None:
                        raise StudyPlanValidationError(
                            f"章節（{chid}）不存在或不屬於科目（{clean_sid}），禁止跨科目綁定"
                        )
                    if chid not in validated_chapter_ids:
                        validated_chapter_ids.append(chid)
                        validated_chapter_names.append(_clean_str(ch_obj.get("name")))
            else:
                validated_chapter_ids = list(dict.fromkeys(raw_chids))

        validated_concept_ids: List[str] = []
        validated_concept_names: List[str] = []
        if raw_coids:
            if self._taxonomy_service is not None:
                if not clean_sid or subj_bundle is None:
                    raise StudyPlanValidationError("指定 concept_ids 時必須對應有效科目（subject_id）")
                for cid in raw_coids:
                    co_obj = active_concepts_by_id.get(cid)
                    if co_obj is None:
                        raise StudyPlanValidationError(
                            f"概念（{cid}）不存在或不屬於科目（{clean_sid}），禁止跨科目綁定"
                        )
                    if cid not in validated_concept_ids:
                        validated_concept_ids.append(cid)
                        validated_concept_names.append(_clean_str(co_obj.get("name")))
            else:
                validated_concept_ids = list(dict.fromkeys(raw_coids))

        # 依 taxonomy_depth 規範正式綁定層級（不強迫 simple 建立章節、不強迫 chapter 建立概念）
        eff_chapter_ids = [] if taxonomy_depth == "simple" else validated_chapter_ids
        eff_concept_ids = [] if taxonomy_depth in ("simple", "chapter") else validated_concept_ids
        eff_concept_names = [] if taxonomy_depth in ("simple", "chapter") else validated_concept_names

        plan_taxonomy = None
        if clean_sid or eff_chapter_ids or eff_concept_ids:
            plan_taxonomy = build_taxonomy_binding({
                "workspace_id": clean_ws,
                "subject_id": clean_sid,
                "subject_name": clean_subj,
                "chapter_id": eff_chapter_ids[0] if len(eff_chapter_ids) == 1 else None,
                "chapter_name": validated_chapter_names[0] if len(eff_chapter_ids) == 1 and validated_chapter_names else "",
                "concept_ids": eff_concept_ids,
                "concept_names": eff_concept_names,
                "classification_status": "confirmed" if clean_sid else "unclassified",
                "classification_source": "user" if (subject_id or chapter_ids or concept_ids) else "rule_migrated",
                "is_user_locked": bool(subject_id or chapter_ids or concept_ids),
            })

        return {
            "subject_id": clean_sid,
            "subject_name": clean_subj,
            "taxonomy_depth": taxonomy_depth,
            "chapter_id_by_key": chapter_id_by_key,
            "active_chapters_by_id": active_chapters_by_id,
            "active_concepts_by_id": active_concepts_by_id,
            "validated_chapter_ids": eff_chapter_ids,
            "validated_chapter_names": [] if taxonomy_depth == "simple" else validated_chapter_names,
            "validated_concept_ids": eff_concept_ids,
            "validated_concept_names": eff_concept_names,
            "plan_taxonomy": plan_taxonomy,
        }

    def _build_task_taxonomy_fields(
        self,
        *,
        workspace_id: Optional[str],
        subject: str,
        subject_id: Optional[str],
        taxonomy_depth: str,
        chapter_name: str = "",
        chapter_id: Optional[str] = None,
        concept_name: str = "",
        concept_ids: Optional[List[str]] = None,
        chapter_id_by_key: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """依據科目分類深度為單筆讀書任務建立精準、無碰撞的正式分類欄位"""
        clean_sid = _clean_str(subject_id) or None
        clean_ch = _clean_str(chapter_name)
        clean_co = _clean_str(concept_name)

        eff_chid: Optional[str] = None
        if taxonomy_depth != "simple":
            eff_chid = _clean_str(chapter_id) or None
            if not eff_chid and clean_ch and chapter_id_by_key:
                eff_chid = chapter_id_by_key.get(normalize_canonical_key(clean_ch))

        eff_cids: List[str] = []
        if taxonomy_depth == "full" and concept_ids:
            eff_cids = list(dict.fromkeys(_clean_str(x) for x in concept_ids if _clean_str(x)))

        task_tax = None
        if clean_sid or eff_chid or eff_cids:
            task_tax = build_taxonomy_binding({
                "workspace_id": workspace_id,
                "subject_id": clean_sid,
                "subject_name": subject,
                "chapter_id": eff_chid,
                "chapter_name": clean_ch if eff_chid else "",
                "concept_ids": eff_cids,
                "concept_names": [clean_co] if (eff_cids and clean_co) else [],
                "classification_status": "confirmed" if clean_sid else "unclassified",
                "classification_source": "rule_migrated",
                "is_user_locked": False,
            })

        return {
            "subject_id": clean_sid,
            "chapter_id": eff_chid,
            "concept_ids": eff_cids,
            "taxonomy": task_tax,
        }

    def _does_item_match_task(
        self,
        task: Dict[str, Any],
        *,
        item_subject: str = "",
        item_subject_id: Optional[str] = None,
        item_chapter: str = "",
        item_chapter_id: Optional[str] = None,
        item_concept: str = "",
        item_concept_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        resolver: Optional[TaxonomyResolver] = None,
    ) -> bool:
        """嚴格判斷診斷弱點／練習表現項目是否對應指定任務：
        1. 必須先確認兩者屬於同一科目（以 subject_id 或嚴格科目名稱比對），絕不跨科匹配同名章節！
        2. 具備正式 ID 時優先以 concept_id / chapter_id 精準比對；若雙方均有 ID 但不同，直接回傳 False。
        3. 舊資料缺 ID 時，僅在確認同一科目後才以章節／概念名稱比對。
        """
        eff_resolver = resolver or TaxonomyResolver(self._taxonomy_service)
        t_subj = _clean_str(task.get("subject"))
        t_sid = _clean_str(task.get("subject_id")) or None
        it_subj = _clean_str(item_subject)
        it_sid = _clean_str(item_subject_id) or None

        if it_sid or it_subj:
            if t_sid or t_subj:
                if not eff_resolver.is_subject_match(
                    subject_a=t_subj,
                    subject_b=it_subj,
                    subject_id_a=t_sid,
                    subject_id_b=it_sid,
                    workspace_id=workspace_id,
                ):
                    return False

        t_chid = _clean_str(task.get("chapter_id")) or None
        t_cids = [_clean_str(x) for x in (task.get("concept_ids") or []) if _clean_str(x)]
        it_chid = _clean_str(item_chapter_id) or None
        it_cid = _clean_str(item_concept_id) or None

        if it_cid and t_cids:
            return it_cid in t_cids
        if it_chid and t_chid:
            return it_chid == t_chid

        # 若項目帶有正式 chapter_id 且任務亦帶有不同 chapter_id -> 嚴格不匹配
        if it_cid and t_chid and it_chid and it_chid != t_chid:
            return False

        # 舊資料或未綁定正式 ID 時（已於步驟 1 確保同科目），比對概念／章節名稱
        t_ch = _clean_str(task.get("chapter"))
        t_co = _clean_str(task.get("concept"))
        t_title = _clean_str(task.get("title"))
        target_name = _clean_str(item_concept) or _clean_str(item_chapter)
        if not target_name:
            return False

        t_ch_k = normalize_canonical_key(t_ch)
        t_co_k = normalize_canonical_key(t_co)
        target_k = normalize_canonical_key(target_name)
        if target_k and (target_k == t_co_k or target_k == t_ch_k):
            return True
        if item_concept and (item_concept in t_co or item_concept in t_title):
            return True
        if item_chapter and not item_concept and (item_chapter == t_ch or item_chapter in t_title):
            return True
        return False

    # ==================== 內部輔助：整合外部模組資料 ====================

    def _get_workspace_info(self, workspace_id: Optional[str]) -> Tuple[Optional[str], str]:
        ws_id = _clean_str(workspace_id) or None
        if not ws_id:
            return None, ""
        bundle = self.workspace_service.get_workspace(ws_id)
        if bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定課程工作區：{ws_id}")
        ws = bundle.get("workspace") or {}
        if ws.get("status") == "deleted" or ws.get("deleted_at"):
            raise StudyPlanValidationError("已刪除的課程工作區無法建立讀書計畫")
        return ws_id, _clean_str(ws.get("name"))

    def _get_scoped_materials(
        self,
        *,
        workspace_id: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        all_mats = self._materials_loader() or []
        clean_ws = _clean_str(workspace_id) or None
        clean_subj = _clean_str(subject)

        if clean_ws is not None:
            try:
                allowed = set(self.workspace_service.resolve_allowed_material_ids(clean_ws))
            except Exception:
                allowed = set()
            scoped = [m for m in all_mats if isinstance(m, dict) and _clean_str(m.get("material_id")) in allowed]
        else:
            scoped = [m for m in all_mats if isinstance(m, dict)]

        if clean_subj:
            return [m for m in scoped if _clean_str(m.get("subject")) == clean_subj]
        return scoped

    def _get_scoped_exams_and_questions(
        self,
        *,
        workspace_id: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        all_exams = self._exams_loader() or []
        clean_ws = _clean_str(workspace_id) or None
        clean_subj = _clean_str(subject)

        if clean_ws is not None:
            try:
                allowed_eids = set(self.workspace_service.resolve_allowed_exam_ids(clean_ws))
            except Exception:
                allowed_eids = set()
            scoped_exams = [
                e for e in all_exams
                if isinstance(e, dict) and _clean_str(e.get("id")) in allowed_eids
            ]
        else:
            scoped_exams = [e for e in all_exams if isinstance(e, dict)]

        if clean_subj:
            scoped_exams = [e for e in scoped_exams if _clean_str(e.get("subject")) == clean_subj]

        all_qs: List[Dict[str, Any]] = []
        for ex in scoped_exams:
            eid = _clean_str(ex.get("id"))
            if not eid:
                continue
            try:
                qs = self._questions_loader(eid) or []
                for q in qs:
                    if isinstance(q, dict):
                        all_qs.append(q)
            except Exception:
                continue
        return scoped_exams, all_qs

    @staticmethod
    def _material_chapter_label(m: Dict[str, Any]) -> str:
        ch = _clean_str(m.get("chapter"))
        if ch:
            return ch
        wk = _clean_str(m.get("week"))
        if wk:
            return f"第 {wk} 週" if wk.isdigit() else wk
        return _clean_str(m.get("title") or m.get("original_filename"))

    def get_available_chapters_for_scope(
        self,
        *,
        workspace_id: Optional[str] = None,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """唯讀取得該課程工作區或科目已上傳教材之章節清單（嚴格 Workspace 隔離，以科目＋章節分組避免跨科同名碰撞）"""
        scoped = self._get_scoped_materials(workspace_id=workspace_id, subject=subject)
        clean_subj = _clean_str(subject)
        clean_sid = _clean_str(subject_id) or None
        resolver = TaxonomyResolver(self._taxonomy_service) if (clean_sid or clean_subj or self._taxonomy_service) else None

        grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for m in scoped:
            m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
            m_subj = _clean_str(m.get("subject") or m_tax.get("subject_name"))
            m_sid = _clean_str(m.get("subject_id") or m_tax.get("subject_id")) or None
            if clean_sid and resolver is not None:
                if not resolver.is_subject_match(
                    subject_a=clean_subj,
                    subject_b=m_subj,
                    subject_id_a=clean_sid,
                    subject_id_b=m_sid,
                    workspace_id=workspace_id,
                ):
                    continue
            ch = self._material_chapter_label(m)
            if not ch:
                continue
            m_chid = _clean_str(m.get("chapter_id") or m_tax.get("chapter_id")) or None
            mid = _clean_str(m.get("material_id"))
            subj_key = f"id:{m_sid}" if m_sid else f"name:{normalize_canonical_key(m_subj or clean_subj)}"
            chap_key = f"chap_id:{m_chid}" if m_chid else f"chap_name:{normalize_canonical_key(ch)}"
            gkey = (subj_key, chap_key)
            if gkey not in grouped:
                grouped[gkey] = {
                    "chapter": ch,
                    "chapter_id": m_chid,
                    "subject": m_subj or clean_subj,
                    "subject_id": m_sid,
                    "material_ids": [],
                    "material_titles": [],
                }
            if mid and mid not in grouped[gkey]["material_ids"]:
                grouped[gkey]["material_ids"].append(mid)
            title = _clean_str(m.get("title") or m.get("original_filename"))
            if title and title not in grouped[gkey]["material_titles"]:
                grouped[gkey]["material_titles"].append(title)

        return list(grouped.values())

    def get_available_exams_for_scope(
        self,
        *,
        workspace_id: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """唯讀取得該課程工作區或全域範圍可選取之考古題清單（嚴格 Workspace 隔離）"""
        scoped_exams, _ = self._get_scoped_exams_and_questions(
            workspace_id=workspace_id, subject=subject
        )
        out: List[Dict[str, Any]] = []
        for ex in scoped_exams:
            eid = _clean_str(ex.get("id"))
            if not eid:
                continue
            try:
                q_cnt = len([q for q in (self._questions_loader(eid) or []) if isinstance(q, dict)])
            except Exception:
                q_cnt = 0
            subj = _clean_str(ex.get("subject"))
            year = _clean_str(ex.get("year"))
            etype = _clean_str(ex.get("exam_type"))
            teacher = _clean_str(ex.get("teacher"))
            fname = _clean_str(ex.get("filename")) or eid
            meta_bits = [b for b in (subj, year, etype, teacher) if b]
            meta_str = " · ".join(meta_bits)
            lbl = f"{fname}（{meta_str}｜{q_cnt} 題）" if meta_str else f"{fname}（{q_cnt} 題）"
            out.append({
                "exam_id": eid,
                "label": lbl,
                "filename": fname,
                "subject": subj,
                "teacher": teacher,
                "year": year,
                "exam_type": etype,
                "question_count": q_cnt,
            })
        return out

    def _resolve_teacher_style(
        self,
        *,
        subject: str,
        workspace_id: Optional[str],
        teacher_style_id: Optional[str],
        subject_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """嚴格依 Workspace 與科目範圍解析教師風格（Workspace 內絕不靜默跨入全域或他資料夾）"""
        clean_ws = _clean_str(workspace_id) or None
        if teacher_style_id:
            bundle = self.teacher_style_service.get_profile(_clean_str(teacher_style_id))
            if bundle and isinstance(bundle.get("profile"), dict):
                prof = bundle["profile"]
                p_ws = prof.get("workspace_id")
                if p_ws is None or p_ws == clean_ws:
                    if subject or subject_id:
                        resolver = TaxonomyResolver(self._taxonomy_service)
                        eff_p_sid = prof.get("subject_id") if p_ws == clean_ws else None
                        if not resolver.is_subject_match(
                            subject_a=subject,
                            subject_b=_clean_str(prof.get("subject")),
                            subject_id_a=subject_id,
                            subject_id_b=eff_p_sid,
                            workspace_id=clean_ws,
                        ):
                            return None
                    return prof
            return None

        if not subject and not subject_id:
            return None
        try:
            if clean_ws is not None:
                candidates = self.teacher_style_service.list_profiles(
                    subject=subject or None,
                    subject_id=subject_id,
                    workspace_id=clean_ws,
                    include_deleted=False,
                )
            else:
                candidates = self.teacher_style_service.list_profiles(
                    subject=subject or None,
                    subject_id=subject_id,
                    global_only=True,
                    include_deleted=False,
                )
            if not candidates:
                return None
            first_pid = candidates[0].get("profile_id")
            if first_pid:
                bundle = self.teacher_style_service.get_profile(first_pid)
                if bundle and isinstance(bundle.get("profile"), dict):
                    return bundle["profile"]
        except Exception:
            return None
        return None

    @staticmethod
    def _summarize_teacher_style(prof: Optional[Dict[str, Any]]) -> Tuple[str, List[str], str]:
        if not prof:
            return "", [], ""
        teacher = _clean_str(prof.get("teacher")) or "授課教師"
        stats = prof.get("sample_stats") or {}
        dims = prof.get("style_dimensions") or {}
        conf = prof.get("confidence") or {}

        type_pcts = stats.get("type_percentages") or {}
        top_types = sorted(type_pcts.items(), key=lambda kv: kv[1], reverse=True)[:3]
        type_hint = "、".join(f"{k}({v:.0f}%)" for k, v in top_types) if top_types else ""

        topic_terms: List[str] = []
        for ft in (dims.get("frequent_topics") or []):
            if isinstance(ft, dict) and _clean_str(ft.get("topic")):
                topic_terms.append(_clean_str(ft.get("topic")))

        parts = [f"參考教師：{teacher}"]
        if type_hint:
            parts.append(f"常見題型：{type_hint}")
        if topic_terms:
            parts.append(f"常見考點：{'、'.join(topic_terms[:4])}")
        if conf.get("level") in ("insufficient", "low"):
            parts.append("（樣本有限，僅供輔助參考）")
        return "｜".join(parts), topic_terms, type_hint

    # ==================== Step 4.1 + 4.2：AI 科目難度初步判斷（嚴格僅使用本次選取資料） ====================

    def analyze_subject_difficulty(
        self,
        *,
        workspace_id: Optional[str] = None,
        subject: Optional[str] = None,
        selected_material_chapters: Optional[List[str]] = None,
        selected_material_ids: Optional[List[str]] = None,
        selected_exam_ids: Optional[List[str]] = None,
        manual_chapters: Optional[List[str]] = None,
        use_llm: bool = True,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        timeout: int = 20,
    ) -> Dict[str, Any]:
        """依據「本次計畫實際選取」之資料來源初步分析科目難度（Step 4.2 嚴格範圍隔離）。

        資料來源嚴格規則：
        1. 教材：
           - 若傳入 selected_material_ids（含空清單 []）：嚴格僅使用清單內的教材（[] 表示 0 份教材）。
           - 否則若傳入 selected_material_chapters（含空清單 []）：嚴格僅使用符合勾選章節的教材（[] 表示 0 份教材，絕不回退全系統教材）。
           - 否則（兩者皆為 None）：僅在明確指定課程工作區（workspace_id != None）時使用該工作區已綁定教材；
             全域模式（workspace_id is None）未選取時一律為 0 份教材，絕不掃描全系統未勾選教材。
        2. 考古題：
           - 若傳入 selected_exam_ids（含空清單 []）：嚴格僅使用清單內的考卷與題目（[] 表示 0 份考卷、0 題）。
           - 否則（selected_exam_ids is None）：僅在明確指定課程工作區時使用該工作區已綁定考卷；
             全域模式未選取時一律為 0 份考卷，絕不掃描全系統未勾選考題。
        3. 誠實揭露資料來源與信心程度：
           - 有選取教材＋考題：materials_and_exams（high）
           - 只有選取教材：materials_only（high/medium）
           - 只有選取考題：exams_only（medium/low）
           - 只有手動考試範圍：manual_scope_only（low）
           - 只有科目名稱：subject_knowledge_only（low）
        """
        ws_id = _clean_str(workspace_id) or None
        ws_name = ""
        if ws_id:
            try:
                ws_id, ws_name = self._get_workspace_info(ws_id)
            except StudyPlanServiceError:
                ws_id = None

        clean_subj = _clean_str(subject) or ws_name or "一般科目"
        clean_manual_ch = [_clean_str(c) for c in (manual_chapters or []) if _clean_str(c)]

        # 1. 嚴格依本次選取解析教材證據（絕不偷撈未勾選教材）
        if selected_material_ids is not None:
            id_set = {_clean_str(x) for x in selected_material_ids if _clean_str(x)}
            if id_set:
                cand_mats = self._get_scoped_materials(workspace_id=ws_id, subject=None)
                scoped_mats = [m for m in cand_mats if _clean_str(m.get("material_id")) in id_set]
            else:
                scoped_mats = []
        elif selected_material_chapters is not None:
            sel_set = {_clean_str(c) for c in selected_material_chapters if _clean_str(c)}
            if sel_set:
                cand_mats = self._get_scoped_materials(workspace_id=ws_id, subject=None)
                scoped_mats = [
                    m for m in cand_mats
                    if self._material_chapter_label(m) in sel_set
                    or _clean_str(m.get("chapter")) in sel_set
                    or _clean_str(m.get("title") or m.get("original_filename")) in sel_set
                ]
            else:
                scoped_mats = []
        elif ws_id is not None:
            scoped_mats = self._get_scoped_materials(workspace_id=ws_id, subject=None)
        else:
            # 全域模式且未傳入選取教材 -> 嚴格 0 份教材，不可自動把全系統已上傳教材納入
            scoped_mats = []

        mat_text_chars = 0
        mat_math_hits = 0
        mat_pages = 0
        for m in scoped_mats[:8]:
            mid = _clean_str(m.get("material_id"))
            mat_pages += int(m.get("page_count") or 0)
            if mid:
                try:
                    content = self._material_content_loader(mid) or {}
                    for pg in (content.get("pages") or [])[:15]:
                        txt = str(pg.get("text") or "")
                        mat_text_chars += len(txt)
                        mat_math_hits += len(_MATH_SYMBOL_RE.findall(txt))
                    for sec in (content.get("sections") or [])[:40]:
                        txt = str(sec.get("text") or "")
                        mat_text_chars += len(txt)
                        mat_math_hits += len(_MATH_SYMBOL_RE.findall(txt))
                except Exception:
                    pass

        # 2. 嚴格依本次選取解析考古題證據（絕不偷撈未勾選考古題）
        if selected_exam_ids is not None:
            eid_set = {_clean_str(x) for x in selected_exam_ids if _clean_str(x)}
            if eid_set:
                cand_exams, _ = self._get_scoped_exams_and_questions(workspace_id=ws_id, subject=None)
                scoped_exams = [e for e in cand_exams if _clean_str(e.get("id")) in eid_set]
                scoped_qs: List[Dict[str, Any]] = []
                for ex in scoped_exams:
                    eid = _clean_str(ex.get("id"))
                    if not eid:
                        continue
                    try:
                        for q in (self._questions_loader(eid) or []):
                            if isinstance(q, dict):
                                scoped_qs.append(q)
                    except Exception:
                        continue
            else:
                scoped_exams, scoped_qs = [], []
        elif ws_id is not None:
            scoped_exams, scoped_qs = self._get_scoped_exams_and_questions(
                workspace_id=ws_id, subject=None
            )
        else:
            # 全域模式且未傳入選取考卷 -> 嚴格 0 份考卷，不可自動掃描全系統考題
            scoped_exams, scoped_qs = [], []

        total_qs = len(scoped_qs)
        calc_or_proof_cnt = sum(
            1 for q in scoped_qs
            if _clean_str(q.get("question_type")) in ("計算題", "問答題", "證明題", "簡答題")
        )
        subq_or_tbl_cnt = sum(
            1 for q in scoped_qs
            if (q.get("sub_questions") or q.get("tables") or q.get("formulas"))
        )
        qtype_variety = len({_clean_str(q.get("question_type")) for q in scoped_qs if _clean_str(q.get("question_type"))})

        has_materials = len(scoped_mats) > 0
        has_exams = len(scoped_exams) > 0 and total_qs > 0
        has_manual_scope = len(clean_manual_ch) > 0

        # 3. 決定資料來源與信心等級（誠實揭露，絕不誇大）
        if has_materials and has_exams:
            diff_source = "materials_and_exams"
            diff_conf = "high"
        elif has_materials:
            diff_source = "materials_only"
            diff_conf = "high" if (mat_text_chars >= 600 or len(scoped_mats) >= 2) else "medium"
        elif has_exams:
            diff_source = "exams_only"
            diff_conf = "medium" if total_qs >= 3 else "low"
        elif has_manual_scope:
            diff_source = "manual_scope_only"
            diff_conf = "low"
        else:
            diff_source = "subject_knowledge_only"
            diff_conf = "low"

        # 4. 確定性規則難度評分（0..100，保底且完全可解釋）
        score = 50.0
        reason_parts: List[str] = []

        if has_materials:
            if mat_math_hits >= 12 or mat_pages >= 40 or mat_text_chars >= 2500:
                score += 22.0
                reason_parts.append(f"本次選取 {len(scoped_mats)} 份教材內容包含較高密度之公式、推導或概念細節")
            elif mat_math_hits >= 4 or mat_text_chars >= 400:
                score += 12.0
                reason_parts.append(f"本次選取 {len(scoped_mats)} 份教材涵蓋多項需理解與應用的核心觀念")
            else:
                reason_parts.append(f"本次選取 {len(scoped_mats)} 份教材大綱，整體份量與結構屬一般程度")

        if has_exams:
            calc_ratio = calc_or_proof_cnt / float(max(1, total_qs))
            complex_ratio = subq_or_tbl_cnt / float(max(1, total_qs))
            if calc_ratio >= 0.5 or complex_ratio >= 0.4:
                score += 20.0
                reason_parts.append(
                    f"本次選取考古題（{len(scoped_exams)} 份共 {total_qs} 題）包含較高比例之計算／應用或複合子題（{round(calc_ratio * 100)}%）"
                )
            elif qtype_variety >= 3:
                score += 10.0
                reason_parts.append(f"本次選取考古題（{len(scoped_exams)} 份共 {total_qs} 題）題型多元（{qtype_variety} 類），須兼顧觀念與實作")
            else:
                reason_parts.append(f"本次選取考古題（{len(scoped_exams)} 份共 {total_qs} 題）以標準題型為主")

        if not has_materials and not has_exams:
            hay = f"{clean_subj} {' '.join(clean_manual_ch)}"
            if any(c in hay for c in _VERY_HARD_SUBJECT_CUES):
                score = 78.0
            elif any(c in hay for c in _HARD_SUBJECT_CUES):
                score = 64.0
            elif any(c in hay for c in _EASY_SUBJECT_CUES):
                score = 32.0
            else:
                score = 50.0

            if has_manual_scope:
                if len(clean_manual_ch) >= 5:
                    score += 8.0
                reason_parts.append(
                    f"尚未提供實際教材或考題，僅依手動範圍（{len(clean_manual_ch)} 項主題）與「{clean_subj}」一般學科知識提供初步估計"
                )
            else:
                reason_parts.append(
                    f"目前僅有科目名稱「{clean_subj}」，尚未選取教材與考古題（資料不足），故僅依一般學科知識提供低信心暫定難度（不代表實際授課教師考題難度）"
                )

        if score >= 80.0:
            rule_diff = "非常困難"
        elif score >= 62.0:
            rule_diff = "困難"
        elif score <= 38.0:
            rule_diff = "簡單"
        else:
            rule_diff = "普通"

        suggested_diff = rule_diff
        reason_text = "；".join(reason_parts) + "。"
        analysis_mode = "rule_based"

        # 5. 選配 LLM 輔助判斷（共用 LLMClient，失敗或無金鑰時平滑回退規則結果，絕不洩漏金鑰）
        if use_llm:
            try:
                is_pers = str(ai_source or "").strip().lower() == "personal"
                rt = (
                    self._llm_client.resolve_runtime_config(
                        ai_source="personal",
                        provider=provider,
                        model=model,
                        personal_key=personal_key,
                    )
                    if is_pers
                    else self._llm_client.resolve_runtime_config(ai_source="platform")
                )
                if rt.get("has_key"):
                    evidence_brief = (
                        f"科目：{clean_subj}\n"
                        f"資料來源：{DIFFICULTY_SOURCE_LABELS[diff_source]}（信心：{DIFFICULTY_CONFIDENCE_LABELS[diff_conf]}）\n"
                        f"本次選取教材數：{len(scoped_mats)}（公式密度指標：{mat_math_hits}）\n"
                        f"本次選取考卷數：{len(scoped_exams)}（總題數：{total_qs}，計算/問答題數：{calc_or_proof_cnt}）\n"
                        f"手動範圍：{', '.join(clean_manual_ch[:10]) or '無'}\n"
                    )
                    prompt = (
                        "你是 StudyFlow 課程難度評估助理。請僅依據下列真實提供的證據評估科目準備難度，"
                        "若未提供教材或考題，不可假裝已看過教材或知道授課老師出題風格。\n"
                        "請嚴格回傳 JSON：{\"difficulty\": \"簡單|普通|困難|非常困難\", \"reason\": \"繁體中文 80 字內簡短依據\"}\n"
                        f"<EVIDENCE>\n{evidence_brief}</EVIDENCE>"
                    )
                    resp = self._llm_client.generate_json(
                        prompt,
                        temperature=0.2,
                        max_tokens=300,
                        timeout=timeout,
                        provider=rt.get("provider"),
                        model=rt.get("model"),
                        api_key=personal_key if is_pers else None,
                    )
                    if isinstance(resp, dict) and resp.get("difficulty") in VALID_DIFFICULTIES:
                        suggested_diff = resp["difficulty"]
                        llm_reason = _clean_str(resp.get("reason"))
                        if llm_reason:
                            if diff_source in ("manual_scope_only", "subject_knowledge_only"):
                                reason_text = f"{llm_reason}（資料來源：{DIFFICULTY_SOURCE_LABELS[diff_source]}，尚未分析實際教材或考題）"
                            else:
                                reason_text = llm_reason
                        analysis_mode = "llm_assisted"
            except Exception:
                # 雲端 AI 失敗或設定無效時，平滑使用確定性規則評估
                pass

        return {
            "ai_suggested_difficulty": suggested_diff,
            "difficulty_source": diff_source,
            "difficulty_source_label": DIFFICULTY_SOURCE_LABELS[diff_source],
            "difficulty_confidence": diff_conf,
            "difficulty_confidence_label": DIFFICULTY_CONFIDENCE_LABELS[diff_conf],
            "difficulty_reason": reason_text,
            "analysis_mode": analysis_mode,
            "evidence_summary": {
                "material_count": len(scoped_mats),
                "exam_count": len(scoped_exams),
                "question_count": total_qs,
                "manual_scope_count": len(clean_manual_ch),
                "selected_material_ids": [
                    _clean_str(m.get("material_id")) for m in scoped_mats if _clean_str(m.get("material_id"))
                ],
                "selected_exam_ids": [
                    _clean_str(e.get("id")) for e in scoped_exams if _clean_str(e.get("id"))
                ],
            },
        }

    def reanalyze_plan_difficulty(
        self,
        plan_id: str,
        *,
        selected_material_chapters: Optional[List[str]] = None,
        selected_material_ids: Optional[List[str]] = None,
        selected_exam_ids: Optional[List[str]] = None,
        use_llm: bool = True,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """針對既有計畫重新執行 AI 難度分析（Step 4.2 嚴格遵守原計畫選取之資料範圍，絕不擅自覆蓋使用者確認難度）"""
        bundle = self.repository.load_plan(plan_id)
        if bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")
        plan = bundle["plan"]

        has_explicit_override = (
            selected_material_chapters is not None
            or selected_material_ids is not None
            or selected_exam_ids is not None
        )
        if has_explicit_override:
            eff_mat_chs = selected_material_chapters
            eff_mat_ids = selected_material_ids
            eff_exam_ids = selected_exam_ids if selected_exam_ids is not None else list(plan.get("selected_exam_ids") or [])
        elif plan.get("explicit_source_selection"):
            # 嚴格沿用建立本計畫時實際勾選的教材與考古題（空清單即代表 0 份，絕不偷撈全系統）
            saved_mat_ids = list(plan.get("selected_material_ids") or [])
            saved_mat_chs = list(plan.get("selected_material_chapters") or [])
            eff_mat_ids = saved_mat_ids if saved_mat_ids else None
            eff_mat_chs = saved_mat_chs
            eff_exam_ids = list(plan.get("selected_exam_ids") or [])
        else:
            # 舊版或工作區自動綁定計畫向後相容：僅於工作區教材模式時採用該工作區綁定資料；其餘一律不掃描全系統
            if plan.get("scope_mode") == "materials" and plan.get("workspace_id"):
                eff_mat_ids = None
                eff_mat_chs = None
                eff_exam_ids = None
            else:
                eff_mat_ids = None
                eff_mat_chs = []
                eff_exam_ids = []

        manual_chs: Optional[List[str]] = None
        if plan.get("scope_mode") == "manual_scope":
            manual_chs = list(plan.get("scope_chapters") or [])
        elif plan.get("scope_mode") == "materials":
            sel_ch_set = set(plan.get("selected_material_chapters") or [])
            extra_man = [c for c in (plan.get("scope_chapters") or []) if c not in sel_ch_set]
            manual_chs = extra_man if extra_man else None

        res = self.analyze_subject_difficulty(
            workspace_id=plan.get("workspace_id"),
            subject=plan.get("subject"),
            selected_material_chapters=eff_mat_chs,
            selected_material_ids=eff_mat_ids,
            selected_exam_ids=eff_exam_ids,
            manual_chapters=manual_chs,
            use_llm=use_llm,
            ai_source=ai_source,
            provider=provider,
            model=model,
            personal_key=personal_key,
        )
        now = utc_now_iso()
        plan["pending_difficulty_reanalysis"] = {
            "ai_suggested_difficulty": res["ai_suggested_difficulty"],
            "difficulty_source": res["difficulty_source"],
            "difficulty_confidence": res["difficulty_confidence"],
            "difficulty_reason": res["difficulty_reason"],
            "analyzed_at": now,
        }
        plan["updated_at"] = now
        saved = self.repository.save_plan(bundle)
        return {"bundle": saved, "analysis": res}

    def confirm_plan_difficulty(
        self,
        plan_id: str,
        confirmed_difficulty: str,
        *,
        adopt_pending_meta: bool = True,
        trigger_replan: bool = False,
        today: Optional[str] = None,
    ) -> Dict[str, Any]:
        """使用者明確確認或修改既有計畫之科目難度（可選擇是否同時套用新 AI 分析中繼並重排）"""
        clean_diff = _clean_str(confirmed_difficulty)
        if clean_diff not in VALID_DIFFICULTIES:
            raise StudyPlanValidationError(f"無效的科目難度：{confirmed_difficulty!r}（僅允許 {', '.join(VALID_DIFFICULTIES)}）")
        bundle = self.repository.load_plan(plan_id)
        if bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")
        plan = bundle["plan"]
        pending = plan.get("pending_difficulty_reanalysis")
        if adopt_pending_meta and isinstance(pending, dict):
            plan["ai_suggested_difficulty"] = pending.get("ai_suggested_difficulty") or plan.get("ai_suggested_difficulty")
            plan["difficulty_source"] = pending.get("difficulty_source") or plan.get("difficulty_source")
            plan["difficulty_confidence"] = pending.get("difficulty_confidence") or plan.get("difficulty_confidence")
            plan["difficulty_reason"] = pending.get("difficulty_reason") or plan.get("difficulty_reason")
        plan["user_confirmed_difficulty"] = clean_diff
        plan["pending_difficulty_reanalysis"] = None
        plan["updated_at"] = utc_now_iso()
        saved = self.repository.save_plan(bundle)
        if trigger_replan:
            return self.dynamically_adjust_plan(
                plan_id,
                today=today,
                trigger="difficulty_confirmed",
                reason=f"使用者確認科目難度為「{clean_diff}」，依新難度重新平衡後續排程",
            )
        return {"bundle": saved, "changed": True}

    # ==================== 排程日期、緊迫度與雙模式容量分配 ====================

    @staticmethod
    def _generate_study_dates(
        start_d: date,
        end_d: date,
        study_weekdays: Sequence[int],
        *,
        min_slots: int = 1,
        max_extension_days: int = 90,
    ) -> List[date]:
        allowed = set(normalize_study_weekdays(list(study_weekdays)))
        days: List[date] = []
        cur = start_d
        while cur <= end_d:
            if cur.weekday() in allowed:
                days.append(cur)
            cur += timedelta(days=1)

        ext_cur = end_d + timedelta(days=1)
        ext_limit = end_d + timedelta(days=max_extension_days)
        while len(days) < min_slots and ext_cur <= ext_limit:
            if ext_cur.weekday() in allowed:
                days.append(ext_cur)
            ext_cur += timedelta(days=1)
        return days

    @classmethod
    def _assess_exam_urgency(
        cls,
        *,
        start_d: date,
        target_end_d: date,
        has_exam_date: bool,
        schedule_mode: str,
        daily_minutes: int,
        buffer_ratio: float,
        study_weekdays: Sequence[int],
        weekly_time_slots: Dict[str, List[Dict[str, str]]],
        break_minutes: int,
        pending_tasks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """計算考試緊迫程度並明確區分「重要程度」與「時間緊迫程度」，時間不足時產出誠實建議"""
        days_left = max(0, (target_end_d - start_d).days)
        effective_weekdays = (
            sorted(int(k) for k in weekly_time_slots.keys())
            if (schedule_mode == "date_and_time" and weekly_time_slots)
            else normalize_study_weekdays(list(study_weekdays))
        )
        study_days = [
            d for d in cls._generate_study_dates(start_d, max(start_d, target_end_d), effective_weekdays, min_slots=0)
            if d <= target_end_d
        ]
        remaining_study_days = len(study_days)
        total_needed_mins = sum(int(t.get("estimated_minutes", 30)) for t in pending_tasks)

        if schedule_mode == "date_and_time" and weekly_time_slots:
            total_cap_mins = 0
            for d in study_days:
                slots = weekly_time_slots.get(str(d.weekday())) or []
                for sl in slots:
                    sm, em = parse_hhmm(sl["start"]), parse_hhmm(sl["end"])
                    if sm is not None and em is not None and em > sm:
                        # 扣除預估休息比例估算實際淨學習容量
                        slot_len = em - sm
                        est_breaks = max(0, (slot_len // 45)) * break_minutes
                        total_cap_mins += max(0, slot_len - est_breaks)
        else:
            eff_per_day = max(15, int(round(daily_minutes * (1.0 - buffer_ratio))))
            total_cap_mins = remaining_study_days * eff_per_day

        load_ratio = (total_needed_mins / float(total_cap_mins)) if total_cap_mins > 0 else (9.9 if total_needed_mins > 0 else 0.0)
        shortfall_mins = max(0, total_needed_mins - total_cap_mins)

        if shortfall_mins > 0 or (has_exam_date and days_left <= 3 and load_ratio > 0.85):
            level = "critical"
            urg_boost = 18.0
        elif (has_exam_date and days_left <= 7 and load_ratio >= 0.65) or load_ratio >= 0.85:
            level = "high"
            urg_boost = 12.0
        elif load_ratio >= 0.5 or (has_exam_date and days_left <= 14):
            level = "moderate"
            urg_boost = 5.0
        else:
            level = "low"
            urg_boost = 0.0

        date_desc = f"距考試剩餘 {days_left} 天（可讀書日 {remaining_study_days} 天）" if has_exam_date else f"彈性 14 天週期（可讀書日 {remaining_study_days} 天）"
        summary = (
            f"{URGENCY_LABELS[level]}：{date_desc}；待完成總量約 {total_needed_mins} 分鐘，"
            f"區間淨可用容量約 {total_cap_mins} 分鐘。"
        )
        shortfall_advice = ""
        if shortfall_mins > 0:
            priority_titles = [
                t["title"] for t in sorted(pending_tasks, key=lambda x: -float(x.get("importance_score", 50.0)))[:3]
            ]
            extra_per_day = int(round(shortfall_mins / float(max(1, remaining_study_days))))
            shortfall_advice = (
                f"準備時間不足（約短缺 {shortfall_mins} 分鐘）：建議優先處理「{'、'.join(priority_titles)}」，"
                f"並可考慮每日增加約 {max(15, extra_per_day)} 分鐘、增加每週可讀書日，或縮減非核心章節範圍。"
            )

        return {
            "urgency_level": level,
            "urgency_boost": urg_boost,
            "days_left": days_left,
            "remaining_study_days": remaining_study_days,
            "total_needed_minutes": total_needed_mins,
            "total_capacity_minutes": total_cap_mins,
            "shortfall_minutes": shortfall_mins,
            "urgency_summary": summary,
            "capacity_shortfall_advice": shortfall_advice,
        }

    @classmethod
    def _allocate_tasks_to_dates(
        cls,
        tasks: List[Dict[str, Any]],
        *,
        start_d: date,
        target_end_d: date,
        daily_minutes: int,
        buffer_ratio: float,
        study_weekdays: Sequence[int],
        existing_used_minutes: Optional[Dict[str, int]] = None,
        reserve_sprint_days: bool = True,
    ) -> Tuple[List[Dict[str, Any]], str, int]:
        """模式 A（date_only）：依優先度與每日緩衝容量分配日期，start_time/end_time 一律為 None"""
        if not tasks:
            return [], "", 0

        effective_cap = max(15, int(round(daily_minutes * (1.0 - buffer_ratio))))
        hard_cap = max(effective_cap, int(daily_minutes))
        used_map: Dict[str, int] = defaultdict(int, existing_used_minutes or {})

        base_dates = cls._generate_study_dates(
            start_d, max(start_d, target_end_d), study_weekdays, min_slots=1
        )
        sprint_tasks = [t for t in tasks if t.get("task_type") == "exam_sprint_review"]
        regular_tasks = [t for t in tasks if t.get("task_type") != "exam_sprint_review"]

        if reserve_sprint_days and sprint_tasks and len(base_dates) >= 3:
            regular_window = base_dates[:-1]
            sprint_window = base_dates[-1:]
        else:
            regular_window = base_dates
            sprint_window = base_dates[-1:] if base_dates else [start_d]

        regular_sorted = sorted(
            regular_tasks,
            key=lambda t: (
                _PRIORITY_RANK.get(t.get("priority", "medium"), 1),
                -float(t.get("priority_score", 50.0)),
                _TYPE_PHASE_ORDER.get(t.get("task_type", "concept_review"), 5),
                t.get("chapter", ""),
                t.get("task_id", ""),
            ),
        )

        allowed_wd = set(normalize_study_weekdays(list(study_weekdays)))
        overflow_count = 0

        def _assign(task_obj: Dict[str, Any], candidate_dates: List[date]) -> None:
            nonlocal overflow_count
            est = int(task_obj.get("estimated_minutes", 30))
            task_obj["start_time"] = None
            task_obj["end_time"] = None
            task_obj["break_after_minutes"] = 0

            for d in candidate_dates:
                ds = format_iso_date(d)
                if used_map[ds] + est <= effective_cap:
                    task_obj["scheduled_date"] = ds
                    used_map[ds] += est
                    return

            for d in candidate_dates:
                ds = format_iso_date(d)
                if used_map[ds] == 0 and (est <= hard_cap or est > effective_cap):
                    task_obj["scheduled_date"] = ds
                    used_map[ds] += est
                    return

            for d in candidate_dates:
                ds = format_iso_date(d)
                if used_map[ds] + est <= hard_cap:
                    task_obj["scheduled_date"] = ds
                    used_map[ds] += est
                    return

            overflow_count += 1
            cur = (candidate_dates[-1] if candidate_dates else target_end_d) + timedelta(days=1)
            for _ in range(180):
                if cur.weekday() in allowed_wd:
                    ds = format_iso_date(cur)
                    if used_map[ds] + est <= effective_cap or used_map[ds] == 0:
                        task_obj["scheduled_date"] = ds
                        used_map[ds] += est
                        return
                cur += timedelta(days=1)
            fallback_ds = format_iso_date(cur)
            task_obj["scheduled_date"] = fallback_ds
            used_map[fallback_ds] += est

        for t in regular_sorted:
            _assign(t, regular_window)
        for st in sprint_tasks:
            _assign(st, sprint_window)

        warning_msg = ""
        if overflow_count > 0:
            warning_msg = (
                f"提醒：準備時間不足（每日可用 {daily_minutes} 分鐘，含緩衝），"
                f"已依優先度保留核心項目並將 {overflow_count} 筆任務順延至後續可讀書日，未強制超量堆疊於單日。"
            )

        all_assigned = regular_sorted + sprint_tasks
        all_assigned.sort(
            key=lambda x: (
                x.get("scheduled_date", ""),
                _PRIORITY_RANK.get(x.get("priority", "medium"), 1),
                _TYPE_PHASE_ORDER.get(x.get("task_type", "concept_review"), 5),
                x.get("task_id", ""),
            )
        )
        return all_assigned, warning_msg, overflow_count

    @classmethod
    def _allocate_tasks_to_time_slots(
        cls,
        tasks: List[Dict[str, Any]],
        *,
        start_d: date,
        target_end_d: date,
        weekly_time_slots: Dict[str, List[Dict[str, str]]],
        break_minutes: int = 10,
        existing_occupied_intervals: Optional[Dict[str, List[Tuple[int, int]]]] = None,
        reserve_sprint_days: bool = True,
    ) -> Tuple[List[Dict[str, Any]], str, int]:
        """模式 B（date_and_time）：將任務精準分配至每週可讀書具體時段（支援單日多時段、拆分長任務、獨立休息時間、嚴禁重疊）"""
        if not tasks:
            return [], "", 0

        norm_slots = normalize_weekly_time_slots(weekly_time_slots)
        if not norm_slots:
            raise StudyPlanValidationError("精細時間模式至少需要設定一個有效的每週可讀書時段（結束時間須晚於開始時間）")

        allowed_wd = sorted(int(k) for k in norm_slots.keys())
        brk = max(0, min(30, int(break_minutes)))
        occupied: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for ds, ivs in (existing_occupied_intervals or {}).items():
            for s, e in ivs:
                if e > s:
                    occupied[ds].append((s, e))

        # 建立可用時間區塊（free blocks）輔助：扣除既有已佔用（例如今日已完成任務）區段
        def _free_blocks_for_date(d: date) -> List[List[int]]:
            ds = format_iso_date(d)
            day_slots = norm_slots.get(str(d.weekday())) or []
            occ = sorted(occupied.get(ds) or [])
            free: List[List[int]] = []
            for sl in day_slots:
                sm, em = parse_hhmm(sl["start"]), parse_hhmm(sl["end"])
                if sm is None or em is None or em <= sm:
                    continue
                segments = [[sm, em]]
                for os_, oe_ in occ:
                    next_segs = []
                    for a, b in segments:
                        if oe_ <= a or os_ >= b:
                            next_segs.append([a, b])
                        else:
                            if os_ > a:
                                next_segs.append([a, os_])
                            if oe_ < b:
                                # 已完成任務結束後預留休息緩衝
                                nxt_start = min(b, oe_ + brk)
                                if nxt_start < b:
                                    next_segs.append([nxt_start, b])
                    segments = next_segs
                for a, b in segments:
                    if b - a >= 10:
                        free.append([a, b])
            return free

        # 預建日期視窗 + 額外延伸安全緩衝日（最多 180 天）
        window_dates = cls._generate_study_dates(start_d, max(start_d, target_end_d), allowed_wd, min_slots=1)
        sprint_tasks = [t for t in tasks if t.get("task_type") == "exam_sprint_review"]
        regular_tasks = [t for t in tasks if t.get("task_type") != "exam_sprint_review"]

        if reserve_sprint_days and sprint_tasks and len(window_dates) >= 3:
            sprint_anchor_date = window_dates[-1]
            regular_limit_date = window_dates[-2]
        else:
            sprint_anchor_date = window_dates[-1]
            regular_limit_date = target_end_d

        # 建立可滾動消耗之每日 free blocks 快取
        day_blocks_cache: Dict[str, List[List[int]]] = {}
        day_last_task_in_block: Dict[Tuple[str, int], Dict[str, Any]] = {}

        def _get_blocks(d: date) -> List[List[int]]:
            ds = format_iso_date(d)
            if ds not in day_blocks_cache:
                day_blocks_cache[ds] = _free_blocks_for_date(d)
            return day_blocks_cache[ds]

        def _iter_dates_from(anchor: date, max_days: int = 180) -> List[date]:
            out: List[date] = []
            cur = anchor
            for _ in range(max_days):
                if cur.weekday() in allowed_wd:
                    out.append(cur)
                cur += timedelta(days=1)
            return out

        regular_sorted = sorted(
            regular_tasks,
            key=lambda t: (
                _PRIORITY_RANK.get(t.get("priority", "medium"), 1),
                -float(t.get("priority_score", 50.0)),
                _TYPE_PHASE_ORDER.get(t.get("task_type", "concept_review"), 5),
                t.get("chapter", ""),
                t.get("task_id", ""),
            ),
        )

        placed_results: List[Dict[str, Any]] = []
        overflow_count = 0

        def _place_single_or_split(task_obj: Dict[str, Any], search_dates: List[date], deadline_d: date) -> None:
            nonlocal overflow_count
            remaining = int(task_obj.get("estimated_minutes", 30))
            parts: List[Tuple[str, int, int, int]] = []  # (date_str, block_idx, s_min, e_min)

            # 1) 優先嘗試在目標期限（deadline_d）內之單一可用時段完整放下（不拆段）
            for d in search_dates:
                if d > deadline_d:
                    break
                ds = format_iso_date(d)
                blocks = _get_blocks(d)
                for b_idx, blk in enumerate(blocks):
                    avail = blk[1] - blk[0]
                    if avail >= remaining:
                        s_m = blk[0]
                        e_m = s_m + remaining
                        if (ds, b_idx) in day_last_task_in_block:
                            day_last_task_in_block[(ds, b_idx)]["break_after_minutes"] = brk
                        blk[0] = e_m + brk
                        task_obj["scheduled_date"] = ds
                        task_obj["start_time"] = format_hhmm(s_m)
                        task_obj["end_time"] = format_hhmm(e_m)
                        task_obj["break_after_minutes"] = 0
                        day_last_task_in_block[(ds, b_idx)] = task_obj
                        placed_results.append(task_obj)
                        return

            # 2) 無法在單一時段完整放下 -> 依最小學習片段（>= 15 分鐘）安全拆段跨時段／跨日安排
            min_chunk = 15
            for d in search_dates:
                if remaining <= 0:
                    break
                ds = format_iso_date(d)
                blocks = _get_blocks(d)
                for b_idx, blk in enumerate(blocks):
                    if remaining <= 0:
                        break
                    avail = blk[1] - blk[0]
                    if avail < min_chunk and avail < remaining:
                        continue
                    take = min(remaining, avail)
                    if take < 10:
                        continue
                    # 避免剩下無法獨立成段的極小尾數（< 10 分）
                    leftover = remaining - take
                    if 0 < leftover < 10 and take - (10 - leftover) >= min_chunk:
                        take -= (10 - leftover)
                    s_m = blk[0]
                    e_m = s_m + take
                    blk[0] = e_m + brk
                    parts.append((ds, b_idx, s_m, e_m))
                    remaining -= take

            if not parts:
                # 找不到時段（極端情況）
                overflow_count += 1
                return

            if len(parts) == 1:
                ds, b_idx, s_m, e_m = parts[0]
                if (ds, b_idx) in day_last_task_in_block:
                    day_last_task_in_block[(ds, b_idx)]["break_after_minutes"] = brk
                task_obj["scheduled_date"] = ds
                task_obj["start_time"] = format_hhmm(s_m)
                task_obj["end_time"] = format_hhmm(e_m)
                task_obj["estimated_minutes"] = e_m - s_m
                task_obj["break_after_minutes"] = 0
                day_last_task_in_block[(ds, b_idx)] = task_obj
                if parse_iso_date(ds) > deadline_d:
                    overflow_count += 1
                placed_results.append(task_obj)
                return

            # 多段拆分：原任務保留為第 1 段，其餘建立同 split_group_id 關聯子段，總時間嚴格等於原預估時間
            grp_id = task_obj.get("split_group_id") or new_uuid()
            total_parts = len(parts)
            base_title = re.sub(r"（第\s*\d+/\d+\s*段）$", "", task_obj["title"]).strip()
            overflowed_any = False

            for idx_p, (ds, b_idx, s_m, e_m) in enumerate(parts, start=1):
                seg = copy.deepcopy(task_obj) if idx_p > 1 else task_obj
                if idx_p > 1:
                    seg["task_id"] = new_uuid()
                seg["title"] = f"{base_title}（第 {idx_p}/{total_parts} 段）"
                seg["scheduled_date"] = ds
                seg["start_time"] = format_hhmm(s_m)
                seg["end_time"] = format_hhmm(e_m)
                seg["estimated_minutes"] = e_m - s_m
                seg["break_after_minutes"] = 0
                seg["split_group_id"] = grp_id
                seg["split_part_label"] = f"第 {idx_p}/{total_parts} 段"
                seg["schedule_reasons"] = _dedup_reasons(
                    list(seg.get("schedule_reasons") or []) + ["任務時間超出單一時段，已自動拆分安排"]
                )
                if (ds, b_idx) in day_last_task_in_block:
                    day_last_task_in_block[(ds, b_idx)]["break_after_minutes"] = brk
                day_last_task_in_block[(ds, b_idx)] = seg
                if parse_iso_date(ds) > deadline_d:
                    overflowed_any = True
                placed_results.append(seg)

            if overflowed_any:
                overflow_count += 1

        reg_search = _iter_dates_from(start_d, max_days=180)
        sprint_search = _iter_dates_from(sprint_anchor_date, max_days=90)

        for t in regular_sorted:
            _place_single_or_split(t, reg_search, regular_limit_date)
        for st in sprint_tasks:
            _place_single_or_split(st, sprint_search, target_end_d)

        warning_msg = ""
        if overflow_count > 0:
            warning_msg = (
                f"提醒：所設定之每週可讀書時段在目標日期前容量不足，已依優先度安排核心任務，"
                f"並將 {overflow_count} 筆任務順延至後續可用時段（未重疊亦未超出設定時段）。"
            )

        placed_results.sort(
            key=lambda x: (
                x.get("scheduled_date", ""),
                x.get("start_time") or "99:99",
                _PRIORITY_RANK.get(x.get("priority", "medium"), 1),
                x.get("task_id", ""),
            )
        )
        return placed_results, warning_msg, overflow_count

    # ==================== 1. 建立讀書計畫（Step 4.1 全面升級） ====================

    def create_plan(
        self,
        *,
        title: Optional[str] = None,
        workspace_id: Optional[str] = None,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_ids: Optional[List[str]] = None,
        concept_ids: Optional[List[str]] = None,
        exam_date: Optional[Any] = None,
        start_date: Optional[Any] = None,
        scope_chapters: Optional[List[str]] = None,
        selected_material_chapters: Optional[List[str]] = None,
        selected_material_ids: Optional[List[str]] = None,
        selected_exam_ids: Optional[List[str]] = None,
        manual_chapters: Optional[List[str]] = None,
        daily_minutes: int = 60,
        study_weekdays: Optional[List[int]] = None,
        schedule_mode: str = "date_only",
        weekly_time_slots: Optional[Dict[str, Any]] = None,
        break_minutes: int = 10,
        ai_difficulty_analysis: Optional[Dict[str, Any]] = None,
        user_confirmed_difficulty: Optional[str] = None,
        personal_familiarity: Optional[str] = None,
        teacher_style_id: Optional[str] = None,
        use_diagnosis: bool = True,
        buffer_ratio: float = 0.15,
    ) -> Dict[str, Any]:
        """建立個人化讀書計畫（支援三種教材／範圍模式、彈性科目分類 simple/chapter/full、AI 難度＋使用者確認、日期／精細時間雙模式）"""
        ws_id, ws_name = self._get_workspace_info(workspace_id)
        explicit_subject_given = bool(_clean_str(subject) or _clean_str(subject_id))
        tax_ctx = self._resolve_plan_taxonomy(
            workspace_id=ws_id,
            subject=_clean_str(subject),
            subject_id=subject_id,
            chapter_ids=chapter_ids,
            concept_ids=concept_ids,
        )
        clean_subj = tax_ctx["subject_name"]
        plan_subject_id = tax_ctx["subject_id"]
        plan_depth = tax_ctx["taxonomy_depth"]
        chapter_id_by_key = tax_ctx["chapter_id_by_key"]

        # 1. 日期驗證（嚴格禁止考試日期早於開始日期）
        start_d = parse_iso_date(start_date) if start_date not in (None, "") else parse_iso_date(today_iso())
        if start_d is None:
            raise StudyPlanValidationError(f"無效的開始日期格式（需為 YYYY-MM-DD）：{start_date!r}")

        exam_d: Optional[date] = None
        if exam_date is not None and str(exam_date).strip():
            exam_d = parse_iso_date(exam_date)
            if exam_d is None:
                raise StudyPlanValidationError(f"無效的考試／目標日期格式：{exam_date!r}，請由日曆重新選擇有效日期。")
            if exam_d < start_d:
                raise StudyPlanValidationError(
                    f"考試或目標日期（{format_iso_date(exam_d)}）不可早於計畫開始日期（{format_iso_date(start_d)}），請重新選擇合理日期。"
                )

        target_end_d = exam_d if exam_d is not None else (start_d + timedelta(days=13))

        # 2. 排程模式與時間設定驗證
        clean_sched_mode = _clean_str(schedule_mode) or "date_only"
        if clean_sched_mode not in VALID_SCHEDULE_MODES:
            raise StudyPlanValidationError(f"無效的排程精細程度：{schedule_mode!r}")

        norm_weekly_slots: Dict[str, List[Dict[str, str]]] = {}
        if clean_sched_mode == "date_and_time":
            slot_source = weekly_time_slots if weekly_time_slots is not None else DEFAULT_WEEKLY_TIME_SLOTS
            slot_check = validate_weekly_time_slots_detailed(slot_source)
            if not slot_check["valid"]:
                raise StudyPlanValidationError("；".join(slot_check["errors"]))
            norm_weekly_slots = slot_check["weekly_time_slots"]
            eff_weekdays = sorted(int(k) for k in norm_weekly_slots.keys())
            # 計算平均每日可用分鐘供參考總覽顯示
            day_totals = []
            for sls in norm_weekly_slots.values():
                day_totals.append(sum((parse_hhmm(s["end"]) - parse_hhmm(s["start"])) for s in sls))
            eff_daily_minutes = max(15, min(480, int(round(sum(day_totals) / float(len(day_totals))))))
            eff_break_minutes = max(0, min(30, int(break_minutes)))
        else:
            if isinstance(daily_minutes, bool) or not isinstance(daily_minutes, (int, float)) or int(daily_minutes) < 15:
                raise StudyPlanValidationError("每日可投入時間必須為 >= 15 分鐘的數值")
            eff_daily_minutes = max(15, min(480, int(daily_minutes)))
            eff_weekdays = normalize_study_weekdays(study_weekdays)
            eff_break_minutes = 0

        # 3. 驗證個人熟悉程度（選填，與科目難度嚴格分開）
        clean_fam = _clean_str(personal_familiarity) or None
        if clean_fam is not None and clean_fam not in VALID_FAMILIARITY_LEVELS:
            raise StudyPlanValidationError(f"無效的個人熟悉程度：{personal_familiarity!r}")

        # 4. 解析三種教材／範圍模式（教材與分類章節皆完全選填，絕不阻擋建立）
        available_mat_chapters = self.get_available_chapters_for_scope(
            workspace_id=ws_id,
            subject=(
                clean_subj
                if (clean_subj and (explicit_subject_given or (ws_id is None and selected_material_chapters is None and selected_material_ids is None)))
                else None
            ),
            subject_id=plan_subject_id,
        )
        mat_by_chapter = {c["chapter"]: c for c in available_mat_chapters}

        if not clean_subj:
            if selected_material_chapters:
                first_sel = next((mat_by_chapter[c] for c in selected_material_chapters if c in mat_by_chapter), None)
                if first_sel and first_sel.get("subject"):
                    clean_subj = first_sel["subject"]
            if not clean_subj:
                if ws_name:
                    clean_subj = ws_name
                elif selected_material_chapters is None and selected_material_ids is None and available_mat_chapters and available_mat_chapters[0].get("subject"):
                    clean_subj = available_mat_chapters[0]["subject"]
                else:
                    clean_subj = "自主學習"

        # 整理使用者顯式提供的教材章節、教材 ID、考卷 ID、手動章節、正式分類章節與舊版相容 scope_chapters
        explicit_source_selection = (
            selected_material_chapters is not None
            or selected_material_ids is not None
            or selected_exam_ids is not None
        )
        sel_mat_list = [_clean_str(x) for x in (selected_material_chapters or []) if _clean_str(x)]
        sel_mat_id_list = [_clean_str(x) for x in (selected_material_ids or []) if _clean_str(x)]
        sel_exam_id_list = [_clean_str(x) for x in (selected_exam_ids or []) if _clean_str(x)]
        man_list = [_clean_str(x) for x in (manual_chapters or []) if _clean_str(x)]
        legacy_scope_list = [_clean_str(x) for x in (scope_chapters or []) if _clean_str(x)]
        tax_chapter_names = list(tax_ctx["validated_chapter_names"])

        # 判斷屬於哪一種範圍模式
        combined_chapters: List[str] = []
        if sel_mat_list or man_list or tax_chapter_names:
            for c in sel_mat_list + man_list + tax_chapter_names:
                if c not in combined_chapters:
                    combined_chapters.append(c)
            scope_mode = "materials" if any(c in mat_by_chapter for c in sel_mat_list) else "manual_scope"
        elif legacy_scope_list:
            for c in legacy_scope_list:
                if c not in combined_chapters:
                    combined_chapters.append(c)
            scope_mode = "materials" if any(c in mat_by_chapter for c in combined_chapters) else "manual_scope"
        elif (
            selected_material_chapters is None
            and selected_material_ids is None
            and manual_chapters is None
            and scope_chapters is None
            and ws_id is not None
            and available_mat_chapters
        ):
            # 工作區呼叫端未指定章節但課程已有上傳教材 -> 自動帶入該課程工作區教材章節（維持 Step 4 / 4.1 向後相容）
            combined_chapters = [c["chapter"] for c in available_mat_chapters]
            scope_mode = "materials"
        else:
            # 模式 2-3：沒有教材、也沒有輸入考試範圍 -> 誠實標示為「通用讀書安排」
            combined_chapters = []
            scope_mode = "general_study"

        is_general_arrangement = (scope_mode == "general_study")

        # 計算本次計畫實際綁定儲存的選取教材 ID（供 reanalyze_plan_difficulty 嚴格重現）
        persisted_mat_ids: List[str] = []
        if selected_material_ids is not None:
            persisted_mat_ids = list(sel_mat_id_list)
        elif sel_mat_list:
            for ch in sel_mat_list:
                for mid in (mat_by_chapter.get(ch, {}).get("material_ids") or []):
                    if mid not in persisted_mat_ids:
                        persisted_mat_ids.append(mid)

        # 5. 科目難度處理：若呼叫端未先傳入 ai_difficulty_analysis，嚴格以本次選取資料執行初步判斷（絕不偷撈未勾選教材／考題）
        if ai_difficulty_analysis is None:
            if explicit_source_selection:
                eff_diff_mat_chs: Optional[List[str]] = sel_mat_list
                eff_diff_mat_ids: Optional[List[str]] = selected_material_ids
                eff_diff_exam_ids: Optional[List[str]] = list(sel_exam_id_list)
            elif scope_mode == "materials" and ws_id is not None:
                eff_diff_mat_chs = combined_chapters or None
                eff_diff_mat_ids = None
                eff_diff_exam_ids = None
            else:
                eff_diff_mat_chs = []
                eff_diff_mat_ids = None
                eff_diff_exam_ids = []

            ai_diff_info = self.analyze_subject_difficulty(
                workspace_id=ws_id,
                subject=clean_subj,
                selected_material_chapters=eff_diff_mat_chs,
                selected_material_ids=eff_diff_mat_ids,
                selected_exam_ids=eff_diff_exam_ids,
                manual_chapters=man_list or (combined_chapters if scope_mode == "manual_scope" else None),
                use_llm=False,  # 自動預設不消耗雲端 API 額度；UI「AI 評估難度」按鈕可顯式啟用 LLM
            )
        else:
            ai_diff_info = ai_difficulty_analysis

        ai_suggested_diff = ai_diff_info.get("ai_suggested_difficulty")
        if ai_suggested_diff not in VALID_DIFFICULTIES:
            ai_suggested_diff = "普通"

        if user_confirmed_difficulty is not None and str(user_confirmed_difficulty).strip():
            clean_u_diff = str(user_confirmed_difficulty).strip()
            if clean_u_diff not in VALID_DIFFICULTIES:
                raise StudyPlanValidationError(f"無效的科目難度：{user_confirmed_difficulty!r}")
            confirmed_diff = clean_u_diff
        else:
            confirmed_diff = ai_suggested_diff

        # 6. 教師命題風格（可選；無資料時不捏造；嚴格隔離 Workspace 與科目）
        style_prof = self._resolve_teacher_style(
            subject=clean_subj,
            workspace_id=ws_id,
            teacher_style_id=teacher_style_id,
            subject_id=plan_subject_id,
        )
        style_summary, style_topics, style_type_hint = self._summarize_teacher_style(style_prof)

        # 7. 學習診斷與錯題（可選；無資料時絕不虛構弱點或錯題；多科目 Workspace 嚴格依計畫科目篩選）
        diag_filter_subj = (
            clean_subj
            if (explicit_subject_given or plan_subject_id is not None or ws_id is None)
            else None
        )
        weak_chapter_boost: Dict[str, float] = {}
        weak_chapter_boost_by_id: Dict[str, float] = {}
        weak_concepts: List[Dict[str, Any]] = []
        diagnosis_used = False
        if use_diagnosis:
            try:
                diag = self.diagnosis_service.diagnose(
                    workspace_id=ws_id,
                    subject=diag_filter_subj,
                    subject_id=plan_subject_id,
                    global_only=(ws_id is None),
                )
                if diag["overview"]["completed_graded_count"] > 0:
                    diagnosis_used = True
                for ch_item in diag.get("chapter_performance") or []:
                    if ch_item.get("is_classified") and ch_item.get("diagnosis_status") in ("weakness", "needs_attention"):
                        ch_score = float(ch_item.get("priority_score", 30.0))
                        if ch_item.get("chapter_id"):
                            weak_chapter_boost_by_id[ch_item["chapter_id"]] = ch_score
                        weak_chapter_boost[ch_item["chapter"]] = ch_score
                for p_item in diag.get("priority_review_items") or []:
                    if p_item.get("diagnosis_status") in ("weakness", "needs_attention"):
                        weak_concepts.append(p_item)
            except Exception:
                pass

        unresolved_wrongs: List[Dict[str, Any]] = []
        try:
            unresolved_wrongs = self.wrong_service.list_wrong_questions(
                subject=diag_filter_subj,
                subject_id=plan_subject_id,
                statuses=("待複習", "複習中"),
                workspace_id=ws_id,
                global_only=(ws_id is None),
            )
        except Exception:
            unresolved_wrongs = []

        plan_id = new_uuid()
        plan_title = _clean_str(title) or (
            f"{ws_name or clean_subj} 考前讀書計畫" if exam_d else f"{ws_name or clean_subj} 個人化讀書計畫"
        )

        # 8. 依據「科目難度」與「個人熟悉程度」計算任務時長（嚴格分開兩者影響）
        diff_mult = _DIFFICULTY_DURATION_MULT.get(confirmed_diff, 1.0)

        def _fit_est(task_type: str) -> int:
            base = float(_DEFAULT_DURATION_BY_TYPE.get(task_type, 30)) * diff_mult
            # 個人熟悉程度微調基礎閱讀 vs 練習比例
            if clean_fam in ("幾乎沒學過", "只懂一部分"):
                if task_type in ("material_reading", "concept_review"):
                    base *= 1.15
            elif clean_fam == "非常熟悉":
                if task_type == "material_reading":
                    base *= 0.75
                elif task_type in ("personalized_practice", "mistake_review"):
                    base *= 1.1
            est = int(round(base / 5.0) * 5)
            if clean_sched_mode == "date_only":
                cap = max(15, int(round(eff_daily_minutes * (1.0 - buffer_ratio))))
                return max(15, min(est, cap))
            # 精細時間模式允許保留真實難度時長（超單一時段時由分配器自動拆段！）
            return max(15, min(120, est))

        # 9. 建立任務清單
        raw_tasks: List[Dict[str, Any]] = []
        is_hard_subject = confirmed_diff in ("困難", "非常困難")

        if is_general_arrangement:
            # 模式 2-3：通用讀書安排（誠實標示，絕不假裝知道教材章節）
            gen_reason = ["通用讀書安排（尚未提供教材與指定考試範圍）"]
            if is_hard_subject:
                gen_reason.append(f"科目難度為「{confirmed_diff}」，已拉長核心概念與練習時間")
            if clean_fam in ("幾乎沒學過", "只懂一部分"):
                gen_reason.append(f"個人熟悉度為「{clean_fam}」，加強基礎概念建立")

            generic_specs = [
                ("material_reading", f"[通用讀書安排] {clean_subj}：基礎概念理解", "建立科目基本架構與核心定義（尚未綁定特定教材章節）", "high", 72.0),
                ("key_summary", f"[通用讀書安排] {clean_subj}：重要觀念整理", "彙整核心觀念、重要公式與常見名詞對照筆記", "medium", 62.0),
                ("personalized_practice", f"[通用讀書安排] {clean_subj}：例題練習", "透過例題演練確認基本觀念應用能力", "high" if is_hard_subject else "medium", 68.0),
                ("concept_review", f"[通用讀書安排] {clean_subj}：概念複習", "回顧容易卡關的觀念並強化記憶與連結", "medium", 58.0),
                ("personalized_practice", f"[通用讀書安排] {clean_subj}：自我檢測", "模擬測驗檢核整體吸收程度並記錄待加強處", "medium", 60.0),
            ]
            if exam_d is None:
                generic_specs.append(
                    ("exam_sprint_review", f"[通用讀書安排] {clean_subj}：階段總複習", "統整本週期所有重點觀念與自我檢測結果（彈性週期總結）", "high", 75.0)
                )
            if confirmed_diff == "非常困難":
                generic_specs.insert(
                    3,
                    ("concept_review", f"[通用讀書安排] {clean_subj}：進階觀念拆解複習", "針對高難度科目安排額外一次核心觀念拆解", "high", 74.0),
                )
            subj_only_tax = self._build_task_taxonomy_fields(
                workspace_id=ws_id,
                subject=clean_subj,
                subject_id=plan_subject_id,
                taxonomy_depth=plan_depth,
                concept_ids=tax_ctx["validated_concept_ids"] if plan_depth == "full" else None,
            )
            for ttype, ttitle, tgoal, tprio, tscore in generic_specs:
                raw_tasks.append(build_study_task({
                    "plan_id": plan_id,
                    "title": ttitle,
                    "task_type": ttype,
                    "subject": clean_subj,
                    "chapter": "通用讀書安排",
                    "learning_goal": tgoal,
                    "estimated_minutes": _fit_est(ttype),
                    "priority": tprio,
                    "priority_score": tscore,
                    "importance_score": tscore,
                    "schedule_reasons": _dedup_reasons(gen_reason),
                    "source_origin": "general_study",
                    **subj_only_tax,
                }, plan_id=plan_id))
        else:
            # 模式 2-1（教材章節）或 模式 2-2（手動範圍）或兩者共存
            extra_concept_budget = 4 if is_hard_subject else 0
            for idx, ch in enumerate(combined_chapters):
                mat_info = mat_by_chapter.get(ch, {})
                mat_ids = list(mat_info.get("material_ids") or [])
                has_mat_for_ch = len(mat_ids) > 0
                ch_formal_id = (
                    mat_info.get("chapter_id")
                    or chapter_id_by_key.get(normalize_canonical_key(ch))
                )
                ch_concept_ids = (
                    [
                        cid
                        for cid in tax_ctx["validated_concept_ids"]
                        if (
                            cid in tax_ctx["active_concepts_by_id"]
                            and (
                                tax_ctx["active_concepts_by_id"][cid].get("chapter_id") in (None, ch_formal_id)
                            )
                        )
                    ]
                    if plan_depth == "full"
                    else []
                )
                ch_concept_label = (
                    _clean_str(tax_ctx["active_concepts_by_id"][ch_concept_ids[0]].get("name"))
                    if ch_concept_ids and ch_concept_ids[0] in tax_ctx["active_concepts_by_id"]
                    else ""
                )
                ch_tax_fields = self._build_task_taxonomy_fields(
                    workspace_id=ws_id,
                    subject=clean_subj,
                    subject_id=plan_subject_id,
                    taxonomy_depth=plan_depth,
                    chapter_name=ch,
                    chapter_id=ch_formal_id,
                    concept_name=ch_concept_label,
                    concept_ids=ch_concept_ids,
                    chapter_id_by_key=chapter_id_by_key,
                )

                base_score = 55.0 - min(20.0, idx * 2.0)
                reasons_ch: List[str] = []

                weak_boost_val = (
                    weak_chapter_boost_by_id.get(ch_formal_id)
                    if ch_formal_id and ch_formal_id in weak_chapter_boost_by_id
                    else weak_chapter_boost.get(ch)
                )
                is_weak_ch = weak_boost_val is not None
                if is_weak_ch:
                    base_score += 25.0 + min(15.0, float(weak_boost_val) * 0.2)
                    reasons_ch.append("此章節目前屬於學習弱點")

                style_matched = any((t.lower() in ch.lower() or ch.lower() in t.lower()) for t in style_topics)
                if style_matched:
                    base_score += 12.0
                    reasons_ch.append("教師過往考題經常出現此章節")

                if is_hard_subject:
                    base_score += 8.0
                    reasons_ch.append(f"此科目難度為「{confirmed_diff}」，已提前並拆段安排學習")

                if clean_fam in ("幾乎沒學過", "只懂一部分"):
                    base_score += 5.0
                    reasons_ch.append(f"個人熟悉度為「{clean_fam}」，加強基礎觀念理解")
                elif clean_fam == "非常熟悉":
                    reasons_ch.append("個人熟悉度高，精簡閱讀並聚焦練習檢核")

                if not has_mat_for_ch:
                    reasons_ch.append("依使用者手動輸入之考試範圍安排")

                prio = "high" if (is_weak_ch or style_matched or (is_hard_subject and idx < 2)) else "medium"
                source_tag = (
                    "diagnosis_weakness"
                    if is_weak_ch
                    else ("teacher_style" if style_matched else ("initial_plan" if has_mat_for_ch else "manual_scope"))
                )

                # 1) 閱讀／基礎理解
                read_prefix = "教材閱讀" if has_mat_for_ch else "範圍預習與閱讀"
                raw_tasks.append(build_study_task({
                    "plan_id": plan_id,
                    "title": f"{read_prefix}：{ch}",
                    "task_type": "material_reading",
                    "subject": clean_subj,
                    "chapter": ch,
                    "concept": ch_concept_label,
                    "learning_goal": f"精讀「{ch}」核心定義、例題與推導邏輯",
                    "estimated_minutes": _fit_est("material_reading"),
                    "priority": prio,
                    "priority_score": round(base_score + 4.0, 1),
                    "importance_score": round(base_score + 4.0, 1),
                    "schedule_reasons": _dedup_reasons(reasons_ch),
                    "source_origin": source_tag,
                    "related_material_ids": mat_ids,
                    **ch_tax_fields,
                }, plan_id=plan_id))

                # 2) 高難度科目額外拆出獨立「概念理解與複習」步驟（受預算上限控制，不無限制膨脹）
                if extra_concept_budget > 0:
                    extra_concept_budget -= 1
                    raw_tasks.append(build_study_task({
                        "plan_id": plan_id,
                        "title": f"核心概念深化複習：{ch}",
                        "task_type": "concept_review",
                        "subject": clean_subj,
                        "chapter": ch,
                        "concept": ch_concept_label,
                        "learning_goal": f"針對「{ch}」（{confirmed_diff}）逐項核對核心公式條件與易混淆概念",
                        "estimated_minutes": _fit_est("concept_review"),
                        "priority": prio,
                        "priority_score": round(base_score + 3.0, 1),
                        "importance_score": round(base_score + 3.0, 1),
                        "schedule_reasons": _dedup_reasons(reasons_ch),
                        "source_origin": source_tag,
                        "related_material_ids": mat_ids,
                        **ch_tax_fields,
                    }, plan_id=plan_id))

                # 3) 重點整理
                raw_tasks.append(build_study_task({
                    "plan_id": plan_id,
                    "title": f"重點整理：{ch}",
                    "task_type": "key_summary",
                    "subject": clean_subj,
                    "chapter": ch,
                    "concept": ch_concept_label,
                    "learning_goal": f"整理「{ch}」公式條件、重點架構與解題步驟筆記",
                    "estimated_minutes": _fit_est("key_summary"),
                    "priority": prio,
                    "priority_score": round(base_score + 2.0, 1),
                    "importance_score": round(base_score + 2.0, 1),
                    "schedule_reasons": _dedup_reasons(reasons_ch),
                    "source_origin": source_tag,
                    "related_material_ids": mat_ids,
                    **ch_tax_fields,
                }, plan_id=plan_id))

                # 4) 個人化練習
                practice_goal = f"針對「{ch}」進行個人化練習並檢視自動批改解析"
                if style_type_hint:
                    practice_goal += f"（參考教師常見題型：{style_type_hint}）"
                prac_score = base_score + (6.0 if clean_fam == "非常熟悉" else 0.0)
                raw_tasks.append(build_study_task({
                    "plan_id": plan_id,
                    "title": f"個人化練習：{ch}",
                    "task_type": "personalized_practice",
                    "subject": clean_subj,
                    "chapter": ch,
                    "concept": ch_concept_label,
                    "learning_goal": practice_goal,
                    "estimated_minutes": _fit_est("personalized_practice"),
                    "priority": "high" if (prio == "high" or clean_fam == "非常熟悉") else "medium",
                    "priority_score": round(prac_score, 1),
                    "importance_score": round(prac_score, 1),
                    "schedule_reasons": _dedup_reasons(reasons_ch),
                    "source_origin": source_tag,
                    "related_material_ids": mat_ids,
                    **ch_tax_fields,
                }, plan_id=plan_id))

        # B. 學習診斷弱點（支援概念、章節與 simple 科目層級，絕不虛構不存在之概念）
        for w_item in weak_concepts[:4]:
            w_concept = _clean_str(w_item.get("concept"))
            w_ch = _clean_str(w_item.get("chapter"))
            w_cid = _clean_str(w_item.get("concept_id")) or None
            w_chid = _clean_str(w_item.get("chapter_id")) or None
            w_sid = _clean_str(w_item.get("subject_id")) or plan_subject_id
            w_target = (
                w_concept
                if (w_concept and w_concept != UNCLASSIFIED_CONCEPT)
                else (w_ch if (w_ch and w_ch != UNCLASSIFIED_CHAPTER) else "")
            )
            if not w_target:
                continue
            w_score = round(85.0 + min(15.0, float(w_item.get("priority_score", 0.0)) * 0.15), 1)
            w_tax_fields = self._build_task_taxonomy_fields(
                workspace_id=ws_id,
                subject=clean_subj,
                subject_id=w_sid,
                taxonomy_depth=plan_depth,
                chapter_name="" if w_ch == UNCLASSIFIED_CHAPTER else w_ch,
                chapter_id=w_chid,
                concept_name="" if w_concept == UNCLASSIFIED_CONCEPT else w_concept,
                concept_ids=[w_cid] if w_cid else None,
                chapter_id_by_key=chapter_id_by_key,
            )
            raw_tasks.append(build_study_task({
                "plan_id": plan_id,
                "title": f"弱點概念複習：{w_target}" if (w_concept and w_concept != UNCLASSIFIED_CONCEPT) else f"弱點章節複習：{w_target}",
                "task_type": "concept_review",
                "subject": clean_subj,
                "chapter": "" if w_ch == UNCLASSIFIED_CHAPTER else w_ch,
                "concept": "" if w_concept == UNCLASSIFIED_CONCEPT else w_concept,
                "learning_goal": f"補強弱點「{w_target}」— {w_item.get('diagnosis_reason', '')}",
                "estimated_minutes": _fit_est("concept_review"),
                "priority": "high",
                "priority_score": w_score,
                "importance_score": w_score,
                "schedule_reasons": _dedup_reasons([
                    "此知識概念／章節目前屬於學習弱點",
                    "存在重複答錯紀錄，優先安排複習" if w_item.get("is_repeated_weakness") else "",
                ]),
                "source_origin": "diagnosis_weakness",
                "related_wrong_ids": list(w_item.get("related_wrong_ids") or []),
                **w_tax_fields,
            }, plan_id=plan_id))

        # C. 未掌握錯題複習（僅於真實存在未掌握錯題時建立，絕不虛構）
        if unresolved_wrongs:
            w_ids = [_clean_str(w.get("wrong_id")) for w in unresolved_wrongs if _clean_str(w.get("wrong_id"))]
            topics = sorted({
                _clean_str(w.get("topic") or (w.get("concepts") or [""])[0])
                for w in unresolved_wrongs
                if _clean_str(w.get("topic") or (w.get("concepts") or [""])[0])
            })
            topic_desc = "、".join(topics[:3]) if topics else clean_subj
            matched_wrong_ch = ""
            matched_wrong_chid: Optional[str] = None
            for w in unresolved_wrongs:
                if _clean_str(w.get("chapter_id")):
                    matched_wrong_chid = _clean_str(w.get("chapter_id"))
                    matched_wrong_ch = _clean_str(w.get("chapter_name")) or matched_wrong_ch
                    break
            if not matched_wrong_ch:
                for ch in combined_chapters:
                    if any(tp and (tp in ch or ch in tp) for tp in topics):
                        matched_wrong_ch = ch
                        break
            wrong_cids = list(dict.fromkeys(
                _clean_str(cid)
                for w in unresolved_wrongs
                for cid in (w.get("concept_ids") or [])
                if _clean_str(cid)
            ))[:10]
            wrong_tax_fields = self._build_task_taxonomy_fields(
                workspace_id=ws_id,
                subject=clean_subj,
                subject_id=plan_subject_id,
                taxonomy_depth=plan_depth,
                chapter_name=matched_wrong_ch,
                chapter_id=matched_wrong_chid,
                concept_name=topics[0] if topics else "",
                concept_ids=wrong_cids,
                chapter_id_by_key=chapter_id_by_key,
            )
            raw_tasks.append(build_study_task({
                "plan_id": plan_id,
                "title": f"錯題複習：{topic_desc}（共 {len(w_ids)} 題）",
                "task_type": "mistake_review",
                "subject": clean_subj,
                "chapter": matched_wrong_ch,
                "concept": topics[0] if topics else "",
                "learning_goal": f"重做並檢討 {len(w_ids)} 題未掌握錯題，確認錯誤原因已修正",
                "estimated_minutes": _fit_est("mistake_review"),
                "priority": "high",
                "priority_score": 88.0,
                "importance_score": 88.0,
                "schedule_reasons": [f"錯題本尚有 {len(w_ids)} 題未掌握錯題待檢討"],
                "source_origin": "wrong_book",
                "related_wrong_ids": w_ids[:20],
                **wrong_tax_fields,
            }, plan_id=plan_id))

        # D. 考前總複習（有考試日期且天數 >= 1 時納入）
        if exam_d is not None and (target_end_d - start_d).days >= 1:
            sprint_goal = f"全面回顧「{clean_subj}」核心重點與考前模擬檢核"
            if style_type_hint:
                sprint_goal += f"（留意教師出題型態：{style_type_hint}）"
            sprint_tax = self._build_task_taxonomy_fields(
                workspace_id=ws_id,
                subject=clean_subj,
                subject_id=plan_subject_id,
                taxonomy_depth=plan_depth,
            )
            raw_tasks.append(build_study_task({
                "plan_id": plan_id,
                "title": f"考前總複習：{clean_subj}",
                "task_type": "exam_sprint_review",
                "subject": clean_subj,
                "chapter": "全範圍總複習" if not is_general_arrangement else "通用讀書安排",
                "learning_goal": sprint_goal,
                "estimated_minutes": _fit_est("exam_sprint_review"),
                "priority": "high",
                "priority_score": 90.0,
                "importance_score": 90.0,
                "schedule_reasons": _dedup_reasons([
                    f"考前最終統整（考試日期：{format_iso_date(exam_d)}）",
                    "通用讀書安排（尚未提供教材與指定考試範圍）" if is_general_arrangement else "",
                ]),
                "source_origin": "general_study" if is_general_arrangement else "initial_plan",
                **sprint_tax,
            }, plan_id=plan_id))

        # 10. 評估考試緊迫程度，區分「重要度」與「緊迫度」注入必要任務
        urg_info = self._assess_exam_urgency(
            start_d=start_d,
            target_end_d=target_end_d,
            has_exam_date=(exam_d is not None),
            schedule_mode=clean_sched_mode,
            daily_minutes=eff_daily_minutes,
            buffer_ratio=buffer_ratio,
            study_weekdays=eff_weekdays,
            weekly_time_slots=norm_weekly_slots,
            break_minutes=eff_break_minutes,
            pending_tasks=raw_tasks,
        )
        for t in raw_tasks:
            imp = float(t.get("importance_score", t.get("priority_score", 50.0)))
            # 只對高重要度／必要任務疊加緊迫度加權，不盲目把全部任務都變成最高優先
            is_essential = (
                t.get("priority") == "high"
                or t.get("task_type") in ("mistake_review", "exam_sprint_review")
                or t.get("source_origin") in ("diagnosis_weakness", "wrong_book")
            )
            u_score = urg_info["urgency_boost"] if is_essential else round(urg_info["urgency_boost"] * 0.3, 1)
            t["urgency_score"] = u_score
            t["priority_score"] = round(imp + u_score, 1)
            if urg_info["urgency_level"] in ("high", "critical") and is_essential and exam_d is not None:
                t["schedule_reasons"] = _dedup_reasons(
                    [f"考試日期接近（剩餘 {urg_info['days_left']} 天）"] + list(t.get("schedule_reasons") or [])
                )

        # 11. 依排程模式執行分配
        if clean_sched_mode == "date_and_time":
            allocated_tasks, cap_warning, overflow_cnt = self._allocate_tasks_to_time_slots(
                raw_tasks,
                start_d=start_d,
                target_end_d=target_end_d,
                weekly_time_slots=norm_weekly_slots,
                break_minutes=eff_break_minutes,
                reserve_sprint_days=True,
            )
        else:
            allocated_tasks, cap_warning, overflow_cnt = self._allocate_tasks_to_dates(
                raw_tasks,
                start_d=start_d,
                target_end_d=target_end_d,
                daily_minutes=eff_daily_minutes,
                buffer_ratio=buffer_ratio,
                study_weekdays=eff_weekdays,
                reserve_sprint_days=True,
            )

        for t in allocated_tasks:
            t["original_date"] = t["scheduled_date"]

        plan_meta = {
            "plan_id": plan_id,
            "title": plan_title,
            "workspace_id": ws_id,
            "workspace_name": ws_name,
            "subject": clean_subj,
            "subject_id": plan_subject_id,
            "taxonomy_depth": plan_depth,
            "taxonomy": tax_ctx["plan_taxonomy"],
            "start_date": format_iso_date(start_d),
            "exam_date": format_iso_date(exam_d) if exam_d else None,
            "target_end_date": format_iso_date(target_end_d),
            "daily_minutes": eff_daily_minutes,
            "buffer_ratio": buffer_ratio,
            "study_weekdays": eff_weekdays,
            "schedule_mode": clean_sched_mode,
            "weekly_time_slots": norm_weekly_slots,
            "break_minutes": eff_break_minutes,
            "scope_mode": scope_mode,
            "is_general_arrangement": is_general_arrangement,
            "scope_chapters": combined_chapters,
            "selected_material_chapters": sel_mat_list,
            "selected_material_ids": persisted_mat_ids,
            "selected_exam_ids": sel_exam_id_list,
            "explicit_source_selection": explicit_source_selection,
            "ai_suggested_difficulty": ai_suggested_diff,
            "user_confirmed_difficulty": confirmed_diff,
            "difficulty_source": ai_diff_info.get("difficulty_source", "unknown"),
            "difficulty_confidence": ai_diff_info.get("difficulty_confidence", "low"),
            "difficulty_reason": ai_diff_info.get("difficulty_reason", ""),
            "pending_difficulty_reanalysis": None,
            "personal_familiarity": clean_fam,
            "urgency_level": urg_info["urgency_level"],
            "urgency_summary": urg_info["urgency_summary"],
            "unscheduled_overflow_count": overflow_cnt,
            "capacity_shortfall_advice": urg_info["capacity_shortfall_advice"],
            "teacher_style_id": style_prof.get("profile_id") if style_prof else None,
            "teacher_style_summary": style_summary,
            "diagnosis_used": diagnosis_used,
            "capacity_warning": cap_warning,
            "status": "active",
            "version": 1,
        }
        bundle = build_study_plan_bundle(plan_meta, tasks=allocated_tasks, adjustment_history=[])
        return self.repository.create_plan(bundle)

    # ==================== 2. 查詢計畫與清單 ====================

    def get_plan(self, plan_id: str) -> Optional[Dict[str, Any]]:
        return self.repository.load_plan(plan_id)

    def list_plans(
        self,
        *,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        subject: Optional[str] = None,
        include_deleted: bool = False,
        include_archived: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.repository.list_index_entries(
            workspace_id=workspace_id,
            global_only=global_only,
            subject=subject,
            include_deleted=include_deleted,
            include_archived=include_archived,
        )

    def delete_plan(self, plan_id: str) -> Dict[str, Any]:
        bundle = self.repository.load_plan(plan_id)
        if bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")
        now = utc_now_iso()
        bundle["plan"]["status"] = "deleted"
        bundle["plan"]["deleted_at"] = now
        bundle["plan"]["updated_at"] = now
        return self.repository.save_plan(bundle)

    # ==================== 3. 任務狀態操作（永久保留完成歷史） ====================

    def _require_plan_and_task(self, plan_id: str, task_id: str) -> Tuple[Dict[str, Any], int]:
        bundle = self.repository.load_plan(plan_id)
        if bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")
        tid = _clean_str(task_id)
        for idx, t in enumerate(bundle["tasks"]):
            if t.get("task_id") == tid:
                return bundle, idx
        raise StudyPlanNotFoundError(f"在計畫 {plan_id} 中找不到任務：{task_id}")

    def complete_task(self, plan_id: str, task_id: str, *, notes: Optional[str] = None) -> Dict[str, Any]:
        bundle, idx = self._require_plan_and_task(plan_id, task_id)
        now = utc_now_iso()
        task = bundle["tasks"][idx]
        task["status"] = "completed"
        if not task.get("completed_at"):
            task["completed_at"] = now
        if notes is not None and str(notes).strip():
            task["notes"] = str(notes).strip()[:400]
        task["updated_at"] = now
        bundle["plan"]["updated_at"] = now
        return self.repository.save_plan(bundle)

    def skip_task(self, plan_id: str, task_id: str, *, reason: str = "") -> Dict[str, Any]:
        bundle, idx = self._require_plan_and_task(plan_id, task_id)
        task = bundle["tasks"][idx]
        if task.get("status") == "completed":
            raise StudyPlanValidationError("已完成的歷史任務不可改標為跳過")
        now = utc_now_iso()
        task["status"] = "skipped"
        if reason.strip():
            task["notes"] = (f"{task.get('notes', '')} [跳過原因：{reason.strip()}]").strip()[:400]
        task["updated_at"] = now
        bundle["plan"]["updated_at"] = now
        return self.repository.save_plan(bundle)

    def delay_task(
        self,
        plan_id: str,
        task_id: str,
        *,
        target_date: Optional[str] = None,
        reason: str = "",
        today: Optional[str] = None,
        auto_reschedule: bool = True,
    ) -> Dict[str, Any]:
        bundle, idx = self._require_plan_and_task(plan_id, task_id)
        task = bundle["tasks"][idx]
        if task.get("status") == "completed":
            raise StudyPlanValidationError("已完成的任務不可延後")

        now = utc_now_iso()
        old_date = task["scheduled_date"]
        task["delay_count"] = int(task.get("delay_count", 0)) + 1
        task["status"] = "delayed"
        task["schedule_reasons"] = _dedup_reasons(
            ["任務已逾期或延後，優先重新安排"] + list(task.get("schedule_reasons") or [])
        )
        if reason.strip():
            task["notes"] = (f"{task.get('notes', '')} [延後：{reason.strip()}]").strip()[:400]
        task["updated_at"] = now

        if target_date and str(target_date).strip():
            td = parse_iso_date(target_date)
            if td is None:
                raise StudyPlanValidationError(f"無效的延後日期格式：{target_date!r}")
            new_date_str = format_iso_date(td)
            task["scheduled_date"] = new_date_str
            task["reschedule_count"] = int(task.get("reschedule_count", 0)) + 1
            task["status"] = "pending"
            v_before = int(bundle["plan"].get("version", 1))
            bundle["plan"]["version"] = v_before + 1
            bundle["plan"]["updated_at"] = now
            preserved = sum(1 for t in bundle["tasks"] if t.get("status") == "completed")
            bundle["adjustment_history"].append(build_adjustment_record({
                "version_before": v_before,
                "version_after": v_before + 1,
                "trigger": "delay_reschedule",
                "reason": reason.strip() or f"使用者將任務「{task['title']}」延後至 {new_date_str}",
                "moved_tasks": [{
                    "task_id": task["task_id"],
                    "title": task["title"],
                    "from_date": old_date,
                    "to_date": new_date_str,
                    "reason": reason.strip() or "手動延後任務日期",
                }],
                "preserved_completed_count": preserved,
            }))
            return self.repository.save_plan(bundle)

        self.repository.save_plan(bundle)
        if auto_reschedule:
            today_d = parse_iso_date(today) or parse_iso_date(today_iso())
            next_anchor = max(today_d, (parse_iso_date(old_date) or today_d) + timedelta(days=1))
            adj = self.dynamically_adjust_plan(
                plan_id,
                today=format_iso_date(today_d),
                delayed_min_date=format_iso_date(next_anchor),
                trigger="delay_reschedule",
                reason=reason.strip() or f"任務「{task['title']}」延後，已自動均衡重新安排至後續可讀書日",
            )
            return adj["bundle"]
        return self.repository.load_plan(plan_id)

    def update_task(
        self,
        plan_id: str,
        task_id: str,
        *,
        title: Optional[str] = None,
        scheduled_date: Optional[Any] = None,
        estimated_minutes: Optional[int] = None,
        learning_goal: Optional[str] = None,
        priority: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        bundle, idx = self._require_plan_and_task(plan_id, task_id)
        task = bundle["tasks"][idx]
        now = utc_now_iso()

        if title is not None and str(title).strip():
            task["title"] = str(title).strip()[:180]
        if learning_goal is not None:
            task["learning_goal"] = str(learning_goal).strip()[:400]
        if notes is not None:
            task["notes"] = str(notes).strip()[:400]
        if priority is not None:
            p_clean = str(priority).strip()
            if p_clean not in VALID_TASK_PRIORITIES:
                raise StudyPlanValidationError(f"無效的優先度：{priority!r}")
            task["priority"] = p_clean
        if estimated_minutes is not None:
            if isinstance(estimated_minutes, bool) or not isinstance(estimated_minutes, (int, float)) or int(estimated_minutes) < 10:
                raise StudyPlanValidationError("預估時間必須為 >= 10 分鐘")
            task["estimated_minutes"] = max(10, min(240, int(estimated_minutes)))
        if scheduled_date is not None and str(scheduled_date).strip():
            if task.get("status") == "completed":
                raise StudyPlanValidationError("已完成的任務不可修改排定日期")
            sd = parse_iso_date(scheduled_date)
            if sd is None:
                raise StudyPlanValidationError(f"無效的日期格式：{scheduled_date!r}")
            new_ds = format_iso_date(sd)
            if new_ds != task["scheduled_date"]:
                task["scheduled_date"] = new_ds
                task["reschedule_count"] = int(task.get("reschedule_count", 0)) + 1

        task["updated_at"] = now
        bundle["plan"]["updated_at"] = now
        return self.repository.save_plan(bundle)

    # ==================== 4. 從學習診斷建立針對性讀書任務 ====================

    def add_targeted_weakness_task(
        self,
        *,
        plan_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        subject: str = "",
        concept: str = "",
        chapter: str = "",
        related_wrong_ids: Optional[List[str]] = None,
        today: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_ws = _clean_str(workspace_id) or None
        clean_subj = _clean_str(subject)
        clean_concept = _clean_str(concept)
        clean_chapter = _clean_str(chapter)
        focus = clean_concept or clean_chapter or clean_subj or "核心弱點"
        today_d = parse_iso_date(today) or parse_iso_date(today_iso())

        bundle = self.repository.load_plan(plan_id) if plan_id else None
        if bundle is None:
            existing = self.list_plans(
                workspace_id=clean_ws,
                global_only=(clean_ws is None),
                subject=clean_subj if (clean_ws is None and clean_subj) else None,
            )
            if existing:
                bundle = self.repository.load_plan(existing[0]["plan_id"])

        created_new_plan = False
        if bundle is None:
            bundle = self.create_plan(
                workspace_id=clean_ws,
                subject=clean_subj or None,
                manual_chapters=[clean_chapter or focus],
                start_date=format_iso_date(today_d),
                use_diagnosis=True,
            )
            created_new_plan = True

        plan = bundle["plan"]
        pid = plan["plan_id"]
        sched_mode = plan.get("schedule_mode", "date_only")
        new_task = build_study_task({
            "plan_id": pid,
            "title": f"弱點針對補強：{focus}",
            "task_type": "concept_review" if not related_wrong_ids else "personalized_practice",
            "subject": clean_subj or plan.get("subject", ""),
            "chapter": clean_chapter if clean_chapter != UNCLASSIFIED_CHAPTER else "",
            "concept": clean_concept if clean_concept != UNCLASSIFIED_CONCEPT else "",
            "learning_goal": f"依據學習診斷針對「{focus}」複習核心觀念並進行補強練習",
            "estimated_minutes": min(30, max(15, int(plan.get("daily_minutes", 60)))),
            "priority": "high",
            "priority_score": 92.0,
            "importance_score": 92.0,
            "schedule_reasons": [f"由學習診斷加入弱點補強：{focus}"],
            "source_origin": "diagnosis_weakness",
            "related_wrong_ids": list(related_wrong_ids or []),
        }, plan_id=pid)

        target_end_d = parse_iso_date(plan.get("target_end_date")) or (today_d + timedelta(days=13))

        if sched_mode == "date_and_time" and plan.get("weekly_time_slots"):
            occ: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
            for t in bundle["tasks"]:
                if t.get("status") != "skipped" and t.get("start_time") and t.get("end_time"):
                    sm, em = parse_hhmm(t["start_time"]), parse_hhmm(t["end_time"])
                    if sm is not None and em is not None:
                        occ[t["scheduled_date"]].append((sm, em))
            assigned, _, _ = self._allocate_tasks_to_time_slots(
                [new_task],
                start_d=today_d,
                target_end_d=max(today_d, target_end_d),
                weekly_time_slots=plan["weekly_time_slots"],
                break_minutes=int(plan.get("break_minutes", 10)),
                existing_occupied_intervals=occ,
                reserve_sprint_days=False,
            )
        else:
            used_by_date: Dict[str, int] = defaultdict(int)
            for t in bundle["tasks"]:
                if t.get("status") in ("pending", "delayed"):
                    used_by_date[t["scheduled_date"]] += int(t.get("estimated_minutes", 30))
            assigned, _, _ = self._allocate_tasks_to_dates(
                [new_task],
                start_d=today_d,
                target_end_d=max(today_d, target_end_d),
                daily_minutes=int(plan.get("daily_minutes", 60)),
                buffer_ratio=float(plan.get("buffer_ratio", 0.15)),
                study_weekdays=plan.get("study_weekdays") or [0, 1, 2, 3, 4, 5, 6],
                existing_used_minutes=used_by_date,
                reserve_sprint_days=False,
            )

        placed = assigned[0]
        placed["original_date"] = placed["scheduled_date"]

        now = utc_now_iso()
        v_before = int(plan.get("version", 1))
        plan["version"] = v_before + 1
        plan["updated_at"] = now
        bundle["tasks"].extend(assigned)
        preserved = sum(1 for t in bundle["tasks"] if t.get("status") == "completed")
        bundle["adjustment_history"].append(build_adjustment_record({
            "version_before": v_before,
            "version_after": v_before + 1,
            "trigger": "weakness_added",
            "reason": f"由「學習診斷」新增針對性弱點補強任務：{focus}",
            "added_tasks": [{
                "task_id": placed["task_id"],
                "title": placed["title"],
                "scheduled_date": placed["scheduled_date"],
                "reason": f"針對弱點「{focus}」安排補強",
            }],
            "preserved_completed_count": preserved,
        }))
        saved = self.repository.save_plan(bundle)
        return {
            "bundle": saved,
            "task": placed,
            "created_new_plan": created_new_plan,
        }

    # ==================== 5. 動態調整計畫（雙模式＋難度不覆蓋） ====================

    def dynamically_adjust_plan(
        self,
        plan_id: str,
        *,
        today: Optional[str] = None,
        delayed_min_date: Optional[str] = None,
        trigger: str = "manual_replan",
        reason: str = "",
        sync_diagnosis: bool = True,
        sync_practice: bool = True,
    ) -> Dict[str, Any]:
        """依據逾期／延遲任務、最新練習紀錄、學習診斷弱點、使用者確認難度與每週時段動態調整後續計畫。

        鐵律保證：
        1. 絕不刪除、改期或覆蓋任何 status == 'completed' 的歷史完成任務。
        2. 絕不覆蓋 user_confirmed_difficulty。
        3. 嚴格遵守原 schedule_mode（date_only 不生時間；date_and_time 不超時段、不重疊、不排休息日）。
        4. 完整記錄 version 遞增與 adjustment_history。
        """
        bundle = self.repository.load_plan(plan_id)
        if bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")

        plan = bundle["plan"]
        # 鎖定使用者確認難度（絕不被動態調整覆蓋）
        locked_user_difficulty = plan.get("user_confirmed_difficulty")

        today_d = parse_iso_date(today) or parse_iso_date(today_iso())
        today_str = format_iso_date(today_d)
        delay_floor_d = parse_iso_date(delayed_min_date) if delayed_min_date else today_d
        if delay_floor_d < today_d:
            delay_floor_d = today_d

        now = utc_now_iso()
        ws_id = plan.get("workspace_id")
        subj = _clean_str(plan.get("subject"))
        daily_minutes = int(plan.get("daily_minutes", 60))
        buffer_ratio = float(plan.get("buffer_ratio", 0.15))
        sched_mode = plan.get("schedule_mode", "date_only")
        weekly_slots = normalize_weekly_time_slots(plan.get("weekly_time_slots"))
        break_mins = int(plan.get("break_minutes", 10 if sched_mode == "date_and_time" else 0))
        study_weekdays = (
            sorted(int(k) for k in weekly_slots.keys())
            if (sched_mode == "date_and_time" and weekly_slots)
            else (plan.get("study_weekdays") or [0, 1, 2, 3, 4, 5, 6])
        )
        target_end_d = parse_iso_date(plan.get("target_end_date")) or (today_d + timedelta(days=13))

        completed_tasks = [t for t in bundle["tasks"] if t.get("status") == "completed"]
        skipped_tasks = [t for t in bundle["tasks"] if t.get("status") == "skipped"]
        active_tasks = [t for t in bundle["tasks"] if t.get("status") in ("pending", "delayed")]

        original_dates: Dict[str, str] = {t["task_id"]: t["scheduled_date"] for t in active_tasks}
        original_times: Dict[str, Tuple[Optional[str], Optional[str]]] = {
            t["task_id"]: (t.get("start_time"), t.get("end_time")) for t in active_tasks
        }
        moved_tasks: List[Dict[str, Any]] = []
        added_tasks: List[Dict[str, Any]] = []
        deprioritized_tasks: List[Dict[str, Any]] = []
        auto_completed_tasks: List[Dict[str, Any]] = []
        reasons_collected: List[str] = []
        if reason.strip():
            reasons_collected.append(reason.strip())

        # 1. 同步最新練習進度（嚴格以科目＋正式 ID 比對，不同科目同名章節／概念絕不誤觸）
        plan_sid = _clean_str(plan.get("subject_id")) or None
        plan_depth = _clean_str(plan.get("taxonomy_depth")) or "simple"
        resolver = TaxonomyResolver(self._taxonomy_service)
        ws_plan_name = _clean_str(plan.get("workspace_name"))
        scoped_subj_filter = (
            subj
            if (plan_sid is not None or (ws_id is None and subj) or (subj and subj != ws_plan_name and subj != "自主學習"))
            else None
        )

        if sync_practice:
            try:
                recent_recs = self.practice_service.list_practice_records(
                    subject=scoped_subj_filter,
                    subject_id=plan_sid,
                    workspace_id=ws_id,
                    global_only=(ws_id is None),
                )
                plan_created = _clean_str(plan.get("created_at"))
                after_plan_recs = [
                    r for r in recent_recs
                    if _is_completed_graded_record(r)
                    and (_clean_str(r.get("answered_at") or r.get("created_at")) >= plan_created)
                ]
                if after_plan_recs:
                    still_active: List[Dict[str, Any]] = []
                    for t in active_tasks:
                        matched_outcomes: List[bool] = []
                        if t.get("task_type") == "personalized_practice":
                            for r in after_plan_recs:
                                is_ok = bool(r.get("is_correct") is True)
                                r_subj = _clean_str(r.get("subject"))
                                r_sid = _clean_str(r.get("subject_id")) or None
                                r_chid = _clean_str(r.get("chapter_id")) or None
                                r_ch = _clean_str(r.get("chapter_name") or r.get("chapter"))
                                r_cids = [_clean_str(x) for x in (r.get("concept_ids") or []) if _clean_str(x)]
                                r_concepts = [_clean_str(x) for x in (r.get("concepts") or []) if _clean_str(x)]

                                matched = False
                                if r_cids:
                                    for cid in r_cids:
                                        if self._does_item_match_task(
                                            t,
                                            item_subject=r_subj,
                                            item_subject_id=r_sid,
                                            item_chapter=r_ch,
                                            item_chapter_id=r_chid,
                                            item_concept_id=cid,
                                            workspace_id=ws_id,
                                            resolver=resolver,
                                        ):
                                            matched = True
                                            break
                                if not matched and r_concepts:
                                    for cname in r_concepts:
                                        if self._does_item_match_task(
                                            t,
                                            item_subject=r_subj,
                                            item_subject_id=r_sid,
                                            item_chapter=r_ch,
                                            item_chapter_id=r_chid,
                                            item_concept=cname,
                                            workspace_id=ws_id,
                                            resolver=resolver,
                                        ):
                                            matched = True
                                            break
                                if not matched and (r_chid or r_ch):
                                    matched = self._does_item_match_task(
                                        t,
                                        item_subject=r_subj,
                                        item_subject_id=r_sid,
                                        item_chapter=r_ch,
                                        item_chapter_id=r_chid,
                                        workspace_id=ws_id,
                                        resolver=resolver,
                                    )
                                if matched:
                                    matched_outcomes.append(is_ok)
                        if (
                            t.get("task_type") == "personalized_practice"
                            and len(matched_outcomes) >= 2
                            and (sum(1 for x in matched_outcomes if x) / float(len(matched_outcomes))) >= 0.8
                        ):
                            t["status"] = "completed"
                            t["completed_at"] = now
                            t["updated_at"] = now
                            t["notes"] = (
                                f"{t.get('notes', '')} [系統依最新練習紀錄（{sum(matched_outcomes)}/{len(matched_outcomes)} 答對）同步標記完成]"
                            ).strip()[:400]
                            completed_tasks.append(t)
                            auto_completed_tasks.append({"task_id": t["task_id"], "title": t["title"]})
                        else:
                            still_active.append(t)
                    active_tasks = still_active
                    if auto_completed_tasks:
                        reasons_collected.append(
                            f"依最新練習表現自動更新 {len(auto_completed_tasks)} 筆練習任務為已完成"
                        )
            except Exception:
                pass

        # 2. 同步最新 LearningDiagnosisService 弱點與改善狀態 ＋ 未掌握錯題（嚴格以科目＋正式 ID 隔離）
        if sync_diagnosis:
            try:
                diag = self.diagnosis_service.diagnose(
                    workspace_id=ws_id,
                    subject=scoped_subj_filter,
                    subject_id=plan_sid,
                    global_only=(ws_id is None),
                )
                weak_items: List[Dict[str, Any]] = []
                mastered_items: List[Dict[str, Any]] = []

                for item in (diag.get("concept_performance") or []) + (diag.get("chapter_performance") or []):
                    if not item.get("is_classified"):
                        continue
                    name = _clean_str(item.get("concept") or item.get("chapter"))
                    if not name:
                        continue
                    if (
                        item.get("diagnosis_status") == "weakness"
                        or (item.get("is_repeated_weakness") and (item.get("accuracy_rate") or 0.0) < 60.0)
                    ):
                        weak_items.append(item)
                    elif item.get("diagnosis_status") == "mastered" and item.get("is_sufficient_sample"):
                        mastered_items.append(item)

                for t in active_tasks:
                    if t.get("priority") != "high" or t.get("task_type") == "exam_sprint_review":
                        continue
                    is_mastered_task = any(
                        self._does_item_match_task(
                            t,
                            item_subject=_clean_str(mi.get("subject")),
                            item_subject_id=mi.get("subject_id"),
                            item_chapter="" if mi.get("chapter") == UNCLASSIFIED_CHAPTER else _clean_str(mi.get("chapter")),
                            item_chapter_id=mi.get("chapter_id"),
                            item_concept="" if mi.get("concept") == UNCLASSIFIED_CONCEPT else _clean_str(mi.get("concept")),
                            item_concept_id=mi.get("concept_id"),
                            workspace_id=ws_id,
                            resolver=resolver,
                        )
                        for mi in mastered_items
                    )
                    if is_mastered_task:
                        old_p = t["priority"]
                        t["priority"] = "low"
                        t["priority_score"] = min(float(t.get("priority_score", 50.0)), 35.0)
                        t["importance_score"] = min(float(t.get("importance_score", 50.0)), 35.0)
                        t["schedule_reasons"] = _dedup_reasons(
                            ["弱點已明顯改善，調降複習優先度"] + list(t.get("schedule_reasons") or [])
                        )
                        t["updated_at"] = now
                        deprioritized_tasks.append({
                            "task_id": t["task_id"],
                            "title": t["title"],
                            "old_priority": old_p,
                            "new_priority": "low",
                            "reason": "學習診斷顯示該章節／概念已明顯改善（達穩定掌握標準），調降複習優先度",
                        })
                if deprioritized_tasks:
                    reasons_collected.append(
                        f"有 {len(deprioritized_tasks)} 筆任務對應弱點已明顯改善，已調降其優先度"
                    )

                weak_keys_handled: Set[str] = set()
                for w_it in weak_items:
                    w_name = _clean_str(w_it.get("concept") or w_it.get("chapter"))
                    w_dedup_key = _clean_str(w_it.get("item_key")) or f"{w_it.get('subject_id') or w_it.get('subject')}::{w_name}"
                    if not w_name or w_dedup_key in weak_keys_handled:
                        continue
                    weak_keys_handled.add(w_dedup_key)

                    w_subj = _clean_str(w_it.get("subject"))
                    w_sid = _clean_str(w_it.get("subject_id")) or None
                    w_ch = "" if w_it.get("chapter") == UNCLASSIFIED_CHAPTER else _clean_str(w_it.get("chapter"))
                    w_chid = _clean_str(w_it.get("chapter_id")) or None
                    w_concept = "" if w_it.get("concept") == UNCLASSIFIED_CONCEPT else _clean_str(w_it.get("concept"))
                    w_cid = _clean_str(w_it.get("concept_id")) or None

                    has_pending_review = False
                    for t in active_tasks:
                        if self._does_item_match_task(
                            t,
                            item_subject=w_subj,
                            item_subject_id=w_sid,
                            item_chapter=w_ch,
                            item_chapter_id=w_chid,
                            item_concept=w_concept,
                            item_concept_id=w_cid,
                            workspace_id=ws_id,
                            resolver=resolver,
                        ):
                            t["priority"] = "high"
                            t["priority_score"] = max(float(t.get("priority_score", 60.0)), 88.0)
                            t["importance_score"] = max(float(t.get("importance_score", 60.0)), 86.0)
                            t["schedule_reasons"] = _dedup_reasons(
                                ["此章節／概念目前屬於學習弱點"] + list(t.get("schedule_reasons") or [])
                            )
                            t["updated_at"] = now
                            if t.get("task_type") in ("concept_review", "personalized_practice", "mistake_review"):
                                has_pending_review = True

                    if not has_pending_review and len(added_tasks) < 3:
                        dyn_tax = self._build_task_taxonomy_fields(
                            workspace_id=ws_id,
                            subject=subj or w_subj,
                            subject_id=w_sid or plan_sid,
                            taxonomy_depth=plan_depth,
                            chapter_name=w_ch,
                            chapter_id=w_chid,
                            concept_name=w_concept,
                            concept_ids=[w_cid] if w_cid else None,
                        )
                        new_t = build_study_task({
                            "plan_id": plan["plan_id"],
                            "title": f"弱點加強複習與練習：{w_name}",
                            "task_type": "concept_review",
                            "subject": subj or w_subj,
                            "chapter": w_ch,
                            "concept": w_concept,
                            "learning_goal": f"依據最新練習表現補強「{w_name}」— {w_it.get('diagnosis_reason', '答對率偏低需加強')}",
                            "estimated_minutes": min(30, max(15, int(round(daily_minutes * (1.0 - buffer_ratio))))),
                            "priority": "high",
                            "priority_score": 94.0,
                            "importance_score": 94.0,
                            "schedule_reasons": ["練習表現顯示屬於學習弱點，自動增排補強"],
                            "source_origin": "dynamic_adjustment",
                            "related_wrong_ids": list(w_it.get("related_wrong_ids") or []),
                            **dyn_tax,
                        }, plan_id=plan["plan_id"])
                        active_tasks.append(new_t)
                        added_tasks.append({
                            "task_id": new_t["task_id"],
                            "title": new_t["title"],
                            "scheduled_date": "",
                            "reason": f"練習表現顯示「{w_name}」為待加強弱點（{w_it.get('diagnosis_reason', '')}）",
                        })

                unresolved = self.wrong_service.list_wrong_questions(
                    subject=scoped_subj_filter,
                    subject_id=plan_sid,
                    statuses=("待複習", "複習中"),
                    workspace_id=ws_id,
                    global_only=(ws_id is None),
                )
                already_covered_wids: Set[str] = set()
                for t in active_tasks:
                    if t.get("task_type") == "mistake_review":
                        already_covered_wids.update(t.get("related_wrong_ids") or [])
                uncovered_wids = [
                    _clean_str(w.get("wrong_id"))
                    for w in unresolved
                    if _clean_str(w.get("wrong_id")) and _clean_str(w.get("wrong_id")) not in already_covered_wids
                ]
                if uncovered_wids:
                    m_tax = self._build_task_taxonomy_fields(
                        workspace_id=ws_id,
                        subject=subj,
                        subject_id=plan_sid,
                        taxonomy_depth=plan_depth,
                    )
                    m_task = build_study_task({
                        "plan_id": plan["plan_id"],
                        "title": f"新增錯題複習（{len(uncovered_wids)} 題）",
                        "task_type": "mistake_review",
                        "subject": subj,
                        "learning_goal": f"檢討並重練最新未掌握的 {len(uncovered_wids)} 題錯題",
                        "estimated_minutes": min(25, max(15, int(round(daily_minutes * (1.0 - buffer_ratio))))),
                        "priority": "high",
                        "priority_score": 91.0,
                        "importance_score": 91.0,
                        "schedule_reasons": [f"錯題本新增 {len(uncovered_wids)} 題未掌握錯題"],
                        "source_origin": "wrong_book",
                        "related_wrong_ids": uncovered_wids[:20],
                        **m_tax,
                    }, plan_id=plan["plan_id"])
                    active_tasks.append(m_task)
                    added_tasks.append({
                        "task_id": m_task["task_id"],
                        "title": m_task["title"],
                        "scheduled_date": "",
                        "reason": f"錯題本新增 {len(uncovered_wids)} 題未掌握錯題，自動納入複習排程",
                    })
            except Exception:
                pass

        # 3. 辨識逾期／延遲任務並更新緊迫程度
        overdue_or_delayed_ids: Set[str] = set()
        for t in active_tasks:
            if t.get("status") == "delayed" or t["scheduled_date"] < today_str:
                overdue_or_delayed_ids.add(t["task_id"])
                t["status"] = "pending"
                t["schedule_reasons"] = _dedup_reasons(
                    ["任務已逾期或延後，優先重新安排"] + list(t.get("schedule_reasons") or [])
                )

        if overdue_or_delayed_ids:
            reasons_collected.append(
                f"偵測到 {len(overdue_or_delayed_ids)} 筆逾期或延遲未完成任務，已依設定時段與每日上限重新均衡分配"
            )
        if added_tasks:
            reasons_collected.append(f"依最新學習診斷與錯題狀態新增 {len(added_tasks)} 筆補強任務")

        urg_info = self._assess_exam_urgency(
            start_d=today_d,
            target_end_d=target_end_d,
            has_exam_date=bool(plan.get("has_exam_date")),
            schedule_mode=sched_mode,
            daily_minutes=daily_minutes,
            buffer_ratio=buffer_ratio,
            study_weekdays=study_weekdays,
            weekly_time_slots=weekly_slots,
            break_minutes=break_mins,
            pending_tasks=active_tasks,
        )

        # 4. 依原排程模式重新分配（嚴格區分 date_only 與 date_and_time）
        delayed_group = [t for t in active_tasks if t["task_id"] in overdue_or_delayed_ids and delay_floor_d > today_d]
        normal_group = [t for t in active_tasks if t not in delayed_group]

        if sched_mode == "date_and_time" and weekly_slots:
            occ_iv: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
            for ct in completed_tasks:
                if ct.get("scheduled_date", "") >= today_str and ct.get("start_time") and ct.get("end_time"):
                    sm, em = parse_hhmm(ct["start_time"]), parse_hhmm(ct["end_time"])
                    if sm is not None and em is not None:
                        occ_iv[ct["scheduled_date"]].append((sm, em))

            reallocated_normal, warn1, ov1 = self._allocate_tasks_to_time_slots(
                normal_group,
                start_d=today_d,
                target_end_d=max(today_d, target_end_d),
                weekly_time_slots=weekly_slots,
                break_minutes=break_mins,
                existing_occupied_intervals=occ_iv,
                reserve_sprint_days=True,
            )
            for t in reallocated_normal:
                if t.get("start_time") and t.get("end_time"):
                    sm, em = parse_hhmm(t["start_time"]), parse_hhmm(t["end_time"])
                    if sm is not None and em is not None:
                        occ_iv[t["scheduled_date"]].append((sm, em))
            reallocated_delayed, warn2, ov2 = self._allocate_tasks_to_time_slots(
                delayed_group,
                start_d=delay_floor_d,
                target_end_d=max(delay_floor_d, target_end_d),
                weekly_time_slots=weekly_slots,
                break_minutes=break_mins,
                existing_occupied_intervals=occ_iv,
                reserve_sprint_days=False,
            )
        else:
            used_slots: Dict[str, int] = defaultdict(int)
            for ct in completed_tasks:
                if ct.get("scheduled_date") == today_str:
                    used_slots[today_str] += int(ct.get("estimated_minutes", 0))

            reallocated_normal, warn1, ov1 = self._allocate_tasks_to_dates(
                normal_group,
                start_d=today_d,
                target_end_d=max(today_d, target_end_d),
                daily_minutes=daily_minutes,
                buffer_ratio=buffer_ratio,
                study_weekdays=study_weekdays,
                existing_used_minutes=used_slots,
                reserve_sprint_days=True,
            )
            for t in reallocated_normal:
                used_slots[t["scheduled_date"]] += int(t.get("estimated_minutes", 30))

            reallocated_delayed, warn2, ov2 = self._allocate_tasks_to_dates(
                delayed_group,
                start_d=delay_floor_d,
                target_end_d=max(delay_floor_d, target_end_d),
                daily_minutes=daily_minutes,
                buffer_ratio=buffer_ratio,
                study_weekdays=study_weekdays,
                existing_used_minutes=used_slots,
                reserve_sprint_days=False,
            )

        final_active = reallocated_normal + reallocated_delayed
        added_lookup = {a["task_id"]: a for a in added_tasks}

        for t in final_active:
            tid = t["task_id"]
            if tid in added_lookup:
                added_lookup[tid]["scheduled_date"] = t["scheduled_date"]
                t["original_date"] = t["scheduled_date"]
            elif tid in original_dates:
                old_d = original_dates[tid]
                old_t = original_times.get(tid, (None, None))
                new_t = (t.get("start_time"), t.get("end_time"))
                if old_d != t["scheduled_date"] or old_t != new_t:
                    t["reschedule_count"] = int(t.get("reschedule_count", 0)) + 1
                    t["updated_at"] = now
                    moved_tasks.append({
                        "task_id": tid,
                        "title": t["title"],
                        "from_date": old_d,
                        "to_date": t["scheduled_date"],
                        "from_time": f"{old_t[0]}-{old_t[1]}" if old_t[0] and old_t[1] else None,
                        "to_time": f"{new_t[0]}-{new_t[1]}" if new_t[0] and new_t[1] else None,
                        "reason": (
                            "逾期／延遲任務重新排程"
                            if tid in overdue_or_delayed_ids
                            else "依最新優先度與可讀書時段自動平衡"
                        ),
                    })

        all_tasks = completed_tasks + final_active + skipped_tasks
        all_tasks.sort(
            key=lambda x: (
                x.get("scheduled_date", ""),
                x.get("start_time") or "99:99",
                0 if x.get("status") == "completed" else 1,
                _PRIORITY_RANK.get(x.get("priority", "medium"), 1),
                x.get("task_id", ""),
            )
        )

        v_before = int(plan.get("version", 1))
        has_changes = bool(moved_tasks or added_tasks or deprioritized_tasks or auto_completed_tasks)
        summary_reason = (
            "；".join(reasons_collected)
            if reasons_collected
            else ("已完成重新規劃並平衡每日學習量" if has_changes else "檢視完成，目前計畫排程與學習進度一致，無需移動任務")
        )

        # 確保使用者確認難度絕不被覆蓋
        plan["user_confirmed_difficulty"] = locked_user_difficulty
        plan["urgency_level"] = urg_info["urgency_level"]
        plan["urgency_summary"] = urg_info["urgency_summary"]
        plan["unscheduled_overflow_count"] = ov1 + ov2
        plan["capacity_shortfall_advice"] = urg_info["capacity_shortfall_advice"]
        plan["capacity_warning"] = warn2 or warn1 or ""
        plan["updated_at"] = now

        if has_changes:
            plan["version"] = v_before + 1
            adj_rec = build_adjustment_record({
                "version_before": v_before,
                "version_after": v_before + 1,
                "trigger": trigger,
                "reason": summary_reason,
                "moved_tasks": moved_tasks,
                "added_tasks": added_tasks,
                "deprioritized_tasks": deprioritized_tasks,
                "preserved_completed_count": len(completed_tasks),
            })
            bundle["adjustment_history"].append(adj_rec)
        else:
            adj_rec = None

        bundle["tasks"] = all_tasks
        saved = self.repository.save_plan(bundle)
        return {
            "bundle": saved,
            "changed": has_changes,
            "adjustment": adj_rec,
            "summary": summary_reason,
            "moved_tasks": moved_tasks,
            "added_tasks": added_tasks,
            "deprioritized_tasks": deprioritized_tasks,
            "auto_completed_tasks": auto_completed_tasks,
            "preserved_completed_count": len(completed_tasks),
        }

    # ==================== 6. 計畫總覽與行事曆檢視 ====================

    def get_plan_overview(self, plan_id: str, *, today: Optional[str] = None) -> Dict[str, Any]:
        bundle = self.repository.load_plan(plan_id)
        if bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")

        plan = bundle["plan"]
        tasks = bundle["tasks"]
        today_d = parse_iso_date(today) or parse_iso_date(today_iso())
        today_str = format_iso_date(today_d)

        exam_d = parse_iso_date(plan.get("exam_date"))
        days_until_exam = (exam_d - today_d).days if exam_d is not None else None

        completed = [t for t in tasks if t.get("status") == "completed"]
        skipped = [t for t in tasks if t.get("status") == "skipped"]
        active = [t for t in tasks if t.get("status") in ("pending", "delayed")]
        today_tasks = [t for t in tasks if t.get("scheduled_date") == today_str]
        today_pending = [t for t in today_tasks if t.get("status") in ("pending", "delayed")]
        overdue_tasks = [
            t for t in active
            if t.get("scheduled_date", "") < today_str or t.get("status") == "delayed"
        ]

        denom = len(tasks) - len(skipped)
        completion_rate = round((len(completed) / float(denom)) * 100.0, 1) if denom > 0 else 0.0
        # 嚴格只計入實際學習時間（estimated_minutes），絕不將休息時間計入學習分鐘數
        total_est_mins = sum(int(t.get("estimated_minutes", 0)) for t in tasks if t.get("status") != "skipped")
        completed_mins = sum(int(t.get("estimated_minutes", 0)) for t in completed)
        total_break_mins = sum(int(t.get("break_after_minutes", 0)) for t in tasks if t.get("status") != "skipped")

        return {
            "plan": copy.deepcopy(plan),
            "today": today_str,
            "days_until_exam": days_until_exam,
            "total_tasks": len(tasks),
            "completed_count": len(completed),
            "pending_count": len(active),
            "skipped_count": len(skipped),
            "completion_rate": completion_rate,
            "total_estimated_minutes": total_est_mins,
            "completed_minutes": completed_mins,
            "total_break_minutes": total_break_mins,
            "today_tasks": copy.deepcopy(today_tasks),
            "today_pending_count": len(today_pending),
            "overdue_tasks": copy.deepcopy(overdue_tasks),
            "overdue_count": len(overdue_tasks),
            "adjustment_count": len(bundle.get("adjustment_history") or []),
            "latest_adjustment": (
                copy.deepcopy(bundle["adjustment_history"][-1])
                if bundle.get("adjustment_history")
                else None
            ),
        }

    def get_month_calendar_grid(
        self,
        year: int,
        month: int,
        *,
        plan_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        today: Optional[str] = None,
    ) -> Dict[str, Any]:
        today_str = format_iso_date(parse_iso_date(today) or parse_iso_date(today_iso()))
        bundles: List[Dict[str, Any]] = []
        if plan_id:
            b = self.repository.load_plan(plan_id)
            if b is not None:
                bundles.append(b)
        else:
            for e in self.list_plans(workspace_id=workspace_id, global_only=global_only):
                b = self.repository.load_plan(e["plan_id"])
                if b is not None:
                    bundles.append(b)

        tasks_by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        exam_milestones_by_date: Dict[str, List[str]] = defaultdict(list)

        for b in bundles:
            p = b["plan"]
            if p.get("exam_date"):
                exam_milestones_by_date[p["exam_date"]].append(p.get("title") or p.get("subject") or "考試")
            for t in b["tasks"]:
                tc = copy.deepcopy(t)
                tc["_plan_title"] = p.get("title", "")
                tc["_schedule_mode"] = p.get("schedule_mode", "date_only")
                tasks_by_date[t["scheduled_date"]].append(tc)

        cal = calendar.Calendar(firstweekday=0)
        weeks: List[List[Dict[str, Any]]] = []
        for week_dates in cal.monthdatescalendar(year, month):
            row: List[Dict[str, Any]] = []
            for d in week_dates:
                ds = format_iso_date(d)
                day_tasks = sorted(
                    tasks_by_date.get(ds, []),
                    key=lambda x: (x.get("start_time") or "99:99", x.get("task_id", "")),
                )
                row.append({
                    "date": ds,
                    "day": d.day,
                    "in_month": (d.month == month),
                    "is_today": (ds == today_str),
                    "exam_milestones": exam_milestones_by_date.get(ds, []),
                    "tasks": day_tasks,
                    "total_minutes": sum(
                        int(t.get("estimated_minutes", 0)) for t in day_tasks if t.get("status") != "skipped"
                    ),
                    "break_minutes": sum(
                        int(t.get("break_after_minutes", 0)) for t in day_tasks if t.get("status") != "skipped"
                    ),
                    "completed_count": sum(1 for t in day_tasks if t.get("status") == "completed"),
                    "pending_count": sum(1 for t in day_tasks if t.get("status") in ("pending", "delayed")),
                    "overdue_count": sum(
                        1 for t in day_tasks
                        if t.get("status") in ("pending", "delayed") and ds < today_str
                    ),
                })
            weeks.append(row)

        return {
            "year": year,
            "month": month,
            "today": today_str,
            "weeks": weeks,
        }

    def get_week_schedule(
        self,
        anchor_date: Optional[str] = None,
        *,
        plan_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        today: Optional[str] = None,
    ) -> Dict[str, Any]:
        anchor_d = parse_iso_date(anchor_date) or parse_iso_date(today) or parse_iso_date(today_iso())
        today_str = format_iso_date(parse_iso_date(today) or parse_iso_date(today_iso()))
        monday = anchor_d - timedelta(days=anchor_d.weekday())

        bundles: List[Dict[str, Any]] = []
        if plan_id:
            b = self.repository.load_plan(plan_id)
            if b is not None:
                bundles.append(b)
        else:
            for e in self.list_plans(workspace_id=workspace_id, global_only=global_only):
                b = self.repository.load_plan(e["plan_id"])
                if b is not None:
                    bundles.append(b)

        tasks_by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        exam_by_date: Dict[str, List[str]] = defaultdict(list)
        has_time_mode = False
        for b in bundles:
            p = b["plan"]
            if p.get("schedule_mode") == "date_and_time":
                has_time_mode = True
            if p.get("exam_date"):
                exam_by_date[p["exam_date"]].append(p.get("title") or p.get("subject") or "考試")
            for t in b["tasks"]:
                tc = copy.deepcopy(t)
                tc["_plan_title"] = p.get("title", "")
                tc["_schedule_mode"] = p.get("schedule_mode", "date_only")
                tasks_by_date[t["scheduled_date"]].append(tc)

        days: List[Dict[str, Any]] = []
        for offset in range(7):
            d = monday + timedelta(days=offset)
            ds = format_iso_date(d)
            day_tasks = sorted(
                tasks_by_date.get(ds, []),
                key=lambda x: (x.get("start_time") or "99:99", x.get("task_id", "")),
            )
            days.append({
                "date": ds,
                "weekday": d.weekday(),
                "is_today": (ds == today_str),
                "exam_milestones": exam_by_date.get(ds, []),
                "tasks": day_tasks,
                "total_minutes": sum(
                    int(t.get("estimated_minutes", 0)) for t in day_tasks if t.get("status") != "skipped"
                ),
                "break_minutes": sum(
                    int(t.get("break_after_minutes", 0)) for t in day_tasks if t.get("status") != "skipped"
                ),
            })

        return {
            "week_start": format_iso_date(monday),
            "week_end": format_iso_date(monday + timedelta(days=6)),
            "today": today_str,
            "has_time_mode": has_time_mode,
            "days": days,
        }

    # ==================== 7. Phase B：每日學習回顧、預覽排程與使用者確認套用 ====================

    def get_daily_review_context(
        self,
        plan_id: str,
        *,
        review_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """取得指定日期（預設今日）的每日學習回顧任務清單、既有回顧紀錄與逾期提醒（純唯讀）"""
        bundle = self.repository.load_plan(plan_id)
        if bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")

        rev_d = parse_iso_date(review_date) or parse_iso_date(today_iso())
        rev_str = format_iso_date(rev_d)
        reviews = list(bundle.get("daily_reviews") or [])
        existing_review = next(
            (copy.deepcopy(r) for r in reversed(reviews) if r.get("review_date") == rev_str),
            None,
        )
        existing_items_by_tid: Dict[str, Dict[str, Any]] = {}
        if existing_review:
            for it in existing_review.get("items") or []:
                if it.get("task_id"):
                    existing_items_by_tid[it["task_id"]] = it

        day_tasks: List[Dict[str, Any]] = []
        overdue_tasks: List[Dict[str, Any]] = []
        seen_tids: Set[str] = set()

        for t in bundle.get("tasks") or []:
            tid = t["task_id"]
            if t.get("scheduled_date") == rev_str:
                day_tasks.append(copy.deepcopy(t))
                seen_tids.add(tid)
            elif tid in existing_items_by_tid:
                # 原排於當日但前次回顧後被順延至未來日期的任務，允許於該日回顧中重新查看而不遺失
                day_tasks.append(copy.deepcopy(t))
                seen_tids.add(tid)
            elif t.get("status") in ("pending", "delayed") and t.get("scheduled_date", "") < rev_str:
                overdue_tasks.append(copy.deepcopy(t))

        day_tasks.sort(key=lambda x: (x.get("start_time") or "99:99", x.get("task_id", "")))
        overdue_tasks.sort(key=lambda x: (x.get("scheduled_date", ""), x.get("start_time") or "99:99"))

        return {
            "plan": copy.deepcopy(bundle["plan"]),
            "review_date": rev_str,
            "day_tasks": day_tasks,
            "overdue_tasks": overdue_tasks,
            "existing_review": existing_review,
            "review_history": sorted(
                copy.deepcopy(reviews),
                key=lambda r: (r.get("review_date", ""), r.get("updated_at", "")),
                reverse=True,
            ),
        }

    @staticmethod
    def _strip_review_suffix(title: str) -> str:
        t = re.sub(r"（剩餘部分）$", "", str(title or "").strip()).strip()
        t = re.sub(r"^重新學習補強：", "", t).strip()
        return t or str(title or "").strip()

    @staticmethod
    def _day_capacity_for_date(
        d: date,
        *,
        schedule_mode: str,
        daily_minutes: int,
        buffer_ratio: float,
        study_weekdays: Sequence[int],
        weekly_time_slots: Dict[str, List[Dict[str, str]]],
        break_minutes: int,
    ) -> int:
        if schedule_mode == "date_and_time" and weekly_time_slots:
            slots = weekly_time_slots.get(str(d.weekday())) or []
            total = 0
            for sl in slots:
                sm, em = parse_hhmm(sl["start"]), parse_hhmm(sl["end"])
                if sm is not None and em is not None and em > sm:
                    slot_len = em - sm
                    est_breaks = max(0, (slot_len // 45)) * break_minutes
                    total += max(0, slot_len - est_breaks)
            return total
        if d.weekday() not in set(normalize_study_weekdays(list(study_weekdays))):
            return 0
        return max(15, int(round(daily_minutes * (1.0 - buffer_ratio))))

    @staticmethod
    def _validate_no_time_overlap(
        tasks: List[Dict[str, Any]],
        weekly_time_slots: Dict[str, List[Dict[str, str]]],
    ) -> List[str]:
        """檢查精細時間模式下所有待辦與已完成任務皆不重疊且不落在關閉日"""
        errors: List[str] = []
        by_day: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
        allowed_wd = {int(k) for k in weekly_time_slots.keys()}
        for t in tasks:
            if t.get("status") == "skipped":
                continue
            d = parse_iso_date(t.get("scheduled_date"))
            if d is None:
                errors.append(f"任務「{t.get('title')}」日期無效")
                continue
            if t.get("status") in ("pending", "delayed") and allowed_wd and d.weekday() not in allowed_wd:
                errors.append(
                    f"任務「{t.get('title')}」被排到未開放的 {WEEKDAY_LABELS.get(d.weekday(), '')}（{t['scheduled_date']}）"
                )
            st, et = t.get("start_time"), t.get("end_time")
            if st and et:
                sm, em = parse_hhmm(st), parse_hhmm(et)
                if sm is None or em is None or em <= sm:
                    errors.append(f"任務「{t.get('title')}」時段無效：{st}-{et}")
                else:
                    by_day[t["scheduled_date"]].append((sm, em, t.get("title", "")))
        for ds, ivs in by_day.items():
            ivs.sort(key=lambda x: (x[0], x[1]))
            for i in range(1, len(ivs)):
                if ivs[i][0] < ivs[i - 1][1]:
                    errors.append(
                        f"{ds} 任務時段重疊：「{ivs[i - 1][2]}」（{format_hhmm(ivs[i - 1][0])}–{format_hhmm(ivs[i - 1][1])}）"
                        f"與「{ivs[i][2]}」（{format_hhmm(ivs[i][0])}–{format_hhmm(ivs[i][1])}）"
                    )
        return errors

    def preview_daily_review_reschedule(
        self,
        plan_id: str,
        review_items: List[Dict[str, Any]],
        *,
        review_date: Optional[str] = None,
        extra_daily_minutes: int = 0,
        task_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        include_diagnosis: bool = True,
        include_practice: bool = True,
    ) -> Dict[str, Any]:
        """依據每日學習回顧產生動態重新排程預覽（嚴格不寫入磁碟、不覆蓋原計畫）。

        使用者必須檢視預覽並明確呼叫 apply_daily_review_preview(decision='accepted' | 'modified_and_applied')
        才會正式套用；呼叫 kept_original 則完整保留原計畫。
        """
        orig_bundle = self.repository.load_plan(plan_id)
        if orig_bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")
        if not isinstance(review_items, list) or len(review_items) == 0:
            raise StudyPlanValidationError("請至少回報一筆任務的學習進度後再提交每日回顧。")

        rev_d = parse_iso_date(review_date) or parse_iso_date(today_iso())
        rev_str = format_iso_date(rev_d)
        now = utc_now_iso()

        if isinstance(extra_daily_minutes, bool) or not isinstance(extra_daily_minutes, (int, float)):
            raise StudyPlanValidationError("額外增加每日讀書分鐘數必須為有效數值。")
        extra_mins = max(0, min(180, int(extra_daily_minutes)))

        # 在記憶體複本上模擬，絕對不更動正式持久化檔案
        working = copy.deepcopy(orig_bundle)
        plan = working["plan"]
        locked_user_difficulty = plan.get("user_confirmed_difficulty")
        ws_id = plan.get("workspace_id")
        subj = _clean_str(plan.get("subject"))
        sched_mode = plan.get("schedule_mode", "date_only")
        base_daily_minutes = int(plan.get("daily_minutes", 60))
        eff_daily_minutes = min(480, base_daily_minutes + extra_mins)
        buffer_ratio = float(plan.get("buffer_ratio", 0.15))
        weekly_slots = normalize_weekly_time_slots(plan.get("weekly_time_slots"))
        break_mins = int(plan.get("break_minutes", 10 if sched_mode == "date_and_time" else 0))
        study_weekdays = (
            sorted(int(k) for k in weekly_slots.keys())
            if (sched_mode == "date_and_time" and weekly_slots)
            else (plan.get("study_weekdays") or [0, 1, 2, 3, 4, 5, 6])
        )
        exam_d = parse_iso_date(plan.get("exam_date"))
        target_end_d = parse_iso_date(plan.get("target_end_date")) or (rev_d + timedelta(days=13))

        # 重排起點：預設從隔日開始（避免把昨日／今日未完成任務全部硬搬回今日）；若今日即為考試日才從今日安排
        reschedule_start_d = (rev_d + timedelta(days=1)) if (exam_d is None or exam_d > rev_d) else rev_d

        # 1. 驗證並整理本次回報清單（依 task_id 去重防重複處理）
        task_map: Dict[str, Dict[str, Any]] = {t["task_id"]: t for t in working["tasks"]}
        existing_by_origin: Dict[str, Dict[str, Any]] = {
            t["review_origin_key"]: t
            for t in working["tasks"]
            if t.get("review_origin_key")
        }
        dedup_inputs: Dict[str, Dict[str, Any]] = {}
        for raw_it in review_items:
            if not isinstance(raw_it, dict):
                raise StudyPlanValidationError("每日回顧項目格式無效。")
            tid = _clean_str(raw_it.get("task_id"))[:80]
            if not tid or tid not in task_map:
                raise StudyPlanValidationError(f"每日回顧包含不存在的任務 ID：{tid!r}")
            r_status = _clean_str(raw_it.get("review_status"))[:40]
            if r_status not in VALID_DAILY_REVIEW_STATUSES:
                raise StudyPlanValidationError(
                    f"任務「{task_map[tid]['title']}」的回報狀態無效：{r_status!r}"
                )
            act_raw = raw_it.get("actual_minutes", 0)
            if isinstance(act_raw, bool) or not isinstance(act_raw, (int, float)) or int(act_raw) < 0:
                raise StudyPlanValidationError(f"任務「{task_map[tid]['title']}」的實際學習時間必須為 >= 0 的數值。")
            dedup_inputs[tid] = raw_it

        # 記錄調整前快照（含全部任務以便完整對比）
        before_tasks_snapshot = copy.deepcopy(orig_bundle["tasks"])
        before_by_tid = {t["task_id"]: t for t in before_tasks_snapshot}
        previously_completed_ids: Set[str] = {
            t["task_id"] for t in orig_bundle["tasks"] if t.get("status") == "completed"
        }

        cleaned_review_items: List[Dict[str, Any]] = []
        new_or_updated_followup_tasks: List[Dict[str, Any]] = []
        reviewed_need_reschedule_ids: Set[str] = set()
        relearning_count = 0
        partial_count = 0
        not_started_count = 0
        completed_count = 0
        needs_reschedule = False

        # 2. 逐項處理每日回顧狀態（嚴格保護已完成任務、保留部分完成紀錄、以 review_origin_key 確保冪等不重複）
        for tid, raw_it in dedup_inputs.items():
            orig_t = task_map[tid]
            orig_mins = int(orig_t.get("estimated_minutes", 30))
            r_status = _clean_str(raw_it.get("review_status"))[:40]
            act_mins = max(0, min(600, int(raw_it.get("actual_minutes", 0))))
            subtask_note = _clean_str(raw_it.get("remaining_subtask_note"))[:300]
            user_note = _clean_str(raw_it.get("user_note"))[:400]

            pct_raw = raw_it.get("completion_percent")
            rem_raw = raw_it.get("remaining_minutes")

            if r_status == "completed":
                comp_pct = 100
                rem_mins = 0
                if act_mins == 0:
                    act_mins = orig_mins
                completed_count += 1
            elif r_status == "partially_completed":
                partial_count += 1
                needs_reschedule = True
                if rem_raw is not None and not isinstance(rem_raw, bool) and isinstance(rem_raw, (int, float)) and int(rem_raw) > 0:
                    rem_mins = max(10, min(240, int(rem_raw)))
                    if pct_raw is not None and not isinstance(pct_raw, bool) and isinstance(pct_raw, (int, float)):
                        comp_pct = max(1, min(99, int(pct_raw)))
                    else:
                        comp_pct = max(5, min(95, int(round((1.0 - rem_mins / float(max(1, orig_mins))) * 100))))
                elif pct_raw is not None and not isinstance(pct_raw, bool) and isinstance(pct_raw, (int, float)) and 0 < int(pct_raw) < 100:
                    comp_pct = int(pct_raw)
                    rem_mins = max(10, int(round(orig_mins * (100 - comp_pct) / 100.0)))
                else:
                    raise StudyPlanValidationError(
                        f"任務「{orig_t['title']}」選擇「部分完成」時，請填寫有效的完成比例（1–99%）或剩餘分鐘數（> 0）。"
                    )
                if act_mins == 0:
                    act_mins = max(5, orig_mins - rem_mins)
            elif r_status == "not_started":
                not_started_count += 1
                needs_reschedule = True
                comp_pct = 0
                rem_mins = orig_mins
            else:  # needs_relearning
                relearning_count += 1
                needs_reschedule = True
                comp_pct = (
                    max(0, min(99, int(pct_raw)))
                    if (pct_raw is not None and not isinstance(pct_raw, bool) and isinstance(pct_raw, (int, float)))
                    else 0
                )
                rem_mins = (
                    max(15, min(240, int(rem_raw)))
                    if (rem_raw is not None and not isinstance(rem_raw, bool) and isinstance(rem_raw, (int, float)) and int(rem_raw) > 0)
                    else max(20, orig_mins)
                )

            item_rec = build_daily_review_item({
                "task_id": tid,
                "original_title": orig_t["title"],
                "original_chapter": orig_t.get("chapter", ""),
                "original_concept": orig_t.get("concept", ""),
                "task_type": orig_t.get("task_type", "concept_review"),
                "original_minutes": orig_mins,
                "actual_minutes": act_mins,
                "review_status": r_status,
                "completion_percent": comp_pct,
                "remaining_minutes": rem_mins,
                "remaining_subtask_note": subtask_note,
                "user_note": user_note,
            })
            cleaned_review_items.append(item_rec)

            # 若該任務在過去已正式完成（非當日回顧冪等更新），鐵律保護絕不改回待辦
            has_same_day_child = (
                f"{rev_str}:{tid}:remainder" in existing_by_origin
                or f"{rev_str}:{tid}:relearn" in existing_by_origin
            )
            if tid in previously_completed_ids and not has_same_day_child and r_status != "completed":
                continue

            base_title = self._strip_review_suffix(orig_t["title"])

            if r_status == "completed":
                orig_t["status"] = "completed"
                orig_t["completed_at"] = orig_t.get("completed_at") or now
                orig_t["completed_minutes"] = act_mins
                orig_t["completion_percent"] = 100
                orig_t["updated_at"] = now
                if user_note:
                    orig_t["notes"] = f"{orig_t.get('notes', '')} [每日回顧({rev_str})：{user_note}]".strip()[:400]

            elif r_status == "partially_completed":
                # 保留已完成部分於原任務，絕不讓已做進度蒸發
                done_mins = max(10, min(orig_mins, act_mins)) if orig_mins >= 10 else max(10, act_mins)
                orig_t["status"] = "completed"
                orig_t["completed_at"] = orig_t.get("completed_at") or now
                orig_t["completed_minutes"] = act_mins
                orig_t["completion_percent"] = comp_pct
                orig_t["estimated_minutes"] = done_mins
                if orig_t.get("start_time") and orig_t.get("end_time"):
                    sm_o, em_o = parse_hhmm(orig_t["start_time"]), parse_hhmm(orig_t["end_time"])
                    if sm_o is not None and em_o is not None and sm_o + done_mins < em_o:
                        orig_t["end_time"] = format_hhmm(sm_o + done_mins)
                orig_t["updated_at"] = now
                note_part = f" [部分完成({rev_str})：已完成 {act_mins} 分（{comp_pct}%），剩餘 {rem_mins} 分轉排後續任務]"
                if user_note:
                    note_part += f" {user_note}"
                orig_t["notes"] = f"{orig_t.get('notes', '')}{note_part}".strip()[:400]

                # 以確定性 review_origin_key 建立或原地更新剩餘工作量任務（嚴格防重複！）
                origin_key = f"{rev_str}:{tid}:remainder"
                rem_goal = (
                    f"接續完成剩餘內容：{subtask_note}（原目標：{orig_t.get('learning_goal', '')}）"
                    if subtask_note
                    else f"接續完成「{base_title}」尚未完成之剩餘工作量（{rem_mins} 分鐘）"
                )
                rem_prio = "high" if (orig_t.get("priority") == "high" or (exam_d and (exam_d - rev_d).days <= 7)) else orig_t.get("priority", "medium")
                rem_score = round(max(float(orig_t.get("priority_score", 60.0)) + 6.0, 74.0), 1)
                if origin_key in existing_by_origin and existing_by_origin[origin_key].get("status") != "completed":
                    rem_task = existing_by_origin[origin_key]
                    rem_task["title"] = f"{base_title}（剩餘部分）"
                    rem_task["estimated_minutes"] = max(10, rem_mins)
                    rem_task["learning_goal"] = rem_goal[:400]
                    rem_task["priority"] = rem_prio
                    rem_task["priority_score"] = rem_score
                    rem_task["importance_score"] = max(float(orig_t.get("importance_score", 60.0)), 72.0)
                    rem_task["status"] = "pending"
                    rem_task["updated_at"] = now
                else:
                    rem_task = build_study_task({
                        "plan_id": plan_id,
                        "title": f"{base_title}（剩餘部分）",
                        "task_type": orig_t.get("task_type", "concept_review"),
                        "subject": orig_t.get("subject") or subj,
                        "chapter": orig_t.get("chapter", ""),
                        "concept": orig_t.get("concept", ""),
                        "learning_goal": rem_goal,
                        "scheduled_date": format_iso_date(reschedule_start_d),
                        "original_date": orig_t.get("scheduled_date", rev_str),
                        "estimated_minutes": max(10, rem_mins),
                        "priority": rem_prio,
                        "priority_score": rem_score,
                        "importance_score": max(float(orig_t.get("importance_score", 60.0)), 72.0),
                        "schedule_reasons": _dedup_reasons(
                            [f"每日回顧({rev_str})部分完成，僅安排剩餘 {rem_mins} 分鐘工作量"]
                            + list(orig_t.get("schedule_reasons") or [])
                        ),
                        "parent_task_id": tid,
                        "review_origin_key": origin_key,
                        "source_origin": "daily_review_partial",
                        "related_wrong_ids": list(orig_t.get("related_wrong_ids") or []),
                        "related_material_ids": list(orig_t.get("related_material_ids") or []),
                        "notes": f"延續原任務「{orig_t['title']}」剩餘工作量" + (f"；備註：{user_note}" if user_note else ""),
                    }, plan_id=plan_id)
                    working["tasks"].append(rem_task)
                    existing_by_origin[origin_key] = rem_task
                    task_map[rem_task["task_id"]] = rem_task
                reviewed_need_reschedule_ids.add(rem_task["task_id"])
                new_or_updated_followup_tasks.append({
                    "task_id": rem_task["task_id"],
                    "parent_task_id": tid,
                    "title": rem_task["title"],
                    "kind": "partial_remainder",
                    "estimated_minutes": rem_task["estimated_minutes"],
                    "reason": f"原任務完成 {act_mins} 分（{comp_pct}%），僅將剩餘 {rem_mins} 分鐘排入後續時段",
                })

            elif r_status == "not_started":
                orig_t["status"] = "pending"
                orig_t["delay_count"] = int(orig_t.get("delay_count", 0)) + 1
                orig_t["reschedule_count"] = int(orig_t.get("reschedule_count", 0)) + 1
                orig_t["priority_score"] = round(float(orig_t.get("priority_score", 55.0)) + 5.0, 1)
                orig_t["schedule_reasons"] = _dedup_reasons(
                    [f"每日回顧({rev_str})尚未開始，順延並均衡重排"]
                    + list(orig_t.get("schedule_reasons") or [])
                )
                if user_note:
                    orig_t["notes"] = f"{orig_t.get('notes', '')} [未開始({rev_str})：{user_note}]".strip()[:400]
                orig_t["updated_at"] = now
                reviewed_need_reschedule_ids.add(tid)

            else:  # needs_relearning
                # 區別於「尚未開始」：保留原嘗試紀錄（不虛增完成數），並建立高優先「重新學習補強」複習任務
                orig_t["status"] = "skipped"
                orig_t["completed_minutes"] = act_mins
                orig_t["completion_percent"] = comp_pct
                orig_t["updated_at"] = now
                note_rl = f" [需重新學習({rev_str})：已投入 {act_mins} 分，已建立高優先重新學習複習任務]"
                if user_note:
                    note_rl += f" {user_note}"
                orig_t["notes"] = f"{orig_t.get('notes', '')}{note_rl}".strip()[:400]

                origin_key = f"{rev_str}:{tid}:relearn"
                rl_goal = (
                    f"重新建立核心概念並釐清卡關處：{subtask_note or user_note}（原任務：{base_title}）"
                    if (subtask_note or user_note)
                    else f"重新學習「{base_title}」核心定義、推導與基礎例題，確認完全理解後再進入練習"
                )
                rl_score = round(max(86.0, float(orig_t.get("priority_score", 60.0)) + 14.0), 1)
                rl_imp = round(max(84.0, float(orig_t.get("importance_score", 60.0)) + 10.0), 1)
                if origin_key in existing_by_origin and existing_by_origin[origin_key].get("status") != "completed":
                    rl_task = existing_by_origin[origin_key]
                    rl_task["title"] = f"重新學習補強：{base_title}"
                    rl_task["estimated_minutes"] = max(20, rem_mins)
                    rl_task["learning_goal"] = rl_goal[:400]
                    rl_task["priority"] = "high"
                    rl_task["priority_score"] = rl_score
                    rl_task["importance_score"] = rl_imp
                    rl_task["status"] = "pending"
                    rl_task["updated_at"] = now
                else:
                    rl_task = build_study_task({
                        "plan_id": plan_id,
                        "title": f"重新學習補強：{base_title}",
                        "task_type": "concept_review",
                        "subject": orig_t.get("subject") or subj,
                        "chapter": orig_t.get("chapter", ""),
                        "concept": orig_t.get("concept", ""),
                        "learning_goal": rl_goal,
                        "scheduled_date": format_iso_date(reschedule_start_d),
                        "original_date": orig_t.get("scheduled_date", rev_str),
                        "estimated_minutes": max(20, rem_mins),
                        "priority": "high",
                        "priority_score": rl_score,
                        "importance_score": rl_imp,
                        "schedule_reasons": _dedup_reasons(
                            [f"每日回顧({rev_str})標記需要重新學習，優先建立概念補強複習"]
                            + list(orig_t.get("schedule_reasons") or [])
                        ),
                        "parent_task_id": tid,
                        "review_origin_key": origin_key,
                        "source_origin": "daily_review_relearning",
                        "related_wrong_ids": list(orig_t.get("related_wrong_ids") or []),
                        "related_material_ids": list(orig_t.get("related_material_ids") or []),
                        "notes": f"由原任務「{orig_t['title']}」建立之重新學習複習需求",
                    }, plan_id=plan_id)
                    working["tasks"].append(rl_task)
                    existing_by_origin[origin_key] = rl_task
                    task_map[rl_task["task_id"]] = rl_task
                reviewed_need_reschedule_ids.add(rl_task["task_id"])
                new_or_updated_followup_tasks.append({
                    "task_id": rl_task["task_id"],
                    "parent_task_id": tid,
                    "title": rl_task["title"],
                    "kind": "relearning_review",
                    "estimated_minutes": rl_task["estimated_minutes"],
                    "reason": "標記需要重新學習，已建立高優先概念複習任務",
                })

        # 3. 整理已完成／跳過／待重排任務，並唯讀整合學習診斷弱點、錯題與教師出題方向（絕不重複造題）
        completed_tasks = [t for t in working["tasks"] if t.get("status") == "completed"]
        skipped_tasks = [t for t in working["tasks"] if t.get("status") == "skipped"]
        active_tasks = [t for t in working["tasks"] if t.get("status") in ("pending", "delayed")]

        # 偵測其他早於 review_date 的逾期未完成任務一併納入評估
        for t in active_tasks:
            if t.get("scheduled_date", "") < rev_str:
                needs_reschedule = True
                t["status"] = "pending"
                t["schedule_reasons"] = _dedup_reasons(
                    ["包含先前逾期未完成任務，一併納入均衡重排"] + list(t.get("schedule_reasons") or [])
                )

        # 整合學習診斷弱點、錯題與教師風格（嚴格依科目＋正式 ID 比對，不誤觸他科同名章節）
        plan_sid_rev = _clean_str(plan.get("subject_id")) or None
        ws_plan_name_rev = _clean_str(plan.get("workspace_name"))
        rev_subj_filter = (
            subj
            if (plan_sid_rev is not None or (ws_id is None and subj) or (subj and subj != ws_plan_name_rev and subj != "自主學習"))
            else None
        )
        rev_resolver = TaxonomyResolver(self._taxonomy_service)
        weak_diag_items: List[Dict[str, Any]] = []
        if include_diagnosis:
            try:
                diag = self.diagnosis_service.diagnose(
                    workspace_id=ws_id,
                    subject=rev_subj_filter,
                    subject_id=plan_sid_rev,
                    global_only=(ws_id is None),
                )
                for item in (diag.get("concept_performance") or []) + (diag.get("chapter_performance") or []):
                    if item.get("is_classified") and item.get("diagnosis_status") in ("weakness", "needs_attention"):
                        weak_diag_items.append(item)
            except Exception:
                pass

        unresolved_wrong_ids: Set[str] = set()
        try:
            wrongs = self.wrong_service.list_wrong_questions(
                subject=rev_subj_filter,
                subject_id=plan_sid_rev,
                statuses=("待複習", "複習中"),
                workspace_id=ws_id,
                global_only=(ws_id is None),
            )
            unresolved_wrong_ids = {_clean_str(w.get("wrong_id")) for w in wrongs if _clean_str(w.get("wrong_id"))}
        except Exception:
            pass

        style_topics: List[str] = []
        try:
            style_prof = self._resolve_teacher_style(
                subject=subj,
                workspace_id=ws_id,
                teacher_style_id=plan.get("teacher_style_id"),
                subject_id=plan_sid_rev,
            )
            _, style_topics, _ = self._summarize_teacher_style(style_prof)
        except Exception:
            pass

        for t in active_tasks:
            hay = f"{t.get('title', '')} {t.get('chapter', '')} {t.get('concept', '')}"
            if any(
                self._does_item_match_task(
                    t,
                    item_subject=_clean_str(wi.get("subject")),
                    item_subject_id=wi.get("subject_id"),
                    item_chapter="" if wi.get("chapter") == UNCLASSIFIED_CHAPTER else _clean_str(wi.get("chapter")),
                    item_chapter_id=wi.get("chapter_id"),
                    item_concept="" if wi.get("concept") == UNCLASSIFIED_CONCEPT else _clean_str(wi.get("concept")),
                    item_concept_id=wi.get("concept_id"),
                    workspace_id=ws_id,
                    resolver=rev_resolver,
                )
                for wi in weak_diag_items
            ):
                t["priority"] = "high"
                t["priority_score"] = max(float(t.get("priority_score", 60.0)), 88.0)
                t["importance_score"] = max(float(t.get("importance_score", 60.0)), 86.0)
                t["schedule_reasons"] = _dedup_reasons(
                    ["學習診斷顯示為個人弱點，優先安排"] + list(t.get("schedule_reasons") or [])
                )
            if t.get("task_type") == "mistake_review" or (set(t.get("related_wrong_ids") or []) & unresolved_wrong_ids):
                t["priority"] = "high"
                t["priority_score"] = max(float(t.get("priority_score", 60.0)), 86.0)
                t["importance_score"] = max(float(t.get("importance_score", 60.0)), 85.0)
            if style_topics and any(st.lower() in hay.lower() for st in style_topics):
                if (not plan_sid_rev and not subj) or rev_resolver.is_subject_match(
                    subject_a=_clean_str(t.get("subject")),
                    subject_b=subj,
                    subject_id_a=t.get("subject_id"),
                    subject_id_b=plan_sid_rev,
                    workspace_id=ws_id,
                ):
                    t["priority_score"] = max(float(t.get("priority_score", 60.0)), 76.0)
                    t["schedule_reasons"] = _dedup_reasons(
                        ["符合教師過往常考方向"] + list(t.get("schedule_reasons") or [])
                    )

        # 套用使用者修改後再套用的預先任務參數（estimated_minutes / priority）
        overrides_map: Dict[str, Dict[str, Any]] = {}
        if isinstance(task_overrides, dict):
            overrides_map = {str(k).strip(): v for k, v in task_overrides.items() if isinstance(v, dict)}
        elif isinstance(task_overrides, list):
            for ov in task_overrides:
                if isinstance(ov, dict) and ov.get("task_id"):
                    overrides_map[str(ov["task_id"]).strip()] = ov

        for t in active_tasks:
            ov = overrides_map.get(t["task_id"])
            if not ov:
                continue
            if ov.get("estimated_minutes") is not None:
                em_raw = ov["estimated_minutes"]
                if isinstance(em_raw, bool) or not isinstance(em_raw, (int, float)) or int(em_raw) < 10:
                    raise StudyPlanValidationError(f"修改任務「{t['title']}」的學習分鐘數必須 >= 10。")
                t["estimated_minutes"] = max(10, min(240, int(em_raw)))
            if ov.get("priority") is not None:
                pr = _clean_str(ov["priority"])
                if pr not in VALID_TASK_PRIORITIES:
                    raise StudyPlanValidationError(f"無效的任務優先度：{pr!r}")
                t["priority"] = pr

        # 4. 依是否需要重排執行容量分配（若全部任務皆已完成且無逾期，原未來排程維持不變！）
        reallocated_active: List[Dict[str, Any]] = []
        cap_warning = ""
        overflow_cnt = 0

        if needs_reschedule and active_tasks:
            # 區分「使用者手動指定日期的任務」與「由系統均衡重排的任務」
            pinned_tasks: List[Dict[str, Any]] = []
            auto_tasks: List[Dict[str, Any]] = []
            for t in active_tasks:
                ov = overrides_map.get(t["task_id"])
                if ov and ov.get("scheduled_date"):
                    pin_d = parse_iso_date(ov["scheduled_date"])
                    if pin_d is None:
                        raise StudyPlanValidationError(f"修改任務「{t['title']}」的日期格式無效：{ov['scheduled_date']!r}")
                    if sched_mode == "date_and_time" and weekly_slots and str(pin_d.weekday()) not in weekly_slots:
                        raise StudyPlanValidationError(
                            f"無法將「{t['title']}」指定到未開放讀書的 {WEEKDAY_LABELS[pin_d.weekday()]}（{format_iso_date(pin_d)}）。"
                        )
                    t["scheduled_date"] = format_iso_date(pin_d)
                    pinned_tasks.append(t)
                else:
                    auto_tasks.append(t)

            if sched_mode == "date_and_time" and weekly_slots:
                occ_iv: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
                for ct in completed_tasks:
                    if ct.get("scheduled_date", "") >= format_iso_date(reschedule_start_d) and ct.get("start_time") and ct.get("end_time"):
                        sm, em = parse_hhmm(ct["start_time"]), parse_hhmm(ct["end_time"])
                        if sm is not None and em is not None:
                            occ_iv[ct["scheduled_date"]].append((sm, em))

                # 先安排使用者手動鎖定日期的任務（嚴格落入該日可用時段）
                placed_pinned: List[Dict[str, Any]] = []
                for pt in pinned_tasks:
                    pd = parse_iso_date(pt["scheduled_date"])
                    p_alloc, _, _ = self._allocate_tasks_to_time_slots(
                        [pt],
                        start_d=pd,
                        target_end_d=pd,
                        weekly_time_slots=weekly_slots,
                        break_minutes=break_mins,
                        existing_occupied_intervals=occ_iv,
                        reserve_sprint_days=False,
                    )
                    for pa in p_alloc:
                        if pa.get("start_time") and pa.get("end_time"):
                            sm, em = parse_hhmm(pa["start_time"]), parse_hhmm(pa["end_time"])
                            if sm is not None and em is not None:
                                occ_iv[pa["scheduled_date"]].append((sm, em))
                    placed_pinned.extend(p_alloc)

                placed_auto, cap_warning, overflow_cnt = self._allocate_tasks_to_time_slots(
                    auto_tasks,
                    start_d=reschedule_start_d,
                    target_end_d=max(reschedule_start_d, target_end_d),
                    weekly_time_slots=weekly_slots,
                    break_minutes=break_mins,
                    existing_occupied_intervals=occ_iv,
                    reserve_sprint_days=True,
                )
                reallocated_active = placed_pinned + placed_auto
            else:
                used_slots: Dict[str, int] = defaultdict(int)
                for ct in completed_tasks:
                    if ct.get("scheduled_date", "") >= format_iso_date(reschedule_start_d):
                        used_slots[ct["scheduled_date"]] += int(ct.get("estimated_minutes", 0))
                for pt in pinned_tasks:
                    pt["start_time"] = None
                    pt["end_time"] = None
                    pt["break_after_minutes"] = 0
                    used_slots[pt["scheduled_date"]] += int(pt.get("estimated_minutes", 30))

                placed_auto, cap_warning, overflow_cnt = self._allocate_tasks_to_dates(
                    auto_tasks,
                    start_d=reschedule_start_d,
                    target_end_d=max(reschedule_start_d, target_end_d),
                    daily_minutes=eff_daily_minutes,
                    buffer_ratio=buffer_ratio,
                    study_weekdays=study_weekdays,
                    existing_used_minutes=used_slots,
                    reserve_sprint_days=True,
                )
                reallocated_active = pinned_tasks + placed_auto
        else:
            reallocated_active = active_tasks

        # 5. 組裝候選任務清單並驗證精細模式零重疊、零關閉日違規
        candidate_tasks = completed_tasks + reallocated_active + skipped_tasks
        candidate_tasks.sort(
            key=lambda t: (
                t.get("scheduled_date", ""),
                t.get("start_time") or "99:99",
                _PRIORITY_RANK.get(t.get("priority", "medium"), 1),
                t.get("task_id", ""),
            )
        )
        if sched_mode == "date_and_time" and weekly_slots:
            overlap_errs = self._validate_no_time_overlap(candidate_tasks, weekly_slots)
            if overlap_errs:
                raise StudyPlanValidationError("排程預覽時段檢核異常：" + "；".join(overlap_errs))

        # 6. 評估三種時間狀況（時間充足 / 時間緊張 / 考前時間不足）與考前總複習影響
        urg_info = self._assess_exam_urgency(
            start_d=reschedule_start_d,
            target_end_d=max(reschedule_start_d, target_end_d),
            has_exam_date=bool(plan.get("has_exam_date")),
            schedule_mode=sched_mode,
            daily_minutes=eff_daily_minutes,
            buffer_ratio=buffer_ratio,
            study_weekdays=study_weekdays,
            weekly_time_slots=weekly_slots,
            break_minutes=break_mins,
            pending_tasks=reallocated_active,
        )

        # 計算每日預計讀書時間與是否超過設定容量
        projected_daily: Dict[str, Dict[str, Any]] = {}
        day_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for t in candidate_tasks:
            if t.get("status") in ("pending", "delayed") and t.get("scheduled_date", "") >= format_iso_date(reschedule_start_d):
                day_groups[t["scheduled_date"]].append(t)

        exceeds_user_capacity = False
        for ds in sorted(day_groups.keys()):
            d_obj = parse_iso_date(ds)
            study_m = sum(int(t.get("estimated_minutes", 0)) for t in day_groups[ds])
            brk_m = sum(int(t.get("break_after_minutes", 0)) for t in day_groups[ds])
            cap_m = (
                self._day_capacity_for_date(
                    d_obj,
                    schedule_mode=sched_mode,
                    daily_minutes=eff_daily_minutes,
                    buffer_ratio=buffer_ratio,
                    study_weekdays=study_weekdays,
                    weekly_time_slots=weekly_slots,
                    break_minutes=break_mins,
                )
                if d_obj
                else eff_daily_minutes
            )
            # date_only 允許使用到每日上限（daily_minutes），超過才標記超量
            hard_cap_m = (
                cap_m if (sched_mode == "date_and_time" and weekly_slots)
                else (eff_daily_minutes if d_obj and d_obj.weekday() in set(study_weekdays) else 0)
            )
            exc = study_m > hard_cap_m if hard_cap_m > 0 else (study_m > 0)
            if exc:
                exceeds_user_capacity = True
            projected_daily[ds] = {
                "study_minutes": study_m,
                "break_minutes": brk_m,
                "capacity_minutes": hard_cap_m,
                "exceeds": exc,
                "task_count": len(day_groups[ds]),
            }

        # 檢查考前總複習是否受到影響
        sprint_tasks_after = [t for t in reallocated_active if t.get("task_type") == "exam_sprint_review"]
        exam_sprint_affected = False
        exam_sprint_note = "尚未設定考前總複習任務。"
        if sprint_tasks_after:
            if exam_d is not None:
                pushed_sprints = [
                    t for t in sprint_tasks_after
                    if (parse_iso_date(t["scheduled_date"]) or exam_d) > exam_d
                ]
                if pushed_sprints:
                    exam_sprint_affected = True
                    exam_sprint_note = f"警告：原定考前總複習因總工作量超出考前容量而被推擠至 {pushed_sprints[0]['scheduled_date']}（已超過考試日 {format_iso_date(exam_d)}）。"
                else:
                    exam_sprint_note = f"原定考前總複習已完整保留於考前（{sprint_tasks_after[0]['scheduled_date']}）。"
            else:
                exam_sprint_note = f"階段總複習已保留於 {sprint_tasks_after[0]['scheduled_date']}。"

        # 計算差異（順延 / 拆分 / 調整時段 / 新增剩餘或重學 / 保留已完成）
        delayed_tasks_diff: List[Dict[str, Any]] = []
        split_tasks_diff: List[Dict[str, Any]] = []
        time_changed_diff: List[Dict[str, Any]] = []
        seen_split_groups: Set[str] = set()

        for t in reallocated_active:
            tid = t["task_id"]
            if t.get("split_group_id"):
                gid = t["split_group_id"]
                if gid not in seen_split_groups:
                    seen_split_groups.add(gid)
                    grp_parts = [x for x in reallocated_active if x.get("split_group_id") == gid]
                    split_tasks_diff.append({
                        "split_group_id": gid,
                        "base_title": re.sub(r"（第\s*\d+/\d+\s*段）$", "", t["title"]).strip(),
                        "part_count": len(grp_parts),
                        "parts": [
                            {
                                "scheduled_date": p["scheduled_date"],
                                "start_time": p.get("start_time"),
                                "end_time": p.get("end_time"),
                                "estimated_minutes": p["estimated_minutes"],
                            }
                            for p in grp_parts
                        ],
                    })
            if tid in before_by_tid:
                old_t = before_by_tid[tid]
                old_d = old_t.get("scheduled_date", "")
                new_d = t.get("scheduled_date", "")
                old_slot = f"{old_t['start_time']}–{old_t['end_time']}" if (old_t.get("start_time") and old_t.get("end_time")) else ""
                new_slot = f"{t['start_time']}–{t['end_time']}" if (t.get("start_time") and t.get("end_time")) else ""
                if new_d != old_d:
                    delayed_tasks_diff.append({
                        "task_id": tid,
                        "title": t["title"],
                        "from_date": old_d,
                        "to_date": new_d,
                        "from_time": old_slot,
                        "to_time": new_slot,
                        "reason": (t.get("schedule_reasons") or ["依每日回顧均衡重排"])[0],
                    })
                elif old_slot != new_slot:
                    time_changed_diff.append({
                        "task_id": tid,
                        "title": t["title"],
                        "scheduled_date": new_d,
                        "from_time": old_slot,
                        "to_time": new_slot,
                    })

        # 決定三級時間壓力模式：sufficient / tight / insufficient
        shortfall_mins = int(urg_info["shortfall_minutes"])
        total_cap = int(urg_info["total_capacity_minutes"])
        total_need = int(urg_info["total_needed_minutes"])
        load_ratio = (total_need / float(total_cap)) if total_cap > 0 else (9.9 if total_need > 0 else 0.0)
        overflow_tasks = [
            {
                "task_id": t["task_id"],
                "title": t["title"],
                "priority": t["priority"],
                "estimated_minutes": t["estimated_minutes"],
                "scheduled_date": t["scheduled_date"],
            }
            for t in reallocated_active
            if exam_d is not None and (parse_iso_date(t["scheduled_date"]) or exam_d) > exam_d
        ]

        if shortfall_mins > 0 or overflow_cnt > 0 or len(overflow_tasks) > 0 or exam_sprint_affected:
            time_pressure_mode = "insufficient"
        elif load_ratio >= 0.80 or len(split_tasks_diff) > 0 or (urg_info["urgency_level"] in ("high", "critical") and needs_reschedule):
            time_pressure_mode = "tight"
        else:
            time_pressure_mode = "sufficient"

        # 產生時間不足／緊張時的具體優先順序與縮減建議（絕不擅自刪除章節或標記完成）
        sorted_by_imp = sorted(
            reallocated_active,
            key=lambda x: (_PRIORITY_RANK.get(x.get("priority", "medium"), 1), -float(x.get("importance_score", 50.0))),
        )
        top_priority_essentials = [
            {
                "task_id": t["task_id"],
                "title": t["title"],
                "priority": t["priority"],
                "estimated_minutes": t["estimated_minutes"],
                "scheduled_date": t["scheduled_date"],
                "reason": (t.get("schedule_reasons") or ["核心學習範圍"])[0],
            }
            for t in sorted_by_imp[:4]
        ]
        reducible_candidates = [
            t for t in reversed(sorted_by_imp)
            if t.get("task_type") not in ("exam_sprint_review", "mistake_review")
            and t.get("source_origin") not in ("daily_review_relearning", "diagnosis_weakness", "wrong_book")
            and t.get("priority") != "high"
        ]
        reducible_suggestions = [
            {
                "task_id": t["task_id"],
                "title": t["title"],
                "priority": t["priority"],
                "estimated_minutes": t["estimated_minutes"],
                "suggestion": "屬中／低優先度任務，若時間確實不足可由您自行選擇縮短時間或延後處理（系統不會擅自刪除）。",
            }
            for t in reducible_candidates[:4]
        ]
        rem_days = max(1, int(urg_info["remaining_study_days"]))
        suggested_extra_daily = (
            max(15, int(round(shortfall_mins / float(rem_days) / 5.0) * 5))
            if shortfall_mins > 0
            else (15 if time_pressure_mode == "tight" else 0)
        )

        # 彙整進度差異與調整原因說明
        planned_total = sum(it["original_minutes"] for it in cleaned_review_items)
        actual_total = sum(it["actual_minutes"] for it in cleaned_review_items)
        remaining_total = sum(it["remaining_minutes"] for it in cleaned_review_items)
        progress_gap = actual_total - planned_total

        reason_bits: List[str] = [
            f"每日回顧（{rev_str}）：已完成 {completed_count} 筆、部分完成 {partial_count} 筆、尚未開始 {not_started_count} 筆、需重新學習 {relearning_count} 筆"
        ]
        if needs_reschedule:
            reason_bits.append(f"剩餘待補工作量 {remaining_total} 分鐘，已依優先度自 {format_iso_date(reschedule_start_d)} 起重新平衡")
            reason_bits.append(f"時間評估：{TIME_PRESSURE_LABELS[time_pressure_mode]}")
            if shortfall_mins > 0:
                reason_bits.append(f"考前時間缺口約 {shortfall_mins} 分鐘（未擅自刪除任何章節）")
        else:
            reason_bits.append("當日任務均已完成，原後續排程維持不變")
        if extra_mins > 0:
            reason_bits.append(f"使用者暫時調整每日讀書時間 +{extra_mins} 分鐘")
        reason_summary = "；".join(reason_bits) + "。"

        # 更新候選 bundle（尚未儲存！）
        plan["daily_minutes"] = eff_daily_minutes
        plan["user_confirmed_difficulty"] = locked_user_difficulty
        plan["urgency_level"] = urg_info["urgency_level"]
        plan["urgency_summary"] = urg_info["urgency_summary"]
        plan["unscheduled_overflow_count"] = overflow_cnt
        plan["capacity_shortfall_advice"] = urg_info["capacity_shortfall_advice"]
        plan["capacity_warning"] = cap_warning
        working["tasks"] = candidate_tasks

        review_record = build_daily_review_record({
            "review_date": rev_str,
            "status": "preview_pending",
            "items": cleaned_review_items,
            "planned_minutes_total": planned_total,
            "actual_minutes_total": actual_total,
            "remaining_minutes_total": remaining_total,
            "time_pressure_mode": time_pressure_mode,
            "reschedule_decision": "none",
            "summary": reason_summary,
        })

        return {
            "preview_id": new_uuid(),
            "plan_id": plan_id,
            "review_date": rev_str,
            "base_version": int(orig_bundle["plan"].get("version", 1)),
            "needs_reschedule": needs_reschedule,
            "progress_summary": {
                "planned_minutes_total": planned_total,
                "actual_minutes_total": actual_total,
                "remaining_minutes_total": remaining_total,
                "progress_gap_minutes": progress_gap,
                "completed_count": completed_count,
                "partial_count": partial_count,
                "not_started_count": not_started_count,
                "needs_relearning_count": relearning_count,
            },
            "time_pressure_mode": time_pressure_mode,
            "time_pressure_label": TIME_PRESSURE_LABELS[time_pressure_mode],
            "shortfall_minutes": shortfall_mins,
            "total_needed_minutes": total_need,
            "total_capacity_minutes": total_cap,
            "exceeds_user_capacity": exceeds_user_capacity,
            "projected_daily_minutes": projected_daily,
            "exam_sprint_affected": exam_sprint_affected,
            "exam_sprint_note": exam_sprint_note,
            "priority_guidance": {
                "top_priority_essentials": top_priority_essentials,
                "reducible_suggestions": reducible_suggestions,
                "overflow_tasks": overflow_tasks,
                "suggested_extra_daily_minutes": suggested_extra_daily,
                "time_gap_summary": (
                    f"考前時間缺口約 {shortfall_mins} 分鐘（待完成 {total_need} 分 vs 可用容量 {total_cap} 分），"
                    "系統絕不擅自刪除考試範圍或標記完成，請依優先度選擇加時或調整非核心任務。"
                    if time_pressure_mode == "insufficient"
                    else (
                        f"目前時間偏緊（負荷率 {round(load_ratio * 100)}%），已自動拆分或善用空檔；建議可酌增每日 {suggested_extra_daily} 分鐘以保留緩衝。"
                        if time_pressure_mode == "tight"
                        else f"時間充足（待完成 {total_need} 分 vs 可用容量 {total_cap} 分），可順利銜接剩餘任務且不影響考前總複習。"
                    )
                ),
            },
            "before_tasks": before_tasks_snapshot,
            "after_tasks": copy.deepcopy(candidate_tasks),
            "diff": {
                "delayed_tasks": delayed_tasks_diff,
                "split_tasks": split_tasks_diff,
                "time_changed_tasks": time_changed_diff,
                "new_followup_tasks": new_or_updated_followup_tasks,
                "preserved_completed_tasks": [
                    {
                        "task_id": t["task_id"],
                        "title": t["title"],
                        "scheduled_date": t["scheduled_date"],
                        "completed_minutes": t.get("completed_minutes", t["estimated_minutes"]),
                    }
                    for t in completed_tasks
                ],
            },
            "reason_summary": reason_summary,
            "raw_review_items": copy.deepcopy(review_items),
            "extra_daily_minutes": extra_mins,
            "daily_review_record": review_record,
            "candidate_bundle": working,
        }

    def apply_daily_review_preview(
        self,
        plan_id: str,
        preview_payload: Dict[str, Any],
        *,
        decision: str = "accepted",
        user_modifications: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """使用者明確決定「接受新計畫 / 修改後再套用 / 保留原計畫」後才正式寫入儲存庫。

        嚴格資料安全保證：
        - decision == 'kept_original'：絕不寫入磁碟、不更動原計畫任何任務與版本。
        - decision == 'accepted' / 'modified_and_applied'：強制二次檢核既有已完成任務不可消失或變回待辦、
          不重複生成任務、不重疊時段，並以單一版本遞增與 adjustment_history 原子落盤。
        """
        clean_dec = _clean_str(decision)[:40]
        if clean_dec not in ("accepted", "modified_and_applied", "kept_original"):
            raise StudyPlanValidationError(f"無效的排程確認操作：{decision!r}")
        if not isinstance(preview_payload, dict) or preview_payload.get("plan_id") != plan_id:
            raise StudyPlanValidationError("排程預覽資料與目前計畫不一致，請重新提交每日回顧。")

        live_bundle = self.repository.load_plan(plan_id)
        if live_bundle is None:
            raise StudyPlanNotFoundError(f"找不到指定讀書計畫：{plan_id}")

        # 選項 3：保留原計畫（取消）-> 完全不動原計畫與磁碟資料
        if clean_dec == "kept_original":
            return {
                "applied": False,
                "decision": "kept_original",
                "bundle": live_bundle,
                "summary": "已取消套用並完整保留原本讀書計畫，未更動任何任務與排程。",
            }

        # 選項 2：修改後再套用 -> 依據使用者修改重新執行完整驗證與預覽建構
        effective_preview = preview_payload
        if clean_dec == "modified_and_applied":
            mods = user_modifications if isinstance(user_modifications, dict) else {}
            effective_preview = self.preview_daily_review_reschedule(
                plan_id,
                preview_payload.get("raw_review_items") or [],
                review_date=preview_payload.get("review_date"),
                extra_daily_minutes=int(mods.get("extra_daily_minutes", preview_payload.get("extra_daily_minutes", 0))),
                task_overrides=mods.get("task_overrides"),
            )

        candidate = copy.deepcopy(effective_preview["candidate_bundle"])
        cand_plan = candidate["plan"]
        cand_tasks = candidate["tasks"]

        # 嚴格鐵律檢核 1：所有先前已完成任務必須 100% 保留為 completed 且原日期未變
        cand_by_tid = {t["task_id"]: t for t in cand_tasks}
        for orig_t in live_bundle.get("tasks") or []:
            if orig_t.get("status") == "completed":
                after_t = cand_by_tid.get(orig_t["task_id"])
                if after_t is None or after_t.get("status") != "completed":
                    raise StudyPlanValidationError(
                        f"資料安全檢核阻擋：已完成任務「{orig_t['title']}」不可被刪除或改回待辦。"
                    )

        # 嚴格鐵律檢核 2：task_id 與 review_origin_key 不可重複
        seen_tids: Set[str] = set()
        seen_okeys: Set[str] = set()
        for t in cand_tasks:
            if t["task_id"] in seen_tids:
                raise StudyPlanValidationError(f"資料安全檢核阻擋：偵測到重複任務 ID {t['task_id']}")
            seen_tids.add(t["task_id"])
            ok = t.get("review_origin_key")
            if ok:
                if ok in seen_okeys:
                    raise StudyPlanValidationError(f"資料安全檢核阻擋：偵測到重複的每日回顧衍生任務 ({ok})")
                seen_okeys.add(ok)

        # 嚴格鐵律檢核 3：精細時段模式嚴禁時段重疊與排到關閉日
        if cand_plan.get("schedule_mode") == "date_and_time" and cand_plan.get("weekly_time_slots"):
            ov_errs = self._validate_no_time_overlap(cand_tasks, cand_plan["weekly_time_slots"])
            if ov_errs:
                raise StudyPlanValidationError("排程時段驗證未通過：" + "；".join(ov_errs))

        now = utc_now_iso()
        v_before = int(live_bundle["plan"].get("version", 1))
        v_after = v_before + 1
        cand_plan["version"] = v_after
        cand_plan["updated_at"] = now

        # 寫入版本調整紀錄（完整保留既有調整歷程）
        diff = effective_preview.get("diff") or {}
        preserved_completed_cnt = sum(1 for t in cand_tasks if t.get("status") == "completed")
        adj_hist = list(live_bundle.get("adjustment_history") or [])
        adj_hist.append(build_adjustment_record({
            "version_before": v_before,
            "version_after": v_after,
            "trigger": (
                "daily_review_modified_reschedule"
                if clean_dec == "modified_and_applied"
                else ("daily_review_reschedule" if effective_preview.get("needs_reschedule") else "daily_review_completed")
            ),
            "reason": effective_preview.get("reason_summary", "依每日學習回顧更新進度與排程"),
            "moved_tasks": list(diff.get("delayed_tasks") or []),
            "added_tasks": [
                {
                    "task_id": f["task_id"],
                    "title": f["title"],
                    "scheduled_date": next(
                        (t["scheduled_date"] for t in cand_tasks if t["task_id"] == f["task_id"]),
                        effective_preview.get("review_date", ""),
                    ),
                    "reason": f.get("reason", ""),
                }
                for f in (diff.get("new_followup_tasks") or [])
            ],
            "deprioritized_tasks": [],
            "preserved_completed_count": preserved_completed_cnt,
        }))
        candidate["adjustment_history"] = adj_hist

        # 冪等更新每日回顧紀錄（同 review_date 覆寫更新而非重複新增）
        rev_rec = copy.deepcopy(effective_preview["daily_review_record"])
        rev_rec["status"] = "applied" if effective_preview.get("needs_reschedule") else "completed_no_replan"
        rev_rec["reschedule_decision"] = clean_dec if effective_preview.get("needs_reschedule") else "none"
        rev_rec["applied_version"] = v_after
        rev_rec["updated_at"] = now

        existing_reviews = [
            r for r in (live_bundle.get("daily_reviews") or [])
            if r.get("review_date") != rev_rec["review_date"]
        ]
        existing_reviews.append(rev_rec)
        candidate["daily_reviews"] = existing_reviews

        saved = self.repository.save_plan(candidate)
        return {
            "applied": True,
            "decision": clean_dec,
            "version_before": v_before,
            "version_after": v_after,
            "bundle": saved,
            "preview": effective_preview,
            "summary": (
                f"已確認並套用新讀書計畫（v{v_before} → v{v_after}；"
                f"保留已完成 {preserved_completed_cnt} 筆；"
                f"{effective_preview['time_pressure_label']}）。"
            ),
        }
