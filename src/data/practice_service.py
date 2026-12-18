# src/data/practice_service.py
"""個人化練習後端服務層（Sprint 1 — Step 1）

職責範圍：
1. 唯讀整合既有 ExamService、QuestionService（及選配 ai_analysis_cache.json 考點標籤），
   不修改任何既有考卷、題目或分析檔案結構。
2. 支援以複合鍵 (exam_id, question_id) 精準查詢單題，以及依科目、考卷、題型、考點篩選題庫。
3. 管理獨立答案鍵 question_answers.json：
   - 預設 is_verified=False（使用者手動填寫預設未確認）。
   - 僅 is_verified=True 的答案可用於自動判分；未確認答案絕不可充當標準答案。
4. 誠實且嚴格的判分規則（零雲端 AI 呼叫、絕不假裝 AI 批改）：
   - 單選題（選擇題）且有已確認標準答案：自動判分（auto_graded）。
   - 是非題且有已確認標準答案且可可靠正規化為真／假：自動判分（auto_graded）。
   - 無已確認答案之單選題、全部計算題及其他題型：使用者自評（self_eval）；
     未提供自評者維持 unassessed（is_correct=None），絕不當成答對或答錯。
5. 獨立持久化每次作答紀錄至 practice_records.json，並於答錯／錯題重練時安全連動 WrongQuestionService。
6. 自動判分與使用者自評統計嚴格分開計算，未評估題目不計入正確率分母。
"""

import copy
import json
import logging
import os
import random
import re
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import (
    PRACTICE_RECORDS_FILE,
    QUESTION_ANSWERS_FILE,
)
from src.data.ai_analysis_service import AI_ANALYSIS_STORAGE_FILE
from src.data.ai_grading_service import AIGradingService
from src.data.ai_practice_models import (
    find_forbidden_persistence_keys,
    validate_ai_grading_result,
)
from src.data.ai_practice_repository import (
    BaseAIPracticeRepository,
    JsonAIPracticeRepository,
)
from src.data.exam_service import ExamService
from src.data.question_service import QuestionService
from src.data.wrong_question_service import (
    STORAGE_SCHEMA_VERSION,
    VALID_QUESTION_SOURCES,
    WrongQuestionService,
    atomic_write_json,
    load_json_document_safe,
    make_question_ref,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

VALID_PRACTICE_MODES = ("ai_practice", "exam_practice", "wrong_retry")
VALID_GRADING_MODES = ("auto_graded", "ai_graded", "needs_review", "self_eval", "unassessed")
VALID_ANSWER_SOURCES = ("user_manual", "teacher_key", "official_key", "textbook_verified")
VALID_RECORD_STATUSES = ("graded", "needs_review")
_AI_SET_EXAM_PREFIX = "ai_set_"

_MCQ_OPTION_RE = re.compile(r"^\s*\(?\s*([A-Za-z])\s*[\).、:]?(?:\s+.*)?$")
_TRUE_TOKENS = frozenset({"true", "t", "o", "yes", "y", "1", "是", "對", "正確", "○"})
_FALSE_TOKENS = frozenset({"false", "f", "x", "no", "n", "0", "否", "錯", "錯誤", "×"})


class PracticeServiceError(Exception):
    """PracticeService 基底例外"""


class PracticeValidationError(PracticeServiceError):
    """練習參數、答案鍵或評分狀態驗證失敗"""


class PracticeNotFoundError(PracticeServiceError):
    """找不到指定題目、答案鍵或練習紀錄"""


def _default_answers_doc() -> Dict[str, Any]:
    return {
        "schema_version": STORAGE_SCHEMA_VERSION,
        "updated_at": utc_now_iso(),
        "answers": {},
    }


def _is_valid_answers_doc(doc: Dict[str, Any]) -> bool:
    return isinstance(doc.get("answers"), dict)


def _default_records_doc() -> Dict[str, Any]:
    return {
        "schema_version": STORAGE_SCHEMA_VERSION,
        "updated_at": utc_now_iso(),
        "records": [],
    }


def _is_valid_records_doc(doc: Dict[str, Any]) -> bool:
    return isinstance(doc.get("records"), list)


def normalize_mcq_answer(raw_answer: Any) -> Optional[str]:
    """將單選題作答或標準答案正規化為小寫單一選項字母（例如 'B', 'b)', '(B)', 'b) -2.0' -> 'b'）"""
    if raw_answer is None:
        return None
    text = str(raw_answer).strip()
    if not text:
        return None
    m = _MCQ_OPTION_RE.match(text)
    if not m:
        return None
    return m.group(1).lower()


def normalize_tf_answer(raw_answer: Any) -> Optional[str]:
    """將是非題作答正規化為 'true' 或 'false'；無法明確對應時回傳 None"""
    if raw_answer is None:
        return None
    text = str(raw_answer).strip().lower()
    if not text:
        return None
    if text in _TRUE_TOKENS:
        return "true"
    if text in _FALSE_TOKENS:
        return "false"
    return None


def _compute_bucket_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    correct = sum(1 for r in records if r.get("is_correct") is True)
    wrong = sum(1 for r in records if r.get("is_correct") is False)
    accuracy = round((correct / total) * 100.0, 2) if total > 0 else None
    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "accuracy_rate": accuracy,
    }


def _is_needs_review_record(rec: Dict[str, Any]) -> bool:
    return (
        rec.get("status") == "needs_review"
        or rec.get("grading_mode") == "needs_review"
        or rec.get("evaluation_status") == "needs_review"
    )


def _is_completed_graded_record(rec: Dict[str, Any]) -> bool:
    """嚴格判定該紀錄是否屬於已完成批改且具有明確對錯（排除 needs_review 與 unassessed）"""
    if _is_needs_review_record(rec):
        return False
    if rec.get("grading_mode") == "unassessed":
        return False
    if rec.get("counts_toward_accuracy") is False:
        return False
    return isinstance(rec.get("is_correct"), bool)


def _compute_source_overview(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    completed = [r for r in records if _is_completed_graded_record(r)]
    needs_review = [r for r in records if _is_needs_review_record(r)]
    unassessed = [
        r for r in records
        if (not _is_needs_review_record(r)) and (not _is_completed_graded_record(r))
    ]
    correct_cnt = sum(1 for r in completed if r.get("is_correct") is True)
    wrong_cnt = sum(1 for r in completed if r.get("is_correct") is False)
    acc = round((correct_cnt / len(completed)) * 100.0, 2) if completed else None
    return {
        "total_attempts": len(records),
        "completed_graded_count": len(completed),
        "needs_review_count": len(needs_review),
        "unassessed_count": len(unassessed),
        "correct_count": correct_cnt,
        "wrong_count": wrong_cnt,
        "accuracy_rate": acc,
    }


class PracticeService:
    """個人化練習與答案鍵管理核心服務（唯讀整合既有題庫，支援無雲端 AI 額度完整運作）"""

    def __init__(
        self,
        *,
        answers_file: Optional[str] = None,
        records_file: Optional[str] = None,
        wrong_question_service: Optional[WrongQuestionService] = None,
        exams_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        questions_loader: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        ai_cache_file: Optional[str] = None,
        ai_practice_repository: Optional[BaseAIPracticeRepository] = None,
        ai_grading_service: Optional[AIGradingService] = None,
        workspace_service: Optional[Any] = None,
        taxonomy_service: Optional[Any] = None,
    ) -> None:
        self.answers_file = os.path.abspath(answers_file or QUESTION_ANSWERS_FILE)
        self.records_file = os.path.abspath(records_file or PRACTICE_RECORDS_FILE)
        self._wrong_service = (
            wrong_question_service if wrong_question_service is not None else WrongQuestionService()
        )
        self._exams_loader = exams_loader if exams_loader is not None else ExamService.get_all_exams
        self._questions_loader = (
            questions_loader
            if questions_loader is not None
            else QuestionService.get_questions_by_exam_id
        )
        self._ai_cache_file = (
            os.path.abspath(ai_cache_file) if ai_cache_file is not None else AI_ANALYSIS_STORAGE_FILE
        )
        self._ai_practice_repo: Optional[BaseAIPracticeRepository] = ai_practice_repository
        self._taxonomy_service = taxonomy_service
        self._ai_grading_service: Optional[AIGradingService] = ai_grading_service
        self._workspace_service = workspace_service
        self._answers_lock = threading.RLock()
        self._records_lock = threading.RLock()
        self._submission_locks_guard = threading.Lock()
        self._submission_locks: Dict[str, threading.Lock] = {}
        self.last_corrupt_backups: Dict[str, Optional[str]] = {
            "answers": None,
            "records": None,
        }

    @property
    def wrong_question_service(self) -> WrongQuestionService:
        return self._wrong_service

    def _get_ai_practice_repository(self) -> BaseAIPracticeRepository:
        if self._ai_practice_repo is None:
            self._ai_practice_repo = JsonAIPracticeRepository()
        return self._ai_practice_repo

    def _get_ai_grading_service(self) -> AIGradingService:
        if self._ai_grading_service is None:
            self._ai_grading_service = AIGradingService()
        return self._ai_grading_service

    def _get_submission_lock(self, submission_key: str) -> threading.Lock:
        with self._submission_locks_guard:
            lock = self._submission_locks.get(submission_key)
            if lock is None:
                lock = threading.Lock()
                self._submission_locks[submission_key] = lock
            return lock

    # ==================== 內部安全讀寫 ====================

    def _load_answers_doc(self) -> Dict[str, Any]:
        doc, bkp = load_json_document_safe(
            self.answers_file,
            default_factory=_default_answers_doc,
            validator=_is_valid_answers_doc,
        )
        if bkp:
            self.last_corrupt_backups["answers"] = bkp
        return doc

    def _save_answers_doc(self, doc: Dict[str, Any]) -> None:
        doc["schema_version"] = STORAGE_SCHEMA_VERSION
        doc["updated_at"] = utc_now_iso()
        atomic_write_json(self.answers_file, doc)

    def _load_records_doc(self) -> Dict[str, Any]:
        doc, bkp = load_json_document_safe(
            self.records_file,
            default_factory=_default_records_doc,
            validator=_is_valid_records_doc,
        )
        if bkp:
            self.last_corrupt_backups["records"] = bkp
        return doc

    def _save_records_doc(self, doc: Dict[str, Any]) -> None:
        doc["schema_version"] = STORAGE_SCHEMA_VERSION
        doc["updated_at"] = utc_now_iso()
        atomic_write_json(self.records_file, doc)

    # ==================== 唯讀考點輔助對照（不依賴、不阻塞） ====================

    def _load_topic_lookup_for_exam(self, exam_meta: Dict[str, Any], q_count: int) -> Dict[str, Dict[str, Any]]:
        """唯讀嘗試自 ai_analysis_cache.json 取得各題考點（失敗或無快取時回傳空字典，不影響練習）"""
        if not self._ai_cache_file or not os.path.exists(self._ai_cache_file):
            return {}
        try:
            with open(self._ai_cache_file, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            return {}
        if not isinstance(cache, dict):
            return {}

        subj = str(exam_meta.get("subject") or "").strip()
        teacher = str(exam_meta.get("teacher") or "").strip()
        year = str(exam_meta.get("year") or "").strip()
        exam_type = str(exam_meta.get("exam_type") or "").strip()

        candidate_keys = [
            f"{subj}_{teacher}_{year}_{exam_type}_{q_count}_v3",
            f"{subj}_{teacher}_全部學年度_全部考試類型_{q_count}_v3",
            f"{subj}_{teacher}_{year}_{exam_type}_{q_count}_v2",
            f"{subj}_{teacher}_{year}_{exam_type}_{q_count}",
        ]
        matched_entry = None
        for key in candidate_keys:
            if key in cache and isinstance(cache[key], dict):
                matched_entry = cache[key]
                break

        if matched_entry is None:
            return {}

        lookup: Dict[str, Dict[str, Any]] = {}
        for cq in matched_entry.get("classified_questions") or []:
            if not isinstance(cq, dict):
                continue
            disp = str(cq.get("display_number") or "").strip()
            if disp:
                lookup[disp] = {
                    "primary_topic": str(cq.get("primary_topic") or "").strip(),
                    "secondary_topics": list(cq.get("secondary_topics") or []),
                }
        return lookup

    # ==================== 答案鍵管理（question_answers.json） ====================

    def set_answer_key(
        self,
        exam_id: str,
        question_id: str,
        correct_answer: str,
        *,
        explanation: str = "",
        answer_source: str = "user_manual",
        is_verified: bool = False,
    ) -> Dict[str, Any]:
        """新增或修改單題答案鍵：

        - 以 exam_id + question_id 為唯一識別。
        - 使用者自行填寫預設 is_verified=False；僅當明確傳入 bool 型別 is_verified=True 時才標記為已確認。
        - 未確認答案絕不會被用於自動判分。
        """
        try:
            q_ref = make_question_ref(exam_id, question_id)
        except ValueError as exc:
            raise PracticeValidationError(str(exc)) from exc

        if not isinstance(is_verified, bool):
            raise PracticeValidationError(f"is_verified 必須為布林值 (bool)：{is_verified!r}")

        clean_answer = str(correct_answer or "").strip()
        if not clean_answer:
            raise PracticeValidationError("correct_answer 不得為空")

        clean_source = str(answer_source or "user_manual").strip() or "user_manual"
        if clean_source not in VALID_ANSWER_SOURCES:
            raise PracticeValidationError(
                f"無效的 answer_source：{answer_source!r}（僅允許 {', '.join(VALID_ANSWER_SOURCES)}）"
            )

        clean_explanation = str(explanation or "").strip()
        eid = exam_id.strip()
        qid = question_id.strip()

        with self._answers_lock:
            doc = self._load_answers_doc()
            answers_map: Dict[str, Dict[str, Any]] = doc["answers"]
            now = utc_now_iso()
            existing = answers_map.get(q_ref)

            entry = {
                "question_ref": q_ref,
                "exam_id": eid,
                "question_id": qid,
                "correct_answer": clean_answer,
                "explanation": clean_explanation,
                "answer_source": clean_source,
                "is_verified": is_verified,
                "created_at": existing.get("created_at", now) if existing else now,
                "updated_at": now,
            }
            answers_map[q_ref] = entry
            self._save_answers_doc(doc)
            return copy.deepcopy(entry)

    def verify_answer_key(
        self,
        exam_id: str,
        question_id: str,
        *,
        verified: bool = True,
    ) -> Dict[str, Any]:
        """明確確認或取消確認既有答案鍵"""
        if not isinstance(verified, bool):
            raise PracticeValidationError(f"verified 必須為布林值 (bool)：{verified!r}")
        try:
            q_ref = make_question_ref(exam_id, question_id)
        except ValueError as exc:
            raise PracticeValidationError(str(exc)) from exc

        with self._answers_lock:
            doc = self._load_answers_doc()
            existing = doc["answers"].get(q_ref)
            if existing is None:
                raise PracticeNotFoundError(f"找不到指定答案鍵：{q_ref}")
            updated = copy.deepcopy(existing)
            updated["is_verified"] = verified
            updated["updated_at"] = utc_now_iso()
            doc["answers"][q_ref] = updated
            self._save_answers_doc(doc)
            return copy.deepcopy(updated)

    def get_answer_key(self, exam_id: str, question_id: str) -> Optional[Dict[str, Any]]:
        """依 exam_id + question_id 查詢答案鍵"""
        try:
            q_ref = make_question_ref(exam_id, question_id)
        except ValueError:
            return None
        with self._answers_lock:
            doc = self._load_answers_doc()
            entry = doc["answers"].get(q_ref)
            return copy.deepcopy(entry) if entry is not None else None

    def list_answer_keys(
        self,
        *,
        exam_id: Optional[str] = None,
        verified_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出答案鍵清單（可依 exam_id 與已確認狀態篩選）"""
        clean_eid = str(exam_id or "").strip()
        with self._answers_lock:
            doc = self._load_answers_doc()
            results: List[Dict[str, Any]] = []
            for entry in doc["answers"].values():
                if clean_eid and entry.get("exam_id") != clean_eid:
                    continue
                if verified_only and entry.get("is_verified") is not True:
                    continue
                results.append(copy.deepcopy(entry))
            results.sort(key=lambda x: str(x.get("question_ref", "")))
            return results

    def delete_answer_key(self, exam_id: str, question_id: str) -> Dict[str, Any]:
        """刪除指定答案鍵"""
        try:
            q_ref = make_question_ref(exam_id, question_id)
        except ValueError as exc:
            raise PracticeValidationError(str(exc)) from exc

        with self._answers_lock:
            doc = self._load_answers_doc()
            if q_ref not in doc["answers"]:
                raise PracticeNotFoundError(f"找不到欲刪除之答案鍵：{q_ref}")
            doc["answers"].pop(q_ref)
            self._save_answers_doc(doc)
            return {"deleted": True, "question_ref": q_ref}

    # ==================== 唯讀題庫整合與查詢 ====================

    @staticmethod
    def can_auto_grade(
        question: Dict[str, Any],
        answer_key: Optional[Dict[str, Any]],
    ) -> Tuple[bool, str]:
        """嚴格判斷此題目前是否可進行可靠自動判分：

        1. 必須存在答案鍵且 is_verified 嚴格為 True（未確認答案絕不可自動判分）。
        2. 單選題（選擇題）：需可正規化出明確選項字母。
        3. 是非題：需可正規化出明確真／假值。
        4. 計算題、問答題、填充題及其他題型：第一版一律採使用者自評，絕不假裝自動批改。
        """
        q_type = str((question or {}).get("question_type") or "").strip()
        if q_type == "計算題":
            return False, "計算題採使用者自評（不進行自動判分）"

        if not answer_key or not isinstance(answer_key, dict):
            return False, "尚未建立標準答案鍵，採使用者自評"

        if answer_key.get("is_verified") is not True:
            return False, "答案鍵尚未確認（is_verified=False），不可自動判分，採使用者自評"

        std_raw = answer_key.get("correct_answer")
        if q_type == "選擇題":
            if normalize_mcq_answer(std_raw) is not None:
                return True, "單選題已具備已確認標準答案，可自動判分"
            return False, "已確認標準答案格式無法對應單選選項字母，改採使用者自評"

        if q_type == "是非題":
            if normalize_tf_answer(std_raw) is not None:
                return True, "是非題已具備已確認標準答案，可自動判分"
            return False, "已確認標準答案格式無法對應是非值，改採使用者自評"

        return False, f"題型「{q_type or '未知'}」第一版採使用者自評以確保判分可靠性"

    def _enrich_question(
        self,
        raw_q: Dict[str, Any],
        exam_meta: Dict[str, Any],
        topic_lookup: Dict[str, Dict[str, Any]],
        answers_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        eid = str(exam_meta.get("id") or "").strip()
        qid = str(raw_q.get("id") or "").strip()
        q_ref = make_question_ref(eid, qid)
        disp = str(raw_q.get("display_number") or "").strip()
        topic_info = topic_lookup.get(disp, {})
        ans_key = answers_map.get(q_ref)
        auto_ok, auto_reason = self.can_auto_grade(raw_q, ans_key)

        if ans_key is None:
            answer_status = "none"
        elif ans_key.get("is_verified") is True:
            answer_status = "verified"
        else:
            answer_status = "unverified"

        enriched = copy.deepcopy(raw_q)
        enriched.update({
            "exam_id": eid,
            "question_id": qid,
            "question_ref": q_ref,
            "subject": str(exam_meta.get("subject") or "").strip(),
            "teacher": str(exam_meta.get("teacher") or "").strip(),
            "year": str(exam_meta.get("year") or "").strip(),
            "exam_type": str(exam_meta.get("exam_type") or "").strip(),
            "exam_filename": str(exam_meta.get("filename") or "").strip(),
            "primary_topic": topic_info.get("primary_topic", ""),
            "secondary_topics": list(topic_info.get("secondary_topics") or []),
            "answer_status": answer_status,
            "has_verified_answer": answer_status == "verified",
            "can_auto_grade": auto_ok,
            "grading_policy_note": auto_reason,
            "using_snapshot": False,
            "source_available": True,
        })
        return enriched

    def _build_question_from_wrong_snapshot(
        self,
        wrong_item: Dict[str, Any],
        answers_map: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """原始考卷或題目不存在時，以錯題保存之快照重建可檢視／可重練題目物件"""
        snap = wrong_item.get("snapshot") or {}
        eid = str(wrong_item.get("exam_id") or "").strip()
        qid = str(wrong_item.get("question_id") or "").strip()
        q_ref = str(wrong_item.get("question_ref") or make_question_ref(eid, qid))
        ans_key = answers_map.get(q_ref)

        base_q = {
            "id": qid,
            "question_id": qid,
            "ai_question_id": qid if eid.startswith(_AI_SET_EXAM_PREFIX) else None,
            "set_id": (
                wrong_item.get("ai_set_id")
                or (eid[len(_AI_SET_EXAM_PREFIX):] if eid.startswith(_AI_SET_EXAM_PREFIX) else None)
            ),
            "exam_id": eid,
            "question_ref": q_ref,
            "question_source": wrong_item.get("question_source") or "past_exam",
            "workspace_id": wrong_item.get("workspace_id"),
            "subject": str(wrong_item.get("subject") or "").strip(),
            "teacher": "",
            "year": "",
            "exam_type": "",
            "exam_filename": str(wrong_item.get("exam_filename") or "").strip(),
            "primary_topic": str(wrong_item.get("topic") or "").strip(),
            "secondary_topics": [],
            "stem": snap.get("stem", ""),
            "options": list(snap.get("options") or []),
            "question_type": snap.get("question_type", "其他／待確認"),
            "difficulty": snap.get("difficulty", ""),
            "number": snap.get("number", ""),
            "display_number": snap.get("display_number", ""),
            "page": snap.get("page"),
            "section": snap.get("section", ""),
            "score": snap.get("score", ""),
            "sub_questions": copy.deepcopy(snap.get("sub_questions") or []),
            "tables": copy.deepcopy(snap.get("tables") or []),
            "formulas": copy.deepcopy(snap.get("formulas") or []),
            "correct_answer": snap.get("correct_answer") or wrong_item.get("correct_answer", ""),
            "explanation": snap.get("explanation") or wrong_item.get("ai_explanation", ""),
            "solution_steps": copy.deepcopy(snap.get("solution_steps") or wrong_item.get("solution_steps") or []),
            "grading_rubric": copy.deepcopy(snap.get("grading_rubric")) if isinstance(snap.get("grading_rubric"), dict) else None,
            "concepts": list(snap.get("concepts") or wrong_item.get("concepts") or []),
            "material_citations": copy.deepcopy(snap.get("material_citations") or wrong_item.get("material_sources") or []),
            "generation_version": snap.get("generation_version") or wrong_item.get("question_version"),
            "style_profile_id": snap.get("style_profile_id") or wrong_item.get("teacher_style_id"),
            "style_profile_version": snap.get("style_profile_version") or wrong_item.get("teacher_style_version"),
            "answer_format": snap.get("answer_format"),
            "numeric_tolerance": snap.get("numeric_tolerance"),
            "validation_status": snap.get("validation_status") or "verified",
        }
        auto_ok, auto_reason = self.can_auto_grade(base_q, ans_key)
        if ans_key is None:
            answer_status = "none"
        elif ans_key.get("is_verified") is True:
            answer_status = "verified"
        else:
            answer_status = "unverified"

        base_q.update({
            "answer_status": answer_status,
            "has_verified_answer": answer_status == "verified",
            "can_auto_grade": auto_ok,
            "grading_policy_note": auto_reason,
            "using_snapshot": True,
            "source_available": False,
        })
        return base_q

    def list_available_exams(self) -> List[Dict[str, Any]]:
        """列出所有已有切割題目的考卷摘要（含題數與已確認答案數）"""
        exams = self._exams_loader() or []
        with self._answers_lock:
            answers_map = self._load_answers_doc()["answers"]

        available: List[Dict[str, Any]] = []
        for exam in exams:
            eid = str(exam.get("id") or "").strip()
            if not eid:
                continue
            qs = self._questions_loader(eid) or []
            if not qs:
                continue
            verified_cnt = 0
            for q in qs:
                qid = str(q.get("id") or "").strip()
                if not qid:
                    continue
                ref = make_question_ref(eid, qid)
                ans = answers_map.get(ref)
                if ans and ans.get("is_verified") is True:
                    verified_cnt += 1
            item = copy.deepcopy(exam)
            item["question_count"] = len(qs)
            item["verified_answer_count"] = verified_cnt
            available.append(item)
        return available

    def list_available_subjects(self) -> List[str]:
        """列出題庫中具備已切割題目的全部科目清單"""
        subjects = {
            str(e.get("subject") or "").strip()
            for e in self.list_available_exams()
            if str(e.get("subject") or "").strip()
        }
        return sorted(subjects)

    def list_questions(
        self,
        *,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        exam_id: Optional[str] = None,
        question_type: Optional[str] = None,
        topic: Optional[str] = None,
        verified_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """唯讀跨考卷查詢題庫，支援依科目／subject_id、Workspace、考卷、題型、考點與已確認答案篩選"""
        from src.data.taxonomy_resolver import TaxonomyResolver

        clean_subject = str(subject or "").strip()
        clean_sid = str(subject_id or "").strip() or None
        clean_ws = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else None
        clean_eid = str(exam_id or "").strip()
        clean_qtype = str(question_type or "").strip()
        clean_topic = str(topic or "").strip()

        allowed_exam_ids: Optional[set] = None
        if clean_ws is not None:
            if self._workspace_service is not None and hasattr(self._workspace_service, "resolve_allowed_exam_ids"):
                allowed_exam_ids = set(self._workspace_service.resolve_allowed_exam_ids(clean_ws) or [])
            else:
                allowed_exam_ids = set()

        resolver = TaxonomyResolver(self._taxonomy_service)
        exams = self._exams_loader() or []
        with self._answers_lock:
            answers_map = copy.deepcopy(self._load_answers_doc()["answers"])

        results: List[Dict[str, Any]] = []
        for exam in exams:
            eid = str(exam.get("id") or "").strip()
            if not eid:
                continue
            if allowed_exam_ids is not None and eid not in allowed_exam_ids:
                continue
            if clean_eid and eid != clean_eid:
                continue
            e_subj = str(exam.get("subject") or "").strip()
            e_tax = exam.get("taxonomy") if isinstance(exam.get("taxonomy"), dict) else {}
            e_sid = e_tax.get("subject_id") or exam.get("subject_id")
            if clean_sid or clean_subject:
                if self._taxonomy_service is not None or clean_sid is not None or e_sid is not None:
                    if not resolver.is_subject_match(
                        subject_a=clean_subject,
                        subject_b=e_subj,
                        subject_id_a=clean_sid,
                        subject_id_b=e_sid,
                        workspace_id=clean_ws,
                        allow_legacy_seq_compat=False,
                    ):
                        continue
                elif e_subj != clean_subject:
                    continue

            raw_qs = self._questions_loader(eid) or []
            if not raw_qs:
                continue
            topic_lookup = self._load_topic_lookup_for_exam(exam, len(raw_qs))

            for raw_q in raw_qs:
                qid = str(raw_q.get("id") or "").strip()
                if not qid:
                    continue
                enriched = self._enrich_question(raw_q, exam, topic_lookup, answers_map)
                if clean_qtype and enriched.get("question_type", "").strip() != clean_qtype:
                    continue
                if clean_topic:
                    t_pool = " ".join(
                        [enriched.get("primary_topic", "")] + list(enriched.get("secondary_topics") or [])
                    ).lower()
                    if clean_topic.lower() not in t_pool:
                        continue
                if verified_only and not enriched.get("has_verified_answer"):
                    continue
                results.append(enriched)

        return results

    def get_question(self, exam_id: str, question_id: str) -> Optional[Dict[str, Any]]:
        """以複合鍵 (exam_id, question_id) 查詢單一原始題目（找不到回傳 None）"""
        eid = str(exam_id or "").strip()
        qid = str(question_id or "").strip()
        if not eid or not qid:
            return None

        exams = self._exams_loader() or []
        exam_meta = next((e for e in exams if str(e.get("id") or "").strip() == eid), None)
        if exam_meta is None:
            return None

        raw_qs = self._questions_loader(eid) or []
        target = next((q for q in raw_qs if str(q.get("id") or "").strip() == qid), None)
        if target is None:
            return None

        topic_lookup = self._load_topic_lookup_for_exam(exam_meta, len(raw_qs))
        with self._answers_lock:
            answers_map = copy.deepcopy(self._load_answers_doc()["answers"])
        return self._enrich_question(target, exam_meta, topic_lookup, answers_map)

    def list_ai_practice_sets(
        self,
        *,
        subject: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出可供練習之 AI 生成題組（嚴格執行 Workspace 隔離，空 Workspace 絕不回退全域）"""
        repo = self._get_ai_practice_repository()
        return repo.list_index_entries(
            include_deleted=False,
            subject=subject,
            workspace_id=workspace_id,
            global_only=global_only,
        )

    def get_ai_question(
        self,
        ai_set_id: str,
        ai_question_id: str,
        *,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """自 AIPracticeRepository 精準讀取單一 AI 生成題目，並強制檢核 Workspace 歸屬"""
        sid = str(ai_set_id or "").strip()
        qid = str(ai_question_id or "").strip()
        if not sid or not qid:
            return None
        q_ref = f"{_AI_SET_EXAM_PREFIX}{sid}::{qid}"
        repo = self._get_ai_practice_repository()
        q = repo.get_question_by_ref(q_ref)
        if q is None:
            return None

        q_ws = q.get("workspace_id")
        if global_only and q_ws is not None:
            return None
        if workspace_id is not None:
            clean_ws = str(workspace_id).strip()
            if clean_ws and q_ws != clean_ws:
                return None

        enriched = copy.deepcopy(q)
        enriched["exam_id"] = f"{_AI_SET_EXAM_PREFIX}{sid}"
        enriched["question_id"] = qid
        enriched["question_source"] = "ai_generated"
        enriched["using_snapshot"] = False
        enriched["source_available"] = True
        return enriched

    def resolve_question_for_display(
        self,
        exam_id: str,
        question_id: str,
    ) -> Optional[Dict[str, Any]]:
        """優先讀取原始題庫或 AI 生成題組；若原題已被刪除，自動改用錯題本保存之快照"""
        eid = str(exam_id or "").strip()
        qid = str(question_id or "").strip()
        if eid.startswith(_AI_SET_EXAM_PREFIX):
            sid = eid[len(_AI_SET_EXAM_PREFIX):]
            if self._ai_practice_repo is not None:
                live_ai = self.get_ai_question(sid, qid)
                if live_ai is not None:
                    return live_ai
        else:
            live = self.get_question(eid, qid)
            if live is not None:
                return live

        wrong_item = self._wrong_service.get_wrong_question(eid, qid)
        if wrong_item is None:
            return None
        with self._answers_lock:
            answers_map = copy.deepcopy(self._load_answers_doc()["answers"])
        return self._build_question_from_wrong_snapshot(wrong_item, answers_map)

    def draw_practice_questions(
        self,
        *,
        mode: str = "exam_practice",
        subject: Optional[str] = None,
        exam_id: Optional[str] = None,
        ai_set_id: Optional[str] = None,
        question_type: Optional[str] = None,
        topic: Optional[str] = None,
        count: Optional[int] = None,
        shuffle: bool = False,
        wrong_statuses: Optional[Tuple[str, ...]] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        question_source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """依練習模式抽出練習題清單：

        - mode='ai_practice'：自 AI 生成題組抽題（嚴格執行 Workspace 隔離，空 Workspace 絕不回退全域）。
        - mode='exam_practice'：自既有原始考古題題庫抽題（完整保留既有行為）。
        - mode='wrong_retry'：自錯題本抽題（支援 AI 錯題與考古題錯題，並支援 Workspace 與來源隔離）。
        """
        mode_clean = str(mode or "exam_practice").strip()
        if mode_clean not in VALID_PRACTICE_MODES:
            raise PracticeValidationError(f"無效的練習模式：{mode!r}")
        if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 1):
            raise PracticeValidationError(f"count 必須為 >= 1 的整數或 None：{count!r}")

        clean_ws = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else None
        clean_qtype = str(question_type or "").strip()
        clean_topic = str(topic or "").strip()

        if mode_clean == "ai_practice":
            repo = self._get_ai_practice_repository()
            pool: List[Dict[str, Any]] = []
            if ai_set_id and str(ai_set_id).strip():
                bundle = repo.load_set(str(ai_set_id).strip())
                if bundle is not None and bundle["set_meta"].get("status") != "deleted":
                    set_ws = bundle["set_meta"].get("workspace_id")
                    if global_only and set_ws is not None:
                        bundle = None
                    elif clean_ws is not None and set_ws != clean_ws:
                        bundle = None
                raw_ai_qs = list(bundle.get("questions") or []) if bundle is not None else []
            else:
                raw_ai_qs = repo.list_existing_questions(
                    subject=subject,
                    workspace_id=clean_ws,
                    global_only=global_only,
                )

            for q in raw_ai_qs:
                if clean_qtype and str(q.get("question_type") or "").strip() != clean_qtype:
                    continue
                if clean_topic:
                    c_pool = " ".join(str(c) for c in (q.get("concepts") or [])).lower()
                    if clean_topic.lower() not in c_pool:
                        continue
                item = copy.deepcopy(q)
                item["exam_id"] = f"{_AI_SET_EXAM_PREFIX}{item['set_id']}"
                item["question_id"] = item["ai_question_id"]
                item["question_source"] = "ai_generated"
                pool.append(item)

        elif mode_clean == "exam_practice":
            pool = self.list_questions(
                subject=subject,
                workspace_id=clean_ws,
                exam_id=exam_id,
                question_type=question_type,
                topic=topic,
            )
        else:
            target_statuses = wrong_statuses if wrong_statuses is not None else ("待複習", "複習中")
            wrong_items = self._wrong_service.list_wrong_questions(
                subject=subject,
                statuses=target_statuses,
                question_type=question_type,
                exam_id=exam_id,
                topic=topic,
                question_source=question_source,
                workspace_id=clean_ws,
                global_only=global_only,
            )
            with self._answers_lock:
                answers_map = copy.deepcopy(self._load_answers_doc()["answers"])
            pool = []
            for wi in wrong_items:
                resolved_q = self.resolve_question_for_display(wi["exam_id"], wi["question_id"])
                q_obj = (
                    resolved_q
                    if resolved_q is not None
                    else self._build_question_from_wrong_snapshot(wi, answers_map)
                )
                q_obj["wrong_record"] = copy.deepcopy(wi)
                pool.append(q_obj)

        if shuffle and len(pool) > 1:
            random.shuffle(pool)
        if count is not None:
            pool = pool[:count]
        return pool

    # ==================== 作答判分、自評與持久化 ====================

    def submit_answer(
        self,
        exam_id: str,
        question_id: str,
        user_answer: str,
        *,
        practice_mode: str = "exam_practice",
        self_eval_is_correct: Optional[bool] = None,
        mistake_reason: str = "",
        notes: str = "",
        auto_add_to_wrong_book: bool = True,
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
        concept_ids: Optional[List[str]] = None,
        taxonomy: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """提交單題作答、依嚴格規則判分或記錄自評、持久化練習紀錄並視結果連動錯題本

        規則：
        - 若符合自動判分條件（單選／是非題＋已確認答案鍵）：一律執行 auto_graded，不採未確認答案。
        - 若不可自動判分（無已確認答案之單選題、計算題等）：
          - 有提供 bool 型別 self_eval_is_correct：記為 self_eval。
          - 未提供（None）：記為 unassessed（is_correct=None），絕不當成答對或答錯，亦不自動加入錯題本。
        """
        mode_clean = str(practice_mode or "exam_practice").strip()
        if mode_clean not in VALID_PRACTICE_MODES:
            raise PracticeValidationError(f"無效的 practice_mode：{practice_mode!r}")
        if self_eval_is_correct is not None and not isinstance(self_eval_is_correct, bool):
            raise PracticeValidationError(
                f"self_eval_is_correct 必須為 bool 或 None：{self_eval_is_correct!r}"
            )

        try:
            q_ref = make_question_ref(exam_id, question_id)
        except ValueError as exc:
            raise PracticeValidationError(str(exc)) from exc

        question = self.resolve_question_for_display(exam_id, question_id)
        if question is None:
            raise PracticeNotFoundError(f"找不到指定題目（原題庫與錯題快照皆無紀錄）：{q_ref}")

        ans_key = self.get_answer_key(exam_id, question_id)
        auto_ok, policy_note = self.can_auto_grade(question, ans_key)

        clean_user_answer = str(user_answer or "").strip()
        q_type = str(question.get("question_type") or "其他／待確認").strip()
        now = utc_now_iso()

        grading_mode: str
        is_correct: Optional[bool]
        evaluation_status: str
        answer_verified_used = False
        standard_answer: Optional[str] = None
        explanation: str = ""
        evaluated_at: Optional[str] = None

        if auto_ok and ans_key is not None:
            answer_verified_used = True
            standard_answer = str(ans_key.get("correct_answer") or "").strip()
            explanation = str(ans_key.get("explanation") or "").strip()
            grading_mode = "auto_graded"
            evaluation_status = "evaluated"
            evaluated_at = now

            if q_type == "選擇題":
                norm_user = normalize_mcq_answer(clean_user_answer)
                norm_std = normalize_mcq_answer(standard_answer)
                is_correct = (norm_user is not None and norm_user == norm_std)
            elif q_type == "是非題":
                norm_user = normalize_tf_answer(clean_user_answer)
                norm_std = normalize_tf_answer(standard_answer)
                is_correct = (norm_user is not None and norm_user == norm_std)
            else:
                # 防禦性保護：不應到達此分支
                grading_mode = "unassessed"
                evaluation_status = "pending_self_eval"
                is_correct = None
                evaluated_at = None
                answer_verified_used = False
        else:
            # 不可自動判分：絕不使用未確認答案作為標準答案
            if ans_key is not None and ans_key.get("is_verified") is True:
                # 例如計算題若有已確認之參考解析，僅作自評參考顯示，絕不自動判分
                standard_answer = str(ans_key.get("correct_answer") or "").strip()
                explanation = str(ans_key.get("explanation") or "").strip()

            if self_eval_is_correct is not None:
                grading_mode = "self_eval"
                is_correct = self_eval_is_correct
                evaluation_status = "evaluated"
                evaluated_at = now
            else:
                grading_mode = "unassessed"
                is_correct = None
                evaluation_status = "pending_self_eval"
                evaluated_at = None

        clean_ws = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else question.get("workspace_id")
        q_tax = taxonomy if isinstance(taxonomy, dict) else (question.get("taxonomy") if isinstance(question.get("taxonomy"), dict) else None)
        eff_sid = str(subject_id or (q_tax.get("subject_id") if q_tax else None) or question.get("subject_id") or "").strip() or None
        eff_cid = str(chapter_id or (q_tax.get("chapter_id") if q_tax else None) or question.get("chapter_id") or "").strip() or None
        eff_cname = str(chapter_name or (q_tax.get("chapter_name") if q_tax else "") or question.get("chapter_name") or "").strip()
        eff_cids = list(concept_ids) if concept_ids is not None else list((q_tax.get("concept_ids") if q_tax else None) or question.get("concept_ids") or [])

        record = {
            "record_id": str(uuid.uuid4()),
            "question_ref": q_ref,
            "exam_id": exam_id.strip(),
            "question_id": question_id.strip(),
            "subject": str(question.get("subject") or "").strip(),
            "workspace_id": clean_ws,
            "question_type": q_type,
            "practice_mode": mode_clean,
            "user_answer": clean_user_answer,
            "grading_mode": grading_mode,
            "is_correct": is_correct,
            "evaluation_status": evaluation_status,
            "answer_verified_used": answer_verified_used,
            "correct_answer_snapshot": standard_answer,
            "explanation_snapshot": explanation,
            "self_eval_note": str(notes or "").strip(),
            "using_snapshot": bool(question.get("using_snapshot", False)),
            "answered_at": now,
            "evaluated_at": evaluated_at,
        }
        if eff_sid is not None:
            record["subject_id"] = eff_sid
        if eff_cid is not None:
            record["chapter_id"] = eff_cid
        if eff_cname:
            record["chapter_name"] = eff_cname
            record["chapter"] = eff_cname
        if eff_cids:
            record["concept_ids"] = eff_cids
        if q_tax is not None:
            record["taxonomy"] = copy.deepcopy(q_tax)

        with self._records_lock:
            doc = self._load_records_doc()
            doc["records"].append(record)
            self._save_records_doc(doc)

        q_for_wrong = copy.deepcopy(question)
        if clean_ws is not None:
            q_for_wrong["workspace_id"] = clean_ws
        if eff_sid is not None:
            q_for_wrong["subject_id"] = eff_sid
        if eff_cid is not None:
            q_for_wrong["chapter_id"] = eff_cid
        if eff_cname:
            q_for_wrong["chapter_name"] = eff_cname
        if eff_cids:
            q_for_wrong["concept_ids"] = list(eff_cids)
        if q_tax is not None:
            q_for_wrong["taxonomy"] = copy.deepcopy(q_tax)

        wrong_entry = self._sync_wrong_book_after_evaluation(
            question=q_for_wrong,
            practice_mode=mode_clean,
            user_answer=clean_user_answer,
            is_correct=is_correct,
            mistake_reason=mistake_reason,
            notes=notes,
            auto_add_to_wrong_book=auto_add_to_wrong_book,
        )

        return {
            "record": copy.deepcopy(record),
            "question": question,
            "grading_mode": grading_mode,
            "is_correct": is_correct,
            "evaluation_status": evaluation_status,
            "grading_policy_note": policy_note,
            "standard_answer": standard_answer,
            "explanation": explanation,
            "wrong_question": wrong_entry,
        }

    def submit_self_evaluation(
        self,
        record_id: str,
        is_correct: bool,
        *,
        mistake_reason: str = "",
        notes: str = "",
        auto_add_to_wrong_book: bool = True,
    ) -> Dict[str, Any]:
        """針對先前未評估（unassessed）之作答紀錄補填使用者自評結果"""
        if not isinstance(is_correct, bool):
            raise PracticeValidationError(f"is_correct 必須為布林值 (bool)：{is_correct!r}")
        rid = str(record_id or "").strip()
        if not rid:
            raise PracticeValidationError("record_id 不得為空")

        with self._records_lock:
            doc = self._load_records_doc()
            target_idx = next(
                (idx for idx, r in enumerate(doc["records"]) if r.get("record_id") == rid),
                None,
            )
            if target_idx is None:
                raise PracticeNotFoundError(f"找不到指定練習紀錄：{rid}")

            rec = copy.deepcopy(doc["records"][target_idx])
            if rec.get("grading_mode") == "auto_graded":
                raise PracticeValidationError("已由標準答案自動判分之紀錄不可改寫為自評")
            if rec.get("evaluation_status") == "evaluated":
                raise PracticeValidationError("此練習紀錄已完成評估，請勿重複提交自評")

            rec["grading_mode"] = "self_eval"
            rec["is_correct"] = is_correct
            rec["evaluation_status"] = "evaluated"
            rec["evaluated_at"] = utc_now_iso()
            if notes is not None and str(notes).strip():
                rec["self_eval_note"] = str(notes).strip()

            doc["records"][target_idx] = rec
            self._save_records_doc(doc)

        question = self.resolve_question_for_display(rec["exam_id"], rec["question_id"])
        wrong_entry = None
        if question is not None:
            wrong_entry = self._sync_wrong_book_after_evaluation(
                question=question,
                practice_mode=rec.get("practice_mode", "exam_practice"),
                user_answer=rec.get("user_answer", ""),
                is_correct=is_correct,
                mistake_reason=mistake_reason,
                notes=notes,
                auto_add_to_wrong_book=auto_add_to_wrong_book,
            )

        return {
            "record": copy.deepcopy(rec),
            "wrong_question": wrong_entry,
        }

    def _sync_wrong_book_after_evaluation(
        self,
        *,
        question: Dict[str, Any],
        practice_mode: str,
        user_answer: str,
        is_correct: Optional[bool],
        mistake_reason: str,
        notes: str,
        auto_add_to_wrong_book: bool,
    ) -> Optional[Dict[str, Any]]:
        """依評估結果同步更新錯題本（未評估者嚴格不變更錯題狀態與 wrong_count）"""
        eid = question["exam_id"]
        qid = question["question_id"]
        existing_wrong = self._wrong_service.get_wrong_question(eid, qid)

        if is_correct is None:
            # 未評估題目不得當成答對或答錯
            return existing_wrong

        if is_correct is True:
            if practice_mode == "wrong_retry" or existing_wrong is not None:
                return self._wrong_service.record_retry_outcome(
                    eid,
                    qid,
                    is_correct=True,
                    user_answer=user_answer,
                    notes=notes,
                )
            return None

        # is_correct is False
        if existing_wrong is not None:
            if practice_mode == "wrong_retry":
                return self._wrong_service.record_retry_outcome(
                    eid,
                    qid,
                    is_correct=False,
                    user_answer=user_answer,
                    mistake_reason=mistake_reason,
                    notes=notes,
                )
            if auto_add_to_wrong_book:
                res = self._wrong_service.record_wrong_question(
                    eid,
                    qid,
                    subject=question.get("subject", ""),
                    exam_filename=question.get("exam_filename", ""),
                    topic=question.get("primary_topic", ""),
                    question_data=question,
                    last_user_answer=user_answer,
                    mistake_reason=mistake_reason,
                    notes=notes,
                    workspace_id=question.get("workspace_id"),
                    subject_id=question.get("subject_id"),
                    chapter_id=question.get("chapter_id"),
                    chapter_name=question.get("chapter_name", ""),
                    concept_ids=question.get("concept_ids"),
                    taxonomy=question.get("taxonomy"),
                )
                return res["item"]
            return existing_wrong

        if auto_add_to_wrong_book:
            res = self._wrong_service.record_wrong_question(
                eid,
                qid,
                subject=question.get("subject", ""),
                exam_filename=question.get("exam_filename", ""),
                topic=question.get("primary_topic", ""),
                question_data=question,
                last_user_answer=user_answer,
                mistake_reason=mistake_reason,
                notes=notes,
                workspace_id=question.get("workspace_id"),
                subject_id=question.get("subject_id"),
                chapter_id=question.get("chapter_id"),
                chapter_name=question.get("chapter_name", ""),
                concept_ids=question.get("concept_ids"),
                taxonomy=question.get("taxonomy"),
            )
            return res["item"]
        return None

    # ==================== Step 4：AI 個人化練習作答、自動批改、去重與歷史保留 ====================

    def _find_existing_record_by_submission_id(
        self,
        submission_id: str,
        question_ref: str,
    ) -> Optional[Dict[str, Any]]:
        with self._records_lock:
            doc = self._load_records_doc()
            for rec in doc["records"]:
                if rec.get("submission_id") == submission_id and rec.get("question_ref") == question_ref:
                    return copy.deepcopy(rec)
        return None

    def _sync_ai_wrong_book(
        self,
        *,
        question: Dict[str, Any],
        grading_result: Dict[str, Any],
        practice_mode: str,
        auto_add_to_wrong_book: bool,
    ) -> Optional[Dict[str, Any]]:
        """服務層嚴格執行 AI 錯題入庫與 needs_review 零污染規則：

        - needs_review：絕不寫入、絕不更新錯題本。
        - graded + is_correct=True：僅於既有錯題重練時更新複習進度，絕不刪除歷史紀錄。
        - graded + is_correct=False + eligible_for_wrong_book=True：建立或去重累計既有錯題。
        """
        if (
            grading_result.get("status") == "needs_review"
            or grading_result.get("is_correct") is None
        ):
            return None

        ai_set_id = str(question.get("set_id") or "").strip()
        ai_qid = str(question.get("ai_question_id") or question.get("question_id") or "").strip()
        container_eid = f"{_AI_SET_EXAM_PREFIX}{ai_set_id}"
        existing_wrong = self._wrong_service.get_wrong_question(container_eid, ai_qid)

        if grading_result.get("is_correct") is True:
            if practice_mode == "wrong_retry" or existing_wrong is not None:
                return self._wrong_service.record_retry_outcome(
                    container_eid,
                    ai_qid,
                    is_correct=True,
                    user_answer=grading_result.get("user_answer"),
                    ai_grading_result=grading_result,
                )
            return None

        # 僅同時滿足 status=='graded'、is_correct is False、eligible_for_wrong_book is True 才入錯題
        if (
            grading_result.get("status") == "graded"
            and grading_result.get("is_correct") is False
            and grading_result.get("eligible_for_wrong_book") is True
        ):
            if existing_wrong is not None and practice_mode == "wrong_retry":
                return self._wrong_service.record_retry_outcome(
                    container_eid,
                    ai_qid,
                    is_correct=False,
                    user_answer=grading_result.get("user_answer"),
                    ai_grading_result=grading_result,
                    error_reasons=grading_result.get("error_reasons"),
                    missing_key_points=grading_result.get("missing_key_points"),
                )
            if auto_add_to_wrong_book:
                res = self._wrong_service.record_ai_wrong_question(
                    question=question,
                    grading_result=grading_result,
                )
                return res["item"]
            return existing_wrong

        return None

    def _persist_ai_practice_record(
        self,
        *,
        question: Dict[str, Any],
        grading_result: Dict[str, Any],
        practice_mode: str,
        submission_id: Optional[str],
        regraded_from_record_id: Optional[str],
        created_at: str,
    ) -> Dict[str, Any]:
        ai_set_id = str(question.get("set_id") or "").strip()
        ai_qid = str(question.get("ai_question_id") or question.get("question_id") or "").strip()
        q_ref = str(question.get("question_ref") or make_question_ref(f"{_AI_SET_EXAM_PREFIX}{ai_set_id}", ai_qid))
        status = grading_result["status"]
        completed_at = grading_result.get("graded_at") if status == "graded" else None
        rec_id = str(uuid.uuid4())

        # 確認無任何敏感欄位可落盤
        if find_forbidden_persistence_keys(grading_result):
            raise PracticeValidationError("批改結果包含禁止持久化之敏感欄位")

        q_tax = question.get("taxonomy") if isinstance(question.get("taxonomy"), dict) else None
        q_sid = question.get("subject_id") or (q_tax.get("subject_id") if q_tax else None)
        q_cid = question.get("chapter_id") or (q_tax.get("chapter_id") if q_tax else None)
        q_cname = str(question.get("chapter_name") or (q_tax.get("chapter_name") if q_tax else "") or "").strip()
        q_cids = list(question.get("concept_ids") or (q_tax.get("concept_ids") if q_tax else None) or [])

        record = {
            "practice_record_id": rec_id,
            "record_id": rec_id,
            "submission_id": submission_id,
            "regraded_from_record_id": regraded_from_record_id,
            "question_source": "ai_generated",
            "ai_set_id": ai_set_id,
            "ai_question_id": ai_qid,
            "exam_id": f"{_AI_SET_EXAM_PREFIX}{ai_set_id}",
            "question_id": ai_qid,
            "question_ref": q_ref,
            "subject": str(question.get("subject") or "").strip(),
            "workspace_id": question.get("workspace_id"),
            "question_type": str(question.get("question_type") or "").strip(),
            "practice_mode": practice_mode,
            "user_answer": copy.deepcopy(grading_result.get("user_answer")),
            "grading_result": copy.deepcopy(grading_result),
            "score": grading_result.get("score"),
            "max_score": grading_result.get("max_score"),
            "status": status,
            "grading_mode": grading_result.get("grading_mode"),
            "is_correct": grading_result.get("is_correct"),
            "evaluation_status": "evaluated" if status == "graded" else "needs_review",
            "counts_toward_accuracy": bool(grading_result.get("counts_toward_accuracy")),
            "eligible_for_wrong_book": bool(grading_result.get("eligible_for_wrong_book")),
            "review_reason": str(grading_result.get("review_reason") or "").strip(),
            "question_version": question.get("generation_version"),
            "teacher_style_id": question.get("style_profile_id"),
            "teacher_style_version": question.get("style_profile_version"),
            "material_citations": copy.deepcopy(question.get("material_citations") or []),
            "concepts": list(question.get("concepts") or []),
            "created_at": created_at,
            "completed_at": completed_at,
            "answered_at": created_at,
            "evaluated_at": completed_at,
        }
        if q_sid is not None:
            record["subject_id"] = q_sid
        if q_cid is not None:
            record["chapter_id"] = q_cid
        if q_cname:
            record["chapter_name"] = q_cname
            record["chapter"] = q_cname
        if q_cids:
            record["concept_ids"] = q_cids
        if q_tax is not None:
            record["taxonomy"] = copy.deepcopy(q_tax)

        with self._records_lock:
            doc = self._load_records_doc()
            doc["records"].append(record)
            self._save_records_doc(doc)

        return copy.deepcopy(record)

    def submit_ai_answer(
        self,
        ai_set_id: str,
        ai_question_id: str,
        user_answer: Any,
        *,
        submission_id: Optional[str] = None,
        practice_mode: str = "ai_practice",
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        max_score: Optional[float] = None,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        timeout: int = 30,
        auto_add_to_wrong_book: bool = True,
    ) -> Dict[str, Any]:
        """提交 AI 個人化練習作答：呼叫 AIGradingService 自動批改、原子寫入練習紀錄並安全連動錯題管理

        核心保證：
        1. 相同 submission_id 重複提交時，直接回傳既有紀錄（duplicate_submission=True），絕不重複建檔或重複累計錯題。
        2. 嚴格執行 Workspace 隔離：禁止跨 Workspace 或於全域模式作答他資料夾題目。
        3. needs_review 獨立保存原始作答與複核原因，絕不寫入錯題本、絕不計入正確率與已完成批改數。
        4. 原樣保留學生原始作答（user_answer）。
        """
        mode_clean = str(practice_mode or "ai_practice").strip()
        if mode_clean not in ("ai_practice", "wrong_retry"):
            raise PracticeValidationError(f"AI 練習僅支援 ai_practice 或 wrong_retry 模式：{practice_mode!r}")

        sid = str(ai_set_id or "").strip()
        qid = str(ai_question_id or "").strip()
        if not sid or not qid:
            raise PracticeValidationError("ai_set_id 與 ai_question_id 皆不得為空")

        q_ref = make_question_ref(f"{_AI_SET_EXAM_PREFIX}{sid}", qid)
        clean_sub_id = str(submission_id or "").strip() or None
        clean_ws = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else None

        # 載入題目（優先 AIPracticeRepository，原題組刪除時降級錯題快照）
        question = self.get_ai_question(sid, qid)
        if question is None:
            question = self.resolve_question_for_display(f"{_AI_SET_EXAM_PREFIX}{sid}", qid)
        if question is None:
            raise PracticeNotFoundError(f"找不到指定的 AI 練習題目：{q_ref}")

        # 嚴格 Workspace 隔離檢查
        q_ws = question.get("workspace_id")
        if global_only and q_ws is not None:
            raise PracticeValidationError("全域模式不可作答屬於特定學習資料夾之題目")
        if clean_ws is not None and q_ws != clean_ws:
            raise PracticeValidationError(
                f"題目歸屬學習資料夾（{q_ws or '全域'}）與目前請求範圍（{clean_ws}）不符，禁止跨 Workspace 作答"
            )

        def _execute_once() -> Dict[str, Any]:
            if clean_sub_id is not None:
                existing_rec = self._find_existing_record_by_submission_id(clean_sub_id, q_ref)
                if existing_rec is not None:
                    existing_wrong = self._wrong_service.get_wrong_question(
                        f"{_AI_SET_EXAM_PREFIX}{sid}", qid
                    )
                    return {
                        "record": existing_rec,
                        "question": question,
                        "grading_result": copy.deepcopy(existing_rec.get("grading_result") or {}),
                        "wrong_question": existing_wrong,
                        "duplicate_submission": True,
                    }

            created_at = utc_now_iso()
            grader = self._get_ai_grading_service()
            grading_result = grader.grade_answer(
                question,
                user_answer,
                max_score=max_score,
                ai_source=ai_source,
                provider=provider,
                model=model,
                personal_key=personal_key,
                timeout=timeout,
            )
            check = validate_ai_grading_result(grading_result)
            if not check["valid"]:
                raise PracticeValidationError(f"AIGradingResult 驗證失敗：{check['errors']}")

            record = self._persist_ai_practice_record(
                question=question,
                grading_result=grading_result,
                practice_mode=mode_clean,
                submission_id=clean_sub_id,
                regraded_from_record_id=None,
                created_at=created_at,
            )

            wrong_entry = self._sync_ai_wrong_book(
                question=question,
                grading_result=grading_result,
                practice_mode=mode_clean,
                auto_add_to_wrong_book=auto_add_to_wrong_book,
            )

            return {
                "record": record,
                "question": question,
                "grading_result": copy.deepcopy(grading_result),
                "wrong_question": wrong_entry,
                "duplicate_submission": False,
            }

        if clean_sub_id is not None:
            sub_lock = self._get_submission_lock(f"{q_ref}::{clean_sub_id}")
            with sub_lock:
                return _execute_once()
        return _execute_once()

    def regrade_ai_practice_record(
        self,
        practice_record_id: str,
        *,
        submission_id: Optional[str] = None,
        max_score: Optional[float] = None,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        timeout: int = 30,
        auto_add_to_wrong_book: bool = True,
    ) -> Dict[str, Any]:
        """針對既有 AI 練習紀錄（例如先前的 needs_review）重新批改：

        - 絕不覆寫或修改原始歷史紀錄（原始紀錄永久保留）。
        - 以原紀錄的原始學生作答建立一筆全新的練習紀錄（regraded_from_record_id 指向原紀錄）。
        """
        rid = str(practice_record_id or "").strip()
        if not rid:
            raise PracticeValidationError("practice_record_id 不得為空")

        orig_rec: Optional[Dict[str, Any]] = None
        with self._records_lock:
            doc = self._load_records_doc()
            for r in doc["records"]:
                if r.get("practice_record_id") == rid or r.get("record_id") == rid:
                    orig_rec = copy.deepcopy(r)
                    break

        if orig_rec is None:
            raise PracticeNotFoundError(f"找不到指定練習紀錄：{rid}")
        if orig_rec.get("question_source") != "ai_generated":
            raise PracticeValidationError("regrade_ai_practice_record 僅適用於 AI 生成練習紀錄")

        ai_set_id = str(orig_rec.get("ai_set_id") or "").strip()
        ai_qid = str(orig_rec.get("ai_question_id") or "").strip()
        q_ref = str(orig_rec.get("question_ref") or make_question_ref(f"{_AI_SET_EXAM_PREFIX}{ai_set_id}", ai_qid))
        clean_sub_id = str(submission_id or "").strip() or None

        if clean_sub_id is not None:
            existing_re = self._find_existing_record_by_submission_id(clean_sub_id, q_ref)
            if existing_re is not None:
                return {
                    "record": existing_re,
                    "original_record": orig_rec,
                    "grading_result": copy.deepcopy(existing_re.get("grading_result") or {}),
                    "wrong_question": self._wrong_service.get_wrong_question(f"{_AI_SET_EXAM_PREFIX}{ai_set_id}", ai_qid),
                    "duplicate_submission": True,
                }

        question = self.get_ai_question(ai_set_id, ai_qid)
        if question is None:
            question = self.resolve_question_for_display(f"{_AI_SET_EXAM_PREFIX}{ai_set_id}", ai_qid)
        if question is None:
            raise PracticeNotFoundError(f"找不到原始 AI 題目供重新批改：{q_ref}")

        created_at = utc_now_iso()
        grader = self._get_ai_grading_service()
        grading_result = grader.grade_answer(
            question,
            orig_rec.get("user_answer"),
            max_score=max_score if max_score is not None else orig_rec.get("max_score"),
            ai_source=ai_source,
            provider=provider,
            model=model,
            personal_key=personal_key,
            timeout=timeout,
        )
        check = validate_ai_grading_result(grading_result)
        if not check["valid"]:
            raise PracticeValidationError(f"AIGradingResult 驗證失敗：{check['errors']}")

        new_rec = self._persist_ai_practice_record(
            question=question,
            grading_result=grading_result,
            practice_mode=orig_rec.get("practice_mode") or "ai_practice",
            submission_id=clean_sub_id,
            regraded_from_record_id=rid,
            created_at=created_at,
        )

        wrong_entry = self._sync_ai_wrong_book(
            question=question,
            grading_result=grading_result,
            practice_mode=orig_rec.get("practice_mode") or "ai_practice",
            auto_add_to_wrong_book=auto_add_to_wrong_book,
        )

        return {
            "record": new_rec,
            "original_record": orig_rec,
            "grading_result": copy.deepcopy(grading_result),
            "wrong_question": wrong_entry,
            "duplicate_submission": False,
        }

    # ==================== 紀錄查詢與分離統計 ====================

    def list_practice_records(
        self,
        *,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_id: Optional[str] = None,
        exam_id: Optional[str] = None,
        ai_set_id: Optional[str] = None,
        question_ref: Optional[str] = None,
        grading_mode: Optional[str] = None,
        practice_mode: Optional[str] = None,
        question_source: Optional[str] = None,
        status: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """查詢歷史練習紀錄（依 answered_at 降冪排序；支援 Workspace、正式分類 ID、來源與 needs_review 狀態分離查詢）"""
        from src.data.taxonomy_resolver import TaxonomyResolver

        if grading_mode is not None and grading_mode not in VALID_GRADING_MODES:
            raise PracticeValidationError(f"無效的 grading_mode：{grading_mode!r}")
        if practice_mode is not None and practice_mode not in VALID_PRACTICE_MODES:
            raise PracticeValidationError(f"無效的 practice_mode：{practice_mode!r}")
        if question_source is not None and question_source not in VALID_QUESTION_SOURCES:
            raise PracticeValidationError(f"無效的 question_source：{question_source!r}")
        if status is not None and status not in VALID_RECORD_STATUSES:
            raise PracticeValidationError(f"無效的 status：{status!r}（僅允許 {', '.join(VALID_RECORD_STATUSES)}）")
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 0):
            raise PracticeValidationError(f"limit 必須為 >= 0 的整數或 None：{limit!r}")

        clean_subj = str(subject or "").strip()
        clean_sid = str(subject_id or "").strip() or None
        clean_cid = str(chapter_id or "").strip() or None
        clean_coid = str(concept_id or "").strip() or None
        clean_eid = str(exam_id or "").strip()
        clean_set_id = str(ai_set_id or "").strip()
        clean_ref = str(question_ref or "").strip()
        ws_filter = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else None
        resolver = TaxonomyResolver(self._taxonomy_service)

        with self._records_lock:
            doc = self._load_records_doc()
            matched: List[Dict[str, Any]] = []
            for rec in doc["records"]:
                rec_source = rec.get("question_source") or "past_exam"
                rec_ws = rec.get("workspace_id")
                rec_is_nr = _is_needs_review_record(rec)
                rec_status = "needs_review" if rec_is_nr else ("graded" if _is_completed_graded_record(rec) else "unassessed")

                if question_source is not None and rec_source != question_source:
                    continue
                if global_only and rec_ws is not None:
                    continue
                if ws_filter is not None and rec_ws != ws_filter:
                    continue
                if status is not None and rec_status != status:
                    continue
                rec_tax = rec.get("taxonomy") if isinstance(rec.get("taxonomy"), dict) else {}
                rec_sid = rec.get("subject_id") or rec_tax.get("subject_id")
                rec_cid = rec.get("chapter_id") or rec_tax.get("chapter_id")
                rec_cids = list(rec.get("concept_ids") or rec_tax.get("concept_ids") or [])
                if clean_sid or clean_subj:
                    if self._taxonomy_service is not None or clean_sid is not None or rec_sid is not None:
                        if not resolver.is_subject_match(
                            subject_a=clean_subj,
                            subject_b=str(rec.get("subject") or ""),
                            subject_id_a=clean_sid,
                            subject_id_b=rec_sid,
                            workspace_id=rec_ws,
                            allow_legacy_seq_compat=False,
                        ):
                            continue
                    elif str(rec.get("subject") or "").strip() != clean_subj:
                        continue
                if clean_cid and rec_cid != clean_cid:
                    continue
                if clean_coid and clean_coid not in rec_cids:
                    continue
                if clean_eid and rec.get("exam_id") != clean_eid:
                    continue
                if clean_set_id and rec.get("ai_set_id") != clean_set_id:
                    continue
                if clean_ref and rec.get("question_ref") != clean_ref:
                    continue
                if grading_mode is not None and rec.get("grading_mode") != grading_mode:
                    continue
                if practice_mode is not None and rec.get("practice_mode") != practice_mode:
                    continue
                copied = copy.deepcopy(rec)
                copied.setdefault("question_source", "past_exam")
                copied.setdefault("workspace_id", None)
                matched.append(copied)

        matched.sort(key=lambda x: str(x.get("record_id", "")))
        matched.sort(key=lambda x: str(x.get("answered_at") or x.get("created_at") or ""), reverse=True)
        if limit is not None:
            matched = matched[:limit]
        return matched

    def list_needs_review_records(
        self,
        *,
        subject: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        ai_set_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """專責查詢待複核（needs_review）紀錄，與一般已完成批改紀錄完全分離"""
        return self.list_practice_records(
            subject=subject,
            workspace_id=workspace_id,
            global_only=global_only,
            ai_set_id=ai_set_id,
            status="needs_review",
            limit=limit,
        )

    def get_practice_stats(
        self,
        *,
        subject: Optional[str] = None,
        exam_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        question_source: Optional[str] = None,
    ) -> Dict[str, Any]:
        """計算練習統計：
        - 正確率分母嚴格只計算已完成批改且具明確對錯結果的題目（排除 needs_review 與 unassessed）。
        - 同時提供總覽與依來源分離統計（by_source: ai_generated / past_exam），不混淆 AI 練習與考古題練習。
        - 支援嚴格 Workspace / 全域隔離，不洩漏其他 Workspace 數據。
        """
        records = self.list_practice_records(
            subject=subject,
            exam_id=exam_id,
            workspace_id=workspace_id,
            global_only=global_only,
            question_source=question_source,
        )

        auto_recs = [
            r for r in records
            if r.get("grading_mode") == "auto_graded" and _is_completed_graded_record(r)
        ]
        ai_recs = [
            r for r in records
            if r.get("grading_mode") == "ai_graded" and _is_completed_graded_record(r)
        ]
        self_recs = [
            r for r in records
            if r.get("grading_mode") == "self_eval" and _is_completed_graded_record(r)
        ]
        needs_review_recs = [r for r in records if _is_needs_review_record(r)]
        unassessed_recs = [
            r for r in records
            if (not _is_needs_review_record(r)) and (not _is_completed_graded_record(r))
        ]
        evaluated_recs = auto_recs + ai_recs + self_recs
        overview = _compute_source_overview(records)

        ai_source_recs = [r for r in records if (r.get("question_source") or "past_exam") == "ai_generated"]
        exam_source_recs = [r for r in records if (r.get("question_source") or "past_exam") == "past_exam"]
        by_source = {
            "ai_generated": _compute_source_overview(ai_source_recs),
            "past_exam": _compute_source_overview(exam_source_recs),
        }

        by_subject: Dict[str, Dict[str, Any]] = {}
        subj_groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            sub = str(r.get("subject") or "").strip() or "未分類科目"
            subj_groups.setdefault(sub, []).append(r)
        for sub, grp in subj_groups.items():
            sub_auto = [x for x in grp if x.get("grading_mode") == "auto_graded" and _is_completed_graded_record(x)]
            sub_ai = [x for x in grp if x.get("grading_mode") == "ai_graded" and _is_completed_graded_record(x)]
            sub_self = [x for x in grp if x.get("grading_mode") == "self_eval" and _is_completed_graded_record(x)]
            sub_nr = [x for x in grp if _is_needs_review_record(x)]
            sub_un = [x for x in grp if (not _is_needs_review_record(x)) and (not _is_completed_graded_record(x))]
            sub_ov = _compute_source_overview(grp)
            by_subject[sub] = {
                "total_attempts": len(grp),
                "completed_graded_count": sub_ov["completed_graded_count"],
                "needs_review_count": len(sub_nr),
                "correct_count": sub_ov["correct_count"],
                "wrong_count": sub_ov["wrong_count"],
                "accuracy_rate": sub_ov["accuracy_rate"],
                "auto_graded": _compute_bucket_stats(sub_auto),
                "ai_graded": _compute_bucket_stats(sub_ai),
                "self_eval": _compute_bucket_stats(sub_self),
                "unassessed_count": len(sub_un),
            }

        by_qtype: Dict[str, Dict[str, Any]] = {}
        qtype_groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            qt = str(r.get("question_type") or "").strip() or "其他／待確認"
            qtype_groups.setdefault(qt, []).append(r)
        for qt, grp in qtype_groups.items():
            qt_auto = [x for x in grp if x.get("grading_mode") == "auto_graded" and _is_completed_graded_record(x)]
            qt_ai = [x for x in grp if x.get("grading_mode") == "ai_graded" and _is_completed_graded_record(x)]
            qt_self = [x for x in grp if x.get("grading_mode") == "self_eval" and _is_completed_graded_record(x)]
            qt_nr = [x for x in grp if _is_needs_review_record(x)]
            qt_un = [x for x in grp if (not _is_needs_review_record(x)) and (not _is_completed_graded_record(x))]
            qt_ov = _compute_source_overview(grp)
            by_qtype[qt] = {
                "total_attempts": len(grp),
                "completed_graded_count": qt_ov["completed_graded_count"],
                "needs_review_count": len(qt_nr),
                "correct_count": qt_ov["correct_count"],
                "wrong_count": qt_ov["wrong_count"],
                "accuracy_rate": qt_ov["accuracy_rate"],
                "auto_graded": _compute_bucket_stats(qt_auto),
                "ai_graded": _compute_bucket_stats(qt_ai),
                "self_eval": _compute_bucket_stats(qt_self),
                "unassessed_count": len(qt_un),
            }

        return {
            "total_attempts": len(records),
            "completed_graded_count": overview["completed_graded_count"],
            "needs_review_count": len(needs_review_recs),
            "unassessed_count": len(unassessed_recs),
            "correct_count": overview["correct_count"],
            "wrong_count": overview["wrong_count"],
            "accuracy_rate": overview["accuracy_rate"],
            "auto_graded": _compute_bucket_stats(auto_recs),
            "ai_graded": _compute_bucket_stats(ai_recs),
            "self_eval": _compute_bucket_stats(self_recs),
            "combined_evaluated": _compute_bucket_stats(evaluated_recs),
            "by_source": by_source,
            "by_subject": by_subject,
            "by_question_type": by_qtype,
        }
