# src/data/wrong_question_service.py
"""錯題管理後端服務層與共用原子 JSON 持久化工具（Sprint 1 — Step 1）

設計原則（沿用 Phase 1A / 1F-1 JsonConversationRepository / JsonWorkspaceRepository 規範）：
1. 以 exam_id + question_id（複合鍵 question_ref）唯一識別一筆錯題，不複製整套題庫。
2. 同一題重複答錯時自動累計 wrong_count，不產生重複紀錄。
3. 保存必要題目快照（題幹、選項、題型、題號、頁碼等），原始考卷或題目不存在時仍可正常顯示與重練。
4. 單檔原子寫入（.tmp + flush + fsync + os.replace）、損毀 JSON 自動隔離備份（含隨機後綴）、
   權限／系統 I/O 錯誤原樣拋出且不破壞原檔。
5. 完整支援建構注入 storage_file，確保測試隔離於暫存目錄，絕不污染正式資料。
"""

import copy
import json
import logging
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import WRONG_QUESTIONS_FILE
from src.data.taxonomy_models import build_taxonomy_binding
from src.data.taxonomy_resolver import TaxonomyResolver

logger = logging.getLogger(__name__)

STORAGE_SCHEMA_VERSION = 1
QUESTION_REF_SEPARATOR = "::"

VALID_WRONG_STATUSES = ("待複習", "複習中", "已掌握")
VALID_QUESTION_SOURCES = ("past_exam", "ai_generated")


class WrongQuestionServiceError(Exception):
    """WrongQuestionService 基底例外"""


class WrongQuestionValidationError(WrongQuestionServiceError):
    """參數或資料驗證失敗"""


class WrongQuestionNotFoundError(WrongQuestionServiceError):
    """找不到指定錯題紀錄"""


class CorruptStorageJsonError(ValueError):
    """本機 JSON 儲存檔格式、編碼或根結構損毀"""


def utc_now_iso() -> str:
    """回傳統一格式 UTC ISO 8601 時間字串（含微秒與 Z）"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def make_question_ref(exam_id: str, question_id: str) -> str:
    """組合全域唯一題目參照鍵（exam_id::question_id）"""
    eid = str(exam_id or "").strip()
    qid = str(question_id or "").strip()
    if not eid or not qid:
        raise ValueError("exam_id 與 question_id 皆不得為空")
    if QUESTION_REF_SEPARATOR in eid or QUESTION_REF_SEPARATOR in qid:
        raise ValueError(f"exam_id 或 question_id 不可包含分隔符號 {QUESTION_REF_SEPARATOR!r}")
    return f"{eid}{QUESTION_REF_SEPARATOR}{qid}"


def parse_question_ref(question_ref: str) -> Tuple[str, str]:
    """拆解 question_ref 為 (exam_id, question_id)"""
    raw = str(question_ref or "").strip()
    if QUESTION_REF_SEPARATOR not in raw:
        raise ValueError(f"無效的 question_ref：{question_ref!r}")
    eid, qid = raw.split(QUESTION_REF_SEPARATOR, 1)
    eid, qid = eid.strip(), qid.strip()
    if not eid or not qid:
        raise ValueError(f"無效的 question_ref：{question_ref!r}")
    return eid, qid


def atomic_write_json(target_path: str, payload: Dict[str, Any]) -> None:
    """沿用既有 Repository 規範之單檔原子寫入（.tmp + flush + fsync + os.replace）"""
    abs_target = os.path.abspath(target_path)
    parent_dir = os.path.dirname(abs_target)
    os.makedirs(parent_dir, exist_ok=True)
    base_name = os.path.basename(abs_target)
    tmp_path = os.path.join(
        parent_dir,
        f".{base_name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}",
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_target)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def backup_corrupt_file(file_path: str) -> Optional[str]:
    """將損毀 JSON 檔隔離備份（含微秒時間戳與 6 碼隨機 hex，避免覆蓋舊備份）"""
    if not file_path or not os.path.exists(file_path):
        return None
    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    backup_path = f"{file_path}.corrupt.{ts}.{uuid.uuid4().hex[:6]}"
    try:
        shutil.move(file_path, backup_path)
        logger.error("偵測到損毀 JSON 檔案，已備份至：%s", backup_path)
        return backup_path
    except Exception as exc:
        logger.error("備份損毀 JSON 檔案失敗 (%s): %s", file_path, exc)
        return None


def load_json_document_safe(
    file_path: str,
    *,
    default_factory: Callable[[], Dict[str, Any]],
    validator: Callable[[Dict[str, Any]], bool],
) -> Tuple[Dict[str, Any], Optional[str]]:
    """安全讀取本機 JSON 文件：

    - 檔案不存在：回傳 (default_factory(), None)，不主動寫盤。
    - JSON 語法／編碼損毀或根結構不符合 validator：隔離備份壞檔並回傳 (default_factory(), backup_path)。
    - PermissionError / OSError：原樣拋出，絕不誤當損毀而刪除或覆蓋原檔。
    """
    if not os.path.exists(file_path):
        return default_factory(), None

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        return default_factory(), None
    except (PermissionError, OSError):
        raise
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.error("JSON 格式或編碼損毀 (%s): %s", file_path, exc)
        bkp = backup_corrupt_file(file_path)
        return default_factory(), bkp

    if not isinstance(raw, dict) or not validator(raw):
        logger.error("JSON 根結構異常 (%s)，已進行隔離備份", file_path)
        bkp = backup_corrupt_file(file_path)
        return default_factory(), bkp

    return raw, None


def build_question_snapshot(question_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """由原始題目物件擷取必要顯示與重練快照（原題刪除後仍可完整呈現）"""
    q = question_data or {}
    raw_options = q.get("options") or []
    options = [str(o) for o in raw_options] if isinstance(raw_options, list) else []

    raw_page = q.get("page")
    page: Optional[int] = None
    if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 1:
        page = raw_page

    raw_subs = q.get("sub_questions") or []
    sub_questions = copy.deepcopy(raw_subs) if isinstance(raw_subs, list) else []

    raw_tables = q.get("tables") or []
    tables = copy.deepcopy(raw_tables) if isinstance(raw_tables, list) else []

    raw_formulas = q.get("formulas") or []
    formulas = copy.deepcopy(raw_formulas) if isinstance(raw_formulas, list) else []

    return {
        "stem": str(q.get("stem") or "").strip(),
        "options": options,
        "question_type": str(q.get("question_type") or "其他／待確認").strip() or "其他／待確認",
        "number": str(q.get("number") or "").strip(),
        "display_number": str(q.get("display_number") or "").strip(),
        "page": page,
        "section": str(q.get("section") or "").strip(),
        "score": str(q.get("score") or "").strip(),
        "sub_questions": sub_questions,
        "tables": tables,
        "formulas": formulas,
        "difficulty": str(q.get("difficulty") or "").strip(),
        "correct_answer": str(q.get("correct_answer") or "").strip(),
        "explanation": str(q.get("explanation") or "").strip(),
        "solution_steps": copy.deepcopy(q.get("solution_steps") or []) if isinstance(q.get("solution_steps"), list) else [],
        "grading_rubric": copy.deepcopy(q.get("grading_rubric")) if isinstance(q.get("grading_rubric"), dict) else None,
        "concepts": [str(c).strip() for c in (q.get("concepts") or []) if str(c).strip()] if isinstance(q.get("concepts"), list) else [],
        "material_citations": copy.deepcopy(q.get("material_citations") or []) if isinstance(q.get("material_citations"), list) else [],
        "generation_version": str(q.get("generation_version") or "").strip() or None,
        "style_profile_id": str(q.get("style_profile_id") or "").strip() or None,
        "style_profile_version": q.get("style_profile_version"),
        "answer_format": str(q.get("answer_format") or "").strip() or None,
        "numeric_tolerance": q.get("numeric_tolerance"),
        "validation_status": str(q.get("validation_status") or "").strip() or None,
        "subject_id": str(q.get("subject_id") or "").strip() or None,
        "chapter_id": str(q.get("chapter_id") or "").strip() or None,
        "chapter_name": str(q.get("chapter_name") or q.get("chapter") or "").strip(),
        "concept_ids": [str(c).strip() for c in (q.get("concept_ids") or []) if str(c).strip()] if isinstance(q.get("concept_ids"), list) else [],
        "taxonomy": copy.deepcopy(q.get("taxonomy")) if isinstance(q.get("taxonomy"), dict) else None,
    }


def _default_wrong_questions_doc() -> Dict[str, Any]:
    return {
        "schema_version": STORAGE_SCHEMA_VERSION,
        "updated_at": utc_now_iso(),
        "items": {},
    }


def _is_valid_wrong_questions_doc(doc: Dict[str, Any]) -> bool:
    return isinstance(doc.get("items"), dict)


class WrongQuestionService:
    """錯題本核心服務層（以 exam_id + question_id 去重累計、保留題目快照並採原子持久化）"""

    def __init__(
        self,
        storage_file: Optional[str] = None,
        *,
        taxonomy_service: Optional[Any] = None,
    ) -> None:
        self.storage_file = os.path.abspath(storage_file or WRONG_QUESTIONS_FILE)
        self._lock = threading.RLock()
        self.last_corrupt_backup: Optional[str] = None
        self._taxonomy_service = taxonomy_service

    def set_taxonomy_service(self, taxonomy_service: Optional[Any]) -> None:
        """設定或替換共用 TaxonomyService（供 Phase B2-4 跨模組分類整合使用）"""
        self._taxonomy_service = taxonomy_service

    def _resolve_and_validate_taxonomy(
        self,
        *,
        subject: str = "",
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
        concept_ids: Optional[List[str]] = None,
        concepts: Optional[List[str]] = None,
        taxonomy: Optional[Dict[str, Any]] = None,
        is_user_edit: bool = False,
    ) -> Dict[str, Any]:
        """驗證並標準化錯題分類欄位（不捏造未分類資料，嚴格驗證 Workspace 與科目歸屬）"""
        tax_in = taxonomy if isinstance(taxonomy, dict) else {}
        clean_ws = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else None
        clean_subj = str(subject or tax_in.get("subject_name") or "").strip()
        clean_sid = str(subject_id if subject_id is not None else (tax_in.get("subject_id") or "")).strip() or None
        clean_chid = str(chapter_id if chapter_id is not None else (tax_in.get("chapter_id") or "")).strip() or None
        clean_chname = str(chapter_name or tax_in.get("chapter_name") or "").strip()

        raw_cids = concept_ids if concept_ids is not None else tax_in.get("concept_ids")
        clean_cids: List[str] = []
        if isinstance(raw_cids, list):
            for cid in raw_cids:
                s = str(cid or "").strip()
                if s and s not in clean_cids:
                    clean_cids.append(s)

        raw_cnames = concepts if concepts is not None else tax_in.get("concept_names")
        clean_cnames: List[str] = []
        if isinstance(raw_cnames, list):
            for cn in raw_cnames:
                s = str(cn or "").strip()
                if s and s not in clean_cnames:
                    clean_cnames.append(s)

        has_formal_input = bool(clean_sid or clean_chid or clean_cids or tax_in)

        if self._taxonomy_service is not None and (clean_sid or clean_chid or clean_cids):
            if not clean_sid:
                raise WrongQuestionValidationError("指定 chapter_id 或 concept_ids 時必須同時提供有效的 subject_id")
            bundle = self._taxonomy_service.get_subject_bundle(clean_sid)
            if bundle is None or bundle["subject"].get("status") != "active":
                raise WrongQuestionValidationError(f"找不到有效科目（subject_id={clean_sid}）")
            subj_obj = bundle["subject"]
            if subj_obj.get("workspace_id") != clean_ws:
                raise WrongQuestionValidationError(
                    f"科目（{clean_sid}）所屬範圍與錯題 Workspace（{clean_ws!r}）不符，禁止跨 Workspace 綁定"
                )
            clean_subj = str(subj_obj.get("name") or clean_subj).strip()

            active_chapters = {
                c["chapter_id"]: c
                for c in (bundle.get("chapters") or [])
                if c.get("status") == "active"
            }
            active_concepts = {
                c["concept_id"]: c
                for c in (bundle.get("concepts") or [])
                if c.get("status") == "active"
            }

            if clean_chid:
                ch_obj = active_chapters.get(clean_chid)
                if ch_obj is None:
                    raise WrongQuestionValidationError(
                        f"章節（{clean_chid}）不存在或不屬於科目（{clean_sid}），禁止跨科目綁定"
                    )
                clean_chname = str(ch_obj.get("name") or clean_chname).strip()

            resolved_cnames_from_ids: List[str] = []
            for cid in clean_cids:
                co_obj = active_concepts.get(cid)
                if co_obj is None:
                    raise WrongQuestionValidationError(
                        f"概念（{cid}）不存在或不屬於科目（{clean_sid}），禁止跨科目綁定"
                    )
                co_chid = co_obj.get("chapter_id")
                if clean_chid and co_chid is not None and co_chid != clean_chid:
                    raise WrongQuestionValidationError(
                        f"概念（{cid}）歸屬於其他章節（{co_chid}），與指定章節（{clean_chid}）衝突"
                    )
                cname = str(co_obj.get("name") or "").strip()
                if cname and cname not in resolved_cnames_from_ids:
                    resolved_cnames_from_ids.append(cname)
            if resolved_cnames_from_ids and not clean_cnames:
                clean_cnames = resolved_cnames_from_ids
            elif resolved_cnames_from_ids:
                for cname in resolved_cnames_from_ids:
                    if cname not in clean_cnames:
                        clean_cnames.append(cname)

        if not has_formal_input and not is_user_edit:
            return {
                "subject": clean_subj,
                "subject_id": None,
                "chapter_id": None,
                "chapter_name": clean_chname,
                "concept_ids": [],
                "concepts": clean_cnames if concepts is not None else None,
                "taxonomy": None,
            }

        has_any_classification = bool(clean_sid or clean_subj or clean_chid or clean_chname or clean_cids or clean_cnames)
        binding = build_taxonomy_binding({
            "workspace_id": clean_ws,
            "subject_id": clean_sid,
            "subject_name": clean_subj,
            "chapter_id": clean_chid,
            "chapter_name": clean_chname,
            "concept_ids": clean_cids,
            "concept_names": clean_cnames,
            "classification_status": (
                "confirmed" if (is_user_edit or has_any_classification) else "unclassified"
            ),
            "classification_source": (
                "user"
                if is_user_edit
                else str(tax_in.get("classification_source") or ("rule_migrated" if has_any_classification else "unclassified"))
            ),
            "is_user_locked": True if is_user_edit else bool(tax_in.get("is_user_locked", False)),
            "pending_suggestion_id": None if is_user_edit else tax_in.get("pending_suggestion_id"),
        })
        return {
            "subject": clean_subj,
            "subject_id": clean_sid,
            "chapter_id": clean_chid,
            "chapter_name": clean_chname,
            "concept_ids": clean_cids,
            "concepts": clean_cnames if (concepts is not None or clean_cnames) else None,
            "taxonomy": binding,
        }

    def _load_doc(self) -> Dict[str, Any]:
        doc, bkp = load_json_document_safe(
            self.storage_file,
            default_factory=_default_wrong_questions_doc,
            validator=_is_valid_wrong_questions_doc,
        )
        if bkp:
            self.last_corrupt_backup = bkp
        return doc

    def _save_doc(self, doc: Dict[str, Any]) -> None:
        doc["schema_version"] = STORAGE_SCHEMA_VERSION
        doc["updated_at"] = utc_now_iso()
        atomic_write_json(self.storage_file, doc)

    @staticmethod
    def _validate_status(status: Any) -> str:
        clean = str(status or "").strip()
        if clean not in VALID_WRONG_STATUSES:
            raise WrongQuestionValidationError(
                f"無效的錯題狀態：{status!r}（僅允許 {', '.join(VALID_WRONG_STATUSES)}）"
            )
        return clean

    @staticmethod
    def _resolve_ref(
        items: Dict[str, Dict[str, Any]],
        *,
        wrong_id: Optional[str] = None,
        exam_id: Optional[str] = None,
        question_id: Optional[str] = None,
        question_ref: Optional[str] = None,
    ) -> Optional[str]:
        if question_ref:
            ref = str(question_ref).strip()
            return ref if ref in items else None
        if exam_id and question_id:
            try:
                ref = make_question_ref(exam_id, question_id)
            except ValueError:
                return None
            return ref if ref in items else None
        if wrong_id:
            target = str(wrong_id).strip()
            if target in items:
                return target
            for ref, entry in items.items():
                if entry.get("wrong_id") == target:
                    return ref
        return None

    # ==================== 新增與去重累計 ====================

    def record_wrong_question(
        self,
        exam_id: str,
        question_id: str,
        *,
        subject: str = "",
        exam_filename: str = "",
        topic: str = "",
        question_data: Optional[Dict[str, Any]] = None,
        last_user_answer: Any = "",
        mistake_reason: str = "",
        notes: str = "",
        status: Optional[str] = None,
        question_source: str = "past_exam",
        workspace_id: Optional[str] = None,
        ai_set_id: Optional[str] = None,
        correct_answer: str = "",
        ai_explanation: str = "",
        solution_steps: Optional[List[str]] = None,
        error_reasons: Optional[List[str]] = None,
        missing_key_points: Optional[List[str]] = None,
        concepts: Optional[List[str]] = None,
        material_sources: Optional[List[Dict[str, Any]]] = None,
        question_version: Optional[str] = None,
        teacher_style_id: Optional[str] = None,
        teacher_style_version: Optional[int] = None,
        last_grading_result: Optional[Dict[str, Any]] = None,
        practiced_at: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        chapter_name: str = "",
        concept_ids: Optional[List[str]] = None,
        taxonomy: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """記錄答錯題目（支援原始考古題與 AI 生成題，以 question_ref 去重累計）：

        - 以 (exam_id, question_id) 唯一識別（AI 生成題使用 exam_id='ai_set_<set_id>'）。
        - 首次答錯：建立新紀錄（wrong_count=1，預設狀態「待複習」）。
        - 重複答錯：不新增重複紀錄，累加 wrong_count、更新作答與錯因細節及時間戳；
          若原本為「已掌握」則自動重開為「待複習」。
        """
        try:
            q_ref = make_question_ref(exam_id, question_id)
        except ValueError as exc:
            raise WrongQuestionValidationError(str(exc)) from exc

        clean_source = str(question_source or "past_exam").strip()
        if clean_source not in VALID_QUESTION_SOURCES:
            raise WrongQuestionValidationError(
                f"無效的 question_source：{question_source!r}（僅允許 {', '.join(VALID_QUESTION_SOURCES)}）"
            )

        clean_ws: Optional[str] = None
        if workspace_id is not None:
            ws_str = str(workspace_id).strip()
            clean_ws = ws_str if ws_str else None

        eid = exam_id.strip()
        qid = question_id.strip()
        resolved_status = self._validate_status(status) if status is not None else None
        clean_reason = str(mistake_reason or "").strip()
        clean_notes = str(notes or "").strip()
        clean_subject = str(subject or "").strip()
        clean_filename = str(exam_filename or "").strip()
        clean_topic = str(topic or "").strip()
        raw_user_answer = copy.deepcopy(last_user_answer)
        clean_answer = str(last_user_answer or "").strip() if not isinstance(last_user_answer, bool) else str(last_user_answer)
        clean_correct_answer = str(correct_answer or "").strip()
        clean_ai_explanation = str(ai_explanation or "").strip()
        clean_steps = [str(s).strip() for s in (solution_steps or []) if str(s).strip()] if solution_steps is not None else None
        clean_err_reasons = [str(e).strip() for e in (error_reasons or []) if str(e).strip()] if error_reasons is not None else None
        clean_missing_pts = [str(m).strip() for m in (missing_key_points or []) if str(m).strip()] if missing_key_points is not None else None
        clean_concepts = [str(c).strip() for c in (concepts or []) if str(c).strip()] if concepts is not None else None
        clean_mat_sources = copy.deepcopy(material_sources) if material_sources is not None else None
        clean_q_ver = str(question_version or "").strip() or None
        clean_style_id = str(teacher_style_id or "").strip() or None
        clean_ai_set_id = str(ai_set_id or "").strip() or None
        clean_grading = copy.deepcopy(last_grading_result) if isinstance(last_grading_result, dict) else None

        # 驗證並標準化彈性分類欄位（絕不對未分類題目捏造分類）
        tax_resolved = self._resolve_and_validate_taxonomy(
            subject=clean_subject,
            workspace_id=clean_ws,
            subject_id=subject_id,
            chapter_id=chapter_id,
            chapter_name=chapter_name,
            concept_ids=concept_ids,
            concepts=clean_concepts,
            taxonomy=taxonomy,
            is_user_edit=False,
        )
        if tax_resolved["subject"]:
            clean_subject = tax_resolved["subject"]
        clean_sid = tax_resolved["subject_id"]
        clean_chid = tax_resolved["chapter_id"]
        clean_chname = tax_resolved["chapter_name"]
        clean_cids = tax_resolved["concept_ids"]
        clean_taxonomy = tax_resolved["taxonomy"]
        if tax_resolved["concepts"] is not None:
            clean_concepts = tax_resolved["concepts"]

        with self._lock:
            doc = self._load_doc()
            items: Dict[str, Dict[str, Any]] = doc["items"]
            now = utc_now_iso()
            effective_practiced_at = str(practiced_at or now).strip() if practiced_at is not None else None

            existing = items.get(q_ref)
            if existing is not None:
                entry = copy.deepcopy(existing)
                entry.setdefault("classification_history", [])
                user_locked = bool((entry.get("taxonomy") or {}).get("is_user_locked"))

                entry["wrong_count"] = int(entry.get("wrong_count", 1)) + 1
                entry["last_user_answer"] = clean_answer
                entry["original_user_answer"] = raw_user_answer
                entry["last_wrong_at"] = now
                entry["updated_at"] = now
                if effective_practiced_at is not None:
                    entry["last_practiced_at"] = effective_practiced_at

                if not user_locked:
                    if clean_subject:
                        entry["subject"] = clean_subject
                    if clean_topic:
                        entry["topic"] = clean_topic
                    if clean_sid is not None:
                        entry["subject_id"] = clean_sid
                    if clean_chid is not None:
                        entry["chapter_id"] = clean_chid
                    if clean_chname:
                        entry["chapter_name"] = clean_chname
                    if clean_cids:
                        entry["concept_ids"] = list(clean_cids)
                    if clean_taxonomy is not None:
                        entry["taxonomy"] = copy.deepcopy(clean_taxonomy)
                    if clean_concepts is not None:
                        entry["concepts"] = clean_concepts
                if clean_filename:
                    entry["exam_filename"] = clean_filename
                if question_data:
                    entry["snapshot"] = build_question_snapshot(question_data)
                if clean_reason:
                    entry["mistake_reason"] = clean_reason
                if clean_notes:
                    entry["notes"] = clean_notes

                entry["question_source"] = entry.get("question_source") or clean_source
                if clean_ws is not None:
                    entry["workspace_id"] = clean_ws
                if clean_ai_set_id is not None:
                    entry["ai_set_id"] = clean_ai_set_id
                if clean_correct_answer:
                    entry["correct_answer"] = clean_correct_answer
                if clean_ai_explanation:
                    entry["ai_explanation"] = clean_ai_explanation
                if clean_steps is not None:
                    entry["solution_steps"] = clean_steps
                if clean_err_reasons is not None:
                    entry["error_reasons"] = clean_err_reasons
                if clean_missing_pts is not None:
                    entry["missing_key_points"] = clean_missing_pts
                if clean_mat_sources is not None:
                    entry["material_sources"] = clean_mat_sources
                if clean_q_ver is not None:
                    entry["question_version"] = clean_q_ver
                if clean_style_id is not None:
                    entry["teacher_style_id"] = clean_style_id
                if teacher_style_version is not None:
                    entry["teacher_style_version"] = teacher_style_version
                if clean_grading is not None:
                    entry["last_grading_result"] = clean_grading

                if resolved_status is not None:
                    entry["status"] = resolved_status
                elif entry.get("status") == "已掌握":
                    entry["status"] = "待複習"

                items[q_ref] = entry
                self._save_doc(doc)
                return {
                    "created": False,
                    "item": copy.deepcopy(entry),
                }

            snapshot = build_question_snapshot(question_data)
            new_entry = {
                "wrong_id": str(uuid.uuid4()),
                "question_ref": q_ref,
                "exam_id": eid,
                "question_id": qid,
                "question_source": clean_source,
                "workspace_id": clean_ws,
                "ai_set_id": clean_ai_set_id,
                "subject": clean_subject,
                "subject_id": clean_sid,
                "chapter_id": clean_chid,
                "chapter_name": clean_chname,
                "concept_ids": list(clean_cids),
                "taxonomy": copy.deepcopy(clean_taxonomy),
                "classification_history": [],
                "exam_filename": clean_filename,
                "topic": clean_topic,
                "snapshot": snapshot,
                "wrong_count": 1,
                "retry_count": 0,
                "correct_retry_count": 0,
                "last_user_answer": clean_answer,
                "original_user_answer": raw_user_answer,
                "correct_answer": clean_correct_answer,
                "ai_explanation": clean_ai_explanation,
                "solution_steps": clean_steps or [],
                "error_reasons": clean_err_reasons or [],
                "missing_key_points": clean_missing_pts or [],
                "concepts": clean_concepts or [],
                "material_sources": clean_mat_sources or [],
                "question_version": clean_q_ver,
                "teacher_style_id": clean_style_id,
                "teacher_style_version": teacher_style_version,
                "last_grading_result": clean_grading,
                "mistake_reason": clean_reason,
                "notes": clean_notes,
                "status": resolved_status or "待複習",
                "created_at": now,
                "updated_at": now,
                "last_wrong_at": now,
                "last_practiced_at": effective_practiced_at,
            }
            items[q_ref] = new_entry
            self._save_doc(doc)
            return {
                "created": True,
                "item": copy.deepcopy(new_entry),
            }

    # 語意別名，方便上層呼叫
    add_wrong_question = record_wrong_question

    def record_ai_wrong_question(
        self,
        *,
        question: Dict[str, Any],
        grading_result: Dict[str, Any],
        notes: str = "",
    ) -> Dict[str, Any]:
        """嚴格把關 AI 個人化練習錯題入庫（服務層強制三重守衛）：

        僅當以下三項條件「同時成立」才允許建立或更新正式錯題：
        1. grading_result['status'] == 'graded'
        2. grading_result['is_correct'] is False
        3. grading_result['eligible_for_wrong_book'] is True
        凡 needs_review 或答對皆嚴格拒絕入庫，確保零污染。
        """
        if not isinstance(question, dict):
            raise WrongQuestionValidationError("question 必須為 dict")
        if not isinstance(grading_result, dict):
            raise WrongQuestionValidationError("grading_result 必須為 dict")

        if (
            grading_result.get("status") != "graded"
            or grading_result.get("is_correct") is not False
            or grading_result.get("eligible_for_wrong_book") is not True
        ):
            raise WrongQuestionValidationError(
                "未通過正式錯題入庫條件：僅 status='graded'、is_correct=False 且 eligible_for_wrong_book=True 的作答可加入錯題管理"
            )

        ai_set_id = str(question.get("set_id") or "").strip()
        ai_qid = str(question.get("ai_question_id") or question.get("question_id") or "").strip()
        if not ai_set_id or not ai_qid:
            raise WrongQuestionValidationError("AI 題目缺少 set_id 或 ai_question_id，無法建立錯題紀錄")

        container_exam_id = f"ai_set_{ai_set_id}"
        concepts = list(grading_result.get("concepts") or question.get("concepts") or [])
        primary_topic = concepts[0] if concepts else str(question.get("primary_topic") or "").strip()
        error_reasons = list(grading_result.get("error_reasons") or [])
        missing_pts = list(grading_result.get("missing_key_points") or [])
        auto_reason = "；".join(error_reasons) if error_reasons else (
            f"缺少關鍵概念：{'；'.join(missing_pts)}" if missing_pts else ""
        )
        mat_sources = copy.deepcopy(
            grading_result.get("material_citations") or question.get("material_citations") or []
        )

        q_tax = question.get("taxonomy") if isinstance(question.get("taxonomy"), dict) else None
        q_subject_id = question.get("subject_id") or (q_tax.get("subject_id") if q_tax else None)
        q_chapter_id = question.get("chapter_id") or (q_tax.get("chapter_id") if q_tax else None)
        q_chapter_name = str(
            question.get("chapter_name")
            or question.get("chapter")
            or (q_tax.get("chapter_name") if q_tax else "")
            or ""
        ).strip()
        q_concept_ids = (
            list(question.get("concept_ids") or [])
            if isinstance(question.get("concept_ids"), list)
            else (list(q_tax.get("concept_ids") or []) if q_tax else None)
        )

        return self.record_wrong_question(
            container_exam_id,
            ai_qid,
            subject=str(question.get("subject") or "").strip(),
            exam_filename=f"AI 練習題組 ({ai_set_id[:8]})",
            topic=primary_topic,
            question_data=question,
            last_user_answer=grading_result.get("user_answer"),
            mistake_reason=auto_reason,
            notes=notes,
            question_source="ai_generated",
            workspace_id=question.get("workspace_id"),
            ai_set_id=ai_set_id,
            correct_answer=str(grading_result.get("correct_answer") or question.get("correct_answer") or "").strip(),
            ai_explanation=str(
                grading_result.get("explanation")
                or grading_result.get("detailed_explanation")
                or question.get("explanation")
                or ""
            ).strip(),
            solution_steps=list(grading_result.get("solution_steps") or question.get("solution_steps") or []),
            error_reasons=error_reasons,
            missing_key_points=missing_pts,
            concepts=concepts,
            material_sources=mat_sources,
            question_version=question.get("generation_version"),
            teacher_style_id=question.get("style_profile_id"),
            teacher_style_version=question.get("style_profile_version"),
            last_grading_result=grading_result,
            practiced_at=grading_result.get("graded_at") or utc_now_iso(),
            subject_id=q_subject_id,
            chapter_id=q_chapter_id,
            chapter_name=q_chapter_name,
            concept_ids=q_concept_ids,
            taxonomy=copy.deepcopy(q_tax) if q_tax else None,
        )

    # ==================== 查詢與篩選 ====================

    def get_wrong_question(
        self,
        exam_id: str,
        question_id: str,
    ) -> Optional[Dict[str, Any]]:
        """依複合鍵 (exam_id, question_id) 查詢單筆錯題"""
        try:
            q_ref = make_question_ref(exam_id, question_id)
        except ValueError:
            return None
        with self._lock:
            doc = self._load_doc()
            entry = doc["items"].get(q_ref)
            return copy.deepcopy(entry) if entry is not None else None

    def get_wrong_question_by_id(self, wrong_id: str) -> Optional[Dict[str, Any]]:
        """依 wrong_id（或 question_ref）查詢單筆錯題"""
        with self._lock:
            doc = self._load_doc()
            ref = self._resolve_ref(doc["items"], wrong_id=wrong_id)
            if ref is None:
                return None
            return copy.deepcopy(doc["items"][ref])

    def list_wrong_questions(
        self,
        *,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_id: Optional[str] = None,
        status: Optional[str] = None,
        statuses: Optional[Tuple[str, ...]] = None,
        question_type: Optional[str] = None,
        exam_id: Optional[str] = None,
        topic: Optional[str] = None,
        question_source: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """查詢並篩選錯題清單（依 updated_at 降冪、question_ref 升冪穩定排序；支援來源、正式分類 ID 與 Workspace 嚴格隔離）"""
        if status is not None:
            self._validate_status(status)
        if statuses is not None:
            for st in statuses:
                self._validate_status(st)
        if question_source is not None and question_source not in VALID_QUESTION_SOURCES:
            raise WrongQuestionValidationError(f"無效的 question_source：{question_source!r}")

        clean_subject = str(subject or "").strip()
        clean_sid = str(subject_id or "").strip() or None
        clean_chid = str(chapter_id or "").strip() or None
        clean_cid = str(concept_id or "").strip() or None
        clean_qtype = str(question_type or "").strip()
        clean_eid = str(exam_id or "").strip()
        clean_topic = str(topic or "").strip()
        ws_filter = str(workspace_id).strip() if isinstance(workspace_id, str) and workspace_id.strip() else None
        resolver = TaxonomyResolver(self._taxonomy_service) if (clean_subject or clean_sid) else None

        with self._lock:
            doc = self._load_doc()
            results: List[Dict[str, Any]] = []
            for entry in doc["items"].values():
                entry_source = entry.get("question_source") or "past_exam"
                entry_ws = entry.get("workspace_id")
                if question_source is not None and entry_source != question_source:
                    continue
                if global_only and entry_ws is not None:
                    continue
                if ws_filter is not None and entry_ws != ws_filter:
                    continue

                entry_tax = entry.get("taxonomy") if isinstance(entry.get("taxonomy"), dict) else {}
                entry_sid = entry.get("subject_id") or entry_tax.get("subject_id")
                entry_chid = entry.get("chapter_id") or entry_tax.get("chapter_id")
                entry_cids = list(entry.get("concept_ids") or entry_tax.get("concept_ids") or [])

                if clean_sid is not None or clean_subject:
                    if resolver is not None:
                        if not resolver.is_subject_match(
                            subject_a=clean_subject,
                            subject_b=str(entry.get("subject") or ""),
                            subject_id_a=clean_sid,
                            subject_id_b=entry_sid,
                            workspace_id=entry_ws,
                        ):
                            continue
                    elif clean_subject and entry.get("subject", "").strip() != clean_subject:
                        continue
                if clean_chid is not None and entry_chid != clean_chid:
                    continue
                if clean_cid is not None and clean_cid not in entry_cids:
                    continue
                if status is not None and entry.get("status") != status:
                    continue
                if statuses is not None and entry.get("status") not in statuses:
                    continue
                if clean_eid and entry.get("exam_id") != clean_eid:
                    continue
                snap = entry.get("snapshot") or {}
                if clean_qtype and snap.get("question_type", "").strip() != clean_qtype:
                    continue
                if clean_topic:
                    low_t = clean_topic.lower()
                    topic_match = (
                        low_t in str(entry.get("topic", "")).lower()
                        or low_t in str(entry.get("chapter_name", "")).lower()
                        or any(low_t in str(c).lower() for c in (entry.get("concepts") or []))
                    )
                    if not topic_match:
                        continue
                copied = copy.deepcopy(entry)
                copied.setdefault("question_source", "past_exam")
                copied.setdefault("workspace_id", None)
                copied.setdefault("subject_id", entry_sid)
                copied.setdefault("chapter_id", entry_chid)
                copied.setdefault("chapter_name", str(entry.get("chapter_name") or entry_tax.get("chapter_name") or ""))
                copied.setdefault("concept_ids", entry_cids)
                copied.setdefault("classification_history", [])
                results.append(copied)

            results.sort(key=lambda x: str(x.get("question_ref", "")))
            results.sort(key=lambda x: str(x.get("updated_at", "")), reverse=True)
            return results

    # ==================== 修改、重練更新與刪除 ====================

    def update_wrong_question(
        self,
        identifier: str,
        *,
        mistake_reason: Optional[str] = None,
        notes: Optional[str] = None,
        status: Optional[str] = None,
        topic: Optional[str] = None,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        chapter_name: Optional[str] = None,
        concept_ids: Optional[List[str]] = None,
        concepts: Optional[List[str]] = None,
        taxonomy: Optional[Dict[str, Any]] = None,
        clear_chapter: bool = False,
        clear_concepts: bool = False,
    ) -> Dict[str, Any]:
        """更新錯題之錯因、筆記、複習狀態、考點標籤或正式分類（手動修改分類時保留 classification_history 並鎖定避免被自動覆蓋）"""
        validated_status = self._validate_status(status) if status is not None else None
        has_classification_edit = any(
            x is not None
            for x in (subject, subject_id, chapter_id, chapter_name, concept_ids, concepts, taxonomy)
        ) or clear_chapter or clear_concepts

        with self._lock:
            doc = self._load_doc()
            ref = self._resolve_ref(doc["items"], wrong_id=identifier)
            if ref is None:
                raise WrongQuestionNotFoundError(f"找不到指定的錯題紀錄：{identifier}")

            entry = copy.deepcopy(doc["items"][ref])
            entry.setdefault("classification_history", [])
            changed = False

            if mistake_reason is not None:
                clean_reason = str(mistake_reason).strip()
                if entry.get("mistake_reason", "") != clean_reason:
                    entry["mistake_reason"] = clean_reason
                    changed = True

            if notes is not None:
                clean_notes = str(notes).strip()
                if entry.get("notes", "") != clean_notes:
                    entry["notes"] = clean_notes
                    changed = True

            if validated_status is not None and entry.get("status") != validated_status:
                entry["status"] = validated_status
                changed = True

            before_cls = {
                "subject": entry.get("subject", ""),
                "subject_id": entry.get("subject_id"),
                "chapter_id": entry.get("chapter_id"),
                "chapter_name": entry.get("chapter_name", ""),
                "concept_ids": list(entry.get("concept_ids") or []),
                "concepts": list(entry.get("concepts") or []),
                "topic": entry.get("topic", ""),
            }

            if topic is not None:
                clean_topic = str(topic).strip()
                if entry.get("topic", "") != clean_topic:
                    entry["topic"] = clean_topic
                    changed = True

            if has_classification_edit:
                next_subj = subject if subject is not None else entry.get("subject", "")
                next_sid = subject_id if subject_id is not None else entry.get("subject_id")
                if clear_chapter:
                    next_chid: Optional[str] = None
                    next_chname = ""
                else:
                    next_chid = chapter_id if chapter_id is not None else entry.get("chapter_id")
                    next_chname = chapter_name if chapter_name is not None else entry.get("chapter_name", "")
                if clear_concepts:
                    next_cids: List[str] = []
                    next_cnames: List[str] = []
                else:
                    next_cids = concept_ids if concept_ids is not None else list(entry.get("concept_ids") or [])
                    next_cnames = concepts if concepts is not None else list(entry.get("concepts") or [])

                tax_res = self._resolve_and_validate_taxonomy(
                    subject=str(next_subj or ""),
                    workspace_id=entry.get("workspace_id"),
                    subject_id=next_sid,
                    chapter_id=next_chid,
                    chapter_name=str(next_chname or ""),
                    concept_ids=next_cids,
                    concepts=next_cnames,
                    taxonomy=taxonomy,
                    is_user_edit=True,
                )
                entry["subject"] = tax_res["subject"]
                entry["subject_id"] = tax_res["subject_id"]
                entry["chapter_id"] = tax_res["chapter_id"]
                entry["chapter_name"] = tax_res["chapter_name"]
                entry["concept_ids"] = list(tax_res["concept_ids"])
                if tax_res["concepts"] is not None:
                    entry["concepts"] = list(tax_res["concepts"])
                elif clear_concepts:
                    entry["concepts"] = []
                entry["taxonomy"] = copy.deepcopy(tax_res["taxonomy"])
                if topic is None and entry.get("concepts"):
                    entry["topic"] = entry["concepts"][0]
                elif topic is None and clear_concepts:
                    entry["topic"] = ""
                changed = True

            after_cls = {
                "subject": entry.get("subject", ""),
                "subject_id": entry.get("subject_id"),
                "chapter_id": entry.get("chapter_id"),
                "chapter_name": entry.get("chapter_name", ""),
                "concept_ids": list(entry.get("concept_ids") or []),
                "concepts": list(entry.get("concepts") or []),
                "topic": entry.get("topic", ""),
            }

            if changed:
                now = utc_now_iso()
                if (has_classification_edit or topic is not None) and before_cls != after_cls:
                    entry["classification_history"].append({
                        "before": before_cls,
                        "after": after_cls,
                        "updated_at": now,
                        "source": "user",
                    })
                entry["updated_at"] = now
                doc["items"][ref] = entry
                self._save_doc(doc)

            return copy.deepcopy(entry)

    def update_wrong_classification(
        self,
        identifier: str,
        *,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        chapter_name: Optional[str] = None,
        concept_ids: Optional[List[str]] = None,
        concepts: Optional[List[str]] = None,
        topic: Optional[str] = None,
        clear_chapter: bool = False,
        clear_concepts: bool = False,
    ) -> Dict[str, Any]:
        """使用者手動修改錯題分類（強制記錄變更歷程與鎖定保護，嚴格防範跨科／跨資料夾綁定）"""
        return self.update_wrong_question(
            identifier,
            subject=subject,
            subject_id=subject_id,
            chapter_id=chapter_id,
            chapter_name=chapter_name,
            concept_ids=concept_ids,
            concepts=concepts,
            topic=topic,
            clear_chapter=clear_chapter,
            clear_concepts=clear_concepts,
        )

    def update_status(self, identifier: str, status: str) -> Dict[str, Any]:
        """修改錯題複習狀態（待複習／複習中／已掌握）"""
        return self.update_wrong_question(identifier, status=status)

    def record_retry_outcome(
        self,
        exam_id: str,
        question_id: str,
        *,
        is_correct: Optional[bool],
        user_answer: Optional[Any] = None,
        mistake_reason: Optional[str] = None,
        notes: Optional[str] = None,
        auto_update_status: bool = True,
        ai_grading_result: Optional[Dict[str, Any]] = None,
        error_reasons: Optional[List[str]] = None,
        missing_key_points: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """於錯題重新練習後更新統計與複習狀態（絕不刪除歷史紀錄）：

        - is_correct is True：累加 retry_count 與 correct_retry_count；若狀態為「待複習」且 auto_update_status=True，推進為「複習中」。
        - is_correct is False：累加 retry_count 與 wrong_count，更新 last_user_answer／last_wrong_at；若原本「已掌握」則重開為「待複習」。
        - is_correct is None（未評估／needs_review）：不誤判對錯亦不變更 wrong_count、retry_count 與狀態。
        """
        if is_correct is not None and not isinstance(is_correct, bool):
            raise WrongQuestionValidationError(f"is_correct 必須為 bool 或 None：{is_correct!r}")

        try:
            q_ref = make_question_ref(exam_id, question_id)
        except ValueError as exc:
            raise WrongQuestionValidationError(str(exc)) from exc

        with self._lock:
            doc = self._load_doc()
            existing = doc["items"].get(q_ref)
            if existing is None:
                return None

            entry = copy.deepcopy(existing)
            now = utc_now_iso()
            entry["last_practiced_at"] = now
            entry["updated_at"] = now

            if user_answer is not None:
                entry["original_user_answer"] = copy.deepcopy(user_answer)
                entry["last_user_answer"] = (
                    str(user_answer) if isinstance(user_answer, bool) else str(user_answer).strip()
                )
            if mistake_reason is not None and str(mistake_reason).strip():
                entry["mistake_reason"] = str(mistake_reason).strip()
            if notes is not None and str(notes).strip():
                entry["notes"] = str(notes).strip()

            if is_correct is True:
                entry["retry_count"] = int(entry.get("retry_count", 0)) + 1
                entry["correct_retry_count"] = int(entry.get("correct_retry_count", 0)) + 1
                if isinstance(ai_grading_result, dict):
                    entry["last_grading_result"] = copy.deepcopy(ai_grading_result)
                if auto_update_status and entry.get("status") == "待複習":
                    entry["status"] = "複習中"
            elif is_correct is False:
                entry["retry_count"] = int(entry.get("retry_count", 0)) + 1
                entry["wrong_count"] = int(entry.get("wrong_count", 1)) + 1
                entry["last_wrong_at"] = now
                if isinstance(ai_grading_result, dict):
                    entry["last_grading_result"] = copy.deepcopy(ai_grading_result)
                if error_reasons is not None:
                    entry["error_reasons"] = [str(e).strip() for e in error_reasons if str(e).strip()]
                if missing_key_points is not None:
                    entry["missing_key_points"] = [str(m).strip() for m in missing_key_points if str(m).strip()]
                if auto_update_status and entry.get("status") == "已掌握":
                    entry["status"] = "待複習"

            doc["items"][q_ref] = entry
            self._save_doc(doc)
            return copy.deepcopy(entry)

    def delete_wrong_question(self, identifier: str) -> Dict[str, Any]:
        """刪除單筆錯題紀錄（絕不影響原始 ExamService／QuestionService 題目資料）"""
        with self._lock:
            doc = self._load_doc()
            ref = self._resolve_ref(doc["items"], wrong_id=identifier)
            if ref is None:
                raise WrongQuestionNotFoundError(f"找不到欲刪除的錯題紀錄：{identifier}")

            removed = doc["items"].pop(ref)
            self._save_doc(doc)
            return {
                "deleted": True,
                "wrong_id": removed.get("wrong_id"),
                "question_ref": ref,
            }

    def get_summary_stats(
        self,
        subject: Optional[str] = None,
        *,
        question_source: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> Dict[str, Any]:
        """回傳錯題數量統計（總數、各狀態分布、各科目分布、各來源分布；支援 Workspace 嚴格隔離）"""
        items = self.list_wrong_questions(
            subject=subject,
            question_source=question_source,
            workspace_id=workspace_id,
            global_only=global_only,
        )
        by_status = {st: 0 for st in VALID_WRONG_STATUSES}
        by_subject: Dict[str, int] = {}
        by_source: Dict[str, int] = {src: 0 for src in VALID_QUESTION_SOURCES}
        for item in items:
            st = item.get("status", "待複習")
            if st in by_status:
                by_status[st] += 1
            sub = item.get("subject") or "未分類科目"
            by_subject[sub] = by_subject.get(sub, 0) + 1
            src = item.get("question_source") or "past_exam"
            if src in by_source:
                by_source[src] += 1
        return {
            "total": len(items),
            "by_status": by_status,
            "by_subject": by_subject,
            "by_source": by_source,
        }
