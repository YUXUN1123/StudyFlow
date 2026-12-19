# src/data/flashcard_service.py
"""StudyFlow 快速複習卡（Flashcards）儲存庫與核心服務。

設計原則：
1. 嚴格透過 UserStorageContext.from_identity(identity) 進行使用者資料隔離：
   - Google 使用者：data/users/<user_id>/flashcards.json
   - 訪客：data/guest_sessions/<guest_session_id>/flashcards.json
   - 無效或缺失身分：安全拒絕寫入並回傳空清單，絕不 fallback 至 data/local/。
2. 支援從「教材」、「StudyNote 筆記」、「錯題本與學習診斷弱點」產生有依據的問答複習卡，
   絕不憑空捏造教材以外的知識。
3. 使用者手動新增或修改的卡片一律標記 user_modified=True，AI 重新生成時絕不覆蓋或刪除。
4. 支援新增、編輯、刪除、依科目與章節篩選、翻面複習狀態與最後複習時間紀錄。
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.data.user_storage_context import (
    UserStorageContext,
    build_user_practice_stack,
    user_storage_scopes,
)

FLASHCARDS_SCHEMA_VERSION = 1
FLASHCARDS_FILENAME = "flashcards.json"

VALID_REVIEW_STATUSES = ("new", "learning", "mastered")
REVIEW_STATUS_LABELS = {
    "new": "未複習",
    "learning": "複習中",
    "mastered": "已掌握",
}
SOURCE_TYPE_LABELS = {
    "material": "教材",
    "study_note": "重點筆記",
    "chapter_review": "章節複習",
    "wrong_question": "錯題強化",
    "diagnosis": "弱點診斷",
    "manual": "手動建立",
}

_FLASHCARD_IO_LOCK = threading.RLock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_store() -> Dict[str, Any]:
    return {
        "schema_version": FLASHCARDS_SCHEMA_VERSION,
        "updated_at": _utc_now_iso(),
        "cards": [],
    }


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".flashcards_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _normalize_card(raw: Dict[str, Any]) -> Dict[str, Any]:
    now = _utc_now_iso()
    status = str(raw.get("review_status") or "new").strip().lower()
    if status not in VALID_REVIEW_STATUSES:
        status = "new"
    return {
        "card_id": str(raw.get("card_id") or "").strip() or f"fc-{uuid.uuid4().hex[:12]}",
        "question": str(raw.get("question") or "").strip(),
        "answer": str(raw.get("answer") or "").strip(),
        "subject": str(raw.get("subject") or "").strip() or "未分類科目",
        "chapter": str(raw.get("chapter") or "").strip() or "一般章節",
        "source_type": str(raw.get("source_type") or "manual").strip(),
        "source_id": str(raw.get("source_id") or "").strip(),
        "source_label": str(raw.get("source_label") or "手動建立").strip(),
        "review_status": status,
        "review_count": max(0, int(raw.get("review_count") or 0)),
        "last_reviewed_at": str(raw.get("last_reviewed_at") or "").strip() or None,
        "user_modified": bool(raw.get("user_modified", False)),
        "dedup_key": str(raw.get("dedup_key") or "").strip(),
        "created_at": str(raw.get("created_at") or "").strip() or now,
        "updated_at": str(raw.get("updated_at") or "").strip() or now,
    }


class FlashcardRepository:
    """使用者專屬複習卡 JSON 儲存庫（原子寫入 + 嚴格隔離）。"""

    def __init__(
        self,
        identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> None:
        self._ctx = UserStorageContext.from_identity(identity, base_data_dir=base_data_dir)
        self._path = self._ctx.get_path(FLASHCARDS_FILENAME)

    @property
    def storage_path(self) -> str:
        return self._path

    def _load(self) -> Dict[str, Any]:
        with _FLASHCARD_IO_LOCK:
            if not os.path.isfile(self._path):
                return _empty_store()
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            except Exception:
                return _empty_store()
            if not isinstance(raw, dict) or not isinstance(raw.get("cards"), list):
                return _empty_store()
            return {
                "schema_version": FLASHCARDS_SCHEMA_VERSION,
                "updated_at": str(raw.get("updated_at") or _utc_now_iso()),
                "cards": [_normalize_card(c) for c in raw["cards"] if isinstance(c, dict)],
            }

    def _save(self, store: Dict[str, Any]) -> None:
        store["schema_version"] = FLASHCARDS_SCHEMA_VERSION
        store["updated_at"] = _utc_now_iso()
        _atomic_write_json(self._path, store)

    def list_all(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._load()["cards"])

    def get_card(self, card_id: str) -> Optional[Dict[str, Any]]:
        cid = str(card_id or "").strip()
        if not cid:
            return None
        for c in self._load()["cards"]:
            if c["card_id"] == cid:
                return copy.deepcopy(c)
        return None

    def create_card(
        self,
        *,
        question: str,
        answer: str,
        subject: str = "未分類科目",
        chapter: str = "一般章節",
        source_type: str = "manual",
        source_id: str = "",
        source_label: str = "手動建立",
        user_modified: bool = True,
        dedup_key: str = "",
    ) -> Dict[str, Any]:
        q = str(question or "").strip()
        a = str(answer or "").strip()
        if not q or not a:
            raise ValueError("複習卡的問題與答案皆不可為空")
        card = _normalize_card(
            {
                "question": q,
                "answer": a,
                "subject": subject,
                "chapter": chapter,
                "source_type": source_type,
                "source_id": source_id,
                "source_label": source_label,
                "user_modified": user_modified,
                "dedup_key": dedup_key,
            }
        )
        with _FLASHCARD_IO_LOCK:
            store = self._load()
            store["cards"].insert(0, card)
            self._save(store)
        return copy.deepcopy(card)

    def update_card(
        self,
        card_id: str,
        *,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        subject: Optional[str] = None,
        chapter: Optional[str] = None,
        mark_user_modified: bool = True,
    ) -> Optional[Dict[str, Any]]:
        cid = str(card_id or "").strip()
        if not cid:
            return None
        with _FLASHCARD_IO_LOCK:
            store = self._load()
            for idx, c in enumerate(store["cards"]):
                if c["card_id"] == cid:
                    if question is not None:
                        q = str(question).strip()
                        if not q:
                            raise ValueError("問題不可為空")
                        c["question"] = q
                    if answer is not None:
                        a = str(answer).strip()
                        if not a:
                            raise ValueError("答案不可為空")
                        c["answer"] = a
                    if subject is not None and str(subject).strip():
                        c["subject"] = str(subject).strip()
                    if chapter is not None and str(chapter).strip():
                        c["chapter"] = str(chapter).strip()
                    if mark_user_modified:
                        c["user_modified"] = True
                    c["updated_at"] = _utc_now_iso()
                    store["cards"][idx] = c
                    self._save(store)
                    return copy.deepcopy(c)
        return None

    def delete_card(self, card_id: str) -> bool:
        cid = str(card_id or "").strip()
        if not cid:
            return False
        with _FLASHCARD_IO_LOCK:
            store = self._load()
            before = len(store["cards"])
            store["cards"] = [c for c in store["cards"] if c["card_id"] != cid]
            if len(store["cards"]) == before:
                return False
            self._save(store)
            return True

    def record_review(self, card_id: str, status: str) -> Optional[Dict[str, Any]]:
        cid = str(card_id or "").strip()
        st = str(status or "").strip().lower()
        if st not in VALID_REVIEW_STATUSES:
            raise ValueError(f"不支援的複習狀態：{status}")
        now = _utc_now_iso()
        with _FLASHCARD_IO_LOCK:
            store = self._load()
            for idx, c in enumerate(store["cards"]):
                if c["card_id"] == cid:
                    c["review_status"] = st
                    c["review_count"] = int(c.get("review_count") or 0) + 1
                    c["last_reviewed_at"] = now
                    c["updated_at"] = now
                    store["cards"][idx] = c
                    self._save(store)
                    return copy.deepcopy(c)
        return None

    def upsert_generated_cards(
        self,
        generated_cards: List[Dict[str, Any]],
        *,
        source_type: str,
        source_id: str,
    ) -> Dict[str, Any]:
        """寫入 AI／系統產生的複習卡，嚴格保護所有 user_modified=True 的卡片不被覆蓋或刪除。"""
        with _FLASHCARD_IO_LOCK:
            store = self._load()
            existing_cards = store["cards"]

            # 1. 保留所有其他來源的卡片 + 同來源但已被使用者手動修改的卡片
            kept_cards: List[Dict[str, Any]] = []
            protected_dedup_keys = set()
            protected_count = 0
            for c in existing_cards:
                same_source = (
                    c.get("source_type") == source_type
                    and str(c.get("source_id") or "") == str(source_id or "")
                )
                if not same_source:
                    kept_cards.append(c)
                elif c.get("user_modified"):
                    kept_cards.append(c)
                    protected_count += 1
                    if c.get("dedup_key"):
                        protected_dedup_keys.add(c["dedup_key"])
                # 同來源且未被使用者修改的舊 AI 卡片會被新生成結果平滑替換

            added_cards: List[Dict[str, Any]] = []
            for raw in generated_cards:
                if not isinstance(raw, dict):
                    continue
                q = str(raw.get("question") or "").strip()
                a = str(raw.get("answer") or "").strip()
                if not q or not a:
                    continue
                dkey = str(raw.get("dedup_key") or "").strip()
                if dkey and dkey in protected_dedup_keys:
                    # 該題目已被使用者手動修改，絕不覆蓋亦不重複新增
                    continue
                card = _normalize_card(
                    {
                        **raw,
                        "source_type": source_type,
                        "source_id": source_id,
                        "user_modified": False,
                    }
                )
                added_cards.append(card)

            store["cards"] = added_cards + kept_cards
            self._save(store)
            return {
                "added_count": len(added_cards),
                "protected_user_modified_count": protected_count,
                "cards": copy.deepcopy(added_cards),
            }


def _extract_json_cards_from_llm_text(raw_text: str) -> List[Dict[str, str]]:
    """從 LLM 回應中安全解析 JSON 陣列（容錯 markdown code fence）。"""
    text = str(raw_text or "").strip()
    if not text:
        return []
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        data = json.loads(text)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    out: List[Dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question") or item.get("front") or "").strip()
        a = str(item.get("answer") or item.get("back") or "").strip()
        ch = str(item.get("chapter") or "").strip()
        if q and a:
            out.append({"question": q, "answer": a, "chapter": ch})
    return out


def _deterministic_cards_from_text(
    text: str,
    *,
    subject: str,
    chapter: str,
    max_cards: int = 5,
) -> List[Dict[str, str]]:
    """當無可用 LLM 或做為嚴格依據原文之萃取時，從真實段落切出問答卡（絕不捏造原文外的知識）。"""
    lines = [ln.strip() for ln in str(text or "").splitlines() if len(ln.strip()) >= 12]
    cards: List[Dict[str, str]] = []
    for idx, ln in enumerate(lines):
        if len(cards) >= max_cards:
            break
        # 優先辨識「概念：定義」或「標題 - 說明」格式
        sep_match = re.match(r"^([^：:\-—]{2,40})[：:\-—]\s*(.{8,300})$", ln)
        if sep_match:
            term = sep_match.group(1).strip("•*-#0123456789. ")
            desc = sep_match.group(2).strip()
            if term and desc:
                cards.append(
                    {
                        "question": f"請說明「{term}」的核心定義與重點？",
                        "answer": desc,
                        "chapter": chapter,
                    }
                )
                continue
        if len(ln) >= 20:
            snippet = ln[:260]
            cards.append(
                {
                    "question": f"請複習「{subject} — {chapter}」重點 {idx + 1} 的核心內容：",
                    "answer": snippet,
                    "chapter": chapter,
                }
            )
    return cards


class FlashcardService:
    """快速複習卡業務服務層（整合教材、StudyNote、錯題本與學習診斷）。"""

    @staticmethod
    def _repo(
        identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> Optional[FlashcardRepository]:
        try:
            return FlashcardRepository(identity, base_data_dir=base_data_dir)
        except ValueError:
            return None

    @classmethod
    def list_cards(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        subject: Optional[str] = None,
        chapter: Optional[str] = None,
        review_status: Optional[str] = None,
        base_data_dir: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return []
        cards = repo.list_all()
        subj = str(subject or "").strip()
        chap = str(chapter or "").strip()
        st = str(review_status or "").strip().lower()
        out = []
        for c in cards:
            if subj and subj != "全部科目" and c["subject"] != subj:
                continue
            if chap and chap != "全部章節" and c["chapter"] != chap:
                continue
            if st and st != "all" and c["review_status"] != st:
                continue
            out.append(c)
        return out

    @classmethod
    def list_filter_options(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        subject: Optional[str] = None,
        base_data_dir: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        cards = cls.list_cards(identity, base_data_dir=base_data_dir)
        subjects = sorted({c["subject"] for c in cards if c.get("subject")})
        subj_filter = str(subject or "").strip()
        chapters = sorted(
            {
                c["chapter"]
                for c in cards
                if c.get("chapter")
                and (not subj_filter or subj_filter == "全部科目" or c["subject"] == subj_filter)
            }
        )
        return {"subjects": subjects, "chapters": chapters}

    @classmethod
    def create_card(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        question: str,
        answer: str,
        subject: str = "未分類科目",
        chapter: str = "一般章節",
        source_label: str = "手動建立",
        base_data_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            raise ValueError("缺少有效使用者身分，無法建立複習卡")
        return repo.create_card(
            question=question,
            answer=answer,
            subject=subject,
            chapter=chapter,
            source_type="manual",
            source_id="",
            source_label=source_label,
            user_modified=True,
        )

    @classmethod
    def update_card(
        cls,
        identity: Optional[Dict[str, Any]],
        card_id: str,
        *,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        subject: Optional[str] = None,
        chapter: Optional[str] = None,
        base_data_dir: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return None
        return repo.update_card(
            card_id,
            question=question,
            answer=answer,
            subject=subject,
            chapter=chapter,
            mark_user_modified=True,
        )

    @classmethod
    def delete_card(
        cls,
        identity: Optional[Dict[str, Any]],
        card_id: str,
        *,
        base_data_dir: Optional[str] = None,
    ) -> bool:
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return False
        return repo.delete_card(card_id)

    @classmethod
    def record_review(
        cls,
        identity: Optional[Dict[str, Any]],
        card_id: str,
        status: str,
        *,
        base_data_dir: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return None
        return repo.record_review(card_id, status)

    @classmethod
    def _generate_grounded_pairs(
        cls,
        *,
        source_text: str,
        subject: str,
        chapter: str,
        count: int,
        llm_client: Any = None,
    ) -> Tuple[List[Dict[str, str]], str]:
        """優先透過 LLM 嚴格依據 source_text 生成問答卡；無可用 LLM 時退回原文規則萃取。"""
        clean_text = str(source_text or "").strip()
        if not clean_text:
            return [], "empty_source"

        if llm_client is not None:
            prompt = (
                "你是一位嚴謹的大學教學助教。請「嚴格根據以下教材原文」製作 "
                f"{count} 張繁體中文問答複習卡（Flashcards）。\n"
                "規則：\n"
                "1. 只能使用下方原文中明確出現的知識、定義、公式或觀念，絕對不可自行捏造或補充原文未提及的內容。\n"
                "2. 只輸出 JSON 陣列，格式為："
                '[{"question": "問題", "answer": "簡明精準的答案", "chapter": "章節名稱"}]\n\n'
                f"科目：{subject}\n章節：{chapter}\n\n教材原文：\n{clean_text[:6000]}"
            )
            try:
                resp = llm_client.generate_text(prompt, ai_source="platform")
                if isinstance(resp, dict):
                    raw_out = str(resp.get("text") or resp.get("content") or "")
                else:
                    raw_out = str(resp or "")
                parsed = _extract_json_cards_from_llm_text(raw_out)
                if parsed:
                    return parsed[:count], "llm"
            except Exception:
                pass

        return (
            _deterministic_cards_from_text(
                clean_text,
                subject=subject,
                chapter=chapter,
                max_cards=count,
            ),
            "grounded_extract",
        )

    @classmethod
    def generate_from_material(
        cls,
        identity: Optional[Dict[str, Any]],
        material_id: str,
        *,
        count: int = 5,
        llm_client: Any = None,
        base_data_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """從目前使用者自己的教材產生複習卡。"""
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return {"success": False, "error": "缺少有效使用者身分", "cards": []}

        from src.data.material_service import MaterialService

        with user_storage_scopes(identity, base_data_dir=base_data_dir):
            mat = MaterialService.get_material_by_id(material_id)
            content_rec = MaterialService.get_material_content(material_id) if mat else None

        if not mat:
            return {"success": False, "error": "找不到指定的教材（或無權限存取）", "cards": []}

        subject = str(mat.get("subject") or "未分類科目").strip()
        source_label = str(mat.get("filename") or mat.get("title") or material_id).strip()
        chapter = str(mat.get("chapter") or "教材重點").strip()

        text_parts: List[str] = []
        if isinstance(content_rec, dict):
            if content_rec.get("full_text"):
                text_parts.append(str(content_rec["full_text"]))
            for pg in content_rec.get("pages") or []:
                if isinstance(pg, dict) and pg.get("text"):
                    text_parts.append(str(pg["text"]))
        source_text = "\n".join(text_parts).strip()
        if not source_text:
            return {"success": False, "error": "該教材目前尚無已解析文字內容，請先完成教材解析或 OCR。", "cards": []}

        pairs, mode = cls._generate_grounded_pairs(
            source_text=source_text,
            subject=subject,
            chapter=chapter,
            count=max(1, min(12, int(count))),
            llm_client=llm_client,
        )
        if not pairs:
            return {"success": False, "error": "無法從該教材萃取出足夠的問答重點。", "cards": []}

        payloads = [
            {
                "question": p["question"],
                "answer": p["answer"],
                "subject": subject,
                "chapter": p.get("chapter") or chapter,
                "source_label": f"教材：{source_label}",
                "dedup_key": f"mat::{material_id}::{idx}",
            }
            for idx, p in enumerate(pairs)
        ]
        res = repo.upsert_generated_cards(
            payloads,
            source_type="material",
            source_id=str(material_id),
        )
        return {
            "success": True,
            "mode": mode,
            **res,
        }

    @classmethod
    def generate_from_study_note(
        cls,
        identity: Optional[Dict[str, Any]],
        note_id: str,
        *,
        count: int = 5,
        llm_client: Any = None,
        base_data_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """從目前使用者自己的 StudyNote 重點筆記產生複習卡。"""
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return {"success": False, "error": "缺少有效使用者身分", "cards": []}

        ctx = UserStorageContext.from_identity(identity, base_data_dir=base_data_dir)
        from src.data.study_note_repository import JsonStudyNoteRepository

        note_repo = JsonStudyNoteRepository(storage_dir=ctx.get_path("study_notes", ensure_dir=True))
        bundle = note_repo.load_note(note_id)
        if not isinstance(bundle, dict):
            return {"success": False, "error": "找不到指定的重點筆記", "cards": []}

        note = bundle.get("note") or {}
        subject = str(note.get("subject_name") or note.get("subject") or "未分類科目").strip()
        title = str(note.get("title") or note_id).strip()
        chapter = str(note.get("chapter") or title).strip()

        parts: List[str] = []
        content = bundle.get("user_edited_content") or bundle.get("content") or {}
        if isinstance(content, dict):
            if content.get("summary"):
                parts.append(str(content["summary"]))
            for sec in content.get("sections") or []:
                if isinstance(sec, dict):
                    stitle = str(sec.get("heading") or sec.get("title") or "").strip()
                    sbody = str(sec.get("content") or sec.get("body") or "").strip()
                    if stitle and sbody:
                        parts.append(f"{stitle}：{sbody}")
                    elif sbody:
                        parts.append(sbody)
                    for kp in sec.get("key_points") or []:
                        if isinstance(kp, str) and kp.strip():
                            parts.append(kp.strip())
        source_text = "\n".join(parts).strip()
        if not source_text:
            return {"success": False, "error": "該重點筆記目前沒有可用內容。", "cards": []}

        pairs, mode = cls._generate_grounded_pairs(
            source_text=source_text,
            subject=subject,
            chapter=chapter,
            count=max(1, min(12, int(count))),
            llm_client=llm_client,
        )
        if not pairs:
            return {"success": False, "error": "無法從該筆記產生複習卡。", "cards": []}

        payloads = [
            {
                "question": p["question"],
                "answer": p["answer"],
                "subject": subject,
                "chapter": p.get("chapter") or chapter,
                "source_label": f"筆記：{title}",
                "dedup_key": f"note::{note_id}::{idx}",
            }
            for idx, p in enumerate(pairs)
        ]
        res = repo.upsert_generated_cards(
            payloads,
            source_type="study_note",
            source_id=str(note_id),
        )
        return {"success": True, "mode": mode, **res}

    @classmethod
    def generate_from_wrong_questions_and_diagnosis(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        subject: Optional[str] = None,
        limit: int = 8,
        base_data_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """從目前使用者的錯題本與學習診斷弱點產生個人化加強複習卡。"""
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return {"success": False, "error": "缺少有效使用者身分", "cards": []}

        stack = build_user_practice_stack(identity, base_data_dir=base_data_dir)
        if not stack:
            return {"success": False, "error": "無法載入使用者學習資料", "cards": []}

        wq_service = stack["wrong_service"]
        subj_filter = str(subject or "").strip()
        if subj_filter == "全部科目":
            subj_filter = ""

        wrong_items = wq_service.list_wrong_questions(subject=subj_filter or None)
        payloads: List[Dict[str, Any]] = []
        for idx, item in enumerate(wrong_items[: max(1, int(limit))]):
            if not isinstance(item, dict):
                continue
            raw_snap = item.get("snapshot") if isinstance(item.get("snapshot"), dict) else item.get("question_snapshot")
            snap = raw_snap if isinstance(raw_snap, dict) else {}
            q_text = str(
                item.get("question_text")
                or item.get("question_text_preview")
                or item.get("question_summary")
                or snap.get("question_text")
                or snap.get("stem")
                or ""
            ).strip()
            ans = str(item.get("correct_answer") or snap.get("correct_answer") or "").strip()
            exp = str(item.get("ai_explanation") or item.get("explanation") or item.get("mistake_reason") or "").strip()
            if not q_text:
                continue
            answer_parts = []
            if ans:
                answer_parts.append(f"正確答案：{ans}")
            if exp:
                answer_parts.append(f"解析／錯因：{exp}")
            answer_text = "\n".join(answer_parts) or "請回顧原題並確認解題步驟。"
            item_subj = str(item.get("subject") or subj_filter or "未分類科目").strip()
            item_chap = str(item.get("chapter") or item.get("topic") or "錯題弱點強化").strip()
            qref = str(item.get("question_ref") or f"wq-{idx}")
            payloads.append(
                {
                    "question": f"【錯題強化】{q_text}",
                    "answer": answer_text,
                    "subject": item_subj,
                    "chapter": item_chap,
                    "source_label": f"錯題強化（{item_subj}）",
                    "dedup_key": f"wq::{qref}",
                }
            )

        if not payloads:
            return {
                "success": False,
                "error": "目前沒有可用的錯題紀錄，請先完成練習或累積錯題後再產生加強複習卡。",
                "cards": [],
            }

        res = repo.upsert_generated_cards(
            payloads,
            source_type="wrong_question",
            source_id=subj_filter or "all",
        )
        return {"success": True, "mode": "wrong_question_diagnosis", **res}

    @classmethod
    def generate_from_diagnosis(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        subject: Optional[str] = None,
        workspace_id: Optional[str] = None,
        limit: int = 8,
        diagnosis_service: Any = None,
        base_data_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """從 LearningDiagnosisService 取得使用者個人弱點章節與弱點概念，產生針對性問答複習卡。

        - 嚴格使用者隔離（UserStorageContext）。
        - 無診斷弱點資料時回傳明確空白狀態（empty=True），絕不捏造弱點。
        - 透過 dedup_key 去重，並保護 user_modified=True 的卡片不被覆蓋。
        """
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return {"success": False, "empty": False, "error": "缺少有效使用者身分", "cards": []}

        subj_filter = str(subject or "").strip()
        if subj_filter == "全部科目":
            subj_filter = ""

        if diagnosis_service is None:
            stack = build_user_practice_stack(identity, base_data_dir=base_data_dir)
            if not stack:
                return {"success": False, "empty": False, "error": "無法載入使用者學習資料", "cards": []}
            from src.data.learning_diagnosis_service import LearningDiagnosisService

            diagnosis_service = LearningDiagnosisService(
                practice_service=stack["practice_service"],
                wrong_question_service=stack["wrong_service"],
            )

        report = diagnosis_service.diagnose(
            workspace_id=workspace_id,
            subject=subj_filter or None,
        )

        # 依優先序收集真實弱點項目（優先複習項目 -> 重複弱點 -> 有錯誤之概念與章節）
        raw_items: List[Dict[str, Any]] = []
        seen_keys = set()
        for bucket_name in ("priority_review_items", "repeated_weaknesses", "concept_performance", "chapter_performance"):
            for it in (report.get(bucket_name) or []):
                if not isinstance(it, dict):
                    continue
                ikey = str(it.get("item_key") or "").strip()
                wrong_cnt = int(it.get("wrong_count") or 0)
                acc = it.get("accuracy_rate")
                is_weak = wrong_cnt > 0 or (isinstance(acc, (int, float)) and float(acc) < 0.7)
                if not is_weak:
                    continue
                if ikey and ikey in seen_keys:
                    continue
                if ikey:
                    seen_keys.add(ikey)
                raw_items.append(it)

        if not raw_items:
            return {
                "success": False,
                "empty": True,
                "error": "目前尚無學習診斷弱點資料，請先完成練習並累積批改紀錄後再產生弱點複習卡。",
                "cards": [],
            }

        evidence_store = report.get("evidence_store") or {}
        wrongs_by_id = evidence_store.get("wrongs_by_id") or {}

        payloads: List[Dict[str, Any]] = []
        for idx, it in enumerate(raw_items[: max(1, int(limit))]):
            item_subj = str(it.get("subject") or subj_filter or "未分類科目").strip()
            item_chap = str(it.get("chapter") or "弱點章節").strip()
            concept = str(it.get("concept") or "").strip()
            target_name = concept or item_chap
            ikey = str(it.get("item_key") or f"diag-{idx}").strip()

            err_label = str(it.get("dominant_error_type_label") or it.get("dominant_error_type") or "").strip()
            wrong_cnt = int(it.get("wrong_count") or 0)
            acc = it.get("accuracy_rate")
            acc_str = f"{round(float(acc) * 100, 1)}%" if isinstance(acc, (int, float)) else "資料累積中"

            # 嘗試附上真實關聯錯題的解析重點（不捏造）
            related_hints: List[str] = []
            for wid in (it.get("wrong_ids") or [])[:2]:
                w = wrongs_by_id.get(wid)
                if isinstance(w, dict):
                    exp = str(w.get("ai_explanation") or w.get("explanation") or w.get("mistake_reason") or "").strip()
                    if exp:
                        related_hints.append(exp[:160])

            q_suffix = f"（常見錯誤類型：{err_label}）" if err_label and err_label != "尚未確認" else ""
            question = f"【個人弱點強化】請說明「{target_name}」的核心觀念、適用條件與解題關鍵{q_suffix}？"

            ans_lines = [
                f"診斷摘要：正確率 {acc_str}，累計錯題 {wrong_cnt} 次。",
            ]
            if err_label and err_label != "尚未確認":
                ans_lines.append(f"主要錯誤類型：{err_label}。")
            if related_hints:
                ans_lines.append("關聯錯題解析重點：" + "；".join(related_hints))
            else:
                ans_lines.append(f"複習重點：請回顧「{item_subj} · {item_chap}」中關於「{target_name}」的定義、前提條件與常見混淆點。")

            payloads.append(
                {
                    "question": question,
                    "answer": "\n".join(ans_lines),
                    "subject": item_subj,
                    "chapter": item_chap,
                    "source_label": f"弱點診斷（{item_subj} · {item_chap}）",
                    "dedup_key": f"diag::{ikey}",
                }
            )

        res = repo.upsert_generated_cards(
            payloads,
            source_type="diagnosis",
            source_id=subj_filter or "all",
        )
        return {
            "success": True,
            "empty": False,
            "mode": "diagnosis",
            "weakness_count": len(raw_items),
            **res,
        }

    @staticmethod
    def _format_review_sources_suffix(sources: Any) -> str:
        """從 ChapterReview 條目 sources 萃取真實教材名稱與 PDF 頁碼（絕不虛構頁碼）。"""
        if not isinstance(sources, list) or not sources:
            return ""
        parts: List[str] = []
        seen = set()
        for s in sources:
            if not isinstance(s, dict):
                continue
            title = str(s.get("material_title") or s.get("material_id") or "").strip()
            page = s.get("page")
            sec_idx = s.get("section_index")
            if isinstance(page, int) and not isinstance(page, bool) and page >= 1:
                loc = f"{title} p.{page}" if title else f"p.{page}"
            elif sec_idx is not None:
                loc = f"{title} 段落 {sec_idx}" if title else f"段落 {sec_idx}"
            elif title:
                loc = title
            else:
                continue
            if loc not in seen:
                seen.add(loc)
                parts.append(loc)
        return "、".join(parts[:3])

    @classmethod
    def extract_candidates_from_chapter_review(
        cls,
        bundle: Optional[Dict[str, Any]],
        *,
        max_cards: int = 12,
    ) -> List[Dict[str, Any]]:
        """從 ChapterReview 結果萃取可供預覽與編輯的複習卡候選清單（保留教材來源與頁碼）。"""
        if not isinstance(bundle, dict):
            return []
        review = bundle.get("review") if isinstance(bundle.get("review"), dict) else {}
        content = bundle.get("content") if isinstance(bundle.get("content"), dict) else {}
        review_id = str(review.get("review_id") or "review").strip()
        subject = str(review.get("subject_name") or review.get("subject") or "未分類科目").strip()
        chapter = str(review.get("chapter_name") or review.get("title") or "章節複習").strip()

        candidates: List[Dict[str, Any]] = []
        cap = max(1, int(max_cards))

        # 1. 核心觀念（core_concepts）
        for idx, item in enumerate(content.get("core_concepts") or []):
            if len(candidates) >= cap or not isinstance(item, dict):
                break
            title = str(item.get("title") or item.get("concept") or "").strip()
            defn = str(item.get("definition") or item.get("summary") or item.get("explanation") or "").strip()
            if not title or not defn:
                continue
            src_txt = cls._format_review_sources_suffix(item.get("sources"))
            src_label = f"章節複習：{chapter}（{src_txt}）" if src_txt else f"章節複習：{chapter}"
            candidates.append(
                {
                    "question": f"【核心觀念】請說明「{title}」的定義與重點？",
                    "answer": defn,
                    "subject": subject,
                    "chapter": chapter,
                    "source_type": "chapter_review",
                    "source_id": review_id,
                    "source_label": src_label,
                    "dedup_key": f"cr::{review_id}::core::{idx}",
                }
            )

        # 2. 重要公式與計算（important_formulas_and_calculations）
        for idx, item in enumerate(content.get("important_formulas_and_calculations") or []):
            if len(candidates) >= cap or not isinstance(item, dict):
                break
            name = str(item.get("name") or item.get("title") or "").strip()
            formula = str(item.get("formula") or item.get("expression") or "").strip()
            usage = str(item.get("when_to_use") or item.get("usage") or item.get("explanation") or "").strip()
            if not name and not formula:
                continue
            ans_parts = [p for p in (f"公式：{formula}" if formula else "", f"適用情境：{usage}" if usage else "") if p]
            if not ans_parts:
                continue
            src_txt = cls._format_review_sources_suffix(item.get("sources"))
            src_label = f"章節複習：{chapter}（{src_txt}）" if src_txt else f"章節複習：{chapter}"
            candidates.append(
                {
                    "question": f"【重要公式】「{name or formula}」的公式內容與適用情境為何？",
                    "answer": "\n".join(ans_parts),
                    "subject": subject,
                    "chapter": chapter,
                    "source_type": "chapter_review",
                    "source_id": review_id,
                    "source_label": src_label,
                    "dedup_key": f"cr::{review_id}::formula::{idx}",
                }
            )

        # 3. 容易混淆的觀念（common_misconceptions）
        for idx, item in enumerate(content.get("common_misconceptions") or []):
            if len(candidates) >= cap or not isinstance(item, dict):
                break
            title = str(item.get("title") or item.get("misconception") or "").strip()
            clar = str(item.get("clarification") or item.get("correction") or item.get("explanation") or "").strip()
            if not title or not clar:
                continue
            src_txt = cls._format_review_sources_suffix(item.get("sources"))
            src_label = f"章節複習：{chapter}（{src_txt}）" if src_txt else f"章節複習：{chapter}"
            candidates.append(
                {
                    "question": f"【易混淆觀念】如何正確區分與釐清「{title}」？",
                    "answer": clar,
                    "subject": subject,
                    "chapter": chapter,
                    "source_type": "chapter_review",
                    "source_id": review_id,
                    "source_label": src_label,
                    "dedup_key": f"cr::{review_id}::misc::{idx}",
                }
            )

        return candidates

    @classmethod
    def save_chapter_review_cards(
        cls,
        identity: Optional[Dict[str, Any]],
        review_id: str,
        candidates: List[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """將使用者預覽／編輯後的章節複習候選卡保存至個人複習卡（防重複 + 保護手動修改卡片）。"""
        repo = cls._repo(identity, base_data_dir=base_data_dir)
        if repo is None:
            return {"success": False, "error": "缺少有效使用者身分", "cards": []}
        valid_cands = [
            c for c in (candidates or [])
            if isinstance(c, dict) and str(c.get("question") or "").strip() and str(c.get("answer") or "").strip()
        ]
        if not valid_cands:
            return {"success": False, "error": "沒有可保存的有效複習卡內容。", "cards": []}
        res = repo.upsert_generated_cards(
            valid_cands,
            source_type="chapter_review",
            source_id=str(review_id or "review").strip(),
        )
        return {"success": True, "mode": "chapter_review", **res}
