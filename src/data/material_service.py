# src/data/material_service.py
"""
教材管理與結構化內容存取服務層 (Material Service)。

負責：
1. 教材實體存檔 (PDF / DOCX 格式，儲存至 data/uploads/materials/)
2. 教材中繼資料管理 (data/uploads/materials_metadata.json):
   - material_id: 唯一識別碼
   - original_filename: 原始檔名
   - stored_filename: 實際儲存檔名
   - file_path: 實體檔案路徑
   - file_type: PDF 或 DOCX
   - file_size_display: 格式化檔案大小
   - subject: 所屬科目 (必填，確保不同科目不混淆)
   - teacher: 教師名稱 (可留空)
   - chapter: 章節 (可留空)
   - week: 週次 (可留空)
   - upload_time: 上傳時間
   - page_count: 頁數 (PDF 為實際頁數，DOCX 為 None)
   - section_count: 段落/區塊數 (DOCX 為段落+表格數，PDF 為頁數)
   - parse_status: 解析狀態 ("已解析" / "解析失敗" / "未解析")
3. 教材結構化解析內容分離持久化 (data/uploads/materials_content.json):
   - 避免中繼資料檔案膨脹
   - 支援 PDF 逐頁獨立內容 (page, text, char_count)
   - 支援 DOCX 段落/表格循序內容 (type, index, style, text, rows)
4. 教材查詢、更新中繼資料、依科目篩選與安全刪除 (連同實體檔案與解析快取一併清理)
"""

import logging
import os
import json
import time
import uuid
import shutil
from datetime import datetime
from src.utils.time_utils import utc_now_iso, timezone
from typing import List, Dict, Any, Optional, Tuple

_logger = logging.getLogger(__name__)

import contextvars
from contextlib import contextmanager
from src.config import (
    MATERIAL_UPLOADS_DIR,
    MATERIAL_METADATA_FILE,
    MATERIAL_CONTENT_FILE
)
from src.data.parser_service import DocumentParserService, TEXTBOOK_PARSER_VERSION
from src.data.taxonomy_models import (
    build_taxonomy_binding,
    is_placeholder_label,
    make_scope_key,
    normalize_display_name,
    utc_now_iso,
)
from src.data.taxonomy_resolver import TaxonomyResolver

_UNSET = object()


_ACTIVE_MATERIAL_DIR: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "studyflow_active_material_dir", default=None
)


@contextmanager
def material_storage_scope(storage_dir: Optional[str]):
    """暫時將 MaterialService 儲存路徑切換至指定使用者專屬目錄（執行緒／協程安全）。"""
    token = _ACTIVE_MATERIAL_DIR.set(os.path.abspath(storage_dir) if storage_dir else None)
    try:
        yield
    finally:
        _ACTIVE_MATERIAL_DIR.reset(token)


class MaterialService:
    """提供教材檔案儲存、中繼資料管理與結構化解析存取服務"""

    _V2_MEM_CACHE: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def get_current_storage_dir() -> str:
        """回傳目前生效的教材隔離儲存根目錄（優先取用 material_storage_scope）。"""
        scoped = _ACTIVE_MATERIAL_DIR.get()
        return os.path.abspath(scoped) if scoped else os.path.abspath(os.path.dirname(MATERIAL_CONTENT_FILE))

    @staticmethod
    def _uploads_dir() -> str:
        scoped = _ACTIVE_MATERIAL_DIR.get()
        return os.path.join(scoped, "files") if scoped else MATERIAL_UPLOADS_DIR

    @staticmethod
    def _metadata_file() -> str:
        scoped = _ACTIVE_MATERIAL_DIR.get()
        return os.path.join(scoped, "materials_metadata.json") if scoped else MATERIAL_METADATA_FILE

    @staticmethod
    def _content_file() -> str:
        scoped = _ACTIVE_MATERIAL_DIR.get()
        return os.path.join(scoped, "materials_content.json") if scoped else MATERIAL_CONTENT_FILE

    @classmethod
    def _ensure_storage(cls):
        """確保教材儲存目錄、中繼資料檔與內容檔皆存在"""
        uploads_dir = cls._uploads_dir()
        meta_file = cls._metadata_file()
        content_file = cls._content_file()
        os.makedirs(uploads_dir, exist_ok=True)
        if not os.path.exists(meta_file):
            try:
                with open(meta_file, "w", encoding="utf-8") as f:
                    json.dump([], f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[MaterialService] 初始化教材中繼檔案失敗: {e}")

        if not os.path.exists(content_file):
            try:
                with open(content_file, "w", encoding="utf-8") as f:
                    json.dump({}, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[MaterialService] 初始化教材內容檔案失敗: {e}")

    # ==================== 中繼資料存取 ====================

    @classmethod
    def _load_metadata(cls) -> List[Dict[str, Any]]:
        """讀取所有教材中繼資料紀錄"""
        cls._ensure_storage()
        try:
            with open(cls._metadata_file(), "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[MaterialService] 讀取教材中繼紀錄失敗: {e}")
            return []

    @classmethod
    def _save_metadata(cls, data: List[Dict[str, Any]]):
        """儲存教材中繼資料紀錄"""
        cls._ensure_storage()
        try:
            with open(cls._metadata_file(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[MaterialService] 儲存教材中繼紀錄失敗: {e}")

    # ==================== 結構化內容存取 (分離保存) ====================

    @classmethod
    def _load_contents(cls) -> Dict[str, Any]:
        """讀取所有教材的結構化解析內容 {material_id: content_dict}"""
        cls._ensure_storage()
        try:
            with open(cls._content_file(), "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[MaterialService] 讀取教材結構化內容失敗: {e}")
            return {}

    @classmethod
    def _save_contents(cls, data: Dict[str, Any]):
        """儲存所有教材的結構化解析內容"""
        cls._ensure_storage()
        try:
            with open(cls._content_file(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[MaterialService] 儲存教材結構化內容失敗: {e}")

    # ==================== Flexible Taxonomy 輔助（Phase B2-3） ====================

    @classmethod
    def _build_validated_material_taxonomy(
        cls,
        *,
        subject: str,
        chapter: str = "",
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_ids: Optional[List[str]] = None,
        taxonomy_service: Optional[Any] = None,
        is_user_locked: bool = False,
        classification_source: str = "user",
        explicit_taxonomy: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """依據科目 taxonomy_depth（simple / chapter / full）驗證並組裝教材 taxonomy 參照。
        - simple 模式：完全不要求章節或概念。
        - chapter 模式：不強制要求概念。
        - full 模式：支援完整三層分類（亦允許概念無章節）。
        """
        if explicit_taxonomy is not None and isinstance(explicit_taxonomy, dict):
            return {"ok": True, "taxonomy": build_taxonomy_binding(explicit_taxonomy)}

        clean_ws = str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None
        clean_subj = normalize_display_name(subject)
        if is_placeholder_label(clean_subj):
            clean_subj = ""
        clean_chap = normalize_display_name(chapter)
        if is_placeholder_label(clean_chap):
            clean_chap = ""

        clean_sid = str(subject_id or "").strip() or None
        clean_cid = str(chapter_id or "").strip() or None
        raw_cids = [str(x).strip() for x in (concept_ids or []) if isinstance(x, str) and str(x).strip()]

        if taxonomy_service is not None:
            resolver = TaxonomyResolver(taxonomy_service)
            subj_res = resolver.resolve_subject(clean_subj, subject_id=clean_sid, workspace_id=clean_ws)
            if clean_sid and not subj_res["matched"]:
                return {"ok": False, "message": f"找不到指定科目或科目不屬於此學習資料夾範圍：{clean_sid}"}

            resolved_sid = subj_res["subject_id"]
            resolved_sname = subj_res["subject_name"] or clean_subj
            depth = subj_res.get("taxonomy_depth", "simple")

            # 驗證章節歸屬（若指定 chapter_id 必須屬於該科目）
            resolved_cid: Optional[str] = None
            resolved_cname = clean_chap
            if clean_cid:
                if not resolved_sid:
                    return {"ok": False, "message": "指定 chapter_id 時必須對應有效的 subject_id"}
                ch_res = resolver.resolve_chapter("", subject_id=resolved_sid, chapter_id=clean_cid, workspace_id=clean_ws)
                if not ch_res["matched"]:
                    return {"ok": False, "message": f"章節 {clean_cid} 不存在於該科目中（禁止跨科目綁定）"}
                resolved_cid = ch_res["chapter_id"]
                resolved_cname = ch_res["chapter_name"]
            elif clean_chap and resolved_sid:
                ch_res = resolver.resolve_chapter(clean_chap, subject_id=resolved_sid, workspace_id=clean_ws)
                if ch_res["matched"]:
                    resolved_cid = ch_res["chapter_id"]
                    resolved_cname = ch_res["chapter_name"]

            # 驗證概念歸屬（僅檢查每個 concept_id 必須屬於本科目；simple / chapter 模式不強制概念）
            resolved_cids: List[str] = []
            resolved_cnames: List[str] = []
            if raw_cids:
                if not resolved_sid:
                    return {"ok": False, "message": "指定 concept_ids 時必須對應有效的 subject_id"}
                for coid in raw_cids:
                    co_res = resolver.resolve_concept("", subject_id=resolved_sid, concept_id=coid, workspace_id=clean_ws)
                    if not co_res["matched"]:
                        return {"ok": False, "message": f"概念 {coid} 不存在於該科目中（禁止跨科目綁定）"}
                    if co_res["concept_id"] not in resolved_cids:
                        resolved_cids.append(co_res["concept_id"])
                        resolved_cnames.append(co_res["concept_name"])

            # 尊重科目分類深度：simple 保留空章節/概念而不強迫；若使用者明確指定下層仍不丟失資料
            status = "confirmed" if (resolved_sid or resolved_sname) else "unclassified"
            binding = build_taxonomy_binding({
                "workspace_id": clean_ws,
                "subject_id": resolved_sid,
                "subject_name": resolved_sname,
                "chapter_id": resolved_cid,
                "chapter_name": resolved_cname if depth in ("chapter", "full") or resolved_cid or clean_chap else "",
                "concept_ids": resolved_cids,
                "concept_names": resolved_cnames,
                "classification_status": status,
                "classification_source": classification_source if status == "confirmed" else "unclassified",
                "is_user_locked": bool(is_user_locked),
                "updated_at": utc_now_iso(),
            })
            return {"ok": True, "taxonomy": binding, "effective_depth": depth}

        status = "confirmed" if (clean_sid or clean_subj) else "unclassified"
        binding = build_taxonomy_binding({
            "workspace_id": clean_ws,
            "subject_id": clean_sid,
            "subject_name": clean_subj,
            "chapter_id": clean_cid,
            "chapter_name": clean_chap,
            "concept_ids": raw_cids,
            "concept_names": [],
            "classification_status": status,
            "classification_source": classification_source if status == "confirmed" else "unclassified",
            "is_user_locked": bool(is_user_locked),
            "updated_at": utc_now_iso(),
        })
        return {"ok": True, "taxonomy": binding, "effective_depth": "simple"}

    @classmethod
    def resolve_material_binding(
        cls,
        material: Dict[str, Any],
        *,
        taxonomy_service: Optional[Any] = None,
        workspace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """讀取期唯讀解析教材分類（完全相容無 taxonomy 欄位的舊教材，不改寫原檔）"""
        resolver = TaxonomyResolver(taxonomy_service)
        return resolver.resolve_legacy_record(
            material,
            record_type="material",
            workspace_id=workspace_id,
        )

    @classmethod
    def get_material_taxonomy(
        cls,
        material_id: str,
        *,
        taxonomy_service: Optional[Any] = None,
        workspace_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        mat = cls.get_material_by_id(material_id)
        if mat is None:
            return None
        return cls.resolve_material_binding(
            mat,
            taxonomy_service=taxonomy_service,
            workspace_id=workspace_id,
        )

    @classmethod
    def request_material_taxonomy_suggestion(
        cls,
        material_id: str,
        *,
        suggester: Any,
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        target_depth: Optional[str] = None,
        ai_source: str = "platform",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """顯式於教材解析完成後觸發 AI 分類建議（僅建立 pending 建議，絕不直接覆蓋正式分類）。
        - 若教材尚未解析完成或使用者已手動鎖定分類，直接安全跳過，避免無效或重複呼叫 LLM。
        """
        mat = cls.get_material_by_id(material_id)
        if mat is None:
            return {
                "status": "rejected_invalid_scope",
                "suggestion": None,
                "reason": f"找不到教材：{material_id}",
                "can_continue_normally": True,
            }
        if mat.get("parse_status") != "已解析":
            return {
                "status": "no_suggestion",
                "suggestion": None,
                "reason": "教材尚未完成解析，暫不執行 AI 分類建議（不影響其他功能）",
                "can_continue_normally": True,
            }

        existing_binding = mat.get("taxonomy") if isinstance(mat.get("taxonomy"), dict) else None
        effective_sid = subject_id or (existing_binding.get("subject_id") if existing_binding else None)

        return suggester.suggest_for_material(
            material_id,
            workspace_id=workspace_id,
            subject_id=effective_sid,
            target_depth=target_depth,
            existing_binding=existing_binding,
            respect_user_lock=True,
            ai_source=ai_source,
            provider=provider,
            model=model,
            personal_key=personal_key,
            persist=persist,
        )

    @classmethod
    def apply_reviewed_taxonomy_suggestion(
        cls,
        material_id: str,
        suggestion_id: str,
        decision: str,
        *,
        taxonomy_service: Any,
        target_subject_id: Optional[str] = None,
        subject_name_override: Optional[str] = None,
        chapter_names_override: Optional[List[str]] = None,
        concept_names_override: Optional[List[str]] = None,
        resolution_note: str = "",
    ) -> Dict[str, Any]:
        """套用人工審核後的 AI 建議結果；僅在 accepted / modified 時更新教材 taxonomy 綁定"""
        mat = cls.get_material_by_id(material_id)
        if mat is None:
            return {"success": False, "message": f"找不到教材：{material_id}", "data": None}

        existing_tax = mat.get("taxonomy") if isinstance(mat.get("taxonomy"), dict) else None
        if existing_tax and existing_tax.get("is_user_locked") and decision == "accepted":
            return {
                "success": False,
                "message": "該教材分類已由使用者手動鎖定，請改用修改（modified）或手動編輯。",
                "data": mat,
            }

        review_res = taxonomy_service.review_suggestion(
            suggestion_id,
            decision,
            target_subject_id=target_subject_id,
            subject_name_override=subject_name_override,
            chapter_names_override=chapter_names_override,
            concept_names_override=concept_names_override,
            resolution_note=resolution_note,
        )
        binding = review_res.get("confirmed_binding")
        if binding is None:
            return {"success": True, "message": "已拒絕該 AI 分類建議，教材原分類維持不變。", "review": review_res, "data": mat}

        records = cls._load_metadata()
        target = next((m for m in records if m.get("material_id") == material_id), None)
        if target is None:
            return {"success": False, "message": f"找不到教材：{material_id}", "data": None}

        target["taxonomy"] = binding
        if binding.get("subject_name"):
            target["subject"] = binding["subject_name"]
        if binding.get("chapter_name"):
            target["chapter"] = binding["chapter_name"]
        cls._save_metadata(records)
        return {"success": True, "message": "已確認並套用教材分類。", "review": review_res, "data": target}

    # ==================== 教材上傳與儲存 ====================

    @classmethod
    def save_material(
        cls,
        temp_file_path: str,
        subject: str = "",
        teacher: str = "",
        chapter: str = "",
        week: str = "",
        auto_parse: bool = True,
        *,
        allow_unclassified: bool = False,
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_ids: Optional[List[str]] = None,
        taxonomy_service: Optional[Any] = None,
        taxonomy: Optional[Dict[str, Any]] = None,
        is_user_locked: bool = False,
        max_sync_ocr_pages: int = 0,
        start_background_ocr: bool = True,
        background_ocr_manager: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        儲存上傳的教材實體檔案、解析其結構並登記中繼資料。
        相容既有必填 subject 規則；若提供 subject_id / taxonomy 或 allow_unclassified=True，
        則支援 Flexible Taxonomy 三種深度（simple/chapter/full）及待分類教材。
        """
        cls._ensure_storage()

        if not temp_file_path or not os.path.exists(temp_file_path):
            return {
                "success": False,
                "message": "找不到上傳的暫存檔案，請重新選取檔案上傳。",
                "data": None
            }

        original_filename = os.path.basename(temp_file_path)
        ext = os.path.splitext(original_filename)[1].lower()

        if ext not in [".pdf", ".docx"]:
            return {
                "success": False,
                "message": f"不支援的教材檔案格式：{ext}，僅支援 .pdf 與 .docx 格式。",
                "data": None
            }

        # 解析科目與可選 Flexible Taxonomy（保留既有 subject 必填相容行為，並支援 subject_id / allow_unclassified）
        has_taxonomy_args = any(
            x is not None for x in (subject_id, chapter_id, concept_ids, taxonomy, taxonomy_service)
        )
        built_tax_obj: Optional[Dict[str, Any]] = None
        subject_clean = (subject or "").strip()
        chapter_clean = (chapter or "").strip()

        if has_taxonomy_args:
            tax_res = cls._build_validated_material_taxonomy(
                subject=subject_clean,
                chapter=chapter_clean,
                workspace_id=workspace_id,
                subject_id=subject_id,
                chapter_id=chapter_id,
                concept_ids=concept_ids,
                taxonomy_service=taxonomy_service,
                is_user_locked=is_user_locked,
                explicit_taxonomy=taxonomy,
            )
            if not tax_res.get("ok"):
                return {
                    "success": False,
                    "message": tax_res.get("message", "教材分類驗證失敗"),
                    "data": None,
                }
            built_tax_obj = tax_res["taxonomy"]
            if not subject_clean and built_tax_obj.get("subject_name"):
                subject_clean = built_tax_obj["subject_name"]
            if not chapter_clean and built_tax_obj.get("chapter_name"):
                chapter_clean = built_tax_obj["chapter_name"]

        if not subject_clean and not allow_unclassified:
            return {
                "success": False,
                "message": "教材所屬「科目名稱」為必填項目，以確保科目內容不互相混淆！",
                "data": None
            }

        material_id = str(uuid.uuid4())
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        safe_prefix = f"{timestamp}_{material_id[:8]}"
        stored_filename = f"{safe_prefix}_{original_filename}"
        dest_path = os.path.join(cls._uploads_dir(), stored_filename)

        try:
            shutil.copy2(temp_file_path, dest_path)
        except Exception as e:
            return {
                "success": False,
                "message": f"儲存實體教材檔案至本地目錄時發生錯誤：{str(e)}",
                "data": None
            }

        # 檔案大小計算
        file_size_bytes = os.path.getsize(dest_path)
        if file_size_bytes < 1024:
            size_display = f"{file_size_bytes} B"
        elif file_size_bytes < 1024 * 1024:
            size_display = f"{file_size_bytes / 1024:.1f} KB"
        else:
            size_display = f"{file_size_bytes / (1024 * 1024):.2f} MB"

        file_type_upper = "PDF" if ext == ".pdf" else "DOCX"
        upload_time_str = utc_now_iso()

        # 結構化內容解析
        parsed_data = None
        parse_status = "未解析"
        page_count: Optional[int] = None
        section_count: int = 0

        if auto_parse:
            try:
                parse_res = DocumentParserService.parse_material_file(dest_path)
                if parse_res.get("success"):
                    parse_status = "已解析"
                    if file_type_upper == "PDF":
                        page_count = parse_res.get("page_count", 0)
                        section_count = page_count
                        pdf_pages = parse_res.get("pages", [])
                        parsed_data = {
                            "file_type": "PDF",
                            "parser_version": parse_res.get("parser_version", TEXTBOOK_PARSER_VERSION),
                            "page_count": page_count,
                            "char_count": int(parse_res.get("char_count", 0) or 0),
                            "pages": pdf_pages,
                        }
                    else:
                        sections = parse_res.get("sections", [])
                        section_count = len(sections)
                        page_count = None  # DOCX 嚴守不自行臆測頁碼原則
                        parsed_data = {
                            "file_type": "DOCX",
                            "paragraph_count": parse_res.get("paragraph_count", 0),
                            "table_count": parse_res.get("table_count", 0),
                            "char_count": parse_res.get("char_count", 0),
                            "sections": sections
                        }
                else:
                    parse_status = "解析失敗"
                    parsed_data = {
                        "error": parse_res.get("error", "未知解析錯誤")
                    }
            except Exception as pe:
                parse_status = "解析失敗"
                parsed_data = {"error": str(pe)}

        # 組裝中繼資料項目
        metadata_item = {
            "material_id": material_id,
            "original_filename": original_filename,
            "stored_filename": stored_filename,
            "file_path": dest_path,
            "file_type": file_type_upper,
            "file_size": file_size_bytes,
            "file_size_display": size_display,
            "subject": subject_clean,
            "teacher": (teacher or "").strip(),
            "chapter": chapter_clean,
            "week": (week or "").strip(),
            "upload_time": upload_time_str,
            "page_count": page_count,
            "section_count": section_count,
            "parse_status": parse_status
        }
        if built_tax_obj is not None:
            metadata_item["taxonomy"] = built_tax_obj

        # 儲存中繼資料
        records = cls._load_metadata()
        records.append(metadata_item)
        cls._save_metadata(records)

        # 儲存結構化解析內容 (先完整保存所有頁碼與原生文字，確保後續逐頁 OCR 中斷也不會遺失原始教材)
        if parsed_data is not None:
            all_contents = cls._load_contents()
            all_contents[material_id] = parsed_data
            cls._save_contents(all_contents)

        # 上傳階段：預設 max_sync_ocr_pages=0（不阻塞 UI），標記 pending 並排入非阻塞背景逐頁 OCR 工作
        if auto_parse and file_type_upper == "PDF" and isinstance(parsed_data, dict) and parsed_data.get("pages"):
            cls._run_bounded_upload_ocr(
                material_id=material_id,
                dest_path=dest_path,
                original_filename=original_filename,
                pdf_pages=parsed_data["pages"],
                max_sync_ocr_pages=max_sync_ocr_pages,
                start_background_ocr=start_background_ocr,
                background_ocr_manager=background_ocr_manager,
            )

        return {
            "success": True,
            "message": f"教材「{original_filename}」上傳並解析完成！",
            "data": metadata_item
        }

    @classmethod
    def _run_bounded_upload_ocr(
        cls,
        *,
        material_id: str,
        dest_path: str,
        original_filename: str,
        pdf_pages: List[Dict[str, Any]],
        max_sync_ocr_pages: int = 0,
        start_background_ocr: bool = True,
        background_ocr_manager: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """初始化需 OCR 頁為 pending；預設 max_sync_ocr_pages=0 立即回傳並排入背景逐頁 OCR 工作。"""
        from src.data.local_ocr_service import LocalOCRService
        from src.data.background_ocr_manager import GLOBAL_BACKGROUND_OCR_MANAGER

        limit = max(0, int(max_sync_ocr_pages))
        f_mtime = float(os.path.getmtime(dest_path)) if os.path.exists(dest_path) else None
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        ocr_candidates: List[Tuple[int, Dict[str, Any], str, str]] = []
        for idx, p_obj in enumerate(pdf_pages):
            if not isinstance(p_obj, dict):
                continue
            pnum = p_obj.get("page")
            if isinstance(pnum, bool) or not isinstance(pnum, int) or pnum < 1:
                continue
            if not LocalOCRService.needs_local_ocr(p_obj):
                continue
            raw_txt = str(p_obj.get("raw_text") if "raw_text" in p_obj else p_obj.get("text") or "")
            p_hash = cls.compute_page_content_hash(
                pnum,
                raw_txt,
                image_count=int(p_obj.get("image_count") or 0),
                drawing_count=int(p_obj.get("drawing_count") or 0),
                file_mtime=f_mtime,
            )
            ocr_candidates.append((idx, p_obj, raw_txt, p_hash))

        if not ocr_candidates:
            return {"succeeded": 0, "failed": 0, "pending": 0, "background_scheduled": False}

        # 先將所有需 OCR 的頁面初始化為 pending（絕不標記為 succeeded）
        pending_entries = [
            {
                "page_num": int(p_obj["page"]),
                "text_content": raw_txt,
                "ocr_text": "",
                "extraction_source": "local_ocr",
                "extraction_status": "pending",
                "content_hash": p_hash,
                "updated_at": now_iso,
            }
            for _, p_obj, raw_txt, p_hash in ocr_candidates
        ]
        cls.upsert_page_parse_cache(material_id, pending_entries)

        mgr = background_ocr_manager if background_ocr_manager is not None else GLOBAL_BACKGROUND_OCR_MANAGER
        storage_dir = cls.get_current_storage_dir()

        if limit <= 0:
            scheduled = False
            if start_background_ocr:
                sch_res = mgr.schedule_material_ocr(
                    storage_dir=storage_dir,
                    material_id=material_id,
                    dest_path=dest_path,
                    original_filename=original_filename,
                )
                scheduled = bool(sch_res.get("scheduled"))
            _logger.info(
                "[LocalOCR] 上傳完成（同步 OCR=0，不阻塞 UI）：教材=%s, 總頁數=%d, 待辨識(pending)=%d, 背景排程=%s",
                original_filename,
                len(pdf_pages),
                len(ocr_candidates),
                scheduled,
            )
            return {
                "succeeded": 0,
                "failed": 0,
                "pending": len(ocr_candidates),
                "background_scheduled": scheduled,
            }

        if not LocalOCRService.is_available():
            _logger.info(
                "[LocalOCR] RapidOCR 引擎不可用，略過同步 OCR：教材=%s, 總頁數=%d, 待處理(pending)=%d",
                original_filename,
                len(pdf_pages),
                len(ocr_candidates),
            )
            return {"succeeded": 0, "failed": 0, "pending": len(ocr_candidates), "background_scheduled": False}

        sync_batch = ocr_candidates[:limit]
        remaining_pending = len(ocr_candidates) - len(sync_batch)
        _logger.info(
            "[LocalOCR] 開始上傳同步 OCR：教材=%s, 總頁數=%d, 預計辨識頁數=%d（超過上限標記 pending=%d）",
            original_filename,
            len(pdf_pages),
            len(sync_batch),
            remaining_pending,
        )

        succeeded_cnt = 0
        failed_cnt = 0
        for idx, p_obj, raw_txt, p_hash in sync_batch:
            pnum = int(p_obj["page"])
            _logger.info("[LocalOCR] 開始辨識第 %d 頁（教材=%s）", pnum, original_filename)
            t0 = time.perf_counter()
            try:
                ocr_res = LocalOCRService.ocr_pdf_page(dest_path, pnum)
                elapsed = time.perf_counter() - t0
                if ocr_res.get("success") and str(ocr_res.get("ocr_text") or "").strip():
                    ocr_txt = str(ocr_res["ocr_text"]).strip()
                    merged_txt = LocalOCRService.merge_text_and_ocr(raw_txt, ocr_txt)
                    cls.upsert_page_parse_cache(material_id, [{
                        "page_num": pnum,
                        "text_content": raw_txt,
                        "ocr_text": ocr_txt,
                        "extraction_source": "local_ocr",
                        "extraction_status": "succeeded",
                        "content_hash": p_hash,
                    }])
                    all_c = cls._load_contents()
                    doc_c = all_c.get(material_id)
                    if isinstance(doc_c, dict) and isinstance(doc_c.get("pages"), list) and idx < len(doc_c["pages"]):
                        doc_c["pages"][idx]["raw_text"] = raw_txt
                        doc_c["pages"][idx]["ocr_text"] = ocr_txt
                        doc_c["pages"][idx]["text"] = merged_txt
                        doc_c["pages"][idx]["char_count"] = len(merged_txt)
                        doc_c["char_count"] = sum(
                            len(str(x.get("text") or "")) for x in doc_c["pages"] if isinstance(x, dict)
                        )
                        cls._save_contents(all_c)
                    succeeded_cnt += 1
                    _logger.info(
                        "[LocalOCR] 第 %d 頁完成：耗時=%.2fs, 辨識字數=%d",
                        pnum,
                        elapsed,
                        len(ocr_txt),
                    )
                else:
                    err_reason = str(ocr_res.get("error") or "未辨識出任何文字")
                    cls.upsert_page_parse_cache(material_id, [{
                        "page_num": pnum,
                        "text_content": raw_txt,
                        "extraction_source": "local_ocr",
                        "extraction_status": "failed",
                        "content_hash": p_hash,
                    }])
                    failed_cnt += 1
                    _logger.warning("[LocalOCR] 第 %d 頁失敗（耗時=%.2fs）：%s", pnum, elapsed, err_reason)
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                _logger.exception("[LocalOCR] 第 %d 頁發生例外（耗時=%.2fs）：%s", pnum, elapsed, exc)
                try:
                    cls.upsert_page_parse_cache(material_id, [{
                        "page_num": pnum,
                        "text_content": raw_txt,
                        "extraction_source": "local_ocr",
                        "extraction_status": "failed",
                        "content_hash": p_hash,
                    }])
                except Exception as save_exc:
                    _logger.error("[LocalOCR] 寫入第 %d 頁失敗狀態時發生例外：%s", pnum, save_exc)
                failed_cnt += 1

        scheduled = False
        if remaining_pending > 0 and start_background_ocr:
            sch_res = mgr.schedule_material_ocr(
                storage_dir=storage_dir,
                material_id=material_id,
                dest_path=dest_path,
                original_filename=original_filename,
            )
            scheduled = bool(sch_res.get("scheduled"))

        _logger.info(
            "[LocalOCR] 上傳同步 OCR 結束：教材=%s, 成功=%d, 失敗=%d, 待處理(pending)=%d, 背景續跑=%s",
            original_filename,
            succeeded_cnt,
            failed_cnt,
            remaining_pending,
            scheduled,
        )
        return {
            "succeeded": succeeded_cnt,
            "failed": failed_cnt,
            "pending": remaining_pending,
            "background_scheduled": scheduled,
        }

    @classmethod
    def get_material_ocr_status(
        cls,
        material_id: str,
        *,
        background_ocr_manager: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """依真實 page_cache 與背景工作執行狀態計算教材 OCR 進度（絕不使用假進度或硬編碼數字）。"""
        from src.data.background_ocr_manager import GLOBAL_BACKGROUND_OCR_MANAGER

        stored = cls.get_material_content(material_id)
        if not isinstance(stored, dict) or stored.get("file_type") != "PDF":
            return {
                "state": "not_needed",
                "label": "無需 OCR",
                "total_pages": 0,
                "total_ocr_pages": 0,
                "succeeded_pages": 0,
                "pending_pages": 0,
                "failed_pages": 0,
                "is_running": False,
            }

        pages = stored.get("pages") if isinstance(stored.get("pages"), list) else []
        total_pages = len(pages)
        page_cache = cls.get_page_parse_cache(material_id)
        ocr_entries = [
            v for v in page_cache.values()
            if isinstance(v, dict) and str(v.get("extraction_source") or "") == "local_ocr"
        ]
        mgr = background_ocr_manager if background_ocr_manager is not None else GLOBAL_BACKGROUND_OCR_MANAGER
        is_running = bool(mgr.is_scheduled_or_running(cls.get_current_storage_dir(), material_id))

        if not ocr_entries:
            return {
                "state": "not_needed",
                "label": "無需 OCR",
                "total_pages": total_pages,
                "total_ocr_pages": 0,
                "succeeded_pages": 0,
                "pending_pages": 0,
                "failed_pages": 0,
                "is_running": is_running,
            }

        succeeded = sum(1 for v in ocr_entries if str(v.get("extraction_status") or "").lower() == "succeeded")
        pending = sum(1 for v in ocr_entries if str(v.get("extraction_status") or "").lower() == "pending")
        failed = sum(1 for v in ocr_entries if str(v.get("extraction_status") or "").lower() == "failed")
        total_ocr = len(ocr_entries)

        if pending > 0:
            if is_running or succeeded > 0 or failed > 0:
                state = "processing"
                label = f"OCR 處理中（已完成 {succeeded}/{total_ocr} 頁，待辨識 {pending} 頁" + (f"，失敗 {failed} 頁" if failed else "") + "）"
            else:
                state = "not_started"
                label = f"OCR 尚未開始（待辨識 {pending}/{total_ocr} 頁）"
        elif failed > 0:
            state = "completed_with_failures"
            label = f"OCR 完成（成功 {succeeded}/{total_ocr} 頁，失敗 {failed} 頁可重試）"
        else:
            state = "completed"
            label = f"OCR 完成（{succeeded}/{total_ocr} 頁）"

        return {
            "state": state,
            "label": label,
            "total_pages": total_pages,
            "total_ocr_pages": total_ocr,
            "succeeded_pages": succeeded,
            "pending_pages": pending,
            "failed_pages": failed,
            "is_running": is_running,
        }

    # ==================== 查詢與篩選 ====================

    @classmethod
    def get_all_materials(cls) -> List[Dict[str, Any]]:
        """獲取所有已登記教材中繼資料 (依上傳時間降冪排序)"""
        records = cls._load_metadata()
        return sorted(records, key=lambda x: x.get("upload_time", ""), reverse=True)

    @classmethod
    def get_material_by_id(cls, material_id: str) -> Optional[Dict[str, Any]]:
        """依 material_id 查詢單筆教材中繼資料"""
        records = cls._load_metadata()
        return next((m for m in records if m.get("material_id") == material_id), None)

    @classmethod
    def get_materials_by_subject(cls, subject: str) -> List[Dict[str, Any]]:
        """依科目查詢教材清單，確保不同科目的教材不混雜"""
        target_subject = (subject or "").strip()
        if not target_subject:
            return cls.get_all_materials()

        records = cls._load_metadata()
        filtered = [m for m in records if m.get("subject", "").strip() == target_subject]
        return sorted(filtered, key=lambda x: x.get("upload_time", ""), reverse=True)

    @classmethod
    def get_all_subjects(cls) -> List[str]:
        """獲取目前教材庫中所有已登記之科目列表"""
        records = cls._load_metadata()
        subjects = set(m.get("subject", "").strip() for m in records if m.get("subject", "").strip())
        return sorted(list(subjects))

    @classmethod
    def get_material_content(cls, material_id: str) -> Optional[Dict[str, Any]]:
        """讀取指定教材之結構化解析內容 (PDF 逐頁內容或 DOCX 段落/表格列表)"""
        all_contents = cls._load_contents()
        return all_contents.get(material_id)

    @classmethod
    def get_material_file_path(cls, material_id: str) -> Optional[str]:
        """安全取得指定教材的實體檔案路徑（若檔案不存在則回傳 None）"""
        mat = cls.get_material_by_id(material_id)
        if not mat:
            return None
        fp = str(mat.get("file_path") or "").strip()
        if fp and os.path.exists(fp):
            return fp
        stored_name = str(mat.get("stored_filename") or "").strip()
        if stored_name:
            candidate = os.path.join(cls._uploads_dir(), stored_name)
            if os.path.exists(candidate):
                return candidate
        return None

    @classmethod
    def get_material_content_v2(
        cls,
        material_id: str,
        *,
        persist_upgrade: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """取得教材最新 textbook-v2.0 結構化內容（向後相容舊資料，預設唯讀不改寫磁碟）。
        - 若為舊版 PDF 解析快取（缺 parser_version 或版本過舊）且實體 PDF 存在，
          即時以 DocumentParserService.extract_textbook_pdf() 解析回傳。
        - persist_upgrade 預設 False，避免讀取期意外修改正式 data/uploads/materials_content.json。
        """
        stored = cls.get_material_content(material_id)
        mat = cls.get_material_by_id(material_id)
        file_type = ""
        if isinstance(stored, dict):
            file_type = str(stored.get("file_type") or "").upper()
        if not file_type and isinstance(mat, dict):
            file_type = str(mat.get("file_type") or "").upper()

        if file_type == "PDF":
            already_v2 = (
                isinstance(stored, dict)
                and stored.get("parser_version") == TEXTBOOK_PARSER_VERSION
                and isinstance(stored.get("pages"), list)
                and bool(stored.get("pages"))
                and "raw_text" in stored["pages"][0]
            )
            if already_v2:
                return stored

            fp = cls.get_material_file_path(material_id)
            if fp and fp.lower().endswith(".pdf"):
                try:
                    mtime = os.path.getmtime(fp)
                except OSError:
                    mtime = 0.0
                cache_key = f"{material_id}|{fp}|{mtime}|{TEXTBOOK_PARSER_VERSION}"
                cached_v2 = cls._V2_MEM_CACHE.get(cache_key)
                if cached_v2 is not None:
                    return cached_v2

                res = DocumentParserService.extract_textbook_pdf(fp)
                if res.get("success"):
                    upgraded = {
                        "file_type": "PDF",
                        "parser_version": res.get("parser_version", TEXTBOOK_PARSER_VERSION),
                        "page_count": res.get("page_count", 0),
                        "char_count": res.get("char_count", 0),
                        "pages": res.get("pages", []),
                    }
                    cls._V2_MEM_CACHE[cache_key] = upgraded
                    if persist_upgrade:
                        all_contents = cls._load_contents()
                        all_contents[material_id] = upgraded
                        cls._save_contents(all_contents)
                    return upgraded

        return stored

    # ==================== 階段 2：逐頁解析結果快取（Per-Page Parse Cache） ====================

    @classmethod
    def compute_page_content_hash(
        cls,
        page_num: int,
        text_content: str = "",
        *,
        image_count: int = 0,
        drawing_count: int = 0,
        file_mtime: Optional[float] = None,
    ) -> str:
        """計算單頁內容識別雜湊值，用於判斷教材更新後該頁快取是否仍有效。"""
        import hashlib
        payload = (
            f"p={int(page_num)}|img={int(image_count)}|drw={int(drawing_count)}|"
            f"mt={round(float(file_mtime), 3) if file_mtime is not None else ''}|"
            f"txt={str(text_content or '')}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    @classmethod
    def get_page_parse_cache(cls, material_id: str) -> Dict[int, Dict[str, Any]]:
        """讀取指定教材（當前使用者儲存範圍內）的逐頁解析快取；舊資料無此欄位時回傳空字典。"""
        stored = cls.get_material_content(material_id)
        if not isinstance(stored, dict):
            return {}
        raw_cache = stored.get("page_cache")
        if not isinstance(raw_cache, dict):
            return {}
        out: Dict[int, Dict[str, Any]] = {}
        for k, v in raw_cache.items():
            if not isinstance(v, dict):
                continue
            try:
                pnum = int(v.get("page_num", k))
            except (TypeError, ValueError):
                continue
            out[pnum] = dict(v)
        return out

    @classmethod
    def check_page_cache_hit(
        cls,
        cached_entry: Optional[Dict[str, Any]],
        *,
        expected_hash: str,
        require_vision: bool = False,
    ) -> Dict[str, bool]:
        """判斷單頁快取命中狀態（區分文字命中、視覺命中與是否需重試／補做）。"""
        if not isinstance(cached_entry, dict):
            return {"hash_valid": False, "text_hit": False, "ocr_hit": False, "vision_hit": False, "needs_retry": True}
        hash_valid = bool(expected_hash) and str(cached_entry.get("content_hash") or "") == str(expected_hash)
        status = str(cached_entry.get("extraction_status") or "").strip().lower()
        has_text = bool(str(cached_entry.get("text_content") or "").strip() or str(cached_entry.get("ocr_text") or "").strip())
        has_ocr = bool(str(cached_entry.get("ocr_text") or "").strip())
        has_vision = bool(str(cached_entry.get("vision_caption") or "").strip())

        text_hit = hash_valid and status in ("succeeded", "partial") and has_text
        ocr_hit = hash_valid and status in ("succeeded", "partial") and has_ocr
        vision_hit = hash_valid and status == "succeeded" and has_vision
        needs_retry = (not hash_valid) or (status in ("failed", "pending")) or (require_vision and not vision_hit)
        return {
            "hash_valid": hash_valid,
            "text_hit": text_hit,
            "ocr_hit": ocr_hit,
            "vision_hit": vision_hit,
            "needs_retry": needs_retry,
        }

    @classmethod
    def upsert_page_parse_cache(
        cls,
        material_id: str,
        entries: List[Dict[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """以合併方式更新指定教材的逐頁解析快取，保留既有多模態結果與頁碼來源。"""
        from datetime import datetime, timezone
        all_contents = cls._load_contents()
        mat_doc = all_contents.get(material_id)
        if not isinstance(mat_doc, dict):
            mat_doc = {"file_type": "PDF", "pages": []}
        page_cache = mat_doc.get("page_cache")
        if not isinstance(page_cache, dict):
            page_cache = {}

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for item in entries or []:
            if not isinstance(item, dict) or item.get("page_num") is None:
                continue
            pnum = int(item["page_num"])
            key = str(pnum)
            prev = dict(page_cache.get(key) or {})
            new_hash = str(item.get("content_hash") or prev.get("content_hash") or "")
            # 若內容雜湊改變，清除舊版 ocr_text 與 vision_caption 避免沿用過期結果
            if prev.get("content_hash") and new_hash and prev.get("content_hash") != new_hash:
                prev = {}

            text_val = str(item["text_content"]) if "text_content" in item and item["text_content"] is not None else str(prev.get("text_content") or "")
            ocr_val = str(item["ocr_text"]) if "ocr_text" in item and item["ocr_text"] is not None else str(prev.get("ocr_text") or "")
            vis_val = str(item["vision_caption"]) if "vision_caption" in item and item["vision_caption"] is not None else str(prev.get("vision_caption") or "")
            src_val = str(item.get("extraction_source") or prev.get("extraction_source") or "text_layer")
            status_val = str(item.get("extraction_status") or prev.get("extraction_status") or "succeeded")

            page_cache[key] = {
                "page_num": pnum,
                "text_content": text_val,
                "ocr_text": ocr_val,
                "vision_caption": vis_val,
                "extraction_source": src_val,
                "extraction_status": status_val,
                "updated_at": str(item.get("updated_at") or now_iso),
                "content_hash": new_hash,
            }

        mat_doc["page_cache"] = page_cache
        all_contents[material_id] = mat_doc
        cls._save_contents(all_contents)
        return cls.get_page_parse_cache(material_id)

    # ==================== 更新中繼資料 ====================

    @classmethod
    def update_material_metadata(
        cls,
        material_id: str,
        subject: Optional[str] = None,
        teacher: Optional[str] = None,
        chapter: Optional[str] = None,
        week: Optional[str] = None,
        *,
        workspace_id: Optional[str] = None,
        subject_id: Any = _UNSET,
        chapter_id: Any = _UNSET,
        concept_ids: Any = _UNSET,
        taxonomy_service: Optional[Any] = None,
        is_user_locked: Optional[bool] = None,
        taxonomy: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """更新教材的中繼資訊（如修正科目、教師、章節、週次與可選 Flexible Taxonomy 綁定）"""
        records = cls._load_metadata()
        target = None
        for m in records:
            if m.get("material_id") == material_id:
                target = m
                break

        if not target:
            return {"success": False, "message": "找不到該教材紀錄，可能已被刪除！"}

        if subject is not None:
            clean_sub = subject.strip()
            if not clean_sub and subject_id is _UNSET and taxonomy is None:
                return {"success": False, "message": "科目名稱不得為空！"}
            if clean_sub:
                target["subject"] = clean_sub

        if teacher is not None:
            target["teacher"] = teacher.strip()
        if chapter is not None:
            target["chapter"] = chapter.strip()
        if week is not None:
            target["week"] = week.strip()

        has_tax_update = (
            taxonomy is not None
            or subject_id is not _UNSET
            or chapter_id is not _UNSET
            or concept_ids is not _UNSET
            or is_user_locked is not None
        )
        if has_tax_update:
            old_tax = target.get("taxonomy") if isinstance(target.get("taxonomy"), dict) else {}
            eff_sid = old_tax.get("subject_id") if subject_id is _UNSET else subject_id
            eff_cid = old_tax.get("chapter_id") if chapter_id is _UNSET else chapter_id
            eff_cids = old_tax.get("concept_ids") if concept_ids is _UNSET else concept_ids
            eff_ws = workspace_id if workspace_id is not None else old_tax.get("workspace_id")
            eff_locked = True if is_user_locked is None else bool(is_user_locked)

            tax_res = cls._build_validated_material_taxonomy(
                subject=target.get("subject", ""),
                chapter=target.get("chapter", ""),
                workspace_id=eff_ws,
                subject_id=eff_sid,
                chapter_id=eff_cid,
                concept_ids=eff_cids,
                taxonomy_service=taxonomy_service,
                is_user_locked=eff_locked,
                classification_source="user",
                explicit_taxonomy=taxonomy,
            )
            if not tax_res.get("ok"):
                return {"success": False, "message": tax_res.get("message", "教材分類更新驗證失敗")}
            new_tax = tax_res["taxonomy"]
            target["taxonomy"] = new_tax
            if new_tax.get("subject_name"):
                target["subject"] = new_tax["subject_name"]
            if chapter_id is not _UNSET or chapter is not None:
                target["chapter"] = new_tax.get("chapter_name", "")

        cls._save_metadata(records)
        return {"success": True, "message": "教材資訊更新成功！", "data": target}

    # ==================== 刪除教材 ====================

    @classmethod
    def delete_material(cls, material_id: str) -> Dict[str, Any]:
        """
        安全刪除教材：
        1. 刪除本地實體檔案 (PDF/DOCX)
        2. 清理中繼資料 (materials_metadata.json)
        3. 清理分離之結構化解析內容 (materials_content.json)
        """
        records = cls._load_metadata()
        target = next((m for m in records if m.get("material_id") == material_id), None)

        if not target:
            return {"success": False, "message": "找不到欲刪除的教材紀錄！"}

        file_path = target.get("file_path", "")
        filename = target.get("original_filename", "教材")

        # 1. 刪除實體檔案
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as e:
                print(f"[MaterialService] 刪除教材實體檔案失敗 ({file_path}): {e}")

        # 2. 清除中繼資料
        records = [m for m in records if m.get("material_id") != material_id]
        cls._save_metadata(records)

        # 3. 清除結構化解析快取
        all_contents = cls._load_contents()
        if material_id in all_contents:
            del all_contents[material_id]
            cls._save_contents(all_contents)

        return {
            "success": True,
            "message": f"教材「{filename}」及其實體檔案、解析資料已徹底刪除。"
        }
