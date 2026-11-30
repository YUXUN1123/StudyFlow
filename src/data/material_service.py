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

import os
import json
import uuid
import shutil
from datetime import datetime
from typing import List, Dict, Any, Optional

from src.config import (
    MATERIAL_UPLOADS_DIR,
    MATERIAL_METADATA_FILE,
    MATERIAL_CONTENT_FILE
)
from src.data.parser_service import DocumentParserService


class MaterialService:
    """提供教材檔案儲存、中繼資料管理與結構化解析存取服務"""

    @classmethod
    def _ensure_storage(cls):
        """確保教材儲存目錄、中繼資料檔與內容檔皆存在"""
        os.makedirs(MATERIAL_UPLOADS_DIR, exist_ok=True)
        if not os.path.exists(MATERIAL_METADATA_FILE):
            try:
                with open(MATERIAL_METADATA_FILE, "w", encoding="utf-8") as f:
                    json.dump([], f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[MaterialService] 初始化教材中繼檔案失敗: {e}")

        if not os.path.exists(MATERIAL_CONTENT_FILE):
            try:
                with open(MATERIAL_CONTENT_FILE, "w", encoding="utf-8") as f:
                    json.dump({}, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[MaterialService] 初始化教材內容檔案失敗: {e}")

    # ==================== 中繼資料存取 ====================

    @classmethod
    def _load_metadata(cls) -> List[Dict[str, Any]]:
        """讀取所有教材中繼資料紀錄"""
        cls._ensure_storage()
        try:
            with open(MATERIAL_METADATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[MaterialService] 讀取教材中繼紀錄失敗: {e}")
            return []

    @classmethod
    def _save_metadata(cls, data: List[Dict[str, Any]]):
        """儲存教材中繼資料紀錄"""
        cls._ensure_storage()
        try:
            with open(MATERIAL_METADATA_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[MaterialService] 儲存教材中繼紀錄失敗: {e}")

    # ==================== 結構化內容存取 (分離保存) ====================

    @classmethod
    def _load_contents(cls) -> Dict[str, Any]:
        """讀取所有教材的結構化解析內容 {material_id: content_dict}"""
        cls._ensure_storage()
        try:
            with open(MATERIAL_CONTENT_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[MaterialService] 讀取教材結構化內容失敗: {e}")
            return {}

    @classmethod
    def _save_contents(cls, data: Dict[str, Any]):
        """儲存所有教材的結構化解析內容"""
        cls._ensure_storage()
        try:
            with open(MATERIAL_CONTENT_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[MaterialService] 儲存教材結構化內容失敗: {e}")

    # ==================== 教材上傳與儲存 ====================

    @classmethod
    def save_material(
        cls,
        temp_file_path: str,
        subject: str,
        teacher: str = "",
        chapter: str = "",
        week: str = "",
        auto_parse: bool = True
    ) -> Dict[str, Any]:
        """
        儲存上傳的教材實體檔案、解析其結構並登記中繼資料。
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

        # 檢驗必填科目
        subject_clean = (subject or "").strip()
        if not subject_clean:
            return {
                "success": False,
                "message": "教材所屬「科目名稱」為必填項目，以確保科目內容不互相混淆！",
                "data": None
            }

        material_id = str(uuid.uuid4())
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        safe_prefix = f"{timestamp}_{material_id[:8]}"
        stored_filename = f"{safe_prefix}_{original_filename}"
        dest_path = os.path.join(MATERIAL_UPLOADS_DIR, stored_filename)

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
        upload_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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
                        parsed_data = {
                            "file_type": "PDF",
                            "page_count": page_count,
                            "char_count": parse_res.get("char_count", 0),
                            "pages": parse_res.get("pages", [])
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
            "chapter": (chapter or "").strip(),
            "week": (week or "").strip(),
            "upload_time": upload_time_str,
            "page_count": page_count,
            "section_count": section_count,
            "parse_status": parse_status
        }

        # 儲存中繼資料
        records = cls._load_metadata()
        records.append(metadata_item)
        cls._save_metadata(records)

        # 儲存結構化解析內容 (若有)
        if parsed_data is not None:
            all_contents = cls._load_contents()
            all_contents[material_id] = parsed_data
            cls._save_contents(all_contents)

        return {
            "success": True,
            "message": f"教材「{original_filename}」上傳並解析完成！",
            "data": metadata_item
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

    # ==================== 更新中繼資料 ====================

    @classmethod
    def update_material_metadata(
        cls,
        material_id: str,
        subject: Optional[str] = None,
        teacher: Optional[str] = None,
        chapter: Optional[str] = None,
        week: Optional[str] = None
    ) -> Dict[str, Any]:
        """更新教材的中繼資訊（如修正科目、教師、章節、週次）"""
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
            if not clean_sub:
                return {"success": False, "message": "科目名稱不得為空！"}
            target["subject"] = clean_sub

        if teacher is not None:
            target["teacher"] = teacher.strip()
        if chapter is not None:
            target["chapter"] = chapter.strip()
        if week is not None:
            target["week"] = week.strip()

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
