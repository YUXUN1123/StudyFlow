# src/data/exam_service.py
"""
考題管理資料與檔案處理服務層 (Exam Storage Service)。
負責：
1. 確保儲存目錄存在 (data/uploads/exams/)
2. 考題檔案實體存檔 (PDF, DOCX)
3. 考題中繼資料持久化 (JSON 格式，便於後續遷移至 SQLite / Supabase)
4. 考題列表查詢與依 ID 刪除檔案及中繼資料
"""
import os
import json
import uuid
import shutil
from datetime import datetime
from src.utils.time_utils import utc_now_iso
from typing import List, Dict, Any, Optional
import contextvars
from contextlib import contextmanager
from src.config import EXAM_UPLOADS_DIR, EXAM_METADATA_FILE

_ACTIVE_EXAM_DIR: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "studyflow_active_exam_dir", default=None
)


@contextmanager
def exam_storage_scope(storage_dir: Optional[str]):
    """暫時將 ExamService 儲存路徑切換至指定使用者專屬目錄。"""
    token = _ACTIVE_EXAM_DIR.set(os.path.abspath(storage_dir) if storage_dir else None)
    try:
        yield
    finally:
        _ACTIVE_EXAM_DIR.reset(token)

class ExamService:
    """提供考題檔案與資料的增刪查服務"""

    @staticmethod
    def _uploads_dir() -> str:
        scoped = _ACTIVE_EXAM_DIR.get()
        return os.path.join(scoped, "files") if scoped else EXAM_UPLOADS_DIR

    @staticmethod
    def _metadata_file() -> str:
        scoped = _ACTIVE_EXAM_DIR.get()
        return os.path.join(scoped, "exams_metadata.json") if scoped else EXAM_METADATA_FILE

    @classmethod
    def _ensure_storage(cls):
        """確保上傳目錄與中繼資料儲存檔存在"""
        uploads_dir = cls._uploads_dir()
        meta_file = cls._metadata_file()
        os.makedirs(uploads_dir, exist_ok=True)
        if not os.path.exists(meta_file):
            try:
                with open(meta_file, "w", encoding="utf-8") as f:
                    json.dump([], f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[ExamService] 初始化中繼檔案失敗: {e}")

    @classmethod
    def _load_metadata(cls) -> List[Dict[str, Any]]:
        """讀取所有考題紀錄"""
        cls._ensure_storage()
        try:
            with open(cls._metadata_file(), "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[ExamService] 讀取紀錄失敗: {e}")
            return []

    @classmethod
    def _save_metadata(cls, data: List[Dict[str, Any]]):
        """保存考題紀錄清單"""
        cls._ensure_storage()
        try:
            with open(cls._metadata_file(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[ExamService] 寫入紀錄失敗: {e}")

    @classmethod
    def get_all_exams(cls) -> List[Dict[str, Any]]:
        """獲取所有已登記的考題紀錄（依上傳時間新到舊排序）"""
        records = cls._load_metadata()
        # 依上傳時間降冪排序
        return sorted(records, key=lambda x: x.get("created_at", ""), reverse=True)

    @classmethod
    def save_uploaded_exams(
        cls,
        file_paths: List[str],
        subject: str,
        teacher: str,
        year: str,
        exam_type: str
    ) -> Dict[str, Any]:
        """
        儲存使用者上傳的多份考題檔案並記錄中繼資料。
        
        :param file_paths: Gradio 暫存的檔案路徑列表
        :param subject: 科目名稱
        :param teacher: 授課教師
        :param year: 考試年份 (例如 112、2023)
        :param exam_type: 考試類型 (期中考、期末考、平時測驗)
        :return: 操作結果 dict {"success": bool, "message": str, "saved_count": int}
        """
        if not file_paths:
            return {"success": False, "message": "請選擇至少一份 PDF 或 DOCX 考題檔案！", "saved_count": 0}
        
        subject = subject.strip() if subject else ""
        if not subject:
            return {"success": False, "message": "請輸入科目名稱！", "saved_count": 0}

        cls._ensure_storage()
        current_records = cls._load_metadata()
        saved_count = 0
        allowed_extensions = {".pdf", ".docx"}

        for src_path in file_paths:
            if not os.path.exists(src_path):
                continue

            orig_filename = os.path.basename(src_path)
            # 支援 Gradio 暫存路徑保留或處理底線前綴
            ext = os.path.splitext(orig_filename)[1].lower()
            if ext not in allowed_extensions:
                continue

            # 產生唯一的內部檔名避免撞名，同時保留原檔名供檢視
            file_id = str(uuid.uuid4())[:8]
            safe_filename = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{file_id}_{orig_filename}"
            dest_path = os.path.join(cls._uploads_dir(), safe_filename)

            # 實體複製檔案到 data/uploads/exams
            shutil.copy2(src_path, dest_path)
            file_size_bytes = os.path.getsize(dest_path)
            file_size_kb = round(file_size_bytes / 1024, 1)

            record = {
                "id": str(uuid.uuid4()),
                "filename": orig_filename,
                "saved_filename": safe_filename,
                "file_path": dest_path,
                "file_size": f"{file_size_kb} KB",
                "subject": subject,
                "teacher": teacher.strip() if teacher else "未指定",
                "year": str(year).strip() if year else "未註明",
                "exam_type": exam_type if exam_type else "期中考",
                "created_at": utc_now_iso()
            }
            current_records.append(record)
            saved_count += 1

        if saved_count > 0:
            cls._save_metadata(current_records)
            return {
                "success": True,
                "message": f"成功上傳並保存 {saved_count} 份考題！",
                "saved_count": saved_count
            }
        else:
            return {
                "success": False,
                "message": "未能儲存檔案，請確認上傳的檔案格式是否為 PDF 或 DOCX！",
                "saved_count": 0
            }

    @classmethod
    def delete_exam_by_id(cls, record_id: str) -> Dict[str, Any]:
        """
        依記錄 ID 刪除考題實體檔案與中繼資料。
        
        :param record_id: 考題唯一識別 ID
        :return: 操作結果 dict
        """
        current_records = cls._load_metadata()
        target_record = next((r for r in current_records if r["id"] == record_id), None)

        if not target_record:
            return {"success": False, "message": "找不到指定的考題記錄！"}

        # 刪除實體檔案
        file_path = target_record.get("file_path")
        if file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception as e:
                print(f"[ExamService] 刪除實體檔案失敗 ({file_path}): {e}")

        # 從中繼資料中移除
        new_records = [r for r in current_records if r["id"] != record_id]
        cls._save_metadata(new_records)

        # 同步刪除已切割的題目資料
        try:
            from .question_service import QuestionService
            QuestionService.delete_questions_by_exam_id(record_id)
        except Exception as e:
            print(f"[ExamService] 清理題目紀錄失敗: {e}")

        return {
            "success": True,
            "message": f"已成功刪除考題：{target_record.get('filename')}（{target_record.get('subject')}）"
        }

    @classmethod
    def extract_exam_basic_info(cls, parsed_text: str) -> Dict[str, str]:
        """
        從考卷辨識出的文字中嘗試擷取基本資訊：
        - 科目名稱 (例如：科目名稱： 統計學(一))
        - 授課教師 (例如：教師簽名：皮世明 或 授課教師：...)
        - 考試學年度 (例如：113 學年度，保留原始學年度，不自行轉換為西元年)
        - 考試類型 (例如：期中考、期末考、平時測驗)
        若無法確認則保留空白，由使用者進行人工修改確認。
        """
        import re
        info = {
            "subject": "",
            "teacher": "",
            "year": "",
            "exam_type": ""
        }
        if not parsed_text:
            return info

        # 取前 2000 個字元（通常位於第 1 頁表頭）
        header_text = parsed_text[:2000]

        # 1. 科目名稱辨識
        m_subj = re.search(r'科目名稱[：:\s]+([^\s\n\r，,]+)', header_text)
        if m_subj:
            info["subject"] = m_subj.group(1).strip()

        # 2. 授課教師辨識
        m_teacher = re.search(r'(?:教師簽名|授課教師|命題教師|教師)[：:\s]+([^\s\n\r，,]+)', header_text)
        if m_teacher:
            t = m_teacher.group(1).strip()
            # 排除常見非人名欄位標題
            if t not in ["考試時間", "開課班級", "課程代碼", "學年度"]:
                info["teacher"] = t

        # 3. 學年度辨識 (保留原始學年度，如 "113 學年度")
        m_year = re.search(r'([1-9]\d{1,2})\s*學年度', header_text)
        if m_year:
            info["year"] = f"{m_year.group(1)} 學年度"
        else:
            # 嘗試抓取 113年 或 2024年
            m_year2 = re.search(r'([1-9]\d{1,3})\s*年(?:度)?', header_text)
            if m_year2:
                info["year"] = m_year2.group(0).strip()

        # 4. 考試類型辨識 (依勾選符號或關鍵字)
        if re.search(r'[☑■✓]\s*期中', header_text) or "期中考" in header_text or "期中考試" in header_text:
            info["exam_type"] = "期中考"
        elif re.search(r'[☑■✓]\s*期末|[☑■✓]\s*學期\s*考試', header_text) or "期末考" in header_text:
            info["exam_type"] = "期末考"
        elif "小考" in header_text or "平時" in header_text:
            info["exam_type"] = "平時測驗"

        return info

    @classmethod
    def update_exam_metadata(
        cls,
        record_id: str,
        subject: str,
        teacher: str,
        year: str,
        exam_type: str
    ) -> Dict[str, Any]:
        """
        更新已儲存考卷的基本資訊（支援人工編輯與自動辨識套用）
        """
        current_records = cls._load_metadata()
        target_record = next((r for r in current_records if r["id"] == record_id), None)

        if not target_record:
            return {"success": False, "message": "找不到指定的考題記錄！"}

        if subject and subject.strip():
            target_record["subject"] = subject.strip()
        if teacher and teacher.strip():
            target_record["teacher"] = teacher.strip()
        if year and str(year).strip():
            target_record["year"] = str(year).strip()
        if exam_type and exam_type.strip():
            target_record["exam_type"] = exam_type.strip()

        cls._save_metadata(current_records)
        return {
            "success": True,
            "message": f"成功更新考題基本資訊：{target_record.get('filename')}！",
            "record": target_record
        }
