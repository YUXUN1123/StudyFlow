# src/data/parser_service.py
"""
考題文字讀取與解析服務層 (Document Parser Service)。
負責：
1. 使用 PyMuPDF (fitz) 讀取 PDF 檔案（支援多頁解析、空文字判定、例外攔截）
2. 使用 python-docx 讀取 DOCX 檔案（支援段落與表格文字讀取、格式錯誤攔截）
3. 提供統一的解析介面與統計資訊 (頁數/段落數、總字數、讀取狀態)
"""
import os
from typing import Dict, Any

class DocumentParserService:
    """提供 PDF 與 DOCX 考題文字內容擷取"""

    @classmethod
    def extract_text_from_pdf(cls, file_path: str) -> Dict[str, Any]:
        """
        從 PDF 檔案提取純文字，支援多頁結構化讀取。
        """
        import pymupdf  # 支援現代 PyMuPDF 匯入規範

        if not os.path.exists(file_path):
            return {
                "success": False,
                "error": "檔案不存在，請確認該檔案是否已被移動或刪除。",
                "text": "",
                "page_count": 0,
                "char_count": 0
            }

        try:
            doc = pymupdf.open(file_path)
            page_count = len(doc)
            
            if page_count == 0:
                doc.close()
                return {
                    "success": False,
                    "error": "PDF 檔案為空白文件，無任何頁面內容。",
                    "text": "",
                    "page_count": 0,
                    "char_count": 0
                }

            extracted_pages = []
            total_chars = 0

            for page_num in range(page_count):
                page = doc[page_num]
                text = page.get_text("text").strip()
                if text:
                    extracted_pages.append(f"--- [第 {page_num + 1} 頁 / 共 {page_count} 頁] ---\n{text}")
                    total_chars += len(text)
                else:
                    extracted_pages.append(f"--- [第 {page_num + 1} 頁 / 共 {page_count} 頁] ---\n(本頁無可辨識之文字，可能為純掃描圖片)")

            doc.close()
            full_text = "\n\n".join(extracted_pages)

            if total_chars == 0:
                return {
                    "success": False,
                    "error": "未能提取到任何文字。該 PDF 可能為掃描圖片或純圖像組成，缺少可選取之文字圖層。",
                    "text": full_text,
                    "page_count": page_count,
                    "char_count": 0
                }

            return {
                "success": True,
                "error": None,
                "text": full_text,
                "page_count": page_count,
                "char_count": total_chars
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"讀取 PDF 檔案時發生錯誤：{str(e)}（可能檔案損壞或格式不支援）",
                "text": "",
                "page_count": 0,
                "char_count": 0
            }

    @classmethod
    def extract_text_from_docx(cls, file_path: str) -> Dict[str, Any]:
        """
        從 DOCX 檔案提取純文字（包含段落與表格文字）。
        """
        import docx

        if not os.path.exists(file_path):
            return {
                "success": False,
                "error": "檔案不存在，請確認該檔案是否已被移動或刪除。",
                "text": "",
                "paragraph_count": 0,
                "char_count": 0
            }

        try:
            doc = docx.Document(file_path)
            lines = []
            
            # 讀取段落文字
            for p in doc.paragraphs:
                text = p.text.strip()
                if text:
                    lines.append(text)

            # 讀取表格中的文字（許多老師的考卷以表格排版）
            for table in doc.tables:
                for row in table.rows:
                    row_texts = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_texts:
                        lines.append(" | ".join(row_texts))

            full_text = "\n\n".join(lines)
            total_chars = len("".join(lines))
            paragraph_count = len(lines)

            if total_chars == 0:
                return {
                    "success": False,
                    "error": "DOCX 檔案內容為空，未包含任何段落或表格文字。",
                    "text": "",
                    "paragraph_count": 0,
                    "char_count": 0
                }

            return {
                "success": True,
                "error": None,
                "text": full_text,
                "paragraph_count": paragraph_count,
                "char_count": total_chars
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"讀取 DOCX 檔案時發生錯誤：{str(e)}（可能為舊版 .doc 二進制檔案或檔案損毀）",
                "text": "",
                "paragraph_count": 0,
                "char_count": 0
            }

    @classmethod
    def parse_exam_file(cls, file_path: str) -> Dict[str, Any]:
        """
        根據副檔名自動分派至合適的解析引擎。
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            result = cls.extract_text_from_pdf(file_path)
            result["file_type"] = "PDF"
            return result
        elif ext == ".docx":
            result = cls.extract_text_from_docx(file_path)
            result["file_type"] = "DOCX"
            return result
        else:
            return {
                "success": False,
                "error": f"不支援的檔案副檔名：{ext}，僅支援 .pdf 與 .docx 格式。",
                "text": "",
                "file_type": ext,
                "char_count": 0
            }
