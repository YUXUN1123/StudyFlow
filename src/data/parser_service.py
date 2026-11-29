# src/data/parser_service.py
"""
考題文字讀取與解析服務層 (Document Parser Service)。
負責：
1. 使用 PyMuPDF (pymupdf) 讀取 PDF 檔案：
   - 採用區塊與行座標自然聚合排序 (sort=True 搭配視覺行合併)
   - 解決分散字元垂直孤立排列問題 (如「請勿在此線以下命題」)
   - 保留頁首、頁尾、勾選欄位、題號、題目內文、選項 (a/b/c/d) 與數學公式結構
2. 使用 python-docx 讀取 DOCX 檔案（段落與表格文字讀取）
3. 提供統一的解析介面與統計資訊 (頁數/段落數、總字數、讀取狀態)
"""
import os
from typing import Dict, Any, List

class DocumentParserService:
    """提供 PDF 與 DOCX 考題文字內容擷取"""

    @classmethod
    def _reconstruct_page_lines(cls, page) -> str:
        """
        以視覺閱讀順序重新重組頁面文字：
        1. 優先使用 PyMuPDF 具備版面排序的 get_text('text', sort=True)
        2. 清理過度斷行的單字問題，並確保水平連續文字自然合併
        3. 完整保留題目序號、選項與公式
        """
        # 1. 取得排序後的文字
        text_sorted = page.get_text("text", sort=True)
        if not text_sorted.strip():
            return ""

        raw_lines = text_sorted.splitlines()
        reconstructed_lines: List[str] = []

        # 緩衝區用來暫存可能被誤拆成單字垂直排列的行
        single_char_buffer: List[str] = []

        for line in raw_lines:
            stripped = line.strip()
            
            # 若為單一中文字（或標點），可能是垂直排版或間距過大被拆開的字
            # 例如：請 / 勿 / 在 / 此 / 線 / 以 / 下 / 命 / 題
            if len(stripped) == 1 and ('\u4e00' <= stripped <= '\u9fff' or stripped in '，。、；：！？'):
                single_char_buffer.append(stripped)
                continue
            else:
                # 遇到非單字行時，若緩衝區有暫存的單字
                if single_char_buffer:
                    if len(single_char_buffer) >= 3:
                        # 3 個字以上連續單字行，合併為完整橫向語句
                        merged_chars = "".join(single_char_buffer)
                        reconstructed_lines.append(merged_chars)
                    else:
                        # 少於 3 個字，依序加入
                        reconstructed_lines.extend(single_char_buffer)
                    single_char_buffer.clear()

                reconstructed_lines.append(line)

        # 處理結尾剩餘的單字緩衝區
        if single_char_buffer:
            if len(single_char_buffer) >= 3:
                merged_chars = "".join(single_char_buffer)
                reconstructed_lines.append(merged_chars)
            else:
                reconstructed_lines.extend(single_char_buffer)
            single_char_buffer.clear()

        # 合併為整頁文字，清理連續多餘的空行 (最多保留一個空行)
        cleaned_page_text = []
        consecutive_blank = 0
        for l in reconstructed_lines:
            if not l.strip():
                consecutive_blank += 1
                if consecutive_blank <= 1:
                    cleaned_page_text.append("")
            else:
                consecutive_blank = 0
                cleaned_page_text.append(l)

        return "\n".join(cleaned_page_text)

    @classmethod
    def extract_text_from_pdf(cls, file_path: str) -> Dict[str, Any]:
        """
        從 PDF 檔案提取純文字，支援多頁結構化與版面順序重組。
        """
        import pymupdf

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
                page_text = cls._reconstruct_page_lines(page).strip()
                if page_text:
                    extracted_pages.append(f"--- [第 {page_num + 1} 頁 / 共 {page_count} 頁] ---\n{page_text}")
                    total_chars += len(page_text)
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
