# src/data/parser_service.py
"""
考題文字讀取與解析服務層 (Document Parser Service)。
負責：
1. 使用 PyMuPDF (pymupdf) 讀取 PDF 檔案：
   - 版面區域辨識：區分「頁首考試資訊」、「主要考題內容區」、「左右兩側邊界區」與「頁尾說明」
   - 解決兩側直排裝飾文字（如「請勿在此線以外命題」）干擾主要題目與選項的問題
   - 保留頁首、頁尾、勾選欄位、題號、題目內文、選項 (a/b/c/d) 與數學公式的真實順序
   - 左右邊界文字獨立整理，不混入考題本文
2. 使用 python-docx 讀取 DOCX 檔案（段落與表格文字讀取）
3. 提供統一的解析介面與統計資訊 (頁數/段落數、總字數、讀取狀態)
"""
import os
from typing import Dict, Any, List

class DocumentParserService:
    """提供 PDF 與 DOCX 考題文字內容擷取"""

    @classmethod
    def _parse_page_layout(cls, page, page_num: int, total_pages: int) -> str:
        """
        對單一 PDF 頁面執行結構化版面區域辨識：
        1. 區分左右兩側邊界區 (Left/Right Margins)，獨立擷取，不混雜入主考題
        2. 主要版面區 (Main Body) 依序分離：
           - 頁首考試資訊 (Header)
           - 核心考題與題型選項 (Exam Content)
           - 頁尾與試題提示 (Footer)
        """
        import pymupdf

        w, h = page.rect.width, page.rect.height

        # 1. 偵測左右兩側邊緣裝飾文字 (寬度約 28 pt，避免直排文字滲入題目中央)
        margin_w = 28.0
        left_clip = pymupdf.Rect(0, 0, margin_w, h)
        right_clip = pymupdf.Rect(w - margin_w, 0, w, h)
        main_clip = pymupdf.Rect(margin_w, 0, w - margin_w, h)

        left_text = page.get_text("text", clip=left_clip, sort=True).replace("\n", "").strip()
        right_text = page.get_text("text", clip=right_clip, sort=True).replace("\n", "").strip()

        # 2. 擷取主要區域文字 (sort=True 依自然閱讀順序)
        main_text = page.get_text("text", clip=main_clip, sort=True)
        main_lines = [l.rstrip() for l in main_text.splitlines() if l.strip()]

        header_lines: List[str] = []
        body_lines: List[str] = []
        footer_lines: List[str] = []

        # 頁首關鍵字詞過濾
        header_keywords = [
            "中原大學", "考試命題紙", "科目名稱：", "開課班級：", "教師簽名：",
            "考試時間：", "課程代碼：", "本份試題共", "可攜帶", "應考",
            "直接在命題紙上作答", "請勿在背面命題", "考試總分：", "上學期", "下學期", "期中", "學期 考試"
        ]

        # 頁尾關鍵字詞過濾
        footer_keywords = [
            "教育理念", "請勿在此線以下命題", "請   勿   在   此   線   以   下   命   題"
        ]

        for line in main_lines:
            stripped = line.strip()
            # 判斷是否屬於頁首資訊 (主要在頁面上半部)
            if any(k in stripped for k in header_keywords) and len(body_lines) == 0:
                header_lines.append(stripped)
            # 判斷是否屬於頁尾提示 (在頁面底部)
            elif any(k in stripped for k in footer_keywords):
                footer_lines.append(stripped)
            else:
                body_lines.append(line)

        # 3. 結構化組裝輸出
        sections = [f"--- [第 {page_num} 頁 / 共 {total_pages} 頁] ---"]

        # 邊界獨立註記（若存在）
        margin_notes = []
        if left_text:
            margin_notes.append(f"左側邊界註記：{left_text}")
        if right_text:
            margin_notes.append(f"右側邊界註記：{right_text}")
        if margin_notes:
            sections.append(f"【邊界文字】{' | '.join(margin_notes)}")

        # 頁首資訊
        if header_lines:
            sections.append("【考試資訊】")
            sections.append("\n".join(header_lines))
            sections.append("")

        # 主要考題內容
        if body_lines:
            sections.append("【考題內容】")
            sections.append("\n".join(body_lines))

        # 頁尾說明
        if footer_lines:
            sections.append("")
            sections.append("【頁尾註記】")
            sections.append("\n".join(footer_lines))

        return "\n".join(sections)

    @classmethod
    def extract_text_from_pdf(cls, file_path: str) -> Dict[str, Any]:
        """
        從 PDF 檔案提取純文字，支援多頁結構化與版面區域辨識。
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
                page_text = cls._parse_page_layout(page, page_num + 1, page_count).strip()
                if page_text:
                    extracted_pages.append(page_text)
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
