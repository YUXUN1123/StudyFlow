# src/data/pdf_export_service.py
"""StudyFlow 完整學習文件 PDF 匯出服務（PdfExportService）

技術架構（經實際繁體中文＋數學公式 PDF 視覺驗收）：
1. 採用虛擬環境內建 pymupdf.Story（免裝 GTK / WeasyPrint / LaTeX / 外部瀏覽器），
   同時載入繁體中文正常體、繁體中文粗體與完整數學符號字型（Cambria / Segoe UI Symbol / DejaVu Sans），
   確保繁體中文標題粗體清晰且 ∑、≤、≥、≈、∈、⊆、Ω、σ、√ 等數學符號零缺字。
2. 搭配 LearningDocumentRenderer 平面 rowspan="2" 方程式表格，於 PDF 呈現真正水平對齊之直式分式。
3. 輸出後執行 doc.subset_fonts() + garbage=4 + deflate=True，兼顧高品質與輕量檔案體積（通常 < 300KB）。
4. 自動加入正式 A4 頁眉與「第 X / N 頁」頁碼，絕不夾雜任何內部 ID、快取資訊、模型名稱或除錯資訊。
5. 若環境無可用中文字型或 Story 算繪異常，安全退回匯出含 @page A4 與 @media print 之可列印獨立 HTML 備案。
"""

import os
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from src.config import EXPORT_TEMP_DIR
from src.data.learning_document_renderer import (
    get_academic_document_css,
    render_chapter_review_document_html,
    render_study_note_document_html,
)

_CANDIDATE_CJK_FONTS: Tuple[str, ...] = (
    "C:/Windows/Fonts/msjh.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/kaiu.ttf",
    "C:/Windows/Fonts/mingliu.ttc",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)

_CANDIDATE_CJK_BOLD_FONTS: Tuple[str, ...] = (
    "C:/Windows/Fonts/msjhbd.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
)

_CANDIDATE_MATH_FONTS: Tuple[str, ...] = (
    "C:/Windows/Fonts/cambria.ttc",
    "C:/Windows/Fonts/seguisym.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/System/Library/Fonts/Supplemental/STIXGeneral.otf",
)


def _safe_filename(title: str, default_prefix: str = "studyflow_doc") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", str(title or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("_.")
    if not cleaned:
        cleaned = default_prefix
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{cleaned[:48]}_{ts}_{uuid.uuid4().hex[:6]}"


def detect_cjk_font() -> Optional[str]:
    for fp in _CANDIDATE_CJK_FONTS:
        if os.path.exists(fp):
            return fp
    return None


def detect_cjk_bold_font() -> Optional[str]:
    for fp in _CANDIDATE_CJK_BOLD_FONTS:
        if os.path.exists(fp):
            return fp
    return None


def detect_math_font() -> Optional[str]:
    for fp in _CANDIDATE_MATH_FONTS:
        if os.path.exists(fp):
            return fp
    return None


class PdfExportService:
    """將完整學習文件 HTML 輸出為高品質 A4 繁中＋數學排版 PDF（支援 HTML 列印備案）"""

    @classmethod
    def export_html_to_pdf(
        cls,
        *,
        body_html: str,
        standalone_html: str,
        doc_title: str,
        header_label: str = "StudyFlow 學習講義",
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_dir = os.path.abspath(output_dir or EXPORT_TEMP_DIR)
        os.makedirs(target_dir, exist_ok=True)
        base_name = _safe_filename(doc_title)
        pdf_path = os.path.join(target_dir, f"{base_name}.pdf")
        raw_tmp_pdf = os.path.join(target_dir, f".{base_name}.raw.pdf")

        font_path = detect_cjk_font()
        if font_path is None:
            # 無可用 CJK 字型：安全退回列印友善獨立 HTML 備案
            html_path = os.path.join(target_dir, f"{base_name}_print.html")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(standalone_html)
            return {
                "success": True,
                "file_path": html_path,
                "format": "html_print_fallback",
                "page_count": 1,
                "byte_size": os.path.getsize(html_path),
                "font_used": None,
                "notice": "本環境未偵測到系統繁體中文字型，已輸出可列印 A4 HTML 備案檔（可用瀏覽器直接列印存成 PDF）。",
                "error": None,
            }

        try:
            import pymupdf

            bold_font_path = detect_cjk_bold_font()
            math_font_path = detect_math_font()

            font_dirs: List[str] = []
            for p in (font_path, bold_font_path, math_font_path):
                if p:
                    d = os.path.dirname(p)
                    if d and d not in font_dirs:
                        font_dirs.append(d)

            archive = pymupdf.Archive(font_dirs[0])
            for extra_dir in font_dirs[1:]:
                archive.add(extra_dir)

            font_file_name = os.path.basename(font_path)
            font_face_rules: List[str] = [
                f"@font-face {{ font-family: CJK; src: url({font_file_name}); font-weight: normal; }}"
            ]
            if bold_font_path:
                font_face_rules.append(
                    f"@font-face {{ font-family: CJK; src: url({os.path.basename(bold_font_path)}); font-weight: bold; }}"
                )
            if math_font_path:
                math_fname = os.path.basename(math_font_path)
                font_face_rules.append(
                    f"@font-face {{ font-family: MathSym; src: url({math_fname}); font-weight: normal; }}"
                )
                font_face_rules.append(
                    f"@font-face {{ font-family: MathSym; src: url({math_fname}); font-weight: bold; }}"
                )
                body_font_stack = "CJK, MathSym, sans-serif"
                math_font_stack = "MathSym, CJK, serif"
            else:
                body_font_stack = "CJK, sans-serif"
                math_font_stack = "CJK, serif"

            css = (
                "\n".join(font_face_rules)
                + "\n"
                + get_academic_document_css(
                    font_family=body_font_stack,
                    math_font_family=math_font_stack,
                )
            )

            story = pymupdf.Story(html=body_html, user_css=css, archive=archive)
            writer = pymupdf.DocumentWriter(raw_tmp_pdf)
            mediabox = pymupdf.paper_rect("a4")
            # A4 (595 x 842 pt)：上下 56pt（~20mm）、左右 48pt（~17mm）頁邊距
            where = mediabox + (48, 56, -48, -56)
            more = True
            guard_pages = 0
            while more and guard_pages < 200:
                dev = writer.begin_page(mediabox)
                more, _ = story.place(where)
                story.draw(dev)
                writer.end_page()
                guard_pages += 1
            writer.close()

            doc = pymupdf.open(raw_tmp_pdf)
            try:
                total_pages = len(doc)
                for idx, page in enumerate(doc, start=1):
                    # 頂部頁眉與細底線
                    page.insert_text(
                        (48, 34),
                        header_label[:60],
                        fontsize=8.5,
                        fontname="cjk",
                        fontfile=font_path,
                        color=(0.38, 0.44, 0.52),
                    )
                    page.draw_line(
                        (48, 40),
                        (mediabox.width - 48, 40),
                        color=(0.82, 0.86, 0.90),
                        width=0.5,
                    )
                    # 底部細線與頁碼
                    page.draw_line(
                        (48, mediabox.height - 40),
                        (mediabox.width - 48, mediabox.height - 40),
                        color=(0.82, 0.86, 0.90),
                        width=0.5,
                    )
                    page.insert_text(
                        (mediabox.width - 115, mediabox.height - 26),
                        f"第 {idx} / {total_pages} 頁",
                        fontsize=8.5,
                        fontname="cjk",
                        fontfile=font_path,
                        color=(0.38, 0.44, 0.52),
                    )
                doc.subset_fonts()
                doc.save(pdf_path, garbage=4, deflate=True)
            finally:
                doc.close()
                if os.path.exists(raw_tmp_pdf):
                    try:
                        os.remove(raw_tmp_pdf)
                    except OSError:
                        pass

            return {
                "success": True,
                "file_path": pdf_path,
                "format": "pdf",
                "page_count": total_pages,
                "byte_size": os.path.getsize(pdf_path),
                "font_used": font_file_name,
                "math_font_used": os.path.basename(math_font_path) if math_font_path else None,
                "notice": f"已成功匯出 A4 繁體中文學習講義 PDF（共 {total_pages} 頁）。",
                "error": None,
            }
        except Exception as e:
            if os.path.exists(raw_tmp_pdf):
                try:
                    os.remove(raw_tmp_pdf)
                except OSError:
                    pass
            html_path = os.path.join(target_dir, f"{base_name}_print.html")
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(standalone_html)
            return {
                "success": True,
                "file_path": html_path,
                "format": "html_print_fallback",
                "page_count": 1,
                "byte_size": os.path.getsize(html_path),
                "font_used": None,
                "notice": f"PDF 直接算繪失敗（{e}），已自動改為輸出可列印 A4 HTML 備案檔。",
                "error": str(e),
            }

    @classmethod
    def export_study_note_pdf(
        cls,
        note_bundle: Dict[str, Any],
        *,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """匯出 StudyNote 正式學習講義 PDF（包含最新使用者修訂、不含任何內部 ID／快取／除錯資訊，絕不修改原講義資料）。"""
        note = note_bundle.get("note") or {}
        user_ed = note_bundle.get("user_edited_content")
        title = (
            (user_ed.get("title") if isinstance(user_ed, dict) and str(user_ed.get("title") or "").strip() else None)
            or note.get("title")
            or "StudyFlow_教材講義"
        )
        body_html = render_study_note_document_html(note_bundle, for_pdf=True, clean_export=True)
        standalone_html = render_study_note_document_html(note_bundle, for_pdf=False, clean_export=True)
        subj = str(note.get("subject_name") or "").strip()
        header_lbl = f"StudyFlow 學習講義｜{subj}" if subj else "StudyFlow 學習講義"
        return cls.export_html_to_pdf(
            body_html=body_html,
            standalone_html=standalone_html,
            doc_title=title,
            header_label=header_lbl,
            output_dir=output_dir,
        )

    @classmethod
    def export_chapter_review_pdf(
        cls,
        review_bundle: Dict[str, Any],
        *,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        rev = review_bundle.get("review") or {}
        title = rev.get("title") or "StudyFlow_個人化章節複習"
        body_html = render_chapter_review_document_html(review_bundle, for_pdf=True)
        standalone_html = render_chapter_review_document_html(review_bundle, for_pdf=False)
        subj = str(rev.get("subject_name") or "").strip()
        header_lbl = f"StudyFlow 個人化章節複習｜{subj}" if subj else "StudyFlow 個人化章節複習"
        return cls.export_html_to_pdf(
            body_html=body_html,
            standalone_html=standalone_html,
            doc_title=title,
            header_label=header_lbl,
            output_dir=output_dir,
        )
