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

    @classmethod
    def export_practice_worksheet_pdf(
        cls,
        questions: List[Dict[str, Any]],
        *,
        version: str = "student",
        subject: str = "",
        chapter: str = "",
        title: str = "",
        export_date: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """匯出個人化練習卷 PDF（支援學生作答版與教師參考版，涵蓋單選／多選／是非／簡答／計算題）。"""
        if not isinstance(questions, list) or not questions:
            return {
                "success": False,
                "file_path": None,
                "format": None,
                "page_count": 0,
                "byte_size": 0,
                "font_used": None,
                "notice": None,
                "error": "目前沒有可匯出的練習題目，請先產生或開始練習後再匯出。",
            }
        norm_ver = str(version or "student").strip().lower()
        if norm_ver not in ("student", "teacher"):
            return {
                "success": False,
                "file_path": None,
                "format": None,
                "page_count": 0,
                "byte_size": 0,
                "font_used": None,
                "notice": None,
                "error": f"不支援的匯出版本：{version}（僅支援 student 或 teacher）。",
            }

        ver_label = "教師參考版" if norm_ver == "teacher" else "學生作答版"
        eff_subject = str(subject or "").strip() or str(
            next((q.get("subject") for q in questions if isinstance(q, dict) and str(q.get("subject") or "").strip()), "")
        ).strip() or "未分類科目"
        eff_chapter = str(chapter or "").strip() or str(
            next(
                (
                    q.get("chapter_name") or q.get("chapter") or q.get("unit_or_concept") or q.get("topic")
                    for q in questions
                    if isinstance(q, dict)
                    and str(q.get("chapter_name") or q.get("chapter") or q.get("unit_or_concept") or q.get("topic") or "").strip()
                ),
                "",
            )
        ).strip() or "綜合範圍"
        eff_date = str(export_date or datetime.now().strftime("%Y-%m-%d")).strip()
        eff_title = str(title or "").strip() or f"{eff_subject}_{eff_chapter}_練習卷_{ver_label}"

        body_html = render_practice_worksheet_html(
            questions,
            version=norm_ver,
            subject=eff_subject,
            chapter=eff_chapter,
            export_date=eff_date,
            for_pdf=True,
        )
        standalone_html = render_practice_worksheet_html(
            questions,
            version=norm_ver,
            subject=eff_subject,
            chapter=eff_chapter,
            export_date=eff_date,
            for_pdf=False,
        )
        header_lbl = f"StudyFlow 練習卷（{ver_label}）｜{eff_subject}"
        return cls.export_html_to_pdf(
            body_html=body_html,
            standalone_html=standalone_html,
            doc_title=eff_title,
            header_label=header_lbl,
            output_dir=output_dir,
        )


_LATEX_SYMBOL_MAP: Tuple[Tuple[str, str], ...] = (
    (r"\leq", "≤"), (r"\le", "≤"), (r"\geq", "≥"), (r"\ge", "≥"),
    (r"\neq", "≠"), (r"\ne", "≠"), (r"\approx", "≈"), (r"\equiv", "≡"),
    (r"\times", "×"), (r"\cdot", "·"), (r"\div", "÷"), (r"\pm", "±"),
    (r"\infty", "∞"), (r"\sum", "∑"), (r"\prod", "∏"), (r"\int", "∫"),
    (r"\partial", "∂"), (r"\nabla", "∇"), (r"\in", "∈"), (r"\notin", "∉"),
    (r"\subseteq", "⊆"), (r"\subset", "⊂"), (r"\cup", "∪"), (r"\cap", "∩"),
    (r"\rightarrow", "→"), (r"\to", "→"), (r"\Rightarrow", "⇒"),
    (r"\leftrightarrow", "↔"), (r"\Leftrightarrow", "⇔"),
    (r"\alpha", "α"), (r"\beta", "β"), (r"\gamma", "γ"), (r"\delta", "δ"),
    (r"\epsilon", "ε"), (r"\theta", "θ"), (r"\lambda", "λ"), (r"\mu", "μ"),
    (r"\pi", "π"), (r"\rho", "ρ"), (r"\sigma", "σ"), (r"\tau", "τ"),
    (r"\phi", "φ"), (r"\omega", "ω"), (r"\Delta", "Δ"), (r"\Sigma", "Σ"),
    (r"\Omega", "Ω"), (r"\Phi", "Φ"),
)


def _format_worksheet_math_text(raw: Any) -> str:
    """將題幹／解析中的常見 LaTeX 語法轉為乾淨 Unicode 數學符號並跳脫 HTML。"""
    import html as _html

    text = str(raw or "").strip()
    if not text:
        return ""
    # 轉換 \frac{a}{b} -> (a)/(b)、\sqrt{x} -> √(x)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", text)
    for latex_cmd, uni in _LATEX_SYMBOL_MAP:
        text = text.replace(latex_cmd, uni)
    # 移除 $ / $$ 與 \( \) \[ \] 分隔符
    text = text.replace("$$", "").replace("$", "")
    text = text.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    text = text.replace(r"\left", "").replace(r"\right", "")
    escaped = _html.escape(text)
    # 保留換行
    return escaped.replace("\n", "<br/>")


def _normalize_worksheet_qtype(question: Dict[str, Any]) -> str:
    raw = str(question.get("question_type") or question.get("type") or "").strip()
    if "多選" in raw:
        return "多選題"
    if "單選" in raw:
        return "單選題"
    if "是非" in raw or "判斷" in raw:
        return "是非題"
    if "計算" in raw or "推導" in raw or "證明" in raw:
        return "計算題"
    if "簡答" in raw or "申論" in raw or "問答" in raw:
        return "簡答題"
    if "選擇" in raw:
        ans = question.get("correct_answer") or question.get("reference_answer") or question.get("answer")
        if isinstance(ans, list) and len(ans) > 1:
            return "多選題"
        if isinstance(ans, str) and ("," in ans or "、" in ans):
            return "多選題"
        return "單選題"
    return raw or "練習題"


def _format_answer_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "正確 (True)" if val else "錯誤 (False)"
    if isinstance(val, list):
        return "、".join(str(x).strip() for x in val if str(x).strip())
    s = str(val).strip()
    if s.lower() == "true":
        return "正確 (True)"
    if s.lower() == "false":
        return "錯誤 (False)"
    return s


def _format_question_citations_text(citations: Any) -> str:
    """將題目 material_citations 格式化為完整來源文字（保留全部來源與頁碼，無來源時回傳空字串）。"""
    if not isinstance(citations, list) or not citations:
        return ""
    parts: List[str] = []
    seen = set()
    for c in citations:
        if not isinstance(c, dict):
            continue
        title = str(c.get("material_title") or c.get("filename") or c.get("material_id") or "").strip()
        page = c.get("page")
        sec_idx = c.get("section_index")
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
    return "、".join(parts)


def render_practice_worksheet_html(
    questions: List[Dict[str, Any]],
    *,
    version: str = "student",
    subject: str = "未分類科目",
    chapter: str = "綜合範圍",
    export_date: str = "",
    for_pdf: bool = True,
) -> str:
    """渲染個人化練習卷 HTML（學生作答版嚴格不含答案與解析；教師參考版含正確答案與解析）。"""
    import html as _html

    is_teacher = str(version).strip().lower() == "teacher"
    ver_label = "教師參考版（含答案與解析）" if is_teacher else "學生作答版"
    eff_date = export_date or datetime.now().strftime("%Y-%m-%d")

    student_info_bar = (
        ""
        if is_teacher
        else (
            '<div style="margin:10px 0 14px 0;padding:8px 12px;border:1px solid #CBD5E1;'
            'border-radius:6px;background:#F8FAFC;font-size:10.5pt;color:#1E293B;">'
            '姓名：________________　　學號：________________　　得分：________'
            '</div>'
        )
    )

    q_blocks: List[str] = []
    for idx, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            continue
        qtype = _normalize_worksheet_qtype(q)
        diff = str(q.get("difficulty") or "").strip()
        stem = _format_worksheet_math_text(
            q.get("question_text") or q.get("stem") or q.get("content") or q.get("prompt") or ""
        )
        badge_text = f"{qtype}｜{diff}" if diff else qtype

        # 選項排版
        options_html = ""
        raw_opts = q.get("options") or []
        if qtype in ("單選題", "多選題") and isinstance(raw_opts, list) and raw_opts:
            opt_rows = []
            for o_idx, opt in enumerate(raw_opts):
                if isinstance(opt, dict):
                    lbl = str(opt.get("label") or chr(65 + o_idx)).strip()
                    txt = _format_worksheet_math_text(opt.get("text") or opt.get("content") or "")
                    opt_rows.append(f'<div style="margin:3px 0 3px 16px;">({ _html.escape(lbl) }) {txt}</div>')
                else:
                    txt = _format_worksheet_math_text(opt)
                    # 若選項本身尚未含 (A)/A. 前綴則自動補上
                    if re.match(r"^[(\[（]?[A-Ha-h][)\]）\.、\s]", str(opt).strip()):
                        opt_rows.append(f'<div style="margin:3px 0 3px 16px;">{txt}</div>')
                    else:
                        opt_rows.append(f'<div style="margin:3px 0 3px 16px;">({chr(65 + o_idx)}) {txt}</div>')
            options_html = '<div style="margin-top:6px;">' + "".join(opt_rows) + "</div>"
        elif qtype == "是非題":
            options_html = (
                '<div style="margin:6px 0 0 16px;color:#334155;">'
                '(　) 正確（True）　　　(　) 錯誤（False）'
                '</div>'
            )

        # 作答區（學生版）或 參考答案與解析（教師版）
        tail_html = ""
        if not is_teacher:
            if qtype == "計算題":
                tail_html = (
                    '<div style="margin-top:8px;padding:8px 10px;border:1px dashed #94A3B8;'
                    'border-radius:4px;min-height:110px;color:#94A3B8;font-size:9pt;">'
                    '【計算過程與作答區】<br/><br/><br/><br/><br/>'
                    '</div>'
                )
            elif qtype == "簡答題":
                tail_html = (
                    '<div style="margin-top:8px;padding:8px 10px;border:1px dashed #94A3B8;'
                    'border-radius:4px;min-height:72px;color:#94A3B8;font-size:9pt;">'
                    '【作答區】<br/><br/><br/>'
                    '</div>'
                )
            else:
                tail_html = (
                    '<div style="margin-top:6px;font-size:9.5pt;color:#475569;">'
                    '作答：____________'
                    '</div>'
                )
        else:
            ans_str = _format_worksheet_math_text(
                _format_answer_value(
                    q.get("correct_answer")
                    if q.get("correct_answer") not in (None, "")
                    else (q.get("reference_answer") or q.get("answer"))
                )
            ) or "（尚未提供標準答案）"
            exp_str = _format_worksheet_math_text(
                q.get("explanation") or q.get("detailed_explanation") or q.get("solution") or ""
            ) or "（尚未提供詳細解析）"
            tail_html = (
                '<div style="margin-top:8px;padding:8px 12px;border-left:3px solid #0F766E;'
                'background:#F0FDFA;border-radius:4px;font-size:9.5pt;color:#134E4A;">'
                f'<div><b>參考答案：</b>{ans_str}</div>'
                f'<div style="margin-top:4px;"><b>解析：</b>{exp_str}</div>'
                '</div>'
            )

        cit_text = _format_question_citations_text(q.get("material_citations"))
        cit_html = (
            f'<div style="margin-top:6px;font-size:8.5pt;color:#64748B;">'
            f'教材來源：{_html.escape(cit_text)}</div>'
            if cit_text
            else ""
        )

        q_blocks.append(
            '<div class="sf-ws-question" style="page-break-inside:avoid;break-inside:avoid;'
            'margin-bottom:14px;padding:10px 12px;border:1px solid #E2E8F0;border-radius:6px;background:#FFFFFF;">'
            '<div style="margin-bottom:4px;">'
            f'<span style="font-weight:700;color:#0F172A;font-size:10.5pt;">第 {idx} 題</span> '
            f'<span style="display:inline-block;padding:1px 6px;border-radius:4px;background:#F1F5F9;'
            f'color:#334155;font-size:8.5pt;font-weight:600;">{_html.escape(badge_text)}</span>'
            '</div>'
            f'<div style="font-size:10.5pt;color:#0F172A;line-height:1.6;">{stem}</div>'
            f'{options_html}'
            f'{tail_html}'
            f'{cit_html}'
            '</div>'
        )

    body = (
        '<div style="margin-bottom:12px;padding-bottom:10px;border-bottom:2px solid #0F172A;">'
        f'<h1 style="margin:0 0 6px 0;font-size:16pt;color:#0F172A;">{_html.escape(subject)} — 個人化練習卷（{_html.escape(ver_label)}）</h1>'
        '<div style="font-size:9.5pt;color:#475569;">'
        f'<b>科目：</b>{_html.escape(subject)}　｜　'
        f'<b>章節：</b>{_html.escape(chapter)}　｜　'
        f'<b>題數：</b>{len(q_blocks)} 題　｜　'
        f'<b>日期：</b>{_html.escape(eff_date)}'
        '</div>'
        '</div>'
        f'{student_info_bar}'
        + "".join(q_blocks)
    )

    if for_pdf:
        return body

    css = get_academic_document_css()
    return (
        "<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'/>"
        f"<title>{_html.escape(subject)} 練習卷（{_html.escape(ver_label)}）</title>"
        f"<style>{css}</style></head><body>{body}</body></html>"
    )
