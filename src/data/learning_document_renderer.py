# src/data/learning_document_renderer.py
"""StudyFlow 完整學習文件渲染引擎（LearningDocumentRenderer）

職責：
1. 將 StudyNote（含共用 MKP document_sections 與使用者編輯版本）與 ChapterReview
   渲染為正式、連貫、學術講義風格的完整學習文件 HTML。
2. 內建明確白名單 LaTeX-to-HTML／PDF 數學排版器：
   - 支援行內數學 $...$ 與獨立區塊公式 $$...$$。
   - 網頁閱讀模式支援 CSS 垂直分式（.sf-frac）；PyMuPDF PDF 模式採用無框 rowspan="2" 平面方程式表格（.sf-eq-tbl），
     搭配 MathSym 字型堆疊呈現真正水平對齊的上下分數與完整數學符號。
   - 不支援環境（矩陣、align、cases、超過 2 層巢狀分數、自訂巨集）自動安全降級為等寬區塊，絕不破版。
3. 嚴格先跳脫 HTML 防 XSS，並支援 GFM Markdown 表格（自動換行不超出 A4 頁面）。
4. 正式匯出模式（for_pdf=True / clean_export=True）自動隱藏所有內部 ID、快取資訊、模型名稱與除錯欄位。
"""

import html
import re
from typing import Any, Dict, List, Optional, Tuple


SUPPORTED_LATEX_FEATURES: Tuple[str, ...] = (
    "簡單分數 \\frac{a}{b}（最多 2 層，網頁與 PDF 皆支援直式分式排版）",
    "上下標 x_i, x^2, x_{i}^{k} 與補集 \\overline{A}",
    "排列組合 \\binom{n}{r}、P(n,r)、C(n,r)、_nP_r、_nC_r",
    "常見希臘字母（α, β, γ, δ, ε, θ, λ, μ, π, ρ, σ, Σ, ω, Ω, Γ, Δ, Φ, Ψ）",
    "常見算子與符號（∑, ∏, ∫, √, ×, ·, ±, ∓, ÷, ≤, ≥, ≠, ≈, ≡, ∼, ∈, ∉, ∪, ∩, ⊆, ⊂, ∅, ∀, ∃, ¬, ∧, ∨, ∂, ∇, |, →, ⇒, ⇔, ∞, …）",
)

UNSUPPORTED_LATEX_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("matrix/bmatrix/pmatrix 矩陣環境", re.compile(r"\\begin\s*\{[bpvVB]?matrix\}", re.IGNORECASE)),
    ("align/eqnarray 多行對齊環境", re.compile(r"\\begin\s*\{(?:align|eqnarray|gather)\*?\}", re.IGNORECASE)),
    ("cases 分段函數環境", re.compile(r"\\begin\s*\{cases\}", re.IGNORECASE)),
    ("自訂巨集定義", re.compile(r"\\(?:newcommand|renewcommand|def)\b")),
)

_LATEX_SYMBOL_MAP: List[Tuple[str, str]] = [
    (r"\\sum(?![A-Za-z])", "∑"),
    (r"\\prod(?![A-Za-z])", "∏"),
    (r"\\int(?![A-Za-z])", "∫"),
    (r"\\infty(?![A-Za-z])", "∞"),
    (r"\\times(?![A-Za-z])", "×"),
    (r"\\cdot(?![A-Za-z])", "·"),
    (r"\\pm(?![A-Za-z])", "±"),
    (r"\\mp(?![A-Za-z])", "∓"),
    (r"\\div(?![A-Za-z])", "÷"),
    (r"\\leq(?![A-Za-z])|\\le(?![A-Za-z])", "≤"),
    (r"\\geq(?![A-Za-z])|\\ge(?![A-Za-z])", "≥"),
    (r"\\neq(?![A-Za-z])|\\ne(?![A-Za-z])", "≠"),
    (r"\\approx(?![A-Za-z])", "≈"),
    (r"\\equiv(?![A-Za-z])", "≡"),
    (r"\\sim(?![A-Za-z])", "∼"),
    (r"\\propto(?![A-Za-z])", "∝"),
    (r"\\notin(?![A-Za-z])", "∉"),
    (r"\\in(?![A-Za-z])", "∈"),
    (r"\\cup(?![A-Za-z])", "∪"),
    (r"\\cap(?![A-Za-z])", "∩"),
    (r"\\subseteq(?![A-Za-z])", "⊆"),
    (r"\\subset(?![A-Za-z])", "⊂"),
    (r"\\emptyset(?![A-Za-z])|\\varnothing(?![A-Za-z])", "∅"),
    (r"\\forall(?![A-Za-z])", "∀"),
    (r"\\exists(?![A-Za-z])", "∃"),
    (r"\\neg(?![A-Za-z])|\\lnot(?![A-Za-z])", "¬"),
    (r"\\land(?![A-Za-z])", "∧"),
    (r"\\lor(?![A-Za-z])", "∨"),
    (r"\\partial(?![A-Za-z])", "∂"),
    (r"\\nabla(?![A-Za-z])", "∇"),
    (r"\\mid(?![A-Za-z])", " | "),
    (r"\\Leftrightarrow(?![A-Za-z])|\\iff(?![A-Za-z])", "⇔"),
    (r"\\leftrightarrow(?![A-Za-z])", "↔"),
    (r"\\rightarrow(?![A-Za-z])|\\to(?![A-Za-z])", "→"),
    (r"\\Rightarrow(?![A-Za-z])", "⇒"),
    (r"\\alpha(?![A-Za-z])", "α"),
    (r"\\beta(?![A-Za-z])", "β"),
    (r"\\gamma(?![A-Za-z])", "γ"),
    (r"\\Gamma(?![A-Za-z])", "Γ"),
    (r"\\delta(?![A-Za-z])", "δ"),
    (r"\\Delta(?![A-Za-z])", "Δ"),
    (r"\\epsilon(?![A-Za-z])|\\varepsilon(?![A-Za-z])", "ε"),
    (r"\\theta(?![A-Za-z])", "θ"),
    (r"\\Theta(?![A-Za-z])", "Θ"),
    (r"\\lambda(?![A-Za-z])", "λ"),
    (r"\\Lambda(?![A-Za-z])", "Λ"),
    (r"\\mu(?![A-Za-z])", "μ"),
    (r"\\pi(?![A-Za-z])", "π"),
    (r"\\Pi(?![A-Za-z])", "Π"),
    (r"\\rho(?![A-Za-z])", "ρ"),
    (r"\\sigma(?![A-Za-z])", "σ"),
    (r"\\Sigma(?![A-Za-z])", "Σ"),
    (r"\\phi(?![A-Za-z])|\\varphi(?![A-Za-z])", "φ"),
    (r"\\Phi(?![A-Za-z])", "Φ"),
    (r"\\psi(?![A-Za-z])", "ψ"),
    (r"\\Psi(?![A-Za-z])", "Ψ"),
    (r"\\omega(?![A-Za-z])", "ω"),
    (r"\\Omega(?![A-Za-z])", "Ω"),
    (r"\\cdots(?![A-Za-z])|\\ldots(?![A-Za-z])|\\dots(?![A-Za-z])", "…"),
    (r"\\mathbb\{R\}", "ℝ"),
    (r"\\mathbb\{N\}", "ℕ"),
    (r"\\mathbb\{Z\}", "ℤ"),
    (r"\\mathbb\{Q\}", "ℚ"),
    (r"\\mathbb\{E\}", "𝔼"),
    (r"\\mathbb\{P\}", "ℙ"),
    (r"\\Pr(?![A-Za-z])", "Pr"),
    (r"\\(log|ln|exp|sin|cos|tan|lim|max|min|arg|det|Var|Cov)(?![A-Za-z])", r"\1"),
    (r"\\quad(?![A-Za-z])|\\qquad(?![A-Za-z])", "  "),
    (r"\\[,;!]", " "),
    (r"\\\{", "{"),
    (r"\\\}", "}"),
    (r"\\%", "%"),
    (r"\\binom\{([^{}]+)\}\{([^{}]+)\}", r"C(\1, \2)"),
    (r"\\overline\{([^{}]+)\}", r'<span class="sf-overline">\1</span>'),
    (r"\\bar\{([^{}]+)\}", r'<span class="sf-overline">\1</span>'),
    (r"\\hat\{([^{}]+)\}", r"\1̂"),
    (r"\\sqrt\{([^{}]+)\}", r"√(\1)"),
    (r"\\mathbf\{([^{}]+)\}", r"<b>\1</b>"),
    (r"\\(?:text|mathrm|operatorname)\{([^{}]+)\}", r"\1"),
    (r"\\(?:left|right|bigl|bigr|Bigl|Bigr|big|Big|bigg|Bigg)(?![A-Za-z])", ""),
]


def _merge_consecutive_ints(nums: List[int]) -> str:
    """將排序後之正整數頁碼合併為連續區間字串，例如 [34, 35, 36, 37, 38] -> '34–38'。"""
    unique = sorted({int(n) for n in nums if isinstance(n, int) and not isinstance(n, bool) and n > 0})
    if not unique:
        return ""
    ranges: List[str] = []
    start = prev = unique[0]
    for cur in unique[1:]:
        if cur == prev + 1:
            prev = cur
        else:
            ranges.append(f"{start}–{prev}" if start != prev else str(start))
            start = prev = cur
    ranges.append(f"{start}–{prev}" if start != prev else str(start))
    return "、".join(ranges)


def format_compact_sources_label(
    sources: List[Dict[str, Any]],
    *,
    prefix: str = "教材來源：",
) -> str:
    """將多筆來源壓縮為簡潔頁碼區間（連續頁碼自動合併，例如「教材來源：第 34–38 頁」或「第 34–38 頁」）。
    DOCX 來源嚴格保留段落／表格索引，絕不虛構頁碼。"""
    if not sources:
        return ""
    grouped: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for s in sources:
        if not isinstance(s, dict):
            continue
        title = str(s.get("material_title") or "").strip() or "教材"
        ft = str(s.get("file_type") or "").strip().lower()
        key = f"{title}::{ft}"
        if key not in grouped:
            grouped[key] = {"title": title, "file_type": ft, "pages": [], "other_locs": []}
            order.append(key)
        entry = grouped[key]
        pg = s.get("page")
        if ft != "docx" and isinstance(pg, int) and not isinstance(pg, bool) and pg > 0:
            entry["pages"].append(pg)
        else:
            loc = str(s.get("location_label") or "").strip()
            if ft == "docx" and pg is not None:
                loc = f"段落 #{s.get('section_index') or 1}"
            elif not loc and isinstance(pg, int) and pg > 0:
                entry["pages"].append(pg)
                continue
            if loc and loc not in entry["other_locs"]:
                entry["other_locs"].append(loc)

    multi_mat = len(order) > 1
    segments: List[str] = []
    for k in order:
        entry = grouped[k]
        loc_parts: List[str] = []
        if entry["pages"]:
            merged = _merge_consecutive_ints(entry["pages"])
            if merged:
                loc_parts.append(f"第 {merged} 頁")
        if entry["other_locs"]:
            loc_parts.append("、".join(entry["other_locs"][:4]))
        loc_str = "；".join(loc_parts)
        if not loc_str:
            continue
        if multi_mat:
            segments.append(f"《{entry['title']}》{loc_str}")
        else:
            segments.append(loc_str)

    if not segments:
        return ""
    return f"{prefix}{'；'.join(segments)}"


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _extract_brace_group(text: str, start_idx: int) -> Optional[Tuple[str, int]]:
    """從 text[start_idx] == '{' 開始配對對應之 '}'，回傳 (內容, 結束後索引)。"""
    if start_idx >= len(text) or text[start_idx] != "{":
        return None
    depth = 0
    for i in range(start_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx + 1 : i], i + 1
    return None


def _max_frac_depth(expr: str) -> int:
    """計算表達式中 \\frac 的最大巢狀層數（超過 2 層觸發安全降級）。"""
    max_d = 0
    idx = 0
    n = len(expr)
    while idx < n:
        pos = expr.find(r"\frac", idx)
        if pos < 0:
            break
        cur = pos + 5
        while cur < n and expr[cur].isspace():
            cur += 1
        g1 = _extract_brace_group(expr, cur)
        if g1 is None:
            return 99
        num_str, after1 = g1
        while after1 < n and expr[after1].isspace():
            after1 += 1
        g2 = _extract_brace_group(expr, after1)
        if g2 is None:
            return 99
        den_str, after2 = g2
        sub_d = 1 + max(_max_frac_depth(num_str), _max_frac_depth(den_str))
        if sub_d > max_d:
            max_d = sub_d
        idx = after2
    return max_d


def _replace_simple_fracs(expr: str, max_depth: int = 2, *, rich_html: bool = False) -> Tuple[str, bool]:
    """替換最多 max_depth 層的 \\frac{a}{b}；若超過層數上限回傳 (expr, False) 觸發安全降級。"""
    if r"\frac" not in expr:
        return expr, True
    if _max_frac_depth(expr) > max_depth:
        return expr, False

    pattern = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    cur = expr
    repl_tpl = (
        r'<span class="sf-frac"><span class="sf-frac-num">\1</span><span class="sf-frac-den">\2</span></span>'
        if rich_html
        else r"(\1) / (\2)"
    )
    for _ in range(max_depth):
        if r"\frac" not in cur:
            return cur, True
        new_cur, count = pattern.subn(repl_tpl, cur)
        if count == 0:
            break
        cur = new_cur
    if r"\frac" in cur:
        return expr, False
    return cur, True


def _build_pdf_stacked_equation_table(expr: str) -> Optional[str]:
    """將含頂層 \\frac{num}{den} 之公式轉為 PyMuPDF Story 完美水平對齊的平面 2 列 rowspan="2" 表格。
    若分式內含第 2 層 \\frac，內層以 (a) / (b) 呈現，避免巢狀表格遭壓縮換行。
    """
    if r"\frac" not in expr:
        return None
    if _max_frac_depth(expr) > 2:
        return None

    segments: List[Tuple[str, Any]] = []
    idx = 0
    n = len(expr)
    while idx < n:
        pos = expr.find(r"\frac", idx)
        if pos < 0:
            tail = expr[idx:].strip()
            if tail:
                segments.append(("text", tail))
            break
        prefix = expr[idx:pos].strip()
        if prefix:
            segments.append(("text", prefix))
        cur = pos + 5
        while cur < n and expr[cur].isspace():
            cur += 1
        g1 = _extract_brace_group(expr, cur)
        if g1 is None:
            return None
        num_str, after1 = g1
        while after1 < n and expr[after1].isspace():
            after1 += 1
        g2 = _extract_brace_group(expr, after1)
        if g2 is None:
            return None
        den_str, after2 = g2
        # 內層若還有第 2 層 \frac，轉為 (a) / (b) 維持單行清晰
        num_flat, ok1 = _replace_simple_fracs(num_str, max_depth=1, rich_html=False)
        den_flat, ok2 = _replace_simple_fracs(den_str, max_depth=1, rich_html=False)
        if not (ok1 and ok2):
            return None
        segments.append(("frac", (num_flat.strip(), den_flat.strip())))
        idx = after2

    if not any(kind == "frac" for kind, _ in segments):
        return None

    row1_cells: List[str] = []
    row2_cells: List[str] = []
    for kind, val in segments:
        if kind == "text":
            row1_cells.append(f'<td rowspan="2" class="sf-eq-side">{val}</td>')
        else:
            num_html, den_html = val
            row1_cells.append(f'<td class="sf-eq-num">{num_html}</td>')
            row2_cells.append(f'<td class="sf-eq-den">{den_html}</td>')

    return (
        '<table class="sf-eq-tbl">'
        f'<tr>{"".join(row1_cells)}</tr>'
        f'<tr>{"".join(row2_cells)}</tr>'
        "</table>"
    )


def format_formula_html(
    latex_expr: str,
    plain_fallback: str = "",
    *,
    rich_fractions: bool = False,
    for_pdf_display: bool = False,
) -> Dict[str, Any]:
    """白名單 LaTeX-to-HTML 安全轉換器。
    不支援語法（矩陣、align、cases、超深巢狀分數等）一律安全降級為等寬區塊，絕不輸出錯亂 HTML。
    """
    raw = str(latex_expr or "").strip()
    plain = str(plain_fallback or "").strip()
    if not raw and not plain:
        return {"html": "", "supported": True, "fallback_used": False, "unsupported_reason": None}

    target = raw or plain
    for reason, pat in UNSUPPORTED_LATEX_PATTERNS:
        if pat.search(target):
            disp = plain or raw
            fb_html = (
                f'<code class="sf-doc-formula-fallback">{_esc(disp)}</code>'
                + (
                    f'<div class="sf-doc-formula-raw">原始公式語法：<code>{_esc(raw)}</code></div>'
                    if raw and raw != disp
                    else ""
                )
            )
            return {"html": fb_html, "supported": False, "fallback_used": True, "unsupported_reason": reason}

    work = target.strip()
    if work.startswith("$$") and work.endswith("$$") and len(work) >= 4:
        work = work[2:-2].strip()
    elif work.startswith("$") and work.endswith("$") and len(work) >= 2:
        work = work[1:-1].strip()
    else:
        work = work.strip("$").strip()

    # 先檢查 \frac 巢狀深度上限，避免先做部分轉換後才發現超深
    if r"\frac" in work and _max_frac_depth(work) > 2:
        disp = plain or raw
        return {
            "html": f'<code class="sf-doc-formula-fallback">{_esc(disp)}</code>',
            "supported": False,
            "fallback_used": True,
            "unsupported_reason": "超過 2 層巢狀分數",
        }

    # 先跳脫 HTML 確保絕對無 XSS，再依序轉換符號／上下標，最後處理最多 2 層 \frac{a}{b}
    work = _esc(work)
    for pat, repl in _LATEX_SYMBOL_MAP:
        work = re.sub(pat, repl, work)

    # 上下標轉換：_{...} / ^{...} 與單字元 _i / ^2（支援 _nP_r / _nC_r 排列組合記號）
    work = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", work)
    work = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", work)
    work = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", work)
    work = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", work)

    # 若為 PDF 獨立公式區塊且含 \frac，優先使用驗證通過的平面 2 列對齊表格呈現直式分式
    if for_pdf_display and r"\frac" in work:
        pdf_tbl = _build_pdf_stacked_equation_table(work)
        if pdf_tbl is not None and not re.search(r"\\[A-Za-z]{2,}", pdf_tbl):
            return {
                "html": pdf_tbl,
                "supported": True,
                "fallback_used": False,
                "unsupported_reason": None,
            }

    work, frac_ok = _replace_simple_fracs(work, max_depth=2, rich_html=rich_fractions)
    if not frac_ok:
        disp = plain or raw
        return {
            "html": f'<code class="sf-doc-formula-fallback">{_esc(disp)}</code>',
            "supported": False,
            "fallback_used": True,
            "unsupported_reason": "超過 2 層巢狀分數",
        }

    # 若仍有未解析的反斜線指令，退回安全等寬呈現
    if re.search(r"\\[A-Za-z]{2,}", work):
        disp = plain or raw
        return {
            "html": f'<code class="sf-doc-formula-fallback">{_esc(disp)}</code>',
            "supported": False,
            "fallback_used": True,
            "unsupported_reason": "包含未列入白名單之 LaTeX 指令",
        }

    return {
        "html": f'<span class="sf-doc-formula-math">{work}</span>',
        "supported": True,
        "fallback_used": False,
        "unsupported_reason": None,
    }


def _inline_md_to_html(text: str, *, rich_fractions: bool = True) -> str:
    """安全的行內 Markdown 轉換（先跳脫 HTML 再處理行內數學 $...$、粗體、斜體、行內程式碼）。"""
    raw = str(text or "")
    # 先保護行內程式碼，避免反引號內部的 $ 符號被誤判為公式
    code_tokens: List[str] = []

    def _stash_code(m: re.Match) -> str:
        idx = len(code_tokens)
        code_tokens.append(f'<code class="sf-doc-inline-code">{_esc(m.group(1))}</code>')
        return f"\x00SFCODE{idx}\x00"

    protected = re.sub(r"`([^`\n]+?)`", _stash_code, raw)

    # 安全抽取 $...$ 行內公式交由白名單 LaTeX 渲染
    math_tokens: List[str] = []

    def _stash_math(m: re.Match) -> str:
        inner = m.group(1).strip()
        if not inner:
            return m.group(0)
        rendered = format_formula_html(inner, inner, rich_fractions=rich_fractions, for_pdf_display=False)["html"]
        idx = len(math_tokens)
        math_tokens.append(rendered)
        return f"\x00SFMATH{idx}\x00"

    stashed = re.sub(r"(?<!\\)\$([^$\n]{1,220})(?<!\\)\$", _stash_math, protected)
    s = _esc(stashed)
    s = re.sub(r"\*\*\*([^\*\n]+?)\*\*\*", r"<b><i>\1</i></b>", s)
    s = re.sub(r"\*\*([^\*\n]+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<i>\1</i>", s)

    for idx, m_html in enumerate(math_tokens):
        s = s.replace(f"\x00SFMATH{idx}\x00", m_html)
    for idx, c_html in enumerate(code_tokens):
        s = s.replace(f"\x00SFCODE{idx}\x00", c_html)
    return s


_MD_TABLE_SEP_RE = re.compile(r"^\s*:?-{3,}:?\s*$")


def _split_pipe_row(raw_line: str) -> Optional[List[str]]:
    s = raw_line.strip()
    if "|" not in s:
        return None
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    sentinel = "\x00SFPIPE\x00"
    cells = [c.replace(sentinel, "|").strip() for c in s.replace(r"\|", sentinel).split("|")]
    if len(cells) < 2 and not raw_line.strip().startswith("|"):
        return None
    return cells


def _parse_pipe_aligns(sep_line: str, expected_cols: int) -> Optional[List[str]]:
    cells = _split_pipe_row(sep_line)
    if not cells or len(cells) != expected_cols:
        return None
    aligns: List[str] = []
    for c in cells:
        if not _MD_TABLE_SEP_RE.match(c):
            return None
        st = c.strip()
        if st.startswith(":") and st.endswith(":"):
            aligns.append("center")
        elif st.endswith(":"):
            aligns.append("right")
        elif st.startswith(":"):
            aligns.append("left")
        else:
            aligns.append("")
    return aligns


def render_safe_markdown_html(md_text: str, *, for_pdf: bool = False) -> str:
    """將受信任結構或使用者編輯之講義 Markdown 安全轉為乾淨 HTML。

    完整支援：
    - H1～H4 標題（PDF / 網頁統一階層）
    - 獨立公式區塊 $$...$$（單行與多行，支援 PDF 平面直式分式與網頁直式分式）
    - 行內數學 $...$、粗體、斜體、行內程式碼
    - 無序與有序清單、引用區塊、水平分隔線、圍欄程式碼區塊
    - GFM Pipe 表格（自動計算欄寬比例並防溢出）
    """
    lines = str(md_text or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    out: List[str] = []
    in_ul = False
    in_ol = False
    in_code = False
    code_buf: List[str] = []
    rich_inline_frac = not for_pdf

    def _close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    i = 0
    total = len(lines)
    while i < total:
        raw_ln = lines[i]
        ln = raw_ln.rstrip()
        stripped = ln.strip()

        # 1. 圍欄程式碼區塊
        if stripped.startswith("```"):
            _close_lists()
            if in_code:
                out.append(f'<pre class="sf-doc-code"><code>{_esc(chr(10).join(code_buf))}</code></pre>')
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(raw_ln)
            i += 1
            continue

        # 2. 空行
        if not stripped:
            _close_lists()
            i += 1
            continue

        # 3. 獨立公式區塊 $$...$$（單行或多行）
        if stripped.startswith("$$"):
            _close_lists()
            if len(stripped) >= 4 and stripped.endswith("$$"):
                expr = stripped[2:-2].strip()
                i += 1
            else:
                math_lines: List[str] = []
                first_rem = stripped[2:].strip()
                if first_rem:
                    math_lines.append(first_rem)
                i += 1
                while i < total:
                    cur_s = lines[i].strip()
                    if cur_s.endswith("$$"):
                        tail = cur_s[:-2].strip()
                        if tail:
                            math_lines.append(tail)
                        i += 1
                        break
                    math_lines.append(lines[i].rstrip())
                    i += 1
                expr = "\n".join(math_lines).strip()
            fmt = format_formula_html(
                expr,
                expr,
                rich_fractions=not for_pdf,
                for_pdf_display=for_pdf,
            )
            out.append(f'<div class="sf-doc-math-block">{fmt["html"]}</div>')
            continue

        # 4. 水平分隔線
        if re.match(r"^(?:[-*_])(?:\s*[-*_]){2,}$", stripped):
            _close_lists()
            out.append('<hr class="sf-doc-hr"/>')
            i += 1
            continue

        # 5. 標題（H1 ~ H4）
        if stripped.startswith("#### "):
            _close_lists()
            out.append(f"<h4>{_inline_md_to_html(stripped[5:], rich_fractions=rich_inline_frac)}</h4>")
            i += 1
            continue
        if stripped.startswith("### "):
            _close_lists()
            out.append(f"<h4>{_inline_md_to_html(stripped[4:], rich_fractions=rich_inline_frac)}</h4>")
            i += 1
            continue
        if stripped.startswith("## "):
            _close_lists()
            out.append(f"<h3>{_inline_md_to_html(stripped[3:], rich_fractions=rich_inline_frac)}</h3>")
            i += 1
            continue
        if stripped.startswith("# "):
            _close_lists()
            out.append(f"<h2>{_inline_md_to_html(stripped[2:], rich_fractions=rich_inline_frac)}</h2>")
            i += 1
            continue

        # 6. 引用區塊
        if stripped.startswith("> "):
            _close_lists()
            q_lines: List[str] = []
            while i < total and lines[i].strip().startswith("> "):
                q_lines.append(_inline_md_to_html(lines[i].strip()[2:], rich_fractions=rich_inline_frac))
                i += 1
            out.append(f'<div class="sf-doc-quote">{"<br/>".join(q_lines)}</div>')
            continue

        # 7. 無序清單
        if re.match(r"^[-*+•]\s+", stripped):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            item_body = re.sub(r"^[-*+•]\s+", "", stripped)
            out.append(f"<li>{_inline_md_to_html(item_body, rich_fractions=rich_inline_frac)}</li>")
            i += 1
            continue

        # 8. 有序清單
        if re.match(r"^\d+[.)]\s+", stripped):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            item_body = re.sub(r"^\d+[.)]\s+", "", stripped)
            out.append(f"<li>{_inline_md_to_html(item_body, rich_fractions=rich_inline_frac)}</li>")
            i += 1
            continue

        # 9. GFM Pipe 表格
        if i + 1 < total and "|" in stripped:
            hdr_cells = _split_pipe_row(stripped)
            if hdr_cells:
                aligns = _parse_pipe_aligns(lines[i + 1], len(hdr_cells))
                if aligns is not None:
                    _close_lists()
                    col_n = len(hdr_cells)
                    i += 2
                    body_rows: List[List[str]] = []
                    while i < total:
                        cur_row = lines[i].strip()
                        if not cur_row or cur_row.startswith(("#", ">", "```", "$$")):
                            break
                        parsed_r = _split_pipe_row(cur_row)
                        if parsed_r is None:
                            break
                        if len(parsed_r) < col_n:
                            parsed_r = parsed_r + [""] * (col_n - len(parsed_r))
                        elif len(parsed_r) > col_n:
                            parsed_r = parsed_r[:col_n]
                        body_rows.append(parsed_r)
                        i += 1

                    def _al(ci: int) -> str:
                        a = aligns[ci] if ci < len(aligns) else ""
                        return f' style="text-align:{a};"' if a in ("left", "center", "right") else ""

                    th_html = "".join(
                        f"<th{_al(ci)}>{_inline_md_to_html(cell, rich_fractions=rich_inline_frac)}</th>"
                        for ci, cell in enumerate(hdr_cells)
                    )
                    tr_list = []
                    for r in body_rows:
                        tds = "".join(
                            f"<td{_al(ci)}>{_inline_md_to_html(cell, rich_fractions=rich_inline_frac)}</td>"
                            for ci, cell in enumerate(r)
                        )
                        tr_list.append(f"<tr>{tds}</tr>")
                    tbody = f"<tbody>{''.join(tr_list)}</tbody>" if tr_list else ""
                    out.append(
                        f'<table class="sf-md-table"><thead><tr>{th_html}</tr></thead>{tbody}</table>'
                    )
                    continue

        # 10. 一般段落（單行粗體小標題套用 sf-doc-subhead 以避免孤立於頁尾）
        _close_lists()
        p_cls = ' class="sf-doc-subhead"' if re.fullmatch(r"\*\*[^*\n]{2,80}\*\*", stripped) else ""
        out.append(f"<p{p_cls}>{_inline_md_to_html(stripped, rich_fractions=rich_inline_frac)}</p>")
        i += 1

    if in_code and code_buf:
        out.append(f'<pre class="sf-doc-code"><code>{_esc(chr(10).join(code_buf))}</code></pre>')
    _close_lists()
    return "\n".join(out)


def _format_sources_badge(
    sources: List[Dict[str, Any]],
    citation_status: str,
    support_type: str = "material_direct",
    *,
    compact: bool = True,
) -> str:
    """簡潔來源標記：區分教材頁碼（[第 46 頁]）、AI 延伸補充（[AI 延伸補充]）與待確認來源。"""
    if support_type == "ai_extension":
        return '<span class="sf-doc-ai-ext">[AI 延伸補充]</span>'
    if citation_status != "cited" or not sources:
        return '<span class="sf-doc-cite-unverified">[AI 補充／待核對來源]</span>'
    loc = format_compact_sources_label(sources, prefix="" if compact else "教材來源：")
    if not loc:
        return '<span class="sf-doc-cite-unverified">[AI 補充／待核對來源]</span>'
    label = f"[{loc}]" if compact else loc
    return f'<span class="sf-doc-cite">{_esc(label)}</span>'


def _is_full_edited_handout(markdown_text: str) -> bool:
    """判斷使用者編輯內容是否為「完整講義修訂版」（而非僅簡短個人口訣補充）。"""
    clean = str(markdown_text or "").strip()
    if not clean:
        return False
    if re.search(r"(?m)^#{1,3}\s+\S+", clean):
        return True
    if len(clean) >= 240:
        return True
    return False


def get_academic_document_css(
    *,
    font_family: str = "CJK, MathSym, 'Microsoft JhengHei', 'Noto Sans TC', sans-serif",
    math_font_family: str = "MathSym, CJK, 'Cambria Math', 'Segoe UI Symbol', serif",
) -> str:
    return f"""
@page {{ size: A4; margin: 18mm 16mm; }}
body {{ font-family: {font_family}; font-size: 10.5pt; line-height: 1.68; color: #1e293b; margin: 0; padding: 0; }}
.sf-doc-root {{ max-width: 820px; margin: 0 auto; color: #1e293b; }}
.sf-doc-header {{ border-bottom: 1.5pt solid #1e3a8a; padding-bottom: 8pt; margin-bottom: 14pt; }}
.sf-doc-title {{ font-size: 17.5pt; font-weight: bold; color: #0f172a; margin: 0 0 6pt 0; line-height: 1.3; }}
.sf-doc-meta {{ font-size: 9pt; color: #475569; margin: 2pt 0; }}
.sf-doc-notice {{ background: #f8fafc; border: 0.7pt solid #cbd5e1; border-left: 3pt solid #2563eb; padding: 7pt 10pt; margin: 8pt 0 12pt 0; font-size: 9.2pt; color: #1e3a8a; }}
.sf-doc-warn {{ background: #fffbeb; border: 0.7pt solid #fcd34d; border-left: 3pt solid #d97706; padding: 7pt 10pt; margin: 8pt 0; font-size: 9.2pt; color: #92400e; }}
.sf-doc-weakness {{ background: #fef2f2; border: 0.7pt solid #fecaca; border-left: 3pt solid #dc2626; padding: 8pt 10pt; margin: 8pt 0; page-break-inside: avoid; break-inside: avoid; }}
.sf-doc-user-edit {{ background: #f0fdf4; border: 0.7pt solid #bbf7d0; border-left: 3pt solid #16a34a; padding: 8pt 11pt; margin: 8pt 0 12pt 0; page-break-inside: avoid; break-inside: avoid; }}
b, strong {{ font-weight: bold; }}
i, em {{ font-style: italic; color: #334155; }}
h2 {{ font-size: 13.5pt; font-weight: bold; color: #1e3a8a; border-bottom: 0.8pt solid #cbd5e1; padding-bottom: 3pt; margin: 16pt 0 8pt 0; page-break-after: avoid; break-after: avoid; }}
h3 {{ font-size: 11.5pt; font-weight: bold; color: #0f172a; margin: 12pt 0 5pt 0; page-break-after: avoid; break-after: avoid; }}
h4 {{ font-size: 10.5pt; font-weight: bold; color: #334155; margin: 9pt 0 4pt 0; page-break-after: avoid; break-after: avoid; }}
p {{ margin: 4pt 0 7pt 0; }}
p.sf-doc-subhead {{ font-weight: bold; color: #0f172a; margin: 7pt 0 3pt 0; page-break-after: avoid; break-after: avoid; }}
ul, ol {{ margin: 4pt 0 8pt 18pt; padding: 0; }}
li {{ margin: 2.5pt 0; }}
hr.sf-doc-hr {{ border: none; border-top: 0.8pt solid #cbd5e1; margin: 12pt 0; }}
.sf-doc-section-block {{ margin-bottom: 12pt; }}
.sf-doc-concept {{ padding: 4pt 0 6pt 10pt; border-left: 2.2pt solid #cbd5e1; margin: 7pt 0; }}
.sf-doc-concept.is-ai-ext {{ border-left-color: #6366f1; padding: 4pt 0 6pt 10pt; }}
.sf-doc-concept-title {{ font-size: 10.8pt; font-weight: bold; color: #0f172a; margin-bottom: 3pt; page-break-after: avoid; break-after: avoid; }}
.sf-doc-field {{ margin: 2pt 0; font-size: 10pt; color: #334155; }}
.sf-doc-field b {{ color: #0f172a; }}
.sf-doc-formula-box {{ border: 0.7pt solid #cbd5e1; border-left: 3pt solid #1d4ed8; padding: 8pt 11pt; margin: 8pt 0; page-break-inside: avoid; break-inside: avoid; }}
.sf-doc-formula-box.is-ai-ext {{ border-left-color: #6366f1; }}
.sf-doc-math-block {{ background: #f8fafc; border-left: 2.5pt solid #1d4ed8; padding: 7pt 11pt; margin: 7pt 0; page-break-inside: avoid; break-inside: avoid; }}
.sf-doc-formula-math {{ font-family: {math_font_family}; font-size: 11pt; color: #0f172a; }}
table.sf-eq-tbl {{ border-collapse: collapse; width: auto; margin: 2pt 0; border: none; }}
table.sf-eq-tbl td {{ border: none; padding: 0 4pt; font-family: {math_font_family}; font-size: 11pt; color: #0f172a; white-space: nowrap; }}
table.sf-eq-tbl td.sf-eq-side {{ vertical-align: middle; }}
table.sf-eq-tbl td.sf-eq-num {{ text-align: center; border-bottom: 0.9pt solid #0f172a; padding: 0 6pt 2pt 6pt; line-height: 1.25; }}
table.sf-eq-tbl td.sf-eq-den {{ text-align: center; padding: 2pt 6pt 0 6pt; line-height: 1.25; }}
.sf-frac {{ display: inline-flex; flex-direction: column; align-items: center; vertical-align: middle; margin: 0 3px; line-height: 1.15; font-family: {math_font_family}; }}
.sf-frac-num {{ border-bottom: 1px solid #0f172a; padding: 0 4px 1px 4px; font-size: 0.92em; }}
.sf-frac-den {{ padding: 1px 4px 0 4px; font-size: 0.92em; }}
.sf-overline {{ text-decoration: overline; }}
.sf-doc-formula-fallback {{ font-family: Consolas, monospace; font-size: 9.6pt; color: #0f172a; }}
.sf-doc-formula-raw {{ font-size: 8.5pt; color: #64748b; margin-top: 3pt; }}
.sf-doc-example {{ border: 0.7pt solid #cbd5e1; border-top: 2pt solid #334155; padding: 8pt 11pt; margin: 8pt 0; page-break-inside: avoid; break-inside: avoid; }}
.sf-doc-example.is-ai-ext {{ border-top-color: #6366f1; }}
.sf-doc-example-head {{ font-size: 10.6pt; font-weight: bold; color: #0f172a; margin-bottom: 4pt; page-break-after: avoid; break-after: avoid; }}
.sf-doc-example-ans {{ margin-top: 4pt; padding: 4pt 8pt; border-left: 2.5pt solid #0f766e; font-size: 10pt; color: #0f172a; }}
.sf-doc-quote {{ background: #f8fafc; border-left: 2.5pt solid #64748b; padding: 6pt 9pt; margin: 6pt 0; color: #334155; }}
.sf-doc-code {{ background: #f8fafc; border: 0.6pt solid #cbd5e1; padding: 7pt 9pt; font-family: Consolas, monospace; font-size: 8.8pt; white-space: pre-wrap; word-wrap: break-word; page-break-inside: avoid; break-inside: avoid; }}
.sf-doc-inline-code {{ font-family: Consolas, monospace; font-size: 9.2pt; background: #f1f5f9; padding: 0.5pt 3pt; border-radius: 2pt; }}
.sf-doc-cite {{ font-size: 8.5pt; color: #475569; font-weight: normal; margin-left: 4pt; }}
.sf-doc-ai-ext {{ font-size: 8.2pt; color: #4338ca; font-weight: bold; background: #eef2ff; padding: 1pt 4pt; border-radius: 3pt; margin-left: 4pt; }}
.sf-doc-cite-unverified {{ font-size: 8.2pt; color: #92400e; font-weight: normal; margin-left: 4pt; }}
table.sf-doc-table, table.sf-md-table {{ width: 100%; border-collapse: collapse; table-layout: fixed; margin: 8pt 0 10pt 0; font-size: 9.4pt; }}
table.sf-doc-table > thead > tr > th,
table.sf-doc-table > tbody > tr > td,
table.sf-md-table > thead > tr > th,
table.sf-md-table > tbody > tr > td {{ border: 0.7pt solid #cbd5e1; padding: 5pt 6pt; text-align: left; vertical-align: top; word-wrap: break-word; overflow-wrap: anywhere; }}
table.sf-doc-table > thead > tr > th,
table.sf-md-table > thead > tr > th {{ border-top: 1.3pt solid #1e3a8a; border-bottom: 1.3pt solid #1e3a8a; color: #0f172a; font-weight: bold; }}
table.sf-doc-table > thead,
table.sf-md-table > thead {{ display: table-header-group; }}
table.sf-doc-table > tbody > tr,
table.sf-md-table > tbody > tr {{ page-break-inside: avoid; break-inside: avoid; }}
.sf-doc-card {{ background: #f8fafc; border: 0.7pt solid #cbd5e1; border-left: 2.5pt solid #3b82f6; padding: 7pt 10pt; margin: 7pt 0; page-break-inside: avoid; break-inside: avoid; }}
@media print {{ .no-print {{ display: none; }} }}
"""


def _render_comparisons_html(
    comparisons: List[Dict[str, Any]],
    *,
    for_pdf: bool = False,
) -> str:
    if not comparisons:
        return ""
    blocks: List[str] = ["<h2>概念比較對照</h2>"]
    rich_inline = not for_pdf
    for cmp in comparisons:
        title = cmp.get("title") or (
            f"{cmp['left_concept']} vs. {cmp['right_concept']}"
            if (cmp.get("left_concept") and cmp.get("right_concept"))
            else "概念比較"
        )
        items = cmp.get("items") or []
        dims = cmp.get("dimensions") or []
        badge = _format_sources_badge(
            cmp.get("sources") or [],
            cmp.get("citation_status", "unverified"),
            cmp.get("support_type", "material_direct"),
        )
        blocks.append(f"<h3>{_esc(title)} {badge}</h3>")
        if dims:
            headers = ["比較面向"] + (
                list(items) if items else [f"項目 {i + 1}" for i in range(len(dims[0].get("values") or []))]
            )
            th_html = "".join(f"<th>{_inline_md_to_html(h, rich_fractions=rich_inline)}</th>" for h in headers)
            rows_html = []
            for d in dims:
                vals = d.get("values") or []
                tds = f"<td><b>{_inline_md_to_html(d.get('dimension', ''), rich_fractions=rich_inline)}</b></td>" + "".join(
                    f"<td>{_inline_md_to_html(v, rich_fractions=rich_inline)}</td>" for v in vals
                )
                rows_html.append(f"<tr>{tds}</tr>")
            blocks.append(
                f'<table class="sf-md-table"><thead><tr>{th_html}</tr></thead>'
                f"<tbody>{''.join(rows_html)}</tbody></table>"
            )
        elif cmp.get("key_differences") or cmp.get("when_to_use"):
            rows_html = []
            if cmp.get("key_differences"):
                rows_html.append(
                    f'<tr><td><b>核心差異</b></td><td>{_inline_md_to_html(cmp["key_differences"], rich_fractions=rich_inline)}</td></tr>'
                )
            if cmp.get("when_to_use"):
                rows_html.append(
                    f'<tr><td><b>適用時機</b></td><td>{_inline_md_to_html(cmp["when_to_use"], rich_fractions=rich_inline)}</td></tr>'
                )
            blocks.append(
                '<table class="sf-md-table"><thead><tr><th style="width:24%;">比較面向</th><th>說明</th></tr></thead>'
                f"<tbody>{''.join(rows_html)}</tbody></table>"
            )
        if cmp.get("decision_rule"):
            blocks.append(
                f'<div class="sf-doc-quote"><b>判斷準則：</b>{_inline_md_to_html(cmp["decision_rule"], rich_fractions=rich_inline)}</div>'
            )
    return "\n".join(blocks)


def _render_misconceptions_html(
    miscs: List[Dict[str, Any]],
    *,
    for_pdf: bool = False,
) -> str:
    if not miscs:
        return ""
    rich_inline = not for_pdf
    blocks: List[str] = ["<h2>容易混淆觀念與比較</h2>"]
    for m in miscs:
        badge = _format_sources_badge(
            m.get("sources") or [],
            m.get("citation_status", "unverified"),
            m.get("support_type", "material_direct"),
        )
        if m.get("concept_a") and m.get("concept_b"):
            head = f"{m['concept_a']} vs. {m['concept_b']}"
        else:
            head = str(m.get("misconception") or "易混淆觀念")
        ext_cls = " is-ai-ext" if m.get("support_type") == "ai_extension" else ""
        rows: List[str] = []
        if m.get("definition_difference"):
            rows.append(f'<div class="sf-doc-field"><b>定義差異：</b>{_inline_md_to_html(m["definition_difference"], rich_fractions=rich_inline)}</div>')
        elif m.get("clarification"):
            rows.append(f'<div class="sf-doc-field"><b>核心差異：</b>{_inline_md_to_html(m["clarification"], rich_fractions=rich_inline)}</div>')
        app_diff = str(m.get("applicability_difference") or "").strip()
        how_dist = str(m.get("how_to_distinguish") or "").strip()
        if app_diff and how_dist and app_diff == how_dist:
            rows.append(f'<div class="sf-doc-field"><b>判斷與適用準則：</b>{_inline_md_to_html(how_dist, rich_fractions=rich_inline)}</div>')
        else:
            if app_diff:
                rows.append(f'<div class="sf-doc-field"><b>適用情境：</b>{_inline_md_to_html(app_diff, rich_fractions=rich_inline)}</div>')
            if how_dist:
                rows.append(f'<div class="sf-doc-field"><b>判斷準則：</b>{_inline_md_to_html(how_dist, rich_fractions=rich_inline)}</div>')
        if m.get("comparison_example"):
            rows.append(f'<div class="sf-doc-field"><b>比較例子：</b>{_inline_md_to_html(m["comparison_example"], rich_fractions=rich_inline)}</div>')
        if m.get("common_mistake"):
            rows.append(f'<div class="sf-doc-field"><b>常見誤解：</b>{_inline_md_to_html(m["common_mistake"], rich_fractions=rich_inline)}</div>')
        blocks.append(
            f'<div class="sf-doc-concept{ext_cls}">'
            f'<div class="sf-doc-concept-title">{_esc(head)} {badge}</div>'
            f'{"".join(rows)}</div>'
        )
    return "\n".join(blocks)


def _render_source_table_html(citations: List[Dict[str, Any]]) -> str:
    if not citations:
        return ""
    rows = []
    for s in citations[:40]:
        if not isinstance(s, dict):
            continue
        rows.append(
            f"<tr><td>{_esc(s.get('material_title', ''))}</td>"
            f"<td>{_esc(s.get('location_label', ''))}</td>"
            f"<td>{_esc((s.get('excerpt') or '')[:120])}</td></tr>"
        )
    if not rows:
        return ""
    return (
        "<h2>教材來源引用對照表</h2>"
        '<table class="sf-doc-table"><thead><tr><th style="width:28%;">教材名稱</th><th style="width:18%;">位置</th><th>原文摘錄</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _clean_unit_narrative_markdown(
    narrative_md: str,
    unit_title: str = "",
    *,
    clean_export: bool = False,
) -> str:
    """移除單元 narrative_markdown 中與外層單元標題重複的開頭標題，並於正式講義匯出時濾除重複的系統提醒模板。"""
    lines = str(narrative_md or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    norm_title = re.sub(r"^\d+[\.、\s]+", "", str(unit_title or "").strip()).strip().lower()
    cleaned: List[str] = []
    checked_first_heading = False
    for ln in lines:
        s = ln.strip()
        if not checked_first_heading and s:
            checked_first_heading = True
            hm = re.match(r"^#{1,4}\s+(.+)$", s)
            if hm and norm_title:
                h_norm = re.sub(r"^\d+[\.、\s]+", "", hm.group(1).strip()).strip().lower()
                if h_norm == norm_title:
                    continue
        if clean_export and s.startswith(">"):
            body = s.lstrip(">").strip()
            if (
                "本段由**本地規則基礎整理**產出" in body
                or "本段由本地規則基礎整理產出" in body
                or "本段為**本地基礎文字草稿**" in body
                or "本段為本地基礎文字草稿" in body
                or body.startswith("視覺限制提醒：")
            ):
                continue
        cleaned.append(ln)
    return "\n".join(cleaned).strip()


def _render_structured_body_parts(
    sc: Dict[str, Any],
    *,
    for_pdf: bool = False,
    clean_export: bool = False,
) -> List[str]:
    """將 StudyNote.structured_content 渲染為正式學術講義各章節 HTML 片段。"""
    parts: List[str] = []
    rich_inline = not for_pdf

    # 1. 核心知識單元教學長文（來自 MKP document_sections）或章節架構＋重點
    doc_sections = sc.get("document_sections") or []
    if doc_sections:
        parts.append("<h2>章節重點講義</h2>")
        for idx, ds in enumerate(doc_sections, start=1):
            badge = _format_sources_badge(
                ds.get("sources") or [],
                ds.get("citation_status", "unverified"),
                ds.get("support_type", "material_direct"),
            )
            if not badge and ds.get("covered_pages"):
                merged = _merge_consecutive_ints(ds["covered_pages"])
                if merged:
                    badge = f'<span class="sf-doc-cite">[第 {_esc(merged)} 頁]</span>'
            sec_title = str(ds.get("title") or "核心單元").strip()
            parts.append(f"<h3>{idx}. {_esc(sec_title)} {badge}</h3>")
            why_val = str(ds.get("why_it_matters") or "").strip()
            is_local_why_placeholder = (
                "（本地規則模式" in why_val or "（本地基礎文字草稿" in why_val
            )
            if why_val and not (clean_export and is_local_why_placeholder):
                parts.append(
                    f'<div class="sf-doc-quote"><b>學習重點與動機：</b>{_inline_md_to_html(why_val, rich_fractions=rich_inline)}</div>'
                )
            if ds.get("narrative_markdown"):
                nar = _clean_unit_narrative_markdown(
                    ds["narrative_markdown"],
                    unit_title=sec_title,
                    clean_export=clean_export,
                )
                if nar:
                    parts.append(render_safe_markdown_html(nar, for_pdf=for_pdf))
            if not clean_export:
                for vw in (ds.get("vision_warnings") or []):
                    parts.append(f'<div class="sf-doc-warn">{_esc(vw)}</div>')
    else:
        outline = sc.get("chapter_outline") or []
        if outline:
            parts.append("<h2>章節架構總覽</h2><ol>")
            for co in outline:
                badge = _format_sources_badge(
                    co.get("sources") or [],
                    co.get("citation_status", "unverified"),
                    co.get("support_type", "material_direct"),
                )
                summary = f"：{_inline_md_to_html(co.get('summary', ''), rich_fractions=rich_inline)}" if co.get("summary") else ""
                parts.append(f"<li><b>{_esc(co.get('heading', ''))}</b>{summary} {badge}</li>")
            parts.append("</ol>")

        highlights = sc.get("section_highlights") or []
        if highlights:
            parts.append("<h2>各章節核心重點</h2>")
            for sec in highlights:
                stitle = str(sec.get("section_title") or "重點整理")
                parts.append(f"<h3>{_esc(stitle)}</h3><ul>")
                for pt in (sec.get("points") or []):
                    badge = _format_sources_badge(
                        pt.get("sources") or [],
                        pt.get("citation_status", "unverified"),
                        pt.get("support_type", "material_direct"),
                    )
                    parts.append(f"<li>{_inline_md_to_html(pt.get('text', ''), rich_fractions=rich_inline)} {badge}</li>")
                parts.append("</ul>")

    # 2. 核心概念與定義
    concepts = sc.get("core_concepts") or []
    if concepts:
        parts.append("<h2>核心概念與定義</h2>")
        for c in concepts:
            stype = str(c.get("support_type") or "material_direct")
            ext_cls = " is-ai-ext" if stype == "ai_extension" else ""
            badge = _format_sources_badge(
                c.get("sources") or [],
                c.get("citation_status", "unverified"),
                stype,
            )
            c_def = str(c.get("definition") or "").strip()
            c_prin = str(c.get("core_principle") or "").strip()
            fields = [
                f'<div class="sf-doc-field"><b>定義：</b>{_inline_md_to_html(c_def, rich_fractions=rich_inline)}</div>'
            ]
            if c.get("plain_explanation"):
                fields.append(f'<div class="sf-doc-field"><b>白話理解：</b>{_inline_md_to_html(c["plain_explanation"], rich_fractions=rich_inline)}</div>')
            if c_prin and c_prin != c_def:
                fields.append(f'<div class="sf-doc-field"><b>核心原理：</b>{_inline_md_to_html(c_prin, rich_fractions=rich_inline)}</div>')
            if c.get("usage_context"):
                fields.append(f'<div class="sf-doc-field"><b>適用時機：</b>{_inline_md_to_html(c["usage_context"], rich_fractions=rich_inline)}</div>')
            if c.get("example"):
                fields.append(f'<div class="sf-doc-field"><b>簡短實例：</b>{_inline_md_to_html(c["example"], rich_fractions=rich_inline)}</div>')
            parts.append(
                f'<div class="sf-doc-concept{ext_cls}">'
                f'<div class="sf-doc-concept-title">{_esc(c.get("term", ""))} {badge}</div>'
                f'{"".join(fields)}</div>'
            )

    # 3. 重要公式、符號定義、適用條件與計算步驟
    formulas = sc.get("important_formulas") or []
    if formulas:
        parts.append("<h2>重要公式與計算步驟</h2>")
        for f in formulas:
            f_status = str(f.get("formula_status") or "verified")
            f_name = str(f.get("name") or "").strip()
            stype = str(f.get("support_type") or "material_direct")
            ext_cls = " is-ai-ext" if stype == "ai_extension" else ""
            badge = _format_sources_badge(
                f.get("sources") or [],
                f.get("citation_status", "unverified"),
                stype,
            )
            if f_status == "pending_confirmation":
                expr_html = (
                    (f"<b>{_esc(f_name)}</b> " if f_name else "")
                    + '<span class="sf-doc-cite-unverified">[待核對公式]</span> '
                    + f"<span>{_inline_md_to_html(f.get('formula', ''), rich_fractions=rich_inline)}</span>"
                )
            else:
                latex_src = str(f.get("formula_latex") or f.get("formula") or "")
                fmt = format_formula_html(
                    latex_src,
                    str(f.get("formula") or ""),
                    rich_fractions=not for_pdf,
                    for_pdf_display=for_pdf,
                )
                title_row = (
                    f'<div class="sf-doc-concept-title">{_esc(f_name)} {badge}</div>'
                    if (f_name and f_name not in latex_src)
                    else ""
                )
                expr_html = (
                    f"{title_row}<div style=\"margin:3pt 0;\">{fmt['html']}"
                    + (f" {badge}" if not title_row else "")
                    + "</div>"
                )

            details: List[str] = []
            if f.get("symbol_notes"):
                details.append(f'<div class="sf-doc-field"><b>符號定義：</b>{_inline_md_to_html(f["symbol_notes"], rich_fractions=rich_inline)}</div>')
            if f.get("applicability"):
                details.append(f'<div class="sf-doc-field"><b>適用條件：</b>{_inline_md_to_html(f["applicability"], rich_fractions=rich_inline)}</div>')
            if f.get("when_to_use") and f.get("when_to_use") != f.get("applicability"):
                details.append(f'<div class="sf-doc-field"><b>使用時機：</b>{_inline_md_to_html(f["when_to_use"], rich_fractions=rich_inline)}</div>')
            if f.get("calculation_steps"):
                steps_li = "".join(
                    f"<li>{_inline_md_to_html(st, rich_fractions=rich_inline)}</li>"
                    for st in f["calculation_steps"]
                )
                details.append(f'<div class="sf-doc-field"><b>計算步驟：</b><ol>{steps_li}</ol></div>')
            if f.get("worked_example"):
                details.append(f'<div class="sf-doc-field"><b>計算示例／提醒：</b>{_inline_md_to_html(f["worked_example"], rich_fractions=rich_inline)}</div>')

            parts.append(
                f'<div class="sf-doc-formula-box{ext_cls}">'
                f"{expr_html}{''.join(details)}</div>"
            )

    # 3b. 符號與事件定義（若存在，以簡潔對照表呈現）
    sym_defs = sc.get("symbol_definitions") or []
    if sym_defs:
        rows = []
        for sd in sym_defs:
            badge = _format_sources_badge(sd.get("sources") or [], sd.get("citation_status", "unverified"))
            rows.append(
                f"<tr><td><b>{_inline_md_to_html(sd.get('symbol', ''), rich_fractions=rich_inline)}</b></td>"
                f"<td>{_inline_md_to_html(sd.get('meaning', ''), rich_fractions=rich_inline)} {badge}</td></tr>"
            )
        parts.append(
            "<h3>常用符號與事件定義</h3>"
            '<table class="sf-md-table">'
            '<thead><tr><th style="width:24%;">符號</th><th>意義說明</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    # 4. 完整例題解析（清楚區分題目、解題思路、使用公式、計算過程、答案）
    examples = sc.get("examples_and_applications") or sc.get("worked_examples") or []
    if examples:
        parts.append("<h2>例題解析與應用</h2>")
        for idx, ex in enumerate(examples, start=1):
            stype = str(ex.get("support_type") or "material_direct")
            ext_cls = " is-ai-ext" if stype == "ai_extension" else ""
            badge = _format_sources_badge(
                ex.get("sources") or [],
                ex.get("citation_status", "unverified"),
                stype,
            )
            ex_title = str(ex.get("title") or f"例題 {idx}")
            problem = str(ex.get("problem_statement") or ex.get("description") or "").strip()
            ex_parts: List[str] = [
                f'<div class="sf-doc-example-head">例題 {idx}：{_esc(ex_title)} {badge}</div>'
            ]
            if problem:
                ex_parts.append(f'<div class="sf-doc-field"><b>題目：</b>{_inline_md_to_html(problem, rich_fractions=rich_inline)}</div>')
            if ex.get("formula_used"):
                f_fmt = format_formula_html(
                    str(ex["formula_used"]),
                    str(ex["formula_used"]),
                    rich_fractions=not for_pdf,
                    for_pdf_display=for_pdf,
                )
                ex_parts.append(f'<div class="sf-doc-field"><b>使用公式：</b>{f_fmt["html"]}</div>')
            if ex.get("related_concepts"):
                ex_parts.append(
                    f'<div class="sf-doc-field"><b>涉及概念：</b>{_esc("、".join(ex["related_concepts"]))}</div>'
                )
            rationale = str(ex.get("method_rationale") or ex.get("reasoning") or "").strip()
            if rationale:
                ex_parts.append(
                    f'<div class="sf-doc-field"><b>解題思路：</b>{_inline_md_to_html(rationale, rich_fractions=rich_inline)}</div>'
                )
            steps = ex.get("solution_steps") or ex.get("steps") or []
            if steps:
                st_li = "".join(
                    f"<li>{_inline_md_to_html(st, rich_fractions=rich_inline)}</li>"
                    for st in steps
                )
                ex_parts.append(f'<div class="sf-doc-field"><b>計算過程：</b><ol>{st_li}</ol></div>')
            ans = str(ex.get("result") or ex.get("final_answer") or "").strip()
            if ans:
                ex_parts.append(
                    f'<div class="sf-doc-example-ans"><b>最終答案：</b>{_inline_md_to_html(ans, rich_fractions=rich_inline)}</div>'
                )
            mistakes = str(ex.get("common_mistakes") or ex.get("common_mistake") or "").strip()
            if mistakes:
                ex_parts.append(
                    f'<div class="sf-doc-field" style="color:#92400e;"><b>易錯提醒：</b>{_inline_md_to_html(mistakes, rich_fractions=rich_inline)}</div>'
                )
            parts.append(f'<div class="sf-doc-example{ext_cls}">{"".join(ex_parts)}</div>')

    # 5. 概念比較表
    cmp_html = _render_comparisons_html(sc.get("concept_comparisons") or [], for_pdf=for_pdf)
    if cmp_html:
        parts.append(cmp_html)

    # 6. 容易混淆觀念
    misc_html = _render_misconceptions_html(sc.get("common_misconceptions") or [], for_pdf=for_pdf)
    if misc_html:
        parts.append(misc_html)

    return parts


def render_study_note_document_html(
    note_bundle: Dict[str, Any],
    *,
    for_pdf: bool = False,
    clean_export: Optional[bool] = None,
    font_family: str = "CJK, MathSym, 'Microsoft JhengHei', 'Noto Sans TC', sans-serif",
) -> str:
    """將 StudyNote 渲染為正式完整學習講義 HTML。

    設計規則：
    - for_pdf=True（或 clean_export=True）：隱藏內部 ID（mkp-xxx / note-xxx）、快取、模型與除錯資訊，
      呈現純淨正式的學術講義版面。
    - 使用者編輯處理：
      - 若 user_edited_content.markdown 為完整修訂講義（含標題或 >= 240 字），直接以最新修訂版本作為主講義輸出，
        不重複疊加原 AI 內容（原 AI 內容仍完整保留於資料層與版本歷程）。
      - 若 user_edited_content.markdown 僅為簡短個人補充／口訣，則置頂顯示個人重點補充並保留完整教材講義章節。
    """
    is_clean = bool(for_pdf if clean_export is None else clean_export)
    note = note_bundle.get("note") or {}
    sc = note_bundle.get("structured_content") or {}
    user_ed = note_bundle.get("user_edited_content")
    title = (
        (user_ed.get("title") if isinstance(user_ed, dict) and str(user_ed.get("title") or "").strip() else None)
        or note.get("title")
        or "課程學習講義"
    )
    subject = str(note.get("subject_name") or "").strip()
    scope_label = str(note.get("scope_label") or "").strip()
    cur_ver = int(note.get("current_version") or 1)
    mat_titles = [
        str(m.get("title") or "").strip()
        for m in (sc.get("material_info") or [])
        if isinstance(m, dict) and str(m.get("title") or "").strip()
    ]

    meta_items: List[str] = []
    if subject:
        meta_items.append(f"科目：{subject}")
    if scope_label:
        meta_items.append(f"範圍：{scope_label}")
    if mat_titles:
        meta_items.append(f"參考教材：{'、'.join(mat_titles[:3])}")
    if isinstance(user_ed, dict) and str(user_ed.get("markdown") or "").strip():
        meta_items.append(f"版本 v{cur_ver}（含個人修訂）")
    else:
        meta_items.append(f"版本 v{cur_ver}")

    parts: List[str] = ['<div class="sf-doc-root">']
    parts.append(
        '<div class="sf-doc-header">'
        f'<div class="sf-doc-title">{_esc(title)}</div>'
        f'<div class="sf-doc-meta">{_esc(" ｜ ".join(meta_items))}</div>'
        "</div>"
    )

    # 永久保留草稿／品質未達標警示（閱讀頁與正式 PDF 皆不得因 clean_export 而隱藏；文字完全脫敏，不含內部 ID、模型名或原始狀態代碼）
    gen_mode = str(note.get("generation_mode") or "").strip()
    gen_status = str(note.get("generation_status") or "").strip()
    qr = sc.get("quality_report") if isinstance(sc.get("quality_report"), dict) else {}
    qr_status = str(qr.get("status") or "").strip()
    qr_passed = qr.get("passed")
    vis = sc.get("vision_summary") if isinstance(sc.get("vision_summary"), dict) else {}
    admin_excl = set(qr.get("admin_pages_excluded") or [])
    skipped_vis = [p for p in (vis.get("skipped_budget_pages") or []) if p not in admin_excl]
    failed_vis_pages = [
        (f.get("page") if isinstance(f, dict) else f)
        for f in (vis.get("failed_pages") or [])
        if (f.get("page") if isinstance(f, dict) else f) not in admin_excl
    ]

    is_local_draft = (gen_mode == "local_rule_fallback") or (qr_status == "limited_local_fallback")
    is_needs_review = (not is_local_draft) and (
        gen_mode == "cloud_ai_partial"
        or qr_passed is False
        or qr_status == "needs_review"
    )

    if is_local_draft:
        draft_bits: List[str] = []
        if gen_status == "local_fallback_api_error":
            fb_reason = str(note.get("fallback_reason") or "").strip() or "無法取得詳細錯誤"
            draft_bits.append(f"本次因雲端 AI 呼叫失敗（{fb_reason}），已降級產生「本地基礎文字草稿」，不具備圖片視覺解析與跨頁深度語意整理能力。")
        elif gen_status == "local_fallback_config_error":
            draft_bits.append("目前雲端 AI 設定異常，本份文件為「本地基礎文字草稿」，不具備圖片視覺解析與跨頁深度語意整理能力。")
        else:
            draft_bits.append("本份文件為「本地基礎文字草稿」（尚未啟用雲端 AI 深度理解），不具備圖片／投影片截圖視覺解析與跨頁深度語意整理能力。")
        if skipped_vis:
            merged_sk = _merge_consecutive_ints([int(p) for p in skipped_vis if isinstance(p, int)])
            if merged_sk:
                draft_bits.append(f"排除行政頁後，尚有 {len(skipped_vis)} 頁有效圖片／公式頁（第 {merged_sk} 頁）未進行視覺解析。")
        draft_bits.append("建議設定雲端 AI 後重新整理，以取得完整正式講義。")
        parts.append(
            '<div class="sf-doc-warn sf-doc-draft-warning" data-draft-warning="local">'
            f'<b>草稿警示：</b>{_esc("".join(draft_bits))}</div>'
        )
    elif is_needs_review:
        review_bits: List[str] = [
            "本份講義部分項目尚未完全通過品質檢查（可能包含部分單元失敗、待核對公式或未解析圖片頁），建議對照原教材頁碼覆核。"
        ]
        if skipped_vis:
            merged_sk = _merge_consecutive_ints([int(p) for p in skipped_vis if isinstance(p, int)])
            if merged_sk:
                review_bits.append(f"未解析有效圖片頁：第 {merged_sk} 頁。")
        if failed_vis_pages:
            merged_fl = _merge_consecutive_ints([int(p) for p in failed_vis_pages if isinstance(p, int)])
            if merged_fl:
                review_bits.append(f"視覺解析失敗頁：第 {merged_fl} 頁。")
        parts.append(
            '<div class="sf-doc-warn sf-doc-draft-warning" data-draft-warning="needs_review">'
            f'<b>品質覆核提醒：</b>{_esc("".join(review_bits))}</div>'
        )
    elif not is_clean and (skipped_vis or failed_vis_pages):
        warn_bits = []
        if skipped_vis:
            warn_bits.append(f"尚未進行視覺解析的有效圖片／公式頁：{skipped_vis}")
        if failed_vis_pages:
            warn_bits.append(f"視覺解析失敗頁：{failed_vis_pages}")
        parts.append(f'<div class="sf-doc-warn"><b>教材頁碼補充說明：</b>{_esc("；".join(warn_bits))}</div>')

    user_md = str(user_ed.get("markdown") or "").strip() if isinstance(user_ed, dict) else ""
    if user_md and _is_full_edited_handout(user_md):
        # 完整使用者修訂版講義：直接呈現修訂後全文，不重複堆疊原 AI 結構
        parts.append(render_safe_markdown_html(user_md, for_pdf=for_pdf))
    else:
        # 若為簡短個人補充（例如個人口訣），置頂凸顯並接續呈現完整結構化教材講義
        if user_md:
            parts.append(
                '<div class="sf-doc-user-edit">'
                f"<h3>個人重點補充（v{cur_ver}）</h3>"
                f"{render_safe_markdown_html(user_md, for_pdf=for_pdf)}"
                "</div>"
            )
        parts.extend(_render_structured_body_parts(sc, for_pdf=for_pdf, clean_export=is_clean))

    parts.append("</div>")

    body_html = "\n".join(p for p in parts if p)
    if for_pdf:
        return body_html
    return (
        "<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'/>"
        f"<title>{_esc(title)}</title>"
        f"<style>{get_academic_document_css(font_family=font_family)}</style>"
        f"</head><body>{body_html}</body></html>"
    )


def render_chapter_review_document_html(
    review_bundle: Dict[str, Any],
    *,
    for_pdf: bool = False,
    font_family: str = "CJK, MathSym, 'Microsoft JhengHei', 'Noto Sans TC', sans-serif",
) -> str:
    """將 ChapterReview 渲染為個人化完整複習講義 HTML（整合共用 MKP 教學長文、使用者筆記修訂與個人錯題深度教學）。"""
    rev = review_bundle.get("review") or {}
    rc = review_bundle.get("review_content") or {}
    title = rev.get("title") or "個人化章節複習講義"
    subject = rev.get("subject_name") or ""
    gen_mode = rev.get("generation_mode") or "local_rule_fallback"
    gen_notice = rev.get("generation_notice") or ""
    rich_inline = not for_pdf

    meta_parts = [f"科目：{subject or '未指定'}"]
    if not for_pdf:
        meta_parts.append(
            f"模式：{'雲端 AI 個人化深度複習' if gen_mode == 'cloud_ai' else '本地規則基礎複習（非雲端 AI）'}"
        )

    parts: List[str] = ['<div class="sf-doc-root">']
    parts.append(
        '<div class="sf-doc-header">'
        f'<div class="sf-doc-title">{_esc(title)}</div>'
        f'<div class="sf-doc-meta">{_esc(" ｜ ".join(meta_parts))}</div>'
        "</div>"
    )
    if gen_notice and not for_pdf:
        parts.append(f'<div class="sf-doc-notice">{_esc(gen_notice)}</div>')

    # 1. 使用者手動編輯筆記補充
    supps = rc.get("user_note_supplements") or []
    if supps:
        parts.append("<h2>個人筆記修訂重點</h2>")
        for sp in supps:
            parts.append(
                '<div class="sf-doc-user-edit">'
                f"<b>{_esc(sp.get('title', '個人筆記'))}（v{int(sp.get('version') or 1)}）</b>"
                f"{render_safe_markdown_html(sp.get('content') or '', for_pdf=for_pdf)}"
                "</div>"
            )

    # 2. 個人錯題深度教學（最優先凸顯個人化價值）
    pw = rc.get("personal_weakness_focus") or {}
    tuts = pw.get("wrong_question_tutorials") or []
    if tuts:
        parts.append("<h2>個人錯題診斷與針對性再教學</h2>")
        for idx, wt in enumerate(tuts, start=1):
            steps_html = "<ol>" + "".join(
                f"<li>{_inline_md_to_html(s, rich_fractions=rich_inline)}</li>"
                for s in (wt.get("step_by_step_solution") or [])
            ) + "</ol>"
            sim = wt.get("similar_practice_question") or {}
            sim_html = ""
            if sim.get("stem"):
                opts = "".join(f"<li>{_inline_md_to_html(o, rich_fractions=rich_inline)}</li>" for o in (sim.get("options") or []))
                sim_html = (
                    f"<div class='sf-doc-quote'><b>同型變式練習題：</b>{_inline_md_to_html(sim['stem'], rich_fractions=rich_inline)}"
                    + (f"<ul>{opts}</ul>" if opts else "")
                    + (f"<div><b>參考答案：</b>{_inline_md_to_html(sim.get('answer', ''), rich_fractions=rich_inline)}｜{_inline_md_to_html(sim.get('explanation', ''), rich_fractions=rich_inline)}</div>" if sim.get("answer") else "")
                    + "</div>"
                )
            parts.append(
                '<div class="sf-doc-weakness">'
                f"<h3>錯題 #{idx}：{_esc(wt.get('concept_focus', '重點錯題'))}</h3>"
                f"<div><b>原題：</b>{_inline_md_to_html(wt.get('original_question', ''), rich_fractions=rich_inline)}</div>"
                f"<div><b>你的作答：</b>{_esc(wt.get('user_answer', '未記錄'))} ｜ <b>正確答案：</b>{_esc(wt.get('correct_answer', '未提供'))}</div>"
                f"<div><b>錯因診斷：</b>{_inline_md_to_html(wt.get('error_analysis', ''), rich_fractions=rich_inline)}</div>"
                f"<div><b>正確觀念釐清：</b>{_inline_md_to_html(wt.get('correct_concept', ''), rich_fractions=rich_inline)}</div>"
                + (f"<div><b>完整解題步驟：</b>{steps_html}</div>" if wt.get("step_by_step_solution") else "")
                + sim_html
                + "</div>"
            )

    # 3. 深度知識單元講義（含嵌入弱點提醒）
    doc_sections = rc.get("document_sections") or []
    if doc_sections:
        parts.append("<h2>章節深度講義</h2>")
        for ds in doc_sections:
            parts.append(
                f"<h3>{_esc(ds.get('title', '核心單元'))} "
                f"{_format_sources_badge(ds.get('sources') or [], ds.get('citation_status', 'unverified'))}</h3>"
            )
            if ds.get("narrative_markdown"):
                parts.append(render_safe_markdown_html(ds["narrative_markdown"], for_pdf=for_pdf))

    # 4. 重要公式、範例與概念比較
    formulas = rc.get("important_formulas_and_calculations") or []
    if formulas:
        parts.append("<h2>重要公式與計算要點</h2>")
        for f in formulas:
            fmt = format_formula_html(
                f.get("formula", ""),
                f.get("formula", ""),
                rich_fractions=not for_pdf,
                for_pdf_display=for_pdf,
            )
            parts.append(
                '<div class="sf-doc-formula-box">'
                f"{fmt['html']} {_format_sources_badge(f.get('sources') or [], f.get('citation_status', 'unverified'))}"
                + (f"<div class='sf-doc-field'><b>符號說明：</b>{_inline_md_to_html(f['symbol_notes'], rich_fractions=rich_inline)}</div>" if f.get("symbol_notes") else "")
                + (f"<div class='sf-doc-field'><b>適用時機：</b>{_inline_md_to_html(f.get('when_to_use') or f.get('conditions') or '', rich_fractions=rich_inline)}</div>" if (f.get("when_to_use") or f.get("conditions")) else "")
                + "</div>"
            )

    parts.append(_render_comparisons_html(rc.get("concept_comparisons") or [], for_pdf=for_pdf))
    if not for_pdf:
        parts.append(_render_source_table_html(rc.get("source_citations") or []))
    parts.append("</div>")

    body_html = "\n".join(p for p in parts if p)
    if for_pdf:
        return body_html
    return (
        "<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'/>"
        f"<title>{_esc(title)}</title>"
        f"<style>{get_academic_document_css(font_family=font_family)}</style>"
        f"</head><body>{body_html}</body></html>"
    )
