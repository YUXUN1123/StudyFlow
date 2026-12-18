# src/data/document_editor_codec.py
"""StudyFlow 完整學習講義所見即所得編輯器：安全雙向轉換核心（DocumentEditorCodec）

職責：
1. build_editable_handout_markdown(bundle)：將 StudyNote 轉為乾淨、正式、無內部 ID 的可編輯講義 Markdown
   （完整保留章節層級、LaTeX 公式 $$...$$、符號說明、適用條件、計算步驟、例題結構、GFM 比較表與簡潔頁碼）。
2. markdown_to_editor_html(md_text)：將講義 Markdown 轉為 contenteditable 編輯器用安全 HTML，
   行內公式 $...$ 與區塊公式 $$...$$ 轉為不可拆壞之視覺化數學節點（data-latex），點擊即可編輯公式。
3. editor_html_to_markdown(raw_html)：伺服器端嚴格白名單 HTMLParser，完全剝除 <script>/<iframe>/<style>/on* 事件
   與任何惡意屬性，並將編輯後的標題、段落、粗體、斜體、清單、表格、引用、程式碼與數學公式安全還原為標準 Markdown。
"""

import html
import re
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

from src.data.learning_document_renderer import (
    _clean_unit_narrative_markdown,
    _merge_consecutive_ints,
    _parse_pipe_aligns,
    _split_pipe_row,
    format_compact_sources_label,
    format_formula_html,
)


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _clean_latex_attr(raw: str) -> str:
    """清理數學公式內容，移除控制字元與危險 HTML 標籤注入嘗試，保留純數學 LaTeX 字串。"""
    s = str(raw or "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    s = re.sub(r"(?is)<\s*(script|style|iframe|svg|object|embed)\b[^>]*>.*?<\s*/\s*\1\s*>", "", s)
    s = re.sub(r"(?is)</?\s*(script|style|iframe|svg|img|object|embed|a)\b[^>]*>", "", s)
    s = s.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    return s[:1200]


def _compact_cite_suffix(
    sources: List[Dict[str, Any]],
    citation_status: str,
    support_type: str = "material_direct",
) -> str:
    if support_type == "ai_extension":
        return "（AI 延伸補充）"
    if citation_status != "cited" or not sources:
        return ""
    loc = format_compact_sources_label(sources, prefix="")
    return f"（{loc}）" if loc else ""


def build_editable_handout_markdown(bundle: Dict[str, Any]) -> str:
    """從 StudyNote Bundle 產生乾淨可編輯的完整學習講義 Markdown（不含任何內部 ID 或除錯資訊）。

    - 若使用者已編輯過（user_edited_content.markdown 非空），原封不動回傳使用者最新編輯內容。
    - 否則自 structured_content 組裝乾淨講義 Markdown（公式以 $$...$$ 呈現，比較概念以 GFM 表格呈現）。
    """
    if not isinstance(bundle, dict):
        return ""
    edited = bundle.get("user_edited_content")
    if isinstance(edited, dict) and str(edited.get("markdown") or "").strip():
        return str(edited["markdown"]).strip()

    sc = bundle.get("structured_content") or {}
    lines: List[str] = []

    # 1. 核心知識單元教學長文（來自 MKP document_sections）或章節架構＋重點
    doc_sections = sc.get("document_sections") or []
    if doc_sections:
        lines.append("## 章節重點講義")
        lines.append("")
        for idx, ds in enumerate(doc_sections, start=1):
            cite = _compact_cite_suffix(
                ds.get("sources") or [],
                ds.get("citation_status", "unverified"),
                ds.get("support_type", "material_direct"),
            )
            if not cite and ds.get("covered_pages"):
                merged = _merge_consecutive_ints(ds["covered_pages"])
                if merged:
                    cite = f"（第 {merged} 頁）"
            lines.append(f"### {idx}. {str(ds.get('title') or '核心單元').strip()}{cite}")
            lines.append("")
            if ds.get("why_it_matters"):
                lines.append(f"> **學習重點**：{str(ds['why_it_matters']).strip()}")
                lines.append("")
            if ds.get("narrative_markdown"):
                nar_clean = _clean_unit_narrative_markdown(
                    ds["narrative_markdown"],
                    unit_title=str(ds.get("title") or "").strip(),
                    clean_export=True,
                )
                if nar_clean:
                    lines.append(nar_clean)
                    lines.append("")
    else:
        outline = sc.get("chapter_outline") or []
        if outline:
            lines.append("## 章節架構總覽")
            lines.append("")
            for idx, co in enumerate(outline, start=1):
                cite = _compact_cite_suffix(co.get("sources") or [], co.get("citation_status", "unverified"))
                summary = f"：{str(co.get('summary') or '').strip()}" if co.get("summary") else ""
                lines.append(f"{idx}. **{str(co.get('heading') or '').strip()}**{summary}{cite}")
            lines.append("")

        highlights = sc.get("section_highlights") or []
        if highlights:
            lines.append("## 各章節核心重點")
            lines.append("")
            for sec in highlights:
                lines.append(f"### {str(sec.get('section_title') or '重點整理').strip()}")
                lines.append("")
                for pt in (sec.get("points") or []):
                    cite = _compact_cite_suffix(pt.get("sources") or [], pt.get("citation_status", "unverified"))
                    lines.append(f"- {str(pt.get('text') or '').strip()}{cite}")
                lines.append("")

    # 2. 核心概念與定義
    concepts = sc.get("core_concepts") or []
    if concepts:
        lines.append("## 核心概念與定義")
        lines.append("")
        for c in concepts:
            cite = _compact_cite_suffix(
                c.get("sources") or [],
                c.get("citation_status", "unverified"),
                c.get("support_type", "material_direct"),
            )
            lines.append(f"### {str(c.get('term') or '').strip()}{cite}")
            lines.append("")
            if c.get("definition"):
                lines.append(f"- **定義**：{str(c['definition']).strip()}")
            if c.get("plain_explanation"):
                lines.append(f"- **白話理解**：{str(c['plain_explanation']).strip()}")
            if c.get("core_principle"):
                lines.append(f"- **核心原理**：{str(c['core_principle']).strip()}")
            if c.get("usage_context"):
                lines.append(f"- **適用時機**：{str(c['usage_context']).strip()}")
            if c.get("example"):
                lines.append(f"- **簡短實例**：{str(c['example']).strip()}")
            lines.append("")

    # 3. 重要公式（使用 $$...$$ 讓文件編輯器直接以數學排版顯示）
    formulas = sc.get("important_formulas") or []
    if formulas:
        lines.append("## 重要公式與計算步驟")
        lines.append("")
        for f in formulas:
            cite = _compact_cite_suffix(
                f.get("sources") or [],
                f.get("citation_status", "unverified"),
                f.get("support_type", "material_direct"),
            )
            f_name = str(f.get("name") or "").strip()
            if f_name:
                lines.append(f"### {f_name}{cite}")
                lines.append("")
            f_expr = _clean_latex_attr(str(f.get("formula_latex") or f.get("formula") or ""))
            if f_expr:
                if f.get("formula_status") == "pending_confirmation":
                    lines.append(f"- **[待核對公式]** `{f_expr}`{cite if not f_name else ''}")
                else:
                    lines.append("$$")
                    lines.append(f_expr)
                    lines.append("$$")
                    lines.append("")
            if f.get("symbol_notes"):
                lines.append(f"- **符號定義**：{str(f['symbol_notes']).strip()}")
            if f.get("applicability"):
                lines.append(f"- **適用條件**：{str(f['applicability']).strip()}")
            if f.get("when_to_use") and f.get("when_to_use") != f.get("applicability"):
                lines.append(f"- **使用時機**：{str(f['when_to_use']).strip()}")
            if f.get("calculation_steps"):
                steps_txt = " → ".join(str(s).strip() for s in f["calculation_steps"] if str(s).strip())
                if steps_txt:
                    lines.append(f"- **計算步驟**：{steps_txt}")
            if f.get("worked_example"):
                lines.append(f"- **計算示例／提醒**：{str(f['worked_example']).strip()}")
            lines.append("")

    # 3b. 常用符號與事件定義（表格）
    sym_defs = sc.get("symbol_definitions") or []
    if sym_defs:
        lines.append("### 常用符號與事件定義")
        lines.append("")
        lines.append("| 符號 | 意義說明 |")
        lines.append("| --- | --- |")
        for sd in sym_defs:
            sym = str(sd.get("symbol") or "").replace("|", r"\|").strip()
            mean = str(sd.get("meaning") or "").replace("|", r"\|").strip()
            if sym or mean:
                lines.append(f"| `{sym}` | {mean} |")
        lines.append("")

    # 4. 例題解析與應用
    examples = sc.get("examples_and_applications") or []
    if examples:
        lines.append("## 例題解析與應用")
        lines.append("")
        for idx, ex in enumerate(examples, start=1):
            cite = _compact_cite_suffix(
                ex.get("sources") or [],
                ex.get("citation_status", "unverified"),
                ex.get("support_type", "material_direct"),
            )
            ex_title = str(ex.get("title") or f"例題 {idx}").strip()
            lines.append(f"### 例題 {idx}：{ex_title}{cite}")
            lines.append("")
            prob = str(ex.get("problem_statement") or ex.get("description") or "").strip()
            if prob:
                lines.append(f"- **題目**：{prob}")
            if ex.get("related_concepts"):
                lines.append(f"- **使用公式／涉及概念**：{'、'.join(str(x) for x in ex['related_concepts'])}")
            if ex.get("method_rationale"):
                lines.append(f"- **解題思路**：{str(ex['method_rationale']).strip()}")
            if ex.get("solution_steps"):
                lines.append("- **計算過程**：")
                for st_i, st in enumerate(ex["solution_steps"], start=1):
                    lines.append(f"  {st_i}. {str(st).strip()}")
            if ex.get("result"):
                lines.append(f"- **最終答案**：**{str(ex['result']).strip()}**")
            if ex.get("common_mistakes"):
                lines.append(f"- **易錯提醒**：{str(ex['common_mistakes']).strip()}")
            lines.append("")

    # 5. 概念比較表（GFM Markdown 表格）
    comparisons = sc.get("concept_comparisons") or []
    if comparisons:
        lines.append("## 概念比較對照")
        lines.append("")
        for cmp in comparisons:
            title = str(cmp.get("title") or "概念比較").strip()
            items = cmp.get("items") or []
            dims = cmp.get("dimensions") or []
            cite = _compact_cite_suffix(
                cmp.get("sources") or [],
                cmp.get("citation_status", "unverified"),
                cmp.get("support_type", "material_direct"),
            )
            lines.append(f"### {title}{cite}")
            lines.append("")
            if dims:
                headers = ["比較面向"] + (
                    [str(x).replace("|", r"\|").strip() for x in items]
                    if items
                    else [f"項目 {i + 1}" for i in range(len(dims[0].get("values") or []))]
                )
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                for d in dims:
                    dim_lbl = str(d.get("dimension") or "").replace("|", r"\|").strip()
                    vals = [str(v).replace("|", r"\|").strip() for v in (d.get("values") or [])]
                    while len(vals) < len(headers) - 1:
                        vals.append("")
                    lines.append("| " + " | ".join([f"**{dim_lbl}**"] + vals[: len(headers) - 1]) + " |")
                lines.append("")
            if cmp.get("decision_rule"):
                lines.append(f"> **判斷準則**：{str(cmp['decision_rule']).strip()}")
                lines.append("")

    # 6. 容易混淆觀念
    miscs = sc.get("common_misconceptions") or []
    if miscs:
        lines.append("## 容易混淆觀念與比較")
        lines.append("")
        for mc in miscs:
            cite = _compact_cite_suffix(
                mc.get("sources") or [],
                mc.get("citation_status", "unverified"),
                mc.get("support_type", "material_direct"),
            )
            head = (
                f"{mc['concept_a']} vs. {mc['concept_b']}"
                if (mc.get("concept_a") and mc.get("concept_b"))
                else str(mc.get("misconception") or "易混淆觀念").strip()
            )
            lines.append(f"### {head}{cite}")
            lines.append("")
            if mc.get("definition_difference"):
                lines.append(f"- **定義差異**：{str(mc['definition_difference']).strip()}")
            elif mc.get("clarification"):
                lines.append(f"- **核心差異**：{str(mc['clarification']).strip()}")
            app_diff = str(mc.get("applicability_difference") or "").strip()
            how_dist = str(mc.get("how_to_distinguish") or "").strip()
            if app_diff and how_dist and app_diff == how_dist:
                lines.append(f"- **判斷與適用準則**：{how_dist}")
            else:
                if app_diff:
                    lines.append(f"- **適用情境**：{app_diff}")
                if how_dist:
                    lines.append(f"- **判斷準則**：{how_dist}")
            if mc.get("comparison_example"):
                lines.append(f"- **比較例子**：{str(mc['comparison_example']).strip()}")
            if mc.get("common_mistake"):
                lines.append(f"- **常見誤解**：{str(mc['common_mistake']).strip()}")
            lines.append("")

    return "\n".join(lines).strip()


def _inline_md_to_editor_html(text: str) -> str:
    """行內 Markdown 轉編輯器安全 HTML：將 $...$ 轉為可點選編輯的數學節點，先跳脫 HTML 防 XSS。"""
    raw = str(text or "")
    code_tokens: List[str] = []

    def _stash_code(m: re.Match) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{_esc(m.group(1))}</code>")
        return f"\x00EDCODE{idx}\x00"

    protected = re.sub(r"`([^`\n]+?)`", _stash_code, raw)

    math_tokens: List[str] = []

    def _stash_math(m: re.Match) -> str:
        inner = _clean_latex_attr(m.group(1))
        if not inner:
            return m.group(0)
        rendered = format_formula_html(inner, inner, rich_fractions=True, for_pdf_display=False)["html"]
        chip = (
            f'<span class="sf-ed-math" contenteditable="false" '
            f'data-latex="{_esc(inner)}" data-display="inline" title="點擊編輯數學公式">'
            f"{rendered}</span>"
        )
        idx = len(math_tokens)
        math_tokens.append(chip)
        return f"\x00EDMATH{idx}\x00"

    stashed = re.sub(r"(?<!\\)\$([^$\n]{1,220})(?<!\\)\$", _stash_math, protected)
    s = _esc(stashed)
    s = re.sub(r"\*\*\*([^\*\n]+?)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*([^\*\n]+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<em>\1</em>", s)

    for idx, chip in enumerate(math_tokens):
        s = s.replace(f"\x00EDMATH{idx}\x00", chip)
    for idx, c_html in enumerate(code_tokens):
        s = s.replace(f"\x00EDCODE{idx}\x00", c_html)
    return s


def markdown_to_editor_html(md_text: str) -> str:
    """將講義 Markdown 轉為 contenteditable 編輯器安全語意 HTML（支援 H1-H3、清單、表格、公式區塊與行內公式）。"""
    lines = str(md_text or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    out: List[str] = []
    in_ul = False
    in_ol = False
    in_code = False
    code_buf: List[str] = []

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
        stripped = raw_ln.strip()

        if stripped.startswith("```"):
            _close_lists()
            if in_code:
                out.append(f"<pre><code>{_esc(chr(10).join(code_buf))}</code></pre>")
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

        if not stripped:
            _close_lists()
            i += 1
            continue

        # 獨立公式區塊 $$...$$
        if stripped.startswith("$$"):
            _close_lists()
            if len(stripped) >= 4 and stripped.endswith("$$"):
                expr = _clean_latex_attr(stripped[2:-2])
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
                expr = _clean_latex_attr("\n".join(math_lines))
            if expr:
                rendered = format_formula_html(expr, expr, rich_fractions=True, for_pdf_display=False)["html"]
                out.append(
                    f'<div class="sf-ed-math-block" contenteditable="false" '
                    f'data-latex="{_esc(expr)}" data-display="block" title="點擊編輯數學公式">'
                    f"{rendered}</div>"
                )
            continue

        if re.match(r"^(?:[-*_])(?:\s*[-*_]){2,}$", stripped):
            _close_lists()
            out.append("<hr/>")
            i += 1
            continue

        if stripped.startswith("### "):
            _close_lists()
            out.append(f"<h3>{_inline_md_to_editor_html(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            _close_lists()
            out.append(f"<h2>{_inline_md_to_editor_html(stripped[3:])}</h2>")
            i += 1
            continue
        if stripped.startswith("# "):
            _close_lists()
            out.append(f"<h1>{_inline_md_to_editor_html(stripped[2:])}</h1>")
            i += 1
            continue

        if stripped.startswith("> "):
            _close_lists()
            q_lines: List[str] = []
            while i < total and lines[i].strip().startswith("> "):
                q_lines.append(_inline_md_to_editor_html(lines[i].strip()[2:]))
                i += 1
            out.append(f"<blockquote>{'<br/>'.join(q_lines)}</blockquote>")
            continue

        if re.match(r"^[-*+•]\s+", stripped):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            item_body = re.sub(r"^[-*+•]\s+", "", stripped)
            out.append(f"<li>{_inline_md_to_editor_html(item_body)}</li>")
            i += 1
            continue

        if re.match(r"^\d+[.)]\s+", stripped):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            item_body = re.sub(r"^\d+[.)]\s+", "", stripped)
            out.append(f"<li>{_inline_md_to_editor_html(item_body)}</li>")
            i += 1
            continue

        # GFM 表格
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
                    th_html = "".join(f"<th>{_inline_md_to_editor_html(c)}</th>" for c in hdr_cells)
                    trs = "".join(
                        "<tr>" + "".join(f"<td>{_inline_md_to_editor_html(c)}</td>" for c in r) + "</tr>"
                        for r in body_rows
                    )
                    out.append(
                        f'<table class="sf-ed-table"><thead><tr>{th_html}</tr></thead><tbody>{trs}</tbody></table>'
                    )
                    continue

        _close_lists()
        out.append(f"<p>{_inline_md_to_editor_html(stripped)}</p>")
        i += 1

    if in_code and code_buf:
        out.append(f"<pre><code>{_esc(chr(10).join(code_buf))}</code></pre>")
    _close_lists()
    return "\n".join(out) if out else "<p></p>"


_DROP_SUBTREE_TAGS = frozenset({
    "script", "style", "iframe", "object", "embed", "svg",
    "form", "input", "button", "textarea", "select", "option",
    "meta", "link", "noscript", "head", "title",
})


class _SafeHtmlToMarkdownParser(HTMLParser):
    """嚴格白名單 HTML → Markdown 轉換器（伺服器端防 XSS 與公式還原）。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: List[str] = []
        self._drop_depth = 0
        self._math_skip_depth = 0
        self._in_pre = False
        self._pre_buf: List[str] = []
        self._inline_buf: List[str] = []
        self._block_tag: Optional[str] = None
        self._list_stack: List[Dict[str, Any]] = []
        self._in_li = False
        self._li_buf: List[str] = []
        self._in_table = False
        self._table_rows: List[Tuple[bool, List[str]]] = []
        self._cur_row_is_header = False
        self._cur_row_cells: List[str] = []
        self._in_cell = False
        self._cell_buf: List[str] = []

    def _active_buf(self) -> List[str]:
        if self._in_cell:
            return self._cell_buf
        if self._in_li:
            return self._li_buf
        return self._inline_buf

    def _flush_inline_as_block(self, prefix: str = "") -> None:
        raw = "".join(self._inline_buf)
        self._inline_buf = []
        text = re.sub(r"[ \t]+\n", "\n", raw).strip()
        if not text:
            return
        if prefix == "> ":
            q_lines = [f"> {ln.strip()}" for ln in text.splitlines() if ln.strip()]
            if q_lines:
                self.blocks.append("\n".join(q_lines))
        elif prefix:
            single = " ".join(text.split())
            self.blocks.append(f"{prefix}{single}")
        else:
            self.blocks.append(text)

    def _flush_table(self) -> None:
        if not self._table_rows:
            self._in_table = False
            return
        max_cols = max((len(r[1]) for r in self._table_rows), default=0)
        if max_cols <= 0:
            self._table_rows = []
            self._in_table = False
            return
        header_cells = self._table_rows[0][1]
        body_rows = [r[1] for r in self._table_rows[1:]]

        def _fmt_row(cells: List[str]) -> str:
            padded = list(cells) + [""] * max(0, max_cols - len(cells))
            cleaned = [
                re.sub(r"\s+", " ", c).strip().replace("|", r"\|")
                for c in padded[:max_cols]
            ]
            return "| " + " | ".join(cleaned) + " |"

        md_rows = [
            _fmt_row(header_cells),
            "| " + " | ".join(["---"] * max_cols) + " |",
        ]
        for r in body_rows:
            md_rows.append(_fmt_row(r))
        self.blocks.append("\n".join(md_rows))
        self._table_rows = []
        self._in_table = False

    def handle_starttag(self, tag: str, attrs: List[tuple]) -> None:
        t = tag.lower()
        if self._drop_depth > 0:
            self._drop_depth += 1
            return
        if t in _DROP_SUBTREE_TAGS:
            self._drop_depth = 1
            return
        if self._math_skip_depth > 0:
            self._math_skip_depth += 1
            return

        attr_map = {str(k).lower(): str(v or "") for k, v in attrs}

        # 受保護數學節點（data-latex）直接還原為 $...$ 或 $$...$$，忽略其渲染子節點
        if "data-latex" in attr_map:
            latex_val = _clean_latex_attr(attr_map.get("data-latex", ""))
            disp = attr_map.get("data-display", "").strip().lower()
            self._math_skip_depth = 1
            if latex_val:
                if disp == "block" and not self._in_cell and not self._in_li:
                    self._flush_inline_as_block()
                    self.blocks.append(f"$$\n{latex_val}\n$$")
                else:
                    self._active_buf().append(f"${latex_val}$")
            return

        if t == "pre":
            self._flush_inline_as_block()
            self._in_pre = True
            self._pre_buf = []
            return
        if self._in_pre:
            return

        if t == "table":
            self._flush_inline_as_block()
            self._in_table = True
            self._table_rows = []
            return
        if self._in_table:
            if t == "tr":
                self._cur_row_cells = []
                self._cur_row_is_header = False
            elif t in ("th", "td"):
                self._in_cell = True
                self._cell_buf = []
                if t == "th":
                    self._cur_row_is_header = True
            elif t in ("strong", "b"):
                self._cell_buf.append("**")
            elif t in ("em", "i"):
                self._cell_buf.append("*")
            elif t == "code":
                self._cell_buf.append("`")
            elif t == "br":
                self._cell_buf.append(" ")
            return

        if t in ("ul", "ol"):
            self._flush_inline_as_block()
            self._list_stack.append({"type": t, "count": 0, "items": []})
            return
        if t == "li":
            if not self._list_stack:
                self._list_stack.append({"type": "ul", "count": 0, "items": []})
            self._in_li = True
            self._li_buf = []
            return

        if t in ("h1", "h2", "h3", "h4", "p", "div", "blockquote"):
            if not self._in_li:
                self._flush_inline_as_block()
                self._block_tag = t
            return
        if t == "hr":
            self._flush_inline_as_block()
            self.blocks.append("---")
            return
        if t == "br":
            self._active_buf().append("\n")
            return
        if t in ("strong", "b"):
            self._active_buf().append("**")
            return
        if t in ("em", "i"):
            self._active_buf().append("*")
            return
        if t == "code":
            self._active_buf().append("`")
            return

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._drop_depth > 0:
            self._drop_depth -= 1
            return
        if self._math_skip_depth > 0:
            self._math_skip_depth -= 1
            return

        if t == "pre" and self._in_pre:
            code_txt = "".join(self._pre_buf).strip("\n")
            self.blocks.append(f"```\n{code_txt}\n```")
            self._pre_buf = []
            self._in_pre = False
            return
        if self._in_pre:
            return

        if self._in_table:
            if t in ("strong", "b"):
                self._cell_buf.append("**")
            elif t in ("em", "i"):
                self._cell_buf.append("*")
            elif t == "code":
                self._cell_buf.append("`")
            elif t in ("th", "td") and self._in_cell:
                self._cur_row_cells.append("".join(self._cell_buf).strip())
                self._cell_buf = []
                self._in_cell = False
            elif t == "tr":
                if self._cur_row_cells:
                    self._table_rows.append((self._cur_row_is_header, list(self._cur_row_cells)))
                self._cur_row_cells = []
            elif t == "table":
                self._flush_table()
            return

        if t in ("strong", "b"):
            self._active_buf().append("**")
            return
        if t in ("em", "i"):
            self._active_buf().append("*")
            return
        if t == "code":
            self._active_buf().append("`")
            return

        if t == "li" and self._in_li:
            item_txt = re.sub(r"\s+", " ", "".join(self._li_buf)).strip()
            self._li_buf = []
            self._in_li = False
            if item_txt and self._list_stack:
                cur_l = self._list_stack[-1]
                cur_l["count"] += 1
                bullet = f"{cur_l['count']}. " if cur_l["type"] == "ol" else "- "
                cur_l["items"].append(f"{bullet}{item_txt}")
            return
        if t in ("ul", "ol") and self._list_stack:
            cur_l = self._list_stack.pop()
            if cur_l["items"]:
                self.blocks.append("\n".join(cur_l["items"]))
            return

        if t == "h1":
            self._flush_inline_as_block("# ")
            self._block_tag = None
        elif t == "h2":
            self._flush_inline_as_block("## ")
            self._block_tag = None
        elif t in ("h3", "h4"):
            self._flush_inline_as_block("### ")
            self._block_tag = None
        elif t == "blockquote":
            self._flush_inline_as_block("> ")
            self._block_tag = None
        elif t in ("p", "div"):
            if not self._in_li:
                self._flush_inline_as_block()
                self._block_tag = None

    def handle_data(self, data: str) -> None:
        if self._drop_depth > 0 or self._math_skip_depth > 0:
            return
        if self._in_pre:
            self._pre_buf.append(data)
            return
        # 移除危險控制字元並摺疊多餘換行空白
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", data)
        if not clean:
            return
        self._active_buf().append(clean)

    def finalize(self) -> str:
        if self._in_table:
            self._flush_table()
        self._flush_inline_as_block()
        while self._list_stack:
            cur_l = self._list_stack.pop()
            if cur_l["items"]:
                self.blocks.append("\n".join(cur_l["items"]))
        cleaned_blocks: List[str] = []
        for b in self.blocks:
            # 清理空白成對標記（例如空粗體 **** 或空斜體 * *），絕不可誤刪有效 ** 粗體標記
            b = re.sub(r"\*\*\s*\*\*", "", b)
            b = re.sub(r"(?<!\*)\*\s+\*(?!\*)", "", b)
            b = b.strip()
            if b:
                cleaned_blocks.append(b)
        return "\n\n".join(cleaned_blocks).strip()


def editor_html_to_markdown(raw_html: str) -> str:
    """將富文本編輯器輸出之 HTML 經嚴格白名單安全清洗並轉換為標準 Markdown（含 $...$ / $$...$$ 公式）。"""
    if not raw_html or not str(raw_html).strip():
        return ""
    parser = _SafeHtmlToMarkdownParser()
    parser.feed(str(raw_html))
    parser.close()
    return parser.finalize()
