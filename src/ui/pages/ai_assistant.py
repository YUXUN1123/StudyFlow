# src/ui/pages/ai_assistant.py
"""AI 學習助教介面模組（Phase 1E-1：核心多對話串接與防覆蓋狀態層）

職責：
1. 正式串接 ConversationService（ask_new_question / ask_followup / 歷史恢復），取代舊有記憶體 gr.State([])。
2. 支援「＋ 提出新問題（開新對話）」預生成 conversation_id + request_id，以及既有對話延續追問。
3. 每輪 assistant_message 獨立顯示該輪教材來源（PDF 頁碼、DOCX 段落、教材 ID、標題與摘錄；嚴格不輸出全文）
   並預留未來網路搜尋來源區塊。
4. 失敗請求僅保存非敏感重試條件（絕不保存 personal_key），並嚴格沿用原 request_id 安全重試。
5. 以 session_id + view_epoch 搭配 gr.skip() 防止長時間請求完成後覆蓋使用者已切換的新畫面。
"""

import html
import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr
from src.utils.time_utils import render_local_time_html

from src.data.conversation_models import new_uuid
from src.data.conversation_service import (
    ConversationService,
    ConversationServiceError,
)
from src.data.llm_client import LLMClient
from src.data.material_service import MaterialService


_MODE_LABELS = {
    "hybrid_tutor": "教材＋知識補充",
    "material_only": "教材優先",
    "free_tutor": "自由學習",
}

HISTORY_PAGE_SIZE = 10
SUBJECT_UNSPECIFIED_VALUE = "__UNSPECIFIED__"
SUBJECT_UNSPECIFIED_LABEL = "不指定科目（通用學習）"
WELCOME_SAMPLE_PROMPTS: Tuple[Tuple[str, str], ...] = (
    ("概念理解", "幫我解釋什麼是邊際成本。"),
    ("教材學習", "幫我整理這份教材的重點。"),
    ("題目解析", "請一步一步解釋這題的解題過程。"),
)
_PROVIDER_DISPLAY_LABELS = {
    "openai": "OpenAI (GPT)",
    "gemini": "Google (Gemini)",
    "anthropic": "Anthropic (Claude)",
}
_LOCAL_FALLBACK_STATUSES = {
    "fallback_no_key",
    "fallback_api_error",
    "no_key_no_material",
    "api_error_no_material",
}
_DEFAULT_QUESTION_PLACEHOLDER = "例如：什麼是條件機率？或請說明堆疊 (Stack) 的 LIFO 特性..."
_ARCHIVED_QUESTION_PLACEHOLDER = "此對話已封存（唯讀），請先還原後再繼續追問。"

_SAFE_HTTP_URL_RE = re.compile(
    r"^https?://[A-Za-z0-9.\-]+(?::\d{1,5})?(?:[/?#][^\s<>\"']*)?$",
    re.IGNORECASE,
)
_SAFE_CODE_LANG_RE = re.compile(r"^[A-Za-z0-9_+#.\-]{1,24}$")
_FENCE_OPEN_RE = re.compile(r"^\s*```([A-Za-z0-9_+#.\-\s]*)$")
_FENCE_CLOSE_RE = re.compile(r"^\s*```\s*$")
_HEADING_RE = re.compile(r"^\s*(#{1,4})\s+(.+?)\s*#*\s*$")
_HR_RE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_UL_RE = re.compile(r"^\s*(?:[-*+]|•)\s+(.+)$")
_OL_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_TABLE_SEP_CELL_RE = re.compile(r"^\s*:?-{3,}:?\s*$")


def _split_markdown_table_row(raw_line: str) -> Optional[List[str]]:
    """將單列 Markdown 表格拆為儲存格文字（支援選擇性外框 |，支援轉義 \\|；非表格列回傳 None）"""
    s = raw_line.strip()
    if "|" not in s:
        return None
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    # 保護反斜線跳脫的 \|，拆分後再還原為字面 |
    sentinel = "\x00SFPIPE\x00"
    protected = s.replace(r"\|", sentinel)
    cells = [c.replace(sentinel, "|").strip() for c in protected.split("|")]
    if len(cells) < 2 and not raw_line.strip().startswith("|"):
        return None
    return cells


def _parse_table_alignments(sep_line: str, expected_cols: int) -> Optional[List[str]]:
    """檢查 Markdown 表格分隔列（如 | --- | :---: | ---: |）並回傳對齊清單（僅限安全固定值）"""
    cells = _split_markdown_table_row(sep_line)
    if not cells or len(cells) != expected_cols:
        return None
    aligns: List[str] = []
    for cell in cells:
        if not _TABLE_SEP_CELL_RE.match(cell):
            return None
        stripped = cell.strip()
        left = stripped.startswith(":")
        right = stripped.endswith(":")
        if left and right:
            aligns.append("center")
        elif right:
            aligns.append("right")
        elif left:
            aligns.append("left")
        else:
            aligns.append("")
    return aligns


def _normalize_subject_value(selected_subject: Optional[str]) -> str:
    """將下拉選單科目值正規化為後端實際 subject 字串（不指定科目一律轉為空字串）"""
    clean = str(selected_subject or "").strip()
    if not clean or clean in (SUBJECT_UNSPECIFIED_VALUE, "__ALL__", SUBJECT_UNSPECIFIED_LABEL):
        return ""
    return clean


def _is_safe_http_url(raw_url: str) -> bool:
    """僅允許合法的 HTTP/HTTPS 外部連結，拒絕 javascript:/data:/vbscript:/file: 或含控制字元之網址"""
    if not raw_url:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_url):
        return False
    return bool(_SAFE_HTTP_URL_RE.match(raw_url.strip()))


def _render_safe_markdown_inline(raw_line: str) -> str:
    """Escape-first 行內 Markdown 渲染：先做完整 HTML 跳脫，再僅轉換安全行內語法"""
    escaped = html.escape(raw_line, quote=True)

    # 1. 先抽離行內程式碼，避免內部符號（*、_、[link]）被二次解析
    code_tokens: List[str] = []

    def _stash_code(match: re.Match) -> str:
        idx = len(code_tokens)
        code_tokens.append(f'<code class="sf-md-inline-code">{match.group(1)}</code>')
        return f"\x00SFICODE{idx}\x00"

    text = re.sub(r"`([^`\n]+?)`", _stash_code, escaped)

    # 2. 安全連結 [label](url)：嚴格驗證僅允許 http:// 或 https://，其餘降級為純文字（絕不產生 <a>）
    link_tokens: List[str] = []

    def _replace_link(match: re.Match) -> str:
        label_escaped = match.group(1)
        url_escaped = match.group(2)
        candidate_url = html.unescape(url_escaped).strip()
        if not _is_safe_http_url(candidate_url):
            return label_escaped
        idx = len(link_tokens)
        safe_href = html.escape(candidate_url, quote=True)
        link_tokens.append(
            f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer" class="sf-md-link">{label_escaped}</a>'
        )
        return f"\x00SFLINK{idx}\x00"

    text = re.sub(r"\[([^\]\n]+)\]\(([^)\s]+)\)", _replace_link, text)

    # 3. 粗斜體 / 粗體 / 斜體（避開 snake_case 變數底線誤判）
    text = re.sub(r"\*\*\*([^\*\n]+?)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*([^\*\n]+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\w)__([^_\n]+?)__(?!\w)", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"<em>\1</em>", text)

    # 4. 還原連結與行內程式碼占位符
    for idx, link_html in enumerate(link_tokens):
        text = text.replace(f"\x00SFLINK{idx}\x00", link_html)
    for idx, code_html in enumerate(code_tokens):
        text = text.replace(f"\x00SFICODE{idx}\x00", code_html)

    return text


def render_safe_markdown_html(raw_text: Optional[str]) -> str:
    """將 AI 回覆安全轉譯為結構化 HTML（無外部相依、Escape-first、拒絕任何原始 HTML 執行）

    支援語法：H1-H4 標題、粗體／斜體、有序與無序清單、段落與換行、行內程式碼、
    圍欄程式碼區塊（保留縮排與換行）、引用區塊、水平分隔線、Markdown 表格、以及嚴格驗證的 HTTP/HTTPS 連結。
    """
    normalized = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return ""

    lines = normalized.split("\n")
    blocks: List[str] = []
    i = 0
    total = len(lines)

    while i < total:
        line = lines[i]

        # 空行略過
        if not line.strip():
            i += 1
            continue

        # 1. 圍欄程式碼區塊（```lang ... ```）：完整保留原始縮排與換行，內部內容一律先 html.escape
        fence_open = _FENCE_OPEN_RE.match(line)
        if fence_open:
            raw_lang = fence_open.group(1).strip().split()[0] if fence_open.group(1).strip() else ""
            safe_lang = raw_lang if _SAFE_CODE_LANG_RE.match(raw_lang) else ""
            i += 1
            code_lines: List[str] = []
            while i < total and not _FENCE_CLOSE_RE.match(lines[i]):
                code_lines.append(lines[i])
                i += 1
            if i < total and _FENCE_CLOSE_RE.match(lines[i]):
                i += 1
            escaped_code = html.escape("\n".join(code_lines), quote=True)
            lang_header = (
                f'<div class="sf-md-code-lang">{html.escape(safe_lang)}</div>'
                if safe_lang
                else ""
            )
            lang_attr = f' data-lang="{html.escape(safe_lang, quote=True)}"' if safe_lang else ""
            blocks.append(
                f'<div class="sf-md-code-block">{lang_header}'
                f'<pre class="sf-md-pre"><code class="sf-md-code"{lang_attr}>{escaped_code}</code></pre>'
                f'</div>'
            )
            continue

        # 2. 水平分隔線
        if _HR_RE.match(line):
            blocks.append('<hr class="sf-md-hr">')
            i += 1
            continue

        # 3. 標題（H1 ~ H4）
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title_html = _render_safe_markdown_inline(heading_match.group(2))
            blocks.append(f'<h{level} class="sf-md-h{level}">{title_html}</h{level}>')
            i += 1
            continue

        # 4. 引用區塊（連續 > 行）
        if _QUOTE_RE.match(line):
            quote_lines: List[str] = []
            while i < total:
                qm = _QUOTE_RE.match(lines[i])
                if not qm:
                    break
                quote_lines.append(_render_safe_markdown_inline(qm.group(1)))
                i += 1
            blocks.append(f'<blockquote class="sf-md-quote">{"<br>".join(quote_lines)}</blockquote>')
            continue

        # 5. 無序清單（- / * / + / •）
        if _UL_RE.match(line):
            ul_items: List[str] = []
            while i < total:
                um = _UL_RE.match(lines[i])
                if not um:
                    break
                ul_items.append(f"<li>{_render_safe_markdown_inline(um.group(1))}</li>")
                i += 1
            blocks.append(f'<ul class="sf-md-ul">{"".join(ul_items)}</ul>')
            continue

        # 6. 有序清單（1. / 1)）
        if _OL_RE.match(line):
            ol_items: List[str] = []
            while i < total:
                om = _OL_RE.match(lines[i])
                if not om:
                    break
                ol_items.append(f"<li>{_render_safe_markdown_inline(om.group(1))}</li>")
                i += 1
            blocks.append(f'<ol class="sf-md-ol">{"".join(ol_items)}</ol>')
            continue

        # 6.5 Markdown 表格（GFM Pipe Table：標題列 + 分隔列 + 0..N 資料列，每格經 _render_safe_markdown_inline 跳脫防 XSS）
        if i + 1 < total:
            header_cells = _split_markdown_table_row(line)
            if header_cells:
                aligns = _parse_table_alignments(lines[i + 1], len(header_cells))
                if aligns is not None:
                    col_count = len(header_cells)
                    i += 2
                    body_rows: List[List[str]] = []
                    while i < total:
                        cur_row = lines[i]
                        if (
                            not cur_row.strip()
                            or _FENCE_OPEN_RE.match(cur_row)
                            or _HR_RE.match(cur_row)
                            or _HEADING_RE.match(cur_row)
                            or _QUOTE_RE.match(cur_row)
                            or _UL_RE.match(cur_row)
                            or _OL_RE.match(cur_row)
                        ):
                            break
                        parsed_row = _split_markdown_table_row(cur_row)
                        if parsed_row is None:
                            break
                        # 補齊或截斷至與標頭欄數一致，避免畸形表格破版
                        if len(parsed_row) < col_count:
                            parsed_row = parsed_row + [""] * (col_count - len(parsed_row))
                        elif len(parsed_row) > col_count:
                            parsed_row = parsed_row[:col_count]
                        body_rows.append(parsed_row)
                        i += 1

                    def _align_attr(idx: int) -> str:
                        al = aligns[idx] if idx < len(aligns) else ""
                        return f' style="text-align:{al};"' if al in ("left", "center", "right") else ""

                    th_html = "".join(
                        f"<th{_align_attr(ci)}>{_render_safe_markdown_inline(cell)}</th>"
                        for ci, cell in enumerate(header_cells)
                    )
                    tr_html_list: List[str] = []
                    for r_cells in body_rows:
                        td_html = "".join(
                            f"<td{_align_attr(ci)}>{_render_safe_markdown_inline(cell)}</td>"
                            for ci, cell in enumerate(r_cells)
                        )
                        tr_html_list.append(f"<tr>{td_html}</tr>")
                    tbody_html = f"<tbody>{''.join(tr_html_list)}</tbody>" if tr_html_list else ""
                    blocks.append(
                        f'<div class="sf-md-table-wrap">'
                        f'<table class="sf-md-table"><thead><tr>{th_html}</tr></thead>{tbody_html}</table>'
                        f"</div>"
                    )
                    continue

        # 7. 一般段落（連續非特殊區塊之文字行，保留單行換行為 <br>）
        para_lines: List[str] = []
        while i < total:
            cur = lines[i]
            is_table_start = False
            if i + 1 < total and "|" in cur:
                hc = _split_markdown_table_row(cur)
                if hc and _parse_table_alignments(lines[i + 1], len(hc)) is not None:
                    is_table_start = True
            if (
                not cur.strip()
                or is_table_start
                or _FENCE_OPEN_RE.match(cur)
                or _HR_RE.match(cur)
                or _HEADING_RE.match(cur)
                or _QUOTE_RE.match(cur)
                or _UL_RE.match(cur)
                or _OL_RE.match(cur)
            ):
                break
            para_lines.append(_render_safe_markdown_inline(cur))
            i += 1
        if para_lines:
            blocks.append(f'<p class="sf-md-p">{"<br>".join(para_lines)}</p>')

    return "".join(blocks)

_STATUS_BADGES = {
    "cloud_ai_success": ("雲端 AI 教學", "sf-meta-tag-cloud"),
    "fallback_no_key": ("本地教材檢索（未設定金鑰）", "sf-meta-tag-fallback"),
    "fallback_api_error": ("本地教材檢索（雲端服務暫時不可用）", "sf-meta-tag-warn"),
    "no_evidence": ("教材無足夠依據", "sf-meta-tag-fallback"),
    "no_key_no_material": ("本地引導（未設定金鑰且無教材）", "sf-meta-tag-warn"),
    "api_error_no_material": ("本地引導（雲端服務暫時不可用）", "sf-meta-tag-warn"),
    "invalid_input": ("輸入提示", "sf-meta-tag-warn"),
}


class _SessionViewRegistry:
    """依 session_id 追蹤各瀏覽器分頁的目前視圖與單調遞增 view_epoch，防止過期請求覆蓋新畫面"""

    def __init__(self, max_sessions: int = 512) -> None:
        self._lock = threading.Lock()
        self._max_sessions = max_sessions
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def ensure_session(self, session_id: Optional[str]) -> str:
        sid = (session_id or "").strip()
        with self._lock:
            if not sid:
                sid = new_uuid()
            if sid not in self._sessions:
                if len(self._sessions) >= self._max_sessions:
                    oldest_key = next(iter(self._sessions))
                    del self._sessions[oldest_key]
                self._sessions[sid] = {"active_conv_id": None, "view_epoch": 0}
            return sid

    def advance(self, session_id: str, active_conv_id: Optional[str]) -> int:
        with self._lock:
            entry = self._sessions.setdefault(
                session_id, {"active_conv_id": None, "view_epoch": 0}
            )
            entry["view_epoch"] += 1
            entry["active_conv_id"] = active_conv_id
            return entry["view_epoch"]

    def capture(self, session_id: str) -> Tuple[Optional[str], int]:
        with self._lock:
            entry = self._sessions.setdefault(
                session_id, {"active_conv_id": None, "view_epoch": 0}
            )
            return entry["active_conv_id"], entry["view_epoch"]

    def confirm_if_current(
        self,
        session_id: str,
        expected_epoch: int,
        new_active_conv_id: Optional[str] = None,
        update_active: bool = False,
    ) -> bool:
        """原子確認此請求對應的 view_epoch 是否仍為目前畫面；若一致可同步更新 active_conv_id"""
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is None or entry["view_epoch"] != expected_epoch:
                return False
            if update_active:
                entry["active_conv_id"] = new_active_conv_id
                entry["view_epoch"] += 1
            return True

    def get_state(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            entry = self._sessions.get(session_id)
            return dict(entry) if entry is not None else {"active_conv_id": None, "view_epoch": 0}


def _format_short_time(iso_str: Optional[str]) -> str:
    raw = str(iso_str or "").strip()
    if not raw:
        return ""
    if "T" in raw:
        date_part, time_part = raw.split("T", 1)
        return f"{date_part} {time_part[:5]}"
    return raw[:16]


def _render_notice_html(message: str, level: str = "info") -> str:
    clean = (message or "").strip()
    if not clean:
        return ""
    cls_map = {
        "info": "sf-notice-bar sf-notice-bar-info",
        "warn": "sf-notice-bar sf-notice-bar-warn",
        "ok": "sf-notice-bar sf-notice-bar-ok",
    }
    css_cls = cls_map.get(level, "sf-notice-bar")
    return f'<div class="{css_cls}">{html.escape(clean)}</div>'


def _render_header_html(conv_data: Optional[Dict[str, Any]]) -> str:
    """渲染目前對話狀態列（明確區分「新對話」與「延續追問」）"""
    if conv_data is None:
        return """
        <div class="sf-assistant-header">
            <div class="sf-assistant-title-wrap">
                <h2 class="sf-assistant-title">AI 學習助教</h2>
                <div class="sf-assistant-meta">
                    <span class="sf-state-pill sf-state-pill-new">新對話</span>
                    <span>尚未建立對話，送出首則問題後將建立獨立學習紀錄。</span>
                </div>
            </div>
        </div>
        """

    conv = conv_data["conversation"]
    title = html.escape(str(conv.get("title") or "未命名對話"))
    msg_count = int(conv.get("message_count") or len(conv_data.get("messages") or []))
    updated = render_local_time_html(conv.get("updated_at"), fmt="short")
    is_archived = conv.get("status") == "archived"

    subject = ""
    for c in conv_data.get("classifications") or []:
        if c.get("target_type") == "conversation" and str(c.get("subject") or "").strip():
            subject = str(c["subject"]).strip()
            break
    if not subject:
        subject = str(conv.get("subject_hint") or "").strip()

    subj_badge = (
        f'<span class="sf-state-pill sf-state-pill-subject">{html.escape(subject)}</span>'
        if subject
        else ""
    )

    if is_archived:
        state_pill = '<span class="sf-state-pill sf-state-pill-archived">已封存（唯讀）</span>'
        archived_at = render_local_time_html(conv.get("archived_at") or conv.get("updated_at"), fmt="short")
        time_label = f"封存於 {archived_at}"
    else:
        state_pill = '<span class="sf-state-pill sf-state-pill-active">延續追問</span>'
        time_label = f"更新於 {updated}"

    return f"""
    <div class="sf-assistant-header">
        <div class="sf-assistant-title-wrap">
            <h2 class="sf-assistant-title">{title}</h2>
            <div class="sf-assistant-meta">
                {state_pill}
                {subj_badge}
                <span>共 {msg_count} 則訊息</span>
                <span>{time_label}</span>
            </div>
        </div>
    </div>
    """


def _format_history_item_label(entry: Dict[str, Any]) -> str:
    """將索引條目格式化為正式簡潔的歷史列表標籤（標題、摘要預覽、科目、訊息數、最近更新時間）"""
    title = str(entry.get("title") or "未命名對話").strip().replace("\n", " ")
    if len(title) > 34:
        title = title[:34].rstrip() + "…"

    preview_raw = str(entry.get("summary") or entry.get("last_message_preview") or "").strip().replace("\n", " ")
    if len(preview_raw) > 42:
        preview_raw = preview_raw[:42].rstrip() + "…"

    cls_info = entry.get("classification") or {}
    subject = str(cls_info.get("subject") or entry.get("subject_hint") or "").strip()
    msg_count = int(entry.get("message_count") or 0)
    updated = _format_short_time(entry.get("updated_at"))

    meta_parts: List[str] = []
    if subject:
        meta_parts.append(subject)
    meta_parts.append(f"{msg_count} 則")
    if updated:
        meta_parts.append(updated)

    segments = [title]
    if preview_raw:
        segments.append(preview_raw)
    segments.append(" · ".join(meta_parts))
    return " ｜ ".join(segments)


def _format_history_choices(items: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    choices: List[Tuple[str, str]] = []
    for entry in items or []:
        cid = str(entry.get("conversation_id") or "").strip()
        if cid:
            choices.append((_format_history_item_label(entry), cid))
    return choices


def _render_history_meta_html(status: str, total: int, shown: int) -> str:
    status_label = "已封存" if status == "archived" else "進行中"
    if total <= 0:
        return f'<div class="sf-history-meta">目前沒有符合條件的{status_label}對話。</div>'
    return f'<div class="sf-history-meta">{status_label}對話：共 {total} 筆，目前顯示前 {shown} 筆（依最近更新時間排序）</div>'


def _format_source_location(src: Dict[str, Any]) -> str:
    """格式化單筆教材來源位置（嚴格依據實際頁碼或段落，不編造資訊）"""
    if src.get("page") is not None:
        return f"第 {int(src['page'])} 頁"
    if src.get("section_info"):
        return str(src["section_info"])
    if src.get("section_index") is not None:
        return f"段落 #{int(src['section_index']) + 1}"
    return "教材片段"


def _render_turn_sources_html(
    sources: List[Dict[str, Any]],
    *,
    mode: Optional[str] = None,
    response_status: Optional[str] = None,
    is_latest: bool = False,
) -> str:
    """為單則 assistant_message 渲染獨立來源區（嚴格僅使用 MessageSource 欄位，不輸出教材全文）

    - 有教材來源：列出實際教材名稱、頁碼或段落；若屬「教材＋知識補充」之雲端混合回答，清楚標示避免誤認全文皆出自教材。
    - 無教材來源：清楚說明本次回覆主要依據一般知識（或本地引導／教材無足夠依據），非已上傳教材內容。
    - 最新回答（is_latest=True）：呈現精簡來源摘要列；歷史回答維持簡潔可展開摺疊區，避免版面重複堆疊。
    """
    mat_sources = [s for s in (sources or []) if s.get("source_type") == "material"]
    web_sources = [s for s in (sources or []) if s.get("source_type") == "web"]

    if not mat_sources and not web_sources:
        if response_status == "no_evidence":
            return (
                '<div class="sf-source-basis sf-source-basis-general" data-basis="no_evidence">'
                "<strong>來源依據：未命中教材</strong> — 本次於已選教材中找不到足夠依據，未引用已上傳教材。"
                "</div>"
            )
        if response_status in ("no_key_no_material", "api_error_no_material"):
            return (
                '<div class="sf-source-basis sf-source-basis-general" data-basis="local_no_material">'
                "<strong>來源依據：未引用已上傳教材</strong> — 本次為本地備援引導回答，未引用已上傳教材內容。"
                "</div>"
            )
        return (
            '<div class="sf-source-basis sf-source-basis-general" data-basis="general_knowledge">'
            "<strong>來源依據：一般知識</strong> — 本次回答未引用已上傳教材，主要依據一般知識說明。"
            "</div>"
        )

    is_hybrid_mixed = bool(
        mat_sources
        and mode == "hybrid_tutor"
        and response_status == "cloud_ai_success"
    )
    if is_hybrid_mixed:
        basis_code = "material_and_general"
        basis_label = "教材＋一般知識補充"
        distinction_note = "本則回答有參考下列教材，並可能結合一般知識進行補充說明；實際教材原文請以下列頁碼或段落為準。"
    elif mat_sources:
        basis_code = "material_grounded"
        basis_label = "已參考教材"
        distinction_note = ""
    else:
        basis_code = "web_only"
        basis_label = "外部網路來源"
        distinction_note = ""

    summary_parts: List[str] = []
    if mat_sources:
        summary_parts.append(f"教材 {len(mat_sources)} 筆")
    if web_sources:
        summary_parts.append(f"網路來源 {len(web_sources)} 筆")
    summary_suffix = f" · {basis_label}" if is_hybrid_mixed else ""
    summary_text = "參考來源（" + "、".join(summary_parts) + summary_suffix + "）"

    items_html: List[str] = []
    compact_chips: List[str] = []
    for idx, src in enumerate(mat_sources, start=1):
        label = html.escape(str(src.get("citation_label") or f"M{idx}"))
        raw_title = str(src.get("material_title") or "未命名教材")
        title = html.escape(raw_title)
        mat_id = html.escape(str(src.get("material_id") or ""))
        file_type = str(src.get("file_type") or "").upper()
        loc_display = _format_source_location(src)
        loc_escaped = html.escape(loc_display)

        if len(compact_chips) < 3:
            compact_chips.append(
                f'<span class="sf-source-chip">{title} · {loc_escaped}</span>'
            )

        ft_tag = f" ({html.escape(file_type)})" if file_type else ""
        id_tag = f'<span class="sf-source-id">ID: {mat_id}</span>' if mat_id else ""
        score_val = src.get("score")
        score_tag = (
            f'<span class="sf-source-id">相關分數 {score_val}</span>'
            if score_val is not None
            else ""
        )
        snippet = html.escape(str(src.get("snippet") or "")).replace("\n", "<br>")

        items_html.append(
            f"""
            <div class="sf-source-item" data-source-type="material">
                <div class="sf-source-head">
                    <span>[{label}] {title}{ft_tag}</span>
                    <span class="sf-source-loc">{loc_escaped}</span>
                    {id_tag}
                    {score_tag}
                </div>
                <div class="sf-source-snippet">{snippet}</div>
            </div>
            """
        )

    # 預留未來網路搜尋來源顯示結構（本階段不新增搜尋功能，僅於資料含 web 來源時渲染）
    for idx, src in enumerate(web_sources, start=1):
        label = html.escape(str(src.get("citation_label") or f"W{idx}"))
        w_title = html.escape(str(src.get("web_title") or src.get("domain") or "外部參考來源"))
        domain = html.escape(str(src.get("domain") or ""))
        raw_url = str(src.get("url") or "").strip()
        snippet = html.escape(str(src.get("snippet") or "")).replace("\n", "<br>")
        safe_link = (
            f'<a href="{html.escape(raw_url, quote=True)}" target="_blank" rel="noopener noreferrer">{w_title}</a>'
            if raw_url.lower().startswith(("http://", "https://"))
            else w_title
        )
        domain_tag = f'<span class="sf-source-id">{domain}</span>' if domain else ""
        items_html.append(
            f"""
            <div class="sf-source-item" data-source-type="web">
                <div class="sf-source-head">
                    <span>[{label}] {safe_link}</span>
                    {domain_tag}
                </div>
                <div class="sf-source-snippet">{snippet}</div>
            </div>
            """
        )

    latest_summary_html = ""
    if is_latest and mat_sources:
        extra_chip = (
            f'<span class="sf-source-chip">另有 {len(mat_sources) - 3} 處教材來源</span>'
            if len(mat_sources) > 3
            else ""
        )
        note_html = (
            f'<div class="sf-source-distinction-note">{html.escape(distinction_note)}</div>'
            if distinction_note
            else ""
        )
        latest_summary_html = (
            f'<div class="sf-source-summary-strip" data-basis="{basis_code}">'
            f'<div class="sf-source-summary-head">'
            f'<span class="sf-status-pill sf-status-pill-ready">{html.escape(basis_label)}</span>'
            f'{"".join(compact_chips)}{extra_chip}'
            f'</div>'
            f'{note_html}'
            f'</div>'
        )

    historical_note_html = (
        f'<div class="sf-source-distinction-note">{html.escape(distinction_note)}</div>'
        if (not is_latest and distinction_note)
        else ""
    )

    return f"""
    {latest_summary_html}
    <details class="sf-turn-sources">
        <summary>{html.escape(summary_text)}</summary>
        {historical_note_html}
        <div class="sf-source-list">
            {''.join(items_html)}
        </div>
    </details>
    """


def _normalize_nav_text(raw_text: Optional[str], max_len: int) -> str:
    """正規化導覽節點標題與預覽文字（壓縮換行與連續空白，超出長度以省略號截斷）"""
    compact = " ".join(str(raw_text or "").split())
    if not compact:
        return "（未填寫問題內容）"
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def extract_conversation_nav_items(conv_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """從單一有效對話抽取右側導覽節點清單（每個節點綁定穩定的 conversation_id 與 message_id）"""
    if not isinstance(conv_data, dict):
        return []

    conv_obj = conv_data.get("conversation") or {}
    if conv_obj.get("is_deleted") or conv_obj.get("status") == "deleted":
        return []

    conv_id = str(conv_obj.get("conversation_id") or "").strip()
    items: List[Dict[str, Any]] = []
    turn_index = 0
    for m in conv_data.get("messages") or []:
        if not isinstance(m, dict):
            continue
        if m.get("role") != "user" or m.get("is_deleted", False):
            continue
        u_mid = str(m.get("message_id") or "").strip()
        if not u_mid:
            continue
        turn_index += 1
        raw_content = str(m.get("content") or "")
        items.append({
            "conversation_id": conv_id,
            "message_id": u_mid,
            "anchor_id": f"sf-turn-{u_mid}",
            "turn_index": turn_index,
            "sequence_no": m.get("sequence_no"),
            "title": _normalize_nav_text(raw_content, max_len=32),
            "preview": _normalize_nav_text(raw_content, max_len=64),
            "created_at": _format_short_time(m.get("created_at")),
        })
    return items


def _render_conversation_navigator_html(conv_data: Optional[Dict[str, Any]]) -> str:
    """渲染目前對話的右側固定細線導覽（桌機）與不遮擋內容的觸控目錄（手機／窄螢幕）

    規則：
    - 新對話、無有效使用者問題或已軟刪除對話：回傳空字串，不顯示任何無效節點。
    - 每個節點嚴格綁定穩定的 message_id、anchor_id 與 conversation_id。
    - 已封存對話同樣提供導覽閱讀，但絕不影響既有唯讀限制。
    """
    items = extract_conversation_nav_items(conv_data)
    if not items:
        return ""

    conv_obj = (conv_data or {}).get("conversation") or {}
    conv_id = str(conv_obj.get("conversation_id") or "").strip()
    conv_id_esc = html.escape(conv_id, quote=True)
    is_archived = conv_obj.get("status") == "archived"
    archived_flag = "true" if is_archived else "false"
    count = len(items)

    desktop_nodes: List[str] = []
    mobile_items: List[str] = []
    for item in items:
        mid_esc = html.escape(item["message_id"], quote=True)
        anchor_esc = html.escape(item["anchor_id"], quote=True)
        idx = int(item["turn_index"])
        title_esc = html.escape(item["title"])
        title_attr = html.escape(f"Q{idx} · {item['preview']}", quote=True)
        aria_attr = html.escape(f"跳至問題 {idx}：{item['title']}", quote=True)

        desktop_nodes.append(
            f'<a href="#{anchor_esc}"'
            f' class="sf-conv-nav-node"'
            f' data-conv-nav-target="{anchor_esc}"'
            f' data-message-id="{mid_esc}"'
            f' data-conversation-id="{conv_id_esc}"'
            f' data-turn-index="{idx}"'
            f' title="{title_attr}"'
            f' aria-label="{aria_attr}">'
            f'<span class="sf-conv-nav-tick" aria-hidden="true"></span>'
            f'<span class="sf-conv-nav-tooltip" role="tooltip">'
            f'<span class="sf-conv-nav-tooltip-idx">Q{idx}</span>'
            f'<span class="sf-conv-nav-tooltip-text">{title_esc}</span>'
            f'</span>'
            f'</a>'
        )

        mobile_items.append(
            f'<a href="#{anchor_esc}"'
            f' class="sf-conv-nav-mobile-item"'
            f' data-conv-nav-target="{anchor_esc}"'
            f' data-message-id="{mid_esc}"'
            f' data-conversation-id="{conv_id_esc}"'
            f' data-turn-index="{idx}"'
            f' aria-label="{aria_attr}">'
            f'<span class="sf-conv-nav-mobile-idx">Q{idx}</span>'
            f'<span class="sf-conv-nav-mobile-text">{title_esc}</span>'
            f'</a>'
        )

    return (
        f'<div class="sf-conv-nav-root" data-conversation-id="{conv_id_esc}" data-node-count="{count}">'
        f'<details id="sf-conv-nav-mobile" class="sf-conv-nav-mobile"'
        f' data-conversation-id="{conv_id_esc}" data-node-count="{count}" data-is-archived="{archived_flag}">'
        f'<summary>'
        f'<span>問題導覽</span>'
        f'<span class="sf-conv-nav-mobile-count">共 {count} 題</span>'
        f'</summary>'
        f'<div class="sf-conv-nav-mobile-list">{"".join(mobile_items)}</div>'
        f'</details>'
        f'<nav id="sf-conv-nav" class="sf-conv-nav" aria-label="目前對話問題導覽"'
        f' data-conversation-id="{conv_id_esc}" data-node-count="{count}" data-is-archived="{archived_flag}">'
        f'<div class="sf-conv-nav-track">{"".join(desktop_nodes)}</div>'
        f'</nav>'
        f'</div>'
    )


CONVERSATION_NAVIGATOR_JS = """
() => {
    if (typeof window === "undefined" || typeof document === "undefined") {
        return;
    }

    const STATE_KEY = "__sfConvNavState";
    let state = window[STATE_KEY];
    if (!state) {
        state = {
            initialized: false,
            convId: null,
            navNode: null,
            messageIdsKey: "",
            activeMessageId: null,
            observer: null,
            mutationObserver: null,
            rafScheduled: false,
            scrollRaf: false,
            lockUntil: 0,
            highlightTimer: null,
        };
        window[STATE_KEY] = state;
    }

    function clearAllActive() {
        document.querySelectorAll(".sf-conv-nav-node.is-active, .sf-conv-nav-mobile-item.is-active").forEach((el) => {
            el.classList.remove("is-active");
            el.removeAttribute("aria-current");
        });
    }

    function setActive(convId, messageId) {
        if (!convId || !messageId) {
            clearAllActive();
            state.activeMessageId = null;
            return;
        }
        if (state.convId !== convId) {
            return;
        }
        state.activeMessageId = messageId;
        const navLinks = document.querySelectorAll("[data-conv-nav-target]");
        navLinks.forEach((el) => {
            const matches =
                el.getAttribute("data-conversation-id") === convId &&
                el.getAttribute("data-message-id") === messageId;
            if (matches) {
                el.classList.add("is-active");
                el.setAttribute("aria-current", "true");
            } else {
                el.classList.remove("is-active");
                el.removeAttribute("aria-current");
            }
        });
    }

    function getCurrentAnchors(convId) {
        const stream = document.getElementById("sf-conv-stream");
        if (!stream) return [];
        return Array.from(stream.querySelectorAll(".sf-turn-anchor")).filter(
            (el) => el.getAttribute("data-conversation-id") === convId
        );
    }

    function computeActiveFromViewport() {
        if (!state.convId) return;
        if (Date.now() < state.lockUntil) return;
        const anchors = getCurrentAnchors(state.convId);
        if (!anchors.length) {
            clearAllActive();
            state.activeMessageId = null;
            return;
        }

        const anchorLine = Math.min(180, Math.max(80, window.innerHeight * 0.24));
        let chosen = anchors[0];
        let bestDist = Infinity;

        for (const el of anchors) {
            const rect = el.getBoundingClientRect();
            if (rect.top <= anchorLine && rect.bottom >= 60) {
                chosen = el;
                bestDist = 0;
                break;
            }
            const dist = Math.abs(rect.top - anchorLine);
            if (dist < bestDist) {
                bestDist = dist;
                chosen = el;
            }
        }

        const mid = chosen ? chosen.getAttribute("data-message-id") : null;
        if (mid && mid !== state.activeMessageId) {
            setActive(state.convId, mid);
        }
    }

    function teardownObserver() {
        if (state.observer) {
            try {
                state.observer.disconnect();
            } catch (_) {}
            state.observer = null;
        }
    }

    function syncNavigator() {
        const nav = document.getElementById("sf-conv-nav");
        if (!nav) {
            teardownObserver();
            clearAllActive();
            state.convId = null;
            state.navNode = null;
            state.messageIdsKey = "";
            state.activeMessageId = null;
            state.lockUntil = 0;
            return;
        }

        const convId = nav.getAttribute("data-conversation-id") || "";
        const anchors = getCurrentAnchors(convId);
        const idsKey = anchors.map((el) => el.getAttribute("data-message-id") || "").join(",");
        const convChanged = convId !== state.convId;
        const nodesChanged = idsKey !== state.messageIdsKey;
        const domReplaced = nav !== state.navNode;

        if (convChanged) {
            // 切換對話時徹底清除上一個對話的選取狀態與捲動鎖定
            teardownObserver();
            clearAllActive();
            state.convId = convId;
            state.navNode = nav;
            state.messageIdsKey = idsKey;
            state.activeMessageId = null;
            state.lockUntil = 0;
        } else if (nodesChanged || domReplaced) {
            teardownObserver();
            state.navNode = nav;
            state.messageIdsKey = idsKey;
        }

        if ((convChanged || nodesChanged || domReplaced || !state.observer) && anchors.length > 0) {
            if (typeof IntersectionObserver !== "undefined") {
                state.observer = new IntersectionObserver(
                    () => {
                        computeActiveFromViewport();
                    },
                    {
                        root: null,
                        rootMargin: "-12% 0px -65% 0px",
                        threshold: [0, 0.15, 0.4],
                    }
                );
                anchors.forEach((el) => state.observer.observe(el));
            }
            if (!convChanged && domReplaced && state.activeMessageId) {
                setActive(state.convId, state.activeMessageId);
            } else {
                computeActiveFromViewport();
            }
        }
    }

    function scheduleSync() {
        if (state.rafScheduled) return;
        state.rafScheduled = true;
        window.requestAnimationFrame(() => {
            state.rafScheduled = false;
            syncNavigator();
        });
    }

    if (!state.initialized) {
        state.initialized = true;

        // 文件層級事件委派：即使 Gradio 重新渲染 DOM，點擊導覽節點依然穩定有效
        document.addEventListener("click", (event) => {
            const target = event.target && event.target.closest
                ? event.target.closest("[data-conv-nav-target]")
                : null;
            if (!target) return;

            const anchorId = target.getAttribute("data-conv-nav-target") || "";
            const navConvId = target.getAttribute("data-conversation-id") || "";
            const messageId = target.getAttribute("data-message-id") || "";
            if (!anchorId || !messageId) return;

            const sectionEl = document.getElementById(anchorId);
            if (!sectionEl) return;
            if (navConvId && sectionEl.getAttribute("data-conversation-id") !== navConvId) {
                return;
            }

            event.preventDefault();
            state.convId = navConvId || state.convId;
            state.lockUntil = Date.now() + 480;
            setActive(state.convId, messageId);

            sectionEl.scrollIntoView({ behavior: "smooth", block: "start" });

            document.querySelectorAll(".sf-turn-anchor.sf-turn-highlight").forEach((el) => {
                el.classList.remove("sf-turn-highlight");
            });
            sectionEl.classList.add("sf-turn-highlight");
            if (state.highlightTimer) {
                window.clearTimeout(state.highlightTimer);
            }
            state.highlightTimer = window.setTimeout(() => {
                sectionEl.classList.remove("sf-turn-highlight");
            }, 1200);

            const mobileDrawer = target.closest("#sf-conv-nav-mobile");
            if (mobileDrawer && mobileDrawer.hasAttribute("open")) {
                mobileDrawer.removeAttribute("open");
            }
        });

        window.addEventListener(
            "scroll",
            () => {
                if (state.scrollRaf) return;
                state.scrollRaf = true;
                window.requestAnimationFrame(() => {
                    state.scrollRaf = false;
                    computeActiveFromViewport();
                });
            },
            { passive: true }
        );

        if (typeof MutationObserver !== "undefined" && document.body) {
            state.mutationObserver = new MutationObserver(() => {
                scheduleSync();
            });
            state.mutationObserver.observe(document.body, {
                childList: true,
                subtree: true,
            });
        }

        window.__sfConvNavSync = syncNavigator;
    }

    syncNavigator();
}
"""


def _render_conversation_stream_html(
    conv_data: Optional[Dict[str, Any]],
    inline_notice_html: str = "",
) -> str:
    """依 sequence_no 渲染單一對話的所有問答輪次、各自獨立來源與右側對話導覽"""
    conv_obj = (conv_data or {}).get("conversation") or {}
    is_deleted_conv = bool(conv_obj.get("is_deleted") or conv_obj.get("status") == "deleted")
    nav_items = extract_conversation_nav_items(conv_data)

    if conv_data is None or is_deleted_conv or not nav_items:
        welcome_html = """
        <div class="sf-welcome-card">
            <h3>開始新的學習對話</h3>
            <p>
                直接輸入課程問題即可建立獨立學習對話；同一對話內的追問會保留最近 5 輪上下文，
                若需依特定科目或講義回答，可展開下方設定選取教材範圍。
            </p>
            <ul class="sf-welcome-hints">
                <li><strong>開始新主題</strong>：點擊上方「＋ 新增對話」可開啟互不干擾的獨立對話紀錄。</li>
                <li><strong>教材依據</strong>：未指定科目時將採一般學習模式；指定科目與教材後，每則回覆皆會標示實際引用的教材頁碼或段落。</li>
                <li><strong>AI 服務設定</strong>：預設使用平台 AI，必要時可展開設定區切換個人 AI 供應商（金鑰僅於當次請求傳遞，絕不儲存）。</li>
            </ul>
        </div>
        """
        return f'<div id="sf-conv-stream" class="sf-conv-stream" data-conversation-id="">{inline_notice_html}{welcome_html}</div>'

    messages = conv_data.get("messages") or []
    sources_by_msg = conv_data.get("sources_by_message") or {}
    requests_map = conv_data.get("requests") or {}
    conv_id = str(conv_obj.get("conversation_id") or "").strip()
    conv_id_esc = html.escape(conv_id, quote=True)
    is_archived = conv_obj.get("status") == "archived"

    asst_by_parent: Dict[str, Dict[str, Any]] = {}
    for m in messages:
        if m.get("role") == "assistant" and not m.get("is_deleted", False) and m.get("parent_message_id"):
            asst_by_parent[m["parent_message_id"]] = m

    turn_blocks: List[str] = []
    nav_html = _render_conversation_navigator_html(conv_data)
    if nav_html:
        turn_blocks.append(nav_html)
    if is_archived:
        turn_blocks.append(
            '<div class="sf-readonly-banner">'
            "此對話目前為「已封存（唯讀）」狀態，可瀏覽完整歷史問答與教材來源；如需繼續追問，請先還原此對話。"
            "</div>"
        )
    if inline_notice_html:
        turn_blocks.append(inline_notice_html)

    total_user_turns = len(nav_items)
    turn_index = 0
    for m in messages:
        if m.get("role") != "user" or m.get("is_deleted", False):
            continue
        u_mid = str(m.get("message_id") or "").strip()
        if not u_mid:
            continue
        turn_index += 1
        is_latest_turn = (turn_index == total_user_turns)
        u_raw = str(m.get("content") or "")
        u_short = _normalize_nav_text(u_raw, max_len=48)
        u_html = html.escape(u_raw).replace("\n", "<br>")
        u_time = render_local_time_html(m.get("created_at"), fmt="short")

        asst = asst_by_parent.get(u_mid)
        if asst is not None:
            a_mid = str(asst.get("message_id") or "")
            a_html = render_safe_markdown_html(str(asst.get("content") or ""))
            resp_status = str(asst.get("response_status") or "cloud_ai_success")
            status_label, status_cls = _STATUS_BADGES.get(
                resp_status, ("系統回覆", "sf-meta-tag-fallback")
            )
            asst_mode = str(asst.get("mode") or "hybrid_tutor")
            mode_label = _MODE_LABELS.get(asst_mode, "教材＋知識補充")

            prov = str(asst.get("provider") or "").strip()
            mdl = str(asst.get("model") or "").strip()
            model_tag = ""
            if asst.get("used_cloud_ai") and (prov or mdl):
                prov_disp = " / ".join(p for p in (prov, mdl) if p)
                model_tag = f'<span class="sf-meta-tag">{html.escape(prov_disp)}</span>'

            turn_sources_html = _render_turn_sources_html(
                sources_by_msg.get(a_mid, []),
                mode=asst_mode,
                response_status=resp_status,
                is_latest=is_latest_turn,
            )
            reply_block = f"""
            <div class="sf-turn-assistant">
                <div class="sf-turn-assistant-meta">
                    <span class="sf-meta-tag {status_cls}">{html.escape(status_label)}</span>
                    <span class="sf-meta-tag">{html.escape(mode_label)}</span>
                    {model_tag}
                </div>
                <div class="sf-turn-assistant-body sf-md-body">{a_html}</div>
                {turn_sources_html}
            </div>
            """
        else:
            req_id = m.get("request_id")
            req_state = requests_map.get(req_id) if req_id else None
            req_st = (req_state or {}).get("status")
            if req_st == "pending":
                err_note = "此提問前次執行中斷而尚未完成，可點擊下方「重試本次請求」沿用原提問安全續跑。"
            else:
                err_note = "此提問尚未成功取得回覆，可點擊下方「重試本次請求」沿用原請求重新執行。"
            reply_block = f"""
            <div class="sf-turn-assistant">
                <div class="sf-turn-error-box">{html.escape(err_note)}</div>
            </div>
            """

        u_mid_esc = html.escape(u_mid, quote=True)
        turn_blocks.append(
            f"""
            <section id="sf-turn-{u_mid_esc}"
                     class="sf-turn-anchor sf-turn-card"
                     data-conversation-id="{conv_id_esc}"
                     data-message-id="{u_mid_esc}"
                     data-turn-index="{turn_index}"
                     data-turn-title="{html.escape(u_short, quote=True)}">
                <div class="sf-turn-user">
                    <div class="sf-turn-user-meta">
                        <span>問題 #{turn_index}</span>
                        <span>{u_time}</span>
                    </div>
                    <div class="sf-turn-user-content">{u_html}</div>
                </div>
                {reply_block}
            </section>
            """
        )

    return f'<div id="sf-conv-stream" class="sf-conv-stream" data-conversation-id="{conv_id_esc}">{"".join(turn_blocks)}</div>'


class AIAssistantController:
    """AI 學習助教 UI 控制器（Phase 1E-1：封裝多對話狀態、防覆蓋守衛與後端呼叫，便於單元測試）"""

    def __init__(
        self,
        conversation_service: Optional[ConversationService] = None,
        material_service: Any = MaterialService,
        llm_client: Any = LLMClient,
        qa_service: Optional[Any] = None,
        workspace_service: Optional[Any] = None,
        taxonomy_service: Optional[Any] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        ai_session_store: Optional[Any] = None,
        base_data_dir: Optional[str] = None,
    ) -> None:
        self.conv_service: ConversationService = (
            conversation_service if conversation_service is not None else ConversationService()
        )
        self.workspace_service = workspace_service
        self.taxonomy_service = taxonomy_service
        self.ai_session_store = ai_session_store
        self._base_data_dir: Optional[str] = base_data_dir
        self.workspace_id: Optional[str] = (
            str(workspace_id).strip() if workspace_id is not None and str(workspace_id).strip() else None
        )
        self.global_only: bool = bool(global_only) and self.workspace_id is None
        if self.workspace_service is not None and hasattr(self.workspace_service, "attach_conversation_service"):
            self.workspace_service.attach_conversation_service(self.conv_service)
        if self.taxonomy_service is not None and hasattr(self.conv_service, "set_taxonomy_service"):
            self.conv_service.set_taxonomy_service(self.taxonomy_service)
        self.material_service = material_service
        self.llm_client = llm_client
        self.qa_service = qa_service
        self._scoped_services_lock = threading.RLock()
        self._scoped_conv_services: Dict[str, ConversationService] = {}
        self._scoped_service_bundles: Dict[str, Tuple[ConversationService, Any, Any]] = {}
        self._owner_retry_metadata: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {}
        self._owner_conv_material_prefs: Dict[str, Dict[str, Optional[str]]] = {}
        self.sessions = _SessionViewRegistry()
        # 僅於程序記憶體保存失敗請求之非敏感設定（絕不含 personal_key），供瀏覽器 F5 重整後還原完整原請求條件
        self._retry_meta_lock = threading.Lock()
        self._retry_metadata: Dict[Tuple[str, str], Dict[str, Any]] = {}
        # 記錄各對話最後選用之教材 ID（非敏感 UI 偏好），供切換歷史對話時同步還原並驗證教材是否仍存在
        self._conv_material_lock = threading.Lock()
        self._conv_material_prefs: Dict[str, Optional[str]] = {}

    def resolve_user_services(
        self,
        auth_identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> Tuple[ConversationService, Any, Any, str]:
        """依伺服器端 auth_identity 建立專屬 ConversationService / WorkspaceService / TaxonomyService 與 owner_id。

        嚴格隔離原則：
        - 絕不修改共享單例 self.conv_service / self.workspace_service / self.taxonomy_service。
        - 每個使用者或訪客擁有獨立的 conversations/、workspaces/ 與 taxonomy/ 儲存目錄。
        - 自動清理磁碟上已不存在之舊訪客目錄快取，避免刪除後的舊服務殘留於記憶體。
        """
        from src.data.user_storage_context import UserStorageContext
        from src.data.conversation_repository import JsonConversationRepository
        from src.data.workspace_repository import JsonWorkspaceRepository
        from src.data.workspace_service import WorkspaceService
        from src.data.taxonomy_repository import JsonTaxonomyRepository
        from src.data.taxonomy_service import TaxonomyService

        eff_base = base_data_dir if base_data_dir is not None else self._base_data_dir
        ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=eff_base)
        conv_dir = ctx.get_path("conversations", ensure_dir=True)
        ws_dir = ctx.get_path("workspaces", ensure_dir=True)
        tax_dir = ctx.get_path("taxonomy", ensure_dir=True)

        with self._scoped_services_lock:
            stale_keys = [k for k in self._scoped_service_bundles if not os.path.isdir(k)]
            for k in stale_keys:
                self._scoped_service_bundles.pop(k, None)
                self._scoped_conv_services.pop(k, None)

            bundle = self._scoped_service_bundles.get(ctx.root_dir)
            if bundle is None or not os.path.isdir(conv_dir):
                os.makedirs(conv_dir, exist_ok=True)
                os.makedirs(ws_dir, exist_ok=True)
                os.makedirs(tax_dir, exist_ok=True)
                repo = JsonConversationRepository(storage_dir=conv_dir)
                svc = ConversationService(repository=repo, qa_service=self.qa_service)
                user_ws_svc = WorkspaceService(
                    repository=JsonWorkspaceRepository(storage_dir=ws_dir),
                    conversation_service=svc,
                )
                user_tax_svc = TaxonomyService(
                    repository=JsonTaxonomyRepository(storage_dir=tax_dir),
                    workspace_validator=user_ws_svc.is_active_workspace,
                )
                if hasattr(svc, "set_taxonomy_service"):
                    svc.set_taxonomy_service(user_tax_svc)
                bundle = (svc, user_ws_svc, user_tax_svc)
                self._scoped_service_bundles[ctx.root_dir] = bundle
                self._scoped_conv_services[ctx.root_dir] = svc
            svc, user_ws_svc, user_tax_svc = bundle
        return svc, user_ws_svc, user_tax_svc, ctx.effective_owner_id

    def resolve_user_conversation_service(
        self,
        auth_identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> Tuple[ConversationService, str]:
        """依伺服器端 auth_identity 建立專屬 ConversationService 與 effective_owner_id。"""
        svc, _, _, owner_id = self.resolve_user_services(
            auth_identity, base_data_dir=base_data_dir
        )
        return svc, owner_id

    def bind_for_identity(
        self,
        auth_identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> "AIAssistantController":
        """建立單次請求專屬的 Controller 複本（絕不覆寫共享單例狀態，避免多使用者／多訪客併發污染）。"""
        eff_base = base_data_dir if base_data_dir is not None else self._base_data_dir
        svc, user_ws_svc, user_tax_svc, owner_id = self.resolve_user_services(
            auth_identity, base_data_dir=eff_base
        )
        scoped = AIAssistantController(
            conversation_service=svc,
            material_service=self.material_service,
            llm_client=self.llm_client,
            qa_service=self.qa_service,
            workspace_service=user_ws_svc,
            taxonomy_service=user_tax_svc,
            workspace_id=self.workspace_id,
            global_only=self.global_only,
            ai_session_store=self.ai_session_store,
            base_data_dir=eff_base,
        )
        # 共享以隨機分頁 session_id 為鍵之視圖世代守衛，以維持單分頁防過期覆蓋；
        # 重試中繼資料與對話教材偏好則嚴格依 owner_id 隔離。
        scoped.sessions = self.sessions
        with self._scoped_services_lock:
            scoped._retry_metadata = self._owner_retry_metadata.setdefault(owner_id, {})
            scoped._conv_material_prefs = self._owner_conv_material_prefs.setdefault(owner_id, {})
        scoped._retry_meta_lock = self._retry_meta_lock
        scoped._conv_material_lock = self._conv_material_lock
        return scoped

    @staticmethod
    def _build_failed_retry_payload(
        *,
        conversation_id: str,
        request_id: str,
        question: str,
        is_new_question: bool,
        mode: str,
        subject: str,
        material_id: Optional[str],
        ai_source: str,
        provider: Optional[str],
        model: Optional[str],
    ) -> Dict[str, Any]:
        """嚴格白名單建構失敗重試非敏感條件（絕不包含 personal_key）"""
        src_clean = "personal" if ai_source == "personal" else "platform"
        return {
            "conversation_id": str(conversation_id).strip(),
            "request_id": str(request_id).strip(),
            "question": str(question).strip(),
            "is_new_question": bool(is_new_question),
            "mode": str(mode or "hybrid_tutor").strip(),
            "subject": str(subject or "").strip(),
            "material_id": str(material_id).strip() if material_id else None,
            "ai_source": src_clean,
            "provider": None if src_clean == "platform" else (str(provider or "openai").strip().lower() or "openai"),
            "model": None if src_clean == "platform" else (str(model).strip() if model else None),
        }

    def _remember_retry_metadata(self, payload: Dict[str, Any]) -> None:
        key = (payload["conversation_id"], payload["request_id"])
        with self._retry_meta_lock:
            if len(self._retry_metadata) >= 512:
                oldest = next(iter(self._retry_metadata))
                del self._retry_metadata[oldest]
            self._retry_metadata[key] = dict(payload)

    def _lookup_retry_metadata(self, conversation_id: str, request_id: str) -> Optional[Dict[str, Any]]:
        with self._retry_meta_lock:
            found = self._retry_metadata.get((conversation_id, request_id))
            return dict(found) if found is not None else None

    def _forget_retry_metadata(self, conversation_id: str, request_id: str) -> None:
        with self._retry_meta_lock:
            self._retry_metadata.pop((conversation_id, request_id), None)

    def _forget_retry_metadata_for_conversation(self, conversation_id: str) -> int:
        """清除指定對話於程序記憶體中的所有重試中繼資料（封存、還原、軟刪除時呼叫）"""
        clean_cid = str(conversation_id or "").strip()
        if not clean_cid:
            return 0
        with self._retry_meta_lock:
            stale_keys = [k for k in self._retry_metadata if k[0] == clean_cid]
            for k in stale_keys:
                del self._retry_metadata[k]
            return len(stale_keys)

    def _remember_conv_material(self, conversation_id: str, material_id: Optional[str]) -> None:
        clean_cid = str(conversation_id or "").strip()
        if not clean_cid:
            return
        clean_mid = str(material_id or "").strip() or None
        with self._conv_material_lock:
            if len(self._conv_material_prefs) >= 512 and clean_cid not in self._conv_material_prefs:
                oldest = next(iter(self._conv_material_prefs))
                del self._conv_material_prefs[oldest]
            self._conv_material_prefs[clean_cid] = clean_mid

    def _lookup_conv_material(self, conversation_id: str) -> Optional[str]:
        clean_cid = str(conversation_id or "").strip()
        if not clean_cid:
            return None
        with self._conv_material_lock:
            return self._conv_material_prefs.get(clean_cid)

    def _forget_conv_material(self, conversation_id: str) -> None:
        clean_cid = str(conversation_id or "").strip()
        if not clean_cid:
            return
        with self._conv_material_lock:
            self._conv_material_prefs.pop(clean_cid, None)

    def get_subject_choices(self) -> List[str]:
        subjects = self.material_service.get_all_subjects()
        return list(subjects) if subjects else []

    def get_subject_dropdown_choices(self) -> List[Tuple[str, str]]:
        """建立科目下拉選單選項（首位固定提供「不指定科目（通用學習）」，不預設強綁第一個科目）"""
        choices: List[Tuple[str, str]] = [(SUBJECT_UNSPECIFIED_LABEL, SUBJECT_UNSPECIFIED_VALUE)]
        for s in self.get_subject_choices():
            clean = str(s or "").strip()
            if clean:
                choices.append((clean, clean))
        return choices

    def get_history_subject_choices(self) -> List[Tuple[str, str]]:
        """彙整教材科目與既有對話科目，提供歷史列表依科目篩選"""
        seen: List[str] = []
        for s in self.get_subject_choices():
            clean = str(s or "").strip()
            if clean and clean not in seen:
                seen.append(clean)
        for status in ("active", "archived"):
            page = self.conv_service.query_conversation_history(
                status=status,
                limit=200,
                offset=0,
                workspace_id=self.workspace_id,
                global_only=self.global_only,
            )
            for item in page.get("items") or []:
                cls_info = item.get("classification") or {}
                subj = str(cls_info.get("subject") or item.get("subject_hint") or "").strip()
                if subj and subj not in seen:
                    seen.append(subj)
        return [("全部科目", "__ALL__")] + [(s, s) for s in seen]

    @staticmethod
    def _normalize_history_state(history_state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        raw = history_state if isinstance(history_state, dict) else {}
        status = "archived" if raw.get("status") == "archived" else "active"
        subj = str(raw.get("subject") or "__ALL__").strip() or "__ALL__"
        raw_limit = raw.get("visible_limit", HISTORY_PAGE_SIZE)
        try:
            limit_int = int(raw_limit)
        except (TypeError, ValueError):
            limit_int = HISTORY_PAGE_SIZE
        if limit_int < HISTORY_PAGE_SIZE:
            limit_int = HISTORY_PAGE_SIZE
        return {
            "status": status,
            "subject": subj,
            "visible_limit": limit_int,
        }

    def _query_history_panel(
        self,
        history_state: Optional[Dict[str, Any]],
        selected_cid: Optional[str] = None,
    ):
        """採 cumulative window（offset=0, limit=visible_limit）查詢歷史列表，避免重複與排序漂移"""
        norm_state = self._normalize_history_state(history_state)
        status = norm_state["status"]
        subj_filter = norm_state["subject"]
        visible_limit = norm_state["visible_limit"]

        subj_choices = self.get_history_subject_choices()
        valid_subj_vals = {val for _, val in subj_choices}
        if subj_filter != "__ALL__" and subj_filter not in valid_subj_vals:
            subj_filter = "__ALL__"
            norm_state["subject"] = "__ALL__"

        page = self.conv_service.query_conversation_history(
            status=status,
            subject=None if subj_filter == "__ALL__" else subj_filter,
            limit=visible_limit,
            offset=0,
            workspace_id=self.workspace_id,
            global_only=self.global_only,
        )
        items = page.get("items") or []
        total = int(page.get("total") or 0)
        has_more = bool(page.get("has_more", False))
        choices = _format_history_choices(items)
        valid_cids = {cid for _, cid in choices}

        sel_clean = str(selected_cid or "").strip() or None
        resolved_sel = sel_clean if (sel_clean and sel_clean in valid_cids) else None

        meta_html = _render_history_meta_html(status, total, len(items))
        radio_upd = gr.update(choices=choices, value=resolved_sel)
        load_more_upd = gr.update(
            visible=has_more,
            value=f"載入更多（已顯示 {len(items)} / {total} 筆）",
        )
        subj_upd = gr.update(choices=subj_choices, value=subj_filter)
        return norm_state, meta_html, radio_upd, load_more_upd, subj_upd

    def handle_refresh_history(
        self,
        session_id: Optional[str],
        history_state: Optional[Dict[str, Any]],
        selected_cid: Optional[str] = None,
    ):
        """重新整理歷史對話列表：保留篩選條件與仍有效的選取項目；無效選取安全清空"""
        self.sessions.ensure_session(session_id)
        return self._query_history_panel(history_state, selected_cid=selected_cid)

    def handle_history_filter_change(
        self,
        session_id: Optional[str],
        history_status: Optional[str],
        history_subject: Optional[str],
        selected_cid: Optional[str] = None,
    ):
        """切換「進行中／已封存」或科目篩選，重設 visible_limit 為每頁 10 筆"""
        self.sessions.ensure_session(session_id)
        next_state = {
            "status": "archived" if history_status == "archived" else "active",
            "subject": str(history_subject or "__ALL__").strip() or "__ALL__",
            "visible_limit": HISTORY_PAGE_SIZE,
        }
        return self._query_history_panel(next_state, selected_cid=selected_cid)

    def handle_history_load_more(
        self,
        session_id: Optional[str],
        history_state: Optional[Dict[str, Any]],
        selected_cid: Optional[str] = None,
    ):
        """累加式載入更多（visible_limit += 10，從 offset=0 重查確保零重複、無排序漂移）"""
        self.sessions.ensure_session(session_id)
        norm_state = self._normalize_history_state(history_state)
        norm_state["visible_limit"] += HISTORY_PAGE_SIZE
        return self._query_history_panel(norm_state, selected_cid=selected_cid)

    def get_material_choices(self, subject: Optional[str]) -> List[Tuple[str, str]]:
        clean_subj = _normalize_subject_value(subject)
        if not clean_subj:
            return [("不指定科目（不限定教材）", "__ALL__")]
        mats = self.material_service.get_materials_by_subject(clean_subj)
        if not mats:
            return [("該科目尚無已上傳教材", "__ALL__")]
        choices: List[Tuple[str, str]] = [("全部教材", "__ALL__")]
        for m in mats:
            label = m.get("title") or m.get("original_filename") or "未命名教材"
            mid = m.get("material_id", "")
            if mid:
                choices.append((f"{label} ({str(m.get('file_type', '')).upper()})", mid))
        return choices

    def resolve_subject_and_material_updates(
        self,
        subject: Optional[str],
        preferred_material_id: Optional[str] = None,
    ):
        """安全解析科目與教材下拉選單狀態

        - 未指定科目時：科目固定為 SUBJECT_UNSPECIFIED_VALUE，教材為不限定（絕不偷套第一個科目）。
        - 指定科目但目前無教材時：保留該科目選項，教材安全歸位為 "__ALL__"，絕不套用他科教材。
        - 指定教材若已刪除或不屬於目前科目：安全退回 "__ALL__"，絕不誤選其他教材。
        """
        clean_subj = _normalize_subject_value(subject)
        subj_choices = self.get_subject_dropdown_choices()
        valid_subj_vals = {val for _, val in subj_choices}

        if clean_subj:
            if clean_subj not in valid_subj_vals:
                subj_choices.append((f"{clean_subj}（目前無教材）", clean_subj))
            resolved_subj_val = clean_subj
        else:
            resolved_subj_val = SUBJECT_UNSPECIFIED_VALUE

        mat_choices = self.get_material_choices(clean_subj)
        valid_mat_ids = {val for _, val in mat_choices}
        pref_mid = str(preferred_material_id or "").strip()
        if clean_subj and pref_mid and pref_mid != "__ALL__" and pref_mid in valid_mat_ids:
            resolved_mat_val = pref_mid
        else:
            resolved_mat_val = "__ALL__"

        return (
            gr.update(choices=subj_choices, value=resolved_subj_val),
            gr.update(choices=mat_choices, value=resolved_mat_val),
        )

    def handle_sync_settings_for_conversation(
        self,
        active_conv_id: Optional[str],
    ):
        """依目前 active_conv_id 同步科目與教材選單，確保切換歷史對話或開新對話時設定不互相污染"""
        cid = str(active_conv_id or "").strip()
        if not cid:
            return self.resolve_subject_and_material_updates(None, None)

        conv_data = self.conv_service.get_conversation(cid)
        if conv_data is None:
            return self.resolve_subject_and_material_updates(None, None)

        conv_subj = self._extract_conversation_subject(conv_data)
        pref_mid = self._lookup_conv_material(cid) if conv_subj else None
        subj_upd, mat_upd = self.resolve_subject_and_material_updates(conv_subj, pref_mid)
        # 若原紀錄教材已刪除或失效，清理過期偏好避免下次重複嘗試
        if pref_mid and mat_upd.get("value") != pref_mid:
            self._remember_conv_material(cid, None)
        return subj_upd, mat_upd

    @staticmethod
    def _extract_conversation_subject(conv_data: Dict[str, Any]) -> str:
        for c in conv_data.get("classifications") or []:
            if c.get("target_type") == "conversation" and str(c.get("subject") or "").strip():
                return str(c["subject"]).strip()
        return str((conv_data.get("conversation") or {}).get("subject_hint") or "").strip()

    def _extract_recoverable_retry(
        self, conv_data: Optional[Dict[str, Any]]
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        """由磁碟資料與程序內非敏感中繼資料推導最近一筆可安全重試的未完成請求（絕不含金鑰）

        回傳：(recoverable_payload, has_unrecoverable_unfinished)
        - 若原請求之非敏感條件（含 ai_source/provider/model/material_id）存在於程序記憶體，安全還原全部條件。
        - 若伺服器已重啟導致無法確認原請求是 platform 或 personal AI，回傳 (None, True)，避免誤降級。
        """
        if not conv_data:
            return None, False
        conv = conv_data.get("conversation") or {}
        if conv.get("status") != "active":
            return None, False

        cid = str(conv.get("conversation_id") or "").strip()
        messages = conv_data.get("messages") or []
        msg_by_id = {m["message_id"]: m for m in messages if not m.get("is_deleted", False)}
        asst_parents = {
            m.get("parent_message_id")
            for m in messages
            if m.get("role") == "assistant" and not m.get("is_deleted", False)
        }
        requests_map = conv_data.get("requests") or {}

        candidates: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
        for _, req in requests_map.items():
            if not isinstance(req, dict):
                continue
            if req.get("status") not in ("failed", "pending"):
                continue
            u_mid = req.get("user_message_id")
            u_msg = msg_by_id.get(u_mid)
            if u_msg is None or u_msg.get("role") != "user":
                continue
            if u_mid in asst_parents:
                continue
            candidates.append((int(u_msg.get("sequence_no") or 0), req, u_msg))

        if not candidates:
            return None, False

        candidates.sort(key=lambda x: x[0])
        _, latest_req, latest_u = candidates[-1]
        rid = str(latest_req.get("request_id") or "").strip()
        cached = self._lookup_retry_metadata(cid, rid)
        if cached is None:
            # 伺服器重啟後磁碟未保存原請求 ai_source / provider / model / material_id，不猜測以免誤降級
            return None, True

        # 以磁碟權威提問文字對齊並透過白名單重建（確保絕無敏感欄位）
        payload = self._build_failed_retry_payload(
            conversation_id=cid,
            request_id=rid,
            question=latest_u["content"],
            is_new_question=bool(cached.get("is_new_question", len(messages) == 1)),
            mode=cached.get("mode") or latest_u.get("mode") or conv.get("default_mode") or "hybrid_tutor",
            subject=cached.get("subject", ""),
            material_id=cached.get("material_id"),
            ai_source=cached.get("ai_source", "platform"),
            provider=cached.get("provider"),
            model=cached.get("model"),
        )
        return payload, False

    def handle_subject_change(self, selected_subject: Optional[str]):
        choices = self.get_material_choices(selected_subject)
        return gr.update(choices=choices, value="__ALL__")

    def handle_ai_source_change(self, selected_source: Optional[str]):
        return gr.update(visible=(selected_source == "personal")), ""

    def handle_provider_change(self, selected_provider: Optional[str]):
        prov_cls = self.llm_client.get_provider(selected_provider or "openai")
        return gr.update(choices=prov_cls.AVAILABLE_MODELS, value=prov_cls.DEFAULT_MODEL), ""

    def handle_test_connection(
        self,
        selected_provider: Optional[str],
        selected_model: Optional[str],
        personal_key: Optional[str],
    ) -> str:
        res = self.llm_client.test_connection(
            provider=selected_provider or "openai",
            api_key=personal_key,
            model=selected_model,
            ai_source="personal",
        )
        if res.get("ok"):
            return _render_notice_html(
                f"{res['provider']} ({res['model']}) 連線測試成功。", level="ok"
            )
        return _render_notice_html(str(res.get("message") or "連線失敗"), level="warn")

    @staticmethod
    def handle_clear_personal_key():
        return "", _render_notice_html("已清除個人 API Key。", level="info")

    @staticmethod
    def handle_apply_sample_prompt(sample_index: int):
        """點選歡迎畫面範例問題：僅將問題文字填入輸入框供修改，絕不自動送出"""
        if 0 <= sample_index < len(WELCOME_SAMPLE_PROMPTS):
            return gr.update(value=WELCOME_SAMPLE_PROMPTS[sample_index][1])
        return gr.skip()

    def handle_sync_welcome_prompts(self, active_conv_id: Optional[str]):
        """有對話訊息時隱藏歡迎範例問題，回到空歡迎畫面時顯示"""
        cid = str(active_conv_id or "").strip()
        if not cid:
            return gr.update(visible=True)
        conv_data = self.conv_service.get_conversation(cid)
        has_turns = bool(extract_conversation_nav_items(conv_data))
        return gr.update(visible=not has_turns)

    def build_ai_service_status_html(
        self,
        ai_source: Optional[str] = "platform",
        provider: Optional[str] = "openai",
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        selected_subject: Optional[str] = SUBJECT_UNSPECIFIED_VALUE,
        selected_mode: Optional[str] = "hybrid_tutor",
        active_conv_id: Optional[str] = None,
        ai_session_id: Optional[str] = None,
    ) -> str:
        """依目前實際設定與最近回覆狀態產出精簡 AI 服務狀態列（嚴格不虛構連線成功、不輸出 API Key）"""
        use_shared_personal_hint = ""
        if self.ai_session_store is not None and not (
            ai_source == "personal" and bool((personal_key or "").strip())
        ):
            st = self.ai_session_store.get_public_status(ai_session_id)
            src_clean = "personal" if st.get("ai_source") == "personal" else "platform"
            provider = st.get("provider") or provider
            model = st.get("model") or model
            has_shared_key = bool(st.get("has_personal_key"))
            use_shared_personal_hint = str(st.get("personal_key_hint") or "")
        else:
            src_clean = "personal" if ai_source == "personal" else "platform"
            has_shared_key = bool((personal_key or "").strip())
        mode_clean = (selected_mode or "hybrid_tutor").strip()
        mode_label = _MODE_LABELS.get(mode_clean, "教材＋知識補充")
        subj_clean = _normalize_subject_value(selected_subject)
        subj_disp = subj_clean if subj_clean else "不指定科目"

        pills: List[str] = []
        status_code = "platform_ready"

        if src_clean == "platform":
            pills.append('<span class="sf-status-pill sf-status-pill-ready">平台 AI</span>')
            try:
                rt = self.llm_client.resolve_runtime_config(ai_source="platform")
            except ValueError as exc:
                status_code = "platform_config_invalid"
                safe_msg = LLMClient.sanitize_error_message(
                    exc, default_message="平台 AI 環境設定無效", max_len=160
                )
                pills.append(
                    f'<span class="sf-status-pill sf-status-pill-warn">平台設定無效（{html.escape(safe_msg)}，提問將改用本地備援）</span>'
                )
            except Exception as exc:
                status_code = "platform_config_invalid"
                safe_msg = LLMClient.sanitize_error_message(
                    exc, default_message="平台 AI 狀態檢查異常", max_len=160
                )
                pills.append(
                    f'<span class="sf-status-pill sf-status-pill-warn">平台設定異常（{html.escape(safe_msg)}，提問將改用本地備援）</span>'
                )
            else:
                default_prov = str(rt.get("provider") or "gemini")
                plat_model = str(rt.get("model") or "").strip()
                is_cfg = bool(rt.get("has_key"))
                prov_disp = _PROVIDER_DISPLAY_LABELS.get(default_prov, default_prov)
                prov_model_disp = f"{prov_disp} / {plat_model}" if plat_model else prov_disp
                if is_cfg:
                    status_code = "platform_configured"
                    pills.append(
                        f'<span class="sf-status-pill sf-status-pill-muted">環境設定已就緒（{html.escape(prov_model_disp)}）</span>'
                    )
                else:
                    status_code = "platform_unconfigured"
                    pills.append(
                        f'<span class="sf-status-pill sf-status-pill-warn">尚未完成必要設定（未偵測到平台 {html.escape(prov_disp)} 金鑰，提問將改用本地備援）</span>'
                    )
        else:
            prov_key = str(provider or "openai").strip().lower()
            prov_disp = _PROVIDER_DISPLAY_LABELS.get(prov_key, prov_key)
            mdl_clean = str(model or "").strip()
            model_suffix = f" / {mdl_clean}" if mdl_clean else ""
            has_key = has_shared_key
            pills.append(
                f'<span class="sf-status-pill sf-status-pill-ready">個人 AI（{html.escape(prov_disp + model_suffix)}）</span>'
            )
            if has_key:
                status_code = "personal_key_provided"
                if self.ai_session_store is not None and use_shared_personal_hint:
                    pills.append(
                        f'<span class="sf-status-pill sf-status-pill-muted">共用設定 {html.escape(use_shared_personal_hint)}（僅存於本次工作階段記憶體）</span>'
                    )
                else:
                    pills.append(
                        '<span class="sf-status-pill sf-status-pill-muted">已填入當次金鑰（未測試連線，送出時驗證）</span>'
                    )
            else:
                status_code = "personal_unconfigured"
                if self.ai_session_store is not None:
                    pills.append(
                        '<span class="sf-status-pill sf-status-pill-warn">尚未完成必要設定（請至左側「個人設定」填入個人 API Key 或切回平台 AI）</span>'
                    )
                else:
                    pills.append(
                        '<span class="sf-status-pill sf-status-pill-warn">尚未完成必要設定（請展開下方設定輸入個人 API Key）</span>'
                    )

        # 僅於目前對話確實有最近一則 assistant 回覆時，如實反映該則是否為本地備援或雲端 AI
        latest_reply_code = ""
        cid = str(active_conv_id or "").strip()
        if cid:
            conv_data = self.conv_service.get_conversation(cid)
            if conv_data:
                asst_msgs = [
                    m for m in (conv_data.get("messages") or [])
                    if m.get("role") == "assistant" and not m.get("is_deleted", False)
                ]
                if asst_msgs:
                    latest_asst = asst_msgs[-1]
                    r_status = str(latest_asst.get("response_status") or "")
                    used_cloud = bool(latest_asst.get("used_cloud_ai", False))
                    if r_status in _LOCAL_FALLBACK_STATUSES or (not used_cloud and r_status != "no_evidence"):
                        latest_reply_code = "local_fallback"
                        pills.append(
                            '<span class="sf-status-pill sf-status-pill-warn">目前使用本地備援回答</span>'
                        )
                    elif r_status == "cloud_ai_success" and used_cloud:
                        latest_reply_code = "cloud_ai"
                        pills.append(
                            '<span class="sf-status-pill sf-status-pill-ready">最近回覆：雲端 AI 回答</span>'
                        )
                    elif r_status == "no_evidence":
                        latest_reply_code = "no_evidence"
                        pills.append(
                            '<span class="sf-status-pill sf-status-pill-muted">最近回覆：教材無足夠依據</span>'
                        )

        pills.append(f'<span class="sf-status-pill">模式：{html.escape(mode_label)}</span>')
        pills.append(f'<span class="sf-status-pill">科目：{html.escape(subj_disp)}</span>')

        return (
            f'<div class="sf-ai-status-bar"'
            f' data-ai-source="{src_clean}"'
            f' data-status-code="{status_code}"'
            f' data-latest-reply="{latest_reply_code}">'
            f'{"".join(pills)}'
            f'</div>'
        )

    def handle_sync_ai_status(
        self,
        ai_source: Optional[str],
        provider: Optional[str],
        model: Optional[str],
        personal_key: Optional[str],
        selected_subject: Optional[str],
        selected_mode: Optional[str],
        active_conv_id: Optional[str],
        ai_session_id: Optional[str] = None,
    ) -> str:
        """同步更新介面上的 AI 服務狀態列"""
        return self.build_ai_service_status_html(
            ai_source=ai_source,
            provider=provider,
            model=model,
            personal_key=personal_key,
            selected_subject=selected_subject,
            selected_mode=selected_mode,
            active_conv_id=active_conv_id,
            ai_session_id=ai_session_id,
        )

    def handle_nav_enter(
        self,
        selected_page: Optional[str],
        current_subject: Optional[str],
        current_material: Optional[str],
        page_name: str = "AI 學習助教",
    ):
        """切入 AI 學習助教頁面時同步最新科目與教材選單（保留「不指定科目」選擇，不強制套用第一個科目）"""
        if selected_page != page_name:
            return gr.skip(), gr.skip()
        clean_subj = _normalize_subject_value(current_subject)
        return self.resolve_subject_and_material_updates(clean_subj, current_material)

    def handle_page_load(self, session_id: Optional[str]):
        """頁面載入／重新整理時由 ConversationService 恢復最近一筆有效 active 對話

        回傳順序（13 個輸出）：
        (session_id, active_conv_id, draft_conv_id, draft_req_id, failed_req,
         header_html, stream_html, bg_notice_html, retry_row, retry_msg_html,
         submit_btn, subject_dropdown, material_dropdown)
        """
        sid = self.sessions.ensure_session(session_id)

        page = self.conv_service.query_conversation_history(
            status="active",
            limit=1,
            offset=0,
            workspace_id=self.workspace_id,
            global_only=self.global_only,
        )
        latest_item = page["items"][0] if page.get("items") else None
        conv_data = (
            self.conv_service.get_conversation(latest_item["conversation_id"])
            if latest_item
            else None
        )

        if conv_data is not None:
            cid = conv_data["conversation"]["conversation_id"]
            self.sessions.advance(sid, cid)
            recoverable, has_unrecoverable = self._extract_recoverable_retry(conv_data)
            conv_subj = self._extract_conversation_subject(conv_data)
            pref_mid = self._lookup_conv_material(cid) if conv_subj else None
            subj_upd, mat_upd = self.resolve_subject_and_material_updates(conv_subj, pref_mid)

            bg_notice = ""
            if recoverable is not None:
                retry_row_upd = gr.update(visible=True)
                if recoverable.get("ai_source") == "personal":
                    prov_label = recoverable.get("provider") or "個人 AI"
                    retry_msg = _render_notice_html(
                        f"偵測到前次尚未完成的個人 AI（{prov_label}）請求；基於安全原則重整後不保存 API Key，請重新輸入個人 API Key 後再點擊「重試本次請求」。",
                        level="warn",
                    )
                else:
                    retry_msg = _render_notice_html(
                        "偵測到前次尚未完成的提問請求，可點擊「重試本次請求」沿用原請求重新執行。",
                        level="warn",
                    )
            else:
                retry_row_upd = gr.update(visible=False)
                retry_msg = ""
                if has_unrecoverable:
                    bg_notice = _render_notice_html(
                        "偵測到前次系統重啟前尚未完成的請求；因無法安全確認原請求的 AI 服務來源與設定，為避免誤降級，請確認設定後重新提問。",
                        level="warn",
                    )

            return (
                sid,
                cid,
                None,
                None,
                recoverable,
                _render_header_html(conv_data),
                _render_conversation_stream_html(conv_data),
                bg_notice,
                retry_row_upd,
                retry_msg,
                gr.update(value="送出追問"),
                subj_upd,
                mat_upd,
            )

        # 無有效歷史對話 → 乾淨歡迎態並預生成草稿 ID；科目預設為「不指定科目」（絕不偷套第一個科目）
        self.sessions.advance(sid, None)
        draft_cid = new_uuid()
        draft_rid = new_uuid()
        subj_upd, mat_upd = self.resolve_subject_and_material_updates(None, None)

        return (
            sid,
            None,
            draft_cid,
            draft_rid,
            None,
            _render_header_html(None),
            _render_conversation_stream_html(None),
            "",
            gr.update(visible=False),
            "",
            gr.update(value="送出新問題"),
            subj_upd,
            mat_upd,
        )

    def handle_start_new_conversation(self, session_id: Optional[str]):
        """點擊「＋ 提出新問題（開新對話）」：遞增 view_epoch，清空畫面並預生成新對話與請求 ID

        回傳順序（11 個輸出）：
        (session_id, active_conv_id, draft_conv_id, draft_req_id, failed_req,
         header_html, stream_html, bg_notice_html, retry_row, retry_msg_html,
         question_input, submit_btn)
        """
        sid = self.sessions.ensure_session(session_id)
        self.sessions.advance(sid, None)
        draft_cid = new_uuid()
        draft_rid = new_uuid()

        return (
            sid,
            None,
            draft_cid,
            draft_rid,
            None,
            _render_header_html(None),
            _render_conversation_stream_html(None),
            "",
            gr.update(visible=False),
            "",
            gr.update(value="", interactive=True, placeholder=_DEFAULT_QUESTION_PLACEHOLDER),
            gr.update(value="送出新問題", interactive=True),
        )

    def handle_load_conversation(self, session_id: Optional[str], conversation_id: Optional[str]):
        """切換載入指定對話（遞增 view_epoch 阻擋舊對話背景請求覆蓋畫面；封存對話自動進入唯讀模式）"""
        sid = self.sessions.ensure_session(session_id)
        clean_cid = str(conversation_id or "").strip()
        if not clean_cid:
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
            )

        conv_data = self.conv_service.get_conversation(clean_cid)
        if conv_data is None:
            return (
                sid,
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                _render_notice_html("找不到指定的對話，或該對話已被軟刪除。", level="warn"),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
            )

        cid = conv_data["conversation"]["conversation_id"]
        is_archived = conv_data["conversation"].get("status") == "archived"
        self.sessions.advance(sid, cid)

        if is_archived:
            # 封存對話唯讀模式：可瀏覽完整訊息與教材來源，停用提問與重試
            return (
                sid,
                cid,
                None,
                None,
                None,
                _render_header_html(conv_data),
                _render_conversation_stream_html(conv_data),
                _render_notice_html(
                    "此對話已封存（唯讀），請先還原後再繼續追問。",
                    level="warn",
                ),
                gr.update(visible=False),
                "",
                gr.update(value="", interactive=False, placeholder=_ARCHIVED_QUESTION_PLACEHOLDER),
                gr.update(value="已封存（請先還原）", interactive=False),
            )

        recoverable, has_unrecoverable = self._extract_recoverable_retry(conv_data)
        retry_row_upd = gr.update(visible=(recoverable is not None))
        bg_notice = ""
        if recoverable is not None:
            if recoverable.get("ai_source") == "personal":
                prov_label = recoverable.get("provider") or "個人 AI"
                retry_msg = _render_notice_html(
                    f"此對話包含尚未完成的個人 AI（{prov_label}）請求，請確認已輸入個人 API Key 後再點擊「重試本次請求」。",
                    level="warn",
                )
            else:
                retry_msg = _render_notice_html(
                    "此對話包含尚未完成的請求，可點擊「重試本次請求」沿用原請求重新執行。",
                    level="warn",
                )
        else:
            retry_msg = ""
            if has_unrecoverable:
                bg_notice = _render_notice_html(
                    "此對話包含系統重啟前尚未完成的請求，因無法確認原 AI 服務來源，請重新確認設定後發起提問。",
                    level="warn",
                )

        return (
            sid,
            cid,
            None,
            None,
            recoverable,
            _render_header_html(conv_data),
            _render_conversation_stream_html(conv_data),
            bg_notice,
            retry_row_upd,
            retry_msg,
            gr.update(value="", interactive=True, placeholder=_DEFAULT_QUESTION_PLACEHOLDER),
            gr.update(value="送出追問", interactive=True),
        )

    def handle_select_conversation(
        self,
        session_id: Optional[str],
        selected_cid: Optional[str],
        history_state: Optional[Dict[str, Any]],
    ):
        """使用者點擊歷史對話清單項目時切換對話，並於目標已失效時安全刷新與清空無效選取"""
        sid = self.sessions.ensure_session(session_id)
        clean_cid = str(selected_cid or "").strip()
        if not clean_cid:
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(),
            )

        existing = self.conv_service.get_conversation(clean_cid)
        if existing is None:
            norm_state, meta_html, radio_upd, load_more_upd, subj_upd = self._query_history_panel(
                history_state, selected_cid=None
            )
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(),
                _render_notice_html("選取的對話已不存在或已被移除，已重新整理歷史清單。", level="warn"),
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                norm_state, meta_html, radio_upd, load_more_upd, subj_upd,
            )

        view_tuple = self.handle_load_conversation(sid, clean_cid)
        return view_tuple + (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())

    def handle_submit(
        self,
        session_id: Optional[str],
        active_conv_id: Optional[str],
        draft_conv_id: Optional[str],
        draft_req_id: Optional[str],
        selected_subject: Optional[str],
        selected_material: Optional[str],
        selected_mode: Optional[str],
        selected_source: Optional[str],
        selected_provider: Optional[str],
        selected_model: Optional[str],
        personal_key: Optional[str],
        question: Optional[str],
        ai_session_id: Optional[str] = None,
        enable_web_search: bool = False,
    ):
        """送出新問題（ask_new_question）或延續追問（ask_followup），並以 view_epoch 防止過期回寫

        回傳順序（12 個輸出）：
        (session_id, active_conv_id, draft_conv_id, draft_req_id, failed_req,
         header_html, stream_html, bg_notice_html, retry_row, retry_msg_html,
         question_input, submit_btn)
        """
        sid = self.sessions.ensure_session(session_id)
        _, captured_epoch = self.sessions.capture(sid)

        clean_q = (question or "").strip()
        mode_clean = (selected_mode or "hybrid_tutor").strip()
        if self.ai_session_store is not None:
            resolved_ai = self.ai_session_store.resolve_call_params(
                ai_session_id,
                explicit_ai_source=selected_source,
                explicit_provider=selected_provider,
                explicit_model=selected_model,
                explicit_personal_key=personal_key,
            )
            src_clean = resolved_ai["ai_source"]
            prov_clean = resolved_ai["provider"]
            effective_model = resolved_ai["model"]
            effective_personal_key = resolved_ai["personal_key"]
        else:
            src_clean = "personal" if selected_source == "personal" else "platform"
            # 平台模式由後端依平台環境變數決定供應商與模型，不得帶入個人 AI 下拉框殘留值或個人金鑰
            prov_clean = None if src_clean == "platform" else ((selected_provider or "openai").strip().lower() or "openai")
            effective_model = None if src_clean == "platform" else (selected_model or None)
            effective_personal_key = personal_key if src_clean == "personal" else None
        subj_clean = _normalize_subject_value(selected_subject)
        # 未指定科目時一律清空 material_id，嚴格防止殘留他科教材 ID 滲入檢索
        if not subj_clean:
            mat_id = None
        else:
            mat_id = None if (not selected_material or selected_material == "__ALL__") else str(selected_material).strip() or None

        if not clean_q:
            return (
                sid,
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                _render_notice_html("請輸入有效的問題內容。", level="warn"),
                gr.skip(),
                gr.skip(),
                question or "",
                gr.skip(),
            )

        if mode_clean == "material_only" and not subj_clean and not active_conv_id:
            return (
                sid,
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                _render_notice_html(
                    "「教材優先」模式需先選擇科目；若尚無教材，可切換至「自由學習」模式。",
                    level="warn",
                ),
                gr.skip(),
                gr.skip(),
                question or "",
                gr.skip(),
            )

        is_new = not bool((active_conv_id or "").strip())
        if not is_new:
            # 防止直接呼叫 handle_submit() 繞過封存唯讀 UI 限制
            existing_target = self.conv_service.get_conversation(str(active_conv_id).strip())
            if existing_target is not None and existing_target["conversation"].get("status") == "archived":
                return (
                    sid,
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    None,
                    _render_header_html(existing_target),
                    _render_conversation_stream_html(existing_target),
                    _render_notice_html(
                        "此對話已封存（唯讀），請先還原後再繼續追問。",
                        level="warn",
                    ),
                    gr.update(visible=False),
                    "",
                    gr.update(value="", interactive=False, placeholder=_ARCHIVED_QUESTION_PLACEHOLDER),
                    gr.update(value="已封存（請先還原）", interactive=False),
                )

        try:
            if is_new:
                target_cid = (draft_conv_id or "").strip() or new_uuid()
                target_rid = (draft_req_id or "").strip() or new_uuid()
                res = self.conv_service.ask_new_question(
                    question=clean_q,
                    subject=subj_clean,
                    material_id=mat_id,
                    mode=mode_clean,
                    ai_source=src_clean,
                    provider=prov_clean,
                    model=effective_model,
                    personal_key=effective_personal_key,
                    enable_web_search=bool(enable_web_search),
                    conversation_id=target_cid,
                    request_id=target_rid,
                    qa_service=self.qa_service,
                    workspace_id=self.workspace_id,
                )
                result_cid = res["conversation"]["conversation_id"]
            else:
                target_cid = str(active_conv_id).strip()
                target_rid = new_uuid()
                res = self.conv_service.ask_followup(
                    conversation_id=target_cid,
                    question=clean_q,
                    subject=subj_clean or None,
                    material_id=mat_id,
                    mode=mode_clean,
                    ai_source=src_clean,
                    provider=prov_clean,
                    model=effective_model,
                    personal_key=effective_personal_key,
                    enable_web_search=bool(enable_web_search),
                    request_id=target_rid,
                    qa_service=self.qa_service,
                    workspace_id=self.workspace_id,
                )
                result_cid = target_cid
        except ConversationServiceError as exc:
            if not self.sessions.confirm_if_current(sid, captured_epoch):
                return (
                    sid,
                    gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                    gr.skip(), gr.skip(), "",
                    gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                )
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(),
                _render_notice_html(str(exc), level="warn"),
                gr.skip(), gr.skip(), question or "", gr.skip(),
            )

        # 若本次請求失敗（且對話仍為進行中、非因刪除中止），即刻登記非敏感重試條件（即使使用者切頁或重整亦能安全還原）
        aborted_reason = res.get("aborted_reason")
        res_conv_status = str((res.get("conversation") or {}).get("status") or "")
        built_failed_payload: Optional[Dict[str, Any]] = None
        if (
            res.get("status") == "failed"
            and aborted_reason not in ("conversation_deleted", "user_message_deleted")
            and res_conv_status != "archived"
        ):
            built_failed_payload = self._build_failed_retry_payload(
                conversation_id=result_cid,
                request_id=res["request_id"],
                question=clean_q,
                is_new_question=is_new,
                mode=mode_clean,
                subject=subj_clean,
                material_id=mat_id,
                ai_source=src_clean,
                provider=prov_clean,
                model=effective_model,
            )
            self._remember_retry_metadata(built_failed_payload)
        elif res.get("status") == "completed":
            self._forget_retry_metadata(result_cid, res["request_id"])

        # 記錄此對話使用之教材範圍（若無指定科目則不綁定任何教材）
        if res_conv_status != "archived" and aborted_reason not in ("conversation_deleted", "user_message_deleted"):
            self._remember_conv_material(result_cid, mat_id if subj_clean else None)

        # 長請求完成後檢查 view_epoch：若使用者已切換或開新對話，絕不覆蓋目前畫面
        still_current = self.sessions.confirm_if_current(
            sid,
            captured_epoch,
            new_active_conv_id=result_cid,
            update_active=True,
        )
        if not still_current:
            conv_title = str((res.get("conversation") or {}).get("title") or "先前對話")
            status_word = "已完成並儲存" if res.get("status") == "completed" else "執行未完成，已記錄於該對話"
            return (
                sid,
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                _render_notice_html(f"背景對話「{conv_title}」{status_word}。", level="info"),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
            )

        loaded_conv = self.conv_service.get_conversation(result_cid)
        if res.get("status") == "completed":
            return (
                sid,
                result_cid,
                None,
                None,
                None,
                _render_header_html(loaded_conv),
                _render_conversation_stream_html(loaded_conv),
                "",
                gr.update(visible=False),
                "",
                "",
                gr.update(value="送出追問"),
            )

        # 請求失敗：僅保存非敏感重試條件（嚴格不含 personal_key），保留相同 request_id 供重試
        if built_failed_payload is None:
            failed_payload = None
            retry_row_upd = gr.update(visible=False)
            retry_msg = ""
            bg_notice = _render_notice_html(str(res.get("error") or "本次請求已中止。"), level="warn")
        else:
            failed_payload = built_failed_payload
            retry_row_upd = gr.update(visible=True)
            retry_msg = _render_notice_html(
                str(res.get("error") or ConversationService.GENERIC_AI_ERROR_MESSAGE),
                level="warn",
            )
            bg_notice = ""

        next_active = result_cid if loaded_conv is not None else None
        next_btn_label = "送出追問" if next_active is not None else "送出新問題"
        return (
            sid,
            next_active,
            None,
            None,
            failed_payload,
            _render_header_html(loaded_conv),
            _render_conversation_stream_html(loaded_conv),
            bg_notice,
            retry_row_upd,
            retry_msg,
            "",
            gr.update(value=next_btn_label),
        )

    def handle_retry(
        self,
        session_id: Optional[str],
        failed_req: Optional[Dict[str, Any]],
        selected_subject: Optional[str],
        selected_material: Optional[str],
        selected_mode: Optional[str],
        selected_source: Optional[str],
        selected_provider: Optional[str],
        selected_model: Optional[str],
        personal_key: Optional[str],
        ai_session_id: Optional[str] = None,
    ):
        """安全重試失敗或中斷的請求（必須沿用原 conversation_id 與 request_id，絕不假造新 request_id）"""
        sid = self.sessions.ensure_session(session_id)
        _, captured_epoch = self.sessions.capture(sid)

        if not isinstance(failed_req, dict):
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), None,
                gr.skip(), gr.skip(),
                _render_notice_html("找不到可安全重試的原請求紀錄，請重新輸入問題送出。", level="warn"),
                gr.update(visible=False), "", gr.skip(), gr.skip(),
            )

        cid = str(failed_req.get("conversation_id") or "").strip()
        rid = str(failed_req.get("request_id") or "").strip()
        orig_q = str(failed_req.get("question") or "").strip()
        if not cid or not rid or not orig_q:
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), None,
                gr.skip(), gr.skip(),
                _render_notice_html("原請求重試條件不完整，無法安全重試，請重新發起提問。", level="warn"),
                gr.update(visible=False), "", gr.skip(), gr.skip(),
            )

        # 驗證原對話必須為 active（封存對話嚴格禁止重試）且原請求於磁碟尚未完成
        target_conv_data = self.conv_service.get_conversation(cid)
        if target_conv_data is None:
            self._forget_retry_metadata(cid, rid)
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), None,
                gr.skip(), gr.skip(),
                _render_notice_html(
                    "對應對話已不存在或已軟刪除，無法沿用原請求重試。",
                    level="warn",
                ),
                gr.update(visible=False), "", gr.skip(), gr.skip(),
            )
        if target_conv_data["conversation"].get("status") == "archived":
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), None,
                _render_header_html(target_conv_data),
                _render_conversation_stream_html(target_conv_data),
                _render_notice_html(
                    "此對話已封存（唯讀），無法重試舊請求；請先還原對話。",
                    level="warn",
                ),
                gr.update(visible=False),
                "",
                gr.update(value="", interactive=False, placeholder=_ARCHIVED_QUESTION_PLACEHOLDER),
                gr.update(value="已封存（請先還原）", interactive=False),
            )

        persisted_req = self.conv_service.get_request_state(cid, rid)
        if persisted_req is None or persisted_req.get("status") not in ("failed", "pending"):
            self._forget_retry_metadata(cid, rid)
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), None,
                gr.skip(), gr.skip(),
                _render_notice_html(
                    "原請求已完成或對應對話已無法存取，無法沿用原請求重試。",
                    level="warn",
                ),
                gr.update(visible=False), "", gr.skip(), gr.skip(),
            )

        # 嚴格沿用原請求儲存之非敏感條件，絕不因使用者事後切換下拉選單而悄悄竄改原請求設定
        orig_ai_source = str(failed_req.get("ai_source") or "").strip().lower()
        if orig_ai_source not in ("platform", "personal"):
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), None,
                gr.skip(), gr.skip(),
                _render_notice_html(
                    "無法安全確認原請求的 AI 服務來源，已阻止重試以避免誤降級；請重新確認設定後提問。",
                    level="warn",
                ),
                gr.update(visible=False), "", gr.skip(), gr.skip(),
            )

        orig_mode = str(failed_req.get("mode") or "hybrid_tutor").strip()
        orig_subject = str(failed_req.get("subject") or "").strip()
        orig_material_id = failed_req.get("material_id")

        if orig_ai_source == "personal":
            clean_personal_key = (personal_key or "").strip()
            expected_prov = str(failed_req.get("provider") or "openai").strip().lower()
            if not clean_personal_key and self.ai_session_store is not None:
                shared_ai = self.ai_session_store.resolve_call_params(ai_session_id)
                if (
                    shared_ai.get("ai_source") == "personal"
                    and str(shared_ai.get("provider") or "").strip().lower() == expected_prov
                    and shared_ai.get("personal_key")
                ):
                    clean_personal_key = str(shared_ai["personal_key"]).strip()
            if not clean_personal_key:
                # 個人 AI 重試若未重新輸入金鑰：直接阻止重試、不降級、不建立新 request_id，並保留重試條件
                prov_label = str(failed_req.get("provider") or "個人 AI").strip()
                warn_html = _render_notice_html(
                    f"原請求使用個人 AI（{prov_label}），請先重新輸入個人 API Key 後再重試；系統不會自動降級為平台 AI 或本地教材檢索。",
                    level="warn",
                )
                return (
                    sid,
                    gr.skip(), gr.skip(), gr.skip(), failed_req,
                    gr.skip(), gr.skip(),
                    warn_html,
                    gr.update(visible=True), warn_html, gr.skip(), gr.skip(),
                )
            retry_provider = expected_prov
            retry_model = failed_req.get("model")
            retry_key: Optional[str] = clean_personal_key
        else:
            # 平台 AI 重試：絕不受個人 AI 下拉選單的 provider / model 或 personal_key 影響
            retry_provider = "gemini"
            retry_model = None
            retry_key = None

        try:
            if failed_req.get("is_new_question"):
                res = self.conv_service.ask_new_question(
                    question=orig_q,
                    subject=orig_subject,
                    material_id=orig_material_id,
                    mode=orig_mode,
                    ai_source=orig_ai_source,
                    provider=retry_provider,
                    model=retry_model,
                    personal_key=retry_key,
                    conversation_id=cid,
                    request_id=rid,
                    qa_service=self.qa_service,
                )
            else:
                res = self.conv_service.ask_followup(
                    conversation_id=cid,
                    question=orig_q,
                    subject=orig_subject or None,
                    material_id=orig_material_id,
                    mode=orig_mode,
                    ai_source=orig_ai_source,
                    provider=retry_provider,
                    model=retry_model,
                    personal_key=retry_key,
                    request_id=rid,
                    qa_service=self.qa_service,
                )
        except ConversationServiceError as exc:
            if not self.sessions.confirm_if_current(sid, captured_epoch):
                return (
                    sid,
                    gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                    gr.skip(), gr.skip(), "",
                    gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                )
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), None,
                gr.skip(), gr.skip(),
                _render_notice_html(str(exc), level="warn"),
                gr.update(visible=False), "", gr.skip(), gr.skip(),
            )

        if res.get("status") == "completed":
            self._forget_retry_metadata(cid, rid)
        elif res.get("aborted_reason") in ("conversation_deleted", "user_message_deleted"):
            self._forget_retry_metadata(cid, rid)

        still_current = self.sessions.confirm_if_current(
            sid,
            captured_epoch,
            new_active_conv_id=cid,
            update_active=True,
        )
        if not still_current:
            conv_title = str((res.get("conversation") or {}).get("title") or "先前對話")
            return (
                sid,
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(),
                _render_notice_html(f"背景對話「{conv_title}」的重試已完成處理。", level="info"),
                gr.skip(), gr.skip(), gr.skip(), gr.skip(),
            )

        loaded_conv = self.conv_service.get_conversation(cid)
        if res.get("status") == "completed":
            return (
                sid,
                cid,
                None,
                None,
                None,
                _render_header_html(loaded_conv),
                _render_conversation_stream_html(loaded_conv),
                _render_notice_html("已沿用原請求完成重試。", level="ok"),
                gr.update(visible=False),
                "",
                gr.skip(),
                gr.update(value="送出追問"),
            )

        # 重試依然失敗：保留相同非敏感重試條件（仍不含 personal_key）
        retry_still_valid = res.get("aborted_reason") not in ("conversation_deleted", "user_message_deleted")
        return (
            sid,
            cid if loaded_conv is not None else None,
            None,
            None,
            failed_req if retry_still_valid else None,
            _render_header_html(loaded_conv),
            _render_conversation_stream_html(loaded_conv),
            "",
            gr.update(visible=retry_still_valid),
            _render_notice_html(
                str(res.get("error") or ConversationService.GENERIC_AI_ERROR_MESSAGE),
                level="warn",
            ) if retry_still_valid else "",
            gr.skip(),
            gr.update(value="送出追問" if loaded_conv is not None else "送出新問題"),
        )

    # ==================== Phase 1E-2 Step 2：封存、還原與兩步確認軟刪除 ====================

    def handle_sync_action_bar(
        self,
        active_conv_id: Optional[str],
        pending_delete_conv_id: Optional[str] = None,
    ):
        """依目前查看的 active_conv_id 狀態同步頁首操作按鈕與刪除確認列

        回傳順序（6 個輸出）：
        (archive_btn, restore_btn, delete_btn, delete_confirm_row, delete_confirm_html, pending_delete_conv_id)
        """
        cid = str(active_conv_id or "").strip()
        if not cid:
            return (
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                None,
            )

        conv_data = self.conv_service.get_conversation(cid)
        if conv_data is None:
            return (
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                None,
            )

        status = conv_data["conversation"].get("status")
        is_archived = status == "archived"
        keep_confirm = bool(
            pending_delete_conv_id and str(pending_delete_conv_id).strip() == cid
        )
        if keep_confirm:
            confirm_row_upd = gr.skip()
            confirm_html_upd = gr.skip()
            next_pending = cid
        else:
            confirm_row_upd = gr.update(visible=False)
            confirm_html_upd = ""
            next_pending = None

        return (
            gr.update(visible=not is_archived),
            gr.update(visible=is_archived),
            gr.update(visible=True),
            confirm_row_upd,
            confirm_html_upd,
            next_pending,
        )

    def _switch_to_latest_active_or_welcome(
        self,
        session_id: str,
        notice_html: str = "",
    ):
        """封存或刪除目前對話後，安全切換至最近一筆其他 active 對話；若無則回到乾淨的新對話歡迎畫面"""
        page = self.conv_service.query_conversation_history(
            status="active",
            limit=1,
            offset=0,
            workspace_id=self.workspace_id,
            global_only=self.global_only,
        )
        next_item = page["items"][0] if page.get("items") else None
        if next_item is not None:
            next_cid = next_item["conversation_id"]
            view_list = list(self.handle_load_conversation(session_id, next_cid))
        else:
            view_list = list(self.handle_start_new_conversation(session_id))

        if notice_html:
            existing_notice = str(view_list[7] or "").strip()
            view_list[7] = (
                f"{notice_html}{existing_notice}"
                if existing_notice and existing_notice != notice_html
                else notice_html
            )
        return tuple(view_list)

    def handle_archive_conversation(
        self,
        session_id: Optional[str],
        active_conv_id: Optional[str],
        history_state: Optional[Dict[str, Any]],
    ):
        """封存目前正在查看的 active 對話，清理重試中繼資料、安全切換畫面並同步歷史列表

        回傳：view_outputs (12) + history_outputs (5) + action_bar_outputs (6) = 23 個輸出
        """
        sid = self.sessions.ensure_session(session_id)
        cid = str(active_conv_id or "").strip()
        if not cid:
            return (
                (sid,) + (gr.skip(),) * 6
                + (_render_notice_html("目前沒有可封存的進行中對話。", level="warn"),)
                + (gr.skip(),) * 4
                + (gr.skip(),) * 5
                + self.handle_sync_action_bar(None, None)
            )

        conv_data = self.conv_service.get_conversation(cid)
        if conv_data is None:
            self._forget_retry_metadata_for_conversation(cid)
            view_tuple = self._switch_to_latest_active_or_welcome(
                sid,
                notice_html=_render_notice_html("找不到目前對話，或該對話已被移除，已自動切換畫面。", level="warn"),
            )
            next_active_cid = view_tuple[1]
            hist_tuple = self._query_history_panel(history_state, selected_cid=next_active_cid)
            action_tuple = self.handle_sync_action_bar(next_active_cid, None)
            return view_tuple + hist_tuple + action_tuple

        if conv_data["conversation"].get("status") != "active":
            return (
                (sid,) + (gr.skip(),) * 6
                + (_render_notice_html("此對話目前已為封存狀態。", level="info"),)
                + (gr.skip(),) * 4
                + (gr.skip(),) * 5
                + self.handle_sync_action_bar(cid, None)
            )

        title = str(conv_data["conversation"].get("title") or "未命名對話")
        self.conv_service.archive_conversation(cid)
        self._forget_retry_metadata_for_conversation(cid)

        notice = _render_notice_html(
            f"已封存對話「{title}」，可至「歷史對話紀錄 → 已封存」檢視或還原。",
            level="info",
        )
        view_tuple = self._switch_to_latest_active_or_welcome(sid, notice_html=notice)
        next_active_cid = view_tuple[1]
        hist_tuple = self._query_history_panel(history_state, selected_cid=next_active_cid)
        action_tuple = self.handle_sync_action_bar(next_active_cid, None)
        return view_tuple + hist_tuple + action_tuple

    def handle_restore_conversation(
        self,
        session_id: Optional[str],
        active_conv_id: Optional[str],
        history_state: Optional[Dict[str, Any]],
    ):
        """還原目前正在查看的已封存對話為 active，恢復輸入功能並同步歷史列表（絕不恢復已失效之個人 AI 重試資訊）"""
        sid = self.sessions.ensure_session(session_id)
        cid = str(active_conv_id or "").strip()
        if not cid:
            return (
                (sid,) + (gr.skip(),) * 6
                + (_render_notice_html("目前沒有可還原的已封存對話。", level="warn"),)
                + (gr.skip(),) * 4
                + (gr.skip(),) * 5
                + self.handle_sync_action_bar(None, None)
            )

        conv_data = self.conv_service.get_conversation(cid)
        if conv_data is None:
            self._forget_retry_metadata_for_conversation(cid)
            view_tuple = self._switch_to_latest_active_or_welcome(
                sid,
                notice_html=_render_notice_html("找不到目前對話，或該對話已被移除，已自動切換畫面。", level="warn"),
            )
            next_active_cid = view_tuple[1]
            hist_tuple = self._query_history_panel(history_state, selected_cid=next_active_cid)
            action_tuple = self.handle_sync_action_bar(next_active_cid, None)
            return view_tuple + hist_tuple + action_tuple

        if conv_data["conversation"].get("status") != "archived":
            return (
                (sid,) + (gr.skip(),) * 6
                + (_render_notice_html("此對話目前為進行中狀態，無需還原。", level="info"),)
                + (gr.skip(),) * 4
                + (gr.skip(),) * 5
                + self.handle_sync_action_bar(cid, None)
            )

        title = str(conv_data["conversation"].get("title") or "未命名對話")
        # 還原前先清理該對話可能殘留的舊重試中繼資料，確保絕不誤恢復失效的個人 AI 重試資訊
        self._forget_retry_metadata_for_conversation(cid)
        self.conv_service.restore_conversation(cid)

        view_list = list(self.handle_load_conversation(sid, cid))
        notice = _render_notice_html(f"已還原對話「{title}」，現在可繼續追問。", level="ok")
        existing_notice = str(view_list[7] or "").strip()
        view_list[7] = f"{notice}{existing_notice}" if existing_notice else notice
        view_tuple = tuple(view_list)

        hist_tuple = self._query_history_panel(history_state, selected_cid=cid)
        action_tuple = self.handle_sync_action_bar(cid, None)
        return view_tuple + hist_tuple + action_tuple

    def handle_request_delete(
        self,
        session_id: Optional[str],
        active_conv_id: Optional[str],
    ):
        """兩步軟刪除第一步：顯示確認區域與目標對話標題，絕不立即修改後端資料

        回傳：(session_id, pending_delete_conv_id, delete_confirm_row, delete_confirm_html, bg_notice_html)
        """
        sid = self.sessions.ensure_session(session_id)
        cid = str(active_conv_id or "").strip()
        if not cid:
            return (
                sid,
                None,
                gr.update(visible=False),
                "",
                _render_notice_html("目前沒有可刪除的對話。", level="warn"),
            )

        conv_data = self.conv_service.get_conversation(cid)
        if conv_data is None:
            return (
                sid,
                None,
                gr.update(visible=False),
                "",
                _render_notice_html("找不到目前對話，或該對話已被移除。", level="warn"),
            )

        title = html.escape(str(conv_data["conversation"].get("title") or "未命名對話"))
        confirm_html = (
            f'<div class="sf-delete-confirm-bar">'
            f"<strong>確認刪除對話「{title}」？</strong>"
            f"（將採軟刪除機制，確認後會從進行中與已封存歷史列表移除，且無法再載入。）"
            f"</div>"
        )
        return sid, cid, gr.update(visible=True), confirm_html, ""

    def handle_cancel_delete(self, session_id: Optional[str]):
        """取消刪除：不修改任何後端資料，清除待刪除狀態並收起確認區域"""
        sid = self.sessions.ensure_session(session_id)
        return sid, None, gr.update(visible=False), ""

    def handle_confirm_delete(
        self,
        session_id: Optional[str],
        pending_delete_conv_id: Optional[str],
        active_conv_id: Optional[str],
        history_state: Optional[Dict[str, Any]],
    ):
        """兩步軟刪除第二步：驗證目標一致後執行軟刪除、清理重試中繼資料、安全切換畫面並刷新歷史列表

        回傳：view_outputs (12) + history_outputs (5) + action_bar_outputs (6) = 23 個輸出
        """
        sid = self.sessions.ensure_session(session_id)
        target_cid = str(pending_delete_conv_id or "").strip()
        current_cid = str(active_conv_id or "").strip()

        if not target_cid:
            return (
                (sid,) + (gr.skip(),) * 6
                + (_render_notice_html("請先點擊「刪除」並確認目標對話。", level="warn"),)
                + (gr.skip(),) * 4
                + (gr.skip(),) * 5
                + self.handle_sync_action_bar(current_cid or None, None)
            )

        if target_cid != current_cid:
            return (
                (sid,) + (gr.skip(),) * 6
                + (_render_notice_html("目前檢視的對話已變更，已自動取消先前的刪除確認。", level="info"),)
                + (gr.skip(),) * 4
                + (gr.skip(),) * 5
                + self.handle_sync_action_bar(current_cid or None, None)
            )

        conv_data = self.conv_service.get_conversation(target_cid)
        if conv_data is None:
            self._forget_retry_metadata_for_conversation(target_cid)
            view_tuple = self._switch_to_latest_active_or_welcome(
                sid,
                notice_html=_render_notice_html("該對話已不存在，已更新目前畫面與歷史列表。", level="info"),
            )
            next_active_cid = view_tuple[1]
            hist_tuple = self._query_history_panel(history_state, selected_cid=next_active_cid)
            action_tuple = self.handle_sync_action_bar(next_active_cid, None)
            return view_tuple + hist_tuple + action_tuple

        title = str(conv_data["conversation"].get("title") or "未命名對話")
        self.conv_service.soft_delete_conversation(target_cid)
        self._forget_retry_metadata_for_conversation(target_cid)
        self._forget_conv_material(target_cid)

        notice = _render_notice_html(f"已刪除對話「{title}」。", level="info")
        view_tuple = self._switch_to_latest_active_or_welcome(sid, notice_html=notice)
        next_active_cid = view_tuple[1]
        hist_tuple = self._query_history_panel(history_state, selected_cid=next_active_cid)
        action_tuple = self.handle_sync_action_bar(next_active_cid, None)
        return view_tuple + hist_tuple + action_tuple


def _resolve_ai_tab_key(evt: Any) -> Optional[str]:
    """由 gr.Tabs.select 的 SelectData 解析 AI 學習助教子分頁鍵值（qa / notes / review）。"""
    idx = getattr(evt, "index", None)
    if idx == 0:
        return "qa"
    if idx == 1:
        return "notes"
    if idx == 2:
        return "review"
    val = str(getattr(evt, "value", "") or "")
    if "筆記" in val or "重點整理" in val:
        return "notes"
    if "章節複習" in val:
        return "review"
    if "問答" in val or "對話" in val:
        return "qa"
    return None


def _dispatch_ai_tab_select(
    evt: Any,
    active_tab: Optional[str],
    cur_notes_tok: Optional[int],
    cur_review_tok: Optional[int],
    refresh_qa_fn: Callable[[], Tuple[Any, Any, Any]],
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """
    AI 學習助教子分頁切換守衛與分派器：
    - 若觸發分頁與目前啟用分頁相同（例如重複觸發），直接回傳 gr.skip() 避免重複刷新。
    - 切至 notes / review 時僅更新 active_ai_tab_state 並遞增該分頁 token 按需載入。
    - 切回 qa 時立即刷新科目、教材與 AI 狀態列，不顯示過期資料。
    """
    target_tab = _resolve_ai_tab_key(evt)
    cur_tab = active_tab or "qa"
    if target_tab is None or target_tab == cur_tab:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if target_tab == "notes":
        return "notes", gr.skip(), gr.skip(), gr.skip(), (cur_notes_tok or 0) + 1, gr.skip()
    if target_tab == "review":
        return "review", gr.skip(), gr.skip(), gr.skip(), gr.skip(), (cur_review_tok or 0) + 1
    subj_upd, mat_upd, status_html = refresh_qa_fn()
    return "qa", subj_upd, mat_upd, status_html, gr.skip(), gr.skip()


def render_ai_assistant_page(
    app_blocks: Optional[gr.Blocks] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_name: str = "AI 學習助教",
    controller: Optional[AIAssistantController] = None,
    study_note_controller: Optional[Any] = None,
    chapter_review_controller: Optional[Any] = None,
    page_enter_token: Optional[gr.State] = None,
    ai_session_id_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
):
    """渲染 AI 學習助教頁面（Phase 1E-4B + Stage 1B + Stage 2B：三分頁區隔「AI 智能問答與對話」、「教材重點整理與筆記」與「個人化章節複習」）"""
    from src.ui.pages.study_notes_panel import StudyNotesUIController, render_study_notes_panel
    from src.ui.pages.chapter_review_panel import ChapterReviewUIController, render_chapter_review_panel

    ctrl = controller if controller is not None else AIAssistantController()
    notes_ctrl = (
        study_note_controller
        if study_note_controller is not None
        else StudyNotesUIController(
            workspace_service=ctrl.workspace_service,
            taxonomy_service=ctrl.taxonomy_service,
            ai_session_store=ctrl.ai_session_store,
        )
    )
    review_ctrl = (
        chapter_review_controller
        if chapter_review_controller is not None
        else ChapterReviewUIController(
            workspace_service=ctrl.workspace_service,
            taxonomy_service=ctrl.taxonomy_service,
            ai_session_store=ctrl.ai_session_store,
        )
    )
    use_central_ai_settings = ctrl.ai_session_store is not None
    default_subject = SUBJECT_UNSPECIFIED_VALUE
    # 建構期一律使用安全空白初始選項，絕不讀取全域 data/local/conversations/ 或全域教材
    initial_subject_choices = [(SUBJECT_UNSPECIFIED_LABEL, SUBJECT_UNSPECIFIED_VALUE)]
    initial_materials = [("不指定科目（不限定教材）", "__ALL__")]
    initial_history_subjects = [("全部科目", "__ALL__")]
    initial_ai_status_html = ctrl.build_ai_service_status_html(
        ai_source="platform",
        provider="openai",
        model=None,
        personal_key="",
        selected_subject=default_subject,
        selected_mode="hybrid_tutor",
        active_conv_id=None,
    )

    with gr.Column(visible=False, elem_classes=["page-container", "sf-ai-assistant-page"]) as page_container:
        local_ai_sid_state = ai_session_id_state if ai_session_id_state is not None else gr.State(value="")
        local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(None)
        # 記錄 AI 學習助教當前啟用的子分頁，切入頁面時僅刷新實際顯示中的那 1 個分頁（Scheme B）
        active_ai_tab_state = gr.State(value="qa")
        notes_tab_token = gr.State(value=0)
        review_tab_token = gr.State(value=0)
        with gr.Tabs(elem_classes=["sf-ai-assistant-tabs"]) as ai_tabs:
            with gr.Tab("AI 智能問答與對話", id="qa") as tab_qa:
                # 輕量前端視圖 State（絕不保存 personal_key 或完整對話內容）
                session_id_state = gr.State("")
                active_conv_id_state = gr.State(None)
                draft_conv_id_state = gr.State(None)
                draft_req_id_state = gr.State(None)
                failed_req_state = gr.State(None)
                pending_delete_conv_id_state = gr.State(None)
                history_state = gr.State({
                    "status": "active",
                    "subject": "__ALL__",
                    "visible_limit": HISTORY_PAGE_SIZE,
                })

                # 頂部對話狀態列與目前對話操作（單一「新增對話」入口；封存／還原／刪除僅作用於目前查看的對話）
                with gr.Row(equal_height=True, elem_classes=["sf-conv-actions-row"]):
                    with gr.Column(scale=4):
                        conv_header_html = gr.HTML(value=_render_header_html(None))
                    with gr.Column(scale=2, min_width=260):
                        new_conv_btn = gr.Button(
                            "＋ 新增對話",
                            variant="secondary",
                            elem_classes=["sf-new-conv-btn"],
                        )
                        with gr.Row(elem_classes=["sf-conv-actions-row"]):
                            archive_btn = gr.Button("封存", variant="secondary", visible=False, scale=1)
                            restore_btn = gr.Button("還原", variant="primary", visible=False, scale=1)
                            delete_btn = gr.Button("刪除", variant="stop", visible=False, scale=1)

                # 兩步軟刪除確認區域（預設隱藏，點擊「刪除」後展開顯示目標標題）
                with gr.Row(visible=False) as delete_confirm_row:
                    with gr.Column(scale=4):
                        delete_confirm_html = gr.HTML(value="")
                    with gr.Column(scale=1, min_width=200):
                        with gr.Row(elem_classes=["sf-conv-actions-row"]):
                            confirm_delete_btn = gr.Button("確認刪除", variant="stop", scale=1)
                            cancel_delete_btn = gr.Button("取消", variant="secondary", scale=1)

                bg_notice_html = gr.HTML(value="")

                # 收合式歷史對話紀錄（預設收合，不搶走主要閱讀區焦點；Phase 1E-2 Step 1）
                with gr.Accordion(
                    "歷史對話紀錄",
                    open=False,
                    elem_classes=["sf-history-accordion"],
                ):
                    with gr.Row():
                        history_status_radio = gr.Radio(
                            choices=[("進行中", "active"), ("已封存", "archived")],
                            value="active",
                            label="對話狀態",
                            interactive=True,
                            scale=2,
                        )
                        history_subject_dropdown = gr.Dropdown(
                            choices=initial_history_subjects,
                            value="__ALL__",
                            label="依科目篩選",
                            interactive=True,
                            scale=2,
                        )
                        refresh_history_btn = gr.Button("重新整理", variant="secondary", scale=1)

                    history_meta_html = gr.HTML(value=_render_history_meta_html("active", 0, 0))
                    history_list_radio = gr.Radio(
                        choices=[],
                        value=None,
                        label="歷史對話清單",
                        show_label=False,
                        interactive=True,
                        elem_classes=["sf-history-radio"],
                    )
                    load_more_btn = gr.Button("載入更多", variant="secondary", visible=False)

                # 主對話閱讀區（每輪自帶獨立來源摺疊區；無對話時顯示精簡範例問題引導）
                with gr.Group(elem_classes=["sf-card"]):
                    stream_html = gr.HTML(value=_render_conversation_stream_html(None))

                    with gr.Column(visible=True, elem_classes=["sf-sample-prompts-wrap"]) as sample_prompts_box:
                        gr.HTML(
                            '<div class="sf-sample-prompts-label">快速開始範例（點擊後填入輸入框，可先修改再送出）</div>'
                        )
                        with gr.Row(elem_classes=["sf-sample-prompts-row"]):
                            sample_btn_1 = gr.Button(
                                f"{WELCOME_SAMPLE_PROMPTS[0][0]}：{WELCOME_SAMPLE_PROMPTS[0][1]}",
                                variant="secondary",
                                size="sm",
                                elem_classes=["sf-sample-prompt-btn"],
                            )
                            sample_btn_2 = gr.Button(
                                f"{WELCOME_SAMPLE_PROMPTS[1][0]}：{WELCOME_SAMPLE_PROMPTS[1][1]}",
                                variant="secondary",
                                size="sm",
                                elem_classes=["sf-sample-prompt-btn"],
                            )
                            sample_btn_3 = gr.Button(
                                f"{WELCOME_SAMPLE_PROMPTS[2][0]}：{WELCOME_SAMPLE_PROMPTS[2][1]}",
                                variant="secondary",
                                size="sm",
                                elem_classes=["sf-sample-prompt-btn"],
                            )

                    with gr.Row(visible=False) as retry_row:
                        with gr.Column(scale=4):
                            retry_msg_html = gr.HTML(value="")
                        with gr.Column(scale=1, min_width=150):
                            retry_btn = gr.Button("重試本次請求", variant="secondary")

                # 提問輸入區（含即時 AI 服務狀態列，移除重複的新對話按鈕）
                with gr.Group(elem_classes=["sf-card"]):
                    ai_status_bar_html = gr.HTML(value=initial_ai_status_html)
                    question_input = gr.Textbox(
                        label="輸入學習問題",
                        placeholder="例如：什麼是條件機率？或請說明堆疊 (Stack) 的 LIFO 特性...",
                        lines=3,
                    )
                    with gr.Row():
                        web_search_cb = gr.Checkbox(
                            label="🌐 啟用網路搜尋（附可點擊來源網址）",
                            value=False,
                            interactive=True,
                            scale=2,
                        )
                        submit_btn = gr.Button("送出新問題", variant="primary", scale=1)

                # 教學設定與 AI 服務（預設收合，保留既有全部能力；需要調整時自行展開）
                with gr.Accordion(
                    "AI 服務、教學模式與教材設定（點擊展開調整）",
                    open=False,
                    elem_classes=["sf-settings-accordion"],
                ):
                    with gr.Row():
                        subject_dropdown = gr.Dropdown(
                            choices=initial_subject_choices,
                            value=default_subject,
                            label="選擇科目（可不指定）",
                            interactive=True,
                            scale=1,
                        )
                        material_dropdown = gr.Dropdown(
                            choices=initial_materials,
                            value="__ALL__",
                            label="選擇教材範圍",
                            interactive=True,
                            scale=2,
                        )

                    mode_radio = gr.Radio(
                        choices=[
                            ("教材＋知識補充（推薦）", "hybrid_tutor"),
                            ("教材優先", "material_only"),
                            ("自由學習（不限教材）", "free_tutor"),
                        ],
                        value="hybrid_tutor",
                        label="教學模式",
                        interactive=True,
                    )

                    if use_central_ai_settings:
                        gr.HTML(
                            '<div style="font-size:12.5px; color:#475569; background:#F8FAFC; '
                            'border:1px solid #E2E8F0; border-radius:8px; padding:8px 12px;">'
                            'AI 服務來源（平台 AI / 個人 AI）、模型與個人 API Key 已集中於左側「個人設定」管理，'
                            '並與教材重點整理、章節複習、個人化練習、錯題重批及教師風格分析共用本次工作階段設定。'
                            '</div>'
                        )

                    ai_source_radio = gr.Radio(
                        choices=[
                            ("平台 AI（免填金鑰）", "platform"),
                            ("個人 AI（自備 API Key，費用由個人帳戶負擔）", "personal"),
                        ],
                        value="platform",
                        label="AI 服務來源",
                        interactive=True,
                        visible=(not use_central_ai_settings),
                    )

                    with gr.Group(visible=False) as personal_ai_group:
                        with gr.Row():
                            provider_dropdown = gr.Dropdown(
                                choices=[
                                    ("OpenAI (GPT)", "openai"),
                                    ("Google (Gemini)", "gemini"),
                                    ("Anthropic (Claude)", "anthropic"),
                                ],
                                value="openai",
                                label="AI 供應商",
                                interactive=True,
                                scale=1,
                            )
                            model_dropdown = gr.Dropdown(
                                choices=ctrl.llm_client.get_provider("openai").AVAILABLE_MODELS,
                                value=ctrl.llm_client.get_provider("openai").DEFAULT_MODEL,
                                label="選擇模型",
                                interactive=True,
                                scale=1,
                            )
                        personal_key_input = gr.Textbox(
                            label="個人 API Key（僅於本次請求記憶體傳遞，絕不儲存或寫入紀錄）",
                            placeholder="請輸入您的個人 API Key...",
                            type="password",
                        )
                        with gr.Row():
                            test_conn_btn = gr.Button("測試連線", variant="secondary", scale=1)
                            clear_key_btn = gr.Button("清除個人 Key", variant="secondary", scale=1)
                        conn_status_html = gr.HTML(value="")

            with gr.Tab("教材重點整理與筆記", id="notes"):
                render_study_notes_panel(
                    controller=notes_ctrl,
                    nav_radio=nav_radio,
                    page_enter_token=notes_tab_token,
                    page_name=page_name,
                    ai_session_id_state=local_ai_sid_state,
                    auth_identity_state=auth_identity_state,
                )

            with gr.Tab("個人化章節複習", id="review"):
                render_chapter_review_panel(
                    controller=review_ctrl,
                    nav_radio=nav_radio,
                    page_enter_token=review_tab_token,
                    page_name=page_name,
                    ai_session_id_state=local_ai_sid_state,
                    auth_identity_state=auth_identity_state,
                )

            with gr.Tab("快速複習卡（Flashcards）", id="flashcards") as flashcards_tab:
                from src.ui.pages.flashcards_panel import render_flashcards_panel

                render_flashcards_panel(
                    auth_identity_state=auth_identity_state,
                    tab_component=flashcards_tab,
                )

        # ===== 事件綁定 =====
        view_outputs = [
            session_id_state,
            active_conv_id_state,
            draft_conv_id_state,
            draft_req_id_state,
            failed_req_state,
            conv_header_html,
            stream_html,
            bg_notice_html,
            retry_row,
            retry_msg_html,
            question_input,
            submit_btn,
        ]
        history_outputs = [
            history_state,
            history_meta_html,
            history_list_radio,
            load_more_btn,
            history_subject_dropdown,
        ]
        action_bar_outputs = [
            archive_btn,
            restore_btn,
            delete_btn,
            delete_confirm_row,
            delete_confirm_html,
            pending_delete_conv_id_state,
        ]

        ai_status_inputs = [
            ai_source_radio,
            provider_dropdown,
            model_dropdown,
            personal_key_input,
            subject_dropdown,
            mode_radio,
            active_conv_id_state,
            local_ai_sid_state,
            local_ident_state,
        ]

        # ===== 伺服器端身分隔離綁定輔助（絕不覆寫共享單例 ctrl.conv_service，無效身分絕不退回全域對話） =====
        def _try_bind_scoped_ctrl(ident: Optional[Dict[str, Any]]) -> Optional[AIAssistantController]:
            if not isinstance(ident, dict) or not ident:
                return None
            try:
                return ctrl.bind_for_identity(ident)
            except ValueError:
                return None

        def _empty_subject_update():
            return gr.update(
                choices=[(SUBJECT_UNSPECIFIED_LABEL, SUBJECT_UNSPECIFIED_VALUE)],
                value=SUBJECT_UNSPECIFIED_VALUE,
            )

        def _empty_material_update():
            return gr.update(choices=[("不指定科目（不限定教材）", "__ALL__")], value="__ALL__")

        def _empty_history_outputs():
            return (
                {
                    "status": "active",
                    "subject": "__ALL__",
                    "visible_limit": HISTORY_PAGE_SIZE,
                },
                _render_history_meta_html("active", 0, 0),
                gr.update(choices=[], value=None),
                gr.update(visible=False),
                gr.update(choices=[("全部科目", "__ALL__")], value="__ALL__"),
            )

        def _empty_action_bar_outputs():
            return (
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                None,
            )

        def _empty_view_outputs(sid: Optional[str], *, notice_html: str = "", question_val: Any = ""):
            norm_sid = ctrl.sessions.ensure_session(sid)
            return (
                norm_sid,
                None,
                None,
                None,
                None,
                _render_header_html(None),
                _render_conversation_stream_html(None),
                notice_html,
                gr.update(visible=False),
                "",
                gr.update(
                    value=question_val if isinstance(question_val, str) else "",
                    interactive=True,
                    placeholder=_DEFAULT_QUESTION_PLACEHOLDER,
                ),
                gr.update(value="送出新問題", interactive=True),
            )

        def _scoped_sync_ai_status(ai_src, prov, mod, pkey, subj, mode, active_cid, ai_sid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return ctrl.handle_sync_ai_status(
                    ai_src, prov, mod, pkey, subj, mode, None, ai_sid
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_sync_ai_status(
                    ai_src, prov, mod, pkey, subj, mode, active_cid, ai_sid
                )

        def _scoped_subject_change(subj, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_material_update()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_subject_change(subj)

        def _scoped_history_filter_change(sid, h_status, h_subj, active_cid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_history_outputs()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_history_filter_change(sid, h_status, h_subj, active_cid)

        def _scoped_refresh_history(sid, hist_st, active_cid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_history_outputs()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_refresh_history(sid, hist_st, active_cid)

        def _scoped_history_load_more(sid, hist_st, active_cid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_history_outputs()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_history_load_more(sid, hist_st, active_cid)

        def _scoped_select_conversation(sid, selected_cid, hist_st, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_view_outputs(sid) + _empty_history_outputs()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_select_conversation(sid, selected_cid, hist_st)

        def _scoped_sync_action_bar(active_cid, pending_del_cid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_action_bar_outputs()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_sync_action_bar(active_cid, pending_del_cid)

        def _scoped_sync_settings_for_conversation(active_cid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_subject_update(), _empty_material_update()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_sync_settings_for_conversation(active_cid)

        def _scoped_sync_welcome_prompts(active_cid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return gr.update(visible=True)
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_sync_welcome_prompts(active_cid)

        def _scoped_archive_conversation(sid, active_cid, hist_st, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return (
                    _empty_view_outputs(
                        sid,
                        notice_html=_render_notice_html("尚未完成使用者身分確認，無法封存對話。", level="warn"),
                    )
                    + _empty_history_outputs()
                    + _empty_action_bar_outputs()
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_archive_conversation(sid, active_cid, hist_st)

        def _scoped_restore_conversation(sid, active_cid, hist_st, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return (
                    _empty_view_outputs(
                        sid,
                        notice_html=_render_notice_html("尚未完成使用者身分確認，無法還原對話。", level="warn"),
                    )
                    + _empty_history_outputs()
                    + _empty_action_bar_outputs()
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_restore_conversation(sid, active_cid, hist_st)

        def _scoped_request_delete(sid, active_cid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                norm_sid = ctrl.sessions.ensure_session(sid)
                return (
                    norm_sid,
                    None,
                    gr.update(visible=False),
                    "",
                    _render_notice_html("尚未完成使用者身分確認，無法刪除對話。", level="warn"),
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_request_delete(sid, active_cid)

        def _scoped_confirm_delete(sid, pending_del_cid, active_cid, hist_st, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return (
                    _empty_view_outputs(
                        sid,
                        notice_html=_render_notice_html("尚未完成使用者身分確認，無法刪除對話。", level="warn"),
                    )
                    + _empty_history_outputs()
                    + _empty_action_bar_outputs()
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_confirm_delete(sid, pending_del_cid, active_cid, hist_st)

        def _scoped_start_new_conversation(sid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_view_outputs(sid)
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_start_new_conversation(sid)

        def _scoped_submit(
            sid,
            active_cid,
            draft_cid,
            draft_rid,
            subj,
            mat,
            mode,
            ai_src,
            prov,
            mod,
            pkey,
            question,
            ai_sid,
            ident,
            web_search_on=False,
        ):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_view_outputs(
                    sid,
                    notice_html=_render_notice_html(
                        "尚未完成使用者身分確認，請稍候或重新整理頁面後再提問。", level="warn"
                    ),
                    question_val=question or "",
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_submit(
                    sid,
                    active_cid,
                    draft_cid,
                    draft_rid,
                    subj,
                    mat,
                    mode,
                    ai_src,
                    prov,
                    mod,
                    pkey,
                    question,
                    ai_sid,
                    enable_web_search=bool(web_search_on),
                )

        def _scoped_retry(
            sid,
            failed_req,
            subj,
            mat,
            mode,
            ai_src,
            prov,
            mod,
            pkey,
            ai_sid,
            ident,
        ):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _empty_view_outputs(
                    sid,
                    notice_html=_render_notice_html(
                        "尚未完成使用者身分確認，請稍候或重新整理頁面後再重試。", level="warn"
                    ),
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_retry(
                    sid,
                    failed_req,
                    subj,
                    mat,
                    mode,
                    ai_src,
                    prov,
                    mod,
                    pkey,
                    ai_sid,
                )

        # 歡迎畫面範例問題：點擊僅填入輸入框供修改，絕不自動送出
        for s_idx, s_btn in enumerate((sample_btn_1, sample_btn_2, sample_btn_3)):
            s_btn.click(
                fn=lambda idx=s_idx: ctrl.handle_apply_sample_prompt(idx),
                inputs=[],
                outputs=[question_input],
            )

        # 僅於使用者主動切換科目下拉選單時更新教材選單，避免覆蓋切換歷史對話時的程式同步結果
        subject_dropdown.input(
            fn=_scoped_subject_change,
            inputs=[subject_dropdown, local_ident_state],
            outputs=[material_dropdown],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        mode_radio.change(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        ai_source_radio.change(
            fn=ctrl.handle_ai_source_change,
            inputs=[ai_source_radio],
            outputs=[personal_ai_group, conn_status_html],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        provider_dropdown.change(
            fn=ctrl.handle_provider_change,
            inputs=[provider_dropdown],
            outputs=[model_dropdown, conn_status_html],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        model_dropdown.change(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        personal_key_input.change(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        test_conn_btn.click(
            fn=ctrl.handle_test_connection,
            inputs=[provider_dropdown, model_dropdown, personal_key_input],
            outputs=[conn_status_html],
            trigger_mode="once",
        )

        clear_key_btn.click(
            fn=ctrl.handle_clear_personal_key,
            inputs=[],
            outputs=[personal_key_input, conn_status_html],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        # 歷史列表篩選、重新整理、累加式載入更多與點選切換（使用 .input 避免程式更新選項誤觸發切換）
        history_status_radio.input(
            fn=_scoped_history_filter_change,
            inputs=[session_id_state, history_status_radio, history_subject_dropdown, active_conv_id_state, local_ident_state],
            outputs=history_outputs,
        )

        history_subject_dropdown.input(
            fn=_scoped_history_filter_change,
            inputs=[session_id_state, history_status_radio, history_subject_dropdown, active_conv_id_state, local_ident_state],
            outputs=history_outputs,
        )

        refresh_history_btn.click(
            fn=_scoped_refresh_history,
            inputs=[session_id_state, history_state, active_conv_id_state, local_ident_state],
            outputs=history_outputs,
            trigger_mode="once",
        )

        load_more_btn.click(
            fn=_scoped_history_load_more,
            inputs=[session_id_state, history_state, active_conv_id_state, local_ident_state],
            outputs=history_outputs,
            trigger_mode="once",
        )

        history_list_radio.input(
            fn=_scoped_select_conversation,
            inputs=[session_id_state, history_list_radio, history_state, local_ident_state],
            outputs=view_outputs + history_outputs,
        ).then(
            fn=_scoped_sync_action_bar,
            inputs=[active_conv_id_state, pending_delete_conv_id_state, local_ident_state],
            outputs=action_bar_outputs,
        ).then(
            fn=_scoped_sync_settings_for_conversation,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[subject_dropdown, material_dropdown],
        ).then(
            fn=_scoped_sync_welcome_prompts,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[sample_prompts_box],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        # 頁首目前對話操作：封存、還原與兩步確認軟刪除（僅作用於 active_conv_id）
        archive_btn.click(
            fn=_scoped_archive_conversation,
            inputs=[session_id_state, active_conv_id_state, history_state, local_ident_state],
            outputs=view_outputs + history_outputs + action_bar_outputs,
            trigger_mode="once",
        ).then(
            fn=_scoped_sync_settings_for_conversation,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[subject_dropdown, material_dropdown],
        ).then(
            fn=_scoped_sync_welcome_prompts,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[sample_prompts_box],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        restore_btn.click(
            fn=_scoped_restore_conversation,
            inputs=[session_id_state, active_conv_id_state, history_state, local_ident_state],
            outputs=view_outputs + history_outputs + action_bar_outputs,
            trigger_mode="once",
        ).then(
            fn=_scoped_sync_settings_for_conversation,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[subject_dropdown, material_dropdown],
        ).then(
            fn=_scoped_sync_welcome_prompts,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[sample_prompts_box],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        delete_btn.click(
            fn=_scoped_request_delete,
            inputs=[session_id_state, active_conv_id_state, local_ident_state],
            outputs=[
                session_id_state,
                pending_delete_conv_id_state,
                delete_confirm_row,
                delete_confirm_html,
                bg_notice_html,
            ],
            trigger_mode="once",
        )

        cancel_delete_btn.click(
            fn=ctrl.handle_cancel_delete,
            inputs=[session_id_state],
            outputs=[
                session_id_state,
                pending_delete_conv_id_state,
                delete_confirm_row,
                delete_confirm_html,
            ],
            trigger_mode="once",
        )

        confirm_delete_btn.click(
            fn=_scoped_confirm_delete,
            inputs=[
                session_id_state,
                pending_delete_conv_id_state,
                active_conv_id_state,
                history_state,
                local_ident_state,
            ],
            outputs=view_outputs + history_outputs + action_bar_outputs,
            trigger_mode="once",
        ).then(
            fn=_scoped_sync_settings_for_conversation,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[subject_dropdown, material_dropdown],
        ).then(
            fn=_scoped_sync_welcome_prompts,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[sample_prompts_box],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        new_conv_btn.click(
            fn=_scoped_start_new_conversation,
            inputs=[session_id_state, local_ident_state],
            outputs=view_outputs,
        ).then(
            fn=_scoped_refresh_history,
            inputs=[session_id_state, history_state, active_conv_id_state, local_ident_state],
            outputs=history_outputs,
        ).then(
            fn=_scoped_sync_action_bar,
            inputs=[active_conv_id_state, pending_delete_conv_id_state, local_ident_state],
            outputs=action_bar_outputs,
        ).then(
            fn=_scoped_sync_settings_for_conversation,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[subject_dropdown, material_dropdown],
        ).then(
            fn=_scoped_sync_welcome_prompts,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[sample_prompts_box],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        submit_btn.click(
            fn=_scoped_submit,
            inputs=[
                session_id_state,
                active_conv_id_state,
                draft_conv_id_state,
                draft_req_id_state,
                subject_dropdown,
                material_dropdown,
                mode_radio,
                ai_source_radio,
                provider_dropdown,
                model_dropdown,
                personal_key_input,
                question_input,
                local_ai_sid_state,
                local_ident_state,
                web_search_cb,
            ],
            outputs=view_outputs,
            trigger_mode="once",
        ).then(
            fn=_scoped_refresh_history,
            inputs=[session_id_state, history_state, active_conv_id_state, local_ident_state],
            outputs=history_outputs,
        ).then(
            fn=_scoped_sync_action_bar,
            inputs=[active_conv_id_state, pending_delete_conv_id_state, local_ident_state],
            outputs=action_bar_outputs,
        ).then(
            fn=_scoped_sync_welcome_prompts,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[sample_prompts_box],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        retry_btn.click(
            fn=_scoped_retry,
            inputs=[
                session_id_state,
                failed_req_state,
                subject_dropdown,
                material_dropdown,
                mode_radio,
                ai_source_radio,
                provider_dropdown,
                model_dropdown,
                personal_key_input,
                local_ai_sid_state,
                local_ident_state,
            ],
            outputs=view_outputs,
            trigger_mode="once",
        ).then(
            fn=_scoped_refresh_history,
            inputs=[session_id_state, history_state, active_conv_id_state, local_ident_state],
            outputs=history_outputs,
        ).then(
            fn=_scoped_sync_action_bar,
            inputs=[active_conv_id_state, pending_delete_conv_id_state, local_ident_state],
            outputs=action_bar_outputs,
        ).then(
            fn=_scoped_sync_welcome_prompts,
            inputs=[active_conv_id_state, local_ident_state],
            outputs=[sample_prompts_box],
        ).then(
            fn=_scoped_sync_ai_status,
            inputs=ai_status_inputs,
            outputs=[ai_status_bar_html],
        )

        # 僅於前端掛載對話導覽 JS；絕不在 auth_identity_state 尚未解析的 app_blocks.load 讀取任何全域對話資料
        if app_blocks is not None:
            app_blocks.load(
                fn=None,
                inputs=None,
                outputs=None,
                js=CONVERSATION_NAVIGATOR_JS,
                show_progress="hidden",
            )

        # 透過 gr.Tabs.select（僅於使用者實際點擊不同分頁時觸發，首次掛載不自動觸發）
        # 搭配 active_ai_tab_state 守衛，避免首次進入 AI 學習助教時產生重複 QA 刷新 RPC
        def _refresh_qa_tab(subj, mat, ai_src, prov, mod, pkey, mode, active_cid, ai_sid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                status_html = ctrl.handle_sync_ai_status(
                    ai_src, prov, mod, pkey, SUBJECT_UNSPECIFIED_VALUE, mode, None, ai_sid
                )
                return _empty_subject_update(), _empty_material_update(), status_html
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                subj_upd, mat_upd = scoped.handle_nav_enter(page_name, subj, mat, page_name=page_name)
                eff_subj = subj_upd.get("value") if isinstance(subj_upd, dict) and "value" in subj_upd else subj
                status_html = scoped.handle_sync_ai_status(
                    ai_src, prov, mod, pkey, eff_subj, mode, active_cid, ai_sid
                )
                return subj_upd, mat_upd, status_html

        def _on_ai_tabs_select(
            evt: gr.SelectData,
            active_tab,
            cur_notes_tok,
            cur_review_tok,
            subj,
            mat,
            ai_src,
            prov,
            mod,
            pkey,
            mode,
            active_cid,
            ai_sid,
            ident,
        ):
            return _dispatch_ai_tab_select(
                evt,
                active_tab,
                cur_notes_tok,
                cur_review_tok,
                lambda: _refresh_qa_tab(subj, mat, ai_src, prov, mod, pkey, mode, active_cid, ai_sid, ident),
            )

        ai_tabs.select(
            fn=_on_ai_tabs_select,
            inputs=[
                active_ai_tab_state,
                notes_tab_token,
                review_tab_token,
                subject_dropdown,
                material_dropdown,
                ai_source_radio,
                provider_dropdown,
                model_dropdown,
                personal_key_input,
                mode_radio,
                active_conv_id_state,
                local_ai_sid_state,
                local_ident_state,
            ],
            outputs=[
                active_ai_tab_state,
                subject_dropdown,
                material_dropdown,
                ai_status_bar_html,
                notes_tab_token,
                review_tab_token,
            ],
            show_progress="hidden",
        ).then(
            fn=None,
            inputs=None,
            outputs=None,
            js=CONVERSATION_NAVIGATOR_JS,
        )

        # 切入 AI 學習助教主頁時（或身分解析完成後）：依當前伺服器端 ident 載入專屬對話或完整重設空白歡迎態
        if page_enter_token is not None:
            page_enter_outputs = (
                [
                    session_id_state,
                    active_conv_id_state,
                    draft_conv_id_state,
                    draft_req_id_state,
                    failed_req_state,
                    conv_header_html,
                    stream_html,
                    bg_notice_html,
                    retry_row,
                    retry_msg_html,
                    question_input,
                    submit_btn,
                    subject_dropdown,
                    material_dropdown,
                    ai_status_bar_html,
                    notes_tab_token,
                    review_tab_token,
                ]
                + history_outputs
                + action_bar_outputs
                + [sample_prompts_box]
            )

            def _on_ai_page_enter_with_ident(
                active_tab,
                cur_notes_tok,
                cur_review_tok,
                sid,
                hist_st,
                pending_del_cid,
                subj,
                mat,
                ai_src,
                prov,
                mod,
                pkey,
                mode,
                conv_id,
                ai_sid,
                ident,
            ):
                from src.data.user_storage_context import user_storage_scopes

                if active_tab == "notes":
                    return (
                        *(gr.skip(),) * 15,
                        (cur_notes_tok or 0) + 1,
                        gr.skip(),
                        *(gr.skip(),) * 12,
                    )
                if active_tab == "review":
                    return (
                        *(gr.skip(),) * 15,
                        gr.skip(),
                        (cur_review_tok or 0) + 1,
                        *(gr.skip(),) * 12,
                    )

                scoped = _try_bind_scoped_ctrl(ident)
                if scoped is None:
                    empty_view = _empty_view_outputs(sid)
                    status_html = ctrl.handle_sync_ai_status(
                        ai_src, prov, mod, pkey, SUBJECT_UNSPECIFIED_VALUE, mode, None, ai_sid
                    )
                    return (
                        *empty_view,
                        _empty_subject_update(),
                        _empty_material_update(),
                        status_html,
                        gr.skip(),
                        gr.skip(),
                        *_empty_history_outputs(),
                        *_empty_action_bar_outputs(),
                        gr.update(visible=True),
                    )

                with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                    clean_cid = str(conv_id or "").strip() or None
                    existing_conv = (
                        scoped.conv_service.get_conversation(clean_cid) if clean_cid else None
                    )
                    if existing_conv is not None:
                        subj_upd, mat_upd = scoped.handle_nav_enter(
                            page_name, subj, mat, page_name=page_name
                        )
                        eff_subj = (
                            subj_upd.get("value")
                            if isinstance(subj_upd, dict) and "value" in subj_upd
                            else subj
                        )
                        status_html = scoped.handle_sync_ai_status(
                            ai_src, prov, mod, pkey, eff_subj, mode, clean_cid, ai_sid
                        )
                        hist_res = scoped.handle_refresh_history(sid, hist_st, clean_cid)
                        act_res = scoped.handle_sync_action_bar(clean_cid, pending_del_cid)
                        welcome_res = scoped.handle_sync_welcome_prompts(clean_cid)
                        return (
                            *(gr.skip(),) * 12,
                            subj_upd,
                            mat_upd,
                            status_html,
                            gr.skip(),
                            gr.skip(),
                            *hist_res,
                            *act_res,
                            welcome_res,
                        )

                    # 目前尚未載入對話，或原本選取的對話不屬於此身分（例如重整、切換帳號或新訪客）
                    load_res = scoped.handle_page_load(sid)
                    next_sid = load_res[0]
                    next_active_cid = load_res[1]
                    raw_submit_upd = load_res[10]
                    submit_label = (
                        raw_submit_upd.get("value")
                        if isinstance(raw_submit_upd, dict) and "value" in raw_submit_upd
                        else ("送出追問" if next_active_cid else "送出新問題")
                    )
                    submit_btn_upd = gr.update(value=submit_label, interactive=True)
                    question_upd = gr.update(
                        value="",
                        interactive=True,
                        placeholder=_DEFAULT_QUESTION_PLACEHOLDER,
                    )
                    subj_upd = load_res[11]
                    mat_upd = load_res[12]
                    eff_subj = (
                        subj_upd.get("value")
                        if isinstance(subj_upd, dict) and "value" in subj_upd
                        else SUBJECT_UNSPECIFIED_VALUE
                    )
                    fresh_hist_state = {
                        "status": "active",
                        "subject": "__ALL__",
                        "visible_limit": HISTORY_PAGE_SIZE,
                    }
                    hist_res = scoped.handle_refresh_history(next_sid, fresh_hist_state, next_active_cid)
                    act_res = scoped.handle_sync_action_bar(next_active_cid, None)
                    welcome_res = scoped.handle_sync_welcome_prompts(next_active_cid)
                    status_html = scoped.handle_sync_ai_status(
                        ai_src, prov, mod, pkey, eff_subj, mode, next_active_cid, ai_sid
                    )
                    return (
                        *load_res[:10],
                        question_upd,
                        submit_btn_upd,
                        subj_upd,
                        mat_upd,
                        status_html,
                        gr.skip(),
                        gr.skip(),
                        *hist_res,
                        *act_res,
                        welcome_res,
                    )

            page_enter_token.change(
                fn=_on_ai_page_enter_with_ident,
                inputs=[
                    active_ai_tab_state,
                    notes_tab_token,
                    review_tab_token,
                    session_id_state,
                    history_state,
                    pending_delete_conv_id_state,
                    subject_dropdown,
                    material_dropdown,
                    ai_source_radio,
                    provider_dropdown,
                    model_dropdown,
                    personal_key_input,
                    mode_radio,
                    active_conv_id_state,
                    local_ai_sid_state,
                    local_ident_state,
                ],
                outputs=page_enter_outputs,
                show_progress="hidden",
            ).then(
                fn=None,
                inputs=None,
                outputs=None,
                js=CONVERSATION_NAVIGATOR_JS,
            )

    return page_container
