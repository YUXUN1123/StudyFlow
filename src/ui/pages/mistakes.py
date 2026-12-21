# src/ui/pages/mistakes.py
"""錯題管理與待複核（needs_review）管理頁面與控制器（Sprint 1 Step 2 + AI 個人化練習 Step 5B）

職責範圍：
1. 串接既有 WrongQuestionService、PracticeService 與 WorkspaceService，絕不直接讀寫 JSON。
2. 正式錯題清單與多維篩選：
   - 題目來源（全部錯題 / AI 生成題目 / 原始考古題）
   - 練習空間（全部範圍 / 全域資料 / 指定 Workspace 嚴格隔離）
   - 科目、複習狀態、題型
3. 層次化錯題詳情呈現：
   - 完整題目（含原題組／原考卷刪除時自動快照提示）、題型與難度
   - 學生原始作答、正確答案、錯誤原因、缺少的關鍵概念
   - AI 解題解析、解題步驟、評分規準
   - 教材來源與頁碼／段落、題目生成版本、教師風格版本、累計答錯次數與最近作答時間
4. 獨立之 needs_review 待複核區（與正式錯題清單完全分離）：
   - 顯示原始題目、學生原答、複核原因與歷史重批歷程
   - 支援單筆呼叫 PracticeService.regrade_ai_practice_record() 重新批改，完整保留所有歷史紀錄
   - 最新結果為 graded 時移出待處理清單（若答錯則由服務層自動收錄正式錯題本）；仍為 needs_review 則留於清單
   - 個人 API Key 僅於當次事件記憶體透傳，絕不寫入 State、JSON、日誌或前端 HTML
"""

import html
import logging
import os
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
from src.utils.time_utils import render_local_time_html

logger = logging.getLogger(__name__)

from src.data.llm_client import LLMClient
from src.data.practice_service import PracticeService, PracticeServiceError
from src.data.taxonomy_resolver import TaxonomyResolver
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import (
    VALID_WRONG_STATUSES,
    WrongQuestionNotFoundError,
    WrongQuestionService,
    WrongQuestionServiceError,
)
from src.ui.pages.taxonomy_panel import DEPTH_SHORT_LABELS

ALL_SUBJECTS_LABEL = "全部科目"
ALL_STATUSES_LABEL = "全部狀態"
ALL_QTYPES_LABEL = "全部題型"
ALL_CHAPTERS_VALUE = "__ALL_CH__"
ALL_CHAPTERS_LABEL = "全部章節"
ALL_CONCEPTS_VALUE = "__ALL_CO__"
ALL_CONCEPTS_LABEL = "全部概念"
CLS_EDIT_NONE_VALUE = "__NONE__"

ALL_SOURCES_LABEL = "全部錯題"
SOURCE_AI_LABEL = "AI 生成題目"
SOURCE_PAST_EXAM_LABEL = "原始考古題"

SOURCE_FILTER_MAP: Dict[str, Optional[str]] = {
    ALL_SOURCES_LABEL: None,
    SOURCE_AI_LABEL: "ai_generated",
    SOURCE_PAST_EXAM_LABEL: "past_exam",
}

SCOPE_ALL_VALUE = "__ALL__"
SCOPE_ALL_LABEL = "全部範圍"
SCOPE_GLOBAL_VALUE = "__GLOBAL__"
SCOPE_GLOBAL_LABEL = "全域資料"

AI_SOURCE_PLATFORM_LABEL = "平台 AI（免填金鑰）"
AI_SOURCE_PERSONAL_LABEL = "個人 AI（自備 API Key）"
AI_PROVIDER_CHOICES = [
    ("OpenAI (GPT)", "openai"),
    ("Google (Gemini)", "gemini"),
    ("Anthropic (Claude)", "anthropic"),
]

_DEFAULT_QTYPES = ("選擇題", "計算題", "是非題", "簡答題", "填充題", "問答題", "其他／待確認")


def _esc(value: Any) -> str:
    return html.escape(str(value or ""), quote=True)


def _sanitize_error_text(raw: Any, secret_key: Optional[str] = None) -> str:
    text = str(raw or "").replace("\r", " ").replace("\n", " ").strip()
    if secret_key and len(secret_key.strip()) >= 4:
        text = text.replace(secret_key.strip(), "[REDACTED]")
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{6,}", r"\1[REDACTED]", text)
    text = re.sub(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}", "[REDACTED]", text)
    text = re.sub(r"\bAIza[0-9A-Za-z_-]{16,}", "[REDACTED]", text)
    return text[:260] if text else "操作暫時無法完成，請稍後再試。"


def _format_short_time(iso_str: Optional[str]) -> str:
    raw = str(iso_str or "").strip()
    if not raw:
        return "—"
    if "T" in raw:
        date_part, time_part = raw.split("T", 1)
        return f"{date_part} {time_part[:8]}"
    return raw[:19]


def _render_notice_html(message: str, level: str = "info") -> str:
    if not message:
        return ""
    palette = {
        "success": ("#F0FDF4", "#86EFAC", "#166534"),
        "warning": ("#FFFBEB", "#FCD34D", "#92400E"),
        "error": ("#FEF2F2", "#FCA5A5", "#991B1B"),
        "info": ("#F8FAFC", "#CBD5E1", "#334155"),
        "loading": ("#EFF6FF", "#BFDBFE", "#1E3A8A"),
    }
    bg, border, text_color = palette.get(level, palette["info"])
    return (
        f'<div style="padding:10px 14px; background:{bg}; border:1px solid {border}; '
        f'color:{text_color}; border-radius:8px; font-size:13px; line-height:1.5;">'
        f"{_esc(message)}</div>"
    )


def _render_summary_html(
    stats: Dict[str, Any],
    *,
    ai_count: int = 0,
    past_exam_count: int = 0,
    active_needs_review_count: int = 0,
) -> str:
    total = int(stats.get("total", 0))
    by_status = stats.get("by_status") or {}
    pending = int(by_status.get("待複習", 0))
    reviewing = int(by_status.get("複習中", 0))
    mastered = int(by_status.get("已掌握", 0))
    return f"""
    <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(135px, 1fr)); gap:10px; margin-bottom:12px;">
        <div style="padding:12px 14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px;">
            <div style="font-size:12px; color:#64748B;">錯題總數</div>
            <div style="font-size:21px; font-weight:700; color:#0F172A; margin-top:2px;">{total}</div>
            <div style="font-size:11.5px; color:#64748B; margin-top:2px;">AI {ai_count} · 考古題 {past_exam_count}</div>
        </div>
        <div style="padding:12px 14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px;">
            <div style="font-size:12px; color:#64748B;">待複習</div>
            <div style="font-size:21px; font-weight:700; color:#B45309; margin-top:2px;">{pending}</div>
        </div>
        <div style="padding:12px 14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px;">
            <div style="font-size:12px; color:#64748B;">複習中</div>
            <div style="font-size:21px; font-weight:700; color:#1D4ED8; margin-top:2px;">{reviewing}</div>
        </div>
        <div style="padding:12px 14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px;">
            <div style="font-size:12px; color:#64748B;">已掌握</div>
            <div style="font-size:21px; font-weight:700; color:#047857; margin-top:2px;">{mastered}</div>
        </div>
        <div style="padding:12px 14px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:10px;">
            <div style="font-size:12px; color:#92400E;">待複核（獨立於錯題）</div>
            <div style="font-size:21px; font-weight:700; color:#92400E; margin-top:2px;">{active_needs_review_count}</div>
            <div style="font-size:11.5px; color:#92400E; margin-top:2px;">不計入答錯與正確率</div>
        </div>
    </div>
    """


def _render_empty_list_notice_html(total_all: int, matched_count: int) -> str:
    if total_all == 0:
        return """
        <div style="padding:24px 18px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#475569; margin-top:8px;">
            <div style="font-size:15px; font-weight:600; color:#1E293B; margin-bottom:6px;">目前尚無錯題紀錄</div>
            <div style="font-size:13px; color:#64748B; line-height:1.6;">
                當您於 AI 個人化練習或考卷練習中答錯後，系統會自動彙整並保留原題參照、解析與題目快照於此處。
            </div>
        </div>
        """
    if matched_count == 0:
        return """
        <div style="padding:20px 16px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#475569; margin-top:8px;">
            <div style="font-size:14px; font-weight:600; color:#1E293B; margin-bottom:4px;">目前篩選條件下沒有符合的錯題</div>
            <div style="font-size:13px; color:#64748B;">請調整來源、範圍、科目、複習狀態或題型篩選條件。</div>
        </div>
        """
    return ""


def _render_empty_detail_html() -> str:
    return """
    <div style="padding:32px 20px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#64748B;">
        <div style="font-size:14px; font-weight:600; color:#334155; margin-bottom:4px;">請從上方錯題列表選取一筆錯題</div>
        <div style="font-size:13px;">選取後可檢視完整題目、學生作答、AI 解析、錯誤原因、教材來源與版本資訊，並編輯錯因或發起重新練習。</div>
    </div>
    """


def _render_empty_nr_detail_html(active_count: int) -> str:
    if active_count == 0:
        return """
        <div style="padding:22px 18px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#64748B;">
            <div style="font-size:14px; font-weight:600; color:#334155; margin-bottom:4px;">目前沒有待複核（needs_review）紀錄</div>
            <div style="font-size:12.5px;">所有需要人工或重新批改確認的 AI 作答將會集中顯示於此區，與正式錯題清單完全分離。</div>
        </div>
        """
    return """
    <div style="padding:22px 18px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#64748B;">
        <div style="font-size:14px; font-weight:600; color:#334155; margin-bottom:4px;">請選取一筆待複核紀錄</div>
        <div style="font-size:12.5px;">可檢視完整題目、您的原始作答、複核原因與歷史重批紀錄，並執行單筆重新批改。</div>
    </div>
    """


def _render_citations_section(citations: Optional[List[Dict[str, Any]]]) -> str:
    items = [c for c in (citations or []) if isinstance(c, dict)]
    if not items:
        return ""
    rows = []
    for c in items:
        title = str(c.get("material_title") or c.get("material_id") or "教材").strip()
        page = c.get("page")
        sec_idx = c.get("section_index")
        sec_info = str(c.get("section_info") or "").strip()
        excerpt = str(c.get("excerpt") or "").strip()
        if page is not None:
            loc = f"第 {page} 頁"
        elif sec_info:
            loc = sec_info
        elif sec_idx is not None:
            loc = f"第 {sec_idx} 段"
        else:
            loc = "教材依據"
        excerpt_html = (
            f'<div style="font-size:12px; color:#64748B; margin-top:3px;">{_esc(excerpt[:180])}</div>'
            if excerpt
            else ""
        )
        rows.append(
            f'<div style="padding:8px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; margin-top:6px;">'
            f'<div style="font-size:12.5px; font-weight:600; color:#1E293B;">{_esc(title)} · <span style="color:#1D4ED8;">{_esc(loc)}</span></div>'
            f"{excerpt_html}</div>"
        )
    return (
        '<div style="margin-top:14px; padding:12px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">'
        '<div style="font-size:12.5px; font-weight:700; color:#334155; margin-bottom:4px;">教材依據與出處</div>'
        f'{"".join(rows)}</div>'
    )


def render_wrong_question_detail_html(
    wrong_item: Dict[str, Any],
    resolved_question: Optional[Dict[str, Any]],
    *,
    workspace_name: Optional[str] = None,
) -> str:
    """將單筆錯題與解析後的題目（原始題庫／AI 題組或快照）渲染為層次清晰之安全 HTML"""
    if not wrong_item:
        return _render_empty_detail_html()

    snap = wrong_item.get("snapshot") or {}
    q_data = resolved_question if isinstance(resolved_question, dict) else {}
    using_snapshot = bool(q_data.get("using_snapshot", not bool(resolved_question)))

    q_source = str(wrong_item.get("question_source") or "past_exam")
    is_ai_source = q_source == "ai_generated"
    source_label = "AI 生成題目" if is_ai_source else "原始考古題"
    source_badge_bg = "#EFF6FF" if is_ai_source else "#F1F5F9"
    source_badge_fg = "#1D4ED8" if is_ai_source else "#334155"

    ws_id = wrong_item.get("workspace_id")
    if ws_id:
        scope_text = f"學習資料夾：{workspace_name}" if workspace_name else f"學習資料夾（{str(ws_id)[:8]}）"
    else:
        scope_text = "全域資料"

    subject = wrong_item.get("subject") or q_data.get("subject") or "未分類科目"
    exam_filename = q_data.get("exam_filename") or wrong_item.get("exam_filename") or "未記錄來源名稱"
    display_num = (
        q_data.get("display_number")
        or snap.get("display_number")
        or (f"第 {q_data.get('number') or snap.get('number')} 題" if (q_data.get("number") or snap.get("number")) else wrong_item.get("question_id", ""))
    )
    q_type = q_data.get("question_type") or snap.get("question_type") or "其他／待確認"
    difficulty = str(q_data.get("difficulty") or snap.get("difficulty") or "").strip()
    page = q_data.get("page") if q_data.get("page") is not None else snap.get("page")
    page_text = f"第 {page} 頁" if page is not None else "頁碼未知"
    concepts = list(wrong_item.get("concepts") or q_data.get("concepts") or snap.get("concepts") or [])
    topic = q_data.get("primary_topic") or wrong_item.get("topic") or (" · ".join(concepts) if concepts else "未標註考點")
    status = wrong_item.get("status") or "待複習"
    wrong_count = int(wrong_item.get("wrong_count", 1))
    retry_count = int(wrong_item.get("retry_count", 0))
    last_ans = wrong_item.get("original_user_answer")
    if last_ans is None or str(last_ans) == "":
        last_ans = wrong_item.get("last_user_answer") or "—"
    last_time = _format_short_time(
        wrong_item.get("last_practiced_at") or wrong_item.get("last_wrong_at") or wrong_item.get("updated_at")
    )

    stem = q_data.get("stem") if q_data.get("stem") is not None else snap.get("stem", "")
    options = q_data.get("options") if "options" in q_data else (snap.get("options") or [])
    sub_questions = q_data.get("sub_questions") if "sub_questions" in q_data else (snap.get("sub_questions") or [])
    tables = q_data.get("tables") if "tables" in q_data else (snap.get("tables") or [])
    formulas = q_data.get("formulas") if "formulas" in q_data else (snap.get("formulas") or [])

    correct_answer = str(
        wrong_item.get("correct_answer") or q_data.get("correct_answer") or snap.get("correct_answer") or ""
    ).strip()
    ai_explanation = str(
        wrong_item.get("ai_explanation") or q_data.get("explanation") or snap.get("explanation") or ""
    ).strip()
    solution_steps = [
        str(s).strip()
        for s in (wrong_item.get("solution_steps") or q_data.get("solution_steps") or snap.get("solution_steps") or [])
        if str(s).strip()
    ]
    error_reasons = [str(e).strip() for e in (wrong_item.get("error_reasons") or []) if str(e).strip()]
    mistake_reason_note = str(wrong_item.get("mistake_reason") or "").strip()
    missing_key_points = [str(m).strip() for m in (wrong_item.get("missing_key_points") or []) if str(m).strip()]
    grading_rubric = (
        q_data.get("grading_rubric")
        if isinstance(q_data.get("grading_rubric"), dict)
        else (snap.get("grading_rubric") if isinstance(snap.get("grading_rubric"), dict) else None)
    )
    material_sources = (
        wrong_item.get("material_sources")
        or q_data.get("material_citations")
        or snap.get("material_citations")
        or []
    )
    q_version = wrong_item.get("question_version") or q_data.get("generation_version") or snap.get("generation_version")
    style_id = wrong_item.get("teacher_style_id") or q_data.get("style_profile_id") or snap.get("style_profile_id")
    style_ver = wrong_item.get("teacher_style_version") or q_data.get("style_profile_version") or snap.get("style_profile_version")

    status_colors = {
        "待複習": ("#FEF3C7", "#92400E"),
        "複習中": ("#DBEAFE", "#1E40AF"),
        "已掌握": ("#D1FAE5", "#065F46"),
    }
    st_bg, st_fg = status_colors.get(status, ("#F1F5F9", "#334155"))

    diff_badge = ""
    if difficulty:
        diff_badge = f'<span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#F8FAFC; border:1px solid #CBD5E1; color:#334155;">難度：{_esc(difficulty)}</span>'

    snapshot_banner = ""
    if using_snapshot:
        snapshot_banner = """
        <div style="margin-bottom:12px; padding:10px 14px; background:#FFFBEB; border:1px solid #FCD34D; color:#92400E; border-radius:8px; font-size:13px; line-height:1.5;">
            <strong>快照模式提示：</strong>原始考卷或 AI 題組目前不存在，系統已自動改用收錄錯題時保存的題目快照顯示，您仍可正常重新練習。
        </div>
        """

    stem_html = _esc(stem).replace("\n", "<br>") if stem else '<span style="color:#94A3B8;">（無題幹文字）</span>'

    # 選項區塊
    options_html = ""
    if options:
        opt_lis = "".join(
            f'<li style="margin-bottom:4px; color:#1E293B; font-size:13px; line-height:1.6;">{_esc(opt)}</li>'
            for opt in options
        )
        options_html = f"""
        <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
            <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:6px;">選項</div>
            <ul style="margin:0; padding-left:18px;">{opt_lis}</ul>
        </div>
        """

    # 子題區塊
    subs_html = ""
    if sub_questions:
        sub_lis = []
        for sq in sub_questions:
            if not isinstance(sq, dict):
                continue
            s_num = _esc(sq.get("sub_number", ""))
            s_text = _esc(sq.get("text", "")).replace("\n", "<br>")
            s_score = str(sq.get("score") or "").strip()
            score_tag = (
                f' <span style="font-size:11px; color:#1D4ED8; background:#EFF6FF; padding:1px 6px; border-radius:4px;">{_esc(s_score)}</span>'
                if s_score and s_score not in str(sq.get("text", ""))
                else ""
            )
            sub_lis.append(
                f'<li style="margin-bottom:6px; color:#1E293B; font-size:13px; line-height:1.6;">'
                f'<strong>{s_num}</strong> {s_text}{score_tag}</li>'
            )
        if sub_lis:
            subs_html = f"""
            <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:6px;">子題</div>
                <ul style="margin:0; padding-left:18px;">{"".join(sub_lis)}</ul>
            </div>
            """

    # 表格區塊
    tables_html = ""
    if tables:
        tbl_blocks = []
        for tbl in tables:
            if not isinstance(tbl, dict):
                continue
            headers = tbl.get("headers") or []
            rows = tbl.get("rows") or []
            th_html = "".join(
                f'<th style="border:1px solid #CBD5E1; padding:6px 10px; background:#F1F5F9; text-align:left; font-size:12px; color:#334155;">{_esc(h)}</th>'
                for h in headers
            )
            tr_list = []
            for r in rows:
                tds = "".join(
                    f'<td style="border:1px solid #E2E8F0; padding:6px 10px; font-size:12px; color:#1E293B;">{_esc(c)}</td>'
                    for c in (r if isinstance(r, list) else [r])
                )
                tr_list.append(f"<tr>{tds}</tr>")
            tbl_blocks.append(
                f'<div style="overflow-x:auto; margin-top:8px;">'
                f'<table style="width:100%; border-collapse:collapse; background:#FFFFFF;">'
                f'<thead><tr>{th_html}</tr></thead><tbody>{"".join(tr_list)}</tbody>'
                f"</table></div>"
            )
        if tbl_blocks:
            tables_html = f"""
            <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:4px;">表格資料</div>
                {"".join(tbl_blocks)}
            </div>
            """

    # 公式區塊
    formulas_html = ""
    if formulas:
        fml_blocks = []
        for fml in formulas:
            raw_fml = fml.get("raw_text", "") if isinstance(fml, dict) else str(fml)
            note = fml.get("note", "") if isinstance(fml, dict) else ""
            note_html = (
                f'<div style="font-size:12px; color:#92400E; margin-top:4px;">{_esc(note)}</div>'
                if note
                else ""
            )
            fml_blocks.append(
                f'<pre style="margin:6px 0 0 0; padding:8px 12px; background:#FFFFFF; border:1px solid #CBD5E1; '
                f'border-radius:6px; font-family:Consolas, Monaco, monospace; font-size:12px; color:#0F172A; white-space:pre-wrap;">'
                f"{_esc(raw_fml)}</pre>{note_html}"
            )
        formulas_html = f"""
        <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
            <div style="font-size:12px; font-weight:600; color:#475569;">數學公式</div>
            {"".join(fml_blocks)}
        </div>
        """

    # 版本與出處次標題
    if is_ai_source:
        ver_str = str(q_version or "gen_v1")
        style_str = (
            f"教師風格 v{style_ver}"
            if style_ver is not None
            else ("已套用教師風格" if style_id else "未套用教師風格")
        )
        subtitle_html = (
            f"來源：{_esc(exam_filename)} &nbsp;|&nbsp; 範圍：{_esc(scope_text)} &nbsp;|&nbsp; "
            f"生成版本：{_esc(ver_str)} &nbsp;|&nbsp; {_esc(style_str)}"
        )
    else:
        subtitle_html = (
            f"原始考卷：{_esc(exam_filename)} &nbsp;|&nbsp; {_esc(page_text)} &nbsp;|&nbsp; "
            f"題目編號：{_esc(wrong_item.get('question_id', ''))}"
        )

    # 區塊 2：作答與批改診斷（有內容時分層呈現）
    diag_parts: List[str] = []
    if str(last_ans).strip() and str(last_ans).strip() != "—":
        diag_parts.append(
            f'<div style="margin-top:6px;">'
            f'<div style="font-size:12px; font-weight:600; color:#475569;">學生原始作答</div>'
            f'<div style="margin-top:3px; padding:8px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; font-size:13px; color:#1E293B; white-space:pre-wrap;">{_esc(last_ans)}</div>'
            f"</div>"
        )
    if correct_answer:
        diag_parts.append(
            f'<div style="margin-top:8px;">'
            f'<div style="font-size:12px; font-weight:600; color:#166534;">正確答案</div>'
            f'<div style="margin-top:3px; padding:8px 10px; background:#F0FDF4; border:1px solid #BBF7D0; border-radius:6px; font-size:13px; color:#166534; white-space:pre-wrap;">{_esc(correct_answer)}</div>'
            f"</div>"
        )
    if error_reasons:
        err_lis = "".join(f"<li>{_esc(e)}</li>" for e in error_reasons)
        diag_parts.append(
            f'<div style="margin-top:8px; font-size:12.5px; color:#991B1B;">'
            f'<strong>錯誤原因：</strong><ul style="margin:4px 0 0 0; padding-left:18px;">{err_lis}</ul></div>'
        )
    elif mistake_reason_note:
        diag_parts.append(
            f'<div style="margin-top:8px; font-size:12.5px; color:#991B1B;">'
            f'<strong>錯誤原因：</strong>{_esc(mistake_reason_note)}</div>'
        )
    if missing_key_points:
        miss_lis = "".join(f"<li>{_esc(m)}</li>" for m in missing_key_points)
        diag_parts.append(
            f'<div style="margin-top:8px; font-size:12.5px; color:#92400E;">'
            f'<strong>缺少的關鍵概念：</strong><ul style="margin:4px 0 0 0; padding-left:18px;">{miss_lis}</ul></div>'
        )

    diagnosis_section_html = ""
    if diag_parts:
        diagnosis_section_html = (
            '<div style="margin-top:14px; padding:12px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">'
            '<div style="font-size:12.5px; font-weight:700; color:#334155; margin-bottom:4px;">作答紀錄與批改診斷</div>'
            f'{"".join(diag_parts)}</div>'
        )

    # 區塊 3：解題解析、解題步驟與評分規準
    sol_parts: List[str] = []
    if ai_explanation:
        sol_parts.append(
            f'<div style="font-size:13px; color:#1E293B; line-height:1.65; margin-top:4px;">'
            f'<strong>AI 解題解析：</strong>{_esc(ai_explanation)}</div>'
        )
    if solution_steps:
        step_lis = "".join(f"<li style='margin-bottom:4px;'>{_esc(s)}</li>" for s in solution_steps)
        sol_parts.append(
            f'<div style="margin-top:8px; font-size:12.5px; color:#334155;">'
            f'<strong>解題步驟：</strong><ol style="margin:4px 0 0 0; padding-left:20px;">{step_lis}</ol></div>'
        )
    if grading_rubric:
        kps = [str(k).strip() for k in (grading_rubric.get("key_points") or []) if str(k).strip()]
        cms = [str(c).strip() for c in (grading_rubric.get("common_mistakes") or []) if str(c).strip()]
        if kps:
            kp_lis = "".join(f"<li>{_esc(k)}</li>" for k in kps)
            sol_parts.append(
                f'<div style="margin-top:8px; font-size:12.5px; color:#334155;">'
                f'<strong>評分規準（關鍵要點）：</strong><ul style="margin:4px 0 0 0; padding-left:18px;">{kp_lis}</ul></div>'
            )
        if cms:
            cm_lis = "".join(f"<li>{_esc(c)}</li>" for c in cms)
            sol_parts.append(
                f'<div style="margin-top:6px; font-size:12px; color:#64748B;">'
                f'<strong>常見錯誤提醒：</strong><ul style="margin:3px 0 0 0; padding-left:18px;">{cm_lis}</ul></div>'
            )

    solution_section_html = ""
    if sol_parts:
        solution_section_html = (
            '<div style="margin-top:14px; padding:12px 14px; background:#FFFFFF; border:1px solid #CBD5E1; border-radius:8px;">'
            '<div style="font-size:12.5px; font-weight:700; color:#1E293B; margin-bottom:4px;">解析、解題步驟與評分規準</div>'
            f'{"".join(sol_parts)}</div>'
        )

    # 區塊 4：教材依據來源
    citations_section_html = _render_citations_section(material_sources)

    # 區塊 5：彈性分類資訊與手動修改歷程（僅於有正式分類或修改紀錄時呈現）
    w_tax = wrong_item.get("taxonomy") if isinstance(wrong_item.get("taxonomy"), dict) else {}
    ch_name_disp = str(wrong_item.get("chapter_name") or w_tax.get("chapter_name") or "").strip()
    is_locked = bool(w_tax.get("is_user_locked"))
    cls_history = [h for h in (wrong_item.get("classification_history") or []) if isinstance(h, dict)]
    lock_badge = (
        '<span style="padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; '
        'background:#ECFDF5; border:1px solid #A7F3D0; color:#047857;">使用者已確認分類</span>'
        if is_locked
        else ""
    )
    ch_meta_span = (
        f'<span><strong>所屬章節：</strong>{_esc(ch_name_disp)}</span>'
        if ch_name_disp
        else ""
    )
    cls_hist_html = ""
    if cls_history:
        h_lis = []
        for h in reversed(cls_history[-5:]):
            b = h.get("before") or {}
            a = h.get("after") or {}
            b_desc = " / ".join(x for x in (b.get("subject"), b.get("chapter_name"), "、".join(b.get("concepts") or [])) if x) or "未分類"
            a_desc = " / ".join(x for x in (a.get("subject"), a.get("chapter_name"), "、".join(a.get("concepts") or [])) if x) or "未分類"
            h_lis.append(
                f'<li>{render_local_time_html(h.get("updated_at"))}：{_esc(b_desc)} → <strong>{_esc(a_desc)}</strong></li>'
            )
        cls_hist_html = (
            '<details style="margin-top:12px; padding:8px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; font-size:12px; color:#475569;">'
            f'<summary style="cursor:pointer; font-weight:600; color:#334155;">分類修改歷程（共 {len(cls_history)} 次）</summary>'
            f'<ul style="margin:6px 0 0 18px;">{"".join(h_lis)}</ul></details>'
        )

    return f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; padding:18px 20px;">
        {snapshot_banner}
        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:8px; border-bottom:1px solid #F1F5F9; padding-bottom:12px; margin-bottom:14px;">
            <div>
                <div style="font-size:16px; font-weight:700; color:#0F172A;">{_esc(display_num)}</div>
                <div style="font-size:12px; color:#64748B; margin-top:4px;">{subtitle_html}</div>
            </div>
            <div style="display:flex; gap:6px; flex-wrap:wrap; align-items:center;">
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:{source_badge_bg}; color:{source_badge_fg};">{_esc(source_label)}</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#EFF6FF; color:#1D4ED8;">{_esc(subject)}</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#F1F5F9; color:#334155;">{_esc(q_type)}</span>
                {diff_badge}
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:{st_bg}; color:{st_fg};">{_esc(status)}</span>
                {lock_badge}
            </div>
        </div>

        <div style="display:flex; flex-wrap:wrap; gap:14px; font-size:12px; color:#475569; background:#F8FAFC; padding:10px 14px; border-radius:8px; margin-bottom:14px;">
            {ch_meta_span}
            <span><strong>考點／概念：</strong>{_esc(topic)}</span>
            <span><strong>累計答錯：</strong>{wrong_count} 次</span>
            <span><strong>重練次數：</strong>{retry_count} 次</span>
            <span><strong>最近作答時間：</strong>{render_local_time_html(wrong_item.get("last_practiced_at") or wrong_item.get("last_wrong_at") or wrong_item.get("updated_at"))}</span>
        </div>

        <div style="font-size:12.5px; font-weight:700; color:#334155; margin-bottom:6px;">題目內容</div>
        <div style="font-size:14px; color:#0F172A; line-height:1.7;">
            {stem_html}
        </div>
        {formulas_html}
        {tables_html}
        {subs_html}
        {options_html}
        {diagnosis_section_html}
        {solution_section_html}
        {citations_section_html}
        {cls_hist_html}
    </div>
    """


def render_needs_review_detail_html(
    record: Optional[Dict[str, Any]],
    question: Optional[Dict[str, Any]],
    *,
    history_chain: Optional[List[Dict[str, Any]]] = None,
    workspace_name: Optional[str] = None,
    active_count: int = 0,
) -> str:
    """渲染單筆待複核（needs_review）紀錄詳情，與正式錯題詳情完全分開"""
    if not record:
        return _render_empty_nr_detail_html(active_count)

    q_data = question if isinstance(question, dict) else {}
    subject = record.get("subject") or q_data.get("subject") or "未分類科目"
    q_type = record.get("question_type") or q_data.get("question_type") or "題目"
    difficulty = str(q_data.get("difficulty") or "").strip()
    ws_id = record.get("workspace_id")
    scope_text = (
        (f"學習資料夾：{workspace_name}" if workspace_name else f"學習資料夾（{str(ws_id)[:8]}）")
        if ws_id
        else "全域資料"
    )
    stem = str(q_data.get("stem") or "（原題目檔案已不存在，僅保留歷史作答紀錄）")
    user_ans = str(record.get("user_answer") if record.get("user_answer") is not None else "")
    review_reason = str(record.get("review_reason") or "目前無法可靠自動判定").strip()
    created_time = _format_short_time(record.get("created_at") or record.get("answered_at"))
    citations = record.get("material_citations") or q_data.get("material_citations") or []

    chain_html = ""
    chain = history_chain or []
    if len(chain) > 1:
        chain_items = []
        for idx, ch in enumerate(chain, start=1):
            ch_time_html = render_local_time_html(ch.get("created_at") or ch.get("answered_at"))
            ch_st = "待複核 (needs_review)" if ch.get("status") == "needs_review" else f"已批改 ({ch.get('status')})"
            ch_reason = str(ch.get("review_reason") or "").strip()
            reason_suffix = f" · {_esc(ch_reason[:80])}" if ch_reason else ""
            chain_items.append(
                f"<li>第 {idx} 次（{ch_time_html}）：<strong>{_esc(ch_st)}</strong>{reason_suffix}</li>"
            )
        chain_html = (
            '<div style="margin-top:12px; padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; font-size:12px; color:#475569;">'
            f'<strong>歷史紀錄鏈（共保留 {len(chain)} 筆，絕不覆寫）：</strong>'
            f'<ul style="margin:4px 0 0 0; padding-left:18px;">{"".join(chain_items)}</ul></div>'
        )

    cit_html = _render_citations_section(citations)

    return f"""
    <div style="background:#FFFFFF; border:1px solid #FCD34D; border-radius:10px; padding:16px 18px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; padding-bottom:10px; margin-bottom:12px; border-bottom:1px solid #FEF3C7;">
            <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:700; background:#FFFBEB; border:1px solid #FCD34D; color:#92400E;">待複核（非答錯）</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#EFF6FF; color:#1D4ED8;">{_esc(subject)}</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#F1F5F9; color:#334155;">{_esc(q_type)}</span>
                {f'<span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#F8FAFC; border:1px solid #CBD5E1; color:#334155;">難度：{_esc(difficulty)}</span>' if difficulty else ''}
            </div>
            <div style="font-size:12px; color:#64748B;">{_esc(scope_text)} · {render_local_time_html(record.get("created_at") or record.get("answered_at"))}</div>
        </div>

        <div style="padding:10px 12px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px; font-size:12.5px; color:#92400E; margin-bottom:12px;">
            <strong>複核原因：</strong>{_esc(review_reason)}
            <div style="margin-top:4px; font-size:12px; color:#78350F;">
                此筆紀錄目前不計入答錯、不在正式錯題本中，亦不影響正確率。重新批改時將新增獨立批改紀錄並完整保留原紀錄。
            </div>
        </div>

        <div style="font-size:12.5px; font-weight:700; color:#334155; margin-bottom:4px;">原始題目</div>
        <div style="font-size:13.5px; color:#0F172A; line-height:1.7; padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; margin-bottom:12px;">
            {_esc(stem).replace(chr(10), "<br>")}
        </div>

        <div style="font-size:12.5px; font-weight:700; color:#334155; margin-bottom:4px;">學生原始作答（完整保留）</div>
        <div style="font-size:13px; color:#1E293B; line-height:1.65; padding:10px 12px; background:#FFFFFF; border:1px solid #CBD5E1; border-radius:8px; white-space:pre-wrap;">{_esc(user_ans) if user_ans else '（空白）'}</div>
        {chain_html}
        {cit_html}
    </div>
    """


class MistakesController:
    """錯題管理與待複核 UI 控制器（嚴格透過後端服務讀寫，不於 State 暫存整份正式資料）"""

    def __init__(
        self,
        wrong_service: Optional[WrongQuestionService] = None,
        practice_service: Optional[PracticeService] = None,
        *,
        workspace_service: Optional[WorkspaceService] = None,
        taxonomy_service: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        ai_session_store: Optional[Any] = None,
    ) -> None:
        self.wrong_service = wrong_service if wrong_service is not None else WrongQuestionService()
        self.practice_service = (
            practice_service
            if practice_service is not None
            else PracticeService(wrong_question_service=self.wrong_service)
        )
        self._workspace_service = workspace_service
        self._taxonomy_service = (
            taxonomy_service
            if taxonomy_service is not None
            else getattr(self.wrong_service, "_taxonomy_service", None)
        )
        self._llm_client = llm_client if llm_client is not None else LLMClient
        self.ai_session_store = ai_session_store

    def get_ai_status_html(self, ai_session_id: Optional[str] = None) -> str:
        """取得待複核重新批改區塊之共用 AI 狀態列（若有集中設定）。"""
        if self.ai_session_store is not None:
            return self.ai_session_store.render_compact_status_html(
                ai_session_id,
                feature_label="待複核重新批改",
            )
        return ""

    def _get_workspace_service(self) -> WorkspaceService:
        if self._workspace_service is None:
            self._workspace_service = WorkspaceService()
        return self._workspace_service

    def _build_workspace_lookup(self) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
        """建立 active Workspace 名稱查表與範圍下拉選項（含全部範圍、全域資料、各資料夾）"""
        ws_names: Dict[str, str] = {}
        scope_choices: List[Tuple[str, str]] = [
            (SCOPE_ALL_LABEL, SCOPE_ALL_VALUE),
            (SCOPE_GLOBAL_LABEL, SCOPE_GLOBAL_VALUE),
        ]
        try:
            active_list = self._get_workspace_service().list_workspaces(
                include_deleted=False, include_archived=False
            )
        except Exception:
            active_list = []

        for ws in active_list:
            wid = str(ws.get("workspace_id") or "").strip()
            wname = str(ws.get("name") or "").strip()
            if wid and wname:
                ws_names[wid] = wname
                scope_choices.append((f"學習資料夾：{wname}", wid))
        return ws_names, scope_choices

    @staticmethod
    def _parse_scope_filter(scope_filter: Optional[str]) -> Tuple[Optional[str], bool]:
        """將 UI 範圍值轉為 (workspace_id, global_only) 供服務層嚴格隔離篩選"""
        val = str(scope_filter or SCOPE_ALL_VALUE).strip()
        if not val or val == SCOPE_ALL_VALUE:
            return None, False
        if val == SCOPE_GLOBAL_VALUE:
            return None, True
        return val, False

    @staticmethod
    def _parse_ai_source(ai_source_label: Optional[str]) -> str:
        raw = str(ai_source_label or "").strip().lower()
        if raw == "personal" or "個人" in raw:
            return "personal"
        return "platform"

    def _collect_filter_choices(
        self,
        *,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> Tuple[List[str], List[str]]:
        scoped_items = self.wrong_service.list_wrong_questions(
            workspace_id=workspace_id,
            global_only=global_only,
        )
        subjects = sorted({
            str(item.get("subject") or "").strip()
            for item in scoped_items
            if str(item.get("subject") or "").strip()
        })
        qtypes_set = set(_DEFAULT_QTYPES)
        for item in scoped_items:
            qt = str((item.get("snapshot") or {}).get("question_type") or "").strip()
            if qt:
                qtypes_set.add(qt)
        ordered_qtypes = list(_DEFAULT_QTYPES) + sorted(qtypes_set - set(_DEFAULT_QTYPES))
        return [ALL_SUBJECTS_LABEL] + subjects, [ALL_QTYPES_LABEL] + ordered_qtypes

    def _collect_taxonomy_filter_choices(
        self,
        *,
        subject_filter: Optional[str],
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        """依目前範圍與科目收集選填之正式章節與概念篩選選項（不同科目同名章節以正式 ID 區隔）"""
        ch_choices: List[Tuple[str, str]] = [(ALL_CHAPTERS_LABEL, ALL_CHAPTERS_VALUE)]
        co_choices: List[Tuple[str, str]] = [(ALL_CONCEPTS_LABEL, ALL_CONCEPTS_VALUE)]
        seen_ch = set()
        seen_co = set()

        subj = None if (not subject_filter or subject_filter == ALL_SUBJECTS_LABEL) else subject_filter
        scoped = self.wrong_service.list_wrong_questions(
            subject=subj, workspace_id=workspace_id, global_only=global_only
        )
        for it in scoped:
            chid = str(it.get("chapter_id") or "").strip()
            ch_nm = str(it.get("chapter_name") or "").strip()
            it_subj = str(it.get("subject") or "").strip()
            if chid and chid not in seen_ch:
                seen_ch.add(chid)
                lbl = f"[{it_subj}] {ch_nm}" if (it_subj and not subj) else (ch_nm or chid[:8])
                ch_choices.append((lbl, chid))
            cids = list(it.get("concept_ids") or [])
            cnames = list(it.get("concepts") or [])
            for idx, cid in enumerate(cids):
                cid_s = str(cid or "").strip()
                if cid_s and cid_s not in seen_co:
                    seen_co.add(cid_s)
                    cn = cnames[idx] if idx < len(cnames) else cid_s[:8]
                    lbl = f"[{it_subj}] {cn}" if (it_subj and not subj) else cn
                    co_choices.append((lbl, cid_s))

        if self._taxonomy_service is not None and subj:
            res = TaxonomyResolver(self._taxonomy_service).resolve_subject(subj, workspace_id=workspace_id)
            if res.get("matched") and res.get("subject_id"):
                sid = res["subject_id"]
                for ch in self._taxonomy_service.list_chapters(sid):
                    cid = ch["chapter_id"]
                    if cid not in seen_ch:
                        seen_ch.add(cid)
                        ch_choices.append((ch["name"], cid))
                for co in self._taxonomy_service.list_concepts(sid):
                    coid = co["concept_id"]
                    if coid not in seen_co:
                        seen_co.add(coid)
                        co_choices.append((co["name"], coid))
        return ch_choices, co_choices

    def _query_filtered_items(
        self,
        subject_filter: Optional[str],
        status_filter: Optional[str],
        qtype_filter: Optional[str],
        *,
        source_filter: Optional[str] = ALL_SOURCES_LABEL,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        chapter_id_filter: Optional[str] = ALL_CHAPTERS_VALUE,
        concept_id_filter: Optional[str] = ALL_CONCEPTS_VALUE,
    ) -> List[Dict[str, Any]]:
        subj = None if (not subject_filter or subject_filter == ALL_SUBJECTS_LABEL) else subject_filter
        st = None if (not status_filter or status_filter == ALL_STATUSES_LABEL) else status_filter
        qt = None if (not qtype_filter or qtype_filter == ALL_QTYPES_LABEL) else qtype_filter
        q_source = SOURCE_FILTER_MAP.get(str(source_filter or ALL_SOURCES_LABEL), None)
        ch_id = None if (not chapter_id_filter or chapter_id_filter == ALL_CHAPTERS_VALUE) else str(chapter_id_filter).strip()
        co_id = None if (not concept_id_filter or concept_id_filter == ALL_CONCEPTS_VALUE) else str(concept_id_filter).strip()
        return self.wrong_service.list_wrong_questions(
            subject=subj,
            chapter_id=ch_id,
            concept_id=co_id,
            status=st,
            question_type=qt,
            question_source=q_source,
            workspace_id=workspace_id,
            global_only=global_only,
        )

    def get_wrong_classification_editor_state(
        self,
        wrong_id: Optional[str],
        *,
        subject_id_override: Optional[str] = None,
        chapter_id_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """建立單筆錯題之分類編輯器狀態（嚴格限定該錯題所屬 Workspace 內之有效科目與深度）"""
        empty = {
            "cls_enabled": False,
            "cls_subject_choices": [("維持原分類／未指定", CLS_EDIT_NONE_VALUE)],
            "cls_subject_value": CLS_EDIT_NONE_VALUE,
            "cls_chapter_choices": [("未指定章節", CLS_EDIT_NONE_VALUE)],
            "cls_chapter_value": CLS_EDIT_NONE_VALUE,
            "cls_show_chapter": False,
            "cls_concept_choices": [],
            "cls_concept_values": [],
            "cls_show_concepts": False,
            "cls_depth_hint": "",
        }
        if not wrong_id or self._taxonomy_service is None:
            return empty
        item = self.wrong_service.get_wrong_question_by_id(wrong_id)
        if item is None:
            return empty

        item_ws = item.get("workspace_id")
        subjects = self._taxonomy_service.list_subjects(
            workspace_id=item_ws,
            global_only=(item_ws is None),
            include_archived=False,
            include_deleted=False,
        )
        subj_choices: List[Tuple[str, str]] = [("維持原分類／未指定", CLS_EDIT_NONE_VALUE)]
        valid_sids = {CLS_EDIT_NONE_VALUE}
        depth_by_sid: Dict[str, str] = {}
        for s in subjects:
            sid = s["subject_id"]
            valid_sids.add(sid)
            d_val = str(s.get("taxonomy_depth") or "simple")
            depth_by_sid[sid] = d_val
            d_short = DEPTH_SHORT_LABELS.get(d_val, "簡易")
            subj_choices.append((f"{s['name']}（{d_short}）", sid))

        raw_sid = (
            subject_id_override
            if subject_id_override is not None
            else (item.get("subject_id") or CLS_EDIT_NONE_VALUE)
        )
        eff_sid = raw_sid if raw_sid in valid_sids else CLS_EDIT_NONE_VALUE

        ch_choices: List[Tuple[str, str]] = [("未指定章節", CLS_EDIT_NONE_VALUE)]
        ch_val = CLS_EDIT_NONE_VALUE
        show_ch = False
        co_choices: List[Tuple[str, str]] = []
        co_vals: List[str] = []
        show_co = False
        depth_hint = ""

        if eff_sid != CLS_EDIT_NONE_VALUE:
            depth = depth_by_sid.get(eff_sid, "simple")
            depth_hint = f"目前科目分類深度：{DEPTH_SHORT_LABELS.get(depth, depth)}"
            if depth in ("chapter", "full"):
                show_ch = True
                valid_chids = {CLS_EDIT_NONE_VALUE}
                for ch in self._taxonomy_service.list_chapters(eff_sid):
                    cid = ch["chapter_id"]
                    valid_chids.add(cid)
                    ch_choices.append((ch["name"], cid))
                raw_ch = (
                    chapter_id_override
                    if chapter_id_override is not None
                    else (item.get("chapter_id") or CLS_EDIT_NONE_VALUE)
                )
                ch_val = raw_ch if raw_ch in valid_chids else CLS_EDIT_NONE_VALUE
            if depth == "full":
                show_co = True
                ch_filter = None if ch_val == CLS_EDIT_NONE_VALUE else ch_val
                valid_coids = set()
                for co in self._taxonomy_service.list_concepts(eff_sid, chapter_id=ch_filter):
                    coid = co["concept_id"]
                    valid_coids.add(coid)
                    co_choices.append((co["name"], coid))
                co_vals = [c for c in (item.get("concept_ids") or []) if c in valid_coids]

        return {
            "cls_enabled": True,
            "cls_subject_choices": subj_choices,
            "cls_subject_value": eff_sid,
            "cls_chapter_choices": ch_choices,
            "cls_chapter_value": ch_val,
            "cls_show_chapter": show_ch,
            "cls_concept_choices": co_choices,
            "cls_concept_values": co_vals,
            "cls_show_concepts": show_co,
            "cls_depth_hint": depth_hint,
        }

    @staticmethod
    def _format_table_and_choices(
        items: List[Dict[str, Any]],
        ws_names: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[List[Any]], List[str], List[Tuple[str, str]]]:
        """組裝錯題表格列（嚴格維持 0..6 欄相容舊測試，並於第 7、8 欄標示來源與範圍）"""
        rows: List[List[Any]] = []
        ids: List[str] = []
        dropdown_choices: List[Tuple[str, str]] = []
        ws_map = ws_names or {}

        for item in items:
            wid = item["wrong_id"]
            snap = item.get("snapshot") or {}
            subject = item.get("subject") or "未分類科目"
            disp = snap.get("display_number") or item.get("question_id") or ""
            stem_preview = str(snap.get("stem") or "").replace("\n", " ").strip()
            if len(stem_preview) > 36:
                stem_preview = stem_preview[:36].rstrip() + "…"
            title_cell = f"{disp}｜{stem_preview}" if stem_preview else disp
            q_type = snap.get("question_type") or "其他／待確認"
            topic = item.get("topic") or "—"
            wrong_count = int(item.get("wrong_count", 1))
            status = item.get("status") or "待複習"
            last_time = _format_short_time(
                item.get("last_practiced_at") or item.get("last_wrong_at") or item.get("updated_at")
            )
            src_code = item.get("question_source") or "past_exam"
            src_label = "AI 生成" if src_code == "ai_generated" else "原始考古題"
            item_ws = item.get("workspace_id")
            scope_cell = (
                ws_map.get(item_ws, f"資料夾({str(item_ws)[:6]})")
                if item_ws
                else "全域"
            )

            rows.append([
                subject,
                title_cell,
                q_type,
                topic,
                wrong_count,
                status,
                last_time,
                src_label,
                scope_cell,
            ])
            ids.append(wid)
            dropdown_choices.append(
                (f"[{src_label}｜{subject}] {disp}（{status}，錯 {wrong_count} 次）", wid)
            )

        return rows, ids, dropdown_choices

    def _build_detail_outputs(
        self,
        wrong_id: Optional[str],
    ) -> Tuple[Optional[str], str, str, str, str, bool]:
        """依據 wrong_id 自正式後端載入詳情與編輯表單初值"""
        if not wrong_id:
            return None, _render_empty_detail_html(), "待複習", "", "", False

        item = self.wrong_service.get_wrong_question_by_id(wrong_id)
        if item is None:
            return None, _render_empty_detail_html(), "待複習", "", "", False

        resolved = self.practice_service.resolve_question_for_display(
            item["exam_id"], item["question_id"]
        )
        ws_names, _ = self._build_workspace_lookup()
        ws_name = ws_names.get(item.get("workspace_id") or "")
        detail_html = render_wrong_question_detail_html(item, resolved, workspace_name=ws_name)
        return (
            item["wrong_id"],
            detail_html,
            item.get("status", "待複習"),
            item.get("mistake_reason", ""),
            item.get("notes", ""),
            True,
        )

    # ==================== 獨立 needs_review 待複核管理（保留完整歷史鏈） ====================

    def _collect_needs_review_chains(
        self,
        *,
        subject_filter: Optional[str] = None,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
        """彙整目前範圍內尚未解決（最新狀態仍為 needs_review）的待複核紀錄與其完整重批歷史鏈

        規則：
        - 歷史紀錄永遠不覆寫、不刪除；所有紀錄皆完整保存於 PracticeService。
        - 依 regraded_from_record_id 串接同一條作答／重批鏈：
          - 若最新節點 status == 'graded'：視為已解決，移出活躍待複核清單。
          - 若最新節點仍為 status == 'needs_review'：以該最新節點代表該條待處理項目留在清單中，
            並保留整條鏈供詳情區展示重批歷程。
        """
        subj = None if (not subject_filter or subject_filter == ALL_SUBJECTS_LABEL) else subject_filter
        all_ai_recs = self.practice_service.list_practice_records(
            subject=subj,
            question_source="ai_generated",
            workspace_id=workspace_id,
            global_only=global_only,
        )
        by_id: Dict[str, Dict[str, Any]] = {}
        children_by_parent: Dict[str, List[Dict[str, Any]]] = {}
        for r in all_ai_recs:
            rid = str(r.get("practice_record_id") or r.get("record_id") or "").strip()
            if not rid:
                continue
            by_id[rid] = r
            parent_id = str(r.get("regraded_from_record_id") or "").strip()
            if parent_id:
                children_by_parent.setdefault(parent_id, []).append(r)

        def _find_root_id(rec_id: str) -> str:
            cur = rec_id
            seen = {cur}
            while True:
                rec = by_id.get(cur)
                if not rec:
                    return cur
                pid = str(rec.get("regraded_from_record_id") or "").strip()
                if not pid or pid not in by_id or pid in seen:
                    return cur
                seen.add(pid)
                cur = pid

        # 收集所有含 needs_review 的根鏈
        root_groups: Dict[str, List[Dict[str, Any]]] = {}
        for rid, rec in by_id.items():
            root_id = _find_root_id(rid)
            root_groups.setdefault(root_id, []).append(rec)

        active_items: List[Dict[str, Any]] = []
        chains_by_latest_id: Dict[str, List[Dict[str, Any]]] = {}

        for _root_id, group in root_groups.items():
            # 按時間升冪排序構成完整歷程鏈
            group_sorted = sorted(
                group,
                key=lambda x: (
                    str(x.get("created_at") or x.get("answered_at") or ""),
                    str(x.get("practice_record_id") or x.get("record_id") or ""),
                ),
            )
            has_any_nr = any(x.get("status") == "needs_review" for x in group_sorted)
            if not has_any_nr:
                continue
            # 若該鏈已有任一筆最新重批達到 graded，則已解決，不再出現於待複核清單
            if any(x.get("status") == "graded" for x in group_sorted):
                continue
            latest = group_sorted[-1]
            latest_id = str(latest.get("practice_record_id") or latest.get("record_id") or "")
            active_items.append(latest)
            chains_by_latest_id[latest_id] = group_sorted

        active_items.sort(
            key=lambda x: str(x.get("created_at") or x.get("answered_at") or ""),
            reverse=True,
        )
        return active_items, chains_by_latest_id

    def _resolve_question_for_nr_record(self, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sid = str(rec.get("ai_set_id") or "").strip()
        qid = str(rec.get("ai_question_id") or rec.get("question_id") or "").strip()
        if sid and qid:
            q = self.practice_service.get_ai_question(sid, qid)
            if q is not None:
                return q
            return self.practice_service.resolve_question_for_display(f"ai_set_{sid}", qid)
        return None

    def _build_needs_review_view(
        self,
        *,
        subject_filter: str = ALL_SUBJECTS_LABEL,
        workspace_id: Optional[str] = None,
        global_only: bool = False,
        selected_nr_id: Optional[str] = None,
        ws_names: Optional[Dict[str, str]] = None,
        nr_notice_html: str = "",
    ) -> Dict[str, Any]:
        ws_map = ws_names or {}
        active_items, chains_map = self._collect_needs_review_chains(
            subject_filter=subject_filter,
            workspace_id=workspace_id,
            global_only=global_only,
        )

        rows: List[List[Any]] = []
        nr_ids: List[str] = []
        nr_choices: List[Tuple[str, str]] = []

        for rec in active_items:
            rid = str(rec.get("practice_record_id") or rec.get("record_id") or "")
            subj = str(rec.get("subject") or "未分類科目")
            qtype = str(rec.get("question_type") or "題目")
            q_obj = self._resolve_question_for_nr_record(rec)
            stem_txt = str((q_obj or {}).get("stem") or rec.get("question_ref") or "").replace("\n", " ").strip()
            stem_preview = (stem_txt[:30].rstrip() + "…") if len(stem_txt) > 30 else stem_txt
            ans_txt = str(rec.get("user_answer") or "").replace("\n", " ").strip()
            ans_preview = (ans_txt[:24].rstrip() + "…") if len(ans_txt) > 24 else (ans_txt or "（空白）")
            reason_txt = str(rec.get("review_reason") or "需複核").replace("\n", " ").strip()
            reason_preview = (reason_txt[:28].rstrip() + "…") if len(reason_txt) > 28 else reason_txt
            rec_ws = rec.get("workspace_id")
            scope_cell = ws_map.get(rec_ws, f"資料夾({str(rec_ws)[:6]})") if rec_ws else "全域"
            ts_str = _format_short_time(rec.get("created_at") or rec.get("answered_at"))
            chain_len = len(chains_map.get(rid) or [rec])
            regrade_cnt_str = f"已重批 {chain_len - 1} 次" if chain_len > 1 else "首次作答"

            rows.append([subj, qtype, stem_preview, ans_preview, reason_preview, scope_cell, ts_str, regrade_cnt_str])
            nr_ids.append(rid)
            nr_choices.append((f"[{subj} · {qtype}] {stem_preview}（{regrade_cnt_str}）", rid))

        resolved_sel_nr = selected_nr_id if selected_nr_id in nr_ids else None
        if resolved_sel_nr:
            sel_rec = next(
                r for r in active_items
                if str(r.get("practice_record_id") or r.get("record_id") or "") == resolved_sel_nr
            )
            sel_q = self._resolve_question_for_nr_record(sel_rec)
            nr_detail_html = render_needs_review_detail_html(
                sel_rec,
                sel_q,
                history_chain=chains_map.get(resolved_sel_nr),
                workspace_name=ws_map.get(sel_rec.get("workspace_id") or ""),
                active_count=len(active_items),
            )
            has_nr_sel = True
        else:
            nr_detail_html = render_needs_review_detail_html(None, None, active_count=len(active_items))
            has_nr_sel = False

        return {
            "nr_active_count": len(active_items),
            "nr_table_rows": rows,
            "nr_visible_ids": nr_ids,
            "nr_dropdown_choices": nr_choices,
            "selected_nr_id": resolved_sel_nr,
            "nr_detail_html": nr_detail_html,
            "has_nr_selection": has_nr_sel,
            "nr_notice_html": nr_notice_html,
        }

    def select_needs_review_by_id(
        self,
        record_id: Optional[str],
        *,
        subject_filter: str = ALL_SUBJECTS_LABEL,
        scope_filter: str = SCOPE_ALL_VALUE,
    ) -> Dict[str, Any]:
        ws_names, _ = self._build_workspace_lookup()
        ws_id, global_only = self._parse_scope_filter(scope_filter)
        return self._build_needs_review_view(
            subject_filter=subject_filter,
            workspace_id=ws_id,
            global_only=global_only,
            selected_nr_id=record_id,
            ws_names=ws_names,
            nr_notice_html="",
        )

    def select_needs_review_by_row(
        self,
        row_index: Optional[int],
        visible_nr_ids: List[str],
        *,
        subject_filter: str = ALL_SUBJECTS_LABEL,
        scope_filter: str = SCOPE_ALL_VALUE,
    ) -> Dict[str, Any]:
        if row_index is None or not visible_nr_ids or row_index < 0 or row_index >= len(visible_nr_ids):
            return self.select_needs_review_by_id(
                None, subject_filter=subject_filter, scope_filter=scope_filter
            )
        return self.select_needs_review_by_id(
            visible_nr_ids[row_index],
            subject_filter=subject_filter,
            scope_filter=scope_filter,
        )

    def regrade_needs_review_record(
        self,
        selected_nr_id: Optional[str],
        *,
        subject_filter: str = ALL_SUBJECTS_LABEL,
        status_filter: str = ALL_STATUSES_LABEL,
        qtype_filter: str = ALL_QTYPES_LABEL,
        source_filter: str = ALL_SOURCES_LABEL,
        scope_filter: str = SCOPE_ALL_VALUE,
        selected_wrong_id: Optional[str] = None,
        ai_source_label: str = AI_SOURCE_PLATFORM_LABEL,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """單筆重新批改待複核紀錄（嚴格呼叫 PracticeService.regrade_ai_practice_record，保留原歷史）"""
        if not selected_nr_id:
            return self.refresh_view(
                subject_filter=subject_filter,
                status_filter=status_filter,
                qtype_filter=qtype_filter,
                selected_wrong_id=selected_wrong_id,
                source_filter=source_filter,
                scope_filter=scope_filter,
                selected_nr_id=None,
                nr_notice_html=_render_notice_html("請先選取一筆待複核紀錄再執行重新批改。", "warning"),
                ai_session_id=ai_session_id,
            )

        ai_source = self._parse_ai_source(ai_source_label)
        if self.ai_session_store is not None:
            resolved_ai = self.ai_session_store.resolve_call_params(
                ai_session_id,
                explicit_ai_source=ai_source,
                explicit_provider=provider,
                explicit_model=model,
                explicit_personal_key=personal_key,
            )
            ai_source = resolved_ai["ai_source"]
            eff_provider = resolved_ai["provider"]
            eff_model = resolved_ai["model"]
            eff_personal_key = resolved_ai["personal_key"]
        else:
            eff_provider = provider if ai_source == "personal" else None
            eff_model = model if ai_source == "personal" else None
            eff_personal_key = personal_key if ai_source == "personal" else None

        sub_id = str(uuid.uuid4())
        try:
            res = self.practice_service.regrade_ai_practice_record(
                selected_nr_id,
                submission_id=sub_id,
                ai_source=ai_source,
                provider=eff_provider,
                model=eff_model,
                personal_key=eff_personal_key,
                auto_add_to_wrong_book=True,
            )
        except PracticeServiceError as exc:
            return self.refresh_view(
                subject_filter=subject_filter,
                status_filter=status_filter,
                qtype_filter=qtype_filter,
                selected_wrong_id=selected_wrong_id,
                source_filter=source_filter,
                scope_filter=scope_filter,
                selected_nr_id=selected_nr_id,
                nr_notice_html=_render_notice_html(
                    f"重新批改未完成（原紀錄保留於待複核清單，未判定為答錯）：{_sanitize_error_text(exc, eff_personal_key)}",
                    "warning",
                ),
                ai_session_id=ai_session_id,
            )
        except Exception as exc:
            return self.refresh_view(
                subject_filter=subject_filter,
                status_filter=status_filter,
                qtype_filter=qtype_filter,
                selected_wrong_id=selected_wrong_id,
                source_filter=source_filter,
                scope_filter=scope_filter,
                selected_nr_id=selected_nr_id,
                nr_notice_html=_render_notice_html(
                    f"重新批改發生異常（原紀錄保留於待複核清單，未判定為答錯）：{_sanitize_error_text(exc, eff_personal_key)}",
                    "error",
                ),
                ai_session_id=ai_session_id,
            )

        new_rec = res["record"]
        new_id = str(new_rec.get("practice_record_id") or new_rec.get("record_id") or "")
        new_status = new_rec.get("status")
        is_correct = new_rec.get("is_correct")
        score = new_rec.get("score")
        max_score = new_rec.get("max_score", 100.0)
        score_str = f"{score:g}/{max_score:g} 分" if isinstance(score, (int, float)) else ""

        if new_status == "graded" and is_correct is True:
            nr_notice = _render_notice_html(
                f"重新批改完成：答對（{score_str}）。此筆待複核已解決並自待複核清單移除，完整歷史紀錄均已保留。",
                "success",
            )
            next_nr_sel = None
        elif new_status == "graded" and is_correct is False:
            wrong_added = res.get("wrong_question") is not None
            suffix = "已由服務層自動收錄至上方正式錯題清單" if wrong_added else "已完成批改記錄"
            nr_notice = _render_notice_html(
                f"重新批改完成：答錯（{score_str}），{suffix}，並已自待複核清單移除（完整歷史紀錄均已保留）。",
                "warning",
            )
            next_nr_sel = None
        else:
            reason = str(new_rec.get("review_reason") or "目前仍無法可靠自動判定").strip()
            nr_notice = _render_notice_html(
                f"重新批改結果仍為待複核（未判定為答錯），繼續保留於待複核清單並已保存本次重批歷史。原因：{reason}",
                "warning",
            )
            next_nr_sel = new_id or selected_nr_id

        return self.refresh_view(
            subject_filter=subject_filter,
            status_filter=status_filter,
            qtype_filter=qtype_filter,
            selected_wrong_id=selected_wrong_id,
            source_filter=source_filter,
            scope_filter=scope_filter,
            selected_nr_id=next_nr_sel,
            nr_notice_html=nr_notice,
            ai_session_id=ai_session_id,
        )

    # ==================== 主刷新與正式錯題管理 ====================

    def refresh_view(
        self,
        subject_filter: str = ALL_SUBJECTS_LABEL,
        status_filter: str = ALL_STATUSES_LABEL,
        qtype_filter: str = ALL_QTYPES_LABEL,
        selected_wrong_id: Optional[str] = None,
        notice_html: str = "",
        *,
        source_filter: str = ALL_SOURCES_LABEL,
        scope_filter: str = SCOPE_ALL_VALUE,
        chapter_id_filter: str = ALL_CHAPTERS_VALUE,
        concept_id_filter: str = ALL_CONCEPTS_VALUE,
        selected_nr_id: Optional[str] = None,
        nr_notice_html: str = "",
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """自正式資料來源重新載入錯題清單、多維篩選選項、統計、詳情與獨立待複核區"""
        ws_names, scope_choices = self._build_workspace_lookup()
        valid_scope_vals = {val for _, val in scope_choices}
        safe_scope = scope_filter if scope_filter in valid_scope_vals else SCOPE_ALL_VALUE
        ws_id, global_only = self._parse_scope_filter(safe_scope)

        safe_source = source_filter if source_filter in SOURCE_FILTER_MAP else ALL_SOURCES_LABEL
        subject_choices, qtype_choices = self._collect_filter_choices(
            workspace_id=ws_id, global_only=global_only
        )
        safe_subj = subject_filter if subject_filter in subject_choices else ALL_SUBJECTS_LABEL
        safe_status = status_filter if status_filter in (ALL_STATUSES_LABEL, *VALID_WRONG_STATUSES) else ALL_STATUSES_LABEL
        safe_qtype = qtype_filter if qtype_filter in qtype_choices else ALL_QTYPES_LABEL

        chapter_choices, concept_choices = self._collect_taxonomy_filter_choices(
            subject_filter=safe_subj, workspace_id=ws_id, global_only=global_only
        )
        valid_ch_vals = {v for _, v in chapter_choices}
        valid_co_vals = {v for _, v in concept_choices}
        safe_ch = chapter_id_filter if chapter_id_filter in valid_ch_vals else ALL_CHAPTERS_VALUE
        safe_co = concept_id_filter if concept_id_filter in valid_co_vals else ALL_CONCEPTS_VALUE

        stats = self.wrong_service.get_summary_stats(
            workspace_id=ws_id,
            global_only=global_only,
        )
        scoped_all = self.wrong_service.list_wrong_questions(
            workspace_id=ws_id,
            global_only=global_only,
        )
        ai_cnt = sum(1 for x in scoped_all if (x.get("question_source") or "past_exam") == "ai_generated")
        past_cnt = len(scoped_all) - ai_cnt

        items = self._query_filtered_items(
            safe_subj,
            safe_status,
            safe_qtype,
            source_filter=safe_source,
            workspace_id=ws_id,
            global_only=global_only,
            chapter_id_filter=safe_ch,
            concept_id_filter=safe_co,
        )
        rows, visible_ids, dropdown_choices = self._format_table_and_choices(items, ws_names=ws_names)

        resolved_selected = selected_wrong_id if selected_wrong_id in visible_ids else None
        sel_id, detail_html, edit_status, edit_reason, edit_notes, has_selection = (
            self._build_detail_outputs(resolved_selected)
        )
        cls_state = self.get_wrong_classification_editor_state(sel_id)

        nr_view = self._build_needs_review_view(
            subject_filter=safe_subj,
            workspace_id=ws_id,
            global_only=global_only,
            selected_nr_id=selected_nr_id,
            ws_names=ws_names,
            nr_notice_html=nr_notice_html,
        )

        return {
            "summary_html": _render_summary_html(
                stats,
                ai_count=ai_cnt,
                past_exam_count=past_cnt,
                active_needs_review_count=nr_view["nr_active_count"],
            ),
            "source_value": safe_source,
            "scope_choices": scope_choices,
            "scope_value": safe_scope,
            "subject_choices": subject_choices,
            "subject_value": safe_subj,
            "chapter_choices": chapter_choices,
            "chapter_value": safe_ch,
            "show_chapter_filter": len(chapter_choices) > 1,
            "concept_choices": concept_choices,
            "concept_value": safe_co,
            "show_concept_filter": len(concept_choices) > 1,
            "status_value": safe_status,
            "qtype_choices": qtype_choices,
            "qtype_value": safe_qtype,
            "table_rows": rows,
            "visible_ids": visible_ids,
            "dropdown_choices": dropdown_choices,
            "selected_wrong_id": sel_id,
            "empty_notice_html": _render_empty_list_notice_html(stats["total"], len(items)),
            "detail_html": detail_html,
            "edit_status": edit_status,
            "edit_reason": edit_reason,
            "edit_notes": edit_notes,
            "has_selection": has_selection,
            "action_notice_html": notice_html,
            "pending_delete_id": None,
            "nr_ai_status_html": self.get_ai_status_html(ai_session_id),
            **cls_state,
            **nr_view,
        }

    def select_wrong_by_id(self, wrong_id: Optional[str]) -> Dict[str, Any]:
        """切換選取指定錯題（不修改任何既有資料，並清除先前刪除確認狀態）"""
        sel_id, detail_html, edit_status, edit_reason, edit_notes, has_selection = (
            self._build_detail_outputs(wrong_id)
        )
        cls_state = self.get_wrong_classification_editor_state(sel_id)
        return {
            "selected_wrong_id": sel_id,
            "detail_html": detail_html,
            "edit_status": edit_status,
            "edit_reason": edit_reason,
            "edit_notes": edit_notes,
            "has_selection": has_selection,
            "action_notice_html": "",
            "pending_delete_id": None,
            **cls_state,
        }

    def save_classification_edit(
        self,
        selected_wrong_id: Optional[str],
        *,
        subject_id: Optional[str],
        chapter_id: Optional[str] = CLS_EDIT_NONE_VALUE,
        concept_ids: Optional[List[str]] = None,
        subject_filter: str = ALL_SUBJECTS_LABEL,
        status_filter: str = ALL_STATUSES_LABEL,
        qtype_filter: str = ALL_QTYPES_LABEL,
        source_filter: str = ALL_SOURCES_LABEL,
        scope_filter: str = SCOPE_ALL_VALUE,
        chapter_id_filter: str = ALL_CHAPTERS_VALUE,
        concept_id_filter: str = ALL_CONCEPTS_VALUE,
    ) -> Dict[str, Any]:
        """使用者手動修改錯題正式分類（保留 classification_history 並鎖定避免被自動覆蓋）"""
        if not selected_wrong_id:
            return self.refresh_view(
                subject_filter=subject_filter,
                status_filter=status_filter,
                qtype_filter=qtype_filter,
                selected_wrong_id=None,
                notice_html=_render_notice_html("請先選取一筆錯題再修改分類。", "warning"),
                source_filter=source_filter,
                scope_filter=scope_filter,
                chapter_id_filter=chapter_id_filter,
                concept_id_filter=concept_id_filter,
            )
        if not subject_id or subject_id == CLS_EDIT_NONE_VALUE:
            return self.refresh_view(
                subject_filter=subject_filter,
                status_filter=status_filter,
                qtype_filter=qtype_filter,
                selected_wrong_id=selected_wrong_id,
                notice_html=_render_notice_html("請選擇一個有效的正式科目以更新分類。", "warning"),
                source_filter=source_filter,
                scope_filter=scope_filter,
                chapter_id_filter=chapter_id_filter,
                concept_id_filter=concept_id_filter,
            )
        clear_ch = (not chapter_id or chapter_id == CLS_EDIT_NONE_VALUE)
        clean_cids = [str(c).strip() for c in (concept_ids or []) if str(c).strip()]
        try:
            self.wrong_service.update_wrong_classification(
                selected_wrong_id,
                subject_id=subject_id,
                chapter_id=None if clear_ch else chapter_id,
                concept_ids=clean_cids,
                clear_chapter=clear_ch,
                clear_concepts=(len(clean_cids) == 0),
            )
            notice = _render_notice_html("已儲存錯題分類變更並記錄修改歷程（已鎖定，不會被自動覆蓋）。", "success")
        except WrongQuestionServiceError as exc:
            notice = _render_notice_html(f"修改錯題分類失敗：{exc}", "error")
        return self.refresh_view(
            subject_filter=subject_filter,
            status_filter=status_filter,
            qtype_filter=qtype_filter,
            selected_wrong_id=selected_wrong_id,
            notice_html=notice,
            source_filter=source_filter,
            scope_filter=scope_filter,
            chapter_id_filter=chapter_id_filter,
            concept_id_filter=concept_id_filter,
        )

    def select_wrong_by_row(
        self,
        row_index: Optional[int],
        visible_ids: List[str],
    ) -> Dict[str, Any]:
        if row_index is None or not visible_ids or row_index < 0 or row_index >= len(visible_ids):
            return self.select_wrong_by_id(None)
        return self.select_wrong_by_id(visible_ids[row_index])

    def save_edit(
        self,
        selected_wrong_id: Optional[str],
        status: str,
        mistake_reason: str,
        notes: str,
        subject_filter: str,
        status_filter: str,
        qtype_filter: str,
        source_filter: str = ALL_SOURCES_LABEL,
        scope_filter: str = SCOPE_ALL_VALUE,
    ) -> Dict[str, Any]:
        """保存目前選取錯題的複習狀態、錯因與個人筆記（嚴格透過 WrongQuestionService）"""
        if not selected_wrong_id:
            return self.refresh_view(
                subject_filter=subject_filter,
                status_filter=status_filter,
                qtype_filter=qtype_filter,
                selected_wrong_id=None,
                notice_html=_render_notice_html("請先選取一筆錯題，再進行修改與儲存。", "warning"),
                source_filter=source_filter,
                scope_filter=scope_filter,
            )
        try:
            self.wrong_service.update_wrong_question(
                selected_wrong_id,
                mistake_reason=mistake_reason,
                notes=notes,
                status=status,
            )
            notice = _render_notice_html("已儲存錯題狀態、錯誤原因與個人筆記。", "success")
        except WrongQuestionServiceError as exc:
            notice = _render_notice_html(f"儲存失敗：{exc}", "error")
        return self.refresh_view(
            subject_filter=subject_filter,
            status_filter=status_filter,
            qtype_filter=qtype_filter,
            selected_wrong_id=selected_wrong_id,
            notice_html=notice,
            source_filter=source_filter,
            scope_filter=scope_filter,
        )

    def request_delete(self, selected_wrong_id: Optional[str]) -> Dict[str, Any]:
        if not selected_wrong_id:
            return {
                "pending_delete_id": None,
                "show_confirm": False,
                "action_notice_html": _render_notice_html("請先選取要刪除的錯題。", "warning"),
            }
        item = self.wrong_service.get_wrong_question_by_id(selected_wrong_id)
        if item is None:
            return {
                "pending_delete_id": None,
                "show_confirm": False,
                "action_notice_html": _render_notice_html("找不到該錯題紀錄，可能已被刪除。", "error"),
            }
        disp = (item.get("snapshot") or {}).get("display_number") or item.get("question_id", "")
        return {
            "pending_delete_id": selected_wrong_id,
            "show_confirm": True,
            "action_notice_html": _render_notice_html(
                f"確認要自錯題本移除「{disp}」嗎？此操作不會刪除原始考卷、AI 題組或歷史練習紀錄。",
                "warning",
            ),
        }

    def confirm_delete(
        self,
        pending_delete_id: Optional[str],
        selected_wrong_id: Optional[str],
        subject_filter: str,
        status_filter: str,
        qtype_filter: str,
        source_filter: str = ALL_SOURCES_LABEL,
        scope_filter: str = SCOPE_ALL_VALUE,
    ) -> Dict[str, Any]:
        if not pending_delete_id or pending_delete_id != selected_wrong_id:
            return self.refresh_view(
                subject_filter=subject_filter,
                status_filter=status_filter,
                qtype_filter=qtype_filter,
                selected_wrong_id=selected_wrong_id,
                notice_html=_render_notice_html("刪除目標已變更或逾時，已取消操作。", "warning"),
                source_filter=source_filter,
                scope_filter=scope_filter,
            )
        try:
            self.wrong_service.delete_wrong_question(pending_delete_id)
            notice = _render_notice_html(
                "已從錯題本移除該筆紀錄（原始考卷、原始題目與練習紀錄均完整保留）。",
                "success",
            )
        except WrongQuestionNotFoundError:
            notice = _render_notice_html("該錯題紀錄已不存在。", "warning")
        except WrongQuestionServiceError as exc:
            notice = _render_notice_html(f"刪除失敗：{exc}", "error")
        return self.refresh_view(
            subject_filter=subject_filter,
            status_filter=status_filter,
            qtype_filter=qtype_filter,
            selected_wrong_id=None,
            notice_html=notice,
            source_filter=source_filter,
            scope_filter=scope_filter,
        )

    def prepare_retry_target(self, selected_wrong_id: Optional[str]) -> Dict[str, Any]:
        """驗證並準備跳轉至「個人化練習」之精確重練目標（支援原始考古題與 AI 生成題目快照重練）"""
        if not selected_wrong_id:
            return {
                "ok": False,
                "wrong_id": None,
                "question_ref": None,
                "notice_html": _render_notice_html("請先選取一筆錯題。", "warning"),
            }
        item = self.wrong_service.get_wrong_question_by_id(selected_wrong_id)
        if item is None:
            return {
                "ok": False,
                "wrong_id": None,
                "question_ref": None,
                "notice_html": _render_notice_html("找不到該錯題紀錄，可能已被刪除。", "error"),
            }
        disp = (item.get("snapshot") or {}).get("display_number") or item.get("question_id", "")
        return {
            "ok": True,
            "wrong_id": item["wrong_id"],
            "question_ref": item["question_ref"],
            "notice_html": _render_notice_html(
                f"正在將「{disp}」帶入「個人化練習」進行指定重練。", "info"
            ),
        }

    def handle_retry_entry_click(self, selected_wrong_id: Optional[str]) -> str:
        return self.prepare_retry_target(selected_wrong_id)["notice_html"]

    def apply_diagnosis_filter_target(
        self,
        payload: Optional[Dict[str, Any]],
        *,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """套用由「學習診斷」跨頁傳遞之篩選條件與指定錯題"""
        data = payload if isinstance(payload, dict) else {}
        ws_id = str(data.get("workspace_id") or "").strip() or None
        scope_val = ws_id if ws_id else SCOPE_GLOBAL_VALUE
        subj_val = str(data.get("subject") or "").strip() or ALL_SUBJECTS_LABEL
        ch_id = str(data.get("chapter_id") or "").strip() or ALL_CHAPTERS_VALUE
        co_id = str(data.get("concept_id") or "").strip() or ALL_CONCEPTS_VALUE
        target_wid = str(data.get("selected_wrong_id") or "").strip() or None
        hint = str(data.get("concept_hint") or "").strip()
        notice = _render_notice_html(
            f"已由「學習診斷」切換至相關錯題（焦點：{hint}）。" if hint else "已由「學習診斷」切換至相關錯題。",
            "info",
        )
        return self.refresh_view(
            subject_filter=subj_val,
            status_filter=ALL_STATUSES_LABEL,
            qtype_filter=ALL_QTYPES_LABEL,
            selected_wrong_id=target_wid,
            notice_html=notice,
            source_filter=ALL_SOURCES_LABEL,
            scope_filter=scope_val,
            chapter_id_filter=ch_id,
            concept_id_filter=co_id,
            ai_session_id=ai_session_id,
        )


def _get_provider_models(provider_name: str) -> Tuple[List[str], str]:
    try:
        p_cls = LLMClient.get_provider(provider_name)
        models = list(p_cls.AVAILABLE_MODELS) or [p_cls.DEFAULT_MODEL]
        return models, p_cls.DEFAULT_MODEL
    except Exception:
        return ["gpt-6-luna"], "gpt-6-luna"


def render_mistakes_page(
    app_blocks: Optional[gr.Blocks] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_name: str = "錯題管理",
    controller: Optional[MistakesController] = None,
    practice_target_state: Optional[gr.State] = None,
    practice_page_name: str = "個人化練習",
    mistakes_filter_state: Optional[gr.State] = None,
    page_enter_token: Optional[gr.State] = None,
    ai_session_id_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
):
    """渲染 StudyFlow 錯題管理與待複核（needs_review）管理頁面"""
    ctrl = controller if controller is not None else MistakesController()
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)

    def _build_empty_refresh_view(
        *,
        notice_html: str = "",
        nr_notice_html: str = "",
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "summary_html": _render_summary_html(
                {"total": 0, "pending": 0, "reviewing": 0, "mastered": 0},
                ai_count=0,
                past_exam_count=0,
                active_needs_review_count=0,
            ),
            "source_value": ALL_SOURCES_LABEL,
            "scope_choices": [(SCOPE_ALL_LABEL, SCOPE_ALL_VALUE)],
            "scope_value": SCOPE_ALL_VALUE,
            "subject_choices": [ALL_SUBJECTS_LABEL],
            "subject_value": ALL_SUBJECTS_LABEL,
            "chapter_choices": [(ALL_CHAPTERS_LABEL, ALL_CHAPTERS_VALUE)],
            "chapter_value": ALL_CHAPTERS_VALUE,
            "show_chapter_filter": False,
            "concept_choices": [(ALL_CONCEPTS_LABEL, ALL_CONCEPTS_VALUE)],
            "concept_value": ALL_CONCEPTS_VALUE,
            "show_concept_filter": False,
            "status_value": ALL_STATUSES_LABEL,
            "qtype_choices": [ALL_QTYPES_LABEL],
            "qtype_value": ALL_QTYPES_LABEL,
            "table_rows": [],
            "visible_ids": [],
            "dropdown_choices": [],
            "selected_wrong_id": None,
            "empty_notice_html": _render_empty_list_notice_html(0, 0),
            "detail_html": "<div style='padding: 20px; text-align: center; color: #94A3B8;'>請先從上方選取一題錯題查看詳情。</div>",
            "edit_status": "待複習",
            "edit_reason": "",
            "edit_notes": "",
            "has_selection": False,
            "action_notice_html": notice_html,
            "pending_delete_id": None,
            "cls_subject_choices": [("維持原分類／未指定", CLS_EDIT_NONE_VALUE)],
            "cls_subject_value": CLS_EDIT_NONE_VALUE,
            "cls_chapter_choices": [("未指定章節", CLS_EDIT_NONE_VALUE)],
            "cls_chapter_value": CLS_EDIT_NONE_VALUE,
            "cls_show_chapter": False,
            "cls_concept_choices": [],
            "cls_concept_values": [],
            "cls_show_concepts": False,
            "cls_enabled": False,
            "nr_active_count": 0,
            "nr_table_rows": [],
            "nr_visible_ids": [],
            "nr_dropdown_choices": [],
            "selected_nr_id": None,
            "nr_detail_html": render_needs_review_detail_html(None, None, active_count=0),
            "has_nr_selection": False,
            "nr_notice_html": nr_notice_html,
            "nr_ai_status_html": ctrl.get_ai_status_html(ai_session_id),
        }

    def _build_empty_select_view(notice_html: str = "") -> Dict[str, Any]:
        return {
            "selected_wrong_id": None,
            "detail_html": "<div style='padding: 20px; text-align: center; color: #94A3B8;'>請先從上方選取一題錯題查看詳情。</div>",
            "edit_status": "待複習",
            "edit_reason": "",
            "edit_notes": "",
            "has_selection": False,
            "cls_subject_choices": [("維持原分類／未指定", CLS_EDIT_NONE_VALUE)],
            "cls_subject_value": CLS_EDIT_NONE_VALUE,
            "cls_chapter_choices": [("未指定章節", CLS_EDIT_NONE_VALUE)],
            "cls_chapter_value": CLS_EDIT_NONE_VALUE,
            "cls_show_chapter": False,
            "cls_concept_choices": [],
            "cls_concept_values": [],
            "cls_show_concepts": False,
            "cls_enabled": False,
            "action_notice_html": notice_html,
        }

    def _build_empty_nr_select_view(nr_notice_html: str = "") -> Dict[str, Any]:
        return {
            "selected_nr_id": None,
            "has_nr_selection": False,
            "nr_notice_html": nr_notice_html,
            "nr_detail_html": render_needs_review_detail_html(None, None, active_count=0),
        }

    def _resolve_scoped_ctrl(
        ident: Optional[Dict[str, Any]],
        callback_name: str,
    ) -> Tuple[Optional[MistakesController], Optional[Dict[str, Any]]]:
        """依伺服器端 auth_identity_state 建立單次請求專屬的 MistakesController，絕不退回全域 data/local/。"""
        from src.data.user_storage_context import (
            build_user_practice_stack,
            describe_identity_for_log,
        )
        diag = describe_identity_for_log(ident)
        stack = build_user_practice_stack(ident)
        if stack is None:
            logger.info(
                "[ISOLATION_DIAG] page=mistakes callback=%s identity_present=%s identity_type=%s "
                "guest_session_valid=%s storage_scope=%s action=deny_global_fallback",
                callback_name,
                diag["identity_present"],
                diag["identity_type"],
                diag["guest_session_valid"],
                diag["storage_scope"],
            )
            return None, None
        scoped = MistakesController(
            wrong_service=stack["wrong_service"],
            practice_service=stack["practice_service"],
            workspace_service=stack["workspace_service"],
            taxonomy_service=stack["taxonomy_service"],
            llm_client=ctrl._llm_client,
            ai_session_store=ctrl.ai_session_store,
        )
        wrong_cnt = len(stack["wrong_service"].list_wrong_questions())
        rec_cnt = len(stack["practice_service"].list_practice_records())
        ws_cnt = len(stack["workspace_service"].list_workspaces(include_deleted=False, include_archived=False))
        logger.info(
            "[ISOLATION_DIAG] page=mistakes callback=%s identity_present=%s identity_type=%s "
            "guest_session_valid=%s storage_scope=%s wrong_dir=%s practice_dir=%s workspace_dir=%s "
            "counts=(wrong=%d,practice=%d,ws=%d)",
            callback_name,
            diag["identity_present"],
            diag["identity_type"],
            diag["guest_session_valid"],
            diag["storage_scope"],
            os.path.basename(os.path.dirname(stack["paths"]["wrong_file"])),
            os.path.basename(os.path.dirname(stack["paths"]["records_file"])),
            os.path.basename(stack["paths"]["workspaces_dir"]),
            wrong_cnt,
            rec_cnt,
            ws_cnt,
        )
        return scoped, stack

    # 建構期不讀取全域錯題資料，改由 page_enter_token 依當前身分載入
    init_view = _build_empty_refresh_view()
    init_models, init_default_model = _get_provider_models("openai")
    use_central_ai_settings = ctrl.ai_session_store is not None

    with gr.Column(visible=False) as page_container:
        local_ai_sid_state = ai_session_id_state if ai_session_id_state is not None else gr.State(value="")
        # 輕量識別 State（絕不保存整份正式錯題資料或 personal_key）
        selected_wrong_id_state = gr.State(value=None)
        visible_wrong_ids_state = gr.State(value=init_view["visible_ids"])
        pending_delete_id_state = gr.State(value=None)
        selected_nr_id_state = gr.State(value=None)
        visible_nr_ids_state = gr.State(value=init_view["nr_visible_ids"])

        # 頁首標題
        gr.HTML("""
        <div class="sf-card" style="margin-bottom:14px;">
            <h2 style="font-size:20px; font-weight:700; margin:0 0 4px 0; color:#0F172A;">錯題管理</h2>
            <p style="margin:0; font-size:13px; color:#64748B;">
                集中追蹤 AI 個人化練習與原始考古題的錯題、檢視完整批改解析與教材出處，並獨立管理待複核（needs_review）作答紀錄。
            </p>
        </div>
        """)

        # 統計摘要列
        summary_html = gr.HTML(value=init_view["summary_html"])

        # 區塊 A：正式錯題清單與多維篩選
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header">
                <h3 class="sf-card-title">正式錯題清單</h3>
                <span style="font-size:12px; color:#64748B;">僅包含已確定答錯之題目；點選列項目或使用下拉選單檢視詳情</span>
            </div>
            """)

            with gr.Row():
                source_filter = gr.Dropdown(
                    label="題目來源",
                    choices=[ALL_SOURCES_LABEL, SOURCE_AI_LABEL, SOURCE_PAST_EXAM_LABEL],
                    value=init_view["source_value"],
                    interactive=True,
                    scale=2,
                )
                scope_filter = gr.Dropdown(
                    label="範圍（全域 / Workspace）",
                    choices=init_view["scope_choices"],
                    value=init_view["scope_value"],
                    interactive=True,
                    visible=False,
                    scale=2,
                )
                subject_filter = gr.Dropdown(
                    label="科目",
                    choices=init_view["subject_choices"],
                    value=init_view["subject_value"],
                    interactive=True,
                    scale=2,
                )
                status_filter = gr.Dropdown(
                    label="複習狀態",
                    choices=[ALL_STATUSES_LABEL, *VALID_WRONG_STATUSES],
                    value=init_view["status_value"],
                    interactive=True,
                    scale=2,
                )
                qtype_filter = gr.Dropdown(
                    label="題型",
                    choices=init_view["qtype_choices"],
                    value=init_view["qtype_value"],
                    interactive=True,
                    scale=2,
                )
                refresh_btn = gr.Button("重新整理", variant="secondary", scale=1)

            with gr.Row():
                chapter_filter = gr.Dropdown(
                    label="章節篩選（選填）",
                    choices=init_view["chapter_choices"],
                    value=init_view["chapter_value"],
                    visible=init_view["show_chapter_filter"],
                    interactive=True,
                    scale=2,
                )
                concept_filter = gr.Dropdown(
                    label="概念篩選（選填）",
                    choices=init_view["concept_choices"],
                    value=init_view["concept_value"],
                    visible=init_view["show_concept_filter"],
                    interactive=True,
                    scale=2,
                )

            mistakes_table = gr.Dataframe(
                headers=["科目", "題號／題目", "題型", "考點", "錯誤次數", "複習狀態", "最近作答時間", "來源", "範圍"],
                datatype=["str", "str", "str", "str", "number", "str", "str", "str", "str"],
                value=init_view["table_rows"],
                interactive=False,
                wrap=True,
            )

            empty_list_notice = gr.HTML(value=init_view["empty_notice_html"])

            selected_wrong_dropdown = gr.Dropdown(
                label="選取錯題檢視與編輯",
                choices=init_view["dropdown_choices"],
                value=None,
                interactive=True,
            )

        # 區塊 B：錯題詳情與複習管理
        with gr.Row():
            with gr.Column(scale=3):
                detail_html = gr.HTML(value=init_view["detail_html"])

            with gr.Column(scale=2):
                with gr.Group(elem_classes=["sf-card"]):
                    gr.HTML("""
                    <div class="sf-card-header">
                        <h3 class="sf-card-title">錯題檢討與複習操作</h3>
                    </div>
                    """)

                    edit_status_dropdown = gr.Dropdown(
                        label="複習狀態",
                        choices=list(VALID_WRONG_STATUSES),
                        value="待複習",
                        interactive=False,
                    )
                    edit_reason_input = gr.Textbox(
                        label="錯誤原因",
                        placeholder="例如：條件機率分母代錯、忽略不放回抽樣條件",
                        lines=2,
                        interactive=False,
                    )
                    edit_notes_input = gr.Textbox(
                        label="個人筆記",
                        placeholder="記錄解題關鍵、對應教材頁碼或提醒事項",
                        lines=4,
                        interactive=False,
                    )

                    with gr.Row():
                        save_edit_btn = gr.Button("儲存修改", variant="primary", interactive=False)
                        retry_entry_btn = gr.Button("重新練習", variant="secondary", interactive=False)

                    with gr.Row():
                        delete_btn = gr.Button("刪除錯題", variant="stop", interactive=False)

                    with gr.Row(visible=False) as delete_confirm_row:
                        confirm_delete_btn = gr.Button("確認刪除", variant="stop")
                        cancel_delete_btn = gr.Button("取消", variant="secondary")

                    with gr.Accordion("修改錯題分類（選填，保留修改歷程）", open=False):
                        cls_subject_dd = gr.Dropdown(
                            label="所屬正式科目（限同工作區）",
                            choices=init_view["cls_subject_choices"],
                            value=init_view["cls_subject_value"],
                            interactive=init_view["cls_enabled"],
                        )
                        cls_chapter_dd = gr.Dropdown(
                            label="所屬章節（章節／完整模式）",
                            choices=init_view["cls_chapter_choices"],
                            value=init_view["cls_chapter_value"],
                            visible=init_view["cls_show_chapter"],
                            interactive=init_view["cls_enabled"],
                        )
                        cls_concepts_cbg = gr.CheckboxGroup(
                            label="核心概念（完整模式）",
                            choices=init_view["cls_concept_choices"],
                            value=init_view["cls_concept_values"],
                            visible=init_view["cls_show_concepts"],
                            interactive=init_view["cls_enabled"],
                        )
                        save_cls_btn = gr.Button(
                            "儲存分類變更", variant="secondary", interactive=init_view["cls_enabled"]
                        )

                    action_notice_html = gr.HTML(value="")

        # 區塊 C：獨立之待複核（needs_review）管理區（與正式錯題清單完全分開）
        with gr.Group(elem_classes=["sf-card"], elem_id="sf-needs-review-section"):
            gr.HTML("""
            <div class="sf-card-header">
                <h3 class="sf-card-title">待複核紀錄（needs_review）</h3>
                <span style="font-size:12px; color:#92400E;">獨立於正式錯題本：未計入答錯、不影響正確率；可檢視原答並執行單筆重新批改</span>
            </div>
            """)

            nr_table = gr.Dataframe(
                headers=["科目", "題型", "題目摘要", "學生作答摘要", "複核原因", "範圍", "作答時間", "重批紀錄"],
                datatype=["str", "str", "str", "str", "str", "str", "str", "str"],
                value=init_view["nr_table_rows"],
                interactive=False,
                wrap=True,
            )

            with gr.Row():
                selected_nr_dropdown = gr.Dropdown(
                    label="選取待複核紀錄",
                    choices=init_view["nr_dropdown_choices"],
                    value=None,
                    interactive=True,
                    scale=3,
                )
                regrade_nr_btn = gr.Button(
                    "重新批改此筆作答",
                    variant="primary",
                    interactive=False,
                    scale=1,
                )

            nr_ai_status_html = gr.HTML(value=init_view["nr_ai_status_html"])

            with gr.Accordion(
                "重新批改 AI 服務設定（預設收合）",
                open=False,
                visible=(not use_central_ai_settings),
                elem_classes=["sf-settings-accordion"],
            ):
                with gr.Row():
                    nr_ai_source_radio = gr.Radio(
                        choices=[AI_SOURCE_PLATFORM_LABEL, AI_SOURCE_PERSONAL_LABEL],
                        value=AI_SOURCE_PLATFORM_LABEL,
                        label="AI 服務來源",
                        interactive=True,
                        scale=2,
                    )
                    nr_provider_dd = gr.Dropdown(
                        label="個人 AI 供應商",
                        choices=AI_PROVIDER_CHOICES,
                        value="openai",
                        visible=False,
                        interactive=True,
                        scale=2,
                    )
                    nr_model_dd = gr.Dropdown(
                        label="模型",
                        choices=init_models,
                        value=init_default_model,
                        visible=False,
                        interactive=True,
                        scale=2,
                    )
                nr_personal_key_input = gr.Textbox(
                    label="個人 API Key（僅供本次重新批改使用，絕不寫入檔案、State 或日誌）",
                    placeholder="請輸入對應供應商之 API Key",
                    type="password",
                    value="",
                    visible=False,
                    interactive=True,
                )

            nr_notice_html = gr.HTML(value="")
            nr_detail_html = gr.HTML(value=init_view["nr_detail_html"])

        # ----------------- Gradio 事件封裝 -----------------

        def _pack_refresh(view: Dict[str, Any]):
            has_sel = view["has_selection"]
            has_nr = view["has_nr_selection"]
            cls_en = bool(view.get("cls_enabled"))
            return (
                view["summary_html"],
                gr.update(value=view["source_value"]),
                gr.update(choices=view["scope_choices"], value=view["scope_value"]),
                gr.update(choices=view["subject_choices"], value=view["subject_value"]),
                gr.update(
                    choices=view["chapter_choices"],
                    value=view["chapter_value"],
                    visible=view["show_chapter_filter"],
                ),
                gr.update(
                    choices=view["concept_choices"],
                    value=view["concept_value"],
                    visible=view["show_concept_filter"],
                ),
                gr.update(value=view["status_value"]),
                gr.update(choices=view["qtype_choices"], value=view["qtype_value"]),
                view["table_rows"],
                view["visible_ids"],
                view["empty_notice_html"],
                gr.update(choices=view["dropdown_choices"], value=view["selected_wrong_id"]),
                view["selected_wrong_id"],
                view["detail_html"],
                gr.update(value=view["edit_status"], interactive=has_sel),
                gr.update(value=view["edit_reason"], interactive=has_sel),
                gr.update(value=view["edit_notes"], interactive=has_sel),
                gr.update(interactive=has_sel),
                gr.update(interactive=has_sel),
                gr.update(interactive=has_sel),
                gr.update(visible=False),
                None,
                gr.update(
                    choices=view["cls_subject_choices"],
                    value=view["cls_subject_value"],
                    interactive=cls_en,
                ),
                gr.update(
                    choices=view["cls_chapter_choices"],
                    value=view["cls_chapter_value"],
                    visible=view["cls_show_chapter"],
                    interactive=cls_en,
                ),
                gr.update(
                    choices=view["cls_concept_choices"],
                    value=view["cls_concept_values"],
                    visible=view["cls_show_concepts"],
                    interactive=cls_en,
                ),
                gr.update(interactive=cls_en),
                view["action_notice_html"],
                view["nr_table_rows"],
                view["nr_visible_ids"],
                gr.update(choices=view["nr_dropdown_choices"], value=view["selected_nr_id"]),
                view["selected_nr_id"],
                gr.update(interactive=has_nr, value="重新批改此筆作答"),
                view.get("nr_ai_status_html", ""),
                view["nr_notice_html"],
                view["nr_detail_html"],
            )

        def _pack_select(sel: Dict[str, Any]):
            has_sel = sel["has_selection"]
            cls_en = bool(sel.get("cls_enabled"))
            return (
                sel["selected_wrong_id"],
                gr.update(value=sel["selected_wrong_id"]),
                sel["detail_html"],
                gr.update(value=sel["edit_status"], interactive=has_sel),
                gr.update(value=sel["edit_reason"], interactive=has_sel),
                gr.update(value=sel["edit_notes"], interactive=has_sel),
                gr.update(interactive=has_sel),
                gr.update(interactive=has_sel),
                gr.update(interactive=has_sel),
                gr.update(visible=False),
                None,
                gr.update(
                    choices=sel["cls_subject_choices"],
                    value=sel["cls_subject_value"],
                    interactive=cls_en,
                ),
                gr.update(
                    choices=sel["cls_chapter_choices"],
                    value=sel["cls_chapter_value"],
                    visible=sel["cls_show_chapter"],
                    interactive=cls_en,
                ),
                gr.update(
                    choices=sel["cls_concept_choices"],
                    value=sel["cls_concept_values"],
                    visible=sel["cls_show_concepts"],
                    interactive=cls_en,
                ),
                gr.update(interactive=cls_en),
                sel["action_notice_html"],
            )

        def _pack_nr_select(nr_v: Dict[str, Any]):
            has_nr = nr_v["has_nr_selection"]
            return (
                nr_v["selected_nr_id"],
                gr.update(value=nr_v["selected_nr_id"]),
                gr.update(interactive=has_nr),
                nr_v["nr_notice_html"],
                nr_v["nr_detail_html"],
            )

        refresh_outputs = [
            summary_html,
            source_filter,
            scope_filter,
            subject_filter,
            chapter_filter,
            concept_filter,
            status_filter,
            qtype_filter,
            mistakes_table,
            visible_wrong_ids_state,
            empty_list_notice,
            selected_wrong_dropdown,
            selected_wrong_id_state,
            detail_html,
            edit_status_dropdown,
            edit_reason_input,
            edit_notes_input,
            save_edit_btn,
            retry_entry_btn,
            delete_btn,
            delete_confirm_row,
            pending_delete_id_state,
            cls_subject_dd,
            cls_chapter_dd,
            cls_concepts_cbg,
            save_cls_btn,
            action_notice_html,
            nr_table,
            visible_nr_ids_state,
            selected_nr_dropdown,
            selected_nr_id_state,
            regrade_nr_btn,
            nr_ai_status_html,
            nr_notice_html,
            nr_detail_html,
        ]

        select_outputs = [
            selected_wrong_id_state,
            selected_wrong_dropdown,
            detail_html,
            edit_status_dropdown,
            edit_reason_input,
            edit_notes_input,
            save_edit_btn,
            retry_entry_btn,
            delete_btn,
            delete_confirm_row,
            pending_delete_id_state,
            cls_subject_dd,
            cls_chapter_dd,
            cls_concepts_cbg,
            save_cls_btn,
            action_notice_html,
        ]

        nr_select_outputs = [
            selected_nr_id_state,
            selected_nr_dropdown,
            regrade_nr_btn,
            nr_notice_html,
            nr_detail_html,
        ]

        def on_filter_or_refresh(src, sc, subj, ch_f, co_f, st, qt, cur_sel, cur_nr, ai_sid, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_filter_or_refresh")
            if scoped_ctrl is None:
                return _pack_refresh(_build_empty_refresh_view(ai_session_id=ai_sid))
            with user_storage_scopes(ident):
                return _pack_refresh(
                    scoped_ctrl.refresh_view(
                        subj,
                        st,
                        qt,
                        cur_sel,
                        source_filter=src,
                        scope_filter=sc,
                        chapter_id_filter=ch_f,
                        concept_id_filter=co_f,
                        selected_nr_id=cur_nr,
                        ai_session_id=ai_sid,
                    )
                )

        def on_cls_subject_change(cur_sel, new_sid, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_cls_subject_change")
            if scoped_ctrl is None:
                return (
                    gr.update(choices=[("未指定章節", CLS_EDIT_NONE_VALUE)], value=CLS_EDIT_NONE_VALUE, visible=False, interactive=False),
                    gr.update(choices=[], value=[], visible=False, interactive=False),
                )
            with user_storage_scopes(ident):
                st_cls = scoped_ctrl.get_wrong_classification_editor_state(
                    cur_sel, subject_id_override=new_sid, chapter_id_override=CLS_EDIT_NONE_VALUE
                )
            return (
                gr.update(
                    choices=st_cls["cls_chapter_choices"],
                    value=st_cls["cls_chapter_value"],
                    visible=st_cls["cls_show_chapter"],
                    interactive=st_cls["cls_enabled"],
                ),
                gr.update(
                    choices=st_cls["cls_concept_choices"],
                    value=st_cls["cls_concept_values"],
                    visible=st_cls["cls_show_concepts"],
                    interactive=st_cls["cls_enabled"],
                ),
            )

        def on_cls_chapter_change(cur_sel, cur_sid, new_chid, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_cls_chapter_change")
            if scoped_ctrl is None:
                return gr.update(choices=[], value=[], visible=False, interactive=False)
            with user_storage_scopes(ident):
                st_cls = scoped_ctrl.get_wrong_classification_editor_state(
                    cur_sel, subject_id_override=cur_sid, chapter_id_override=new_chid
                )
            return gr.update(
                choices=st_cls["cls_concept_choices"],
                value=st_cls["cls_concept_values"],
                visible=st_cls["cls_show_concepts"],
                interactive=st_cls["cls_enabled"],
            )

        def on_save_classification(cur_sel, cls_sid, cls_chid, cls_cids, f_src, f_sc, f_subj, f_ch, f_co, f_st, f_qt, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_save_classification")
            if scoped_ctrl is None:
                return _pack_refresh(
                    _build_empty_refresh_view(
                        notice_html=_render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                    )
                )
            with user_storage_scopes(ident):
                return _pack_refresh(
                    scoped_ctrl.save_classification_edit(
                        cur_sel,
                        subject_id=cls_sid,
                        chapter_id=cls_chid,
                        concept_ids=cls_cids,
                        subject_filter=f_subj,
                        status_filter=f_st,
                        qtype_filter=f_qt,
                        source_filter=f_src,
                        scope_filter=f_sc,
                        chapter_id_filter=f_ch,
                        concept_id_filter=f_co,
                    )
                )

        def on_dropdown_select(wid, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_dropdown_select")
            if scoped_ctrl is None:
                return _pack_select(_build_empty_select_view())
            with user_storage_scopes(ident):
                return _pack_select(scoped_ctrl.select_wrong_by_id(wid))

        def on_table_select(evt: gr.SelectData, visible_ids, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_table_select")
            if scoped_ctrl is None:
                return _pack_select(_build_empty_select_view())
            row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            with user_storage_scopes(ident):
                return _pack_select(scoped_ctrl.select_wrong_by_row(row_idx, visible_ids))

        def on_save_edit(cur_sel, st_val, reason_val, notes_val, f_src, f_sc, f_subj, f_st, f_qt, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_save_edit")
            if scoped_ctrl is None:
                return _pack_refresh(
                    _build_empty_refresh_view(
                        notice_html=_render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                    )
                )
            with user_storage_scopes(ident):
                return _pack_refresh(
                    scoped_ctrl.save_edit(
                        cur_sel,
                        st_val,
                        reason_val,
                        notes_val,
                        f_subj,
                        f_st,
                        f_qt,
                        source_filter=f_src,
                        scope_filter=f_sc,
                    )
                )

        def on_request_delete(cur_sel, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_request_delete")
            if scoped_ctrl is None:
                return None, gr.update(visible=False), _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
            with user_storage_scopes(ident):
                res = scoped_ctrl.request_delete(cur_sel)
            return (
                res["pending_delete_id"],
                gr.update(visible=res["show_confirm"]),
                res["action_notice_html"],
            )

        def on_cancel_delete():
            return None, gr.update(visible=False), ""

        def on_confirm_delete(pending_id, cur_sel, f_src, f_sc, f_subj, f_st, f_qt, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_confirm_delete")
            if scoped_ctrl is None:
                return _pack_refresh(
                    _build_empty_refresh_view(
                        notice_html=_render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                    )
                )
            with user_storage_scopes(ident):
                return _pack_refresh(
                    scoped_ctrl.confirm_delete(
                        pending_id,
                        cur_sel,
                        f_subj,
                        f_st,
                        f_qt,
                        source_filter=f_src,
                        scope_filter=f_sc,
                    )
                )

        def on_retry_entry(cur_sel, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_retry_entry")
            if scoped_ctrl is None:
                return _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
            with user_storage_scopes(ident):
                return scoped_ctrl.handle_retry_entry_click(cur_sel)

        def on_nr_dropdown_select(nr_id, f_subj, f_sc, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_nr_dropdown_select")
            if scoped_ctrl is None:
                return _pack_nr_select(_build_empty_nr_select_view())
            with user_storage_scopes(ident):
                return _pack_nr_select(
                    scoped_ctrl.select_needs_review_by_id(nr_id, subject_filter=f_subj, scope_filter=f_sc)
                )

        def on_nr_table_select(evt: gr.SelectData, vis_nr_ids, f_subj, f_sc, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_nr_table_select")
            if scoped_ctrl is None:
                return _pack_nr_select(_build_empty_nr_select_view())
            row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            with user_storage_scopes(ident):
                return _pack_nr_select(
                    scoped_ctrl.select_needs_review_by_row(
                        row_idx, vis_nr_ids, subject_filter=f_subj, scope_filter=f_sc
                    )
                )

        def on_nr_ai_source_change(src_lbl, prov_val):
            is_personal = ctrl._parse_ai_source(src_lbl) == "personal"
            models, default_m = _get_provider_models(prov_val or "openai")
            return (
                gr.update(visible=is_personal),
                gr.update(visible=is_personal, choices=models, value=default_m),
                gr.update(visible=is_personal),
            )

        def on_nr_provider_change(prov_val):
            models, default_m = _get_provider_models(prov_val or "openai")
            return gr.update(choices=models, value=default_m)

        def on_regrade_nr(
            cur_nr,
            f_src,
            f_sc,
            f_subj,
            f_st,
            f_qt,
            cur_sel,
            ai_src_lbl,
            prov_val,
            model_val,
            p_key,
            ai_sid,
            ident,
        ):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, stack = _resolve_scoped_ctrl(ident, "on_regrade_nr")
            if scoped_ctrl is None or stack is None:
                yield _pack_refresh(
                    _build_empty_refresh_view(
                        nr_notice_html=_render_notice_html(
                            "身分尚未初始化，無法執行重新批改，請重新整理頁面後再試。", "warning"
                        ),
                        ai_session_id=ai_sid,
                    )
                )
                return

            # 階段 1：鎖定重批按鈕與顯示載入提示
            loading = [gr.skip() for _ in refresh_outputs]
            loading[refresh_outputs.index(regrade_nr_btn)] = gr.update(
                interactive=False, value="重新批改中..."
            )
            loading[refresh_outputs.index(nr_notice_html)] = _render_notice_html(
                "正在重新批改此筆作答並保留原始歷史紀錄，請稍候...", "loading"
            )
            yield tuple(loading)

            before_cnt = len(stack["practice_service"].list_practice_records())
            # 階段 2：執行使用者專屬服務層重新批改並刷新全部列表與摘要
            with user_storage_scopes(ident):
                view = scoped_ctrl.regrade_needs_review_record(
                    cur_nr,
                    subject_filter=f_subj,
                    status_filter=f_st,
                    qtype_filter=f_qt,
                    source_filter=f_src,
                    scope_filter=f_sc,
                    selected_wrong_id=cur_sel,
                    ai_source_label=ai_src_lbl,
                    provider=prov_val,
                    model=model_val,
                    personal_key=p_key,
                    ai_session_id=ai_sid,
                )
            after_cnt = len(stack["practice_service"].list_practice_records())
            logger.info(
                "[ISOLATION_DIAG] page=mistakes callback=on_regrade_nr_done practice_dir=%s records_before=%d records_after=%d",
                os.path.basename(os.path.dirname(stack["paths"]["records_file"])),
                before_cnt,
                after_cnt,
            )
            yield _pack_refresh(view)

        filter_inputs = [
            source_filter,
            scope_filter,
            subject_filter,
            chapter_filter,
            concept_filter,
            status_filter,
            qtype_filter,
            selected_wrong_id_state,
            selected_nr_id_state,
            local_ai_sid_state,
        ]

        # 僅監聽使用者手動變更篩選與選取（.input），避免跨頁跳轉或程式刷新重複觸發多次 RPC
        for comp in (source_filter, scope_filter, subject_filter, chapter_filter, concept_filter, status_filter, qtype_filter):
            comp.input(
                fn=on_filter_or_refresh,
                inputs=filter_inputs + [local_ident_state],
                outputs=refresh_outputs,
                show_progress="hidden",
            )

        cls_subject_dd.input(
            fn=on_cls_subject_change,
            inputs=[selected_wrong_id_state, cls_subject_dd, local_ident_state],
            outputs=[cls_chapter_dd, cls_concepts_cbg],
            show_progress="hidden",
        )
        cls_chapter_dd.input(
            fn=on_cls_chapter_change,
            inputs=[selected_wrong_id_state, cls_subject_dd, cls_chapter_dd, local_ident_state],
            outputs=[cls_concepts_cbg],
            show_progress="hidden",
        )
        save_cls_btn.click(
            fn=on_save_classification,
            inputs=[
                selected_wrong_id_state,
                cls_subject_dd,
                cls_chapter_dd,
                cls_concepts_cbg,
                source_filter,
                scope_filter,
                subject_filter,
                chapter_filter,
                concept_filter,
                status_filter,
                qtype_filter,
                local_ident_state,
            ],
            outputs=refresh_outputs,
        )

        refresh_btn.click(
            fn=on_filter_or_refresh,
            inputs=filter_inputs + [local_ident_state],
            outputs=refresh_outputs,
        )

        selected_wrong_dropdown.input(
            fn=on_dropdown_select,
            inputs=[selected_wrong_dropdown, local_ident_state],
            outputs=select_outputs,
            show_progress="hidden",
        )

        mistakes_table.select(
            fn=on_table_select,
            inputs=[visible_wrong_ids_state, local_ident_state],
            outputs=select_outputs,
        )

        save_edit_btn.click(
            fn=on_save_edit,
            inputs=[
                selected_wrong_id_state,
                edit_status_dropdown,
                edit_reason_input,
                edit_notes_input,
                source_filter,
                scope_filter,
                subject_filter,
                status_filter,
                qtype_filter,
                local_ident_state,
            ],
            outputs=refresh_outputs,
        )

        delete_btn.click(
            fn=on_request_delete,
            inputs=[selected_wrong_id_state, local_ident_state],
            outputs=[pending_delete_id_state, delete_confirm_row, action_notice_html],
        )

        cancel_delete_btn.click(
            fn=on_cancel_delete,
            inputs=[],
            outputs=[pending_delete_id_state, delete_confirm_row, action_notice_html],
        )

        confirm_delete_btn.click(
            fn=on_confirm_delete,
            inputs=[
                pending_delete_id_state,
                selected_wrong_id_state,
                source_filter,
                scope_filter,
                subject_filter,
                status_filter,
                qtype_filter,
                local_ident_state,
            ],
            outputs=refresh_outputs,
        )

        selected_nr_dropdown.input(
            fn=on_nr_dropdown_select,
            inputs=[selected_nr_dropdown, subject_filter, scope_filter, local_ident_state],
            outputs=nr_select_outputs,
            show_progress="hidden",
        )
        nr_table.select(
            fn=on_nr_table_select,
            inputs=[visible_nr_ids_state, subject_filter, scope_filter, local_ident_state],
            outputs=nr_select_outputs,
        )
        nr_ai_source_radio.change(
            fn=on_nr_ai_source_change,
            inputs=[nr_ai_source_radio, nr_provider_dd],
            outputs=[nr_provider_dd, nr_model_dd, nr_personal_key_input],
        )
        nr_provider_dd.change(
            fn=on_nr_provider_change,
            inputs=[nr_provider_dd],
            outputs=[nr_model_dd],
        )
        regrade_nr_btn.click(
            fn=on_regrade_nr,
            inputs=[
                selected_nr_id_state,
                source_filter,
                scope_filter,
                subject_filter,
                status_filter,
                qtype_filter,
                selected_wrong_id_state,
                nr_ai_source_radio,
                nr_provider_dd,
                nr_model_dd,
                nr_personal_key_input,
                local_ai_sid_state,
                local_ident_state,
            ],
            outputs=refresh_outputs,
        )

        if nav_radio is not None and practice_target_state is not None:
            def on_prepare_retry(cur_sel, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_prepare_retry")
                if scoped_ctrl is None:
                    return None, _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                with user_storage_scopes(ident):
                    res = scoped_ctrl.prepare_retry_target(cur_sel)
                return (res["wrong_id"] if res["ok"] else None), res["notice_html"]

            def on_jump_to_practice(target_wid):
                if not target_wid:
                    return gr.skip()
                return gr.update(value=practice_page_name)

            retry_entry_btn.click(
                fn=on_prepare_retry,
                inputs=[selected_wrong_id_state, local_ident_state],
                outputs=[practice_target_state, action_notice_html],
            ).then(
                fn=on_jump_to_practice,
                inputs=[practice_target_state],
                outputs=[nav_radio],
            )
        else:
            retry_entry_btn.click(
                fn=on_retry_entry,
                inputs=[selected_wrong_id_state, local_ident_state],
                outputs=[action_notice_html],
            )

        if app_blocks is not None and page_enter_token is None:
            app_blocks.load(
                fn=on_filter_or_refresh,
                inputs=filter_inputs + [local_ident_state],
                outputs=refresh_outputs,
                show_progress="hidden",
            )

        if page_enter_token is not None:
            if mistakes_filter_state is not None:
                def _on_mistakes_enter_with_filter(
                    filter_payload, f_src, f_sc, f_subj, f_ch, f_co, f_st, f_qt, cur_sel, cur_nr, ai_sid, ident
                ):
                    from src.data.user_storage_context import user_storage_scopes
                    scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "_on_mistakes_enter_with_filter")
                    if scoped_ctrl is None:
                        return (*_pack_refresh(_build_empty_refresh_view(ai_session_id=ai_sid)), None)
                    with user_storage_scopes(ident):
                        if isinstance(filter_payload, dict) and filter_payload:
                            return (
                                *_pack_refresh(
                                    scoped_ctrl.apply_diagnosis_filter_target(
                                        filter_payload, ai_session_id=ai_sid
                                    )
                                ),
                                None,
                            )
                        return (
                            *_pack_refresh(
                                scoped_ctrl.refresh_view(
                                    f_subj,
                                    f_st,
                                    f_qt,
                                    cur_sel,
                                    source_filter=f_src,
                                    scope_filter=f_sc,
                                    chapter_id_filter=f_ch,
                                    concept_id_filter=f_co,
                                    selected_nr_id=cur_nr,
                                    ai_session_id=ai_sid,
                                )
                            ),
                            None,
                        )

                page_enter_token.change(
                    fn=_on_mistakes_enter_with_filter,
                    inputs=[mistakes_filter_state] + filter_inputs + [local_ident_state],
                    outputs=refresh_outputs + [mistakes_filter_state],
                    show_progress="hidden",
                )
            else:
                def on_page_enter(f_src, f_sc, f_subj, f_ch, f_co, f_st, f_qt, cur_sel, cur_nr, ai_sid, ident):
                    from src.data.user_storage_context import user_storage_scopes
                    scoped_ctrl, _ = _resolve_scoped_ctrl(ident, "on_page_enter")
                    if scoped_ctrl is None:
                        return _pack_refresh(_build_empty_refresh_view(ai_session_id=ai_sid))
                    with user_storage_scopes(ident):
                        return _pack_refresh(
                            scoped_ctrl.refresh_view(
                                f_subj,
                                f_st,
                                f_qt,
                                cur_sel,
                                source_filter=f_src,
                                scope_filter=f_sc,
                                chapter_id_filter=f_ch,
                                concept_id_filter=f_co,
                                selected_nr_id=cur_nr,
                                ai_session_id=ai_sid,
                            )
                        )

                page_enter_token.change(
                    fn=on_page_enter,
                    inputs=filter_inputs + [local_ident_state],
                    outputs=refresh_outputs,
                    show_progress="hidden",
                )

    return page_container
