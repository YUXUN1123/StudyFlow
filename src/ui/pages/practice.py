# src/ui/pages/practice.py
"""個人化練習頁面與控制器（Sprint 1 Step 3 + AI 個人化練習 Step 5A）

職責範圍：
1. AI 個人化練習（主模式，Step 5A）：
   - 支援全域練習與 Workspace 學習資料夾嚴格隔離切換。
   - 支援科目、單元／概念、題數、難度、題型、教材範圍與教師命題風格參考設定；未指定條件自動由 AI 規劃。
   - 誠實呈現教師風格分析狀態、樣本數與可信度（低可信度／樣本不足明確警示，不冒充確定規律）。
   - 透過 AIQuestionGeneratorService 生成全新題組，並透過 PracticeService 載入既生成題組、逐題作答與自動批改。
   - 嚴格區分「答對」「答錯」「待複核（needs_review）」，絕不將 needs_review 或 API 失敗顯示為學生答錯。
   - 全程透過 PracticeService.submit_ai_answer(submission_id=...) 執行冪等防重送與歷史不可變保存。
   - 個人 API Key 僅於當次事件記憶體透傳，絕不寫入 State、JSON、日誌或前端 HTML。
2. 考卷練習與錯題重練（完整保留 Sprint 1 原有功能與跨頁精確重練閉環）。
"""

import html
import logging
import os
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr

logger = logging.getLogger(__name__)

from src.data.ai_practice_models import VALID_AI_DIFFICULTIES, VALID_AI_QUESTION_TYPES
from src.data.ai_question_generator_service import (
    AIQuestionGeneratorError,
    AIQuestionGeneratorService,
)
from src.data.llm_client import LLMClient
from src.data.material_scope_resolver import MaterialScopeResolver
from src.data.material_service import MaterialService
from src.data.practice_service import (
    PracticeService,
    PracticeServiceError,
    VALID_ANSWER_SOURCES,
)
from src.data.taxonomy_resolver import TaxonomyResolver
from src.data.teacher_style_service import TeacherStyleService
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import (
    VALID_WRONG_STATUSES,
    WrongQuestionService,
)
from src.ui.pages.taxonomy_panel import format_depth_badge_html

MODE_AI_LABEL = "AI 個人化練習"
MODE_EXAM_LABEL = "考卷練習"
MODE_WRONG_LABEL = "錯題重練"

ALL_SUBJECTS_LABEL = "全部科目"
ALL_EXAMS_LABEL = "全部考卷"
ALL_QTYPES_LABEL = "全部題型"

AI_SCOPE_GLOBAL_VALUE = "__GLOBAL__"
AI_SCOPE_GLOBAL_LABEL = "全域練習（依科目教材）"
AI_AUTO_OPTION = "自動（AI 規劃）"
AI_NO_STYLE_VALUE = "__NONE__"
AI_NO_STYLE_LABEL = "不參考教師風格"
AI_STYLE_REF_NONE_LABEL = "不參考教師風格（預設）"
AI_STYLE_REF_USE_LABEL = "參考已分析教師風格"
AI_TAX_CHAPTER_NONE_VALUE = "__NONE__"
AI_TAX_CHAPTER_NONE_LABEL = "不限章節（選填）"
AI_NO_SET_VALUE = "__NONE__"
AI_NO_SET_LABEL = "尚未選擇既有題組"

AI_SOURCE_PLATFORM_LABEL = "平台 AI（免填金鑰）"
AI_SOURCE_PERSONAL_LABEL = "個人 AI（自備 API Key）"

AI_COUNT_CHOICES = [AI_AUTO_OPTION, "3", "5", "8", "10", "15", "20"]
AI_DIFFICULTY_CHOICES = [AI_AUTO_OPTION, *VALID_AI_DIFFICULTIES]
AI_QTYPE_CHOICES = list(VALID_AI_QUESTION_TYPES)

AI_PROVIDER_CHOICES = [
    ("OpenAI (GPT)", "openai"),
    ("Google (Gemini)", "gemini"),
    ("Anthropic (Claude)", "anthropic"),
]

_CONFIDENCE_LABELS = {
    "high": ("高", "#166534", "#F0FDF4", "#86EFAC"),
    "moderate": ("中", "#1D4ED8", "#EFF6FF", "#BFDBFE"),
    "low": ("低（僅供有限參考）", "#92400E", "#FFFBEB", "#FCD34D"),
    "insufficient": ("樣本不足（僅供有限參考）", "#92400E", "#FFFBEB", "#FCD34D"),
}

WRONG_FILTER_ACTIVE = "待複習與複習中（預設）"
WRONG_FILTER_PENDING = "僅待複習"
WRONG_FILTER_REVIEWING = "僅複習中"
WRONG_FILTER_ALL = "全部狀態（含已掌握）"

WRONG_STATUS_FILTER_MAP: Dict[str, Tuple[str, ...]] = {
    WRONG_FILTER_ACTIVE: ("待複習", "複習中"),
    WRONG_FILTER_PENDING: ("待複習",),
    WRONG_FILTER_REVIEWING: ("複習中",),
    WRONG_FILTER_ALL: VALID_WRONG_STATUSES,
}

COUNT_CHOICES = ["3", "5", "10", "20", "全部"]
_DEFAULT_QTYPES = ("選擇題", "計算題", "是非題", "填充題", "問答題", "其他／待確認")

ANSWER_SOURCE_LABELS = {
    "user_manual": "使用者手動填寫 (user_manual)",
    "teacher_key": "教師標準答案 (teacher_key)",
    "official_key": "官方解答 (official_key)",
    "textbook_verified": "教材核對 (textbook_verified)",
}
ANSWER_SOURCE_CHOICES = [(label, code) for code, label in ANSWER_SOURCE_LABELS.items()]


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _sanitize_ui_error(raw: Any, secret_key: Optional[str] = None) -> str:
    """清理顯示於介面之錯誤訊息，確保個人 API Key 與敏感憑證絕不出現在前端 HTML"""
    text = str(raw or "").replace("\r", " ").replace("\n", " ").strip()
    if secret_key and len(secret_key.strip()) >= 4:
        text = text.replace(secret_key.strip(), "[REDACTED]")
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{6,}", r"\1[REDACTED]", text)
    text = re.sub(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}", "[REDACTED]", text)
    text = re.sub(r"\bAIza[0-9A-Za-z_-]{16,}", "[REDACTED]", text)
    return text[:260] if text else "系統暫時無法完成操作，請稍後再試。"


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
    bg, border, fg = palette.get(level, palette["info"])
    return (
        f'<div style="padding:10px 14px; background:{bg}; border:1px solid {border}; '
        f'color:{fg}; border-radius:8px; font-size:13px; line-height:1.5;">'
        f"{_esc(message)}</div>"
    )


def _is_resolvable_question(q: Optional[Dict[str, Any]]) -> bool:
    """確認題目具備可顯示內容，避免抽到損毀或完全空白之題目"""
    if not isinstance(q, dict):
        return False
    has_stem = bool(str(q.get("stem") or "").strip())
    has_opts = bool(q.get("options"))
    has_subs = bool(q.get("sub_questions"))
    has_tables = bool(q.get("tables"))
    has_formulas = bool(q.get("formulas"))
    return has_stem or has_opts or has_subs or has_tables or has_formulas


def _format_exam_choice_label(exam: Dict[str, Any]) -> str:
    subj = str(exam.get("subject") or "未分類").strip()
    fname = str(exam.get("filename") or "未命名考卷").strip()
    year = str(exam.get("year") or "未註明學年度").strip()
    etype = str(exam.get("exam_type") or "").strip()
    q_cnt = int(exam.get("question_count", 0))
    created = str(exam.get("created_at") or "").strip()[:10]
    parts = [p for p in (year, etype, f"{q_cnt} 題", created) if p]
    return f"[{subj}] {fname}（{' · '.join(parts)}）"


def _format_material_citations_html(citations: Optional[List[Dict[str, Any]]]) -> str:
    items = [c for c in (citations or []) if isinstance(c, dict)]
    if not items:
        return ""
    chips = []
    for c in items:
        title = str(c.get("material_title") or c.get("material_id") or "教材").strip()
        page = c.get("page")
        sec_idx = c.get("section_index")
        sec_info = str(c.get("section_info") or "").strip()
        if page is not None:
            loc = f"第 {page} 頁"
        elif sec_info:
            loc = sec_info
        elif sec_idx is not None:
            loc = f"第 {sec_idx} 段"
        else:
            loc = "教材依據"
        chips.append(
            f'<span class="sf-practice-citation-chip">{_esc(title)} · {_esc(loc)}</span>'
        )
    return (
        '<div style="margin-top:10px; padding-top:8px; border-top:1px solid #E2E8F0;">'
        '<div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:4px;">教材依據來源</div>'
        f'<div>{"".join(chips)}</div>'
        "</div>"
    )


def _render_idle_question_html(mode_label: str, has_exams: bool, wrong_total: int) -> str:
    if mode_label == MODE_AI_LABEL:
        return """
        <div style="padding:32px 20px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#475569;">
            <div style="font-size:15px; font-weight:600; color:#1E293B; margin-bottom:6px;">準備開始 AI 個人化練習</div>
            <div style="font-size:13px; color:#64748B; line-height:1.65;">
                請於上方選擇練習範圍與科目（其餘條件可留空由 AI 自動規劃），點擊「生成全新 AI 練習題」或載入既有題組。<br>
                每題皆依據課程教材設計並附完整解析與來源引用，送出作答後由系統自動批改。
            </div>
        </div>
        """
    if mode_label == MODE_WRONG_LABEL and wrong_total == 0:
        return """
        <div style="padding:32px 20px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#475569;">
            <div style="font-size:15px; font-weight:600; color:#1E293B; margin-bottom:6px;">目前錯題本為空，尚無可重練之錯題</div>
            <div style="font-size:13px; color:#64748B; line-height:1.6;">
                您可以先切換至「AI 個人化練習」或「考卷練習」開始作答，答錯題目將自動收錄至錯題本；或前往左側「錯題管理」檢視目前錯題狀態。
            </div>
        </div>
        """
    if mode_label == MODE_EXAM_LABEL and not has_exams:
        return """
        <div style="padding:32px 20px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#475569;">
            <div style="font-size:15px; font-weight:600; color:#1E293B; margin-bottom:6px;">目前題庫尚無已切割之考題</div>
            <div style="font-size:13px; color:#64748B; line-height:1.6;">
                請先至「教師考題分析」上傳考卷並執行「開始辨識題目」，完成後即可在此抽題練習。
            </div>
        </div>
        """
    return """
    <div style="padding:32px 20px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px; color:#64748B;">
        <div style="font-size:15px; font-weight:600; color:#334155; margin-bottom:6px;">準備開始個人化練習</div>
        <div style="font-size:13px;">請於上方設定練習條件並點擊「開始練習」，系統將以逐題方式呈現題目。</div>
    </div>
    """


def render_ai_question_html(
    question: Dict[str, Any],
    current_index: int,
    total_count: int,
    *,
    scope_label: str = AI_SCOPE_GLOBAL_LABEL,
) -> str:
    """渲染 AI 個人化練習單題卡片（清楚呈現題型、難度、概念、題幹與結構化附圖／表格／公式）"""
    subject = question.get("subject") or "未分類科目"
    q_type = question.get("question_type") or "題目"
    difficulty = question.get("difficulty") or "中等"
    concepts = [str(c).strip() for c in (question.get("concepts") or []) if str(c).strip()]
    concepts_str = " · ".join(concepts) if concepts else "綜合核心概念"

    diff_palette = {
        "基礎": ("#F0FDF4", "#166534"),
        "中等": ("#EFF6FF", "#1D4ED8"),
        "進階": ("#FEF2F2", "#991B1B"),
    }
    diff_bg, diff_fg = diff_palette.get(difficulty, ("#F1F5F9", "#334155"))

    snapshot_banner = ""
    if question.get("using_snapshot"):
        snapshot_banner = """
        <div style="margin-bottom:12px; padding:8px 12px; background:#FFFBEB; border:1px solid #FCD34D; color:#92400E; border-radius:8px; font-size:12px;">
            <strong>快照模式：</strong>原始 AI 練習題組已不存在，目前使用錯題收錄時保存之題目快照進行重練。
        </div>
        """

    stem = str(question.get("stem") or "")
    stem_html = _esc(stem).replace("\n", "<br>") if stem else '<span style="color:#94A3B8;">（無題幹文字）</span>'

    # 選項預覽（選擇題）
    options = question.get("options") or []
    options_html = ""
    if q_type == "選擇題" and options:
        opt_items = "".join(
            f'<li style="margin-bottom:4px; color:#1E293B; font-size:13.5px; line-height:1.65;">{_esc(o)}</li>'
            for o in options
        )
        options_html = f"""
        <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
            <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:6px;">題目選項</div>
            <ul style="margin:0; padding-left:18px; list-style:none;">{opt_items}</ul>
        </div>
        """

    # 表格
    tables = question.get("tables") or []
    tables_html = ""
    if tables:
        blocks = []
        for tbl in tables:
            if not isinstance(tbl, dict):
                continue
            ths = "".join(
                f'<th style="border:1px solid #CBD5E1; padding:6px 10px; background:#F1F5F9; text-align:left; font-size:12px; color:#334155;">{_esc(h)}</th>'
                for h in (tbl.get("headers") or [])
            )
            trs = []
            for r in (tbl.get("rows") or []):
                tds = "".join(
                    f'<td style="border:1px solid #E2E8F0; padding:6px 10px; font-size:12px; color:#1E293B;">{_esc(c)}</td>'
                    for c in (r if isinstance(r, list) else [r])
                )
                trs.append(f"<tr>{tds}</tr>")
            blocks.append(
                f'<div style="overflow-x:auto; margin-top:8px;">'
                f'<table style="width:100%; border-collapse:collapse; background:#FFFFFF;">'
                f'<thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody>'
                f"</table></div>"
            )
        if blocks:
            tables_html = f"""
            <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:4px;">題目表格</div>
                {"".join(blocks)}
            </div>
            """

    # 公式
    formulas = question.get("formulas") or []
    formulas_html = ""
    if formulas:
        f_blocks = []
        for fml in formulas:
            raw_fml = fml.get("raw_text", "") if isinstance(fml, dict) else str(fml)
            f_blocks.append(
                f'<pre style="margin:6px 0 0 0; padding:8px 12px; background:#FFFFFF; border:1px solid #CBD5E1; '
                f'border-radius:6px; font-family:Consolas, Monaco, monospace; font-size:12.5px; color:#0F172A; white-space:pre-wrap;">'
                f"{_esc(raw_fml)}</pre>"
            )
        formulas_html = f"""
        <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
            <div style="font-size:12px; font-weight:600; color:#475569;">參考公式</div>
            {"".join(f_blocks)}
        </div>
        """

    return f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; padding:18px 20px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:12px; padding-bottom:10px; border-bottom:1px solid #F1F5F9;">
            <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                <span style="padding:3px 10px; border-radius:6px; font-size:12px; font-weight:700; background:#1E293B; color:#FFFFFF;">第 {current_index + 1} / {total_count} 題</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#EFF6FF; color:#1D4ED8;">AI 個人化練習</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#F1F5F9; color:#334155;">{_esc(q_type)}</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:{diff_bg}; color:{diff_fg};">難度：{_esc(difficulty)}</span>
            </div>
            <div style="font-size:12px; color:#64748B;">
                {_esc(subject)} · {_esc(scope_label)}
            </div>
        </div>
        <div style="font-size:12px; color:#64748B; margin-bottom:10px;">涵蓋概念：{_esc(concepts_str)}</div>
        {snapshot_banner}
        <div style="font-size:14.5px; color:#0F172A; line-height:1.75;">{stem_html}</div>
        {formulas_html}
        {tables_html}
        {options_html}
    </div>
    """


def render_ai_grading_feedback_html(sub_info: Optional[Dict[str, Any]]) -> str:
    """渲染 AI 自動批改結果（嚴格區分 答對 / 答錯 / 待複核 needs_review，絕不把待複核顯示為答錯）"""
    if not sub_info:
        return ""

    gr_res = sub_info.get("grading_result") or {}
    status = str(sub_info.get("status") or gr_res.get("status") or "").strip()
    is_correct = sub_info.get("is_correct")
    score = sub_info.get("score")
    max_score = sub_info.get("max_score", 100.0)
    feedback = str(gr_res.get("feedback") or "").strip()
    explanation = str(gr_res.get("explanation") or gr_res.get("detailed_explanation") or "").strip()
    std_ans = str(gr_res.get("correct_answer") or "").strip()
    steps = [str(s).strip() for s in (gr_res.get("solution_steps") or []) if str(s).strip()]
    error_reasons = [str(e).strip() for e in (gr_res.get("error_reasons") or []) if str(e).strip()]
    missing_pts = [str(m).strip() for m in (gr_res.get("missing_key_points") or []) if str(m).strip()]
    review_reason = str(sub_info.get("review_reason") or gr_res.get("review_reason") or "").strip()
    user_ans = str(sub_info.get("user_answer") or "").strip()
    wrong_updated = bool(sub_info.get("wrong_updated"))
    extra_notice = str(sub_info.get("notice") or "").strip()
    citations = sub_info.get("material_citations") or gr_res.get("material_citations") or []

    score_str = f"{score:g} / {max_score:g} 分" if isinstance(score, (int, float)) else "暫不給分"

    if status == "needs_review" or is_correct is None:
        bg, border, fg = "#FFFBEB", "#FCD34D", "#92400E"
        headline = "批改狀態：待複核（未判定為答錯）"
        summary_line = (
            "本題目前無法可靠自動判定對錯，已獨立保存於待複核紀錄——"
            "不計入答錯、不進入錯題管理，亦不影響練習正確率。"
        )
    elif is_correct is True:
        bg, border, fg = "#F0FDF4", "#86EFAC", "#166534"
        headline = f"批改結果：答對（{score_str}）"
        summary_line = feedback or "作答正確，已保存本次練習紀錄。"
    else:
        bg, border, fg = "#FEF2F2", "#FCA5A5", "#991B1B"
        headline = f"批改結果：答錯（{score_str}）"
        suffix = "（已自動收錄／更新至錯題管理）" if wrong_updated else ""
        summary_line = f"{feedback or '作答與標準解答不符。'}{suffix}"

    blocks: List[str] = []

    if status == "needs_review" or is_correct is None:
        if review_reason:
            blocks.append(
                f'<div style="margin-top:8px; font-size:12.5px; color:#78350F;">'
                f'<strong>待複核原因：</strong>{_esc(review_reason)}</div>'
            )
        if user_ans:
            blocks.append(
                f'<div style="margin-top:6px; padding:8px 10px; background:#FFFFFF; border:1px solid #FDE68A; border-radius:6px; font-size:12.5px; color:#334155;">'
                f'<strong>已保留您的原始作答：</strong><div style="margin-top:3px; white-space:pre-wrap;">{_esc(user_ans)}</div></div>'
            )
    else:
        strengths = [str(s) for s in (gr_res.get("strengths") or []) if str(s).strip()]
        suggestions = [str(s) for s in (gr_res.get("improvement_suggestions") or []) if str(s).strip()]
        g_details = [d for d in (gr_res.get("grading_details") or gr_res.get("rubric_breakdown") or []) if isinstance(d, dict)]

        if g_details:
            detail_rows = []
            for d in g_details:
                crit = _esc(d.get("criterion") or "")
                d_sc = d.get("score")
                d_max = d.get("max_score")
                if d_sc is not None and d_max is not None:
                    sc_txt = f"{d_sc} / {d_max}"
                elif d.get("score_ratio") is not None:
                    sc_txt = f"{round(float(d['score_ratio']) * 100)}%"
                else:
                    sc_txt = "—"
                cmt = _esc(d.get("comment") or "")
                detail_rows.append(
                    f"<tr><td style='border:1px solid #CBD5E1; padding:5px 8px; font-weight:600;'>{crit}</td>"
                    f"<td style='border:1px solid #CBD5E1; padding:5px 8px; white-space:nowrap;'>{_esc(sc_txt)}</td>"
                    f"<td style='border:1px solid #CBD5E1; padding:5px 8px;'>{cmt}</td></tr>"
                )
            blocks.append(
                "<div style='margin-top:8px; font-size:12.5px; color:#1E293B;'>"
                "<strong>各評分項目得分與評語：</strong>"
                "<table style='width:100%; border-collapse:collapse; margin-top:4px; background:#FFFFFF;'>"
                "<thead><tr>"
                "<th style='border:1px solid #CBD5E1; padding:5px 8px; background:#F1F5F9; text-align:left;'>評分項目</th>"
                "<th style='border:1px solid #CBD5E1; padding:5px 8px; background:#F1F5F9; text-align:left;'>得分</th>"
                "<th style='border:1px solid #CBD5E1; padding:5px 8px; background:#F1F5F9; text-align:left;'>評語</th>"
                "</tr></thead>"
                f"<tbody>{''.join(detail_rows)}</tbody></table></div>"
            )
        if strengths:
            li_html = "".join(f"<li>{_esc(s)}</li>" for s in strengths)
            blocks.append(
                f'<div style="margin-top:8px; font-size:12.5px; color:#166534;">'
                f'<strong>作答優點：</strong><ul style="margin:4px 0 0 0; padding-left:18px;">{li_html}</ul></div>'
            )
        if error_reasons:
            li_html = "".join(f"<li>{_esc(e)}</li>" for e in error_reasons)
            blocks.append(
                f'<div style="margin-top:8px; font-size:12.5px; color:#7F1D1D;">'
                f'<strong>錯誤觀念／原因：</strong><ul style="margin:4px 0 0 0; padding-left:18px;">{li_html}</ul></div>'
            )
        if missing_pts:
            li_html = "".join(f"<li>{_esc(m)}</li>" for m in missing_pts)
            blocks.append(
                f'<div style="margin-top:8px; font-size:12.5px; color:#92400E;">'
                f'<strong>缺少之關鍵概念／步驟：</strong><ul style="margin:4px 0 0 0; padding-left:18px;">{li_html}</ul></div>'
            )
        if suggestions:
            li_html = "".join(f"<li>{_esc(s)}</li>" for s in suggestions)
            blocks.append(
                f'<div style="margin-top:8px; font-size:12.5px; color:#1E3A8A;">'
                f'<strong>具體改善建議：</strong><ul style="margin:4px 0 0 0; padding-left:18px;">{li_html}</ul></div>'
            )

    if std_ans:
        blocks.append(
            f'<div style="margin-top:8px; font-size:12.5px; color:#1E293B;">'
            f'<strong>參考標準答案：</strong>{_esc(std_ans)}</div>'
        )

    if steps:
        steps_li = "".join(f"<li style='margin-bottom:3px;'>{_esc(s)}</li>" for s in steps)
        blocks.append(
            f'<div style="margin-top:8px; font-size:12.5px; color:#334155;">'
            f'<strong>解題步驟：</strong><ol style="margin:4px 0 0 0; padding-left:20px;">{steps_li}</ol></div>'
        )

    if explanation:
        blocks.append(
            f'<div style="margin-top:8px; font-size:12.5px; color:#334155; line-height:1.6;">'
            f'<strong>完整解析：</strong>{_esc(explanation)}</div>'
        )

    cit_html = _format_material_citations_html(citations)
    if cit_html:
        blocks.append(cit_html)

    if extra_notice:
        blocks.append(
            f'<div style="margin-top:8px; font-size:12px; color:#1E3A8A;">{_esc(extra_notice)}</div>'
        )

    return f"""
    <div style="padding:14px 16px; background:{bg}; border:1px solid {border}; color:{fg}; border-radius:8px; margin-top:10px;">
        <div style="font-size:14.5px; font-weight:700; margin-bottom:4px;">{_esc(headline)}</div>
        <div style="font-size:13px; line-height:1.6;">{_esc(summary_line)}</div>
        {"".join(blocks)}
    </div>
    """


def render_practice_question_html(
    question: Dict[str, Any],
    current_index: int,
    total_count: int,
    practice_mode: str,
) -> str:
    """渲染單題練習卡片（安全跳脫全部文字，清楚顯示進度、題目結構與判分模式）"""
    subject = question.get("subject") or "未分類科目"
    exam_filename = question.get("exam_filename") or "未記錄考卷"
    display_num = (
        question.get("display_number")
        or (f"第 {question.get('number')} 題" if question.get("number") else question.get("question_id", ""))
    )
    q_type = question.get("question_type") or "其他／待確認"
    page = question.get("page")
    page_str = f"第 {page} 頁" if page is not None else "頁碼未知"
    topic = question.get("primary_topic") or "未標註考點"
    mode_tag = "錯題重練" if practice_mode == "wrong_retry" else "考卷練習"

    can_auto = bool(question.get("can_auto_grade"))
    ans_status = question.get("answer_status", "none")
    if can_auto:
        grade_badge = '<span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#D1FAE5; color:#065F46;">已確認答案 · 自動判分</span>'
    elif ans_status == "unverified":
        grade_badge = '<span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#FEF3C7; color:#92400E;">答案未確認 · 採使用者自評</span>'
    else:
        grade_badge = '<span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#F1F5F9; color:#334155;">採使用者自評</span>'

    snapshot_banner = ""
    if question.get("using_snapshot"):
        snapshot_banner = """
        <div style="margin-bottom:12px; padding:8px 12px; background:#FFFBEB; border:1px solid #FCD34D; color:#92400E; border-radius:8px; font-size:12px;">
            <strong>快照模式：</strong>原始考卷或題目紀錄已不存在，目前使用錯題收錄時保存之題目快照進行重練。
        </div>
        """

    stem = str(question.get("stem") or "")
    stem_html = _esc(stem).replace("\n", "<br>") if stem else '<span style="color:#94A3B8;">（無題幹文字）</span>'

    options = question.get("options") or []
    options_html = ""
    if options:
        opt_items = "".join(
            f'<li style="margin-bottom:4px; color:#1E293B; font-size:13px; line-height:1.6;">{_esc(o)}</li>'
            for o in options
        )
        options_html = f"""
        <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
            <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:6px;">題目選項</div>
            <ul style="margin:0; padding-left:18px;">{opt_items}</ul>
        </div>
        """

    sub_questions = question.get("sub_questions") or []
    subs_html = ""
    if sub_questions:
        sub_lis = []
        for sq in sub_questions:
            if not isinstance(sq, dict):
                continue
            s_num = _esc(sq.get("sub_number", ""))
            s_text = _esc(sq.get("text", "")).replace("\n", "<br>")
            sub_lis.append(
                f'<li style="margin-bottom:6px; color:#1E293B; font-size:13px; line-height:1.6;">'
                f'<strong>{s_num}</strong> {s_text}</li>'
            )
        if sub_lis:
            subs_html = f"""
            <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:6px;">子題</div>
                <ul style="margin:0; padding-left:18px;">{"".join(sub_lis)}</ul>
            </div>
            """

    tables = question.get("tables") or []
    tables_html = ""
    if tables:
        blocks = []
        for tbl in tables:
            if not isinstance(tbl, dict):
                continue
            ths = "".join(
                f'<th style="border:1px solid #CBD5E1; padding:6px 10px; background:#F1F5F9; text-align:left; font-size:12px; color:#334155;">{_esc(h)}</th>'
                for h in (tbl.get("headers") or [])
            )
            trs = []
            for r in (tbl.get("rows") or []):
                tds = "".join(
                    f'<td style="border:1px solid #E2E8F0; padding:6px 10px; font-size:12px; color:#1E293B;">{_esc(c)}</td>'
                    for c in (r if isinstance(r, list) else [r])
                )
                trs.append(f"<tr>{tds}</tr>")
            blocks.append(
                f'<div style="overflow-x:auto; margin-top:8px;">'
                f'<table style="width:100%; border-collapse:collapse; background:#FFFFFF;">'
                f'<thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody>'
                f"</table></div>"
            )
        if blocks:
            tables_html = f"""
            <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:4px;">表格資料</div>
                {"".join(blocks)}
            </div>
            """

    formulas = question.get("formulas") or []
    formulas_html = ""
    if formulas:
        f_blocks = []
        for fml in formulas:
            raw_fml = fml.get("raw_text", "") if isinstance(fml, dict) else str(fml)
            note = fml.get("note", "") if isinstance(fml, dict) else ""
            note_html = (
                f'<div style="font-size:12px; color:#92400E; margin-top:4px;">{_esc(note)}</div>'
                if note
                else ""
            )
            f_blocks.append(
                f'<pre style="margin:6px 0 0 0; padding:8px 12px; background:#FFFFFF; border:1px solid #CBD5E1; '
                f'border-radius:6px; font-family:Consolas, Monaco, monospace; font-size:12px; color:#0F172A; white-space:pre-wrap;">'
                f"{_esc(raw_fml)}</pre>{note_html}"
            )
        formulas_html = f"""
        <div style="margin-top:12px; padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
            <div style="font-size:12px; font-weight:600; color:#475569;">數學公式</div>
            {"".join(f_blocks)}
        </div>
        """

    return f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; padding:18px 20px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:12px; padding-bottom:10px; border-bottom:1px solid #F1F5F9;">
            <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                <span style="padding:3px 10px; border-radius:6px; font-size:12px; font-weight:700; background:#1E293B; color:#FFFFFF;">第 {current_index + 1} / {total_count} 題</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#EFF6FF; color:#1D4ED8;">{_esc(mode_tag)}</span>
                <span style="padding:3px 9px; border-radius:6px; font-size:12px; font-weight:600; background:#F1F5F9; color:#334155;">{_esc(q_type)}</span>
                {grade_badge}
            </div>
            <div style="font-size:12px; color:#64748B;">
                {_esc(subject)} · {_esc(exam_filename)} · {_esc(page_str)}
            </div>
        </div>
        {snapshot_banner}
        <div style="font-size:15px; font-weight:700; color:#0F172A; margin-bottom:6px;">{_esc(display_num)}</div>
        <div style="font-size:12px; color:#64748B; margin-bottom:12px;">考點：{_esc(topic)}</div>
        <div style="font-size:14px; color:#0F172A; line-height:1.7;">{stem_html}</div>
        {formulas_html}
        {tables_html}
        {subs_html}
        {options_html}
    </div>
    """


def render_submission_feedback_html(sub_info: Optional[Dict[str, Any]]) -> str:
    """渲染考卷練習／錯題重練單題提交後之判分結果與參考說明"""
    if not sub_info:
        return ""

    gmode = sub_info.get("grading_mode")
    is_correct = sub_info.get("is_correct")
    std_ans = sub_info.get("standard_answer")
    explanation = sub_info.get("explanation") or ""
    wrong_updated = bool(sub_info.get("wrong_updated"))
    extra_notice = sub_info.get("notice") or ""

    if gmode == "auto_graded" and is_correct is True:
        bg, border, fg = "#F0FDF4", "#86EFAC", "#166534"
        headline = "自動判分結果：答對"
        detail = f"已確認標準答案：{_esc(std_ans)}"
    elif gmode == "auto_graded" and is_correct is False:
        bg, border, fg = "#FEF2F2", "#FCA5A5", "#991B1B"
        headline = "自動判分結果：答錯"
        suffix = "（已自動收錄／更新至錯題本）" if wrong_updated else ""
        detail = f"已確認標準答案：{_esc(std_ans)}{suffix}"
    elif gmode == "self_eval" and is_correct is True:
        bg, border, fg = "#F0FDF4", "#86EFAC", "#166534"
        headline = "使用者自評：我答對了"
        detail = "已記錄本次自評結果。"
    elif gmode == "self_eval" and is_correct is False:
        bg, border, fg = "#FEF2F2", "#FCA5A5", "#991B1B"
        headline = "使用者自評：我答錯了"
        detail = "已收錄／更新至錯題本，後續可於錯題管理或錯題重練進行複習。" if wrong_updated else "已記錄本次自評結果。"
    else:
        bg, border, fg = "#F8FAFC", "#CBD5E1", "#334155"
        headline = "已記錄為：暫不評估"
        detail = "本次作答已保存於練習紀錄，不計入正確率，也不會自動加入錯題本。您可隨時點選「我答對了」或「我答錯了」補填自評。"

    std_ref_html = ""
    if gmode != "auto_graded" and std_ans:
        std_ref_html = f'<div style="margin-top:6px; font-size:12px; color:#334155;"><strong>已確認參考解答：</strong>{_esc(std_ans)}</div>'

    exp_html = ""
    if explanation:
        exp_html = f'<div style="margin-top:6px; font-size:12px; color:#334155; line-height:1.5;"><strong>解析說明：</strong>{_esc(explanation)}</div>'

    extra_html = (
        f'<div style="margin-top:6px; font-size:12px; color:#92400E;">{_esc(extra_notice)}</div>'
        if extra_notice
        else ""
    )

    return f"""
    <div style="padding:12px 16px; background:{bg}; border:1px solid {border}; color:{fg}; border-radius:8px; margin-top:8px;">
        <div style="font-size:14px; font-weight:700; margin-bottom:4px;">{headline}</div>
        <div style="font-size:13px;">{detail}</div>
        {std_ref_html}
        {exp_html}
        {extra_html}
    </div>
    """


def compute_session_summary(session: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """計算本次練習摘要（支援 AI 個人化練習與原始考卷練習，嚴格分離待複核／待評估與正確率分母）"""
    if not session or not session.get("slots"):
        return {
            "practice_mode": "exam_practice",
            "total_questions": 0,
            "answered_count": 0,
            "auto_total": 0,
            "auto_correct": 0,
            "auto_wrong": 0,
            "auto_accuracy": None,
            "self_total": 0,
            "self_correct": 0,
            "self_wrong": 0,
            "pending_count": 0,
            "needs_review_count": 0,
            "completed_graded_count": 0,
            "accuracy_rate": None,
            "wrong_updated_count": 0,
        }

    pmode = session.get("practice_mode", "exam_practice")
    submissions: Dict[str, Dict[str, Any]] = session.get("submissions") or {}
    auto_correct = 0
    auto_wrong = 0
    self_correct = 0
    self_wrong = 0
    pending_count = 0
    needs_review_count = 0
    wrong_refs = set()

    for sub in submissions.values():
        if pmode == "ai_practice":
            st = sub.get("status")
            ic = sub.get("is_correct")
            if st == "needs_review" or ic is None:
                needs_review_count += 1
            elif ic is True:
                auto_correct += 1
            elif ic is False:
                auto_wrong += 1
        else:
            gm = sub.get("grading_mode")
            ic = sub.get("is_correct")
            if gm == "auto_graded" and isinstance(ic, bool):
                if ic:
                    auto_correct += 1
                else:
                    auto_wrong += 1
            elif gm == "self_eval" and isinstance(ic, bool):
                if ic:
                    self_correct += 1
                else:
                    self_wrong += 1
            else:
                pending_count += 1

        if sub.get("wrong_updated") and sub.get("question_ref"):
            wrong_refs.add(sub["question_ref"])

    auto_total = auto_correct + auto_wrong
    auto_accuracy = round((auto_correct / auto_total) * 100.0, 1) if auto_total > 0 else None

    return {
        "practice_mode": pmode,
        "total_questions": len(session["slots"]),
        "answered_count": len(submissions),
        "auto_total": auto_total,
        "auto_correct": auto_correct,
        "auto_wrong": auto_wrong,
        "auto_accuracy": auto_accuracy,
        "self_total": self_correct + self_wrong,
        "self_correct": self_correct,
        "self_wrong": self_wrong,
        "pending_count": pending_count,
        "needs_review_count": needs_review_count,
        "completed_graded_count": auto_total,
        "accuracy_rate": auto_accuracy,
        "wrong_updated_count": len(wrong_refs),
    }


def render_session_summary_html(summary: Dict[str, Any]) -> str:
    """渲染本次練習結束摘要"""
    if summary.get("practice_mode") == "ai_practice":
        acc_str = f"{summary['accuracy_rate']}%" if summary["accuracy_rate"] is not None else "—"
        return f"""
        <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-radius:10px; padding:18px 20px; margin-top:12px;">
            <div style="font-size:16px; font-weight:700; color:#0F172A; margin-bottom:12px; border-bottom:1px solid #F1F5F9; padding-bottom:8px;">
                AI 個人化練習摘要
            </div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:10px;">
                <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">已作答／總題數</div>
                    <div style="font-size:20px; font-weight:700; color:#0F172A; margin-top:2px;">{summary['answered_count']} / {summary['total_questions']}</div>
                </div>
                <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">已完成批改（答對／題數）</div>
                    <div style="font-size:20px; font-weight:700; color:#1D4ED8; margin-top:2px;">{summary['auto_correct']} / {summary['completed_graded_count']}</div>
                    <div style="font-size:12px; color:#475569; margin-top:2px;">正確率：{acc_str}</div>
                </div>
                <div style="padding:10px 12px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px;">
                    <div style="font-size:12px; color:#92400E;">待複核題數（needs_review）</div>
                    <div style="font-size:20px; font-weight:700; color:#92400E; margin-top:2px;">{summary['needs_review_count']}</div>
                    <div style="font-size:12px; color:#92400E; margin-top:2px;">不計入正確率與錯題</div>
                </div>
                <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">自動收錄／更新錯題數</div>
                    <div style="font-size:20px; font-weight:700; color:#B45309; margin-top:2px;">{summary['wrong_updated_count']}</div>
                </div>
            </div>
        </div>
        """

    auto_acc_str = f"{summary['auto_accuracy']}%" if summary["auto_accuracy"] is not None else "—"
    return f"""
    <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-radius:10px; padding:18px 20px; margin-top:12px;">
        <div style="font-size:16px; font-weight:700; color:#0F172A; margin-bottom:12px; border-bottom:1px solid #F1F5F9; padding-bottom:8px;">
            本次練習摘要
        </div>
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin-bottom:12px;">
            <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; color:#64748B;">練習題數（已作答／總題數）</div>
                <div style="font-size:20px; font-weight:700; color:#0F172A; margin-top:2px;">{summary['answered_count']} / {summary['total_questions']}</div>
            </div>
            <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; color:#64748B;">自動判分（答對／題數）</div>
                <div style="font-size:20px; font-weight:700; color:#1D4ED8; margin-top:2px;">{summary['auto_correct']} / {summary['auto_total']}</div>
                <div style="font-size:12px; color:#475569; margin-top:2px;">自動判分正確率：{auto_acc_str}</div>
            </div>
            <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; color:#64748B;">使用者自評（答對／答錯）</div>
                <div style="font-size:20px; font-weight:700; color:#047857; margin-top:2px;">{summary['self_correct']} 對 ／ {summary['self_wrong']} 錯</div>
                <div style="font-size:12px; color:#64748B; margin-top:2px;">與自動判分分開統計</div>
            </div>
            <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; color:#64748B;">待評估題數</div>
                <div style="font-size:20px; font-weight:700; color:#64748B; margin-top:2px;">{summary['pending_count']}</div>
                <div style="font-size:12px; color:#64748B; margin-top:2px;">不計入正確率</div>
            </div>
            <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12px; color:#64748B;">新增或更新錯題數</div>
                <div style="font-size:20px; font-weight:700; color:#B45309; margin-top:2px;">{summary['wrong_updated_count']}</div>
            </div>
        </div>
    </div>
    """


class PracticeController:
    """個人化練習 UI 控制器（所有持久化讀寫、AI 出題與自動批改皆嚴格透過正式服務層）"""

    def __init__(
        self,
        practice_service: Optional[PracticeService] = None,
        wrong_service: Optional[WrongQuestionService] = None,
        *,
        ai_generator_service: Optional[AIQuestionGeneratorService] = None,
        teacher_style_service: Optional[TeacherStyleService] = None,
        workspace_service: Optional[WorkspaceService] = None,
        taxonomy_service: Optional[Any] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        llm_client: Optional[Any] = None,
        ai_session_store: Optional[Any] = None,
    ) -> None:
        self.wrong_service = wrong_service if wrong_service is not None else WrongQuestionService()
        self.practice_service = (
            practice_service
            if practice_service is not None
            else PracticeService(wrong_question_service=self.wrong_service)
        )
        self._ai_generator_service = ai_generator_service
        self._teacher_style_service = teacher_style_service
        self._workspace_service = workspace_service
        self._taxonomy_service = (
            taxonomy_service
            if taxonomy_service is not None
            else getattr(self.practice_service, "_taxonomy_service", None)
        )
        self._materials_loader = (
            materials_loader if materials_loader is not None else MaterialService.get_all_materials
        )
        self._llm_client = llm_client if llm_client is not None else LLMClient
        self.ai_session_store = ai_session_store

    def get_ai_status_html(self, ai_session_id: Optional[str] = None) -> str:
        """產出個人化練習頁面之 AI 服務狀態列 HTML（絕不回傳空白且絕不暴露金鑰）。"""
        if self.ai_session_store is not None:
            return self.ai_session_store.render_compact_status_html(
                ai_session_id,
                feature_label="個人化練習",
            )
        try:
            rt = self._llm_client.resolve_runtime_config(ai_source="platform")
        except ValueError as exc:
            safe_err = LLMClient.sanitize_error_message(
                exc, default_message="平台 AI 環境設定無效", max_len=160
            )
            return (
                '<div class="sf-practice-meta-strip" data-status-code="platform_config_invalid" '
                'style="border-color:#F59E0B; background:#FFFBEB; color:#92400E;">'
                f'AI 服務狀態：<strong>平台 AI 設定無效</strong>（{_esc(safe_err)}）；請修正環境變數，或於下方「AI 服務與模型設定」改用個人 AI／切換至「考卷練習」。'
                "</div>"
            )
        except Exception as exc:
            safe_err = LLMClient.sanitize_error_message(
                exc, default_message="無法讀取平台 AI 狀態", max_len=160
            )
            return (
                '<div class="sf-practice-meta-strip" data-status-code="platform_status_error" '
                'style="border-color:#F59E0B; background:#FFFBEB; color:#92400E;">'
                f'AI 服務狀態：<strong>平台 AI 狀態異常</strong>（{_esc(safe_err)}）；可於下方「AI 服務與模型設定」改用個人 AI 或切換至「考卷練習」。'
                "</div>"
            )
        if rt.get("has_key"):
            return (
                '<div class="sf-practice-meta-strip" data-status-code="platform_configured">'
                f'AI 服務狀態：<strong>平台 AI 已就緒</strong>（{_esc(rt.get("provider"))} / {_esc(rt.get("model"))}）'
                "</div>"
            )
        prov_name = str(rt.get("provider") or "gemini")
        return (
            '<div class="sf-practice-meta-strip" data-status-code="platform_unconfigured">'
            f'AI 服務狀態：平台尚未設定 {_esc(prov_name)} 雲端 API 金鑰；可於下方「AI 服務與模型設定」改用個人 AI，或切換至「考卷練習」。'
            "</div>"
        )

    def _get_workspace_service(self) -> WorkspaceService:
        if self._workspace_service is None:
            self._workspace_service = WorkspaceService()
        return self._workspace_service

    def _get_teacher_style_service(self) -> TeacherStyleService:
        if self._teacher_style_service is None:
            self._teacher_style_service = TeacherStyleService()
        return self._teacher_style_service

    def _get_ai_generator_service(self) -> AIQuestionGeneratorService:
        if self._ai_generator_service is None:
            shared_repo = self.practice_service._get_ai_practice_repository()
            self._ai_generator_service = AIQuestionGeneratorService(
                repository=shared_repo,
                teacher_style_service=self._get_teacher_style_service(),
                workspace_service=self._get_workspace_service(),
                taxonomy_service=self._taxonomy_service,
                llm_client=self._llm_client,
                materials_loader=self._materials_loader,
            )
        return self._ai_generator_service

    # ==================== Step 5A：AI 個人化練習設定選項與誠實狀態 ====================

    @staticmethod
    def _parse_scope_workspace_id(scope_value: Optional[str]) -> Optional[str]:
        val = str(scope_value or AI_SCOPE_GLOBAL_VALUE).strip()
        if not val or val == AI_SCOPE_GLOBAL_VALUE:
            return None
        return val

    @staticmethod
    def _parse_ai_source(ai_source_label: Optional[str]) -> str:
        raw = str(ai_source_label or "").strip().lower()
        if raw == "personal" or "個人" in raw:
            return "personal"
        return "platform"

    def _get_workspace_display_label(self, workspace_id: Optional[str]) -> str:
        if not workspace_id:
            return AI_SCOPE_GLOBAL_LABEL
        try:
            ws = self._get_workspace_service().get_workspace(workspace_id)
            if ws and ws.get("name"):
                return f"學習資料夾：{ws['name']}"
        except Exception:
            pass
        return f"學習資料夾（{workspace_id[:8]}）"

    def render_teacher_style_info_html(
        self,
        style_profile_id: Optional[str],
        *,
        available_count: int = 0,
    ) -> str:
        """誠實呈現教師出題風格參考資訊與可信度，絕不將低可信度包裝成確定規律"""
        pid = str(style_profile_id or AI_NO_STYLE_VALUE).strip()
        if not pid or pid == AI_NO_STYLE_VALUE:
            if available_count > 0:
                return (
                    '<div class="sf-practice-meta-strip">'
                    f"目前範圍共有 <strong>{available_count}</strong> 份可用的教師出題風格分析，您可於上方選擇是否參考；未選擇時 AI 將直接依教材出題。"
                    "</div>"
                )
            return (
                '<div class="sf-practice-meta-strip">'
                "目前範圍尚無教師出題風格分析資料。AI 將直接依據課程教材設計全新練習題。"
                "</div>"
            )

        bundle = self._get_teacher_style_service().get_profile(pid)
        if bundle is None or not isinstance(bundle.get("profile"), dict):
            return _render_notice_html("所選教師風格檔案不存在或已失效，將改為不參考教師風格。", "warning")

        p = bundle["profile"]
        stats = p.get("sample_stats") or {}
        conf = p.get("confidence") or {}
        meta = p.get("analysis_meta") or {}
        unconfirmed = [str(u).strip() for u in (p.get("unconfirmed_trends") or []) if str(u).strip()]

        level = str(conf.get("level") or "insufficient")
        conf_label, fg, bg, border = _CONFIDENCE_LABELS.get(
            level, ("樣本不足（僅供有限參考）", "#92400E", "#FFFBEB", "#FCD34D")
        )
        mode_text = (
            "AI 語意＋統計分析"
            if meta.get("analysis_mode") == "llm_hybrid"
            else "僅基礎題型統計（未啟用 AI 語意分析）"
        )
        exam_cnt = int(stats.get("exam_count", 0))
        q_cnt = int(stats.get("total_questions", 0))
        ver = int(p.get("current_version", 1))
        reason = str(conf.get("reason") or "").strip()

        caution_html = ""
        if level in ("low", "insufficient"):
            caution_html = (
                '<div style="margin-top:6px; font-size:12px; font-weight:600; color:#92400E;">'
                "注意：此分析樣本有限，僅供有限參考，並非確定的老師出題規律；出題內容仍以課程教材為主。"
                "</div>"
            )
        unconfirmed_html = ""
        if unconfirmed:
            items = "".join(f"<li>{_esc(u)}</li>" for u in unconfirmed[:3])
            unconfirmed_html = (
                '<div style="margin-top:6px; font-size:12px; color:#64748B;">'
                f'尚無法確認之趨勢：<ul style="margin:3px 0 0 0; padding-left:18px;">{items}</ul></div>'
            )

        return (
            f'<div style="padding:10px 12px; background:{bg}; border:1px solid {border}; border-radius:8px; color:#1E293B; font-size:12.5px; line-height:1.55;">'
            f'<div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">'
            f'<strong>{_esc(p.get("teacher", ""))}（{_esc(p.get("subject", ""))} · v{ver}）</strong>'
            f'<span style="padding:2px 8px; border-radius:6px; font-size:11.5px; font-weight:600; background:#FFFFFF; border:1px solid {border}; color:{fg};">可信度：{_esc(conf_label)}</span>'
            f'<span style="font-size:12px; color:#475569;">樣本：{exam_cnt} 份考卷 / {q_cnt} 題 · {_esc(mode_text)}</span>'
            f"</div>"
            + (f'<div style="margin-top:4px; font-size:12px; color:#475569;">{_esc(reason)}</div>' if reason else "")
            + caution_html
            + unconfirmed_html
            + "</div>"
        )

    def get_ai_setup_options(
        self,
        *,
        scope_value: str = AI_SCOPE_GLOBAL_VALUE,
        selected_subject: Optional[str] = None,
        selected_chapter_id: Optional[str] = AI_TAX_CHAPTER_NONE_VALUE,
        selected_concept_ids: Optional[List[str]] = None,
        selected_style_id: Optional[str] = AI_NO_STYLE_VALUE,
        style_reference_mode: Optional[str] = None,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """解析 AI 個人化練習設定選項（嚴格執行全域／Workspace 教材、彈性分類、教師風格與題組隔離）"""
        ws_id = self._parse_scope_workspace_id(scope_value)

        # 1. 列出進行中的 Workspace
        scope_choices: List[Tuple[str, str]] = [(AI_SCOPE_GLOBAL_LABEL, AI_SCOPE_GLOBAL_VALUE)]
        try:
            active_workspaces = self._get_workspace_service().list_workspaces(
                include_deleted=False, include_archived=False
            )
        except Exception:
            active_workspaces = []
        valid_ws_ids = set()
        for ws in active_workspaces:
            wid = str(ws.get("workspace_id") or "").strip()
            wname = str(ws.get("name") or "").strip()
            if wid and wname:
                valid_ws_ids.add(wid)
                scope_choices.append((f"學習資料夾：{wname}", wid))

        if ws_id is not None and ws_id not in valid_ws_ids:
            # 保留傳入值以便嚴格 fail-closed 驗證，絕不靜默改用全域
            scope_choices.append((f"學習資料夾（{ws_id[:8]}）", ws_id))

        # 2. 依範圍嚴格解析允許教材
        all_materials = self._materials_loader() or []
        scope_notice_html = ""
        if ws_id is not None:
            allowed_ids = self._get_workspace_service().resolve_allowed_material_ids(ws_id)
            ws_scope = MaterialScopeResolver.resolve_scope(
                all_materials, allowed_material_ids=allowed_ids
            )
            ws_materials = ws_scope["materials"]
            ws_subjects = sorted({
                str(m.get("subject") or "").strip()
                for m in ws_materials
                if str(m.get("subject") or "").strip()
            })
            subject_choices = [AI_AUTO_OPTION] + ws_subjects
            effective_subject_val = (
                selected_subject
                if (selected_subject and selected_subject in subject_choices)
                else AI_AUTO_OPTION
            )
            if effective_subject_val != AI_AUTO_OPTION:
                permitted_materials = [
                    m for m in ws_materials
                    if str(m.get("subject") or "").strip() == effective_subject_val
                ]
            else:
                permitted_materials = ws_materials

            if not ws_materials:
                scope_notice_html = _render_notice_html(
                    "此學習資料夾尚未關聯任何教材（依隔離規則不會讀取全域教材）。請先將教材加入資料夾，或切換至全域練習。",
                    "warning",
                )
        else:
            global_subjects = sorted({
                str(m.get("subject") or "").strip()
                for m in all_materials
                if isinstance(m, dict) and str(m.get("subject") or "").strip()
            })
            subject_choices = global_subjects
            if selected_subject and selected_subject in subject_choices:
                effective_subject_val = selected_subject
            elif subject_choices:
                effective_subject_val = subject_choices[0]
            else:
                effective_subject_val = None

            if effective_subject_val:
                g_scope = MaterialScopeResolver.resolve_scope(
                    all_materials, subject=effective_subject_val, allowed_material_ids=None
                )
                permitted_materials = g_scope["materials"]
            else:
                permitted_materials = []
                scope_notice_html = _render_notice_html(
                    "尚未上傳任何課程教材。AI 個人化練習需以已解析教材為知識依據，請先至「教材管理」上傳教材。",
                    "warning",
                )

        material_choices: List[Tuple[str, str]] = []
        for m in permitted_materials:
            mid = str(m.get("material_id") or "").strip()
            if not mid:
                continue
            title = str(m.get("title") or m.get("original_filename") or mid).strip()
            ftype = str(m.get("file_type") or "").strip().upper()
            label = f"{title}（{ftype}）" if ftype else title
            material_choices.append((label, mid))

        # 2.5 解析目前科目之彈性分類深度與可選章節／核心概念（完全選填，絕不強迫 simple 建章節）
        style_subject_filter = (
            effective_subject_val
            if (effective_subject_val and effective_subject_val != AI_AUTO_OPTION)
            else None
        )
        resolver = TaxonomyResolver(self._taxonomy_service)
        resolved_subject_id: Optional[str] = None
        taxonomy_depth = "simple"
        taxonomy_matched = False
        chapter_choices: List[Tuple[str, str]] = [(AI_TAX_CHAPTER_NONE_LABEL, AI_TAX_CHAPTER_NONE_VALUE)]
        chapter_value = AI_TAX_CHAPTER_NONE_VALUE
        show_chapter_selector = False
        concept_choices: List[Tuple[str, str]] = []
        concept_values: List[str] = []
        show_concept_selector = False

        if style_subject_filter and self._taxonomy_service is not None:
            subj_res = resolver.resolve_subject(style_subject_filter, workspace_id=ws_id)
            if subj_res.get("matched") and subj_res.get("subject_id"):
                taxonomy_matched = True
                resolved_subject_id = subj_res["subject_id"]
                taxonomy_depth = str(subj_res.get("taxonomy_depth") or "simple")

                if taxonomy_depth in ("chapter", "full"):
                    chapters = self._taxonomy_service.list_chapters(resolved_subject_id)
                    valid_chids = {AI_TAX_CHAPTER_NONE_VALUE}
                    for ch in chapters:
                        cid = ch["chapter_id"]
                        valid_chids.add(cid)
                        chapter_choices.append((ch["name"], cid))
                    if selected_chapter_id and selected_chapter_id in valid_chids:
                        chapter_value = selected_chapter_id
                    show_chapter_selector = True

                if taxonomy_depth == "full":
                    eff_ch_filter = (
                        None if (not chapter_value or chapter_value == AI_TAX_CHAPTER_NONE_VALUE) else chapter_value
                    )
                    concepts = self._taxonomy_service.list_concepts(
                        resolved_subject_id, chapter_id=eff_ch_filter
                    )
                    valid_coids = set()
                    for co in concepts:
                        coid = co["concept_id"]
                        valid_coids.add(coid)
                        concept_choices.append((co["name"], coid))
                    concept_values = [
                        c for c in (selected_concept_ids or []) if c in valid_coids
                    ]
                    show_concept_selector = True

        if taxonomy_matched:
            taxonomy_depth_html = (
                '<div style="font-size:12px; color:#475569; margin:2px 0 4px 0;">'
                f"{format_depth_badge_html(taxonomy_depth)} "
                '<span style="margin-left:6px;">章節與概念皆為選填，可留空由 AI 依教材自動規劃。</span></div>'
            )
        else:
            taxonomy_depth_html = (
                '<div style="font-size:12px; color:#64748B; margin:2px 0 4px 0;">'
                "此科目尚未建立正式分類（可直接練習，無須建立章節或概念）。</div>"
            )

        # 3. 嚴格依同科目、同 Workspace 解析可用教師風格（預設「不參考」；僅有同科同 Workspace 可用分析時才提供「參考」選項）
        style_profiles: List[Dict[str, Any]] = []
        try:
            style_svc = self._get_teacher_style_service()
            if style_subject_filter:
                app_res = style_svc.get_applicable_profiles_for_practice(
                    subject=style_subject_filter,
                    subject_id=resolved_subject_id,
                    workspace_id=ws_id,
                )
                style_profiles = list(app_res.get("profiles") or [])
            elif ws_id is not None:
                seen_pids = set()
                for ws_s in ws_subjects:
                    app_res = style_svc.get_applicable_profiles_for_practice(
                        subject=ws_s,
                        workspace_id=ws_id,
                    )
                    for sp in (app_res.get("profiles") or []):
                        pid_k = str(sp.get("profile_id") or "").strip()
                        if pid_k and pid_k not in seen_pids:
                            seen_pids.add(pid_k)
                            style_profiles.append(sp)
        except Exception:
            style_profiles = []

        has_applicable_styles = len(style_profiles) > 0
        style_choices: List[Tuple[str, str]] = [(AI_NO_STYLE_LABEL, AI_NO_STYLE_VALUE)]
        valid_style_ids = {AI_NO_STYLE_VALUE}
        for sp in style_profiles:
            pid = str(sp.get("profile_id") or "").strip()
            if not pid:
                continue
            valid_style_ids.add(pid)
            conf_lvl = str(sp.get("confidence_level") or "insufficient")
            conf_short = _CONFIDENCE_LABELS.get(conf_lvl, ("樣本不足",))[0]
            lbl = f"{sp.get('teacher', '未設定教師')}（{sp.get('subject', '')} · v{sp.get('current_version', 1)} · 可信度：{conf_short}）"
            style_choices.append((lbl, pid))

        style_ref_mode_choices = (
            [AI_STYLE_REF_NONE_LABEL, AI_STYLE_REF_USE_LABEL]
            if has_applicable_styles
            else [AI_STYLE_REF_NONE_LABEL]
        )
        if not has_applicable_styles:
            effective_style_ref_mode = AI_STYLE_REF_NONE_LABEL
            effective_style_val = AI_NO_STYLE_VALUE
        elif style_reference_mode == AI_STYLE_REF_NONE_LABEL:
            effective_style_ref_mode = AI_STYLE_REF_NONE_LABEL
            effective_style_val = AI_NO_STYLE_VALUE
        elif selected_style_id and selected_style_id != AI_NO_STYLE_VALUE and selected_style_id in valid_style_ids:
            effective_style_ref_mode = AI_STYLE_REF_USE_LABEL
            effective_style_val = selected_style_id
        elif style_reference_mode == AI_STYLE_REF_USE_LABEL:
            effective_style_ref_mode = AI_STYLE_REF_USE_LABEL
            effective_style_val = (
                selected_style_id
                if (selected_style_id in valid_style_ids and selected_style_id != AI_NO_STYLE_VALUE)
                else style_profiles[0]["profile_id"]
            )
        else:
            effective_style_ref_mode = AI_STYLE_REF_NONE_LABEL
            effective_style_val = AI_NO_STYLE_VALUE

        show_style_dropdown = bool(
            has_applicable_styles and effective_style_ref_mode == AI_STYLE_REF_USE_LABEL
        )
        style_info_html = self.render_teacher_style_info_html(
            effective_style_val, available_count=len(style_profiles)
        )

        # 4. 依範圍列出既有已生成 AI 練習題組（嚴格 Workspace 隔離）
        try:
            ai_sets = self.practice_service.list_ai_practice_sets(
                subject=style_subject_filter,
                workspace_id=ws_id,
                global_only=(ws_id is None),
            )
        except Exception:
            ai_sets = []

        existing_set_choices: List[Tuple[str, str]] = [(AI_NO_SET_LABEL, AI_NO_SET_VALUE)]
        for s in ai_sets:
            sid = str(s.get("set_id") or "").strip()
            if not sid:
                continue
            title = str(s.get("title") or f"{s.get('subject', '')} AI 題組").strip()
            q_cnt = int(s.get("question_count", 0))
            created = str(s.get("created_at") or "")[:10]
            existing_set_choices.append((f"{title}（{q_cnt} 題 · {created}）", sid))

        # 5. AI 服務狀態摘要（若有集中工作階段設定則即時顯示共用狀態，絕不暴露金鑰）
        ai_status_html = self.get_ai_status_html(ai_session_id)

        return {
            "scope_value": ws_id if ws_id is not None else AI_SCOPE_GLOBAL_VALUE,
            "scope_choices": scope_choices,
            "subject_choices": subject_choices,
            "subject_value": effective_subject_val,
            "resolved_subject_id": resolved_subject_id,
            "taxonomy_depth": taxonomy_depth,
            "taxonomy_depth_html": taxonomy_depth_html,
            "chapter_choices": chapter_choices,
            "chapter_value": chapter_value,
            "show_chapter_selector": show_chapter_selector,
            "concept_choices": concept_choices,
            "concept_values": concept_values,
            "show_concept_selector": show_concept_selector,
            "material_choices": material_choices,
            "has_applicable_styles": has_applicable_styles,
            "style_ref_mode_choices": style_ref_mode_choices,
            "style_ref_mode_value": effective_style_ref_mode,
            "show_style_dropdown": show_style_dropdown,
            "style_choices": style_choices,
            "style_value": effective_style_val,
            "style_info_html": style_info_html,
            "existing_set_choices": existing_set_choices,
            "scope_notice_html": scope_notice_html,
            "ai_status_html": ai_status_html,
        }

    # ==================== 既有考卷／錯題篩選選項 ====================

    def get_filter_options(self, selected_subject: str = ALL_SUBJECTS_LABEL) -> Dict[str, Any]:
        exams = self.practice_service.list_available_exams()
        exam_subjects = sorted({
            str(e.get("subject") or "").strip()
            for e in exams
            if str(e.get("subject") or "").strip()
        })
        exam_choices: List[Tuple[str, str]] = [(ALL_EXAMS_LABEL, ALL_EXAMS_LABEL)]
        for e in exams:
            if selected_subject and selected_subject != ALL_SUBJECTS_LABEL:
                if str(e.get("subject") or "").strip() != selected_subject:
                    continue
            exam_choices.append((_format_exam_choice_label(e), e["id"]))

        wrong_items = self.wrong_service.list_wrong_questions()
        wrong_subjects = sorted({
            str(w.get("subject") or "").strip()
            for w in wrong_items
            if str(w.get("subject") or "").strip()
        })

        return {
            "has_exams": len(exams) > 0,
            "wrong_total": len(wrong_items),
            "exam_subject_choices": [ALL_SUBJECTS_LABEL] + exam_subjects,
            "exam_choices": exam_choices,
            "qtype_choices": [ALL_QTYPES_LABEL, *_DEFAULT_QTYPES],
            "wrong_subject_choices": [ALL_SUBJECTS_LABEL] + wrong_subjects,
        }

    def _resolve_slot_question(self, slot: Dict[str, Any], session: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if slot.get("ai_set_id") and slot.get("ai_question_id"):
            ws_id = session.get("workspace_id") if isinstance(session, dict) else None
            q = self.practice_service.get_ai_question(
                slot["ai_set_id"],
                slot["ai_question_id"],
                workspace_id=ws_id,
                global_only=(ws_id is None),
            )
            if q is not None:
                return q
        return self.practice_service.resolve_question_for_display(slot["exam_id"], slot["question_id"])

    def _build_answer_key_panel(self, question: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not question or question.get("question_source") == "ai_generated":
            return {
                "ak_status_html": _render_notice_html("開始考卷練習後可於此處檢視或登錄目前題目的答案鍵。", "info"),
                "ak_answer": "",
                "ak_explanation": "",
                "ak_source": "user_manual",
                "can_save_ak": False,
                "can_verify_ak": False,
            }
        ak = self.practice_service.get_answer_key(question["exam_id"], question["question_id"])
        if ak is None:
            return {
                "ak_status_html": _render_notice_html(
                    "本題尚未登錄答案鍵。手動儲存後預設為「未確認」，須再次明確確認後才會啟用自動判分（計算題除外）。",
                    "info",
                ),
                "ak_answer": "",
                "ak_explanation": "",
                "ak_source": "user_manual",
                "can_save_ak": True,
                "can_verify_ak": False,
            }

        src_label = ANSWER_SOURCE_LABELS.get(ak.get("answer_source", "user_manual"), ak.get("answer_source", ""))
        if ak.get("is_verified") is True:
            st_html = _render_notice_html(
                f"答案鍵狀態：已確認（來源：{src_label}）。若修改並重新儲存，狀態將重設為「未確認」直到您再次確認。",
                "success",
            )
            can_verify = False
        else:
            st_html = _render_notice_html(
                f"答案鍵狀態：未確認（來源：{src_label}）。目前不會用於自動判分，請確認無誤後點擊「確認此答案鍵」。",
                "warning",
            )
            can_verify = True

        return {
            "ak_status_html": st_html,
            "ak_answer": ak.get("correct_answer", ""),
            "ak_explanation": ak.get("explanation", ""),
            "ak_source": ak.get("answer_source", "user_manual")
            if ak.get("answer_source") in VALID_ANSWER_SOURCES
            else "user_manual",
            "can_save_ak": True,
            "can_verify_ak": can_verify,
        }

    # ==================== 狀態視圖組裝 ====================

    def render_current_state(
        self,
        session: Optional[Dict[str, Any]],
        *,
        mode_label: str = MODE_EXAM_LABEL,
        status_notice_html: str = "",
        show_summary: bool = False,
    ) -> Dict[str, Any]:
        """根據目前輕量 session 狀態自正式服務組裝畫面輸出（完整相容 AI 個人化練習與既有 Sprint 1 模式）"""
        opts = self.get_filter_options()
        if not session or not session.get("slots"):
            summary_html = ""
            if show_summary and session is not None:
                summary_html = render_session_summary_html(compute_session_summary(session))
            ak_panel = self._build_answer_key_panel(None)
            return {
                "session": session,
                "mode_label": mode_label,
                "is_ai_mode": mode_label == MODE_AI_LABEL,
                "status_notice_html": status_notice_html,
                "question_html": _render_idle_question_html(
                    mode_label, opts["has_exams"], opts["wrong_total"]
                ),
                "has_active_session": False,
                "is_mcq_or_tf": False,
                "is_multi_select": False,
                "radio_choices": [],
                "radio_value": None,
                "checkbox_choices": [],
                "checkbox_value": [],
                "text_value": "",
                "text_label": "作答區（計算步驟或簡答）",
                "text_placeholder": "請輸入您的作答內容",
                "text_lines": 3,
                "can_auto_grade": False,
                "show_ai_submit": False,
                "show_auto_submit": False,
                "show_self_eval": False,
                "already_evaluated": False,
                "can_prev": False,
                "can_next": False,
                "feedback_html": "",
                "summary_html": summary_html,
                **ak_panel,
            }

        slots = session["slots"]
        idx = max(0, min(int(session.get("current_index", 0)), len(slots) - 1))
        session["current_index"] = idx
        slot = slots[idx]
        question = self._resolve_slot_question(slot, session=session)
        if question is None:
            fallback_mode = (
                MODE_AI_LABEL
                if session.get("practice_mode") == "ai_practice"
                else (MODE_WRONG_LABEL if session.get("practice_mode") == "wrong_retry" else MODE_EXAM_LABEL)
            )
            return self.render_current_state(
                None,
                mode_label=fallback_mode,
                status_notice_html=_render_notice_html("目前題目已無法載入，請重新出題或抽題。", "warning"),
            )

        pmode = session.get("practice_mode", "exam_practice")
        is_ai_session = (
            pmode == "ai_practice"
            or bool(slot.get("is_ai_question"))
            or (question.get("question_source") == "ai_generated")
        )
        slot_key = str(idx)
        sub_info = (session.get("submissions") or {}).get(slot_key)
        draft_val = (session.get("drafts") or {}).get(slot_key)

        q_type = str(question.get("question_type") or "")
        options = list(question.get("options") or [])

        if q_type == "選擇題" and options:
            is_choice = True
        is_multi = (q_type == "多選題" and bool(options))
        if is_multi:
            is_choice = False
            radio_choices = []
            checkbox_choices: List[Any] = options
        elif q_type == "是非題":
            is_choice = True
            checkbox_choices = []
            radio_choices = (
                [("正確（True）", "True"), ("錯誤（False）", "False")]
                if is_ai_session
                else ["True", "False"]
            )
        else:
            checkbox_choices = []
            if q_type == "選擇題" and options:
                is_choice = True
                radio_choices = options
            else:
                is_choice = False
                radio_choices = []

        if sub_info is not None:
            saved_ans = sub_info.get("user_answer", "")
        elif draft_val is not None:
            saved_ans = draft_val
        else:
            saved_ans = ""

        valid_choice_values = [
            c[1] if isinstance(c, tuple) else c for c in radio_choices
        ]
        radio_val = saved_ans if (is_choice and saved_ans in valid_choice_values) else None
        checkbox_val = (
            [v for v in saved_ans if v in checkbox_choices]
            if (is_multi and isinstance(saved_ans, list))
            else []
        )
        text_val = str(saved_ans) if (not is_choice and not is_multi) else ""

        if is_ai_session:
            already_submitted = sub_info is not None
            scope_lbl = self._get_workspace_display_label(
                slot.get("workspace_id") if "workspace_id" in slot else session.get("workspace_id")
            )
            if q_type == "申論題":
                text_label = "申論題作答區（請分段完整論述核心觀念、邏輯推論與例證）"
                text_placeholder = "請撰寫完整申論回答：建議分段闡述核心定義、推論過程、關鍵概念與具體例證..."
                text_lines = 10
            elif q_type == "計算題":
                text_label = "計算過程與最終答案（請寫下解題步驟，系統將依步驟與結果進行批改）"
                text_placeholder = "例如：\n步驟 1：先求條件補事件機率 ...\n步驟 2：套用乘法法則 ...\n最終答案：..."
                text_lines = 5
            else:
                text_label = "簡答作答區（請用自己的話說明核心概念與理由）"
                text_placeholder = "請輸入您的回答內容，建議涵蓋主要定義、理由與關鍵概念..."
                text_lines = 4
            finished = bool(session.get("finished")) or show_summary
            summary_html = render_session_summary_html(compute_session_summary(session)) if finished else ""
            ak_panel = self._build_answer_key_panel(None)
            resolved_mode_lbl = MODE_WRONG_LABEL if pmode == "wrong_retry" else MODE_AI_LABEL
            return {
                "session": session,
                "mode_label": resolved_mode_lbl,
                "is_ai_mode": resolved_mode_lbl == MODE_AI_LABEL,
                "status_notice_html": status_notice_html,
                "question_html": render_ai_question_html(
                    question, idx, len(slots), scope_label=scope_lbl
                ),
                "has_active_session": True,
                "is_mcq_or_tf": is_choice,
                "is_multi_select": is_multi,
                "radio_choices": radio_choices,
                "radio_value": radio_val,
                "checkbox_choices": checkbox_choices,
                "checkbox_value": checkbox_val,
                "text_value": text_val,
                "text_label": text_label,
                "text_placeholder": text_placeholder,
                "text_lines": text_lines,
                "can_auto_grade": True,
                "show_ai_submit": not already_submitted,
                "show_auto_submit": False,
                "show_self_eval": False,
                "already_evaluated": already_submitted,
                "can_prev": idx > 0,
                "can_next": idx < len(slots) - 1,
                "feedback_html": render_ai_grading_feedback_html(sub_info),
                "summary_html": summary_html,
                **ak_panel,
            }

        # 原始考古題練習 / 錯題重練模式（100% 保留原有行為）
        already_evaluated = bool(sub_info and sub_info.get("evaluation_status") == "evaluated")
        can_auto = bool(question.get("can_auto_grade"))
        show_auto = can_auto and not already_evaluated
        show_self = (not can_auto) and not already_evaluated
        finished = bool(session.get("finished")) or show_summary
        summary_html = render_session_summary_html(compute_session_summary(session)) if finished else ""
        ak_panel = self._build_answer_key_panel(question)

        return {
            "session": session,
            "mode_label": MODE_WRONG_LABEL if pmode == "wrong_retry" else MODE_EXAM_LABEL,
            "is_ai_mode": False,
            "status_notice_html": status_notice_html,
            "question_html": render_practice_question_html(question, idx, len(slots), pmode),
            "has_active_session": True,
            "is_mcq_or_tf": is_choice,
            "radio_choices": radio_choices,
            "radio_value": radio_val,
            "text_value": text_val,
            "text_label": "作答區（計算步驟或簡答）",
            "text_placeholder": "請輸入您的作答內容或計算結果（本題採自評模式）",
            "text_lines": 3,
            "can_auto_grade": can_auto,
            "show_ai_submit": False,
            "show_auto_submit": show_auto,
            "show_self_eval": show_self,
            "already_evaluated": already_evaluated,
            "can_prev": idx > 0,
            "can_next": idx < len(slots) - 1,
            "feedback_html": render_submission_feedback_html(sub_info),
            "summary_html": summary_html,
            **ak_panel,
        }

    # ==================== 模式切換與 AI 出題／載入 ====================

    @staticmethod
    def _parse_count(count_choice: Any) -> Optional[int]:
        raw = str(count_choice or "全部").strip()
        if raw in ("全部", AI_AUTO_OPTION, ""):
            return None
        try:
            val = int(raw)
            return val if val >= 1 else None
        except ValueError:
            return None

    def switch_mode(self, new_mode_label: str) -> Dict[str, Any]:
        """切換練習模式（清空先前 session，避免不同模式之題目或紀錄混淆）"""
        if new_mode_label == MODE_AI_LABEL:
            mode_clean = MODE_AI_LABEL
        elif new_mode_label == MODE_WRONG_LABEL:
            mode_clean = MODE_WRONG_LABEL
        else:
            mode_clean = MODE_EXAM_LABEL
        return self.render_current_state(None, mode_label=mode_clean, status_notice_html="")

    def _build_ai_session(
        self,
        *,
        ai_set_id: str,
        questions: List[Dict[str, Any]],
        workspace_id: Optional[str],
    ) -> Dict[str, Any]:
        slots = []
        for q in questions:
            sid = str(q.get("set_id") or ai_set_id).strip()
            qid = str(q.get("ai_question_id") or q.get("question_id") or "").strip()
            qref = str(q.get("question_ref") or f"ai_set_{sid}::{qid}")
            slots.append({
                "ai_set_id": sid,
                "ai_question_id": qid,
                "exam_id": f"ai_set_{sid}",
                "question_id": qid,
                "question_ref": qref,
                "submission_id": str(uuid.uuid4()),
            })
        return {
            "practice_mode": "ai_practice",
            "ai_set_id": ai_set_id,
            "workspace_id": workspace_id,
            "slots": slots,
            "current_index": 0,
            "drafts": {},
            "submissions": {},
            "finished": False,
        }

    def generate_ai_practice_set(
        self,
        *,
        scope_value: str = AI_SCOPE_GLOBAL_VALUE,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_ids: Optional[List[str]] = None,
        unit_or_concept: str = "",
        count_choice: str = AI_AUTO_OPTION,
        difficulty_choice: str = AI_AUTO_OPTION,
        question_types: Optional[List[str]] = None,
        material_ids: Optional[List[str]] = None,
        style_profile_id: Optional[str] = AI_NO_STYLE_VALUE,
        style_reference_mode: Optional[str] = None,
        ai_source_label: str = AI_SOURCE_PLATFORM_LABEL,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """呼叫 AIQuestionGeneratorService 產生全新練習題組並啟動練習（絕不繞過 Workspace 白名單與服務驗證）"""
        ws_id = self._parse_scope_workspace_id(scope_value)
        clean_subj = ""
        if subject and str(subject).strip() not in (AI_AUTO_OPTION, ALL_SUBJECTS_LABEL):
            clean_subj = str(subject).strip()

        if ws_id is None and not clean_subj and not subject_id:
            return self.render_current_state(
                None,
                mode_label=MODE_AI_LABEL,
                status_notice_html=_render_notice_html(
                    "請先選擇科目（或先至「教材管理」上傳對應科目教材）後再生成練習題。",
                    "warning",
                ),
            )

        count_val = self._parse_count(count_choice)
        diff_val = (
            None
            if (not difficulty_choice or str(difficulty_choice).strip() == AI_AUTO_OPTION)
            else str(difficulty_choice).strip()
        )
        qtypes_val = [str(qt).strip() for qt in (question_types or []) if str(qt).strip()] or None
        mat_ids_val = [str(m).strip() for m in (material_ids or []) if str(m).strip()] or None
        if style_reference_mode == AI_STYLE_REF_NONE_LABEL:
            style_id_val = None
        else:
            style_id_val = (
                None
                if (not style_profile_id or str(style_profile_id).strip() == AI_NO_STYLE_VALUE)
                else str(style_profile_id).strip()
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

        # 解析選填正式分類 ID（不強迫建立分類，未建立分類之科目可照常出題）
        eff_subject_id = str(subject_id or "").strip() or None
        if not eff_subject_id and clean_subj and self._taxonomy_service is not None:
            s_res = TaxonomyResolver(self._taxonomy_service).resolve_subject(
                clean_subj, workspace_id=ws_id
            )
            if s_res.get("matched") and s_res.get("subject_id"):
                eff_subject_id = s_res["subject_id"]
        eff_chapter_id = (
            None
            if (not chapter_id or str(chapter_id).strip() == AI_TAX_CHAPTER_NONE_VALUE)
            else str(chapter_id).strip()
        )
        eff_concept_ids = [
            str(c).strip() for c in (concept_ids or []) if str(c).strip()
        ] or None

        try:
            res = self._get_ai_generator_service().generate_practice_set(
                subject=clean_subj,
                subject_id=eff_subject_id,
                chapter_id=eff_chapter_id,
                concept_ids=eff_concept_ids,
                workspace_id=ws_id,
                material_ids=mat_ids_val,
                unit_or_concept=str(unit_or_concept or "").strip(),
                count=count_val,
                difficulty=diff_val,
                question_types=qtypes_val,
                style_profile_id=style_id_val,
                reference_teacher_style=True if style_id_val else False,
                ai_source=ai_source,
                provider=eff_provider,
                model=eff_model,
                personal_key=eff_personal_key,
            )
        except (AIQuestionGeneratorError, ValueError) as exc:
            return self.render_current_state(
                None,
                mode_label=MODE_AI_LABEL,
                status_notice_html=_render_notice_html(
                    f"無法生成 AI 練習題：{_sanitize_ui_error(exc, eff_personal_key)}",
                    "warning",
                ),
            )
        except Exception as exc:
            return self.render_current_state(
                None,
                mode_label=MODE_AI_LABEL,
                status_notice_html=_render_notice_html(
                    f"AI 出題服務暫時發生異常：{_sanitize_ui_error(exc, eff_personal_key)}",
                    "error",
                ),
            )

        status = str(res.get("status") or "")
        msg = _sanitize_ui_error(res.get("message") or "", eff_personal_key)

        if status not in ("success", "partial_success"):
            level = "warning" if status in ("missing_material_basis", "ai_unavailable") else "error"
            return self.render_current_state(
                None,
                mode_label=MODE_AI_LABEL,
                status_notice_html=_render_notice_html(msg or "未能成功生成練習題。", level),
            )

        questions = [q for q in (res.get("questions") or []) if _is_resolvable_question(q)]
        set_meta = res.get("set_meta") or {}
        set_id = str(set_meta.get("set_id") or "").strip()
        if not set_id or not questions:
            return self.render_current_state(
                None,
                mode_label=MODE_AI_LABEL,
                status_notice_html=_render_notice_html("生成的題組無有效題目，請稍後重試。", "error"),
            )

        session = self._build_ai_session(
            ai_set_id=set_id,
            questions=questions,
            workspace_id=set_meta.get("workspace_id"),
        )
        notice_level = "success" if status == "success" else "warning"
        notice_text = (
            f"已依據課程教材生成 {len(questions)} 道全新 AI 練習題，請開始逐題作答。"
            if status == "success"
            else (msg or f"已完成部分出題（共 {len(questions)} 題通過品質驗證），請開始逐題作答。")
        )
        return self.render_current_state(
            session,
            mode_label=MODE_AI_LABEL,
            status_notice_html=_render_notice_html(notice_text, notice_level),
        )

    def load_existing_ai_set(
        self,
        set_id: Optional[str],
        *,
        scope_value: str = AI_SCOPE_GLOBAL_VALUE,
    ) -> Dict[str, Any]:
        """透過 PracticeService.draw_practice_questions(mode='ai_practice') 載入既生成題組（嚴格執行 Workspace 隔離）"""
        sid = str(set_id or "").strip()
        if not sid or sid == AI_NO_SET_VALUE:
            return self.render_current_state(
                None,
                mode_label=MODE_AI_LABEL,
                status_notice_html=_render_notice_html("請先選擇一份既有 AI 練習題組。", "warning"),
            )

        ws_id = self._parse_scope_workspace_id(scope_value)
        drawn = self.practice_service.draw_practice_questions(
            mode="ai_practice",
            ai_set_id=sid,
            workspace_id=ws_id,
            global_only=(ws_id is None),
        )
        valid_drawn = [q for q in drawn if _is_resolvable_question(q)]
        if not valid_drawn:
            return self.render_current_state(
                None,
                mode_label=MODE_AI_LABEL,
                status_notice_html=_render_notice_html(
                    "找不到符合目前範圍之 AI 練習題組（或該題組屬於其他學習資料夾，依隔離規則無法跨空間載入）。",
                    "warning",
                ),
            )

        session = self._build_ai_session(
            ai_set_id=sid,
            questions=valid_drawn,
            workspace_id=ws_id,
        )
        return self.render_current_state(
            session,
            mode_label=MODE_AI_LABEL,
            status_notice_html=_render_notice_html(
                f"已載入既有 AI 練習題組（共 {len(valid_drawn)} 題），請開始作答。",
                "info",
            ),
        )

    # ==================== Step 5A：AI 個人化練習作答與自動批改 ====================

    def submit_ai_current_answer(
        self,
        session: Optional[Dict[str, Any]],
        radio_answer: Optional[str],
        text_answer: Optional[str],
        *,
        checkbox_answer: Optional[List[str]] = None,
        ai_source_label: str = AI_SOURCE_PLATFORM_LABEL,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """透過 PracticeService.submit_ai_answer() 提交作答並自動批改（嚴格使用 submission_id 冪等防重送）"""
        if not session or not session.get("slots"):
            return self.render_current_state(
                session,
                mode_label=MODE_AI_LABEL,
                status_notice_html=_render_notice_html("請先生成或載入 AI 練習題組後再提交作答。", "warning"),
            )

        idx = int(session.get("current_index", 0))
        slot_key = str(idx)
        slot = session["slots"][idx]
        pmode = session.get("practice_mode", "ai_practice")
        mode_lbl = MODE_WRONG_LABEL if pmode == "wrong_retry" else MODE_AI_LABEL
        if pmode != "ai_practice" and not slot.get("is_ai_question"):
            return self.render_current_state(
                session,
                mode_label=mode_lbl,
                status_notice_html=_render_notice_html("本題並非 AI 生成題目，請使用對應作答按鈕提交。", "warning"),
            )
        question = self._resolve_slot_question(slot, session=session)
        if question is None:
            return self.render_current_state(
                session,
                mode_label=mode_lbl,
                status_notice_html=_render_notice_html("目前題目已無法載入，無法進行批改。", "error"),
            )

        q_type = str(question.get("question_type") or "")
        is_multi = q_type == "多選題" and bool(question.get("options"))
        is_choice = (q_type == "選擇題" and bool(question.get("options"))) or q_type == "是非題"
        if is_multi:
            raw_user_answer = list(checkbox_answer) if isinstance(checkbox_answer, (list, tuple)) else (
                list(radio_answer) if isinstance(radio_answer, (list, tuple)) else []
            )
        elif is_choice:
            raw_user_answer = radio_answer
        else:
            raw_user_answer = "" if text_answer is None else str(text_answer)

        # 保留草稿以便異常或空答時不遺失使用者輸入
        drafts = session.setdefault("drafts", {})
        if raw_user_answer is not None:
            drafts[slot_key] = raw_user_answer

        submissions = session.setdefault("submissions", {})
        existing_sub = submissions.get(slot_key)
        if existing_sub is not None:
            # 仍透過既有 submission_id 確認後端冪等性（絕不重複批改、絕不覆寫歷史）
            updated_existing = dict(existing_sub)
            updated_existing["notice"] = "本題已完成送出，系統已透過 submission_id 防重複機制保留原批改紀錄，不重複批改。"
            submissions[slot_key] = updated_existing
            return self.render_current_state(session, mode_label=mode_lbl)

        is_empty_answer = (
            (is_multi and len(raw_user_answer) == 0)
            or (not is_multi and (raw_user_answer is None or not str(raw_user_answer).strip()))
        )
        if is_empty_answer:
            msg = (
                "請至少選擇一個選項再提交答案。"
                if is_multi
                else ("請先選擇一個選項再提交答案。" if is_choice else "請先輸入您的作答內容再提交批改。")
            )
            return self.render_current_state(
                session,
                mode_label=mode_lbl,
                status_notice_html=_render_notice_html(msg, "warning"),
            )

        sub_id = str(slot.get("submission_id") or "").strip()
        if not sub_id:
            sub_id = str(uuid.uuid4())
            slot["submission_id"] = sub_id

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
        ws_id = slot.get("workspace_id") if "workspace_id" in slot else session.get("workspace_id")
        eff_pmode = "wrong_retry" if pmode == "wrong_retry" else "ai_practice"

        try:
            res = self.practice_service.submit_ai_answer(
                slot["ai_set_id"],
                slot["ai_question_id"],
                raw_user_answer,
                submission_id=sub_id,
                practice_mode=eff_pmode,
                workspace_id=ws_id,
                global_only=(ws_id is None),
                ai_source=ai_source,
                provider=eff_provider,
                model=eff_model,
                personal_key=eff_personal_key,
                auto_add_to_wrong_book=True,
            )
        except PracticeServiceError as exc:
            # API／服務驗證失敗絕不顯示為學生答錯，保留原草稿
            return self.render_current_state(
                session,
                mode_label=mode_lbl,
                status_notice_html=_render_notice_html(
                    f"送出批改未完成（未判定為答錯，您的作答已保留）：{_sanitize_ui_error(exc, eff_personal_key)}",
                    "warning",
                ),
            )
        except Exception as exc:
            return self.render_current_state(
                session,
                mode_label=mode_lbl,
                status_notice_html=_render_notice_html(
                    f"批改服務暫時無法完成（未判定為答錯，您的作答已保留）：{_sanitize_ui_error(exc, eff_personal_key)}",
                    "error",
                ),
            )

        rec = res["record"]
        grading_res = res["grading_result"]
        dup_flag = bool(res.get("duplicate_submission"))
        submissions[slot_key] = {
            "practice_record_id": rec.get("practice_record_id"),
            "submission_id": sub_id,
            "question_ref": rec.get("question_ref") or slot["question_ref"],
            "user_answer": rec.get("user_answer", ""),
            "status": rec.get("status"),
            "is_correct": rec.get("is_correct"),
            "score": rec.get("score"),
            "max_score": rec.get("max_score", 100.0),
            "review_reason": rec.get("review_reason", ""),
            "grading_result": grading_res,
            "material_citations": rec.get("material_citations") or [],
            "wrong_updated": (
                rec.get("status") == "graded"
                and rec.get("is_correct") is False
                and res.get("wrong_question") is not None
            ),
            "notice": "偵測到重複提交（相同 submission_id），已直接回傳既有批改紀錄。" if dup_flag else "",
        }
        return self.render_current_state(session, mode_label=mode_lbl)

    # ==================== 既有考卷練習與錯題重練（完全向後相容） ====================

    def start_exam_practice(
        self,
        subject_filter: str = ALL_SUBJECTS_LABEL,
        exam_id_filter: str = ALL_EXAMS_LABEL,
        qtype_filter: str = ALL_QTYPES_LABEL,
        count_choice: str = "10",
    ) -> Dict[str, Any]:
        """開始考卷練習模式抽題"""
        subj = None if (not subject_filter or subject_filter == ALL_SUBJECTS_LABEL) else subject_filter
        eid = None if (not exam_id_filter or exam_id_filter == ALL_EXAMS_LABEL) else exam_id_filter
        qt = None if (not qtype_filter or qtype_filter == ALL_QTYPES_LABEL) else qtype_filter
        cnt = self._parse_count(count_choice)

        drawn = self.practice_service.draw_practice_questions(
            mode="exam_practice",
            subject=subj,
            exam_id=eid,
            question_type=qt,
            count=cnt,
            shuffle=False,
        )
        valid_drawn = [q for q in drawn if _is_resolvable_question(q)]
        if not valid_drawn:
            return self.render_current_state(
                None,
                mode_label=MODE_EXAM_LABEL,
                status_notice_html=_render_notice_html(
                    "目前篩選條件下沒有符合的考題，請放寬篩選條件或先於「教師考題分析」辨識考卷題目。",
                    "warning",
                ),
            )

        session = {
            "practice_mode": "exam_practice",
            "slots": [
                {
                    "exam_id": q["exam_id"],
                    "question_id": q["question_id"],
                    "question_ref": q["question_ref"],
                }
                for q in valid_drawn
            ],
            "current_index": 0,
            "drafts": {},
            "submissions": {},
            "finished": False,
        }
        return self.render_current_state(
            session,
            mode_label=MODE_EXAM_LABEL,
            status_notice_html=_render_notice_html(
                f"已載入 {len(valid_drawn)} 道考題，開始考卷練習。",
                "info",
            ),
        )

    def start_wrong_retry(
        self,
        subject_filter: str = ALL_SUBJECTS_LABEL,
        status_filter_label: str = WRONG_FILTER_ACTIVE,
        count_choice: str = "10",
    ) -> Dict[str, Any]:
        """開始錯題重練模式抽題（僅抽取現存且可解析之錯題）"""
        subj = None if (not subject_filter or subject_filter == ALL_SUBJECTS_LABEL) else subject_filter
        statuses = WRONG_STATUS_FILTER_MAP.get(status_filter_label, ("待複習", "複習中"))
        cnt = self._parse_count(count_choice)

        drawn = self.practice_service.draw_practice_questions(
            mode="wrong_retry",
            subject=subj,
            wrong_statuses=statuses,
            count=cnt,
            shuffle=False,
        )
        valid_drawn = [q for q in drawn if _is_resolvable_question(q)]
        if not valid_drawn:
            return self.render_current_state(
                None,
                mode_label=MODE_WRONG_LABEL,
                status_notice_html=_render_notice_html(
                    "目前條件下沒有可重練的錯題。請調整篩選條件、先進行練習，或前往「錯題管理」檢視。",
                    "warning",
                ),
            )

        slots = []
        for q in valid_drawn:
            eid = str(q.get("exam_id") or "")
            is_ai_q = (q.get("question_source") == "ai_generated") or eid.startswith("ai_set_")
            slot_obj: Dict[str, Any] = {
                "exam_id": eid,
                "question_id": q["question_id"],
                "question_ref": q["question_ref"],
            }
            if is_ai_q:
                slot_obj["is_ai_question"] = True
                slot_obj["ai_set_id"] = q.get("set_id") or (eid[7:] if eid.startswith("ai_set_") else "")
                slot_obj["ai_question_id"] = q.get("ai_question_id") or q["question_id"]
                slot_obj["workspace_id"] = q.get("workspace_id")
                slot_obj["submission_id"] = str(uuid.uuid4())
            slots.append(slot_obj)

        session = {
            "practice_mode": "wrong_retry",
            "slots": slots,
            "current_index": 0,
            "drafts": {},
            "submissions": {},
            "finished": False,
        }
        return self.render_current_state(
            session,
            mode_label=MODE_WRONG_LABEL,
            status_notice_html=_render_notice_html(
                f"已載入 {len(valid_drawn)} 道錯題，開始錯題重練。",
                "info",
            ),
        )

    def start_targeted_wrong_retry(self, wrong_identifier: str) -> Dict[str, Any]:
        """自錯題管理頁精確載入指定 wrong_id 或 question_ref 進行單題重練（絕不隨機抽題）"""
        clean_id = str(wrong_identifier or "").strip()
        if not clean_id:
            return self.render_current_state(
                None,
                mode_label=MODE_WRONG_LABEL,
                status_notice_html=_render_notice_html("未指定重練錯題。", "warning"),
            )

        wrong_item = self.wrong_service.get_wrong_question_by_id(clean_id)
        if wrong_item is None:
            return self.render_current_state(
                None,
                mode_label=MODE_WRONG_LABEL,
                status_notice_html=_render_notice_html(
                    "指定的錯題已不存在或已被刪除，無法啟動重練。", "error"
                ),
            )

        resolved = self.practice_service.resolve_question_for_display(
            wrong_item["exam_id"], wrong_item["question_id"]
        )
        if not _is_resolvable_question(resolved):
            return self.render_current_state(
                None,
                mode_label=MODE_WRONG_LABEL,
                status_notice_html=_render_notice_html(
                    "指定的錯題內容無法解析，請返回錯題管理檢查。", "error"
                ),
            )

        eid = str(wrong_item.get("exam_id") or "")
        is_ai_q = (wrong_item.get("question_source") == "ai_generated") or eid.startswith("ai_set_")
        target_slot: Dict[str, Any] = {
            "exam_id": eid,
            "question_id": wrong_item["question_id"],
            "question_ref": wrong_item["question_ref"],
        }
        if is_ai_q:
            target_slot["is_ai_question"] = True
            target_slot["ai_set_id"] = wrong_item.get("ai_set_id") or (eid[7:] if eid.startswith("ai_set_") else "")
            target_slot["ai_question_id"] = wrong_item["question_id"]
            target_slot["workspace_id"] = wrong_item.get("workspace_id")
            target_slot["submission_id"] = str(uuid.uuid4())

        session = {
            "practice_mode": "wrong_retry",
            "targeted_wrong_id": wrong_item["wrong_id"],
            "workspace_id": wrong_item.get("workspace_id") if is_ai_q else None,
            "slots": [target_slot],
            "current_index": 0,
            "drafts": {},
            "submissions": {},
            "finished": False,
        }
        disp = resolved.get("display_number") or wrong_item["question_id"]
        return self.render_current_state(
            session,
            mode_label=MODE_WRONG_LABEL,
            status_notice_html=_render_notice_html(
                f"已自錯題管理精確載入指定錯題「{disp}」進行重練。", "info"
            ),
        )

    def submit_current_answer(
        self,
        session: Optional[Dict[str, Any]],
        radio_answer: Optional[str],
        text_answer: Optional[str],
        *,
        action: str = "auto",
        mistake_reason: str = "",
        notes: str = "",
    ) -> Dict[str, Any]:
        """提交考卷練習／錯題重練目前題目作答（完整保留 Sprint 1 防重送與自評規則）"""
        if not session or not session.get("slots"):
            return self.render_current_state(
                session,
                status_notice_html=_render_notice_html("請先開始練習再提交作答。", "warning"),
            )

        idx = int(session.get("current_index", 0))
        slot_key = str(idx)
        slot = session["slots"][idx]
        question = self._resolve_slot_question(slot, session=session)
        if question is None:
            return self.render_current_state(
                session,
                status_notice_html=_render_notice_html("目前題目已無法載入。", "error"),
            )

        submissions = session.setdefault("submissions", {})
        existing_sub = submissions.get(slot_key)

        if existing_sub and existing_sub.get("evaluation_status") == "evaluated":
            existing_sub = dict(existing_sub)
            existing_sub["notice"] = "本題已完成提交，不重複保存作答紀錄；請前往下一題或結束練習。"
            submissions[slot_key] = existing_sub
            return self.render_current_state(session)

        if existing_sub and existing_sub.get("evaluation_status") == "pending_self_eval":
            if action == "unassessed":
                existing_sub = dict(existing_sub)
                existing_sub["notice"] = "本題已記錄為暫不評估，不重複保存；您可直接點選「我答對了」或「我答錯了」補填自評。"
                submissions[slot_key] = existing_sub
                return self.render_current_state(session)
            if action in ("self_correct", "self_wrong"):
                eval_bool = (action == "self_correct")
                res = self.practice_service.submit_self_evaluation(
                    existing_sub["record_id"],
                    is_correct=eval_bool,
                    mistake_reason=mistake_reason,
                    notes=notes,
                    auto_add_to_wrong_book=True,
                )
                rec = res["record"]
                submissions[slot_key] = {
                    "record_id": rec["record_id"],
                    "question_ref": slot["question_ref"],
                    "user_answer": rec.get("user_answer", ""),
                    "grading_mode": rec["grading_mode"],
                    "is_correct": rec["is_correct"],
                    "evaluation_status": rec["evaluation_status"],
                    "standard_answer": rec.get("correct_answer_snapshot"),
                    "explanation": rec.get("explanation_snapshot", ""),
                    "wrong_updated": (eval_bool is False and res.get("wrong_question") is not None),
                    "notice": "",
                }
                return self.render_current_state(session)

        q_type = str(question.get("question_type") or "")
        is_choice = (q_type == "選擇題" and bool(question.get("options"))) or q_type == "是非題"
        user_answer = str(radio_answer or "").strip() if is_choice else str(text_answer or "").strip()

        can_auto = bool(question.get("can_auto_grade"))
        if action == "auto":
            if not can_auto:
                return self.render_current_state(
                    session,
                    status_notice_html=_render_notice_html(
                        "本題無已確認標準答案或不支援自動判分，請使用下方自評按鈕。", "warning"
                    ),
                )
            if not user_answer:
                return self.render_current_state(
                    session,
                    status_notice_html=_render_notice_html("請先選擇一個選項再提交。", "warning"),
                )
            self_eval_flag: Optional[bool] = None
        elif action == "self_correct":
            self_eval_flag = True
        elif action == "self_wrong":
            self_eval_flag = False
        elif action == "unassessed":
            self_eval_flag = None
        else:
            return self.render_current_state(
                session,
                status_notice_html=_render_notice_html(f"不支援的提交動作：{action}", "error"),
            )

        try:
            res = self.practice_service.submit_answer(
                slot["exam_id"],
                slot["question_id"],
                user_answer,
                practice_mode=session.get("practice_mode", "exam_practice"),
                self_eval_is_correct=self_eval_flag,
                mistake_reason=mistake_reason,
                notes=notes,
                auto_add_to_wrong_book=True,
            )
        except PracticeServiceError as exc:
            return self.render_current_state(
                session,
                status_notice_html=_render_notice_html(f"提交失敗：{exc}", "error"),
            )

        rec = res["record"]
        submissions[slot_key] = {
            "record_id": rec["record_id"],
            "question_ref": slot["question_ref"],
            "user_answer": rec.get("user_answer", ""),
            "grading_mode": res["grading_mode"],
            "is_correct": res["is_correct"],
            "evaluation_status": res["evaluation_status"],
            "standard_answer": res.get("standard_answer"),
            "explanation": res.get("explanation") or "",
            "wrong_updated": (res["is_correct"] is False and res.get("wrong_question") is not None),
            "notice": "",
        }
        return self.render_current_state(session)

    # ==================== 題目導覽（提交前保留草稿）與結束摘要 ====================

    def navigate_question(
        self,
        session: Optional[Dict[str, Any]],
        delta: int,
        radio_answer: Optional[str] = None,
        text_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not session or not session.get("slots"):
            return self.render_current_state(session)

        cur_idx = int(session.get("current_index", 0))
        cur_key = str(cur_idx)
        # 若尚未提交，切換題目前自動保存草稿，切回時完整還原
        if cur_key not in (session.get("submissions") or {}):
            slot = session["slots"][cur_idx]
            question = self._resolve_slot_question(slot, session=session)
            if question is not None:
                q_type = str(question.get("question_type") or "")
                is_choice = (q_type == "選擇題" and bool(question.get("options"))) or q_type == "是非題"
                draft_candidate = radio_answer if is_choice else text_answer
                if draft_candidate is not None and str(draft_candidate) != "":
                    session.setdefault("drafts", {})[cur_key] = draft_candidate

        new_idx = max(0, min(cur_idx + delta, len(session["slots"]) - 1))
        session["current_index"] = new_idx
        mode_lbl = (
            MODE_AI_LABEL
            if session.get("practice_mode") == "ai_practice"
            else (MODE_WRONG_LABEL if session.get("practice_mode") == "wrong_retry" else MODE_EXAM_LABEL)
        )
        return self.render_current_state(session, mode_label=mode_lbl)

    def finish_session(self, session: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not session or not session.get("slots"):
            return self.render_current_state(
                session,
                status_notice_html=_render_notice_html("目前沒有進行中的練習。", "info"),
            )
        session["finished"] = True
        mode_lbl = (
            MODE_AI_LABEL
            if session.get("practice_mode") == "ai_practice"
            else (MODE_WRONG_LABEL if session.get("practice_mode") == "wrong_retry" else MODE_EXAM_LABEL)
        )
        return self.render_current_state(
            session,
            mode_label=mode_lbl,
            status_notice_html=_render_notice_html("本次練習已結束，請檢視下方統計摘要。", "success"),
            show_summary=True,
        )

    # ==================== 考卷模式答案鍵登錄與明確確認 ====================

    def save_current_answer_key(
        self,
        session: Optional[Dict[str, Any]],
        correct_answer: str,
        explanation: str,
        answer_source: str,
    ) -> Dict[str, Any]:
        """儲存目前題目答案鍵（一律設為 is_verified=False，即使原本已確認亦重設回未確認）"""
        if not session or not session.get("slots"):
            return self.render_current_state(
                session,
                status_notice_html=_render_notice_html("請先開始練習並載入題目後再登錄答案鍵。", "warning"),
            )
        slot = session["slots"][int(session.get("current_index", 0))]
        try:
            self.practice_service.set_answer_key(
                slot["exam_id"],
                slot["question_id"],
                correct_answer,
                explanation=explanation,
                answer_source=answer_source or "user_manual",
                is_verified=False,
            )
            notice = _render_notice_html(
                "已儲存答案鍵並設為「未確認」狀態；請檢查無誤後再點擊「確認此答案鍵」以啟用自動判分。",
                "info",
            )
        except PracticeServiceError as exc:
            notice = _render_notice_html(f"儲存答案鍵失敗：{exc}", "error")
        return self.render_current_state(session, status_notice_html=notice)

    def verify_current_answer_key(self, session: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """明確確認目前題目之答案鍵，啟用單選／是非題自動判分"""
        if not session or not session.get("slots"):
            return self.render_current_state(
                session,
                status_notice_html=_render_notice_html("請先載入題目。", "warning"),
            )
        slot = session["slots"][int(session.get("current_index", 0))]
        try:
            self.practice_service.verify_answer_key(
                slot["exam_id"], slot["question_id"], verified=True
            )
            notice = _render_notice_html(
                "答案鍵已確認。若本題為單選題或是非題，現在已啟用自動判分。",
                "success",
            )
        except PracticeServiceError as exc:
            notice = _render_notice_html(f"確認答案鍵失敗：{exc}", "error")
        return self.render_current_state(session, status_notice_html=notice)

    def apply_weakness_practice_target(
        self,
        payload: Optional[Dict[str, Any]],
        *,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """套用由「學習診斷」傳遞之弱點範圍，自動切至 AI 個人化練習並預填科目、工作區與概念焦點"""
        data = payload if isinstance(payload, dict) else {}
        ws_id = str(data.get("workspace_id") or "").strip() or None
        scope_val = ws_id if ws_id else AI_SCOPE_GLOBAL_VALUE
        subj_val = str(data.get("subject") or "").strip() or None
        ch_id = str(data.get("chapter_id") or "").strip() or AI_TAX_CHAPTER_NONE_VALUE
        co_id = str(data.get("concept_id") or "").strip() or None
        unit_text = str(data.get("unit_or_concept") or "").strip()
        src_lbl = str(data.get("source_label") or "").strip()

        ai_opts = self.get_ai_setup_options(
            scope_value=scope_val,
            selected_subject=subj_val,
            selected_chapter_id=ch_id,
            selected_concept_ids=[co_id] if co_id else [],
            selected_style_id=AI_NO_STYLE_VALUE,
            ai_session_id=ai_session_id,
        )
        focus_desc = unit_text or subj_val or "選定弱點"
        notice_text = (
            f"已由「學習診斷」載入補強範圍：{focus_desc}。"
            "系統已為您選好對應範圍與核心概念，請確認題數、難度或教材後點擊「生成 AI 練習題」。"
        )
        if src_lbl and focus_desc not in src_lbl:
            notice_text = f"已由「{src_lbl}」載入補強範圍：{focus_desc}。請確認設定後點擊「生成 AI 練習題」。"

        view = self.render_current_state(
            None,
            mode_label=MODE_AI_LABEL,
            status_notice_html=_render_notice_html(notice_text, "info"),
        )
        return {
            "ai_opts": ai_opts,
            "unit_or_concept": unit_text,
            "view": view,
        }

    def export_current_session_pdf(
        self,
        session: Optional[Dict[str, Any]],
        *,
        version: str = "student",
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """將目前練習工作階段的題目匯出為學生作答版或教師參考版 PDF。"""
        from src.data.pdf_export_service import PdfExportService

        if not isinstance(session, dict) or not session.get("slots"):
            return {
                "success": False,
                "file_path": None,
                "notice_html": _render_notice_html(
                    "目前尚未載入練習題目，請先產生 AI 練習題或開始練習後再匯出 PDF。",
                    "warning",
                ),
                "error": "目前尚未載入練習題目",
            }

        questions: List[Dict[str, Any]] = []
        for slot in session.get("slots") or []:
            q = self._resolve_slot_question(slot, session)
            if isinstance(q, dict):
                q_copy = dict(q)
                # 若為原始考卷題目且尚未內嵌答案／解析，補齊已登錄答案鍵（僅供教師參考版使用）
                if q_copy.get("question_source") != "ai_generated" and q_copy.get("exam_id") and q_copy.get("question_id"):
                    ak = self.practice_service.get_answer_key(q_copy["exam_id"], q_copy["question_id"])
                    if isinstance(ak, dict):
                        if not q_copy.get("correct_answer") and ak.get("correct_answer"):
                            q_copy["correct_answer"] = ak.get("correct_answer")
                        if not q_copy.get("explanation") and ak.get("explanation"):
                            q_copy["explanation"] = ak.get("explanation")
                questions.append(q_copy)

        if not questions:
            return {
                "success": False,
                "file_path": None,
                "notice_html": _render_notice_html("找不到可匯出的題目內容，請重新產生或載入練習。", "warning"),
                "error": "找不到可匯出的題目內容",
            }

        res = PdfExportService.export_practice_worksheet_pdf(
            questions,
            version=version,
            output_dir=output_dir,
        )
        ver_label = "教師參考版" if str(version).strip().lower() == "teacher" else "學生作答版"
        if not res.get("success") or not res.get("file_path"):
            err_msg = str(res.get("error") or "未知錯誤")
            return {
                "success": False,
                "file_path": None,
                "notice_html": _render_notice_html(f"匯出「{ver_label}」PDF 失敗：{err_msg}", "error"),
                "error": err_msg,
            }

        notice_extra = f"（{res['notice']}）" if res.get("notice") else ""
        return {
            "success": True,
            "file_path": res["file_path"],
            "page_count": res.get("page_count", 1),
            "notice_html": _render_notice_html(
                f"已成功產生「{ver_label}」（共 {len(questions)} 題，{res.get('page_count', 1)} 頁），請點擊下方檔案下載。{notice_extra}",
                "success",
            ),
            "error": None,
        }


def _get_provider_models(provider_name: str) -> Tuple[List[str], str]:
    try:
        p_cls = LLMClient.get_provider(provider_name)
        models = list(p_cls.AVAILABLE_MODELS) or [p_cls.DEFAULT_MODEL]
        return models, p_cls.DEFAULT_MODEL
    except Exception:
        return ["gpt-6-luna"], "gpt-6-luna"


def render_practice_page(
    app_blocks: Optional[gr.Blocks] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_name: str = "個人化練習",
    controller: Optional[PracticeController] = None,
    practice_target_state: Optional[gr.State] = None,
    practice_weakness_state: Optional[gr.State] = None,
    page_enter_token: Optional[gr.State] = None,
    ai_session_id_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
):
    """渲染 StudyFlow 個人化練習頁面（AI 個人化練習主模式 ＋ 考卷練習 ＋ 錯題重練）"""
    ctrl = controller if controller is not None else PracticeController()
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)

    def _build_empty_filter_opts() -> Dict[str, Any]:
        return {
            "exam_subject_choices": [ALL_SUBJECTS_LABEL],
            "exam_choices": [(ALL_EXAMS_LABEL, ALL_EXAMS_LABEL)],
            "qtype_choices": [ALL_QTYPES_LABEL],
            "wrong_subject_choices": [ALL_SUBJECTS_LABEL],
        }

    def _build_empty_ai_setup_opts(ai_session_id: Optional[str] = None) -> Dict[str, Any]:
        return {
            "scope_choices": [(AI_SCOPE_GLOBAL_LABEL, AI_SCOPE_GLOBAL_VALUE)],
            "scope_value": AI_SCOPE_GLOBAL_VALUE,
            "subject_choices": [],
            "subject_value": None,
            "taxonomy_depth_html": "",
            "chapter_choices": [("不限章節／全部教材", AI_TAX_CHAPTER_NONE_VALUE)],
            "chapter_value": AI_TAX_CHAPTER_NONE_VALUE,
            "show_chapter_selector": False,
            "concept_choices": [],
            "concept_values": [],
            "show_concept_selector": False,
            "material_choices": [],
            "style_ref_mode_choices": [AI_STYLE_REF_NONE_LABEL],
            "style_ref_mode_value": AI_STYLE_REF_NONE_LABEL,
            "style_choices": [("不參考教師風格（預設）", AI_NO_STYLE_VALUE)],
            "style_value": AI_NO_STYLE_VALUE,
            "show_style_dropdown": False,
            "style_info_html": "",
            "existing_set_choices": [("尚無已保存之 AI 練習題組", AI_NO_SET_VALUE)],
            "scope_notice_html": "<div style='padding: 10px 12px; color: #64748B; font-size: 13px;'>請先上傳並核准教材，即可依教材生成個人化 AI 練習題。</div>",
            "ai_status_html": ctrl.get_ai_status_html(ai_session_id) if hasattr(ctrl, "get_ai_status_html") else "",
        }

    def _resolve_practice_ctrl(
        ident: Optional[Dict[str, Any]],
        callback_name: str,
    ) -> Tuple[Optional[PracticeController], Optional[Dict[str, Any]]]:
        """依伺服器端 auth_identity_state 建立單次請求專屬的 PracticeController，絕不退回全域 data/local/。"""
        from src.data.user_storage_context import (
            build_user_practice_stack,
            describe_identity_for_log,
        )
        diag = describe_identity_for_log(ident)
        stack = build_user_practice_stack(ident)
        if stack is None:
            logger.info(
                "[ISOLATION_DIAG] page=practice callback=%s identity_present=%s identity_type=%s "
                "guest_session_valid=%s storage_scope=%s action=deny_global_fallback",
                callback_name,
                diag["identity_present"],
                diag["identity_type"],
                diag["guest_session_valid"],
                diag["storage_scope"],
            )
            return None, None
        scoped = PracticeController(
            practice_service=stack["practice_service"],
            wrong_service=stack["wrong_service"],
            ai_generator_service=stack["ai_generator_service"],
            teacher_style_service=stack["teacher_style_service"],
            workspace_service=stack["workspace_service"],
            taxonomy_service=stack["taxonomy_service"],
            ai_session_store=ctrl.ai_session_store,
        )
        logger.info(
            "[ISOLATION_DIAG] page=practice callback=%s identity_present=%s identity_type=%s "
            "guest_session_valid=%s storage_scope=%s practice_dir=%s workspace_dir=%s",
            callback_name,
            diag["identity_present"],
            diag["identity_type"],
            diag["guest_session_valid"],
            diag["storage_scope"],
            os.path.basename(stack["paths"]["practice_dir"]),
            os.path.basename(stack["paths"]["workspaces_dir"]),
        )
        return scoped, stack

    # 建構期不讀取全域練習、考卷、錯題或 Workspace 資料，改由 page_enter_token 依當前身分載入
    init_opts = _build_empty_filter_opts()
    init_ai_opts = _build_empty_ai_setup_opts()
    init_view = ctrl.render_current_state(None, mode_label=MODE_AI_LABEL)
    init_models, init_default_model = _get_provider_models("openai")
    use_central_ai_settings = ctrl.ai_session_store is not None

    with gr.Column(visible=False) as page_container:
        local_ai_sid_state = ai_session_id_state if ai_session_id_state is not None else gr.State(value="")
        # 輕量練習工作階段 State（僅存題目參照鍵、submission_id、草稿與批改結果；絕不存 personal_key）
        session_state = gr.State(value=None)

        # 頁首
        gr.HTML("""
        <div class="sf-card" style="margin-bottom:14px;">
            <h2 style="font-size:20px; font-weight:700; margin:0 0 4px 0; color:#0F172A;">個人化練習</h2>
            <p style="margin:0; font-size:13px; color:#64748B;">
                依據課程教材與可選教師命題風格由 AI 自主生成全新練習題並自動批改；同時保留原始考卷練習與錯題重練功能。
            </p>
        </div>
        """)

        # 練習模式與出題／抽題設定卡片
        with gr.Group(elem_classes=["sf-card"]):
            mode_radio = gr.Radio(
                choices=[MODE_AI_LABEL, MODE_EXAM_LABEL, MODE_WRONG_LABEL],
                value=MODE_AI_LABEL,
                label="練習模式",
                interactive=True,
            )

            # A. AI 個人化練習設定區（預設顯示）
            with gr.Column(visible=True) as ai_setup_panel:
                ai_scope_notice_html = gr.HTML(value=init_ai_opts["scope_notice_html"])

                with gr.Row():
                    ai_scope_dd = gr.Dropdown(
                        label="練習範圍（全域 / 學習資料夾）",
                        choices=init_ai_opts["scope_choices"],
                        value=init_ai_opts["scope_value"],
                        interactive=True,
                        scale=2,
                    )
                    ai_subject_dd = gr.Dropdown(
                        label="科目",
                        choices=init_ai_opts["subject_choices"],
                        value=init_ai_opts["subject_value"],
                        interactive=True,
                        scale=2,
                    )
                    ai_unit_input = gr.Textbox(
                        label="單元或核心概念（選填）",
                        placeholder="留空由 AI 依教材自動規劃",
                        value="",
                        interactive=True,
                        scale=3,
                    )

                ai_taxonomy_depth_html = gr.HTML(value=init_ai_opts["taxonomy_depth_html"])
                with gr.Row():
                    ai_chapter_dd = gr.Dropdown(
                        label="章節（依科目分類深度選填）",
                        choices=init_ai_opts["chapter_choices"],
                        value=init_ai_opts["chapter_value"],
                        visible=init_ai_opts["show_chapter_selector"],
                        interactive=True,
                        scale=2,
                    )
                    ai_concepts_cbg = gr.CheckboxGroup(
                        label="核心概念（完整模式選填）",
                        choices=init_ai_opts["concept_choices"],
                        value=init_ai_opts["concept_values"],
                        visible=init_ai_opts["show_concept_selector"],
                        interactive=True,
                        scale=3,
                    )

                with gr.Row():
                    ai_count_dd = gr.Dropdown(
                        label="題數",
                        choices=AI_COUNT_CHOICES,
                        value=AI_AUTO_OPTION,
                        interactive=True,
                        scale=1,
                    )
                    ai_difficulty_dd = gr.Dropdown(
                        label="難度",
                        choices=AI_DIFFICULTY_CHOICES,
                        value=AI_AUTO_OPTION,
                        interactive=True,
                        scale=1,
                    )
                    ai_style_ref_radio = gr.Radio(
                        label="教師風格參考（預設不參考，僅有同科同資料夾分析時開放參考）",
                        choices=init_ai_opts["style_ref_mode_choices"],
                        value=init_ai_opts["style_ref_mode_value"],
                        interactive=True,
                        scale=2,
                    )
                    ai_style_dd = gr.Dropdown(
                        label="選擇教師出題風格（同科同資料夾）",
                        choices=init_ai_opts["style_choices"],
                        value=init_ai_opts["style_value"],
                        visible=init_ai_opts["show_style_dropdown"],
                        interactive=True,
                        elem_classes=["sf-exam-dropdown"],
                        scale=2,
                    )

                ai_style_info_html = gr.HTML(value=init_ai_opts["style_info_html"])

                with gr.Row():
                    ai_qtypes_cbg = gr.CheckboxGroup(
                        label="題型（不勾選由 AI 自動規劃）",
                        choices=AI_QTYPE_CHOICES,
                        value=[],
                        interactive=True,
                        scale=2,
                    )
                    ai_materials_cbg = gr.CheckboxGroup(
                        label="指定教材範圍（不勾選使用目前範圍全部允許教材）",
                        choices=init_ai_opts["material_choices"],
                        value=[],
                        interactive=True,
                        scale=3,
                    )

                ai_runtime_status_html = gr.HTML(value=init_ai_opts["ai_status_html"])

                with gr.Accordion(
                    "AI 服務與模型設定（預設收合）",
                    open=False,
                    visible=(not use_central_ai_settings),
                    elem_classes=["sf-settings-accordion"],
                ):
                    with gr.Row():
                        ai_source_radio = gr.Radio(
                            choices=[AI_SOURCE_PLATFORM_LABEL, AI_SOURCE_PERSONAL_LABEL],
                            value=AI_SOURCE_PLATFORM_LABEL,
                            label="AI 服務來源",
                            interactive=True,
                            scale=2,
                        )
                        ai_provider_dd = gr.Dropdown(
                            label="個人 AI 供應商",
                            choices=AI_PROVIDER_CHOICES,
                            value="openai",
                            visible=False,
                            interactive=True,
                            scale=2,
                        )
                        ai_model_dd = gr.Dropdown(
                            label="模型",
                            choices=init_models,
                            value=init_default_model,
                            visible=False,
                            interactive=True,
                            scale=2,
                        )
                    ai_personal_key_input = gr.Textbox(
                        label="個人 API Key（僅供當次請求使用，絕不寫入檔案、State 或日誌）",
                        placeholder="請輸入對應供應商之 API Key",
                        type="password",
                        value="",
                        visible=False,
                        interactive=True,
                    )

                with gr.Row():
                    generate_ai_btn = gr.Button("生成全新 AI 練習題", variant="primary", scale=2)
                    ai_existing_set_dd = gr.Dropdown(
                        label="或載入既有 AI 練習題組",
                        choices=init_ai_opts["existing_set_choices"],
                        value=AI_NO_SET_VALUE,
                        interactive=True,
                        elem_classes=["sf-exam-dropdown"],
                        scale=3,
                    )
                    load_ai_set_btn = gr.Button("載入題組", variant="secondary", scale=1)

            # B. 考卷練習條件列（次要模式）
            with gr.Row(visible=False) as exam_filter_row:
                exam_subject_dd = gr.Dropdown(
                    label="科目",
                    choices=init_opts["exam_subject_choices"],
                    value=ALL_SUBJECTS_LABEL,
                    interactive=True,
                    scale=2,
                )
                exam_select_dd = gr.Dropdown(
                    label="指定考卷",
                    choices=init_opts["exam_choices"],
                    value=ALL_EXAMS_LABEL,
                    interactive=True,
                    elem_classes=["sf-exam-dropdown"],
                    scale=4,
                )
                exam_qtype_dd = gr.Dropdown(
                    label="題型",
                    choices=init_opts["qtype_choices"],
                    value=ALL_QTYPES_LABEL,
                    interactive=True,
                    scale=2,
                )
                exam_count_dd = gr.Dropdown(
                    label="題數",
                    choices=COUNT_CHOICES,
                    value="10",
                    interactive=True,
                    scale=1,
                )
                start_exam_btn = gr.Button("開始練習", variant="primary", scale=1)

            # C. 錯題重練條件列（次要模式）
            with gr.Row(visible=False) as wrong_filter_row:
                wrong_subject_dd = gr.Dropdown(
                    label="科目",
                    choices=init_opts["wrong_subject_choices"],
                    value=ALL_SUBJECTS_LABEL,
                    interactive=True,
                    scale=3,
                )
                wrong_status_dd = gr.Dropdown(
                    label="複習狀態",
                    choices=list(WRONG_STATUS_FILTER_MAP.keys()),
                    value=WRONG_FILTER_ACTIVE,
                    interactive=True,
                    scale=3,
                )
                wrong_count_dd = gr.Dropdown(
                    label="題數",
                    choices=COUNT_CHOICES,
                    value="10",
                    interactive=True,
                    scale=1,
                )
                start_wrong_btn = gr.Button("開始重練", variant="primary", scale=1)

            status_notice_html = gr.HTML(value="")

        # 逐題作答區塊
        question_card_html = gr.HTML(value=init_view["question_html"])

        with gr.Group(elem_classes=["sf-card"], visible=False) as answer_panel:
            answer_radio = gr.Radio(
                choices=[],
                value=None,
                label="選擇您的答案",
                visible=False,
                interactive=True,
            )
            answer_checkbox = gr.CheckboxGroup(
                choices=[],
                value=[],
                label="選擇所有正確答案（可複選）",
                visible=False,
                interactive=True,
            )
            answer_text = gr.Textbox(
                label="作答區（計算步驟或簡答）",
                placeholder="請輸入您的作答內容",
                lines=4,
                visible=False,
                interactive=True,
            )

            # AI 個人化練習專屬送出列（無自評按鈕，統一由 AIGradingService 自動批改）
            with gr.Row(visible=False) as ai_submit_row:
                submit_ai_btn = gr.Button("提交答案並自動批改", variant="primary")

            # 考卷練習／錯題重練專屬送出列（完整保留 Sprint 1）
            with gr.Row(visible=False) as auto_submit_row:
                submit_auto_btn = gr.Button("提交並自動判分", variant="primary")

            with gr.Column(visible=False) as self_eval_block:
                with gr.Row():
                    eval_reason_input = gr.Textbox(
                        label="錯因記錄（選填，答錯時一併寫入錯題本）",
                        placeholder="例如：公式記錯、條件機率分母代錯",
                        scale=2,
                    )
                    eval_notes_input = gr.Textbox(
                        label="個人筆記（選填）",
                        placeholder="記錄關鍵步驟或教材頁碼",
                        scale=2,
                    )
                with gr.Row():
                    self_correct_btn = gr.Button("我答對了", variant="primary")
                    self_wrong_btn = gr.Button("我答錯了", variant="stop")
                    self_unassessed_btn = gr.Button("暫不評估", variant="secondary")

            feedback_html = gr.HTML(value="")

            with gr.Row():
                prev_btn = gr.Button("上一題", variant="secondary", interactive=False)
                next_btn = gr.Button("下一題", variant="secondary", interactive=False)
                finish_btn = gr.Button("結束練習並查看摘要", variant="secondary")

        # 練習摘要區
        summary_html = gr.HTML(value="")

        # 練習卷 PDF 匯出區（支援學生作答版與教師參考版）
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML(
                '<div style="font-size:14px;font-weight:700;color:#0F172A;margin-bottom:4px;">練習卷 PDF 匯出</div>'
                '<div style="font-size:12.5px;color:#64748B;margin-bottom:8px;">'
                '可將目前練習題組匯出為 A4 練習卷：<b>學生作答版</b>僅含題目與作答空間（不含答案）；<b>教師參考版</b>包含標準答案與詳細解析。'
                '</div>'
            )
            with gr.Row():
                export_student_pdf_btn = gr.Button("匯出學生作答版 PDF", variant="secondary", scale=1)
                export_teacher_pdf_btn = gr.Button("匯出教師參考版 PDF", variant="secondary", scale=1)
            export_pdf_notice_html = gr.HTML(value="")
            export_pdf_file = gr.File(label="下載練習卷 PDF", visible=False, interactive=False)

        # 預設收合之答案鍵管理區（僅原始考卷／錯題模式顯示）
        with gr.Accordion("答案鍵登錄與確認（僅原始考古題模式使用，預設收合）", open=False, visible=False) as ak_accordion:
            ak_status_html = gr.HTML(value=init_view["ak_status_html"])
            with gr.Row():
                ak_answer_input = gr.Textbox(
                    label="標準答案（單選填選項字母如 b，是非填 True/False）",
                    placeholder="不會自動帶入您剛選擇的選項，請依教師解答或教材填寫",
                    scale=2,
                )
                ak_source_dd = gr.Dropdown(
                    label="答案來源",
                    choices=ANSWER_SOURCE_CHOICES,
                    value="user_manual",
                    interactive=True,
                    scale=2,
                )
            ak_explanation_input = gr.Textbox(
                label="解析說明（選填）",
                placeholder="輸入公式推導、解題步驟或教材對應頁碼",
                lines=2,
            )
            with gr.Row():
                save_ak_btn = gr.Button("儲存答案鍵（設為未確認）", variant="secondary", interactive=False)
                verify_ak_btn = gr.Button("確認此答案鍵（啟用自動判分）", variant="primary", interactive=False)

        # ----------------- 狀態打包與事件綁定 -----------------

        def _pack_view(view: Dict[str, Any]):
            has_s = view["has_active_session"]
            is_choice = view["is_mcq_or_tf"]
            locked = view["already_evaluated"]
            mode_lbl = view["mode_label"]
            is_ai_mode = mode_lbl == MODE_AI_LABEL
            is_exam_mode = mode_lbl == MODE_EXAM_LABEL
            is_wrong_mode = mode_lbl == MODE_WRONG_LABEL
            return (
                view["session"],
                gr.update(value=mode_lbl),
                gr.update(visible=is_ai_mode),
                gr.update(visible=is_exam_mode),
                gr.update(visible=is_wrong_mode),
                view["status_notice_html"],
                view["question_html"],
                gr.update(visible=has_s),
                gr.update(
                    choices=view["radio_choices"],
                    value=view["radio_value"],
                    visible=has_s and is_choice,
                    interactive=not locked,
                ),
                gr.update(
                    choices=view.get("checkbox_choices", []),
                    value=view.get("checkbox_value", []),
                    visible=has_s and bool(view.get("is_multi_select")),
                    interactive=not locked,
                ),
                gr.update(
                    value=view["text_value"],
                    label=view.get("text_label", "作答區（計算步驟或簡答）"),
                    placeholder=view.get("text_placeholder", "請輸入您的作答內容"),
                    lines=view.get("text_lines", 3),
                    visible=has_s and (not is_choice) and (not bool(view.get("is_multi_select"))),
                    interactive=not locked,
                ),
                gr.update(visible=view.get("show_ai_submit", False)),
                gr.update(interactive=True, value="提交答案並自動批改"),
                gr.update(visible=view["show_auto_submit"]),
                gr.update(visible=view["show_self_eval"]),
                "",
                "",
                view["feedback_html"],
                gr.update(interactive=view["can_prev"]),
                gr.update(interactive=view["can_next"]),
                view["summary_html"],
                gr.update(visible=not is_ai_mode),
                view["ak_status_html"],
                gr.update(value=view["ak_answer"]),
                gr.update(value=view["ak_explanation"]),
                gr.update(value=view["ak_source"]),
                gr.update(interactive=view["can_save_ak"]),
                gr.update(interactive=view["can_verify_ak"]),
            )

        view_outputs = [
            session_state,
            mode_radio,
            ai_setup_panel,
            exam_filter_row,
            wrong_filter_row,
            status_notice_html,
            question_card_html,
            answer_panel,
            answer_radio,
            answer_checkbox,
            answer_text,
            ai_submit_row,
            submit_ai_btn,
            auto_submit_row,
            self_eval_block,
            eval_reason_input,
            eval_notes_input,
            feedback_html,
            prev_btn,
            next_btn,
            summary_html,
            ak_accordion,
            ak_status_html,
            ak_answer_input,
            ak_explanation_input,
            ak_source_dd,
            save_ak_btn,
            verify_ak_btn,
        ]

        ai_setup_sync_outputs = [
            ai_scope_dd,
            ai_subject_dd,
            ai_taxonomy_depth_html,
            ai_chapter_dd,
            ai_concepts_cbg,
            ai_materials_cbg,
            ai_style_ref_radio,
            ai_style_dd,
            ai_style_info_html,
            ai_existing_set_dd,
            ai_scope_notice_html,
            ai_runtime_status_html,
        ]

        def _pack_ai_setup(opts: Dict[str, Any]):
            return (
                gr.update(choices=opts["scope_choices"], value=opts["scope_value"]),
                gr.update(choices=opts["subject_choices"], value=opts["subject_value"]),
                opts["taxonomy_depth_html"],
                gr.update(
                    choices=opts["chapter_choices"],
                    value=opts["chapter_value"],
                    visible=opts["show_chapter_selector"],
                ),
                gr.update(
                    choices=opts["concept_choices"],
                    value=opts["concept_values"],
                    visible=opts["show_concept_selector"],
                ),
                gr.update(choices=opts["material_choices"], value=[]),
                gr.update(
                    choices=opts["style_ref_mode_choices"],
                    value=opts["style_ref_mode_value"],
                ),
                gr.update(
                    choices=opts["style_choices"],
                    value=opts["style_value"],
                    visible=opts["show_style_dropdown"],
                ),
                opts["style_info_html"],
                gr.update(choices=opts["existing_set_choices"], value=AI_NO_SET_VALUE),
                opts["scope_notice_html"],
                opts["ai_status_html"],
            )

        def on_ai_scope_change(scope_val, ai_sid, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_ai_scope_change")
            if scoped_ctrl is None:
                return _pack_ai_setup(_build_empty_ai_setup_opts(ai_sid))
            with user_storage_scopes(ident):
                opts = scoped_ctrl.get_ai_setup_options(scope_value=scope_val, ai_session_id=ai_sid)
            return _pack_ai_setup(opts)

        def on_ai_subject_change(scope_val, subj_val, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_ai_subject_change")
            if scoped_ctrl is None:
                opts = _build_empty_ai_setup_opts()
            else:
                with user_storage_scopes(ident):
                    opts = scoped_ctrl.get_ai_setup_options(scope_value=scope_val, selected_subject=subj_val)
            return (
                opts["taxonomy_depth_html"],
                gr.update(
                    choices=opts["chapter_choices"],
                    value=opts["chapter_value"],
                    visible=opts["show_chapter_selector"],
                ),
                gr.update(
                    choices=opts["concept_choices"],
                    value=opts["concept_values"],
                    visible=opts["show_concept_selector"],
                ),
                gr.update(choices=opts["material_choices"], value=[]),
                gr.update(
                    choices=opts["style_ref_mode_choices"],
                    value=opts["style_ref_mode_value"],
                ),
                gr.update(
                    choices=opts["style_choices"],
                    value=opts["style_value"],
                    visible=opts["show_style_dropdown"],
                ),
                opts["style_info_html"],
                gr.update(choices=opts["existing_set_choices"], value=AI_NO_SET_VALUE),
                opts["scope_notice_html"],
            )

        def on_ai_chapter_change(scope_val, subj_val, chap_val, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_ai_chapter_change")
            if scoped_ctrl is None:
                opts = _build_empty_ai_setup_opts()
            else:
                with user_storage_scopes(ident):
                    opts = scoped_ctrl.get_ai_setup_options(
                        scope_value=scope_val,
                        selected_subject=subj_val,
                        selected_chapter_id=chap_val,
                    )
            return gr.update(
                choices=opts["concept_choices"],
                value=opts["concept_values"],
                visible=opts["show_concept_selector"],
            )

        def on_ai_style_ref_mode_change(scope_val, subj_val, ref_mode, style_val, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_ai_style_ref_mode_change")
            if scoped_ctrl is None:
                opts = _build_empty_ai_setup_opts()
            else:
                with user_storage_scopes(ident):
                    opts = scoped_ctrl.get_ai_setup_options(
                        scope_value=scope_val,
                        selected_subject=subj_val,
                        selected_style_id=style_val if ref_mode == AI_STYLE_REF_USE_LABEL else AI_NO_STYLE_VALUE,
                        style_reference_mode=ref_mode,
                    )
            return (
                gr.update(
                    choices=opts["style_choices"],
                    value=opts["style_value"],
                    visible=opts["show_style_dropdown"],
                ),
                opts["style_info_html"],
            )

        def on_ai_style_change(scope_val, subj_val, style_val, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_ai_style_change")
            if scoped_ctrl is None:
                return ""
            with user_storage_scopes(ident):
                opts = scoped_ctrl.get_ai_setup_options(
                    scope_value=scope_val,
                    selected_subject=subj_val,
                    selected_style_id=style_val,
                    style_reference_mode=AI_STYLE_REF_USE_LABEL if style_val != AI_NO_STYLE_VALUE else AI_STYLE_REF_NONE_LABEL,
                )
            return opts["style_info_html"]

        def on_ai_source_change(source_label, provider_val):
            is_personal = ctrl._parse_ai_source(source_label) == "personal"
            models, default_m = _get_provider_models(provider_val or "openai")
            return (
                gr.update(visible=is_personal),
                gr.update(visible=is_personal, choices=models, value=default_m),
                gr.update(visible=is_personal),
            )

        def on_ai_provider_change(provider_val):
            models, default_m = _get_provider_models(provider_val or "openai")
            return gr.update(choices=models, value=default_m)

        # 生成按鈕（兩階段 generator：先顯示載入中並停用按鈕防止連點，完成後更新題組清單與題目）
        def on_generate_ai(
            scope_val,
            subj_val,
            chap_val,
            conc_vals,
            unit_val,
            cnt_val,
            diff_val,
            qtypes_val,
            mats_val,
            style_ref_mode,
            style_val,
            source_lbl,
            prov_val,
            model_val,
            p_key,
            ai_sid,
            ident,
        ):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_generate_ai")
            if scoped_ctrl is None:
                v_empty = ctrl.render_current_state(
                    None,
                    mode_label=MODE_AI_LABEL,
                    notice_html=_render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning"),
                )
                yield (
                    *_pack_view(v_empty),
                    gr.update(interactive=True, value="生成全新 AI 練習題"),
                    gr.skip(),
                )
                return

            # 階段 1：鎖定按鈕與顯示載入提示
            loading_updates = [gr.skip() for _ in view_outputs]
            notice_idx = view_outputs.index(status_notice_html)
            loading_updates[notice_idx] = _render_notice_html(
                "正在依據允許之課程教材生成全新 AI 練習題並進行品質驗證，請稍候...",
                "loading",
            )
            yield (
                *loading_updates,
                gr.update(interactive=False, value="生成中..."),
                gr.skip(),
            )

            # 階段 2：呼叫使用者專屬生成服務（personal_key 僅於此瞬態傳遞，絕不持久化）
            with user_storage_scopes(ident):
                view = scoped_ctrl.generate_ai_practice_set(
                    scope_value=scope_val,
                    subject=subj_val,
                    chapter_id=chap_val,
                    concept_ids=conc_vals,
                    unit_or_concept=unit_val,
                    count_choice=cnt_val,
                    difficulty_choice=diff_val,
                    question_types=qtypes_val,
                    material_ids=mats_val,
                    style_profile_id=style_val,
                    style_reference_mode=style_ref_mode,
                    ai_source_label=source_lbl,
                    provider=prov_val,
                    model=model_val,
                    personal_key=p_key,
                    ai_session_id=ai_sid,
                )
                refreshed_opts = scoped_ctrl.get_ai_setup_options(
                    scope_value=scope_val,
                    selected_subject=subj_val,
                    selected_chapter_id=chap_val,
                    selected_concept_ids=conc_vals,
                    selected_style_id=style_val,
                    style_reference_mode=style_ref_mode,
                    ai_session_id=ai_sid,
                )
            yield (
                *_pack_view(view),
                gr.update(interactive=True, value="生成全新 AI 練習題"),
                gr.update(choices=refreshed_opts["existing_set_choices"]),
            )

        def on_load_existing_ai_set(set_id, scope_val, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_load_existing_ai_set")
            if scoped_ctrl is None:
                return _pack_view(ctrl.render_current_state(None, mode_label=MODE_AI_LABEL))
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.load_existing_ai_set(set_id, scope_value=scope_val))

        # AI 提交批改按鈕（兩階段 generator：先鎖定送出按鈕防雙點，再透過 submission_id 冪等批改）
        def on_submit_ai(sess, r_ans, t_ans, source_lbl, prov_val, model_val, p_key, ai_sid, ident, cb_ans=None):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, stack = _resolve_practice_ctrl(ident, "on_submit_ai")
            if scoped_ctrl is None or stack is None:
                v_empty = ctrl.render_current_state(
                    None,
                    mode_label=MODE_AI_LABEL,
                    notice_html=_render_notice_html("身分尚未初始化，無法送出作答，請重新整理頁面後再試。", "warning"),
                )
                yield _pack_view(v_empty)
                return

            loading_updates = [gr.skip() for _ in view_outputs]
            notice_idx = view_outputs.index(status_notice_html)
            btn_idx = view_outputs.index(submit_ai_btn)
            loading_updates[notice_idx] = _render_notice_html(
                "正在批改您的作答並核對教材依據，請稍候...",
                "loading",
            )
            loading_updates[btn_idx] = gr.update(interactive=False, value="批改中...")
            yield tuple(loading_updates)

            before_cnt = len(stack["practice_service"].list_practice_records())
            with user_storage_scopes(ident):
                view = scoped_ctrl.submit_ai_current_answer(
                    sess,
                    r_ans,
                    t_ans,
                    checkbox_answer=cb_ans,
                    ai_source_label=source_lbl,
                    provider=prov_val,
                    model=model_val,
                    personal_key=p_key,
                    ai_session_id=ai_sid,
                )
            after_cnt = len(stack["practice_service"].list_practice_records())
            logger.info(
                "[ISOLATION_DIAG] page=practice callback=on_submit_ai_done practice_dir=%s records_before=%d records_after=%d",
                os.path.basename(stack["paths"]["practice_dir"]),
                before_cnt,
                after_cnt,
            )
            yield _pack_view(view)

        def on_mode_change(new_mode, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_mode_change")
            if scoped_ctrl is None:
                return _pack_view(ctrl.render_current_state(None, mode_label=new_mode))
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.switch_mode(new_mode))

        def on_exam_subject_change(subj, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_exam_subject_change")
            if scoped_ctrl is None:
                return gr.update(choices=[(ALL_EXAMS_LABEL, ALL_EXAMS_LABEL)], value=ALL_EXAMS_LABEL)
            with user_storage_scopes(ident):
                opts = scoped_ctrl.get_filter_options(selected_subject=subj)
            return gr.update(choices=opts["exam_choices"], value=ALL_EXAMS_LABEL)

        def on_start_exam(subj, eid, qt, cnt, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_start_exam")
            if scoped_ctrl is None:
                return _pack_view(ctrl.render_current_state(None, mode_label=MODE_EXAM_LABEL))
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.start_exam_practice(subj, eid, qt, cnt))

        def on_start_wrong(subj, st_label, cnt, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_start_wrong")
            if scoped_ctrl is None:
                return _pack_view(ctrl.render_current_state(None, mode_label=MODE_WRONG_LABEL))
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.start_wrong_retry(subj, st_label, cnt))

        def on_submit_auto(sess, r_ans, t_ans, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, stack = _resolve_practice_ctrl(ident, "on_submit_auto")
            if scoped_ctrl is None or stack is None:
                return _pack_view(
                    ctrl.render_current_state(
                        None,
                        mode_label=MODE_EXAM_LABEL,
                        notice_html=_render_notice_html("身分尚未初始化，無法送出作答。", "warning"),
                    )
                )
            before_cnt = len(stack["practice_service"].list_practice_records())
            with user_storage_scopes(ident):
                res = _pack_view(scoped_ctrl.submit_current_answer(sess, r_ans, t_ans, action="auto"))
            after_cnt = len(stack["practice_service"].list_practice_records())
            logger.info(
                "[ISOLATION_DIAG] page=practice callback=on_submit_auto_done practice_dir=%s records_before=%d records_after=%d",
                os.path.basename(stack["paths"]["practice_dir"]),
                before_cnt,
                after_cnt,
            )
            return res

        def on_submit_self(action_name):
            def _fn(sess, r_ans, t_ans, reason, notes, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl, stack = _resolve_practice_ctrl(ident, f"on_submit_{action_name}")
                if scoped_ctrl is None or stack is None:
                    return _pack_view(
                        ctrl.render_current_state(
                            None,
                            mode_label=MODE_EXAM_LABEL,
                            notice_html=_render_notice_html("身分尚未初始化，無法送出作答。", "warning"),
                        )
                    )
                before_cnt = len(stack["practice_service"].list_practice_records())
                with user_storage_scopes(ident):
                    res = _pack_view(
                        scoped_ctrl.submit_current_answer(
                            sess,
                            r_ans,
                            t_ans,
                            action=action_name,
                            mistake_reason=reason,
                            notes=notes,
                        )
                    )
                after_cnt = len(stack["practice_service"].list_practice_records())
                logger.info(
                    "[ISOLATION_DIAG] page=practice callback=on_submit_%s_done practice_dir=%s records_before=%d records_after=%d",
                    action_name,
                    os.path.basename(stack["paths"]["practice_dir"]),
                    before_cnt,
                    after_cnt,
                )
                return res
            return _fn

        def on_prev(sess, r_ans, t_ans, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_prev")
            if scoped_ctrl is None:
                return _pack_view(ctrl.render_current_state(None))
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.navigate_question(sess, -1, radio_answer=r_ans, text_answer=t_ans))

        def on_next(sess, r_ans, t_ans, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_next")
            if scoped_ctrl is None:
                return _pack_view(ctrl.render_current_state(None))
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.navigate_question(sess, 1, radio_answer=r_ans, text_answer=t_ans))

        def on_finish(sess, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_finish")
            if scoped_ctrl is None:
                return _pack_view(ctrl.render_current_state(None))
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.finish_session(sess))

        def on_save_ak(sess, ans, exp, src, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_save_ak")
            if scoped_ctrl is None:
                return _pack_view(
                    ctrl.render_current_state(
                        None,
                        notice_html=_render_notice_html("身分尚未初始化，無法保存答案鍵。", "warning"),
                    )
                )
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.save_current_answer_key(sess, ans, exp, src))

        def on_verify_ak(sess, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_verify_ak")
            if scoped_ctrl is None:
                return _pack_view(
                    ctrl.render_current_state(
                        None,
                        notice_html=_render_notice_html("身分尚未初始化，無法確認答案鍵。", "warning"),
                    )
                )
            with user_storage_scopes(ident):
                return _pack_view(scoped_ctrl.verify_current_answer_key(sess))

        # 嚴格僅監聽使用者手動點擊切換模式（.input），避免錯題管理跨頁帶入時觸發 .change() 清空 session
        mode_radio.input(fn=on_mode_change, inputs=[mode_radio, local_ident_state], outputs=view_outputs)

        # AI 設定連動事件（改用 .input 僅回應使用者手動操作，避免進入頁面或弱點帶入時引發二次連鎖 RPC）
        ai_scope_dd.input(
            fn=on_ai_scope_change,
            inputs=[ai_scope_dd, local_ai_sid_state, local_ident_state],
            outputs=ai_setup_sync_outputs,
            show_progress="hidden",
        )
        ai_subject_dd.input(
            fn=on_ai_subject_change,
            inputs=[ai_scope_dd, ai_subject_dd, local_ident_state],
            outputs=[
                ai_taxonomy_depth_html,
                ai_chapter_dd,
                ai_concepts_cbg,
                ai_materials_cbg,
                ai_style_ref_radio,
                ai_style_dd,
                ai_style_info_html,
                ai_existing_set_dd,
                ai_scope_notice_html,
            ],
            show_progress="hidden",
        )
        ai_chapter_dd.input(
            fn=on_ai_chapter_change,
            inputs=[ai_scope_dd, ai_subject_dd, ai_chapter_dd, local_ident_state],
            outputs=[ai_concepts_cbg],
            show_progress="hidden",
        )
        ai_style_ref_radio.input(
            fn=on_ai_style_ref_mode_change,
            inputs=[ai_scope_dd, ai_subject_dd, ai_style_ref_radio, ai_style_dd, local_ident_state],
            outputs=[ai_style_dd, ai_style_info_html],
            show_progress="hidden",
        )
        ai_style_dd.input(
            fn=on_ai_style_change,
            inputs=[ai_scope_dd, ai_subject_dd, ai_style_dd, local_ident_state],
            outputs=[ai_style_info_html],
            show_progress="hidden",
        )
        ai_source_radio.change(
            fn=on_ai_source_change,
            inputs=[ai_source_radio, ai_provider_dd],
            outputs=[ai_provider_dd, ai_model_dd, ai_personal_key_input],
        )
        ai_provider_dd.change(
            fn=on_ai_provider_change,
            inputs=[ai_provider_dd],
            outputs=[ai_model_dd],
        )

        generate_ai_btn.click(
            fn=on_generate_ai,
            inputs=[
                ai_scope_dd,
                ai_subject_dd,
                ai_chapter_dd,
                ai_concepts_cbg,
                ai_unit_input,
                ai_count_dd,
                ai_difficulty_dd,
                ai_qtypes_cbg,
                ai_materials_cbg,
                ai_style_ref_radio,
                ai_style_dd,
                ai_source_radio,
                ai_provider_dd,
                ai_model_dd,
                ai_personal_key_input,
                local_ai_sid_state,
                local_ident_state,
            ],
            outputs=view_outputs + [generate_ai_btn, ai_existing_set_dd],
        )
        load_ai_set_btn.click(
            fn=on_load_existing_ai_set,
            inputs=[ai_existing_set_dd, ai_scope_dd, local_ident_state],
            outputs=view_outputs,
        )
        submit_ai_btn.click(
            fn=on_submit_ai,
            inputs=[
                session_state,
                answer_radio,
                answer_text,
                ai_source_radio,
                ai_provider_dd,
                ai_model_dd,
                ai_personal_key_input,
                local_ai_sid_state,
                local_ident_state,
                answer_checkbox,
            ],
            outputs=view_outputs,
        )

        # 既有考卷／錯題事件
        exam_subject_dd.input(
            fn=on_exam_subject_change,
            inputs=[exam_subject_dd, local_ident_state],
            outputs=[exam_select_dd],
            show_progress="hidden",
        )

        start_exam_btn.click(
            fn=on_start_exam,
            inputs=[exam_subject_dd, exam_select_dd, exam_qtype_dd, exam_count_dd, local_ident_state],
            outputs=view_outputs,
        )
        start_wrong_btn.click(
            fn=on_start_wrong,
            inputs=[wrong_subject_dd, wrong_status_dd, wrong_count_dd, local_ident_state],
            outputs=view_outputs,
        )

        submit_auto_btn.click(
            fn=on_submit_auto,
            inputs=[session_state, answer_radio, answer_text, local_ident_state],
            outputs=view_outputs,
        )
        self_correct_btn.click(
            fn=on_submit_self("self_correct"),
            inputs=[session_state, answer_radio, answer_text, eval_reason_input, eval_notes_input, local_ident_state],
            outputs=view_outputs,
        )
        self_wrong_btn.click(
            fn=on_submit_self("self_wrong"),
            inputs=[session_state, answer_radio, answer_text, eval_reason_input, eval_notes_input, local_ident_state],
            outputs=view_outputs,
        )
        self_unassessed_btn.click(
            fn=on_submit_self("unassessed"),
            inputs=[session_state, answer_radio, answer_text, eval_reason_input, eval_notes_input, local_ident_state],
            outputs=view_outputs,
        )

        prev_btn.click(fn=on_prev, inputs=[session_state, answer_radio, answer_text, local_ident_state], outputs=view_outputs)
        next_btn.click(fn=on_next, inputs=[session_state, answer_radio, answer_text, local_ident_state], outputs=view_outputs)
        finish_btn.click(fn=on_finish, inputs=[session_state, local_ident_state], outputs=view_outputs)

        save_ak_btn.click(
            fn=on_save_ak,
            inputs=[session_state, ak_answer_input, ak_explanation_input, ak_source_dd, local_ident_state],
            outputs=view_outputs,
        )
        verify_ak_btn.click(
            fn=on_verify_ak,
            inputs=[session_state, local_ident_state],
            outputs=view_outputs,
        )

        # 頁面載入或切換至「個人化練習」時：同步最新篩選與 AI 設定清單；若由錯題管理頁帶入目標 wrong_id，精確啟動該題重練
        filter_sync_outputs = [exam_subject_dd, exam_select_dd, wrong_subject_dd] + ai_setup_sync_outputs

        def _sync_filters_with_ctrl(
            scoped_ctrl: Optional[PracticeController],
            cur_scope=AI_SCOPE_GLOBAL_VALUE,
            cur_subj=None,
            cur_style=AI_NO_STYLE_VALUE,
            ai_sid=None,
        ):
            if scoped_ctrl is None:
                opts = _build_empty_filter_opts()
                ai_opts = _build_empty_ai_setup_opts(ai_sid)
            else:
                opts = scoped_ctrl.get_filter_options()
                ai_opts = scoped_ctrl.get_ai_setup_options(
                    scope_value=cur_scope or AI_SCOPE_GLOBAL_VALUE,
                    selected_subject=cur_subj,
                    selected_style_id=cur_style,
                    ai_session_id=ai_sid,
                )
            return (
                gr.update(choices=opts["exam_subject_choices"], value=ALL_SUBJECTS_LABEL),
                gr.update(choices=opts["exam_choices"], value=ALL_EXAMS_LABEL),
                gr.update(choices=opts["wrong_subject_choices"], value=ALL_SUBJECTS_LABEL),
                *_pack_ai_setup(ai_opts),
            )

        if app_blocks is not None and page_enter_token is None:
            def _on_practice_load(ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl, _ = _resolve_practice_ctrl(ident, "app_blocks.load")
                if scoped_ctrl is None:
                    return _sync_filters_with_ctrl(None)
                with user_storage_scopes(ident):
                    return _sync_filters_with_ctrl(scoped_ctrl)

            app_blocks.load(fn=_on_practice_load, inputs=[local_ident_state], outputs=filter_sync_outputs, show_progress="hidden")

        if page_enter_token is not None:
            if practice_target_state is not None and practice_weakness_state is not None:
                nav_outputs_full = (
                    filter_sync_outputs
                    + [ai_unit_input]
                    + view_outputs
                    + [practice_target_state, practice_weakness_state]
                )

                def _on_practice_enter_with_targets(
                    target_wrong_id,
                    weakness_payload,
                    cur_sess,
                    cur_mode,
                    cur_scope,
                    cur_subj,
                    cur_style,
                    ai_sid,
                    ident,
                ):
                    from src.data.user_storage_context import user_storage_scopes
                    scoped_ctrl, _ = _resolve_practice_ctrl(ident, "_on_practice_enter_with_targets")
                    if scoped_ctrl is None:
                        f_upd = _sync_filters_with_ctrl(None, cur_scope, cur_subj, cur_style, ai_sid)
                        v_upd = _pack_view(ctrl.render_current_state(None, mode_label=cur_mode))
                        return (*f_upd, gr.skip(), *v_upd, None, None)
                    with user_storage_scopes(ident):
                        if target_wrong_id:
                            f_upd = _sync_filters_with_ctrl(scoped_ctrl, cur_scope, cur_subj, cur_style, ai_sid)
                            v_upd = _pack_view(scoped_ctrl.start_targeted_wrong_retry(target_wrong_id))
                            return (*f_upd, gr.skip(), *v_upd, None, None)
                        if isinstance(weakness_payload, dict) and weakness_payload:
                            applied = scoped_ctrl.apply_weakness_practice_target(
                                weakness_payload, ai_session_id=ai_sid
                            )
                            opts = scoped_ctrl.get_filter_options()
                            f_upd = (
                                gr.update(choices=opts["exam_subject_choices"], value=ALL_SUBJECTS_LABEL),
                                gr.update(choices=opts["exam_choices"], value=ALL_EXAMS_LABEL),
                                gr.update(choices=opts["wrong_subject_choices"], value=ALL_SUBJECTS_LABEL),
                                *_pack_ai_setup(applied["ai_opts"]),
                            )
                            v_upd = _pack_view(applied["view"])
                            return (*f_upd, gr.update(value=applied["unit_or_concept"]), *v_upd, None, None)
                        f_upd = _sync_filters_with_ctrl(scoped_ctrl, cur_scope, cur_subj, cur_style, ai_sid)
                        if not cur_sess:
                            v_upd = _pack_view(scoped_ctrl.render_current_state(None, mode_label=cur_mode))
                            return (*f_upd, gr.skip(), *v_upd, None, None)
                        return (*f_upd, gr.skip(), *(gr.skip() for _ in view_outputs), None, None)

                page_enter_token.change(
                    fn=_on_practice_enter_with_targets,
                    inputs=[
                        practice_target_state,
                        practice_weakness_state,
                        session_state,
                        mode_radio,
                        ai_scope_dd,
                        ai_subject_dd,
                        ai_style_dd,
                        local_ai_sid_state,
                        local_ident_state,
                    ],
                    outputs=nav_outputs_full,
                    show_progress="hidden",
                )
            elif practice_target_state is not None:
                def on_page_enter_with_target(target_wrong_id, cur_sess, cur_mode, cur_scope, cur_subj, cur_style, ai_sid, ident):
                    from src.data.user_storage_context import user_storage_scopes
                    scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_page_enter_with_target")
                    if scoped_ctrl is None:
                        f_upd = _sync_filters_with_ctrl(None, cur_scope, cur_subj, cur_style, ai_sid)
                        v_upd = _pack_view(ctrl.render_current_state(None, mode_label=cur_mode))
                        return (*f_upd, *v_upd, None)
                    with user_storage_scopes(ident):
                        f_upd = _sync_filters_with_ctrl(scoped_ctrl, cur_scope, cur_subj, cur_style, ai_sid)
                        if target_wrong_id:
                            v_upd = _pack_view(scoped_ctrl.start_targeted_wrong_retry(target_wrong_id))
                            return (*f_upd, *v_upd, None)
                        if not cur_sess:
                            v_upd = _pack_view(scoped_ctrl.render_current_state(None, mode_label=cur_mode))
                            return (*f_upd, *v_upd, None)
                        return (*f_upd, *(gr.skip() for _ in view_outputs), None)

                page_enter_token.change(
                    fn=on_page_enter_with_target,
                    inputs=[
                        practice_target_state,
                        session_state,
                        mode_radio,
                        ai_scope_dd,
                        ai_subject_dd,
                        ai_style_dd,
                        local_ai_sid_state,
                        local_ident_state,
                    ],
                    outputs=filter_sync_outputs + view_outputs + [practice_target_state],
                    show_progress="hidden",
                )
            else:
                def on_page_enter_plain(cur_scope, cur_subj, cur_style, ai_sid, ident):
                    from src.data.user_storage_context import user_storage_scopes
                    scoped_ctrl, _ = _resolve_practice_ctrl(ident, "on_page_enter_plain")
                    if scoped_ctrl is None:
                        return _sync_filters_with_ctrl(None, cur_scope, cur_subj, cur_style, ai_sid)
                    with user_storage_scopes(ident):
                        return _sync_filters_with_ctrl(scoped_ctrl, cur_scope, cur_subj, cur_style, ai_sid)

                page_enter_token.change(
                    fn=on_page_enter_plain,
                    inputs=[ai_scope_dd, ai_subject_dd, ai_style_dd, local_ai_sid_state, local_ident_state],
                    outputs=filter_sync_outputs,
                    show_progress="hidden",
                )

        def _make_pdf_export_handler(ver: str):
            def _handle_export(session, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl, _ = _resolve_practice_ctrl(ident, f"export_pdf_{ver}")
                if scoped_ctrl is None:
                    return (
                        gr.update(visible=False, value=None),
                        _render_notice_html("身分尚未初始化完成，請稍候再試。", "warning"),
                    )
                with user_storage_scopes(ident):
                    res = scoped_ctrl.export_current_session_pdf(session, version=ver)
                if res.get("success") and res.get("file_path"):
                    return gr.update(value=res["file_path"], visible=True), res["notice_html"]
                return gr.update(visible=False, value=None), res["notice_html"]
            return _handle_export

        export_student_pdf_btn.click(
            fn=_make_pdf_export_handler("student"),
            inputs=[session_state, local_ident_state],
            outputs=[export_pdf_file, export_pdf_notice_html],
        )
        export_teacher_pdf_btn.click(
            fn=_make_pdf_export_handler("teacher"),
            inputs=[session_state, local_ident_state],
            outputs=[export_pdf_file, export_pdf_notice_html],
        )

    return page_container
