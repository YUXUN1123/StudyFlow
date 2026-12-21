# src/ui/pages/teacher_style_panel.py
"""StudyFlow — 教師命題風格分析 UI 面板與控制器（Phase A Step 2）

核心原則：
1. 100% 沿用既有 TeacherStyleService，不重寫後端分析、快取、版本管理或隔離邏輯。
2. 嚴格區分三層資訊：
   - 確定性實際觀察統計（sample_stats）
   - AI 語意推論之命題特徵（style_dimensions，明確標示為 AI 推論參考、非確定事實）
   - 尚無法確認之趨勢（unconfirmed_trends）
3. 絕不顯示後端未實際分析出的欄位；資料不足或單份試卷時強制誠實標示樣本有限。
4. 分析結果完整追溯來源考卷（source_exams_snapshot）與版本歷程（version_history）。
5. 個人 API Key 僅於當次請求記憶體透傳，絕不寫入 State、檔案、錯誤訊息或 HTML。
"""

import html
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr
from src.utils.time_utils import render_local_time_html

from src.data.exam_service import ExamService
from src.data.llm_client import LLMClient
from src.data.question_service import QuestionService
from src.data.teacher_style_service import (
    TeacherStyleNotFoundError,
    TeacherStyleService,
    TeacherStyleServiceError,
    TeacherStyleValidationError,
)


STYLE_AI_SOURCE_PLATFORM = "平台 AI（免填金鑰）"
STYLE_AI_SOURCE_PERSONAL = "個人 AI（自備 API Key）"

STYLE_PROVIDER_CHOICES: List[Tuple[str, str]] = [
    ("OpenAI (GPT)", "openai"),
    ("Google (Gemini)", "gemini"),
    ("Anthropic (Claude)", "anthropic"),
]

_CONFIDENCE_PALETTE: Dict[str, Tuple[str, str, str, str]] = {
    "insufficient": ("樣本極少（可信度不足）", "#991B1B", "#FEF2F2", "#FCA5A5"),
    "low": ("低可信度（單份試卷或少量樣本）", "#92400E", "#FFFBEB", "#FCD34D"),
    "moderate": ("中可信度（初步趨勢參考）", "#1E40AF", "#EFF6FF", "#93C5FD"),
    "medium": ("中可信度（初步趨勢參考）", "#1E40AF", "#EFF6FF", "#93C5FD"),
    "high": ("高可信度（多份試卷累積）", "#166534", "#F0FDF4", "#86EFAC"),
}


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _fmt_time(ts: Any) -> str:
    s = str(ts or "").strip()
    if not s:
        return "—"
    return s.replace("T", " ")[:16]


def _normalize_teacher(raw: Any) -> str:
    t = str(raw or "").strip()
    if not t or t == "未指定":
        return "未設定教師"
    return t


def _render_notice_html(message: str, level: str = "info") -> str:
    if not message:
        return ""
    palette = {
        "info": ("#1E40AF", "#EFF6FF", "#BFDBFE"),
        "success": ("#166534", "#F0FDF4", "#BBF7D0"),
        "warning": ("#92400E", "#FFFBEB", "#FCD34D"),
        "error": ("#991B1B", "#FEF2F2", "#FECACA"),
    }
    fg, bg, border = palette.get(level, palette["info"])
    return (
        f'<div class="sf-style-notice" data-level="{_esc(level)}" '
        f'style="padding:10px 14px; border-radius:8px; border:1px solid {border}; '
        f'background:{bg}; color:{fg}; font-size:13px; line-height:1.5; margin:6px 0;">'
        f"{_esc(message)}</div>"
    )


def render_teacher_style_result_html(
    bundle: Optional[Dict[str, Any]],
    *,
    reused_cache: bool = False,
    version_bumped: bool = False,
) -> str:
    """依 TeacherStyleService 實際回傳結構渲染誠實、可溯源的教師命題風格報告"""
    if not bundle or not isinstance(bundle.get("profile"), dict):
        return (
            '<div class="sf-style-empty" style="padding:24px; text-align:center; background:#F8FAFC; '
            'border:1px dashed #CBD5E1; border-radius:10px; color:#64748B; font-size:13px;">'
            "尚未選取或產生教師命題風格分析。請在上方選擇「科目 - 教師」與至少一份已完成題目辨識的考卷，點擊「執行教師命題風格分析」。"
            "</div>"
        )

    p = bundle["profile"]
    history = bundle.get("version_history") or []
    stats = p.get("sample_stats") or {}
    conf = p.get("confidence") or {}
    dims = p.get("style_dimensions") or {}
    meta = p.get("analysis_meta") or {}
    snaps = p.get("source_exams_snapshot") or []
    unconfirmed = [str(u).strip() for u in (p.get("unconfirmed_trends") or []) if str(u).strip()]

    subj = str(p.get("subject") or "")
    teacher = str(p.get("teacher") or "")
    ver = int(p.get("current_version", 1))
    exam_cnt = int(stats.get("exam_count", len(snaps)))
    total_q = int(stats.get("total_questions", 0))

    conf_level = str(conf.get("level") or "insufficient")
    conf_label_default, c_fg, c_bg, c_border = _CONFIDENCE_PALETTE.get(
        conf_level, _CONFIDENCE_PALETTE["insufficient"]
    )
    conf_label = str(conf.get("label") or conf_label_default)
    conf_reason = str(conf.get("reason") or "").strip()

    analysis_mode = str(meta.get("analysis_mode") or "statistical_only")
    is_llm_mode = (analysis_mode == "llm_hybrid") and bool(dims.get("ai_semantic_available"))
    provider_str = str(meta.get("provider") or "").strip()
    model_str = str(meta.get("model") or "").strip()
    fallback_reason = str(meta.get("fallback_reason") or "").strip()

    if is_llm_mode:
        mode_badge = f"AI 語意＋確定性統計（{provider_str} / {model_str}）" if provider_str else "AI 語意＋確定性統計"
    else:
        mode_badge = "僅確定性統計（statistical_only，未啟用 AI 語意推論）"

    cache_note = ""
    if reused_cache:
        cache_note = '<span style="padding:2px 8px; background:#F1F5F9; border:1px solid #CBD5E1; border-radius:4px; font-size:11px; color:#475569;">沿用既有快取（考卷集合未變更）</span>'
    elif version_bumped:
        cache_note = f'<span style="padding:2px 8px; background:#ECFDF5; border:1px solid #6EE7B7; border-radius:4px; font-size:11px; color:#065F46;">已更新至 v{ver}</span>'

    # 1. 可信度與樣本誠實警告（單卷或低樣本強制提醒）
    single_exam_warning = ""
    if exam_cnt <= 1 or conf_level in ("insufficient", "low"):
        single_exam_warning = (
            '<div style="margin-top:8px; padding:8px 12px; background:#FFFFFF; border-left:3px solid #D97706; '
            'border-radius:4px; font-size:12px; font-weight:600; color:#92400E;">'
            f"樣本有限提醒：目前僅納入 {exam_cnt} 份考卷（共 {total_q} 題），分析結果僅反映所選試卷特徵，不可視為該教師長期固定的出題習慣。"
            "</div>"
        )

    fallback_html = ""
    if fallback_reason:
        fallback_html = (
            '<div style="margin-top:8px; padding:8px 12px; background:#F8FAFC; border:1px solid #CBD5E1; '
            f'border-radius:6px; font-size:12px; color:#475569;"><strong>分析狀態說明：</strong>{_esc(fallback_reason)}</div>'
        )

    # 2. 來源考卷追溯表
    source_rows = "".join(
        f'<li style="margin-bottom:4px;"><strong>{_esc(s.get("filename") or s.get("exam_id"))}</strong>'
        f'（{_esc(s.get("year") or "未註明學年度")} · {_esc(s.get("exam_type") or "未指定類型")} · 共 {int(s.get("question_count", 0))} 題）</li>'
        for s in snaps
    )
    if not source_rows:
        source_rows = "<li>無來源考卷明細</li>"

    # 3. 第一層：確定性實際觀察統計（sample_stats）
    type_counts = stats.get("type_counts") or {}
    type_pcts = stats.get("type_percentages") or {}
    if type_counts:
        type_bars = "".join(
            f'<div style="margin-bottom:8px;">'
            f'<div style="display:flex; justify-content:space-between; font-size:12px; color:#1E293B; margin-bottom:2px;">'
            f'<span>{_esc(qt)}</span><span><strong>{int(cnt)} 題</strong>（{float(type_pcts.get(qt, 0.0)):.1f}%）</span></div>'
            f'<div style="height:6px; background:#E2E8F0; border-radius:999px; overflow:hidden;">'
            f'<div style="height:100%; width:{min(100.0, max(0.0, float(type_pcts.get(qt, 0.0))))}%; background:#2563EB;"></div>'
            f"</div></div>"
            for qt, cnt in sorted(type_counts.items(), key=lambda kv: kv[1], reverse=True)
        )
    else:
        type_bars = '<div style="font-size:12px; color:#64748B;">資料不足</div>'

    has_tbl = int(stats.get("has_tables_count", 0))
    has_sub = int(stats.get("has_subquestions_count", 0))
    has_fml = int(stats.get("has_formulas_count", 0))
    score_cnt = int(stats.get("identifiable_score_count", 0))
    years_obs = "、".join(stats.get("years_observed") or []) or "未註明"
    types_obs = "、".join(stats.get("exam_types_observed") or []) or "未指定"

    # 4. 第二層：AI 語意推論之命題特徵（明確標註推論性質，缺資料顯示「資料不足」）
    if not is_llm_mode:
        ai_dims_html = (
            '<div style="padding:14px; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:8px; font-size:13px; color:#475569;">'
            "<strong>AI 語意推論維度（資料不足／尚未啟用）：</strong>"
            "目前為確定性統計模式（statistical_only），因此「常見考點與章節」、「難度分布」、「敘述風格」、「計算題出題特徵」、「干擾選項設計」與「常見觀念陷阱」皆不進行猜測或顯示。請於平台或個人 AI 金鑰就緒後執行分析以取得完整語意參考。"
            "</div>"
        )
    else:
        # 4.1 常見考點／章節
        ft_list = dims.get("frequent_topics") or []
        if ft_list:
            ft_parts: List[str] = []
            for it in ft_list:
                cnt_meta = ""
                if it.get("question_count") is not None:
                    ratio_part = (
                        f" · {round(float(it['ratio']) * 100, 1)}%"
                        if it.get("ratio") is not None
                        else ""
                    )
                    cnt_meta = f"（約 {it.get('question_count')} 題{ratio_part}）"
                note_part = (" — " + _esc(it.get("notes"))) if it.get("notes") else ""
                ft_parts.append(
                    f'<li style="margin-bottom:4px;"><strong>{_esc(it.get("topic"))}</strong>'
                    f"{cnt_meta}{note_part}</li>"
                )
            ft_block = f'<ul style="margin:4px 0 0 18px; font-size:13px; color:#1E293B;">{"".join(ft_parts)}</ul>'
        else:
            ft_block = '<div style="font-size:12px; color:#64748B;">資料不足</div>'

        # 4.2 難度分布
        diff = dims.get("difficulty_distribution") or {}
        if any(diff.get(k) is not None for k in ("basic", "medium", "advanced")):
            b_txt = f"{round(float(diff['basic'])*100, 1)}%" if diff.get("basic") is not None else "資料不足"
            m_txt = f"{round(float(diff['medium'])*100, 1)}%" if diff.get("medium") is not None else "資料不足"
            a_txt = f"{round(float(diff['advanced'])*100, 1)}%" if diff.get("advanced") is not None else "資料不足"
            diff_notes = f'<div style="font-size:12px; color:#64748B; margin-top:4px;">估計依據：{_esc(diff.get("notes"))}</div>' if diff.get("notes") else ""
            diff_block = (
                f'<div style="font-size:13px; color:#1E293B;">基礎：<strong>{b_txt}</strong> ｜ 中等：<strong>{m_txt}</strong> ｜ 進階：<strong>{a_txt}</strong></div>'
                f"{diff_notes}"
            )
        else:
            diff_block = '<div style="font-size:12px; color:#64748B;">資料不足</div>'

        # 4.3 題型結構與出題方式
        qtp = dims.get("question_type_patterns") or []
        qtp_block = (
            '<ul style="margin:4px 0 0 18px; font-size:13px; color:#1E293B;">'
            + "".join(
                f'<li><strong>{_esc(it.get("question_type") or "題型")}：</strong>{_esc(it.get("structure"))}</li>'
                for it in qtp
            )
            + "</ul>"
            if qtp
            else '<div style="font-size:12px; color:#64748B;">資料不足</div>'
        )

        # 4.4 題目敘述與語言風格
        wording = dims.get("wording_and_phrasing") or {}
        lang_style = str(wording.get("language_style") or "").strip()
        directives = wording.get("common_directives") or []
        w_notes = str(wording.get("notes") or "").strip()
        if lang_style or directives or w_notes:
            w_parts = []
            if lang_style:
                w_parts.append(f"語言風格：<strong>{_esc(lang_style)}</strong>")
            if directives:
                w_parts.append("常見指令詞：" + "、".join(_esc(d) for d in directives))
            if w_notes:
                w_parts.append(f"觀察說明：{_esc(w_notes)}")
            wording_block = '<div style="font-size:13px; color:#1E293B; line-height:1.6;">' + "<br>".join(w_parts) + "</div>"
        else:
            wording_block = '<div style="font-size:12px; color:#64748B;">資料不足</div>'

        def _bullet_or_insufficient(items: List[Any]) -> str:
            if not items:
                return '<div style="font-size:12px; color:#64748B;">資料不足</div>'
            return (
                '<ul style="margin:4px 0 0 18px; font-size:13px; color:#1E293B;">'
                + "".join(f"<li>{_esc(x)}</li>" for x in items)
                + "</ul>"
            )

        calc_block = _bullet_or_insufficient(dims.get("calculation_style") or [])
        mcq_block = _bullet_or_insufficient(dims.get("mcq_distractor_patterns") or [])
        traps_block = _bullet_or_insufficient(dims.get("common_traps") or [])
        conf_pairs = dims.get("confusable_concepts") or []
        conf_block = (
            _bullet_or_insufficient([" vs ".join(str(x) for x in pair) for pair in conf_pairs])
            if conf_pairs
            else '<div style="font-size:12px; color:#64748B;">資料不足</div>'
        )
        cross_trends = dims.get("cross_exam_trends") or []
        cross_block = (
            _bullet_or_insufficient(cross_trends)
            if (exam_cnt > 1 and cross_trends)
            else '<div style="font-size:12px; color:#64748B;">資料不足（單份試卷或樣本不足，不推論跨考試趨勢）</div>'
        )
        guidance = str(dims.get("prompt_guidance_summary") or "").strip()
        guidance_block = (
            f'<div style="padding:10px 12px; background:#EFF6FF; border:1px solid #BFDBFE; border-radius:6px; font-size:13px; color:#1E3A8A;">{_esc(guidance)}</div>'
            if guidance
            else '<div style="font-size:12px; color:#64748B;">資料不足</div>'
        )

        ai_dims_html = f"""
        <div style="padding:14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
            <div style="font-size:13px; font-weight:700; color:#0F172A; margin-bottom:4px;">
                第二層：AI 語意推論之命題特徵（僅供學習與出題參考，非確定事實）
            </div>
            <div style="font-size:11.5px; color:#64748B; margin-bottom:12px;">
                以下內容由雲端 AI 依據所選樣本考題歸納，無法確認處皆標示「資料不足」。
            </div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px;">
                <div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                    <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">常見考點與章節主題</div>
                    {ft_block}
                </div>
                <div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                    <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">估計難度分布</div>
                    {diff_block}
                </div>
                <div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                    <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">題型結構與出題方式</div>
                    {qtp_block}
                </div>
                <div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                    <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">題目敘述與語言風格</div>
                    {wording_block}
                </div>
                <div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                    <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">計算題出題特徵</div>
                    {calc_block}
                </div>
                <div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                    <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">選擇題干擾選項特徵</div>
                    {mcq_block}
                </div>
                <div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                    <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">常見觀念陷阱</div>
                    {traps_block}
                </div>
                <div style="padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                    <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">易混淆概念對照</div>
                    {conf_block}
                </div>
            </div>
            <div style="margin-top:12px; padding:10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">
                <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">跨考試趨勢觀察</div>
                {cross_block}
            </div>
            <div style="margin-top:12px;">
                <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:4px;">供個人化練習 AI 出題之風格指引摘要</div>
                {guidance_block}
            </div>
        </div>
        """

    # 5. 第三層：尚無法確認之趨勢
    unconfirmed_html = ""
    if unconfirmed:
        u_items = "".join(f'<li style="margin-bottom:3px;">{_esc(u)}</li>' for u in unconfirmed)
        unconfirmed_html = (
            '<div style="margin-top:12px; padding:12px 14px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px;">'
            '<div style="font-size:12.5px; font-weight:700; color:#92400E; margin-bottom:4px;">第三層：尚無法確認之命題趨勢與分析限制</div>'
            f'<ul style="margin:4px 0 0 18px; font-size:12.5px; color:#78350F;">{u_items}</ul>'
            "</div>"
        )

    # 6. 版本歷史
    history_html = ""
    if history:
        h_items = "".join(
            f'<li><strong>v{int(h.get("version", 0))}</strong>（{render_local_time_html(h.get("analyzed_at"))} · '
            f'{int(h.get("exam_count", 0))} 份考卷 / {int(h.get("total_questions", 0))} 題 · {_esc(h.get("analysis_mode"))}）：'
            f'{_esc(h.get("change_summary") or "歷史快照")}</li>'
            for h in reversed(history[-6:])
        )
        history_html = (
            '<div style="margin-top:12px; padding:12px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">'
            '<div style="font-size:12.5px; font-weight:700; color:#334155; margin-bottom:4px;">版本更新歷程</div>'
            f'<ul style="margin:4px 0 0 18px; font-size:12px; color:#475569;">{h_items}</ul>'
            "</div>"
        )

    return f"""
    <div class="sf-teacher-style-report" data-profile-id="{_esc(p.get('profile_id'))}" data-version="{ver}" data-confidence="{_esc(conf_level)}" data-analysis-mode="{_esc(analysis_mode)}">
        <div style="padding:14px 16px; background:{c_bg}; border:1px solid {c_border}; border-radius:10px; margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <span style="font-size:16px; font-weight:700; color:#0F172A;">{_esc(teacher)} — {_esc(subj)}（v{ver}）</span>
                    <span style="margin-left:8px; padding:2px 8px; background:#FFFFFF; border:1px solid {c_border}; border-radius:6px; font-size:11.5px; font-weight:600; color:{c_fg};">可信度：{_esc(conf_label)}</span>
                </div>
                <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
                    {cache_note}
                    <span style="font-size:11.5px; color:#475569;">更新時間：{render_local_time_html(meta.get('analyzed_at') or p.get('updated_at'))}</span>
                </div>
            </div>
            <div style="font-size:12.5px; color:#334155; margin-top:6px;">
                <strong>分析模式：</strong>{_esc(mode_badge)}
            </div>
            <div style="font-size:12.5px; color:#475569; margin-top:4px;">{_esc(conf_reason)}</div>
            {single_exam_warning}
            {fallback_html}
        </div>

        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:12px; margin-bottom:12px;">
            <div style="padding:14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:13px; font-weight:700; color:#0F172A; margin-bottom:8px;">第一層：確定性實際觀察統計（非推測）</div>
                <div style="font-size:12.5px; color:#334155; margin-bottom:10px; line-height:1.6;">
                    樣本規模：<strong>{exam_cnt} 份考卷 / {total_q} 題</strong><br>
                    學年度：{_esc(years_obs)} ｜ 考試類型：{_esc(types_obs)}<br>
                    含表格題：{has_tbl} 題 ｜ 含子題：{has_sub} 題 ｜ 含公式題：{has_fml} 題 ｜ 可辨識配分：{score_cnt}/{total_q} 題
                </div>
                <div style="font-size:12px; font-weight:600; color:#475569; margin-bottom:6px;">實際題型分布：</div>
                {type_bars}
            </div>
            <div style="padding:14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:13px; font-weight:700; color:#0F172A; margin-bottom:8px;">來源考卷追溯（共 {len(snaps)} 份）</div>
                <ul style="margin:4px 0 0 18px; font-size:12.5px; color:#334155; line-height:1.6;">
                    {source_rows}
                </ul>
            </div>
        </div>

        {ai_dims_html}
        {unconfirmed_html}
        {history_html}
    </div>
    """


class TeacherStyleUIController:
    """教師命題風格分析介面控制器（純 Python，便於完整單元與整合測試）"""

    def __init__(
        self,
        *,
        teacher_style_service: Optional[TeacherStyleService] = None,
        exams_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        questions_loader: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        llm_client: Optional[Any] = None,
        ai_session_store: Optional[Any] = None,
    ) -> None:
        self._exams_loader = exams_loader if exams_loader is not None else ExamService.get_all_exams
        self._questions_loader = (
            questions_loader
            if questions_loader is not None
            else QuestionService.get_questions_by_exam_id
        )
        self._llm_client = llm_client if llm_client is not None else LLMClient
        self.ai_session_store = ai_session_store
        self.teacher_style_service = (
            teacher_style_service
            if teacher_style_service is not None
            else TeacherStyleService(
                exams_loader=self._exams_loader,
                questions_loader=self._questions_loader,
                llm_client=self._llm_client,
            )
        )

    @staticmethod
    def _parse_ai_source(ai_source_label: Optional[str]) -> str:
        raw = str(ai_source_label or "").strip().lower()
        if raw == "personal" or "個人" in raw:
            return "personal"
        return "platform"

    @staticmethod
    def _parse_group_key(group_key: Optional[str]) -> Tuple[str, str]:
        raw = str(group_key or "").strip()
        if " || " in raw:
            subj, teacher = raw.split(" || ", 1)
            return subj.strip(), teacher.strip()
        if " - " in raw:
            subj, teacher = raw.split(" - ", 1)
            return subj.strip(), teacher.strip()
        return raw, ""

    def get_teacher_group_choices(self) -> List[Tuple[str, str]]:
        """依已上傳考卷列出「科目 - 教師」嚴格分組清單（同科不同師絕不混合）"""
        exams = self._exams_loader() or []
        grouped: Dict[Tuple[str, str], int] = {}
        for e in exams:
            if not isinstance(e, dict):
                continue
            subj = str(e.get("subject") or "").strip() or "未設定科目"
            teacher = _normalize_teacher(e.get("teacher"))
            grouped[(subj, teacher)] = grouped.get((subj, teacher), 0) + 1

        choices: List[Tuple[str, str]] = []
        for (subj, teacher), cnt in sorted(grouped.items()):
            label = f"{subj} - {teacher}（{cnt} 份考卷）"
            val = f"{subj} || {teacher}"
            choices.append((label, val))
        return choices

    def get_exams_for_group(self, group_key: Optional[str]) -> Dict[str, Any]:
        """取得指定「科目 - 教師」分組下可勾選分析的考卷清單（嚴格隔離其他教師與他科考卷）"""
        subj, teacher = self._parse_group_key(group_key)
        if not subj or not teacher:
            return {
                "subject": "",
                "teacher": "",
                "exam_choices": [],
                "default_selected_exam_ids": [],
                "existing_bundle": None,
            }

        exams = self._exams_loader() or []
        exam_choices: List[Tuple[str, str]] = []
        default_selected: List[str] = []

        for e in exams:
            if not isinstance(e, dict):
                continue
            eid = str(e.get("id") or "").strip()
            if not eid:
                continue
            e_subj = str(e.get("subject") or "").strip() or "未設定科目"
            e_teacher = _normalize_teacher(e.get("teacher"))
            if e_subj != subj or e_teacher != teacher:
                continue
            qs = self._questions_loader(eid) or []
            fname = str(e.get("filename") or eid)
            year = str(e.get("year") or "未註明學年度")
            etype = str(e.get("exam_type") or "未指定類型")
            if len(qs) > 0:
                label = f"{fname}（{year} · {etype} · 已辨識 {len(qs)} 題）"
                default_selected.append(eid)
            else:
                label = f"{fname}（{year} · {etype} · 尚未切割題目）"
            exam_choices.append((label, eid))

        existing_bundle = self.teacher_style_service.get_profile_by_scope(
            subj, teacher, workspace_id=None, include_deleted=False
        )
        return {
            "subject": subj,
            "teacher": teacher,
            "exam_choices": exam_choices,
            "default_selected_exam_ids": default_selected,
            "existing_bundle": existing_bundle,
        }

    def get_saved_profile_choices(self) -> List[Tuple[str, str]]:
        """列出所有已保存之進行中教師命題風格檔案"""
        entries = self.teacher_style_service.list_profiles(
            global_only=True, include_deleted=False
        )
        choices: List[Tuple[str, str]] = []
        for item in entries:
            pid = str(item.get("profile_id") or "").strip()
            if not pid:
                continue
            conf_lvl = str(item.get("confidence_level") or "insufficient")
            conf_lbl = _CONFIDENCE_PALETTE.get(conf_lvl, ("樣本不足",))[0]
            lbl = (
                f"{item.get('teacher', '')} — {item.get('subject', '')} "
                f"(v{item.get('current_version', 1)} · {item.get('exam_count', 0)} 份考卷 · {conf_lbl})"
            )
            choices.append((lbl, pid))
        return choices

    def get_platform_status_html(self, ai_session_id: Optional[str] = None) -> str:
        """顯示目前 AI 服務狀態（若掛載共用工作階段設定則即時反映個人／平台共用設定）"""
        if self.ai_session_store is not None:
            return self.ai_session_store.render_compact_status_html(
                ai_session_id, feature_label="教師命題風格分析"
            )
        try:
            rt = self._llm_client.resolve_runtime_config(ai_source="platform")
        except ValueError as exc:
            safe = LLMClient.sanitize_error_message(exc, default_message="平台 AI 設定無效", max_len=160)
            return (
                '<div data-status-code="platform_config_invalid" style="padding:8px 12px; background:#FFFBEB; '
                'border:1px solid #FCD34D; border-radius:6px; font-size:12px; color:#92400E;">'
                f"AI 狀態：<strong>平台 AI 設定無效</strong>（{_esc(safe)}）；若以平台模式執行將依安全規則阻止，請修正環境變數或改用個人 AI。"
                "</div>"
            )
        if rt.get("has_key"):
            return (
                '<div data-status-code="platform_configured" style="padding:8px 12px; background:#F8FAFC; '
                'border:1px solid #CBD5E1; border-radius:6px; font-size:12px; color:#334155;">'
                f'AI 狀態：<strong>平台 AI 已就緒</strong>（{_esc(rt.get("provider"))} / {_esc(rt.get("model"))}），將執行「確定性統計＋AI 語意風格分析」。'
                "</div>"
            )
        return (
            '<div data-status-code="platform_unconfigured" style="padding:8px 12px; background:#F8FAFC; '
            'border:1px solid #CBD5E1; border-radius:6px; font-size:12px; color:#475569;">'
            f'AI 狀態：平台尚未設定 {_esc(rt.get("provider"))} API 金鑰；執行分析時將誠實產出「確定性統計（statistical_only）」，或於下方改用個人 AI。'
            "</div>"
        )

    def build_panel_view(
        self,
        *,
        selected_group: Optional[str] = None,
        selected_exam_ids: Optional[List[str]] = None,
        selected_profile_id: Optional[str] = None,
        notice_html: str = "",
        reused_cache: bool = False,
        version_bumped: bool = False,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        group_choices = self.get_teacher_group_choices()
        valid_groups = [v for _, v in group_choices]
        eff_group = selected_group if selected_group in valid_groups else (valid_groups[0] if valid_groups else None)

        g_info = self.get_exams_for_group(eff_group)
        valid_eids = {v for _, v in g_info["exam_choices"]}
        if selected_exam_ids is not None:
            eff_eids = [eid for eid in selected_exam_ids if eid in valid_eids]
        else:
            eff_eids = list(g_info["default_selected_exam_ids"])

        saved_choices = self.get_saved_profile_choices()
        valid_pids = {v for _, v in saved_choices}

        bundle = None
        eff_pid = None
        if selected_profile_id and selected_profile_id in valid_pids:
            eff_pid = selected_profile_id
            bundle = self.teacher_style_service.get_profile(eff_pid)
        elif g_info["existing_bundle"] is not None:
            bundle = g_info["existing_bundle"]
            eff_pid = bundle["profile"].get("profile_id")
        elif saved_choices:
            eff_pid = saved_choices[0][1]
            bundle = self.teacher_style_service.get_profile(eff_pid)

        return {
            "platform_status_html": self.get_platform_status_html(ai_session_id=ai_session_id),
            "notice_html": notice_html,
            "group_choices": group_choices,
            "selected_group": eff_group,
            "exam_choices": g_info["exam_choices"],
            "selected_exam_ids": eff_eids,
            "saved_profile_choices": saved_choices,
            "selected_profile_id": eff_pid,
            "result_html": render_teacher_style_result_html(
                bundle, reused_cache=reused_cache, version_bumped=version_bumped
            ),
            "profile_bundle": bundle,
        }

    def run_style_analysis(
        self,
        *,
        selected_group: Optional[str],
        selected_exam_ids: Optional[List[str]],
        force_reanalyze: bool = False,
        ai_source_label: str = STYLE_AI_SOURCE_PLATFORM,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        personal_key: Optional[str] = None,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """呼叫既有 TeacherStyleService.analyze_or_update_style() 執行或更新教師命題風格分析"""
        subj, teacher = self._parse_group_key(selected_group)
        if not subj or not teacher:
            return self.build_panel_view(
                selected_group=selected_group,
                selected_exam_ids=selected_exam_ids,
                notice_html=_render_notice_html("請先選擇「科目 - 教師」後再執行命題風格分析。", "warning"),
                ai_session_id=ai_session_id,
            )

        clean_eids = [str(x).strip() for x in (selected_exam_ids or []) if str(x).strip()]
        if not clean_eids:
            return self.build_panel_view(
                selected_group=selected_group,
                selected_exam_ids=[],
                notice_html=_render_notice_html("請至少勾選一份該教師的考卷再執行分析。", "warning"),
                ai_session_id=ai_session_id,
            )

        ai_source = self._parse_ai_source(ai_source_label)
        eff_provider = provider if ai_source == "personal" else None
        eff_model = model if ai_source == "personal" else None
        eff_key = personal_key if ai_source == "personal" else None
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
            eff_key = resolved_ai["personal_key"]
        try:
            res = self.teacher_style_service.analyze_or_update_style(
                subject=subj,
                teacher=teacher,
                source_exam_ids=clean_eids,
                workspace_id=None,
                ai_source=ai_source,
                provider=eff_provider,
                model=eff_model,
                personal_key=eff_key,
                force_reanalyze=force_reanalyze,
            )
        except (TeacherStyleValidationError, TeacherStyleNotFoundError, TeacherStyleServiceError) as exc:
            safe_msg = LLMClient.sanitize_error_message(
                exc,
                secret_key=eff_key if ai_source == "personal" else None,
                default_message="無法完成教師命題風格分析",
            )
            return self.build_panel_view(
                selected_group=selected_group,
                selected_exam_ids=clean_eids,
                notice_html=_render_notice_html(f"教師命題風格分析未完成：{safe_msg}", "warning"),
                ai_session_id=ai_session_id,
            )

        prof = res["profile"]
        pid = prof["profile_id"]
        ver = prof.get("current_version", 1)
        if res.get("reused_cache"):
            msg = f"已載入「{teacher} — {subj}」（v{ver}）既有教師命題風格（所選考卷集合未變更）；如需重跑請點擊「重新分析並更新版本」。"
            lvl = "info"
        elif res.get("version_bumped"):
            msg = f"已更新「{teacher} — {subj}」教師命題風格至 v{ver}（已同步提供給「個人化練習」使用）。"
            lvl = "success"
        else:
            msg = f"已完成「{teacher} — {subj}」教師命題風格分析（v{ver}），現可於「個人化練習」選擇參考此風格出題。"
            lvl = "success"

        return self.build_panel_view(
            selected_group=selected_group,
            selected_exam_ids=clean_eids,
            selected_profile_id=pid,
            notice_html=_render_notice_html(msg, lvl),
            reused_cache=bool(res.get("reused_cache")),
            version_bumped=bool(res.get("version_bumped")),
        )


def render_teacher_style_panel(
    *,
    controller: Optional[TeacherStyleUIController] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_enter_token: Optional[gr.State] = None,
    app_blocks: Optional[gr.Blocks] = None,
    page_name: str = "教師考題分析",
    ai_session_id_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
):
    """在「教師考題分析」頁面內嵌完整的教師命題風格分析面板"""
    ctrl = controller if controller is not None else TeacherStyleUIController()
    local_ai_sid_state = ai_session_id_state if ai_session_id_state is not None else gr.State(None)
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(None)
    # 建構期不讀取全域舊考卷與風格檔，改由 page_enter_token 依當前身分載入
    init_view = {
        "platform_status_html": ctrl.build_platform_status_html() if hasattr(ctrl, "build_platform_status_html") else "",
        "notice_html": "<div style='padding: 12px; color: #64748B;'>尚未載入考卷與教師風格資料，請先上傳考卷或重新整理清單。</div>",
        "group_choices": [],
        "selected_group": None,
        "exam_choices": [],
        "selected_exam_ids": [],
        "saved_profile_choices": [],
        "selected_profile_id": None,
        "result_html": "<div style='padding: 20px; text-align: center; color: #94A3B8;'>尚未產生教師命題風格分析。</div>",
    }

    def _get_provider_models(prov_name: str) -> Tuple[List[str], str]:
        p_cls = LLMClient.get_provider(prov_name)
        models = list(p_cls.AVAILABLE_MODELS) or [p_cls.DEFAULT_MODEL]
        return models, p_cls.DEFAULT_MODEL

    init_models, init_default_model = _get_provider_models("openai")

    with gr.Group(elem_classes=["sf-card"]):
        gr.HTML("""
        <div class="sf-card-header" style="margin-bottom: 10px;">
            <h3 class="sf-card-title">教師命題風格分析（供個人化練習參考）</h3>
            <span style="font-size: 12px; color: #2563EB; font-weight: 600;">TeacherStyleService • 可溯源與可信度分級</span>
        </div>
        <p style="margin: 0 0 10px 0; font-size: 13px; color: #64748B;">
            嚴格依「科目＋教師」與您勾選的考卷建立結構化命題風格檔案（區分確定性統計、AI 語意推論與未確認趨勢），保存後可直接於「個人化練習」選擇參考出題。
        </p>
        """)

        platform_status_html = gr.HTML(value=init_view["platform_status_html"])
        notice_html = gr.HTML(value=init_view["notice_html"])

        with gr.Row():
            group_dd = gr.Dropdown(
                label="步驟 1：選擇科目與授課教師（不同教師嚴格隔離）",
                choices=init_view["group_choices"],
                value=init_view["selected_group"],
                interactive=True,
                scale=3,
            )
            refresh_btn = gr.Button("重新整理教師與考卷清單", variant="secondary", scale=1)

        exams_cbg = gr.CheckboxGroup(
            label="步驟 2：勾選要納入分析的考卷（至少 1 份已完成題目辨識之考卷）",
            choices=init_view["exam_choices"],
            value=init_view["selected_exam_ids"],
            interactive=True,
        )

        # 若已掛載集中式「個人設定」共用工作階段設定，隱藏重複的頁內 API Key 表單
        with gr.Accordion(
            "AI 服務設定（預設使用平台 AI，展開可改用個人 AI）",
            open=False,
            visible=(ctrl.ai_session_store is None),
        ):
            with gr.Row():
                ai_source_radio = gr.Radio(
                    choices=[STYLE_AI_SOURCE_PLATFORM, STYLE_AI_SOURCE_PERSONAL],
                    value=STYLE_AI_SOURCE_PLATFORM,
                    label="AI 服務來源",
                    scale=2,
                )
                provider_dd = gr.Dropdown(
                    label="個人 AI 供應商",
                    choices=STYLE_PROVIDER_CHOICES,
                    value="openai",
                    visible=False,
                    interactive=True,
                    scale=2,
                )
                model_dd = gr.Dropdown(
                    label="模型",
                    choices=init_models,
                    value=init_default_model,
                    visible=False,
                    interactive=True,
                    scale=2,
                )
            personal_key_in = gr.Textbox(
                label="個人 API Key（僅供本次分析使用，絕不儲存或寫入紀錄）",
                placeholder="請輸入對應供應商之 API Key",
                type="password",
                value="",
                visible=False,
            )

        with gr.Row():
            run_style_btn = gr.Button("執行教師命題風格分析", variant="primary", scale=2)
            force_update_btn = gr.Button("重新分析並更新版本", variant="secondary", scale=2)
            go_practice_btn = gr.Button(
                "前往「個人化練習」使用此風格",
                variant="secondary",
                visible=(nav_radio is not None),
                scale=2,
            )

        with gr.Row():
            saved_profile_dd = gr.Dropdown(
                label="查看已保存的教師命題風格檔案",
                choices=init_view["saved_profile_choices"],
                value=init_view["selected_profile_id"],
                interactive=True,
            )

        result_html = gr.HTML(value=init_view["result_html"])

        panel_outputs = [
            platform_status_html,
            notice_html,
            group_dd,
            exams_cbg,
            saved_profile_dd,
            result_html,
        ]

        def _pack(v: Dict[str, Any]):
            return (
                v["platform_status_html"],
                v["notice_html"],
                gr.update(choices=v["group_choices"], value=v["selected_group"]),
                gr.update(choices=v["exam_choices"], value=v["selected_exam_ids"]),
                gr.update(choices=v["saved_profile_choices"], value=v["selected_profile_id"]),
                v["result_html"],
            )

        def _scoped_style(fn):
            def _wrapped(*args):
                ident = args[-1]
                from src.data.exam_service import exam_storage_scope
                from src.data.user_storage_context import UserStorageContext
                from src.data.teacher_style_repository import JsonTeacherStyleRepository
                from src.data.teacher_style_service import TeacherStyleService
                if not ident:
                    return _pack(init_view)
                ctx = UserStorageContext.from_identity(ident)
                exams_dir = ctx.get_path("exams", ensure_dir=True)
                styles_dir = ctx.get_path("teacher_styles", ensure_dir=True)
                ts_repo = JsonTeacherStyleRepository(storage_dir=styles_dir)
                ctrl.service = TeacherStyleService(repository=ts_repo)
                with exam_storage_scope(exams_dir):
                    return fn(*args[:-1])
            return _wrapped

        group_dd.input(
            fn=_scoped_style(lambda g: _pack(ctrl.build_panel_view(selected_group=g))),
            inputs=[group_dd, local_ident_state],
            outputs=panel_outputs,
        )

        refresh_btn.click(
            fn=_scoped_style(
                lambda g, eids, pid: _pack(
                    ctrl.build_panel_view(selected_group=g, selected_exam_ids=eids, selected_profile_id=pid)
                )
            ),
            inputs=[group_dd, exams_cbg, saved_profile_dd, local_ident_state],
            outputs=panel_outputs,
        )

        saved_profile_dd.input(
            fn=_scoped_style(
                lambda g, eids, pid: _pack(
                    ctrl.build_panel_view(selected_group=g, selected_exam_ids=eids, selected_profile_id=pid)
                )
            ),
            inputs=[group_dd, exams_cbg, saved_profile_dd, local_ident_state],
            outputs=panel_outputs,
        )

        def _on_source_change(src_lbl, prov_val):
            is_pers = ctrl._parse_ai_source(src_lbl) == "personal"
            models, def_m = _get_provider_models(prov_val or "openai")
            return (
                gr.update(visible=is_pers),
                gr.update(visible=is_pers, choices=models, value=def_m),
                gr.update(visible=is_pers, value=""),
            )

        ai_source_radio.change(
            fn=_on_source_change,
            inputs=[ai_source_radio, provider_dd],
            outputs=[provider_dd, model_dd, personal_key_in],
        )
        provider_dd.change(
            fn=lambda p: gr.update(choices=_get_provider_models(p)[0], value=_get_provider_models(p)[1]),
            inputs=[provider_dd],
            outputs=[model_dd],
        )

        run_style_btn.click(
            fn=_scoped_style(
                lambda g, eids, src, prov, mdl, pkey, ai_sid: _pack(
                    ctrl.run_style_analysis(
                        selected_group=g,
                        selected_exam_ids=eids,
                        force_reanalyze=False,
                        ai_source_label=src,
                        provider=prov,
                        model=mdl,
                        personal_key=pkey,
                        ai_session_id=ai_sid,
                    )
                )
            ),
            inputs=[group_dd, exams_cbg, ai_source_radio, provider_dd, model_dd, personal_key_in, local_ai_sid_state, local_ident_state],
            outputs=panel_outputs,
        )

        force_update_btn.click(
            fn=_scoped_style(
                lambda g, eids, src, prov, mdl, pkey, ai_sid: _pack(
                    ctrl.run_style_analysis(
                        selected_group=g,
                        selected_exam_ids=eids,
                        force_reanalyze=True,
                        ai_source_label=src,
                        provider=prov,
                        model=mdl,
                        personal_key=pkey,
                        ai_session_id=ai_sid,
                    )
                )
            ),
            inputs=[group_dd, exams_cbg, ai_source_radio, provider_dd, model_dd, personal_key_in, local_ai_sid_state, local_ident_state],
            outputs=panel_outputs,
        )

        if nav_radio is not None:
            go_practice_btn.click(fn=lambda: gr.update(value="個人化練習"), outputs=[nav_radio])

        if page_enter_token is not None:
            def _on_page_enter(cur_g, cur_pid, ai_sid):
                return _pack(
                    ctrl.build_panel_view(
                        selected_group=cur_g,
                        selected_profile_id=cur_pid,
                        ai_session_id=ai_sid,
                    )
                )

            page_enter_token.change(
                fn=_scoped_style(_on_page_enter),
                inputs=[group_dd, saved_profile_dd, local_ai_sid_state, local_ident_state],
                outputs=panel_outputs,
                show_progress="hidden",
            )

        if app_blocks is not None and page_enter_token is None:
            app_blocks.load(
                fn=_scoped_style(
                    lambda cur_g, cur_pid: _pack(
                        ctrl.build_panel_view(selected_group=cur_g, selected_profile_id=cur_pid)
                    )
                ),
                inputs=[group_dd, saved_profile_dd, local_ident_state],
                outputs=panel_outputs,
                show_progress="hidden",
            )

    return ctrl
