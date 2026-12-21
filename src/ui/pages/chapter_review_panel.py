# src/ui/pages/chapter_review_panel.py
"""StudyFlow AI 學習助教 — 個人化章節複習前端介面與控制器（Stage 2B）

設計原則：
1. 100% 委派既有 ChapterReviewService（6 個公開方法），不在前端重複實作複習生成、弱點分析、出題或批改邏輯。
2. 優先重用 study_notes_panel.py 的來源渲染與狀態徽章工具，確保 PDF 真實頁碼、DOCX 段落／表格索引與 unverified 警示一致。
3. 嚴格維持 Workspace、科目、Taxonomy（simple / chapter / full）與 owner_user_id 隔離；切換 Workspace／科目／歷史複習時自動清除過期選擇與練習狀態。
4. 完整呈現六大結構化複習區塊與個人學習狀態（清楚區分 personalized 與 general_review，絕不假稱精熟，needs_review 零污染）。
5. 頁內複習練習直接串接 generate_review_practice() 與 submit_review_practice_answer()，支援防重複提交（submission_id）、API 錯誤保留原輸入與 ai_unavailable 誠實降級。
"""

import copy
import html
import os
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import gradio as gr
from src.utils.time_utils import render_local_time_html

from src.config import CHAPTER_REVIEWS_DIR
from src.data.ai_practice_models import VALID_AI_DIFFICULTIES, VALID_AI_QUESTION_TYPES
from src.data.chapter_review_service import (
    ChapterReviewNotFoundError,
    ChapterReviewService,
    ChapterReviewServiceError,
    ChapterReviewValidationError,
)
from src.data.learning_document_renderer import (
    get_academic_document_css,
    render_chapter_review_document_html,
)
from src.data.pdf_export_service import PdfExportService
from src.data.llm_client import LLMClient
from src.data.mapping_service import MappingService
from src.data.material_scope_resolver import MaterialScopeResolver
from src.data.material_service import MaterialService
from src.data.taxonomy_resolver import TaxonomyResolver
from src.ui.pages.study_notes_panel import (
    CHAPTER_NONE_VAL,
    SCOPE_GLOBAL_VAL,
    SUBJECT_ALL_FILTER_VAL,
    _esc,
    _fmt_time,
    _render_generation_badge_html,
    _render_item_sources_html,
    _render_notice_html,
)
from src.ui.pages.taxonomy_panel import format_depth_badge_html


PRACTICE_DIFFICULTY_CHOICES: List[Tuple[str, str]] = [
    ("依個人弱點自動調整 (auto)", "auto"),
    ("基礎", "基礎"),
    ("中等", "中等"),
    ("進階", "進階"),
]

PRACTICE_QTYPE_CHOICES: List[str] = list(VALID_AI_QUESTION_TYPES)

PRACTICE_COUNT_CHOICES: List[int] = [1, 2, 3, 5]

_PERSONALIZATION_BADGES: Dict[str, Tuple[str, str, str, str]] = {
    "personalized": ("個人化弱點強化", "#4338CA", "#EEF2FF", "#C7D2FE"),
    "general_review": ("一般章節複習", "#334155", "#F1F5F9", "#CBD5E1"),
}

_LEARNING_STATUS_LABELS: Dict[str, str] = {
    "sufficient": "已整合個人錯題與學習診斷",
    "unattempted": "尚無本章節已批改作答紀錄",
    "insufficient_data": "有效作答樣本不足（少於診斷門檻）",
    "no_wrong_but_not_mastered": "目前無未解決錯題（不自動判定精熟）",
}


def _empty_practice_state(review_id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "review_id": review_id,
        "ai_set_id": None,
        "questions": [],
        "current_idx": 0,
        "submission_tokens": {},
        "answers_by_qid": {},
        "results_by_qid": {},
        "unavailable_html": "",
        "set_meta": None,
        "focus_concepts": [],
    }


def _sanitize_ui_error(raw_exc: Any) -> str:
    return LLMClient.sanitize_error_message(
        raw_exc,
        default_message="操作暫時無法完成，請稍後再試。",
        max_len=240,
    )


def _render_personalization_badge_html(p_mode: str, ld_status: str) -> str:
    label, fg, bg, border = _PERSONALIZATION_BADGES.get(
        p_mode, ("一般章節複習", "#334155", "#F1F5F9", "#CBD5E1")
    )
    sub = _LEARNING_STATUS_LABELS.get(ld_status, "")
    full = f"{label} · {sub}" if sub else label
    return (
        f'<span class="sf-review-personal-badge" data-personalization-mode="{_esc(p_mode)}" '
        f'data-learning-data-status="{_esc(ld_status)}" '
        f'style="display:inline-block; padding:2px 9px; border-radius:999px; font-size:11.5px; '
        f'font-weight:700; color:{fg}; background:{bg}; border:1px solid {border};">'
        f"{_esc(full)}</span>"
    )


def _render_review_header_html(bundle: Optional[Dict[str, Any]]) -> str:
    if not bundle or not isinstance(bundle.get("review"), dict):
        return (
            '<div class="sf-review-empty-header" style="padding:18px; border-radius:10px; '
            'border:1px dashed #CBD5E1; background:#F8FAFC; color:#475569; text-align:center;">'
            '<div style="font-size:15px; font-weight:700; color:#1E293B; margin-bottom:4px;">尚未選擇或產生章節複習報告</div>'
            '<div style="font-size:13px;">請於上方選擇學習範圍、科目與教材後點擊「產生章節複習」，或於左側清單選取過去已保存的複習紀錄。</div>'
            "</div>"
        )

    rev = bundle["review"]
    rc = bundle.get("review_content") or {}
    ai_info = rev.get("ai_info") or {}
    gen_mode = str(rev.get("generation_mode") or "local_rule_fallback")
    gen_status = str(rev.get("generation_status") or "completed")
    p_mode = str(rev.get("personalization_mode") or "general_review")
    ld_status = str(rev.get("learning_data_status") or "unattempted")
    depth = str(rev.get("taxonomy_depth") or "simple")

    meta_bits: List[str] = []
    if rev.get("subject_name"):
        meta_bits.append(f"科目：{rev['subject_name']}")
    if rev.get("chapter_name"):
        meta_bits.append(f"章節：{rev['chapter_name']}")
    meta_bits.append(f"教材數：{len(rev.get('material_ids') or [])} 份")
    updated_time_html = render_local_time_html(rev.get("updated_at"))
    if ai_info.get("used_cloud_ai") and ai_info.get("provider"):
        model_txt = f" / {ai_info['model']}" if ai_info.get("model") else ""
        meta_bits.append(f"AI：{ai_info['provider']}{model_txt}")

    badges_html = (
        '<div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-top:8px;">'
        f"{_render_generation_badge_html(gen_mode, gen_status)}"
        f"{_render_personalization_badge_html(p_mode, ld_status)}"
        f"{format_depth_badge_html(depth)}"
        "</div>"
    )

    ref_notes = rc.get("referenced_notes") or []
    ref_notes_html = ""
    if ref_notes:
        chips = "".join(
            f'<span style="display:inline-block; padding:2px 8px; margin-right:6px; margin-top:4px; '
            f'border-radius:6px; font-size:11.5px; color:#0F766E; background:#F0FDFA; border:1px solid #99F6E4;">'
            f'輔助筆記：{_esc(n.get("title"))} (v{int(n.get("version") or 1)})</span>'
            for n in ref_notes
        )
        ref_notes_html = f'<div style="margin-top:8px;">{chips}</div>'

    notice_html = ""
    gen_notice = str(rev.get("generation_notice") or "").strip()
    failed_details = ai_info.get("failed_batch_details") or []
    if gen_notice or failed_details:
        level = "warning" if (gen_mode != "cloud_ai" or failed_details) else "info"
        detail_lines = ""
        if failed_details:
            items = "".join(
                f"<li>第 {int(d.get('batch_index') or 0)} 批（{_esc(d.get('unit_range'))}）：{_esc(d.get('error'))}</li>"
                for d in failed_details
            )
            detail_lines = f'<ul style="margin:6px 0 0 18px; padding:0; font-size:12px;">{items}</ul>'
        bg = "#FFFBEB" if level == "warning" else "#EFF6FF"
        border = "#FCD34D" if level == "warning" else "#BFDBFE"
        fg = "#92400E" if level == "warning" else "#1E40AF"
        notice_html = (
            f'<div class="sf-review-gen-notice" data-generation-mode="{_esc(gen_mode)}" '
            f'style="margin-top:10px; padding:10px 12px; border-radius:8px; border:1px solid {border}; '
            f'background:{bg}; color:{fg}; font-size:12.5px; line-height:1.55;">'
            f"<div>{_esc(gen_notice or '部分批次處理異常，請檢視以下範圍：')}</div>"
            f"{detail_lines}</div>"
        )

    return (
        '<div class="sf-review-header-card" '
        'style="padding:16px 18px; border-radius:10px; border:1px solid #E2E8F0; background:#FFFFFF;">'
        f'<div style="font-size:18px; font-weight:800; color:#0F172A; line-height:1.35;">{_esc(rev.get("title") or "個人化章節複習")}</div>'
        f'<div style="font-size:12.5px; color:#64748B; margin-top:4px;">{_esc(" ｜ ".join(meta_bits))} ｜ 更新時間：{updated_time_html}</div>'
        f"{badges_html}"
        f"{ref_notes_html}"
        f"{notice_html}"
        "</div>"
    )


def _render_section_card(number: int, title: str, subtitle: str, body_html: str, *, accent: str = "#4F46E5") -> str:
    return (
        f'<section class="sf-review-section" data-section-no="{number}" '
        'style="margin-top:12px; padding:15px 17px; border-radius:10px; border:1px solid #E2E8F0; background:#FFFFFF;">'
        '<div style="display:flex; align-items:baseline; gap:8px; margin-bottom:10px; '
        f'padding-bottom:8px; border-bottom:1px solid #F1F5F9;">'
        f'<span style="display:inline-flex; align-items:center; justify-content:center; width:22px; height:22px; '
        f'border-radius:6px; background:{accent}; color:#FFFFFF; font-size:12px; font-weight:700;">{number}</span>'
        f'<h3 style="margin:0; font-size:15px; font-weight:700; color:#0F172A;">{_esc(title)}</h3>'
        f'<span style="font-size:12px; color:#64748B;">{_esc(subtitle)}</span>'
        "</div>"
        f'<div style="font-size:13.5px; color:#1E293B; line-height:1.65;">{body_html}</div>'
        "</section>"
    )


def _render_six_sections_html(bundle: Optional[Dict[str, Any]]) -> str:
    """安全渲染章節複習 6 大結構化區塊、個人學習狀態與教材來源總表（100% HTML escape）"""
    if not bundle or not isinstance(bundle.get("review_content"), dict):
        return ""

    rc = bundle["review_content"]
    blocks: List[str] = []

    # 教材基本清單（精簡總覽）
    mat_info = rc.get("material_info") or []
    if mat_info:
        mat_items = []
        for m in mat_info:
            ft = str(m.get("file_type") or "").upper()
            bits = [ft] if ft else []
            if ft == "PDF" and m.get("page_count") is not None:
                bits.append(f"共 {m['page_count']} 頁")
            elif m.get("section_count"):
                bits.append(f"解析區塊 {m['section_count']} 區")
            bits.append(f"本次覆蓋單元：{int(m.get('covered_units_count') or 0)}")
            mat_items.append(
                f'<li style="margin-bottom:3px;"><strong>{_esc(m.get("title"))}</strong> '
                f'<span style="color:#64748B; font-size:12px;">（{_esc(" ｜ ".join(bits))}）</span></li>'
            )
        blocks.append(
            '<div class="sf-review-materials-box" style="margin-top:10px; padding:12px 15px; border-radius:8px; '
            'border:1px solid #E2E8F0; background:#F8FAFC; font-size:13px; color:#334155;">'
            '<div style="font-weight:700; color:#0F172A; margin-bottom:4px;">本次依據教材</div>'
            f'<ul style="margin:0 0 0 18px; padding:0;">{"".join(mat_items)}</ul></div>'
        )

    # 能力模式與品質閘門透明揭露（誠實區分雲端 AI 與本地規則模式）
    qr = rc.get("quality_report") or {}
    if qr.get("capability_disclosure"):
        is_local_qr = qr.get("capability_mode") == "local_rule_fallback"
        qr_bg = "#FFFBEB" if is_local_qr else "#EFF6FF"
        qr_bd = "#FDE68A" if is_local_qr else "#BFDBFE"
        qr_fg = "#92400E" if is_local_qr else "#1E3A8A"
        qr_stats = (
            f"品質評分 {int(qr.get('score') or 0)}/100 ｜ "
            f"已驗證公式 {int(qr.get('formulas_verified_count') or 0)} ｜ "
            f"待確認公式 {int(qr.get('formulas_pending_count') or 0)} ｜ "
            f"已分離事件／符號定義 {int(qr.get('event_definitions_count') or 0) + int(qr.get('symbol_definitions_count') or 0)} ｜ "
            f"已過濾雜訊 {int(qr.get('noise_filtered_count') or 0)}"
        )
        blocks.append(
            f'<div class="sf-review-capability-box" style="margin-top:10px; padding:11px 14px; border-radius:8px; '
            f'border:1px solid {qr_bd}; background:{qr_bg}; color:{qr_fg}; font-size:12.5px; line-height:1.55;">'
            f'<div>{_esc(qr["capability_disclosure"])}</div>'
            f'<div style="margin-top:5px; font-size:12px; opacity:0.9;">{_esc(qr_stats)}</div>'
            "</div>"
        )

    # 使用者手動編輯筆記補充（若存在則明確保留顯示）
    user_supps = rc.get("user_note_supplements") or []
    if user_supps:
        sp_rows = "".join(
            f'<div style="padding:8px 10px; margin-top:6px; border-radius:6px; border:1px solid #C7D2FE; background:#FFFFFF;">'
            f'<div style="font-weight:700; color:#312E81; font-size:12.5px;">{_esc(sp.get("title"))}（v{int(sp.get("version") or 1)}）'
            + (f' — {_esc(sp.get("edit_note"))}' if sp.get("edit_note") else "")
            + f'</div><div style="margin-top:4px; white-space:pre-wrap; font-size:12.5px; color:#1E293B;">{_esc(sp.get("content"))}</div></div>'
            for sp in user_supps
        )
        blocks.append(
            '<div class="sf-review-user-notes-box" style="margin-top:10px; padding:11px 14px; border-radius:8px; '
            'border:1px solid #C7D2FE; background:#EEF2FF;">'
            '<div style="font-weight:700; color:#312E81; font-size:13px;">已整合之使用者手動筆記補充</div>'
            f"{sp_rows}</div>"
        )

    # ===== 1. 章節知識架構 =====
    st = rc.get("chapter_learning_structure") or {}
    st_parts: List[str] = []
    meta_struct_bits: List[str] = []
    if st.get("chapter_theme"):
        meta_struct_bits.append(f'<div><strong>章節主題：</strong>{_esc(st["chapter_theme"])}</div>')
    if st.get("prerequisites"):
        meta_struct_bits.append(f'<div><strong>前置知識：</strong>{_esc("、".join(st["prerequisites"]))}</div>')
    if st.get("application_scenarios"):
        meta_struct_bits.append(f'<div><strong>主要應用情境：</strong>{_esc("、".join(st["application_scenarios"]))}</div>')
    if meta_struct_bits:
        st_parts.append(
            '<div style="padding:9px 12px; margin-bottom:10px; border-radius:8px; border:1px solid #E2E8F0; background:#F8FAFC; font-size:13px;">'
            f'{"".join(meta_struct_bits)}</div>'
        )
    if st.get("overview"):
        st_parts.append(
            f'<p style="margin:0 0 10px 0;">{_esc(st["overview"])} '
            f'{_render_item_sources_html(st.get("sources") or [], str(st.get("citation_status") or "unverified"))}</p>'
        )
    hier = st.get("knowledge_hierarchy") or []
    if hier:
        h_cards = []
        for idx, mod in enumerate(hier, start=1):
            subs_html = (
                f'<div style="margin-top:4px; font-size:12.5px; color:#334155;"><strong>子概念：</strong>{_esc("、".join(mod["sub_concepts"]))}</div>'
                if mod.get("sub_concepts")
                else ""
            )
            pr_html = (
                f'<div style="margin-top:2px; font-size:12px; color:#64748B;"><strong>前置知識：</strong>{_esc("、".join(mod["prerequisites"]))}</div>'
                if mod.get("prerequisites")
                else ""
            )
            ap_html = (
                f'<div style="margin-top:2px; font-size:12px; color:#0369A1;"><strong>應用情境：</strong>{_esc("、".join(mod["application_scenarios"]))}</div>'
                if mod.get("application_scenarios")
                else ""
            )
            sum_html = (
                f'<div style="margin-top:4px; font-size:12.5px; color:#475569;">{_esc(mod["summary"])}</div>'
                if mod.get("summary")
                else ""
            )
            h_cards.append(
                '<div style="padding:9px 12px; margin-bottom:7px; border-radius:8px; border:1px solid #E2E8F0; background:#FFFFFF;">'
                f'<div style="font-weight:700; color:#0F172A;">{idx}. {_esc(mod.get("core_concept"))} '
                f'{_render_item_sources_html(mod.get("sources") or [], str(mod.get("citation_status") or "unverified"))}</div>'
                f"{subs_html}{pr_html}{ap_html}{sum_html}</div>"
            )
        st_parts.append(
            '<div style="font-weight:700; font-size:13px; color:#334155; margin:6px 0 6px 0;">核心知識模組</div>'
            f'{"".join(h_cards)}'
        )
    else:
        seq = st.get("learning_sequence") or []
        if seq:
            seq_rows = "".join(
                f'<li style="margin-bottom:6px;"><strong>{_esc(item.get("topic"))}</strong>：{_esc(item.get("summary"))} '
                f'{_render_item_sources_html(item.get("sources") or [], str(item.get("citation_status") or "unverified"))}</li>'
                for item in seq
            )
            st_parts.append(
                '<div style="font-weight:700; font-size:13px; color:#334155; margin:6px 0 4px 0;">建議學習脈絡</div>'
                f'<ol style="margin:0 0 8px 20px; padding:0;">{seq_rows}</ol>'
            )
    rels = st.get("concept_relationships") or []
    if rels:
        rel_rows = []
        for r in rels:
            fc = str(r.get("from_concept") or "").strip()
            tc = str(r.get("to_concept") or "").strip()
            arrow = f"<strong>{_esc(fc)} → {_esc(tc)}</strong>：" if (fc and tc) else ""
            rel_rows.append(
                f'<li style="margin-bottom:5px;">{arrow}{_esc(r.get("relationship"))} '
                f'{_render_item_sources_html(r.get("sources") or [], str(r.get("citation_status") or "unverified"))}</li>'
            )
        st_parts.append(
            '<div style="font-weight:700; font-size:13px; color:#334155; margin:8px 0 4px 0;">觀念關聯</div>'
            f'<ul style="margin:0 0 0 18px; padding:0;">{"".join(rel_rows)}</ul>'
        )
    if not st_parts:
        st_parts.append('<div style="color:#64748B;">本份教材未額外提供章節結構拆解。</div>')
    blocks.append(_render_section_card(1, "章節學習架構", "主題、知識模組、前置與觀念關聯", "".join(st_parts)))

    # ===== 2. 核心觀念教學 =====
    concepts = rc.get("core_concepts") or []
    if concepts:
        c_rows = []
        for c in concepts:
            extra_bits = []
            if c.get("why_needed"):
                extra_bits.append(f'<div><strong>為什麼需要：</strong>{_esc(c["why_needed"])}</div>')
            if c.get("core_principle"):
                extra_bits.append(f'<div><strong>核心原理：</strong>{_esc(c["core_principle"])}</div>')
            if c.get("applicable_scenarios"):
                extra_bits.append(f'<div><strong>適用情境：</strong>{_esc(c["applicable_scenarios"])}</div>')
            if c.get("problem_solving_cue"):
                extra_bits.append(f'<div><strong>解題判斷：</strong>{_esc(c["problem_solving_cue"])}</div>')
            if c.get("related_concepts"):
                extra_bits.append(f'<div><strong>關聯概念：</strong>{_esc("、".join(c["related_concepts"]))}</div>')
            if c.get("key_understanding") and c["key_understanding"] != c.get("core_principle"):
                extra_bits.append(f'<div><strong>必備理解：</strong>{_esc(c["key_understanding"])}</div>')
            c_rows.append(
                '<div style="padding:10px 12px; margin-bottom:8px; border-radius:8px; '
                'border:1px solid #E2E8F0; background:#F8FAFC;">'
                f'<div style="font-weight:700; color:#0F172A;">{_esc(c.get("term"))}</div>'
                f'<div style="margin-top:3px;"><strong>定義：</strong>{_esc(c.get("definition"))}</div>'
                + (f'<div style="margin-top:4px; font-size:12.5px; color:#334155;">{"".join(extra_bits)}</div>' if extra_bits else "")
                + f'<div style="margin-top:5px;">{_render_item_sources_html(c.get("sources") or [], str(c.get("citation_status") or "unverified"))}</div>'
                "</div>"
            )
        c_body = "".join(c_rows)
    else:
        c_body = '<div style="color:#64748B;">本範圍未擷取出獨立核心觀念條目。</div>'
    blocks.append(_render_section_card(2, "核心觀念整理", "定義、原理、適用情境與解題判斷", c_body))

    # ===== 3. 重要公式與計算（嚴格分流：真正公式 / 符號定義 / 事件定義 / 待確認公式） =====
    formulas = rc.get("important_formulas_and_calculations") or []
    sym_defs = rc.get("symbol_definitions") or []
    evt_defs = rc.get("event_definitions") or []
    inc_fs = rc.get("incomplete_or_unverified_formulas") or []
    f_sections: List[str] = []
    if formulas:
        f_rows = []
        for f in formulas:
            details = []
            if f.get("symbol_notes"):
                details.append(f'<div><strong>符號意義：</strong>{_esc(f["symbol_notes"])}</div>')
            if f.get("conditions"):
                details.append(f'<div><strong>成立條件：</strong>{_esc(f["conditions"])}</div>')
            if f.get("applicability"):
                details.append(f'<div><strong>適用情境：</strong>{_esc(f["applicability"])}</div>')
            if f.get("when_to_use"):
                details.append(f'<div><strong>判斷何時使用：</strong>{_esc(f["when_to_use"])}</div>')
            if f.get("calculation_steps"):
                steps_li = "".join(f"<li>{_esc(s)}</li>" for s in f["calculation_steps"])
                details.append(f'<div><strong>計算步驟：</strong><ol style="margin:2px 0 4px 18px; padding:0;">{steps_li}</ol></div>')
            if f.get("calculation_example"):
                details.append(f'<div><strong>完整範例：</strong>{_esc(f["calculation_example"])}</div>')
            f_rows.append(
                '<div style="padding:10px 12px; margin-bottom:8px; border-radius:8px; '
                'border:1px solid #E2E8F0; background:#FFFFFF;">'
                f'<div style="font-family:Consolas,monospace; font-size:13.5px; font-weight:700; color:#1E40AF; '
                f'background:#EFF6FF; padding:5px 9px; border-radius:6px; display:inline-block;">{_esc(f.get("formula"))}</div>'
                f'<div style="margin-top:6px; font-size:13px; color:#334155;">{"".join(details)}</div>'
                f'<div style="margin-top:5px;">{_render_item_sources_html(f.get("sources") or [], str(f.get("citation_status") or "unverified"))}</div>'
                "</div>"
            )
        f_sections.append("".join(f_rows))
    if sym_defs:
        sd_li = "".join(
            f'<li style="margin-bottom:4px;"><code>{_esc(sd.get("symbol"))}</code>：{_esc(sd.get("meaning"))} '
            f'{_render_item_sources_html(sd.get("sources") or [], str(sd.get("citation_status") or "unverified"))}</li>'
            for sd in sym_defs
        )
        f_sections.append(
            '<div style="margin-top:8px; padding:9px 12px; border-radius:8px; border:1px solid #E2E8F0; background:#F8FAFC;">'
            '<div style="font-weight:700; font-size:13px; color:#334155; margin-bottom:4px;">符號與變數定義</div>'
            f'<ul style="margin:0 0 0 18px; padding:0; font-size:12.5px;">{sd_li}</ul></div>'
        )
    if evt_defs:
        ed_li = "".join(
            f'<li style="margin-bottom:4px;"><code>{_esc(ed.get("symbol"))}</code>：{_esc(ed.get("meaning"))} '
            f'{_render_item_sources_html(ed.get("sources") or [], str(ed.get("citation_status") or "unverified"))}</li>'
            for ed in evt_defs
        )
        f_sections.append(
            '<div style="margin-top:8px; padding:9px 12px; border-radius:8px; border:1px solid #CBD5E1; background:#F8FAFC;">'
            '<div style="font-weight:700; font-size:13px; color:#334155; margin-bottom:4px;">事件定義（非數學公式）</div>'
            f'<ul style="margin:0 0 0 18px; padding:0; font-size:12.5px;">{ed_li}</ul></div>'
        )
    if inc_fs:
        inc_li = "".join(
            f'<li style="margin-bottom:5px;"><span style="background:#FEF3C7; color:#92400E; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:700;">待確認</span> '
            f'<code>{_esc(inc.get("raw_expression"))}</code> — {_esc(inc.get("pending_reason"))} '
            f'{_render_item_sources_html(inc.get("sources") or [], str(inc.get("citation_status") or "unverified"))}</li>'
            for inc in inc_fs
        )
        f_sections.append(
            '<div style="margin-top:8px; padding:9px 12px; border-radius:8px; border:1px solid #FDE68A; background:#FFFBEB;">'
            '<div style="font-weight:700; font-size:13px; color:#92400E; margin-bottom:4px;">不完整或待核對公式（系統不自行補造）</div>'
            f'<ul style="margin:0 0 0 18px; padding:0; font-size:12.5px; color:#78350F;">{inc_li}</ul></div>'
        )
    f_body = "".join(f_sections) if f_sections else '<div style="color:#64748B;">本章節教材未包含明確數學公式或計算推導條目。</div>'
    blocks.append(_render_section_card(3, "重要公式與計算", "公式、成立條件、符號／事件定義與待確認標示", f_body))

    # ===== 4. 概念比較與容易混淆的觀念 =====
    miscs = rc.get("common_misconceptions") or []
    if miscs:
        m_rows = []
        for mc in miscs:
            bits = []
            if mc.get("key_dimension"):
                bits.append(f'<div><strong>核心區分維度：</strong>{_esc(mc["key_dimension"])}</div>')
            if mc.get("definition_a") and mc.get("concept_a"):
                bits.append(f'<div><strong>{_esc(mc["concept_a"])} 定義：</strong>{_esc(mc["definition_a"])}</div>')
            if mc.get("definition_b") and mc.get("concept_b"):
                bits.append(f'<div><strong>{_esc(mc["concept_b"])} 定義：</strong>{_esc(mc["definition_b"])}</div>')
            if mc.get("difference"):
                bits.append(f'<div><strong>核心差異：</strong>{_esc(mc["difference"])}</div>')
            if mc.get("how_to_distinguish"):
                bits.append(f'<div><strong>解題判斷方式：</strong>{_esc(mc["how_to_distinguish"])}</div>')
            if mc.get("formula_difference"):
                bits.append(f'<div><strong>公式差異：</strong><code>{_esc(mc["formula_difference"])}</code></div>')
            if mc.get("concrete_example"):
                bits.append(f'<div><strong>具體對照例題：</strong>{_esc(mc["concrete_example"])}</div>')
            if mc.get("common_error"):
                bits.append(f'<div><strong>常見錯誤：</strong>{_esc(mc["common_error"])}</div>')
            m_rows.append(
                '<div style="padding:10px 12px; margin-bottom:8px; border-radius:8px; '
                'border:1px solid #FDE68A; background:#FFFBEB;">'
                f'<div style="font-weight:700; color:#92400E;">{_esc(mc.get("similar_concepts") or "概念比較")}</div>'
                f'<div style="margin-top:4px; font-size:13px; color:#451A03;">{"".join(bits)}</div>'
                f'<div style="margin-top:5px;">{_render_item_sources_html(mc.get("sources") or [], str(mc.get("citation_status") or "unverified"))}</div>'
                "</div>"
            )
        m_body = "".join(m_rows)
    else:
        m_body = '<div style="color:#64748B;">本範圍教材未提供足夠證據建立具體概念比較（系統不硬湊空泛建議）。</div>'
    blocks.append(_render_section_card(4, "容易混淆的觀念", "具實證依據之概念比較、判斷維度與常見錯誤", m_body, accent="#D97706"))

    # ===== 5. 完整例題解析與應用 =====
    examples = rc.get("examples_and_applications") or []
    if examples:
        ans_badges = {
            "material_original": ("教材原解", "#ECFDF5", "#047857", "#A7F3D0"),
            "ai_derived": ("AI 推導解答（非教材原解）", "#EFF6FF", "#1D4ED8", "#BFDBFE"),
            "unsolved_in_material": ("教材未附解答", "#FEF3C7", "#92400E", "#FDE68A"),
        }
        e_rows = []
        for ex in examples:
            lbl, bg, fg, bd = ans_badges.get(str(ex.get("answer_source") or "material_original"), ans_badges["material_original"])
            badge_html = f'<span style="font-size:11px; font-weight:700; padding:1px 7px; border-radius:999px; background:{bg}; color:{fg}; border:1px solid {bd}; margin-left:6px;">{_esc(lbl)}</span>'
            ex_bits = [f'<div><strong>題目：</strong>{_esc(ex.get("problem_statement") or ex.get("scenario"))}</div>']
            if ex.get("given_conditions"):
                ex_bits.append(f'<div><strong>已知條件：</strong>{_esc(ex["given_conditions"])}</div>')
            if ex.get("question_goal"):
                ex_bits.append(f'<div><strong>題目要求：</strong>{_esc(ex["question_goal"])}</div>')
            if ex.get("solving_concept") or ex.get("connection_to_concept"):
                ex_bits.append(f'<div><strong>解題觀念：</strong>{_esc(ex.get("solving_concept") or ex.get("connection_to_concept"))}</div>')
            if ex.get("why_choose_formula"):
                ex_bits.append(f'<div><strong>為何選用此公式：</strong>{_esc(ex["why_choose_formula"])}</div>')
            if ex.get("solution_steps"):
                st_li = "".join(f"<li>{_esc(s)}</li>" for s in ex["solution_steps"])
                ex_bits.append(f'<div><strong>逐步計算：</strong><ol style="margin:2px 0 4px 18px; padding:0;">{st_li}</ol></div>')
            if ex.get("final_answer"):
                ex_bits.append(f'<div><strong>最終答案：</strong>{_esc(ex["final_answer"])}</div>')
            if ex.get("common_mistakes"):
                ex_bits.append(f'<div style="color:#9A3412;"><strong>常見錯誤：</strong>{_esc(ex["common_mistakes"])}</div>')
            e_rows.append(
                '<div style="padding:10px 12px; margin-bottom:8px; border-radius:8px; '
                'border:1px solid #E2E8F0; background:#F8FAFC;">'
                f'<div style="font-weight:700; color:#0F172A;">{_esc(ex.get("title") or "教材例題")}{badge_html}</div>'
                f'<div style="margin-top:4px; font-size:13px; color:#1E293B;">{"".join(ex_bits)}</div>'
                f'<div style="margin-top:5px;">{_render_item_sources_html(ex.get("sources") or [], str(ex.get("citation_status") or "unverified"))}</div>'
                "</div>"
            )
        e_body = "".join(e_rows)
    else:
        e_body = '<div style="color:#64748B;">本範圍教材未擷取出具體應用範例。</div>'
    blocks.append(_render_section_card(5, "範例與應用", "完整例題解析、計算步驟與解答來源標示", e_body, accent="#0284C7"))

    # ===== 6. 個人弱點加強與逐題錯題深度教學 =====
    pw = rc.get("personal_weakness_focus") or {}
    p_mode = str(pw.get("personalization_mode") or "general_review")
    ld_status = str(pw.get("learning_data_status") or "unattempted")
    stats = pw.get("chapter_stats") or {}
    acc_txt = f"{stats['accuracy_rate']}%" if stats.get("accuracy_rate") is not None else "尚無"
    nr_cnt = int(stats.get("needs_review_count") or 0)
    nr_badge = (
        f' ｜ 待複核：<strong style="color:#B45309;">{nr_cnt} 題</strong>（不納入正確率與錯題）'
        if nr_cnt > 0
        else ""
    )

    pw_parts: List[str] = [
        '<div class="sf-review-weakness-status" '
        f'data-personalization-mode="{_esc(p_mode)}" data-learning-data-status="{_esc(ld_status)}" '
        'style="padding:10px 12px; border-radius:8px; border:1px solid #C7D2FE; background:#EEF2FF; color:#1E1B4B;">'
        f'<div style="font-size:12.5px; margin-bottom:5px;">{_render_personalization_badge_html(p_mode, ld_status)}</div>'
        f'<div style="font-size:13px; line-height:1.55;">{_esc(pw.get("status_notice") or "目前為一般章節複習模式。")}</div>'
        f'<div style="font-size:12px; color:#3730A3; margin-top:6px;">'
        f'有效已批改作答：<strong>{int(stats.get("graded_attempt_count") or 0)}</strong> 題 ｜ '
        f'答對率：<strong>{_esc(acc_txt)}</strong> ｜ '
        f'未解決錯題：<strong>{int(stats.get("wrong_question_count") or 0)}</strong> 題{nr_badge}'
        "</div></div>"
    ]

    # 個人錯題逐題教學卡片
    tutorials = pw.get("wrong_question_tutorials") or []
    if tutorials:
        tut_cards = []
        for idx_t, wt in enumerate(tutorials, start=1):
            t_badge = (
                '<span style="font-size:11px; padding:1px 7px; border-radius:999px; background:#DBEAFE; color:#1E40AF; font-weight:700; margin-left:6px;">雲端 AI 深度輔導</span>'
                if wt.get("tutorial_mode") == "cloud_ai_personalized"
                else '<span style="font-size:11px; padding:1px 7px; border-radius:999px; background:#FEF3C7; color:#92400E; font-weight:700; margin-left:6px;">本地權威紀錄對照</span>'
            )
            opts_html = (
                '<div style="margin-top:3px; font-size:12.5px; color:#475569;">選項：' + _esc(" ｜ ".join(wt["options"])) + "</div>"
                if wt.get("options")
                else ""
            )
            steps_html = ""
            if wt.get("step_by_step_solution"):
                s_li = "".join(f"<li>{_esc(s)}</li>" for s in wt["step_by_step_solution"])
                steps_html = f'<div style="margin-top:6px;"><strong>完整解題步驟：</strong><ol style="margin:3px 0 4px 18px; padding:0;">{s_li}</ol></div>'
            pit_html = ""
            if wt.get("pitfalls_to_avoid"):
                p_li = "".join(f"<li>{_esc(p)}</li>" for p in wt["pitfalls_to_avoid"])
                pit_html = f'<div style="margin-top:6px; color:#9A3412;"><strong>容易再次犯錯的地方：</strong><ul style="margin:3px 0 4px 18px; padding:0;">{p_li}</ul></div>'

            sim_q = wt.get("similar_practice_question") or {}
            if sim_q.get("stem"):
                sim_opts = (
                    f'<div style="margin-top:3px; font-size:12.5px;">{_esc(" ｜ ".join(sim_q["options"]))}</div>'
                    if sim_q.get("options")
                    else ""
                )
                sim_html = (
                    '<div style="margin-top:8px; padding:8px 10px; border-radius:6px; border:1px solid #A7F3D0; background:#ECFDF5; color:#065F46;">'
                    f'<div style="font-weight:700;">相似新練習題（AI 生成）</div>'
                    f'<div style="margin-top:3px;">{_esc(sim_q["stem"])}</div>{sim_opts}'
                    '<details style="margin-top:5px;"><summary style="cursor:pointer; font-weight:600;">查看新練習題答案與解析</summary>'
                    f'<div style="margin-top:4px;"><strong>答案：</strong>{_esc(sim_q.get("answer"))}</div>'
                    f'<div style="margin-top:2px;"><strong>解析：</strong>{_esc(sim_q.get("explanation"))}</div>'
                    "</details></div>"
                )
            else:
                sim_html = (
                    '<div style="margin-top:8px; padding:7px 10px; border-radius:6px; border:1px dashed #CBD5E1; background:#F8FAFC; font-size:12.5px; color:#475569;">'
                    f'<strong>相似新練習題：</strong>{_esc(sim_q.get("explanation") or "請啟用雲端 AI 或使用下方複習練習產生器生成新題。")}</div>'
                )
            src_html = (
                f'<div style="margin-top:6px;">{_render_item_sources_html(wt.get("sources") or [], str(wt.get("citation_status") or "unverified"))}</div>'
                if wt.get("sources")
                else ""
            )
            tut_cards.append(
                '<div class="sf-wrong-tutorial-card" style="margin-top:10px; padding:12px 14px; border-radius:8px; border:1px solid #FCA5A5; background:#FFFFFF;">'
                f'<div style="font-weight:700; color:#991B1B; font-size:14px;">錯題輔導 #{idx_t}：{_esc(wt.get("concept_focus"))}{t_badge}</div>'
                f'<div style="margin-top:6px;"><strong>原始錯題：</strong>{_esc(wt.get("original_question"))}{opts_html}</div>'
                '<div style="margin-top:5px; padding:6px 10px; border-radius:6px; background:#FEF2F2; color:#7F1D1D; font-size:13px;">'
                f'<strong>您的作答：</strong>{_esc(wt.get("user_answer") or "（未記錄）")} ｜ '
                f'<strong>正確答案：</strong>{_esc(wt.get("correct_answer") or "（請參考解析）")}</div>'
                f'<div style="margin-top:6px;"><strong>錯誤原因：</strong>{_esc(wt.get("error_analysis"))}</div>'
                f'<div style="margin-top:6px; white-space:pre-wrap;"><strong>正確觀念：</strong>{_esc(wt.get("correct_concept"))}</div>'
                f"{steps_html}{pit_html}{sim_html}{src_html}</div>"
            )
        pw_parts.append(
            '<div style="font-weight:700; font-size:13.5px; color:#0F172A; margin:12px 0 4px 0;">個人錯題逐題深度輔導</div>'
            + "".join(tut_cards)
        )

    pts = pw.get("priority_topics") or []
    if pts:
        pt_rows = []
        for pt in pts:
            act_html = (
                f'<div style="margin-top:3px; font-size:12.5px; color:#334155;">建議行動：{_esc(pt["suggested_action"])}</div>'
                if pt.get("suggested_action")
                else ""
            )
            src_html = (
                f'<div style="margin-top:4px;">{_render_item_sources_html(pt.get("sources") or [], "cited")}</div>'
                if (pt.get("citation_status") == "cited" and pt.get("sources"))
                else ""
            )
            pt_rows.append(
                '<li style="margin-bottom:7px;">'
                f'<strong>{_esc(pt.get("topic"))}</strong>：{_esc(pt.get("reason"))}'
                f"{act_html}{src_html}</li>"
            )
        pw_parts.append(
            '<div style="font-weight:700; font-size:13px; color:#0F172A; margin:10px 0 4px 0;">優先加強概念</div>'
            f'<ul style="margin:0 0 8px 18px; padding:0;">{"".join(pt_rows)}</ul>'
        )

    dws = pw.get("diagnosis_weaknesses") or []
    if dws:
        dw_rows = []
        for dw in dws:
            acc_d = f"{dw['accuracy_rate']}%" if dw.get("accuracy_rate") is not None else "—"
            err_d = f" · 常見錯因：{dw['primary_error_label']}" if dw.get("primary_error_label") else ""
            dw_rows.append(
                f'<li style="margin-bottom:5px;"><strong>{_esc(dw.get("label"))}</strong> '
                f'<span style="color:#B91C1C; font-size:12px;">[{_esc(dw.get("diagnosis_status"))}]</span> '
                f'（作答 {int(dw.get("attempt_count") or 0)} 題、答錯 {int(dw.get("wrong_count") or 0)} 次、答對率 {_esc(acc_d)}{_esc(err_d)}）'
                f'<div style="font-size:12px; color:#475569;">{_esc(dw.get("diagnosis_reason"))}</div></li>'
            )
        pw_parts.append(
            '<div style="font-weight:700; font-size:13px; color:#0F172A; margin:10px 0 4px 0;">學習診斷弱點明細</div>'
            f'<ul style="margin:0 0 8px 18px; padding:0;">{"".join(dw_rows)}</ul>'
        )

    rws = pw.get("related_wrong_questions") or []
    if rws and not tutorials:
        rw_rows = []
        for w in rws:
            reason_bit = f"（錯因：{_esc(w['mistake_reason'])}）" if w.get("mistake_reason") else ""
            rw_rows.append(
                f'<li style="margin-bottom:5px;">{_esc(w.get("stem_preview"))} '
                f'<span style="color:#64748B; font-size:12px;">[累計答錯 {int(w.get("wrong_count") or 1)} 次 · {_esc(w.get("status"))}]</span>'
                f"{reason_bit}</li>"
            )
        pw_parts.append(
            '<div style="font-weight:700; font-size:13px; color:#0F172A; margin:10px 0 4px 0;">本章節關聯錯題</div>'
            f'<ul style="margin:0 0 0 18px; padding:0;">{"".join(rw_rows)}</ul>'
        )

    blocks.append(_render_section_card(6, "個人弱點加強", "真實錯題逐題輔導、學習診斷與加強建議", "".join(pw_parts), accent="#4338CA"))

    # ===== 教材來源引用總表 =====
    cites = rc.get("source_citations") or []
    unverified_cnt = int(rc.get("unverified_items_count") or 0)
    cite_parts: List[str] = []
    if unverified_cnt > 0:
        cite_parts.append(
            f'<div style="margin-bottom:8px; padding:8px 10px; border-radius:6px; border:1px solid #FDBA74; '
            f'background:#FFEDD5; color:#9A3412; font-size:12.5px;">'
            f"注意：本報告有 <strong>{unverified_cnt}</strong> 項條目無法對應至真實教材頁碼或段落，已明確標示為「來源未確認」。</div>"
        )
    if cites:
        c_items = []
        for idx, s in enumerate(cites, start=1):
            ft = str(s.get("file_type") or "").lower()
            loc = str(s.get("location_label") or "")
            if ft == "docx" and s.get("page") is not None:
                loc = f"段落 #{s.get('section_index') or 1}"
            c_items.append(
                f'<li style="margin-bottom:4px;"><strong>{_esc(s.get("material_title"))}</strong>'
                f'（{_esc(loc)}，教材 ID: <code>{_esc(s.get("material_id"))}</code>）</li>'
            )
        cite_parts.append(f'<ol style="margin:0 0 0 20px; padding:0; font-size:13px;">{"".join(c_items)}</ol>')
    else:
        cite_parts.append('<div style="color:#9A3412; font-size:13px;">本報告目前無已通過教材驗證的來源引用。</div>')

    blocks.append(
        '<section class="sf-review-citations-summary" '
        'style="margin-top:12px; padding:14px 16px; border-radius:10px; border:1px solid #E2E8F0; background:#F8FAFC;">'
        '<div style="font-size:14px; font-weight:700; color:#0F172A; margin-bottom:8px;">教材來源引用總表（已通過原始教材驗證）</div>'
        f'{"".join(cite_parts)}</section>'
    )

    return "".join(blocks)


def _render_ai_unavailable_fallback_html(message: str, fallback_wrongs: List[Dict[str, Any]]) -> str:
    wrong_html = ""
    if fallback_wrongs:
        rows = "".join(
            f'<li style="margin-bottom:4px;">{_esc(w.get("stem_preview"))} '
            f'<span style="color:#64748B; font-size:12px;">（答錯 {int(w.get("wrong_count") or 1)} 次）</span></li>'
            for w in fallback_wrongs[:6]
        )
        wrong_html = (
            '<div style="margin-top:8px; padding-top:8px; border-top:1px solid #FDE68A;">'
            '<div style="font-weight:700; margin-bottom:4px;">建議優先重練本章節既有錯題（可前往「錯題管理」進行重練）：</div>'
            f'<ul style="margin:0 0 0 18px; padding:0;">{rows}</ul></div>'
        )
    else:
        wrong_html = (
            '<div style="margin-top:6px; font-size:12.5px; color:#78350F;">'
            "本章節目前尚無既有錯題，待平台 AI 金鑰啟用後即可產生全新章節練習題。</div>"
        )
    return (
        '<div class="sf-review-practice-unavailable" data-practice-status="ai_unavailable" '
        'style="padding:12px 14px; border-radius:8px; border:1px solid #FCD34D; background:#FFFBEB; '
        'color:#92400E; font-size:13px; line-height:1.55;">'
        f'<div style="font-weight:700;">目前無法由平台 AI 產生新練習題</div>'
        f'<div style="margin-top:4px;">{_esc(message)}</div>'
        f"{wrong_html}</div>"
    )


def _render_practice_question_html(practice_state: Dict[str, Any]) -> str:
    if not practice_state:
        return (
            '<div style="padding:14px; border-radius:8px; border:1px dashed #CBD5E1; background:#F8FAFC; '
            'color:#64748B; font-size:13px;">請先選擇一份章節複習報告，點擊上方「依本章節產生複習練習題」開始練習。</div>'
        )
    if practice_state.get("unavailable_html"):
        return str(practice_state["unavailable_html"])

    questions = practice_state.get("questions") or []
    if not questions:
        return (
            '<div style="padding:14px; border-radius:8px; border:1px dashed #CBD5E1; background:#F8FAFC; '
            'color:#64748B; font-size:13px;">尚未載入複習練習題。可點擊「依本章節產生複習練習題」或於下方選取歷史已關聯題組。</div>'
        )

    idx = max(0, min(int(practice_state.get("current_idx") or 0), len(questions) - 1))
    q = questions[idx]
    qtype = str(q.get("question_type") or "選擇題")
    diff = str(q.get("difficulty") or "")
    concepts = [str(c).strip() for c in (q.get("concepts") or []) if str(c).strip()]
    c_tags = "".join(
        f'<span style="display:inline-block; padding:1px 7px; margin-right:5px; border-radius:999px; '
        f'font-size:11px; color:#4338CA; background:#EEF2FF; border:1px solid #C7D2FE;">{_esc(c)}</span>'
        for c in concepts[:5]
    )

    opts_html = ""
    opts = q.get("options") or []
    if opts:
        li = "".join(f'<li style="margin-bottom:3px;">{_esc(o)}</li>' for o in opts)
        opts_html = f'<ul style="margin:8px 0 0 18px; padding:0; color:#334155;">{li}</ul>'

    cites = q.get("material_citations") or []
    cite_html = ""
    if cites:
        c_bits = []
        for c in cites:
            loc = f"第 {c['page']} 頁" if c.get("page") is not None else (f"段落 #{c['section_index']}" if c.get("section_index") is not None else "教材出處")
            c_bits.append(f"{c.get('material_id', '')} ({loc})")
        cite_html = (
            '<div style="margin-top:8px; font-size:11.5px; color:#64748B;">'
            f'出題依據：{_esc("；".join(c_bits))}</div>'
        )

    return (
        '<div class="sf-review-practice-qcard" '
        f'data-ai-set-id="{_esc(practice_state.get("ai_set_id") or "")}" '
        f'data-ai-question-id="{_esc(q.get("ai_question_id") or "")}" '
        'style="padding:14px 16px; border-radius:10px; border:1px solid #E2E8F0; background:#FFFFFF;">'
        '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; '
        'margin-bottom:8px; padding-bottom:6px; border-bottom:1px solid #F1F5F9;">'
        f'<span style="font-weight:700; font-size:13.5px; color:#0F172A;">第 {idx + 1} / {len(questions)} 題</span>'
        f'<span style="font-size:12px; color:#475569;">題型：<strong>{_esc(qtype)}</strong>'
        + (f' ｜ 難度：<strong>{_esc(diff)}</strong>' if diff else "")
        + "</span></div>"
        f'<div style="margin-bottom:6px;">{c_tags}</div>'
        f'<div style="font-size:14px; color:#0F172A; line-height:1.65; white-space:pre-wrap;">{_esc(q.get("stem"))}</div>'
        f"{opts_html}{cite_html}</div>"
    )


def _render_grading_feedback_html(sub_res: Optional[Dict[str, Any]]) -> str:
    if not sub_res or not isinstance(sub_res, dict):
        return ""

    rec = sub_res.get("record") or {}
    gr_res = sub_res.get("grading_result") or {}
    wrong_q = sub_res.get("wrong_question")
    is_dup = bool(sub_res.get("duplicate_submission", False))

    status = str(rec.get("status") or gr_res.get("status") or "graded").lower()
    is_correct = rec.get("is_correct")
    score = rec.get("score")
    max_score = rec.get("max_score")

    dup_html = (
        '<div style="margin-bottom:6px; font-size:12px; color:#1E40AF;">'
        "偵測到相同提交編號（submission_id），已直接回傳原批改紀錄，未重複寫入。</div>"
        if is_dup
        else ""
    )

    if status == "needs_review" or is_correct is None:
        reason = gr_res.get("needs_review_reason") or gr_res.get("feedback") or "系統無法可靠自動判分，已獨立保存為待複核紀錄。"
        return (
            '<div class="sf-review-grading-card" data-grading-status="needs_review" '
            'style="margin-top:10px; padding:12px 14px; border-radius:8px; border:1px solid #FCD34D; '
            'background:#FFFBEB; color:#92400E; font-size:13px; line-height:1.6;">'
            f"{dup_html}"
            '<div style="font-weight:700;">待複核（needs_review）— 不計入正確率，也不寫入錯題管理</div>'
            f'<div style="margin-top:4px;">{_esc(reason)}</div>'
            "</div>"
        )

    score_str = f"（得分：{score} / {max_score}）" if (score is not None and max_score is not None) else ""
    explanation = str(gr_res.get("feedback") or gr_res.get("explanation") or "").strip()
    correct_ans = str(gr_res.get("correct_answer") or "").strip()
    err_reasons = [str(e).strip() for e in (gr_res.get("error_reasons") or []) if str(e).strip()]
    missing_pts = [str(m).strip() for m in (gr_res.get("missing_key_points") or []) if str(m).strip()]

    if is_correct is True:
        bg, border, fg, head = "#F0FDF4", "#86EFAC", "#166534", f"批改結果：答對 {score_str}"
        sync_html = '<div style="margin-top:6px; font-size:12px; color:#15803D;">已保存至個人練習紀錄並同步至學習診斷。</div>'
    else:
        bg, border, fg, head = "#FEF2F2", "#FECACA", "#991B1B", f"批改結果：答錯 {score_str}"
        sync_html = (
            '<div style="margin-top:6px; font-size:12px; font-weight:600; color:#B91C1C;">'
            "已自動加入「錯題管理」並同步更新「學習診斷」弱點資料。</div>"
            if wrong_q is not None
            else '<div style="margin-top:6px; font-size:12px; color:#991B1B;">已保存至個人練習紀錄。</div>'
        )

    extra_bits: List[str] = []
    if correct_ans and is_correct is False:
        extra_bits.append(f'<div><strong>參考答案：</strong>{_esc(correct_ans)}</div>')
    if explanation:
        extra_bits.append(f'<div><strong>批改解析：</strong>{_esc(explanation)}</div>')
    if err_reasons:
        extra_bits.append(f'<div><strong>錯誤原因：</strong>{_esc("；".join(err_reasons))}</div>')
    if missing_pts:
        extra_bits.append(f'<div><strong>缺漏要點：</strong>{_esc("；".join(missing_pts))}</div>')

    return (
        '<div class="sf-review-grading-card" '
        f'data-grading-status="graded" data-is-correct="{"true" if is_correct else "false"}" '
        f'style="margin-top:10px; padding:12px 14px; border-radius:8px; border:1px solid {border}; '
        f'background:{bg}; color:{fg}; font-size:13px; line-height:1.6;">'
        f"{dup_html}"
        f'<div style="font-weight:700;">{_esc(head)}</div>'
        f'<div style="margin-top:5px;">{"".join(extra_bits)}</div>'
        f"{sync_html}</div>"
    )


class ChapterReviewUIController:
    """個人化章節複習 UI 控制器（100% 委派 ChapterReviewService，嚴格維持範圍隔離）"""

    def __init__(
        self,
        *,
        chapter_review_service: Optional[ChapterReviewService] = None,
        workspace_service: Optional[Any] = None,
        taxonomy_service: Optional[Any] = None,
        ai_practice_repository: Optional[Any] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        owner_user_id: Optional[str] = None,
        ai_session_store: Optional[Any] = None,
        base_data_dir: Optional[str] = None,
    ) -> None:
        self._review_service: Optional[ChapterReviewService] = chapter_review_service
        self.workspace_service = workspace_service
        self.taxonomy_service = taxonomy_service
        self._ai_practice_repo = ai_practice_repository
        self._materials_loader = materials_loader or MaterialService.get_all_materials
        self.ai_session_store = ai_session_store
        self.owner_user_id = str(owner_user_id).strip() or None if owner_user_id else None
        self._base_data_dir: Optional[str] = base_data_dir
        self._scoped_services_lock = threading.RLock()
        self._scoped_review_services: Dict[str, ChapterReviewService] = {}
        self._scoped_service_bundles: Dict[str, Tuple[ChapterReviewService, Any, Any, Any]] = {}

    def resolve_user_services(
        self,
        auth_identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> Tuple[ChapterReviewService, str]:
        """依伺服器端 auth_identity 建立專屬 ChapterReviewService（含專屬 Workspace / Taxonomy / Practice / WrongQuestion / Diagnosis / StudyNote / MKP）與 owner_user_id。

        嚴格隔離原則：
        - 絕不修改共享單例 self._review_service / self.workspace_service / self.taxonomy_service / self.owner_user_id。
        - 每個使用者或訪客擁有完全獨立的目錄與服務實例，絕不讀取全域 data/local/。
        - 自動清理磁碟上已不存在之舊訪客目錄快取。
        """
        from src.data.user_storage_context import UserStorageContext, build_user_practice_stack
        from src.data.chapter_review_repository import JsonChapterReviewRepository
        from src.data.study_note_repository import JsonStudyNoteRepository
        from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
        from src.data.material_knowledge_service import MaterialKnowledgeService
        from src.data.study_note_service import StudyNoteService

        eff_base = base_data_dir if base_data_dir is not None else self._base_data_dir
        ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=eff_base)
        cr_dir = ctx.get_path("chapter_reviews", ensure_dir=True)
        notes_dir = ctx.get_path("study_notes", ensure_dir=True)
        mkp_dir = ctx.get_path("knowledge_packs", ensure_dir=True)

        with self._scoped_services_lock:
            stale_keys = [k for k in self._scoped_service_bundles if not os.path.isdir(k)]
            for k in stale_keys:
                self._scoped_service_bundles.pop(k, None)
                self._scoped_review_services.pop(k, None)

            bundle = self._scoped_service_bundles.get(ctx.root_dir)
            if bundle is None or not os.path.isdir(cr_dir):
                os.makedirs(cr_dir, exist_ok=True)
                os.makedirs(notes_dir, exist_ok=True)
                os.makedirs(mkp_dir, exist_ok=True)
                stack = build_user_practice_stack(auth_identity, base_data_dir=eff_base)
                if stack is None:
                    raise ValueError("缺少或無效的身分狀態，無法建立章節複習專屬服務")
                user_ws_svc = stack["workspace_service"]
                user_tax_svc = stack["taxonomy_service"]
                user_ai_repo = stack["ai_practice_repository"]
                mkp_svc = MaterialKnowledgeService(
                    repository=JsonMaterialKnowledgeRepository(storage_dir=mkp_dir),
                    workspace_service=user_ws_svc,
                )
                note_svc = StudyNoteService(
                    repository=JsonStudyNoteRepository(storage_dir=notes_dir),
                    workspace_service=user_ws_svc,
                    taxonomy_service=user_tax_svc,
                    knowledge_service=mkp_svc,
                    materials_loader=self._materials_loader,
                )
                svc = ChapterReviewService(
                    repository=JsonChapterReviewRepository(storage_dir=cr_dir),
                    workspace_service=user_ws_svc,
                    taxonomy_service=user_tax_svc,
                    knowledge_service=mkp_svc,
                    study_note_service=note_svc,
                    wrong_question_service=stack["wrong_service"],
                    practice_service=stack["practice_service"],
                    diagnosis_service=stack["diagnosis_service"],
                    ai_question_generator_service=stack["ai_generator_service"],
                    teacher_style_service=stack["teacher_style_service"],
                    materials_loader=self._materials_loader,
                )
                bundle = (svc, user_ws_svc, user_tax_svc, user_ai_repo)
                self._scoped_service_bundles[ctx.root_dir] = bundle
                self._scoped_review_services[ctx.root_dir] = svc
            svc = bundle[0]
        return svc, ctx.effective_owner_id

    def bind_for_identity(
        self,
        auth_identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> "ChapterReviewUIController":
        """建立單次請求專屬的 Controller 複本（絕不覆寫共享單例狀態，避免多使用者／多訪客併發污染）。"""
        from src.data.user_storage_context import UserStorageContext

        eff_base = base_data_dir if base_data_dir is not None else self._base_data_dir
        svc, oid = self.resolve_user_services(auth_identity, base_data_dir=eff_base)
        ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=eff_base)
        with self._scoped_services_lock:
            bundle = self._scoped_service_bundles[ctx.root_dir]
        _, user_ws_svc, user_tax_svc, user_ai_repo = bundle
        return ChapterReviewUIController(
            chapter_review_service=svc,
            workspace_service=user_ws_svc,
            taxonomy_service=user_tax_svc,
            ai_practice_repository=user_ai_repo,
            materials_loader=self._materials_loader,
            owner_user_id=oid,
            ai_session_store=self.ai_session_store,
            base_data_dir=eff_base,
        )

    def build_empty_panel_view(self, *, notice_html: str = "") -> Dict[str, Any]:
        """建立不存取任何磁碟或全域服務的安全空白面板視圖（供建構期與身分未就緒／無效時使用）。"""
        empty_form = {
            "scope_choices": [("全域教材與紀錄（不限定資料夾）", SCOPE_GLOBAL_VAL)],
            "scope_value": SCOPE_GLOBAL_VAL,
            "subject_choices": [],
            "subject_value": None,
            "resolved_subject_id": None,
            "taxonomy_depth": "simple",
            "depth_hint_html": (
                '<div style="font-size:12px; color:#64748B; padding:6px 10px; background:#F8FAFC; '
                'border:1px solid #E2E8F0; border-radius:6px;">目前範圍尚無可用科目或教材，請先於「教材管理」上傳教材或切換學習資料夾。</div>'
            ),
            "material_choices": [],
            "chapter_choices": [("不限定章節（依所選教材整理）", CHAPTER_NONE_VAL)],
            "show_chapter_selector": False,
        }
        empty_practice = self._build_practice_widget_bundle(
            _empty_practice_state(None),
            linked_choices=[],
        )
        return {
            "form": empty_form,
            "clear_material_selection": True,
            "filter_subject_choices": [("全部科目", SUBJECT_ALL_FILTER_VAL)],
            "filter_subject_value": SUBJECT_ALL_FILTER_VAL,
            "review_list_choices": [],
            "selected_review_id": None,
            "list_summary_html": '<div style="font-size:12px; color:#64748B;">目前範圍尚無歷史章節複習紀錄。</div>',
            "notice_html": notice_html,
            "header_html": _render_review_header_html(None),
            "sections_html": _render_six_sections_html(None),
            "has_active_review": False,
            "practice_view": empty_practice,
        }

    def _resolve_ai_params(self, ai_session_id: Optional[str] = None) -> Dict[str, Any]:
        if self.ai_session_store is not None:
            return self.ai_session_store.resolve_call_params(ai_session_id)
        return {"ai_source": "platform", "provider": None, "model": None, "personal_key": None}

    def render_shared_ai_banner_html(self, ai_session_id: Optional[str] = None) -> str:
        if self.ai_session_store is not None:
            return self.ai_session_store.render_compact_status_html(
                ai_session_id, feature_label="個人化章節複習"
            )
        return ""

    @property
    def review_service(self) -> ChapterReviewService:
        if self._review_service is None:
            self._review_service = ChapterReviewService(
                workspace_service=self.workspace_service,
                taxonomy_service=self.taxonomy_service,
                materials_loader=self._materials_loader,
            )
        return self._review_service

    def _has_initialized_review_store(self) -> bool:
        return self._review_service is not None or os.path.isdir(CHAPTER_REVIEWS_DIR)

    def _get_ai_practice_repo(self) -> Optional[Any]:
        if self._ai_practice_repo is not None:
            return self._ai_practice_repo
        ps = getattr(self.review_service, "_practice_service", None)
        if ps is not None and hasattr(ps, "_get_ai_practice_repository"):
            return ps._get_ai_practice_repository()
        gen = getattr(self.review_service, "_ai_question_generator_service", None)
        if gen is not None and hasattr(gen, "_repository"):
            return gen._repository
        return None

    @staticmethod
    def _parse_ws(scope_value: Optional[str]) -> Optional[str]:
        clean = str(scope_value or "").strip()
        if not clean or clean == SCOPE_GLOBAL_VAL:
            return None
        return clean

    # ==================== 範圍、科目、章節與教材選項 ====================

    def get_workspace_choices(self) -> List[Tuple[str, str]]:
        choices: List[Tuple[str, str]] = [("全域教材與紀錄（不限定資料夾）", SCOPE_GLOBAL_VAL)]
        if self.workspace_service is None:
            return choices
        try:
            items = self.workspace_service.list_workspaces(include_archived=False, include_deleted=False)
        except Exception:
            items = []
        for ws in items:
            wid = str(ws.get("workspace_id") or "").strip()
            name = str(ws.get("name") or "").strip()
            if not wid or not name:
                continue
            ws_owner = str(ws.get("owner_user_id") or "").strip() or None
            if ws_owner is not None and ws_owner != self.owner_user_id:
                continue
            choices.append((f"學習資料夾：{name}", wid))
        return choices

    def _get_allowed_materials_in_scope(self, scope_value: Optional[str]) -> List[Dict[str, Any]]:
        ws_id = self._parse_ws(scope_value)
        all_mats = self._materials_loader() or []
        if ws_id is None:
            return list(all_mats)
        if self.workspace_service is None:
            return []
        try:
            if not self.workspace_service.is_active_workspace(ws_id):
                return []
            allowed_ids = self.workspace_service.resolve_allowed_material_ids(ws_id)
        except Exception:
            return []
        normalized = MaterialScopeResolver.normalize_allowed_material_ids(allowed_ids)
        if not normalized:
            return []
        scope = MaterialScopeResolver.resolve_scope(
            all_mats,
            workspace_id=ws_id,
            allowed_material_ids=normalized,
            taxonomy_service=self.taxonomy_service,
        )
        return list(scope.get("materials") or [])

    def get_subject_choices(self, scope_value: Optional[str]) -> List[Tuple[str, str]]:
        ws_id = self._parse_ws(scope_value)
        seen_names: List[str] = []
        seen_low = set()

        if self.taxonomy_service is not None:
            try:
                subjects = self.taxonomy_service.list_subjects(
                    workspace_id=ws_id,
                    global_only=(ws_id is None),
                    owner_user_id=self.owner_user_id,
                )
            except Exception:
                subjects = []
            for s in subjects:
                name = str(s.get("name") or "").strip()
                if name and name.lower() not in seen_low:
                    seen_low.add(name.lower())
                    seen_names.append(name)

        for m in self._get_allowed_materials_in_scope(scope_value):
            m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
            name = str(m_tax.get("subject_name") or m.get("subject") or "").strip()
            if name and name.lower() not in seen_low:
                seen_low.add(name.lower())
                seen_names.append(name)

        seen_names.sort()
        return [(s, s) for s in seen_names]

    def get_generation_form_options(
        self,
        scope_value: Optional[str],
        selected_subject: Optional[str] = None,
    ) -> Dict[str, Any]:
        """依目前 Workspace、科目與 Taxonomy 深度組裝章節與教材選單（嚴格跨範圍隔離）"""
        ws_choices = self.get_workspace_choices()
        valid_ws = {v for _, v in ws_choices}
        eff_scope = scope_value if scope_value in valid_ws else SCOPE_GLOBAL_VAL
        ws_id = self._parse_ws(eff_scope)

        subj_choices = self.get_subject_choices(eff_scope)
        valid_subjs = {v for _, v in subj_choices}
        eff_subj = (
            selected_subject
            if (selected_subject and selected_subject in valid_subjs)
            else (subj_choices[0][1] if subj_choices else None)
        )

        scoped_mats = self._get_allowed_materials_in_scope(eff_scope)
        resolved_sid: Optional[str] = None
        taxonomy_depth = "simple"
        chapter_choices: List[Tuple[str, str]] = [("不限定章節（依所選教材整理）", CHAPTER_NONE_VAL)]
        show_chapter_selector = False

        if eff_subj and self.taxonomy_service is not None:
            try:
                resolver = TaxonomyResolver(self.taxonomy_service)
                s_res = resolver.resolve_subject(eff_subj, workspace_id=ws_id)
                if s_res.get("matched"):
                    resolved_sid = s_res.get("subject_id")
                    taxonomy_depth = str(s_res.get("taxonomy_depth") or "simple")
            except Exception:
                resolved_sid = None
                taxonomy_depth = "simple"

        mat_choices: List[Tuple[str, str]] = []
        if eff_subj:
            for m in scoped_mats:
                m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
                m_sid = m_tax.get("subject_id")
                m_subj = str(m_tax.get("subject_name") or m.get("subject") or "").strip()
                if not MappingService.is_subject_compatible(
                    eff_subj,
                    m_subj,
                    exam_subject_id=resolved_sid,
                    material_subject_id=m_sid,
                    workspace_id=ws_id,
                    taxonomy_service=self.taxonomy_service,
                ):
                    continue
                mid = str(m.get("material_id") or "").strip()
                if not mid:
                    continue
                mtitle = str(m.get("title") or m.get("original_filename") or "未命名教材").strip()
                ft = str(m.get("file_type") or "").upper()
                ch_tag = str(m_tax.get("chapter_name") or m.get("chapter") or "").strip()
                extra = f" · {ch_tag}" if ch_tag else ""
                mat_choices.append((f"{mtitle} ({ft}{extra})", mid))

        # simple 模式絕不強制或顯示章節下拉；chapter / full 動態列出該科目正式章節
        if taxonomy_depth in ("chapter", "full") and resolved_sid and self.taxonomy_service is not None:
            try:
                chapters = self.taxonomy_service.list_chapters(resolved_sid)
            except Exception:
                chapters = []
            for ch in chapters:
                cid = str(ch.get("chapter_id") or "").strip()
                cname = str(ch.get("name") or "").strip()
                if cid and cname:
                    chapter_choices.append((cname, cid))
            show_chapter_selector = len(chapter_choices) > 1

        if not eff_subj:
            depth_hint_html = (
                '<div style="font-size:12px; color:#64748B; padding:6px 10px; background:#F8FAFC; '
                'border:1px solid #E2E8F0; border-radius:6px;">目前範圍尚無可用科目或教材，請先於「教材管理」上傳教材或切換學習資料夾。</div>'
            )
        elif taxonomy_depth == "simple":
            depth_hint_html = (
                '<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; color:#475569; '
                'padding:6px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">'
                f'{format_depth_badge_html("simple")}'
                "<span>簡易模式無需建立或選擇章節，直接勾選教材即可產生章節複習。</span></div>"
            )
        elif show_chapter_selector:
            depth_hint_html = (
                '<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; color:#475569; '
                'padding:6px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">'
                f'{format_depth_badge_html(taxonomy_depth)}'
                "<span>可選擇正式章節進行個人化弱點複習，或維持不限定章節直接複習所選教材。</span></div>"
            )
        else:
            depth_hint_html = (
                '<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; color:#475569; '
                'padding:6px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">'
                f'{format_depth_badge_html(taxonomy_depth)}'
                "<span>此科目尚未建立正式章節，仍可直接勾選教材或選填章節主題名稱。</span></div>"
            )

        return {
            "scope_choices": ws_choices,
            "scope_value": eff_scope,
            "subject_choices": subj_choices,
            "subject_value": eff_subj,
            "resolved_subject_id": resolved_sid,
            "taxonomy_depth": taxonomy_depth,
            "depth_hint_html": depth_hint_html,
            "material_choices": mat_choices,
            "chapter_choices": chapter_choices,
            "show_chapter_selector": show_chapter_selector,
        }

    # ==================== 歷史清單與報告視圖組裝 ====================

    @staticmethod
    def _format_review_list_choices(entries: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
        choices: List[Tuple[str, str]] = []
        for e in entries:
            rid = str(e.get("review_id") or "").strip()
            if not rid:
                continue
            p_short = "個人化" if e.get("personalization_mode") == "personalized" else "一般"
            g_short = {
                "cloud_ai": "雲端AI",
                "cloud_ai_partial": "部分完成",
                "local_rule_fallback": "本地規則",
            }.get(str(e.get("generation_mode") or ""), "本地規則")
            subj = str(e.get("subject_name") or "未分類")
            chap = f"·{e['chapter_name']}" if e.get("chapter_name") else ""
            title = str(e.get("title") or "未命名章節複習")
            ts = _fmt_time(e.get("updated_at"))
            choices.append((f"[{p_short}｜{g_short}] {title}（{subj}{chap} · {ts}）", rid))
        return choices

    @staticmethod
    def _format_linked_sets_choices(bundle: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
        if not bundle or not isinstance(bundle.get("linked_practice_sets"), list):
            return []
        choices: List[Tuple[str, str]] = []
        for idx, item in enumerate(reversed(bundle["linked_practice_sets"]), start=1):
            sid = str(item.get("ai_set_id") or "").strip()
            if not sid:
                continue
            cnt = int(item.get("question_count") or 0)
            diff = str(item.get("difficulty") or "")
            ts = _fmt_time(item.get("created_at"))
            choices.append((f"練習題組 #{idx}（{cnt} 題 · {diff} · {ts}）", sid))
        return choices

    def _build_practice_widget_bundle(
        self,
        practice_state: Dict[str, Any],
        *,
        linked_choices: List[Tuple[str, str]],
        notice_html: str = "",
    ) -> Dict[str, Any]:
        """將目前 practice_state 轉為前端各互動元件的顯示資料"""
        questions = practice_state.get("questions") or []
        has_qs = len(questions) > 0
        idx = max(0, min(int(practice_state.get("current_idx") or 0), len(questions) - 1)) if has_qs else 0
        cur_q = questions[idx] if has_qs else None
        qtype = str(cur_q.get("question_type") or "") if cur_q else ""
        qid = str(cur_q.get("ai_question_id") or "") if cur_q else ""
        saved_ans = str((practice_state.get("answers_by_qid") or {}).get(qid) or "") if qid else ""
        saved_res = (practice_state.get("results_by_qid") or {}).get(qid) if qid else None

        mcq_visible = has_qs and qtype == "選擇題"
        tf_visible = has_qs and qtype == "是非題"
        text_visible = has_qs and qtype not in ("選擇題", "是非題")

        mcq_choices: List[str] = list(cur_q.get("options") or []) if mcq_visible and cur_q else []
        mcq_val = saved_ans if (mcq_visible and saved_ans in mcq_choices) else None
        tf_choices = ["True (正確 / 是)", "False (錯誤 / 否)"]
        tf_val = saved_ans if (tf_visible and saved_ans in tf_choices) else None
        text_val = saved_ans if text_visible else ""

        return {
            "practice_state": practice_state,
            "linked_sets_choices": linked_choices,
            "linked_sets_value": practice_state.get("ai_set_id") if practice_state.get("ai_set_id") in {v for _, v in linked_choices} else (linked_choices[0][1] if linked_choices else None),
            "practice_notice_html": notice_html,
            "practice_question_html": _render_practice_question_html(practice_state),
            "practice_controls_visible": has_qs,
            "mcq_visible": mcq_visible,
            "mcq_choices": mcq_choices,
            "mcq_value": mcq_val,
            "tf_visible": tf_visible,
            "tf_choices": tf_choices,
            "tf_value": tf_val,
            "text_visible": text_visible,
            "text_value": text_val,
            "prev_interactive": has_qs and idx > 0,
            "next_interactive": has_qs and idx < (len(questions) - 1),
            "submit_interactive": has_qs,
            "grading_feedback_html": _render_grading_feedback_html(saved_res),
        }

    def build_panel_view(
        self,
        *,
        scope_value: Optional[str] = SCOPE_GLOBAL_VAL,
        gen_subject: Optional[str] = None,
        filter_subject: Optional[str] = SUBJECT_ALL_FILTER_VAL,
        selected_review_id: Optional[str] = None,
        notice_html: str = "",
        practice_state: Optional[Dict[str, Any]] = None,
        reset_practice: bool = False,
        clear_material_selection: bool = False,
    ) -> Dict[str, Any]:
        """一次建構章節複習主面板完整狀態（表單、歷史列表、六大區塊報告、頁內練習狀態）"""
        form = self.get_generation_form_options(scope_value, gen_subject)
        eff_scope = form["scope_value"]
        ws_id = self._parse_ws(eff_scope)

        filter_subj_choices: List[Tuple[str, str]] = [("全部科目", SUBJECT_ALL_FILTER_VAL)] + list(form["subject_choices"])
        valid_filter_subjs = {v for _, v in filter_subj_choices}
        eff_filter_subj = filter_subject if filter_subject in valid_filter_subjs else SUBJECT_ALL_FILTER_VAL

        entries = (
            self.review_service.list_reviews(
                workspace_id=ws_id,
                global_only=(ws_id is None),
                owner_user_id=self.owner_user_id,
                subject_name=None if eff_filter_subj == SUBJECT_ALL_FILTER_VAL else eff_filter_subj,
                include_deleted=False,
            )
            if self._has_initialized_review_store()
            else []
        )
        list_choices = self._format_review_list_choices(entries)
        valid_rids = {v for _, v in list_choices}
        eff_rid = (
            selected_review_id
            if (selected_review_id and selected_review_id in valid_rids)
            else (list_choices[0][1] if list_choices else None)
        )

        active_bundle: Optional[Dict[str, Any]] = None
        if eff_rid:
            try:
                active_bundle = self.review_service.get_review(
                    eff_rid,
                    workspace_id=ws_id,
                    owner_user_id=self.owner_user_id,
                    enforce_scope=True,
                )
            except ChapterReviewNotFoundError:
                active_bundle = None
                eff_rid = None

        linked_choices = self._format_linked_sets_choices(active_bundle)
        if reset_practice or practice_state is None or practice_state.get("review_id") != eff_rid:
            eff_practice = _empty_practice_state(eff_rid)
        else:
            eff_practice = copy.deepcopy(practice_state)

        practice_view = self._build_practice_widget_bundle(
            eff_practice,
            linked_choices=linked_choices,
        )

        list_summary_html = (
            f'<div style="font-size:12px; color:#64748B;">目前範圍共有 <strong>{len(entries)}</strong> 份已保存之章節複習報告</div>'
            if entries
            else '<div style="font-size:12px; color:#64748B;">目前範圍尚無歷史章節複習紀錄。</div>'
        )

        return {
            "form": form,
            "clear_material_selection": clear_material_selection,
            "filter_subject_choices": filter_subj_choices,
            "filter_subject_value": eff_filter_subj,
            "review_list_choices": list_choices,
            "selected_review_id": eff_rid,
            "list_summary_html": list_summary_html,
            "notice_html": notice_html,
            "header_html": _render_review_header_html(active_bundle),
            "sections_html": _render_six_sections_html(active_bundle),
            "has_active_review": active_bundle is not None,
            "practice_view": practice_view,
        }

    # ==================== 事件處理：範圍、生成、切換與兩步刪除 ====================

    def handle_scope_change(self, scope_value: Optional[str]) -> Dict[str, Any]:
        """切換 Workspace 時清空不再適用的科目、教材、歷史選取與練習題狀態（防止跨範圍殘留）"""
        return self.build_panel_view(
            scope_value=scope_value,
            gen_subject=None,
            filter_subject=SUBJECT_ALL_FILTER_VAL,
            selected_review_id=None,
            notice_html="",
            reset_practice=True,
            clear_material_selection=True,
        )

    def handle_subject_change(
        self,
        *,
        scope_value: Optional[str],
        gen_subject: Optional[str],
        filter_subject: Optional[str],
        selected_review_id: Optional[str],
        practice_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.build_panel_view(
            scope_value=scope_value,
            gen_subject=gen_subject,
            filter_subject=filter_subject,
            selected_review_id=selected_review_id,
            practice_state=practice_state,
            clear_material_selection=True,
        )

    def handle_generate_review(
        self,
        *,
        scope_value: Optional[str],
        gen_subject: Optional[str],
        chapter_id_val: Optional[str],
        custom_chapter_name: str = "",
        selected_material_ids: Optional[List[str]] = None,
        page_start: Optional[Any] = None,
        page_end: Optional[Any] = None,
        custom_title: str = "",
        include_saved_notes: bool = True,
        filter_subject: Optional[str] = SUBJECT_ALL_FILTER_VAL,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """呼叫既有 ChapterReviewService.generate_chapter_review() 產生並保存章節複習"""
        form = self.get_generation_form_options(scope_value, gen_subject)
        eff_scope = form["scope_value"]
        ws_id = self._parse_ws(eff_scope)
        eff_subj = form["subject_value"] or ""

        mids = [str(m).strip() for m in (selected_material_ids or []) if str(m).strip()]
        if not mids:
            return self.build_panel_view(
                scope_value=eff_scope,
                gen_subject=eff_subj,
                filter_subject=filter_subject,
                notice_html=_render_notice_html("請先至少勾選一份教材再產生章節複習。", "warning"),
                reset_practice=False,
            )

        # 僅在 chapter/full 且選擇了有效章節時傳入 chapter_id；simple 模式不強制章節
        cid: Optional[str] = None
        if form["taxonomy_depth"] in ("chapter", "full") and chapter_id_val and chapter_id_val != CHAPTER_NONE_VAL:
            cid = str(chapter_id_val).strip()

        parsed_range: Optional[Tuple[int, int]] = None
        ps_raw = str(page_start or "").strip()
        pe_raw = str(page_end or "").strip()
        if ps_raw or pe_raw:
            try:
                ps_i = int(ps_raw) if ps_raw else int(pe_raw)
                pe_i = int(pe_raw) if pe_raw else int(ps_raw)
                if ps_i < 1 or pe_i < 1 or ps_i > pe_i:
                    raise ValueError("起始頁碼必須小於等於結束頁碼，且皆大於 0")
                parsed_range = (ps_i, pe_i)
            except ValueError as exc:
                return self.build_panel_view(
                    scope_value=eff_scope,
                    gen_subject=eff_subj,
                    filter_subject=filter_subject,
                    notice_html=_render_notice_html(f"PDF 頁碼範圍格式有誤：{exc}", "error"),
                )

        ai_params = self._resolve_ai_params(ai_session_id)
        try:
            bundle = self.review_service.generate_chapter_review(
                workspace_id=ws_id,
                owner_user_id=self.owner_user_id,
                subject=eff_subj,
                subject_id=form["resolved_subject_id"],
                chapter_id=cid,
                chapter_name=str(custom_chapter_name or "").strip(),
                material_ids=mids,
                page_range=parsed_range,
                title=str(custom_title or "").strip(),
                include_saved_notes=bool(include_saved_notes),
                ai_source=ai_params["ai_source"],
                provider=ai_params["provider"],
                model=ai_params["model"],
                personal_key=ai_params["personal_key"],
            )
        except (ChapterReviewValidationError, ChapterReviewServiceError, ValueError) as exc:
            return self.build_panel_view(
                scope_value=eff_scope,
                gen_subject=eff_subj,
                filter_subject=filter_subject,
                notice_html=_render_notice_html(_sanitize_ui_error(exc), "error"),
            )

        new_rid = bundle["review"]["review_id"]
        gen_mode = bundle["review"].get("generation_mode")
        level = "success" if gen_mode == "cloud_ai" else "warning"
        msg = (
            f"已成功產生並保存章節複習「{bundle['review']['title']}」。"
            if gen_mode == "cloud_ai"
            else f"已保存章節複習「{bundle['review']['title']}」（模式：{gen_mode}，請留意上方狀態說明）。"
        )
        return self.build_panel_view(
            scope_value=eff_scope,
            gen_subject=eff_subj,
            filter_subject=SUBJECT_ALL_FILTER_VAL,
            selected_review_id=new_rid,
            notice_html=_render_notice_html(msg, level),
            reset_practice=True,
        )

    def handle_select_review(
        self,
        *,
        scope_value: Optional[str],
        gen_subject: Optional[str],
        filter_subject: Optional[str],
        selected_review_id: Optional[str],
    ) -> Dict[str, Any]:
        """切換歷史複習紀錄時，同步重置頁內練習狀態並載入該紀錄之關聯練習題組選單"""
        return self.build_panel_view(
            scope_value=scope_value,
            gen_subject=gen_subject,
            filter_subject=filter_subject,
            selected_review_id=selected_review_id,
            reset_practice=True,
        )

    def handle_request_delete(
        self,
        *,
        scope_value: Optional[str],
        review_id: Optional[str],
    ) -> Dict[str, Any]:
        rid = str(review_id or "").strip()
        if not rid:
            return {
                "ok": False,
                "pending_delete_id": None,
                "confirm_html": "",
                "notice_html": _render_notice_html("目前沒有可刪除的章節複習紀錄。", "warning"),
            }
        ws_id = self._parse_ws(scope_value)
        try:
            bundle = self.review_service.get_review(
                rid, workspace_id=ws_id, owner_user_id=self.owner_user_id, enforce_scope=True
            )
        except ChapterReviewNotFoundError as exc:
            return {
                "ok": False,
                "pending_delete_id": None,
                "confirm_html": "",
                "notice_html": _render_notice_html(_sanitize_ui_error(exc), "error"),
            }
        title = bundle["review"].get("title") or "未命名章節複習"
        return {
            "ok": True,
            "pending_delete_id": rid,
            "confirm_html": (
                '<div style="padding:10px 12px; border-radius:8px; border:1px solid #FECACA; '
                'background:#FEF2F2; color:#991B1B; font-size:13px;">'
                f"確認要軟刪除章節複習「<strong>{_esc(title)}</strong>」嗎？"
                "（此操作不會刪除原始教材、既有重點筆記、錯題或練習紀錄。）</div>"
            ),
            "notice_html": "",
        }

    def handle_confirm_delete(
        self,
        *,
        scope_value: Optional[str],
        gen_subject: Optional[str],
        filter_subject: Optional[str],
        pending_delete_id: Optional[str],
    ) -> Dict[str, Any]:
        rid = str(pending_delete_id or "").strip()
        if not rid:
            return self.build_panel_view(
                scope_value=scope_value,
                gen_subject=gen_subject,
                filter_subject=filter_subject,
                notice_html=_render_notice_html("找不到待確認刪除的章節複習紀錄。", "warning"),
            )
        ws_id = self._parse_ws(scope_value)
        try:
            self.review_service.delete_review(
                rid, workspace_id=ws_id, owner_user_id=self.owner_user_id
            )
        except ChapterReviewServiceError as exc:
            return self.build_panel_view(
                scope_value=scope_value,
                gen_subject=gen_subject,
                filter_subject=filter_subject,
                notice_html=_render_notice_html(_sanitize_ui_error(exc), "error"),
            )
        return self.build_panel_view(
            scope_value=scope_value,
            gen_subject=gen_subject,
            filter_subject=filter_subject,
            selected_review_id=None,
            notice_html=_render_notice_html("已軟刪除該章節複習紀錄（原始教材、既有筆記、錯題與練習紀錄均完整保留）。", "info"),
            reset_practice=True,
        )

    # ==================== 頁內複習練習：生成、載入、切題與批改 ====================

    def handle_generate_practice(
        self,
        *,
        scope_value: Optional[str],
        review_id: Optional[str],
        count: int = 3,
        difficulty: str = "auto",
        question_types: Optional[List[str]] = None,
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """直接呼叫 ChapterReviewService.generate_review_practice() 產生章節複習練習題"""
        rid = str(review_id or "").strip()
        ws_id = self._parse_ws(scope_value)
        if not rid:
            st = _empty_practice_state(None)
            return self._build_practice_widget_bundle(
                st,
                linked_choices=[],
                notice_html=_render_notice_html("請先選擇或產生一份章節複習報告，再建立練習題。", "warning"),
            )

        clean_qtypes = [q for q in (question_types or []) if q in VALID_AI_QUESTION_TYPES]
        eff_count = max(1, min(int(count or 3), 10))
        eff_diff = str(difficulty or "auto").strip() or "auto"
        if eff_diff != "auto" and eff_diff not in VALID_AI_DIFFICULTIES:
            eff_diff = "auto"

        ai_params = self._resolve_ai_params(ai_session_id)
        try:
            res = self.review_service.generate_review_practice(
                rid,
                workspace_id=ws_id,
                owner_user_id=self.owner_user_id,
                count=eff_count,
                difficulty=eff_diff,
                question_types=clean_qtypes if clean_qtypes else None,
                ai_source=ai_params["ai_source"],
                provider=ai_params["provider"],
                model=ai_params["model"],
                personal_key=ai_params["personal_key"],
            )
            fresh_bundle = self.review_service.get_review(
                rid, workspace_id=ws_id, owner_user_id=self.owner_user_id, enforce_scope=True
            )
        except (ChapterReviewServiceError, ValueError, Exception) as exc:
            st = _empty_practice_state(rid)
            return self._build_practice_widget_bundle(
                st,
                linked_choices=[],
                notice_html=_render_notice_html(_sanitize_ui_error(exc), "error"),
            )

        linked_choices = self._format_linked_sets_choices(fresh_bundle)
        status = str(res.get("status") or "")
        ai_set_id = res.get("ai_set_id")
        questions = list(res.get("questions") or [])

        if status in ("success", "partial_success", "completed", "partial") and ai_set_id and questions:
            tokens = {
                str(q.get("ai_question_id")): f"sub-{ai_set_id[:8]}-{idx}-{uuid.uuid4().hex[:8]}"
                for idx, q in enumerate(questions, start=1)
                if q.get("ai_question_id")
            }
            st = _empty_practice_state(rid)
            st.update({
                "ai_set_id": ai_set_id,
                "questions": questions,
                "current_idx": 0,
                "submission_tokens": tokens,
                "set_meta": res.get("set_meta"),
                "focus_concepts": list(res.get("focus_concepts") or []),
            })
            lvl = "success" if status in ("success", "completed") else "warning"
            msg = res.get("message") or f"已產生 {len(questions)} 題章節複習練習題。"
            return self._build_practice_widget_bundle(
                st,
                linked_choices=linked_choices,
                notice_html=_render_notice_html(msg, lvl),
            )

        # ai_unavailable / missing_material_basis / generation_failed -> 誠實提示，絕不偽造題目
        st = _empty_practice_state(rid)
        st["unavailable_html"] = _render_ai_unavailable_fallback_html(
            str(res.get("message") or "目前無法產生 AI 練習題。"),
            list(res.get("fallback_wrong_questions") or []),
        )
        return self._build_practice_widget_bundle(
            st,
            linked_choices=linked_choices,
            notice_html=_render_notice_html(
                str(res.get("message") or "平台 AI 暫時不可用，未產生假練習題。"), "warning"
            ),
        )

    def handle_load_linked_practice_set(
        self,
        *,
        scope_value: Optional[str],
        review_id: Optional[str],
        ai_set_id: Optional[str],
    ) -> Dict[str, Any]:
        """載入已關聯至此章節複習報告的既有練習題組"""
        rid = str(review_id or "").strip()
        sid = str(ai_set_id or "").strip()
        ws_id = self._parse_ws(scope_value)
        if not rid or not sid:
            return self._build_practice_widget_bundle(
                _empty_practice_state(rid or None),
                linked_choices=[],
                notice_html=_render_notice_html("請先選擇有效的已關聯練習題組。", "warning"),
            )
        try:
            bundle = self.review_service.get_review(
                rid, workspace_id=ws_id, owner_user_id=self.owner_user_id, enforce_scope=True
            )
        except ChapterReviewNotFoundError as exc:
            return self._build_practice_widget_bundle(
                _empty_practice_state(None),
                linked_choices=[],
                notice_html=_render_notice_html(_sanitize_ui_error(exc), "error"),
            )

        linked_choices = self._format_linked_sets_choices(bundle)
        linked_ids = {str(x.get("ai_set_id") or "") for x in (bundle.get("linked_practice_sets") or [])}
        if sid not in linked_ids:
            return self._build_practice_widget_bundle(
                _empty_practice_state(rid),
                linked_choices=linked_choices,
                notice_html=_render_notice_html("該題組不屬於目前章節複習報告（隔離保護）。", "error"),
            )

        repo = self._get_ai_practice_repo()
        set_bundle = repo.load_set(sid) if repo is not None else None
        if not set_bundle or not isinstance(set_bundle.get("questions"), list):
            return self._build_practice_widget_bundle(
                _empty_practice_state(rid),
                linked_choices=linked_choices,
                notice_html=_render_notice_html("找不到該練習題組的題目內容。", "warning"),
            )

        set_meta = set_bundle.get("set_meta") or {}
        if set_meta.get("workspace_id") != ws_id:
            return self._build_practice_widget_bundle(
                _empty_practice_state(rid),
                linked_choices=linked_choices,
                notice_html=_render_notice_html("該練習題組與目前 Workspace 範圍不符。", "error"),
            )

        questions = list(set_bundle["questions"])
        tokens = {
            str(q.get("ai_question_id")): f"sub-{sid[:8]}-{idx}-{uuid.uuid4().hex[:8]}"
            for idx, q in enumerate(questions, start=1)
            if q.get("ai_question_id")
        }
        st = _empty_practice_state(rid)
        st.update({
            "ai_set_id": sid,
            "questions": questions,
            "current_idx": 0,
            "submission_tokens": tokens,
            "set_meta": set_meta,
        })
        return self._build_practice_widget_bundle(
            st,
            linked_choices=linked_choices,
            notice_html=_render_notice_html(f"已載入練習題組（共 {len(questions)} 題）。", "info"),
        )

    def handle_navigate_question(
        self,
        *,
        scope_value: Optional[str],
        practice_state: Optional[Dict[str, Any]],
        delta: int,
    ) -> Dict[str, Any]:
        st = copy.deepcopy(practice_state) if isinstance(practice_state, dict) else _empty_practice_state(None)
        qs = st.get("questions") or []
        if qs:
            st["current_idx"] = max(0, min(int(st.get("current_idx") or 0) + int(delta), len(qs) - 1))

        linked_choices: List[Tuple[str, str]] = []
        rid = st.get("review_id")
        if rid:
            try:
                bundle = self.review_service.get_review(
                    rid, workspace_id=self._parse_ws(scope_value), owner_user_id=self.owner_user_id, enforce_scope=True
                )
                linked_choices = self._format_linked_sets_choices(bundle)
            except Exception:
                linked_choices = []
        return self._build_practice_widget_bundle(st, linked_choices=linked_choices)

    def handle_submit_practice_answer(
        self,
        *,
        scope_value: Optional[str],
        practice_state: Optional[Dict[str, Any]],
        mcq_choice: Optional[str] = None,
        tf_choice: Optional[str] = None,
        text_answer: str = "",
        ai_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """提交頁內練習答案：委派 submit_review_practice_answer()，保留失敗輸入並以 submission_id 防重複寫入"""
        st = copy.deepcopy(practice_state) if isinstance(practice_state, dict) else _empty_practice_state(None)
        rid = str(st.get("review_id") or "").strip()
        ai_set_id = str(st.get("ai_set_id") or "").strip()
        qs = st.get("questions") or []
        ws_id = self._parse_ws(scope_value)

        linked_choices: List[Tuple[str, str]] = []
        if rid:
            try:
                bundle = self.review_service.get_review(
                    rid, workspace_id=ws_id, owner_user_id=self.owner_user_id, enforce_scope=True
                )
                linked_choices = self._format_linked_sets_choices(bundle)
            except Exception:
                linked_choices = []

        if not rid or not ai_set_id or not qs:
            return self._build_practice_widget_bundle(
                st,
                linked_choices=linked_choices,
                notice_html=_render_notice_html("目前沒有可提交的練習題目。", "warning"),
            )

        idx = max(0, min(int(st.get("current_idx") or 0), len(qs) - 1))
        cur_q = qs[idx]
        qid = str(cur_q.get("ai_question_id") or "").strip()
        qtype = str(cur_q.get("question_type") or "")

        if qtype == "選擇題":
            raw_ui_answer = str(mcq_choice or "").strip()
            submit_val = raw_ui_answer
        elif qtype == "是非題":
            raw_ui_answer = str(tf_choice or "").strip()
            submit_val = "True" if raw_ui_answer.startswith("True") else ("False" if raw_ui_answer.startswith("False") else raw_ui_answer)
        else:
            raw_ui_answer = str(text_answer or "").strip()
            submit_val = raw_ui_answer

        # 先保存使用者輸入，確保即使後續 API 呼叫失敗也能保留原答案，絕不遺失或誤判答錯
        st.setdefault("answers_by_qid", {})[qid] = raw_ui_answer

        if not submit_val:
            return self._build_practice_widget_bundle(
                st,
                linked_choices=linked_choices,
                notice_html=_render_notice_html("請先選擇或輸入您的答案再提交批改。", "warning"),
            )

        tokens = st.setdefault("submission_tokens", {})
        sub_id = tokens.get(qid) or f"sub-{ai_set_id[:8]}-{idx + 1}-{uuid.uuid4().hex[:8]}"
        tokens[qid] = sub_id

        ai_params = self._resolve_ai_params(ai_session_id)
        try:
            sub_res = self.review_service.submit_review_practice_answer(
                rid,
                ai_set_id,
                qid,
                submit_val,
                workspace_id=ws_id,
                owner_user_id=self.owner_user_id,
                submission_id=sub_id,
                auto_add_to_wrong_book=True,
                ai_source=ai_params["ai_source"],
                provider=ai_params["provider"],
                model=ai_params["model"],
                personal_key=ai_params["personal_key"],
            )
        except Exception as exc:
            # 重要：API / 服務失敗時保留使用者原答案，絕不標記為答錯或產生假批改結果
            return self._build_practice_widget_bundle(
                st,
                linked_choices=linked_choices,
                notice_html=_render_notice_html(
                    f"批改服務暫時失敗，已為您保留原答案（未計入答錯）：{_sanitize_ui_error(exc)}", "error"
                ),
            )

        st.setdefault("results_by_qid", {})[qid] = sub_res
        notice_msg = (
            "已偵測到重複提交，直接顯示既有批改結果（未重複建立紀錄）。"
            if sub_res.get("duplicate_submission")
            else "已完成批改並保存紀錄。"
        )
        return self._build_practice_widget_bundle(
            st,
            linked_choices=linked_choices,
            notice_html=_render_notice_html(notice_msg, "info"),
        )

    def handle_render_learning_document(
        self,
        *,
        scope_value: Optional[str],
        review_id: Optional[str],
    ) -> Tuple[str, str]:
        """將目前章節複習渲染為個人化完整講義 HTML（含融入弱點與個人錯題拆解）。"""
        ws_id = self._parse_ws(scope_value)
        if not review_id:
            return _render_notice_html("請先選擇一份章節複習再開啟完整學習文件。", "warning"), ""
        try:
            bundle = self.review_service.get_review(
                review_id,
                workspace_id=ws_id,
                owner_user_id=self.owner_user_id,
            )
            body = render_chapter_review_document_html(bundle, for_pdf=True)
            styled = f"<style>{get_academic_document_css()}</style><div style='padding:12px; background:#fff; border:1px solid #e2e8f0; border-radius:8px;'>{body}</div>"
            return _render_notice_html("已產生個人化章節複習完整講義檢視。", "success"), styled
        except Exception as exc:
            return _render_notice_html(f"無法載入完整複習文件：{_sanitize_ui_error(exc)}", "error"), ""

    def handle_export_pdf(
        self,
        *,
        scope_value: Optional[str],
        review_id: Optional[str],
    ) -> Tuple[str, Any]:
        """將目前章節複習匯出為 A4 繁體中文 PDF（無字型環境自動退回可列印 A4 HTML 備案）。"""
        ws_id = self._parse_ws(scope_value)
        if not review_id:
            return _render_notice_html("請先選擇一份章節複習再匯出 PDF。", "warning"), gr.update(visible=False, value=None)
        try:
            bundle = self.review_service.get_review(
                review_id,
                workspace_id=ws_id,
                owner_user_id=self.owner_user_id,
            )
            res = PdfExportService.export_chapter_review_pdf(bundle)
            if res.get("success") and res.get("file_path"):
                level = "success" if res.get("format") == "pdf" else "warning"
                return _render_notice_html(res.get("notice") or "匯出完成。", level), gr.update(visible=True, value=res["file_path"])
            return _render_notice_html(f"匯出失敗：{res.get('error') or '未知錯誤'}", "error"), gr.update(visible=False, value=None)
        except Exception as exc:
            return _render_notice_html(f"匯出 PDF 失敗：{_sanitize_ui_error(exc)}", "error"), gr.update(visible=False, value=None)


def render_chapter_review_panel(
    *,
    controller: Optional[ChapterReviewUIController] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_enter_token: Optional[gr.State] = None,
    tab_component: Optional[gr.Tab] = None,
    active_tab_state: Optional[gr.State] = None,
    active_tab_key: str = "review",
    page_name: str = "AI 學習助教",
    ai_session_id_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
) -> gr.Column:
    """渲染 AI 學習助教第三分頁：個人化章節複習"""
    ctrl = controller if controller is not None else ChapterReviewUIController()
    local_ai_sid_state = ai_session_id_state if ai_session_id_state is not None else gr.State(None)
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(None)
    # 建構期一律使用安全空白初始狀態，絕不讀取全域 data/local/
    init_view = ctrl.build_empty_panel_view()
    init_form = init_view["form"]
    init_pv = init_view["practice_view"]

    with gr.Column(elem_classes=["sf-chapter-review-panel"]) as panel_root:
        pending_delete_id_state = gr.State(None)
        practice_state = gr.State(init_pv["practice_state"])
        shared_ai_banner_html = gr.HTML(
            value=ctrl.render_shared_ai_banner_html(None),
            visible=(ctrl.ai_session_store is not None),
        )

        gr.HTML(
            '<div style="margin-bottom:8px;">'
            '<div style="font-size:16px; font-weight:800; color:#0F172A;">個人化章節複習</div>'
            '<div style="font-size:12.5px; color:#64748B;">整合課程教材、已保存重點筆記、個人錯題與學習診斷，產生六大結構化複習報告並於頁內直接演練。</div>'
            "</div>"
        )

        # ===== 1. 章節複習設定與生成區 =====
        with gr.Accordion("章節複習範圍設定與產生", open=True, elem_classes=["sf-review-config-accordion"]):
            with gr.Row():
                scope_dd = gr.Dropdown(
                    choices=init_form["scope_choices"],
                    value=init_form["scope_value"],
                    label="學習範圍（全域／學習資料夾）",
                    interactive=True,
                    scale=2,
                )
                gen_subject_dd = gr.Dropdown(
                    choices=init_form["subject_choices"],
                    value=init_form["subject_value"],
                    label="科目",
                    interactive=True,
                    scale=2,
                )
                chapter_dd = gr.Dropdown(
                    choices=init_form["chapter_choices"],
                    value=CHAPTER_NONE_VAL,
                    label="指定正式章節（選填）",
                    visible=init_form["show_chapter_selector"],
                    interactive=True,
                    scale=2,
                )

            depth_hint_html = gr.HTML(value=init_form["depth_hint_html"])

            materials_cbg = gr.CheckboxGroup(
                choices=init_form["material_choices"],
                value=[],
                label="選擇教材（可多選；僅顯示目前範圍與該科目相容教材）",
                interactive=True,
            )

            with gr.Row():
                custom_title_in = gr.Textbox(
                    label="自訂複習標題（選填）",
                    placeholder="留空將自動依科目與章節命名",
                    scale=2,
                )
                custom_chapter_in = gr.Textbox(
                    label="補充章節或主題名稱（選填）",
                    placeholder="例如：第4章 條件機率與貝氏定理",
                    scale=2,
                )
                page_start_in = gr.Textbox(
                    label="PDF 起始頁（選填）",
                    placeholder="如 1",
                    scale=1,
                )
                page_end_in = gr.Textbox(
                    label="PDF 結束頁（選填）",
                    placeholder="如 20",
                    scale=1,
                )

            with gr.Row():
                include_notes_cb = gr.Checkbox(
                    value=True,
                    label="輔助參考同範圍已保存的教材重點筆記（唯讀，不修改原筆記）",
                    scale=3,
                )
                generate_btn = gr.Button(
                    "產生章節複習",
                    variant="primary",
                    scale=1,
                )

        notice_html = gr.HTML(value=init_view["notice_html"])

        # ===== 2. 雙欄主工作區（左：歷史清單／右：六大區塊報告＋頁內練習） =====
        with gr.Row():
            with gr.Column(scale=1, min_width=240):
                gr.HTML('<div style="font-size:14px; font-weight:700; color:#0F172A; margin-bottom:6px;">歷史複習紀錄</div>')
                filter_subject_dd = gr.Dropdown(
                    choices=init_view["filter_subject_choices"],
                    value=init_view["filter_subject_value"],
                    label="依科目篩選",
                    interactive=True,
                )
                list_summary_html = gr.HTML(value=init_view["list_summary_html"])
                review_list_dd = gr.Dropdown(
                    choices=init_view["review_list_choices"],
                    value=init_view["selected_review_id"],
                    label="選擇已保存的章節複習",
                    interactive=True,
                )
                with gr.Row():
                    refresh_list_btn = gr.Button("重新整理清單", variant="secondary", size="sm")
                    request_delete_btn = gr.Button("刪除目前複習", variant="stop", size="sm")

                with gr.Column(visible=False) as delete_confirm_row:
                    delete_confirm_html = gr.HTML(value="")
                    with gr.Row():
                        confirm_delete_btn = gr.Button("確認刪除", variant="stop", size="sm")
                        cancel_delete_btn = gr.Button("取消", variant="secondary", size="sm")

            with gr.Column(scale=3, min_width=320):
                review_header_html = gr.HTML(value=init_view["header_html"])
                review_sections_html = gr.HTML(value=init_view["sections_html"])

                with gr.Accordion("完整個人化複習講義閱讀與 A4 PDF 匯出", open=False):
                    with gr.Row():
                        preview_rev_doc_btn = gr.Button("開啟完整複習講義閱讀模式", variant="secondary", scale=2)
                        export_rev_pdf_btn = gr.Button("匯出個人化複習 PDF", variant="primary", scale=2)
                    rev_doc_status_html = gr.HTML(value="")
                    rev_doc_export_file = gr.File(label="下載個人化複習講義（PDF / 可列印 HTML）", interactive=False, visible=False)
                    rev_doc_preview_html = gr.HTML(value="")

                with gr.Accordion("建立快速複習卡（從核心觀念、公式與易混淆觀念）", open=False):
                    cr_fc_candidates_state = gr.State(value=[])
                    with gr.Row():
                        cr_fc_extract_btn = gr.Button("一鍵萃取複習卡草稿（可預覽與編輯）", variant="secondary", scale=2)
                        cr_fc_save_btn = gr.Button("確認保存至快速複習卡", variant="primary", scale=2)
                    cr_fc_status_html = gr.HTML(value="")
                    cr_fc_preview_df = gr.Dataframe(
                        headers=["問題", "答案", "來源（含教材與頁碼）"],
                        datatype=["str", "str", "str"],
                        interactive=True,
                        visible=False,
                        label="複習卡草稿預覽（可直接點擊儲存格編輯問題與答案後再保存）",
                    )

                # ===== 3. 頁內複習練習區 =====
                with gr.Column(elem_classes=["sf-review-practice-box"]) as practice_section:
                    gr.HTML(
                        '<div style="margin-top:16px; padding-top:12px; border-top:2px solid #E2E8F0;">'
                        '<div style="font-size:15px; font-weight:800; color:#0F172A;">章節複習練習與即時批改</div>'
                        '<div style="font-size:12.5px; color:#64748B;">直接針對目前章節與個人弱點出題；作答結果自動連動練習紀錄、錯題管理與學習診斷。</div>'
                        "</div>"
                    )
                    with gr.Row():
                        prac_count_dd = gr.Dropdown(
                            choices=PRACTICE_COUNT_CHOICES,
                            value=3,
                            label="題數",
                            interactive=True,
                            scale=1,
                        )
                        prac_diff_dd = gr.Dropdown(
                            choices=PRACTICE_DIFFICULTY_CHOICES,
                            value="auto",
                            label="難度",
                            interactive=True,
                            scale=2,
                        )
                        prac_qtypes_cbg = gr.CheckboxGroup(
                            choices=PRACTICE_QTYPE_CHOICES,
                            value=["選擇題", "計算題"],
                            label="題型（可多選）",
                            interactive=True,
                            scale=3,
                        )
                    with gr.Row():
                        gen_practice_btn = gr.Button(
                            "依本章節產生複習練習題",
                            variant="primary",
                            scale=2,
                        )
                        linked_sets_dd = gr.Dropdown(
                            choices=init_pv["linked_sets_choices"],
                            value=init_pv["linked_sets_value"],
                            label="已關聯練習題組",
                            interactive=True,
                            scale=3,
                        )
                        load_linked_btn = gr.Button("載入題組", variant="secondary", scale=1)

                    practice_notice_html = gr.HTML(value=init_pv["practice_notice_html"])
                    practice_question_html = gr.HTML(value=init_pv["practice_question_html"])

                    with gr.Column(visible=init_pv["practice_controls_visible"]) as practice_answer_box:
                        mcq_radio = gr.Radio(
                            choices=init_pv["mcq_choices"],
                            value=init_pv["mcq_value"],
                            label="請選擇答案（選擇題）",
                            visible=init_pv["mcq_visible"],
                            interactive=True,
                        )
                        tf_radio = gr.Radio(
                            choices=init_pv["tf_choices"],
                            value=init_pv["tf_value"],
                            label="請選擇答案（是非題）",
                            visible=init_pv["tf_visible"],
                            interactive=True,
                        )
                        text_answer_in = gr.Textbox(
                            value=init_pv["text_value"],
                            label="請輸入解題步驟或簡答內容",
                            placeholder="請寫出關鍵觀念、推導步驟或最終數值...",
                            lines=4,
                            visible=init_pv["text_visible"],
                            interactive=True,
                        )
                        with gr.Row():
                            prev_q_btn = gr.Button(
                                "上一題",
                                variant="secondary",
                                interactive=init_pv["prev_interactive"],
                                scale=1,
                            )
                            submit_ans_btn = gr.Button(
                                "提交批改",
                                variant="primary",
                                interactive=init_pv["submit_interactive"],
                                scale=2,
                            )
                            next_q_btn = gr.Button(
                                "下一題",
                                variant="secondary",
                                interactive=init_pv["next_interactive"],
                                scale=1,
                            )
                    grading_feedback_html = gr.HTML(value=init_pv["grading_feedback_html"])

        # ==================== 統一輸出打包函式 ====================

        practice_outputs = [
            practice_state,
            linked_sets_dd,
            practice_notice_html,
            practice_question_html,
            practice_answer_box,
            mcq_radio,
            tf_radio,
            text_answer_in,
            prev_q_btn,
            submit_ans_btn,
            next_q_btn,
            grading_feedback_html,
        ]

        def _pack_practice(pv: Dict[str, Any]):
            return (
                pv["practice_state"],
                gr.update(choices=pv["linked_sets_choices"], value=pv["linked_sets_value"]),
                pv["practice_notice_html"],
                pv["practice_question_html"],
                gr.update(visible=pv["practice_controls_visible"]),
                gr.update(choices=pv["mcq_choices"], value=pv["mcq_value"], visible=pv["mcq_visible"]),
                gr.update(choices=pv["tf_choices"], value=pv["tf_value"], visible=pv["tf_visible"]),
                gr.update(value=pv["text_value"], visible=pv["text_visible"]),
                gr.update(interactive=pv["prev_interactive"]),
                gr.update(interactive=pv["submit_interactive"]),
                gr.update(interactive=pv["next_interactive"]),
                pv["grading_feedback_html"],
            )

        panel_outputs = [
            scope_dd,
            gen_subject_dd,
            chapter_dd,
            depth_hint_html,
            materials_cbg,
            filter_subject_dd,
            list_summary_html,
            review_list_dd,
            notice_html,
            review_header_html,
            review_sections_html,
            delete_confirm_row,
            delete_confirm_html,
            pending_delete_id_state,
        ] + practice_outputs

        def _pack_panel(view: Dict[str, Any]):
            f = view["form"]
            mat_upd = (
                gr.update(choices=f["material_choices"], value=[])
                if view.get("clear_material_selection")
                else gr.update(choices=f["material_choices"])
            )
            return (
                gr.update(choices=f["scope_choices"], value=f["scope_value"]),
                gr.update(choices=f["subject_choices"], value=f["subject_value"]),
                gr.update(
                    choices=f["chapter_choices"],
                    value=CHAPTER_NONE_VAL,
                    visible=f["show_chapter_selector"],
                ),
                f["depth_hint_html"],
                mat_upd,
                gr.update(choices=view["filter_subject_choices"], value=view["filter_subject_value"]),
                view["list_summary_html"],
                gr.update(choices=view["review_list_choices"], value=view["selected_review_id"]),
                view["notice_html"],
                view["header_html"],
                view["sections_html"],
                gr.update(visible=False),
                "",
                None,
            ) + _pack_practice(view["practice_view"])

        # ==================== 事件綁定（全部強制經伺服器端 local_ident_state 與 user_storage_scopes 隔離） ====================

        def _try_bind_scoped_ctrl(ident: Optional[Dict[str, Any]]) -> Optional[ChapterReviewUIController]:
            if not isinstance(ident, dict) or not ident:
                return None
            try:
                return ctrl.bind_for_identity(ident)
            except ValueError:
                return None

        def _invalid_identity_panel(msg: str = ""):
            notice = _render_notice_html(msg, "warning") if msg else ""
            return _pack_panel(ctrl.build_empty_panel_view(notice_html=notice))

        def _invalid_identity_practice(msg: str):
            return _pack_practice(
                ctrl._build_practice_widget_bundle(
                    _empty_practice_state(None),
                    linked_choices=[],
                    notice_html=_render_notice_html(msg, "warning"),
                )
            )

        def _scoped_scope_change(sc, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_panel()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_panel(scoped.handle_scope_change(sc))

        def _scoped_subject_change(sc, subj, fsubj, rid, pst, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_panel()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_panel(
                    scoped.handle_subject_change(
                        scope_value=sc,
                        gen_subject=subj,
                        filter_subject=fsubj,
                        selected_review_id=rid,
                        practice_state=pst,
                    )
                )

        def _scoped_generate_review(sc, subj, cid, cname, mids, ps, pe, title, inc, fsubj, ai_sid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_panel("尚未完成使用者身分確認，請稍候或重新整理頁面後再產生章節複習。")
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_panel(
                    scoped.handle_generate_review(
                        scope_value=sc,
                        gen_subject=subj,
                        chapter_id_val=cid,
                        custom_chapter_name=cname,
                        selected_material_ids=mids,
                        page_start=ps,
                        page_end=pe,
                        custom_title=title,
                        include_saved_notes=inc,
                        filter_subject=fsubj,
                        ai_session_id=ai_sid,
                    )
                )

        def _scoped_filter_subject(sc, subj, fsubj, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_panel()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_panel(
                    scoped.build_panel_view(
                        scope_value=sc,
                        gen_subject=subj,
                        filter_subject=fsubj,
                        selected_review_id=None,
                        reset_practice=True,
                    )
                )

        def _scoped_select_review(sc, subj, fsubj, rid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_panel()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_panel(
                    scoped.handle_select_review(
                        scope_value=sc,
                        gen_subject=subj,
                        filter_subject=fsubj,
                        selected_review_id=rid,
                    )
                )

        def _scoped_refresh_list(sc, subj, fsubj, rid, pst, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_panel()
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_panel(
                    scoped.build_panel_view(
                        scope_value=sc,
                        gen_subject=subj,
                        filter_subject=fsubj,
                        selected_review_id=rid,
                        practice_state=pst,
                    )
                )

        def _scoped_request_delete(sc, rid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return (
                    gr.update(visible=False),
                    "",
                    None,
                    _render_notice_html("尚未完成使用者身分確認，無法刪除章節複習。", "warning"),
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                res = scoped.handle_request_delete(scope_value=sc, review_id=rid)
            if not res["ok"]:
                return gr.update(visible=False), "", None, res["notice_html"]
            return gr.update(visible=True), res["confirm_html"], res["pending_delete_id"], ""

        def _scoped_confirm_delete(sc, subj, fsubj, pdid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_panel("尚未完成使用者身分確認，無法刪除章節複習。")
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_panel(
                    scoped.handle_confirm_delete(
                        scope_value=sc,
                        gen_subject=subj,
                        filter_subject=fsubj,
                        pending_delete_id=pdid,
                    )
                )

        def _scoped_generate_practice(sc, rid, cnt, diff, qts, ai_sid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_practice("尚未完成使用者身分確認，請稍候或重新整理頁面後再產生練習題。")
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_practice(
                    scoped.handle_generate_practice(
                        scope_value=sc,
                        review_id=rid,
                        count=cnt,
                        difficulty=diff,
                        question_types=qts,
                        ai_session_id=ai_sid,
                    )
                )

        def _scoped_load_linked_practice(sc, rid, sid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_practice("尚未完成使用者身分確認，無法載入關聯練習題組。")
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_practice(
                    scoped.handle_load_linked_practice_set(
                        scope_value=sc,
                        review_id=rid,
                        ai_set_id=sid,
                    )
                )

        def _scoped_navigate_prev(sc, pst, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_practice("尚未完成使用者身分確認，無法切換練習題。")
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_practice(
                    scoped.handle_navigate_question(scope_value=sc, practice_state=pst, delta=-1)
                )

        def _scoped_navigate_next(sc, pst, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_practice("尚未完成使用者身分確認，無法切換練習題。")
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_practice(
                    scoped.handle_navigate_question(scope_value=sc, practice_state=pst, delta=1)
                )

        def _scoped_submit_answer(sc, pst, mcq, tf, txt, ai_sid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _invalid_identity_practice("尚未完成使用者身分確認，無法送出作答。")
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return _pack_practice(
                    scoped.handle_submit_practice_answer(
                        scope_value=sc,
                        practice_state=pst,
                        mcq_choice=mcq,
                        tf_choice=tf,
                        text_answer=txt,
                        ai_session_id=ai_sid,
                    )
                )

        def _scoped_render_learning_document(sc, rid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return _render_notice_html("尚未完成使用者身分確認，無法預覽完整學習文件。", "warning"), ""
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_render_learning_document(scope_value=sc, review_id=rid)

        def _scoped_export_pdf(sc, rid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return (
                    _render_notice_html("尚未完成使用者身分確認，無法匯出 PDF。", "warning"),
                    gr.update(visible=False, value=None),
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return scoped.handle_export_pdf(scope_value=sc, review_id=rid)

        scope_dd.input(
            fn=_scoped_scope_change,
            inputs=[scope_dd, local_ident_state],
            outputs=panel_outputs,
            show_progress="hidden",
        )

        gen_subject_dd.input(
            fn=_scoped_subject_change,
            inputs=[scope_dd, gen_subject_dd, filter_subject_dd, review_list_dd, practice_state, local_ident_state],
            outputs=panel_outputs,
            show_progress="hidden",
        )

        generate_btn.click(
            fn=_scoped_generate_review,
            inputs=[
                scope_dd,
                gen_subject_dd,
                chapter_dd,
                custom_chapter_in,
                materials_cbg,
                page_start_in,
                page_end_in,
                custom_title_in,
                include_notes_cb,
                filter_subject_dd,
                local_ai_sid_state,
                local_ident_state,
            ],
            outputs=panel_outputs,
            trigger_mode="once",
        )

        filter_subject_dd.input(
            fn=_scoped_filter_subject,
            inputs=[scope_dd, gen_subject_dd, filter_subject_dd, local_ident_state],
            outputs=panel_outputs,
            show_progress="hidden",
        )

        review_list_dd.input(
            fn=_scoped_select_review,
            inputs=[scope_dd, gen_subject_dd, filter_subject_dd, review_list_dd, local_ident_state],
            outputs=panel_outputs,
        )

        refresh_list_btn.click(
            fn=_scoped_refresh_list,
            inputs=[scope_dd, gen_subject_dd, filter_subject_dd, review_list_dd, practice_state, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        )

        request_delete_btn.click(
            fn=_scoped_request_delete,
            inputs=[scope_dd, review_list_dd, local_ident_state],
            outputs=[delete_confirm_row, delete_confirm_html, pending_delete_id_state, notice_html],
            trigger_mode="once",
        )

        cancel_delete_btn.click(
            fn=lambda: (gr.update(visible=False), "", None),
            inputs=[],
            outputs=[delete_confirm_row, delete_confirm_html, pending_delete_id_state],
            show_progress="hidden",
            queue=False,
        )

        confirm_delete_btn.click(
            fn=_scoped_confirm_delete,
            inputs=[scope_dd, gen_subject_dd, filter_subject_dd, pending_delete_id_state, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        )

        # 頁內複習練習事件
        gen_practice_btn.click(
            fn=_scoped_generate_practice,
            inputs=[scope_dd, review_list_dd, prac_count_dd, prac_diff_dd, prac_qtypes_cbg, local_ai_sid_state, local_ident_state],
            outputs=practice_outputs,
            trigger_mode="once",
        )

        load_linked_btn.click(
            fn=_scoped_load_linked_practice,
            inputs=[scope_dd, review_list_dd, linked_sets_dd, local_ident_state],
            outputs=practice_outputs,
            trigger_mode="once",
        )

        prev_q_btn.click(
            fn=_scoped_navigate_prev,
            inputs=[scope_dd, practice_state, local_ident_state],
            outputs=practice_outputs,
            trigger_mode="once",
        )

        next_q_btn.click(
            fn=_scoped_navigate_next,
            inputs=[scope_dd, practice_state, local_ident_state],
            outputs=practice_outputs,
            trigger_mode="once",
        )

        submit_ans_btn.click(
            fn=_scoped_submit_answer,
            inputs=[scope_dd, practice_state, mcq_radio, tf_radio, text_answer_in, local_ai_sid_state, local_ident_state],
            outputs=practice_outputs,
            trigger_mode="once",
        )

        preview_rev_doc_btn.click(
            fn=_scoped_render_learning_document,
            inputs=[scope_dd, review_list_dd, local_ident_state],
            outputs=[rev_doc_status_html, rev_doc_preview_html],
            trigger_mode="once",
        )
        export_rev_pdf_btn.click(
            fn=_scoped_export_pdf,
            inputs=[scope_dd, review_list_dd, local_ident_state],
            outputs=[rev_doc_status_html, rev_doc_export_file],
            trigger_mode="once",
        )

        # ===== ChapterReview 一鍵建立快速複習卡（預覽、編輯後保存） =====
        def _scoped_extract_flashcards(sc, rid, ident):
            from src.data.flashcard_service import FlashcardService
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return [], _render_notice_html("請先登入或重新整理頁面後再建立複習卡。", "warning"), gr.update(visible=False, value=[])
            if not rid:
                return [], _render_notice_html("請先產生或選擇一份章節複習報告。", "warning"), gr.update(visible=False, value=[])
            try:
                with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                    ws_id = None if (not sc or sc == SCOPE_GLOBAL_VAL) else sc
                    bundle = scoped.service.get_review(
                        rid,
                        owner_user_id=scoped.owner_user_id,
                        workspace_id=ws_id,
                    )
                cands = FlashcardService.extract_candidates_from_chapter_review(bundle)
                if not cands:
                    return [], _render_notice_html("此章節複習報告目前沒有可萃取的核心觀念、公式或易混淆觀念。", "warning"), gr.update(visible=False, value=[])
                rows = [[c["question"], c["answer"], c["source_label"]] for c in cands]
                return (
                    cands,
                    _render_notice_html(f"已萃取 {len(cands)} 張複習卡草稿，您可直接於下方表格編輯問題與答案，確認後點擊「確認保存至快速複習卡」。", "info"),
                    gr.update(visible=True, value=rows),
                )
            except Exception as exc:
                return [], _render_notice_html(f"萃取複習卡草稿失敗：{_sanitize_ui_error(exc)}", "error"), gr.update(visible=False, value=[])

        def _scoped_save_flashcards(rid, orig_cands, edited_df, ident):
            from src.data.flashcard_service import FlashcardService

            if not isinstance(ident, dict) or not ident:
                return _render_notice_html("請先登入或重新整理頁面後再保存複習卡。", "warning")
            if not orig_cands:
                return _render_notice_html("請先點擊「一鍵萃取複習卡草稿」後再保存。", "warning")

            # 將使用者可能修改過的表格內容合併回候選清單，保留 dedup_key 與教材頁碼來源
            rows = edited_df.values.tolist() if hasattr(edited_df, "values") else (edited_df if isinstance(edited_df, list) else [])
            merged: List[Dict[str, Any]] = []
            for idx, orig in enumerate(orig_cands):
                item = copy.deepcopy(orig)
                if idx < len(rows) and isinstance(rows[idx], (list, tuple)) and len(rows[idx]) >= 2:
                    q_txt = str(rows[idx][0] or "").strip()
                    a_txt = str(rows[idx][1] or "").strip()
                    if not q_txt or not a_txt:
                        continue
                    item["question"] = q_txt
                    item["answer"] = a_txt
                merged.append(item)

            res = FlashcardService.save_chapter_review_cards(
                ident,
                str(rid or "review"),
                merged,
                base_data_dir=ctrl._base_data_dir,
            )
            if not res.get("success"):
                return _render_notice_html(str(res.get("error") or "保存複習卡失敗"), "error")
            prot = int(res.get("protected_user_modified_count") or 0)
            msg = f"已成功保存 {res['added_count']} 張複習卡至「快速複習卡」" + (f"（已保護 {prot} 張手動編輯卡片不被覆蓋）" if prot else "") + "。"
            return _render_notice_html(msg, "success")

        cr_fc_extract_btn.click(
            fn=_scoped_extract_flashcards,
            inputs=[scope_dd, review_list_dd, local_ident_state],
            outputs=[cr_fc_candidates_state, cr_fc_status_html, cr_fc_preview_df],
            trigger_mode="once",
        )
        cr_fc_save_btn.click(
            fn=_scoped_save_flashcards,
            inputs=[review_list_dd, cr_fc_candidates_state, cr_fc_preview_df, local_ident_state],
            outputs=[cr_fc_status_html],
            trigger_mode="once",
        )

        # 切入 AI 學習助教且此分頁為目前顯示分頁（或切換至此分頁）時才刷新最新資料
        def _on_page_enter_with_ident(sc, subj, fsubj, rid, pst, ai_sid, ident):
            from src.data.user_storage_context import user_storage_scopes

            scoped = _try_bind_scoped_ctrl(ident)
            if scoped is None:
                return (
                    *_invalid_identity_panel(),
                    ctrl.render_shared_ai_banner_html(ai_sid),
                )
            with user_storage_scopes(ident, base_data_dir=ctrl._base_data_dir):
                return (
                    *_pack_panel(
                        scoped.build_panel_view(
                            scope_value=sc,
                            gen_subject=subj,
                            filter_subject=fsubj,
                            selected_review_id=rid,
                            practice_state=pst,
                        )
                    ),
                    scoped.render_shared_ai_banner_html(ai_sid),
                )

        if page_enter_token is not None:
            page_enter_token.change(
                fn=_on_page_enter_with_ident,
                inputs=[scope_dd, gen_subject_dd, filter_subject_dd, review_list_dd, practice_state, local_ai_sid_state, local_ident_state],
                outputs=panel_outputs + [shared_ai_banner_html],
                show_progress="hidden",
            )

        if tab_component is not None:
            if active_tab_state is not None:
                tab_component.select(
                    fn=lambda sc, subj, fsubj, rid, pst, ai_sid, ident: (
                        active_tab_key,
                        *_on_page_enter_with_ident(sc, subj, fsubj, rid, pst, ai_sid, ident),
                    ),
                    inputs=[scope_dd, gen_subject_dd, filter_subject_dd, review_list_dd, practice_state, local_ai_sid_state, local_ident_state],
                    outputs=[active_tab_state] + panel_outputs + [shared_ai_banner_html],
                    show_progress="hidden",
                )
            else:
                tab_component.select(
                    fn=_on_page_enter_with_ident,
                    inputs=[scope_dd, gen_subject_dd, filter_subject_dd, review_list_dd, practice_state, local_ai_sid_state, local_ident_state],
                    outputs=panel_outputs + [shared_ai_banner_html],
                    show_progress="hidden",
                )

    return panel_root
