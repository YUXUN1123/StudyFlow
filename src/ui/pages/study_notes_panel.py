# src/ui/pages/study_notes_panel.py
"""StudyFlow AI 學習助教 — 教材重點整理與筆記管理介面（Stage 1B）

設計原則：
1. 100% 呼叫 Stage 1A 的 StudyNoteService，絕不在 UI 重複實作摘要或檢索邏輯。
2. 嚴格遵守 Workspace、科目與 owner_user_id 隔離；教材選擇皆經 MaterialScopeResolver 與 Workspace 白名單驗證。
3. 尊重科目 Taxonomy 深度（simple 不強迫選章節；chapter/full 依現有資料動態顯示章節選項）。
4. 誠實區分雲端 AI 完整成功、部分批次失敗（標明本地規則補摘段落）與本地規則備援，絕不粉飾失敗。
5. 每項重點獨立呈現真實來源（PDF 頁碼＋原文摘錄；DOCX 標題／段落／表格索引且絕不虛構頁碼；未驗證來源明確標示）。
6. 完整支援筆記列表篩選、檢視、編輯、安全重新整理（待確認差異對照、確認套用、保留原版）、舊版還原與兩步軟刪除。
"""

import difflib
import html
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _classify_study_note_exception(exc: Exception) -> str:
    """將未預期例外分類為不含金鑰或機密資訊的使用者友善錯誤訊息。"""
    msg_low = str(exc or "").lower()
    if isinstance(exc, TimeoutError) or "timeout" in msg_low or "timed out" in msg_low:
        return "AI 整理請求逾時，若教材頁數較多，建議改用「指定頁碼範圍」分段整理後再試。"
    if isinstance(exc, (OSError, PermissionError)) or any(k in msg_low for k in ("save", "write", "disk", "保存", "寫入")):
        return "筆記保存失敗，請稍後重試或檢查儲存空間狀態。"
    if isinstance(exc, (json.JSONDecodeError, ValueError, KeyError, TypeError)):
        return "教材整理資料格式異常（無法解析回應內容），請稍後重試。"
    if any(k in msg_low for k in ("ocr", "pdf", "fitz", "parse", "解析")):
        return "教材檔案解析失敗，請確認教材檔案完整且已完成解析後再試。"
    return f"AI 呼叫或整理過程發生未預期錯誤（{type(exc).__name__}），請稍後重試。"

import gradio as gr
from src.utils.time_utils import render_local_time_html

from src.data.document_editor_codec import (
    build_editable_handout_markdown,
    editor_html_to_markdown,
    markdown_to_editor_html,
)
from src.data.learning_document_renderer import (
    format_compact_sources_label,
    format_formula_html,
    get_academic_document_css,
    render_safe_markdown_html as render_doc_markdown_html,
    render_study_note_document_html,
)
from src.data.llm_client import LLMClient
from src.data.mapping_service import MappingService
from src.data.pdf_export_service import PdfExportService
from src.data.material_scope_resolver import MaterialScopeResolver
from src.data.material_service import MaterialService
from src.data.study_note_models import render_structured_note_markdown
from src.data.study_note_service import (
    StudyNoteNotFoundError,
    StudyNoteService,
    StudyNoteServiceError,
    StudyNoteValidationError,
)
from src.data.taxonomy_resolver import TaxonomyResolver
from src.ui.components.rich_document_editor import (
    RICH_DOCUMENT_EDITOR_JS,
    render_rich_document_editor_html,
)
from src.ui.pages.taxonomy_panel import DEPTH_SHORT_LABELS, format_depth_badge_html


SCOPE_GLOBAL_VAL = "__GLOBAL__"
SUBJECT_ALL_FILTER_VAL = "__ALL__"
MATERIAL_ALL_FILTER_VAL = "__ALL__"
CHAPTER_NONE_VAL = "__NONE__"

SCOPE_MODE_FULL = "full"
SCOPE_MODE_CHAPTER = "chapter"
SCOPE_MODE_PAGE_RANGE = "page_range"

SCOPE_MODE_CHOICES: List[Tuple[str, str]] = [
    ("整份所選教材", SCOPE_MODE_FULL),
    ("指定章節範圍", SCOPE_MODE_CHAPTER),
    ("指定 PDF 頁碼範圍", SCOPE_MODE_PAGE_RANGE),
]

_GEN_MODE_BADGES: Dict[str, Tuple[str, str, str, str]] = {
    "cloud_ai": ("雲端 AI 完整整理", "#166534", "#F0FDF4", "#86EFAC"),
    "cloud_ai_partial": ("雲端 AI 部分完成（含本地規則補摘）", "#92400E", "#FFFBEB", "#FCD34D"),
    "local_rule_fallback": ("本地規則整理（非雲端 AI）", "#334155", "#F1F5F9", "#CBD5E1"),
}

_VERSION_CHANGE_LABELS: Dict[str, str] = {
    "initial_generate": "初始整理",
    "user_edit": "使用者編輯",
    "ai_refresh": "重新整理",
    "apply_refresh": "套用待確認重整",
    "restore_version": "還原舊版",
    "retry_failed_batches": "重試失敗批次",
}

_FORMULA_TYPE_LABELS: Dict[str, str] = {
    "math_formula": "數學公式",
    "statistical_formula": "統計公式",
    "complexity_expression": "複雜度表示式",
    "general_expression": "一般表示式",
}


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _fmt_time(ts: Any) -> str:
    s = str(ts or "").strip()
    if not s:
        return "—"
    return s.replace("T", " ")[:16]


def _render_notice_html(message: str, level: str = "info") -> str:
    clean = str(message or "").strip()
    if not clean:
        return ""
    palette = {
        "info": ("#1E40AF", "#EFF6FF", "#BFDBFE"),
        "success": ("#166534", "#F0FDF4", "#BBF7D0"),
        "warning": ("#92400E", "#FFFBEB", "#FCD34D"),
        "error": ("#991B1B", "#FEF2F2", "#FECACA"),
    }
    fg, bg, border = palette.get(level, palette["info"])
    return (
        f'<div class="sf-note-notice" data-level="{_esc(level)}" '
        f'style="padding:10px 14px; border-radius:8px; border:1px solid {border}; '
        f'background:{bg}; color:{fg}; font-size:13px; line-height:1.55; margin:6px 0;">'
        f"{_esc(clean)}</div>"
    )


def _render_generation_badge_html(gen_mode: str, gen_status: str) -> str:
    label, fg, bg, border = _GEN_MODE_BADGES.get(
        gen_mode, ("本地規則整理（非雲端 AI）", "#334155", "#F1F5F9", "#CBD5E1")
    )
    status_suffix = ""
    if gen_status == "local_fallback_no_key":
        status_suffix = " · 平台未啟用金鑰"
    elif gen_status == "local_fallback_config_error":
        status_suffix = " · 平台設定無效"
    elif gen_status == "local_fallback_api_error":
        status_suffix = " · 雲端服務失敗"
    return (
        f'<span class="sf-note-gen-badge" data-generation-mode="{_esc(gen_mode)}" '
        f'data-generation-status="{_esc(gen_status)}" '
        f'style="display:inline-block; padding:2px 9px; border-radius:999px; font-size:11.5px; '
        f'font-weight:700; color:{fg}; background:{bg}; border:1px solid {border};">'
        f"{_esc(label + status_suffix)}</span>"
    )


def _render_item_sources_html(
    sources: List[Dict[str, Any]],
    citation_status: str,
    support_type: str = "material_direct",
) -> str:
    """渲染單條重點的獨立來源標籤與原文摘錄（區分教材直接支持 / AI 延伸補充 / 未驗證來源）"""
    if support_type == "ai_extension":
        return (
            '<span class="sf-note-citation-ai-ext" data-support-type="ai_extension" '
            'style="display:inline-block; margin-left:6px; padding:1px 7px; border-radius:4px; '
            'font-size:11px; font-weight:600; color:#4338CA; background:#EEF2FF; border:1px solid #C7D2FE;">'
            "AI 延伸補充（非教材原文）</span>"
        )
    if citation_status != "cited" or not sources:
        return (
            '<span class="sf-note-citation-unverified" data-citation-status="unverified" '
            'style="display:inline-block; margin-left:6px; padding:1px 7px; border-radius:4px; '
            'font-size:11px; font-weight:600; color:#9A3412; background:#FFEDD5; border:1px solid #FDBA74;">'
            "來源未確認（未通過教材驗證）</span>"
        )

    compact_label = format_compact_sources_label(sources, prefix="教材來源：")
    first_src = next((s for s in sources if isinstance(s, dict)), {})
    ft_first = str(first_src.get("file_type") or "").lower()
    mid_first = str(first_src.get("material_id") or "")
    chip_html = (
        f'<span class="sf-note-citation-chip" data-citation-status="cited" data-file-type="{_esc(ft_first)}" '
        f'data-material-id="{_esc(mid_first)}" '
        f'style="display:inline-block; margin-left:6px; padding:1px 7px; border-radius:4px; '
        f'font-size:11px; font-weight:600; color:#1E40AF; background:#EFF6FF; border:1px solid #BFDBFE;">'
        f"{_esc(compact_label or '教材來源')}</span>"
    )

    excerpt_blocks: List[str] = []
    seen_ex = set()
    for s in sources:
        if not isinstance(s, dict):
            continue
        ex = str(s.get("excerpt") or "").strip()
        if not ex or len(ex) < 8 or ex in seen_ex:
            continue
        seen_ex.add(ex)
        ft = str(s.get("file_type") or "").lower()
        loc = str(s.get("location_label") or "")
        if ft == "docx" and s.get("page") is not None:
            loc = f"段落 #{s.get('section_index') or 1}"
        excerpt_blocks.append(
            f'<div style="margin-top:3px; padding:5px 8px; background:#F8FAFC; border-left:2px solid #93C5FD; '
            f'font-size:11.5px; color:#475569; line-height:1.5;">'
            f"<strong>{_esc(loc or '教材片段')}</strong>：{_esc(ex)}</div>"
        )

    details_html = ""
    if excerpt_blocks:
        details_html = (
            '<details class="sf-note-source-excerpt" style="margin-top:3px;">'
            '<summary style="cursor:pointer; font-size:11.5px; color:#2563EB; user-select:none;">查看原文摘錄</summary>'
            f'{"".join(excerpt_blocks[:3])}'
            "</details>"
        )
    return chip_html + details_html


_QUALITY_DIM_LABELS: Dict[str, str] = {
    "noise_ratio": "雜訊比例",
    "duplication_ratio": "重複內容比例",
    "concept_completeness": "概念完整性",
    "chapter_structure_coherence": "章節架構合理性",
    "definition_principle_distinctness": "定義與原理區分",
    "source_traceability": "教材來源可追溯性",
    "visual_and_formula_completeness": "圖片與公式解析完整性",
}

_QUALITY_STATUS_META: Dict[str, Tuple[str, str, str, str]] = {
    "passed": ("通過", "#166534", "#DCFCE7", "#86EFAC"),
    "failed": ("未達標", "#991B1B", "#FEE2E2", "#FCA5A5"),
    "warning": ("待留意", "#92400E", "#FEF3C7", "#FCD34D"),
    "unverified": ("未驗證", "#475569", "#F1F5F9", "#CBD5E1"),
}

_QUALITY_EVAL_TYPE_LABELS: Dict[str, str] = {
    "objective_programmatic": "程式客觀檢查",
    "semantic_required": "需語意判斷",
    "objective_plus_semantic": "客觀＋語意",
}


def _render_quality_report_html(qr: Optional[Dict[str, Any]]) -> str:
    if not isinstance(qr, dict):
        return ""
    status = str(qr.get("status") or "needs_review")
    passed_flag = bool(qr.get("passed")) if isinstance(qr.get("passed"), bool) else (status == "passed")
    score = int(qr.get("score") or 0)
    palette = {
        "passed": ("品質檢核通過", "#166534", "#F0FDF4", "#86EFAC"),
        "needs_review": ("品質檢核：未完全達標／待覆核", "#9A3412", "#FFF7ED", "#FDBA74"),
        "limited_local_fallback": ("本地基礎文字草稿（非雲端 AI 深度理解，未通過正式講義標準）", "#92400E", "#FFFBEB", "#FCD34D"),
    }
    lbl, fg, bg, border = palette.get(status, palette["needs_review"])
    checks = qr.get("checks") if isinstance(qr.get("checks"), dict) else {}
    issues = qr.get("issues") or []
    recs = qr.get("recommendations") or []
    ratio = checks.get("verified_citation_ratio")
    if ratio is None and isinstance(checks.get("source_traceability"), dict):
        ratio = checks["source_traceability"].get("actual")
    ratio_txt = f" ｜ 來源驗證率：{float(ratio) * 100:.0f}%" if isinstance(ratio, (int, float)) else ""

    dim_rows: List[str] = []
    for dim_key, dim_label in _QUALITY_DIM_LABELS.items():
        dim_val = checks.get(dim_key)
        if not isinstance(dim_val, dict):
            continue
        d_st = str(dim_val.get("status") or "unverified")
        st_lbl, st_fg, st_bg, st_bd = _QUALITY_STATUS_META.get(d_st, _QUALITY_STATUS_META["unverified"])
        ev_lbl = _QUALITY_EVAL_TYPE_LABELS.get(str(dim_val.get("evaluation_type") or ""), "")
        act = dim_val.get("actual")
        act_str = f"{float(act) * 100:.1f}%" if isinstance(act, float) and 0.0 <= act <= 1.0 else str(act if act is not None else "—")
        thr_str = str(dim_val.get("threshold") or "—")
        rsn_str = str(dim_val.get("reason") or "")
        dim_rows.append(
            f'<tr style="border-top:1px solid #E2E8F0;">'
            f'<td style="padding:4px 6px; font-weight:600; color:#0F172A; white-space:nowrap;">{_esc(dim_label)}</td>'
            f'<td style="padding:4px 6px; white-space:nowrap;">'
            f'<span style="display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:700; '
            f'color:{st_fg}; background:{st_bg}; border:1px solid {st_bd};">{_esc(st_lbl)}</span>'
            + (
                f' <span style="font-size:10.5px; color:#64748B;">({_esc(ev_lbl)})</span>'
                if ev_lbl
                else ""
            )
            + "</td>"
            f'<td style="padding:4px 6px; font-size:11.5px; color:#334155; white-space:nowrap;">{_esc(act_str)} / {_esc(thr_str)}</td>'
            f'<td style="padding:4px 6px; font-size:11.5px; color:#475569;">{_esc(rsn_str)}</td>'
            "</tr>"
        )

    checks_table_html = ""
    if dim_rows:
        checks_table_html = (
            '<details style="margin-top:6px;" open>'
            '<summary style="cursor:pointer; font-size:12px; font-weight:600; color:#334155;">7 維度品質檢查明細（區分程式客觀檢查與語意未驗證項）</summary>'
            '<div style="overflow-x:auto; margin-top:4px;">'
            '<table style="width:100%; border-collapse:collapse; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; font-size:12px;">'
            '<thead><tr style="background:#F8FAFC; color:#334155; text-align:left;">'
            '<th style="padding:4px 6px;">檢查維度</th><th style="padding:4px 6px;">狀態</th>'
            '<th style="padding:4px 6px;">數值 / 門檻</th><th style="padding:4px 6px;">說明</th></tr></thead>'
            f'<tbody>{"".join(dim_rows)}</tbody></table></div></details>'
        )

    issue_lis = "".join(
        f'<li style="margin-bottom:2px; color:{fg};">[{_esc(it.get("severity"))}] {_esc(it.get("message"))}</li>'
        for it in issues[:6]
        if isinstance(it, dict)
    )
    rec_lis = "".join(f'<li style="margin-bottom:2px; color:{fg};">{_esc(r)}</li>' for r in recs[:3])
    details_html = ""
    if issue_lis or rec_lis:
        details_html = (
            f'<ul style="margin:6px 0 0 18px; padding:0; font-size:12px; color:{fg};">'
            f"{issue_lis}{rec_lis}</ul>"
        )
    return (
        f'<div class="sf-note-quality-card" data-quality-status="{_esc(status)}" '
        f'data-quality-passed="{str(passed_flag).lower()}" '
        f'style="margin-bottom:12px; padding:10px 12px; border-radius:8px; border:1px solid {border}; '
        f'background:{bg}; color:{fg}; font-size:12.5px; line-height:1.55;">'
        f'<div style="font-weight:700;">{_esc(lbl)}（品質評分：{score}/100{_esc(ratio_txt)}）</div>'
        f"{checks_table_html}{details_html}</div>"
    )


def _render_structured_sections_html(
    structured: Dict[str, Any],
    *,
    is_partial_or_fallback: bool = False,
) -> str:
    """將結構化筆記內容轉譯為清晰可查證的 Academic HTML"""
    parts: List[str] = []

    qr_html = _render_quality_report_html(structured.get("quality_report"))
    if qr_html:
        parts.append(qr_html)

    # 1. 教材基本資訊
    mat_info = structured.get("material_info") or []
    if mat_info:
        mat_rows = []
        for m in mat_info:
            ft = str(m.get("file_type") or "").upper()
            meta_bits = [ft] if ft else []
            if m.get("subject"):
                meta_bits.append(f"科目：{m['subject']}")
            if m.get("chapter"):
                meta_bits.append(f"章節：{m['chapter']}")
            if ft == "PDF" and m.get("page_count") is not None:
                meta_bits.append(f"總頁數：{m['page_count']} 頁")
            elif m.get("section_count"):
                meta_bits.append(f"解析區塊：{m['section_count']} 區")
            meta_bits.append(f"本次整理單元：{m.get('covered_units_count', 0)}")
            mat_rows.append(
                f'<li style="margin-bottom:4px;"><strong>{_esc(m.get("title"))}</strong> '
                f'<span style="color:#64748B; font-size:12px;">（{_esc(" ｜ ".join(meta_bits))}）</span></li>'
            )
        parts.append(
            '<div class="sf-note-section" data-section="material_info" style="margin-bottom:14px;">'
            '<h4 style="margin:0 0 6px 0; font-size:14.5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">教材資訊</h4>'
            f'<ul style="margin:4px 0 0 18px; font-size:13px; color:#1E293B;">{"".join(mat_rows)}</ul>'
            "</div>"
        )

    # 2. 章節架構
    outline = structured.get("chapter_outline") or []
    if outline:
        o_items = []
        for idx, item in enumerate(outline, start=1):
            src_html = _render_item_sources_html(item.get("sources") or [], item.get("citation_status", "unverified"))
            summary_txt = f" — {_esc(item['summary'])}" if item.get("summary") else ""
            o_items.append(
                f'<li style="margin-bottom:6px;"><strong>{_esc(item.get("heading"))}</strong>{summary_txt}{src_html}</li>'
            )
        parts.append(
            '<div class="sf-note-section" data-section="chapter_outline" style="margin-bottom:14px;">'
            '<h4 style="margin:0 0 6px 0; font-size:14.5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">章節架構</h4>'
            f'<ol style="margin:4px 0 0 20px; font-size:13px; color:#1E293B;">{"".join(o_items)}</ol>'
            "</div>"
        )

    # 3. 各章節重點
    highlights = structured.get("section_highlights") or []
    if highlights:
        sec_blocks = []
        for sec in highlights:
            stitle = str(sec.get("section_title") or "重點整理")
            is_local_patch = "本地規則補摘" in stitle
            patch_badge = (
                '<span class="sf-note-local-patch-badge" style="margin-left:6px; padding:1px 7px; border-radius:4px; '
                'font-size:11px; font-weight:700; color:#92400E; background:#FEF3C7; border:1px solid #FCD34D;">'
                "本地規則補摘</span>"
                if is_local_patch
                else ""
            )
            pts_lis = []
            for p in (sec.get("points") or []):
                src_html = _render_item_sources_html(p.get("sources") or [], p.get("citation_status", "unverified"))
                pts_lis.append(f'<li style="margin-bottom:6px; line-height:1.6;">{_esc(p.get("text"))}{src_html}</li>')
            sec_blocks.append(
                f'<div style="margin-bottom:10px; padding:8px 10px; background:{"#FFFDF5" if is_local_patch else "#FFFFFF"}; '
                f'border:1px solid {"#FCD34D" if is_local_patch else "#E2E8F0"}; border-radius:6px;">'
                f'<div style="font-size:13.5px; font-weight:700; color:#0F172A; margin-bottom:4px;">{_esc(stitle)}{patch_badge}</div>'
                f'<ul style="margin:4px 0 0 18px; font-size:13px; color:#1E293B;">{"".join(pts_lis)}</ul>'
                "</div>"
            )
        parts.append(
            '<div class="sf-note-section" data-section="section_highlights" style="margin-bottom:14px;">'
            '<h4 style="margin:0 0 8px 0; font-size:14.5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">各章節重點</h4>'
            f'{"".join(sec_blocks)}'
            "</div>"
        )

    # 4. 核心觀念與定義（含白話解釋、核心原理、使用情境、相關概念、實例）
    concepts = structured.get("core_concepts") or []
    if concepts:
        c_blocks = []
        for c in concepts:
            src_html = _render_item_sources_html(
                c.get("sources") or [],
                c.get("citation_status", "unverified"),
                c.get("support_type", "material_direct"),
            )
            c_def_str = str(c.get("definition") or "").strip()
            c_prin_str = str(c.get("core_principle") or "").strip()
            extras = []
            if c.get("plain_explanation"):
                extras.append(f'<div><strong>白話解釋：</strong>{_esc(c["plain_explanation"])}</div>')
            if c_prin_str and c_prin_str != c_def_str:
                extras.append(f'<div><strong>核心原理：</strong>{_esc(c_prin_str)}</div>')
            if c.get("usage_context"):
                extras.append(f'<div><strong>使用情境：</strong>{_esc(c["usage_context"])}</div>')
            if c.get("related_concepts"):
                extras.append(f'<div><strong>相關概念：</strong>{_esc("、".join(c["related_concepts"]))}</div>')
            if c.get("example"):
                extras.append(f'<div><strong>教材實例：</strong>{_esc(c["example"])}</div>')
            extra_html = (
                f'<div style="margin-top:4px; font-size:12.5px; color:#475569; line-height:1.55;">{"".join(extras)}</div>'
                if extras
                else ""
            )
            c_blocks.append(
                '<div style="padding:8px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; margin-bottom:6px;">'
                f'<div style="font-size:13px; color:#0F172A; line-height:1.6;"><strong>{_esc(c.get("term"))}</strong>：{_esc(c.get("definition"))}{src_html}</div>'
                f"{extra_html}</div>"
            )
        parts.append(
            '<div class="sf-note-section" data-section="core_concepts" style="margin-bottom:14px;">'
            '<h4 style="margin:0 0 6px 0; font-size:14.5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">核心觀念與定義</h4>'
            f'{"".join(c_blocks)}'
            "</div>"
        )

    # 4b. 概念關聯
    rels = structured.get("concept_relationships") or []
    if rels:
        rel_lis = []
        for r in rels:
            src_html = _render_item_sources_html(
                r.get("sources") or [],
                r.get("citation_status", "unverified"),
                r.get("support_type", "material_direct"),
            )
            rel_lis.append(
                f'<li style="margin-bottom:5px; line-height:1.6;"><strong>{_esc(r.get("from_concept"))} → {_esc(r.get("to_concept"))}</strong>：'
                f'{_esc(r.get("relationship"))}{src_html}</li>'
            )
        parts.append(
            '<div class="sf-note-section" data-section="concept_relationships" style="margin-bottom:14px;">'
            '<h4 style="margin:0 0 6px 0; font-size:14.5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">概念關聯與知識脈絡</h4>'
            f'<ul style="margin:4px 0 0 18px; font-size:13px; color:#1E293B;">{"".join(rel_lis)}</ul>'
            "</div>"
        )

    # 5. 重要公式（區分公式類型、符號意義、適用條件、使用時機、計算步驟與例題）
    formulas = structured.get("important_formulas") or []
    if formulas:
        f_blocks = []
        for f in formulas:
            src_html = _render_item_sources_html(
                f.get("sources") or [],
                f.get("citation_status", "unverified"),
                f.get("support_type", "material_direct"),
            )
            ft_lbl = _FORMULA_TYPE_LABELS.get(str(f.get("formula_type") or ""), "")
            ft_badge = (
                f'<span style="display:inline-block; margin-right:6px; padding:1px 6px; border-radius:4px; '
                f'font-size:11px; color:#334155; background:#E2E8F0;">{_esc(ft_lbl)}</span>'
                if ft_lbl
                else ""
            )
            meta_rows = []
            if f.get("symbol_notes"):
                meta_rows.append(f'<div><strong>符號說明：</strong>{_esc(f["symbol_notes"])}</div>')
            if f.get("applicability"):
                meta_rows.append(f'<div><strong>適用條件：</strong>{_esc(f["applicability"])}</div>')
            if f.get("when_to_use"):
                meta_rows.append(f'<div><strong>使用時機：</strong>{_esc(f["when_to_use"])}</div>')
            if f.get("calculation_steps"):
                steps_li = "".join(f"<li>{_esc(s)}</li>" for s in f["calculation_steps"])
                meta_rows.append(f'<div><strong>計算步驟：</strong><ol style="margin:2px 0 0 18px; padding:0;">{steps_li}</ol></div>')
            if f.get("worked_example"):
                meta_rows.append(f'<div><strong>計算範例：</strong>{_esc(f["worked_example"])}</div>')
            f_status = str(f.get("formula_status") or "verified")
            f_name = str(f.get("name") or "").strip()
            if f_status == "pending_confirmation":
                formula_expr_html = (
                    (f'<strong style="color:#0F172A; margin-right:6px;">{_esc(f_name)}</strong>' if f_name else "")
                    + '<span class="sf-note-formula-pending" style="display:inline-block; margin-right:6px; padding:1px 7px; border-radius:4px; '
                    'font-size:11px; font-weight:700; color:#9A3412; background:#FFEDD5; border:1px solid #FDBA74;">待確認公式</span>'
                    + f'<span style="font-size:12.5px; color:#7C2D12;">{_esc(f.get("formula"))}</span>'
                )
            else:
                latex_src = str(f.get("formula_latex") or f.get("formula") or "")
                fmt = format_formula_html(latex_src, str(f.get("formula") or ""), rich_fractions=True)
                name_prefix = (
                    f'<strong style="color:#0F172A; margin-right:6px;">{_esc(f_name)}：</strong>'
                    if (f_name and f_name not in latex_src)
                    else ""
                )
                formula_expr_html = (
                    f'{name_prefix}<span class="sf-note-formula-rendered" '
                    f'style="display:inline-block; font-size:14px; color:#0F172A; background:#EEF2FF; '
                    f'padding:3px 9px; border-radius:5px;">{fmt["html"]}</span>'
                )
            f_blocks.append(
                '<div style="padding:9px 11px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; margin-bottom:7px;">'
                f'<div>{ft_badge}{formula_expr_html}{src_html}</div>'
                f'<div style="font-size:12.5px; color:#475569; margin-top:5px; line-height:1.6;">{"".join(meta_rows)}</div></div>'
            )
        parts.append(
            '<div class="sf-note-section" data-section="important_formulas" style="margin-bottom:14px;">'
            '<h4 style="margin:0 0 6px 0; font-size:14.5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">重要公式</h4>'
            f'{"".join(f_blocks)}'
            "</div>"
        )

    # 5b. 符號與事件定義（獨立區塊，不與數學公式混雜）
    sym_defs = structured.get("symbol_definitions") or []
    if sym_defs:
        sd_lis = []
        for sd in sym_defs:
            src_html = _render_item_sources_html(sd.get("sources") or [], sd.get("citation_status", "unverified"))
            sd_lis.append(
                f'<li style="margin-bottom:4px; color:#334155;">'
                f'<code style="color:#0F172A; background:#E2E8F0; padding:1px 6px; border-radius:4px; font-weight:600;">{_esc(sd.get("symbol"))}</code>：{_esc(sd.get("meaning"))}{src_html}</li>'
            )
        parts.append(
            '<details class="sf-note-section" data-section="symbol_definitions" style="margin-bottom:14px; padding:8px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">'
            f'<summary style="cursor:pointer; font-size:13.5px; font-weight:700; color:#334155;">符號與事件定義（共 {len(sym_defs)} 項，與公式分開整理）</summary>'
            f'<ul style="margin:6px 0 0 18px; font-size:12.5px; color:#334155;">{"".join(sd_lis)}</ul>'
            "</details>"
        )

    # 6. 例題與應用（問題、相關概念、方法依據、解題步驟、計算結果、常見錯誤）
    examples = structured.get("examples_and_applications") or []
    if examples:
        ex_blocks = []
        for ex in examples:
            src_html = _render_item_sources_html(
                ex.get("sources") or [],
                ex.get("citation_status", "unverified"),
                ex.get("support_type", "material_direct"),
            )
            ex_rows = []
            if ex.get("related_concepts"):
                ex_rows.append(f'<div><strong>涉及概念：</strong>{_esc("、".join(ex["related_concepts"]))}</div>')
            if ex.get("method_rationale"):
                ex_rows.append(f'<div><strong>方法依據：</strong>{_esc(ex["method_rationale"])}</div>')
            if ex.get("solution_steps"):
                st_li = "".join(f"<li>{_esc(s)}</li>" for s in ex["solution_steps"])
                ex_rows.append(f'<div><strong>解題步驟：</strong><ol style="margin:2px 0 0 18px; padding:0;">{st_li}</ol></div>')
            if ex.get("result"):
                ex_rows.append(f'<div><strong>計算結果：</strong>{_esc(ex["result"])}</div>')
            if ex.get("common_mistakes"):
                ex_rows.append(f'<div style="color:#9A3412;"><strong>常見錯誤：</strong>{_esc(ex["common_mistakes"])}</div>')
            ex_blocks.append(
                '<div style="padding:8px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; margin-bottom:6px;">'
                f'<div style="font-size:13px; color:#0F172A; line-height:1.6;"><strong>{_esc(ex.get("title"))}</strong>：{_esc(ex.get("description"))}{src_html}</div>'
                f'<div style="font-size:12.5px; color:#475569; margin-top:4px; line-height:1.55;">{"".join(ex_rows)}</div></div>'
            )
        parts.append(
            '<div class="sf-note-section" data-section="examples_and_applications" style="margin-bottom:14px;">'
            '<h4 style="margin:0 0 6px 0; font-size:14.5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">範例與應用</h4>'
            f'{"".join(ex_blocks)}'
            "</div>"
        )

    # 7. 易混淆觀念（具象 A vs B 比較）
    miscs = structured.get("common_misconceptions") or []
    if miscs:
        mc_blocks = []
        for mc in miscs:
            src_html = _render_item_sources_html(
                mc.get("sources") or [],
                mc.get("citation_status", "unverified"),
                mc.get("support_type", "material_direct"),
            )
            head = (
                f"{mc['concept_a']} vs {mc['concept_b']}"
                if (mc.get("concept_a") and mc.get("concept_b"))
                else str(mc.get("misconception") or "易混淆觀念")
            )
            mc_rows = []
            if mc.get("definition_difference"):
                mc_rows.append(f'<div><strong>定義差異：</strong>{_esc(mc["definition_difference"])}</div>')
            elif mc.get("clarification"):
                mc_rows.append(f'<div><strong>核心差異：</strong>{_esc(mc["clarification"])}</div>')
            if mc.get("applicability_difference"):
                mc_rows.append(f'<div><strong>適用情境：</strong>{_esc(mc["applicability_difference"])}</div>')
            if mc.get("how_to_distinguish"):
                mc_rows.append(f'<div><strong>判斷方式：</strong>{_esc(mc["how_to_distinguish"])}</div>')
            if mc.get("comparison_example"):
                mc_rows.append(f'<div><strong>比較例子：</strong>{_esc(mc["comparison_example"])}</div>')
            if mc.get("common_mistake"):
                mc_rows.append(f'<div><strong>常見誤解：</strong>{_esc(mc["common_mistake"])}</div>')
            mc_blocks.append(
                '<div style="padding:8px 10px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:6px; margin-bottom:6px;">'
                f'<div style="font-size:13px; font-weight:700; color:#92400E;">{_esc(head)}{src_html}</div>'
                f'<div style="font-size:12.5px; color:#451A03; margin-top:4px; line-height:1.55;">{"".join(mc_rows)}</div></div>'
            )
        parts.append(
            '<div class="sf-note-section" data-section="common_misconceptions" style="margin-bottom:14px;">'
            '<h4 style="margin:0 0 6px 0; font-size:14.5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">常見錯誤觀念與易混淆比較</h4>'
            f'{"".join(mc_blocks)}'
            "</div>"
        )

    # 8. 未驗證來源精簡提醒（底層 source_citations 完整保留於資料模型供追溯，不再於頁尾列出冗長逐頁來源表）
    unverified_cnt = int(structured.get("unverified_items_count") or 0)
    if unverified_cnt > 0:
        parts.append(
            f'<div style="margin-top:6px; padding:6px 10px; background:#FFEDD5; border:1px solid #FDBA74; '
            f'border-radius:6px; font-size:12px; color:#9A3412;">提醒：本筆記有 {unverified_cnt} 筆項目未能驗證對應教材來源，已標示為待確認。</div>'
        )

    return "".join(parts)


def render_note_detail_html(
    bundle: Optional[Dict[str, Any]],
    *,
    markdown_renderer: Optional[Callable[[Optional[str]], str]] = None,
) -> str:
    """渲染單筆完整教材重點筆記（包含狀態橫幅、部分失敗明示、使用者編輯安全 Markdown 與結構化來源對照）"""
    if bundle is None:
        return (
            '<div class="sf-note-empty" style="padding:24px; text-align:center; background:#F8FAFC; '
            'border:1px dashed #CBD5E1; border-radius:10px; color:#64748B; font-size:13.5px;">'
            "尚未選取或建立教材重點筆記。請於上方勾選教材後點擊「開始整理教材重點」，或於下方筆記列表點選已保存筆記。"
            "</div>"
        )

    note = bundle["note"]
    sc = bundle.get("structured_content") or {}
    edited = bundle.get("user_edited_content")
    ai_info = note.get("ai_info") or {}
    gen_mode = str(note.get("generation_mode") or "local_rule_fallback")
    gen_status = str(note.get("generation_status") or "completed")
    gen_notice = str(note.get("generation_notice") or "").strip()

    display_title = (
        str(edited.get("title") or "").strip()
        if isinstance(edited, dict) and str(edited.get("title") or "").strip()
        else str(note.get("title") or "未命名教材筆記")
    )

    # 狀態提醒橫幅（嚴格區分完整成功／部分完成／雲端失敗降級／無金鑰草稿）
    if gen_mode == "cloud_ai":
        banner_level = "success"
    elif gen_status == "local_fallback_api_error":
        banner_level = "error"
        fb_reason = str(note.get("fallback_reason") or "").strip() or "無法取得詳細錯誤"
        if fb_reason not in (gen_notice or ""):
            gen_notice = f"{gen_notice}（原因：{fb_reason}）" if gen_notice else f"雲端 AI 呼叫失敗，已降級為本地基礎文字草稿（原因：{fb_reason}）。"
    elif gen_mode in ("cloud_ai_partial", "local_rule_fallback"):
        banner_level = "warning"
    else:
        banner_level = "info"
    notice_banner = _render_notice_html(gen_notice, level=banner_level) if gen_notice else ""

    # 部分批次失敗細節明示（絕不隱藏）
    failed_details = ai_info.get("failed_batch_details") or []
    failed_html = ""
    if failed_details or ai_info.get("synthesis_error"):
        f_lis = "".join(
            f"<li>第 {d.get('batch_index')} 批（{_esc(d.get('unit_range'))}）：{_esc(d.get('error'))} — 已以本地規則補摘並標記於下方。</li>"
            for d in failed_details
        )
        syn_li = (
            f"<li>階層式總彙整失敗（{_esc(ai_info.get('synthesis_error'))}）— 已改為保留各批已驗證重點的確定性合併結果。</li>"
            if ai_info.get("synthesis_error")
            else ""
        )
        failed_html = (
            '<div class="sf-note-partial-warning" style="padding:10px 12px; margin:8px 0; '
            'background:#FFFBEB; border:1px solid #FCD34D; border-radius:8px; font-size:12.5px; color:#92400E;">'
            '<strong>部分批次／彙整異常明細（請注意非完整雲端 AI 整理）：</strong>'
            f'<ul style="margin:4px 0 0 18px;">{f_lis}{syn_li}</ul></div>'
        )

    edited_badge = (
        '<span style="display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; '
        'font-weight:700; color:#4338CA; background:#EEF2FF; border:1px solid #C7D2FE;">使用者已編輯</span>'
        if note.get("is_user_edited")
        else ""
    )
    pending_badge = (
        '<span style="display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; '
        'font-weight:700; color:#9A3412; background:#FFEDD5; border:1px solid #FDBA74;">有待確認的重新整理版本</span>'
        if note.get("has_pending_refresh")
        else ""
    )

    meta_bits = [
        f"版本 v{note.get('current_version', 1)}",
        f"科目：{note.get('subject_name') or '未指定'}",
        f"範圍：{note.get('scope_label') or '教材整理'}",
        f"關聯教材：{len(note.get('material_ids') or [])} 份",
        f"批次：{ai_info.get('successful_batches', 0)}/{ai_info.get('batch_count', 0)} 批雲端成功",
    ]
    updated_html = render_local_time_html(note.get("updated_at"))

    structured_html = _render_structured_sections_html(
        sc, is_partial_or_fallback=(gen_mode != "cloud_ai")
    )

    if isinstance(edited, dict) and str(edited.get("markdown") or "").strip():
        if markdown_renderer is None:
            rendered_user_md = render_doc_markdown_html(edited["markdown"], for_pdf=False)
        else:
            rendered_user_md = markdown_renderer(edited["markdown"])
        edit_note_line = (
            f'<div style="font-size:12px; color:#64748B; margin-bottom:8px;">編輯備註：{_esc(edited.get("edit_note"))}（{render_local_time_html(edited.get("edited_at"))}）</div>'
            if edited.get("edit_note")
            else ""
        )
        body_html = (
            '<div class="sf-note-user-edited-view" style="padding:12px 14px; background:#FFFFFF; '
            'border:1px solid #C7D2FE; border-radius:8px; margin-top:8px;">'
            '<div style="font-size:12.5px; font-weight:700; color:#4338CA; margin-bottom:4px;">目前顯示：使用者編輯版本（受版本保護，重新整理不會自動覆蓋）</div>'
            f"{edit_note_line}"
            f'<div class="sf-md-body">{rendered_user_md}</div>'
            "</div>"
            '<details style="margin-top:12px;">'
            '<summary style="cursor:pointer; font-size:13px; font-weight:600; color:#1E40AF;">展開查看原始結構化筆記與逐條來源對照</summary>'
            f'<div style="margin-top:8px; padding:12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">{structured_html}</div>'
            "</details>"
        )
    else:
        body_html = (
            '<div class="sf-note-structured-view" style="margin-top:10px; padding:12px 14px; '
            'background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">'
            f"{structured_html}</div>"
        )

    return (
        f'<div class="sf-note-detail" data-note-id="{_esc(note["note_id"])}" '
        f'data-version="{note.get("current_version", 1)}" '
        f'data-generation-mode="{_esc(gen_mode)}">'
        '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">'
        f'<h3 style="margin:0; font-size:17px; color:#0F172A;">{_esc(display_title)}</h3>'
        f'<div style="display:flex; gap:6px; flex-wrap:wrap; align-items:center;">'
        f'{_render_generation_badge_html(gen_mode, gen_status)}{edited_badge}{pending_badge}</div>'
        "</div>"
        f'<div style="font-size:12px; color:#64748B; margin-bottom:6px;">{_esc(" ｜ ".join(meta_bits))} ｜ 更新：{updated_html}</div>'
        f"{notice_banner}{failed_html}{body_html}"
        "</div>"
    )


def render_pending_refresh_diff_html(bundle: Optional[Dict[str, Any]]) -> str:
    """呈現「目前使用者編輯版本」與「待確認重新整理版本」的差異對照 HTML"""
    if not isinstance(bundle, dict) or not isinstance(bundle.get("pending_refresh"), dict):
        return ""

    note = bundle["note"]
    pending = bundle["pending_refresh"]
    edited = bundle.get("user_edited_content") or {}
    cur_md = str(edited.get("markdown") or (bundle.get("structured_content") or {}).get("markdown_snapshot") or "")
    new_sc = pending.get("structured_content") or {}
    new_md = str(new_sc.get("markdown_snapshot") or render_structured_note_markdown(new_sc, title=pending.get("title") or note["title"]))

    diff_lines = list(
        difflib.unified_diff(
            cur_md.splitlines(),
            new_md.splitlines(),
            fromfile=f"目前保留版本 (v{note.get('current_version', 1)} 使用者編輯)",
            tofile=f"待確認新整理版本 ({pending.get('generation_mode')})",
            lineterm="",
            n=2,
        )
    )
    if diff_lines:
        rendered_diff: List[str] = []
        for ln in diff_lines[:120]:
            if ln.startswith("+") and not ln.startswith("+++"):
                style = "background:#DCFCE7; color:#166534;"
            elif ln.startswith("-") and not ln.startswith("---"):
                style = "background:#FEE2E2; color:#991B1B;"
            elif ln.startswith("@@"):
                style = "background:#EFF6FF; color:#1E40AF; font-weight:600;"
            else:
                style = "color:#334155;"
            rendered_diff.append(f'<div style="padding:1px 6px; font-family:monospace; font-size:12px; white-space:pre-wrap; {style}">{_esc(ln)}</div>')
        diff_body = "".join(rendered_diff)
    else:
        diff_body = '<div style="font-size:12px; color:#64748B; padding:6px;">兩版本文字內容無顯著差異。</div>'

    return (
        '<div class="sf-note-pending-diff" style="padding:12px 14px; background:#FFFBEB; '
        'border:1px solid #F59E0B; border-radius:8px; margin:10px 0;">'
        '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">'
        '<strong style="font-size:14px; color:#92400E;">待確認的重新整理版本（已保護您的編輯內容，尚未覆蓋）</strong>'
        f'{_render_generation_badge_html(pending.get("generation_mode", "local_rule_fallback"), pending.get("generation_status", "completed"))}'
        "</div>"
        f'<div style="font-size:12px; color:#78350F; margin-bottom:8px;">'
        f'產生時間：{render_local_time_html(pending.get("generated_at"))} ｜ '
        f'新版本已驗證來源數：{len(new_sc.get("source_citations") or [])} 筆 ｜ '
        f'提示：{_esc(pending.get("generation_notice") or "")}</div>'
        '<div style="max-height:260px; overflow-y:auto; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; padding:6px;">'
        f"{diff_body}</div>"
        "</div>"
    )


class StudyNotesUIController:
    """教材重點整理與筆記管理 UI 控制器（純 Python，與 Gradio 解耦、便於完整單元測試）"""

    def __init__(
        self,
        *,
        study_note_service: Optional[StudyNoteService] = None,
        workspace_service: Optional[Any] = None,
        taxonomy_service: Optional[Any] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        owner_user_id: Optional[str] = None,
        ai_session_store: Optional[Any] = None,
    ) -> None:
        self.workspace_service = workspace_service
        self.taxonomy_service = taxonomy_service
        self.materials_loader = materials_loader or MaterialService.get_all_materials
        self.ai_session_store = ai_session_store
        self.owner_user_id: Optional[str] = (
            str(owner_user_id).strip() if owner_user_id is not None and str(owner_user_id).strip() else None
        )
        if study_note_service is not None:
            self.note_service = study_note_service
            if self.workspace_service is None:
                self.workspace_service = getattr(study_note_service, "_workspace_service", None)
            if self.taxonomy_service is None:
                self.taxonomy_service = getattr(study_note_service, "_taxonomy_service", None)
        else:
            self.note_service = StudyNoteService(
                workspace_service=self.workspace_service,
                taxonomy_service=self.taxonomy_service,
                materials_loader=self.materials_loader,
            )
        self._scoped_note_services: Dict[str, StudyNoteService] = {}

    def resolve_user_services(
        self,
        auth_identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> Tuple[StudyNoteService, str]:
        """依伺服器端 auth_identity 建立專屬 StudyNoteService（含 MKP 知識包目錄）與 owner_user_id。"""
        from src.data.user_storage_context import UserStorageContext
        from src.data.study_note_repository import JsonStudyNoteRepository
        from src.data.material_knowledge_repository import JsonMaterialKnowledgeRepository
        from src.data.material_knowledge_service import MaterialKnowledgeService

        ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=base_data_dir)
        notes_dir = ctx.get_path("study_notes", ensure_dir=True)
        mkp_dir = ctx.get_path("knowledge_packs", ensure_dir=True)
        ws_dir = ctx.get_path("workspaces", ensure_dir=True)
        svc = self._scoped_note_services.get(ctx.root_dir)
        if svc is None:
            from src.data.workspace_repository import JsonWorkspaceRepository
            from src.data.workspace_service import WorkspaceService
            user_ws_svc = WorkspaceService(repository=JsonWorkspaceRepository(storage_dir=ws_dir))
            mkp_repo = JsonMaterialKnowledgeRepository(storage_dir=mkp_dir)
            mkp_svc = MaterialKnowledgeService(
                repository=mkp_repo,
                workspace_service=user_ws_svc,
            )
            note_repo = JsonStudyNoteRepository(storage_dir=notes_dir)
            svc = StudyNoteService(
                repository=note_repo,
                workspace_service=user_ws_svc,
                taxonomy_service=self.taxonomy_service,
                knowledge_service=mkp_svc,
                materials_loader=self.materials_loader,
            )
            self._scoped_note_services[ctx.root_dir] = svc
        return svc, ctx.effective_owner_id

    def bind_for_identity(
        self,
        auth_identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> "StudyNotesUIController":
        """建立單次請求專屬的 Controller 複本（絕不覆寫共享單例狀態，避免多使用者併發污染）。"""
        svc, oid = self.resolve_user_services(auth_identity, base_data_dir=base_data_dir)
        return StudyNotesUIController(
            study_note_service=svc,
            workspace_service=getattr(svc, "_workspace_service", None),
            taxonomy_service=self.taxonomy_service,
            materials_loader=self.materials_loader,
            owner_user_id=oid,
            ai_session_store=self.ai_session_store,
        )

    def _resolve_ai_params(self, ai_session_id: Optional[str] = None) -> Dict[str, Any]:
        if self.ai_session_store is not None:
            return self.ai_session_store.resolve_call_params(ai_session_id)
        return {"ai_source": "platform", "provider": None, "model": None, "personal_key": None}

    def render_shared_ai_banner_html(self, ai_session_id: Optional[str] = None) -> str:
        """生成前明確呈現本次教材重點整理實際會使用的 AI 引擎、供應商與模型；無雲端 AI 時明確提醒將產生本地基礎文字草稿。"""
        ai_params = self._resolve_ai_params(ai_session_id)
        ai_source = ai_params.get("ai_source") or "platform"
        source_label = "個人 AI（工作階段設定）" if ai_source == "personal" else "平台 AI"
        try:
            rt = LLMClient.resolve_runtime_config(
                ai_source=ai_source,
                provider=ai_params.get("provider") if ai_source == "personal" else None,
                model=ai_params.get("model") if ai_source == "personal" else None,
                personal_key=ai_params.get("personal_key") if ai_source == "personal" else None,
            )
        except Exception as exc:
            safe_cfg_err = LLMClient.sanitize_error_message(
                exc,
                secret_key=ai_params.get("personal_key"),
                default_message="AI 服務設定無效",
            )
            rt = {"has_key": False, "provider": "local", "model": "local-rules", "config_error": safe_cfg_err}

        if rt.get("has_key"):
            prov = str(rt.get("provider") or "").strip()
            mdl = str(rt.get("model") or "").strip()
            cap = LLMClient.get_model_capability(prov, mdl)
            vis_txt = "支援圖片／投影片視覺解析" if cap.get("supports_vision") else "純文字模式（不含圖片視覺解析）"
            return (
                '<div class="sf-note-engine-banner" data-engine-ready="true" '
                f'data-provider="{_esc(prov)}" data-model="{_esc(mdl)}" '
                'style="margin-bottom:10px; padding:10px 14px; border-radius:8px; '
                'background:#F0FDF4; border:1px solid #86EFAC; color:#166534; font-size:12.5px; line-height:1.55;">'
                f'<strong>本次整理引擎：雲端 AI 深度理解（{_esc(source_label)}）</strong> ｜ '
                f'供應商：<code>{_esc(prov)}</code> ｜ 模型：<code>{_esc(mdl)}</code> ｜ {_esc(vis_txt)}'
                "</div>"
            )

        cfg_err = str(rt.get("config_error") or "").strip()
        if cfg_err:
            return (
                '<div class="sf-note-engine-banner" data-engine-ready="false" data-engine-reason="config_error" '
                'style="margin-bottom:10px; padding:10px 14px; border-radius:8px; '
                'background:#FEF2F2; border:1px solid #FECACA; color:#991B1B; font-size:12.5px; line-height:1.55;">'
                f'<strong>本次整理引擎：本地基礎文字草稿（{_esc(source_label)}設定異常）</strong><br/>'
                f'原因：{_esc(cfg_err)}。目前點擊「開始整理教材重點」只會產生<strong>本地基礎文字草稿</strong>，'
                "不具備圖片視覺理解與深度語意整理能力；請修正設定或至左側「個人設定」改用個人 AI。"
                "</div>"
            )

        has_inactive_personal_key = False
        if ai_source != "personal" and self.ai_session_store is not None:
            try:
                has_inactive_personal_key = bool(self.ai_session_store.get_public_status(ai_session_id).get("has_personal_key"))
            except Exception:
                has_inactive_personal_key = False
        extra_inactive_hint = (
            "<br/>偵測到您已暫存個人 API Key，但目前服務來源仍為「平台 AI」；請至左側「個人設定」切換為「個人 AI」並套用。"
            if has_inactive_personal_key
            else ""
        )

        return (
            '<div class="sf-note-engine-banner" data-engine-ready="false" data-engine-reason="no_key" '
            'style="margin-bottom:10px; padding:10px 14px; border-radius:8px; '
            'background:#FFFBEB; border:1px solid #FCD34D; color:#92400E; font-size:12.5px; line-height:1.55;">'
            f'<strong>本次整理引擎：本地基礎文字草稿（尚未啟用雲端 AI · {_esc(source_label)}無可用金鑰）</strong><br/>'
            "目前點擊「開始整理教材重點」僅會產生<strong>本地基礎文字草稿</strong>，不具備圖片／投影片截圖視覺理解與跨頁深度語意整理能力；"
            "若需正式高品質講義，請先至左側「個人設定」輸入個人 API Key 並啟用個人 AI（或設定平台環境金鑰）。"
            f"{extra_inactive_hint}"
            "</div>"
        )

    def get_accessible_materials(self) -> List[Dict[str, Any]]:
        """單一教材來源：直接取得目前登入使用者／訪客工作階段可存取的全部教材，依科目與名稱穩定排序。"""
        raw_mats = [m for m in (self.materials_loader() or []) if isinstance(m, dict)]
        valid_mats: List[Dict[str, Any]] = []
        seen_ids = set()
        for m in raw_mats:
            mid = str(m.get("material_id") or "").strip()
            if not mid or mid in seen_ids:
                continue
            seen_ids.add(mid)
            valid_mats.append(m)

        def _sort_key(m: Dict[str, Any]) -> Tuple[int, str, str]:
            m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
            subj = str(m_tax.get("subject_name") or m.get("subject") or "").strip()
            title = str(m.get("title") or m.get("original_filename") or m.get("filename") or "").strip()
            return (0 if subj else 1, subj.lower(), title.lower())

        valid_mats.sort(key=_sort_key)
        return valid_mats

    def inspect_selected_materials(
        self,
        selected_material_ids: Optional[List[str]],
        *,
        accessible_materials: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """依所選教材本身的可靠中繼資料自動辨識科目、檢核跨科混雜並解析分類深度與章節選項。"""
        mats = accessible_materials if accessible_materials is not None else self.get_accessible_materials()
        mat_by_id = {str(m.get("material_id") or "").strip(): m for m in mats}
        clean_ids = [str(x).strip() for x in (selected_material_ids or []) if str(x).strip()]
        chosen = [mat_by_id[mid] for mid in clean_ids if mid in mat_by_id]
        missing_ids = [mid for mid in clean_ids if mid not in mat_by_id]

        analysis = StudyNoteService.analyze_materials_subjects(
            chosen, taxonomy_service=self.taxonomy_service
        )
        detected_subject = analysis["subject_name"]
        resolved_sid = analysis["subject_id"]
        taxonomy_depth = "simple"
        chapter_choices: List[Tuple[str, str]] = [("不限定章節（整理所選教材全部）", CHAPTER_NONE_VAL)]
        show_chapter_selector = False

        if analysis["valid"] and detected_subject and self.taxonomy_service is not None:
            try:
                resolver = TaxonomyResolver(self.taxonomy_service)
                s_res = resolver.resolve_subject(detected_subject, workspace_id=None)
                if s_res.get("matched"):
                    resolved_sid = resolved_sid or s_res.get("subject_id")
                    taxonomy_depth = str(s_res.get("taxonomy_depth") or "simple")
            except Exception:
                taxonomy_depth = "simple"

        if analysis["valid"] and taxonomy_depth in ("chapter", "full") and resolved_sid and self.taxonomy_service is not None:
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

        if not mats:
            depth_hint_html = (
                '<div style="font-size:12px; color:#64748B; padding:6px 10px; background:#F8FAFC; '
                'border:1px solid #E2E8F0; border-radius:6px;">目前尚無可用教材，請先於左側「教材管理」上傳教材。</div>'
            )
        elif not chosen:
            depth_hint_html = (
                '<div style="font-size:12px; color:#475569; padding:6px 10px; background:#F8FAFC; '
                'border:1px solid #E2E8F0; border-radius:6px;">請勾選上方一份或多份同一科目的教材，系統將自動辨識科目與分類深度（不可混選不同科目）。</div>'
            )
        elif not analysis["valid"]:
            depth_hint_html = _render_notice_html(analysis["error_message"], "error")
        elif not detected_subject:
            depth_hint_html = (
                '<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; color:#475569; '
                'padding:6px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">'
                f'{format_depth_badge_html("simple")}'
                "<span>已選取教材尚未設定科目資訊，將直接依簡易模式整理（建議可於「教材管理」補填科目以利自動分組）。</span></div>"
            )
        elif taxonomy_depth == "simple":
            depth_hint_html = (
                '<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; color:#475569; '
                'padding:6px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">'
                f'<strong>自動辨識科目：{_esc(detected_subject)}</strong>'
                f'{format_depth_badge_html("simple")}'
                "<span>簡易模式無需建立或選擇章節，可直接整理重點。</span></div>"
            )
        elif show_chapter_selector:
            depth_hint_html = (
                '<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; color:#475569; '
                'padding:6px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">'
                f'<strong>自動辨識科目：{_esc(detected_subject)}</strong>'
                f'{format_depth_badge_html(taxonomy_depth)}'
                "<span>可選填指定正式章節，或維持「整份所選教材」直接整理。</span></div>"
            )
        else:
            depth_hint_html = (
                '<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:12px; color:#475569; '
                'padding:6px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px;">'
                f'<strong>自動辨識科目：{_esc(detected_subject)}</strong>'
                f'{format_depth_badge_html(taxonomy_depth)}'
                "<span>此科目尚未建立正式章節，仍可直接整理整份教材或手動輸入章節名稱。</span></div>"
            )

        return {
            "chosen_materials": chosen,
            "missing_ids": missing_ids,
            "valid": analysis["valid"] and not missing_ids,
            "is_mixed": analysis["is_mixed"],
            "detected_subject": detected_subject,
            "resolved_subject_id": resolved_sid,
            "detected_subjects": analysis["detected_subjects"],
            "error_message": analysis["error_message"],
            "taxonomy_depth": taxonomy_depth,
            "depth_hint_html": depth_hint_html,
            "chapter_choices": chapter_choices,
            "show_chapter_selector": show_chapter_selector,
        }

    def get_generation_form_options(
        self,
        selected_material_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """直接組裝當前使用者的教材勾選清單（依教材本身科目自動分組標示）與分類深度資訊。"""
        mats = self.get_accessible_materials()
        mat_choices: List[Tuple[str, str]] = []
        for m in mats:
            mid = str(m.get("material_id") or "").strip()
            if not mid:
                continue
            m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
            m_subj = str(m_tax.get("subject_name") or m.get("subject") or "").strip()
            subj_prefix = f"[{m_subj}] " if m_subj else "[未設定科目] "
            mtitle = str(m.get("title") or m.get("original_filename") or m.get("filename") or "未命名教材").strip()
            ft = str(m.get("file_type") or "").upper()
            ch_tag = str(m_tax.get("chapter_name") or m.get("chapter") or "").strip()
            extra = f" · {ch_tag}" if ch_tag else ""
            mat_choices.append((f"{subj_prefix}{mtitle} ({ft}{extra})", mid))

        valid_mids = {v for _, v in mat_choices}
        kept_selected = [mid for mid in (selected_material_ids or []) if mid in valid_mids]
        inspected = self.inspect_selected_materials(kept_selected, accessible_materials=mats)

        return {
            "material_choices": mat_choices,
            "selected_material_ids": kept_selected,
            "detected_subject": inspected["detected_subject"],
            "resolved_subject_id": inspected["resolved_subject_id"],
            "is_mixed_subjects": inspected["is_mixed"],
            "subject_validation_error": inspected["error_message"],
            "taxonomy_depth": inspected["taxonomy_depth"],
            "depth_hint_html": inspected["depth_hint_html"],
            "chapter_choices": inspected["chapter_choices"],
            "show_chapter_selector": inspected["show_chapter_selector"],
        }

    # ==================== 筆記列表與視圖建構 ====================

    def _format_note_list_choices(self, entries: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
        choices: List[Tuple[str, str]] = []
        for e in entries:
            nid = str(e.get("note_id") or "").strip()
            if not nid:
                continue
            mode_short = {
                "cloud_ai": "雲端AI",
                "cloud_ai_partial": "部分完成",
                "local_rule_fallback": "本地規則",
            }.get(str(e.get("generation_mode") or ""), "本地規則")
            flags: List[str] = [mode_short, f"v{e.get('current_version', 1)}"]
            if e.get("is_user_edited"):
                flags.append("已編輯")
            if e.get("has_pending_refresh"):
                flags.append("待確認重整")
            subj = str(e.get("subject_name") or "未指定")
            lbl = f"{e.get('title') or '未命名筆記'}（{subj} · {' / '.join(flags)} · {_fmt_time(e.get('updated_at'))}）"
            choices.append((lbl, nid))
        return choices

    def _format_version_choices(self, bundle: Optional[Dict[str, Any]]) -> List[Tuple[str, int]]:
        if not isinstance(bundle, dict):
            return []
        choices: List[Tuple[str, int]] = []
        for h in reversed(bundle.get("version_history") or []):
            ver = h.get("version")
            if isinstance(ver, int) and not isinstance(ver, bool):
                ctype = _VERSION_CHANGE_LABELS.get(str(h.get("change_type") or ""), str(h.get("change_type") or ""))
                summary = str(h.get("change_summary") or "").strip()
                lbl = f"v{ver} · {ctype} · {_fmt_time(h.get('created_at'))}" + (f"（{summary[:24]}）" if summary else "")
                choices.append((lbl, ver))
        return choices

    def build_panel_view(
        self,
        *,
        selected_material_ids: Optional[List[str]] = None,
        filter_material_id: Optional[str] = None,
        selected_note_id: Optional[str] = None,
        notice_html: str = "",
        include_editor_payload: bool = True,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        """建立完整教材重點整理面板狀態（直接基於當前使用者教材與筆記，無範圍／全域科目依賴）。"""
        form_opts = self.get_generation_form_options(selected_material_ids=selected_material_ids)
        accessible_mats = self.get_accessible_materials()

        all_user_notes = self.note_service.list_notes(
            include_all_workspaces=True,
            owner_user_id=self.owner_user_id,
        )

        # 依目前使用者可存取教材與既有筆記關聯教材建立篩選清單
        mat_title_map: Dict[str, str] = {}
        filter_mat_ids: List[str] = []
        for m in accessible_mats:
            mid = str(m.get("material_id") or "").strip()
            if not mid:
                continue
            m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
            m_subj = str(m_tax.get("subject_name") or m.get("subject") or "").strip()
            m_title = str(m.get("title") or m.get("original_filename") or m.get("filename") or mid).strip()
            mat_title_map[mid] = f"[{m_subj}] {m_title}" if m_subj else m_title
            if mid not in filter_mat_ids:
                filter_mat_ids.append(mid)
        for e in all_user_notes:
            for mid in e.get("material_ids") or []:
                s_mid = str(mid or "").strip()
                if s_mid and s_mid not in filter_mat_ids:
                    filter_mat_ids.append(s_mid)

        filter_material_choices: List[Tuple[str, str]] = [("全部教材", MATERIAL_ALL_FILTER_VAL)] + [
            (mat_title_map.get(mid, f"教材 {mid[:8]}"), mid) for mid in filter_mat_ids
        ]
        valid_fmats = {v for _, v in filter_material_choices}
        eff_fmat = filter_material_id if filter_material_id in valid_fmats else MATERIAL_ALL_FILTER_VAL

        listed_notes = self.note_service.list_notes(
            include_all_workspaces=True,
            owner_user_id=self.owner_user_id,
            material_id=None if eff_fmat == MATERIAL_ALL_FILTER_VAL else eff_fmat,
        )
        note_choices = self._format_note_list_choices(listed_notes)
        valid_nids = {v for _, v in note_choices}
        eff_nid = (
            selected_note_id
            if (selected_note_id and selected_note_id in valid_nids)
            else (note_choices[0][1] if note_choices else None)
        )

        bundle: Optional[Dict[str, Any]] = None
        if eff_nid:
            try:
                bundle = self.note_service.get_note(
                    eff_nid,
                    owner_user_id=self.owner_user_id,
                    enforce_workspace=False,
                )
            except StudyNoteServiceError:
                bundle = None
                eff_nid = None

        has_note = bundle is not None
        has_pending = bool(bundle and bundle["note"].get("has_pending_refresh") and bundle.get("pending_refresh"))
        has_failed_batches = bool(
            bundle and int((bundle["note"].get("ai_info") or {}).get("failed_batches") or 0) > 0
        )
        version_choices = self._format_version_choices(bundle)

        # 預填文件編輯器與完整講義檢視（有使用者編輯則顯示使用者最新修訂版，否則組裝乾淨完整講義 Markdown）
        edit_title = ""
        edit_markdown = ""
        handout_html = (
            '<div class="sf-note-empty" style="padding:26px; text-align:center; background:#F8FAFC; '
            'border:1px dashed #CBD5E1; border-radius:10px; color:#64748B; font-size:13.5px;">'
            "尚未選取或建立學習講義。請於上方勾選教材點擊「開始整理教材重點」，或於「已保存的教材筆記」清單中選取既有講義。"
            "</div>"
        )
        editor_surface_html = render_rich_document_editor_html("", enabled=False)
        detail_html = render_note_detail_html(None)
        if bundle is not None:
            edited = bundle.get("user_edited_content")
            if isinstance(edited, dict) and str(edited.get("title") or "").strip():
                edit_title = str(edited.get("title"))
            else:
                edit_title = str(bundle["note"]["title"])
            doc_body = render_study_note_document_html(bundle, for_pdf=True, clean_export=False)
            handout_html = (
                f"<style>{get_academic_document_css()}</style>"
                '<div class="sf-handout-paper" style="padding:24px 28px; background:#FFFFFF; '
                'border:1px solid #CBD5E1; border-radius:8px; box-shadow:0 1px 4px rgba(15,23,42,0.05);">'
                f"{doc_body}</div>"
            )
            detail_html = render_note_detail_html(bundle)
            if include_editor_payload:
                if isinstance(edited, dict) and str(edited.get("markdown") or "").strip():
                    edit_markdown = str(edited.get("markdown") or "")
                else:
                    edit_markdown = build_editable_handout_markdown(bundle) or str(
                        (bundle.get("structured_content") or {}).get("markdown_snapshot")
                        or render_structured_note_markdown(bundle.get("structured_content") or {}, title=edit_title)
                    )
                editor_surface_html = render_rich_document_editor_html(
                    markdown_to_editor_html(edit_markdown),
                    enabled=True,
                )
            else:
                # 整理剛完成時採輕量回傳，避免單次 SSE Payload 過大；使用者切換至編輯器分頁時再延遲載入
                edit_markdown = ""
                editor_surface_html = render_rich_document_editor_html(
                    "<p>已保存筆記，請點擊「載入／重新載入完整編輯內容」以開啟完整所見即所得編輯器。</p>",
                    enabled=False,
                )

        notes_meta_html = (
            f'<div style="font-size:12px; color:#64748B; margin:4px 0;">'
            f'已保存筆記：<strong>{len(listed_notes)}</strong> 筆</div>'
        )

        return {
            **form_opts,
            "filter_material_choices": filter_material_choices,
            "filter_material_value": eff_fmat,
            "note_choices": note_choices,
            "selected_note_id": eff_nid,
            "notes_meta_html": notes_meta_html,
            "bundle": bundle,
            "has_note": has_note,
            "has_pending_refresh": has_pending,
            "has_failed_batches": has_failed_batches,
            "handout_html": handout_html,
            "detail_html": detail_html,
            "pending_diff_html": render_pending_refresh_diff_html(bundle) if has_pending else "",
            "edit_title": edit_title,
            "edit_markdown": edit_markdown,
            "editor_surface_html": editor_surface_html,
            "version_choices": version_choices,
            "selected_version": version_choices[0][1] if version_choices else None,
            "notice_html": notice_html,
        }

    # ==================== 使用者動作處理（全部委派 StudyNoteService） ====================

    def handle_generate_note(
        self,
        *,
        selected_material_ids: Optional[List[str]],
        scope_mode: str = SCOPE_MODE_FULL,
        selected_chapter_id: Optional[str] = None,
        custom_chapter_name: str = "",
        page_start: Optional[Any] = None,
        page_end: Optional[Any] = None,
        custom_title: str = "",
        filter_material_id: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        ai_session_id: Optional[str] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        sel_mids = [str(x).strip() for x in (selected_material_ids or []) if str(x).strip()]
        if not sel_mids:
            return self.build_panel_view(
                selected_material_ids=[],
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html("請至少勾選一份要整理的教材。", "warning"),
            )

        inspected = self.inspect_selected_materials(sel_mids)
        if inspected["missing_ids"]:
            return self.build_panel_view(
                selected_material_ids=[m for m in sel_mids if m not in set(inspected["missing_ids"])],
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html("所選教材不在目前帳號的可存取教材範圍內，已拒絕整理。", "error"),
            )
        if not inspected["valid"]:
            return self.build_panel_view(
                selected_material_ids=sel_mids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html(inspected["error_message"], "error"),
            )

        chap_id_arg: Optional[str] = None
        chap_name_arg = ""
        page_range_arg: Optional[Tuple[int, int]] = None

        if scope_mode == SCOPE_MODE_CHAPTER:
            if selected_chapter_id and selected_chapter_id != CHAPTER_NONE_VAL:
                chap_id_arg = str(selected_chapter_id).strip()
            chap_name_arg = str(custom_chapter_name or "").strip()
            if not chap_id_arg and not chap_name_arg:
                return self.build_panel_view(
                    selected_material_ids=sel_mids,
                    filter_material_id=filter_material_id,
                    notice_html=_render_notice_html("選擇「指定章節範圍」時，請選取正式章節或輸入章節名稱。", "warning"),
                )
        elif scope_mode == SCOPE_MODE_PAGE_RANGE:
            try:
                if page_start in (None, "") or page_end in (None, ""):
                    raise ValueError("請填寫起始頁與結束頁")
                ps = int(page_start)
                pe = int(page_end)
                if ps < 1 or pe < ps:
                    raise ValueError("起始頁必須 >= 1 且結束頁不可小於起始頁")
                page_range_arg = (ps, pe)
            except (TypeError, ValueError) as exc:
                return self.build_panel_view(
                    selected_material_ids=sel_mids,
                    filter_material_id=filter_material_id,
                    notice_html=_render_notice_html(f"頁碼範圍設定有誤：{exc}", "warning"),
                )

        ai_params = self._resolve_ai_params(ai_session_id)
        try:
            res = self.note_service.generate_and_save_note(
                workspace_id=None,
                owner_user_id=self.owner_user_id,
                subject=inspected["detected_subject"],
                subject_id=inspected["resolved_subject_id"],
                chapter_id=chap_id_arg,
                chapter_name=chap_name_arg,
                material_ids=sel_mids,
                page_range=page_range_arg,
                title=str(custom_title or "").strip() or None,
                ai_source=ai_params["ai_source"],
                provider=ai_params["provider"],
                model=ai_params["model"],
                personal_key=ai_params["personal_key"],
                progress_callback=progress_callback,
            )
            nid = res["note_id"]
            note = res["bundle"]["note"]
            sc_out = res["bundle"].get("structured_content") or {}
            qr_out = sc_out.get("quality_report") or {}
            gmode = note["generation_mode"]
            gstatus = note.get("generation_status") or ""
            gnotice = str(note.get("generation_notice") or "").strip()
            if gmode == "cloud_ai":
                if qr_out.get("passed") is False:
                    lvl = "warning"
                    msg = f"已完成雲端 AI 教材整理並保存筆記「{note['title']}」，但品質檢查有部分項目待覆核，請檢視下方品質報告。"
                else:
                    lvl = "success"
                    msg = f"已完成雲端 AI 教材深度整理並保存筆記「{note['title']}」。"
            elif gmode == "cloud_ai_partial":
                lvl = "warning"
                msg = f"筆記「{note['title']}」已保存，但屬「部分完成」（部分知識單元雲端整理失敗，已保留成功單元並可獨立重試）。"
            elif gstatus == "local_fallback_api_error":
                lvl = "error"
                msg = f"雲端 AI 呼叫失敗，已降級產生「本地基礎文字草稿」並保存為「{note['title']}」。{gnotice}"
            elif gstatus == "local_fallback_config_error":
                lvl = "warning"
                msg = f"雲端 AI 設定異常，已降級產生「本地基礎文字草稿」並保存為「{note['title']}」。{gnotice}"
            else:
                lvl = "warning"
                msg = f"尚未啟用雲端 AI，本次已產生「本地基礎文字草稿」（不具備圖片視覺理解與深度語意整理能力）並保存為「{note['title']}」。"

            return self.build_panel_view(
                selected_material_ids=sel_mids,
                filter_material_id=MATERIAL_ALL_FILTER_VAL,
                selected_note_id=nid,
                notice_html=_render_notice_html(msg, lvl),
                include_editor_payload=False,
            )
        except StudyNoteServiceError as exc:
            return self.build_panel_view(
                selected_material_ids=sel_mids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html(f"教材重點整理失敗：{exc}", "error"),
            )
        except Exception as exc:
            logger.exception("[StudyNotes] handle_generate_note 未預期例外 (%s)", type(exc).__name__)
            friendly = _classify_study_note_exception(exc)
            return self.build_panel_view(
                selected_material_ids=sel_mids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html(f"教材重點整理失敗：{friendly}", "error"),
            )

    def handle_load_editor(self, selected_note_id: Optional[str]) -> Dict[str, Any]:
        """延遲載入指定筆記的完整編輯器 HTML 與 Markdown 原文（避免整理完成時一次回傳過大 Payload）。"""
        nid = str(selected_note_id or "").strip()
        if not nid:
            return {
                "edit_title": "",
                "edit_markdown": "",
                "editor_surface_html": render_rich_document_editor_html("", enabled=False),
                "has_note": False,
                "notice_html": _render_notice_html("請先選取或建立一份筆記後再開啟編輯器。", "warning"),
            }
        try:
            bundle = self.note_service.get_note(
                nid,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
        except StudyNoteServiceError as exc:
            return {
                "edit_title": "",
                "edit_markdown": "",
                "editor_surface_html": render_rich_document_editor_html("", enabled=False),
                "has_note": False,
                "notice_html": _render_notice_html(f"載入編輯器失敗：{exc}", "error"),
            }
        edited = bundle.get("user_edited_content")
        if isinstance(edited, dict) and str(edited.get("markdown") or "").strip():
            edit_title = str(edited.get("title") or bundle["note"]["title"])
            edit_markdown = str(edited.get("markdown") or "")
        else:
            edit_title = str(bundle["note"]["title"])
            edit_markdown = build_editable_handout_markdown(bundle) or str(
                (bundle.get("structured_content") or {}).get("markdown_snapshot")
                or render_structured_note_markdown(bundle.get("structured_content") or {}, title=edit_title)
            )
        return {
            "edit_title": edit_title,
            "edit_markdown": edit_markdown,
            "editor_surface_html": render_rich_document_editor_html(
                markdown_to_editor_html(edit_markdown),
                enabled=True,
            ),
            "has_note": True,
            "notice_html": "",
        }

    def handle_save_edit(
        self,
        *,
        note_id: Optional[str],
        edit_title: str,
        edit_markdown: str,
        edit_note: str = "",
        selected_material_ids: Optional[List[str]] = None,
        filter_material_id: Optional[str] = None,
        editor_html: Optional[str] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if not note_id:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html("請先選取一筆筆記再編輯。", "warning"),
            )
        effective_markdown = str(edit_markdown or "")
        if editor_html is not None and str(editor_html).strip():
            converted_md = editor_html_to_markdown(str(editor_html))
            if converted_md.strip():
                effective_markdown = converted_md
        try:
            res = self.note_service.edit_note(
                note_id,
                title=edit_title,
                edited_markdown=effective_markdown,
                edit_note=edit_note,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(
                    f"已保存您的學習講義編輯（版本 v{res['version']}；原始 AI 整理版本完整保留，後續重新整理亦不會自動覆蓋）。",
                    "success",
                ),
            )
        except StudyNoteServiceError as exc:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(f"儲存筆記編輯失敗：{exc}", "error"),
            )

    def handle_refresh_note(
        self,
        *,
        note_id: Optional[str],
        selected_material_ids: Optional[List[str]] = None,
        filter_material_id: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        ai_session_id: Optional[str] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if not note_id:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html("請先選取一筆筆記再重新整理。", "warning"),
            )
        ai_params = self._resolve_ai_params(ai_session_id)
        try:
            res = self.note_service.refresh_note(
                note_id,
                overwrite_user_edits=False,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
                ai_source=ai_params["ai_source"],
                provider=ai_params["provider"],
                model=ai_params["model"],
                personal_key=ai_params["personal_key"],
                progress_callback=progress_callback,
            )
            if res.get("requires_confirmation"):
                msg = (
                    "已完成重新整理，但偵測到您曾手動編輯此筆記，系統已完整保留您的編輯版本並將新結果暫存於「待確認差異對照」區。"
                    "請檢視差異後自行選擇「確認套用」或「保留原本編輯版本」。"
                )
                lvl = "warning"
            else:
                note_r = res["bundle"]["note"]
                gmode = note_r["generation_mode"]
                gstatus = note_r.get("generation_status") or ""
                gnotice = str(note_r.get("generation_notice") or "").strip()
                if gmode == "cloud_ai":
                    lvl = "success"
                    msg = f"已以雲端 AI 重新整理筆記並升級至版本 v{res['version']}（舊版本已保存於版本歷程）。"
                elif gmode == "cloud_ai_partial":
                    lvl = "warning"
                    msg = f"已重新整理筆記至版本 v{res['version']}，但部分知識單元雲端整理失敗（舊版本已保存於版本歷程）。"
                elif gstatus == "local_fallback_api_error":
                    lvl = "error"
                    msg = f"雲端 AI 呼叫失敗，重新整理已降級為「本地基礎文字草稿」（版本 v{res['version']}）。{gnotice}"
                else:
                    lvl = "warning"
                    msg = f"尚未啟用雲端 AI，本次重新整理產生「本地基礎文字草稿」（版本 v{res['version']}，不具備圖片視覺理解與深度語意整理能力）。"

            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(msg, lvl),
            )
        except StudyNoteServiceError as exc:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(f"重新整理筆記失敗：{exc}", "error"),
            )

    def handle_retry_failed_batches(
        self,
        *,
        note_id: Optional[str],
        selected_material_ids: Optional[List[str]] = None,
        filter_material_id: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        ai_session_id: Optional[str] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if not note_id:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html("請先選取含有失敗批次的筆記再重試。", "warning"),
            )
        ai_params = self._resolve_ai_params(ai_session_id)
        try:
            res = self.note_service.retry_failed_batches(
                note_id,
                overwrite_user_edits=False,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
                ai_source=ai_params["ai_source"],
                provider=ai_params["provider"],
                model=ai_params["model"],
                personal_key=ai_params["personal_key"],
                progress_callback=progress_callback,
            )
            if res.get("requires_confirmation"):
                msg = (
                    "已完成失敗批次重試，但偵測到您曾手動編輯此筆記，系統已完整保留您的編輯版本並將更新結果暫存於「待確認差異對照」區。"
                )
                lvl = "warning"
            elif not res.get("retried"):
                msg = str(res.get("message") or "此筆記目前沒有需要重試的失敗批次。")
                lvl = "info"
            else:
                gmode = res["bundle"]["note"]["generation_mode"]
                lvl = "success" if gmode == "cloud_ai" else ("warning" if gmode == "cloud_ai_partial" else "info")
                rem = int((res["bundle"]["note"].get("ai_info") or {}).get("failed_batches") or 0)
                if rem == 0 and gmode == "cloud_ai":
                    msg = f"所有失敗批次已成功補齊並升級至版本 v{res['version']}（雲端 AI 完整整理）。"
                else:
                    msg = f"已重試失敗批次並升級至版本 v{res['version']}，目前仍餘 {rem} 個批次未完成雲端整理。"

            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(msg, lvl),
            )
        except StudyNoteServiceError as exc:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(f"重試失敗批次失敗：{exc}", "error"),
            )

    def handle_apply_pending_refresh(
        self,
        *,
        note_id: Optional[str],
        selected_material_ids: Optional[List[str]] = None,
        filter_material_id: Optional[str] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if not note_id:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html("請先選取含有待確認重整的筆記。", "warning"),
            )
        try:
            res = self.note_service.apply_pending_refresh(
                note_id,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(
                    f"已確認套用重新整理版本（v{res['version']}），您原本的編輯版本已保留於版本歷程並可隨時還原。",
                    "success",
                ),
            )
        except StudyNoteServiceError as exc:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(f"套用待確認版本失敗：{exc}", "error"),
            )

    def handle_discard_pending_refresh(
        self,
        *,
        note_id: Optional[str],
        selected_material_ids: Optional[List[str]] = None,
        filter_material_id: Optional[str] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if not note_id:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html("請先選取筆記。", "warning"),
            )
        try:
            self.note_service.discard_pending_refresh(
                note_id,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html("已保留您原本的編輯版本並捨棄待確認的重新整理結果。", "info"),
            )
        except StudyNoteServiceError as exc:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(f"操作失敗：{exc}", "error"),
            )

    def handle_restore_version(
        self,
        *,
        note_id: Optional[str],
        target_version: Optional[Any],
        selected_material_ids: Optional[List[str]] = None,
        filter_material_id: Optional[str] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if not note_id or target_version in (None, ""):
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html("請先選取要還原的歷史版本。", "warning"),
            )
        try:
            ver_int = int(target_version)
            res = self.note_service.restore_version(
                note_id,
                ver_int,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(
                    f"已還原歷史版本 v{ver_int}，目前最新筆記版本為 v{res['version']}。",
                    "success",
                ),
            )
        except (TypeError, ValueError, StudyNoteServiceError) as exc:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=note_id,
                notice_html=_render_notice_html(f"還原歷史版本失敗：{exc}", "error"),
            )

    def handle_request_delete(
        self,
        *,
        note_id: Optional[str],
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if not note_id:
            return {
                "ok": False,
                "pending_delete_id": None,
                "confirm_html": "",
                "notice_html": _render_notice_html("請先選取要刪除的筆記。", "warning"),
            }
        try:
            bundle = self.note_service.get_note(
                note_id,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
        except StudyNoteServiceError as exc:
            return {
                "ok": False,
                "pending_delete_id": None,
                "confirm_html": "",
                "notice_html": _render_notice_html(str(exc), "error"),
            }
        title = bundle["note"].get("title") or "未命名筆記"
        return {
            "ok": True,
            "pending_delete_id": note_id,
            "confirm_html": (
                '<div style="padding:10px 12px; background:#FEF2F2; border:1px solid #FECACA; '
                'border-radius:8px; font-size:13px; color:#991B1B;">'
                f"<strong>確認刪除筆記「{_esc(title)}」？</strong>（採軟刪除，不會刪除或修改任何原始教材檔案。）</div>"
            ),
            "notice_html": "",
        }

    def handle_confirm_delete(
        self,
        *,
        pending_delete_id: Optional[str],
        selected_material_ids: Optional[List[str]] = None,
        filter_material_id: Optional[str] = None,
        **_ignored: Any,
    ) -> Dict[str, Any]:
        if not pending_delete_id:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html("沒有待確認刪除的筆記。", "warning"),
            )
        try:
            self.note_service.delete_note(
                pending_delete_id,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                selected_note_id=None,
                notice_html=_render_notice_html("已刪除該教材重點筆記（原始教材完全保留未受影響）。", "info"),
            )
        except StudyNoteServiceError as exc:
            return self.build_panel_view(
                selected_material_ids=selected_material_ids,
                filter_material_id=filter_material_id,
                notice_html=_render_notice_html(f"刪除筆記失敗：{exc}", "error"),
            )

    def handle_render_learning_document(
        self,
        *,
        note_id: Optional[str],
        **_ignored: Any,
    ) -> Tuple[str, str]:
        """將目前筆記渲染為完整學術學習講義 HTML（優先顯示 MKP 教學長文與個人編輯覆蓋）。"""
        if not note_id:
            return _render_notice_html("請先選擇一份筆記再開啟完整學習文件。", "warning"), ""
        try:
            bundle = self.note_service.get_note(
                note_id,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
            body = render_study_note_document_html(bundle, for_pdf=True)
            styled = f"<style>{get_academic_document_css()}</style><div style='padding:12px; background:#fff; border:1px solid #e2e8f0; border-radius:8px;'>{body}</div>"
            return _render_notice_html("已產生完整學習講義檢視（含教材來源與個人修訂）。", "success"), styled
        except StudyNoteServiceError as exc:
            return _render_notice_html(f"無法載入完整學習文件：{exc}", "error"), ""

    def handle_export_pdf(
        self,
        *,
        note_id: Optional[str],
        **_ignored: Any,
    ) -> Tuple[str, Any]:
        """將目前筆記匯出為 A4 繁體中文 PDF（無字型環境自動退回可列印 A4 HTML 備案）。"""
        if not note_id:
            return _render_notice_html("請先選擇一份筆記再匯出 PDF。", "warning"), gr.update(visible=False, value=None)
        try:
            bundle = self.note_service.get_note(
                note_id,
                owner_user_id=self.owner_user_id,
                enforce_workspace=False,
            )
            res = PdfExportService.export_study_note_pdf(bundle)
            if res.get("success") and res.get("file_path"):
                level = "success" if res.get("format") == "pdf" else "warning"
                return _render_notice_html(res.get("notice") or "匯出完成。", level), gr.update(visible=True, value=res["file_path"])
            return _render_notice_html(f"匯出失敗：{res.get('error') or '未知錯誤'}", "error"), gr.update(visible=False, value=None)
        except Exception as exc:
            return _render_notice_html(f"匯出 PDF 失敗：{exc}", "error"), gr.update(visible=False, value=None)


def render_study_notes_panel(
    *,
    controller: Optional[StudyNotesUIController] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_enter_token: Optional[gr.State] = None,
    tab_component: Optional[gr.Tab] = None,
    active_tab_state: Optional[gr.State] = None,
    active_tab_key: str = "notes",
    page_name: str = "AI 學習助教",
    ai_session_id_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
):
    """渲染嵌入於 AI 學習助教內的「教材重點整理與筆記」完整操作介面（直接選取教材、自動辨識與驗證科目）。"""
    ctrl = controller if controller is not None else StudyNotesUIController()
    local_ai_sid_state = ai_session_id_state if ai_session_id_state is not None else gr.State(None)
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(None)

    def _empty_view(notice: str = "") -> Dict[str, Any]:
        return {
            "material_choices": [],
            "selected_material_ids": [],
            "chapter_choices": [("不限定章節（整理所選教材全部）", CHAPTER_NONE_VAL)],
            "show_chapter_selector": False,
            "depth_hint_html": (
                "<div style='padding: 8px 12px; color: #64748B; font-size: 12px;'>"
                "請勾選上方一份或多份同一科目的教材，系統將自動辨識科目與分類深度。</div>"
            ),
            "filter_material_choices": [("全部教材", MATERIAL_ALL_FILTER_VAL)],
            "filter_material_value": MATERIAL_ALL_FILTER_VAL,
            "note_choices": [],
            "selected_note_id": None,
            "notes_meta_html": "<div style='padding: 12px; color: #64748B; font-size: 13px;'>目前尚未建立任何教材筆記。</div>",
            "handout_html": "<div style='padding: 24px; text-align: center; color: #94A3B8;'>請先選擇或建立一份教材筆記。</div>",
            "detail_html": "<div style='padding: 24px; text-align: center; color: #94A3B8;'>請先選擇或建立一份教材筆記。</div>",
            "has_note": False,
            "has_failed_batches": False,
            "has_pending_refresh": False,
            "pending_diff_html": "",
            "edit_title": "",
            "edit_markdown": "",
            "editor_surface_html": render_rich_document_editor_html("", enabled=False),
            "version_choices": [],
            "selected_version": None,
            "notice_html": notice,
        }

    # 建構期不讀取全域舊教材，改由事件依當前伺服器端身分安全載入
    init_v = _empty_view()

    with gr.Column(elem_classes=["sf-study-notes-panel"]) as panel_root:
        pending_delete_id_state = gr.State(None)
        shared_ai_banner_html = gr.HTML(
            value=ctrl.render_shared_ai_banner_html(None),
            visible=True,
        )

        gr.HTML(
            """
            <div class="sf-card" style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <h3 style="margin:0; font-size:17px; font-weight:700; color:#0F172A;">教材重點整理與結構化筆記</h3>
                    <span class="sf-badge badge-primary" style="font-size:12px;">長篇分批整理 · 逐條來源追蹤 · 版本保護</span>
                </div>
                <p style="margin:6px 0 0 0; font-size:13px; color:#64748B;">
                    直接勾選目前帳號可存取的一份或多份同科目教材，系統會自動辨識科目並分批彙整為可保存、可編輯的結構化筆記（不可混選不同科目）。每條重點皆附真實 PDF 頁碼或 DOCX 段落／表格來源。
                </p>
            </div>
            """
        )

        # 一、建立新教材重點整理區（無選擇範圍／全域個人教材／選擇科目下拉）
        with gr.Group(elem_classes=["sf-card"]):
            with gr.Row():
                gr.HTML('<h4 style="margin:6px 0; font-size:15px; color:#0F172A;">建立教材重點整理</h4>')
                refresh_opts_btn = gr.Button("重新整理教材清單", variant="secondary", scale=1)

            materials_cbg = gr.CheckboxGroup(
                label="勾選要整理的教材（可單選或多選同一科目的教材，系統將自動辨識科目並禁止跨科混選）",
                choices=init_v["material_choices"],
                value=[],
                interactive=True,
            )

            depth_hint_html = gr.HTML(value=init_v["depth_hint_html"])

            with gr.Row():
                scope_mode_radio = gr.Radio(
                    label="整理範圍",
                    choices=SCOPE_MODE_CHOICES,
                    value=SCOPE_MODE_FULL,
                    interactive=True,
                    scale=2,
                )
                custom_title_in = gr.Textbox(
                    label="自訂筆記標題（選填，留空自動命名）",
                    placeholder="例如：統計學第四章 條件機率核心筆記",
                    scale=2,
                )

            with gr.Row(visible=False) as chapter_scope_row:
                chapter_dd = gr.Dropdown(
                    label="選擇正式章節（依自動辨識科目之分類深度顯示）",
                    choices=init_v["chapter_choices"],
                    value=CHAPTER_NONE_VAL,
                    visible=init_v["show_chapter_selector"],
                    interactive=True,
                    scale=2,
                )
                custom_chapter_in = gr.Textbox(
                    label="或手動輸入章節名稱（選填，簡易模式／未建章節亦可使用）",
                    placeholder="例如：第四章 條件機率",
                    scale=2,
                )

            with gr.Row(visible=False) as page_range_row:
                page_start_in = gr.Number(label="PDF 起始頁碼（>= 1）", value=1, precision=0, scale=1)
                page_end_in = gr.Number(label="PDF 結束頁碼", value=10, precision=0, scale=1)

            with gr.Row():
                generate_btn = gr.Button(
                    "開始整理教材重點",
                    variant="primary",
                    scale=2,
                )
            notice_html = gr.HTML(value=init_v["notice_html"])

        # 二、已保存筆記列表（無全域科目篩選）
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML('<h4 style="margin:0 0 8px 0; font-size:15px; color:#0F172A;">已保存的教材筆記</h4>')
            with gr.Row():
                filter_material_dd = gr.Dropdown(
                    label="依教材篩選筆記",
                    choices=init_v["filter_material_choices"],
                    value=init_v["filter_material_value"],
                    interactive=True,
                    scale=2,
                )
                note_list_dd = gr.Dropdown(
                    label="選擇已保存筆記檢視或管理",
                    choices=init_v["note_choices"],
                    value=init_v["selected_note_id"],
                    interactive=True,
                    scale=4,
                )
            notes_meta_html = gr.HTML(value=init_v["notes_meta_html"])

            with gr.Row():
                refresh_note_btn = gr.Button(
                    "重新整理此筆記",
                    variant="secondary",
                    interactive=init_v["has_note"],
                    scale=1,
                )
                retry_failed_btn = gr.Button(
                    "只重試失敗批次",
                    variant="primary",
                    visible=init_v["has_failed_batches"],
                    interactive=init_v["has_failed_batches"],
                    scale=1,
                )
                request_delete_btn = gr.Button(
                    "刪除筆記",
                    variant="stop",
                    interactive=init_v["has_note"],
                    scale=1,
                )

            with gr.Row(visible=False) as delete_confirm_row:
                delete_confirm_html = gr.HTML(value="")
                confirm_delete_btn = gr.Button("確認刪除", variant="stop", scale=1)
                cancel_delete_btn = gr.Button("取消", variant="secondary", scale=1)

        # 三、待確認重新整理差異區（僅在有 pending_refresh 時顯示）
        with gr.Column(visible=init_v["has_pending_refresh"]) as pending_refresh_panel:
            pending_diff_html = gr.HTML(value=init_v["pending_diff_html"])
            with gr.Row():
                apply_pending_btn = gr.Button("確認套用新版本（舊編輯版保留於歷史）", variant="primary", scale=2)
                discard_pending_btn = gr.Button("保留原本編輯版本（捨棄本次重整）", variant="secondary", scale=2)

        # 四、完整學習講義工作區（閱讀講義 ＋ 所見即所得文件編輯器 ＋ 版本歷程與 PDF 匯出）
        with gr.Group(elem_classes=["sf-card"]):
            with gr.Tabs():
                with gr.Tab("完整學習講義閱讀"):
                    with gr.Row():
                        export_pdf_btn = gr.Button(
                            "匯出正式 A4 講義 PDF",
                            variant="primary",
                            interactive=init_v["has_note"],
                            scale=2,
                        )
                        preview_doc_btn = gr.Button(
                            "重新渲染講義預覽",
                            variant="secondary",
                            interactive=init_v["has_note"],
                            scale=1,
                        )
                    doc_export_status_html = gr.HTML(value="")
                    doc_export_file = gr.File(
                        label="下載已匯出的正式學習講義（A4 PDF / 可列印 HTML）",
                        interactive=False,
                        visible=False,
                    )
                    doc_full_preview_html = gr.HTML(value=init_v["handout_html"])

                    with gr.Accordion("檢視原始結構化重點、品質報告與逐條教材摘錄對照", open=False):
                        note_detail_html = gr.HTML(value=init_v["detail_html"])

                with gr.Tab("講義文件編輯器（所見即所得）") as editor_tab:
                    with gr.Row():
                        gr.HTML(
                            '<div style="font-size:12.5px; color:#475569; margin-bottom:6px;">'
                            '直接於下方文件紙張編輯標題、段落、粗體、斜體、條列、表格與數學公式（點擊任意數學公式即可修改）。'
                            '儲存後將建立新版本，<b>絕不覆蓋原始 AI 整理內容</b>，且匯出 PDF 會自動使用您最新保存的講義內容。'
                            "</div>"
                        )
                        load_editor_btn = gr.Button("載入／重新載入完整編輯內容", variant="secondary", scale=0)
                    edit_title_in = gr.Textbox(
                        label="講義標題",
                        value=init_v["edit_title"],
                        interactive=init_v["has_note"],
                    )
                    editor_surface_html = gr.HTML(
                        value=init_v["editor_surface_html"],
                        js_on_load=RICH_DOCUMENT_EDITOR_JS,
                    )
                    editor_html_bridge = gr.Textbox(
                        value="",
                        label="editor_html_bridge",
                        show_label=False,
                        interactive=True,
                        elem_id="sf-doc-editor-bridge",
                        elem_classes=["sf-visually-hidden-bridge"],
                    )
                    with gr.Row():
                        edit_note_in = gr.Textbox(
                            label="本次修改備註（選填）",
                            placeholder="例如：補充老師提醒的必考重點與公式步驟",
                            scale=3,
                        )
                        save_edit_btn = gr.Button(
                            "儲存講義修改",
                            variant="primary",
                            interactive=init_v["has_note"],
                            scale=1,
                        )
                    with gr.Accordion("進階：檢視或直接編輯原始 Markdown（選填）", open=False):
                        edit_markdown_in = gr.Textbox(
                            label="原始 Markdown（若未在上方文件編輯器修改，可直接於此調整後點擊「儲存講義修改」）",
                            value=init_v["edit_markdown"],
                            lines=12,
                        )

                with gr.Tab("版本歷程與還原"):
                    gr.HTML(
                        '<div style="font-size:12.5px; color:#475569; margin-bottom:8px;">'
                        '每次儲存編輯或重新整理皆會保留不可變版本快照；您可隨時還原至原始 AI 版本（v1）或任一歷史修訂版本。'
                        "</div>"
                    )
                    with gr.Row():
                        version_dd = gr.Dropdown(
                            label="選擇歷史版本（含原始 AI 版本與歷次手動修訂）",
                            choices=init_v["version_choices"],
                            value=init_v["selected_version"],
                            interactive=init_v["has_note"],
                            scale=3,
                        )
                        restore_version_btn = gr.Button(
                            "還原所選舊版",
                            variant="secondary",
                            interactive=init_v["has_note"],
                            scale=1,
                        )

        # ===== 事件綁定（全部強制經伺服器端 auth_identity_state 與 user_storage_scopes 隔離） =====
        panel_outputs = [
            depth_hint_html,
            materials_cbg,
            chapter_dd,
            filter_material_dd,
            note_list_dd,
            notes_meta_html,
            doc_full_preview_html,
            note_detail_html,
            pending_refresh_panel,
            pending_diff_html,
            refresh_note_btn,
            retry_failed_btn,
            request_delete_btn,
            export_pdf_btn,
            preview_doc_btn,
            edit_title_in,
            edit_markdown_in,
            editor_surface_html,
            editor_html_bridge,
            save_edit_btn,
            version_dd,
            restore_version_btn,
            notice_html,
            delete_confirm_row,
            delete_confirm_html,
            pending_delete_id_state,
        ]

        def _pack(v: Dict[str, Any], *, reset_materials: bool = False):
            mat_val = [] if reset_materials else list(v.get("selected_material_ids") or [])
            mat_upd = gr.update(choices=v["material_choices"], value=mat_val)
            return (
                v["depth_hint_html"],
                mat_upd,
                gr.update(
                    choices=v["chapter_choices"],
                    value=CHAPTER_NONE_VAL,
                    visible=v["show_chapter_selector"],
                ),
                gr.update(choices=v["filter_material_choices"], value=v["filter_material_value"]),
                gr.update(choices=v["note_choices"], value=v["selected_note_id"]),
                v["notes_meta_html"],
                v["handout_html"],
                v["detail_html"],
                gr.update(visible=v["has_pending_refresh"]),
                v["pending_diff_html"],
                gr.update(interactive=v["has_note"]),
                gr.update(visible=v["has_failed_batches"], interactive=v["has_failed_batches"]),
                gr.update(interactive=v["has_note"]),
                gr.update(interactive=v["has_note"]),
                gr.update(interactive=v["has_note"]),
                gr.update(value=v["edit_title"], interactive=v["has_note"]),
                gr.update(value=v["edit_markdown"]),
                v["editor_surface_html"],
                "",
                gr.update(interactive=v["has_note"]),
                gr.update(choices=v["version_choices"], value=v["selected_version"], interactive=v["has_note"]),
                gr.update(interactive=v["has_note"]),
                v["notice_html"],
                gr.update(visible=False),
                "",
                None,
            )

        def _run_for_ident(ident, action_fn, *, reset_materials: bool = False):
            from src.data.user_storage_context import user_storage_scopes
            has_valid_ident = isinstance(ident, dict) and bool(
                (ident.get("is_authenticated") and str(ident.get("user_id") or "").strip())
                or (not ident.get("is_authenticated") and str(ident.get("guest_session_id") or "").strip())
            )
            if not has_valid_ident:
                ev = _empty_view()
                ev["notice_html"] = _render_notice_html(
                    "使用者身分初始化失敗，請重新整理頁面後再試。",
                    "error",
                )
                return _pack(ev, reset_materials=True)
            try:
                bound_ctrl = ctrl.bind_for_identity(ident)
                with user_storage_scopes(ident):
                    view = action_fn(bound_ctrl)
                return _pack(view, reset_materials=reset_materials)
            except Exception as exc:
                logger.exception("[StudyNotes] _run_for_ident 未預期例外 (%s)", type(exc).__name__)
                ev = _empty_view()
                ev["notice_html"] = _render_notice_html(
                    f"教材重點整理操作發生異常：{_classify_study_note_exception(exc)}",
                    "error",
                )
                return _pack(ev, reset_materials=reset_materials)

        def _make_progress_cb(progress_obj):
            def _cb(step: int, total: int, desc: str = ""):
                try:
                    ratio = float(step) / float(max(1, int(total)))
                    progress_obj(max(0.0, min(1.0, ratio)), desc=str(desc or ""))
                except Exception:
                    pass
            return _cb

        scope_mode_radio.change(
            fn=lambda m: (
                gr.update(visible=(m == SCOPE_MODE_CHAPTER)),
                gr.update(visible=(m == SCOPE_MODE_PAGE_RANGE)),
            ),
            inputs=[scope_mode_radio],
            outputs=[chapter_scope_row, page_range_row],
        )

        # 勾選教材時即時自動辨識科目、檢核跨科混選與分類深度
        def _on_materials_selection_change(mids, ident):
            from src.data.user_storage_context import user_storage_scopes
            if not isinstance(ident, dict):
                ev = _empty_view()
                return (
                    ev["depth_hint_html"],
                    gr.update(choices=ev["chapter_choices"], value=CHAPTER_NONE_VAL, visible=False),
                )
            bound_ctrl = ctrl.bind_for_identity(ident)
            with user_storage_scopes(ident):
                inspected = bound_ctrl.inspect_selected_materials(mids)
            return (
                inspected["depth_hint_html"],
                gr.update(
                    choices=inspected["chapter_choices"],
                    value=CHAPTER_NONE_VAL,
                    visible=inspected["show_chapter_selector"],
                ),
            )

        materials_cbg.change(
            fn=_on_materials_selection_change,
            inputs=[materials_cbg, local_ident_state],
            outputs=[depth_hint_html, chapter_dd],
            show_progress="hidden",
        )

        refresh_opts_btn.click(
            fn=lambda mids, fmat, nid, ident: _run_for_ident(
                ident,
                lambda c: c.build_panel_view(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    selected_note_id=nid,
                ),
            ),
            inputs=[materials_cbg, filter_material_dd, note_list_dd, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        ).then(
            fn=ctrl.render_shared_ai_banner_html,
            inputs=[local_ai_sid_state],
            outputs=[shared_ai_banner_html],
            show_progress="hidden",
        )

        filter_material_dd.input(
            fn=lambda mids, fmat, ident: _run_for_ident(
                ident,
                lambda c: c.build_panel_view(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                ),
            ),
            inputs=[materials_cbg, filter_material_dd, local_ident_state],
            outputs=panel_outputs,
        )
        note_list_dd.input(
            fn=lambda mids, fmat, nid, ident: _run_for_ident(
                ident,
                lambda c: c.build_panel_view(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    selected_note_id=nid,
                ),
            ),
            inputs=[materials_cbg, filter_material_dd, note_list_dd, local_ident_state],
            outputs=panel_outputs,
        )

        def _on_generate(mids, smode, chid, cch, ps, pe, ctitle, fmat, ai_sid, ident, progress=gr.Progress()):
            return _run_for_ident(
                ident,
                lambda c: c.handle_generate_note(
                    selected_material_ids=mids,
                    scope_mode=smode,
                    selected_chapter_id=chid,
                    custom_chapter_name=cch,
                    page_start=ps,
                    page_end=pe,
                    custom_title=ctitle,
                    filter_material_id=fmat,
                    progress_callback=_make_progress_cb(progress),
                    ai_session_id=ai_sid,
                ),
            )

        generate_btn.click(
            fn=_on_generate,
            inputs=[
                materials_cbg,
                scope_mode_radio,
                chapter_dd,
                custom_chapter_in,
                page_start_in,
                page_end_in,
                custom_title_in,
                filter_material_dd,
                local_ai_sid_state,
                local_ident_state,
            ],
            outputs=panel_outputs,
            trigger_mode="once",
        ).then(
            fn=ctrl.render_shared_ai_banner_html,
            inputs=[local_ai_sid_state],
            outputs=[shared_ai_banner_html],
            show_progress="hidden",
        )

        def _on_load_editor(nid, ident):
            from src.data.user_storage_context import user_storage_scopes
            has_valid_ident = isinstance(ident, dict) and bool(
                (ident.get("is_authenticated") and str(ident.get("user_id") or "").strip())
                or (not ident.get("is_authenticated") and str(ident.get("guest_session_id") or "").strip())
            )
            if not has_valid_ident:
                return (
                    gr.update(value="", interactive=False),
                    gr.update(value="", interactive=False),
                    render_rich_document_editor_html("", enabled=False),
                    _render_notice_html("使用者身分初始化失敗，請重新整理頁面後再試。", "error"),
                )
            bound_ctrl = ctrl.bind_for_identity(ident)
            with user_storage_scopes(ident):
                ed = bound_ctrl.handle_load_editor(nid)
            return (
                gr.update(value=ed["edit_title"], interactive=ed["has_note"]),
                gr.update(value=ed["edit_markdown"], interactive=ed["has_note"]),
                ed["editor_surface_html"],
                ed["notice_html"],
            )

        editor_tab.select(
            fn=_on_load_editor,
            inputs=[note_list_dd, local_ident_state],
            outputs=[edit_title_in, edit_markdown_in, editor_surface_html, notice_html],
            show_progress="hidden",
        )
        load_editor_btn.click(
            fn=_on_load_editor,
            inputs=[note_list_dd, local_ident_state],
            outputs=[edit_title_in, edit_markdown_in, editor_surface_html, notice_html],
            show_progress="hidden",
        )

        save_edit_btn.click(
            fn=lambda mids, fmat, nid, et, emd, en, ehtml, ident: _run_for_ident(
                ident,
                lambda c: c.handle_save_edit(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    note_id=nid,
                    edit_title=et,
                    edit_markdown=emd,
                    edit_note=en,
                    editor_html=ehtml,
                ),
            ),
            inputs=[
                materials_cbg,
                filter_material_dd,
                note_list_dd,
                edit_title_in,
                edit_markdown_in,
                edit_note_in,
                editor_html_bridge,
                local_ident_state,
            ],
            outputs=panel_outputs,
            trigger_mode="once",
        )

        def _on_refresh(mids, fmat, nid, ai_sid, ident, progress=gr.Progress()):
            return _run_for_ident(
                ident,
                lambda c: c.handle_refresh_note(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    note_id=nid,
                    progress_callback=_make_progress_cb(progress),
                    ai_session_id=ai_sid,
                ),
            )

        refresh_note_btn.click(
            fn=_on_refresh,
            inputs=[materials_cbg, filter_material_dd, note_list_dd, local_ai_sid_state, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        ).then(
            fn=ctrl.render_shared_ai_banner_html,
            inputs=[local_ai_sid_state],
            outputs=[shared_ai_banner_html],
            show_progress="hidden",
        )

        def _on_retry_failed(mids, fmat, nid, ai_sid, ident, progress=gr.Progress()):
            return _run_for_ident(
                ident,
                lambda c: c.handle_retry_failed_batches(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    note_id=nid,
                    progress_callback=_make_progress_cb(progress),
                    ai_session_id=ai_sid,
                ),
            )

        retry_failed_btn.click(
            fn=_on_retry_failed,
            inputs=[materials_cbg, filter_material_dd, note_list_dd, local_ai_sid_state, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        ).then(
            fn=ctrl.render_shared_ai_banner_html,
            inputs=[local_ai_sid_state],
            outputs=[shared_ai_banner_html],
            show_progress="hidden",
        )

        apply_pending_btn.click(
            fn=lambda mids, fmat, nid, ident: _run_for_ident(
                ident,
                lambda c: c.handle_apply_pending_refresh(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    note_id=nid,
                ),
            ),
            inputs=[materials_cbg, filter_material_dd, note_list_dd, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        )
        discard_pending_btn.click(
            fn=lambda mids, fmat, nid, ident: _run_for_ident(
                ident,
                lambda c: c.handle_discard_pending_refresh(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    note_id=nid,
                ),
            ),
            inputs=[materials_cbg, filter_material_dd, note_list_dd, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        )

        restore_version_btn.click(
            fn=lambda mids, fmat, nid, ver, ident: _run_for_ident(
                ident,
                lambda c: c.handle_restore_version(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    note_id=nid,
                    target_version=ver,
                ),
            ),
            inputs=[materials_cbg, filter_material_dd, note_list_dd, version_dd, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        )

        def _on_req_delete(nid, ident):
            from src.data.user_storage_context import user_storage_scopes
            if not isinstance(ident, dict):
                return gr.update(visible=False), "", None, _render_notice_html("身分尚未初始化，請重新整理。", "warning")
            bound_ctrl = ctrl.bind_for_identity(ident)
            with user_storage_scopes(ident):
                res = bound_ctrl.handle_request_delete(note_id=nid)
            if not res["ok"]:
                return gr.update(visible=False), "", None, res["notice_html"]
            return gr.update(visible=True), res["confirm_html"], res["pending_delete_id"], ""

        request_delete_btn.click(
            fn=_on_req_delete,
            inputs=[note_list_dd, local_ident_state],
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
            fn=lambda mids, fmat, pdid, ident: _run_for_ident(
                ident,
                lambda c: c.handle_confirm_delete(
                    selected_material_ids=mids,
                    filter_material_id=fmat,
                    pending_delete_id=pdid,
                ),
            ),
            inputs=[materials_cbg, filter_material_dd, pending_delete_id_state, local_ident_state],
            outputs=panel_outputs,
            trigger_mode="once",
        )

        def _on_preview_doc(nid, ident):
            from src.data.user_storage_context import user_storage_scopes
            if not isinstance(ident, dict):
                return _render_notice_html("身分尚未初始化，請重新整理。", "warning"), ""
            bound_ctrl = ctrl.bind_for_identity(ident)
            with user_storage_scopes(ident):
                return bound_ctrl.handle_render_learning_document(note_id=nid)

        def _on_export_pdf(nid, ident):
            from src.data.user_storage_context import user_storage_scopes
            if not isinstance(ident, dict):
                return _render_notice_html("身分尚未初始化，請重新整理。", "warning"), gr.update(visible=False, value=None)
            bound_ctrl = ctrl.bind_for_identity(ident)
            with user_storage_scopes(ident):
                return bound_ctrl.handle_export_pdf(note_id=nid)

        preview_doc_btn.click(
            fn=_on_preview_doc,
            inputs=[note_list_dd, local_ident_state],
            outputs=[doc_export_status_html, doc_full_preview_html],
            trigger_mode="once",
        )
        export_pdf_btn.click(
            fn=_on_export_pdf,
            inputs=[note_list_dd, local_ident_state],
            outputs=[doc_export_status_html, doc_export_file],
            trigger_mode="once",
        )

        def _on_page_enter_with_ident(fmat, nid, ai_sid, ident):
            packed = _run_for_ident(
                ident,
                lambda c: c.build_panel_view(
                    selected_material_ids=[],
                    filter_material_id=fmat,
                    selected_note_id=nid,
                ),
                reset_materials=True,
            )
            return (*packed, ctrl.render_shared_ai_banner_html(ai_sid))

        if page_enter_token is not None:
            page_enter_token.change(
                fn=_on_page_enter_with_ident,
                inputs=[filter_material_dd, note_list_dd, local_ai_sid_state, local_ident_state],
                outputs=panel_outputs + [shared_ai_banner_html],
                show_progress="hidden",
            )

        if tab_component is not None:
            if active_tab_state is not None:
                tab_component.select(
                    fn=lambda fmat, nid, ai_sid, ident: (
                        active_tab_key,
                        *_on_page_enter_with_ident(fmat, nid, ai_sid, ident),
                    ),
                    inputs=[filter_material_dd, note_list_dd, local_ai_sid_state, local_ident_state],
                    outputs=[active_tab_state] + panel_outputs + [shared_ai_banner_html],
                    show_progress="hidden",
                )
            else:
                tab_component.select(
                    fn=_on_page_enter_with_ident,
                    inputs=[filter_material_dd, note_list_dd, local_ai_sid_state, local_ident_state],
                    outputs=panel_outputs + [shared_ai_banner_html],
                    show_progress="hidden",
                )

    return panel_root
