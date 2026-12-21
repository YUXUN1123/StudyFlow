# src/ui/pages/diagnosis.py
"""StudyFlow — 學習診斷與知識弱點分析頁面與控制器（Phase A Step 3）

設計原則：
1. 100% 串接 LearningDiagnosisService（底層沿用 PracticeService、WrongQuestionService、WorkspaceService 與 MaterialService）。
2. 零假資料、零靜態虛構圖表；所有數據與錯因皆來自真實已完成批改之練習紀錄與錯題紀錄。
3. 清楚區分三種狀態：
   - 已有足夠資料的診斷結果（優先複習弱點、章節表現、概念表現、重複出錯、錯誤類型）
   - 樣本不足的項目（標示「資料不足」，絕不充當確定弱點）
   - 尚未分類的項目（缺少章節或概念標記）與尚未作答之教材章節（絕不判為弱點）
4. 點選任一弱點項目可查證關聯錯題與來源練習紀錄，並可一鍵帶入「個人化練習」或「錯題管理」。
"""

import html
import logging
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
from src.utils.time_utils import render_local_time_html

logger = logging.getLogger(__name__)

from src.data.learning_diagnosis_service import (
    LearningDiagnosisService,
    MIN_SAMPLES_FOR_DIAGNOSIS,
    UNCLASSIFIED_CHAPTER,
    UNCLASSIFIED_CONCEPT,
)
from src.ui.pages.taxonomy_panel import DEPTH_SHORT_LABELS, format_depth_badge_html


SCOPE_GLOBAL_ALL = "__GLOBAL_ALL__"
SCOPE_GLOBAL_SUBJ_PREFIX = "__GLOBAL_SUBJ__::"
SCOPE_WORKSPACE_PREFIX = "__WS__::"


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _fmt_time(ts: Any) -> str:
    s = str(ts or "").strip()
    if not s:
        return "—"
    return s.replace("T", " ")[:16]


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
        f'<div class="sf-diag-notice" data-level="{_esc(level)}" '
        f'style="padding:10px 14px; border-radius:8px; border:1px solid {border}; '
        f'background:{bg}; color:{fg}; font-size:13px; line-height:1.5; margin:6px 0;">'
        f"{_esc(message)}</div>"
    )


def _status_badge(status: str) -> str:
    mapping = {
        "weakness": ("需優先加強", "#991B1B", "#FEF2F2", "#FCA5A5"),
        "needs_attention": ("尚待鞏固", "#92400E", "#FFFBEB", "#FCD34D"),
        "mastered": ("表現穩定", "#166534", "#F0FDF4", "#86EFAC"),
        "insufficient": ("資料不足", "#475569", "#F1F5F9", "#CBD5E1"),
    }
    lbl, fg, bg, bd = mapping.get(status, mapping["insufficient"])
    return (
        f'<span style="display:inline-block; padding:2px 8px; border-radius:999px; font-size:11.5px; '
        f'font-weight:600; color:{fg}; background:{bg}; border:1px solid {bd};">{lbl}</span>'
    )


def _acc_bar_html(acc: Optional[float]) -> str:
    if acc is None:
        return '<span style="font-size:12px; color:#64748B;">—</span>'
    pct = max(0.0, min(100.0, float(acc)))
    color = "#DC2626" if pct < 60.0 else ("#D97706" if pct < 80.0 else "#16A34A")
    return (
        '<div style="display:flex; align-items:center; gap:8px; min-width:120px;">'
        '<div style="flex:1; height:7px; background:#E2E8F0; border-radius:999px; overflow:hidden;">'
        f'<div style="height:100%; width:{pct}%; background:{color};"></div>'
        "</div>"
        f'<span style="font-size:12px; font-weight:700; color:{color}; min-width:44px; text-align:right;">{pct:.1f}%</span>'
        "</div>"
    )


class LearningDiagnosisController:
    """學習診斷 UI 控制器（純 Python，與 Gradio 解耦以便單元與整合測試）"""

    def __init__(
        self,
        *,
        diagnosis_service: Optional[LearningDiagnosisService] = None,
    ) -> None:
        self.diagnosis_service = (
            diagnosis_service if diagnosis_service is not None else LearningDiagnosisService()
        )

    @staticmethod
    def encode_workspace_scope(workspace_id: str) -> str:
        return f"{SCOPE_WORKSPACE_PREFIX}{str(workspace_id or '').strip()}"

    @staticmethod
    def encode_global_subject_scope(subject: str) -> str:
        return f"{SCOPE_GLOBAL_SUBJ_PREFIX}{str(subject or '').strip()}"

    @staticmethod
    def parse_scope_value(scope_value: Optional[str]) -> Tuple[Optional[str], Optional[str], bool]:
        """解析範圍下拉值為 (workspace_id, subject, global_only)"""
        raw = str(scope_value or "").strip()
        if raw.startswith(SCOPE_WORKSPACE_PREFIX):
            wid = raw[len(SCOPE_WORKSPACE_PREFIX):].strip()
            if wid:
                return wid, None, False
        if raw.startswith(SCOPE_GLOBAL_SUBJ_PREFIX):
            subj = raw[len(SCOPE_GLOBAL_SUBJ_PREFIX):].strip()
            if subj:
                return None, subj, True
        return None, None, True

    def get_scope_choices(self) -> List[Tuple[str, str]]:
        scopes = self.diagnosis_service.list_available_scopes()
        choices: List[Tuple[str, str]] = [("全域學習（全部科目總覽）", SCOPE_GLOBAL_ALL)]
        for ws in scopes.get("workspaces") or []:
            choices.append((f"課程工作區：{ws['name']}", self.encode_workspace_scope(ws["workspace_id"])))
        for subj in scopes.get("global_subjects") or []:
            choices.append((f"全域科目：{subj}", self.encode_global_subject_scope(subj)))
        return choices

    # ==================== HTML 區塊渲染 ====================

    @staticmethod
    def _render_overview_html(report: Dict[str, Any]) -> str:
        scope = report["scope"]
        ov = report["overview"]
        trend = report["recent_trend"]

        acc_display = f"{ov['accuracy_rate']:.1f}%" if ov["accuracy_rate"] is not None else "—"
        acc_color = (
            "#64748B"
            if ov["accuracy_rate"] is None
            else ("#DC2626" if ov["accuracy_rate"] < 60.0 else ("#D97706" if ov["accuracy_rate"] < 80.0 else "#16A34A"))
        )

        excluded_notes = []
        if ov["needs_review_excluded"] > 0:
            excluded_notes.append(f"已排除 {ov['needs_review_excluded']} 筆待複核（needs_review）紀錄")
        if ov["unassessed_excluded"] > 0:
            excluded_notes.append(f"已排除 {ov['unassessed_excluded']} 筆未評估（unassessed）紀錄")
        if ov["unlinked_wrong_count"] > 0:
            excluded_notes.append(f"另有 {ov['unlinked_wrong_count']} 筆獨立錯題本紀錄（未於練習紀錄留存完整作答次數）")
        excluded_bar = (
            '<div style="margin-top:8px; padding:7px 10px; background:#F8FAFC; border:1px solid #E2E8F0; '
            f'border-radius:6px; font-size:12px; color:#475569;">資料守衛說明：{"；".join(excluded_notes)}。</div>'
            if excluded_notes
            else ""
        )

        # 近期趨勢徽章
        t_colors = {
            "improving": ("#166534", "#F0FDF4", "#86EFAC"),
            "declining": ("#991B1B", "#FEF2F2", "#FCA5A5"),
            "stable": ("#1E40AF", "#EFF6FF", "#93C5FD"),
            "insufficient_data": ("#475569", "#F1F5F9", "#CBD5E1"),
        }
        t_fg, t_bg, t_bd = t_colors.get(trend["status"], t_colors["insufficient_data"])

        w_counts = ov["wrong_status_counts"]
        return f"""
        <div class="sf-diag-overview" data-scope-type="{_esc(scope['scope_type'])}" data-confidence="{_esc(ov['confidence_level'])}">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                <div style="font-size:15px; font-weight:700; color:#0F172A;">{_esc(scope['label'])}</div>
                <span style="padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#F8FAFC; border:1px solid #CBD5E1; color:#334155;">
                    {_esc(ov['confidence_label'])}
                </span>
            </div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(155px, 1fr)); gap:10px; margin-bottom:10px;">
                <div style="padding:12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">有效作答題數</div>
                    <div style="font-size:22px; font-weight:700; color:#0F172A;">{ov['completed_graded_count']}</div>
                    <div style="font-size:11.5px; color:#64748B;">答對 {ov['correct_count']} · 答錯 {ov['wrong_count']}</div>
                </div>
                <div style="padding:12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">整體答對率</div>
                    <div style="font-size:22px; font-weight:700; color:{acc_color};">{acc_display}</div>
                    <div style="font-size:11.5px; color:#64748B;">僅計已完成批改題目</div>
                </div>
                <div style="padding:12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">關聯錯題本</div>
                    <div style="font-size:22px; font-weight:700; color:#1E293B;">{ov['wrong_book_total']}</div>
                    <div style="font-size:11.5px; color:#64748B;">待複習 {w_counts['待複習']} · 複習中 {w_counts['複習中']} · 已掌握 {w_counts['已掌握']}</div>
                </div>
                <div style="padding:12px; background:{t_bg}; border:1px solid {t_bd}; border-radius:8px;">
                    <div style="font-size:12px; color:{t_fg}; font-weight:600;">近期表現變化</div>
                    <div style="font-size:15px; font-weight:700; color:{t_fg}; margin-top:4px;">{_esc(trend['label'])}</div>
                    <div style="font-size:11.5px; color:#334155; margin-top:2px;">{_esc(trend['summary'])}</div>
                </div>
            </div>
            <div style="font-size:13px; color:#334155; line-height:1.55;">{_esc(ov['summary'])}</div>
            {excluded_bar}
        </div>
        """

    @staticmethod
    def _render_priority_weaknesses_html(report: Dict[str, Any]) -> str:
        items = report["priority_review_items"]
        if not items:
            if report["overview"]["completed_graded_count"] == 0:
                msg = "目前尚無已完成批改的練習紀錄。完成練習後，系統會依答對率、重複出錯與未掌握狀態自動產出優先複習建議。"
            else:
                msg = (
                    f"目前尚無「已分類且有效作答達 {MIN_SAMPLES_FOR_DIAGNOSIS} 題以上」的弱點項目。"
                    "請檢視下方「樣本不足項目」或「尚未分類項目」，或持續累積練習以獲得穩定弱點診斷。"
                )
            return (
                '<div style="padding:18px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                f'border-radius:8px; color:#64748B; font-size:13px;">{_esc(msg)}</div>'
            )

        cards: List[str] = []
        for idx, it in enumerate(items[:8], start=1):
            is_subj_level = (it.get("item_type") == "subject") or (not it.get("concept") and not it.get("chapter"))
            title = it["concept"] or it["chapter"] or it["subject"]
            if is_subj_level:
                sub_loc = "科目層級（簡易模式）"
            else:
                sub_loc = f"{it['subject']}" + (
                    f" · {it['chapter']}" if (it["chapter"] and it["chapter"] != UNCLASSIFIED_CHAPTER and it["chapter"] != title) else ""
                )
            depth_badge = (
                format_depth_badge_html(it.get("taxonomy_depth"))
                if it.get("taxonomy_depth") in DEPTH_SHORT_LABELS
                else ""
            )
            repeat_badge = (
                '<span style="padding:2px 7px; border-radius:4px; font-size:11px; font-weight:600; '
                'background:#FEE2E2; color:#991B1B;">重複出錯</span>'
                if it["is_repeated_weakness"]
                else ""
            )
            cards.append(f"""
            <div style="padding:12px 14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; margin-bottom:8px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
                        <span style="font-size:12px; font-weight:700; color:#2563EB;">#{idx}</span>
                        <strong style="font-size:14px; color:#0F172A;">{_esc(title)}</strong>
                        <span style="font-size:12px; color:#64748B;">（{_esc(sub_loc)}）</span>
                        {depth_badge}
                        {_status_badge(it['diagnosis_status'])}
                        {repeat_badge}
                    </div>
                    <div style="display:flex; align-items:center; gap:10px;">
                        {_acc_bar_html(it['accuracy_rate'])}
                        <span style="font-size:11.5px; color:#475569;">優先指數 {it['priority_score']}</span>
                    </div>
                </div>
                <div style="font-size:12.5px; color:#334155; margin-top:6px;">{_esc(it['diagnosis_reason'])}</div>
                <div style="font-size:11.5px; color:#64748B; margin-top:4px;">
                    樣本：{it['attempt_count']} 題（{_esc(it['confidence_label'])}） ｜ 關聯錯題：{len(it['related_wrong_ids'])} 題 ｜ 最近作答：{render_local_time_html(it['last_practiced_at'])}
                </div>
            </div>
            """)
        return "".join(cards)

    @staticmethod
    def _render_breakdown_table_html(
        items: List[Dict[str, Any]],
        *,
        name_field: str,
        empty_text: str,
    ) -> str:
        if not items:
            return (
                '<div style="padding:14px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                f'border-radius:8px; color:#64748B; font-size:12.5px;">{_esc(empty_text)}</div>'
            )

        rows: List[str] = []
        for it in items:
            name_val = it.get(name_field) or "—"
            rep_txt = f"是（{it['repeated_question_count']} 題重複／錯 {it['wrong_count']} 次）" if it["is_repeated_weakness"] else "否"
            depth_short = DEPTH_SHORT_LABELS.get(it.get("taxonomy_depth") or "", "")
            subj_meta = f"{it['subject']} · {depth_short}" if depth_short else it["subject"]
            rows.append(
                "<tr>"
                f'<td style="padding:8px 10px; border-bottom:1px solid #E2E8F0; font-weight:600; color:#0F172A;">{_esc(name_val)}'
                f'<div style="font-size:11px; color:#64748B; font-weight:400;">{_esc(subj_meta)}</div></td>'
                f'<td style="padding:8px 10px; border-bottom:1px solid #E2E8F0; text-align:center;">{it["attempt_count"]} 題</td>'
                f'<td style="padding:8px 10px; border-bottom:1px solid #E2E8F0;">{_acc_bar_html(it["accuracy_rate"])}</td>'
                f'<td style="padding:8px 10px; border-bottom:1px solid #E2E8F0;">{_status_badge(it["diagnosis_status"])}</td>'
                f'<td style="padding:8px 10px; border-bottom:1px solid #E2E8F0; font-size:12px; color:#334155;">{_esc(it["primary_error_label"])}</td>'
                f'<td style="padding:8px 10px; border-bottom:1px solid #E2E8F0; font-size:12px; color:#475569;">{_esc(rep_txt)}</td>'
                f'<td style="padding:8px 10px; border-bottom:1px solid #E2E8F0; font-size:11.5px; color:#64748B;">{render_local_time_html(it["last_practiced_at"])}</td>'
                "</tr>"
            )
        return (
            '<div style="overflow-x:auto;">'
            '<table style="width:100%; border-collapse:collapse; font-size:12.5px; background:#FFFFFF;">'
            '<thead><tr style="background:#F8FAFC; text-align:left; color:#475569;">'
            '<th style="padding:8px 10px; border-bottom:1px solid #CBD5E1;">項目</th>'
            '<th style="padding:8px 10px; border-bottom:1px solid #CBD5E1; text-align:center;">作答數</th>'
            '<th style="padding:8px 10px; border-bottom:1px solid #CBD5E1;">答對率</th>'
            '<th style="padding:8px 10px; border-bottom:1px solid #CBD5E1;">狀態</th>'
            '<th style="padding:8px 10px; border-bottom:1px solid #CBD5E1;">主要錯誤類型</th>'
            '<th style="padding:8px 10px; border-bottom:1px solid #CBD5E1;">重複出錯</th>'
            '<th style="padding:8px 10px; border-bottom:1px solid #CBD5E1;">最近作答</th>'
            "</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>"
        )

    @staticmethod
    def _render_error_types_html(report: Dict[str, Any]) -> str:
        errs = report["error_type_summary"]
        if not errs:
            return (
                '<div style="padding:14px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; color:#64748B; font-size:12.5px;">目前無確定答錯之紀錄，故無錯誤類型統計。</div>'
            )

        blocks: List[str] = []
        for e in errs:
            ev_html = ""
            if e["evidence_samples"]:
                ev_lis = "".join(f"<li>{_esc(s)}</li>" for s in e["evidence_samples"][:3])
                ev_html = f'<ul style="margin:4px 0 0 18px; font-size:12px; color:#475569;">{ev_lis}</ul>'
            blocks.append(f"""
            <div style="padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; margin-bottom:8px;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                    <strong style="font-size:13px; color:#0F172A;">{_esc(e['label'])}</strong>
                    <span style="font-size:12px; font-weight:700; color:#1E293B;">{e['count']} 次（{e['percentage']:.1f}%）</span>
                </div>
                <div style="height:6px; background:#E2E8F0; border-radius:999px; overflow:hidden; margin:6px 0;">
                    <div style="height:100%; width:{min(100.0, e['percentage'])}%; background:#2563EB;"></div>
                </div>
                <div style="font-size:12px; color:#64748B;">{_esc(e['description'])}</div>
                {ev_html}
            </div>
            """)
        return "".join(blocks)

    @staticmethod
    def _render_recent_records_html(report: Dict[str, Any]) -> str:
        trend = report["recent_trend"]
        recs = trend.get("recent_records") or []
        if not recs:
            return (
                '<div style="padding:14px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; color:#64748B; font-size:12.5px;">尚無近期有效作答紀錄。</div>'
            )

        rows: List[str] = []
        for r in recs:
            badge = (
                '<span style="color:#166534; font-weight:600;">答對</span>'
                if r["is_correct"]
                else f'<span style="color:#991B1B; font-weight:600;">答錯（{_esc(r.get("error_type_label") or "尚未確認")}）</span>'
            )
            concepts_txt = "、".join(r.get("concepts") or [])
            rows.append(
                f'<li style="margin-bottom:6px; font-size:12.5px; color:#334155;">'
                f'<strong>{render_local_time_html(r.get("answered_at"))}</strong> ｜ {_esc(r.get("subject"))} ｜ '
                f'{_esc(r.get("chapter"))} ｜ {_esc(concepts_txt)} → {badge}</li>'
            )
        return f'<ul style="margin:6px 0 0 18px; line-height:1.6;">{"".join(rows)}</ul>'

    @staticmethod
    def _render_data_boundaries_html(report: Dict[str, Any]) -> str:
        insuff = report["insufficient_data_items"]
        uncls = report["unclassified_items"]
        unatt = report["unattempted_material_chapters"]

        parts: List[str] = []

        # A. 樣本不足項目
        if insuff:
            lis = "".join(
                f'<li style="margin-bottom:4px;"><strong>{_esc(it["concept"] or it["chapter"])}</strong>（{_esc(it["subject"])}）：'
                f'有效作答 {it["attempt_count"]} 題（答對率 {it["accuracy_rate"]:.1f}%）— {_esc(it["confidence_label"])}</li>'
                for it in insuff
            )
            parts.append(
                '<div style="padding:12px 14px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px; margin-bottom:10px;">'
                '<div style="font-size:13px; font-weight:700; color:#92400E; margin-bottom:4px;">樣本不足項目（標示「資料不足」，不列入確定弱點）</div>'
                f'<ul style="margin:4px 0 0 18px; font-size:12.5px; color:#78350F;">{lis}</ul></div>'
            )
        else:
            parts.append(
                '<div style="padding:10px 14px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; margin-bottom:10px; font-size:12.5px; color:#64748B;">'
                "目前沒有樣本不足的已分類項目。</div>"
            )

        # B. 尚未分類項目
        if uncls:
            lis = "".join(
                f'<li style="margin-bottom:4px;"><strong>{_esc(it["concept"] or it["chapter"])}</strong>（{_esc(it["subject"])}）：'
                f'共 {it["attempt_count"]} 題（答對 {it["correct_count"]}、答錯 {it["wrong_count"]}）— 缺少可靠章節或概念標籤，未進行臆測歸類</li>'
                for it in uncls
            )
            parts.append(
                '<div style="padding:12px 14px; background:#F8FAFC; border:1px solid #CBD5E1; border-radius:8px; margin-bottom:10px;">'
                '<div style="font-size:13px; font-weight:700; color:#334155; margin-bottom:4px;">尚未分類的項目（缺少章節或知識概念標記）</div>'
                f'<ul style="margin:4px 0 0 18px; font-size:12.5px; color:#475569;">{lis}</ul></div>'
            )

        # C. 尚未作答之教材章節（明確不判為弱點）
        if unatt:
            lis = "".join(
                f'<li style="margin-bottom:4px;"><strong>{_esc(u["chapter"])}</strong>（{_esc(u["subject"])} · {_esc(u["material_title"])}）— {_esc(u["note"])}</li>'
                for u in unatt
            )
            parts.append(
                '<div style="padding:12px 14px; background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:8px;">'
                '<div style="font-size:13px; font-weight:700; color:#475569; margin-bottom:4px;">尚未有作答紀錄的教材章節（不判定為弱點）</div>'
                f'<ul style="margin:4px 0 0 18px; font-size:12.5px; color:#64748B;">{lis}</ul></div>'
            )

        return "".join(parts)

    @staticmethod
    def _render_item_evidence_html(evidence: Optional[Dict[str, Any]]) -> str:
        if evidence is None:
            return (
                '<div style="padding:16px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; color:#64748B; font-size:13px;">請於上方選取任一診斷項目，檢視其關聯錯題與來源練習紀錄明細。</div>'
            )

        it = evidence["item"]
        wrongs = evidence["wrong_questions"]
        recs = evidence["records"]
        title = it["concept"] or it["chapter"] or it["subject"]

        if wrongs:
            w_cards = "".join(
                f'<div style="padding:8px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; margin-bottom:6px;">'
                f'<div style="font-size:12.5px; font-weight:600; color:#0F172A;">[{_esc(w.get("status"))}] '
                f'{_esc((w.get("snapshot") or {}).get("stem", "")[:90])}</div>'
                f'<div style="font-size:12px; color:#475569; margin-top:3px;">累計答錯 {int(w.get("wrong_count", 1))} 次 ｜ '
                f'你的作答：{_esc(str(w.get("last_user_answer") or "—")[:60])} ｜ 錯因：{_esc(w.get("mistake_reason") or "未填寫")}</div>'
                "</div>"
                for w in wrongs[:6]
            )
        else:
            w_cards = '<div style="font-size:12px; color:#64748B;">此項目目前無關聯的錯題本紀錄。</div>'

        rec_lis_parts: List[str] = []
        for r in recs[:10]:
            if r.get("is_correct"):
                outcome_html = '<strong style="color:#166534;">答對</strong>'
            else:
                err_lbl = _esc((r.get("error_info") or {}).get("label") or "尚未確認")
                outcome_html = f'<strong style="color:#991B1B;">答錯</strong>（{err_lbl}）'
            rec_lis_parts.append(
                f'<li style="margin-bottom:4px; font-size:12px; color:#334155;">'
                f'{render_local_time_html(r.get("timestamp"))} ｜ {_esc(r.get("question_type"))} ｜ {outcome_html}</li>'
            )
        rec_lis = "".join(rec_lis_parts)
        acc_txt = f"{it['accuracy_rate']:.1f}%" if it["accuracy_rate"] is not None else "—"
        depth_badge = (
            format_depth_badge_html(it.get("taxonomy_depth"))
            if it.get("taxonomy_depth") in DEPTH_SHORT_LABELS
            else ""
        )
        return f"""
        <div class="sf-diag-evidence" data-item-key="{_esc(it['item_key'])}">
            <div style="padding:12px 14px; background:#F8FAFC; border:1px solid #CBD5E1; border-radius:8px; margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;"><strong>{_esc(title)}</strong>（{_esc(it['subject'])}） {depth_badge} {_status_badge(it['diagnosis_status'])}</div>
                    <div style="font-size:12px; color:#475569;">作答 {it['attempt_count']} 題 · 答對率 {acc_txt} · 主要錯誤類型：{_esc(it['primary_error_label'])}</div>
                </div>
                <div style="font-size:12.5px; color:#334155; margin-top:6px;">{_esc(it['diagnosis_reason'])}</div>
            </div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:10px;">
                <div style="padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12.5px; font-weight:700; color:#0F172A; margin-bottom:6px;">關聯錯題（共 {len(wrongs)} 題）</div>
                    {w_cards}
                </div>
                <div style="padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12.5px; font-weight:700; color:#0F172A; margin-bottom:6px;">來源練習紀錄（共 {len(recs)} 筆）</div>
                    <ul style="margin:4px 0 0 18px;">{rec_lis or "<li>無紀錄</li>"}</ul>
                </div>
            </div>
        </div>
        """

    # ==================== 主畫面建構與跨頁 Payload 準備 ====================

    def build_view(
        self,
        *,
        scope_value: Optional[str] = None,
        selected_item_key: Optional[str] = None,
        notice_html: str = "",
    ) -> Dict[str, Any]:
        scope_choices = self.get_scope_choices()
        valid_scopes = {v for _, v in scope_choices}
        eff_scope = scope_value if scope_value in valid_scopes else SCOPE_GLOBAL_ALL

        ws_id, subj, global_only = self.parse_scope_value(eff_scope)
        report = self.diagnosis_service.diagnose(
            workspace_id=ws_id,
            subject=subj,
            global_only=global_only,
        )

        # 建立可檢視明細的項目下拉選單（優先弱點 -> 概念 -> 章節）
        inspect_choices: List[Tuple[str, str]] = []
        seen_keys = set()

        def _append_items(items: List[Dict[str, Any]], prefix: str) -> None:
            for it in items:
                k = it["item_key"]
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                name = it["concept"] or it["chapter"] or it["subject"]
                acc_txt = f"{it['accuracy_rate']:.1f}%" if it["accuracy_rate"] is not None else "—"
                lbl = f"[{prefix}] {name}（{it['subject']} · {it['attempt_count']} 題 · 答對率 {acc_txt}）"
                inspect_choices.append((lbl, k))

        _append_items(report["priority_review_items"], "優先複習")
        _append_items(
            [c for c in report["concept_performance"] if c["is_classified"] and c["is_sufficient_sample"]],
            "知識概念",
        )
        _append_items(
            [ch for ch in report["chapter_performance"] if ch["is_classified"] and ch["is_sufficient_sample"]],
            "章節",
        )
        _append_items(
            [sb for sb in (report.get("subject_breakdown") or []) if sb.get("is_classified") and sb.get("is_sufficient_sample")],
            "科目",
        )
        _append_items(report["insufficient_data_items"], "資料不足")
        _append_items(report["unclassified_items"], "待分類")

        valid_keys = {v for _, v in inspect_choices}
        eff_key = (
            selected_item_key
            if (selected_item_key and selected_item_key in valid_keys)
            else (inspect_choices[0][1] if inspect_choices else None)
        )
        evidence = self.diagnosis_service.get_item_evidence(report, eff_key) if eff_key else None

        # 僅列出「有足夠資料且已分類」的章節與概念到主表格（避免與樣本不足／未分類混在一起）
        sufficient_chapters = [
            ch for ch in report["chapter_performance"]
            if ch["is_classified"] and ch["is_sufficient_sample"]
        ]
        sufficient_concepts = [
            c for c in report["concept_performance"]
            if c["is_classified"] and c["is_sufficient_sample"]
        ]

        return {
            "report": report,
            "scope_choices": scope_choices,
            "scope_value": eff_scope,
            "notice_html": notice_html,
            "overview_html": self._render_overview_html(report),
            "priority_html": self._render_priority_weaknesses_html(report),
            "chapters_html": self._render_breakdown_table_html(
                sufficient_chapters,
                name_field="chapter",
                empty_text=f"目前尚無已標記章節且有效作答達 {MIN_SAMPLES_FOR_DIAGNOSIS} 題以上之章節表現（請見下方樣本不足／待分類區塊）。",
            ),
            "concepts_html": self._render_breakdown_table_html(
                sufficient_concepts,
                name_field="concept",
                empty_text=f"目前尚無已標記概念且有效作答達 {MIN_SAMPLES_FOR_DIAGNOSIS} 題以上之概念表現（請見下方樣本不足／待分類區塊）。",
            ),
            "error_types_html": self._render_error_types_html(report),
            "recent_records_html": self._render_recent_records_html(report),
            "boundaries_html": self._render_data_boundaries_html(report),
            "inspect_choices": inspect_choices,
            "selected_item_key": eff_key,
            "evidence": evidence,
            "evidence_html": self._render_item_evidence_html(evidence),
            "can_jump_practice": evidence is not None,
            "can_jump_mistakes": bool(evidence and evidence.get("wrong_questions")),
        }

    def prepare_practice_target(
        self,
        scope_value: Optional[str],
        selected_item_key: Optional[str],
    ) -> Dict[str, Any]:
        """組裝傳遞給「個人化練習」之弱點練習目標 payload"""
        view = self.build_view(scope_value=scope_value, selected_item_key=selected_item_key)
        ev = view.get("evidence")
        if not ev:
            return {
                "ok": False,
                "payload": None,
                "notice_html": _render_notice_html("請先選取一個弱點或知識概念項目，再建立針對性個人化練習。", "warning"),
            }
        payload = ev["practice_payload"]
        return {
            "ok": True,
            "payload": payload,
            "notice_html": _render_notice_html(
                f"已準備將弱點範圍「{payload.get('unit_or_concept') or payload.get('subject')}」帶入個人化練習。",
                "success",
            ),
        }

    def prepare_mistakes_target(
        self,
        scope_value: Optional[str],
        selected_item_key: Optional[str],
    ) -> Dict[str, Any]:
        """組裝傳遞給「錯題管理」之篩選與指定錯題 payload"""
        view = self.build_view(scope_value=scope_value, selected_item_key=selected_item_key)
        ev = view.get("evidence")
        if not ev or not ev.get("wrong_questions"):
            return {
                "ok": False,
                "payload": None,
                "notice_html": _render_notice_html("此診斷項目目前沒有關聯的錯題紀錄可跳轉。", "warning"),
            }
        payload = ev["mistakes_payload"]
        return {
            "ok": True,
            "payload": payload,
            "notice_html": _render_notice_html("已準備前往「錯題管理」檢視相關錯題。", "success"),
        }

    def prepare_study_plan_target(
        self,
        scope_value: Optional[str],
        selected_item_key: Optional[str],
    ) -> Dict[str, Any]:
        """組裝傳遞給「讀書規劃」之針對性弱點讀書任務 payload"""
        view = self.build_view(scope_value=scope_value, selected_item_key=selected_item_key)
        ev = view.get("evidence")
        if not ev:
            return {
                "ok": False,
                "payload": None,
                "notice_html": _render_notice_html("請先選取一個弱點或知識概念項目，再加入讀書計畫任務。", "warning"),
            }
        it = ev["item"]
        p_payload = ev["practice_payload"]
        payload = {
            "workspace_id": p_payload.get("workspace_id"),
            "subject": p_payload.get("subject", ""),
            "subject_id": p_payload.get("subject_id"),
            "chapter_id": p_payload.get("chapter_id"),
            "concept_id": p_payload.get("concept_id"),
            "unit_or_concept": p_payload.get("unit_or_concept", ""),
            "chapter": it.get("chapter", ""),
            "related_wrong_ids": list(it.get("related_wrong_ids") or []),
        }
        return {
            "ok": True,
            "payload": payload,
            "notice_html": _render_notice_html(
                f"已準備將弱點「{payload.get('unit_or_concept') or payload.get('subject')}」加入讀書計畫任務。",
                "success",
            ),
        }


def render_diagnosis_page(
    *,
    app_blocks: Optional[gr.Blocks] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_enter_token: Optional[gr.State] = None,
    page_name: str = "學習診斷",
    controller: Optional[LearningDiagnosisController] = None,
    practice_weakness_state: Optional[gr.State] = None,
    mistakes_filter_state: Optional[gr.State] = None,
    diagnosis_scope_state: Optional[gr.State] = None,
    study_plan_weakness_state: Optional[gr.State] = None,
    practice_page_name: str = "個人化練習",
    mistakes_page_name: str = "錯題管理",
    study_plan_page_name: str = "讀書規劃",
    auth_identity_state: Optional[gr.State] = None,
):
    """渲染「學習診斷」頁面並串接跨頁弱點練習與錯題檢視"""
    ctrl = controller if controller is not None else LearningDiagnosisController()
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)

    def _build_empty_diag_view() -> Dict[str, Any]:
        return {
            "scope_choices": [("全部學習範圍", SCOPE_GLOBAL_ALL)],
            "scope_value": SCOPE_GLOBAL_ALL,
            "notice_html": "<div style='padding: 12px; color: #64748B;'>尚未載入學習診斷資料，請先完成個人化練習或切換範圍。</div>",
            "overview_html": "<div style='padding: 16px; text-align: center; color: #94A3B8;'>尚無有效作答與錯題紀錄。</div>",
            "priority_html": "<div style='padding: 16px; text-align: center; color: #94A3B8;'>尚無弱點優先順序建議。</div>",
            "inspect_choices": [],
            "selected_item_key": None,
            "can_jump_practice": False,
            "can_jump_mistakes": False,
            "evidence_html": "<div style='padding: 16px; text-align: center; color: #94A3B8;'>請先選擇弱點項目查看作答證據。</div>",
            "chapters_html": "<div style='padding: 12px; color: #94A3B8;'>尚無章節統計。</div>",
            "concepts_html": "<div style='padding: 12px; color: #94A3B8;'>尚無概念統計。</div>",
            "error_types_html": "<div style='padding: 12px; color: #94A3B8;'>尚無錯誤類型分布。</div>",
            "recent_records_html": "<div style='padding: 12px; color: #94A3B8;'>尚無近期作答軌跡。</div>",
            "boundaries_html": "",
        }

    def _resolve_diag_ctrl(
        ident: Optional[Dict[str, Any]],
        callback_name: str,
    ) -> Optional[LearningDiagnosisController]:
        from src.data.user_storage_context import (
            build_user_practice_stack,
            describe_identity_for_log,
        )
        diag = describe_identity_for_log(ident)
        stack = build_user_practice_stack(ident)
        if stack is None:
            logger.info(
                "[ISOLATION_DIAG] page=diagnosis callback=%s identity_present=%s identity_type=%s "
                "guest_session_valid=%s storage_scope=%s action=deny_global_fallback",
                callback_name,
                diag["identity_present"],
                diag["identity_type"],
                diag["guest_session_valid"],
                diag["storage_scope"],
            )
            return None
        logger.info(
            "[ISOLATION_DIAG] page=diagnosis callback=%s identity_present=%s identity_type=%s "
            "guest_session_valid=%s storage_scope=%s",
            callback_name,
            diag["identity_present"],
            diag["identity_type"],
            diag["guest_session_valid"],
            diag["storage_scope"],
        )
        return LearningDiagnosisController(diagnosis_service=stack["diagnosis_service"])

    # 建構期不讀取全域練習與錯題資料，改由 page_enter_token 依當前身分載入
    init_v = _build_empty_diag_view()

    with gr.Column(visible=False) as page_container:
        gr.HTML("""
        <div class="sf-card" style="margin-bottom: 14px;">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                <h2 style="font-size:20px; font-weight:700; margin:0; color:#0F172A;">學習診斷與知識弱點分析</h2>
                <span class="sf-badge badge-primary" style="font-size:12px;">實證分析 · 零 AI 亦可運作</span>
            </div>
            <p style="margin:0; font-size:13px; color:#64748B;">
                依據您真實的練習紀錄、錯題紀錄與教材章節進行可解釋的弱點分析。不同課程工作區嚴格隔離；樣本不足、尚未分類與未作答章節皆清楚區分，絕不捏造結論。
            </p>
        </div>
        """)

        # 範圍切換列
        with gr.Group(elem_classes=["sf-card"]):
            with gr.Row():
                scope_dd = gr.Dropdown(
                    label="選擇診斷範圍（課程工作區或全域科目）",
                    choices=init_v["scope_choices"],
                    value=init_v["scope_value"],
                    interactive=True,
                    scale=4,
                )
                refresh_btn = gr.Button("重新整理診斷資料", variant="secondary", scale=1)
            notice_html = gr.HTML(value=init_v["notice_html"])
            overview_html = gr.HTML(value=init_v["overview_html"])

        # 優先複習弱點＋點選查證與跨頁行動
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom:8px;">
                <h3 class="sf-card-title">建議優先複習的弱點項目（資料充足）</h3>
                <span style="font-size:12px; color:#64748B;">綜合錯誤率、重複出錯、未掌握錯題與近期表現排序</span>
            </div>
            """)
            priority_html = gr.HTML(value=init_v["priority_html"])

            gr.HTML('<div style="margin:12px 0 6px 0; font-size:13px; font-weight:700; color:#0F172A;">點選項目查看關聯錯題、來源練習紀錄並立即補強</div>')
            with gr.Row():
                inspect_dd = gr.Dropdown(
                    label="選擇診斷項目檢視證據明細",
                    choices=init_v["inspect_choices"],
                    value=init_v["selected_item_key"],
                    interactive=True,
                    scale=4,
                )
            with gr.Row():
                jump_practice_btn = gr.Button(
                    "針對此弱點建立個人化練習",
                    variant="primary",
                    interactive=init_v["can_jump_practice"],
                    scale=2,
                )
                jump_mistakes_btn = gr.Button(
                    "前往「錯題管理」檢視相關錯題",
                    variant="secondary",
                    interactive=init_v["can_jump_mistakes"],
                    scale=2,
                )
                jump_study_plan_btn = gr.Button(
                    "加入「讀書規劃」弱點補強任務",
                    variant="secondary",
                    interactive=init_v["can_jump_practice"],
                    scale=2,
                )
            evidence_html = gr.HTML(value=init_v["evidence_html"])

        # 各章節與知識概念表現
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Group(elem_classes=["sf-card"]):
                    gr.HTML('<h3 class="sf-card-title" style="margin-bottom:8px;">各章節答題表現（資料充足）</h3>')
                    chapters_html = gr.HTML(value=init_v["chapters_html"])
            with gr.Column(scale=1):
                with gr.Group(elem_classes=["sf-card"]):
                    gr.HTML('<h3 class="sf-card-title" style="margin-bottom:8px;">各知識概念表現（資料充足）</h3>')
                    concepts_html = gr.HTML(value=init_v["concepts_html"])

        # 常見錯誤類型與近期作答紀錄
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Group(elem_classes=["sf-card"]):
                    gr.HTML('<h3 class="sf-card-title" style="margin-bottom:8px;">常見錯誤類型分布</h3>')
                    error_types_html = gr.HTML(value=init_v["error_types_html"])
            with gr.Column(scale=1):
                with gr.Group(elem_classes=["sf-card"]):
                    gr.HTML('<h3 class="sf-card-title" style="margin-bottom:8px;">近期有效作答軌跡</h3>')
                    recent_records_html = gr.HTML(value=init_v["recent_records_html"])

        # 樣本不足、尚未分類與未作答章節（清楚分離）
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom:8px;">
                <h3 class="sf-card-title">資料邊界與待累積項目</h3>
                <span style="font-size:12px; color:#64748B;">樣本不足、尚未分類與未作答章節皆獨立呈現，不混入確定弱點</span>
            </div>
            """)
            boundaries_html = gr.HTML(value=init_v["boundaries_html"])

        view_outputs = [
            scope_dd,
            notice_html,
            overview_html,
            priority_html,
            inspect_dd,
            jump_practice_btn,
            jump_mistakes_btn,
            jump_study_plan_btn,
            evidence_html,
            chapters_html,
            concepts_html,
            error_types_html,
            recent_records_html,
            boundaries_html,
        ]

        def _pack(v: Dict[str, Any]):
            return (
                gr.update(choices=v["scope_choices"], value=v["scope_value"]),
                v["notice_html"],
                v["overview_html"],
                v["priority_html"],
                gr.update(choices=v["inspect_choices"], value=v["selected_item_key"]),
                gr.update(interactive=v["can_jump_practice"]),
                gr.update(interactive=v["can_jump_mistakes"]),
                gr.update(interactive=v["can_jump_practice"]),
                v["evidence_html"],
                v["chapters_html"],
                v["concepts_html"],
                v["error_types_html"],
                v["recent_records_html"],
                v["boundaries_html"],
            )

        def _scoped_build(sc, key, ident, cb_name):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl = _resolve_diag_ctrl(ident, cb_name)
            if scoped_ctrl is None:
                return _pack(_build_empty_diag_view())
            with user_storage_scopes(ident):
                return _pack(scoped_ctrl.build_view(scope_value=sc, selected_item_key=key))

        scope_dd.input(
            fn=lambda sc, ident: _scoped_build(sc, None, ident, "scope_dd.input"),
            inputs=[scope_dd, local_ident_state],
            outputs=view_outputs,
        )
        refresh_btn.click(
            fn=lambda sc, key, ident: _scoped_build(sc, key, ident, "refresh_btn.click"),
            inputs=[scope_dd, inspect_dd, local_ident_state],
            outputs=view_outputs,
        )
        inspect_dd.input(
            fn=lambda sc, key, ident: _scoped_build(sc, key, ident, "inspect_dd.input"),
            inputs=[scope_dd, inspect_dd, local_ident_state],
            outputs=view_outputs,
        )

        # 跨頁跳轉：針對弱點建立個人化練習
        if nav_radio is not None and practice_weakness_state is not None:
            def _on_prepare_practice(sc, key, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl = _resolve_diag_ctrl(ident, "_on_prepare_practice")
                if scoped_ctrl is None:
                    return None, _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                with user_storage_scopes(ident):
                    res = scoped_ctrl.prepare_practice_target(sc, key)
                return (res["payload"] if res["ok"] else None), res["notice_html"]

            jump_practice_btn.click(
                fn=_on_prepare_practice,
                inputs=[scope_dd, inspect_dd, local_ident_state],
                outputs=[practice_weakness_state, notice_html],
            ).then(
                fn=lambda payload: gr.update(value=practice_page_name) if payload else gr.skip(),
                inputs=[practice_weakness_state],
                outputs=[nav_radio],
            )
        else:
            def _on_prepare_practice_only(sc, key, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl = _resolve_diag_ctrl(ident, "_on_prepare_practice_only")
                if scoped_ctrl is None:
                    return _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                with user_storage_scopes(ident):
                    return scoped_ctrl.prepare_practice_target(sc, key)["notice_html"]

            jump_practice_btn.click(
                fn=_on_prepare_practice_only,
                inputs=[scope_dd, inspect_dd, local_ident_state],
                outputs=[notice_html],
            )

        # 跨頁跳轉：前往錯題管理檢視相關錯題
        if nav_radio is not None and mistakes_filter_state is not None:
            def _on_prepare_mistakes(sc, key, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl = _resolve_diag_ctrl(ident, "_on_prepare_mistakes")
                if scoped_ctrl is None:
                    return None, _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                with user_storage_scopes(ident):
                    res = scoped_ctrl.prepare_mistakes_target(sc, key)
                return (res["payload"] if res["ok"] else None), res["notice_html"]

            jump_mistakes_btn.click(
                fn=_on_prepare_mistakes,
                inputs=[scope_dd, inspect_dd, local_ident_state],
                outputs=[mistakes_filter_state, notice_html],
            ).then(
                fn=lambda payload: gr.update(value=mistakes_page_name) if payload else gr.skip(),
                inputs=[mistakes_filter_state],
                outputs=[nav_radio],
            )
        else:
            def _on_prepare_mistakes_only(sc, key, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl = _resolve_diag_ctrl(ident, "_on_prepare_mistakes_only")
                if scoped_ctrl is None:
                    return _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                with user_storage_scopes(ident):
                    return scoped_ctrl.prepare_mistakes_target(sc, key)["notice_html"]

            jump_mistakes_btn.click(
                fn=_on_prepare_mistakes_only,
                inputs=[scope_dd, inspect_dd, local_ident_state],
                outputs=[notice_html],
            )

        # 跨頁跳轉：加入讀書規劃弱點補強任務
        if nav_radio is not None and study_plan_weakness_state is not None:
            def _on_prepare_study_plan(sc, key, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl = _resolve_diag_ctrl(ident, "_on_prepare_study_plan")
                if scoped_ctrl is None:
                    return None, _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                with user_storage_scopes(ident):
                    res = scoped_ctrl.prepare_study_plan_target(sc, key)
                return (res["payload"] if res["ok"] else None), res["notice_html"]

            jump_study_plan_btn.click(
                fn=_on_prepare_study_plan,
                inputs=[scope_dd, inspect_dd, local_ident_state],
                outputs=[study_plan_weakness_state, notice_html],
            ).then(
                fn=lambda payload: gr.update(value=study_plan_page_name) if payload else gr.skip(),
                inputs=[study_plan_weakness_state],
                outputs=[nav_radio],
            )
        else:
            def _on_prepare_study_plan_only(sc, key, ident):
                from src.data.user_storage_context import user_storage_scopes
                scoped_ctrl = _resolve_diag_ctrl(ident, "_on_prepare_study_plan_only")
                if scoped_ctrl is None:
                    return _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
                with user_storage_scopes(ident):
                    return scoped_ctrl.prepare_study_plan_target(sc, key)["notice_html"]

            jump_study_plan_btn.click(
                fn=_on_prepare_study_plan_only,
                inputs=[scope_dd, inspect_dd, local_ident_state],
                outputs=[notice_html],
            )

        # 頁面進入與載入自動刷新（由 app.py 單一路由分派器透過 page_enter_token 觸發）
        if page_enter_token is not None:
            if diagnosis_scope_state is not None:
                def _on_page_enter_with_scope(target_ws_id, cur_sc, cur_key, ident):
                    from src.data.user_storage_context import user_storage_scopes
                    scoped_ctrl = _resolve_diag_ctrl(ident, "_on_page_enter_with_scope")
                    if scoped_ctrl is None:
                        return (*_pack(_build_empty_diag_view()), None)
                    next_sc = scoped_ctrl.encode_workspace_scope(target_ws_id) if target_ws_id else cur_sc
                    next_key = None if target_ws_id else cur_key
                    with user_storage_scopes(ident):
                        return (*_pack(scoped_ctrl.build_view(scope_value=next_sc, selected_item_key=next_key)), None)

                page_enter_token.change(
                    fn=_on_page_enter_with_scope,
                    inputs=[diagnosis_scope_state, scope_dd, inspect_dd, local_ident_state],
                    outputs=view_outputs + [diagnosis_scope_state],
                    show_progress="hidden",
                )
            else:
                def _on_page_enter(cur_sc, cur_key, ident):
                    return _scoped_build(cur_sc, cur_key, ident, "_on_page_enter")

                page_enter_token.change(
                    fn=_on_page_enter,
                    inputs=[scope_dd, inspect_dd, local_ident_state],
                    outputs=view_outputs,
                    show_progress="hidden",
                )

        if app_blocks is not None and page_enter_token is None:
            app_blocks.load(
                fn=lambda sc, key, ident: _scoped_build(sc, key, ident, "app_blocks.load"),
                inputs=[scope_dd, inspect_dd, local_ident_state],
                outputs=view_outputs,
                show_progress="hidden",
            )

    return page_container
