# src/ui/pages/flashcards_panel.py
"""StudyFlow 快速複習卡（Flashcards）UI 面板。

設計原則：
1. 建構期一律採用安全空白初始值，絕不讀取全域 data/local/。
2. 所有讀取、生成、編輯、刪除、複習紀錄皆嚴格透過 local_ident_state 隔離。
3. 延續 StudyFlow 簡潔灰白學術風格，卡片正反面清楚、支援上一張／下一張／隨機複習與科目章節篩選。
"""

from __future__ import annotations

import html
import random
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from src.utils.time_utils import render_local_time_html
from src.data.flashcard_service import (
    FlashcardService,
    REVIEW_STATUS_LABELS,
)
from src.data.llm_client import LLMClient
from src.data.user_storage_context import UserStorageContext, user_storage_scopes


def _render_notice(msg: str, level: str = "info") -> str:
    if not msg:
        return ""
    styles = {
        "info": ("#F8FAFC", "#CBD5E1", "#334155"),
        "success": ("#ECFDF5", "#A7F3D0", "#065F46"),
        "warning": ("#FFFBEB", "#FDE68A", "#92400E"),
        "error": ("#FEF2F2", "#FECACA", "#991B1B"),
    }
    bg, border, color = styles.get(level, styles["info"])
    return (
        f'<div style="padding:8px 12px;border-radius:8px;background:{bg};'
        f'border:1px solid {border};color:{color};font-size:12.5px;margin:6px 0;">'
        f'{html.escape(msg)}</div>'
    )


def _render_stats_bar(cards: List[Dict[str, Any]]) -> str:
    total = len(cards)
    mastered = sum(1 for c in cards if c.get("review_status") == "mastered")
    learning = sum(1 for c in cards if c.get("review_status") == "learning")
    unreviewed = total - mastered - learning
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:10px;font-size:12.5px;color:#475569;margin-bottom:10px;">'
        f'<span>總計：<b>{total}</b> 張</span>'
        f'<span>｜已掌握：<b style="color:#0F766E;">{mastered}</b></span>'
        f'<span>｜複習中：<b style="color:#B45309;">{learning}</b></span>'
        f'<span>｜未複習：<b>{unreviewed}</b></span>'
        '</div>'
    )


def _render_card_stage_html(
    cards: List[Dict[str, Any]],
    index: int,
    flipped: bool,
) -> str:
    if not cards:
        return (
            '<div style="padding:36px 20px;border:1px dashed #CBD5E1;border-radius:12px;'
            'background:#F8FAFC;text-align:center;color:#64748B;">'
            '<div style="font-size:15px;font-weight:700;color:#334155;margin-bottom:6px;">尚未有符合條件的複習卡</div>'
            '<div style="font-size:13px;">可由上方從教材、重點筆記或錯題本自動產生，或在下方手動新增卡片。</div>'
            '</div>'
        )

    safe_idx = max(0, min(index, len(cards) - 1))
    card = cards[safe_idx]
    subj = html.escape(str(card.get("subject") or "未分類科目"))
    chap = html.escape(str(card.get("chapter") or "一般章節"))
    src = html.escape(str(card.get("source_label") or "手動建立"))
    status_code = str(card.get("review_status") or "new")
    status_lbl = REVIEW_STATUS_LABELS.get(status_code, "未複習")
    review_cnt = int(card.get("review_count") or 0)
    last_rev = render_local_time_html(card.get("last_reviewed_at"), empty_text="尚未複習")
    mod_badge = (
        ' <span style="padding:2px 7px;border-radius:999px;background:#EFF6FF;color:#1D4ED8;font-size:11px;font-weight:600;">已手動編輯（受保護）</span>'
        if card.get("user_modified")
        else ""
    )

    side_label = "反面 — 參考答案" if flipped else "正面 — 問題"
    side_bg = "#F0FDFA" if flipped else "#FFFFFF"
    side_border = "#99F6E4" if flipped else "#CBD5E1"
    body_text = html.escape(str(card.get("answer") if flipped else card.get("question") or "")).replace("\n", "<br/>")

    return (
        f'<div style="padding:22px 24px;border:1.5px solid {side_border};border-radius:12px;'
        f'background:{side_bg};min-height:190px;display:flex;flex-direction:column;justify-content:space-between;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">'
        '<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">'
        f'<span style="padding:2px 8px;border-radius:999px;background:#0F172A;color:#FFFFFF;font-size:11.5px;font-weight:600;">{side_label}</span>'
        f'<span style="padding:2px 8px;border-radius:999px;background:#F1F5F9;color:#334155;font-size:11.5px;">{subj} · {chap}</span>'
        f'{mod_badge}'
        '</div>'
        f'<div style="font-size:12px;font-weight:600;color:#475569;">第 {safe_idx + 1} / {len(cards)} 張</div>'
        '</div>'
        f'<div style="font-size:16px;line-height:1.75;color:#0F172A;padding:10px 4px;word-break:break-word;">{body_text}</div>'
        '<div style="margin-top:14px;padding-top:10px;border-top:1px solid #E2E8F0;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:12px;color:#64748B;">'
        f'<span>來源：{src}</span>'
        f'<span>狀態：{html.escape(status_lbl)}（已複習 {review_cnt} 次｜最後複習：{html.escape(last_rev)}）</span>'
        '</div>'
        '</div>'
    )


def _load_user_source_choices(ident: Optional[Dict[str, Any]]) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """載入目前使用者自己的教材與重點筆記下拉選項（嚴格隔離）。"""
    if not isinstance(ident, dict):
        return [], []
    try:
        ctx = UserStorageContext.from_identity(ident)
    except ValueError:
        return [], []

    mat_choices: List[Tuple[str, str]] = []
    try:
        from src.data.material_service import MaterialService

        with user_storage_scopes(ident):
            mats = MaterialService.get_all_materials() or []
        for m in mats:
            mid = str(m.get("id") or m.get("material_id") or "").strip()
            name = str(m.get("filename") or m.get("title") or mid).strip()
            subj = str(m.get("subject") or "").strip()
            if mid:
                lbl = f"[{subj}] {name}" if subj else name
                mat_choices.append((lbl, mid))
    except Exception:
        pass

    note_choices: List[Tuple[str, str]] = []
    try:
        from src.data.study_note_repository import JsonStudyNoteRepository

        nrepo = JsonStudyNoteRepository(storage_dir=ctx.get_path("study_notes", ensure_dir=True))
        notes = nrepo.list_index_entries(include_deleted=False) or []
        for n in notes:
            nid = str(n.get("note_id") or "").strip()
            title = str(n.get("title") or nid).strip()
            subj = str(n.get("subject_name") or "").strip()
            if nid:
                lbl = f"[{subj}] {title}" if subj else title
                note_choices.append((lbl, nid))
    except Exception:
        pass

    return mat_choices, note_choices


def render_flashcards_panel(
    *,
    auth_identity_state: Optional[gr.State] = None,
    page_enter_token: Optional[gr.State] = None,
    tab_component: Optional[gr.Tab] = None,
):
    """渲染快速複習卡（Flashcards）面板。"""
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)
    deck_state = gr.State(value=[])
    idx_state = gr.State(value=0)
    flipped_state = gr.State(value=False)

    with gr.Column(elem_classes=["sf-card"]):
        gr.HTML(
            '<div style="margin-bottom:10px;">'
            '<div style="font-size:17px;font-weight:700;color:#0F172A;">快速複習卡（Flashcards）</div>'
            '<div style="font-size:13px;color:#64748B;">從教材、重點筆記或錯題弱點自動產生問答卡，支援翻面自測、隨機抽題與手動編輯保護。</div>'
            '</div>'
        )

        # 1. 產生複習卡區
        with gr.Accordion("從教材、筆記或錯題產生複習卡", open=False):
            with gr.Row():
                mat_dd = gr.Dropdown(label="選擇教材", choices=[], value=None, interactive=True, scale=3)
                gen_mat_btn = gr.Button("從教材產生", variant="primary", scale=1)
            with gr.Row():
                note_dd = gr.Dropdown(label="選擇重點筆記（StudyNote）", choices=[], value=None, interactive=True, scale=3)
                gen_note_btn = gr.Button("從筆記產生", variant="primary", scale=1)
            with gr.Row():
                gen_diag_btn = gr.Button("從學習診斷弱點產生複習卡", variant="primary", scale=2)
                gen_wrong_btn = gr.Button("從錯題本產生加強複習卡", variant="secondary", scale=2)
                refresh_src_btn = gr.Button("重新整理來源清單", variant="secondary", scale=1)

        # 2. 篩選與統計列
        with gr.Row():
            subj_filter_dd = gr.Dropdown(
                label="科目篩選",
                choices=["全部科目"],
                value="全部科目",
                interactive=True,
                scale=2,
            )
            chap_filter_dd = gr.Dropdown(
                label="章節篩選",
                choices=["全部章節"],
                value="全部章節",
                interactive=True,
                scale=2,
            )
            refresh_deck_btn = gr.Button("重新載入卡片", variant="secondary", scale=1)

        notice_html = gr.HTML(value="")
        stats_html = gr.HTML(value=_render_stats_bar([]))

        # 3. 翻面複習卡主區
        card_stage_html = gr.HTML(value=_render_card_stage_html([], 0, False))

        with gr.Row():
            flip_btn = gr.Button("翻面（顯示答案／問題）", variant="primary", scale=2)
            prev_btn = gr.Button("上一張", variant="secondary", scale=1)
            next_btn = gr.Button("下一張", variant="secondary", scale=1)
            random_btn = gr.Button("隨機複習", variant="secondary", scale=1)

        with gr.Row():
            mark_learning_btn = gr.Button("標記：複習中", variant="secondary", scale=1)
            mark_mastered_btn = gr.Button("標記：已掌握", variant="secondary", scale=1)
            delete_card_btn = gr.Button("刪除目前卡片", variant="stop", scale=1)

        # 4. 手動新增／編輯卡片
        with gr.Accordion("新增或編輯複習卡（手動修改後將受保護，不會被 AI 覆蓋）", open=False):
            edit_card_id_state = gr.State(value="")
            with gr.Row():
                edit_subj_tb = gr.Textbox(label="科目", placeholder="例如：統計學", scale=1)
                edit_chap_tb = gr.Textbox(label="章節", placeholder="例如：第三章 條件機率", scale=1)
            edit_q_tb = gr.Textbox(label="正面問題", lines=2, placeholder="輸入複習問題")
            edit_a_tb = gr.Textbox(label="反面答案", lines=3, placeholder="輸入參考答案或重點")
            with gr.Row():
                load_current_btn = gr.Button("載入目前卡片進行編輯", variant="secondary")
                save_edit_btn = gr.Button("儲存變更（編輯目前卡片）", variant="primary")
                create_new_btn = gr.Button("新增為獨立卡片", variant="secondary")

    # ==================== Callbacks ====================

    def _build_deck_outputs(
        ident: Optional[Dict[str, Any]],
        subj: str = "全部科目",
        chap: str = "全部章節",
        idx: int = 0,
        flipped: bool = False,
        notice: str = "",
        level: str = "info",
    ):
        opts = FlashcardService.list_filter_options(ident, subject=subj)
        subj_choices = ["全部科目"] + opts["subjects"]
        eff_subj = subj if subj in subj_choices else "全部科目"
        chap_choices = ["全部章節"] + opts["chapters"]
        eff_chap = chap if chap in chap_choices else "全部章節"
        cards = FlashcardService.list_cards(ident, subject=eff_subj, chapter=eff_chap)
        safe_idx = max(0, min(idx, len(cards) - 1)) if cards else 0
        return (
            cards,
            safe_idx,
            flipped,
            gr.update(choices=subj_choices, value=eff_subj),
            gr.update(choices=chap_choices, value=eff_chap),
            _render_stats_bar(cards),
            _render_card_stage_html(cards, safe_idx, flipped),
            _render_notice(notice, level),
        )

    deck_outputs = [
        deck_state,
        idx_state,
        flipped_state,
        subj_filter_dd,
        chap_filter_dd,
        stats_html,
        card_stage_html,
        notice_html,
    ]

    def on_refresh_sources(ident):
        mats, notes = _load_user_source_choices(ident)
        return (
            gr.update(choices=mats, value=mats[0][1] if mats else None),
            gr.update(choices=notes, value=notes[0][1] if notes else None),
        )

    def on_page_enter(ident):
        mats, notes = _load_user_source_choices(ident)
        base = _build_deck_outputs(ident, "全部科目", "全部章節", 0, False, "")
        return (
            gr.update(choices=mats, value=mats[0][1] if mats else None),
            gr.update(choices=notes, value=notes[0][1] if notes else None),
            *base,
        )

    def on_filter_change(ident, subj, chap):
        return _build_deck_outputs(ident, subj, chap, 0, False, "")

    def on_gen_material(ident, mid, subj, chap):
        if not mid:
            return _build_deck_outputs(ident, subj, chap, 0, False, "請先選擇一份教材。", "warning")
        res = FlashcardService.generate_from_material(ident, mid, count=5, llm_client=LLMClient())
        if not res.get("success"):
            return _build_deck_outputs(ident, subj, chap, 0, False, str(res.get("error") or "產生失敗"), "error")
        msg = f"已從教材產生 {res['added_count']} 張複習卡（保護 {res['protected_user_modified_count']} 張手動修改卡片）。"
        return _build_deck_outputs(ident, "全部科目", "全部章節", 0, False, msg, "success")

    def on_gen_note(ident, nid, subj, chap):
        if not nid:
            return _build_deck_outputs(ident, subj, chap, 0, False, "請先選擇一份重點筆記。", "warning")
        res = FlashcardService.generate_from_study_note(ident, nid, count=5, llm_client=LLMClient())
        if not res.get("success"):
            return _build_deck_outputs(ident, subj, chap, 0, False, str(res.get("error") or "產生失敗"), "error")
        msg = f"已從重點筆記產生 {res['added_count']} 張複習卡（保護 {res['protected_user_modified_count']} 張手動修改卡片）。"
        return _build_deck_outputs(ident, "全部科目", "全部章節", 0, False, msg, "success")

    def on_gen_diag(ident, subj, chap):
        res = FlashcardService.generate_from_diagnosis(ident, subject=subj)
        if not res.get("success"):
            return _build_deck_outputs(ident, subj, chap, 0, False, str(res.get("error") or "目前尚無學習診斷弱點資料"), "warning")
        prot = int(res.get("protected_user_modified_count") or 0)
        msg = f"已從個人學習診斷弱點產生 {res['added_count']} 張複習卡" + (f"（已保護 {prot} 張手動編輯卡片）" if prot else "") + "。"
        return _build_deck_outputs(ident, "全部科目", "全部章節", 0, False, msg, "success")

    def on_gen_wrong(ident, subj, chap):
        res = FlashcardService.generate_from_wrong_questions_and_diagnosis(ident, subject=subj)
        if not res.get("success"):
            return _build_deck_outputs(ident, subj, chap, 0, False, str(res.get("error") or "產生失敗"), "warning")
        msg = f"已從錯題與弱點產生 {res['added_count']} 張加強複習卡。"
        return _build_deck_outputs(ident, "全部科目", "全部章節", 0, False, msg, "success")

    def on_flip(cards, idx, flipped):
        new_flipped = not bool(flipped)
        return new_flipped, _render_card_stage_html(cards, idx, new_flipped)

    def on_step(delta: int):
        def _fn(cards, idx):
            if not cards:
                return 0, False, _render_card_stage_html([], 0, False)
            new_idx = (int(idx) + delta) % len(cards)
            return new_idx, False, _render_card_stage_html(cards, new_idx, False)
        return _fn

    def on_random(cards, idx):
        if not cards:
            return 0, False, _render_card_stage_html([], 0, False)
        if len(cards) == 1:
            return 0, False, _render_card_stage_html(cards, 0, False)
        choices = [i for i in range(len(cards)) if i != int(idx)]
        new_idx = random.choice(choices)
        return new_idx, False, _render_card_stage_html(cards, new_idx, False)

    def _make_review_handler(status: str):
        def _fn(ident, cards, idx, subj, chap):
            if not cards:
                return _build_deck_outputs(ident, subj, chap, 0, False, "目前沒有可標記的卡片。", "warning")
            cid = cards[max(0, min(int(idx), len(cards) - 1))]["card_id"]
            FlashcardService.record_review(ident, cid, status)
            lbl = REVIEW_STATUS_LABELS.get(status, status)
            return _build_deck_outputs(ident, subj, chap, int(idx), False, f"已標記為「{lbl}」。", "success")
        return _fn

    def on_delete_current(ident, cards, idx, subj, chap):
        if not cards:
            return _build_deck_outputs(ident, subj, chap, 0, False, "目前沒有可刪除的卡片。", "warning")
        cid = cards[max(0, min(int(idx), len(cards) - 1))]["card_id"]
        FlashcardService.delete_card(ident, cid)
        return _build_deck_outputs(ident, subj, chap, max(0, int(idx) - 1), False, "已刪除該張複習卡。", "info")

    def on_load_for_edit(cards, idx):
        if not cards:
            return "", "", "", "", "", _render_notice("目前沒有可編輯的卡片。", "warning")
        c = cards[max(0, min(int(idx), len(cards) - 1))]
        return (
            c["card_id"],
            c.get("subject", ""),
            c.get("chapter", ""),
            c.get("question", ""),
            c.get("answer", ""),
            _render_notice("已載入目前卡片，修改後請點擊「儲存變更」。", "info"),
        )

    def on_save_edit(ident, cid, subj_in, chap_in, q_in, a_in, cur_subj, cur_chap, cur_idx):
        if not str(cid or "").strip():
            return _build_deck_outputs(ident, cur_subj, cur_chap, cur_idx, False, "請先點擊「載入目前卡片進行編輯」。", "warning")
        try:
            updated = FlashcardService.update_card(
                ident,
                cid,
                question=q_in,
                answer=a_in,
                subject=subj_in,
                chapter=chap_in,
            )
            if not updated:
                return _build_deck_outputs(ident, cur_subj, cur_chap, cur_idx, False, "找不到該卡片。", "error")
            return _build_deck_outputs(ident, cur_subj, cur_chap, cur_idx, False, "已儲存編輯（此卡已標記為手動修改保護）。", "success")
        except ValueError as exc:
            return _build_deck_outputs(ident, cur_subj, cur_chap, cur_idx, False, str(exc), "error")

    def on_create_new(ident, subj_in, chap_in, q_in, a_in):
        try:
            FlashcardService.create_card(
                ident,
                question=q_in,
                answer=a_in,
                subject=subj_in or "未分類科目",
                chapter=chap_in or "一般章節",
            )
            return _build_deck_outputs(ident, "全部科目", "全部章節", 0, False, "已新增複習卡。", "success")
        except ValueError as exc:
            return _build_deck_outputs(ident, "全部科目", "全部章節", 0, False, str(exc), "error")

    refresh_src_btn.click(fn=on_refresh_sources, inputs=[local_ident_state], outputs=[mat_dd, note_dd], show_progress="hidden")
    refresh_deck_btn.click(fn=on_filter_change, inputs=[local_ident_state, subj_filter_dd, chap_filter_dd], outputs=deck_outputs, show_progress="hidden")
    subj_filter_dd.change(fn=on_filter_change, inputs=[local_ident_state, subj_filter_dd, chap_filter_dd], outputs=deck_outputs, show_progress="hidden")
    chap_filter_dd.change(fn=on_filter_change, inputs=[local_ident_state, subj_filter_dd, chap_filter_dd], outputs=deck_outputs, show_progress="hidden")

    gen_mat_btn.click(fn=on_gen_material, inputs=[local_ident_state, mat_dd, subj_filter_dd, chap_filter_dd], outputs=deck_outputs)
    gen_note_btn.click(fn=on_gen_note, inputs=[local_ident_state, note_dd, subj_filter_dd, chap_filter_dd], outputs=deck_outputs)
    gen_diag_btn.click(
        fn=on_gen_diag,
        inputs=[local_ident_state, subj_filter_dd, chap_filter_dd],
        outputs=deck_outputs,
    )
    gen_wrong_btn.click(fn=on_gen_wrong, inputs=[local_ident_state, subj_filter_dd, chap_filter_dd], outputs=deck_outputs)

    flip_btn.click(fn=on_flip, inputs=[deck_state, idx_state, flipped_state], outputs=[flipped_state, card_stage_html], show_progress="hidden", queue=False)
    prev_btn.click(fn=on_step(-1), inputs=[deck_state, idx_state], outputs=[idx_state, flipped_state, card_stage_html], show_progress="hidden", queue=False)
    next_btn.click(fn=on_step(1), inputs=[deck_state, idx_state], outputs=[idx_state, flipped_state, card_stage_html], show_progress="hidden", queue=False)
    random_btn.click(fn=on_random, inputs=[deck_state, idx_state], outputs=[idx_state, flipped_state, card_stage_html], show_progress="hidden", queue=False)

    mark_learning_btn.click(fn=_make_review_handler("learning"), inputs=[local_ident_state, deck_state, idx_state, subj_filter_dd, chap_filter_dd], outputs=deck_outputs, show_progress="hidden")
    mark_mastered_btn.click(fn=_make_review_handler("mastered"), inputs=[local_ident_state, deck_state, idx_state, subj_filter_dd, chap_filter_dd], outputs=deck_outputs, show_progress="hidden")
    delete_card_btn.click(fn=on_delete_current, inputs=[local_ident_state, deck_state, idx_state, subj_filter_dd, chap_filter_dd], outputs=deck_outputs, show_progress="hidden")

    load_current_btn.click(
        fn=on_load_for_edit,
        inputs=[deck_state, idx_state],
        outputs=[edit_card_id_state, edit_subj_tb, edit_chap_tb, edit_q_tb, edit_a_tb, notice_html],
        show_progress="hidden",
        queue=False,
    )
    save_edit_btn.click(
        fn=on_save_edit,
        inputs=[local_ident_state, edit_card_id_state, edit_subj_tb, edit_chap_tb, edit_q_tb, edit_a_tb, subj_filter_dd, chap_filter_dd, idx_state],
        outputs=deck_outputs,
        show_progress="hidden",
    )
    create_new_btn.click(
        fn=on_create_new,
        inputs=[local_ident_state, edit_subj_tb, edit_chap_tb, edit_q_tb, edit_a_tb],
        outputs=deck_outputs,
        show_progress="hidden",
    )

    if tab_component is not None:
        tab_component.select(
            fn=on_page_enter,
            inputs=[local_ident_state],
            outputs=[mat_dd, note_dd, *deck_outputs],
            show_progress="hidden",
        )
    elif page_enter_token is not None:
        page_enter_token.change(
            fn=on_page_enter,
            inputs=[local_ident_state],
            outputs=[mat_dd, note_dd, *deck_outputs],
            show_progress="hidden",
        )
