# src/ui/pages/study_plan.py
"""StudyFlow — 個人化讀書規劃與行事曆介面與控制器（Phase A Step 4 + Step 4.1）

Step 4.1 升級重點：
1. 考試日期與任務修改日期改為 Gradio 原生日曆選擇器 gr.DateTime(include_time=False, type="string")，支援清除日期。
2. 教材與考試範圍全面選填：支援「教材章節」、「手動輸入考試範圍」與「僅科目名稱（通用讀書安排）」三種建立方式。
3. 「AI 初步判斷科目難度 → 使用者確認／修改 → 建立計畫」流程，顯示判斷依據、資料來源與信心程度；
   並獨立提供選填的「個人熟悉程度」，不與科目難度混淆。
4. 新增排程精細程度切換：「只安排日期（預設）」vs「安排日期與具體時間（每週各日獨立單／多時段＋獨立休息時間）」。
5. 計畫總覽、週曆與任務詳情清楚顯示緊迫程度、容量短缺建議、每筆任務排程理由與具體起訖時間（日期模式絕不虛構時間）。
"""

import copy
import html
import json
import logging
import os
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
from src.utils.time_utils import render_local_time_html

logger = logging.getLogger(__name__)

from src.data.study_plan_models import (
    DAILY_REVIEW_STATUS_LABELS,
    DEFAULT_WEEKLY_TIME_SLOTS,
    DIFFICULTY_CONFIDENCE_LABELS,
    DIFFICULTY_SOURCE_LABELS,
    PRIORITY_LABELS,
    SCHEDULE_MODE_LABELS,
    SCOPE_MODE_LABELS,
    TASK_STATUS_LABELS,
    TASK_TYPE_LABELS,
    TIME_PRESSURE_LABELS,
    URGENCY_LABELS,
    VALID_DAILY_REVIEW_STATUSES,
    VALID_DIFFICULTIES,
    VALID_FAMILIARITY_LEVELS,
    WEEKDAY_LABELS,
    format_hhmm,
    format_iso_date,
    parse_hhmm,
    parse_iso_date,
    parse_time_range_string,
    today_iso,
    validate_weekly_time_slots_detailed,
)
from src.data.study_plan_service import (
    StudyPlanNotFoundError,
    StudyPlanService,
    StudyPlanServiceError,
    StudyPlanValidationError,
)
from src.data.taxonomy_resolver import TaxonomyResolver
from src.ui.pages.taxonomy_panel import DEPTH_SHORT_LABELS, format_depth_badge_html


SCOPE_GLOBAL_VAL = "__GLOBAL__"
WEEKDAY_CHOICES: List[Tuple[str, int]] = [
    ("週一", 0),
    ("週二", 1),
    ("週三", 2),
    ("週四", 3),
    ("週五", 4),
    ("週六", 5),
    ("週日", 6),
]
CALENDAR_VIEW_MONTH = "月檢視"
CALENDAR_VIEW_WEEK = "週檢視"

SCHED_MODE_DATE_ONLY_LABEL = "只安排日期（彈性模式，預設）"
SCHED_MODE_DATE_TIME_LABEL = "安排日期與具體時間（精細時段模式）"

_DEFAULT_DAY_SLOT_TEXT: Dict[int, str] = {
    0: "19:00-21:00",
    1: "19:00-21:00",
    2: "19:00-21:00",
    3: "19:00-21:00",
    4: "19:00-21:00",
    5: "09:00-11:30",
    6: "14:00-16:30",
}


def build_default_weekly_schedule_state() -> Dict[str, Dict[str, Any]]:
    """建立每週七天互動式時間選擇器的預設結構化狀態（Step 4.2）"""
    state: Dict[str, Dict[str, Any]] = {}
    for wd in range(7):
        ks = str(wd)
        base_slots = copy.deepcopy(DEFAULT_WEEKLY_TIME_SLOTS.get(ks) or [{"start": "19:00", "end": "21:00"}])
        state[ks] = {
            "enabled": True,
            "slots": base_slots,
        }
    return state


WEEKLY_TIME_PICKER_HTML_TEMPLATE = '<div class="sf-wt-root"></div>'

WEEKLY_TIME_PICKER_CSS_TEMPLATE = """
.sf-wt-root {
    font-family: inherit;
    color: #0F172A;
}
.sf-wt-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
    padding: 10px 12px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}
.sf-wt-hint {
    font-size: 12.5px;
    color: #475569;
    line-height: 1.45;
}
.sf-wt-apply-btn {
    padding: 6px 12px;
    border-radius: 6px;
    border: 1px solid #2563EB;
    background: #EFF6FF;
    color: #1D4ED8;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease;
}
.sf-wt-apply-btn:hover {
    background: #DBEAFE;
}
.sf-wt-confirm-bar {
    margin-bottom: 10px;
    padding: 10px 12px;
    background: #FFFBEB;
    border: 1px solid #FCD34D;
    border-radius: 8px;
    font-size: 12.5px;
    color: #92400E;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.sf-wt-confirm-actions {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
}
.sf-wt-btn-confirm {
    padding: 5px 11px;
    border-radius: 6px;
    border: 1px solid #D97706;
    background: #D97706;
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
}
.sf-wt-btn-cancel {
    padding: 5px 11px;
    border-radius: 6px;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    color: #334155;
    font-size: 12px;
    cursor: pointer;
}
.sf-wt-info-bar {
    margin-bottom: 10px;
    padding: 8px 12px;
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-radius: 8px;
    font-size: 12.5px;
    color: #166534;
}
.sf-wt-error-bar {
    margin-bottom: 10px;
    padding: 9px 12px;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-radius: 8px;
    font-size: 12.5px;
    color: #991B1B;
    line-height: 1.5;
}
.sf-wt-error-bar ul {
    margin: 4px 0 0 18px;
    padding: 0;
}
.sf-wt-days {
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.sf-wt-day {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 10px 12px;
}
.sf-wt-day.is-disabled {
    background: #F8FAFC;
    border-color: #E2E8F0;
}
.sf-wt-day.has-error {
    border-color: #FCA5A5;
    background: #FFFDFD;
}
.sf-wt-day-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}
.sf-wt-day-toggle {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 13.5px;
    font-weight: 700;
    color: #0F172A;
    cursor: pointer;
    user-select: none;
}
.sf-wt-day-toggle input[type="checkbox"] {
    width: 16px;
    height: 16px;
    accent-color: #2563EB;
    cursor: pointer;
}
.sf-wt-day-off-tag {
    font-size: 12px;
    color: #64748B;
    font-weight: 400;
}
.sf-wt-add-btn {
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid #CBD5E1;
    background: #F8FAFC;
    color: #1E293B;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
}
.sf-wt-add-btn:hover {
    background: #EFF6FF;
    border-color: #93C5FD;
    color: #1D4ED8;
}
.sf-wt-slots {
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin-top: 9px;
    padding-top: 8px;
    border-top: 1px solid #F1F5F9;
}
.sf-wt-slot-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    padding: 6px 8px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
}
.sf-wt-slot-row.is-invalid {
    border-color: #F87171;
    background: #FEF2F2;
}
.sf-wt-slot-idx {
    font-size: 12px;
    font-weight: 600;
    color: #475569;
    min-width: 44px;
}
.sf-wt-time-field {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: #475569;
}
.sf-wt-time-input {
    padding: 5px 8px;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    background: #FFFFFF;
    color: #0F172A;
    font-size: 13px;
    font-weight: 600;
    color-scheme: light;
    cursor: pointer;
    min-width: 112px;
}
.sf-wt-time-input:focus {
    outline: 2px solid #93C5FD;
    border-color: #2563EB;
}
.sf-wt-sep {
    font-size: 13px;
    font-weight: 700;
    color: #64748B;
}
.sf-wt-del-btn {
    margin-left: auto;
    padding: 4px 9px;
    border-radius: 6px;
    border: 1px solid #FECACA;
    background: #FFFFFF;
    color: #B91C1C;
    font-size: 12px;
    cursor: pointer;
}
.sf-wt-del-btn:hover {
    background: #FEF2F2;
}
.sf-wt-empty-slots {
    font-size: 12px;
    color: #991B1B;
    padding: 4px 2px;
}
"""

WEEKLY_TIME_PICKER_JS_ON_LOAD = r"""
const DAY_LABELS = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"];
let pendingApplyConfirm = null;
let infoBanner = "";

function parseHHMM(raw) {
    const s = String(raw || "").trim();
    const m = /^([01]?\d|2[0-4]):([0-5]\d)$/.exec(s);
    if (!m) return null;
    const hh = parseInt(m[1], 10);
    const mm = parseInt(m[2], 10);
    if (hh === 24 && mm > 0) return null;
    return hh * 60 + mm;
}

function fmtHHMM(mins) {
    const c = Math.max(0, Math.min(23 * 60 + 59, mins));
    const hh = String(Math.floor(c / 60)).padStart(2, "0");
    const mm = String(c % 60).padStart(2, "0");
    return `${hh}:${mm}`;
}

function defaultState() {
    const out = {};
    const defs = {
        "0": [{ start: "19:00", end: "21:00" }],
        "1": [{ start: "19:00", end: "21:00" }],
        "2": [{ start: "19:00", end: "21:00" }],
        "3": [{ start: "19:00", end: "21:00" }],
        "4": [{ start: "19:00", end: "21:00" }],
        "5": [{ start: "09:00", end: "11:30" }],
        "6": [{ start: "14:00", end: "16:30" }],
    };
    for (let i = 0; i < 7; i++) {
        out[String(i)] = { enabled: true, slots: defs[String(i)].map(s => ({ ...s })) };
    }
    return out;
}

function loadState() {
    try {
        const parsed = typeof props.value === "string" ? JSON.parse(props.value) : props.value;
        if (parsed && typeof parsed === "object") {
            const out = {};
            for (let i = 0; i < 7; i++) {
                const k = String(i);
                const d = parsed[k];
                if (d && typeof d === "object" && !Array.isArray(d)) {
                    out[k] = {
                        enabled: Boolean(d.enabled),
                        slots: Array.isArray(d.slots)
                            ? d.slots.map(sl => ({
                                start: String((sl && sl.start) || ""),
                                end: String((sl && sl.end) || ""),
                            }))
                            : [],
                    };
                } else {
                    out[k] = { enabled: false, slots: [{ start: "19:00", end: "21:00" }] };
                }
            }
            return out;
        }
    } catch (e) {}
    return defaultState();
}

function validateState(st) {
    const errors = [];
    const badSlots = {};
    const badDays = {};
    let enabledValidDays = 0;

    for (let wd = 0; wd < 7; wd++) {
        const k = String(wd);
        const day = st[k];
        const lbl = DAY_LABELS[wd];
        if (!day || !day.enabled) continue;
        const slots = Array.isArray(day.slots) ? day.slots : [];
        if (slots.length === 0) {
            errors.push(`${lbl}已開啟可讀書，但尚未設定任何時段（請新增時段或關閉該日）。`);
            badDays[k] = true;
            continue;
        }
        const parsed = [];
        slots.forEach((sl, idx) => {
            const num = idx + 1;
            const s = String((sl && sl.start) || "").trim();
            const e = String((sl && sl.end) || "").trim();
            if (!s || !e) {
                errors.push(`${lbl}第 ${num} 個時段不完整，請同時選擇開始時間與結束時間。`);
                badSlots[`${k}:${idx}`] = true;
                badDays[k] = true;
                return;
            }
            const sm = parseHHMM(s);
            const em = parseHHMM(e);
            if (sm === null || em === null) {
                errors.push(`${lbl}第 ${num} 個時段（${s}–${e}）時間格式無效，請重新選擇。`);
                badSlots[`${k}:${idx}`] = true;
                badDays[k] = true;
                return;
            }
            if (em <= sm) {
                errors.push(`${lbl}第 ${num} 個時段（${s}–${e}）：結束時間必須晚於開始時間。`);
                badSlots[`${k}:${idx}`] = true;
                badDays[k] = true;
                return;
            }
            parsed.push({ sm, em, idx, num, s, e });
        });
        const sorted = [...parsed].sort((a, b) => (a.sm - b.sm) || (a.em - b.em) || (a.idx - b.idx));
        let hasOverlap = false;
        for (let i = 1; i < sorted.length; i++) {
            const prev = sorted[i - 1];
            const cur = sorted[i];
            if (cur.sm < prev.em) {
                hasOverlap = true;
                errors.push(`${lbl}第 ${prev.num} 個時段（${prev.s}–${prev.e}）與第 ${cur.num} 個時段（${cur.s}–${cur.e}）重疊，同一天的時段不可重疊。`);
                badSlots[`${k}:${prev.idx}`] = true;
                badSlots[`${k}:${cur.idx}`] = true;
                badDays[k] = true;
            }
        }
        if (parsed.length > 0 && !hasOverlap) {
            enabledValidDays += 1;
        }
    }
    if (errors.length === 0 && enabledValidDays === 0) {
        errors.push("請至少開啟每週一天並設定至少一組有效的開始與結束時間。");
    }
    return { valid: errors.length === 0, errors, badSlots, badDays };
}

function suggestNextSlot(slots) {
    if (!Array.isArray(slots) || slots.length === 0) {
        return { start: "19:00", end: "21:00" };
    }
    const occupied = [];
    slots.forEach(sl => {
        const sm = parseHHMM(sl && sl.start);
        const em = parseHHMM(sl && sl.end);
        if (sm !== null && em !== null && em > sm) {
            occupied.push([sm, em]);
        }
    });
    const isFree = (s, e) => occupied.every(([os, oe]) => e <= os || s >= oe);
    const candidates = [
        [9 * 60, 11 * 60],
        [14 * 60, 16 * 60],
        [19 * 60, 21 * 60],
        [11 * 60 + 30, 13 * 60],
        [16 * 60 + 30, 18 * 60],
        [21 * 60 + 30, 22 * 60 + 30],
        [7 * 60, 8 * 60 + 30],
    ];
    let maxEnd = -1;
    occupied.forEach(([, em]) => { if (em > maxEnd) maxEnd = em; });
    if (maxEnd >= 0 && maxEnd + 90 <= 23 * 60 + 30) {
        const ns = maxEnd + 30;
        const ne = Math.min(23 * 60 + 30, ns + 60);
        if (ne > ns && isFree(ns, ne)) {
            return { start: fmtHHMM(ns), end: fmtHHMM(ne) };
        }
    }
    for (const [cs, ce] of candidates) {
        if (isFree(cs, ce)) {
            return { start: fmtHHMM(cs), end: fmtHHMM(ce) };
        }
    }
    // 掃描全天尋找任一 30 分鐘空檔
    for (let t = 6 * 60; t <= 23 * 60; t += 30) {
        if (isFree(t, t + 30)) {
            return { start: fmtHHMM(t), end: fmtHHMM(t + 30) };
        }
    }
    return { start: "", end: "" };
}

function slotsEqual(dayA, dayB) {
    if (Boolean(dayA && dayA.enabled) !== Boolean(dayB && dayB.enabled)) return false;
    const sa = (dayA && dayA.slots) || [];
    const sb = (dayB && dayB.slots) || [];
    if (sa.length !== sb.length) return false;
    for (let i = 0; i < sa.length; i++) {
        if ((sa[i].start || "") !== (sb[i].start || "") || (sa[i].end || "") !== (sb[i].end || "")) {
            return false;
        }
    }
    return true;
}

function commitState(st) {
    const serialized = JSON.stringify(st);
    props.value = serialized;
    trigger("change");
}

function renderWidget() {
    const root = element.querySelector(".sf-wt-root");
    if (!root) return;
    const st = loadState();
    const val = validateState(st);

    root.innerHTML = "";

    // 頂部工具列：說明＋快速套用到平日按鈕
    const toolbar = document.createElement("div");
    toolbar.className = "sf-wt-toolbar";

    const hint = document.createElement("div");
    hint.className = "sf-wt-hint";
    hint.textContent = "點擊開始／結束時間欄位即可開啟時間選擇器；每週各日皆可獨立開關並自由新增多個時段（關閉的日期不會安排任何任務）。";
    toolbar.appendChild(hint);

    const applyBtn = document.createElement("button");
    applyBtn.type = "button";
    applyBtn.className = "sf-wt-apply-btn";
    applyBtn.textContent = "將週一時段套用到平日（週一至週五）";
    applyBtn.addEventListener("click", () => {
        infoBanner = "";
        const mon = st["0"];
        const monCheck = validateState({ "0": mon, "1": { enabled: false, slots: [] }, "2": { enabled: false, slots: [] }, "3": { enabled: false, slots: [] }, "4": { enabled: false, slots: [] }, "5": { enabled: false, slots: [] }, "6": { enabled: false, slots: [] } });
        if (!mon.enabled) {
            pendingApplyConfirm = {
                affectedDays: [1, 2, 3, 4].filter(d => !slotsEqual(mon, st[String(d)])),
                message: "週一目前為「關閉」狀態，確定要將週二至週五全部同步關閉嗎？",
            };
            renderWidget();
            return;
        }
        if (!monCheck.valid) {
            pendingApplyConfirm = null;
            infoBanner = "";
            renderWidget();
            return;
        }
        const diffDays = [];
        for (let wd = 1; wd <= 4; wd++) {
            if (!slotsEqual(mon, st[String(wd)])) {
                diffDays.push(DAY_LABELS[wd]);
            }
        }
        if (diffDays.length > 0) {
            pendingApplyConfirm = {
                affectedDays: diffDays,
                message: `注意：${diffDays.join("、")}已有不同設定，套用將覆蓋這些日期的既有時段，確定要套用到平日（週一至週五）嗎？`,
            };
            renderWidget();
        } else {
            pendingApplyConfirm = null;
            infoBanner = "週二至週五目前已經與週一時段一致。";
            renderWidget();
        }
    });
    toolbar.appendChild(applyBtn);
    root.appendChild(toolbar);

    // 覆蓋確認列
    if (pendingApplyConfirm) {
        const cbar = document.createElement("div");
        cbar.className = "sf-wt-confirm-bar";
        cbar.setAttribute("data-confirm-weekdays", "true");

        const msgEl = document.createElement("span");
        msgEl.textContent = pendingApplyConfirm.message;
        cbar.appendChild(msgEl);

        const acts = document.createElement("div");
        acts.className = "sf-wt-confirm-actions";

        const okBtn = document.createElement("button");
        okBtn.type = "button";
        okBtn.className = "sf-wt-btn-confirm";
        okBtn.textContent = "確認覆蓋並套用到平日";
        okBtn.addEventListener("click", () => {
            const mon = st["0"];
            for (let wd = 1; wd <= 4; wd++) {
                st[String(wd)] = {
                    enabled: Boolean(mon.enabled),
                    slots: (mon.slots || []).map(sl => ({ start: sl.start, end: sl.end })),
                };
            }
            pendingApplyConfirm = null;
            infoBanner = "已將週一時段設定成功套用至週一至週五。";
            commitState(st);
            renderWidget();
        });

        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "sf-wt-btn-cancel";
        cancelBtn.textContent = "取消";
        cancelBtn.addEventListener("click", () => {
            pendingApplyConfirm = null;
            renderWidget();
        });

        acts.appendChild(okBtn);
        acts.appendChild(cancelBtn);
        cbar.appendChild(acts);
        root.appendChild(cbar);
    }

    if (infoBanner) {
        const ibar = document.createElement("div");
        ibar.className = "sf-wt-info-bar";
        ibar.textContent = infoBanner;
        root.appendChild(ibar);
    }

    // 即時驗證錯誤列
    if (!val.valid) {
        const ebar = document.createElement("div");
        ebar.className = "sf-wt-error-bar";
        ebar.setAttribute("data-validation-error", "true");
        const title = document.createElement("div");
        title.style.fontWeight = "700";
        title.textContent = "時段設定有誤（請修正後再建立讀書計畫）：";
        ebar.appendChild(title);
        const ul = document.createElement("ul");
        val.errors.forEach(msg => {
            const li = document.createElement("li");
            li.textContent = msg;
            ul.appendChild(li);
        });
        ebar.appendChild(ul);
        root.appendChild(ebar);
    }

    // 週一至週日清單
    const daysWrap = document.createElement("div");
    daysWrap.className = "sf-wt-days";

    for (let wd = 0; wd < 7; wd++) {
        const k = String(wd);
        const day = st[k];
        const card = document.createElement("div");
        card.className = "sf-wt-day" + (!day.enabled ? " is-disabled" : "") + (val.badDays[k] ? " has-error" : "");
        card.setAttribute("data-weekday", k);

        const head = document.createElement("div");
        head.className = "sf-wt-day-head";

        const labelEl = document.createElement("label");
        labelEl.className = "sf-wt-day-toggle";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = Boolean(day.enabled);
        cb.setAttribute("aria-label", `${DAY_LABELS[wd]}可讀書開關`);
        cb.addEventListener("change", () => {
            infoBanner = "";
            pendingApplyConfirm = null;
            day.enabled = cb.checked;
            if (day.enabled && (!Array.isArray(day.slots) || day.slots.length === 0)) {
                day.slots = [{ start: "19:00", end: "21:00" }];
            }
            commitState(st);
            renderWidget();
        });
        labelEl.appendChild(cb);
        const dayText = document.createElement("span");
        dayText.textContent = `${DAY_LABELS[wd]} 可讀書`;
        labelEl.appendChild(dayText);

        if (!day.enabled) {
            const offTag = document.createElement("span");
            offTag.className = "sf-wt-day-off-tag";
            offTag.textContent = "（已關閉，此日不安排讀書任務）";
            labelEl.appendChild(offTag);
        }
        head.appendChild(labelEl);

        if (day.enabled) {
            const addBtn = document.createElement("button");
            addBtn.type = "button";
            addBtn.className = "sf-wt-add-btn";
            addBtn.setAttribute("data-add-slot-day", k);
            addBtn.textContent = "＋ 新增時段";
            addBtn.addEventListener("click", () => {
                infoBanner = "";
                pendingApplyConfirm = null;
                day.slots.push(suggestNextSlot(day.slots));
                commitState(st);
                renderWidget();
            });
            head.appendChild(addBtn);
        }
        card.appendChild(head);

        if (day.enabled) {
            const slotsBox = document.createElement("div");
            slotsBox.className = "sf-wt-slots";

            if (!day.slots || day.slots.length === 0) {
                const emptyMsg = document.createElement("div");
                emptyMsg.className = "sf-wt-empty-slots";
                emptyMsg.textContent = "尚未設定時段，請點擊「＋ 新增時段」或取消勾選此日。";
                slotsBox.appendChild(emptyMsg);
            } else {
                day.slots.forEach((sl, idx) => {
                    const row = document.createElement("div");
                    row.className = "sf-wt-slot-row" + (val.badSlots[`${k}:${idx}`] ? " is-invalid" : "");
                    row.setAttribute("data-slot-index", String(idx));

                    const idxBadge = document.createElement("span");
                    idxBadge.className = "sf-wt-slot-idx";
                    idxBadge.textContent = `時段 ${idx + 1}`;
                    row.appendChild(idxBadge);

                    const startWrap = document.createElement("label");
                    startWrap.className = "sf-wt-time-field";
                    const startLbl = document.createElement("span");
                    startLbl.textContent = "開始";
                    const startInp = document.createElement("input");
                    startInp.type = "time";
                    startInp.className = "sf-wt-time-input";
                    startInp.value = sl.start || "";
                    startInp.setAttribute("aria-label", `${DAY_LABELS[wd]}時段${idx + 1}開始時間`);
                    startInp.addEventListener("click", () => {
                        try { if (typeof startInp.showPicker === "function") startInp.showPicker(); } catch (e) {}
                    });
                    startInp.addEventListener("change", () => {
                        infoBanner = "";
                        pendingApplyConfirm = null;
                        sl.start = startInp.value;
                        commitState(st);
                        renderWidget();
                    });
                    startWrap.appendChild(startLbl);
                    startWrap.appendChild(startInp);
                    row.appendChild(startWrap);

                    const sep = document.createElement("span");
                    sep.className = "sf-wt-sep";
                    sep.textContent = "–";
                    row.appendChild(sep);

                    const endWrap = document.createElement("label");
                    endWrap.className = "sf-wt-time-field";
                    const endLbl = document.createElement("span");
                    endLbl.textContent = "結束";
                    const endInp = document.createElement("input");
                    endInp.type = "time";
                    endInp.className = "sf-wt-time-input";
                    endInp.value = sl.end || "";
                    endInp.setAttribute("aria-label", `${DAY_LABELS[wd]}時段${idx + 1}結束時間`);
                    endInp.addEventListener("click", () => {
                        try { if (typeof endInp.showPicker === "function") endInp.showPicker(); } catch (e) {}
                    });
                    endInp.addEventListener("change", () => {
                        infoBanner = "";
                        pendingApplyConfirm = null;
                        sl.end = endInp.value;
                        commitState(st);
                        renderWidget();
                    });
                    endWrap.appendChild(endLbl);
                    endWrap.appendChild(endInp);
                    row.appendChild(endWrap);

                    const delBtn = document.createElement("button");
                    delBtn.type = "button";
                    delBtn.className = "sf-wt-del-btn";
                    delBtn.setAttribute("data-del-slot", `${k}:${idx}`);
                    delBtn.textContent = "刪除";
                    delBtn.addEventListener("click", () => {
                        infoBanner = "";
                        pendingApplyConfirm = null;
                        day.slots.splice(idx, 1);
                        commitState(st);
                        renderWidget();
                    });
                    row.appendChild(delBtn);

                    slotsBox.appendChild(row);
                });
            }
            card.appendChild(slotsBox);
        }
        daysWrap.appendChild(card);
    }
    root.appendChild(daysWrap);
}

renderWidget();
watch("value", () => {
    renderWidget();
});
"""

DAILY_REVIEW_WIDGET_HTML_TEMPLATE = '<div class="sf-dr-root"></div>'

DAILY_REVIEW_WIDGET_CSS_TEMPLATE = """
.sf-dr-root {
    font-family: inherit;
    color: #0F172A;
}
.sf-dr-empty {
    padding: 14px;
    text-align: center;
    background: #F8FAFC;
    border: 1px dashed #CBD5E1;
    border-radius: 8px;
    color: #64748B;
    font-size: 13px;
}
.sf-dr-banner {
    margin-bottom: 10px;
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 12.5px;
    line-height: 1.5;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E40AF;
}
.sf-dr-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
}
.sf-dr-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 12px;
}
.sf-dr-card-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 8px;
}
.sf-dr-title {
    font-size: 14px;
    font-weight: 700;
    color: #0F172A;
}
.sf-dr-meta {
    font-size: 12px;
    color: #64748B;
}
.sf-dr-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 8px;
    align-items: end;
}
.sf-dr-field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 12px;
    color: #334155;
}
.sf-dr-field label {
    font-weight: 600;
    color: #334155;
}
.sf-dr-input, .sf-dr-select {
    padding: 6px 8px;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    background: #FFFFFF;
    color: #0F172A;
    font-size: 13px;
    color-scheme: light;
}
.sf-dr-input:focus, .sf-dr-select:focus {
    outline: 2px solid #93C5FD;
    border-color: #2563EB;
}
.sf-dr-extra-box {
    margin-top: 8px;
    padding: 8px 10px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 8px;
}
.sf-dr-relearn-box {
    margin-top: 8px;
    padding: 8px 10px;
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 6px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 8px;
}
"""

DAILY_REVIEW_WIDGET_JS_ON_LOAD = r"""
let lastSilentJson = "";

function loadReviewState() {
    try {
        const p = typeof props.value === "string" ? JSON.parse(props.value) : props.value;
        if (p && typeof p === "object" && Array.isArray(p.items)) return p;
    } catch (e) {}
    return { review_date: "", plan_title: "", has_existing_review: false, existing_summary: "", overdue_count: 0, items: [] };
}

function syncState(st, rerender) {
    const serialized = JSON.stringify(st);
    lastSilentJson = rerender ? "" : serialized;
    props.value = serialized;
    trigger("change");
    if (rerender) {
        renderDailyReview();
    }
}

function renderDailyReview() {
    const root = element.querySelector(".sf-dr-root");
    if (!root) return;
    const st = loadReviewState();
    root.innerHTML = "";

    if (st.has_existing_review && st.existing_summary) {
        const b = document.createElement("div");
        b.className = "sf-dr-banner";
        b.textContent = `先前已提交過 ${st.review_date} 的每日回顧（${st.existing_summary}）。您可重新檢視或修改後再次產生預覽，系統具備防重複保護。`;
        root.appendChild(b);
    }

    if (!st.items || st.items.length === 0) {
        const emp = document.createElement("div");
        emp.className = "sf-dr-empty";
        emp.textContent = st.plan_title
            ? `${st.review_date} 目前沒有排定任務。您可切換上方「回顧日期」檢視其他日期的預定任務，或點選下方行事曆確認排程。`
            : "請先建立或選取一個讀書計畫，即可於此逐項回報當日學習進度並預覽動態重新排程。";
        root.appendChild(emp);
        return;
    }

    const list = document.createElement("div");
    list.className = "sf-dr-list";

    st.items.forEach((it, idx) => {
        const card = document.createElement("div");
        card.className = "sf-dr-card";
        card.setAttribute("data-review-task-id", it.task_id || "");

        const head = document.createElement("div");
        head.className = "sf-dr-card-head";
        const left = document.createElement("div");
        const titleEl = document.createElement("div");
        titleEl.className = "sf-dr-title";
        titleEl.textContent = `${idx + 1}. ${it.title || ""}`;
        const metaEl = document.createElement("div");
        metaEl.className = "sf-dr-meta";
        const clk = it.clock_label ? `時段 ${it.clock_label} ｜ ` : "";
        const ch = it.chapter ? `章節：${it.chapter} ｜ ` : "";
        metaEl.textContent = `${clk}${ch}${it.task_type_label || ""} ｜ 原定 ${it.original_minutes || 30} 分鐘`;
        left.appendChild(titleEl);
        left.appendChild(metaEl);
        head.appendChild(left);
        card.appendChild(head);

        const grid = document.createElement("div");
        grid.className = "sf-dr-grid";

        // 1. 完成狀態
        const fStatus = document.createElement("div");
        fStatus.className = "sf-dr-field";
        const lStatus = document.createElement("label");
        lStatus.textContent = "完成狀態";
        const sel = document.createElement("select");
        sel.className = "sf-dr-select";
        sel.setAttribute("data-field", "review_status");
        [
            ["completed", "已完成"],
            ["partially_completed", "部分完成"],
            ["not_started", "尚未開始"],
            ["needs_relearning", "需要重新學習"],
        ].forEach(([val, lbl]) => {
            const opt = document.createElement("option");
            opt.value = val;
            opt.textContent = lbl;
            if ((it.review_status || "not_started") === val) opt.selected = true;
            sel.appendChild(opt);
        });
        sel.addEventListener("change", () => {
            it.review_status = sel.value;
            const orig = parseInt(it.original_minutes || 30, 10);
            if (sel.value === "completed") {
                it.completion_percent = 100;
                it.remaining_minutes = 0;
                if (!it.actual_minutes) it.actual_minutes = orig;
            } else if (sel.value === "partially_completed") {
                it.completion_percent = 50;
                it.remaining_minutes = Math.max(10, Math.round(orig / 2));
                it.actual_minutes = Math.max(5, orig - it.remaining_minutes);
            } else if (sel.value === "not_started") {
                it.completion_percent = 0;
                it.remaining_minutes = orig;
                it.actual_minutes = 0;
            } else if (sel.value === "needs_relearning") {
                it.completion_percent = 0;
                it.remaining_minutes = Math.max(20, orig);
            }
            syncState(st, true);
        });
        fStatus.appendChild(lStatus);
        fStatus.appendChild(sel);
        grid.appendChild(fStatus);

        // 2. 實際學習時間（分鐘）
        const fAct = document.createElement("div");
        fAct.className = "sf-dr-field";
        const lAct = document.createElement("label");
        lAct.textContent = "實際學習時間（分鐘）";
        const inpAct = document.createElement("input");
        inpAct.type = "number";
        inpAct.min = "0";
        inpAct.max = "480";
        inpAct.className = "sf-dr-input";
        inpAct.setAttribute("data-field", "actual_minutes");
        inpAct.value = String(it.actual_minutes ?? 0);
        inpAct.addEventListener("input", () => {
            it.actual_minutes = Math.max(0, parseInt(inpAct.value || "0", 10) || 0);
            syncState(st, false);
        });
        fAct.appendChild(lAct);
        fAct.appendChild(inpAct);
        grid.appendChild(fAct);

        // 3. 使用者補充說明（選填）
        const fNote = document.createElement("div");
        fNote.className = "sf-dr-field";
        const lNote = document.createElement("label");
        lNote.textContent = "補充說明（選填）";
        const inpNote = document.createElement("input");
        inpNote.type = "text";
        inpNote.className = "sf-dr-input";
        inpNote.setAttribute("data-field", "user_note");
        inpNote.placeholder = "例如：公式推導已懂、臨時開會中斷";
        inpNote.value = it.user_note || "";
        inpNote.addEventListener("input", () => {
            it.user_note = inpNote.value;
            syncState(st, false);
        });
        fNote.appendChild(lNote);
        fNote.appendChild(inpNote);
        grid.appendChild(fNote);

        card.appendChild(grid);

        // 部分完成專屬欄位（完成比例 + 剩餘分鐘數 + 剩餘內容說明）
        if (it.review_status === "partially_completed") {
            const pbox = document.createElement("div");
            pbox.className = "sf-dr-extra-box";

            const fPct = document.createElement("div");
            fPct.className = "sf-dr-field";
            const lPct = document.createElement("label");
            lPct.textContent = "完成比例（%）";
            const inpPct = document.createElement("input");
            inpPct.type = "number";
            inpPct.min = "1";
            inpPct.max = "99";
            inpPct.className = "sf-dr-input";
            inpPct.setAttribute("data-field", "completion_percent");
            inpPct.value = String(it.completion_percent ?? 50);

            const fRem = document.createElement("div");
            fRem.className = "sf-dr-field";
            const lRem = document.createElement("label");
            lRem.textContent = "剩餘工作量（分鐘）";
            const inpRem = document.createElement("input");
            inpRem.type = "number";
            inpRem.min = "5";
            inpRem.max = "240";
            inpRem.className = "sf-dr-input";
            inpRem.setAttribute("data-field", "remaining_minutes");
            inpRem.value = String(it.remaining_minutes ?? 15);

            inpPct.addEventListener("input", () => {
                const pct = Math.max(1, Math.min(99, parseInt(inpPct.value || "50", 10) || 50));
                it.completion_percent = pct;
                const orig = parseInt(it.original_minutes || 30, 10);
                it.remaining_minutes = Math.max(10, Math.round(orig * (100 - pct) / 100));
                inpRem.value = String(it.remaining_minutes);
                syncState(st, false);
            });
            inpRem.addEventListener("input", () => {
                it.remaining_minutes = Math.max(5, parseInt(inpRem.value || "10", 10) || 10);
                syncState(st, false);
            });

            fPct.appendChild(lPct);
            fPct.appendChild(inpPct);
            fRem.appendChild(lRem);
            fRem.appendChild(inpRem);

            const fSub = document.createElement("div");
            fSub.className = "sf-dr-field";
            const lSub = document.createElement("label");
            lSub.textContent = "剩餘子任務／未讀內容（選填）";
            const inpSub = document.createElement("input");
            inpSub.type = "text";
            inpSub.className = "sf-dr-input";
            inpSub.setAttribute("data-field", "remaining_subtask_note");
            inpSub.placeholder = "例如：剩下最後 2 題習題與公式推導";
            inpSub.value = it.remaining_subtask_note || "";
            inpSub.addEventListener("input", () => {
                it.remaining_subtask_note = inpSub.value;
                syncState(st, false);
            });
            fSub.appendChild(lSub);
            fSub.appendChild(inpSub);

            pbox.appendChild(fPct);
            pbox.appendChild(fRem);
            pbox.appendChild(fSub);
            card.appendChild(pbox);
        }

        // 需要重新學習專屬欄位
        if (it.review_status === "needs_relearning") {
            const rbox = document.createElement("div");
            rbox.className = "sf-dr-relearn-box";

            const fRem = document.createElement("div");
            fRem.className = "sf-dr-field";
            const lRem = document.createElement("label");
            lRem.textContent = "預估重新學習複習時間（分鐘）";
            const inpRem = document.createElement("input");
            inpRem.type = "number";
            inpRem.min = "15";
            inpRem.max = "240";
            inpRem.className = "sf-dr-input";
            inpRem.setAttribute("data-field", "remaining_minutes");
            inpRem.value = String(it.remaining_minutes ?? Math.max(20, parseInt(it.original_minutes || 30, 10)));
            inpRem.addEventListener("input", () => {
                it.remaining_minutes = Math.max(15, parseInt(inpRem.value || "20", 10) || 20);
                syncState(st, false);
            });
            fRem.appendChild(lRem);
            fRem.appendChild(inpRem);

            const fSub = document.createElement("div");
            fSub.className = "sf-dr-field";
            const lSub = document.createElement("label");
            lSub.textContent = "卡關觀念／需重學重點（選填）";
            const inpSub = document.createElement("input");
            inpSub.type = "text";
            inpSub.className = "sf-dr-input";
            inpSub.setAttribute("data-field", "remaining_subtask_note");
            inpSub.placeholder = "例如：不熟悉貝氏定理條件事件拆解";
            inpSub.value = it.remaining_subtask_note || "";
            inpSub.addEventListener("input", () => {
                it.remaining_subtask_note = inpSub.value;
                syncState(st, false);
            });
            fSub.appendChild(lSub);
            fSub.appendChild(inpSub);

            rbox.appendChild(fRem);
            rbox.appendChild(fSub);
            card.appendChild(rbox);
        }

        list.appendChild(card);
    });

    root.appendChild(list);
}

renderDailyReview();
watch("value", () => {
    const cur = typeof props.value === "string" ? props.value : JSON.stringify(props.value);
    if (lastSilentJson && cur === lastSilentJson) {
        lastSilentJson = "";
        return;
    }
    lastSilentJson = "";
    renderDailyReview();
});
"""


def render_daily_review_preview_html(preview: Optional[Dict[str, Any]]) -> str:
    """渲染每日回顧後的 AI 動態排程預覽（調整前後比較、時間壓力警示、每日負荷與考前複習影響）"""
    if not isinstance(preview, dict):
        return ""

    ps = preview.get("progress_summary") or {}
    tp_mode = preview.get("time_pressure_mode", "sufficient")
    tp_lbl = preview.get("time_pressure_label") or TIME_PRESSURE_LABELS.get(tp_mode, "時間充足")
    pg = preview.get("priority_guidance") or {}
    diff = preview.get("diff") or {}

    if tp_mode == "insufficient":
        tp_bg, tp_bd, tp_fg = "#FEF2F2", "#FECACA", "#991B1B"
    elif tp_mode == "tight":
        tp_bg, tp_bd, tp_fg = "#FFFBEB", "#FCD34D", "#92400E"
    else:
        tp_bg, tp_bd, tp_fg = "#F0FDF4", "#BBF7D0", "#166534"

    # 1. 進度差異摘要
    gap_m = int(ps.get("progress_gap_minutes", 0))
    gap_txt = f"+{gap_m} 分" if gap_m > 0 else f"{gap_m} 分"
    summary_bar = (
        f'<div style="padding:10px 12px; background:{tp_bg}; border:1px solid {tp_bd}; border-radius:8px; color:{tp_fg}; font-size:12.5px; line-height:1.6; margin-bottom:10px;">'
        f'<div style="font-size:14px; font-weight:700; margin-bottom:4px;">排程預覽評估：{_esc(tp_lbl)}'
        f'{"（考前時間缺口約 " + str(preview.get("shortfall_minutes", 0)) + " 分鐘）" if preview.get("shortfall_minutes", 0) > 0 else ""}</div>'
        f'<div>{_esc(pg.get("time_gap_summary", ""))}</div>'
        f'<div style="margin-top:4px;">調整原因：{_esc(preview.get("reason_summary", ""))}</div>'
        f'<div style="margin-top:4px;">考前總複習影響：<strong>{_esc(preview.get("exam_sprint_note", ""))}</strong> ｜ '
        f'是否超過每日設定容量：<strong>{"是（部分日期超量或順延）" if preview.get("exceeds_user_capacity") else "否（符合設定可用時間）"}</strong></div>'
        "</div>"
    )

    stats_cards = (
        '<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(135px, 1fr)); gap:8px; margin-bottom:10px;">'
        f'<div style="padding:8px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px;"><div style="font-size:11.5px; color:#64748B;">原定 vs 實際時間</div><div style="font-size:15px; font-weight:700; color:#0F172A;">{ps.get("planned_minutes_total", 0)} / {ps.get("actual_minutes_total", 0)} 分</div><div style="font-size:11px; color:#64748B;">進度差：{gap_txt}</div></div>'
        f'<div style="padding:8px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px;"><div style="font-size:11.5px; color:#64748B;">當日完成狀況</div><div style="font-size:13px; font-weight:700; color:#0F172A;">完成 {ps.get("completed_count", 0)} · 部分 {ps.get("partial_count", 0)}</div><div style="font-size:11px; color:#64748B;">未開始 {ps.get("not_started_count", 0)} · 重學 {ps.get("needs_relearning_count", 0)}</div></div>'
        f'<div style="padding:8px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px;"><div style="font-size:11.5px; color:#64748B;">待補剩餘工作量</div><div style="font-size:15px; font-weight:700; color:#1D4ED8;">{ps.get("remaining_minutes_total", 0)} 分鐘</div><div style="font-size:11px; color:#64748B;">保留已完成 {len(diff.get("preserved_completed_tasks") or [])} 筆</div></div>'
        f'<div style="padding:8px 10px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px;"><div style="font-size:11.5px; color:#64748B;">排程變動統計</div><div style="font-size:13px; font-weight:700; color:#0F172A;">順延 {len(diff.get("delayed_tasks") or [])} · 拆分 {len(diff.get("split_tasks") or [])}</div><div style="font-size:11px; color:#64748B;">調時段 {len(diff.get("time_changed_tasks") or [])} · 衍生 {len(diff.get("new_followup_tasks") or [])}</div></div>'
        "</div>"
    )

    # 2. 時間不足／緊張時的優先重點與可縮減建議
    guidance_html = ""
    if tp_mode in ("tight", "insufficient"):
        ess_lis = "".join(
            f'<li style="color:#1E293B;">[{PRIORITY_LABELS.get(e["priority"], "中優先")}] <strong style="color:#0F172A;">{_esc(e["title"])}</strong>（{e["estimated_minutes"]} 分 · {_esc(e["scheduled_date"])}）— {_esc(e["reason"])}</li>'
            for e in (pg.get("top_priority_essentials") or [])
        )
        red_lis = "".join(
            f'<li style="color:#334155;">[{PRIORITY_LABELS.get(r["priority"], "中優先")}] {_esc(r["title"])}（{r["estimated_minutes"]} 分）— {_esc(r["suggestion"])}</li>'
            for r in (pg.get("reducible_suggestions") or [])
        )
        ov_lis = "".join(
            f'<li style="color:#991B1B;"><strong style="color:#991B1B;">{_esc(o["title"])}</strong>（{o["estimated_minutes"]} 分 · 溢排至 {_esc(o["scheduled_date"])}）</li>'
            for o in (pg.get("overflow_tasks") or [])
        )
        guidance_html = (
            '<div style="padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; margin-bottom:10px; font-size:12.5px; color:#1E293B;">'
            '<div style="font-weight:700; color:#0F172A; margin-bottom:4px;">優先順序與時間缺口建議（系統不擅自刪除任何章節）</div>'
            + (f'<div style="margin-top:4px; color:#1E293B;"><strong>最優先保留項目：</strong><ul style="margin:3px 0 0 18px; color:#1E293B;">{ess_lis}</ul></div>' if ess_lis else "")
            + (f'<div style="margin-top:6px; color:#1E293B;"><strong>可由您自行考慮縮減或延後之次要練習／複習：</strong><ul style="margin:3px 0 0 18px; color:#334155;">{red_lis}</ul></div>' if red_lis else "")
            + (f'<div style="margin-top:6px; color:#991B1B;"><strong>超出考試日範圍之未完成項目：</strong><ul style="margin:3px 0 0 18px; color:#991B1B;">{ov_lis}</ul></div>' if ov_lis else "")
            + "</div>"
        )

    # 3. 變動明細（順延、拆分、調整時段、衍生剩餘／重學）
    diff_blocks: List[str] = []
    if diff.get("new_followup_tasks"):
        items_li = "".join(
            f'<li><strong>{_esc(f["title"])}</strong>（{f["estimated_minutes"]} 分）— {_esc(f["reason"])}</li>'
            for f in diff["new_followup_tasks"]
        )
        diff_blocks.append(f'<div><strong>新增剩餘工作量／重新學習任務：</strong><ul style="margin:3px 0 6px 18px;">{items_li}</ul></div>')
    if diff.get("delayed_tasks"):
        items_li = "".join(
            f'<li><strong>{_esc(d["title"])}</strong>：{_esc(d["from_date"])} {_esc(d.get("from_time", ""))} → <strong>{_esc(d["to_date"])} {_esc(d.get("to_time", ""))}</strong>（{_esc(d.get("reason", ""))}）</li>'
            for d in diff["delayed_tasks"][:10]
        )
        diff_blocks.append(f'<div><strong>順延任務：</strong><ul style="margin:3px 0 6px 18px;">{items_li}</ul></div>')
    if diff.get("split_tasks"):
        items_li = "".join(
            f'<li><strong>{_esc(s["base_title"])}</strong> 拆分為 {s["part_count"]} 段：'
            + "、".join(
                f'{p["scheduled_date"]} {p.get("start_time") or ""}({p["estimated_minutes"]}分)'
                for p in s["parts"]
            )
            + "</li>"
            for s in diff["split_tasks"][:8]
        )
        diff_blocks.append(f'<div><strong>拆分任務：</strong><ul style="margin:3px 0 6px 18px;">{items_li}</ul></div>')
    if diff.get("time_changed_tasks"):
        items_li = "".join(
            f'<li><strong>{_esc(tc["title"])}</strong>（{_esc(tc["scheduled_date"])}）：{_esc(tc["from_time"])} → <strong>{_esc(tc["to_time"])}</strong></li>'
            for tc in diff["time_changed_tasks"][:8]
        )
        diff_blocks.append(f'<div><strong>調整時段任務：</strong><ul style="margin:3px 0 6px 18px;">{items_li}</ul></div>')

    # 4. 調整前後任務對照表（前 10 筆）
    def _fmt_task_row(t: Dict[str, Any]) -> str:
        clk = f" {t['start_time']}–{t['end_time']}" if (t.get("start_time") and t.get("end_time")) else ""
        st_lbl = TASK_STATUS_LABELS.get(t.get("status", "pending"), t.get("status", ""))
        return f'<li style="color:#1E293B;">[{st_lbl}] <strong style="color:#0F172A;">{_esc(t["scheduled_date"])}{_esc(clk)}</strong> · {_esc(t["title"])}（{t["estimated_minutes"]} 分）</li>'

    before_lis = "".join(_fmt_task_row(t) for t in (preview.get("before_tasks") or [])[:10])
    after_lis = "".join(_fmt_task_row(t) for t in (preview.get("after_tasks") or [])[:10])

    # 5. 每日預計讀書時間
    daily_rows = "".join(
        f'<tr style="color:#1E293B;"><td style="padding:4px 8px; border:1px solid #E2E8F0; color:#1E293B;">{_esc(ds)}</td>'
        f'<td style="padding:4px 8px; border:1px solid #E2E8F0; color:#1E293B;">{info["task_count"]} 筆</td>'
        f'<td style="padding:4px 8px; border:1px solid #E2E8F0; color:#1E293B;">{info["study_minutes"]} 分'
        + (f'（另休息 {info["break_minutes"]} 分）' if info["break_minutes"] > 0 else "")
        + f'</td><td style="padding:4px 8px; border:1px solid #E2E8F0; color:#1E293B;">{info["capacity_minutes"]} 分</td>'
        f'<td style="padding:4px 8px; border:1px solid #E2E8F0; color:{"#991B1B" if info["exceeds"] else "#166534"}; font-weight:600;">{"超量" if info["exceeds"] else "符合"}</td></tr>'
        for ds, info in list((preview.get("projected_daily_minutes") or {}).items())[:10]
    )
    daily_table = (
        '<table style="width:100%; border-collapse:collapse; font-size:12px; margin-top:6px; color:#1E293B;">'
        '<thead><tr style="background:#F8FAFC; color:#0F172A;"><th style="padding:4px 8px; border:1px solid #E2E8F0; text-align:left; color:#0F172A;">日期</th>'
        '<th style="padding:4px 8px; border:1px solid #E2E8F0; text-align:left; color:#0F172A;">任務數</th>'
        '<th style="padding:4px 8px; border:1px solid #E2E8F0; text-align:left; color:#0F172A;">預計學習時間</th>'
        '<th style="padding:4px 8px; border:1px solid #E2E8F0; text-align:left; color:#0F172A;">可用容量</th>'
        '<th style="padding:4px 8px; border:1px solid #E2E8F0; text-align:left; color:#0F172A;">狀態</th></tr></thead>'
        f'<tbody>{daily_rows}</tbody></table>'
        if daily_rows
        else '<div style="font-size:12px; color:#64748B;">後續無新增待辦時數變動。</div>'
    )

    diff_content = (
        "".join(diff_blocks)
        if diff_blocks
        else '<div style="color:#334155;">本次回顧無須順延、拆分或調整現有排程時段。</div>'
    )

    return (
        f'<div class="sf-daily-preview" data-preview-id="{_esc(preview.get("preview_id", ""))}" data-time-pressure="{_esc(tp_mode)}" style="color:#1E293B;">'
        f"{summary_bar}{stats_cards}{guidance_html}"
        '<div style="padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; margin-bottom:10px; font-size:12.5px; color:#1E293B;">'
        f"{diff_content}"
        '<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px; margin-top:8px;">'
        f'<div style="padding:8px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; color:#1E293B;"><div style="font-weight:700; color:#0F172A; margin-bottom:4px;">原本任務安排（調整前）</div><ul style="margin:0 0 0 16px; font-size:12px; color:#1E293B;">{before_lis}</ul></div>'
        f'<div style="padding:8px 10px; background:#EFF6FF; border:1px solid #BFDBFE; border-radius:6px; color:#1E293B;"><div style="font-weight:700; color:#1E40AF; margin-bottom:4px;">新任務安排（預覽，尚未正式寫入）</div><ul style="margin:0 0 0 16px; font-size:12px; color:#1E293B;">{after_lis}</ul></div>'
        "</div>"
        f'<div style="margin-top:10px; color:#0F172A;"><strong>預計每日讀書時間檢查：</strong>{daily_table}</div>'
        "</div></div>"
    )


def render_daily_review_history_html(reviews: Optional[List[Dict[str, Any]]]) -> str:
    if not reviews:
        return (
            '<div style="padding:12px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
            'border-radius:8px; color:#64748B; font-size:12.5px;">尚未提交過每日學習回顧紀錄。</div>'
        )
    dec_labels = {
        "none": "無須重排",
        "accepted": "已接受新計畫",
        "modified_and_applied": "修改後已套用",
        "kept_original": "保留原計畫",
    }
    cards: List[str] = []
    for r in sorted(reviews, key=lambda x: (x.get("review_date", ""), x.get("updated_at", "")), reverse=True)[:10]:
        ver_tag = f"v{r['applied_version']}" if r.get("applied_version") else "—"
        item_lis = "".join(
            f'<li>{_esc(it.get("original_title", ""))}：<strong>{DAILY_REVIEW_STATUS_LABELS.get(it.get("review_status", ""), it.get("review_status", ""))}</strong>'
            f'（原定 {it.get("original_minutes", 0)} 分 ／ 實際 {it.get("actual_minutes", 0)} 分'
            + (f' ／ 剩餘 {it.get("remaining_minutes", 0)} 分' if it.get("remaining_minutes", 0) > 0 else "")
            + "）</li>"
            for it in (r.get("items") or [])
        )
        cards.append(
            '<div style="padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; margin-bottom:8px; font-size:12.5px;">'
            f'<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; font-weight:700; color:#0F172A;">'
            f'<span>回顧日期：{_esc(r.get("review_date", ""))}（{dec_labels.get(r.get("reschedule_decision", "none"), "")} · {ver_tag}）</span>'
            f'<span style="font-weight:400; color:#64748B;">原定 {r.get("planned_minutes_total", 0)} 分 ／ 實際 {r.get("actual_minutes_total", 0)} 分</span></div>'
            f'<div style="color:#334155; margin-top:4px;">{_esc(r.get("summary", ""))}</div>'
            f'<ul style="margin:4px 0 0 18px; color:#475569; font-size:12px;">{item_lis}</ul></div>'
        )
    return "".join(cards)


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
    fg, bg, bd = palette.get(level, palette["info"])
    return (
        f'<div class="sf-plan-notice" data-level="{_esc(level)}" '
        f'style="padding:10px 14px; border-radius:8px; border:1px solid {bd}; '
        f'background:{bg}; color:{fg}; font-size:13px; line-height:1.5; margin:6px 0;">'
        f"{_esc(message)}</div>"
    )


def _task_status_pill(status: str, is_overdue: bool = False) -> str:
    if is_overdue and status in ("pending", "delayed"):
        return '<span style="padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; background:#FEE2E2; color:#991B1B;">逾期／延遲</span>'
    palette = {
        "completed": ("已完成", "#DCFCE7", "#166534"),
        "pending": ("待完成", "#EFF6FF", "#1E40AF"),
        "delayed": ("已延遲", "#FEF3C7", "#92400E"),
        "skipped": ("已跳過", "#F1F5F9", "#475569"),
    }
    lbl, bg, fg = palette.get(status, ("待完成", "#EFF6FF", "#1E40AF"))
    return f'<span style="padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; background:{bg}; color:{fg};">{lbl}</span>'


def _priority_pill(prio: str) -> str:
    palette = {
        "high": ("高優先", "#FEE2E2", "#991B1B"),
        "medium": ("中優先", "#FEF3C7", "#92400E"),
        "low": ("低優先", "#F1F5F9", "#475569"),
    }
    lbl, bg, fg = palette.get(prio, ("中優先", "#FEF3C7", "#92400E"))
    return f'<span style="padding:2px 6px; border-radius:4px; font-size:11px; font-weight:600; background:{bg}; color:{fg};">{lbl}</span>'


def render_difficulty_preview_html(analysis: Optional[Dict[str, Any]]) -> str:
    """渲染 AI 科目難度初步評估結果卡片（清楚標註資料來源、判斷依據與信心程度）"""
    if not analysis:
        return (
            '<div style="padding:10px 12px; background:#F8FAFC; border:1px dashed #CBD5E1; '
            'border-radius:8px; font-size:12.5px; color:#64748B;">'
            "請先填寫科目或選擇課程範圍，點擊「先由 AI 評估科目難度」取得建議後，再確認或自行調整難度。"
            "</div>"
        )
    diff = analysis.get("ai_suggested_difficulty", "普通")
    src_lbl = analysis.get("difficulty_source_label") or DIFFICULTY_SOURCE_LABELS.get(
        analysis.get("difficulty_source", "unknown"), "尚未分析"
    )
    conf = analysis.get("difficulty_confidence", "low")
    conf_lbl = analysis.get("difficulty_confidence_label") or DIFFICULTY_CONFIDENCE_LABELS.get(conf, "低")
    reason = analysis.get("difficulty_reason", "")

    bg = "#F0FDF4" if conf == "high" else ("#EFF6FF" if conf == "medium" else "#FFFBEB")
    bd = "#86EFAC" if conf == "high" else ("#93C5FD" if conf == "medium" else "#FCD34D")
    fg = "#166534" if conf == "high" else ("#1E40AF" if conf == "medium" else "#92400E")

    low_note = ""
    if conf == "low":
        low_note = (
            '<div style="margin-top:4px; font-size:11.5px; color:#92400E;">'
            "提醒：目前尚未分析實際教材或考題，此難度僅為暫定參考，您可直接於下方修改為符合實際狀況的難度。"
            "</div>"
        )

    return (
        f'<div class="sf-diff-preview" data-difficulty="{_esc(diff)}" data-confidence="{_esc(conf)}" '
        f'style="padding:10px 14px; background:{bg}; border:1px solid {bd}; border-radius:8px; font-size:12.5px; color:#1E293B;">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">'
        f'<span>AI 建議難度：<strong style="font-size:14px; color:{fg};">{_esc(diff)}</strong></span>'
        f'<span style="font-size:11.5px; color:{fg}; font-weight:600;">資料來源：{_esc(src_lbl)} ｜ 信心程度：{_esc(conf_lbl)}</span>'
        "</div>"
        f'<div style="margin-top:4px; color:#334155;">判斷依據：{_esc(reason)}</div>'
        f"{low_note}</div>"
    )


class StudyPlanUIController:
    """讀書規劃與行事曆控制器（純 Python，便於完整單元與整合測試）"""

    def __init__(self, *, study_plan_service: Optional[StudyPlanService] = None) -> None:
        self.plan_service = (
            study_plan_service if study_plan_service is not None else StudyPlanService()
        )

    def get_scope_choices(self) -> List[Tuple[str, str]]:
        choices: List[Tuple[str, str]] = [("全域個人讀書計畫", SCOPE_GLOBAL_VAL)]
        try:
            ws_list = self.plan_service.workspace_service.list_workspaces(
                include_deleted=False, include_archived=False
            )
        except Exception:
            ws_list = []
        for ws in ws_list:
            wid = str(ws.get("workspace_id") or "").strip()
            wname = str(ws.get("name") or "").strip()
            if wid and wname:
                choices.append((f"課程工作區：{wname}", wid))
        return choices

    @staticmethod
    def _parse_ws(scope_val: Optional[str]) -> Optional[str]:
        s = str(scope_val or "").strip()
        if not s or s == SCOPE_GLOBAL_VAL:
            return None
        return s

    @staticmethod
    def parse_schedule_mode(label_or_code: Optional[str]) -> str:
        s = str(label_or_code or "").strip()
        if s == "date_and_time" or "具體時間" in s:
            return "date_and_time"
        return "date_only"

    @staticmethod
    def parse_custom_chapters(text: Optional[str]) -> List[str]:
        out: List[str] = []
        for part in str(text or "").replace("、", "\n").replace(",", "\n").replace("，", "\n").splitlines():
            s = part.strip()
            if s and s not in out:
                out.append(s)
        return out

    @staticmethod
    def collect_weekly_slots_from_inputs(
        day_enabled: List[bool],
        day_slot_texts: List[str],
    ) -> Dict[str, List[Dict[str, str]]]:
        slots: Dict[str, List[Dict[str, str]]] = {}
        for wd in range(7):
            if wd < len(day_enabled) and day_enabled[wd]:
                raw_txt = day_slot_texts[wd] if wd < len(day_slot_texts) else ""
                parsed = parse_time_range_string(raw_txt)
                if parsed:
                    slots[str(wd)] = parsed
        return slots

    # ==================== Step 4.2：互動式每週時段狀態操作與驗證（純 Python 可測試） ====================

    @staticmethod
    def default_weekly_schedule_state() -> Dict[str, Dict[str, Any]]:
        return build_default_weekly_schedule_state()

    @staticmethod
    def toggle_weekday_in_schedule(
        schedule: Dict[str, Dict[str, Any]], weekday: int, enabled: bool
    ) -> Dict[str, Dict[str, Any]]:
        out = copy.deepcopy(schedule)
        ks = str(int(weekday))
        day = out.setdefault(ks, {"enabled": False, "slots": []})
        day["enabled"] = bool(enabled)
        if day["enabled"] and not day.get("slots"):
            day["slots"] = [{"start": "19:00", "end": "21:00"}]
        return out

    @staticmethod
    def add_slot_to_schedule(
        schedule: Dict[str, Dict[str, Any]],
        weekday: int,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        out = copy.deepcopy(schedule)
        ks = str(int(weekday))
        day = out.setdefault(ks, {"enabled": True, "slots": []})
        day["enabled"] = True
        slots = day.setdefault("slots", [])
        if start is not None and end is not None:
            slots.append({"start": str(start).strip(), "end": str(end).strip()})
            return out
        # 依現有時段自動尋找不重疊的預設新時段
        occupied: List[Tuple[int, int]] = []
        for sl in slots:
            sm = parse_hhmm(sl.get("start"))
            em = parse_hhmm(sl.get("end"))
            if sm is not None and em is not None and em > sm:
                occupied.append((sm, em))

        def _is_free(s: int, e: int) -> bool:
            return all(e <= os_ or s >= oe_ for os_, oe_ in occupied)

        max_end = max((e for _, e in occupied), default=-1)
        if max_end >= 0 and max_end + 90 <= 23 * 60 + 30:
            ns = max_end + 30
            ne = min(23 * 60 + 30, ns + 60)
            if ne > ns and _is_free(ns, ne):
                slots.append({"start": format_hhmm(ns), "end": format_hhmm(ne)})
                return out

        for cs, ce in (
            (9 * 60, 11 * 60),
            (14 * 60, 16 * 60),
            (19 * 60, 21 * 60),
            (11 * 60 + 30, 13 * 60),
            (16 * 60 + 30, 18 * 60),
            (21 * 60 + 30, 22 * 60 + 30),
            (7 * 60, 8 * 60 + 30),
        ):
            if _is_free(cs, ce):
                slots.append({"start": format_hhmm(cs), "end": format_hhmm(ce)})
                return out

        for t in range(6 * 60, 23 * 60 + 1, 30):
            if _is_free(t, t + 30):
                slots.append({"start": format_hhmm(t), "end": format_hhmm(t + 30)})
                return out

        slots.append({"start": "", "end": ""})
        return out

    @staticmethod
    def delete_slot_from_schedule(
        schedule: Dict[str, Dict[str, Any]], weekday: int, slot_index: int
    ) -> Dict[str, Dict[str, Any]]:
        out = copy.deepcopy(schedule)
        ks = str(int(weekday))
        day = out.get(ks)
        if isinstance(day, dict) and isinstance(day.get("slots"), list):
            if 0 <= slot_index < len(day["slots"]):
                day["slots"].pop(slot_index)
        return out

    @staticmethod
    def update_slot_in_schedule(
        schedule: Dict[str, Dict[str, Any]],
        weekday: int,
        slot_index: int,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        out = copy.deepcopy(schedule)
        ks = str(int(weekday))
        day = out.get(ks)
        if isinstance(day, dict) and isinstance(day.get("slots"), list):
            if 0 <= slot_index < len(day["slots"]):
                if start is not None:
                    day["slots"][slot_index]["start"] = str(start).strip()
                if end is not None:
                    day["slots"][slot_index]["end"] = str(end).strip()
        return out

    @staticmethod
    def _day_config_equal(day_a: Optional[Dict[str, Any]], day_b: Optional[Dict[str, Any]]) -> bool:
        a = day_a or {"enabled": False, "slots": []}
        b = day_b or {"enabled": False, "slots": []}
        if bool(a.get("enabled")) != bool(b.get("enabled")):
            return False
        sa = a.get("slots") or []
        sb = b.get("slots") or []
        if len(sa) != len(sb):
            return False
        for x, y in zip(sa, sb):
            if str(x.get("start") or "").strip() != str(y.get("start") or "").strip():
                return False
            if str(x.get("end") or "").strip() != str(y.get("end") or "").strip():
                return False
        return True

    @classmethod
    def request_apply_to_weekdays(
        cls, schedule: Dict[str, Dict[str, Any]], *, source_weekday: int = 0
    ) -> Dict[str, Any]:
        """檢查將來源日（預設週一）套用到平日（週一至週五）是否會覆蓋其他平日既有設定"""
        src_key = str(int(source_weekday))
        src_day = schedule.get(src_key) or {"enabled": False, "slots": []}
        if src_day.get("enabled"):
            chk = validate_weekly_time_slots_detailed({src_key: src_day})
            if not chk["valid"]:
                return {
                    "ok": False,
                    "needs_confirm": False,
                    "affected_days": [],
                    "message": "來源日時段有誤，無法套用到平日：" + "；".join(chk["errors"]),
                    "schedule": copy.deepcopy(schedule),
                }
        affected: List[str] = []
        for wd in range(5):
            if wd == int(source_weekday):
                continue
            if not cls._day_config_equal(src_day, schedule.get(str(wd))):
                affected.append(WEEKDAY_LABELS[wd])
        if affected:
            return {
                "ok": True,
                "needs_confirm": True,
                "affected_days": affected,
                "message": f"注意：{'、'.join(affected)}已有不同設定，套用將覆蓋這些日期的既有時段，請確認是否覆蓋。",
                "schedule": copy.deepcopy(schedule),
            }
        return {
            "ok": True,
            "needs_confirm": False,
            "affected_days": [],
            "message": "週一至週五時段設定已經一致。",
            "schedule": copy.deepcopy(schedule),
        }

    @staticmethod
    def confirm_apply_to_weekdays(
        schedule: Dict[str, Dict[str, Any]], *, source_weekday: int = 0
    ) -> Dict[str, Dict[str, Any]]:
        """確認將來源日（預設週一）設定完整套用至平日（週一至週五），不影響週六、週日"""
        out = copy.deepcopy(schedule)
        src_key = str(int(source_weekday))
        src_day = copy.deepcopy(out.get(src_key) or {"enabled": False, "slots": []})
        for wd in range(5):
            out[str(wd)] = copy.deepcopy(src_day)
        return out

    @staticmethod
    def validate_weekly_schedule_state(schedule_or_json: Any) -> Dict[str, Any]:
        """驗證互動式時間選擇器狀態並轉換為後端既有 weekly_time_slots 格式"""
        return validate_weekly_time_slots_detailed(schedule_or_json)

    def get_chapters_for_scope(
        self, scope_val: Optional[str], subject: Optional[str] = None
    ) -> List[str]:
        ws_id = self._parse_ws(scope_val)
        items = self.plan_service.get_available_chapters_for_scope(
            workspace_id=ws_id, subject=subject or None
        )
        return [it["chapter"] for it in items]

    def get_exams_for_scope(
        self, scope_val: Optional[str], subject: Optional[str] = None
    ) -> List[Tuple[str, str]]:
        ws_id = self._parse_ws(scope_val)
        items = self.plan_service.get_available_exams_for_scope(
            workspace_id=ws_id, subject=subject or None
        )
        return [(it["label"], it["exam_id"]) for it in items]

    def get_plan_choices(self, scope_val: Optional[str]) -> List[Tuple[str, str]]:
        ws_id = self._parse_ws(scope_val)
        entries = self.plan_service.list_plans(
            workspace_id=ws_id,
            global_only=(ws_id is None),
        )
        choices: List[Tuple[str, str]] = []
        for e in entries:
            exam_tag = f"考試 {e['exam_date']}" if e.get("exam_date") else "彈性週期"
            lbl = (
                f"{e['title']}（v{e.get('version', 1)} · {exam_tag} · "
                f"完成 {e.get('completed_task_count', 0)}/{e.get('task_count', 0)}）"
            )
            choices.append((lbl, e["plan_id"]))
        return choices

    def run_difficulty_preview(
        self,
        *,
        scope_value: Optional[str],
        subject: str,
        selected_material_chapters: Optional[List[str]],
        selected_exam_ids: Optional[List[str]] = None,
        custom_chapters_text: str,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        ws_id = self._parse_ws(scope_value)
        manual_chs = self.parse_custom_chapters(custom_chapters_text)
        res = self.plan_service.analyze_subject_difficulty(
            workspace_id=ws_id,
            subject=subject or None,
            selected_material_chapters=list(selected_material_chapters or []),
            selected_exam_ids=list(selected_exam_ids or []),
            manual_chapters=manual_chs,
            use_llm=use_llm,
        )
        return {
            "analysis": res,
            "suggested_difficulty": res["ai_suggested_difficulty"],
            "preview_html": render_difficulty_preview_html(res),
        }

    # ==================== HTML 區塊渲染 ====================

    @staticmethod
    def _render_overview_html(overview: Optional[Dict[str, Any]]) -> str:
        if overview is None:
            return (
                '<div style="padding:20px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:10px; color:#64748B; font-size:13px;">'
                "目前此範圍尚未建立讀書計畫。請展開上方「建立新讀書計畫」，即使沒有上傳教材或設定考試日期也可立即建立。"
                "</div>"
            )

        p = overview["plan"]
        days = overview["days_until_exam"]
        if days is None:
            countdown_val = "彈性排程"
            countdown_sub = f"目標完成：{p.get('target_end_date') or '—'}"
            cd_color = "#1E40AF"
        elif days > 0:
            countdown_val = f"倒數 {days} 天"
            countdown_sub = f"考試日期：{p.get('exam_date')}"
            cd_color = "#DC2626" if days <= 5 else "#1E40AF"
        elif days == 0:
            countdown_val = "今日考試"
            countdown_sub = f"考試日期：{p.get('exam_date')}"
            cd_color = "#DC2626"
        else:
            countdown_val = f"已過 {-days} 天"
            countdown_sub = f"原考試日：{p.get('exam_date')}"
            cd_color = "#64748B"

        # 範圍模式與通用讀書標示
        scope_mode = p.get("scope_mode", "materials")
        scope_badge = SCOPE_MODE_LABELS.get(scope_mode, "教材章節規劃")
        sched_mode_lbl = SCHEDULE_MODE_LABELS.get(p.get("schedule_mode", "date_only"), "只安排日期")

        general_banner = ""
        if p.get("is_general_arrangement") or scope_mode == "general_study":
            general_banner = (
                '<div style="margin-top:8px; padding:8px 12px; background:#EFF6FF; border:1px solid #BFDBFE; '
                'border-radius:6px; font-size:12px; color:#1E40AF;">'
                "<strong>通用讀書安排說明：</strong>此計畫建立時尚未提供教材或特定考試章節，系統安排通用學習步驟（概念理解、整理、例題、複習與自測），不假裝知悉未上傳之教材或考題範圍。"
                "</div>"
            )

        # 難度與個人熟悉度資訊
        u_diff = p.get("user_confirmed_difficulty")
        ai_diff = p.get("ai_suggested_difficulty")
        eff_diff = u_diff or ai_diff or "普通"
        diff_src_lbl = DIFFICULTY_SOURCE_LABELS.get(p.get("difficulty_source", "unknown"), "尚未分析")
        diff_conf_lbl = DIFFICULTY_CONFIDENCE_LABELS.get(p.get("difficulty_confidence", "low"), "低")
        diff_override_note = (
            f"（使用者已修改；AI 原建議：{ai_diff}）"
            if (u_diff and ai_diff and u_diff != ai_diff)
            else (f"（AI 建議 · 來源：{diff_src_lbl} · 信心：{diff_conf_lbl}）" if ai_diff else "")
        )
        fam_txt = p.get("personal_familiarity") or "未填寫"

        pending_re = p.get("pending_difficulty_reanalysis")
        pending_re_banner = ""
        if isinstance(pending_re, dict) and pending_re.get("ai_suggested_difficulty"):
            pending_re_banner = (
                '<div style="margin-top:8px; padding:9px 12px; background:#FFFBEB; border:1px solid #FCD34D; '
                'border-radius:6px; font-size:12.5px; color:#92400E;">'
                f"<strong>AI 難度重新評估建議：</strong>建議難度為 <strong>{_esc(pending_re['ai_suggested_difficulty'])}</strong>"
                f"（來源：{DIFFICULTY_SOURCE_LABELS.get(pending_re.get('difficulty_source', 'unknown'), '—')} · "
                f"信心：{DIFFICULTY_CONFIDENCE_LABELS.get(pending_re.get('difficulty_confidence', 'low'), '低')}）— "
                f"{_esc(pending_re.get('difficulty_reason', ''))}。目前仍保留您先前確認的「{_esc(eff_diff)}」，請於下方決定是否採用。"
                "</div>"
            )

        # 緊迫度與容量短缺警示
        urg_lvl = p.get("urgency_level", "moderate")
        urg_summary = p.get("urgency_summary", "")
        shortfall = p.get("capacity_shortfall_advice", "")
        urg_banner = ""
        if urg_summary:
            u_bg = "#FEF2F2" if urg_lvl == "critical" else ("#FFFBEB" if urg_lvl == "high" else "#F8FAFC")
            u_bd = "#FECACA" if urg_lvl == "critical" else ("#FCD34D" if urg_lvl == "high" else "#E2E8F0")
            u_fg = "#991B1B" if urg_lvl == "critical" else ("#92400E" if urg_lvl == "high" else "#334155")
            shortfall_html = f'<div style="margin-top:4px; font-weight:600;">{_esc(shortfall)}</div>' if shortfall else ""
            urg_banner = (
                f'<div style="margin-top:8px; padding:8px 12px; background:{u_bg}; border:1px solid {u_bd}; '
                f'border-radius:6px; font-size:12px; color:{u_fg};">{_esc(urg_summary)}{shortfall_html}</div>'
            )

        overdue_cnt = overview["overdue_count"]
        overdue_banner = ""
        if overdue_cnt > 0:
            overdue_banner = (
                '<div style="margin-top:8px; padding:9px 12px; background:#FEF2F2; border:1px solid #FECACA; '
                'border-radius:6px; font-size:12.5px; color:#991B1B;">'
                f"<strong>延遲任務提醒：</strong>目前有 <strong>{overdue_cnt} 筆</strong>逾期或延遲未完成任務。"
                "建議點擊「執行滾動式動態重新規劃」，系統將保留已完成紀錄與確認難度並依設定時段重新平衡。"
                "</div>"
            )

        cap_warn = ""
        if p.get("capacity_warning"):
            cap_warn = (
                '<div style="margin-top:6px; padding:8px 12px; background:#FFFBEB; border:1px solid #FCD34D; '
                f'border-radius:6px; font-size:12px; color:#92400E;">{_esc(p["capacity_warning"])}</div>'
            )

        meta_badges: List[str] = [
            f"版本 v{p.get('version', 1)}",
            scope_badge,
            sched_mode_lbl,
            f"科目難度：{eff_diff}{diff_override_note}",
            f"個人熟悉度：{fam_txt}",
        ]
        if p.get("teacher_style_summary"):
            meta_badges.append(p["teacher_style_summary"])
        if p.get("diagnosis_used"):
            meta_badges.append("已參考學習診斷弱點")
        if p.get("subject_id"):
            sc_chs = p.get("scope_chapters") or []
            if sc_chs:
                meta_badges.append(f"正式分類範圍：{len(sc_chs)} 個章節／主題")
            else:
                meta_badges.append("已連結正式科目分類")

        depth_badge = (
            format_depth_badge_html(p.get("taxonomy_depth"))
            if p.get("taxonomy_depth") in DEPTH_SHORT_LABELS
            else ""
        )

        today_items = overview.get("today_tasks") or []
        if today_items:
            t_parts: List[str] = []
            for t in today_items:
                time_tag = (
                    f"{t['start_time']}–{t['end_time']} · "
                    if (t.get("start_time") and t.get("end_time"))
                    else ""
                )
                t_parts.append(
                    f'<li style="margin-bottom:4px;">{_task_status_pill(t["status"])} '
                    f'<strong>{_esc(time_tag)}{_esc(t["title"])}</strong>（{TASK_TYPE_LABELS.get(t["task_type"], "")} · {t["estimated_minutes"]} 分鐘）</li>'
                )
            today_html = f'<ul style="margin:6px 0 0 18px; font-size:12.5px; color:#1E293B;">{"".join(t_parts)}</ul>'
        else:
            today_html = '<div style="font-size:12.5px; color:#64748B; margin-top:4px;">今日沒有排定任務，可安排休息或自由複習。</div>'

        study_sub = (
            f"實際學習 {overview['total_estimated_minutes']} 分（休息 {overview.get('total_break_minutes', 0)} 分不計入學習）"
            if overview.get("total_break_minutes", 0) > 0
            else f"已完成 {overview['completed_count']} / {overview['total_tasks']} 筆任務"
        )

        return f"""
        <div class="sf-plan-overview" data-plan-id="{_esc(p['plan_id'])}" data-version="{p.get('version', 1)}" data-schedule-mode="{_esc(p.get('schedule_mode', 'date_only'))}">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                <div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px;">
                    <span style="font-size:16px; font-weight:700; color:#0F172A;">{_esc(p['title'])}</span>
                    <span style="font-size:12px; color:#64748B;">科目：{_esc(p.get('subject') or '—')}</span>
                    {depth_badge}
                </div>
            </div>
            <div style="font-size:12px; color:#475569; margin-bottom:10px; line-height:1.5;">{" ｜ ".join(_esc(b) for b in meta_badges)}</div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin-bottom:10px;">
                <div style="padding:12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">考試／目標倒數</div>
                    <div style="font-size:20px; font-weight:700; color:{cd_color};">{_esc(countdown_val)}</div>
                    <div style="font-size:11.5px; color:#64748B;">{_esc(countdown_sub)}</div>
                </div>
                <div style="padding:12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">整體完成率</div>
                    <div style="font-size:20px; font-weight:700; color:#16A34A;">{overview['completion_rate']:.1f}%</div>
                    <div style="font-size:11.5px; color:#64748B;">{_esc(study_sub)}</div>
                </div>
                <div style="padding:12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">今日待完成任務</div>
                    <div style="font-size:20px; font-weight:700; color:#0F172A;">{overview['today_pending_count']} 筆</div>
                    <div style="font-size:11.5px; color:#64748B;">今日基準：{overview['today']}</div>
                </div>
                <div style="padding:12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
                    <div style="font-size:12px; color:#64748B;">緊迫狀態與調整</div>
                    <div style="font-size:16px; font-weight:700; color:#334155; margin-top:2px;">{URGENCY_LABELS.get(urg_lvl, '適中')}</div>
                    <div style="font-size:11.5px; color:#64748B;">動態調整 {overview['adjustment_count']} 次 · 逾期 {overdue_cnt} 筆</div>
                </div>
            </div>
            <div style="padding:10px 12px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;">
                <div style="font-size:12.5px; font-weight:700; color:#0F172A;">今日任務清單（{overview['today']}）</div>
                {today_html}
            </div>
            {general_banner}
            {pending_re_banner}
            {urg_banner}
            {overdue_banner}
            {cap_warn}
        </div>
        """

    @staticmethod
    def _render_month_calendar_html(grid: Dict[str, Any]) -> str:
        headers = "".join(
            f'<th style="padding:6px; text-align:center; font-size:12px; color:#475569; background:#F8FAFC; border:1px solid #E2E8F0;">{WEEKDAY_LABELS[i]}</th>'
            for i in range(7)
        )
        rows_html: List[str] = []
        for week in grid.get("weeks") or []:
            cells: List[str] = []
            for cell in week:
                bg = "#EFF6FF" if cell["is_today"] else ("#FFFFFF" if cell["in_month"] else "#F8FAFC")
                day_color = "#2563EB" if cell["is_today"] else ("#0F172A" if cell["in_month"] else "#94A3B8")
                exam_badges = "".join(
                    f'<div style="margin-top:2px; padding:1px 4px; background:#FEE2E2; color:#991B1B; '
                    f'border-radius:3px; font-size:10.5px; font-weight:700;">考試：{_esc(m[:14])}</div>'
                    for m in (cell.get("exam_milestones") or [])
                )
                task_chips: List[str] = []
                for t in (cell.get("tasks") or [])[:3]:
                    st = t.get("status")
                    if st == "completed":
                        chip_bg, chip_fg, prefix = "#DCFCE7", "#166534", "✓ "
                    elif st == "skipped":
                        chip_bg, chip_fg, prefix = "#F1F5F9", "#64748B", "– "
                    elif cell["date"] < grid["today"] or st == "delayed":
                        chip_bg, chip_fg, prefix = "#FEE2E2", "#991B1B", "! "
                    else:
                        chip_bg, chip_fg, prefix = "#DBEAFE", "#1E40AF", "• "
                    t_prefix = f"{t['start_time']} " if (t.get("start_time") and t.get("end_time")) else ""
                    task_chips.append(
                        f'<div style="margin-top:2px; padding:2px 5px; background:{chip_bg}; color:{chip_fg}; '
                        f'border-radius:4px; font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" '
                        f'title="{_esc(t_prefix + t["title"])}">{prefix}{_esc((t_prefix + t["title"])[:18])}</div>'
                    )
                extra = len(cell.get("tasks") or []) - 3
                if extra > 0:
                    task_chips.append(f'<div style="font-size:10.5px; color:#64748B; margin-top:2px;">+ 另有 {extra} 筆任務</div>')

                mins_tag = (
                    f'<span style="font-size:10px; color:#64748B;">學習 {cell["total_minutes"]}分</span>'
                    if cell["total_minutes"] > 0
                    else ""
                )
                cells.append(
                    f'<td style="vertical-align:top; padding:6px; border:1px solid #E2E8F0; background:{bg}; width:14.28%; height:92px;">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                    f'<span style="font-size:12px; font-weight:700; color:{day_color};">{cell["day"]}</span>{mins_tag}</div>'
                    f'{exam_badges}{"".join(task_chips)}</td>'
                )
            rows_html.append(f"<tr>{''.join(cells)}</tr>")

        return (
            f'<div class="sf-month-calendar" data-year="{grid["year"]}" data-month="{grid["month"]}">'
            f'<div style="font-size:14px; font-weight:700; color:#0F172A; margin-bottom:8px;">'
            f'{grid["year"]} 年 {grid["month"]} 月讀書行事曆（藍：待辦 ｜ 綠：已完成 ｜ 紅：逾期或考試日）</div>'
            '<div style="overflow-x:auto;">'
            '<table style="width:100%; table-layout:fixed; border-collapse:collapse;">'
            f'<thead><tr>{headers}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div></div>'
        )

    @staticmethod
    def _render_week_calendar_html(week_sched: Dict[str, Any]) -> str:
        """週曆呈現：日期模式只顯示預估分鐘數（絕不虛構起訖時間）；精細模式呈現時間軸卡片與獨立休息間隔"""
        cards: List[str] = []
        for day in week_sched.get("days") or []:
            border = "#2563EB" if day["is_today"] else "#E2E8F0"
            bg = "#EFF6FF" if day["is_today"] else "#FFFFFF"
            wd_lbl = WEEKDAY_LABELS.get(day["weekday"], "")
            today_mark = "（今日）" if day["is_today"] else ""
            exam_html = "".join(
                f'<div style="padding:3px 6px; margin-bottom:4px; background:#FEE2E2; color:#991B1B; '
                f'border-radius:4px; font-size:11.5px; font-weight:700;">考試里程碑：{_esc(m)}</div>'
                for m in (day.get("exam_milestones") or [])
            )

            brk_total = int(day.get("break_minutes", 0))
            mins_label = (
                f"學習 {day['total_minutes']} 分鐘（另有休息 {brk_total} 分鐘）"
                if brk_total > 0
                else f"合計學習 {day['total_minutes']} 分鐘"
            )

            if day["tasks"]:
                task_blocks: List[str] = []
                for t in day["tasks"]:
                    has_clock = bool(t.get("start_time") and t.get("end_time"))
                    time_badge = (
                        f'<span style="padding:2px 7px; border-radius:4px; background:#1E293B; color:#FFFFFF; '
                        f'font-size:11.5px; font-weight:700; margin-right:6px;">{_esc(t["start_time"])}–{_esc(t["end_time"])}</span>'
                        if has_clock
                        else ""
                    )
                    reasons = t.get("schedule_reasons") or []
                    reason_html = (
                        f'<div style="font-size:11px; color:#1E40AF; margin-top:2px;">排程理由：{_esc("；".join(reasons[:2]))}</div>'
                        if reasons
                        else ""
                    )
                    task_blocks.append(
                        f'<div class="sf-week-task-item" data-has-clock="{str(has_clock).lower()}" '
                        f'style="padding:7px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; margin-bottom:5px;">'
                        f'<div style="display:flex; justify-content:space-between; align-items:center; gap:6px; flex-wrap:wrap;">'
                        f'<div>{time_badge}<strong style="font-size:12.5px; color:#0F172A;">{_esc(t["title"])}</strong></div>'
                        f'<div>{_priority_pill(t["priority"])} {_task_status_pill(t["status"], is_overdue=(day["date"] < week_sched["today"]))}</div></div>'
                        f'<div style="font-size:11.5px; color:#475569; margin-top:3px;">'
                        f'{TASK_TYPE_LABELS.get(t["task_type"], "")} · 預估學習 {t["estimated_minutes"]} 分鐘</div>'
                        f'{reason_html}'
                        "</div>"
                    )
                    brk_after = int(t.get("break_after_minutes", 0))
                    if has_clock and brk_after > 0:
                        # 獨立呈現休息條，清楚區分不計入學習時數
                        task_blocks.append(
                            f'<div class="sf-week-break-strip" style="padding:3px 10px; margin:-2px 0 5px 12px; '
                            f'font-size:11px; color:#64748B; border-left:2px dashed #CBD5E1;">'
                            f"休息間隔：{brk_after} 分鐘（不計入學習分鐘數）</div>"
                        )
                t_lis = "".join(task_blocks)
            else:
                t_lis = '<div style="font-size:12px; color:#94A3B8;">無排定任務</div>'

            cards.append(
                f'<div style="padding:10px 12px; background:{bg}; border:1px solid {border}; border-radius:8px; margin-bottom:8px;">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; flex-wrap:wrap; gap:6px;">'
                f'<span style="font-size:13px; font-weight:700; color:#0F172A;">{day["date"]}（{wd_lbl}）{today_mark}</span>'
                f'<span style="font-size:12px; color:#64748B;">{_esc(mins_label)}</span></div>'
                f"{exam_html}{t_lis}</div>"
            )

        mode_hint = (
            "（精細時間模式：顯示具體起訖時段與休息間隔）"
            if week_sched.get("has_time_mode")
            else "（日期模式：僅顯示日期與預估分鐘數，不指定具體時段）"
        )
        return (
            f'<div class="sf-week-calendar" data-has-time-mode="{str(bool(week_sched.get("has_time_mode"))).lower()}">'
            f'<div style="font-size:14px; font-weight:700; color:#0F172A; margin-bottom:8px;">'
            f'週檢視：{week_sched["week_start"]} ～ {week_sched["week_end"]} {mode_hint}</div>'
            f'{"".join(cards)}</div>'
        )

    @staticmethod
    def _render_task_detail_html(task: Optional[Dict[str, Any]], today_str: str) -> str:
        if task is None:
            return (
                '<div style="padding:14px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; color:#64748B; font-size:12.5px;">請從上方選取任務檢視詳細目標、排程理由與操作。</div>'
            )
        is_ov = task["scheduled_date"] < today_str and task["status"] in ("pending", "delayed")
        orig_note = (
            f"（原排定：{task['original_date']}，已重排 {task.get('reschedule_count', 0)} 次）"
            if task.get("original_date") and task["original_date"] != task["scheduled_date"]
            else ""
        )
        time_row = (
            f"<br>排定時段：<strong>{_esc(task['start_time'])}–{_esc(task['end_time'])}</strong>"
            + (f"（結束後休息 {task['break_after_minutes']} 分鐘，不計入學習時數）" if task.get("break_after_minutes", 0) > 0 else "")
            if (task.get("start_time") and task.get("end_time"))
            else ""
        )
        reasons = task.get("schedule_reasons") or []
        reasons_row = (
            f"<br>排程理由：<strong>{_esc('；'.join(reasons))}</strong>"
            if reasons
            else ""
        )
        comp_note = f"<br>完成時間：{render_local_time_html(task.get('completed_at'))}" if task.get("completed_at") else ""
        wrong_note = f"<br>關聯錯題數：{len(task.get('related_wrong_ids') or [])} 題" if task.get("related_wrong_ids") else ""
        formal_tax_tag = (
            ' <span style="padding:1px 6px; border-radius:4px; font-size:11px; background:#EFF6FF; color:#1D4ED8;">已綁定正式分類</span>'
            if (task.get("chapter_id") or task.get("concept_ids"))
            else ""
        )
        return f"""
        <div class="sf-task-detail" data-task-id="{_esc(task['task_id'])}" style="padding:12px 14px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
                <strong style="font-size:14px; color:#0F172A;">{_esc(task['title'])}</strong>
                <div>{_priority_pill(task['priority'])} {_task_status_pill(task['status'], is_overdue=is_ov)}</div>
            </div>
            <div style="font-size:12.5px; color:#334155; line-height:1.65;">
                任務類型：<strong>{TASK_TYPE_LABELS.get(task['task_type'], task['task_type'])}</strong> ｜ 預估學習時間：<strong>{task['estimated_minutes']} 分鐘</strong><br>
                排定日期：<strong>{_esc(task['scheduled_date'])}</strong> {_esc(orig_note)}{time_row}<br>
                所屬科目／章節：{_esc(task.get('subject') or '—')} ／ {_esc(task.get('chapter') or '—')}
                {(" ／ 概念：" + _esc(task['concept'])) if task.get('concept') else ""}{formal_tax_tag}<br>
                學習目標：{_esc(task.get('learning_goal') or '—')}{reasons_row}
                {("<br>備註：" + _esc(task['notes'])) if task.get('notes') else ""}
                {comp_note}{wrong_note}
            </div>
        </div>
        """

    @staticmethod
    def _render_adjustment_history_html(history: List[Dict[str, Any]]) -> str:
        if not history:
            return (
                '<div style="padding:14px; text-align:center; background:#F8FAFC; border:1px dashed #CBD5E1; '
                'border-radius:8px; color:#64748B; font-size:12.5px;">目前為初始計畫（v1），尚未進行動態調整。</div>'
            )

        blocks: List[str] = []
        for h in reversed(history[-8:]):
            moved_parts: List[str] = []
            for m in (h.get("moved_tasks") or [])[:8]:
                t_from = f" {m['from_time']}" if m.get("from_time") else ""
                t_to = f" {m['to_time']}" if m.get("to_time") else ""
                moved_parts.append(
                    f"<li>移動「{_esc(m.get('title'))}」：{_esc(m.get('from_date'))}{_esc(t_from)} → "
                    f"<strong>{_esc(m.get('to_date'))}{_esc(t_to)}</strong>（{_esc(m.get('reason'))}）</li>"
                )
            added_lis = "".join(
                f"<li>新增「{_esc(a.get('title'))}」於 <strong>{_esc(a.get('scheduled_date'))}</strong>（{_esc(a.get('reason'))}）</li>"
                for a in (h.get("added_tasks") or [])[:5]
            )
            dep_lis = "".join(
                f"<li>調降優先度「{_esc(d.get('title'))}」：{d.get('old_priority')} → {d.get('new_priority')}（{_esc(d.get('reason'))}）</li>"
                for d in (h.get("deprioritized_tasks") or [])[:5]
            )
            details_ul = (
                f'<ul style="margin:6px 0 0 18px; font-size:12px; color:#334155;">{"".join(moved_parts)}{added_lis}{dep_lis}</ul>'
                if (moved_parts or added_lis or dep_lis)
                else ""
            )
            blocks.append(
                f'<div style="padding:10px 12px; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; margin-bottom:8px;">'
                f'<div style="display:flex; justify-content:space-between; font-size:12.5px; font-weight:700; color:#0F172A;">'
                f'<span>v{h.get("version_before")} → v{h.get("version_after")}</span>'
                f'<span style="font-weight:400; color:#64748B;">{render_local_time_html(h.get("timestamp"))} · 保留已完成 {int(h.get("preserved_completed_count", 0))} 筆</span></div>'
                f'<div style="font-size:12.5px; color:#334155; margin-top:4px;">調整原因：{_esc(h.get("reason"))}</div>'
                f"{details_ul}</div>"
            )
        return "".join(blocks)

    # ==================== 完整頁面狀態建構與動作方法 ====================

    def build_plan_view(
        self,
        *,
        scope_value: Optional[str] = None,
        selected_plan_id: Optional[str] = None,
        selected_task_id: Optional[str] = None,
        calendar_mode: str = CALENDAR_VIEW_MONTH,
        anchor_date: Optional[str] = None,
        notice_html: str = "",
        today: Optional[str] = None,
    ) -> Dict[str, Any]:
        today_str = format_iso_date(parse_iso_date(today) or parse_iso_date(today_iso()))
        anchor_d = parse_iso_date(anchor_date) or parse_iso_date(today_str)

        scope_choices = self.get_scope_choices()
        valid_scopes = {v for _, v in scope_choices}
        eff_scope = scope_value if scope_value in valid_scopes else SCOPE_GLOBAL_VAL

        chapter_choices = self.get_chapters_for_scope(eff_scope)
        exam_choices = self.get_exams_for_scope(eff_scope)
        plan_choices = self.get_plan_choices(eff_scope)
        valid_pids = {v for _, v in plan_choices}
        eff_pid = (
            selected_plan_id
            if (selected_plan_id and selected_plan_id in valid_pids)
            else (plan_choices[0][1] if plan_choices else None)
        )

        bundle = self.plan_service.get_plan(eff_pid) if eff_pid else None
        overview = self.plan_service.get_plan_overview(eff_pid, today=today_str) if eff_pid else None

        task_choices: List[Tuple[str, str]] = []
        task_map: Dict[str, Dict[str, Any]] = {}
        if bundle:
            for t in bundle["tasks"]:
                task_map[t["task_id"]] = t
                st_lbl = TASK_STATUS_LABELS.get(t["status"], t["status"])
                t_clk = f" {t['start_time']}–{t['end_time']}" if (t.get("start_time") and t.get("end_time")) else ""
                lbl = f"[{st_lbl}] {t['scheduled_date']}{t_clk} · {t['title']}（{t['estimated_minutes']}分）"
                task_choices.append((lbl, t["task_id"]))

        eff_tid = (
            selected_task_id
            if (selected_task_id and selected_task_id in task_map)
            else (task_choices[0][1] if task_choices else None)
        )
        sel_task = task_map.get(eff_tid) if eff_tid else None

        if calendar_mode == CALENDAR_VIEW_WEEK:
            week_sched = self.plan_service.get_week_schedule(
                format_iso_date(anchor_d), plan_id=eff_pid, today=today_str
            )
            calendar_html = self._render_week_calendar_html(week_sched)
        else:
            month_grid = self.plan_service.get_month_calendar_grid(
                anchor_d.year, anchor_d.month, plan_id=eff_pid, today=today_str
            )
            calendar_html = self._render_month_calendar_html(month_grid)

        plan_meta = bundle["plan"] if bundle else {}
        current_diff = (
            plan_meta.get("user_confirmed_difficulty")
            or plan_meta.get("ai_suggested_difficulty")
            or "普通"
        )

        return {
            "scope_choices": scope_choices,
            "scope_value": eff_scope,
            "chapter_choices": chapter_choices,
            "exam_choices": exam_choices,
            "plan_choices": plan_choices,
            "selected_plan_id": eff_pid,
            "bundle": bundle,
            "overview": overview,
            "notice_html": notice_html,
            "overview_html": self._render_overview_html(overview),
            "current_plan_difficulty": current_diff,
            "has_plan": bundle is not None,
            "calendar_mode": calendar_mode,
            "anchor_date": format_iso_date(anchor_d),
            "calendar_html": calendar_html,
            "task_choices": task_choices,
            "selected_task_id": eff_tid,
            "task_detail_html": self._render_task_detail_html(sel_task, today_str),
            "edit_title": sel_task["title"] if sel_task else "",
            "edit_date": sel_task["scheduled_date"] if sel_task else None,
            "edit_minutes": sel_task["estimated_minutes"] if sel_task else 30,
            "edit_priority": sel_task["priority"] if sel_task else "medium",
            "edit_goal": sel_task["learning_goal"] if sel_task else "",
            "has_task": sel_task is not None,
            "can_complete_or_delay": bool(sel_task and sel_task.get("status") != "completed"),
            "history_html": self._render_adjustment_history_html(
                bundle.get("adjustment_history") or [] if bundle else []
            ),
            "daily_review_date": today_str,
            "daily_review_json": self.build_daily_review_payload_json(eff_pid, review_date=today_str),
            "daily_review_history_html": render_daily_review_history_html(
                bundle.get("daily_reviews") or [] if bundle else []
            ),
        }

    # ==================== Phase B：每日學習回顧與預覽確認控制器方法 ====================

    def build_daily_review_payload_json(
        self, plan_id: Optional[str], *, review_date: Optional[str] = None
    ) -> str:
        rev_d = parse_iso_date(review_date) or parse_iso_date(today_iso())
        rev_str = format_iso_date(rev_d)
        if not plan_id:
            return json.dumps(
                {
                    "review_date": rev_str,
                    "plan_title": "",
                    "has_existing_review": False,
                    "existing_summary": "",
                    "overdue_count": 0,
                    "items": [],
                },
                ensure_ascii=False,
            )
        try:
            ctx = self.plan_service.get_daily_review_context(plan_id, review_date=rev_str)
        except StudyPlanServiceError:
            return json.dumps(
                {
                    "review_date": rev_str,
                    "plan_title": "",
                    "has_existing_review": False,
                    "existing_summary": "",
                    "overdue_count": 0,
                    "items": [],
                },
                ensure_ascii=False,
            )

        existing = ctx.get("existing_review")
        prev_by_tid: Dict[str, Dict[str, Any]] = {}
        if existing:
            for it in existing.get("items") or []:
                if it.get("task_id"):
                    prev_by_tid[it["task_id"]] = it

        items_out: List[Dict[str, Any]] = []
        for t in ctx.get("day_tasks") or []:
            tid = t["task_id"]
            prev = prev_by_tid.get(tid)
            orig_m = int(prev["original_minutes"]) if prev else int(t.get("estimated_minutes", 30))
            if prev:
                r_st = prev["review_status"]
                act_m = int(prev.get("actual_minutes", 0))
                pct = int(prev.get("completion_percent", 0))
                rem_m = int(prev.get("remaining_minutes", 0))
                sub_note = prev.get("remaining_subtask_note", "")
                u_note = prev.get("user_note", "")
            elif t.get("status") == "completed":
                r_st = "completed"
                act_m = int(t.get("completed_minutes") or orig_m)
                pct = 100
                rem_m = 0
                sub_note = ""
                u_note = ""
            else:
                r_st = "completed"
                act_m = orig_m
                pct = 100
                rem_m = 0
                sub_note = ""
                u_note = ""

            clk = f"{t['start_time']}–{t['end_time']}" if (t.get("start_time") and t.get("end_time")) else ""
            items_out.append({
                "task_id": tid,
                "title": t.get("title", ""),
                "chapter": t.get("chapter", ""),
                "task_type_label": TASK_TYPE_LABELS.get(t.get("task_type", ""), t.get("task_type", "")),
                "original_minutes": orig_m,
                "clock_label": clk,
                "current_status": t.get("status", "pending"),
                "review_status": r_st,
                "actual_minutes": act_m,
                "completion_percent": pct,
                "remaining_minutes": rem_m,
                "remaining_subtask_note": sub_note,
                "user_note": u_note,
            })

        return json.dumps(
            {
                "review_date": ctx["review_date"],
                "plan_title": ctx["plan"].get("title", ""),
                "has_existing_review": bool(existing),
                "existing_summary": existing.get("summary", "") if existing else "",
                "overdue_count": len(ctx.get("overdue_tasks") or []),
                "items": items_out,
            },
            ensure_ascii=False,
        )

    def handle_preview_daily_review(
        self,
        plan_id: Optional[str],
        review_widget_json: Any,
        *,
        review_date: Optional[str] = None,
        extra_daily_minutes: int = 0,
    ) -> Dict[str, Any]:
        if not plan_id:
            return {
                "ok": False,
                "preview": None,
                "preview_html": "",
                "mod_task_choices": [],
                "notice_html": _render_notice_html("請先建立或選取讀書計畫再提交每日回顧。", "warning"),
            }
        try:
            payload = json.loads(review_widget_json) if isinstance(review_widget_json, str) else review_widget_json
        except Exception:
            payload = {}
        raw_items = payload.get("items") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
        eff_date = review_date or (payload.get("review_date") if isinstance(payload, dict) else None)
        if not raw_items:
            return {
                "ok": False,
                "preview": None,
                "preview_html": "",
                "mod_task_choices": [],
                "notice_html": _render_notice_html("此日期沒有可回報的預定任務，請先切換至有任務的日期。", "warning"),
            }

        try:
            prev = self.plan_service.preview_daily_review_reschedule(
                plan_id,
                raw_items,
                review_date=eff_date,
                extra_daily_minutes=int(extra_daily_minutes or 0),
            )
            mod_choices: List[Tuple[str, str]] = [("不微調個別任務", "")]
            for t in prev.get("after_tasks") or []:
                if t.get("status") in ("pending", "delayed"):
                    mod_choices.append(
                        (f"{t['scheduled_date']} · {t['title']}（{t['estimated_minutes']}分）", t["task_id"])
                    )
            return {
                "ok": True,
                "preview": prev,
                "preview_html": render_daily_review_preview_html(prev),
                "mod_task_choices": mod_choices,
                "notice_html": _render_notice_html(
                    "已產生動態重新排程預覽（尚未覆蓋原計畫）。請檢視下方差異後點擊「接受新計畫」、「修改後再套用」或「保留原計畫」。",
                    "info",
                ),
            }
        except StudyPlanServiceError as exc:
            return {
                "ok": False,
                "preview": None,
                "preview_html": "",
                "mod_task_choices": [],
                "notice_html": _render_notice_html(f"產生每日回顧預覽失敗：{exc}", "warning"),
            }

    def handle_apply_daily_review(
        self,
        *,
        scope_value: Optional[str],
        plan_id: Optional[str],
        preview_payload: Optional[Dict[str, Any]],
        decision: str,
        calendar_mode: str,
        anchor_date: Optional[str],
        extra_daily_minutes: int = 0,
        mod_task_id: Optional[str] = None,
        mod_task_date: Optional[Any] = None,
        mod_task_mins: Optional[Any] = None,
        mod_task_prio: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not plan_id or not isinstance(preview_payload, dict):
            v = self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("目前沒有待確認的排程預覽，請先提交每日回顧。", "warning"),
            )
            v["clear_preview"] = True
            return v

        user_mods: Optional[Dict[str, Any]] = None
        if decision == "modified_and_applied":
            task_ov: Dict[str, Dict[str, Any]] = {}
            if mod_task_id and str(mod_task_id).strip():
                entry: Dict[str, Any] = {}
                if mod_task_date not in (None, ""):
                    entry["scheduled_date"] = mod_task_date
                if mod_task_mins not in (None, "") and not isinstance(mod_task_mins, bool):
                    entry["estimated_minutes"] = int(mod_task_mins)
                if mod_task_prio and str(mod_task_prio).strip():
                    entry["priority"] = str(mod_task_prio).strip()
                if entry:
                    task_ov[str(mod_task_id).strip()] = entry
            user_mods = {
                "extra_daily_minutes": int(extra_daily_minutes or 0),
                "task_overrides": task_ov,
            }

        try:
            res = self.plan_service.apply_daily_review_preview(
                plan_id,
                preview_payload,
                decision=decision,
                user_modifications=user_mods,
            )
            lvl = "success" if res["applied"] else "info"
            v = self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(res["summary"], lvl),
            )
            v["clear_preview"] = True
            return v
        except StudyPlanServiceError as exc:
            v = self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(f"套用排程失敗：{exc}", "warning"),
            )
            v["clear_preview"] = False
            return v

    def get_taxonomy_options_for_plan(
        self,
        scope_value: Optional[str],
        subject: Optional[str] = None,
    ) -> Dict[str, Any]:
        """依目前範圍（嚴格 Workspace 隔離）與科目名稱，取得可選的正式分類章節／概念選項（絕不強迫填寫）。"""
        ws_id = self._parse_ws(scope_value)
        clean_subj = str(subject or "").strip()
        tax_svc = getattr(self.plan_service, "_taxonomy_service", None)

        default_out = {
            "resolved_subject_id": None,
            "resolved_subject_name": clean_subj,
            "taxonomy_depth": "simple",
            "depth_badge_html": "",
            "chapter_choices": [],
            "show_chapters": False,
            "concept_choices": [],
            "show_concepts": False,
        }
        if tax_svc is None or not clean_subj:
            return default_out

        try:
            resolver = TaxonomyResolver(tax_svc)
            resolved = resolver.resolve_subject(clean_subj, workspace_id=ws_id)
        except Exception:
            return default_out

        sid = resolved.get("subject_id")
        if not sid:
            return default_out

        depth = str(resolved.get("taxonomy_depth") or "simple")
        sname = str(resolved.get("subject_name") or clean_subj)
        ch_choices: List[Tuple[str, str]] = []
        co_choices: List[Tuple[str, str]] = []

        if depth in ("chapter", "full"):
            try:
                chapters = tax_svc.list_chapters(sid)
            except Exception:
                chapters = []
            ch_name_map: Dict[str, str] = {}
            for ch in chapters:
                cid = str(ch.get("chapter_id") or "").strip()
                cname = str(ch.get("name") or "").strip()
                if cid and cname:
                    ch_name_map[cid] = cname
                    ch_choices.append((cname, cid))

            if depth == "full":
                try:
                    concepts = tax_svc.list_concepts(sid)
                except Exception:
                    concepts = []
                for co in concepts:
                    coid = str(co.get("concept_id") or "").strip()
                    coname = str(co.get("name") or "").strip()
                    if not (coid and coname):
                        continue
                    parent_ch = ch_name_map.get(str(co.get("chapter_id") or "").strip())
                    lbl = f"{coname}（{parent_ch}）" if parent_ch else coname
                    co_choices.append((lbl, coid))

        if depth == "simple":
            hint = "簡易模式：不需建立章節或概念，直接建立讀書計畫即可。"
        elif depth == "chapter":
            hint = (
                "章節模式：可選填正式分類章節作為讀書範圍（亦可使用教材或手動輸入）。"
                if ch_choices
                else "章節模式：此科目尚無正式章節，仍可直接建立讀書計畫。"
            )
        else:
            hint = (
                "完整模式：可選填正式分類章節與核心概念（全部皆為選填）。"
                if (ch_choices or co_choices)
                else "完整模式：此科目尚無正式章節或概念，仍可直接建立讀書計畫。"
            )

        badge_html = (
            '<div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin:4px 0 6px 0; '
            'padding:6px 10px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; font-size:12px; color:#475569;">'
            f'<span>已匹配正式科目：<strong>{_esc(sname)}</strong></span>'
            f'{format_depth_badge_html(depth)}'
            f'<span>{_esc(hint)}</span>'
            '</div>'
        )
        return {
            "resolved_subject_id": sid,
            "resolved_subject_name": sname,
            "taxonomy_depth": depth,
            "depth_badge_html": badge_html,
            "chapter_choices": ch_choices,
            "show_chapters": (depth in ("chapter", "full") and bool(ch_choices)),
            "concept_choices": co_choices,
            "show_concepts": (depth == "full" and bool(co_choices)),
        }

    def create_plan_from_ui(
        self,
        *,
        scope_value: Optional[str],
        title: str,
        subject: str,
        exam_date: Any,
        selected_chapters: Optional[List[str]],
        selected_exam_ids: Optional[List[str]] = None,
        custom_chapters_text: str,
        daily_minutes: int,
        study_weekdays: Optional[List[int]],
        use_diagnosis: bool,
        calendar_mode: str = CALENDAR_VIEW_MONTH,
        schedule_mode_label: str = SCHED_MODE_DATE_ONLY_LABEL,
        weekly_time_slots: Optional[Any] = None,
        break_minutes: int = 10,
        ai_difficulty_analysis: Optional[Dict[str, Any]] = None,
        user_confirmed_difficulty: Optional[str] = None,
        personal_familiarity: Optional[str] = None,
        taxonomy_chapter_ids: Optional[List[str]] = None,
        taxonomy_concept_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        ws_id = self._parse_ws(scope_value)
        sel_mat_chapters = [str(x).strip() for x in (selected_chapters or []) if str(x).strip()]
        sel_exam_list = [str(x).strip() for x in (selected_exam_ids or []) if str(x).strip()]
        manual_chapters = self.parse_custom_chapters(custom_chapters_text)
        sched_mode = self.parse_schedule_mode(schedule_mode_label)
        tax_opts = self.get_taxonomy_options_for_plan(scope_value, subject)
        resolved_sid = tax_opts.get("resolved_subject_id")
        valid_ch_ids = {v for _, v in tax_opts.get("chapter_choices") or []}
        valid_co_ids = {v for _, v in tax_opts.get("concept_choices") or []}
        sel_tax_ch_ids = [
            str(x).strip()
            for x in (taxonomy_chapter_ids or [])
            if str(x).strip() and str(x).strip() in valid_ch_ids
        ]
        sel_tax_co_ids = [
            str(x).strip()
            for x in (taxonomy_concept_ids or [])
            if str(x).strip() and str(x).strip() in valid_co_ids
        ]

        validated_weekly_slots: Optional[Dict[str, List[Dict[str, str]]]] = None
        if sched_mode == "date_and_time":
            slot_val = self.validate_weekly_schedule_state(weekly_time_slots)
            if not slot_val["valid"]:
                return self.build_plan_view(
                    scope_value=scope_value,
                    calendar_mode=calendar_mode,
                    notice_html=_render_notice_html(
                        "時間設定驗證未通過：" + "；".join(slot_val["errors"]), "warning"
                    ),
                )
            validated_weekly_slots = slot_val["weekly_time_slots"]

        try:
            bundle = self.plan_service.create_plan(
                title=title or None,
                workspace_id=ws_id,
                subject=subject or None,
                subject_id=resolved_sid,
                chapter_ids=sel_tax_ch_ids or None,
                concept_ids=sel_tax_co_ids or None,
                exam_date=exam_date if exam_date not in (None, "") else None,
                selected_material_chapters=sel_mat_chapters,
                selected_exam_ids=sel_exam_list,
                manual_chapters=manual_chapters,
                daily_minutes=int(daily_minutes or 60),
                study_weekdays=study_weekdays or [0, 1, 2, 3, 4, 5, 6],
                schedule_mode=sched_mode,
                weekly_time_slots=validated_weekly_slots if sched_mode == "date_and_time" else None,
                break_minutes=int(break_minutes or 0) if sched_mode == "date_and_time" else 0,
                ai_difficulty_analysis=ai_difficulty_analysis,
                user_confirmed_difficulty=user_confirmed_difficulty or None,
                personal_familiarity=personal_familiarity or None,
                use_diagnosis=bool(use_diagnosis),
            )
            pid = bundle["plan"]["plan_id"]
            p = bundle["plan"]
            mode_txt = SCHEDULE_MODE_LABELS.get(p["schedule_mode"], "只安排日期")
            scope_txt = SCOPE_MODE_LABELS.get(p["scope_mode"], "教材章節規劃")
            msg = (
                f"已建立讀書計畫「{p['title']}」（{scope_txt} · {mode_txt} · 確認難度：{p['user_confirmed_difficulty']}），"
                f"共排定 {len(bundle['tasks'])} 筆任務。"
            )
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=pid,
                calendar_mode=CALENDAR_VIEW_WEEK if sched_mode == "date_and_time" else calendar_mode,
                anchor_date=p["start_date"],
                notice_html=_render_notice_html(msg, "success"),
            )
        except StudyPlanServiceError as exc:
            return self.build_plan_view(
                scope_value=scope_value,
                calendar_mode=calendar_mode,
                notice_html=_render_notice_html(f"建立讀書計畫失敗：{exc}", "warning"),
            )

    def handle_reanalyze_plan_difficulty(
        self, scope_value, plan_id, calendar_mode, anchor_date
    ) -> Dict[str, Any]:
        if not plan_id:
            return self.build_plan_view(
                scope_value=scope_value,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("請先建立或選取讀書計畫。", "warning"),
            )
        try:
            res = self.plan_service.reanalyze_plan_difficulty(plan_id, use_llm=True)
            a = res["analysis"]
            msg = (
                f"AI 重新評估建議難度為「{a['ai_suggested_difficulty']}」（來源：{a['difficulty_source_label']} · "
                f"信心：{a['difficulty_confidence_label']}）。未擅自覆蓋您原本確認的難度，如需變更請點擊「確認套用難度」。"
            )
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(msg, "info"),
            )
        except StudyPlanServiceError as exc:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(str(exc), "warning"),
            )

    def handle_confirm_plan_difficulty(
        self, scope_value, plan_id, confirmed_diff, calendar_mode, anchor_date
    ) -> Dict[str, Any]:
        if not plan_id:
            return self.build_plan_view(
                scope_value=scope_value,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("請先選取讀書計畫。", "warning"),
            )
        try:
            self.plan_service.confirm_plan_difficulty(
                plan_id, confirmed_diff, adopt_pending_meta=True, trigger_replan=False
            )
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(f"已更新並鎖定本計畫科目難度為「{confirmed_diff}」。", "success"),
            )
        except StudyPlanServiceError as exc:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(str(exc), "warning"),
            )

    def handle_complete_task(
        self, scope_value, plan_id, task_id, calendar_mode, anchor_date
    ) -> Dict[str, Any]:
        if not plan_id or not task_id:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("請先選取一筆任務。", "warning"),
            )
        try:
            self.plan_service.complete_task(plan_id, task_id)
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                selected_task_id=task_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("已標記任務完成，完成紀錄已永久保存。", "success"),
            )
        except StudyPlanServiceError as exc:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                selected_task_id=task_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(str(exc), "warning"),
            )

    def handle_delay_task(
        self, scope_value, plan_id, task_id, reason, calendar_mode, anchor_date
    ) -> Dict[str, Any]:
        if not plan_id or not task_id:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("請先選取一筆待延後之任務。", "warning"),
            )
        try:
            self.plan_service.delay_task(plan_id, task_id, reason=reason or "", auto_reschedule=True)
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                selected_task_id=task_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("已延後任務並均衡重排後續計畫（保留所有已完成紀錄與確認難度）。", "info"),
            )
        except StudyPlanServiceError as exc:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                selected_task_id=task_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(str(exc), "warning"),
            )

    def handle_skip_task(
        self, scope_value, plan_id, task_id, reason, calendar_mode, anchor_date
    ) -> Dict[str, Any]:
        if not plan_id or not task_id:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("請先選取一筆任務。", "warning"),
            )
        try:
            self.plan_service.skip_task(plan_id, task_id, reason=reason or "")
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                selected_task_id=task_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("已將該任務標記為跳過。", "info"),
            )
        except StudyPlanServiceError as exc:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                selected_task_id=task_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(str(exc), "warning"),
            )

    def handle_update_task(
        self,
        scope_value,
        plan_id,
        task_id,
        title,
        sched_date,
        est_minutes,
        priority,
        goal,
        calendar_mode,
        anchor_date,
    ) -> Dict[str, Any]:
        if not plan_id or not task_id:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("請先選取一筆任務再修改。", "warning"),
            )
        try:
            self.plan_service.update_task(
                plan_id,
                task_id,
                title=title,
                scheduled_date=sched_date,
                estimated_minutes=int(est_minutes) if est_minutes else None,
                priority=priority,
                learning_goal=goal,
            )
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                selected_task_id=task_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("已儲存任務變更。", "success"),
            )
        except StudyPlanServiceError as exc:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                selected_task_id=task_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(f"修改任務失敗：{exc}", "warning"),
            )

    def handle_dynamic_adjust(
        self, scope_value, plan_id, reason, calendar_mode, anchor_date
    ) -> Dict[str, Any]:
        if not plan_id:
            return self.build_plan_view(
                scope_value=scope_value,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html("請先建立或選取讀書計畫再執行重新規劃。", "warning"),
            )
        try:
            res = self.plan_service.dynamically_adjust_plan(
                plan_id,
                trigger="manual_replan",
                reason=reason or "",
                sync_diagnosis=True,
                sync_practice=True,
            )
            lvl = "success" if res["changed"] else "info"
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(res["summary"], lvl),
            )
        except StudyPlanServiceError as exc:
            return self.build_plan_view(
                scope_value=scope_value,
                selected_plan_id=plan_id,
                calendar_mode=calendar_mode,
                anchor_date=anchor_date,
                notice_html=_render_notice_html(f"動態調整失敗：{exc}", "warning"),
            )

    def apply_weakness_task_handoff(self, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        data = payload if isinstance(payload, dict) else {}
        ws_id = str(data.get("workspace_id") or "").strip() or None
        subj = str(data.get("subject") or "").strip()
        concept = str(data.get("unit_or_concept") or "").strip()
        chapter = str(data.get("chapter") or "").strip()
        wids = list(data.get("related_wrong_ids") or [])
        scope_val = ws_id if ws_id else SCOPE_GLOBAL_VAL

        res = self.plan_service.add_targeted_weakness_task(
            workspace_id=ws_id,
            subject=subj,
            concept=concept,
            chapter=chapter,
            related_wrong_ids=wids,
        )
        pid = res["bundle"]["plan"]["plan_id"]
        tid = res["task"]["task_id"]
        msg = (
            f"已由「學習診斷」新增針對性讀書任務「{res['task']['title']}」於 {res['task']['scheduled_date']}"
            + ("（並自動建立對應讀書計畫）。" if res["created_new_plan"] else "。")
        )
        return self.build_plan_view(
            scope_value=scope_val,
            selected_plan_id=pid,
            selected_task_id=tid,
            notice_html=_render_notice_html(msg, "success"),
        )

    def build_global_calendar_view(
        self,
        *,
        scope_filter: Optional[str] = None,
        calendar_mode: str = CALENDAR_VIEW_MONTH,
        anchor_date: Optional[str] = None,
        today: Optional[str] = None,
    ) -> Dict[str, Any]:
        today_str = format_iso_date(parse_iso_date(today) or parse_iso_date(today_iso()))
        anchor_d = parse_iso_date(anchor_date) or parse_iso_date(today_str)

        choices: List[Tuple[str, str]] = [("全部讀書計畫", "__ALL__")] + self.get_scope_choices()
        valid = {v for _, v in choices}
        eff_filter = scope_filter if scope_filter in valid else "__ALL__"

        if eff_filter == "__ALL__":
            ws_id, global_only = None, False
        elif eff_filter == SCOPE_GLOBAL_VAL:
            ws_id, global_only = None, True
        else:
            ws_id, global_only = eff_filter, False

        plans = self.plan_service.list_plans(workspace_id=ws_id, global_only=global_only)
        today_d = parse_iso_date(today_str)
        milestones: List[str] = []
        for p in plans:
            if p.get("exam_date"):
                ed = parse_iso_date(p["exam_date"])
                diff = (ed - today_d).days if ed else None
                cd_txt = f"倒數 {diff} 天" if (diff is not None and diff > 0) else ("今日" if diff == 0 else "已過")
                milestones.append(
                    f'<li><strong>{_esc(p["exam_date"])}</strong>（{cd_txt}）— {_esc(p["title"])}（完成 {p.get("completed_task_count", 0)}/{p.get("task_count", 0)}）</li>'
                )
        milestone_html = (
            f'<ul style="margin:6px 0 0 18px; font-size:12.5px; color:#334155;">{"".join(milestones)}</ul>'
            if milestones
            else '<div style="font-size:12.5px; color:#64748B;">尚未設定考試日期里程碑，可於「讀書規劃」建立含考試日期的計畫。</div>'
        )

        if calendar_mode == CALENDAR_VIEW_WEEK:
            cal_html = self._render_week_calendar_html(
                self.plan_service.get_week_schedule(
                    format_iso_date(anchor_d), workspace_id=ws_id, global_only=global_only, today=today_str
                )
            )
        else:
            cal_html = self._render_month_calendar_html(
                self.plan_service.get_month_calendar_grid(
                    anchor_d.year, anchor_d.month, workspace_id=ws_id, global_only=global_only, today=today_str
                )
            )

        return {
            "scope_choices": choices,
            "scope_value": eff_filter,
            "anchor_date": format_iso_date(anchor_d),
            "milestone_html": milestone_html,
            "calendar_html": cal_html,
        }


def _shift_anchor(anchor_str: str, mode: str, direction: int) -> str:
    d = parse_iso_date(anchor_str) or parse_iso_date(today_iso())
    if mode == CALENDAR_VIEW_WEEK:
        return format_iso_date(d + timedelta(days=7 * direction))
    m = d.month + direction
    y = d.year
    if m < 1:
        m = 12
        y -= 1
    elif m > 12:
        m = 1
        y += 1
    return format_iso_date(date(y, m, 1))


def _resolve_scoped_plan_ctrl(
    ident: Optional[Dict[str, Any]],
    callback_name: str,
    *,
    page_label: str = "study_plan",
) -> Tuple[Optional[StudyPlanUIController], Optional[Dict[str, Any]]]:
    """依伺服器端 auth_identity_state 建立單次請求專屬的 StudyPlanUIController，絕不退回全域 data/local/。"""
    from src.data.user_storage_context import (
        build_user_practice_stack,
        describe_identity_for_log,
    )
    diag = describe_identity_for_log(ident)
    stack = build_user_practice_stack(ident)
    if stack is None:
        logger.info(
            "[ISOLATION_DIAG] page=%s callback=%s identity_present=%s identity_type=%s "
            "guest_session_valid=%s storage_scope=%s action=deny_global_fallback",
            page_label,
            callback_name,
            diag["identity_present"],
            diag["identity_type"],
            diag["guest_session_valid"],
            diag["storage_scope"],
        )
        return None, None
    scoped = StudyPlanUIController(study_plan_service=stack["study_plan_service"])
    plan_cnt = len(stack["study_plan_service"].list_plans())
    ws_cnt = len(stack["workspace_service"].list_workspaces(include_deleted=False, include_archived=False))
    logger.info(
        "[ISOLATION_DIAG] page=%s callback=%s identity_present=%s identity_type=%s "
        "guest_session_valid=%s storage_scope=%s study_plans_dir=%s counts=(plans=%d,ws=%d)",
        page_label,
        callback_name,
        diag["identity_present"],
        diag["identity_type"],
        diag["guest_session_valid"],
        diag["storage_scope"],
        os.path.basename(stack["paths"]["study_plans_dir"]),
        plan_cnt,
        ws_cnt,
    )
    return scoped, stack


def _build_empty_daily_review_json(review_date: Optional[str] = None) -> str:
    rev_d = parse_iso_date(review_date) or parse_iso_date(today_iso())
    return json.dumps(
        {
            "review_date": format_iso_date(rev_d),
            "plan_title": "",
            "has_existing_review": False,
            "existing_summary": "",
            "overdue_count": 0,
            "items": [],
        },
        ensure_ascii=False,
    )


def _build_empty_plan_view(
    *,
    notice_html: str = "",
    calendar_mode: str = CALENDAR_VIEW_MONTH,
    anchor_date: Optional[str] = None,
) -> Dict[str, Any]:
    today_str = today_iso()
    anchor_d = parse_iso_date(anchor_date) or parse_iso_date(today_str)
    anchor_str = format_iso_date(anchor_d)
    empty_cal = '<div style="padding:20px; text-align:center; color:#94A3B8; font-size:13px;">目前尚未建立任何讀書計畫與排程任務。</div>'
    return {
        "scope_choices": [("全域個人讀書計畫", SCOPE_GLOBAL_VAL)],
        "scope_value": SCOPE_GLOBAL_VAL,
        "chapter_choices": [],
        "exam_choices": [],
        "plan_choices": [],
        "selected_plan_id": None,
        "bundle": None,
        "overview": None,
        "notice_html": notice_html,
        "overview_html": StudyPlanUIController._render_overview_html(None),
        "current_plan_difficulty": "普通",
        "has_plan": False,
        "calendar_mode": calendar_mode,
        "anchor_date": anchor_str,
        "calendar_html": empty_cal,
        "task_choices": [],
        "selected_task_id": None,
        "task_detail_html": StudyPlanUIController._render_task_detail_html(None, today_str),
        "edit_title": "",
        "edit_date": None,
        "edit_minutes": 30,
        "edit_priority": "medium",
        "edit_goal": "",
        "has_task": False,
        "can_complete_or_delay": False,
        "history_html": StudyPlanUIController._render_adjustment_history_html([]),
        "daily_review_date": today_str,
        "daily_review_json": _build_empty_daily_review_json(today_str),
        "daily_review_history_html": render_daily_review_history_html([]),
    }


def _build_empty_calendar_view(
    *,
    calendar_mode: str = CALENDAR_VIEW_MONTH,
    anchor_date: Optional[str] = None,
) -> Dict[str, Any]:
    today_str = today_iso()
    anchor_d = parse_iso_date(anchor_date) or parse_iso_date(today_str)
    return {
        "scope_choices": [("全部讀書計畫", "__ALL__"), ("全域個人讀書計畫", SCOPE_GLOBAL_VAL)],
        "scope_value": "__ALL__",
        "anchor_date": format_iso_date(anchor_d),
        "milestone_html": '<div style="font-size:12.5px; color:#64748B;">尚未設定考試日期里程碑，可於「讀書規劃」建立含考試日期的計畫。</div>',
        "calendar_html": '<div style="padding:20px; text-align:center; color:#94A3B8; font-size:13px;">目前行事曆尚無任何個人行程或讀書任務。</div>',
    }


def render_study_plan_page(
    *,
    app_blocks: Optional[gr.Blocks] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_enter_token: Optional[gr.State] = None,
    page_name: str = "讀書規劃",
    controller: Optional[StudyPlanUIController] = None,
    study_plan_scope_state: Optional[gr.State] = None,
    study_plan_weakness_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
    guest_data_saved_token: Optional[gr.State] = None,
):
    """渲染 StudyFlow「讀書規劃」完整頁面（Step 4.1 全面升級）"""
    ctrl = controller if controller is not None else StudyPlanUIController()
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)
    local_saved_tok = guest_data_saved_token if guest_data_saved_token is not None else gr.State(value=0)
    # 建構期不讀取全域 data/local/study_plans/，改由 page_enter_token 依當前身分載入
    init_v = _build_empty_plan_view()

    with gr.Column(visible=False) as page_container:
        anchor_state = gr.State(value=init_v["anchor_date"])
        ai_diff_preview_state = gr.State(value=None)
        daily_preview_state = gr.State(value=None)

        gr.HTML("""
        <div class="sf-card" style="margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:4px;">
                <h2 style="font-size:20px; font-weight:700; margin:0; color:#0F172A;">個人化讀書規劃與動態排程</h2>
                <span class="sf-badge badge-primary" style="font-size:12px;">AI 難度評估 · 雙模式排程 · 動態調整</span>
            </div>
            <p style="margin:0; font-size:13px; color:#64748B;">
                無須先上傳教材也能建立讀書計畫；由 AI 先行評估科目難度供您確認或修改，支援「只安排日期」與「具體起訖時段」雙模式，並隨進度與弱點動態調整。
            </p>
        </div>
        """)

        # 範圍與計畫選擇列
        with gr.Group(elem_classes=["sf-card"]):
            with gr.Row():
                scope_dd = gr.Dropdown(
                    label="選擇課程工作區或全域範圍（不同課程嚴格隔離）",
                    choices=init_v["scope_choices"],
                    value=init_v["scope_value"],
                    interactive=True,
                    scale=3,
                )
                plan_dd = gr.Dropdown(
                    label="目前進行中的讀書計畫",
                    choices=init_v["plan_choices"],
                    value=init_v["selected_plan_id"],
                    interactive=True,
                    scale=3,
                )
                refresh_btn = gr.Button("重新整理", variant="secondary", scale=1)
            notice_html = gr.HTML(value=init_v["notice_html"])
            overview_html = gr.HTML(value=init_v["overview_html"])

        # Phase B：每日學習回顧與動態重排預覽確認區
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom:6px;">
                <h3 class="sf-card-title">每日學習回顧與動態重新排程</h3>
                <span style="font-size:12px; color:#64748B;">逐項回報今日進度 → 檢視調整前後差異預覽 → 確認後才套用新計畫（完整保留已完成任務與歷史）</span>
            </div>
            """)
            with gr.Row():
                review_date_in = gr.DateTime(
                    label="選擇回顧日期（預設為今日）",
                    value=init_v["daily_review_date"],
                    include_time=False,
                    type="string",
                    interactive=True,
                    scale=2,
                )
                load_review_btn = gr.Button("載入當日任務", variant="secondary", scale=1)
                submit_review_preview_btn = gr.Button(
                    "提交每日回顧並產生排程預覽",
                    variant="primary",
                    interactive=init_v["has_plan"],
                    scale=2,
                )
            daily_review_widget = gr.HTML(
                value=init_v["daily_review_json"],
                html_template=DAILY_REVIEW_WIDGET_HTML_TEMPLATE,
                css_template=DAILY_REVIEW_WIDGET_CSS_TEMPLATE,
                js_on_load=DAILY_REVIEW_WIDGET_JS_ON_LOAD,
                elem_id="sf-daily-review-widget",
            )
            daily_review_notice_html = gr.HTML(value="")

            with gr.Column(visible=False) as daily_review_preview_panel:
                daily_preview_html = gr.HTML(value="")
                with gr.Accordion("修改後再套用（選填：調整每日加時或微調個別任務）", open=False):
                    mod_extra_daily_mins = gr.Slider(
                        label="暫時增加每日可讀書時間（額外分鐘數，0 表示維持原設定）",
                        minimum=0,
                        maximum=120,
                        step=15,
                        value=0,
                    )
                    with gr.Row():
                        mod_task_dd = gr.Dropdown(
                            label="欲微調之預覽任務（選填）",
                            choices=[("不微調個別任務", "")],
                            value="",
                            interactive=True,
                            scale=3,
                        )
                        mod_task_date_in = gr.DateTime(
                            label="修改該任務日期（選填）",
                            value=None,
                            include_time=False,
                            type="string",
                            interactive=True,
                            scale=2,
                        )
                        mod_task_mins_in = gr.Number(
                            label="修改分鐘數（選填）",
                            value=None,
                            precision=0,
                            scale=1,
                        )
                        mod_task_prio_dd = gr.Dropdown(
                            label="修改優先度（選填）",
                            choices=[("維持預覽建議", ""), ("高優先", "high"), ("中優先", "medium"), ("低優先", "low")],
                            value="",
                            scale=1,
                        )
                with gr.Row():
                    accept_preview_btn = gr.Button("接受新計畫", variant="primary", scale=2)
                    modify_apply_preview_btn = gr.Button("修改後再套用", variant="secondary", scale=2)
                    cancel_preview_btn = gr.Button("保留原計畫（取消）", variant="secondary", scale=2)

            with gr.Accordion("每日學習回顧紀錄（可隨時重新查看）", open=False):
                daily_review_history_html = gr.HTML(value=init_v["daily_review_history_html"])

        # 建立新讀書計畫
        with gr.Accordion("建立新讀書計畫（教材與考試日期皆選填）", open=(init_v["selected_plan_id"] is None)):
            with gr.Row():
                new_title_in = gr.Textbox(
                    label="計畫名稱（選填，留空自動命名）",
                    placeholder="例如：統計學期中考衝刺計畫",
                    scale=2,
                )
                new_subject_in = gr.Textbox(
                    label="科目名稱（選填，未選課程時建議填寫）",
                    placeholder="例如：統計學",
                    scale=2,
                )
                new_exam_date_in = gr.DateTime(
                    label="考試或目標日期（點擊開啟日曆；留空採用 14 天彈性週期）",
                    value=None,
                    include_time=False,
                    type="string",
                    interactive=True,
                    scale=2,
                )
                clear_exam_date_btn = gr.Button("清除日期", variant="secondary", scale=1)

            # B2-5：依正式科目分類深度動態顯示可選分類範圍（簡易模式自動隱藏，絕不強迫）
            new_tax_depth_html = gr.HTML(value="")
            new_tax_chapters_cbg = gr.CheckboxGroup(
                label="從正式分類勾選章節（選填；依科目分類深度自動顯示）",
                choices=[],
                value=[],
                visible=False,
            )
            new_tax_concepts_cbg = gr.CheckboxGroup(
                label="從正式分類勾選核心概念（選填；完整模式可用）",
                choices=[],
                value=[],
                visible=False,
            )

            gr.Markdown("##### 準備範圍與參考資料（皆為選填：預設不勾選，僅勾選的教材／考卷會納入本次計畫與難度評估）")
            new_chapters_cbg = gr.CheckboxGroup(
                label="從已上傳教材勾選章節（選填；未勾選則不會納入本次計畫與難度評估）",
                choices=init_v["chapter_choices"],
                value=[],
            )
            new_exams_cbg = gr.CheckboxGroup(
                label="從已上傳考古題勾選參考考卷（選填；預設不勾選，僅勾選的考卷會納入難度評估）",
                choices=init_v["exam_choices"],
                value=[],
            )
            new_custom_chapters = gr.Textbox(
                label="手動輸入考試章節、單元或主題（選填，逗號或換行分隔，例如：第三章、第四章）",
                placeholder="沒有上傳教材也可直接輸入，例如：第三章 隨機變數、第四章 常態分配；全部留空將自動建立「通用讀書安排」",
                lines=2,
            )

            # Step 4.1：AI 初步評估難度 -> 使用者確認／修改 -> 個人熟悉程度（獨立選填）
            gr.Markdown("##### 科目難度評估與個人熟悉程度（兩者分開設定）")
            with gr.Row():
                analyze_diff_btn = gr.Button("先由 AI 初步評估科目難度", variant="secondary", scale=2)
                user_diff_dd = gr.Dropdown(
                    label="確認科目難度（可採用 AI 建議或自行修改）",
                    choices=list(VALID_DIFFICULTIES),
                    value="普通",
                    interactive=True,
                    scale=2,
                )
                familiarity_dd = gr.Dropdown(
                    label="個人熟悉程度（選填，不代表科目本身難度）",
                    choices=list(VALID_FAMILIARITY_LEVELS),
                    value="不確定",
                    interactive=True,
                    scale=2,
                )
            diff_preview_html = gr.HTML(value=render_difficulty_preview_html(None))

            # Step 4.1：排程精細程度（模式 A 日期模式 / 模式 B 具體時間模式）
            gr.Markdown("##### 排程精細程度與可讀書時間")
            with gr.Row():
                sched_mode_radio = gr.Radio(
                    choices=[SCHED_MODE_DATE_ONLY_LABEL, SCHED_MODE_DATE_TIME_LABEL],
                    value=SCHED_MODE_DATE_ONLY_LABEL,
                    label="排程精細程度",
                    scale=3,
                )
                new_use_diag = gr.Checkbox(
                    label="整合學習診斷弱點與未掌握錯題（無資料時不虛構）",
                    value=True,
                    scale=2,
                )

            # 模式 A 面板（預設顯示）
            with gr.Column(visible=True) as date_only_panel:
                new_daily_mins = gr.Slider(
                    label="每日可投入時間（分鐘，系統自動保留 15% 彈性緩衝）",
                    minimum=15,
                    maximum=360,
                    step=15,
                    value=60,
                )
                new_weekdays_cbg = gr.CheckboxGroup(
                    label="每週可讀書日期",
                    choices=WEEKDAY_CHOICES,
                    value=[0, 1, 2, 3, 4, 5, 6],
                )

            # 模式 B 面板（精細時間模式：互動式原生時間選擇器、每週獨立開關、單日不限數量多時段、快速套用到平日）
            with gr.Column(visible=False) as date_time_panel:
                weekly_time_picker = gr.HTML(
                    value=json.dumps(build_default_weekly_schedule_state(), ensure_ascii=False),
                    html_template=WEEKLY_TIME_PICKER_HTML_TEMPLATE,
                    css_template=WEEKLY_TIME_PICKER_CSS_TEMPLATE,
                    js_on_load=WEEKLY_TIME_PICKER_JS_ON_LOAD,
                    elem_id="sf-weekly-time-picker",
                )
                new_break_mins = gr.Slider(
                    label="任務之間休息分鐘數（獨立計算，不計入實際學習時間）",
                    minimum=0,
                    maximum=30,
                    step=5,
                    value=10,
                )

            create_plan_btn = gr.Button("建立個人化讀書計畫", variant="primary")

        # 動態調整與既有計畫難度重新確認區
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom:6px;">
                <h3 class="sf-card-title">動態調整、重新規劃與難度重評</h3>
                <span style="font-size:12px; color:#64748B;">同步最新練習表現、學習診斷弱點、錯題與逾期任務（絕不覆蓋已完成紀錄與已確認難度）</span>
            </div>
            """)
            with gr.Row():
                adjust_reason_in = gr.Textbox(
                    label="調整備註（選填）",
                    placeholder="例如：本週較忙需重排逾期練習、同步最新診斷弱點",
                    scale=4,
                )
                dynamic_adjust_btn = gr.Button("執行滾動式動態重新規劃", variant="primary", scale=2)
            with gr.Row():
                reanalyze_diff_btn = gr.Button(
                    "新增教材／考題後重新 AI 評估難度",
                    variant="secondary",
                    interactive=init_v["has_plan"],
                    scale=2,
                )
                plan_confirm_diff_dd = gr.Dropdown(
                    label="本計畫確認難度（手動決定後才套用）",
                    choices=list(VALID_DIFFICULTIES),
                    value=init_v["current_plan_difficulty"],
                    interactive=init_v["has_plan"],
                    scale=2,
                )
                confirm_diff_btn = gr.Button(
                    "確認套用難度",
                    variant="secondary",
                    interactive=init_v["has_plan"],
                    scale=1,
                )

        # 行事曆檢視（月檢視 / 週檢視）
        with gr.Group(elem_classes=["sf-card"]):
            with gr.Row():
                cal_mode_radio = gr.Radio(
                    choices=[CALENDAR_VIEW_MONTH, CALENDAR_VIEW_WEEK],
                    value=CALENDAR_VIEW_MONTH,
                    label="行事曆檢視模式",
                    scale=2,
                )
                cal_prev_btn = gr.Button("← 上一月／週", variant="secondary", scale=1)
                cal_today_btn = gr.Button("回到今日", variant="secondary", scale=1)
                cal_next_btn = gr.Button("下一月／週 →", variant="secondary", scale=1)
            calendar_html = gr.HTML(value=init_v["calendar_html"])

        # 任務管理區
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML('<h3 class="sf-card-title" style="margin-bottom:8px;">任務管理與編輯</h3>')
            task_dd = gr.Dropdown(
                label="選擇任務檢視目標、排程理由或執行操作",
                choices=init_v["task_choices"],
                value=init_v["selected_task_id"],
                interactive=True,
            )
            task_detail_html = gr.HTML(value=init_v["task_detail_html"])
            with gr.Row():
                complete_task_btn = gr.Button("標記完成", variant="primary", interactive=init_v["can_complete_or_delay"])
                delay_task_btn = gr.Button("延後任務並自動重排", variant="secondary", interactive=init_v["can_complete_or_delay"])
                skip_task_btn = gr.Button("跳過任務", variant="secondary", interactive=init_v["can_complete_or_delay"])
            with gr.Accordion("修改任務內容與時間（展開編輯）", open=False):
                with gr.Row():
                    edit_title_in = gr.Textbox(label="任務名稱", value=init_v["edit_title"], scale=3)
                    edit_date_in = gr.DateTime(
                        label="排定日期（點擊開啟日曆）",
                        value=init_v["edit_date"],
                        include_time=False,
                        type="string",
                        interactive=True,
                        scale=2,
                    )
                    edit_mins_in = gr.Number(label="預估學習時間（分鐘）", value=init_v["edit_minutes"], precision=0, scale=1)
                    edit_prio_dd = gr.Dropdown(
                        label="優先度",
                        choices=[("高優先", "high"), ("中優先", "medium"), ("低優先", "low")],
                        value=init_v["edit_priority"],
                        scale=1,
                    )
                edit_goal_in = gr.Textbox(label="學習目標", value=init_v["edit_goal"], lines=2)
                save_task_btn = gr.Button("儲存任務修改", variant="primary", interactive=init_v["has_task"])

        # 調整歷程區
        with gr.Accordion("原計畫與動態調整歷程紀錄", open=False):
            history_html = gr.HTML(value=init_v["history_html"])

        all_outputs = [
            scope_dd,
            new_chapters_cbg,
            new_exams_cbg,
            plan_dd,
            notice_html,
            overview_html,
            reanalyze_diff_btn,
            plan_confirm_diff_dd,
            confirm_diff_btn,
            anchor_state,
            cal_mode_radio,
            calendar_html,
            task_dd,
            task_detail_html,
            complete_task_btn,
            delay_task_btn,
            skip_task_btn,
            edit_title_in,
            edit_date_in,
            edit_mins_in,
            edit_prio_dd,
            edit_goal_in,
            save_task_btn,
            history_html,
            submit_review_preview_btn,
            daily_review_widget,
            daily_review_history_html,
        ]

        def _pack(v: Dict[str, Any], *, reset_create_sources: bool = False):
            ch_upd = (
                gr.update(choices=v["chapter_choices"], value=[])
                if reset_create_sources
                else gr.update(choices=v["chapter_choices"])
            )
            ex_upd = (
                gr.update(choices=v["exam_choices"], value=[])
                if reset_create_sources
                else gr.update(choices=v["exam_choices"])
            )
            return (
                gr.update(choices=v["scope_choices"], value=v["scope_value"]),
                ch_upd,
                ex_upd,
                gr.update(choices=v["plan_choices"], value=v["selected_plan_id"]),
                v["notice_html"],
                v["overview_html"],
                gr.update(interactive=v["has_plan"]),
                gr.update(value=v["current_plan_difficulty"], interactive=v["has_plan"]),
                gr.update(interactive=v["has_plan"]),
                v["anchor_date"],
                gr.update(value=v["calendar_mode"]),
                v["calendar_html"],
                gr.update(choices=v["task_choices"], value=v["selected_task_id"]),
                v["task_detail_html"],
                gr.update(interactive=v["can_complete_or_delay"]),
                gr.update(interactive=v["can_complete_or_delay"]),
                gr.update(interactive=v["can_complete_or_delay"]),
                gr.update(value=v["edit_title"]),
                gr.update(value=v["edit_date"]),
                gr.update(value=v["edit_minutes"]),
                gr.update(value=v["edit_priority"]),
                gr.update(value=v["edit_goal"]),
                gr.update(interactive=v["has_task"]),
                v["history_html"],
                gr.update(interactive=v["has_plan"]),
                v["daily_review_json"],
                v["daily_review_history_html"],
            )

        # Phase B：每日學習回顧載入、預覽與三項確認操作事件
        def _on_load_daily_review(pid, rdate, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, "_on_load_daily_review")
            if scoped_ctrl is None:
                return (
                    _build_empty_daily_review_json(rdate),
                    None,
                    gr.update(visible=False),
                    "",
                    "",
                )
            with user_storage_scopes(ident):
                payload = scoped_ctrl.build_daily_review_payload_json(pid, review_date=rdate)
            return (
                payload,
                None,
                gr.update(visible=False),
                "",
                "",
            )

        load_review_btn.click(
            fn=_on_load_daily_review,
            inputs=[plan_dd, review_date_in, local_ident_state],
            outputs=[
                daily_review_widget,
                daily_preview_state,
                daily_review_preview_panel,
                daily_preview_html,
                daily_review_notice_html,
            ],
        )

        def _on_submit_daily_preview(pid, widget_json, rdate, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, "_on_submit_daily_preview")
            if scoped_ctrl is None:
                return (
                    None,
                    gr.update(visible=False),
                    "",
                    _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning"),
                    gr.update(choices=[("不微調個別任務", "")], value=""),
                )
            with user_storage_scopes(ident):
                res = scoped_ctrl.handle_preview_daily_review(pid, widget_json, review_date=rdate)
            if not res["ok"]:
                return (
                    None,
                    gr.update(visible=False),
                    "",
                    res["notice_html"],
                    gr.update(choices=[("不微調個別任務", "")], value=""),
                )
            return (
                res["preview"],
                gr.update(visible=True),
                res["preview_html"],
                res["notice_html"],
                gr.update(choices=res["mod_task_choices"], value=""),
            )

        submit_review_preview_btn.click(
            fn=_on_submit_daily_preview,
            inputs=[plan_dd, daily_review_widget, review_date_in, local_ident_state],
            outputs=[
                daily_preview_state,
                daily_review_preview_panel,
                daily_preview_html,
                daily_review_notice_html,
                mod_task_dd,
            ],
        )

        def _on_apply_daily_decision(
            sc, pid, prev_payload, dec, cm, ad, extra_m, mt_id, mt_date, mt_mins, mt_prio, ident
        ):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, f"_on_apply_daily_decision_{dec}")
            if scoped_ctrl is None:
                v_empty = _build_empty_plan_view(
                    notice_html=_render_notice_html("身分尚未初始化，無法套用每日回顧，請重新整理頁面後再試。", "warning"),
                    calendar_mode=cm,
                    anchor_date=ad,
                )
                return (*_pack(v_empty), None, gr.update(visible=False), "", v_empty["notice_html"], gr.update(value=0))
            with user_storage_scopes(ident):
                v = scoped_ctrl.handle_apply_daily_review(
                    scope_value=sc,
                    plan_id=pid,
                    preview_payload=prev_payload,
                    decision=dec,
                    calendar_mode=cm,
                    anchor_date=ad,
                    extra_daily_minutes=extra_m,
                    mod_task_id=mt_id,
                    mod_task_date=mt_date,
                    mod_task_mins=mt_mins,
                    mod_task_prio=mt_prio,
                )
            clear_prev = bool(v.get("clear_preview", True))
            packed = list(_pack(v))
            # 取消保留原計畫時不覆寫使用者剛填好的每日回顧表單，避免前端與狀態不同步
            if dec == "kept_original":
                packed[-2] = gr.skip()
            return (
                *packed,
                None if clear_prev else prev_payload,
                gr.update(visible=(not clear_prev)),
                "" if clear_prev else gr.skip(),
                "" if clear_prev else v["notice_html"],
                gr.update(value=0) if clear_prev else gr.skip(),
            )

        preview_apply_outputs = all_outputs + [
            daily_preview_state,
            daily_review_preview_panel,
            daily_preview_html,
            daily_review_notice_html,
            mod_extra_daily_mins,
        ]

        accept_preview_btn.click(
            fn=lambda sc, pid, prev, cm, ad, ident: _on_apply_daily_decision(
                sc, pid, prev, "accepted", cm, ad, 0, None, None, None, None, ident
            ),
            inputs=[scope_dd, plan_dd, daily_preview_state, cal_mode_radio, anchor_state, local_ident_state],
            outputs=preview_apply_outputs,
        )
        modify_apply_preview_btn.click(
            fn=lambda sc, pid, prev, cm, ad, em, tid, td, tm, tp, ident: _on_apply_daily_decision(
                sc, pid, prev, "modified_and_applied", cm, ad, em, tid, td, tm, tp, ident
            ),
            inputs=[
                scope_dd,
                plan_dd,
                daily_preview_state,
                cal_mode_radio,
                anchor_state,
                mod_extra_daily_mins,
                mod_task_dd,
                mod_task_date_in,
                mod_task_mins_in,
                mod_task_prio_dd,
                local_ident_state,
            ],
            outputs=preview_apply_outputs,
        )
        cancel_preview_btn.click(
            fn=lambda sc, pid, prev, cm, ad, ident: _on_apply_daily_decision(
                sc, pid, prev, "kept_original", cm, ad, 0, None, None, None, None, ident
            ),
            inputs=[scope_dd, plan_dd, daily_preview_state, cal_mode_radio, anchor_state, local_ident_state],
            outputs=preview_apply_outputs,
        )

        # 日期清除與排程模式切換
        clear_exam_date_btn.click(fn=lambda: None, inputs=[], outputs=[new_exam_date_in])

        sched_mode_radio.change(
            fn=lambda lbl: (
                gr.update(visible=(ctrl.parse_schedule_mode(lbl) == "date_only")),
                gr.update(visible=(ctrl.parse_schedule_mode(lbl) == "date_and_time")),
            ),
            inputs=[sched_mode_radio],
            outputs=[date_only_panel, date_time_panel],
        )

        # AI 初步評估難度（嚴格僅使用使用者勾選的教材與考卷，絕不偷撈系統所有資料）
        def _on_analyze_diff(sc, subj, sel_chs, sel_exams, cust_txt, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, "_on_analyze_diff")
            if scoped_ctrl is None:
                return None, gr.update(value="普通"), _render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning")
            with user_storage_scopes(ident):
                res = scoped_ctrl.run_difficulty_preview(
                    scope_value=sc,
                    subject=subj,
                    selected_material_chapters=sel_chs,
                    selected_exam_ids=sel_exams,
                    custom_chapters_text=cust_txt,
                    use_llm=True,
                )
            return res["analysis"], gr.update(value=res["suggested_difficulty"]), res["preview_html"]

        analyze_diff_btn.click(
            fn=_on_analyze_diff,
            inputs=[scope_dd, new_subject_in, new_chapters_cbg, new_exams_cbg, new_custom_chapters, local_ident_state],
            outputs=[ai_diff_preview_state, user_diff_dd, diff_preview_html],
        )

        def _scoped_plan_view(sc, pid, tid, cm, ad, ident, cb_name, *, reset_create_sources=False):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, cb_name)
            if scoped_ctrl is None:
                return _pack(_build_empty_plan_view(calendar_mode=cm, anchor_date=ad), reset_create_sources=reset_create_sources)
            with user_storage_scopes(ident):
                return _pack(
                    scoped_ctrl.build_plan_view(
                        scope_value=sc,
                        selected_plan_id=pid,
                        selected_task_id=tid,
                        calendar_mode=cm,
                        anchor_date=ad,
                    ),
                    reset_create_sources=reset_create_sources,
                )

        scope_dd.input(
            fn=lambda sc, cm, ad, ident: _scoped_plan_view(sc, None, None, cm, ad, ident, "scope_dd.input", reset_create_sources=True),
            inputs=[scope_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        plan_dd.input(
            fn=lambda sc, pid, cm, ad, ident: _scoped_plan_view(sc, pid, None, cm, ad, ident, "plan_dd.input"),
            inputs=[scope_dd, plan_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        refresh_btn.click(
            fn=lambda sc, pid, tid, cm, ad, ident: _scoped_plan_view(sc, pid, tid, cm, ad, ident, "refresh_btn.click"),
            inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )

        def _on_refresh_plan_taxonomy(sc, subj, ident):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, "_on_refresh_plan_taxonomy")
            if scoped_ctrl is None:
                return "", gr.update(choices=[], value=[], visible=False), gr.update(choices=[], value=[], visible=False)
            with user_storage_scopes(ident):
                t = scoped_ctrl.get_taxonomy_options_for_plan(sc, subj)
            return (
                t["depth_badge_html"],
                gr.update(choices=t["chapter_choices"], value=[], visible=t["show_chapters"]),
                gr.update(choices=t["concept_choices"], value=[], visible=t["show_concepts"]),
            )

        new_subject_in.change(
            fn=_on_refresh_plan_taxonomy,
            inputs=[scope_dd, new_subject_in, local_ident_state],
            outputs=[new_tax_depth_html, new_tax_chapters_cbg, new_tax_concepts_cbg],
        )
        scope_dd.input(
            fn=_on_refresh_plan_taxonomy,
            inputs=[scope_dd, new_subject_in, local_ident_state],
            outputs=[new_tax_depth_html, new_tax_chapters_cbg, new_tax_concepts_cbg],
            show_progress="hidden",
        )

        def _on_create_plan(
            sc, t, s, ed, chs, exs, cust, dm, wd, ud, cm, smode_lbl, brk, ai_prev, u_diff, fam, weekly_picker_json, tax_chs, tax_cos, ident, cur_saved_tok
        ):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, "_on_create_plan")
            if scoped_ctrl is None:
                return _pack(
                    _build_empty_plan_view(
                        notice_html=_render_notice_html("身分尚未初始化，無法建立讀書計畫，請重新整理頁面後再試。", "warning"),
                        calendar_mode=cm,
                    )
                ) + (gr.skip(),)
            with user_storage_scopes(ident):
                view = scoped_ctrl.create_plan_from_ui(
                    scope_value=sc,
                    title=t,
                    subject=s,
                    exam_date=ed,
                    selected_chapters=chs,
                    selected_exam_ids=exs,
                    custom_chapters_text=cust,
                    daily_minutes=dm,
                    study_weekdays=wd,
                    use_diagnosis=ud,
                    calendar_mode=cm,
                    schedule_mode_label=smode_lbl,
                    weekly_time_slots=weekly_picker_json,
                    break_minutes=brk,
                    ai_difficulty_analysis=ai_prev,
                    user_confirmed_difficulty=u_diff,
                    personal_familiarity=fam,
                    taxonomy_chapter_ids=tax_chs,
                    taxonomy_concept_ids=tax_cos,
                )
            created_ok = 'data-level="success"' in str(view.get("notice_html") or "")
            tok_upd = ((cur_saved_tok or 0) + 1) if created_ok else gr.skip()
            return _pack(view) + (tok_upd,)

        create_plan_btn.click(
            fn=_on_create_plan,
            inputs=[
                scope_dd,
                new_title_in,
                new_subject_in,
                new_exam_date_in,
                new_chapters_cbg,
                new_exams_cbg,
                new_custom_chapters,
                new_daily_mins,
                new_weekdays_cbg,
                new_use_diag,
                cal_mode_radio,
                sched_mode_radio,
                new_break_mins,
                ai_diff_preview_state,
                user_diff_dd,
                familiarity_dd,
                weekly_time_picker,
                new_tax_chapters_cbg,
                new_tax_concepts_cbg,
                local_ident_state,
                local_saved_tok,
            ],
            outputs=all_outputs + [local_saved_tok],
        )

        def _scoped_mutation(ident, cb_name, fn_body, cm=CALENDAR_VIEW_MONTH, ad=None):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, cb_name)
            if scoped_ctrl is None:
                return _pack(
                    _build_empty_plan_view(
                        notice_html=_render_notice_html("身分尚未初始化，請重新整理頁面後再試。", "warning"),
                        calendar_mode=cm,
                        anchor_date=ad,
                    )
                )
            with user_storage_scopes(ident):
                return _pack(fn_body(scoped_ctrl))

        dynamic_adjust_btn.click(
            fn=lambda sc, pid, r, cm, ad, ident: _scoped_mutation(
                ident, "dynamic_adjust_btn.click", lambda c: c.handle_dynamic_adjust(sc, pid, r, cm, ad), cm, ad
            ),
            inputs=[scope_dd, plan_dd, adjust_reason_in, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        reanalyze_diff_btn.click(
            fn=lambda sc, pid, cm, ad, ident: _scoped_mutation(
                ident, "reanalyze_diff_btn.click", lambda c: c.handle_reanalyze_plan_difficulty(sc, pid, cm, ad), cm, ad
            ),
            inputs=[scope_dd, plan_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        confirm_diff_btn.click(
            fn=lambda sc, pid, d, cm, ad, ident: _scoped_mutation(
                ident, "confirm_diff_btn.click", lambda c: c.handle_confirm_plan_difficulty(sc, pid, d, cm, ad), cm, ad
            ),
            inputs=[scope_dd, plan_dd, plan_confirm_diff_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )

        # 行事曆切換
        cal_mode_radio.input(
            fn=lambda sc, pid, tid, cm, ad, ident: _scoped_plan_view(sc, pid, tid, cm, ad, ident, "cal_mode_radio.input"),
            inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        cal_prev_btn.click(
            fn=lambda sc, pid, tid, cm, ad, ident: _scoped_plan_view(
                sc, pid, tid, cm, _shift_anchor(ad, cm, -1), ident, "cal_prev_btn.click"
            ),
            inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        cal_today_btn.click(
            fn=lambda sc, pid, tid, cm, ident: _scoped_plan_view(
                sc, pid, tid, cm, today_iso(), ident, "cal_today_btn.click"
            ),
            inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, local_ident_state],
            outputs=all_outputs,
        )
        cal_next_btn.click(
            fn=lambda sc, pid, tid, cm, ad, ident: _scoped_plan_view(
                sc, pid, tid, cm, _shift_anchor(ad, cm, 1), ident, "cal_next_btn.click"
            ),
            inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )

        # 任務操作
        task_dd.input(
            fn=lambda sc, pid, tid, cm, ad, ident: _scoped_plan_view(sc, pid, tid, cm, ad, ident, "task_dd.input"),
            inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        complete_task_btn.click(
            fn=lambda sc, pid, tid, cm, ad, ident: _scoped_mutation(
                ident, "complete_task_btn.click", lambda c: c.handle_complete_task(sc, pid, tid, cm, ad), cm, ad
            ),
            inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        delay_task_btn.click(
            fn=lambda sc, pid, tid, r, cm, ad, ident: _scoped_mutation(
                ident, "delay_task_btn.click", lambda c: c.handle_delay_task(sc, pid, tid, r, cm, ad), cm, ad
            ),
            inputs=[scope_dd, plan_dd, task_dd, adjust_reason_in, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        skip_task_btn.click(
            fn=lambda sc, pid, tid, r, cm, ad, ident: _scoped_mutation(
                ident, "skip_task_btn.click", lambda c: c.handle_skip_task(sc, pid, tid, r, cm, ad), cm, ad
            ),
            inputs=[scope_dd, plan_dd, task_dd, adjust_reason_in, cal_mode_radio, anchor_state, local_ident_state],
            outputs=all_outputs,
        )
        save_task_btn.click(
            fn=lambda sc, pid, tid, t, d, m, pr, g, cm, ad, ident: _scoped_mutation(
                ident, "save_task_btn.click", lambda c: c.handle_update_task(sc, pid, tid, t, d, m, pr, g, cm, ad), cm, ad
            ),
            inputs=[
                scope_dd,
                plan_dd,
                task_dd,
                edit_title_in,
                edit_date_in,
                edit_mins_in,
                edit_prio_dd,
                edit_goal_in,
                cal_mode_radio,
                anchor_state,
                local_ident_state,
            ],
            outputs=all_outputs,
        )

        # 跨頁進入自動刷新與接收課程／弱點任務帶入（由 app.py 單一路由分派器透過 page_enter_token 觸發）
        if page_enter_token is not None:
            extra_states: List[gr.State] = []
            if study_plan_scope_state is not None:
                extra_states.append(study_plan_scope_state)
            if study_plan_weakness_state is not None:
                extra_states.append(study_plan_weakness_state)

            if extra_states:
                def _on_page_enter_full_with_ident(cur_sc, cur_pid, cur_tid, cm, ad, *rest):
                    from src.data.user_storage_context import user_storage_scopes
                    ident = rest[-1]
                    states = rest[:-1]
                    scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, "_on_page_enter_full_with_ident")
                    if scoped_ctrl is None:
                        return (*_pack(_build_empty_plan_view(calendar_mode=cm, anchor_date=ad), reset_create_sources=True), *(None for _ in extra_states))
                    ws_target = states[0] if study_plan_scope_state is not None else None
                    weak_payload = (
                        states[1]
                        if (study_plan_scope_state is not None and study_plan_weakness_state is not None)
                        else (states[0] if study_plan_weakness_state is not None else None)
                    )
                    with user_storage_scopes(ident):
                        if isinstance(weak_payload, dict) and weak_payload:
                            v = scoped_ctrl.apply_weakness_task_handoff(weak_payload)
                            return (*_pack(v), *(None for _ in extra_states))
                        if ws_target:
                            v = scoped_ctrl.build_plan_view(scope_value=ws_target, calendar_mode=cm, anchor_date=ad)
                            return (*_pack(v, reset_create_sources=True), *(None for _ in extra_states))
                        v = scoped_ctrl.build_plan_view(
                            scope_value=cur_sc, selected_plan_id=cur_pid, selected_task_id=cur_tid, calendar_mode=cm, anchor_date=ad
                        )
                        return (*_pack(v), *(None for _ in extra_states))

                page_enter_token.change(
                    fn=_on_page_enter_full_with_ident,
                    inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state] + extra_states + [local_ident_state],
                    outputs=all_outputs + extra_states,
                    show_progress="hidden",
                )
            else:
                def _on_page_enter_plain(cur_sc, cur_pid, cur_tid, cm, ad, ident):
                    return _scoped_plan_view(cur_sc, cur_pid, cur_tid, cm, ad, ident, "_on_page_enter_plain")

                page_enter_token.change(
                    fn=_on_page_enter_plain,
                    inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state, local_ident_state],
                    outputs=all_outputs,
                    show_progress="hidden",
                )

        if app_blocks is not None and page_enter_token is None:
            app_blocks.load(
                fn=lambda sc, pid, tid, cm, ad, ident: _scoped_plan_view(
                    sc, pid, tid, cm, ad, ident, "app_blocks.load", reset_create_sources=True
                ),
                inputs=[scope_dd, plan_dd, task_dd, cal_mode_radio, anchor_state, local_ident_state],
                outputs=all_outputs,
                show_progress="hidden",
            )

    return page_container


def render_calendar_page(
    *,
    app_blocks: Optional[gr.Blocks] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_enter_token: Optional[gr.State] = None,
    page_name: str = "行事曆",
    controller: Optional[StudyPlanUIController] = None,
    auth_identity_state: Optional[gr.State] = None,
):
    """渲染 StudyFlow「行事曆」全站跨課程排程與考試倒數檢視頁"""
    # 建構期不讀取全域行事曆與讀書計畫資料，改由 page_enter_token 依當前身分載入
    init_v = _build_empty_calendar_view()

    with gr.Column(visible=False) as page_container:
        cal_anchor_state = gr.State(value=init_v["anchor_date"])
        local_cal_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)

        gr.HTML("""
        <div class="sf-card" style="margin-bottom:14px;">
            <h2 style="font-size:20px; font-weight:700; margin:0 0 4px 0; color:#0F172A;">學習行事曆與考試里程碑</h2>
            <p style="margin:0; font-size:13px; color:#64748B;">
                同步顯示所有進行中讀書計畫的每日任務、精細時段與考試日期倒數；可切換月檢視／週檢視並依課程篩選。
            </p>
        </div>
        """)

        with gr.Group(elem_classes=["sf-card"]):
            with gr.Row():
                cal_scope_dd = gr.Dropdown(
                    label="篩選範圍",
                    choices=init_v["scope_choices"],
                    value=init_v["scope_value"],
                    interactive=True,
                    scale=3,
                )
                cal_mode_dd = gr.Radio(
                    choices=[CALENDAR_VIEW_MONTH, CALENDAR_VIEW_WEEK],
                    value=CALENDAR_VIEW_MONTH,
                    label="檢視模式",
                    scale=2,
                )
                go_plan_btn = gr.Button("前往「讀書規劃」管理計畫", variant="primary", scale=2)
            with gr.Row():
                prev_b = gr.Button("← 上一月／週", variant="secondary")
                today_b = gr.Button("回到今日", variant="secondary")
                next_b = gr.Button("下一月／週 →", variant="secondary")

            gr.HTML('<div style="font-size:13px; font-weight:700; color:#0F172A; margin:8px 0 4px 0;">考試里程碑倒數</div>')
            milestone_html = gr.HTML(value=init_v["milestone_html"])
            cal_html = gr.HTML(value=init_v["calendar_html"])

        outs = [cal_scope_dd, cal_anchor_state, milestone_html, cal_html]

        def _pack_cal(v: Dict[str, Any]):
            return (
                gr.update(choices=v["scope_choices"], value=v["scope_value"]),
                v["anchor_date"],
                v["milestone_html"],
                v["calendar_html"],
            )

        def _scoped_cal_view(sc, m, ad, ident, cb_name):
            from src.data.user_storage_context import user_storage_scopes
            scoped_ctrl, _ = _resolve_scoped_plan_ctrl(ident, cb_name, page_label="calendar")
            if scoped_ctrl is None:
                return _pack_cal(_build_empty_calendar_view(calendar_mode=m, anchor_date=ad))
            with user_storage_scopes(ident):
                return _pack_cal(
                    scoped_ctrl.build_global_calendar_view(scope_filter=sc, calendar_mode=m, anchor_date=ad)
                )

        cal_scope_dd.input(
            fn=lambda sc, m, ad, ident: _scoped_cal_view(sc, m, ad, ident, "cal_scope_dd.input"),
            inputs=[cal_scope_dd, cal_mode_dd, cal_anchor_state, local_cal_ident_state],
            outputs=outs,
        )
        cal_mode_dd.change(
            fn=lambda sc, m, ad, ident: _scoped_cal_view(sc, m, ad, ident, "cal_mode_dd.change"),
            inputs=[cal_scope_dd, cal_mode_dd, cal_anchor_state, local_cal_ident_state],
            outputs=outs,
        )
        prev_b.click(
            fn=lambda sc, m, ad, ident: _scoped_cal_view(sc, m, _shift_anchor(ad, m, -1), ident, "prev_b.click"),
            inputs=[cal_scope_dd, cal_mode_dd, cal_anchor_state, local_cal_ident_state],
            outputs=outs,
        )
        today_b.click(
            fn=lambda sc, m, ident: _scoped_cal_view(sc, m, today_iso(), ident, "today_b.click"),
            inputs=[cal_scope_dd, cal_mode_dd, local_cal_ident_state],
            outputs=outs,
        )
        next_b.click(
            fn=lambda sc, m, ad, ident: _scoped_cal_view(sc, m, _shift_anchor(ad, m, 1), ident, "next_b.click"),
            inputs=[cal_scope_dd, cal_mode_dd, cal_anchor_state, local_cal_ident_state],
            outputs=outs,
        )

        if nav_radio is not None:
            go_plan_btn.click(fn=lambda: gr.update(value="讀書規劃"), outputs=[nav_radio])

        if page_enter_token is not None:
            def _on_cal_enter(sc, m, ad, ident):
                return _scoped_cal_view(sc, m, ad, ident, "_on_cal_enter")

            page_enter_token.change(
                fn=_on_cal_enter,
                inputs=[cal_scope_dd, cal_mode_dd, cal_anchor_state, local_cal_ident_state],
                outputs=outs,
                show_progress="hidden",
            )

        if app_blocks is not None and page_enter_token is None:
            app_blocks.load(
                fn=lambda sc, m, ad, ident: _scoped_cal_view(sc, m, ad, ident, "calendar_app_blocks.load"),
                inputs=[cal_scope_dd, cal_mode_dd, cal_anchor_state, local_cal_ident_state],
                outputs=outs,
                show_progress="hidden",
            )

    return page_container
