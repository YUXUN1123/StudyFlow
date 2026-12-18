# src/data/study_plan_models.py
"""StudyFlow — 個人化讀書規劃與行事曆資料模型與驗證規則（Phase A Step 4 + Step 4.1）

核心原則：
1. 嚴格白名單欄位與型別檢查，禁止寫入任何 API Key / Token 等敏感欄位。
2. 完整區分「計畫主設定（plan）」、「任務清單（tasks）」與「動態調整歷程（adjustment_history）」。
3. 歷史已完成任務與調整歷程不可被重新排程覆蓋或刪除。
4. 支援嚴格 Workspace 隔離（workspace_id=None 為全域計畫）。
5. Step 4.1 完整向後相容擴充：
   - 科目難度（ai_suggested_difficulty / user_confirmed_difficulty / difficulty_source / difficulty_confidence）
     與個人熟悉程度（personal_familiarity）嚴格分離。
   - 支援三種範圍模式：materials / manual_scope / general_study。
   - 支援兩種排程精細程度：date_only（舊資料預設）與 date_and_time（支援單日多時段與獨立休息時間）。
   - 每筆任務保留排程理由（schedule_reasons）及重要性／緊迫性分數。
"""

import copy
import json
import math
import re
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


STUDY_PLAN_SCHEMA_VERSION = 2

VALID_PLAN_STATUSES: Tuple[str, ...] = ("active", "completed", "archived", "deleted")
VALID_TASK_STATUSES: Tuple[str, ...] = ("pending", "completed", "delayed", "skipped")
VALID_TASK_PRIORITIES: Tuple[str, ...] = ("high", "medium", "low")

VALID_DAILY_REVIEW_STATUSES: Tuple[str, ...] = (
    "completed",
    "partially_completed",
    "not_started",
    "needs_relearning",
)
DAILY_REVIEW_STATUS_LABELS: Dict[str, str] = {
    "completed": "已完成",
    "partially_completed": "部分完成",
    "not_started": "尚未開始",
    "needs_relearning": "需要重新學習",
}

VALID_TIME_PRESSURE_MODES: Tuple[str, ...] = ("sufficient", "tight", "insufficient")
TIME_PRESSURE_LABELS: Dict[str, str] = {
    "sufficient": "時間充足",
    "tight": "時間緊張",
    "insufficient": "考前時間不足",
}

VALID_REVIEW_DECISIONS: Tuple[str, ...] = (
    "none",
    "accepted",
    "modified_and_applied",
    "kept_original",
)

VALID_DIFFICULTIES: Tuple[str, ...] = ("簡單", "普通", "困難", "非常困難")
VALID_FAMILIARITY_LEVELS: Tuple[str, ...] = (
    "非常熟悉",
    "有基本概念",
    "只懂一部分",
    "幾乎沒學過",
    "不確定",
)
VALID_DIFFICULTY_SOURCES: Tuple[str, ...] = (
    "materials_and_exams",
    "materials_only",
    "exams_only",
    "manual_scope_only",
    "subject_knowledge_only",
    "unknown",
)
DIFFICULTY_SOURCE_LABELS: Dict[str, str] = {
    "materials_and_exams": "教材＋考古題",
    "materials_only": "已上傳教材內容",
    "exams_only": "已上傳考古題",
    "manual_scope_only": "手動輸入考試範圍＋一般學科知識",
    "subject_knowledge_only": "一般學科知識（僅科目名稱）",
    "unknown": "尚未分析",
}
VALID_DIFFICULTY_CONFIDENCES: Tuple[str, ...] = ("high", "medium", "low")
DIFFICULTY_CONFIDENCE_LABELS: Dict[str, str] = {
    "high": "高",
    "medium": "中",
    "low": "低",
}

VALID_SCHEDULE_MODES: Tuple[str, ...] = ("date_only", "date_and_time")
SCHEDULE_MODE_LABELS: Dict[str, str] = {
    "date_only": "只安排日期",
    "date_and_time": "安排日期與具體時間",
}

VALID_SCOPE_MODES: Tuple[str, ...] = ("materials", "manual_scope", "general_study")
SCOPE_MODE_LABELS: Dict[str, str] = {
    "materials": "教材章節規劃",
    "manual_scope": "手動考試範圍規劃",
    "general_study": "通用讀書安排",
}

VALID_URGENCY_LEVELS: Tuple[str, ...] = ("low", "moderate", "high", "critical")
URGENCY_LABELS: Dict[str, str] = {
    "low": "時間充裕",
    "moderate": "節奏適中",
    "high": "考期緊迫",
    "critical": "極度緊迫（時間不足）",
}

VALID_TASK_TYPES: Tuple[str, ...] = (
    "material_reading",
    "key_summary",
    "concept_review",
    "personalized_practice",
    "mistake_review",
    "exam_sprint_review",
)

TASK_TYPE_LABELS: Dict[str, str] = {
    "material_reading": "教材閱讀",
    "key_summary": "重點整理",
    "concept_review": "概念複習",
    "personalized_practice": "個人化練習",
    "mistake_review": "錯題複習",
    "exam_sprint_review": "考前總複習",
}

TASK_STATUS_LABELS: Dict[str, str] = {
    "pending": "待完成",
    "completed": "已完成",
    "delayed": "已延遲",
    "skipped": "已跳過",
}

PRIORITY_LABELS: Dict[str, str] = {
    "high": "高優先",
    "medium": "中優先",
    "low": "低優先",
}

WEEKDAY_LABELS: Dict[int, str] = {
    0: "週一",
    1: "週二",
    2: "週三",
    3: "週四",
    4: "週五",
    5: "週六",
    6: "週日",
}

DEFAULT_WEEKLY_TIME_SLOTS: Dict[str, List[Dict[str, str]]] = {
    "0": [{"start": "19:00", "end": "21:00"}],
    "1": [{"start": "19:00", "end": "21:00"}],
    "2": [{"start": "19:00", "end": "21:00"}],
    "3": [{"start": "19:00", "end": "21:00"}],
    "4": [{"start": "19:00", "end": "21:00"}],
    "5": [{"start": "09:00", "end": "11:30"}],
    "6": [{"start": "14:00", "end": "16:30"}],
}

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HHMM_RE = re.compile(r"^([01]?\d|2[0-4]):([0-5]\d)$")
_FORBIDDEN_KEY_TOKENS = (
    "api_key",
    "apikey",
    "personal_key",
    "personalkey",
    "authorization",
    "access_token",
    "accesstoken",
    "refresh_token",
    "refreshtoken",
    "secret_key",
    "secretkey",
    "bearer",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def new_uuid() -> str:
    return str(uuid.uuid4())


def today_iso() -> str:
    return date.today().strftime("%Y-%m-%d")


def parse_iso_date(raw: Any) -> Optional[date]:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        try:
            if math.isfinite(float(raw)):
                return datetime.fromtimestamp(float(raw)).date()
        except (ValueError, OSError, OverflowError):
            return None
    s = str(raw or "").strip()
    if not s:
        return None
    # 容錯 Gradio DateTime 可能附帶時間部分（如 '2026-12-28 00:00:00' 或 '2026-12-28T00:00:00'）
    head = s[:10]
    if not _ISO_DATE_RE.match(head):
        return None
    if len(s) > 10 and s[10] not in (" ", "T"):
        return None
    try:
        return datetime.strptime(head, "%Y-%m-%d").date()
    except ValueError:
        return None


def format_iso_date(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def parse_hhmm(raw: Any) -> Optional[int]:
    """將 'HH:MM' 轉為自 00:00 起算的總分鐘數（0..1440）；無效回傳 None"""
    s = str(raw or "").strip()
    m = _HHMM_RE.match(s)
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2))
    if hh == 24 and mm > 0:
        return None
    return hh * 60 + mm


def format_hhmm(total_minutes: int) -> str:
    clamped = max(0, min(24 * 60, int(total_minutes)))
    hh = clamped // 60
    mm = clamped % 60
    return f"{hh:02d}:{mm:02d}"


def parse_time_range_string(text: str) -> List[Dict[str, str]]:
    """解析單日單一或多個時段字串（如 '09:00-11:00, 19:00-21:00'）為合法時段清單"""
    raw = str(text or "").strip()
    if not raw:
        return []
    slots: List[Tuple[int, int]] = []
    for part in re.split(r"[,，;；\n]+", raw):
        seg = part.strip()
        if not seg:
            continue
        m = re.match(r"^([01]?\d|2[0-4]):([0-5]\d)\s*[-–~～至到]\s*([01]?\d|2[0-4]):([0-5]\d)$", seg)
        if not m:
            continue
        s_min = parse_hhmm(f"{m.group(1)}:{m.group(2)}")
        e_min = parse_hhmm(f"{m.group(3)}:{m.group(4)}")
        if s_min is not None and e_min is not None and e_min > s_min:
            slots.append((s_min, e_min))
    return _merge_sorted_slots(slots)


def _merge_sorted_slots(raw_pairs: List[Tuple[int, int]]) -> List[Dict[str, str]]:
    if not raw_pairs:
        return []
    ordered = sorted(raw_pairs, key=lambda x: (x[0], x[1]))
    merged: List[Tuple[int, int]] = []
    for s, e in ordered:
        if e <= s:
            continue
        if merged and s < merged[-1][1]:
            # 合併重疊輸入時段以確保無重疊
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [{"start": format_hhmm(s), "end": format_hhmm(e)} for s, e in merged]


def normalize_weekly_time_slots(raw: Any) -> Dict[str, List[Dict[str, str]]]:
    """正規化每週可讀書時段（支援單日多個時段，key 為 '0'..'6'，自動去除無效與重疊）"""
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, List[Dict[str, str]]] = {}
    for k, v in raw.items():
        ks = str(k).strip()
        if ks not in ("0", "1", "2", "3", "4", "5", "6"):
            continue
        pairs: List[Tuple[int, int]] = []
        if isinstance(v, str):
            parsed = parse_time_range_string(v)
            for sl in parsed:
                sm, em = parse_hhmm(sl["start"]), parse_hhmm(sl["end"])
                if sm is not None and em is not None and em > sm:
                    pairs.append((sm, em))
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    sm = parse_hhmm(item.get("start"))
                    em = parse_hhmm(item.get("end"))
                    if sm is not None and em is not None and em > sm:
                        pairs.append((sm, em))
                elif isinstance(item, str):
                    for sl in parse_time_range_string(item):
                        sm, em = parse_hhmm(sl["start"]), parse_hhmm(sl["end"])
                        if sm is not None and em is not None and em > sm:
                            pairs.append((sm, em))
        merged = _merge_sorted_slots(pairs)
        if merged:
            out[ks] = merged
    return out


def validate_weekly_time_slots_detailed(raw: Any) -> Dict[str, Any]:
    """嚴格驗證每週各日讀書時段設定（Step 4.2）：

    同時接受：
    1. UI 結構化格式：{"0": {"enabled": true, "slots": [{"start": "09:00", "end": "11:00"}]}, ...}
    2. 後端標準格式：{"0": [{"start": "09:00", "end": "11:00"}], ...}
    3. 上述任一格式之 JSON 字串。

    嚴格驗證規則（絕不靜默合併重疊時段或吞掉無效時段）：
    - 結束時間必須嚴格晚於開始時間（end > start）。
    - 同一天多個時段不可重疊（允許不同日期相同時段，亦允許緊鄰不重疊如 09:00-11:00 與 11:00-13:00）。
    - 不完整或格式無效的時段一律拒絕。
    - 關閉的日期直接排除，不納入 weekly_time_slots（排程不得排到該日）。
    - 錯誤訊息必須清楚指出「星期幾」與「第幾個時段」。
    """
    data = raw
    if isinstance(data, str):
        s = data.strip()
        if not s:
            return {
                "valid": False,
                "errors": ["尚未設定每週可讀書時段，請至少開啟一天並選擇有效時段。"],
                "weekly_time_slots": {},
            }
        try:
            data = json.loads(s)
        except Exception:
            return {
                "valid": False,
                "errors": ["每週讀書時段資料格式無效，請重新設定時段。"],
                "weekly_time_slots": {},
            }

    if not isinstance(data, dict):
        return {
            "valid": False,
            "errors": ["每週讀書時段設定必須為有效的星期對照表。"],
            "weekly_time_slots": {},
        }

    errors: List[str] = []
    weekly_out: Dict[str, List[Dict[str, str]]] = {}

    for wd in range(7):
        ks = str(wd)
        if ks not in data and wd not in data:
            continue
        day_val = data[ks] if ks in data else data[wd]
        day_lbl = WEEKDAY_LABELS[wd]

        if isinstance(day_val, dict):
            enabled = bool(day_val.get("enabled", True))
            if not enabled:
                continue
            raw_slots = day_val.get("slots")
            if not isinstance(raw_slots, list) or len(raw_slots) == 0:
                errors.append(f"{day_lbl}已開啟可讀書，但尚未設定任何時段（請新增時段或關閉該日）。")
                continue
        elif isinstance(day_val, list):
            raw_slots = day_val
            if len(raw_slots) == 0:
                continue
        elif isinstance(day_val, str):
            seg_raw = day_val.strip()
            if not seg_raw:
                continue
            raw_slots = []
            for part in re.split(r"[,，;；\n]+", seg_raw):
                p = part.strip()
                if not p:
                    continue
                m = re.match(r"^([01]?\d|2[0-4]:[0-5]\d|[^-–~～至到]+)\s*[-–~～至到]\s*(.+)$", p)
                if m:
                    raw_slots.append({"start": m.group(1).strip(), "end": m.group(2).strip()})
                else:
                    raw_slots.append({"start": p, "end": ""})
        else:
            errors.append(f"{day_lbl}的時段設定格式無效。")
            continue

        valid_entries: List[Tuple[int, int, int]] = []
        for idx, item in enumerate(raw_slots, start=1):
            if not isinstance(item, dict):
                errors.append(f"{day_lbl}第 {idx} 個時段格式無效，請重新選擇開始與結束時間。")
                continue
            s_raw = str(item.get("start") or "").strip()
            e_raw = str(item.get("end") or "").strip()
            if not s_raw or not e_raw:
                errors.append(f"{day_lbl}第 {idx} 個時段不完整，請同時選擇開始時間與結束時間。")
                continue
            sm = parse_hhmm(s_raw)
            em = parse_hhmm(e_raw)
            if sm is None or em is None:
                errors.append(f"{day_lbl}第 {idx} 個時段（{s_raw}–{e_raw}）時間格式無效，請重新選擇。")
                continue
            if em <= sm:
                errors.append(
                    f"{day_lbl}第 {idx} 個時段（{format_hhmm(sm)}–{format_hhmm(em)}）：結束時間必須晚於開始時間。"
                )
                continue
            valid_entries.append((sm, em, idx))

        # 檢查同一天內是否有重疊時段
        ordered = sorted(valid_entries, key=lambda x: (x[0], x[1], x[2]))
        day_has_overlap = False
        for i in range(1, len(ordered)):
            prev_s, prev_e, prev_idx = ordered[i - 1]
            cur_s, cur_e, cur_idx = ordered[i]
            if cur_s < prev_e:
                day_has_overlap = True
                errors.append(
                    f"{day_lbl}第 {prev_idx} 個時段（{format_hhmm(prev_s)}–{format_hhmm(prev_e)}）"
                    f"與第 {cur_idx} 個時段（{format_hhmm(cur_s)}–{format_hhmm(cur_e)}）重疊，同一天的時段不可重疊。"
                )

        if ordered and not day_has_overlap:
            weekly_out[ks] = [{"start": format_hhmm(s), "end": format_hhmm(e)} for s, e, _ in ordered]

    if not errors and not weekly_out:
        errors.append("請至少開啟每週一天並設定至少一組有效的開始與結束時間。")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "weekly_time_slots": weekly_out if len(errors) == 0 else {},
    }


def is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def find_forbidden_keys(obj: Any, prefix: str = "") -> List[str]:
    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            path = f"{prefix}.{k}" if prefix else str(k)
            if any(tok in kl for tok in _FORBIDDEN_KEY_TOKENS):
                hits.append(path)
            hits.extend(find_forbidden_keys(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_forbidden_keys(item, f"{prefix}[{idx}]"))
    return hits


def _clean_str(val: Any, max_len: int = 300) -> str:
    return str(val or "").strip()[:max_len]


def _clean_str_list(raw: Any, max_items: int = 50, max_len: int = 160) -> List[str]:
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    seen = set()
    for item in raw:
        s = _clean_str(item, max_len=max_len)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def normalize_study_weekdays(raw: Any) -> List[int]:
    if not isinstance(raw, list) or not raw:
        return [0, 1, 2, 3, 4, 5, 6]
    cleaned: List[int] = []
    seen = set()
    for item in raw:
        if isinstance(item, bool):
            continue
        if isinstance(item, int) and 0 <= item <= 6 and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return sorted(cleaned) if cleaned else [0, 1, 2, 3, 4, 5, 6]


def build_study_plan_meta(raw: Dict[str, Any]) -> Dict[str, Any]:
    now = utc_now_iso()
    plan_id = _clean_str(raw.get("plan_id"), 80) or new_uuid()
    ws_raw = raw.get("workspace_id")
    ws_id = _clean_str(ws_raw, 80) or None if ws_raw is not None else None

    start_d = parse_iso_date(raw.get("start_date"))
    start_str = format_iso_date(start_d) if start_d else today_iso()

    exam_d = parse_iso_date(raw.get("exam_date"))
    exam_str = format_iso_date(exam_d) if exam_d else None

    target_d = parse_iso_date(raw.get("target_end_date"))
    target_str = format_iso_date(target_d) if target_d else exam_str

    daily_raw = raw.get("daily_minutes", 60)
    daily_minutes = int(daily_raw) if is_finite_number(daily_raw) else 60
    daily_minutes = max(15, min(480, daily_minutes))

    buf_raw = raw.get("buffer_ratio", 0.15)
    buffer_ratio = float(buf_raw) if is_finite_number(buf_raw) else 0.15
    buffer_ratio = round(max(0.0, min(0.4, buffer_ratio)), 2)

    ver_raw = raw.get("version", 1)
    version = int(ver_raw) if (isinstance(ver_raw, int) and not isinstance(ver_raw, bool) and ver_raw >= 1) else 1

    status = _clean_str(raw.get("status"), 30) or "active"
    if status not in VALID_PLAN_STATUSES:
        status = "active"

    # Step 4.1 擴充欄位（舊資料完全向後相容）
    schedule_mode = _clean_str(raw.get("schedule_mode"), 30) or "date_only"
    if schedule_mode not in VALID_SCHEDULE_MODES:
        schedule_mode = "date_only"

    weekly_slots = normalize_weekly_time_slots(raw.get("weekly_time_slots"))
    study_weekdays = normalize_study_weekdays(raw.get("study_weekdays"))
    if schedule_mode == "date_and_time" and weekly_slots:
        study_weekdays = sorted(int(k) for k in weekly_slots.keys())

    break_raw = raw.get("break_minutes", 10 if schedule_mode == "date_and_time" else 0)
    break_minutes = int(break_raw) if is_finite_number(break_raw) else (10 if schedule_mode == "date_and_time" else 0)
    break_minutes = max(0, min(30, break_minutes))

    scope_chapters = _clean_str_list(raw.get("scope_chapters"), max_items=40, max_len=120)
    scope_mode = _clean_str(raw.get("scope_mode"), 30)
    if scope_mode not in VALID_SCOPE_MODES:
        scope_mode = "materials" if scope_chapters else "general_study"

    ai_diff = _clean_str(raw.get("ai_suggested_difficulty"), 20) or None
    if ai_diff not in VALID_DIFFICULTIES:
        ai_diff = None

    user_diff = _clean_str(raw.get("user_confirmed_difficulty"), 20) or None
    if user_diff not in VALID_DIFFICULTIES:
        user_diff = None

    diff_source = _clean_str(raw.get("difficulty_source"), 40) or "unknown"
    if diff_source not in VALID_DIFFICULTY_SOURCES:
        diff_source = "unknown"

    diff_conf = _clean_str(raw.get("difficulty_confidence"), 20) or "low"
    if diff_conf not in VALID_DIFFICULTY_CONFIDENCES:
        diff_conf = "low"

    fam = _clean_str(raw.get("personal_familiarity"), 30) or None
    if fam not in VALID_FAMILIARITY_LEVELS:
        fam = None

    urg_lvl = _clean_str(raw.get("urgency_level"), 20) or "moderate"
    if urg_lvl not in VALID_URGENCY_LEVELS:
        urg_lvl = "moderate"

    pending_re = raw.get("pending_difficulty_reanalysis")
    if isinstance(pending_re, dict) and pending_re.get("ai_suggested_difficulty") in VALID_DIFFICULTIES:
        clean_pending_re: Optional[Dict[str, Any]] = {
            "ai_suggested_difficulty": pending_re["ai_suggested_difficulty"],
            "difficulty_source": (
                pending_re.get("difficulty_source")
                if pending_re.get("difficulty_source") in VALID_DIFFICULTY_SOURCES
                else "unknown"
            ),
            "difficulty_confidence": (
                pending_re.get("difficulty_confidence")
                if pending_re.get("difficulty_confidence") in VALID_DIFFICULTY_CONFIDENCES
                else "low"
            ),
            "difficulty_reason": _clean_str(pending_re.get("difficulty_reason"), 400),
            "analyzed_at": _clean_str(pending_re.get("analyzed_at"), 64) or now,
        }
    else:
        clean_pending_re = None

    ov_cnt_raw = raw.get("unscheduled_overflow_count", 0)
    ov_cnt = int(ov_cnt_raw) if (isinstance(ov_cnt_raw, int) and not isinstance(ov_cnt_raw, bool) and ov_cnt_raw >= 0) else 0

    tax_depth_raw = _clean_str(raw.get("taxonomy_depth"), 20) or None
    if tax_depth_raw not in ("simple", "chapter", "full"):
        tax_depth_raw = None
    tax_obj = copy.deepcopy(raw.get("taxonomy")) if isinstance(raw.get("taxonomy"), dict) else None

    return {
        "plan_id": plan_id,
        "title": _clean_str(raw.get("title"), 160) or "個人讀書計畫",
        "workspace_id": ws_id,
        "workspace_name": _clean_str(raw.get("workspace_name"), 120),
        "subject": _clean_str(raw.get("subject"), 120),
        "subject_id": _clean_str(raw.get("subject_id"), 80) or None,
        "taxonomy_depth": tax_depth_raw,
        "taxonomy": tax_obj,
        "start_date": start_str,
        "exam_date": exam_str,
        "has_exam_date": bool(exam_str),
        "target_end_date": target_str,
        "daily_minutes": daily_minutes,
        "buffer_ratio": buffer_ratio,
        "study_weekdays": study_weekdays,
        "schedule_mode": schedule_mode,
        "weekly_time_slots": weekly_slots,
        "break_minutes": break_minutes,
        "scope_mode": scope_mode,
        "is_general_arrangement": bool(raw.get("is_general_arrangement", scope_mode == "general_study")),
        "scope_chapters": scope_chapters,
        "selected_material_chapters": _clean_str_list(raw.get("selected_material_chapters"), max_items=40, max_len=120),
        "selected_material_ids": _clean_str_list(raw.get("selected_material_ids"), max_items=60, max_len=80),
        "selected_exam_ids": _clean_str_list(raw.get("selected_exam_ids"), max_items=60, max_len=80),
        "explicit_source_selection": bool(raw.get("explicit_source_selection", False)),
        "ai_suggested_difficulty": ai_diff,
        "user_confirmed_difficulty": user_diff,
        "difficulty_source": diff_source,
        "difficulty_confidence": diff_conf,
        "difficulty_reason": _clean_str(raw.get("difficulty_reason"), 400),
        "pending_difficulty_reanalysis": clean_pending_re,
        "personal_familiarity": fam,
        "urgency_level": urg_lvl,
        "urgency_summary": _clean_str(raw.get("urgency_summary"), 360),
        "unscheduled_overflow_count": ov_cnt,
        "capacity_shortfall_advice": _clean_str(raw.get("capacity_shortfall_advice"), 500),
        "teacher_style_id": _clean_str(raw.get("teacher_style_id"), 80) or None,
        "teacher_style_summary": _clean_str(raw.get("teacher_style_summary"), 400),
        "diagnosis_used": bool(raw.get("diagnosis_used", False)),
        "capacity_warning": _clean_str(raw.get("capacity_warning"), 400),
        "status": status,
        "version": version,
        "owner_user_id": _clean_str(raw.get("owner_user_id"), 80) or None,
        "created_at": _clean_str(raw.get("created_at"), 64) or now,
        "updated_at": _clean_str(raw.get("updated_at"), 64) or now,
        "deleted_at": _clean_str(raw.get("deleted_at"), 64) or None,
    }


def build_study_task(raw: Dict[str, Any], *, plan_id: str = "") -> Dict[str, Any]:
    now = utc_now_iso()
    task_id = _clean_str(raw.get("task_id"), 80) or new_uuid()
    pid = _clean_str(raw.get("plan_id") or plan_id, 80)

    ttype = _clean_str(raw.get("task_type"), 40) or "concept_review"
    if ttype not in VALID_TASK_TYPES:
        ttype = "concept_review"

    status = _clean_str(raw.get("status"), 30) or "pending"
    if status not in VALID_TASK_STATUSES:
        status = "pending"

    priority = _clean_str(raw.get("priority"), 20) or "medium"
    if priority not in VALID_TASK_PRIORITIES:
        priority = "medium"

    pscore_raw = raw.get("priority_score", 50.0)
    priority_score = round(float(pscore_raw), 1) if is_finite_number(pscore_raw) else 50.0

    imp_raw = raw.get("importance_score", priority_score)
    importance_score = round(float(imp_raw), 1) if is_finite_number(imp_raw) else priority_score

    urg_raw = raw.get("urgency_score", 0.0)
    urgency_score = round(float(urg_raw), 1) if is_finite_number(urg_raw) else 0.0

    est_raw = raw.get("estimated_minutes", 30)
    est_minutes = int(est_raw) if is_finite_number(est_raw) else 30
    est_minutes = max(10, min(240, est_minutes))

    sched_d = parse_iso_date(raw.get("scheduled_date"))
    sched_str = format_iso_date(sched_d) if sched_d else today_iso()

    orig_d = parse_iso_date(raw.get("original_date"))
    orig_str = format_iso_date(orig_d) if orig_d else sched_str

    # 具體起訖時間（只安排日期模式一律維持 None，絕不虛構）
    s_time_raw = raw.get("start_time")
    e_time_raw = raw.get("end_time")
    sm = parse_hhmm(s_time_raw) if s_time_raw is not None else None
    em = parse_hhmm(e_time_raw) if e_time_raw is not None else None
    if sm is not None and em is not None and em > sm:
        start_time_str: Optional[str] = format_hhmm(sm)
        end_time_str: Optional[str] = format_hhmm(em)
    else:
        start_time_str = None
        end_time_str = None

    brk_raw = raw.get("break_after_minutes", 0)
    break_after = int(brk_raw) if (isinstance(brk_raw, int) and not isinstance(brk_raw, bool) and brk_raw >= 0) else 0

    delay_raw = raw.get("delay_count", 0)
    delay_count = int(delay_raw) if (isinstance(delay_raw, int) and not isinstance(delay_raw, bool) and delay_raw >= 0) else 0

    resched_raw = raw.get("reschedule_count", 0)
    resched_count = int(resched_raw) if (isinstance(resched_raw, int) and not isinstance(resched_raw, bool) and resched_raw >= 0) else 0

    completed_at = _clean_str(raw.get("completed_at"), 64) or None
    if status == "completed" and not completed_at:
        completed_at = now

    comp_mins_raw = raw.get("completed_minutes")
    if comp_mins_raw is None:
        completed_minutes = est_minutes if status == "completed" else 0
    elif is_finite_number(comp_mins_raw):
        completed_minutes = max(0, min(600, int(comp_mins_raw)))
    else:
        completed_minutes = 0

    comp_pct_raw = raw.get("completion_percent")
    if comp_pct_raw is None:
        completion_percent = 100 if status == "completed" else 0
    elif is_finite_number(comp_pct_raw):
        completion_percent = max(0, min(100, int(comp_pct_raw)))
    else:
        completion_percent = 0

    task_tax_obj = copy.deepcopy(raw.get("taxonomy")) if isinstance(raw.get("taxonomy"), dict) else None

    return {
        "task_id": task_id,
        "plan_id": pid,
        "title": _clean_str(raw.get("title"), 180) or TASK_TYPE_LABELS.get(ttype, "學習任務"),
        "task_type": ttype,
        "subject": _clean_str(raw.get("subject"), 120),
        "subject_id": _clean_str(raw.get("subject_id"), 80) or None,
        "chapter": _clean_str(raw.get("chapter"), 140),
        "chapter_id": _clean_str(raw.get("chapter_id"), 80) or None,
        "concept": _clean_str(raw.get("concept"), 140),
        "concept_ids": _clean_str_list(raw.get("concept_ids"), max_items=20, max_len=80),
        "taxonomy": task_tax_obj,
        "learning_goal": _clean_str(raw.get("learning_goal"), 400),
        "scheduled_date": sched_str,
        "original_date": orig_str,
        "start_time": start_time_str,
        "end_time": end_time_str,
        "break_after_minutes": break_after,
        "estimated_minutes": est_minutes,
        "completed_minutes": completed_minutes,
        "completion_percent": completion_percent,
        "priority": priority,
        "priority_score": priority_score,
        "importance_score": importance_score,
        "urgency_score": urgency_score,
        "schedule_reasons": _clean_str_list(raw.get("schedule_reasons"), max_items=8, max_len=140),
        "split_group_id": _clean_str(raw.get("split_group_id"), 80) or None,
        "split_part_label": _clean_str(raw.get("split_part_label"), 40),
        "parent_task_id": _clean_str(raw.get("parent_task_id"), 80) or None,
        "review_origin_key": _clean_str(raw.get("review_origin_key"), 160) or None,
        "status": status,
        "completed_at": completed_at,
        "delay_count": delay_count,
        "reschedule_count": resched_count,
        "source_origin": _clean_str(raw.get("source_origin"), 50) or "initial_plan",
        "related_wrong_ids": _clean_str_list(raw.get("related_wrong_ids"), max_items=30, max_len=80),
        "related_material_ids": _clean_str_list(raw.get("related_material_ids"), max_items=20, max_len=80),
        "notes": _clean_str(raw.get("notes"), 400),
        "created_at": _clean_str(raw.get("created_at"), 64) or now,
        "updated_at": _clean_str(raw.get("updated_at"), 64) or now,
    }


def build_adjustment_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    now = utc_now_iso()
    vb = raw.get("version_before", 1)
    va = raw.get("version_after", 2)
    preserved = raw.get("preserved_completed_count", 0)
    return {
        "adjustment_id": _clean_str(raw.get("adjustment_id"), 80) or new_uuid(),
        "version_before": int(vb) if (isinstance(vb, int) and not isinstance(vb, bool)) else 1,
        "version_after": int(va) if (isinstance(va, int) and not isinstance(va, bool)) else 2,
        "timestamp": _clean_str(raw.get("timestamp"), 64) or now,
        "trigger": _clean_str(raw.get("trigger"), 60) or "manual_replan",
        "reason": _clean_str(raw.get("reason"), 400),
        "moved_tasks": copy.deepcopy(raw.get("moved_tasks") or []) if isinstance(raw.get("moved_tasks"), list) else [],
        "added_tasks": copy.deepcopy(raw.get("added_tasks") or []) if isinstance(raw.get("added_tasks"), list) else [],
        "deprioritized_tasks": (
            copy.deepcopy(raw.get("deprioritized_tasks") or [])
            if isinstance(raw.get("deprioritized_tasks"), list)
            else []
        ),
        "preserved_completed_count": int(preserved) if (isinstance(preserved, int) and not isinstance(preserved, bool)) else 0,
    }


def build_daily_review_item(raw: Dict[str, Any]) -> Dict[str, Any]:
    r_status = _clean_str(raw.get("review_status"), 40) or "not_started"
    if r_status not in VALID_DAILY_REVIEW_STATUSES:
        r_status = "not_started"

    orig_raw = raw.get("original_minutes", 30)
    orig_mins = max(0, min(600, int(orig_raw))) if is_finite_number(orig_raw) else 30

    act_raw = raw.get("actual_minutes", 0)
    act_mins = max(0, min(600, int(act_raw))) if is_finite_number(act_raw) else 0

    pct_raw = raw.get("completion_percent")
    if pct_raw is None:
        comp_pct = 100 if r_status == "completed" else 0
    elif is_finite_number(pct_raw):
        comp_pct = max(0, min(100, int(pct_raw)))
    else:
        comp_pct = 0

    rem_raw = raw.get("remaining_minutes")
    if rem_raw is None:
        if r_status == "completed":
            rem_mins = 0
        elif r_status == "partially_completed":
            rem_mins = max(5, int(round(orig_mins * (100 - comp_pct) / 100.0)))
        else:
            rem_mins = orig_mins
    elif is_finite_number(rem_raw):
        rem_mins = max(0, min(600, int(rem_raw)))
    else:
        rem_mins = 0 if r_status == "completed" else orig_mins

    return {
        "task_id": _clean_str(raw.get("task_id"), 80),
        "original_title": _clean_str(raw.get("original_title"), 180),
        "original_chapter": _clean_str(raw.get("original_chapter"), 140),
        "original_concept": _clean_str(raw.get("original_concept"), 140),
        "task_type": (
            _clean_str(raw.get("task_type"), 40)
            if _clean_str(raw.get("task_type"), 40) in VALID_TASK_TYPES
            else "concept_review"
        ),
        "original_minutes": orig_mins,
        "actual_minutes": act_mins,
        "review_status": r_status,
        "completion_percent": comp_pct,
        "remaining_minutes": rem_mins,
        "remaining_subtask_note": _clean_str(raw.get("remaining_subtask_note"), 300),
        "user_note": _clean_str(raw.get("user_note"), 400),
    }


def build_daily_review_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    now = utc_now_iso()
    r_date_obj = parse_iso_date(raw.get("review_date"))
    r_date_str = format_iso_date(r_date_obj) if r_date_obj else today_iso()

    raw_items = raw.get("items")
    clean_items = [
        build_daily_review_item(it)
        for it in (raw_items if isinstance(raw_items, list) else [])
        if isinstance(it, dict) and _clean_str(it.get("task_id"), 80)
    ]

    planned_total = (
        int(raw["planned_minutes_total"])
        if is_finite_number(raw.get("planned_minutes_total"))
        else sum(it["original_minutes"] for it in clean_items)
    )
    actual_total = (
        int(raw["actual_minutes_total"])
        if is_finite_number(raw.get("actual_minutes_total"))
        else sum(it["actual_minutes"] for it in clean_items)
    )
    rem_total = (
        int(raw["remaining_minutes_total"])
        if is_finite_number(raw.get("remaining_minutes_total"))
        else sum(it["remaining_minutes"] for it in clean_items)
    )

    decision = _clean_str(raw.get("reschedule_decision"), 40) or "none"
    if decision not in VALID_REVIEW_DECISIONS:
        decision = "none"

    tp_mode = _clean_str(raw.get("time_pressure_mode"), 30) or "sufficient"
    if tp_mode not in VALID_TIME_PRESSURE_MODES:
        tp_mode = "sufficient"

    app_ver = raw.get("applied_version")
    applied_version = (
        int(app_ver)
        if (isinstance(app_ver, int) and not isinstance(app_ver, bool) and app_ver >= 1)
        else None
    )

    return {
        "review_id": _clean_str(raw.get("review_id"), 80) or new_uuid(),
        "review_date": r_date_str,
        "status": _clean_str(raw.get("status"), 40) or "applied",
        "items": clean_items,
        "planned_minutes_total": max(0, planned_total),
        "actual_minutes_total": max(0, actual_total),
        "remaining_minutes_total": max(0, rem_total),
        "progress_gap_minutes": actual_total - planned_total,
        "time_pressure_mode": tp_mode,
        "reschedule_decision": decision,
        "applied_version": applied_version,
        "summary": _clean_str(raw.get("summary"), 400),
        "submitted_at": _clean_str(raw.get("submitted_at"), 64) or now,
        "updated_at": _clean_str(raw.get("updated_at"), 64) or now,
    }


def build_study_plan_bundle(
    plan_meta: Dict[str, Any],
    *,
    tasks: Optional[List[Dict[str, Any]]] = None,
    adjustment_history: Optional[List[Dict[str, Any]]] = None,
    daily_reviews: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    meta = build_study_plan_meta(plan_meta)
    pid = meta["plan_id"]
    clean_tasks = [build_study_task(t, plan_id=pid) for t in (tasks or []) if isinstance(t, dict)]
    clean_hist = [build_adjustment_record(h) for h in (adjustment_history or []) if isinstance(h, dict)]
    clean_reviews = [
        build_daily_review_record(r)
        for r in (daily_reviews or [])
        if isinstance(r, dict)
    ]
    return {
        "schema_version": STUDY_PLAN_SCHEMA_VERSION,
        "plan": meta,
        "tasks": clean_tasks,
        "adjustment_history": clean_hist,
        "daily_reviews": clean_reviews,
    }


def validate_study_plan_bundle(bundle: Any) -> Dict[str, Any]:
    """同時相容舊版 schema_version=1 與新版 schema_version=2 讀書計畫主檔"""
    errors: List[str] = []
    if not isinstance(bundle, dict):
        return {"valid": False, "errors": ["StudyPlan bundle 必須為 dict"]}

    forbidden = find_forbidden_keys(bundle)
    if forbidden:
        errors.append(f"包含禁止持久化之敏感欄位：{', '.join(forbidden[:5])}")

    plan = bundle.get("plan")
    tasks = bundle.get("tasks")
    hist = bundle.get("adjustment_history")

    if not isinstance(plan, dict):
        errors.append("缺少有效的 plan 物件")
    else:
        if not _clean_str(plan.get("plan_id"), 80):
            errors.append("plan.plan_id 不得為空")
        if plan.get("status") not in VALID_PLAN_STATUSES:
            errors.append(f"無效的 plan.status：{plan.get('status')!r}")
        if not parse_iso_date(plan.get("start_date")):
            errors.append(f"無效的 plan.start_date：{plan.get('start_date')!r}")
        if plan.get("exam_date") is not None and not parse_iso_date(plan.get("exam_date")):
            errors.append(f"無效的 plan.exam_date：{plan.get('exam_date')!r}")
        if not is_finite_number(plan.get("daily_minutes")) or int(plan.get("daily_minutes", 0)) < 15:
            errors.append("plan.daily_minutes 必須為 >= 15 的有效數值")
        smode = plan.get("schedule_mode")
        if smode is not None and smode not in VALID_SCHEDULE_MODES:
            errors.append(f"無效的 plan.schedule_mode：{smode!r}")

    if not isinstance(tasks, list):
        errors.append("tasks 必須為 list")
    else:
        seen_tids = set()
        for t in tasks:
            if not isinstance(t, dict):
                errors.append("tasks 包含非 dict 項目")
                continue
            tid = _clean_str(t.get("task_id"), 80)
            if not tid:
                errors.append("task.task_id 不得為空")
            elif tid in seen_tids:
                errors.append(f"重複的 task_id：{tid}")
            seen_tids.add(tid)
            if t.get("task_type") not in VALID_TASK_TYPES:
                errors.append(f"無效的 task_type：{t.get('task_type')!r}")
            if t.get("status") not in VALID_TASK_STATUSES:
                errors.append(f"無效的 task.status：{t.get('status')!r}")
            if not parse_iso_date(t.get("scheduled_date")):
                errors.append(f"無效的 task.scheduled_date：{t.get('scheduled_date')!r}")
            st = t.get("start_time")
            et = t.get("end_time")
            if st is not None or et is not None:
                sm_v, em_v = parse_hhmm(st), parse_hhmm(et)
                if sm_v is None or em_v is None or em_v <= sm_v:
                    errors.append(f"無效的任務時段：{st!r} - {et!r}")

    if not isinstance(hist, list):
        errors.append("adjustment_history 必須為 list")

    reviews = bundle.get("daily_reviews")
    if reviews is not None:
        if not isinstance(reviews, list):
            errors.append("daily_reviews 必須為 list")
        else:
            for rv in reviews:
                if not isinstance(rv, dict):
                    errors.append("daily_reviews 包含非 dict 項目")
                    continue
                if not parse_iso_date(rv.get("review_date")):
                    errors.append(f"無效的 daily_review.review_date：{rv.get('review_date')!r}")
                items = rv.get("items")
                if not isinstance(items, list):
                    errors.append("daily_review.items 必須為 list")
                    continue
                for it in items:
                    if not isinstance(it, dict):
                        errors.append("daily_review.items 包含非 dict 項目")
                        continue
                    if it.get("review_status") not in VALID_DAILY_REVIEW_STATUSES:
                        errors.append(f"無效的 daily_review_item.review_status：{it.get('review_status')!r}")

    return {"valid": len(errors) == 0, "errors": errors}
