"""
StudyFlow 統一時間處理工具

設計原則：
1. 後端統一以明確的 UTC ISO 8601（含 'Z' 後綴）儲存時間戳記。
2. 舊資料若為不含時區的 naive 字串（例如 '2026-12-21 06:10:00' 或 '2026-12-21T06:10:00'），
   一律正規化為 UTC ISO 8601；若已含時區位移（例如 '+08:00'），則換算為等價 UTC，
   避免重複轉換。
3. 前端 HTML 輸出語意化 `<time class="sf-local-time" datetime="...Z">`，
   由全域瀏覽器腳本使用 `Date` 與 `Intl.DateTimeFormat` 依使用者裝置當地時區即時轉換，
   不寫死特定時區（不寫死台灣時區，也不依賴伺服器／Colab 系統時區）。
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any


def utc_now_iso(*, with_microseconds: bool = False) -> str:
    """回傳目前 UTC 時間的明確 ISO 8601 字串（以 'Z' 結尾）。"""
    now = datetime.now(timezone.utc)
    if with_microseconds:
        return now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_datetime(raw: Any) -> datetime | None:
    """
    將含有明確時區資訊的時間字串解析為 timezone-aware UTC datetime。
    - 支援 '...Z'、'...+08:00'、'...-05:00'、'...+00:00'（含微秒或不含微秒）
    - 舊版不含時區的 naive 字串（可能來自 Windows UTC+8 或 Colab UTC）因無法判定原始時區，
      回傳 None 並由呼叫端保留原字串顯示，避免歷史紀錄被錯誤偏移。
    - 純日期 'YYYY-MM-DD' 同樣回傳 None，保留原日期不做時區位移。
    """
    s = str(raw or "").strip()
    if not s:
        return None
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return None

    candidate = s.replace(" ", "T")
    if candidate.endswith("Z") or candidate.endswith("z"):
        candidate = candidate[:-1] + "+00:00"

    try:
        dt = datetime.fromisoformat(candidate)
    except ValueError:
        return None

    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def normalize_to_utc_iso(raw: Any) -> str:
    """將輸入時間正規化為標準 UTC ISO 8601（'...Z'）；無法解析則回傳空字串。"""
    dt = parse_utc_datetime(raw)
    if dt is None:
        return ""
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def format_fallback_time(raw: Any, fmt: str = "datetime", empty_text: str = "—") -> str:
    """
    產生無 JS 環境下的安全預設顯示文字（或純文字下拉選單用）。
    """
    s = str(raw or "").strip()
    if not s:
        return empty_text
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s
    dt = parse_utc_datetime(s)
    if dt is None:
        return s[:16].replace("T", " ")
    if fmt == "date":
        return dt.strftime("%Y-%m-%d")
    if fmt == "datetime_sec":
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    if fmt == "short":
        return dt.strftime("%m/%d %H:%M")
    return dt.strftime("%Y-%m-%d %H:%M")


def render_local_time_html(raw: Any, fmt: str = "datetime", empty_text: str = "—") -> str:
    """
    輸出供前端依瀏覽器當地時區自動轉換的 `<time>` HTML 片段。
    若為空值或純日期字串，直接回傳轉義後的文字，不包裹 `<time>` 以避免錯誤位移。
    """
    s = str(raw or "").strip()
    if not s:
        return html.escape(empty_text)
    utc_iso = normalize_to_utc_iso(s)
    if not utc_iso:
        return html.escape(s)
    fallback = format_fallback_time(utc_iso, fmt=fmt, empty_text=empty_text)
    safe_iso = html.escape(utc_iso, quote=True)
    safe_fmt = html.escape(fmt, quote=True)
    safe_fallback = html.escape(fallback)
    return (
        f'<time class="sf-local-time" datetime="{safe_iso}" '
        f'data-sf-time-format="{safe_fmt}">{safe_fallback}</time>'
    )
