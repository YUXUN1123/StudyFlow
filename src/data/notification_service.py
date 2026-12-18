# src/data/notification_service.py
"""StudyFlow 站內通知核心服務（階段 1：即時衍生＋使用者專屬已讀狀態持久化）。

設計原則：
1. 所有通知皆即時衍生自目前使用者的真實 StudyPlanService 與 WorkspaceService 資料，
   絕不複製或改寫原有讀書計畫資料，亦不產生任何假通知。
2. 嚴格透過 UserStorageContext.from_identity(auth_identity) 進行資料隔離：
   - Google 使用者：data/users/<user_id>/notifications_state.json
   - 訪客：data/guest_sessions/<guest_session_id>/notifications_state.json
   - 無效或缺失身分：安全回傳空清單與未讀數 0，絕不 fallback 至 data/local/。
3. 以穩定 dedup_key 作為 notification_id，確保同一事件不重複產生通知，
   且已讀／忽略狀態以原子寫入（tmp + fsync + os.replace）保存。
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set

from src.data.study_plan_models import TASK_TYPE_LABELS, parse_iso_date
from src.data.user_storage_context import UserStorageContext, build_user_practice_stack

NOTIFICATION_SCHEMA_VERSION = 1
NOTIFICATION_STATE_FILENAME = "notifications_state.json"

EXAM_UPCOMING_WINDOW_DAYS = 7
PLAN_ADJUSTED_WINDOW_DAYS = 3

VALID_NOTIFICATION_TYPES = (
    "exam_upcoming",
    "task_overdue",
    "task_today",
    "plan_adjusted",
)

_SEVERITY_RANK = {
    "urgent": 0,
    "warning": 1,
    "info": 2,
}

_STATE_IO_LOCK = threading.RLock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_today(today: Optional[date] = None) -> date:
    if isinstance(today, datetime):
        return today.date()
    if isinstance(today, date):
        return today
    return date.today()


def _parse_iso_timestamp_date(raw_ts: Any) -> Optional[date]:
    s = str(raw_ts or "").strip()
    if not s:
        return None
    if len(s) >= 10:
        d = parse_iso_date(s[:10])
        if d is not None:
            return d
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.date()
    except ValueError:
        return None


def _empty_state() -> Dict[str, Any]:
    return {
        "schema_version": NOTIFICATION_SCHEMA_VERSION,
        "updated_at": _utc_now_iso(),
        "read_keys": {},
        "dismissed_keys": {},
    }


def _load_state_file(state_path: str) -> Dict[str, Any]:
    with _STATE_IO_LOCK:
        if not os.path.isfile(state_path):
            return _empty_state()
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            return _empty_state()
        if not isinstance(raw, dict):
            return _empty_state()
        read_keys = raw.get("read_keys")
        dismissed_keys = raw.get("dismissed_keys")
        return {
            "schema_version": NOTIFICATION_SCHEMA_VERSION,
            "updated_at": str(raw.get("updated_at") or _utc_now_iso()),
            "read_keys": {
                str(k): str(v)
                for k, v in (read_keys.items() if isinstance(read_keys, dict) else [])
                if str(k).strip()
            },
            "dismissed_keys": {
                str(k): str(v)
                for k, v in (dismissed_keys.items() if isinstance(dismissed_keys, dict) else [])
                if str(k).strip()
            },
        }


def _save_state_file_atomic(state_path: str, state: Dict[str, Any]) -> None:
    """以同目錄暫存檔 + fsync + os.replace 執行原子寫入，避免中斷造成檔案損毀。"""
    payload = {
        "schema_version": NOTIFICATION_SCHEMA_VERSION,
        "updated_at": _utc_now_iso(),
        "read_keys": dict(state.get("read_keys") or {}),
        "dismissed_keys": dict(state.get("dismissed_keys") or {}),
    }
    parent_dir = os.path.dirname(os.path.abspath(state_path))
    with _STATE_IO_LOCK:
        os.makedirs(parent_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=".notifications_state_",
            suffix=".tmp",
            dir=parent_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, state_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise


class NotificationService:
    """StudyFlow 全站通知後端核心服務（即時衍生＋去重＋已讀持久化＋嚴格身分隔離）。"""

    @staticmethod
    def _resolve_context(
        identity: Optional[Dict[str, Any]],
        *,
        base_data_dir: Optional[str] = None,
    ) -> Optional[UserStorageContext]:
        if not isinstance(identity, dict) or not identity:
            return None
        try:
            return UserStorageContext.from_identity(identity, base_data_dir=base_data_dir)
        except ValueError:
            return None

    @staticmethod
    def _state_path_for_ctx(ctx: UserStorageContext) -> str:
        return ctx.get_path(NOTIFICATION_STATE_FILENAME)

    @staticmethod
    def _derive_raw_notifications(
        *,
        study_plan_service: Any,
        workspace_service: Any,
        today_d: date,
    ) -> List[Dict[str, Any]]:
        """自真實 StudyPlanService 與 WorkspaceService 即時衍生 4 類通知（含穩定 dedup_key 去重）。"""
        today_str = today_d.isoformat()

        # 建立 workspace_id -> workspace_name 對照表（唯讀）
        ws_name_map: Dict[str, str] = {}
        if workspace_service is not None:
            try:
                for ws in workspace_service.list_workspaces(include_archived=True, include_deleted=False):
                    wid = str(ws.get("workspace_id") or "").strip()
                    wname = str(ws.get("name") or "").strip()
                    if wid and wname:
                        ws_name_map[wid] = wname
            except Exception:
                ws_name_map = {}

        if study_plan_service is None:
            return []

        try:
            active_plans = study_plan_service.list_plans(
                include_deleted=False,
                include_archived=False,
            )
        except Exception:
            return []

        seen_keys: Set[str] = set()
        derived: List[Dict[str, Any]] = []

        def _add_unique(item: Dict[str, Any]) -> None:
            key = str(item.get("notification_id") or "").strip()
            if not key or key in seen_keys:
                return
            seen_keys.add(key)
            derived.append(item)

        for plan_summary in active_plans:
            pid = str(plan_summary.get("plan_id") or "").strip()
            if not pid:
                continue
            try:
                bundle = study_plan_service.get_plan(pid)
            except Exception:
                continue
            if not isinstance(bundle, dict):
                continue
            plan = bundle.get("plan") or {}
            if plan.get("status") != "active":
                continue

            plan_title = str(plan.get("title") or "個人讀書計畫").strip()
            subject = str(plan.get("subject") or "").strip()
            ws_id = str(plan.get("workspace_id") or "").strip() or None
            ws_name = str(plan.get("workspace_name") or "").strip() or (ws_name_map.get(ws_id, "") if ws_id else "")

            # 1. exam_upcoming：考試日期距離今天 7 天內（含當天）
            exam_date_str = str(plan.get("exam_date") or "").strip()
            exam_d = parse_iso_date(exam_date_str)
            if exam_d is not None:
                days_left = (exam_d - today_d).days
                if 0 <= days_left <= EXAM_UPCOMING_WINDOW_DAYS:
                    if days_left == 0:
                        countdown_msg = f"「{plan_title}」考試就在今天（{exam_date_str}）！"
                        severity = "urgent"
                    elif days_left <= 2:
                        countdown_msg = f"「{plan_title}」距離考試（{exam_date_str}）只剩 {days_left} 天。"
                        severity = "urgent"
                    else:
                        countdown_msg = f"「{plan_title}」距離考試（{exam_date_str}）還有 {days_left} 天。"
                        severity = "warning"
                    _add_unique(
                        {
                            "notification_id": f"exam:{pid}:{exam_date_str}",
                            "type": "exam_upcoming",
                            "title": f"考試倒數：{subject or plan_title}",
                            "message": countdown_msg,
                            "subject": subject,
                            "workspace_name": ws_name,
                            "plan_id": pid,
                            "task_id": None,
                            "target_page": "行事曆",
                            "event_date": exam_date_str,
                            "created_at": str(plan.get("updated_at") or plan.get("created_at") or ""),
                            "severity": severity,
                        }
                    )

            # 2. task_overdue 與 3. task_today（僅限尚未完成的 pending / delayed 任務）
            for task in bundle.get("tasks") or []:
                if not isinstance(task, dict):
                    continue
                t_status = str(task.get("status") or "").strip()
                if t_status not in ("pending", "delayed"):
                    continue
                tid = str(task.get("task_id") or "").strip()
                if not tid:
                    continue
                sched_str = str(task.get("scheduled_date") or "").strip()
                sched_d = parse_iso_date(sched_str)
                if sched_d is None:
                    continue

                t_title = str(task.get("title") or TASK_TYPE_LABELS.get(str(task.get("task_type") or ""), "學習任務")).strip()
                t_subj = str(task.get("subject") or subject).strip()

                if sched_d < today_d:
                    overdue_days = (today_d - sched_d).days
                    _add_unique(
                        {
                            "notification_id": f"overdue:{pid}:{tid}:{sched_str}",
                            "type": "task_overdue",
                            "title": f"逾期任務：{t_title}",
                            "message": f"「{plan_title}」原定 {sched_str} 的任務已逾期 {overdue_days} 天，建議儘速完成或重新排程。",
                            "subject": t_subj,
                            "workspace_name": ws_name,
                            "plan_id": pid,
                            "task_id": tid,
                            "target_page": "讀書規劃",
                            "event_date": sched_str,
                            "created_at": str(task.get("updated_at") or task.get("created_at") or ""),
                            "severity": "urgent",
                        }
                    )
                elif sched_d == today_d:
                    _add_unique(
                        {
                            "notification_id": f"today:{pid}:{tid}:{today_str}",
                            "type": "task_today",
                            "title": f"今日任務：{t_title}",
                            "message": f"「{plan_title}」今日（{today_str}）待完成任務，預計 {int(task.get('estimated_minutes') or 30)} 分鐘。",
                            "subject": t_subj,
                            "workspace_name": ws_name,
                            "plan_id": pid,
                            "task_id": tid,
                            "target_page": "讀書規劃",
                            "event_date": today_str,
                            "created_at": str(task.get("updated_at") or task.get("created_at") or ""),
                            "severity": "info",
                        }
                    )

            # 4. plan_adjusted：最近 3 天內的讀書計畫動態調整紀錄
            for adj in bundle.get("adjustment_history") or []:
                if not isinstance(adj, dict):
                    continue
                adj_id = str(adj.get("adjustment_id") or "").strip()
                if not adj_id:
                    continue
                adj_ts = str(adj.get("timestamp") or "").strip()
                adj_d = _parse_iso_timestamp_date(adj_ts)
                if adj_d is None:
                    continue
                days_ago = (today_d - adj_d).days
                if 0 <= days_ago <= PLAN_ADJUSTED_WINDOW_DAYS:
                    reason = str(adj.get("reason") or "已依最新進度重新排程").strip()
                    _add_unique(
                        {
                            "notification_id": f"adj:{pid}:{adj_id}",
                            "type": "plan_adjusted",
                            "title": f"讀書計畫已更新：{plan_title}",
                            "message": reason,
                            "subject": subject,
                            "workspace_name": ws_name,
                            "plan_id": pid,
                            "task_id": None,
                            "target_page": "讀書規劃",
                            "event_date": adj_d.isoformat(),
                            "created_at": adj_ts,
                            "severity": "info",
                        }
                    )

        return derived

    @classmethod
    def list_notifications(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        today: Optional[date] = None,
        include_dismissed: bool = False,
        base_data_dir: Optional[str] = None,
        prune_stale: bool = False,
    ) -> Dict[str, Any]:
        """取得目前使用者的即時衍生通知清單與未讀統計（無效身分安全回傳空結果，絕不 fallback 至 data/local/）。"""
        ctx = cls._resolve_context(identity, base_data_dir=base_data_dir)
        if ctx is None:
            return {
                "notifications": [],
                "unread_count": 0,
                "total_count": 0,
                "owner_id": None,
            }

        stack = build_user_practice_stack(identity, base_data_dir=base_data_dir)
        if stack is None:
            return {
                "notifications": [],
                "unread_count": 0,
                "total_count": 0,
                "owner_id": None,
            }

        today_d = _resolve_today(today)
        raw_items = cls._derive_raw_notifications(
            study_plan_service=stack["study_plan_service"],
            workspace_service=stack["workspace_service"],
            today_d=today_d,
        )

        state_path = cls._state_path_for_ctx(ctx)
        state = _load_state_file(state_path)
        read_keys: Dict[str, str] = state["read_keys"]
        dismissed_keys: Dict[str, str] = state["dismissed_keys"]

        active_keys = {it["notification_id"] for it in raw_items}
        if prune_stale and os.path.isfile(state_path):
            new_read = {k: v for k, v in read_keys.items() if k in active_keys}
            new_dismissed = {k: v for k, v in dismissed_keys.items() if k in active_keys}
            if len(new_read) != len(read_keys) or len(new_dismissed) != len(dismissed_keys):
                state["read_keys"] = new_read
                state["dismissed_keys"] = new_dismissed
                _save_state_file_atomic(state_path, state)
                read_keys = new_read
                dismissed_keys = new_dismissed

        result_items: List[Dict[str, Any]] = []
        unread_count = 0
        for item in raw_items:
            nid = item["notification_id"]
            is_dismissed = nid in dismissed_keys
            if is_dismissed and not include_dismissed:
                continue
            read_at = read_keys.get(nid)
            is_read = bool(read_at)
            if not is_read and not is_dismissed:
                unread_count += 1
            enriched = dict(item)
            enriched["is_read"] = is_read
            enriched["read_at"] = read_at
            enriched["is_dismissed"] = is_dismissed
            result_items.append(enriched)

        # 未讀優先，其次依緊急度（urgent -> warning -> info），再依事件日期
        result_items.sort(
            key=lambda x: (
                1 if x["is_read"] else 0,
                _SEVERITY_RANK.get(x["severity"], 9),
                str(x.get("event_date") or ""),
                str(x.get("notification_id") or ""),
            )
        )

        return {
            "notifications": result_items,
            "unread_count": unread_count,
            "total_count": len(result_items),
            "owner_id": ctx.effective_owner_id,
        }

    @classmethod
    def get_unread_count(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        today: Optional[date] = None,
        base_data_dir: Optional[str] = None,
    ) -> int:
        res = cls.list_notifications(identity, today=today, base_data_dir=base_data_dir)
        return int(res["unread_count"])

    @classmethod
    def mark_as_read(
        cls,
        identity: Optional[Dict[str, Any]],
        notification_id: str,
        *,
        base_data_dir: Optional[str] = None,
    ) -> bool:
        """將單筆通知標記為已讀並原子寫入該使用者專屬 notifications_state.json。"""
        ctx = cls._resolve_context(identity, base_data_dir=base_data_dir)
        nid = str(notification_id or "").strip()
        if ctx is None or not nid:
            return False
        state_path = cls._state_path_for_ctx(ctx)
        with _STATE_IO_LOCK:
            state = _load_state_file(state_path)
            if nid not in state["read_keys"]:
                state["read_keys"][nid] = _utc_now_iso()
                _save_state_file_atomic(state_path, state)
        return True

    @classmethod
    def mark_all_as_read(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        today: Optional[date] = None,
        base_data_dir: Optional[str] = None,
    ) -> int:
        """將目前使用者所有未讀通知標記為已讀，回傳本次新標記的筆數。"""
        ctx = cls._resolve_context(identity, base_data_dir=base_data_dir)
        if ctx is None:
            return 0
        listing = cls.list_notifications(identity, today=today, base_data_dir=base_data_dir)
        unread_ids = [
            it["notification_id"]
            for it in listing["notifications"]
            if not it["is_read"]
        ]
        if not unread_ids:
            return 0
        state_path = cls._state_path_for_ctx(ctx)
        now = _utc_now_iso()
        with _STATE_IO_LOCK:
            state = _load_state_file(state_path)
            marked = 0
            for nid in unread_ids:
                if nid not in state["read_keys"]:
                    state["read_keys"][nid] = now
                    marked += 1
            if marked > 0:
                _save_state_file_atomic(state_path, state)
        return marked

    @classmethod
    def dismiss_notification(
        cls,
        identity: Optional[Dict[str, Any]],
        notification_id: str,
        *,
        base_data_dir: Optional[str] = None,
    ) -> bool:
        """忽略單筆通知（同時視為已讀），持久化至使用者專屬 notifications_state.json。"""
        ctx = cls._resolve_context(identity, base_data_dir=base_data_dir)
        nid = str(notification_id or "").strip()
        if ctx is None or not nid:
            return False
        state_path = cls._state_path_for_ctx(ctx)
        now = _utc_now_iso()
        with _STATE_IO_LOCK:
            state = _load_state_file(state_path)
            changed = False
            if nid not in state["dismissed_keys"]:
                state["dismissed_keys"][nid] = now
                changed = True
            if nid not in state["read_keys"]:
                state["read_keys"][nid] = now
                changed = True
            if changed:
                _save_state_file_atomic(state_path, state)
        return True

    @classmethod
    def prune_stale_keys(
        cls,
        identity: Optional[Dict[str, Any]],
        *,
        today: Optional[date] = None,
        base_data_dir: Optional[str] = None,
    ) -> int:
        """安全清理已失效之舊通知狀態 key（嚴格保留所有仍有效的已讀與忽略狀態）。"""
        ctx = cls._resolve_context(identity, base_data_dir=base_data_dir)
        if ctx is None:
            return 0
        state_path = cls._state_path_for_ctx(ctx)
        if not os.path.isfile(state_path):
            return 0
        stack = build_user_practice_stack(identity, base_data_dir=base_data_dir)
        if stack is None:
            return 0
        today_d = _resolve_today(today)
        raw_items = cls._derive_raw_notifications(
            study_plan_service=stack["study_plan_service"],
            workspace_service=stack["workspace_service"],
            today_d=today_d,
        )
        active_keys: Set[str] = {it["notification_id"] for it in raw_items}
        with _STATE_IO_LOCK:
            state = _load_state_file(state_path)
            old_read = state["read_keys"]
            old_dis = state["dismissed_keys"]
            new_read = {k: v for k, v in old_read.items() if k in active_keys}
            new_dis = {k: v for k, v in old_dis.items() if k in active_keys}
            removed = (len(old_read) - len(new_read)) + (len(old_dis) - len(new_dis))
            if removed > 0:
                state["read_keys"] = new_read
                state["dismissed_keys"] = new_dis
                _save_state_file_atomic(state_path, state)
        return removed
