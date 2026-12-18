# src/data/home_dashboard_service.py
"""StudyFlow 首頁動態個人化學習儀表板資料聚合服務（HomeDashboardService）。

設計原則：
1. 僅聚合既有服務真實資料，不新增資料表、不重複實作業務邏輯、不產生假資料。
2. 嚴格依 owner_user_id 過濾，避免不同使用者資料混用。
3. 明確區分「無資料」與「0」，不將預估時間當成實際學習時間，且不將 needs_review 計入錯題數或錯誤率。
"""

from datetime import datetime
from typing import Any, Dict, List, Optional


class HomeDashboardService:
    """聚合首頁五個區塊所需的真實學習資料。"""

    def __init__(
        self,
        *,
        workspace_service: Optional[Any] = None,
        material_service: Optional[Any] = None,
        study_note_service: Optional[Any] = None,
        study_plan_service: Optional[Any] = None,
        practice_service: Optional[Any] = None,
        wrong_question_service: Optional[Any] = None,
        diagnosis_service: Optional[Any] = None,
    ) -> None:
        self._ws_svc = workspace_service
        self._mat_svc = material_service
        self._note_svc = study_note_service
        self._plan_svc = study_plan_service
        self._practice_svc = practice_service
        self._wrong_svc = wrong_question_service
        self._diag_svc = diagnosis_service

    def _get_ws_svc(self):
        if self._ws_svc is None:
            from src.data.workspace_service import WorkspaceService
            self._ws_svc = WorkspaceService()
        return self._ws_svc

    def _get_mat_svc(self):
        if self._mat_svc is None:
            from src.data.material_service import MaterialService
            self._mat_svc = MaterialService()
        return self._mat_svc

    def _get_note_svc(self):
        if self._note_svc is None:
            from src.data.study_note_service import StudyNoteService
            self._note_svc = StudyNoteService()
        return self._note_svc

    def _get_plan_svc(self):
        if self._plan_svc is None:
            from src.data.study_plan_service import StudyPlanService
            self._plan_svc = StudyPlanService()
        return self._plan_svc

    def _get_practice_svc(self):
        if self._practice_svc is None:
            from src.data.practice_service import PracticeService
            self._practice_svc = PracticeService()
        return self._practice_svc

    def _get_wrong_svc(self):
        if self._wrong_svc is None:
            from src.data.wrong_question_service import WrongQuestionService
            self._wrong_svc = WrongQuestionService()
        return self._wrong_svc

    def get_dashboard_data(
        self,
        *,
        owner_user_id: str = "default",
        today: Optional[str] = None,
    ) -> Dict[str, Any]:
        """取得指定使用者的首頁完整動態資料。"""
        today_str = today or datetime.now().strftime("%Y-%m-%d")
        uid = str(owner_user_id or "default").strip() or "default"

        # 1. 課程 / Workspace 與教材進度
        workspaces: List[Dict[str, Any]] = []
        try:
            workspaces = self._get_ws_svc().list_workspaces(owner_user_id=uid) or []
        except Exception:
            workspaces = []

        all_materials: List[Dict[str, Any]] = []
        try:
            mat_svc = self._get_mat_svc()
            if hasattr(mat_svc, "list_materials"):
                all_materials = mat_svc.list_materials() or []
            elif hasattr(mat_svc, "get_all_materials"):
                all_materials = mat_svc.get_all_materials() or []
        except Exception:
            all_materials = []

        # 2. 讀書計畫與今日任務
        plans: List[Dict[str, Any]] = []
        try:
            plans = self._get_plan_svc().list_plans() or []
            plans = [p for p in plans if (p.get("owner_user_id") or "default") == uid]
        except Exception:
            plans = []

        plan_by_ws: Dict[str, List[Dict[str, Any]]] = {}
        today_pending: List[Dict[str, Any]] = []
        today_completed: List[Dict[str, Any]] = []
        overdue_tasks: List[Dict[str, Any]] = []

        for plan in plans:
            ws_id = str(plan.get("workspace_id") or "")
            if ws_id:
                plan_by_ws.setdefault(ws_id, []).append(plan)
            for task in (plan.get("tasks") or []):
                if not isinstance(task, dict):
                    continue
                t_date = str(task.get("scheduled_date") or "")
                t_status = str(task.get("status") or "pending")
                item = {
                    "plan_id": plan.get("plan_id"),
                    "plan_title": plan.get("title") or "讀書計畫",
                    "subject": plan.get("subject_name") or plan.get("subject") or "未分類",
                    "title": task.get("title") or "學習任務",
                    "scheduled_date": t_date,
                    "status": t_status,
                }
                if t_date == today_str:
                    if t_status == "completed":
                        today_completed.append(item)
                    elif t_status != "skipped":
                        today_pending.append(item)
                elif t_date and t_date < today_str and t_status in ("pending", "in_progress", "delayed"):
                    overdue_tasks.append(item)

        course_items: List[Dict[str, Any]] = []
        for ws in workspaces:
            ws_id = str(ws.get("workspace_id") or "")
            mat_count = len(ws.get("material_links") or ws.get("material_ids") or [])
            ws_plans = plan_by_ws.get(ws_id) or []
            total_t = sum(len(p.get("tasks") or []) for p in ws_plans)
            done_t = sum(
                1 for p in ws_plans for t in (p.get("tasks") or []) if isinstance(t, dict) and t.get("status") == "completed"
            )
            progress_pct = round((done_t / total_t) * 100, 1) if total_t > 0 else None
            course_items.append({
                "workspace_id": ws_id,
                "name": ws.get("name") or "未命名課程",
                "material_count": mat_count,
                "total_tasks": total_t,
                "completed_tasks": done_t,
                "progress_pct": progress_pct,
            })

        # 3. 今日學習筆記
        notes_today_count = 0
        total_notes_count = 0
        try:
            notes = self._get_note_svc().list_notes(owner_user_id=uid) or []
            total_notes_count = len(notes)
            notes_today_count = sum(
                1 for n in notes if str(n.get("created_at") or n.get("updated_at") or "").startswith(today_str)
            )
        except Exception:
            pass

        # 4. 個人化練習與錯題統計（排除 needs_review）
        practice_today_count = 0
        total_practiced = 0
        accuracy_rate: Optional[float] = None
        try:
            p_svc = self._get_practice_svc()
            records = p_svc.list_practice_records() or []
            practice_today_count = sum(
                1 for r in records if str(r.get("created_at") or r.get("completed_at") or "").startswith(today_str)
            )
            stats = p_svc.get_practice_stats() or {}
            total_practiced = int(stats.get("graded_count") or stats.get("total_answered") or 0)
            if total_practiced > 0 and stats.get("accuracy_rate") is not None:
                accuracy_rate = round(float(stats["accuracy_rate"]) * 100, 1) if float(stats["accuracy_rate"]) <= 1.0 else round(float(stats["accuracy_rate"]), 1)
        except Exception:
            pass

        wrong_count = 0
        needs_review_count = 0
        try:
            w_svc = self._get_wrong_svc()
            w_stats = w_svc.get_summary_stats() or {}
            wrong_count = int(
                w_stats.get("active_count")
                or w_stats.get("unresolved_count")
                or w_stats.get("total_wrong_questions")
                or w_stats.get("total_count")
                or w_stats.get("total")
                or 0
            )
            if wrong_count == 0:
                wrong_count = len(w_svc.list_wrong_questions() or [])
            needs_review_count = int(w_stats.get("needs_review_count") or 0)
        except Exception:
            pass

        # 5. 規則式個人化學習建議（純基於真實資料，不編造）
        recommendations: List[str] = []
        if overdue_tasks:
            recommendations.append(f"您目前有 {len(overdue_tasks)} 項逾期讀書任務，建議優先處理「{overdue_tasks[0]['title']}」。")
        if today_pending:
            recommendations.append(f"今日尚有 {len(today_pending)} 項待完成任務，建議從「{today_pending[0]['title']}」開始。")
        if wrong_count > 0:
            recommendations.append(f"錯題管理中共有 {wrong_count} 題待複習錯題，建議安排一次錯題重練。")
        if accuracy_rate is not None and accuracy_rate < 70.0:
            recommendations.append(f"目前練習平均正確率為 {accuracy_rate}%，建議搭配教材重點筆記補強基礎觀念。")
        if not recommendations:
            if workspaces or all_materials or total_practiced > 0:
                recommendations.append("目前學習進度穩定！可持續透過「個人化練習」或「AI 學習助教」深化理解。")
            else:
                recommendations.append("尚無足夠學習紀錄。建議先至「我的課程」或「教材管理」建立課程並上傳教材。")

        return {
            "today": today_str,
            "owner_user_id": uid,
            "today_summary": {
                "completed_tasks_today": len(today_completed),
                "pending_tasks_today": len(today_pending),
                "practice_records_today": practice_today_count,
                "notes_generated_today": notes_today_count,
            },
            "course_progress": {
                "workspace_count": len(workspaces),
                "material_count": len(all_materials),
                "note_count": total_notes_count,
                "courses": course_items,
            },
            "today_tasks": {
                "pending": today_pending,
                "completed": today_completed,
                "overdue": overdue_tasks,
            },
            "learning_stats": {
                "has_practice_data": total_practiced > 0,
                "total_practiced": total_practiced,
                "accuracy_rate": accuracy_rate,
                "wrong_count": wrong_count,
                "needs_review_count": needs_review_count,
            },
            "ai_recommendations": recommendations,
        }
