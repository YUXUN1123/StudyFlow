# src/data/learning_diagnosis_service.py
"""StudyFlow — 學習診斷與知識弱點分析服務層（Phase A Step 3）

核心原則：
1. 100% 沿用既有 PracticeService、WrongQuestionService、WorkspaceService 與 MaterialService，
   絕不重複建立練習紀錄或錯題儲存系統，亦不改寫任何既有歷史作答或錯題資料。
2. 嚴格以實際存在且已完成批改的作答紀錄為依據：
   - needs_review 與 unassessed 紀錄絕不納入正確率分母或錯誤率計算（零污染守衛）。
   - 沒有作答紀錄的章節絕不判定為弱點。
   - 樣本不足（有效作答 < MIN_SAMPLES_FOR_DIAGNOSIS）一律標示「資料不足」，獨立分區呈現，不進行過度推論。
   - 缺少可靠章節或概念標記的紀錄，誠實標示為「待分類」，絕不捏造分類。
3. 可解釋的六類錯誤類型分類（以批改錯因、缺漏考點、使用者錯因與題型證據為依據；證據不足一律歸類「尚未確認」）。
4. 複合式優先複習排序（錯誤率 + 重複出錯 + 未掌握錯題 + 近期出錯），絕不只依錯題數排序。
5. 無需任何雲端 AI API 即可完整運作所有統計、錯誤分類、重複弱點偵測與趨勢分析；
   不同課程工作區（Workspace）與全域資料嚴格隔離。
"""

import copy
import re
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.data.material_service import MaterialService
from src.data.practice_service import (
    PracticeService,
    _is_completed_graded_record,
    _is_needs_review_record,
)
from src.data.taxonomy_models import make_scope_key, normalize_canonical_key
from src.data.taxonomy_resolver import TaxonomyResolver
from src.data.workspace_service import WorkspaceService
from src.data.wrong_question_service import WrongQuestionService


# ==================== 診斷常數與可信度閾值 ====================

MIN_SAMPLES_FOR_DIAGNOSIS = 3
SUFFICIENT_SAMPLES_THRESHOLD = 6
MIN_RECORDS_FOR_TREND = 4

UNCLASSIFIED_CHAPTER = "待分類（未標記章節）"
UNCLASSIFIED_CONCEPT = "待分類（未標記概念）"
UNCLASSIFIED_SUBJECT = "未指定科目"

ERROR_TYPE_ORDER: Tuple[str, ...] = (
    "concept_confusion",
    "formula_or_definition",
    "calculation_error",
    "question_misreading",
    "conceptual_gap",
    "unconfirmed",
)

ERROR_TYPE_LABELS: Dict[str, str] = {
    "conceptual_gap": "觀念理解不足",
    "formula_or_definition": "公式或定義不熟悉",
    "calculation_error": "計算錯誤",
    "question_misreading": "題意理解錯誤",
    "concept_confusion": "不同概念混淆",
    "unconfirmed": "尚未確認",
}

ERROR_TYPE_DESCRIPTIONS: Dict[str, str] = {
    "conceptual_gap": "核心觀念或原理說明不完整，批改指出缺漏關鍵概念。",
    "formula_or_definition": "公式套用、定理前提或符號定義不熟悉，導致推導或選答錯誤。",
    "calculation_error": "解題方向或概念大致正確，但在數值運算、比例轉換或符號計算出錯。",
    "question_misreading": "漏看題目限制條件、單位、反向問法或未回應題目指定問題。",
    "concept_confusion": "將兩個相近或相關概念混淆（例如互斥與獨立、條件機率與交集機率）。",
    "unconfirmed": "目前紀錄僅顯示答錯，尚無足夠錯因文字或步驟證據，故不強行猜測錯誤類型。",
}

# 規則式錯誤類型關鍵詞（依具體性由高到低檢查，須搭配真實證據欄位）
_CONFUSION_CUES = (
    "混淆", "搞混", "混用", "誤當", "誤認為", "誤把", "誤用為", "區分不清",
    "互斥與獨立", "條件機率與交集", "confus", "mix up", "mistook",
)
_FORMULA_CUES = (
    "公式", "定理", "法則", "定義", "符號", "分母", "正規化", "貝氏", "乘法法則",
    "未代入", "代錯公式", "公式錯誤", "背錯", "formula", "theorem", "definition", "rule",
)
_CALC_CUES = (
    "計算錯誤", "算錯", "數值錯誤", "運算錯誤", "四則", "小數點", "百分比", "進位",
    "正負號", "化簡錯誤", "約分", "數值不符", "計算過程", "calculation", "arithmetic", "numeric",
)
_MISREAD_CUES = (
    "題意", "看錯", "漏看", "沒看清楚", "誤解題目", "答非所問", "條件看錯", "單位",
    "反問", "求錯目標", "補事件漏算", "忘記取補", "misread", "misunderstood the question",
)
_CONCEPT_GAP_CUES = (
    "觀念", "概念", "原理", "理解不足", "缺少關鍵", "未說明", "解釋不清", "樣本空間",
    "邏輯錯誤", "推論錯誤", "前提條件", "conceptual", "missing key", "incomplete understanding",
)

# 僅為泛泛之選項不符提示（不足以推斷具體錯誤類型）
_GENERIC_MCQ_MISMATCH_PATTERNS = (
    re.compile(r"^所選選項.+與標準答案.+不符。?$"),
    re.compile(r"^是非題作答.+與標準答案.+不符。?$"),
    re.compile(r"^答案不正確。?$"),
)


def _norm_str(val: Any) -> str:
    return str(val or "").strip()


def _confidence_meta(attempt_count: int) -> Tuple[str, str, bool]:
    """依有效已完成批改作答數回傳 (confidence_level, confidence_label, is_sufficient_sample)"""
    if attempt_count <= 0:
        return "none", "尚無作答紀錄", False
    if attempt_count < MIN_SAMPLES_FOR_DIAGNOSIS:
        return (
            "insufficient",
            f"資料不足（僅 {attempt_count} 題，建議至少累積 {MIN_SAMPLES_FOR_DIAGNOSIS} 題）",
            False,
        )
    if attempt_count < SUFFICIENT_SAMPLES_THRESHOLD:
        return (
            "low_moderate",
            f"初步可診斷（{attempt_count} 題，持續練習可提升準確度）",
            True,
        )
    return "sufficient", f"資料充足（{attempt_count} 題）", True


def _extract_record_timestamp(rec: Dict[str, Any]) -> str:
    return (
        _norm_str(rec.get("answered_at"))
        or _norm_str(rec.get("completed_at"))
        or _norm_str(rec.get("created_at"))
        or _norm_str(rec.get("evaluated_at"))
        or ""
    )


def _extract_record_id(rec: Dict[str, Any]) -> str:
    return _norm_str(rec.get("practice_record_id") or rec.get("record_id"))


def _is_generic_mismatch_only(text: str) -> bool:
    s = _norm_str(text)
    if not s:
        return True
    return any(p.match(s) for p in _GENERIC_MCQ_MISMATCH_PATTERNS)


def classify_error_type(
    record: Dict[str, Any],
    wrong_item: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """依真實作答批改與錯題紀錄證據，判定可解釋之錯誤類型（證據不足回傳 unconfirmed）。

    絕不憑空猜測：
    - 若為答對或未評估，回傳 None（由呼叫端僅對確定答錯紀錄呼叫）。
    - 優先檢視具體錯因文字：grading_result.error_reasons、missing_key_points、
      grading_details（未達成之評分規準）、wrong_item.mistake_reason、self_eval_note、feedback。
    """
    grading = record.get("grading_result") if isinstance(record.get("grading_result"), dict) else {}
    q_type = _norm_str(record.get("question_type"))

    evidence_texts: List[str] = []
    # 1. AI 批改之明確錯誤原因
    for r in (grading.get("error_reasons") or []):
        s = _norm_str(r)
        if s and not _is_generic_mismatch_only(s):
            evidence_texts.append(s)

    # 2. 錯題本中手動填寫或累積之錯誤原因
    if isinstance(wrong_item, dict):
        mr = _norm_str(wrong_item.get("mistake_reason"))
        if mr and not _is_generic_mismatch_only(mr):
            evidence_texts.append(mr)
        for r in (wrong_item.get("error_reasons") or []):
            s = _norm_str(r)
            if s and not _is_generic_mismatch_only(s):
                evidence_texts.append(s)

    # 3. 使用者自評備註
    self_note = _norm_str(record.get("self_eval_note"))
    if self_note:
        evidence_texts.append(self_note)

    # 4. 缺少的關鍵概念 / 未達成評分規準
    missing_pts = [
        _norm_str(p)
        for p in (grading.get("missing_key_points") or [])
        if _norm_str(p)
    ]
    if isinstance(wrong_item, dict):
        for p in (wrong_item.get("missing_key_points") or []):
            sp = _norm_str(p)
            if sp and sp not in missing_pts:
                missing_pts.append(sp)
    for mp in missing_pts:
        evidence_texts.append(f"缺少關鍵點：{mp}")

    for det in (grading.get("grading_details") or []):
        if isinstance(det, dict) and det.get("met") is False:
            c_txt = _norm_str(det.get("comment") or det.get("criterion"))
            if c_txt:
                evidence_texts.append(c_txt)

    # 5. 批改回饋（僅當非單純模板句時加入）
    fb = _norm_str(grading.get("feedback"))
    if fb and not _is_generic_mismatch_only(fb):
        evidence_texts.append(fb)

    # 去重並保留順序
    dedup_evidence: List[str] = []
    seen_ev: Set[str] = set()
    for t in evidence_texts:
        if t not in seen_ev:
            seen_ev.add(t)
            dedup_evidence.append(t)

    combined_low = " ".join(dedup_evidence).lower()

    def _hit(cues: Sequence[str]) -> Optional[str]:
        for c in cues:
            if c in combined_low:
                return c
        return None

    # 依具體性順序判定（皆須有明確證據）
    matched_cue = _hit(_CONFUSION_CUES)
    if matched_cue:
        return {
            "error_type": "concept_confusion",
            "label": ERROR_TYPE_LABELS["concept_confusion"],
            "evidence": dedup_evidence[:3],
            "rule_note": f"依批改／錯因紀錄出現混淆特徵（「{matched_cue}」）歸類",
        }

    matched_cue = _hit(_MISREAD_CUES)
    if matched_cue:
        return {
            "error_type": "question_misreading",
            "label": ERROR_TYPE_LABELS["question_misreading"],
            "evidence": dedup_evidence[:3],
            "rule_note": f"依批改／錯因紀錄出現題意誤讀特徵（「{matched_cue}」）歸類",
        }

    matched_cue = _hit(_CALC_CUES)
    if matched_cue:
        return {
            "error_type": "calculation_error",
            "label": ERROR_TYPE_LABELS["calculation_error"],
            "evidence": dedup_evidence[:3],
            "rule_note": f"依批改／錯因紀錄出現數值／計算特徵（「{matched_cue}」）歸類",
        }

    matched_cue = _hit(_FORMULA_CUES)
    if matched_cue:
        return {
            "error_type": "formula_or_definition",
            "label": ERROR_TYPE_LABELS["formula_or_definition"],
            "evidence": dedup_evidence[:3],
            "rule_note": f"依批改／錯因紀錄出現公式／定義特徵（「{matched_cue}」）歸類",
        }

    matched_cue = _hit(_CONCEPT_GAP_CUES)
    if matched_cue:
        return {
            "error_type": "conceptual_gap",
            "label": ERROR_TYPE_LABELS["conceptual_gap"],
            "evidence": dedup_evidence[:3],
            "rule_note": f"依批改／錯因紀錄出現觀念缺漏特徵（「{matched_cue}」）歸類",
        }

    # 若明確有缺少關鍵考點（missing_key_points）-> 觀念理解不足（有明確結構化證據）
    if missing_pts:
        return {
            "error_type": "conceptual_gap",
            "label": ERROR_TYPE_LABELS["conceptual_gap"],
            "evidence": [f"缺少關鍵點：{p}" for p in missing_pts[:3]],
            "rule_note": "批改明確指出作答缺少關鍵概念要點",
        }

    # 計算題且批改方法含數值核對失敗（grading_method == numeric_mismatch / deterministic_numeric）
    g_method = _norm_str(grading.get("grading_method")).lower()
    if q_type == "計算題" and ("numeric" in g_method or "math" in g_method):
        return {
            "error_type": "calculation_error",
            "label": ERROR_TYPE_LABELS["calculation_error"],
            "evidence": dedup_evidence[:2] or ["計算題數值檢核結果與標準答案不符"],
            "rule_note": "計算題數值比對失敗且無其他觀念錯因標記",
        }

    # 無足夠具體錯因證據 -> 誠實歸類為「尚未確認」
    return {
        "error_type": "unconfirmed",
        "label": ERROR_TYPE_LABELS["unconfirmed"],
        "evidence": dedup_evidence[:2],
        "rule_note": "此題僅有答錯結果，缺少具體錯因或解題步驟證據，故標示為「尚未確認」",
    }


class LearningDiagnosisService:
    """學習診斷與知識弱點分析核心服務（嚴格實證、零污染、免 AI 即可獨立運作）"""

    def __init__(
        self,
        *,
        practice_service: Optional[PracticeService] = None,
        wrong_question_service: Optional[WrongQuestionService] = None,
        workspace_service: Optional[WorkspaceService] = None,
        taxonomy_service: Optional[Any] = None,
        materials_loader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    ) -> None:
        self.wrong_service = (
            wrong_question_service
            if wrong_question_service is not None
            else (
                practice_service.wrong_question_service
                if practice_service is not None
                else WrongQuestionService()
            )
        )
        self.workspace_service = (
            workspace_service if workspace_service is not None else WorkspaceService()
        )
        self.practice_service = (
            practice_service
            if practice_service is not None
            else PracticeService(
                wrong_question_service=self.wrong_service,
                workspace_service=self.workspace_service,
            )
        )
        self._taxonomy_service = (
            taxonomy_service
            if taxonomy_service is not None
            else getattr(self.practice_service, "_taxonomy_service", None)
        )
        self._materials_loader = (
            materials_loader if materials_loader is not None else MaterialService.get_all_materials
        )

    def set_taxonomy_service(self, taxonomy_service: Optional[Any]) -> None:
        """設定或替換共用 TaxonomyService（供 Phase B2-4 正式 ID 分組與彈性深度診斷使用）"""
        self._taxonomy_service = taxonomy_service

    # ==================== 可選診斷範圍查詢 ====================

    def list_available_scopes(self) -> Dict[str, Any]:
        """列出可供使用者選擇的課程工作區（Workspace）與全域科目清單（嚴格隔離不混用）"""
        workspaces: List[Dict[str, Any]] = []
        try:
            raw_ws = self.workspace_service.list_workspaces(
                include_deleted=False, include_archived=False
            )
        except Exception:
            raw_ws = []

        for ws in raw_ws:
            wid = _norm_str(ws.get("workspace_id"))
            name = _norm_str(ws.get("name"))
            if not wid or not name:
                continue
            workspaces.append({
                "workspace_id": wid,
                "name": name,
                "description": _norm_str(ws.get("description")),
            })

        # 全域科目來自全域練習紀錄、全域錯題與全站教材（絕不拉取任何 Workspace 私有紀錄）
        global_subjects: Set[str] = set()
        try:
            for r in self.practice_service.list_practice_records(global_only=True):
                s = _norm_str(r.get("subject"))
                if s:
                    global_subjects.add(s)
        except Exception:
            pass
        try:
            for w in self.wrong_service.list_wrong_questions(global_only=True):
                s = _norm_str(w.get("subject"))
                if s:
                    global_subjects.add(s)
        except Exception:
            pass
        try:
            for m in (self._materials_loader() or []):
                if isinstance(m, dict):
                    s = _norm_str(m.get("subject"))
                    if s:
                        global_subjects.add(s)
        except Exception:
            pass

        return {
            "workspaces": workspaces,
            "global_subjects": sorted(global_subjects),
        }

    # ==================== 內部輔助：章節與概念真實抽取 ====================

    def _build_materials_map(self) -> Dict[str, Dict[str, Any]]:
        mat_map: Dict[str, Dict[str, Any]] = {}
        try:
            for m in (self._materials_loader() or []):
                if isinstance(m, dict):
                    mid = _norm_str(m.get("material_id"))
                    if mid:
                        mat_map[mid] = m
        except Exception:
            pass
        return mat_map

    def _resolve_chapter_for_record(
        self,
        rec: Dict[str, Any],
        wrong_item: Optional[Dict[str, Any]],
        mat_map: Dict[str, Dict[str, Any]],
    ) -> Tuple[str, bool]:
        """從真實教材引用或題目章節欄位解析章節名稱；缺少可靠來源時回傳 UNCLASSIFIED_CHAPTER（絕不捏造）"""
        # 1. 直接檢查紀錄上的 chapter_name / chapter / unit 與錯題 chapter_name（若有）
        for field in ("chapter_name", "chapter", "unit"):
            val = _norm_str(rec.get(field))
            if val:
                return val, True
        rec_tax = rec.get("taxonomy") if isinstance(rec.get("taxonomy"), dict) else {}
        tax_ch = _norm_str(rec_tax.get("chapter_name"))
        if tax_ch:
            return tax_ch, True
        if isinstance(wrong_item, dict):
            w_ch = _norm_str(wrong_item.get("chapter_name"))
            if w_ch:
                return w_ch, True
            w_tax = wrong_item.get("taxonomy") if isinstance(wrong_item.get("taxonomy"), dict) else {}
            w_tax_ch = _norm_str(w_tax.get("chapter_name"))
            if w_tax_ch:
                return w_tax_ch, True

        # 2. 從 material_citations 對應 MaterialService 的真實 chapter / week
        citations = list(rec.get("material_citations") or [])
        if not citations and isinstance(wrong_item, dict):
            citations = list(wrong_item.get("material_sources") or [])
            snap = wrong_item.get("snapshot") if isinstance(wrong_item.get("snapshot"), dict) else {}
            if not citations:
                citations = list(snap.get("material_citations") or [])

        for cit in citations:
            if not isinstance(cit, dict):
                continue
            mid = _norm_str(cit.get("material_id"))
            if mid and mid in mat_map:
                mat = mat_map[mid]
                ch = _norm_str(mat.get("chapter"))
                if ch:
                    return ch, True
                wk = _norm_str(mat.get("week"))
                if wk:
                    return f"第 {wk} 週" if wk.isdigit() else wk, True
                # 若教材未填 chapter/week，不將任意頁碼偽裝成章節，除非教材標題含明確章節名稱
                title = _norm_str(mat.get("title") or mat.get("original_filename"))
                ch_m = re.search(r"(第\s*[0-9一二三四五六七八九十]+\s*[章節單元]|Ch(?:apter)?\.?\s*\d+)", title, re.IGNORECASE)
                if ch_m:
                    return ch_m.group(1).strip(), True

        # 3. 檢查錯題快照中的 section（若為明確章節名而非純頁碼）
        if isinstance(wrong_item, dict):
            snap = wrong_item.get("snapshot") if isinstance(wrong_item.get("snapshot"), dict) else {}
            sec = _norm_str(snap.get("section"))
            if sec and not re.fullmatch(r"第\s*\d+\s*頁", sec):
                return sec, True

        return UNCLASSIFIED_CHAPTER, False

    def _resolve_concepts_for_record(
        self,
        rec: Dict[str, Any],
        wrong_item: Optional[Dict[str, Any]],
    ) -> Tuple[List[str], bool]:
        """從真實練習紀錄、批改結果或錯題紀錄提取知識概念；無可靠標記時回傳 [UNCLASSIFIED_CONCEPT], False"""
        found: List[str] = []
        seen: Set[str] = set()

        def _add(raw_list: Any) -> None:
            if isinstance(raw_list, str):
                raw_list = [raw_list]
            if not isinstance(raw_list, list):
                return
            for item in raw_list:
                s = _norm_str(item)
                if s and s not in ("未分類", "未分類考點", "未知", "N/A") and s not in seen:
                    seen.add(s)
                    found.append(s)

        _add(rec.get("concepts"))
        grading = rec.get("grading_result") if isinstance(rec.get("grading_result"), dict) else {}
        _add(grading.get("concepts"))
        _add(grading.get("error_concept_tags"))

        if isinstance(wrong_item, dict):
            _add(wrong_item.get("concepts"))
            _add(wrong_item.get("topic"))
            snap = wrong_item.get("snapshot") if isinstance(wrong_item.get("snapshot"), dict) else {}
            _add(snap.get("concepts"))

        # 若為考古題且上面皆空，嘗試唯讀從原題查詢 primary_topic（若無則維持待分類）
        if not found and (rec.get("question_source") or "past_exam") == "past_exam":
            eid = _norm_str(rec.get("exam_id"))
            qid = _norm_str(rec.get("question_id"))
            if eid and qid:
                try:
                    q_obj = self.practice_service.resolve_question_for_display(eid, qid)
                    if isinstance(q_obj, dict):
                        _add(q_obj.get("concepts"))
                        _add(q_obj.get("primary_topic"))
                except Exception:
                    pass

        if found:
            return found, True
        return [UNCLASSIFIED_CONCEPT], False

    def _resolve_record_taxonomy(
        self,
        rec: Dict[str, Any],
        wrong_item: Optional[Dict[str, Any]],
        mat_map: Dict[str, Dict[str, Any]],
        resolver: TaxonomyResolver,
        scope_ws: Optional[str],
    ) -> Dict[str, Any]:
        """唯讀解析單筆作答紀錄的正式分類 ID 與名稱（絕不修改舊資料，亦絕不對未分類紀錄捏造分類）"""
        rec_tax = rec.get("taxonomy") if isinstance(rec.get("taxonomy"), dict) else {}
        w_tax = (
            wrong_item.get("taxonomy")
            if isinstance(wrong_item, dict) and isinstance(wrong_item.get("taxonomy"), dict)
            else {}
        )
        eff_ws = rec.get("workspace_id") if rec.get("workspace_id") is not None else scope_ws

        raw_sid = (
            _norm_str(rec.get("subject_id"))
            or _norm_str(rec_tax.get("subject_id"))
            or (_norm_str(wrong_item.get("subject_id")) if isinstance(wrong_item, dict) else "")
            or _norm_str(w_tax.get("subject_id"))
            or None
        )
        raw_subj = (
            _norm_str(rec.get("subject"))
            or _norm_str(rec_tax.get("subject_name"))
            or (_norm_str(wrong_item.get("subject")) if isinstance(wrong_item, dict) else "")
            or _norm_str(w_tax.get("subject_name"))
        )
        subj_res = resolver.resolve_subject(raw_subj, subject_id=raw_sid, workspace_id=eff_ws)
        subject_id = subj_res["subject_id"]
        subject_name = subj_res["subject_name"] or raw_subj or UNCLASSIFIED_SUBJECT
        subject_classified = bool(subject_id or (subject_name and subject_name != UNCLASSIFIED_SUBJECT))
        taxonomy_depth = subj_res.get("taxonomy_depth") or "simple"
        subject_group_key = (
            f"id:{subject_id}"
            if subject_id
            else f"name:{normalize_canonical_key(subject_name) or '__UNCLASSIFIED__'}"
        )

        # 章節解析（先正式 chapter_id，再既有實證章節名稱；絕不捏造）
        raw_chid = (
            _norm_str(rec.get("chapter_id"))
            or _norm_str(rec_tax.get("chapter_id"))
            or (_norm_str(wrong_item.get("chapter_id")) if isinstance(wrong_item, dict) else "")
            or _norm_str(w_tax.get("chapter_id"))
            or None
        )
        raw_ch_name, raw_ch_cls = self._resolve_chapter_for_record(rec, wrong_item, mat_map)
        ch_res = resolver.resolve_chapter(
            "" if not raw_ch_cls else raw_ch_name,
            subject_id=subject_id,
            chapter_id=raw_chid,
            workspace_id=eff_ws,
        )
        chapter_id = ch_res["chapter_id"]
        if chapter_id:
            chapter_name = ch_res["chapter_name"] or raw_ch_name
            chapter_classified = True
        elif raw_ch_cls:
            chapter_name = raw_ch_name
            chapter_classified = True
        else:
            chapter_name = UNCLASSIFIED_CHAPTER
            chapter_classified = False

        chapter_group_key = (
            f"chap_id:{chapter_id}"
            if chapter_id
            else (
                f"chap_name:{normalize_canonical_key(chapter_name)}"
                if chapter_classified
                else "__UNCLASSIFIED_CHAPTER__"
            )
        )

        # 知識概念解析（先正式 concept_ids，再實證概念名稱；同科目內去重，跨科徹底隔離）
        raw_cids: List[str] = []
        for src_list in (
            rec.get("concept_ids"),
            rec_tax.get("concept_ids"),
            wrong_item.get("concept_ids") if isinstance(wrong_item, dict) else None,
            w_tax.get("concept_ids"),
        ):
            if isinstance(src_list, list):
                for cid in src_list:
                    s = _norm_str(cid)
                    if s and s not in raw_cids:
                        raw_cids.append(s)

        raw_concepts, raw_concept_cls = self._resolve_concepts_for_record(rec, wrong_item)
        concept_entries: List[Dict[str, Any]] = []
        seen_ckeys: Set[str] = set()

        for cid in raw_cids:
            cres = resolver.resolve_concept("", subject_id=subject_id, concept_id=cid, workspace_id=eff_ws)
            if cres["concept_id"]:
                gkey = f"conc_id:{cres['concept_id']}"
                if gkey not in seen_ckeys:
                    seen_ckeys.add(gkey)
                    concept_entries.append({
                        "concept_id": cres["concept_id"],
                        "concept": cres["concept_name"],
                        "concept_group_key": gkey,
                        "is_classified": True,
                    })

        if raw_concept_cls:
            for cname in raw_concepts:
                cres = resolver.resolve_concept(cname, subject_id=subject_id, workspace_id=eff_ws)
                if cres["concept_id"]:
                    gkey = f"conc_id:{cres['concept_id']}"
                    disp = cres["concept_name"]
                    cid_val = cres["concept_id"]
                else:
                    gkey = f"conc_name:{normalize_canonical_key(cname)}"
                    disp = cname
                    cid_val = None
                if gkey not in seen_ckeys:
                    seen_ckeys.add(gkey)
                    concept_entries.append({
                        "concept_id": cid_val,
                        "concept": disp,
                        "concept_group_key": gkey,
                        "is_classified": True,
                    })

        if not concept_entries:
            concept_entries.append({
                "concept_id": None,
                "concept": UNCLASSIFIED_CONCEPT,
                "concept_group_key": "__UNCLASSIFIED_CONCEPT__",
                "is_classified": False,
            })

        return {
            "workspace_id": eff_ws,
            "scope_key": make_scope_key(eff_ws),
            "subject_id": subject_id,
            "subject": subject_name,
            "subject_classified": subject_classified,
            "subject_group_key": subject_group_key,
            "taxonomy_depth": taxonomy_depth,
            "chapter_id": chapter_id,
            "chapter": chapter_name,
            "chapter_classified": chapter_classified,
            "chapter_group_key": chapter_group_key,
            "concept_entries": concept_entries,
            "concepts": [c["concept"] for c in concept_entries],
            "concept_ids": [c["concept_id"] for c in concept_entries if c["concept_id"]],
            "concept_classified": any(c["is_classified"] for c in concept_entries),
        }

    def _collect_unattempted_material_chapters(
        self,
        *,
        workspace_id: Optional[str],
        subject: Optional[str],
        subject_id: Optional[str] = None,
        mat_map: Dict[str, Dict[str, Any]],
        attempted_chapter_keys: Set[Tuple[str, str]],
        resolver: Optional[TaxonomyResolver] = None,
    ) -> List[Dict[str, str]]:
        """列出範圍內教材已標註但「尚無作答紀錄」的章節（嚴格以「科目＋章節」複合鍵比對，不同科目同名章節絕不互相遮蔽）"""
        scoped_mats: List[Dict[str, Any]] = []
        if workspace_id:
            try:
                allowed = set(self.workspace_service.resolve_allowed_material_ids(workspace_id))
                scoped_mats = [m for mid, m in mat_map.items() if mid in allowed]
            except Exception:
                scoped_mats = []
        else:
            scoped_mats = list(mat_map.values())

        clean_subj = _norm_str(subject)
        clean_sid = _norm_str(subject_id) or None
        eff_resolver = resolver or TaxonomyResolver(self._taxonomy_service)
        unattempted: List[Dict[str, str]] = []
        seen_ch: Set[Tuple[str, str]] = set()
        for m in scoped_mats:
            m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
            m_sid = _norm_str(m.get("subject_id") or m_tax.get("subject_id")) or None
            m_subj_raw = _norm_str(m.get("subject") or m_tax.get("subject_name"))
            m_subj_res = eff_resolver.resolve_subject(m_subj_raw, subject_id=m_sid, workspace_id=workspace_id)
            m_subj = m_subj_res["subject_name"] or m_subj_raw or UNCLASSIFIED_SUBJECT
            m_sid_resolved = m_subj_res["subject_id"]

            if clean_sid or clean_subj:
                if not eff_resolver.is_subject_match(
                    subject_a=clean_subj,
                    subject_b=m_subj,
                    subject_id_a=clean_sid,
                    subject_id_b=m_sid_resolved,
                    workspace_id=workspace_id,
                ):
                    continue

            m_chid_raw = _norm_str(m.get("chapter_id") or m_tax.get("chapter_id")) or None
            ch_raw = _norm_str(m.get("chapter") or m_tax.get("chapter_name"))
            if not ch_raw and not m_chid_raw:
                continue
            ch_res = eff_resolver.resolve_chapter(
                ch_raw,
                subject_id=m_sid_resolved,
                chapter_id=m_chid_raw,
                workspace_id=workspace_id,
            )
            ch = ch_res["chapter_name"] or ch_raw
            m_chid = ch_res["chapter_id"]
            if not ch:
                continue

            subj_gkey = (
                f"id:{m_sid_resolved}"
                if m_sid_resolved
                else f"name:{normalize_canonical_key(m_subj) or '__UNCLASSIFIED__'}"
            )
            chap_gkey = (
                f"chap_id:{m_chid}"
                if m_chid
                else f"chap_name:{normalize_canonical_key(ch)}"
            )
            name_pair = (f"name:{normalize_canonical_key(m_subj)}", f"chap_name:{normalize_canonical_key(ch)}")
            if (subj_gkey, chap_gkey) in attempted_chapter_keys or name_pair in attempted_chapter_keys:
                continue

            dedup_key = (subj_gkey, chap_gkey)
            if dedup_key in seen_ch:
                continue
            seen_ch.add(dedup_key)
            unattempted.append({
                "subject": m_subj,
                "subject_id": m_sid_resolved,
                "chapter": ch,
                "chapter_id": m_chid,
                "material_title": _norm_str(m.get("title") or m.get("original_filename")),
                "note": "尚無作答紀錄（不列入弱點）",
            })
        unattempted.sort(key=lambda x: (x["subject"], x["chapter"]))
        return unattempted

    # ==================== 複合弱點優先分數與分級 ====================

    @staticmethod
    def _evaluate_bucket(
        *,
        bucket_key: str,
        bucket_type: str,
        subject: str,
        chapter: str,
        concept: str,
        is_classified: bool,
        enriched_records: List[Dict[str, Any]],
        wrong_items_by_ref: Dict[str, Dict[str, Any]],
        workspace_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        chapter_id: Optional[str] = None,
        concept_id: Optional[str] = None,
        taxonomy_depth: str = "simple",
    ) -> Dict[str, Any]:
        """計算單一章節或概念的完整診斷指標、可信度、錯誤類型與複合優先分數"""
        total = len(enriched_records)
        correct_cnt = sum(1 for er in enriched_records if er["is_correct"] is True)
        wrong_cnt = sum(1 for er in enriched_records if er["is_correct"] is False)
        accuracy = round((correct_cnt / total) * 100.0, 1) if total > 0 else None

        conf_level, conf_label, is_sufficient = _confidence_meta(total)

        # 收集來源練習紀錄、最近作答時間、相關錯題與重複出錯統計
        sorted_recs = sorted(
            enriched_records,
            key=lambda x: (x["timestamp"], x["record_id"]),
        )
        last_practiced_at = sorted_recs[-1]["timestamp"] if sorted_recs else ""
        last_was_wrong = (sorted_recs[-1]["is_correct"] is False) if sorted_recs else False

        source_record_ids = [er["record_id"] for er in reversed(sorted_recs) if er["record_id"]]

        # 統計同一 question_ref 的答錯次數以及錯題本關聯狀態
        wrong_attempts_by_qref: Dict[str, int] = defaultdict(int)
        related_wrong_ids: List[str] = []
        seen_wids: Set[str] = set()
        unresolved_wrong_refs: Set[str] = set()
        repeated_qref_set: Set[str] = set()

        error_type_counts: Dict[str, int] = defaultdict(int)
        error_evidences: Dict[str, List[str]] = defaultdict(list)

        for er in sorted_recs:
            qref = er["question_ref"]
            w_item = wrong_items_by_ref.get(qref)
            if w_item is not None:
                wid = _norm_str(w_item.get("wrong_id"))
                if wid and wid not in seen_wids:
                    seen_wids.add(wid)
                    related_wrong_ids.append(wid)
                if w_item.get("status") in ("待複習", "複習中"):
                    unresolved_wrong_refs.add(qref)
                if int(w_item.get("wrong_count", 0)) >= 2:
                    repeated_qref_set.add(qref)

            if er["is_correct"] is False:
                wrong_attempts_by_qref[qref] += 1
                if wrong_attempts_by_qref[qref] >= 2:
                    repeated_qref_set.add(qref)
                err_info = er["error_info"]
                etype = err_info["error_type"]
                error_type_counts[etype] += 1
                for ev in err_info.get("evidence") or []:
                    if ev and ev not in error_evidences[etype] and len(error_evidences[etype]) < 3:
                        error_evidences[etype].append(ev)

        # 重複出錯判定：同一概念／章節答錯 >= 2 次，或包含同一題重複答錯 >= 2 次
        repeated_question_count = len(repeated_qref_set)
        is_repeated_weakness = (wrong_cnt >= 2) or (repeated_question_count >= 1)

        # 整理該項目的錯誤類型分布
        error_types_list: List[Dict[str, Any]] = []
        for et in ERROR_TYPE_ORDER:
            cnt = error_type_counts.get(et, 0)
            if cnt > 0:
                error_types_list.append({
                    "error_type": et,
                    "label": ERROR_TYPE_LABELS[et],
                    "count": cnt,
                    "percentage": round((cnt / wrong_cnt) * 100.0, 1) if wrong_cnt > 0 else 0.0,
                    "evidence": error_evidences.get(et, []),
                })
        error_types_list.sort(key=lambda x: (-x["count"], ERROR_TYPE_ORDER.index(x["error_type"])))
        primary_error_type = (
            error_types_list[0]["error_type"] if error_types_list else None
        )
        primary_error_label = (
            error_types_list[0]["label"] if error_types_list else "無答錯紀錄"
        )

        # 診斷狀態與複合優先分數（絕不只依錯題數排序）
        if not is_sufficient:
            diagnosis_status = "insufficient"
            priority_score = 0.0
            diagnosis_reason = (
                f"有效作答僅 {total} 題（未達 {MIN_SAMPLES_FOR_DIAGNOSIS} 題診斷門檻），"
                "標示為資料不足，建議完成更多練習後再判斷是否為持續弱點。"
            )
        else:
            err_rate = wrong_cnt / float(total)
            # 1. 錯誤率權重（最高 40 分）
            score_err_rate = err_rate * 40.0
            # 2. 重複出錯權重（最高 25 分）：區分單次偶發失誤 vs 持續反覆出錯
            repeat_ratio = min(1.0, (repeated_question_count * 0.5) + (0.5 if wrong_cnt >= 2 else 0.0))
            score_repeat = repeat_ratio * 25.0 if wrong_cnt > 0 else 0.0
            # 3. 未掌握錯題比例（最高 20 分）
            unresolved_ratio = (
                len(unresolved_wrong_refs) / float(max(1, len(related_wrong_ids)))
                if related_wrong_ids
                else (1.0 if wrong_cnt > 0 else 0.0)
            )
            score_unresolved = unresolved_ratio * 20.0 if wrong_cnt > 0 else 0.0
            # 4. 近期表現權重（最高 15 分）：最近一次仍答錯或後半段答對率低於前半段
            half = max(1, total // 2)
            early_acc = sum(1 for x in sorted_recs[:half] if x["is_correct"]) / float(half)
            late_recs = sorted_recs[half:]
            late_acc = (
                sum(1 for x in late_recs if x["is_correct"]) / float(len(late_recs))
                if late_recs
                else early_acc
            )
            recency_factor = (0.6 if last_was_wrong else 0.0) + (0.4 if late_acc < early_acc else 0.0)
            score_recency = recency_factor * 15.0

            priority_score = round(score_err_rate + score_repeat + score_unresolved + score_recency, 1)

            if accuracy is not None and (
                accuracy < 60.0 or (accuracy < 75.0 and is_repeated_weakness and len(unresolved_wrong_refs) > 0)
            ):
                diagnosis_status = "weakness"
            elif accuracy is not None and (accuracy < 80.0 or len(unresolved_wrong_refs) > 0):
                diagnosis_status = "needs_attention"
            else:
                diagnosis_status = "mastered"

            reason_parts = [f"答對率 {accuracy:.1f}%（{correct_cnt}/{total}）"]
            if repeated_question_count > 0:
                reason_parts.append(f"含 {repeated_question_count} 題重複出錯")
            elif wrong_cnt >= 2:
                reason_parts.append(f"累計答錯 {wrong_cnt} 次")
            if unresolved_wrong_refs:
                reason_parts.append(f"{len(unresolved_wrong_refs)} 題尚待複習")
            if last_was_wrong:
                reason_parts.append("最近一次作答仍答錯")
            if primary_error_type is not None:
                reason_parts.append(f"主要錯誤類型：{primary_error_label}")
            diagnosis_reason = "；".join(reason_parts)

        return {
            "item_key": bucket_key,
            "item_type": bucket_type,
            "workspace_id": workspace_id,
            "subject": subject,
            "subject_id": subject_id,
            "chapter": chapter,
            "chapter_id": chapter_id,
            "concept": concept,
            "concept_id": concept_id,
            "taxonomy_depth": taxonomy_depth,
            "is_classified": is_classified,
            "attempt_count": total,
            "correct_count": correct_cnt,
            "wrong_count": wrong_cnt,
            "accuracy_rate": accuracy,
            "repeated_question_count": repeated_question_count,
            "is_repeated_weakness": is_repeated_weakness,
            "unresolved_wrong_count": len(unresolved_wrong_refs),
            "error_types": error_types_list,
            "primary_error_type": primary_error_type,
            "primary_error_label": primary_error_label,
            "source_record_ids": source_record_ids,
            "related_wrong_ids": related_wrong_ids,
            "last_practiced_at": last_practiced_at,
            "last_was_wrong": last_was_wrong,
            "confidence_level": conf_level,
            "confidence_label": conf_label,
            "is_sufficient_sample": is_sufficient,
            "diagnosis_status": diagnosis_status,
            "priority_score": priority_score,
            "diagnosis_reason": diagnosis_reason,
        }

    # ==================== 近期學習表現變化分析 ====================

    @staticmethod
    def _compute_recent_trend(enriched_completed: List[Dict[str, Any]]) -> Dict[str, Any]:
        """依時間順序比較前期與近期答對率，不足 MIN_RECORDS_FOR_TREND 時誠實標示資料不足"""
        ordered = sorted(
            enriched_completed,
            key=lambda x: (x["timestamp"], x["record_id"]),
        )
        n = len(ordered)
        recent_slice = [
            {
                "record_id": x["record_id"],
                "subject": x["subject"],
                "chapter": x["chapter"],
                "concepts": list(x["concepts"]),
                "question_type": x["question_type"],
                "is_correct": x["is_correct"],
                "error_type_label": x["error_info"]["label"] if x["is_correct"] is False else None,
                "answered_at": x["timestamp"],
            }
            for x in reversed(ordered[-8:])
        ]

        if n < MIN_RECORDS_FOR_TREND:
            return {
                "status": "insufficient_data",
                "label": "資料不足（尚無法評估趨勢）",
                "total_evaluated": n,
                "early_count": 0,
                "recent_count": n,
                "early_accuracy": None,
                "recent_accuracy": (
                    round(sum(1 for x in ordered if x["is_correct"]) / float(n) * 100.0, 1)
                    if n > 0
                    else None
                ),
                "delta_pct": None,
                "summary": (
                    f"目前僅有 {n} 筆已完成批改的有效作答（至少需 {MIN_RECORDS_FOR_TREND} 筆才可比較前期與近期表現變化）。"
                ),
                "recent_records": recent_slice,
            }

        recent_n = min(5, n // 2)
        recent_group = ordered[-recent_n:]
        early_group = ordered[:-recent_n]

        early_acc = round(
            sum(1 for x in early_group if x["is_correct"]) / float(len(early_group)) * 100.0, 1
        )
        recent_acc = round(
            sum(1 for x in recent_group if x["is_correct"]) / float(len(recent_group)) * 100.0, 1
        )
        delta = round(recent_acc - early_acc, 1)

        if delta >= 10.0:
            status = "improving"
            label = "近期表現進步"
            summary = f"最近 {len(recent_group)} 題答對率為 {recent_acc:.1f}%，較前期（{len(early_group)} 題，{early_acc:.1f}%）提升 {delta:+.1f}%。"
        elif delta <= -10.0:
            status = "declining"
            label = "近期表現下滑"
            summary = f"最近 {len(recent_group)} 題答對率為 {recent_acc:.1f}%，較前期（{len(early_group)} 題，{early_acc:.1f}%）下降 {delta:+.1f}%，建議優先回顧近期錯題。"
        else:
            status = "stable"
            label = "近期表現持平"
            summary = f"最近 {len(recent_group)} 題答對率為 {recent_acc:.1f}%，與前期（{len(early_group)} 題，{early_acc:.1f}%）相差 {delta:+.1f}%，表現相對穩定。"

        return {
            "status": status,
            "label": label,
            "total_evaluated": n,
            "early_count": len(early_group),
            "recent_count": len(recent_group),
            "early_accuracy": early_acc,
            "recent_accuracy": recent_acc,
            "delta_pct": delta,
            "summary": summary,
            "recent_records": recent_slice,
        }

    # ==================== 主診斷入口 ====================

    def diagnose(
        self,
        *,
        workspace_id: Optional[str] = None,
        subject: Optional[str] = None,
        subject_id: Optional[str] = None,
        global_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """針對指定課程工作區或全域科目產出完整、可解釋、零污染之學習診斷報告（支援正式 ID 無碰撞分組與 simple/chapter/full 彈性深度）。

        隔離保證：
        - 指定 workspace_id 時：嚴格僅讀取 workspace_id == ws_id 之練習紀錄與錯題（絕不混入全域或他課程）。
        - 未指定 workspace_id（global_only=True 或預設 None）：嚴格僅讀取 workspace_id is None 之全域資料。
        """
        clean_ws = _norm_str(workspace_id) or None
        clean_subj = _norm_str(subject) or None
        clean_sid = _norm_str(subject_id) or None
        effective_global_only = (clean_ws is None) if global_only is None else bool(global_only)
        resolver = TaxonomyResolver(self._taxonomy_service)

        if clean_sid and not clean_subj:
            s_res = resolver.resolve_subject("", subject_id=clean_sid, workspace_id=clean_ws)
            if s_res.get("subject_name"):
                clean_subj = s_res["subject_name"]

        ws_name = ""
        if clean_ws is not None:
            effective_global_only = False
            try:
                ws_bundle = self.workspace_service.get_workspace(clean_ws)
                if ws_bundle and isinstance(ws_bundle.get("workspace"), dict):
                    ws_name = _norm_str(ws_bundle["workspace"].get("name"))
            except Exception:
                ws_name = ""
            scope_label = f"課程工作區：{ws_name or clean_ws[:8]}"
            if clean_subj:
                scope_label = f"{scope_label} · {clean_subj}"
            scope_type = "workspace"
        else:
            scope_type = "global"
            scope_label = f"全域學習：{clean_subj}" if clean_subj else "全域學習（全部科目）"

        # 1. 讀取範圍內練習紀錄與錯題紀錄（嚴格隔離；支援 subject_id）
        raw_records = self.practice_service.list_practice_records(
            subject=clean_subj,
            subject_id=clean_sid,
            workspace_id=clean_ws,
            global_only=effective_global_only,
        )
        raw_wrongs = self.wrong_service.list_wrong_questions(
            subject=clean_subj,
            subject_id=clean_sid,
            workspace_id=clean_ws,
            global_only=effective_global_only,
        )
        mat_map = self._build_materials_map()

        wrong_by_ref: Dict[str, Dict[str, Any]] = {}
        wrong_by_id: Dict[str, Dict[str, Any]] = {}
        for w in raw_wrongs:
            qref = _norm_str(w.get("question_ref"))
            wid = _norm_str(w.get("wrong_id"))
            if qref:
                wrong_by_ref[qref] = w
            if wid:
                wrong_by_id[wid] = w

        # 2. 分離已完成批改紀錄 vs needs_review vs unassessed（零污染守衛）
        completed_raw: List[Dict[str, Any]] = []
        needs_review_count = 0
        unassessed_count = 0
        for rec in raw_records:
            if _is_needs_review_record(rec):
                needs_review_count += 1
            elif _is_completed_graded_record(rec):
                completed_raw.append(rec)
            else:
                unassessed_count += 1

        # 3. 逐筆對齊章節、概念與錯誤類型（嚴格實證，無則標記待分類／尚未確認）
        enriched: List[Dict[str, Any]] = []
        records_by_id: Dict[str, Dict[str, Any]] = {}
        seen_record_qrefs: Set[str] = set()

        for rec in completed_raw:
            rid = _extract_record_id(rec)
            qref = _norm_str(rec.get("question_ref"))
            if qref:
                seen_record_qrefs.add(qref)
            w_item = wrong_by_ref.get(qref)
            tax_view = self._resolve_record_taxonomy(rec, w_item, mat_map, resolver, clean_ws)
            is_corr = bool(rec.get("is_correct") is True)
            err_info = None if is_corr else classify_error_type(rec, w_item)
            ts = _extract_record_timestamp(rec)

            entry = {
                "record_id": rid,
                "question_ref": qref,
                "workspace_id": tax_view["workspace_id"],
                "scope_key": tax_view["scope_key"],
                "subject": tax_view["subject"],
                "subject_id": tax_view["subject_id"],
                "subject_classified": tax_view["subject_classified"],
                "subject_group_key": tax_view["subject_group_key"],
                "taxonomy_depth": tax_view["taxonomy_depth"],
                "chapter": tax_view["chapter"],
                "chapter_id": tax_view["chapter_id"],
                "chapter_classified": tax_view["chapter_classified"],
                "chapter_group_key": tax_view["chapter_group_key"],
                "concepts": tax_view["concepts"],
                "concept_ids": tax_view["concept_ids"],
                "concept_entries": tax_view["concept_entries"],
                "concept_classified": tax_view["concept_classified"],
                "question_type": _norm_str(rec.get("question_type")) or "其他／待確認",
                "question_source": _norm_str(rec.get("question_source")) or "past_exam",
                "is_correct": is_corr,
                "error_info": err_info,
                "timestamp": ts,
                "wrong_id": _norm_str(w_item.get("wrong_id")) if w_item else None,
            }
            enriched.append(entry)
            if rid:
                records_by_id[rid] = {
                    **entry,
                    "user_answer": rec.get("user_answer"),
                    "score": rec.get("score"),
                    "max_score": rec.get("max_score"),
                    "grading_mode": rec.get("grading_mode"),
                }

        # 檢查是否存在僅在錯題本手動登錄、但練習紀錄中無對應作答紀錄的錯題（誠實保留不灌水作答次數）
        unlinked_wrongs: List[Dict[str, Any]] = []
        for w in raw_wrongs:
            qref = _norm_str(w.get("question_ref"))
            if qref and qref not in seen_record_qrefs:
                unlinked_wrongs.append({
                    "wrong_id": _norm_str(w.get("wrong_id")),
                    "question_ref": qref,
                    "subject": _norm_str(w.get("subject")) or UNCLASSIFIED_SUBJECT,
                    "topic": _norm_str(w.get("topic")) or UNCLASSIFIED_CONCEPT,
                    "wrong_count": int(w.get("wrong_count", 1)),
                    "status": _norm_str(w.get("status")) or "待複習",
                    "mistake_reason": _norm_str(w.get("mistake_reason")),
                    "last_wrong_at": _norm_str(w.get("last_wrong_at") or w.get("updated_at")),
                })

        # 4. 整體總覽
        total_evaluated = len(enriched)
        total_correct = sum(1 for x in enriched if x["is_correct"])
        total_wrong = total_evaluated - total_correct
        overall_acc = round((total_correct / float(total_evaluated)) * 100.0, 1) if total_evaluated > 0 else None
        ov_conf_level, ov_conf_label, ov_sufficient = _confidence_meta(total_evaluated)

        wrong_status_counts = {"待複習": 0, "複習中": 0, "已掌握": 0}
        for w in raw_wrongs:
            st = _norm_str(w.get("status"))
            if st in wrong_status_counts:
                wrong_status_counts[st] += 1

        if total_evaluated == 0:
            ov_summary = (
                "目前此範圍尚無已完成批改的練習紀錄，無法進行知識弱點診斷。請先前往「個人化練習」完成作答。"
            )
        elif not ov_sufficient:
            ov_summary = (
                f"目前僅累積 {total_evaluated} 題有效作答（答對率 {overall_acc:.1f}%），屬於樣本不足狀態；"
                f"建議至少累積 {MIN_SAMPLES_FOR_DIAGNOSIS} 題以上以獲得具參考價值的弱點診斷。"
            )
        else:
            ov_summary = (
                f"共分析 {total_evaluated} 筆已完成批改之作答紀錄，整體答對率 {overall_acc:.1f}%（答對 {total_correct}、答錯 {total_wrong}）；"
                f"關聯錯題共 {len(raw_wrongs)} 題（待複習 {wrong_status_counts['待複習']}、複習中 {wrong_status_counts['複習中']}、已掌握 {wrong_status_counts['已掌握']}）。"
            )

        overview = {
            "total_raw_records": len(raw_records),
            "completed_graded_count": total_evaluated,
            "correct_count": total_correct,
            "wrong_count": total_wrong,
            "accuracy_rate": overall_acc,
            "needs_review_excluded": needs_review_count,
            "unassessed_excluded": unassessed_count,
            "wrong_book_total": len(raw_wrongs),
            "wrong_status_counts": wrong_status_counts,
            "unlinked_wrong_count": len(unlinked_wrongs),
            "confidence_level": ov_conf_level,
            "confidence_label": ov_conf_label,
            "is_sufficient_sample": ov_sufficient,
            "summary": ov_summary,
        }

        # 5. 各科目整體表現（依 scope_key + subject_group_key 正式 ID 分組，絕不跨 Workspace 混算）
        subj_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for er in enriched:
            subj_groups[(er["scope_key"], er["subject_group_key"])].append(er)

        subject_breakdown: List[Dict[str, Any]] = []
        for (sc_key, sg_key), s_recs in sorted(subj_groups.items()):
            rep = s_recs[0]
            s_name = rep["subject"]
            s_id = rep["subject_id"]
            s_depth = rep["taxonomy_depth"]
            b_key = f"subject::{s_id}" if s_id else f"subject::{s_name}"
            s_item = self._evaluate_bucket(
                bucket_key=b_key,
                bucket_type="subject",
                subject=s_name,
                chapter="",
                concept="",
                is_classified=bool(rep["subject_classified"]),
                enriched_records=s_recs,
                wrong_items_by_ref=wrong_by_ref,
                workspace_id=rep["workspace_id"],
                subject_id=s_id,
                taxonomy_depth=s_depth,
            )
            subject_breakdown.append(s_item)
        subject_breakdown.sort(key=lambda x: (-x["attempt_count"], x["subject"]))

        # 6. 各章節表現（按 scope_key + subject_group_key + chapter_group_key 分組，不同科目同名章節絕不合併）
        chapter_groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
        chapter_classified_map: Dict[Tuple[str, str, str], bool] = {}
        attempted_chapter_keys: Set[Tuple[str, str]] = set()
        for er in enriched:
            key = (er["scope_key"], er["subject_group_key"], er["chapter_group_key"])
            chapter_groups[key].append(er)
            chapter_classified_map[key] = chapter_classified_map.get(key, False) or er["chapter_classified"]
            if er["chapter_classified"]:
                attempted_chapter_keys.add((er["subject_group_key"], er["chapter_group_key"]))
                attempted_chapter_keys.add((
                    f"name:{normalize_canonical_key(er['subject'])}",
                    f"chap_name:{normalize_canonical_key(er['chapter'])}",
                ))

        chapter_performance: List[Dict[str, Any]] = []
        for (sc_key, sg_key, cg_key), ch_recs in sorted(chapter_groups.items()):
            rep = ch_recs[0]
            s_name = rep["subject"]
            s_id = rep["subject_id"]
            ch_name = rep["chapter"]
            ch_id = rep["chapter_id"]
            is_cls = chapter_classified_map[(sc_key, sg_key, cg_key)]
            b_key = (
                f"chapter::{s_id or s_name}::{ch_id or ch_name}"
                if (s_id or ch_id)
                else f"chapter::{s_name}::{ch_name}"
            )
            ch_item = self._evaluate_bucket(
                bucket_key=b_key,
                bucket_type="chapter",
                subject=s_name,
                chapter=ch_name,
                concept="",
                is_classified=is_cls,
                enriched_records=ch_recs,
                wrong_items_by_ref=wrong_by_ref,
                workspace_id=rep["workspace_id"],
                subject_id=s_id,
                chapter_id=ch_id,
                taxonomy_depth=rep["taxonomy_depth"],
            )
            chapter_performance.append(ch_item)
        chapter_performance.sort(
            key=lambda x: (
                0 if (x["is_sufficient_sample"] and x["is_classified"]) else (1 if x["is_classified"] else 2),
                -x["priority_score"],
                x["accuracy_rate"] if x["accuracy_rate"] is not None else 999.0,
                x["chapter"],
            )
        )

        # 7. 各知識概念表現（按 scope_key + subject_group_key + concept_group_key 分組，跨科同名概念絕不合併）
        concept_groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
        concept_meta_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for er in enriched:
            for ce in er["concept_entries"]:
                key = (er["scope_key"], er["subject_group_key"], ce["concept_group_key"])
                concept_groups[key].append(er)
                if key not in concept_meta_map:
                    concept_meta_map[key] = {
                        "concept": ce["concept"],
                        "concept_id": ce["concept_id"],
                        "is_classified": ce["is_classified"],
                    }
                else:
                    concept_meta_map[key]["is_classified"] = (
                        concept_meta_map[key]["is_classified"] or ce["is_classified"]
                    )

        concept_performance: List[Dict[str, Any]] = []
        for (sc_key, sg_key, cog_key), c_recs in sorted(concept_groups.items()):
            rep = c_recs[0]
            c_meta = concept_meta_map[(sc_key, sg_key, cog_key)]
            s_name = rep["subject"]
            s_id = rep["subject_id"]
            c_name = c_meta["concept"]
            c_id = c_meta["concept_id"]
            is_cls = c_meta["is_classified"]
            # 找出該概念對應的主要章節（同時保留 chapter_id，若皆無則為 UNCLASSIFIED_CHAPTER）
            ch_freq: Dict[Tuple[Optional[str], str], int] = defaultdict(int)
            for cr in c_recs:
                if cr["chapter_classified"]:
                    ch_freq[(cr["chapter_id"], cr["chapter"])] += 1
            if ch_freq:
                best_ch_id, best_ch = max(ch_freq.items(), key=lambda kv: (kv[1], kv[0][1]))[0]
            else:
                best_ch_id, best_ch = None, UNCLASSIFIED_CHAPTER

            b_key = (
                f"concept::{s_id or s_name}::{c_id or c_name}"
                if (s_id or c_id)
                else f"concept::{s_name}::{c_name}"
            )
            c_item = self._evaluate_bucket(
                bucket_key=b_key,
                bucket_type="concept",
                subject=s_name,
                chapter=best_ch,
                concept=c_name,
                is_classified=is_cls,
                enriched_records=c_recs,
                wrong_items_by_ref=wrong_by_ref,
                workspace_id=rep["workspace_id"],
                subject_id=s_id,
                chapter_id=best_ch_id,
                concept_id=c_id,
                taxonomy_depth=rep["taxonomy_depth"],
            )
            concept_performance.append(c_item)

        concept_performance.sort(
            key=lambda x: (
                0 if (x["is_sufficient_sample"] and x["is_classified"]) else (1 if x["is_classified"] else 2),
                -x["priority_score"],
                x["accuracy_rate"] if x["accuracy_rate"] is not None else 999.0,
                x["concept"],
            )
        )

        # 8. 常見錯誤類型統計（僅統計確定答錯之紀錄）
        err_agg: Dict[str, Dict[str, Any]] = {
            et: {
                "error_type": et,
                "label": ERROR_TYPE_LABELS[et],
                "description": ERROR_TYPE_DESCRIPTIONS[et],
                "count": 0,
                "percentage": 0.0,
                "evidence_samples": [],
                "source_record_ids": [],
                "related_wrong_ids": [],
            }
            for et in ERROR_TYPE_ORDER
        }
        for er in enriched:
            if er["is_correct"] is False and er["error_info"] is not None:
                et = er["error_info"]["error_type"]
                slot = err_agg[et]
                slot["count"] += 1
                if er["record_id"]:
                    slot["source_record_ids"].append(er["record_id"])
                if er["wrong_id"] and er["wrong_id"] not in slot["related_wrong_ids"]:
                    slot["related_wrong_ids"].append(er["wrong_id"])
                for ev in er["error_info"].get("evidence") or []:
                    if ev and ev not in slot["evidence_samples"] and len(slot["evidence_samples"]) < 4:
                        slot["evidence_samples"].append(ev)

        error_type_summary: List[Dict[str, Any]] = []
        for et in ERROR_TYPE_ORDER:
            slot = err_agg[et]
            if slot["count"] > 0:
                slot["percentage"] = round((slot["count"] / float(total_wrong)) * 100.0, 1) if total_wrong > 0 else 0.0
                error_type_summary.append(slot)
        error_type_summary.sort(key=lambda x: (-x["count"], ERROR_TYPE_ORDER.index(x["error_type"])))

        # 9. 重複出錯的知識概念清單
        repeated_weaknesses = [
            c for c in concept_performance
            if c["is_classified"] and c["is_repeated_weakness"]
        ]
        repeated_weaknesses.sort(
            key=lambda x: (
                -x["repeated_question_count"],
                -x["wrong_count"],
                -x["priority_score"],
                x["concept"],
            )
        )

        # 10. 近期表現變化
        recent_trend = self._compute_recent_trend(enriched)

        # 11. 三區清楚分離：足夠資料之優先複習項目 / 樣本不足項目 / 尚未分類項目
        priority_review_items: List[Dict[str, Any]] = []
        for item in concept_performance:
            if not item["is_classified"] or not item["is_sufficient_sample"]:
                continue
            if item["diagnosis_status"] in ("weakness", "needs_attention") or item["wrong_count"] > 0:
                entry = copy.deepcopy(item)
                entry["target_payload"] = {
                    "workspace_id": clean_ws,
                    "subject": item["subject"] if item["subject"] != UNCLASSIFIED_SUBJECT else "",
                    "subject_id": item.get("subject_id"),
                    "chapter_id": item.get("chapter_id"),
                    "concept_id": item.get("concept_id"),
                    "unit_or_concept": item["concept"],
                    "chapter": item["chapter"] if item["chapter"] != UNCLASSIFIED_CHAPTER else "",
                    "related_wrong_ids": list(item["related_wrong_ids"]),
                }
                priority_review_items.append(entry)

        # 若無已分類且資料充足之概念，退而檢查已分類且資料充足之章節（支援 chapter 模式，絕不捏造概念）
        if not priority_review_items:
            for item in chapter_performance:
                if not item["is_classified"] or not item["is_sufficient_sample"]:
                    continue
                if item["diagnosis_status"] in ("weakness", "needs_attention") or item["wrong_count"] > 0:
                    entry = copy.deepcopy(item)
                    entry["target_payload"] = {
                        "workspace_id": clean_ws,
                        "subject": item["subject"] if item["subject"] != UNCLASSIFIED_SUBJECT else "",
                        "subject_id": item.get("subject_id"),
                        "chapter_id": item.get("chapter_id"),
                        "concept_id": None,
                        "unit_or_concept": item["chapter"],
                        "chapter": item["chapter"],
                        "related_wrong_ids": list(item["related_wrong_ids"]),
                    }
                    priority_review_items.append(entry)

        # 若為 simple 模式（僅有科目而無章節／概念），仍提供科目層級之優先複習診斷（不強迫建立章節或概念）
        if not priority_review_items:
            for item in subject_breakdown:
                if not item["is_classified"] or not item["is_sufficient_sample"]:
                    continue
                if item["diagnosis_status"] in ("weakness", "needs_attention") or item["wrong_count"] > 0:
                    entry = copy.deepcopy(item)
                    entry["target_payload"] = {
                        "workspace_id": clean_ws,
                        "subject": item["subject"] if item["subject"] != UNCLASSIFIED_SUBJECT else "",
                        "subject_id": item.get("subject_id"),
                        "chapter_id": None,
                        "concept_id": None,
                        "unit_or_concept": "",
                        "chapter": "",
                        "related_wrong_ids": list(item["related_wrong_ids"]),
                    }
                    priority_review_items.append(entry)

        priority_review_items.sort(
            key=lambda x: (
                -x["priority_score"],
                x["accuracy_rate"] if x["accuracy_rate"] is not None else 999.0,
                -x["wrong_count"],
                x["item_key"],
            )
        )

        insufficient_data_items = [
            c for c in concept_performance if c["is_classified"] and not c["is_sufficient_sample"]
        ] + [
            ch for ch in chapter_performance if ch["is_classified"] and not ch["is_sufficient_sample"]
        ]

        unclassified_items = [
            c for c in concept_performance if not c["is_classified"]
        ] + [
            ch for ch in chapter_performance if not ch["is_classified"]
        ]

        unattempted_chapters = self._collect_unattempted_material_chapters(
            workspace_id=clean_ws,
            subject=clean_subj,
            subject_id=clean_sid,
            mat_map=mat_map,
            attempted_chapter_keys=attempted_chapter_keys,
            resolver=resolver,
        )

        # 12. 建立可點選查證之證據索引（供 UI 點選弱點立即檢視錯題與練習明細）
        items_by_key: Dict[str, Dict[str, Any]] = {}
        for lst in (concept_performance, chapter_performance, subject_breakdown):
            for it in lst:
                items_by_key[it["item_key"]] = it

        return {
            "scope": {
                "scope_type": scope_type,
                "workspace_id": clean_ws,
                "workspace_name": ws_name,
                "subject": clean_subj,
                "subject_id": clean_sid,
                "label": scope_label,
            },
            "thresholds": {
                "min_samples_for_diagnosis": MIN_SAMPLES_FOR_DIAGNOSIS,
                "sufficient_samples_threshold": SUFFICIENT_SAMPLES_THRESHOLD,
                "min_records_for_trend": MIN_RECORDS_FOR_TREND,
            },
            "overview": overview,
            "subject_breakdown": subject_breakdown,
            "chapter_performance": chapter_performance,
            "concept_performance": concept_performance,
            "error_type_summary": error_type_summary,
            "repeated_weaknesses": repeated_weaknesses,
            "recent_trend": recent_trend,
            "priority_review_items": priority_review_items,
            "insufficient_data_items": insufficient_data_items,
            "unclassified_items": unclassified_items,
            "unattempted_material_chapters": unattempted_chapters,
            "unlinked_wrong_questions": unlinked_wrongs,
            "evidence_store": {
                "items_by_key": items_by_key,
                "records_by_id": records_by_id,
                "wrongs_by_id": wrong_by_id,
            },
        }

    def get_item_evidence(
        self,
        diagnosis_report: Dict[str, Any],
        item_key: str,
    ) -> Optional[Dict[str, Any]]:
        """依診斷報告與 item_key 取出該弱點項目的完整關聯錯題與來源練習紀錄明細"""
        store = diagnosis_report.get("evidence_store") or {}
        items_by_key = store.get("items_by_key") or {}
        item = items_by_key.get(item_key)
        if item is None:
            return None

        records_by_id = store.get("records_by_id") or {}
        wrongs_by_id = store.get("wrongs_by_id") or {}

        records = [
            copy.deepcopy(records_by_id[rid])
            for rid in (item.get("source_record_ids") or [])
            if rid in records_by_id
        ]
        wrongs = [
            copy.deepcopy(wrongs_by_id[wid])
            for wid in (item.get("related_wrong_ids") or [])
            if wid in wrongs_by_id
        ]
        scope = diagnosis_report.get("scope") or {}
        focus_text = (
            item["concept"]
            if item.get("concept") and item["concept"] != UNCLASSIFIED_CONCEPT
            else (
                item["chapter"]
                if item.get("chapter") and item["chapter"] != UNCLASSIFIED_CHAPTER
                else item.get("subject", "")
            )
        )
        return {
            "item": copy.deepcopy(item),
            "records": records,
            "wrong_questions": wrongs,
            "practice_payload": {
                "workspace_id": scope.get("workspace_id"),
                "subject": item["subject"] if item.get("subject") != UNCLASSIFIED_SUBJECT else "",
                "subject_id": item.get("subject_id"),
                "chapter_id": item.get("chapter_id"),
                "concept_id": item.get("concept_id"),
                "unit_or_concept": focus_text,
                "source_label": f"學習診斷：{focus_text}" if focus_text else "學習診斷",
            },
            "mistakes_payload": {
                "workspace_id": scope.get("workspace_id"),
                "subject": item["subject"] if item.get("subject") != UNCLASSIFIED_SUBJECT else "",
                "subject_id": item.get("subject_id"),
                "chapter_id": item.get("chapter_id"),
                "concept_id": item.get("concept_id"),
                "selected_wrong_id": item["related_wrong_ids"][0] if item.get("related_wrong_ids") else None,
                "concept_hint": focus_text,
            },
        }
