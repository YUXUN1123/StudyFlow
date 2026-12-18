# src/data/chapter_review_models.py
"""StudyFlow AI 學習助教 — 個人化章節複習資料模型與驗證（Stage 2A）

核心實體：
1. ChapterReview（章節複習主檔中繼資料：owner_user_id / workspace_id / subject_id / chapter_id 嚴格隔離、
   個人化狀態、AI 生成狀態與關聯複習題組）
2. ChapterReviewContent（6 大結構化複習區塊）：
   - chapter_learning_structure：章節學習架構與觀念關係
   - core_concepts：核心觀念整理（定義、核心概念、必備理解）
   - important_formulas_and_calculations：重要公式與計算（公式、符號、適用情境、計算示例）
   - common_misconceptions：容易混淆的觀念（相似差異、常見錯誤、易忽略條件）
   - examples_and_applications：範例與應用（教材具體例子與情境連結）
   - personal_weakness_focus：個人弱點加強（錯題、診斷弱點、優先複習點；紀錄不足時誠實標示一般複習模式）
3. 來源參照（直接沿用 study_note_models.build_source_ref，嚴格保留 PDF 真實頁碼與 DOCX 段落／表格索引，
   絕不虛構頁碼，未驗證來源一律標記 unverified）。
"""

import copy
import math
import uuid
from typing import Any, Dict, List, Optional

from src.data.study_note_models import (
    VALID_GENERATION_MODES,
    VALID_GENERATION_STATUSES,
    _is_forbidden_key,
    build_source_ref,
    is_valid_safe_id,
    source_ref_dedup_key,
    strip_sensitive_fields,
    utc_now_iso,
)


CHAPTER_REVIEW_SCHEMA_VERSION = 1

VALID_REVIEW_STATUSES = ("active", "archived", "deleted")
VALID_PERSONALIZATION_MODES = ("personalized", "general_review")
VALID_LEARNING_DATA_STATUSES = (
    "sufficient",
    "insufficient_data",
    "unattempted",
    "no_wrong_but_not_mastered",
)


def new_review_id() -> str:
    return f"rev-{uuid.uuid4().hex[:16]}"


def _clean_str(val: Any, max_len: int = 600) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if max_len > 0 and len(s) > max_len:
        return s[:max_len]
    return s


def _validate_positive_int(val: Any, field_name: str, *, allow_none: bool = True) -> Optional[int]:
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} 不可為 None")
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{field_name} 必須為 >= 1 的整數：{val!r}")
    return val


def _validate_non_negative_int(val: Any, field_name: str, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{field_name} 必須為 >= 0 的整數：{val!r}")
    return val


def _check_no_non_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"{path} 不可包含 NaN 或 Infinity")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_non_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_non_finite(item, f"{path}[{idx}]")


def _normalize_item_sources(
    raw_sources: Any,
    requested_status: Optional[str] = None,
) -> tuple:
    """正規化來源清單並嚴格執行防偽引守則：僅具備 verified=True 來源者可標為 cited"""
    sources: List[Dict[str, Any]] = []
    seen = set()
    if isinstance(raw_sources, list):
        for s in raw_sources:
            if not isinstance(s, dict):
                continue
            try:
                built = build_source_ref(s)
            except ValueError:
                continue
            key = source_ref_dedup_key(built)
            if key not in seen:
                seen.add(key)
                sources.append(built)

    all_verified = bool(sources) and all(bool(s.get("verified")) for s in sources)
    status = "cited" if (all_verified and requested_status != "unverified") else "unverified"
    return sources, status


def build_chapter_review_content(raw: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """建構並驗證章節複習 6 大結構化區塊與來源引用總表"""
    data = strip_sensitive_fields(raw if isinstance(raw, dict) else {})

    # 教材基本資訊
    material_info: List[Dict[str, Any]] = []
    for m in (data.get("material_info") or []):
        if not isinstance(m, dict):
            continue
        mid = _clean_str(m.get("material_id"), 128)
        if not mid:
            continue
        ft = _clean_str(m.get("file_type"), 16).lower()
        material_info.append({
            "material_id": mid,
            "title": _clean_str(m.get("title"), 240) or "未命名教材",
            "file_type": ft if ft in ("pdf", "docx") else "pdf",
            "subject": _clean_str(m.get("subject"), 120),
            "chapter": _clean_str(m.get("chapter"), 160),
            "page_count": _validate_positive_int(m.get("page_count"), "material_info.page_count", allow_none=True),
            "section_count": _validate_non_negative_int(m.get("section_count"), "material_info.section_count", 0),
            "covered_units_count": _validate_non_negative_int(
                m.get("covered_units_count"), "material_info.covered_units_count", 0
            ),
        })

    # 已輔助參考之既有教材重點筆記（唯讀摘要，完整保留使用者手動編輯註記）
    referenced_notes: List[Dict[str, Any]] = []
    for rn in (data.get("referenced_notes") or []):
        if not isinstance(rn, dict):
            continue
        nid = _clean_str(rn.get("note_id"), 128)
        if not nid:
            continue
        referenced_notes.append({
            "note_id": nid,
            "title": _clean_str(rn.get("title"), 200) or "未命名筆記",
            "version": _validate_positive_int(rn.get("version", 1), "referenced_notes.version", allow_none=False),
            "is_user_edited": bool(rn.get("is_user_edited", False)),
            "generation_mode": _clean_str(rn.get("generation_mode"), 40) or "local_rule_fallback",
            "user_edited_excerpt": _clean_str(rn.get("user_edited_excerpt"), 1500),
            "edit_note": _clean_str(rn.get("edit_note"), 240),
        })

    # 1. 章節學習架構（主題、知識層級、前置知識、應用情境、學習順序與觀念關聯）
    raw_struct = data.get("chapter_learning_structure")
    if not isinstance(raw_struct, dict):
        raw_struct = {}
    overview_srcs, overview_cst = _normalize_item_sources(
        raw_struct.get("sources"), raw_struct.get("citation_status")
    )
    concept_relationships: List[Dict[str, Any]] = []
    for rel in (raw_struct.get("concept_relationships") or []):
        if not isinstance(rel, dict):
            continue
        rel_txt = _clean_str(rel.get("relationship"), 500)
        if not rel_txt:
            continue
        r_srcs, r_cst = _normalize_item_sources(rel.get("sources"), rel.get("citation_status"))
        concept_relationships.append({
            "from_concept": _clean_str(rel.get("from_concept"), 120),
            "to_concept": _clean_str(rel.get("to_concept"), 120),
            "relationship": rel_txt,
            "sources": r_srcs,
            "citation_status": r_cst,
        })
    learning_sequence: List[Dict[str, Any]] = []
    for step in (raw_struct.get("learning_sequence") or []):
        if not isinstance(step, dict):
            continue
        topic = _clean_str(step.get("topic"), 180)
        summary = _clean_str(step.get("summary"), 500)
        if not topic and not summary:
            continue
        s_srcs, s_cst = _normalize_item_sources(step.get("sources"), step.get("citation_status"))
        learning_sequence.append({
            "topic": topic or "章節段落",
            "summary": summary,
            "sources": s_srcs,
            "citation_status": s_cst,
        })
    knowledge_hierarchy: List[Dict[str, Any]] = []
    for mod in (raw_struct.get("knowledge_hierarchy") or []):
        if not isinstance(mod, dict):
            continue
        core_c = _clean_str(mod.get("core_concept"), 180)
        if not core_c:
            continue
        m_srcs, m_cst = _normalize_item_sources(mod.get("sources"), mod.get("citation_status"))
        knowledge_hierarchy.append({
            "core_concept": core_c,
            "sub_concepts": [_clean_str(x, 120) for x in (mod.get("sub_concepts") or []) if _clean_str(x, 120)][:10],
            "prerequisites": [_clean_str(x, 120) for x in (mod.get("prerequisites") or []) if _clean_str(x, 120)][:6],
            "application_scenarios": [_clean_str(x, 160) for x in (mod.get("application_scenarios") or []) if _clean_str(x, 160)][:6],
            "summary": _clean_str(mod.get("summary"), 500),
            "sources": m_srcs,
            "citation_status": m_cst,
        })
    chapter_learning_structure = {
        "chapter_theme": _clean_str(raw_struct.get("chapter_theme"), 200),
        "overview": _clean_str(raw_struct.get("overview"), 1200),
        "prerequisites": [_clean_str(x, 140) for x in (raw_struct.get("prerequisites") or []) if _clean_str(x, 140)][:8],
        "application_scenarios": [_clean_str(x, 180) for x in (raw_struct.get("application_scenarios") or []) if _clean_str(x, 180)][:10],
        "knowledge_hierarchy": knowledge_hierarchy,
        "sources": overview_srcs,
        "citation_status": overview_cst,
        "learning_sequence": learning_sequence,
        "concept_relationships": concept_relationships,
    }

    # 2. 核心觀念教學（定義、為何需要、核心原理、適用情境、解題判斷、關聯概念、教材來源）
    core_concepts: List[Dict[str, Any]] = []
    for c in (data.get("core_concepts") or []):
        if not isinstance(c, dict):
            continue
        term = _clean_str(c.get("term"), 160)
        defn = _clean_str(c.get("definition"), 900)
        key_u = _clean_str(c.get("key_understanding"), 800)
        if not term and not defn:
            continue
        srcs, cst = _normalize_item_sources(c.get("sources"), c.get("citation_status"))
        core_concepts.append({
            "term": term or "核心概念",
            "definition": defn,
            "why_needed": _clean_str(c.get("why_needed"), 600),
            "core_principle": _clean_str(c.get("core_principle"), 700),
            "applicable_scenarios": _clean_str(c.get("applicable_scenarios"), 500),
            "problem_solving_cue": _clean_str(c.get("problem_solving_cue"), 500),
            "related_concepts": [_clean_str(x, 100) for x in (c.get("related_concepts") or []) if _clean_str(x, 100)][:8],
            "key_understanding": key_u,
            "sources": srcs,
            "citation_status": cst,
        })

    # 3. 重要公式與計算（嚴格分流：真正公式 / 符號定義 / 事件定義 / 待確認不完整公式）
    formulas: List[Dict[str, Any]] = []
    for f in (data.get("important_formulas_and_calculations") or []):
        if not isinstance(f, dict):
            continue
        formula = _clean_str(f.get("formula"), 400)
        if not formula:
            continue
        srcs, cst = _normalize_item_sources(f.get("sources"), f.get("citation_status"))
        ver_st = _clean_str(f.get("verification_status"), 32).lower() or "verified"
        if ver_st not in ("verified", "ai_supplement", "pending_confirmation"):
            ver_st = "pending_confirmation"
        calc_steps = [_clean_str(x, 320) for x in (f.get("calculation_steps") or []) if _clean_str(x, 320)][:8]
        worked_ex = _clean_str(f.get("worked_example") or f.get("calculation_example"), 900)
        formulas.append({
            "formula": formula,
            "formula_latex": _clean_str(f.get("formula_latex"), 600),
            "formula_type": _clean_str(f.get("formula_type"), 48) or "math_formula",
            "verification_status": ver_st,
            "symbol_notes": _clean_str(f.get("symbol_notes"), 600),
            "conditions": _clean_str(f.get("conditions"), 450),
            "applicability": _clean_str(f.get("applicability"), 450),
            "when_to_use": _clean_str(f.get("when_to_use"), 450),
            "calculation_steps": calc_steps,
            "calculation_example": worked_ex,
            "worked_example": worked_ex,
            "sources": srcs,
            "citation_status": cst,
        })

    symbol_definitions: List[Dict[str, Any]] = []
    for sd in (data.get("symbol_definitions") or []):
        if not isinstance(sd, dict):
            continue
        sym = _clean_str(sd.get("symbol"), 120)
        meaning = _clean_str(sd.get("meaning"), 400)
        if not sym or not meaning:
            continue
        srcs, cst = _normalize_item_sources(sd.get("sources"), sd.get("citation_status"))
        symbol_definitions.append({
            "symbol": sym,
            "meaning": meaning,
            "applicability": _clean_str(sd.get("applicability") or sd.get("context"), 320),
            "sources": srcs,
            "citation_status": cst,
        })

    event_definitions: List[Dict[str, Any]] = []
    for ed in (data.get("event_definitions") or []):
        if not isinstance(ed, dict):
            continue
        sym = _clean_str(ed.get("symbol"), 120)
        meaning = _clean_str(ed.get("meaning"), 400)
        if not sym or not meaning:
            continue
        srcs, cst = _normalize_item_sources(ed.get("sources"), ed.get("citation_status"))
        event_definitions.append({
            "symbol": sym,
            "meaning": meaning,
            "sources": srcs,
            "citation_status": cst,
        })

    incomplete_formulas: List[Dict[str, Any]] = []
    for inc in (data.get("incomplete_or_unverified_formulas") or []):
        if not isinstance(inc, dict):
            continue
        raw_expr = _clean_str(inc.get("raw_expression") or inc.get("formula"), 300)
        if not raw_expr:
            continue
        srcs, cst = _normalize_item_sources(inc.get("sources"), inc.get("citation_status"))
        incomplete_formulas.append({
            "name": _clean_str(inc.get("name"), 180),
            "raw_expression": raw_expr,
            "formula_latex": _clean_str(inc.get("formula_latex"), 600),
            "pending_reason": _clean_str(inc.get("pending_reason"), 320) or "PDF 公式擷取不完整，待核對原教材",
            "verification_status": "pending_confirmation",
            "symbol_notes": _clean_str(inc.get("symbol_notes"), 600),
            "applicability": _clean_str(inc.get("applicability"), 450),
            "when_to_use": _clean_str(inc.get("when_to_use"), 450),
            "calculation_steps": [_clean_str(x, 320) for x in (inc.get("calculation_steps") or []) if _clean_str(x, 320)][:8],
            "sources": srcs,
            "citation_status": cst,
        })

    # 4. 概念比較與容易混淆的觀念（需具實證區分維度、判斷方式、公式差異與具體例題）
    misconceptions: List[Dict[str, Any]] = []
    for mc in (data.get("common_misconceptions") or []):
        if not isinstance(mc, dict):
            continue
        ca = _clean_str(mc.get("concept_a"), 120)
        cb = _clean_str(mc.get("concept_b"), 120)
        sim = _clean_str(mc.get("similar_concepts"), 240) or (f"{ca} vs {cb}" if (ca and cb) else "")
        diff = _clean_str(mc.get("difference"), 700)
        err = _clean_str(mc.get("common_error"), 600)
        cond = _clean_str(mc.get("overlooked_conditions"), 500)
        key_dim = _clean_str(mc.get("key_dimension"), 240)
        how_dist = _clean_str(mc.get("how_to_distinguish"), 600)
        if not any((sim, diff, err, cond, key_dim, how_dist)):
            continue
        srcs, cst = _normalize_item_sources(mc.get("sources"), mc.get("citation_status"))
        cm_list = [_clean_str(x, 300) for x in (mc.get("common_mistakes") or []) if _clean_str(x, 300)][:5]
        misconceptions.append({
            "concept_a": ca,
            "concept_b": cb,
            "similar_concepts": sim,
            "definition_a": _clean_str(mc.get("definition_a"), 400),
            "definition_b": _clean_str(mc.get("definition_b"), 400),
            "key_dimension": key_dim,
            "difference": diff,
            "how_to_distinguish": how_dist,
            "formula_difference": _clean_str(mc.get("formula_difference"), 400),
            "concrete_example": _clean_str(mc.get("concrete_example"), 600),
            "common_error": err or (cm_list[0] if cm_list else ""),
            "common_mistakes": cm_list,
            "overlooked_conditions": cond or how_dist,
            "sources": srcs,
            "citation_status": cst,
        })

    # 5. 完整例題解析與應用（含已知條件、目標、觀念、選式理由、逐步計算、誠實解答來源）
    examples: List[Dict[str, Any]] = []
    for ex in (data.get("examples_and_applications") or []):
        if not isinstance(ex, dict):
            continue
        title = _clean_str(ex.get("title"), 200)
        prob = _clean_str(ex.get("problem_statement"), 900)
        scenario = _clean_str(ex.get("scenario"), 1000) or prob
        conn = _clean_str(ex.get("connection_to_concept") or ex.get("solving_concept"), 600)
        if not title and not scenario:
            continue
        ans_src = _clean_str(ex.get("answer_source"), 40) or "material_original"
        if ans_src not in ("material_original", "ai_derived", "unsolved_in_material"):
            ans_src = "material_original"
        steps = [_clean_str(s, 360) for s in (ex.get("solution_steps") or []) if _clean_str(s, 360)][:10]
        srcs, cst = _normalize_item_sources(ex.get("sources"), ex.get("citation_status"))
        examples.append({
            "title": title or "教材例題",
            "scenario": scenario,
            "connection_to_concept": conn,
            "problem_statement": prob or scenario,
            "given_conditions": _clean_str(ex.get("given_conditions"), 500),
            "question_goal": _clean_str(ex.get("question_goal"), 320),
            "solving_concept": _clean_str(ex.get("solving_concept") or conn, 400),
            "why_choose_formula": _clean_str(ex.get("why_choose_formula"), 500),
            "solution_steps": steps,
            "final_answer": _clean_str(ex.get("final_answer"), 400),
            "answer_source": ans_src,
            "common_mistakes": _clean_str(ex.get("common_mistakes"), 450),
            "sources": srcs,
            "citation_status": cst,
        })

    # 6. 個人弱點加強
    raw_pw = data.get("personal_weakness_focus")
    if not isinstance(raw_pw, dict):
        raw_pw = {}
    p_mode = _clean_str(raw_pw.get("personalization_mode"), 32) or "general_review"
    if p_mode not in VALID_PERSONALIZATION_MODES:
        p_mode = "general_review"
    ld_status = _clean_str(raw_pw.get("learning_data_status"), 40) or "unattempted"
    if ld_status not in VALID_LEARNING_DATA_STATUSES:
        ld_status = "unattempted"

    priority_topics: List[Dict[str, Any]] = []
    for pt in (raw_pw.get("priority_topics") or []):
        if not isinstance(pt, dict):
            continue
        topic_name = _clean_str(pt.get("topic"), 200)
        reason = _clean_str(pt.get("reason"), 600)
        if not topic_name and not reason:
            continue
        p_srcs, p_cst = _normalize_item_sources(pt.get("sources"), pt.get("citation_status"))
        priority_topics.append({
            "topic": topic_name or "待加強重點",
            "reason": reason,
            "suggested_action": _clean_str(pt.get("suggested_action"), 400),
            "evidence_type": _clean_str(pt.get("evidence_type"), 48) or "wrong_question",
            "sources": p_srcs,
            "citation_status": p_cst,
        })

    related_wrongs: List[Dict[str, Any]] = []
    for w in (raw_pw.get("related_wrong_questions") or []):
        if not isinstance(w, dict):
            continue
        related_wrongs.append({
            "wrong_id": _clean_str(w.get("wrong_id"), 128),
            "question_ref": _clean_str(w.get("question_ref"), 200),
            "stem_preview": _clean_str(w.get("stem_preview"), 200),
            "full_stem": _clean_str(w.get("full_stem") or w.get("stem_preview"), 1200),
            "options": [_clean_str(o, 200) for o in (w.get("options") or []) if _clean_str(o, 200)][:8],
            "user_answer": _clean_str(w.get("user_answer"), 400),
            "correct_answer": _clean_str(w.get("correct_answer"), 400),
            "explanation": _clean_str(w.get("explanation"), 1000),
            "solution_steps": [_clean_str(s, 360) for s in (w.get("solution_steps") or []) if _clean_str(s, 360)][:10],
            "key_points": [_clean_str(k, 240) for k in (w.get("key_points") or []) if _clean_str(k, 240)][:8],
            "common_mistakes": [_clean_str(m, 260) for m in (w.get("common_mistakes") or []) if _clean_str(m, 260)][:8],
            "grading_feedback": _clean_str(w.get("grading_feedback"), 500),
            "wrong_count": _validate_non_negative_int(w.get("wrong_count"), "related_wrong.wrong_count", 1),
            "status": _clean_str(w.get("status"), 32),
            "mistake_reason": _clean_str(w.get("mistake_reason"), 400),
            "concepts": [str(x).strip() for x in (w.get("concepts") or []) if str(x).strip()][:10],
        })

    wrong_tutorials: List[Dict[str, Any]] = []
    for wt in (raw_pw.get("wrong_question_tutorials") or []):
        if not isinstance(wt, dict):
            continue
        orig_q = _clean_str(wt.get("original_question"), 1200)
        if not orig_q:
            continue
        w_srcs, w_cst = _normalize_item_sources(wt.get("sources"), wt.get("citation_status"))
        raw_sim = wt.get("similar_practice_question") if isinstance(wt.get("similar_practice_question"), dict) else {}
        sim_src_type = _clean_str(raw_sim.get("source_type"), 48) or "unavailable_in_local_mode"
        if sim_src_type not in ("cloud_ai_generated", "unavailable_in_local_mode"):
            sim_src_type = "unavailable_in_local_mode"
        t_mode = _clean_str(wt.get("tutorial_mode"), 40) or "local_verified_record"
        if t_mode not in ("cloud_ai_personalized", "local_verified_record"):
            t_mode = "local_verified_record"
        wrong_tutorials.append({
            "wrong_id": _clean_str(wt.get("wrong_id"), 128),
            "question_ref": _clean_str(wt.get("question_ref"), 200),
            "concept_focus": _clean_str(wt.get("concept_focus"), 160) or "錯題弱點觀念",
            "original_question": orig_q,
            "options": [_clean_str(o, 200) for o in (wt.get("options") or []) if _clean_str(o, 200)][:8],
            "user_answer": _clean_str(wt.get("user_answer"), 400),
            "correct_answer": _clean_str(wt.get("correct_answer"), 400),
            "error_analysis": _clean_str(wt.get("error_analysis"), 800),
            "correct_concept": _clean_str(wt.get("correct_concept"), 1000),
            "step_by_step_solution": [_clean_str(s, 360) for s in (wt.get("step_by_step_solution") or []) if _clean_str(s, 360)][:10],
            "pitfalls_to_avoid": [_clean_str(p, 300) for p in (wt.get("pitfalls_to_avoid") or []) if _clean_str(p, 300)][:6],
            "similar_practice_question": {
                "stem": _clean_str(raw_sim.get("stem"), 800),
                "options": [_clean_str(o, 200) for o in (raw_sim.get("options") or []) if _clean_str(o, 200)][:6],
                "answer": _clean_str(raw_sim.get("answer"), 300),
                "explanation": _clean_str(raw_sim.get("explanation"), 900),
                "source_type": sim_src_type,
            },
            "sources": w_srcs,
            "citation_status": w_cst,
            "tutorial_mode": t_mode,
        })

    diag_weaknesses: List[Dict[str, Any]] = []
    for dw in (raw_pw.get("diagnosis_weaknesses") or []):
        if not isinstance(dw, dict):
            continue
        acc = dw.get("accuracy_rate")
        if acc is not None and (isinstance(acc, bool) or not isinstance(acc, (int, float))):
            acc = None
        diag_weaknesses.append({
            "item_key": _clean_str(dw.get("item_key"), 200),
            "label": _clean_str(dw.get("label"), 200),
            "diagnosis_status": _clean_str(dw.get("diagnosis_status"), 40),
            "accuracy_rate": round(float(acc), 2) if acc is not None else None,
            "attempt_count": _validate_non_negative_int(dw.get("attempt_count"), "diag.attempt_count", 0),
            "wrong_count": _validate_non_negative_int(dw.get("wrong_count"), "diag.wrong_count", 0),
            "primary_error_label": _clean_str(dw.get("primary_error_label"), 120),
            "diagnosis_reason": _clean_str(dw.get("diagnosis_reason"), 400),
        })

    raw_stats = raw_pw.get("chapter_stats") if isinstance(raw_pw.get("chapter_stats"), dict) else {}
    acc_val = raw_stats.get("accuracy_rate")
    if acc_val is not None and (isinstance(acc_val, bool) or not isinstance(acc_val, (int, float))):
        acc_val = None
    chapter_stats = {
        "graded_attempt_count": _validate_non_negative_int(raw_stats.get("graded_attempt_count"), "stats.graded", 0),
        "needs_review_count": _validate_non_negative_int(raw_stats.get("needs_review_count"), "stats.nr", 0),
        "wrong_question_count": _validate_non_negative_int(raw_stats.get("wrong_question_count"), "stats.wrong", 0),
        "accuracy_rate": round(float(acc_val), 2) if acc_val is not None else None,
        "mastery_claimed": False,  # 永不單憑無錯題假稱精熟
    }

    personal_weakness_focus = {
        "personalization_mode": p_mode,
        "learning_data_status": ld_status,
        "status_notice": _clean_str(raw_pw.get("status_notice"), 600),
        "chapter_stats": chapter_stats,
        "priority_topics": priority_topics,
        "related_wrong_questions": related_wrongs,
        "wrong_question_tutorials": wrong_tutorials,
        "diagnosis_weaknesses": diag_weaknesses,
    }

    # 使用者手動編輯筆記補充（完整尊重使用者編輯內容）
    user_note_supplements: List[Dict[str, Any]] = []
    for uns in (data.get("user_note_supplements") or []):
        if not isinstance(uns, dict):
            continue
        excerpt = _clean_str(uns.get("content"), 1500)
        if not excerpt:
            continue
        user_note_supplements.append({
            "note_id": _clean_str(uns.get("note_id"), 128),
            "title": _clean_str(uns.get("title"), 200) or "使用者手動筆記",
            "version": _validate_positive_int(uns.get("version", 1), "user_note_supplements.version", allow_none=False),
            "edit_note": _clean_str(uns.get("edit_note"), 240),
            "content": excerpt,
        })

    raw_qr = data.get("quality_report") if isinstance(data.get("quality_report"), dict) else {}
    quality_report = {
        "score": _validate_non_negative_int(raw_qr.get("score"), "quality_report.score", 0),
        "status": _clean_str(raw_qr.get("status"), 40) or "passed",
        "capability_mode": _clean_str(raw_qr.get("capability_mode"), 40) or "",
        "capability_disclosure": _clean_str(raw_qr.get("capability_disclosure"), 800),
        "noise_filtered_count": _validate_non_negative_int(raw_qr.get("noise_filtered_count"), "qr.noise", 0),
        "formulas_verified_count": _validate_non_negative_int(raw_qr.get("formulas_verified_count"), "qr.fv", len(formulas)),
        "formulas_pending_count": _validate_non_negative_int(raw_qr.get("formulas_pending_count"), "qr.fp", len(incomplete_formulas)),
        "event_definitions_count": _validate_non_negative_int(raw_qr.get("event_definitions_count"), "qr.ed", len(event_definitions)),
        "symbol_definitions_count": _validate_non_negative_int(raw_qr.get("symbol_definitions_count"), "qr.sd", len(symbol_definitions)),
        "generic_comparisons_removed_count": _validate_non_negative_int(raw_qr.get("generic_comparisons_removed_count"), "qr.gcr", 0),
        "duplicates_removed_count": _validate_non_negative_int(raw_qr.get("duplicates_removed_count"), "qr.dup", 0),
        "issues": [
            {
                "code": _clean_str(it.get("code"), 80),
                "severity": _clean_str(it.get("severity"), 24),
                "message": _clean_str(it.get("message"), 400),
            }
            for it in (raw_qr.get("issues") or [])
            if isinstance(it, dict) and _clean_str(it.get("message"), 400)
        ][:12],
        "limitations": [_clean_str(x, 400) for x in (raw_qr.get("limitations") or []) if _clean_str(x, 400)][:8],
    }

    # 彙總所有已驗證來源並統計未驗證條目
    all_citations: List[Dict[str, Any]] = []
    seen_cite = set()
    unverified_cnt = 0

    def _collect(item_dict: Dict[str, Any], *, count_unverified: bool = True) -> None:
        nonlocal unverified_cnt
        if count_unverified and item_dict.get("citation_status") != "cited":
            unverified_cnt += 1
        for s in (item_dict.get("sources") or []):
            if not s.get("verified"):
                continue
            k = source_ref_dedup_key(s)
            if k not in seen_cite:
                seen_cite.add(k)
                all_citations.append(copy.deepcopy(s))

    if chapter_learning_structure["overview"]:
        _collect(chapter_learning_structure)
    for it in knowledge_hierarchy:
        _collect(it)
    for it in learning_sequence:
        _collect(it)
    for it in concept_relationships:
        _collect(it)
    for it in core_concepts:
        _collect(it)
    for it in formulas:
        _collect(it)
    for it in symbol_definitions:
        _collect(it, count_unverified=False)
    for it in event_definitions:
        _collect(it, count_unverified=False)
    for it in incomplete_formulas:
        _collect(it, count_unverified=False)
    for it in misconceptions:
        _collect(it)
    for it in examples:
        _collect(it)
    for it in priority_topics:
        _collect(it, count_unverified=False)
    for it in wrong_tutorials:
        _collect(it, count_unverified=False)

    # 可選共用 MKP 擴充欄位（100% 向後相容舊版章節複習）
    knowledge_pack_id = _clean_str(data.get("knowledge_pack_id"), 128) or None
    document_sections: List[Dict[str, Any]] = []
    for ds in (data.get("document_sections") or []):
        if not isinstance(ds, dict):
            continue
        ds_title = _clean_str(ds.get("title"), 220)
        ds_md = _clean_str(ds.get("narrative_markdown"), 24000)
        if not (ds_title or ds_md):
            continue
        ds_srcs, ds_cst = _normalize_item_sources(ds.get("sources"), ds.get("citation_status"))
        document_sections.append({
            "unit_id": _clean_str(ds.get("unit_id"), 64),
            "order": _validate_non_negative_int(ds.get("order"), "document_sections.order", len(document_sections) + 1),
            "title": ds_title or "核心單元",
            "why_it_matters": _clean_str(ds.get("why_it_matters"), 600),
            "narrative_markdown": ds_md,
            "covered_pages": [
                int(p) for p in (ds.get("covered_pages") or [])
                if isinstance(p, int) and not isinstance(p, bool) and p >= 1
            ],
            "vision_warnings": [_clean_str(x, 400) for x in (ds.get("vision_warnings") or []) if _clean_str(x, 400)][:10],
            "weakness_callouts": [_clean_str(x, 800) for x in (ds.get("weakness_callouts") or []) if _clean_str(x, 800)][:6],
            "sources": ds_srcs,
            "citation_status": ds_cst,
        })

    concept_comparisons: List[Dict[str, Any]] = []
    for cc in (data.get("concept_comparisons") or []):
        if not isinstance(cc, dict):
            continue
        cc_title = _clean_str(cc.get("title"), 220)
        if not cc_title:
            continue
        cc_srcs, cc_cst = _normalize_item_sources(cc.get("sources"), cc.get("citation_status"))
        dims = []
        for d in (cc.get("dimensions") or []):
            if isinstance(d, dict) and _clean_str(d.get("dimension"), 120):
                dims.append({
                    "dimension": _clean_str(d.get("dimension"), 120),
                    "values": [_clean_str(v, 400) for v in (d.get("values") or [])][:6],
                })
        concept_comparisons.append({
            "title": cc_title,
            "items": [_clean_str(x, 120) for x in (cc.get("items") or []) if _clean_str(x, 120)][:6],
            "dimensions": dims,
            "decision_rule": _clean_str(cc.get("decision_rule"), 600),
            "sources": cc_srcs,
            "citation_status": cc_cst,
        })

    vision_summary = (
        copy.deepcopy(data.get("vision_summary"))
        if isinstance(data.get("vision_summary"), dict)
        else None
    )

    visual_assets = [
        copy.deepcopy(va)
        for va in (data.get("visual_assets") or [])
        if isinstance(va, dict)
    ][:80]

    content = {
        "knowledge_pack_id": knowledge_pack_id,
        "material_info": material_info,
        "referenced_notes": referenced_notes,
        "user_note_supplements": user_note_supplements,
        "chapter_learning_structure": chapter_learning_structure,
        "document_sections": document_sections,
        "core_concepts": core_concepts,
        "important_formulas_and_calculations": formulas,
        "symbol_definitions": symbol_definitions,
        "event_definitions": event_definitions,
        "incomplete_or_unverified_formulas": incomplete_formulas,
        "concept_comparisons": concept_comparisons,
        "common_misconceptions": misconceptions,
        "examples_and_applications": examples,
        "personal_weakness_focus": personal_weakness_focus,
        "vision_summary": vision_summary,
        "visual_assets": visual_assets,
        "quality_report": quality_report,
        "source_citations": all_citations,
        "unverified_items_count": unverified_cnt,
        "markdown_snapshot": _clean_str(data.get("markdown_snapshot"), 90000),
    }
    if not content["markdown_snapshot"]:
        content["markdown_snapshot"] = render_chapter_review_markdown(content)
    return content


def _fmt_cites(sources: List[Dict[str, Any]], citation_status: str) -> str:
    if citation_status != "cited" or not sources:
        return "（來源未確認）"
    return "（來源：" + "；".join(f"{s['material_title']} {s['location_label']}" for s in sources) + "）"


def render_chapter_review_markdown(
    content: Dict[str, Any],
    *,
    title: str = "",
    generation_notice: str = "",
) -> str:
    """將 6 大區塊章節複習內容渲染為易讀且附來源標註的 Markdown"""
    lines: List[str] = []
    if title:
        lines.append(f"# {title}")
        lines.append("")
    if generation_notice:
        lines.append(f"> {generation_notice}")
        lines.append("")

    qr = content.get("quality_report") or {}
    if qr.get("capability_disclosure"):
        lines.append(f"> {qr['capability_disclosure']}")
        lines.append("")

    # 1. 章節學習架構
    st = content.get("chapter_learning_structure") or {}
    lines.append("## 1. 章節學習架構")
    if st.get("chapter_theme"):
        lines.append(f"- **章節主題**：{st['chapter_theme']}")
    if st.get("prerequisites"):
        lines.append(f"- **前置知識**：{'、'.join(st['prerequisites'])}")
    if st.get("application_scenarios"):
        lines.append(f"- **主要應用情境**：{'、'.join(st['application_scenarios'])}")
    if st.get("overview"):
        lines.append(f"{st['overview']} {_fmt_cites(st.get('sources') or [], st.get('citation_status', 'unverified'))}")
    hier = st.get("knowledge_hierarchy") or []
    if hier:
        lines.append("### 核心知識模組")
        for idx, mod in enumerate(hier, start=1):
            subs = f"｜子概念：{'、'.join(mod['sub_concepts'])}" if mod.get("sub_concepts") else ""
            prereq = f"｜前置：{'、'.join(mod['prerequisites'])}" if mod.get("prerequisites") else ""
            apps = f"｜應用：{'、'.join(mod['application_scenarios'])}" if mod.get("application_scenarios") else ""
            lines.append(
                f"{idx}. **{mod['core_concept']}**{subs}{prereq}{apps} "
                f"{_fmt_cites(mod.get('sources') or [], mod.get('citation_status', 'unverified'))}"
            )
            if mod.get("summary"):
                lines.append(f"   - {mod['summary']}")
    else:
        for idx, step in enumerate(st.get("learning_sequence") or [], start=1):
            lines.append(
                f"{idx}. **{step['topic']}**：{step.get('summary', '')} "
                f"{_fmt_cites(step.get('sources') or [], step.get('citation_status', 'unverified'))}"
            )
    rels = st.get("concept_relationships") or []
    if rels:
        lines.append("### 重要觀念關聯")
        for r in rels:
            arrow = f"{r['from_concept']} → {r['to_concept']}：" if (r.get("from_concept") and r.get("to_concept")) else ""
            lines.append(
                f"- {arrow}{r['relationship']} "
                f"{_fmt_cites(r.get('sources') or [], r.get('citation_status', 'unverified'))}"
            )
    lines.append("")

    # 2. 核心觀念教學
    concepts = content.get("core_concepts") or []
    if concepts:
        lines.append("## 2. 核心概念教學")
        for c in concepts:
            lines.append(
                f"- **{c['term']}**：{c['definition']} "
                f"{_fmt_cites(c.get('sources') or [], c.get('citation_status', 'unverified'))}"
            )
            if c.get("why_needed"):
                lines.append(f"  - 為什麼需要：{c['why_needed']}")
            if c.get("core_principle"):
                lines.append(f"  - 核心原理：{c['core_principle']}")
            if c.get("applicable_scenarios"):
                lines.append(f"  - 適用情境：{c['applicable_scenarios']}")
            if c.get("problem_solving_cue"):
                lines.append(f"  - 解題判斷：{c['problem_solving_cue']}")
            if c.get("related_concepts"):
                lines.append(f"  - 關聯概念：{'、'.join(c['related_concepts'])}")
            if c.get("key_understanding") and c["key_understanding"] != c.get("core_principle"):
                lines.append(f"  - 必備理解：{c['key_understanding']}")
        lines.append("")

    # 3. 重要公式、符號／事件定義與待確認公式
    formulas = content.get("important_formulas_and_calculations") or []
    sym_defs = content.get("symbol_definitions") or []
    evt_defs = content.get("event_definitions") or []
    inc_fs = content.get("incomplete_or_unverified_formulas") or []
    if formulas or sym_defs or evt_defs or inc_fs:
        lines.append("## 3. 公式整理與符號定義")
        for f in formulas:
            lines.append(
                f"- `{f['formula']}` "
                f"{_fmt_cites(f.get('sources') or [], f.get('citation_status', 'unverified'))}"
            )
            if f.get("symbol_notes"):
                lines.append(f"  - 符號意義：{f['symbol_notes']}")
            if f.get("conditions"):
                lines.append(f"  - 成立條件：{f['conditions']}")
            if f.get("applicability"):
                lines.append(f"  - 適用情境：{f['applicability']}")
            if f.get("when_to_use"):
                lines.append(f"  - 何時使用：{f['when_to_use']}")
            if f.get("calculation_steps"):
                lines.append("  - 計算步驟：" + " → ".join(f["calculation_steps"]))
            if f.get("calculation_example"):
                lines.append(f"  - 完整範例：{f['calculation_example']}")
        if sym_defs:
            lines.append("### 符號與變數定義")
            for sd in sym_defs:
                lines.append(f"- `{sd['symbol']}`：{sd['meaning']} {_fmt_cites(sd.get('sources') or [], sd.get('citation_status', 'unverified'))}")
        if evt_defs:
            lines.append("### 事件定義（非數學公式）")
            for ed in evt_defs:
                lines.append(f"- `{ed['symbol']}`：{ed['meaning']} {_fmt_cites(ed.get('sources') or [], ed.get('citation_status', 'unverified'))}")
        if inc_fs:
            lines.append("### 待確認公式（PDF 擷取不完整）")
            for inc in inc_fs:
                lines.append(f"- [待確認] `{inc['raw_expression']}`（{inc['pending_reason']}）{_fmt_cites(inc.get('sources') or [], inc.get('citation_status', 'unverified'))}")
        lines.append("")

    # 4. 概念比較與容易混淆的觀念
    miscs = content.get("common_misconceptions") or []
    if miscs:
        lines.append("## 4. 概念比較與易混淆觀念")
        for mc in miscs:
            head = f"**{mc['similar_concepts']}**" if mc.get("similar_concepts") else "**易混淆觀念**"
            lines.append(f"- {head} {_fmt_cites(mc.get('sources') or [], mc.get('citation_status', 'unverified'))}")
            if mc.get("key_dimension"):
                lines.append(f"  - 核心區分維度：{mc['key_dimension']}")
            if mc.get("difference"):
                lines.append(f"  - 核心差異：{mc['difference']}")
            if mc.get("how_to_distinguish"):
                lines.append(f"  - 解題判斷：{mc['how_to_distinguish']}")
            if mc.get("formula_difference"):
                lines.append(f"  - 公式差異：{mc['formula_difference']}")
            if mc.get("concrete_example"):
                lines.append(f"  - 具體例題：{mc['concrete_example']}")
            if mc.get("common_error"):
                lines.append(f"  - 常見錯誤：{mc['common_error']}")
        lines.append("")

    # 5. 完整例題解析
    examples = content.get("examples_and_applications") or []
    if examples:
        lines.append("## 5. 完整例題解析")
        ans_tag_map = {
            "material_original": "教材原解",
            "ai_derived": "AI 推導解答（非教材原始解答）",
            "unsolved_in_material": "教材未附解答",
        }
        for ex in examples:
            tag = ans_tag_map.get(ex.get("answer_source") or "material_original", "教材原解")
            lines.append(
                f"- **{ex['title']}** [{tag}] "
                f"{_fmt_cites(ex.get('sources') or [], ex.get('citation_status', 'unverified'))}"
            )
            lines.append(f"  - 題目：{ex.get('problem_statement') or ex.get('scenario', '')}")
            if ex.get("given_conditions"):
                lines.append(f"  - 已知條件：{ex['given_conditions']}")
            if ex.get("question_goal"):
                lines.append(f"  - 題目要求：{ex['question_goal']}")
            if ex.get("solving_concept"):
                lines.append(f"  - 解題觀念：{ex['solving_concept']}")
            if ex.get("why_choose_formula"):
                lines.append(f"  - 公式選用理由：{ex['why_choose_formula']}")
            for s_idx, st_txt in enumerate(ex.get("solution_steps") or [], start=1):
                lines.append(f"  - 步驟 {s_idx}：{st_txt}")
            if ex.get("final_answer"):
                lines.append(f"  - 最終答案：{ex['final_answer']}")
            if ex.get("common_mistakes"):
                lines.append(f"  - 常見錯誤：{ex['common_mistakes']}")
        lines.append("")

    # 6. 個人弱點加強與錯題深度教學
    pw = content.get("personal_weakness_focus") or {}
    lines.append("## 6. 個人弱點加強")
    if pw.get("status_notice"):
        lines.append(f"> {pw['status_notice']}")
    for wt in (pw.get("wrong_question_tutorials") or []):
        lines.append(f"### 錯題輔導：{wt.get('concept_focus') or '個人錯題'}")
        lines.append(f"- 原始題目：{wt['original_question']}")
        if wt.get("user_answer"):
            lines.append(f"- 您的作答：{wt['user_answer']}｜正確答案：{wt.get('correct_answer', '')}")
        if wt.get("error_analysis"):
            lines.append(f"- 錯誤原因：{wt['error_analysis']}")
        if wt.get("correct_concept"):
            lines.append(f"- 正確觀念：{wt['correct_concept']}")
        for s_idx, st_txt in enumerate(wt.get("step_by_step_solution") or [], start=1):
            lines.append(f"  - 步驟 {s_idx}：{st_txt}")
        if wt.get("pitfalls_to_avoid"):
            lines.append(f"- 易再犯錯誤：{'；'.join(wt['pitfalls_to_avoid'])}")
        sim_q = wt.get("similar_practice_question") or {}
        if sim_q.get("stem"):
            lines.append(f"- 相似練習題：{sim_q['stem']}")
            lines.append(f"  - 解答：{sim_q.get('answer', '')}（解析：{sim_q.get('explanation', '')}）")
        elif sim_q.get("explanation"):
            lines.append(f"- 相似練習題：{sim_q['explanation']}")
    for pt in (pw.get("priority_topics") or []):
        act = f"｜建議：{pt['suggested_action']}" if pt.get("suggested_action") else ""
        lines.append(f"- **優先複習：{pt['topic']}**（{pt['reason']}{act}）")
    lines.append("")

    supps = content.get("user_note_supplements") or []
    if supps:
        lines.append("## 使用者手動筆記補充（已保留整合）")
        for sp in supps:
            lines.append(f"- **{sp['title']} (v{sp['version']})**：{sp['content'][:500]}")
        lines.append("")

    # 來源引用總表
    cites = content.get("source_citations") or []
    if cites:
        lines.append("## 教材來源引用")
        for idx, s in enumerate(cites, start=1):
            lines.append(f"{idx}. {s['material_title']}（{s['location_label']}，ID: `{s['material_id']}`）")
        lines.append("")

    return "\n".join(lines).strip()


def _build_ai_info(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    data = strip_sensitive_fields(raw if isinstance(raw, dict) else {})
    failed_details: List[Dict[str, Any]] = []
    for fd in (data.get("failed_batch_details") or []):
        if not isinstance(fd, dict):
            continue
        failed_details.append({
            "batch_index": _validate_positive_int(fd.get("batch_index"), "failed_batch_details.batch_index", allow_none=False),
            "unit_range": _clean_str(fd.get("unit_range"), 120),
            "error": _clean_str(fd.get("error"), 240),
        })
    return {
        "ai_source": _clean_str(data.get("ai_source"), 32) or "platform",
        "provider": _clean_str(data.get("provider"), 32) or None,
        "model": _clean_str(data.get("model"), 128) or None,
        "used_cloud_ai": bool(data.get("used_cloud_ai", False)),
        "batch_count": _validate_non_negative_int(data.get("batch_count"), "ai_info.batch_count", 0),
        "successful_batches": _validate_non_negative_int(data.get("successful_batches"), "ai_info.successful_batches", 0),
        "failed_batches": _validate_non_negative_int(data.get("failed_batches"), "ai_info.failed_batches", 0),
        "failed_batch_details": failed_details,
        "knowledge_pack_id": _clean_str(data.get("knowledge_pack_id"), 128) or None,
        "mkp_cache_hit": bool(data.get("mkp_cache_hit", False)),
        "personalized_ai_tutorials": bool(data.get("personalized_ai_tutorials", False)),
    }


def _build_linked_practice_sets(raw: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            sid = _clean_str(item.get("ai_set_id"), 128)
            if not sid or sid in seen:
                continue
            seen.add(sid)
            out.append({
                "ai_set_id": sid,
                "status": _clean_str(item.get("status"), 32) or "completed",
                "question_count": _validate_non_negative_int(item.get("question_count"), "linked_practice.count", 0),
                "difficulty": _clean_str(item.get("difficulty"), 32),
                "focus_concepts": [str(x).strip() for x in (item.get("focus_concepts") or []) if str(x).strip()][:12],
                "created_at": _clean_str(item.get("created_at"), 64) or utc_now_iso(),
            })
    return out


def build_chapter_review_bundle(
    review_meta: Dict[str, Any],
    *,
    review_content: Optional[Dict[str, Any]] = None,
    linked_practice_sets: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """建構並消毒完整的 ChapterReview 主檔 Bundle"""
    if not isinstance(review_meta, dict):
        raise ValueError("review_meta 必須為 dict")
    _check_no_non_finite(review_meta, "review")
    if review_content is not None:
        _check_no_non_finite(review_content, "review_content")

    meta = strip_sensitive_fields(review_meta)
    now = utc_now_iso()

    rid = _clean_str(meta.get("review_id"), 128) or new_review_id()
    if not is_valid_safe_id(rid):
        raise ValueError(f"無效或不安全的 review_id：{rid!r}")

    ws_raw = meta.get("workspace_id")
    ws_id: Optional[str] = None
    if ws_raw is not None and str(ws_raw).strip():
        ws_id = str(ws_raw).strip()
        if not is_valid_safe_id(ws_id):
            raise ValueError(f"無效或不安全的 workspace_id：{ws_id!r}")

    owner_raw = meta.get("owner_user_id")
    owner_user_id: Optional[str] = None
    if owner_raw is not None and str(owner_raw).strip():
        owner_user_id = str(owner_raw).strip()
        if not is_valid_safe_id(owner_user_id):
            raise ValueError(f"無效或不安全的 owner_user_id：{owner_user_id!r}")

    subj_id = _clean_str(meta.get("subject_id"), 128) or None
    subj_name = _clean_str(meta.get("subject_name"), 120)
    chap_id = _clean_str(meta.get("chapter_id"), 128) or None
    chap_name = _clean_str(meta.get("chapter_name"), 160)
    tax_depth = _clean_str(meta.get("taxonomy_depth"), 20) or "simple"
    if tax_depth not in ("simple", "chapter", "full"):
        tax_depth = "simple"

    raw_mids = meta.get("material_ids") or []
    if not isinstance(raw_mids, list):
        raise ValueError("material_ids 必須為 list")
    material_ids: List[str] = []
    seen_mids = set()
    for m in raw_mids:
        ms = _clean_str(m, 128)
        if ms and ms not in seen_mids:
            seen_mids.add(ms)
            material_ids.append(ms)

    status = _clean_str(meta.get("status"), 24) or "active"
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"無效的章節複習狀態：{status!r}")

    gen_mode = _clean_str(meta.get("generation_mode"), 40) or "local_rule_fallback"
    if gen_mode not in VALID_GENERATION_MODES:
        raise ValueError(f"無效的 generation_mode：{gen_mode!r}")

    gen_status = _clean_str(meta.get("generation_status"), 48) or "completed"
    if gen_status not in VALID_GENERATION_STATUSES:
        raise ValueError(f"無效的 generation_status：{gen_status!r}")

    built_content = build_chapter_review_content(review_content)
    p_mode = built_content["personal_weakness_focus"]["personalization_mode"]
    ld_status = built_content["personal_weakness_focus"]["learning_data_status"]

    title = _clean_str(meta.get("title"), 200) or "章節複習"
    gen_notice = _clean_str(meta.get("generation_notice"), 600)
    version = _validate_positive_int(meta.get("version", 1), "version", allow_none=False)

    review_obj = {
        "review_id": rid,
        "owner_user_id": owner_user_id,
        "workspace_id": ws_id,
        "subject_id": subj_id,
        "subject_name": subj_name,
        "chapter_id": chap_id,
        "chapter_name": chap_name,
        "taxonomy_depth": tax_depth,
        "material_ids": material_ids,
        "referenced_note_ids": [n["note_id"] for n in built_content.get("referenced_notes") or []],
        "title": title,
        "status": status,
        "personalization_mode": p_mode,
        "learning_data_status": ld_status,
        "generation_mode": gen_mode,
        "generation_status": gen_status,
        "generation_notice": gen_notice,
        "ai_info": _build_ai_info(meta.get("ai_info")),
        "version": version,
        "created_at": _clean_str(meta.get("created_at"), 64) or now,
        "updated_at": _clean_str(meta.get("updated_at"), 64) or now,
        "deleted_at": _clean_str(meta.get("deleted_at"), 64) or None,
        "schema_version": CHAPTER_REVIEW_SCHEMA_VERSION,
    }

    return {
        "schema_version": CHAPTER_REVIEW_SCHEMA_VERSION,
        "review": review_obj,
        "review_content": built_content,
        "linked_practice_sets": _build_linked_practice_sets(linked_practice_sets),
    }


def validate_chapter_review_bundle(bundle: Any) -> Dict[str, Any]:
    """檢核 ChapterReview 主檔完整性、來源驗證守則與零敏感資訊規範"""
    errors: List[str] = []
    if not isinstance(bundle, dict):
        return {"valid": False, "errors": ["章節複習主檔根結構必須為 dict"]}

    rev = bundle.get("review")
    if not isinstance(rev, dict):
        return {"valid": False, "errors": ["章節複習主檔缺少 review 物件"]}

    if not is_valid_safe_id(rev.get("review_id")):
        errors.append(f"無效的 review_id：{rev.get('review_id')!r}")
    if rev.get("workspace_id") is not None and not is_valid_safe_id(rev.get("workspace_id")):
        errors.append(f"無效的 workspace_id：{rev.get('workspace_id')!r}")
    if rev.get("owner_user_id") is not None and not is_valid_safe_id(rev.get("owner_user_id")):
        errors.append(f"無效的 owner_user_id：{rev.get('owner_user_id')!r}")
    if rev.get("status") not in VALID_REVIEW_STATUSES:
        errors.append(f"無效的 status：{rev.get('status')!r}")
    if rev.get("generation_mode") not in VALID_GENERATION_MODES:
        errors.append(f"無效的 generation_mode：{rev.get('generation_mode')!r}")
    if rev.get("generation_status") not in VALID_GENERATION_STATUSES:
        errors.append(f"無效的 generation_status：{rev.get('generation_status')!r}")
    if rev.get("personalization_mode") not in VALID_PERSONALIZATION_MODES:
        errors.append(f"無效的 personalization_mode：{rev.get('personalization_mode')!r}")

    rc = bundle.get("review_content")
    if not isinstance(rc, dict):
        errors.append("缺少有效的 review_content")
    else:
        def _check_item(item: Dict[str, Any], label: str) -> None:
            st = item.get("citation_status")
            srcs = item.get("sources") or []
            if st == "cited":
                if not srcs or not all(isinstance(s, dict) and s.get("verified") is True for s in srcs):
                    errors.append(f"{label} 標記為 cited 但缺少已驗證來源")
            for s in srcs:
                if isinstance(s, dict) and s.get("file_type") == "docx" and s.get("page") is not None:
                    errors.append(f"{label} 的 DOCX 來源不得虛構 page 頁碼")

        cls_st = rc.get("chapter_learning_structure") or {}
        if isinstance(cls_st, dict):
            if cls_st.get("overview"):
                _check_item(cls_st, "chapter_learning_structure")
            for step in (cls_st.get("learning_sequence") or []):
                if isinstance(step, dict):
                    _check_item(step, "learning_sequence")
            for rel in (cls_st.get("concept_relationships") or []):
                if isinstance(rel, dict):
                    _check_item(rel, "concept_relationships")
        for key_name in (
            "core_concepts",
            "important_formulas_and_calculations",
            "common_misconceptions",
            "examples_and_applications",
        ):
            for it in (rc.get(key_name) or []):
                if isinstance(it, dict):
                    _check_item(it, key_name)

    if not isinstance(bundle.get("linked_practice_sets"), list):
        errors.append("linked_practice_sets 必須為 list")

    def _scan_forbidden(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if _is_forbidden_key(k):
                    errors.append(f"偵測到禁止落盤欄位：{path}.{k}")
                else:
                    _scan_forbidden(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _scan_forbidden(item, f"{path}[{idx}]")

    _scan_forbidden(bundle, "bundle")
    try:
        _check_no_non_finite(bundle, "bundle")
    except ValueError as exc:
        errors.append(str(exc))

    return {"valid": len(errors) == 0, "errors": errors}
