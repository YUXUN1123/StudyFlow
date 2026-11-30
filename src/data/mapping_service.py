# src/data/mapping_service.py
"""考點與教材對應服務 (Exam Topic to Material Mapping Service)

負責將教師考題分析出的主要知識點、次要知識點、公式與關鍵證據，
對應到同科目教材的 PDF 頁碼或 DOCX 段落/表格。
使用加權規則模型，提供可解釋的匹配原因與證據摘要。
"""

import os
import re
import json
import logging
from typing import Dict, Any, List, Optional, Tuple

from src.config import (
    EXAM_MATERIAL_MAPPING_FILE,
    MATERIAL_METADATA_FILE,
    MATERIAL_CONTENT_FILE,
)
from src.data.material_service import MaterialService
from src.data.exam_service import ExamService
from src.data.ai_analysis_service import AIAnalysisService

logger = logging.getLogger(__name__)

# 停用詞/過度廣泛詞彙（禁止作為主要匹配依據，且出現也不得加分）
STOP_WORDS = {
    "統計", "統計學", "機率", "資料", "數據", "計算", "分析", "題目", "問題", "求", "解",
    "下列", "何者", "何種", "敘述", "正確", "錯誤", "假設", "已知", "若", "則", "為",
    "statistics", "probability", "data", "calculate", "compute", "find", "determine",
    "following", "which", "true", "false", "given", "assume", "table", "graph"
}

# 專業術語同義詞庫（中英文雙向對應，防止同概念重複加分）
# 每個同義詞群組有一個標準規範詞 (canonical key)
CONCEPT_SYNONYM_GROUPS = [
    {
        "canonical": "常態分配",
        "synonyms": ["常態分配", "常態分佈", "常態", "z分數", "標準化", "normal distribution", "z-score", "z score", "standard normal"]
    },
    {
        "canonical": "二項分配",
        "synonyms": ["二項分配", "二項分佈", "二項", "binomial distribution", "binomial"]
    },
    {
        "canonical": "卜瓦松分配",
        "synonyms": ["卜瓦松分配", "卜瓦松分佈", "泊松分配", "泊松分佈", "poisson distribution", "poisson"]
    },
    {
        "canonical": "超幾何分配",
        "synonyms": ["超幾何分配", "超幾何分佈", "超幾何", "hypergeometric distribution", "hypergeometric"]
    },
    {
        "canonical": "均勻分配",
        "synonyms": ["均勻分配", "均勻分佈", "uniform distribution", "uniform"]
    },
    {
        "canonical": "指數分配",
        "synonyms": ["指數分配", "指數分佈", "exponential distribution", "exponential"]
    },
    {
        "canonical": "貝氏定理",
        "synonyms": ["貝氏定理", "貝葉斯", "事後機率", "後驗機率", "bayes' theorem", "bayes' rule", "posterior probability"]
    },
    {
        "canonical": "共變異數",
        "synonyms": ["共變異數", "協方差", "covariance"]
    },
    {
        "canonical": "相關係數",
        "synonyms": ["相關係數", "皮爾森相關", "correlation coefficient", "correlation"]
    },
    {
        "canonical": "盒狀圖",
        "synonyms": ["盒狀圖", "箱形圖", "箱型圖", "boxplot", "box plot", "box-and-whisker"]
    },
    {
        "canonical": "直方圖",
        "synonyms": ["直方圖", "柱狀圖", "組距", "histogram", "class width", "class boundaries"]
    },
    {
        "canonical": "列聯表",
        "synonyms": ["列聯表", "交叉表", "交叉列聯表", "contingency table", "cross-tabulation"]
    },
    {
        "canonical": "周延事件",
        "synonyms": ["周延事件", "窮盡事件", "周延", "collectively exhaustive", "exhaustive"]
    },
    {
        "canonical": "互斥事件",
        "synonyms": ["互斥事件", "互斥", "mutually exclusive", "disjoint"]
    },
    {
        "canonical": "獨立事件",
        "synonyms": ["獨立事件", "獨立", "independent events", "independent"]
    },
    {
        "canonical": "條件機率",
        "synonyms": ["條件機率", "conditional probability"]
    },
    {
        "canonical": "中央極限定理",
        "synonyms": ["中央極限定理", "中心極限定理", "central limit theorem"]
    },
    {
        "canonical": "期望值",
        "synonyms": ["期望值", "預期值", "expected value", "expectation"]
    },
    {
        "canonical": "變異數",
        "synonyms": ["變異數", "方差", "標準差", "variance", "standard deviation"]
    },
    {
        "canonical": "柴比雪夫定理",
        "synonyms": ["柴比雪夫定理", "柴比雪夫", "chebyshev", "chebyshev's theorem"]
    },
    {
        "canonical": "經驗法則",
        "synonyms": ["經驗法則", "68-95-99.7", "empirical rule"]
    }
]


class MappingService:
    """考題與教材對應核心服務"""

    STORAGE_FILE = EXAM_MATERIAL_MAPPING_FILE

    @classmethod
    def _ensure_storage(cls) -> None:
        """確保儲存檔案存在"""
        os.makedirs(os.path.dirname(cls.STORAGE_FILE), exist_ok=True)
        if not os.path.exists(cls.STORAGE_FILE):
            with open(cls.STORAGE_FILE, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)

    @classmethod
    def _normalize_subject(cls, subject: str) -> str:
        """正規化科目名稱以支援同科目不同標註 (如: 統計學(一) -> 統計學)
        
        注意：只移除括號與序號標註（如 (一), (二), (1), (2)），不可破壞不同學科（如 作業系統）。
        """
        if not subject:
            return ""
        # 移除括號及其內部序號標註
        s = re.sub(r'[\(（][一二三四1234I|V|X]+[\)）]', '', subject)
        # 移除學期、年度等尾綴
        s = re.sub(r'[\s_]+', '', s)
        return s.strip()

    @classmethod
    def is_subject_compatible(cls, exam_subject: str, material_subject: str) -> bool:
        """嚴格科目隔離檢查：判斷考卷科目與教材科目是否相同
        
        支援 '統計學' 與 '統計學(一)' 或 '統計' 的等價配對，
        但嚴格禁止跨學科（如 統計學 與 作業系統、經濟學）。
        """
        norm_exam = cls._normalize_subject(exam_subject)
        norm_mat = cls._normalize_subject(material_subject)
        if not norm_exam or not norm_mat:
            return False

        # 完全相等
        if norm_exam == norm_mat:
            return True

        # 若其中一方為縮寫 (例如 '統計' vs '統計學')
        if (norm_exam in norm_mat or norm_mat in norm_exam) and min(len(norm_exam), len(norm_mat)) >= 2:
            return True

        return False

    @classmethod
    def _find_synonyms(cls, term: str) -> Tuple[Optional[str], List[str]]:
        """尋找特定關鍵詞的所屬同義詞組及同義詞清單"""
        if not term:
            return None, []
        term_clean = term.strip().lower()
        for group in CONCEPT_SYNONYM_GROUPS:
            synonyms_lower = [s.lower() for s in group["synonyms"]]
            if term_clean in synonyms_lower or any(s in term_clean for s in synonyms_lower if len(s) >= 3):
                return group["canonical"], group["synonyms"]
        return None, []

    @classmethod
    def extract_search_keywords(cls, question_pedagogy: Dict[str, Any]) -> Dict[str, Any]:
        """提取主要考點、次要考點、公式與關鍵證據，並建立同義詞映射與停用詞過濾
        
        Returns:
            Dict: {
                "primary_topic": str,
                "primary_canonical": Optional[str],
                "primary_synonyms": List[str],
                "secondary_topics": List[str],
                "formulas": List[str],
                "key_evidence": List[str]
            }
        """
        primary_topic = (question_pedagogy.get("primary_topic") or "").strip()
        secondary_topics_raw = question_pedagogy.get("secondary_topics") or []
        formulas_raw = question_pedagogy.get("formulas_used") or []
        evidence_raw = question_pedagogy.get("key_evidence") or ""

        # 主要考點同義詞尋找
        p_canonical, p_synonyms = cls._find_synonyms(primary_topic)
        if not p_synonyms and primary_topic:
            p_synonyms = [primary_topic]

        # 次要考點過濾
        secondary_topics = []
        for sec in secondary_topics_raw:
            sec_clean = sec.strip()
            if sec_clean and sec_clean.lower() not in STOP_WORDS and sec_clean != primary_topic:
                secondary_topics.append(sec_clean)

        # 公式過濾與清理 (支援 str 與 dict 格式，dict 包含 name, formula, purpose)
        formulas = []
        for f in formulas_raw:
            if isinstance(f, str):
                f_clean = f.strip()
                if f_clean and len(f_clean) >= 2:
                    formulas.append(f_clean)
            elif isinstance(f, dict):
                # 提取公式名稱或算式本身
                f_name = (f.get("name") or "").strip()
                f_expr = (f.get("formula") or "").strip()
                if f_name and len(f_name) >= 2:
                    formulas.append(f_name)
                if f_expr and len(f_expr) >= 2:
                    formulas.append(f_expr)

        # 關鍵證據分割與停用詞過濾
        key_evidence = []
        if isinstance(evidence_raw, str):
            parts = re.split(r'[,;，、\n]+', evidence_raw)
            for part in parts:
                p_str = part.strip()
                if p_str and len(p_str) >= 2 and p_str.lower() not in STOP_WORDS:
                    key_evidence.append(p_str)
        elif isinstance(evidence_raw, list):
            for part in evidence_raw:
                p_str = str(part).strip()
                if p_str and len(p_str) >= 2 and p_str.lower() not in STOP_WORDS:
                    key_evidence.append(p_str)

        return {
            "primary_topic": primary_topic,
            "primary_canonical": p_canonical,
            "primary_synonyms": p_synonyms,
            "secondary_topics": secondary_topics,
            "formulas": formulas,
            "key_evidence": key_evidence,
        }

    @classmethod
    def _create_excerpt_snippet(cls, text: str, matched_terms: List[str], max_length: int = 150) -> str:
        """從文本中擷取包含匹配關鍵字的上下文摘要 (Snippet)"""
        if not text or not matched_terms:
            return text[:max_length].strip() + ("..." if len(text) > max_length else "")

        first_pos = len(text)
        first_term = ""
        text_lower = text.lower()
        for term in matched_terms:
            pos = text_lower.find(term.lower())
            if 0 <= pos < first_pos:
                first_pos = pos
                first_term = term

        if first_pos == len(text):
            return text[:max_length].strip() + ("..." if len(text) > max_length else "")

        start = max(0, first_pos - 40)
        end = min(len(text), first_pos + len(first_term) + 90)
        snippet = text[start:end].replace("\n", " ").strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
        return snippet

    @classmethod
    def _score_text_content(cls, text: str, kw_info: Dict[str, Any]) -> Tuple[float, List[str], str]:
        """對單一文字區塊（PDF單頁或DOCX段落/表格）進行加權計分
        
        計分規則與權重：
        1. 主要知識點（最高權重）：
           - 同義詞組內只要有匹配即計 +5.0 分，同一概念之多個同義詞不重複累計（避免洗分）。
           - 頻率上限：同一概念在同一頁/區塊最多計入 1 次基礎加分 (+5.0) 及至多 +0.5 的額外頻次獎勵（上限 5.5）。
        2. 重要公式（高權重）：
           - 每個公式匹配計 +3.5 分，最多累加 2 個公式 (+7.0)。
        3. 次要知識點（中權重）：
           - 每個次要考點匹配計 +2.0 分，最多累計 2 個次要考點 (+4.0)。
        4. 關鍵證據（補充權重）：
           - 每個有效關鍵證據詞匹配計 +1.5 分，最多累計 2 個證據詞 (+3.0)。
        5. 停用詞/過度廣泛詞（如「統計」「機率」「資料」）：
           - 不計分，禁止推高相關度。
           
        Returns:
            Tuple[score, match_reasons, snippet]
        """
        if not text or not text.strip():
            return 0.0, [], ""

        text_lower = text.lower()
        total_score = 0.0
        match_reasons = []
        matched_terms_for_snippet = []

        # 1. 主要知識點比對
        p_matched = False
        p_matched_term = None
        for syn in kw_info.get("primary_synonyms", []):
            syn_lower = syn.lower()
            if syn_lower and syn_lower in text_lower:
                p_matched = True
                p_matched_term = syn
                matched_terms_for_snippet.append(syn)
                break  # 同一概念不重複計分

        if p_matched:
            # 檢查頻次（ capped at +0.5 bonus ）
            count = text_lower.count(p_matched_term.lower())
            freq_bonus = 0.5 if count >= 3 else (0.2 if count == 2 else 0.0)
            p_score = 5.0 + freq_bonus
            total_score += p_score
            match_reasons.append(f"命中主要考點「{kw_info['primary_topic']}」(詞彙: {p_matched_term}, +{p_score:.1f}分)")

        # 2. 重要公式比對
        formulas_matched = 0
        for f in kw_info.get("formulas", []):
            if formulas_matched >= 2:
                break
            f_lower = f.lower()
            if f_lower in text_lower:
                total_score += 3.5
                formulas_matched += 1
                matched_terms_for_snippet.append(f)
                match_reasons.append(f"命中公式「{f}」(+3.5分)")

        # 3. 次要知識點比對
        sec_matched = 0
        for sec in kw_info.get("secondary_topics", []):
            if sec_matched >= 2:
                break
            sec_lower = sec.lower()
            if sec_lower in text_lower:
                # 尋找次要考點同義詞
                total_score += 2.0
                sec_matched += 1
                matched_terms_for_snippet.append(sec)
                match_reasons.append(f"命中次要考點「{sec}」(+2.0分)")

        # 4. 關鍵證據比對
        ev_matched = 0
        for ev in kw_info.get("key_evidence", []):
            if ev_matched >= 2:
                break
            ev_lower = ev.lower()
            if ev_lower in text_lower:
                total_score += 1.5
                ev_matched += 1
                matched_terms_for_snippet.append(ev)
                match_reasons.append(f"命中關鍵證據「{ev}」(+1.5分)")

        snippet = cls._create_excerpt_snippet(text, matched_terms_for_snippet)
        return total_score, match_reasons, snippet

    @classmethod
    def match_question_to_materials(
        cls,
        question_pedagogy: Dict[str, Any],
        exam_subject: str,
        materials_override: Optional[List[Dict[str, Any]]] = None,
        contents_override: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """針對單一題目，在同科目的教材中進行檢索與加權比對
        
        Args:
            question_pedagogy: 題目教學法資訊 (包含 primary_topic, secondary_topics, formulas_used, key_evidence 等)
            exam_subject: 考題所屬科目 (用於嚴格科目隔離)
            materials_override: 測試時可傳入的教材列表 override
            contents_override: 測試時可傳入的教材內容 override
            
        Returns:
            List[Dict]: 匹配結果清單，依相關性與分數降冪排列，已過濾「未找到」之頁面
        """
        # 1. 取得所有教材中繼資料與內容
        if materials_override is not None:
            all_materials = materials_override
        else:
            all_materials = MaterialService.get_all_materials()

        if contents_override is not None:
            all_contents = contents_override
        else:
            try:
                if os.path.exists(MATERIAL_CONTENT_FILE):
                    with open(MATERIAL_CONTENT_FILE, "r", encoding="utf-8") as f:
                        all_contents = json.load(f)
                else:
                    all_contents = {}
            except Exception as e:
                logger.error(f"Failed to read material contents: {e}")
                all_contents = {}

        # 2. 嚴格科目隔離過濾
        target_materials = [
            m for m in all_materials
            if cls.is_subject_compatible(exam_subject, m.get("subject", ""))
        ]

        if not target_materials:
            return []

        # 3. 提取搜尋關鍵詞與同義詞
        kw_info = cls.extract_search_keywords(question_pedagogy)
        candidates = []

        # 4. 逐一檢索教材頁面/段落
        for mat in target_materials:
            mat_id = mat.get("material_id")
            mat_title = mat.get("title") or mat.get("original_filename", "未命名教材")
            file_type = mat.get("file_type", "").lower()
            content_data = all_contents.get(mat_id, {})

            if file_type == "pdf":
                pages = content_data.get("pages", [])
                for p in pages:
                    page_num = p.get("page", 1)
                    page_text = p.get("text", "")
                    score, reasons, snippet = cls._score_text_content(page_text, kw_info)

                    # 分類相關程度
                    if score >= 6.5:
                        relevance = "高度相關"
                    elif score >= 2.5:
                        relevance = "部分相關"
                    else:
                        continue  # 未找到 (<2.5) 不收錄

                    candidates.append({
                        "material_id": mat_id,
                        "material_title": mat_title,
                        "file_type": "pdf",
                        "location_type": "page",
                        "page": page_num,
                        "section_info": f"第 {page_num} 頁",
                        "score": round(score, 2),
                        "relevance": relevance,
                        "match_reasons": reasons,
                        "evidence_snippet": snippet,
                    })

            elif file_type == "docx":
                sections = content_data.get("sections", [])
                for sec in sections:
                    sec_type = sec.get("type", "paragraph")
                    sec_idx = sec.get("index", 0)
                    sec_text = sec.get("text", "")
                    style = sec.get("style", "")

                    score, reasons, snippet = cls._score_text_content(sec_text, kw_info)

                    if score >= 6.5:
                        relevance = "高度相關"
                    elif score >= 2.5:
                        relevance = "部分相關"
                    else:
                        continue

                    sec_label = f"標題: {sec_text[:20]}..." if sec_type == "heading" else (
                        f"表格 #{sec_idx + 1}" if sec_type == "table" else f"第 {sec_idx + 1} 段"
                    )

                    candidates.append({
                        "material_id": mat_id,
                        "material_title": mat_title,
                        "file_type": "docx",
                        "location_type": sec_type,
                        "page": None,  # DOCX 嚴禁偽造頁碼
                        "section_index": sec_idx,
                        "section_style": style,
                        "section_info": sec_label,
                        "score": round(score, 2),
                        "relevance": relevance,
                        "match_reasons": reasons,
                        "evidence_snippet": snippet,
                    })

        # 5. 排序：先按 relevance (高度相關 > 部分相關)，再按 score 降冪
        rel_priority = {"高度相關": 2, "部分相關": 1}
        candidates.sort(key=lambda x: (rel_priority.get(x["relevance"], 0), x["score"]), reverse=True)
        return candidates

    @classmethod
    def map_exam_topics_to_materials(
        cls,
        exam_id: str,
        subject: str,
        teacher: str = "全部教師",
        year: str = "全部學年度",
        exam_type: str = "全部考試類型",
    ) -> Dict[str, Any]:
        """批次對應整份考卷的所有題目，並持久化至 exam_material_mappings.json
        
        具備冪等性：若同一 exam_id 已存在紀錄，則覆蓋更新，不產生重複記錄。
        """
        cls._ensure_storage()

        # 1. 取得該考題之 AI 分析題目資料 (31題)
        # 從 ExamService 取得考卷中繼資料
        all_exams = ExamService.get_all_exams()
        target_exam = next((e for e in all_exams if e.get("id") == exam_id or e.get("exam_id") == exam_id), None)
        
        # 若傳入之 subject 與 metadata 略有出入，以 metadata 為準，或以傳入為準
        real_subject = target_exam.get("subject", subject) if target_exam else subject
        real_teacher = target_exam.get("teacher", teacher) if target_exam else teacher

        # 嘗試從 cache 讀取完整 31 題
        cache = AIAnalysisService._load_cache()
        classified_questions = []

        # 遍歷 cache 尋找符合該 exam 的 classified_questions
        for cache_key, cache_val in cache.items():
            if isinstance(cache_val, dict) and "classified_questions" in cache_val:
                qs = cache_val.get("classified_questions", [])
                if qs and (real_subject in cache_key or not real_subject):
                    classified_questions = qs
                    break

        if not classified_questions:
            # 若快取中沒有，嘗試透過 QuestionService / AIAnalysisService 取得題目並分類
            try:
                from src.data.question_service import QuestionService
                q_map = QuestionService._load_all()
                exam_qs = q_map.get(exam_id, [])
                if exam_qs:
                    classified_questions = [
                        AIAnalysisService._classify_question_pedagogy(q)
                        for q in exam_qs
                    ]
            except Exception as e:
                logger.warning(f"Could not load questions directly for exam {exam_id}: {e}")

        # 2. 逐題進行對應
        question_mappings = []
        high_rel_count = 0
        partial_rel_count = 0
        unmatched_count = 0

        for q in classified_questions:
            matches = cls.match_question_to_materials(q, exam_subject=real_subject)
            best_match = matches[0] if matches else None

            if best_match:
                if best_match["relevance"] == "高度相關":
                    high_rel_count += 1
                else:
                    partial_rel_count += 1
            else:
                unmatched_count += 1

            question_mappings.append({
                "display_number": q.get("display_number"),
                "question_type": q.get("question_type"),
                "page": q.get("page"),
                "stem_preview": q.get("stem_preview"),
                "primary_topic": q.get("primary_topic"),
                "secondary_topics": q.get("secondary_topics", []),
                "formulas_used": q.get("formulas_used", []),
                "key_evidence": q.get("key_evidence", ""),
                "matches": matches,
                "best_match": best_match,
                "status": "已對應" if matches else "未找到對應教材"
            })

        # 3. 建立整體對應紀錄
        mapping_record = {
            "exam_id": exam_id,
            "subject": real_subject,
            "teacher": real_teacher,
            "total_questions": len(classified_questions),
            "matched_questions": high_rel_count + partial_rel_count,
            "high_relevance_count": high_rel_count,
            "partial_relevance_count": partial_rel_count,
            "unmatched_count": unmatched_count,
            "questions": question_mappings,
        }

        # 4. 儲存至 exam_material_mappings.json (冪等更新)
        records = cls.get_all_mappings()
        existing_idx = next((i for i, r in enumerate(records) if r.get("exam_id") == exam_id), None)
        if existing_idx is not None:
            records[existing_idx] = mapping_record
        else:
            records.append(mapping_record)

        try:
            with open(cls.STORAGE_FILE, "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
            logger.info(f"Successfully saved exam mapping for exam_id={exam_id}")
        except Exception as e:
            logger.error(f"Failed to save exam mapping: {e}")

        return mapping_record

    @classmethod
    def get_all_mappings(cls) -> List[Dict[str, Any]]:
        """取得所有考題與教材對應紀錄"""
        cls._ensure_storage()
        try:
            with open(cls.STORAGE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to read mapping file: {e}")
            return []

    @classmethod
    def get_mappings_by_exam_id(cls, exam_id: str) -> Optional[Dict[str, Any]]:
        """依 exam_id 取得對應紀錄"""
        records = cls.get_all_mappings()
        return next((r for r in records if r.get("exam_id") == exam_id), None)
