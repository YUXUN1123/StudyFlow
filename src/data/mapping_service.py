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
    "統計", "統計學", "機率", "事件", "資料", "數據", "計算", "分析", "題目", "問題", "求", "解",
    "下列", "何者", "何種", "敘述", "正確", "錯誤", "假設", "已知", "若", "則", "為",
    "statistics", "probability", "event", "events", "data", "calculate", "compute", "find", "determine",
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
    },
    {
        "canonical": "全機率定理",
        "synonyms": ["全機率定理", "全機率", "law of total probability", "total probability theorem", "total probability"]
    },
    {
        "canonical": "聯合機率",
        "synonyms": ["聯合機率", "交集機率", "joint probability", "intersection probability"]
    },
    {
        "canonical": "事件補集",
        "synonyms": ["事件補集", "補集定理", "補集", "互補事件", "complement rule", "complementary events", "complement of an event"]
    },
    {
        "canonical": "樣本空間",
        "synonyms": ["樣本空間", "sample space"]
    },
    {
        "canonical": "事件交集",
        "synonyms": ["事件交集", "交集", "intersection"]
    },
    {
        "canonical": "事件聯集",
        "synonyms": ["事件聯集", "聯集", "union"]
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
    def evaluate_subject_compatibility(
        cls,
        exam_subject: str,
        material_subject: str,
        *,
        exam_subject_id: Optional[str] = None,
        material_subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        taxonomy_service: Optional[Any] = None,
        taxonomy_resolver: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """以 TaxonomyResolver 評估兩個科目是否相容（完全廢除不安全的子字串模糊配對）。

        回傳結構化診斷：
        - matched: bool
        - status: 'matched' | 'ambiguous_pending' | 'unclassified' | 'mismatch'
        - match_type: 'subject_id' | 'exact_name' | 'explicit_alias' | 'legacy_seq_exact' | 'none'
        - reason: 說明文字
        """
        from src.data.taxonomy_models import (
            is_placeholder_label,
            normalize_canonical_key,
            normalize_legacy_subject_key,
        )
        from src.data.taxonomy_resolver import TaxonomyResolver

        resolver = taxonomy_resolver or TaxonomyResolver(taxonomy_service)
        res_a = resolver.resolve_subject(exam_subject, subject_id=exam_subject_id, workspace_id=workspace_id)
        res_b = resolver.resolve_subject(material_subject, subject_id=material_subject_id, workspace_id=workspace_id)

        if not res_a["subject_id"] and not res_a["canonical_key"]:
            return {"matched": False, "status": "unclassified", "match_type": "none", "reason": "來源科目未分類"}
        if not res_b["subject_id"] and not res_b["canonical_key"]:
            return {"matched": False, "status": "unclassified", "match_type": "none", "reason": "目標科目未分類"}

        # 1. 雙方皆已登記為正式科目節點 -> 嚴格以同範圍 subject_id 判定（支援顯式 aliases）
        if res_a["subject_id"] and res_b["subject_id"]:
            if res_a["subject_id"] == res_b["subject_id"]:
                mtype = (
                    "explicit_alias"
                    if ("explicit_alias" in (res_a["match_type"], res_b["match_type"]))
                    else "subject_id"
                )
                return {"matched": True, "status": "matched", "match_type": mtype, "reason": "已確認科目 ID／別名一致"}
            return {"matched": False, "status": "mismatch", "match_type": "none", "reason": "不同正式科目 ID"}

        # 2. 僅單方已登記 -> 不可靜默合併；若尾端序號相同則標示待確認（ambiguous_pending）
        if res_a["subject_id"] or res_b["subject_id"]:
            seq_a = normalize_legacy_subject_key(res_a["subject_name"])
            seq_b = normalize_legacy_subject_key(res_b["subject_name"])
            if seq_a and seq_a == seq_b:
                return {
                    "matched": False,
                    "status": "ambiguous_pending",
                    "match_type": "none",
                    "reason": "一方已建立正式科目而另一方為舊名稱變體，請手動確認別名整併，不可靜默合併",
                }
            return {"matched": False, "status": "mismatch", "match_type": "none", "reason": "科目不一致"}

        # 3. 雙方皆為未登記舊資料 -> 唯讀安全比對（僅允許精確相等或去除尾端學期序號 (一)/(1) 後精確相等）
        if res_a["canonical_key"] == res_b["canonical_key"]:
            return {"matched": True, "status": "matched", "match_type": "exact_name", "reason": "舊資料科目名稱完全一致"}

        seq_a = normalize_legacy_subject_key(res_a["subject_name"])
        seq_b = normalize_legacy_subject_key(res_b["subject_name"])
        if seq_a and seq_a == seq_b:
            return {
                "matched": True,
                "status": "matched",
                "match_type": "legacy_seq_exact",
                "reason": "舊資料同科目不同學期序號唯讀相容",
            }

        # 若疑似簡稱（如「統計」對「統計學」），絕不自動當作 matched，改標示為待確認
        root_a = seq_a[:-1] if (len(seq_a) >= 3 and seq_a.endswith("學")) else seq_a
        root_b = seq_b[:-1] if (len(seq_b) >= 3 and seq_b.endswith("學")) else seq_b
        if root_a and root_a == root_b and not is_placeholder_label(exam_subject) and not is_placeholder_label(material_subject):
            return {
                "matched": False,
                "status": "ambiguous_pending",
                "match_type": "none",
                "reason": "偵測到疑似科目簡稱差異，請由使用者確認是否設定為別名（不自動合併）",
            }

        return {"matched": False, "status": "mismatch", "match_type": "none", "reason": "不同科目（已停用不安全子字串配對）"}

    @classmethod
    def is_subject_compatible(
        cls,
        exam_subject: str,
        material_subject: str,
        *,
        exam_subject_id: Optional[str] = None,
        material_subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        taxonomy_service: Optional[Any] = None,
        taxonomy_resolver: Optional[Any] = None,
    ) -> bool:
        """嚴格科目隔離檢查：優先使用 TaxonomyResolver（正式 ID、workspace_id、aliases），
        完全移除不安全的 substring matching（杜絕「數學」誤配「離散數學」）。
        """
        verdict = cls.evaluate_subject_compatibility(
            exam_subject,
            material_subject,
            exam_subject_id=exam_subject_id,
            material_subject_id=material_subject_id,
            workspace_id=workspace_id,
            taxonomy_service=taxonomy_service,
            taxonomy_resolver=taxonomy_resolver,
        )
        return bool(verdict["matched"])

    @classmethod
    def _split_bilingual_terms(cls, term: str) -> List[str]:
        """通用雙語與括號名稱拆解，支援 '/', '()', '（）'
        
        - 保留原始名稱。
        - 拆解雙語標籤（如 'Stack / 堆疊' -> ['Stack / 堆疊', 'Stack', '堆疊']）。
        - 過濾一般括號內的長篇補充說明（如 'Stack（後進先出資料結構）'），避免將整段說明當成同義詞。
        """
        if not term or not term.strip():
            return []
        term_clean = term.strip()
        results = [term_clean]
        seen = {term_clean.lower()}

        def _add(candidate: str):
            c = candidate.strip()
            if not c or len(c) < 2 or c.lower() in STOP_WORDS:
                return
            if c.lower() not in seen:
                seen.add(c.lower())
                results.append(c)

        # 1. 提取括號內外文字
        paren_matches = re.findall(r'[\(（]([^\)）]+)[\)）]', term_clean)
        outside = re.sub(r'[\(（][^\)）]+[\)）]', '', term_clean).strip()

        if outside and outside.lower() != term_clean.lower():
            for part in re.split(r'\s*/\s*', outside):
                _add(part)

        # 括號內若為簡短雙語名稱（非長篇解釋），才納入拆解
        explanatory_cues = ["資料結構", "後進先出", "先進先出", "說明", "範例", "例題", "待人工確認", "應用"]
        for inner in paren_matches:
            inner_clean = inner.strip()
            is_explanatory = (
                len(inner_clean) > 25
                or any(cue in inner_clean for cue in explanatory_cues)
            )
            if not is_explanatory:
                for part in re.split(r'\s*/\s*', inner_clean):
                    _add(part)

        # 2. 若無括號但有 '/'，直接拆解
        if not paren_matches and "/" in term_clean:
            for part in re.split(r'\s*/\s*', term_clean):
                _add(part)

        return results

    @classmethod
    def _term_in_text(cls, term: str, text_lower: str) -> Tuple[bool, int]:
        """安全關鍵詞比對：短英文縮寫 (<=4字元) 採用單字邊界比對，避免子字串誤判"""
        if not term or not text_lower:
            return False, 0
        t_lower = term.strip().lower()
        if not t_lower:
            return False, 0

        if re.fullmatch(r'[a-z0-9_+-]{1,4}', t_lower):
            pattern = r'(?<![a-z0-9_])' + re.escape(t_lower) + r'(?![a-z0-9_])'
            hits = re.findall(pattern, text_lower)
            return len(hits) > 0, len(hits)

        count = text_lower.count(t_lower)
        return count > 0, count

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

        # 主要考點同義詞尋找 (若主要考點本身為停用詞，則不進行匹配)
        if primary_topic.lower() in STOP_WORDS:
            p_canonical, p_synonyms = None, []
        else:
            p_canonical, p_synonyms = cls._find_synonyms(primary_topic)
            split_terms = cls._split_bilingual_terms(primary_topic)
            if not p_synonyms:
                p_synonyms = split_terms
            else:
                existing_lower = {s.lower() for s in p_synonyms}
                p_synonyms = list(p_synonyms) + [t for t in split_terms if t.lower() not in existing_lower]

        # 次要考點過濾與同義詞擴展
        secondary_topics = []
        secondary_topic_groups = []
        for sec in secondary_topics_raw:
            sec_clean = sec.strip()
            if sec_clean and sec_clean.lower() not in STOP_WORDS and sec_clean != primary_topic:
                secondary_topics.append(sec_clean)
                s_canonical, s_synonyms = cls._find_synonyms(sec_clean)
                split_sec = cls._split_bilingual_terms(sec_clean)
                if not s_synonyms:
                    s_synonyms = split_sec
                else:
                    existing_lower = {s.lower() for s in s_synonyms}
                    s_synonyms = list(s_synonyms) + [t for t in split_sec if t.lower() not in existing_lower]
                secondary_topic_groups.append({
                    "topic": sec_clean,
                    "canonical": s_canonical or sec_clean,
                    "synonyms": s_synonyms,
                })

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
            "secondary_topic_groups": secondary_topic_groups,
            "formulas": formulas,
            "key_evidence": key_evidence,
        }

    @classmethod
    def normalize_math_text(cls, s: str) -> str:
        """正規化數學算式字串，去除不影響數學語意的空格與排版差異
        
        - 替換特殊字元： -> =,  -> +,  -> ...
        - 統一乘法符號為 '*'（不可刪除，以區分 x * y 與 xy）
        - 保留交集 '∩' 與聯集 '∪' 獨立符號（不轉為 and/or，避免與英文單字混淆）
        - 保留數學變數大小寫（如超幾何分配 N, K 與 n, k），僅消除多餘空白
        """
        if not s:
            return ""
        s = s.replace("", "=").replace("", "+").replace("", "...")
        s = s.replace("×", "*").replace("·", "*")
        # 消除空白，但保留大小寫與運算符號
        s = re.sub(r'\s+', '', s)
        return s

    @classmethod
    def identify_formula_type(cls, formula_str: str) -> str:
        """結構化辨識公式所屬之數學類型
        
        嚴格區分結構，不可僅憑有 P、等號或除號就判定：
        - bayes_theorem: 貝氏定理 (分子為先驗與條件乘積，分母為全機率展開或條件比值)
        - conditional_probability: 條件機率定義 (方向敏感 P(A|B) = P(A and B) / P(B))
        - general_multiplication: 一般乘法法則 P(A and B) = P(A|B)P(B)
        - independent_multiplication: 獨立事件乘法 P(A and B) = P(A)P(B) 或 P(A|B)=P(A)
        - complement_probability: 補集機率 P(A) = 1 - P(A^c) 或 1 - P(...)
        - binomial_distribution: 二項分配公式 C(n,k)*p^k*(1-p)^(n-k) 或 n*p*(1-p)
        - poisson_distribution: 卜瓦松分配公式 λ^k * e^(-λ) / k!
        - hypergeometric_distribution: 超幾何分配公式 C(K,k)*C(N-K,n-k)/C(N,n)
        - z_score: 標準常態 Z 分數 (X - μ) / σ
        - expectation_variance: 期望值與變異數算式 E(X)=..., Var(X)=..., Cov(X,Y)=...
        
        若結構不完整或無法確定，回傳 'unrecognized'，嚴禁強行配對。
        """
        if not formula_str or len(formula_str.strip()) < 3:
            return "unrecognized"
            
        norm = cls.normalize_math_text(formula_str)
        norm_lower = norm.lower()

        # 1. 常態標準化 Z 分數 (先於通用除法辨識)
        if "z=(x-" in norm_lower or "zscore" in norm_lower or "z分数" in norm_lower or "z分數" in norm_lower or "標準化分數" in formula_str:
            return "z_score"

        # 2. 貝氏定理結構: P(B|A) = P(A|B)*P(B) / [分母]
        if re.search(r'p\([^)]+\|[^)]+\)=\[?p\([^)]+\|[^)]+\)\*?p\([^)]+\)\]?/', norm_lower):
            return "bayes_theorem"
        if ("bayes" in norm_lower or "貝氏" in formula_str) and ("p(" in norm_lower or "/" in norm_lower):
            return "bayes_theorem"

        # 3. 一般乘法法則: P(A and B) = P(A|B)*P(B) 或 P(A∩B) = P(A|B)*P(B)
        if re.search(r'p\([^)]+(∩|and)[^)]+\)=p\([^)]+\|[^)]+\)\*?p\(', norm_lower):
            return "general_multiplication"
        if ("generalmultiplication" in norm_lower or "一般乘法" in formula_str or "乘法法則" in formula_str) and "p(" in norm_lower:
            if "|" in norm_lower:
                return "general_multiplication"

        # 4. 獨立事件乘法: P(A and B) = P(A)*P(B) 或 P(A∩B) = P(A)*P(B) 或 P(A|B) = P(A)
        if re.search(r'p\([^)]+(∩|and)[^)]+\)=p\([^)]+\)\*?p\(', norm_lower) and "|" not in norm_lower:
            return "independent_multiplication"
        if re.search(r'p\([^)]+\|[^)]+\)=p\([^)]+\)', norm_lower) and "/" not in norm_lower:
            return "independent_multiplication"
        if ("independent" in norm_lower or "獨立事件" in formula_str) and "p(" in norm_lower:
            return "independent_multiplication"

        # 5. 條件機率定義: P(A|B) = P(A and B) / P(B) 或 P(A∩B) / P(B)
        if re.search(r'p\([^)]+\|[^)]+\)=p\([^)]+(∩|and)[^)]+\)/p\(', norm_lower):
            return "conditional_probability"
        if re.search(r'p\([^)]+\|[^)]+\)=p\([^)]+\)/p\(', norm_lower):
            return "conditional_probability"
        if ("conditional" in norm_lower or "條件機率" in formula_str) and "p(" in norm_lower and "/" in norm_lower:
            return "conditional_probability"

        # 6. 補集機率: P(...) = 1 - P(...) 或 1 - (1-p)
        if re.search(r'p\([^)]+\)=1-p\(', norm_lower) or re.search(r'1-\(1-p\)', norm_lower) or "1-p(" in norm_lower:
            return "complement_probability"
        if ("complement" in norm_lower or "補集" in formula_str or "互補" in formula_str) and "1-" in norm_lower:
            return "complement_probability"

        # 7. 二項分配 PMF 或 變異數
        if "c(n,k)" in norm_lower or "c(n,x)" in norm_lower or "p^k" in norm_lower or "p^x" in norm_lower:
            return "binomial_distribution"
        if "var(x)=n" in norm_lower and "(1-p)" in norm_lower:
            return "binomial_distribution"
        if ("binomial" in norm_lower or "二項分配" in formula_str) and ("p^" in norm_lower or "n*" in norm_lower or "p(" in norm_lower):
            return "binomial_distribution"

        # 8. 卜瓦松分配 PMF
        if ("lambda" in norm_lower or "λ" in formula_str) and ("e^" in norm_lower or "!" in norm_lower or "e-" in norm_lower):
            return "poisson_distribution"
        if ("poisson" in norm_lower or "卜瓦松" in formula_str or "泊松" in formula_str) and ("λ" in formula_str or "lambda" in norm_lower or "!" in norm_lower):
            return "poisson_distribution"

        # 9. 超幾何分配 PMF (保留 N, K 與 n, k 大小寫區分)
        if ("C(K,k)" in norm or "C(N-K,n-k)" in norm or "C(N,n)" in norm) and "/" in norm:
            return "hypergeometric_distribution"
        if ("hypergeometric" in norm_lower or "超幾何" in formula_str) and "C(" in norm:
            return "hypergeometric_distribution"

        # 10. 拆分為期望值、變異數、共變異數
        if "e(x)=" in norm_lower or "e(c)=" in norm_lower or "expectedvalue" in norm_lower:
            return "expected_value"
        if "cov(" in norm_lower or "covariance" in norm_lower:
            return "covariance"
        if "var(" in norm_lower or "σ=" in formula_str or "σ_x=" in norm_lower or "σ_p=" in norm_lower:
            return "variance"

        return "unrecognized"

    @classmethod
    def match_formula_in_text(cls, formula_candidate: str, text: str) -> Tuple[bool, str]:
        """檢驗單一公式候選詞是否匹配教材文字
        
        Returns:
            Tuple[matched: bool, match_type: str]
        """
        if not formula_candidate or not text:
            return False, "unrecognized"

        norm_f = cls.normalize_math_text(formula_candidate)
        norm_t = cls.normalize_math_text(text)
        norm_t_lower = norm_t.lower()

        # 1. 忽略空白及排版差異之直接子字串匹配 (保留大小寫與乘號，高信心精確匹配)
        if len(norm_f) >= 4 and norm_f in norm_t:
            return True, "exact_normalized"

        # 2. 結構化公式型態判定
        ftype = cls.identify_formula_type(formula_candidate)
        if ftype == "unrecognized":
            return False, "unrecognized"

        # 3. 依公式結構類型在教材文字中檢驗特定數學結構
        text_lower = text.lower()

        if ftype == "bayes_theorem":
            # 教材中包含貝氏定理公式結構 (通用或代入例題)
            if "p(s|d)=" in norm_t_lower and ("p(d|s)p(s)" in norm_t_lower or "p(d|s)*p(s)" in norm_t_lower):
                return True, "bayes_theorem"
            if "p(b|a)=" in norm_t_lower and ("p(a|b)p(b)" in norm_t_lower or "p(a|b)*p(b)" in norm_t_lower):
                return True, "bayes_theorem"
            if ("貝氏定理" in text or "bayes" in norm_t_lower) and ("p(b" in norm_t_lower or "p(s" in norm_t_lower or "p(a|b" in norm_t_lower):
                if "/" in norm_t_lower or "+" in norm_t_lower or "p(d|s)" in norm_t_lower or "p(a|b)" in norm_t_lower:
                    return True, "bayes_theorem"

        elif ftype == "general_multiplication":
            # P(A and B) = P(A|B)P(B) 或 P(A∩B) = P(A|B)*P(B)
            if re.search(r'p\(a(∩|and)b\)=p\(a\|b\)\*?p\(b\)', norm_t_lower) or "p(aandb)isp(a|b)p(b)" in norm_t_lower:
                return True, "general_multiplication"
            if ("p(aandb)" in norm_t_lower or "p(a∩b)" in norm_t_lower) and ("p(a|b)p(b)" in norm_t_lower or "p(a|b)*p(b)" in norm_t_lower or "p(a|b)" in norm_t_lower):
                if "multiplication" in text_lower or "乘法" in text or "rule" in text_lower:
                    return True, "general_multiplication"

        elif ftype == "independent_multiplication":
            # P(A and B) = P(A)P(B) 或 P(A|B) = P(A)
            if re.search(r'p\(a(∩|and)b\)=p\(a\)\*?p\(b\)', norm_t_lower):
                return True, "independent_multiplication"
            if "p(a|b)=p(a)" in norm_t_lower:
                return True, "independent_multiplication"
            if "independent" in text_lower and (re.search(r'p\(a(∩|and)b\)=p\(a\)\*?p\(b\)', norm_t_lower) or "p(a|b)=p(a)" in norm_t_lower):
                return True, "independent_multiplication"

        elif ftype == "conditional_probability":
            # P(A|B) = P(A and B) / P(B) 或 P(A∩B) / P(B)
            # 條件機率方向嚴格檢查：不能混淆
            if re.search(r'p\(a\|b\)=p\(a(∩|and)b\)/p\(b\)', norm_t_lower) or "p(a|b)=p(aandb)p(b)" in norm_t_lower:
                return True, "conditional_probability"
            if "p(a|b)" in norm_t_lower and ("p(aandb)" in norm_t_lower or "p(a∩b)" in norm_t_lower) and "p(b)" in norm_t_lower:
                return True, "conditional_probability"
            if "條件機率" in text and "p(a|b)" in norm_t_lower and ("p(aandb)" in norm_t_lower or "p(a∩b)" in norm_t_lower or "/" in norm_t_lower):
                return True, "conditional_probability"

        elif ftype == "complement_probability":
            # 補集機率必須保留補集概念 (1 - P(...) 或 A')
            if "1-p(" in norm_t_lower or "p(a’)" in text or "p(a')" in norm_t_lower:
                return True, "complement_probability"
            if ("complement" in text_lower or "互補" in text or "補集" in text) and ("1-" in norm_t_lower or "a’" in text or "a'" in text_lower):
                return True, "complement_probability"

        elif ftype == "binomial_distribution":
            if "c(n,k)" in norm_t_lower or "c(n,x)" in norm_t_lower or ("p^k" in norm_t_lower and "(1-p)" in norm_t_lower):
                return True, "binomial_distribution"
            if "n*p*(1-p)" in norm_t_lower or "np(1-p)" in norm_t_lower:
                return True, "binomial_distribution"

        elif ftype == "poisson_distribution":
            if ("lambda" in norm_t_lower or "λ" in text) and ("e^" in norm_t_lower or "!" in norm_t_lower or "e-" in norm_t_lower):
                return True, "poisson_distribution"

        elif ftype == "hypergeometric_distribution":
            if "C(K,k)" in norm_t or "C(N-K,n-k)" in norm_t:
                return True, "hypergeometric_distribution"

        elif ftype == "z_score":
            if "z=(x-" in norm_t_lower or "(x-mu)/sigma" in norm_t_lower or "(x-μ)/σ" in text:
                return True, "z_score"

        elif ftype == "expected_value":
            if "e(x)=" in norm_t_lower or "e(c)=" in norm_t_lower:
                return True, "expected_value"

        elif ftype == "variance":
            if "var(" in norm_t_lower or "σ=" in text or "σ_x=" in norm_t_lower or "σ_p=" in norm_t_lower:
                return True, "variance"

        elif ftype == "covariance":
            if "cov(" in norm_t_lower:
                return True, "covariance"

        return False, "unrecognized"

    CONTENT_TYPE_PRIORITY = {
        "core_concept": 5,
        "formula_explanation": 5,
        "worked_example": 4,
        "exercise": 2,
        "keyword_mention": 1,
    }

    CONTENT_QUALITY_MAP = {
        "core_concept": "high",
        "formula_explanation": "high",
        "worked_example": "high",
        "exercise": "medium",
        "keyword_mention": "low",
    }

    @classmethod
    def _determine_relevance(cls, score: float, content_quality: str, reasons: List[str]) -> Optional[str]:
        """保留原始分數，結合內容品質綜合判定最終相關程度"""
        if score >= 6.5:
            return "高度相關"
        if score >= 5.0 and content_quality == "high" and any("命中主要考點" in r for r in reasons):
            return "高度相關"
        if score >= 2.5:
            return "部分相關"
        return None

    @classmethod
    def _clean_page_body_text(cls, text: str) -> str:
        """過濾 PDF 頁面的解析標頭、重複頁尾（章節名稱 + 頁碼）及純封面無實質內容頁
        
        - 不修改原始教材檔案，僅用於比對階段排除頁尾雜訊。
        - 若頁尾詞彙同時出現在正文內容中，正文會完整保留。
        """
        if not text or not text.strip():
            return ""

        lines = text.splitlines()
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            # 排除解析器標頭
            if stripped.startswith("--- [第") or stripped.startswith("【考題內容】") or stripped.startswith("【邊界文字】"):
                continue
            # 排除典型投影片頁尾：前置空白 + 短章節名 + 大量空白 + 頁碼 (如 '   堆疊        12')
            if re.match(r'^\s*\S{1,20}\s{4,}\d+\s*$', line):
                continue
            # 排除純頁碼行或 Chap X-Y 頁尾
            if re.match(r'^(Chap\s+\d+(-\d+)?|\d+)$', stripped, re.IGNORECASE):
                continue
            cleaned_lines.append(line)

        body = "\n".join(cleaned_lines).strip()
        # 若整頁僅剩單行極短標題且無句末標點 (如封面頁 '堆疊')，視為無實質內容
        if len(cleaned_lines) <= 1 and len(body) <= 6 and not any(p in body for p in ["。", ".", "：", ":"]):
            return ""
        return body

    @classmethod
    def classify_page_content(cls, text: str) -> Tuple[str, str]:
        """根據教材頁面/段落實際內容分類其教學類型
        
        回傳 (content_type, reason):
        1. core_concept: 核心概念（定義、術語、觀念說明）
        2. formula_explanation: 公式講解（定理、法則與數學公式）
        3. worked_example: 計算範例（含例子、數值代入或步驟推導）
        4. exercise: 練習題（含練習標題或選擇題選項）
        5. keyword_mention: 僅提及關鍵字（預設分類）
        """
        if not text or not text.strip():
            return "keyword_mention", "內容為空或無法辨識，預設為僅提及關鍵字"

        body_text = cls._clean_page_body_text(text)
        if not body_text:
            return "keyword_mention", "僅含標頭/頁尾或無實質內容，歸類為僅提及關鍵字"

        lines = [l.strip() for l in body_text.splitlines() if l.strip()]
        first_3 = " ".join(lines[:3]).lower()
        body_lower = body_text.lower()

        # 0. 章節摘要頁 (僅列出概念名稱，無完整公式推導)
        if ("chapter summary" in first_3 or first_3.startswith("summary")) and "=" not in body_text and "" not in body_text:
            return "keyword_mention", "章節摘要頁僅列出概念名稱，歸類為僅提及關鍵字"

        # 1. 練習題判定 (標題含練習/practice 或 獨立選擇題選項格式 a) b) c) d))
        if "練習" in first_3 or "practice" in first_3:
            return "exercise", "頁面開頭標註為練習題"
        has_mc_options = len(set(re.findall(r'(?:^|\s)([a-d])\)', body_lower))) >= 2
        if has_mc_options and (
            "which of the following" in body_lower
            or "what is the" in body_lower
            or "is equal to" in body_lower
            or "said to be" in body_lower
        ):
            return "exercise", "包含選擇題題幹與獨立選項 (a/b/c/d)"

        # 2. 計算範例 (有例子/example/範例，或有步驟數值代入推導)
        if any(k in first_3 for k in ["例子", "example", "範例"]) or any(
            k in body_lower for k in ["apply bayes", "solution:", "so the revised", "sum = .", "sum = 1"]
        ):
            return "worked_example", "包含具體情境例子或數值計算推導步驟"

        # 3. 公式講解 (含定理/法則/公式且有等號或數學算式，不可僅憑標頭 '/')
        has_formula_kw = any(
            k in first_3 or k in body_lower
            for k in ["公式", "formula", "rule", "定理", "theorem", "p(a|b)", "p(a | b)", "p(a and b)", "p(a or b)", "p(b|a)", "p(b | a)", "p(x=k)", "var(", "e(x)"]
        )
        has_math_sym = any(c in body_text for c in ["=", "", "", "", "∩", "∪"])
        if has_formula_kw and has_math_sym and not has_mc_options:
            return "formula_explanation", "包含定理/法則名稱與完整數學公式算式"

        # 4. 核心概念 (定義、術語、觀念說明，含通用教學定義句型)
        if any(
            k in first_3 or k in body_lower
            for k in [
                "重要術語", "定義", "觀念", "核心概念", "definition",
                "一種資料結構", "定義為", "指的是", "抽象資料型態",
                "is a data structure", "is defined as",
                "不會同時出現", "不會影響另一個事件", "涵蓋全部的樣本空間",
                "mutually exclusive", "collectively exhaustive", "independent when", "is the probability of"
            ]
        ):
            return "core_concept", "包含核心概念定義與觀念說明"

        return "keyword_mention", "未符合特定教學結構，歸類為僅提及關鍵字"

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
        p_count = 0
        for syn in kw_info.get("primary_synonyms", []):
            hit, cnt = cls._term_in_text(syn, text_lower)
            if hit:
                p_matched = True
                p_matched_term = syn
                p_count = cnt
                matched_terms_for_snippet.append(syn)
                break  # 同一概念不重複計分

        if p_matched:
            # 檢查頻次（ capped at +0.5 bonus ）
            freq_bonus = 0.5 if p_count >= 3 else (0.2 if p_count == 2 else 0.0)
            p_score = 5.0 + freq_bonus
            total_score += p_score
            match_reasons.append(f"命中主要考點「{kw_info['primary_topic']}」(詞彙: {p_matched_term}, +{p_score:.1f}分)")

        # 2. 重要公式比對 (支援空格正規化與結構化辨識)
        formulas_matched = 0
        for f in kw_info.get("formulas", []):
            if formulas_matched >= 2:
                break
            matched, match_type = cls.match_formula_in_text(f, text)
            if matched:
                total_score += 3.5
                formulas_matched += 1
                matched_terms_for_snippet.append(f)
                if match_type == "exact_normalized":
                    match_reasons.append(f"命中公式「{f}」(字元正規化匹配, +3.5分)")
                else:
                    match_reasons.append(f"命中公式「{f}」(數學結構辨識: {match_type}, +3.5分)")

        # 3. 次要知識點比對 (支援中英文同義詞擴展，同概念群組不重複計分，且不與已命中的主要考點重複計分)
        sec_matched = 0
        matched_sec_canonicals = set()
        if p_matched and kw_info.get("primary_canonical"):
            matched_sec_canonicals.add(kw_info["primary_canonical"])
        sec_groups = kw_info.get("secondary_topic_groups") or [
            {"topic": s, "canonical": s, "synonyms": [s]} for s in kw_info.get("secondary_topics", [])
        ]
        for sg in sec_groups:
            if sec_matched >= 2:
                break
            canonical = sg["canonical"]
            if canonical in matched_sec_canonicals:
                continue
            for syn in sg["synonyms"]:
                hit, _ = cls._term_in_text(syn, text_lower)
                if hit:
                    total_score += 2.0
                    sec_matched += 1
                    matched_sec_canonicals.add(canonical)
                    matched_terms_for_snippet.append(syn)
                    match_reasons.append(f"命中次要考點「{sg['topic']}」(詞彙: {syn}, +2.0分)")
                    break

        # 4. 關鍵證據比對
        ev_matched = 0
        for ev in kw_info.get("key_evidence", []):
            if ev_matched >= 2:
                break
            hit, _ = cls._term_in_text(ev, text_lower)
            if hit:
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
        *,
        exam_subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        allowed_material_ids: Optional[List[str]] = None,
        taxonomy_service: Optional[Any] = None,
        taxonomy_resolver: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """針對單一題目，在同科目或同 Workspace 白名單教材中進行檢索與加權比對"""
        from src.data.material_scope_resolver import MaterialScopeResolver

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

        # 2. 嚴格範圍隔離過濾（優先使用 MaterialScopeResolver + TaxonomyResolver，無子字串誤配）
        target_materials = MaterialScopeResolver.filter_materials(
            all_materials,
            subject=exam_subject,
            subject_id=exam_subject_id,
            workspace_id=workspace_id,
            allowed_material_ids=allowed_material_ids,
            taxonomy_service=taxonomy_service,
            taxonomy_resolver=taxonomy_resolver,
        )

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
                    clean_text = cls._clean_page_body_text(page_text)
                    score, reasons, snippet = cls._score_text_content(clean_text, kw_info)

                    content_type, content_type_reason = cls.classify_page_content(page_text)
                    content_quality = cls.CONTENT_QUALITY_MAP.get(content_type, "low")
                    relevance = cls._determine_relevance(score, content_quality, reasons)
                    if not relevance:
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
                        "content_type": content_type,
                        "content_quality": content_quality,
                        "content_type_reason": content_type_reason,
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

                    content_type, content_type_reason = cls.classify_page_content(sec_text)
                    content_quality = cls.CONTENT_QUALITY_MAP.get(content_type, "low")
                    relevance = cls._determine_relevance(score, content_quality, reasons)
                    if not relevance:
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
                        "content_type": content_type,
                        "content_quality": content_quality,
                        "content_type_reason": content_type_reason,
                        "match_reasons": reasons,
                        "evidence_snippet": snippet,
                    })

        # 5. 排序：先按 relevance (高度相關 > 部分相關)，再按原始 score 降冪，同分時依內容類型優先權排序
        rel_priority = {"高度相關": 2, "部分相關": 1}
        candidates.sort(
            key=lambda x: (
                rel_priority.get(x["relevance"], 0),
                x["score"],
                cls.CONTENT_TYPE_PRIORITY.get(x.get("content_type", "keyword_mention"), 1),
            ),
            reverse=True,
        )
        return candidates

    @classmethod
    def _resolve_exam_classified_questions(
        cls,
        exam_id: str,
        real_subject: str,
        real_teacher: str = "",
        target_filename: str = "",
        cache_override: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """依 exam_id 優先、科目相容與 v2 版本優先順序取得考題分類資料
        
        1. 優先尋找綁定 exam_id 的專屬 v2 快取。
        2. 其次尋找相容科目與教師之 v2 快取 (排除 v1 舊版，並比對 exam_filename 避免碰撞)。
        3. 若皆無，則依 exam_id 從 QuestionService 讀取原題並執行即時分類。
        """
        cache = cache_override if cache_override is not None else AIAnalysisService._load_cache()

        # 依版本優先順序檢查快取：v3 > v2 (排除 v1 舊版)
        for ver_suffix in ("_v3", "_v2"):
            # 1. 優先尋找 exam_id 專屬快取
            for cache_key, cache_val in cache.items():
                if not isinstance(cache_val, dict) or not cache_key.endswith(ver_suffix):
                    continue
                qs = cache_val.get("classified_questions", [])
                if not qs:
                    continue
                if cache_val.get("exam_id") == exam_id or cache_key.startswith(f"{exam_id}_"):
                    return qs

            # 2. 相容科目之快取 (以 filename 防止不同考卷碰撞)
            for cache_key, cache_val in cache.items():
                if not isinstance(cache_val, dict) or not cache_key.endswith(ver_suffix):
                    continue
                qs = cache_val.get("classified_questions", [])
                if not qs:
                    continue
                parts = cache_key.split("_")
                cache_subject = parts[0] if parts else ""
                cache_teacher = parts[1] if len(parts) > 1 else ""
                subj_verdict = cls.evaluate_subject_compatibility(real_subject, cache_subject)
                same_exam_file = bool(
                    target_filename
                    and qs[0].get("exam_filename")
                    and qs[0].get("exam_filename") == target_filename
                )
                if not subj_verdict["matched"]:
                    # 僅於完全相同考卷檔名且屬同字根簡稱之既有快取鍵（如 統計_... vs 統計學(一)）允許唯讀命中舊快取，
                    # 絕不放寬 is_subject_compatible() 的嚴格隔離規則，亦不誤配不同科目（如 數學 vs 離散數學）
                    if not (subj_verdict["status"] == "ambiguous_pending" and same_exam_file):
                        continue
                if real_teacher and real_teacher not in ("全部教師", "未設定教師") and cache_teacher and real_teacher != cache_teacher:
                    continue
                if target_filename and qs[0].get("exam_filename") and qs[0].get("exam_filename") != target_filename:
                    continue
                return qs

        # 3. 備援：依 exam_id 讀取原題即時分類
        try:
            from src.data.question_service import QuestionService
            q_map = QuestionService._load_all()
            exam_qs = q_map.get(exam_id, [])
            if exam_qs:
                return [AIAnalysisService._classify_question_pedagogy(q) for q in exam_qs]
        except Exception as e:
            logger.warning(f"Could not load questions directly for exam {exam_id}: {e}")

        return []

    @classmethod
    def map_exam_topics_to_materials(
        cls,
        exam_id: str,
        subject: str,
        teacher: str = "全部教師",
        year: str = "全部學年度",
        exam_type: str = "全部考試類型",
        *,
        exam_subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        allowed_material_ids: Optional[List[str]] = None,
        taxonomy_service: Optional[Any] = None,
        taxonomy_resolver: Optional[Any] = None,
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
        target_filename = target_exam.get("filename", "") if target_exam else ""
        exam_tax = target_exam.get("taxonomy") if isinstance(target_exam, dict) and isinstance(target_exam.get("taxonomy"), dict) else {}
        eff_subject_id = exam_subject_id or exam_tax.get("subject_id")

        classified_questions = cls._resolve_exam_classified_questions(
            exam_id=exam_id,
            real_subject=real_subject,
            real_teacher=real_teacher,
            target_filename=target_filename,
        )

        # 2. 逐題進行對應
        question_mappings = []
        high_rel_count = 0
        partial_rel_count = 0
        unmatched_count = 0

        for q in classified_questions:
            matches = cls.match_question_to_materials(
                q,
                exam_subject=real_subject,
                exam_subject_id=eff_subject_id,
                workspace_id=workspace_id,
                allowed_material_ids=allowed_material_ids,
                taxonomy_service=taxonomy_service,
                taxonomy_resolver=taxonomy_resolver,
            )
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
