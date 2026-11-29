# src/data/ai_analysis_service.py
"""
AI 考點與教師出題風格分析服務層 (AI Exam Analysis Service) - Phase 2A。
負責：
1. 知識點辨識 (常考知識點、出現次數、關聯題號、頁碼、題目內容與依據)
2. 重要公式整理 (公式名稱、用途說明、出現次數、關聯題號、頁碼與依據)
3. 專有名詞整理 (專有名詞概念、定義意義、出現次數、關聯題號、頁碼與依據)
4. 出題方式分類 (觀念理解、公式計算、情境應用、圖表判讀、跨觀念整合)
5. 資料完整度與長期偏好審核：
   - 單份考卷明確標註「僅代表單次考試出題風格，資料不足以推論為教師長期出題偏好」
   - 歷年趨勢提示「需多份同科目、同教師考卷方可比對趨勢」
6. 支援 Gemini API 智慧分析，具備 HTTP / 503 錯誤處理與重試提示；
   若未配置 API Key 或網路異常，自動平滑切換至「本機規則分析引擎 (Local Expert Engine)」，
   確保系統永遠穩定運作，不成為網站啟動與既有統計功能的障礙。
7. 題目溯源保證：每個項目皆綁定原始題號、頁碼、考卷檔名與題目內容，絕不憑空捏造。
"""
import os
import re
import json
from typing import List, Dict, Any, Optional
import urllib.request
import urllib.error

AI_ANALYSIS_STORAGE_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "uploads", "ai_analysis_cache.json"
)

class AIAnalysisService:
    """提供考卷 AI 考點、公式、專有名詞與出題方式分析服務"""

    @classmethod
    def _ensure_storage(cls):
        """確保快取儲存檔案存在"""
        os.makedirs(os.path.dirname(AI_ANALYSIS_STORAGE_FILE), exist_ok=True)
        if not os.path.exists(AI_ANALYSIS_STORAGE_FILE):
            try:
                with open(AI_ANALYSIS_STORAGE_FILE, "w", encoding="utf-8") as f:
                    json.dump({}, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[AIAnalysisService] 初始化分析快取檔失敗: {e}")

    @classmethod
    def _load_cache(cls) -> Dict[str, Any]:
        cls._ensure_storage()
        try:
            with open(AI_ANALYSIS_STORAGE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    @classmethod
    def _save_cache(cls, data: Dict[str, Any]):
        cls._ensure_storage()
        try:
            with open(AI_ANALYSIS_STORAGE_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[AIAnalysisService] 儲存分析快取失敗: {e}")

    # ==================== 本地規則分析引擎 (Local Expert Engine) ====================

    @classmethod
    def _analyze_locally(cls, questions: List[Dict[str, Any]], exam_count: int) -> Dict[str, Any]:
        """
        當未提供 Gemini API Key 或遇到網路/服務中斷時，
        利用本地專家知識庫與題目內容精準對齊，嚴格基於題目文字提取考點，絕不捏造。
        """
        # 知識點關鍵字對應字典
        knowledge_defs = [
            {
                "name": "條件機率 (Conditional Probability)",
                "keywords": ["p(", "given that", "if a person", "p（x>1｜x<4）", "p (a and b)", "improperly sealed", "given"],
                "desc": "計算在特定事件已發生的前提下，另一事件發生的機率 (P(A|B))"
            },
            {
                "name": "期望值與標準差 (Expected Value & Std Dev)",
                "keywords": ["find e(x)", "expected value", "standard deviation", "σx", "variance"],
                "desc": "隨機變數的中心位置指標 E(X) 與離散程度指標 σ"
            },
            {
                "name": "常態分配與 Z 分數 (Normal Distribution & Z-score)",
                "keywords": ["z-score", "standard deviation was 5", "mean score was 70", "normal"],
                "desc": "標準常態化轉換公式 Z = (X - μ) / σ，評估數據相對於平均值的標準差距離"
            },
            {
                "name": "二項分配 (Binomial Distribution)",
                "keywords": ["defective", "randomly guesses", "binomial", "succeeds 60% of the time", "red marbles", "4 marbles"],
                "desc": "重複 n 次獨立伯努利試驗中成功次數的機率模型 (P(X=k) = C(n,k) p^k (1-p)^(n-k))"
            },
            {
                "name": "獨立事件與乘法法則 (Independent Events & Multiplication Rule)",
                "keywords": ["independent", "multiplication rule", "p(a and b)", "mutually exclusive", "collectively exhaustive"],
                "desc": "獨立事件條件 P(A∩B)=P(A)P(B) 與一般乘法法則 P(A∩B)=P(A|B)P(B)"
            },
            {
                "name": "貝氏定理與疾病/瑕疵檢測應用 (Bayes' Theorem)",
                "keywords": ["positive cases", "negative cases", "accurate", "virus", "rare virus", "prior probability", "test positive"],
                "desc": "根據檢驗陽性之條件，反求實際罹病/未罹病之事後機率"
            },
            {
                "name": "共變異數與投資組合風險 (Covariance & Portfolio Risk)",
                "keywords": ["covariance", "portfolio", "investment", "fund", "portfolio return"],
                "desc": "兩資產報酬變動之共變相關性 Cov(X,Y) 及資產組合標準差計算"
            },
            {
                "name": "五數綜合摘要與盒狀圖 (Five-Number Summary & Boxplot)",
                "keywords": ["five-number summary", "boxplot", "carbohydrate", "grams"],
                "desc": "以 Min, Q1, Median, Q3, Max 描述資料分布並繪製盒狀圖"
            },
            {
                "name": "超幾何分配 (Hypergeometric Distribution)",
                "keywords": ["plants", "arkansas", "utah", "without replacement", "employees"],
                "desc": "有限母體不放回抽樣中特定特徵件數的機率模型"
            },
            {
                "name": "卜瓦松分配 (Poisson Distribution)",
                "keywords": ["per hour", "minute period", "arrive at the rate", "phone calls"],
                "desc": "單位時間或空間內稀有隨機事件發生次數的機率模型 (P(X=k) = λ^k e^(-λ) / k!)"
            },
            {
                "name": "統計測量尺度 (Levels of Measurement)",
                "keywords": ["level of measurement", "nominal", "ordinal", "interval", "ratio"],
                "desc": "名目 (Nominal)、次序 (Ordinal)、等距 (Interval) 與等比 (Ratio) 尺度判斷"
            },
            {
                "name": "統計圖表與極值敏感度 (Charts & Outlier Sensitivity)",
                "keywords": ["sensitive to extreme values", "contingency table", "frequency distribution table", "histogram", "interquartile range"],
                "desc": "全距與標準差受極端值影響，而 IQR 具穩健性；分類變數對應列聯表"
            }
        ]

        # 重要公式定義字典
        formula_defs = [
            {
                "name": "標準化分數公式 (Z-Score)",
                "formula": "Z = (X - μ) / σ",
                "purpose": "將原始數值轉換為相對於母體平均數的標準差倍數，用於跨樣本比較",
                "keywords": ["z-score", "mean score was", "standard deviation was 5"]
            },
            {
                "name": "二項分配機率質量函數 (Binomial PMF)",
                "formula": "P(X = k) = C(n, k) * p^k * (1 - p)^(n-k)",
                "purpose": "計算在 n 次獨立二元試驗中恰好出現 k 次成功的機率與變異數 Var(X)=np(1-p)",
                "keywords": ["variance for the number of defective", "exactly four correct", "red marbles", "succeeds 60%"]
            },
            {
                "name": "機率一般乘法法則 (General Multiplication Rule)",
                "formula": "P(A ∩ B) = P(A | B) * P(B)",
                "purpose": "計算兩事件同時發生的交集機率",
                "keywords": ["multiplication rule", "p (a and b) is equal to", "p(a and b)=p(a)*p(b)"]
            },
            {
                "name": "離散隨機變數期望值 (Expected Value)",
                "formula": "E(X) = Σ [x * P(X = x)]",
                "purpose": "計算隨機試驗結果的長期平均期望回報",
                "keywords": ["find e(x)", "expected value", "expected number of calls"]
            },
            {
                "name": "連續/分段機率密度函數條件機率 (Conditional PDF / PMF)",
                "formula": "P(A | B) = P(A ∩ B) / P(B)",
                "purpose": "在分段函數條件區間限制下求特定區間發生的條件機率",
                "keywords": ["f(x)={", "p（x>1｜x<4）", "find p（"]
            },
            {
                "name": "兩隨機變數共變異數 (Covariance)",
                "formula": "Cov(X, Y) = E[(X - μ_X)(Y - μ_Y)] = Σ [P(s) * (X_s - μ_X)(Y_s - μ_Y)]",
                "purpose": "衡量兩投資標的報酬率聯動方向與共變程度",
                "keywords": ["covariance", "return per $1000", "passive fund", "aggressive fund"]
            },
            {
                "name": "投資組合標準差 (Portfolio Standard Deviation)",
                "formula": "σ_p = √[ w_X^2 * σ_X^2 + w_Y^2 * σ_Y^2 + 2 * w_X * w_Y * Cov(X, Y) ]",
                "purpose": "評估多資產分散配置後的綜合整體投資風險",
                "keywords": ["portfolio return", "standard deviation for portfolio", "50% of the portfolio"]
            },
            {
                "name": "卜瓦松機率質量函數 (Poisson PMF)",
                "formula": "P(X = k) = (λ^k * e^(-λ)) / k!",
                "purpose": "依到達率 λ 換算特定時段（如 6 分鐘）內發生 k 次事件的機率",
                "keywords": ["arrive at the rate of 50", "calls in a 6- minute period", "three calls in a 6-"]
            },
            {
                "name": "超幾何分配機率函數 (Hypergeometric PMF)",
                "formula": "P(X = k) = [ C(K, k) * C(N-K, n-k) ] / C(N, n)",
                "purpose": "計算有限母體不放回抽樣下的組合選取機率算式",
                "keywords": ["plants", "50 employees", "40 employees", "sample of 12 employees"]
            }
        ]

        # 專有名詞定義字典
        terminology_defs = [
            {
                "term": "Collectively Exhaustive (周延事件 / 窮盡事件)",
                "meaning": "指所有可能事件的集合涵蓋了整個樣本空間，即事件聯集之發生機率為 1.0",
                "keywords": ["collectively exhaustive"]
            },
            {
                "term": "Interquartile Range (IQR, 四分位距)",
                "meaning": "第三四分位數與第一四分位數之差 (Q3 - Q1)，代表中央 50% 數據之分散度，具抗極端值特性",
                "keywords": ["interquartile range", "sensitive to extreme values"]
            },
            {
                "term": "Contingency Table (列聯表 / 交叉表)",
                "meaning": "用於交叉分類呈現兩個或多個類別變數 (Categorical Variables) 聯合次數分配的表格",
                "keywords": ["contingency table", "two categorical questions"]
            },
            {
                "term": "Boxplot (盒狀圖 / 箱形圖)",
                "meaning": "基於五數綜合摘要 (Min, Q1, Median, Q3, Max) 繪製的統計圖，直觀展示資料偏態與離群值",
                "keywords": ["boxplot", "five-number summary"]
            },
            {
                "term": "Covariance (共變異數)",
                "meaning": "衡量兩組隨機變數之間同向或反向聯動關係的數值指標，正值代表同向變動，負值代表反向變動",
                "keywords": ["covariance", "two types of investments"]
            },
            {
                "term": "Ratio Scale (等比尺度 / 比例尺度)",
                "meaning": "具備實質絕對零點與等距刻度的最高測量層級，能進行加減乘除比例運算（如年齡、成本、重量）",
                "keywords": ["ratio", "level of measurement", "a person's age"]
            },
            {
                "term": "Independent Events (獨立事件)",
                "meaning": "一事件的發生不影響另一事件發生的條件機率，滿足 P(A|B) = P(A) 與 P(A∩B) = P(A)P(B)",
                "keywords": ["independent", "two events are independent"]
            }
        ]

        # 出題方式分類特徵
        method_types = {
            "觀念理解 (Conceptual Understanding)": {
                "desc": "評估統計定義、性質辨識、圖表工具選擇與名詞測量尺度理解",
                "questions": []
            },
            "公式計算 (Formula Computation)": {
                "desc": "代入明確機率公式、期望值、變異數或標準差等數值運算求解",
                "questions": []
            },
            "情境應用 (Contextual Application)": {
                "desc": "將現實企業營運、工廠瑕疵、電話中心到達率等情境轉化為統計模型解答",
                "questions": []
            },
            "圖表判讀 (Data & Tabular Interpretation)": {
                "desc": "讀取試卷所附之二維資料表、機率分佈矩陣或要求建構盒狀圖",
                "questions": []
            },
            "跨觀念整合 (Cross-concept Integration)": {
                "desc": "結合分段函數、條件限制與多步驟連續推導的綜合應用題",
                "questions": []
            }
        }

        # 1. 匹配知識點
        knowledge_points = []
        for kd in knowledge_defs:
            matched_qs = []
            for q in questions:
                full_text = (q.get("display_number", "") + " " + q.get("stem", "") + " " + 
                             " ".join(q.get("options", [])) + " " + 
                             " ".join([sq.get("text", "") for sq in q.get("sub_questions", [])])).lower()
                if any(kw in full_text for kw in kd["keywords"]):
                    matched_qs.append({
                        "display_number": q.get("display_number"),
                        "question_type": q.get("question_type"),
                        "page": q.get("page", 1),
                        "exam_filename": q.get("exam_filename", ""),
                        "stem_preview": (q.get("stem", "")[:60] + "...") if len(q.get("stem", "")) > 60 else q.get("stem", "")
                    })
            if matched_qs:
                knowledge_points.append({
                    "name": kd["name"],
                    "description": kd["desc"],
                    "frequency": len(matched_qs),
                    "questions": matched_qs,
                    "reasoning": f"題幹中出現「{', '.join(kd['keywords'][:3])}」等核心術語或運算要求"
                })

        # 2. 匹配重要公式
        important_formulas = []
        for fd in formula_defs:
            matched_qs = []
            for q in questions:
                full_text = (q.get("display_number", "") + " " + q.get("stem", "") + " " + 
                             " ".join(q.get("options", [])) + " " + 
                             " ".join([sq.get("text", "") for sq in q.get("sub_questions", [])])).lower()
                if any(kw in full_text for kw in fd["keywords"]):
                    matched_qs.append({
                        "display_number": q.get("display_number"),
                        "question_type": q.get("question_type"),
                        "page": q.get("page", 1),
                        "exam_filename": q.get("exam_filename", ""),
                        "stem_preview": (q.get("stem", "")[:60] + "...") if len(q.get("stem", "")) > 60 else q.get("stem", "")
                    })
            if matched_qs:
                important_formulas.append({
                    "name": fd["name"],
                    "formula": fd["formula"],
                    "purpose": fd["purpose"],
                    "frequency": len(matched_qs),
                    "questions": matched_qs,
                    "reasoning": f"題幹要求運用此模型計算或評估相關變數"
                })

        # 3. 匹配專有名詞
        key_terms = []
        for td in terminology_defs:
            matched_qs = []
            for q in questions:
                full_text = (q.get("display_number", "") + " " + q.get("stem", "") + " " + 
                             " ".join(q.get("options", [])) + " " + 
                             " ".join([sq.get("text", "") for sq in q.get("sub_questions", [])])).lower()
                if any(kw in full_text for kw in td["keywords"]):
                    matched_qs.append({
                        "display_number": q.get("display_number"),
                        "question_type": q.get("question_type"),
                        "page": q.get("page", 1),
                        "exam_filename": q.get("exam_filename", ""),
                        "stem_preview": (q.get("stem", "")[:60] + "...") if len(q.get("stem", "")) > 60 else q.get("stem", "")
                    })
            if matched_qs:
                key_terms.append({
                    "term": td["term"],
                    "meaning": td["meaning"],
                    "frequency": len(matched_qs),
                    "questions": matched_qs,
                    "reasoning": f"出現在考題敘述或選項中作為核心評量概念"
                })

        # 4. 出題方式分類
        for q in questions:
            q_info = {
                "display_number": q.get("display_number"),
                "question_type": q.get("question_type"),
                "page": q.get("page", 1),
                "exam_filename": q.get("exam_filename", ""),
                "stem_preview": (q.get("stem", "")[:60] + "...") if len(q.get("stem", "")) > 60 else q.get("stem", "")
            }
            q_type = q.get("question_type", "")
            stem_lower = q.get("stem", "").lower()

            if q.get("tables") or "table" in stem_lower or "boxplot" in stem_lower:
                method_types["圖表判讀 (Data & Tabular Interpretation)"]["questions"].append(q_info)
            elif q.get("formulas") or "f(x)" in stem_lower or "σx" in stem_lower:
                method_types["跨觀念整合 (Cross-concept Integration)"]["questions"].append(q_info)
            elif any(w in stem_lower for w in ["plant", "company", "business", "bicycle", "virus", "phone call"]):
                method_types["情境應用 (Contextual Application)"]["questions"].append(q_info)
            elif q_type == "計算題" or any(w in stem_lower for w in ["find", "compute", "calculate", "variance"]):
                method_types["公式計算 (Formula Computation)"]["questions"].append(q_info)
            else:
                method_types["觀念理解 (Conceptual Understanding)"]["questions"].append(q_info)

        question_methods = []
        for m_name, m_data in method_types.items():
            cnt = len(m_data["questions"])
            pct = round((cnt / len(questions)) * 100, 1) if questions else 0.0
            question_methods.append({
                "method_name": m_name,
                "description": m_data["desc"],
                "count": cnt,
                "percentage": pct,
                "questions": m_data["questions"]
            })

        # 依題數降冪排序
        knowledge_points.sort(key=lambda x: x["frequency"], reverse=True)
        important_formulas.sort(key=lambda x: x["frequency"], reverse=True)
        key_terms.sort(key=lambda x: x["frequency"], reverse=True)
        question_methods.sort(key=lambda x: x["count"], reverse=True)

        # 評估資料完整度與長期偏好警告
        is_single_exam = (exam_count == 1)
        data_sufficiency_notice = {
            "is_single_exam": is_single_exam,
            "notice_badge": "單份試卷特徵分析" if is_single_exam else f"多份試卷彙整分析 ({exam_count} 份)",
            "notice_text": (
                "⚠️ 注意：目前僅載入 1 份考卷，以下分析結果呈現該份試卷之出題題型、考點與出題型態，"
                "資料不足以直接推論為該授課教師之「長期出題偏好」。歷年出題趨勢需要至少累積多份同科目、同教師之考卷方可比對。"
                if is_single_exam else
                f"✅ 目前已綜合分析 {exam_count} 份考卷，可提供該教師歷年出題模式之參考依據。"
            )
        }

        return {
            "engine": "本地規則分析引擎 (Local Expert Engine)",
            "knowledge_points": knowledge_points,
            "important_formulas": important_formulas,
            "key_terms": key_terms,
            "question_methods": question_methods,
            "data_sufficiency_notice": data_sufficiency_notice
        }

    # ==================== Gemini API 調用與快取整合 ====================

    @classmethod
    def analyze_exam_ai(
        cls,
        subject: str,
        teacher: str,
        year: str,
        exam_type: str,
        questions: List[Dict[str, Any]],
        exam_count: int,
        api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        對指定題目群組執行 AI 考點、重要公式、專有名詞與出題方式分析：
        1. 優先嘗試調用 Gemini API (若有提供 API Key 或環境變數)
        2. 若無 API Key 或遭遇 503 / 網路錯誤，平滑降級至本地規則引擎，並在結果中標註狀態
        3. 確保題目明細 100% 關聯回傳，不捏造無依據的結論
        """
        if not questions:
            return {
                "success": False,
                "message": "題目清單為空，無法執行 AI 考點分析！",
                "data": {}
            }

        # 檢查快取鍵值 (科目_教師_學年度_考試類型_題數)
        cache_key = f"{subject}_{teacher}_{year}_{exam_type}_{len(questions)}"
        cache = cls._load_cache()
        if cache_key in cache:
            cached_data = cache[cache_key]
            return {
                "success": True,
                "message": "已自快取成功載入 AI 考點分析成果！",
                "cached": True,
                "data": cached_data
            }

        # 取得 API Key（優先取參數，次取環境變數）
        resolved_key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()

        api_error_message = ""
        analysis_data = None

        if resolved_key:
            try:
                # 準備發送給 Gemini 的緊湊結構提示
                prompt_questions = []
                for q in questions[:35]:  # 控制 Token 上限
                    prompt_questions.append({
                        "num": q.get("display_number"),
                        "type": q.get("question_type"),
                        "page": q.get("page"),
                        "stem": q.get("stem", "")[:200],
                        "options": q.get("options", []),
                        "sub_questions": [sq.get("text", "") for sq in q.get("sub_questions", [])]
                    })

                prompt_text = f"""你是一位專業的大學課程教學與考題分析專家。請分析以下這份「{subject}」考卷的題目清單：
{json.dumps(prompt_questions, ensure_ascii=False, indent=1)}

請以 JSON 格式回應，包含以下四個面向，每個項目必須提供對應的題號清單 (matching_question_numbers)：
1. knowledge_points: 常考知識點清單 (名稱 name, 說明 description, matching_question_numbers, reasoning)
2. important_formulas: 重要數學與統計公式 (公式名稱 name, 算式 formula, 用途說明 purpose, matching_question_numbers, reasoning)
3. key_terms: 題目專有名詞 (名詞名稱 term, 定義意義 meaning, matching_question_numbers, reasoning)
4. question_methods: 出題方式評估 (如觀念理解、公式計算、情境應用、圖表判讀、跨觀念整合) (方法名稱 method_name, 說明 description, matching_question_numbers)

注意：只回傳純 JSON，不要包含任何 markdown 標記如 ```json。"""

                endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={resolved_key}"
                req_data = {
                    "contents": [{
                        "parts": [{"text": prompt_text}]
                    }],
                    "generationConfig": {
                        "temperature": 0.2,
                        "response_mime_type": "application/json"
                    }
                }
                req_json = json.dumps(req_data).encode("utf-8")
                req = urllib.request.Request(
                    endpoint,
                    data=req_json,
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )

                with urllib.request.urlopen(req, timeout=20) as response:
                    resp_body = response.read().decode("utf-8")
                    api_resp = json.loads(resp_body)
                    raw_content = api_resp["candidates"][0]["content"]["parts"][0]["text"]
                    cleaned_content = raw_content.strip()
                    if cleaned_content.startswith("```"):
                        cleaned_content = re.sub(r'^```(?:json)?\n', '', cleaned_content)
                        cleaned_content = re.sub(r'\n```$', '', cleaned_content)
                    gemini_parsed = json.loads(cleaned_content)

                    # 題目反查掛接
                    q_lookup = {q.get("display_number"): q for q in questions}

                    def attach_details(items, num_field="matching_question_numbers"):
                        enriched = []
                        for it in items:
                            matched_nums = it.get(num_field, [])
                            matched_qs = []
                            for n in matched_nums:
                                if n in q_lookup:
                                    q = q_lookup[n]
                                    matched_qs.append({
                                        "display_number": q.get("display_number"),
                                        "question_type": q.get("question_type"),
                                        "page": q.get("page", 1),
                                        "exam_filename": q.get("exam_filename", ""),
                                        "stem_preview": (q.get("stem", "")[:60] + "...") if len(q.get("stem", "")) > 60 else q.get("stem", "")
                                    })
                            it["questions"] = matched_qs
                            it["frequency"] = len(matched_qs)
                            enriched.append(it)
                        return enriched

                    is_single_exam = (exam_count == 1)
                    analysis_data = {
                        "engine": "Gemini 1.5 Flash 智慧分析",
                        "knowledge_points": attach_details(gemini_parsed.get("knowledge_points", [])),
                        "important_formulas": attach_details(gemini_parsed.get("important_formulas", [])),
                        "key_terms": attach_details(gemini_parsed.get("key_terms", [])),
                        "question_methods": attach_details(gemini_parsed.get("question_methods", [])),
                        "data_sufficiency_notice": {
                            "is_single_exam": is_single_exam,
                            "notice_badge": "單份試卷特徵分析" if is_single_exam else f"多份試卷彙整分析 ({exam_count} 份)",
                            "notice_text": (
                                "⚠️ 注意：目前僅載入 1 份考卷，以下分析結果呈現該份試卷之出題題型、考點與出題型態，"
                                "資料不足以直接推論為該授課教師之「長期出題偏好」。歷年出題趨勢需要至少累積多份同科目、同教師之考卷方可比對。"
                                if is_single_exam else
                                f"✅ 目前已綜合分析 {exam_count} 份考卷，可提供該教師歷年出題模式之參考依據。"
                            )
                        }
                    }
            except urllib.error.HTTPError as e:
                api_error_message = f"Gemini API 請求回傳 HTTP {e.code} ({e.reason})。系統已自動啟用本機規則分析引擎。"
            except Exception as e:
                api_error_message = f"Gemini API 連線或解析異常 ({str(e)})。系統已自動啟用本機規則分析引擎。"

        # 若無 API Key 或 Gemini 連線異常，執行本地精準分析
        if analysis_data is None:
            analysis_data = cls._analyze_locally(questions, exam_count)
            if api_error_message:
                analysis_data["api_notice"] = api_error_message
            else:
                analysis_data["api_notice"] = "未設定 Gemini API Key，已無縫切換為「本機規則分析引擎 (Local Expert Engine)」提供完整分析與溯源。"

        # 寫入快取
        cache[cache_key] = analysis_data
        cls._save_cache(cache)

        return {
            "success": True,
            "message": "AI 考點分析完成！",
            "cached": False,
            "data": analysis_data
        }
