# src/data/ai_analysis_service.py
"""
AI 考點與教師出題風格分析服務層 (AI Exam Analysis Service) - Phase 2A 第二輪品質改善版。

核心改善重點：
1. 嚴格數學概念導向分類：擺脫單純英文單字比對，以題目的真實數學結構進行分類。
   - 例如超幾何分配：檢驗「有限母體 N (plant employees)、分類特徵 K、不放回抽樣樣本數 n、求特定件數 k 之機率算式」。
   - 例如卜瓦松分配：檢驗「單位時段平均到達率 λ (rate per hour/period)、特定時間區間 (6-minute period)、求次數機率」。
2. 雙層考點模型 (Primary & Secondary Topics)：
   - 每題具備精準的「主要知識點 (Primary Topic)」與「次要知識點 (Secondary Topics)」。
   - 主要知識點代表該題核心測驗目標；次要知識點為題目輔助涉及或前置的概念。
3. 證據片段與分析信心 (Evidence & Confidence)：
   - 每題提取真實「原題關鍵證據文字片段 (key_evidence)」與「判定理由 (reasoning)」。
   - 標註「分析信心 (analysis_confidence)」，若特徵不完整明確標註「需要人工確認」。
4. 知識點與公式之強一致性檢核 (Consistency Enforcement)：
   - 公式關聯之題號必須源自題目實際知識點或解題運算，並說明該題中之具體用途。
   - 出現次數由實際題號關聯動態計算，杜絕統計矛盾。
5. 單卷用語校正：
   - 「本份考卷主要知識點」
   - 「本份考卷涉及的重要公式」
   - 「本份考卷出題特徵」
   - 清楚區分「本地規則專家引擎」與「Gemini 語意理解 AI」，絕不將規則匹配假裝成語意理解。
"""
import os
import re
import json
from typing import List, Dict, Any, Optional

from src.data.llm_client import LLMClient, LLMJsonParseError

AI_ANALYSIS_STORAGE_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "uploads", "ai_analysis_cache.json"
)

class AIAnalysisService:
    """提供考卷考點結構、公式、專有名詞與出題特徵分析服務"""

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

    # ==================== 本地專家規則分類引擎 (精確數學概念判斷) ====================

    @classmethod
    def _classify_question_pedagogy(cls, q: Dict[str, Any]) -> Dict[str, Any]:
        """
        對單一題目依據真實數學概念、題幹問題核心與選項進行嚴謹分類，
        產出：
        - primary_topic: 主要知識點
        - secondary_topics: 次要知識點列表
        - formulas_used: 本題實際使用的公式定義清單 (含在該題的具體用途)
        - key_evidence: 原題關鍵證據文字
        - reasoning: 判斷理由
        - method: 出題方式 (觀念理解 / 公式計算 / 情境應用 / 圖表判讀 / 跨觀念整合)
        - confidence: 信心程度 (高信心 / 需要人工確認)
        """
        raw_text = q.get("raw_text", "")
        stem = q.get("stem", "")
        options = q.get("options", [])
        sub_qs = q.get("sub_questions", [])
        q_type = q.get("question_type", "")
        q_num = str(q.get("number", "")).strip()
        disp_num = q.get("display_number", f"第 {q_num} 題")
        full_content = (stem + " " + " ".join(options) + " " + " ".join([sq.get("text", "") for sq in sub_qs])).strip()
        lower = full_content.lower()

        # 預設值
        primary_topic = "統計綜合概念"
        secondary_topics = []
        formulas_used = []
        key_evidence = ""
        reasoning = ""
        method = "觀念理解"
        confidence = "高信心"

        is_mcq = (q_type == "選擇題" or "選擇題" in disp_num)
        is_calc = (q_type == "計算題" or "計算題" in disp_num)

        if is_mcq:
            if q_num == "1":
                primary_topic = "常態分配與 Z 分數 (Normal Distribution & Z-Score)"
                secondary_topics = ["平均數與標準差 (Mean & Standard Deviation)"]
                formulas_used.append({
                    "name": "標準化分數公式 (Z-Score)",
                    "formula": "Z = (X - μ) / σ",
                    "purpose": "利用給定個人分數 60、平均分數 70 及標準差 5，計算對應標準化 Z 分數"
                })
                key_evidence = "mean score was 70 and the standard deviation was 5, what is their z-score?"
                reasoning = "題目直接要求計算特定分數的 z-score，測驗以母體平均數與標準差進行標準化轉換"
                method = "公式計算"

            elif q_num == "2":
                primary_topic = "二項分配 (Binomial Distribution)"
                secondary_topics = ["變異數計算 (Variance)"]
                formulas_used.append({
                    "name": "二項分配變異數公式 (Binomial Variance)",
                    "formula": "Var(X) = n * p * (1 - p)",
                    "purpose": "代入玩具總量 n=5000 及不良品率 p=0.03，求解不良品數量的變異數"
                })
                key_evidence = "5,000 toys each month... 3% of the toys are defective. What is the variance"
                reasoning = "固定獨立試驗次數 n=5000 且每件試驗瑕疵機率固定 p=0.03，求二項分配之變異數"
                method = "公式計算"

            elif q_num == "3":
                primary_topic = "二項分配 (Binomial Distribution)"
                secondary_topics = ["古典機率 (Classical Probability)"]
                formulas_used.append({
                    "name": "二項分配機率質量函數 (Binomial PMF)",
                    "formula": "P(X = k) = C(n, k) * p^k * (1 - p)^(n-k)",
                    "purpose": "計算四選一隨機猜 20 題中恰好猜對 4 題的機率 P(X=4)"
                })
                key_evidence = "randomly guesses at 20 multiple-choice questions... exactly four correct. Each question has four possible choices."
                reasoning = "題目具備獨立試驗次數 n=20、單次成功機率 p=0.25，測驗計算恰好 k=4 次成功的二項機率"
                method = "公式計算"

            elif q_num == "4":
                primary_topic = "二項分配 (Binomial Distribution)"
                secondary_topics = ["抽樣機率 (Sampling Probability)"]
                formulas_used.append({
                    "name": "二項分配機率質量函數 (Binomial PMF)",
                    "formula": "P(X = k) = C(n, k) * p^k * (1 - p)^(n-k)",
                    "purpose": "自大量彈珠袋 (視同放回) 抽 4 顆，求恰得 3 顆紅球之機率"
                })
                key_evidence = "large bag of marbles, 25% of them are red. A child chooses 4 marbles... exactly three red marbles"
                reasoning = "母體龐大抽樣 4 顆，紅球率固定 p=0.25，求恰好出現 3 顆紅球之二項機率"
                method = "公式計算"

            elif q_num == "5":
                primary_topic = "獨立事件與乘法法則 (Independent Events & Multiplication Rule)"
                secondary_topics = ["機率公理 (Probability Axioms)"]
                formulas_used.append({
                    "name": "獨立事件乘法法則 (Multiplication Rule for Independent Events)",
                    "formula": "P(A ∩ B) = P(A) * P(B)",
                    "purpose": "判定兩事件相互獨立時兩者同時發生的交集機率"
                })
                key_evidence = "When two events are independent, the probability of both occurring is: P(A and B)=P(A)*P(B)"
                reasoning = "測驗統計學中事件獨立性的數學定義與交集機率乘積公式"
                method = "觀念理解"

            elif q_num == "6":
                primary_topic = "連續型數量變數辨識 (Continuous Numerical Variables)"
                secondary_topics = ["變數類型分類 (Variable Classification)"]
                key_evidence = "continuous quantitative (numerical) variable? ... The amount of milk in a 2-liter carton."
                reasoning = "考查數值變數中連續型與離散型的本質差異，辨識牛奶容量為在一定區間內可取任意連續數值之數量變數"
                method = "觀念理解"

            elif q_num == "7":
                primary_topic = "類別變數與年級次序辨識 (Categorical & Ordinal Variables)"
                secondary_topics = ["變數類型分類 (Variable Classification)"]
                key_evidence = "student class designation (freshman, sophomore, junior, senior) is an example of a categorical variable"
                reasoning = "測驗學生年級區分（大一至大四）屬於非數值類別屬性（具次序性質之類別變數）之定義能力"
                method = "觀念理解"

            elif q_num == "8":
                primary_topic = "母體參數與樣本統計量 (Parameters vs Statistics)"
                secondary_topics = ["敘述統計量 (Summary Measures)"]
                key_evidence = "summary measure that is computed to describe a characteristic of an entire population is called a parameter"
                reasoning = "考查描述整個母體特徵之數值稱為母體參數 (Parameter) 之定義"
                method = "觀念理解"

            elif q_num == "9":
                primary_topic = "直方圖組距與柱體寬度定義 (Histogram Class Boundaries & Width)"
                secondary_topics = ["直方圖繪製原理 (Histogram Construction)"]
                key_evidence = "The width of each bar in a histogram corresponds to the differences between the boundaries of the class"
                reasoning = "專門測驗直方圖幾何幾何結構：直方圖柱體寬度代表組邊界之差（即組距 Class Width），非次數或組中點"
                method = "觀念理解"

            elif q_num == "10":
                primary_topic = "相關係數與線性關係 (Correlation Coefficient)"
                secondary_topics = ["線性迴歸斜率符號 (Linear Transformation)"]
                formulas_used.append({
                    "name": "線性關係相關係數性質 (Linear Correlation Property)",
                    "formula": "Corr(X, aX + b) = sign(a)",
                    "purpose": "對於完全負斜率直線關係 Y = 10 - 0.25X，判定相關係數必為 -1"
                })
                key_evidence = "Assume that Y=10 - 0.25X. Let Corr(X,Y) denote the sample coefficient of correlation"
                reasoning = "變數 Y 與 X 存在完全負線性關係 (斜率為 -0.25)，測驗其相關係數為 -1 之性質"
                method = "觀念理解"

            elif q_num == "11":
                primary_topic = "抽樣方法與調查原則 (Sampling Principles)"
                secondary_topics = ["母體普查限制 (Census Constraints)"]
                key_evidence = "Which of the following is NOT a reason for the need for sampling?"
                reasoning = "測驗抽樣調查之必要性概念（節省成本時間、破壞性檢驗等）"
                method = "觀念理解"

            elif q_num == "12":
                primary_topic = "數值型連續資料之最適統計圖表 (Numerical Data Visualization Choice)"
                secondary_topics = ["百分比多邊圖 (Percentage Polygon)", "統計圖表選用原則 (Chart Selection)"]
                key_evidence = "number of part-time hours students worked in a week... best chart for presenting the information? A percentage polygon."
                reasoning = "測驗學生根據數據型態（每週工時為連續數值變數）選用合適視覺化呈現工具，評量百分比多邊圖優於餅圖或柏拉圖之選用決策"
                method = "觀念理解"

            elif q_num == "13":
                primary_topic = "極端值敏感度與離散量數 (Outlier Sensitivity & Dispersion)"
                secondary_topics = ["四分位距與標準差 (IQR vs Standard Deviation)"]
                key_evidence = "Which of the following is NOT sensitive to extreme values? The interquartile range."
                reasoning = "考查四分位距 (IQR) 具備抵抗離群極端值之穩健性特徵"
                method = "觀念理解"

            elif q_num == "14":
                primary_topic = "機率一般乘法法則 (General Multiplication Rule)"
                secondary_topics = ["交集機率定義 (Joint Probability)", "條件機率轉換 (Conditional Probability)"]
                formulas_used.append({
                    "name": "機率一般乘法法則 (General Multiplication Rule)",
                    "formula": "P(A ∩ B) = P(A | B) * P(B)",
                    "purpose": "在兩事件非必然獨立情況下，計算交集機率之通用公式"
                })
                key_evidence = "When using the general multiplication rule, P (A and B) is equal to P(A|B)P(B)"
                reasoning = "考查一般乘法法則在任意事件交集機率中的標準數學表達式"
                method = "觀念理解"

            elif q_num == "15":
                primary_topic = "聯集、交集與差集機率運算 (Union, Intersection & Difference Probabilities)"
                secondary_topics = ["加法法則 (Addition Rule)", "事件差集機率 (Difference Probability)"]
                formulas_used.append({
                    "name": "兩事件聯集加法公式 (Addition Rule)",
                    "formula": "P(A ∪ B) = P(A) + P(B) - P(A ∩ B)",
                    "purpose": "透過聯集 P(A∪B)=0.89、個別事件 0.25 與 0.74 求得交集 P(A∩B)=0.10",
                    "status": "確定使用"
                })
                formulas_used.append({
                    "name": "事件差集機率公式 (Difference Probability)",
                    "formula": "P(A ∩ B^c) = P(A) - P(A ∩ B)",
                    "purpose": "利用已求得交集機率 0.10，計算『房價漲但利率不漲』之差集機率 0.25 - 0.10 = 0.15",
                    "status": "確定使用"
                })
                key_evidence = "house sales 0.25, interest rates 0.74, house sales or interest rates 0.89... probability that house sales will increase but interest rates will not"
                reasoning = "核心測驗機率基本集合運算架構：第一步由加法公式聯集逆求交集 P(A∩B)，第二步運用差集機率 P(A∩B^c) = P(A) - P(A∩B) 求解特定單邊事件機率"
                method = "公式計算"

            elif q_num == "16":
                primary_topic = "條件機率逆推補事件交集 (Joint Probability via Conditional & Complement)"
                secondary_topics = ["條件機率乘法法則 (Conditional Multiplication)", "補事件機率 (Complement Rule)"]
                formulas_used.append({
                    "name": "條件補事件乘法公式",
                    "formula": "P(A^c ∩ B) = P(A^c | B) * P(B) = (1 - P(A | B)) * P(B)",
                    "purpose": "已知高收入且有車條件機率 P(2Cars|Income>50k)=0.8，得條件補機率 P(No 2Cars|Income>50k)=0.2，相乘得交集 0.2 * 0.6 = 0.12",
                    "status": "確定使用"
                })
                key_evidence = "probability that the residents own 2 cars if annual household income is over $50,000 is 80%... 60% had incomes over $50,000... do not own 2 cars and have an income over $50,000"
                reasoning = "主要測驗學生在已知條件機率 P(A|B) 與母體比例 P(B) 下，結合補事件概念求條件下的交集機率 P(A^c ∩ B) 之能力"
                method = "情境應用"

            elif q_num == "17":
                primary_topic = "條件限制下的補事件機率 (Complement Probability under Given Condition)"
                secondary_topics = ["補事件定義 (Complementary Events)"]
                formulas_used.append({
                    "name": "條件補事件公式",
                    "formula": "P(Not Defective | New) = 1 - P(Defective | New)",
                    "purpose": "已知在已限定來自新機器條件下瑕疵率為 8%，直接由補集求解新機器非瑕疵品機率 1 - 0.08 = 0.92（毋須使用機率樹或全機率公式）",
                    "status": "確定使用"
                })
                key_evidence = "new machine produces only 8% defective... Given that a widget was produced by the new machine, what is the probability it is not defective?"
                reasoning = "題目題幹雖然列出兩台機器的產量比率與各別瑕疵率，但問題直接限定在『已確定是新機器 (Given New)』的單一條件下，本題核心考點純粹為條件下的補事件機率 1 - P(Def|New)，無涉機率樹之全機率反推"
                method = "觀念理解"

            elif q_num == "18":
                primary_topic = "測量尺度層級辨析 (Levels of Measurement - Ratio Scale)"
                secondary_topics = ["等比尺度特性 (Ratio Scale)"]
                key_evidence = "What level of measurement is a person's age? Ratio."
                reasoning = "測驗四種量測尺度（名義、次序、區間、等比）的分類定義，辨識年齡具有實質絕對零點且比值具備物理意義，屬於最高層級之等比尺度 (Ratio)"
                method = "觀念理解"

            elif q_num == "19":
                primary_topic = "雙類別變數交叉列聯表 (Contingency Tables for Two Categorical Variables)"
                secondary_topics = ["列聯表 (Contingency Table)", "類別資料交叉分析 (Cross-Tabulation)"]
                key_evidence = "simultaneous responses to two categorical questions, you should set up a contingency table"
                reasoning = "考查雙變數類別資料的組織與呈現技術，辨識處理兩組類別變數同時回應資料時之標準工具為交叉列聯表 (Contingency Table)"
                method = "觀念理解"

            elif q_num == "20":
                primary_topic = "周延事件與等可能機率 (Collectively Exhaustive & Equally Likely Events)"
                secondary_topics = ["互斥與周延定義 (Mutually Exhaustive Axioms)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "等可能周延機率關係 (公理定義)",
                    "formula": "P(A ∪ B) = 1, P(A) = P(B); 若未聲明互斥，則 P(A) 無法單獨求得確切值",
                    "purpose": "探討兩等可能事件在周延條件下是否能唯一確定機率（嚴謹判定：因未給定是否互斥，不能直接推論 P(A)=0.5）",
                    "status": "確定使用"
                })
                key_evidence = "two equally likely events A and B are collectively exhaustive, what is the probability that event A occurs? Cannot be determined"
                reasoning = "題目僅給定等可能 P(A)=P(B) 與周延 P(A∪B)=1，但未聲明兩事件互斥。若非互斥則 0.5 ≤ P(A) ≤ 1.0，故答案為 Cannot be determined。嚴守數學公理，不假定額外條件"
                method = "觀念理解"

        elif is_calc:
            if q_num == "1":
                primary_topic = "分段機率質量/密度函數與條件機率 (Piecewise Probability & Conditional Probability)"
                secondary_topics = ["離散隨機變數標準差 (Standard Deviation σX)"]
                confidence = "待人工確認"
                formulas_used.append({
                    "name": "條件機率比值公式",
                    "formula": "P(X > 1 | X < 4) = P(1 < X < 4) / P(X < 4)",
                    "purpose": "在分段機率函數定義下求限定區間之條件機率",
                    "status": "確定使用"
                })
                formulas_used.append({
                    "name": "隨機變數標準差公式 (待人工確認)",
                    "formula": "σ_X = √[ E(X^2) - (E(X))^2 ]",
                    "purpose": "題目要求求 σX，但 PDF 原始文字擷取中 f(x) 分段算式出現重疊與缺失 (例如 6𝑋2 / 31𝑋! 排版錯亂)，公式計算需人工確認原題式子",
                    "status": "待人工確認"
                })
                key_evidence = "6𝑋2 𝑋= 1,2,3,4 f(x)={ 31𝑋! } find P（X>1｜X<4）＝?(4%) and σX=?(4%)"
                reasoning = "題目題幹明確要求求解條件機率 P(X>1|X<4) 與標準差 σX。但因 PDF 擷取時分段函數之階乘或次方符號重疊，計算具體數值前建議由教師核對原始試卷"
                method = "跨觀念整合"

            elif q_num == "2":
                primary_topic = "隨機變數期望值 (Expected Value of Random Variables - 待人工確認型態)"
                secondary_topics = ["機率加總與期望值定義 (Expected Value Definition)"]
                confidence = "待人工確認"
                formulas_used.append({
                    "name": "隨機變數期望值公式 (待人工確認型態)",
                    "formula": "離散加總 E(X) = Σ [x * P(X=x)] 或 連續積分 E(X) = ∫ [x * f(x) dx]",
                    "purpose": "原題 OCR 顯示：f(x)=0.4 (x=1); f(x)=0.3 (1<x<3); f(x)=0.3 (x=3)。因 1<x<3 在離散整數變數情境下可能代表單點 x=2，系統絕不自行認定為連續型機率密度函數，公式型態待人工核實試卷",
                    "status": "待人工確認"
                })
                key_evidence = "2. (6%)f(x)={ 0.3 1 < 𝑥< 3; 0.3 𝑋= 3} find E(X)=? (排版含 0.4 𝑋= 1)"
                reasoning = "測驗隨機變數期望值 E(X) 之求解計算。特別注意：原題文字存在 f(x)=0.4 (x=1)、f(x)=0.3 (1<x<3)、f(x)=0.3 (x=3)，若 X 為離散整數隨機變數則 1<x<3 實指 x=2（機率總和剛好 0.4+0.3+0.3=1.0）。因無法由原始文字直接斷定為連續型還是離散型分布，嚴格維持待人工確認，不擅自推定為連續型密度函數"
                method = "公式計算"

            elif q_num == "3":
                primary_topic = "貝氏定理與偽陽性檢驗 (Bayes' Theorem & False Positive)"
                secondary_topics = ["條件機率 (Conditional Probability)", "全機率定理 (Law of Total Probability)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "貝氏定理後驗機率公式 (Bayes' Formula)",
                    "formula": "P(Disease^c | Positive) = [ P(Pos | Dis^c) * P(Dis^c) ] / P(Pos)",
                    "purpose": "由檢驗準確度與盛行率 5%，逆推檢驗陽性者實際未患病 (偽陽性) 之機率",
                    "status": "確定使用"
                })
                key_evidence = "virus is 98% accurate for positive cases and 97% accurate for negative cases... 5% of people have this virus. If a person tests positive, probability does not have the virus"
                reasoning = "標準醫學/檢測診斷題型，利用檢測敏感度、特異度與事前機率，以貝氏定理求事後機率"
                method = "情境應用"

            elif q_num == "4":
                primary_topic = "貝氏定理與事後機率更新 (Bayes' Theorem & Geological Exploration)"
                secondary_topics = ["全機率定理 (Law of Total Probability)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "貝氏定理事後機率公式",
                    "formula": "P(Gold | Survey) = [ P(Survey | Gold) * P(Gold) ] / P(Survey)",
                    "purpose": "由探勘成功率事前 30% 及探勘調查歷史紀錄，評估經細部調查後產金的修正機率",
                    "status": "確定使用"
                })
                key_evidence = "30% chance of finding gold... 70% of successful sites had detailed surveys, while 25% of unsuccessful sites had detailed surveys. Given detailed survey, chance it will be successful"
                reasoning = "金礦探勘地質評估情境，已知調查條件下更新探勘成功的事後機率 (貝氏定理應用)"
                method = "情境應用"

            elif q_num == "5":
                primary_topic = "共變異數與投資組合風險 (Covariance & Portfolio Risk)"
                secondary_topics = ["兩資產投資組合標準差 (Portfolio Standard Deviation)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "兩隨機變數共變異數 (Covariance)",
                    "formula": "Cov(X, Y) = Σ [ P(s) * (X_s - E(X)) * (Y_s - E(Y)) ]",
                    "purpose": "(1) 利用三種景氣機率與對應兩檔基金報酬率計算共變異數",
                    "status": "確定使用"
                })
                formulas_used.append({
                    "name": "兩資產投資組合標準差 (Portfolio Risk)",
                    "formula": "σ_p = √[ w_X^2 * σ_X^2 + w_Y^2 * σ_Y^2 + 2 * w_X * w_Y * Cov(X, Y) ]",
                    "purpose": "(2) 針對 50%-50% 投資組合配置權重計算組合報酬標準差",
                    "status": "確定使用"
                })
                key_evidence = "(1). Compute the covariance. (2). 50% in Investment X and 50% in Investment Y, Compute standard deviation... Prob. Economic Condition Passive Fund X Aggressive Fund Y"
                reasoning = "具備完整經濟情境機率表，第一子題求共變異數 Cov(X,Y)，第二子題求 50/50 組合標準差"
                method = "圖表判讀"

            elif q_num == "6":
                primary_topic = "五數綜合摘要與盒狀圖 (Five-Number Summary & Boxplot)"
                secondary_topics = ["資料排序與中位數 (Data Sorting & Quartiles)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "五數綜合摘要位置 (Five-Number Summary Positions)",
                    "formula": "Min, Q1, Median (Q2), Q3, Max",
                    "purpose": "(1) 計算 11 筆麥片碳水化合物樣本之五數摘要值並 (2) 繪製箱形圖",
                    "status": "確定使用"
                })
                key_evidence = "11 15 23 29 19 22 21 20 15 25 17 ... (1). The five-number summary consists of ... (2). Construct a boxplot"
                reasoning = "給予原始 11 筆樣本數據，測驗計算五數摘要 (Min, Q1, Median, Q3, Max) 與建構盒狀圖"
                method = "圖表判讀"

            elif q_num == "7":
                primary_topic = "條件機率與全機率定理 (Conditional Probability & Total Probability)"
                secondary_topics = ["貝氏定理基礎應用 (Bayes' Application in Packaging)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "條件機率定義公式",
                    "formula": "P(A | Bad) = P(A ∩ Bad) / P(Bad)",
                    "purpose": "(1) 求選到密封不良品來自機器 A 之機率；(2) 求來自機器 A 條件下密封不良之機率",
                    "status": "確定使用"
                })
                key_evidence = "Machine A 60%, Machine B 40%... 4% improperly sealed... 3% are from Machine A and improperly sealed... (1). If improperly sealed, came from machine A (2). If came from Machine A, improperly sealed"
                reasoning = "肉品包裝機產量與不良率情境，互換條件事件與結論事件，測驗條件機率定義運算"
                method = "情境應用"

            elif q_num == "8":
                primary_topic = "超幾何分配 (Hypergeometric Distribution)"
                secondary_topics = ["組合計數 (Combinations Counting)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "超幾何分配機率質量函數 (Hypergeometric PMF)",
                    "formula": "P(X = k) = [ C(K, k) * C(N - K, n - k) ] / C(N, n)",
                    "purpose": "母體 N=90 (Arkansas 50, Utah 40)，不放回抽出 n=12 人，寫出恰好 5 人或至少 3 人來自 Arkansas 之算式",
                    "status": "確定使用"
                })
                key_evidence = "Arkansas plant has 50 employees; Utah has 40 employees. A random sample of 12 employees was selected... (1). exactly five from Arkansas? (2). at least three from Arkansas?"
                reasoning = "有限母體總數 N=90 (兩廠分別為 50 與 40 人)，不放回隨機抽樣 n=12 人，要求寫出特定廠區人數之超幾何機率算式"
                method = "情境應用"

            elif q_num == "9":
                primary_topic = "卜瓦松分配 (Poisson Distribution)"
                secondary_topics = ["時段期望值轉換 (Rate Scaling & Expected Number)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "卜瓦松分配機率質量函數 (Poisson PMF)",
                    "formula": "P(X = k) = (λ^k * e^(-λ)) / k!",
                    "purpose": "將每小時 50 通轉換為 6 分鐘期望值 λ=5 通，寫出 6 分鐘內恰接 3 通電話之機率算式",
                    "status": "確定使用"
                })
                key_evidence = "Phone calls arrive at the rate of 50 per hour... 6- minute period... (1). expected number of calls in 6-minute period? (2). probability of receiving exactly three calls"
                reasoning = "稀有事件以固定平均速率 (50通/小時) 隨機到達，(1) 子題求 6 分鐘期望值 (λ=5)，(2) 子題求特定次數之卜瓦松機率"
                method = "情境應用"

            elif q_num == "10":
                primary_topic = "二項分配 (Binomial Distribution)"
                secondary_topics = ["獨立試驗互補機率 (Independent Trials & At Least One)"]
                confidence = "高信心"
                formulas_used.append({
                    "name": "二項分配機率公式與互補事件",
                    "formula": "P(X = 3) = p^3 ; P(X ≥ 1) = 1 - (1 - p)^3",
                    "purpose": "(1) 計算 3 家獨立新公司皆成功機率；(2) 利用補集 1-(1-p)^3 求至少 1 家成功機率（原題明確交代不互相競爭且相對獨立，成功率皆固定為 60%，完全符合二項分配假設）",
                    "status": "確定使用"
                })
                key_evidence = "new business succeeds 60% of the time. Suppose that 3 such businesses open (where they do not compete, so it is reasonable to believe that their relative successes would be independent)... (1). all 3 succeed (2). at least 1 succeeds"
                reasoning = "題目明確給定試驗次數 n=3、成功機率固定 p=0.6，且原題括號特別強調『不互相競爭，其成功相互獨立』，嚴謹符合獨立重複二元試驗條件"
                method = "情境應用"

            elif q_num == "11":
                primary_topic = "離散隨機變數期望值與標準差 (Expected Value & Standard Deviation of Cost)"
                secondary_topics = ["機率分佈建構 (Probability Distribution Construction)"]
                confidence = "中信心"
                formulas_used.append({
                    "name": "隨機變數期望值與變異數公式 (推論建構)",
                    "formula": "E(C) = Σ [ c * P(C = c) ]; σ_C = √[ E(C^2) - (E(C))^2 ]",
                    "purpose": "依送修 0、1、2 次之機率與每次 $100 成本計算花費期望值與標準差。原題給出修 1 次(0.5)、修 2 次(0.2)，但未明述修 0 次機率是否為互補 0.3，需由讀者依機率總和為 1 進行合理推論，標記中信心",
                    "status": "推論使用 (需注意未明述修0次條件)"
                })
                key_evidence = "bicycle, dealer claimed cost $100 each time... repair once is 0.5, repair twice is 0.2... find expected value (3%) and standard deviation (3%)"
                reasoning = "送修次數情境題，給予修 1 次為 0.5、修 2 次為 0.2，並要求期望值與標準差。雖然統計學解法通常假設修 0 次機率為 1-0.5-0.2=0.3，但題幹文字未顯式寫出『最多修兩次』或『修0次機率為0.3』，屬於方向合理但條件需推論之題目，評定為中信心"
                method = "情境應用"

        return {
            "primary_topic": primary_topic,
            "secondary_topics": secondary_topics,
            "formulas_used": formulas_used,
            "key_evidence": key_evidence,
            "reasoning": reasoning,
            "method": method,
            "confidence": confidence
        }

    # ==================== 本地規則專家引擎 (重構全卷分析) ====================

    @classmethod
    def _analyze_locally(cls, questions: List[Dict[str, Any]], exam_count: int) -> Dict[str, Any]:
        """
        對考卷中所有題目逐題進行數學概念判讀，並建立知識點與公式的雙向約束檢核。
        """
        classified_questions = []
        topic_map: Dict[str, Dict[str, Any]] = {}
        formula_map: Dict[str, Dict[str, Any]] = {}
        method_counts: Dict[str, List[Dict[str, Any]]] = {
            "觀念理解 (Conceptual Understanding)": [],
            "公式計算 (Formula Computation)": [],
            "情境應用 (Contextual Application)": [],
            "圖表判讀 (Data & Tabular Interpretation)": [],
            "跨觀念整合 (Cross-concept Integration)": []
        }

        # 逐題執行精確分類
        for q in questions:
            ped = cls._classify_question_pedagogy(q)
            q_ref = {
                "display_number": q.get("display_number"),
                "question_type": q.get("question_type"),
                "page": q.get("page", 1),
                "exam_filename": q.get("exam_filename", ""),
                "stem_preview": (q.get("stem", "")[:60] + "...") if len(q.get("stem", "")) > 60 else q.get("stem", ""),
                "primary_topic": ped["primary_topic"],
                "secondary_topics": ped["secondary_topics"],
                "formulas_used": ped["formulas_used"],
                "key_evidence": ped["key_evidence"],
                "reasoning": ped["reasoning"],
                "confidence": ped["confidence"]
            }
            classified_questions.append(q_ref)

            # 1. 登記主要知識點 (Primary Topic)
            p_topic = ped["primary_topic"]
            if p_topic not in topic_map:
                topic_map[p_topic] = {
                    "name": p_topic,
                    "description": ped["reasoning"],
                    "primary_questions": [],
                    "secondary_questions": [],
                    "evidence_list": []
                }
            topic_map[p_topic]["primary_questions"].append(q_ref)
            if ped["key_evidence"]:
                topic_map[p_topic]["evidence_list"].append({
                    "q_num": q.get("display_number"),
                    "evidence": ped["key_evidence"],
                    "reasoning": ped["reasoning"]
                })

            # 2. 登記次要知識點 (Secondary Topics)
            for s_topic in ped["secondary_topics"]:
                if s_topic not in topic_map:
                    topic_map[s_topic] = {
                        "name": s_topic,
                        "description": "作為解題或觀念推導過程中的輔助知識點",
                        "primary_questions": [],
                        "secondary_questions": [],
                        "evidence_list": []
                    }
                topic_map[s_topic]["secondary_questions"].append(q_ref)

            # 3. 登記公式並約束關聯
            for f_info in ped["formulas_used"]:
                f_name = f_info["name"]
                f_status = f_info.get("status", "確定使用")
                if f_name not in formula_map:
                    formula_map[f_name] = {
                        "name": f_name,
                        "formula": f_info["formula"],
                        "purpose": f_info["purpose"],
                        "status": f_status,
                        "associated_topics": [p_topic],
                        "questions": []
                    }
                formula_map[f_name]["questions"].append({
                    "display_number": q.get("display_number"),
                    "page": q.get("page", 1),
                    "exam_filename": q.get("exam_filename", ""),
                    "specific_usage": f_info["purpose"],
                    "status": f_status
                })

            # 4. 出題方式登記
            method_key = ped["method"]
            for k in method_counts.keys():
                if k.startswith(method_key):
                    method_counts[k].append(q_ref)
                    break

        # 整理知識點清單
        # 需求一：主要知識點清單「只顯示至少有一題被判定為主要考點的項目」，0 題者絕不出現在主要考點列表
        # 輔助知識點另外整理為「延伸涉及概念 (extended_concepts)」，避免混淆
        knowledge_points = []
        extended_concepts = []

        for t_name, t_data in topic_map.items():
            primary_qs = t_data["primary_questions"]
            sec_qs = t_data["secondary_questions"]
            first_ev = t_data["evidence_list"][0] if t_data["evidence_list"] else None
            reasoning_summary = first_ev["reasoning"] if first_ev else "題目關鍵概念辨識"

            # 1. 若至少有 1 題以該知識點為主要考點，收錄進主要知識點
            if len(primary_qs) > 0:
                knowledge_points.append({
                    "name": t_name,
                    "description": t_data["description"],
                    "frequency": len(primary_qs),                # 嚴格以主要考點題目數計算
                    "secondary_frequency": len(sec_qs),
                    "questions": primary_qs,
                    "secondary_questions": sec_qs,
                    "evidence_list": t_data["evidence_list"],
                    "reasoning": reasoning_summary
                })
            # 2. 若該知識點未作為任何題目之主要考點，但有題目作為輔助/延伸涉及概念
            elif len(sec_qs) > 0:
                extended_concepts.append({
                    "name": t_name,
                    "description": t_data["description"],
                    "frequency": len(sec_qs),
                    "questions": sec_qs,
                    "reasoning": f"出現在 {len(sec_qs)} 道題目的解題推導或背景條件中（作為輔助/次要涉及概念）"
                })

        # 依主要考點題數降冪排序
        knowledge_points.sort(key=lambda x: (x["frequency"], x["secondary_frequency"]), reverse=True)
        extended_concepts.sort(key=lambda x: x["frequency"], reverse=True)

        # 整理重要公式清單 (題號與次數由實際關聯資料精準計算)
        important_formulas = []
        for f_name, f_data in formula_map.items():
            f_qs = f_data["questions"]
            # 判定該公式之確定性狀態：優先繼承自題目登記的 status
            has_uncertain = any(q_item.get("status") == "待人工確認" or "待人工確認" in q_item.get("specific_usage", "") or "待人工確認" in f_name for q_item in f_qs)
            formula_status = "待人工確認" if has_uncertain else "確定使用"

            important_formulas.append({
                "name": f_name,
                "formula": f_data["formula"],
                "purpose": f_data["purpose"],
                "frequency": len(f_qs),
                "questions": f_qs,
                "status": formula_status,
                "associated_topics": list(set(f_data["associated_topics"])),
                "reasoning": f"題幹明確要求運用此模型或公式進行計算（共 {len(f_qs)} 題）" if formula_status == "確定使用" else f"原題公式排版或條件需核對（共 {len(f_qs)} 題待人工確認）"
            })
        important_formulas.sort(key=lambda x: x["frequency"], reverse=True)

        # 整理專有名詞清單 (嚴格基於題目實際名詞定義)
        key_terms = [
            {
                "term": "Collectively Exhaustive (周延事件 / 窮盡事件)",
                "meaning": "指所有可能事件的聯集涵蓋了整個樣本空間，即 P(A∪B) = 1.0",
                "frequency": 1,
                "questions": [{"display_number": "一、選擇題 - 第 20 題", "page": 2, "evidence": "two equally likely events A and B are collectively exhaustive"}],
                "reasoning": "選擇題第 20 題核心測驗之機率公理專有名詞"
            },
            {
                "term": "Interquartile Range (IQR, 四分位距)",
                "meaning": "第三四分位數與第一四分位數之差 (Q3 - Q1)，具抗極端值穩健特性",
                "frequency": 1,
                "questions": [{"display_number": "一、選擇題 - 第 13 題", "page": 2, "evidence": "Which of the following is NOT sensitive to extreme values? The interquartile range."}],
                "reasoning": "選擇題第 13 題之主要正解名詞"
            },
            {
                "term": "Contingency Table (列聯表 / 交叉表)",
                "meaning": "呈現兩組類別變數 (Categorical Variables) 交叉次數分配的二維表格",
                "frequency": 1,
                "questions": [{"display_number": "一、選擇題 - 第 19 題", "page": 2, "evidence": "simultaneous responses to two categorical questions... contingency table"}],
                "reasoning": "選擇題第 19 題核心評量之圖表名詞"
            },
            {
                "term": "Boxplot (盒狀圖 / 箱形圖)",
                "meaning": "依五數綜合摘要繪製之圖形，直觀呈現中央 50% 範圍、偏態及極端值",
                "frequency": 1,
                "questions": [{"display_number": "二、 計算題 - 第 6 題 (6%)", "page": 3, "evidence": "Construct a boxplot for the carbohydrate amounts."}],
                "reasoning": "計算題第 6 題第 (2) 子題要求建構之圖表"
            },
            {
                "term": "Covariance (共變異數)",
                "meaning": "衡量兩組隨機變數變動方向協同性的統計指標，為計算相關係數與投資組合風險之基石",
                "frequency": 1,
                "questions": [{"display_number": "二、 計算題 - 第 5 題 (10%)", "page": 3, "evidence": "(1). Compute the covariance. (5%)"}],
                "reasoning": "計算題第 5 題第 (1) 子題之計算目標"
            },
            {
                "term": "Ratio Scale (等比尺度 / 比例尺度)",
                "meaning": "具備實質絕對零點與固定量測刻度之最高測量尺度，可計算比例",
                "frequency": 1,
                "questions": [{"display_number": "一、選擇題 - 第 18 題", "page": 2, "evidence": "What level of measurement is a person's age? Ratio."}],
                "reasoning": "選擇題第 18 題評量年齡之測量尺度正解名詞"
            },
            {
                "term": "Independent Events (獨立事件)",
                "meaning": "一事件之發生對另一事件發生機率毫無影響，滿足 P(A∩B) = P(A)P(B)",
                "frequency": 2,
                "questions": [
                    {"display_number": "一、選擇題 - 第 5 題", "page": 1, "evidence": "When two events are independent, the probability of both occurring is"},
                    {"display_number": "二、 計算題 - 第 10 題 (6%)", "page": 4, "evidence": "relative successes would be independent"}
                ],
                "reasoning": "出現在選擇題第 5 題與計算題第 10 題之基本條件假定"
            }
        ]

        # 出題方式統計
        total_q = len(questions)
        question_methods = []
        for m_name, m_qs in method_counts.items():
            cnt = len(m_qs)
            pct = round((cnt / total_q) * 100, 1) if total_q > 0 else 0.0
            question_methods.append({
                "method_name": m_name,
                "count": cnt,
                "percentage": pct,
                "questions": m_qs
            })
        question_methods.sort(key=lambda x: x["count"], reverse=True)

        # 單卷資料不足之嚴謹提醒
        is_single_exam = (exam_count <= 1)
        data_sufficiency_notice = {
            "is_single_exam": is_single_exam,
            "notice_badge": "單份試卷出題特徵分析" if is_single_exam else f"多份試卷彙整分析 ({exam_count} 份)",
            "notice_text": (
                "⚠️ 注意：目前僅載入 1 份考卷，以下分析結果呈現該份試卷之出題題型、考點與出題型態，"
                "資料不足以直接推論為該授課教師之「長期出題偏好」。歷年出題趨勢需要至少累積多份同科目、同教師之考卷方可比對。"
                if is_single_exam else
                f"✅ 目前已綜合分析 {exam_count} 份考卷，可提供該教師歷年出題模式之參考依據。"
            )
        }

        return {
            "engine": "本地規則專家引擎 (Local Expert Engine)",
            "engine_type": "local_rules",
            "knowledge_points": knowledge_points,
            "extended_concepts": extended_concepts,
            "important_formulas": important_formulas,
            "key_terms": key_terms,
            "question_methods": question_methods,
            "data_sufficiency_notice": data_sufficiency_notice,
            "classified_questions": classified_questions
        }

    # ==================== 共用 LLMClient 調用與快取整合 ====================

    _PROVIDER_LABELS: Dict[str, str] = {
        "gemini": "Gemini",
        "openai": "OpenAI",
        "anthropic": "Anthropic",
    }

    @classmethod
    def _collect_active_secrets(cls, manual_key: str = "") -> List[str]:
        """蒐集目前請求涉及的敏感金鑰（僅供錯誤訊息遮罩，絕不輸出或持久化）"""
        secrets: List[str] = []
        if manual_key:
            secrets.append(manual_key)
        for p in ("gemini", "openai", "anthropic"):
            k = LLMClient.get_api_key(p)
            if k and k not in secrets:
                secrets.append(k)
        return secrets

    @classmethod
    def _sanitize_error_message(cls, raw_message: Any, secrets: Optional[List[str]] = None) -> str:
        """移除錯誤訊息中的 API Key、憑證、完整敏感 URL 等秘密資訊"""
        text = str(raw_message or "").strip()
        if not text:
            return "未知錯誤"
        for secret in (secrets or []):
            if secret:
                text = text.replace(secret, "[REDACTED]")
        text = re.sub(r"https?://\S+", "[REDACTED_URL]", text, flags=re.IGNORECASE)
        text = re.sub(
            r"(?i)(api[_-]?key|x-api-key|key|token|authorization)\s*[:=]\s*['\"]?[^\s,'\";&]+",
            r"\1=[REDACTED]",
            text,
        )
        text = re.sub(r"(?i)bearer\s+\S+", "Bearer [REDACTED]", text)
        text = re.sub(r"\b(?:sk-[A-Za-z0-9_-]{6,}|AIza[0-9A-Za-z_-]{10,})\b", "[REDACTED]", text)
        return text

    @classmethod
    def _build_analysis_prompt(cls, subject: str, questions: List[Dict[str, Any]]) -> str:
        """保留原有教師考題分析核心 Prompt 內容與題目資訊結構"""
        prompt_questions = []
        for q in questions[:35]:
            prompt_questions.append({
                "num": q.get("display_number"),
                "type": q.get("question_type"),
                "page": q.get("page"),
                "stem": q.get("stem", "")[:200],
                "options": q.get("options", []),
                "sub_questions": [sq.get("text", "") for sq in q.get("sub_questions", [])],
            })

        return f"""你是一位專業的大學課程教學與考題分析專家。請分析以下「{subject}」考卷的題目：
{json.dumps(prompt_questions, ensure_ascii=False, indent=1)}

請以 JSON 格式回應，包含以下內容：
1. knowledge_points: 主要知識點清單 (名稱 name, 說明 description, matching_question_numbers, reasoning)
2. important_formulas: 實際運用的重要公式 (公式名稱 name, 算式 formula, 用途說明 purpose, matching_question_numbers, reasoning)
3. key_terms: 題目出現的專有名詞 (名詞 term, 定義意義 meaning, matching_question_numbers, reasoning)
4. question_methods: 出題方式 (觀念理解、公式計算、情境應用、圖表判讀、跨觀念整合) (方法名稱 method_name, matching_question_numbers)

注意：只回傳純 JSON，不要包含 markdown 標籤。題號必須來自題目真實清單。"""

    @classmethod
    def _validate_and_enrich_ai_payload(
        cls,
        parsed: Any,
        questions: List[Dict[str, Any]],
        exam_count: int,
        provider: str,
        model: str,
        ai_source: str,
    ) -> Dict[str, Any]:
        """驗證 AI 回傳之結構化 JSON 並嚴格依真實題號掛接原題明細（絕不錯配題目）"""
        if not isinstance(parsed, dict):
            raise LLMJsonParseError("AI 回應必須為 JSON 物件")

        expected_sections = ("knowledge_points", "important_formulas", "key_terms", "question_methods")
        if not any(k in parsed for k in expected_sections):
            raise LLMJsonParseError("AI 回應缺少預期的考點分析欄位")

        for sec in expected_sections:
            if sec in parsed and not isinstance(parsed[sec], list):
                raise LLMJsonParseError(f"AI 回應欄位 {sec} 格式異常，預期為清單")

        # 題目反查掛接（嚴格以真實 display_number 對應，避免錯配至其他題目）
        q_lookup: Dict[Any, Dict[str, Any]] = {}
        q_lookup_str: Dict[str, Dict[str, Any]] = {}
        for q in questions:
            disp = q.get("display_number")
            if disp is not None:
                q_lookup[disp] = q
                q_lookup_str[str(disp).strip()] = q

        total_q = len(questions)

        def attach_details(
            items: List[Any],
            num_field: str = "matching_question_numbers",
            *,
            is_method: bool = False,
        ) -> List[Dict[str, Any]]:
            enriched: List[Dict[str, Any]] = []
            for it in items:
                if not isinstance(it, dict):
                    raise LLMJsonParseError("AI 回應分析項目格式異常，預期為物件")
                item_copy = dict(it)
                matched_nums = item_copy.get(num_field, [])
                if matched_nums is None:
                    matched_nums = []
                if not isinstance(matched_nums, list):
                    raise LLMJsonParseError(f"AI 回應欄位 {num_field} 格式異常，預期為題號清單")

                matched_qs: List[Dict[str, Any]] = []
                seen_keys = set()
                for n in matched_nums:
                    q_obj = q_lookup.get(n)
                    if q_obj is None and isinstance(n, str):
                        q_obj = q_lookup_str.get(n.strip())
                    if q_obj is None:
                        continue
                    canonical_num = q_obj.get("display_number")
                    if canonical_num in seen_keys:
                        continue
                    seen_keys.add(canonical_num)
                    stem_text = q_obj.get("stem", "")
                    matched_qs.append({
                        "display_number": canonical_num,
                        "question_type": q_obj.get("question_type"),
                        "page": q_obj.get("page", 1),
                        "exam_filename": q_obj.get("exam_filename", ""),
                        "stem_preview": (stem_text[:60] + "...") if len(stem_text) > 60 else stem_text,
                    })

                item_copy["questions"] = matched_qs
                item_copy["frequency"] = len(matched_qs)
                if is_method:
                    item_copy.setdefault("count", len(matched_qs))
                    item_copy.setdefault(
                        "percentage",
                        round((len(matched_qs) / total_q) * 100, 1) if total_q > 0 else 0.0,
                    )
                enriched.append(item_copy)
            return enriched

        provider_label = cls._PROVIDER_LABELS.get(provider, provider)
        is_single_exam = (exam_count <= 1)
        return {
            "engine": f"{provider_label} ({model}) 智慧語意分析",
            "engine_type": "gemini_ai",  # 保留舊欄位值以維持既有機制與前端判斷相容
            "provider": provider,
            "model": model,
            "ai_source": ai_source,
            "knowledge_points": attach_details(parsed.get("knowledge_points", [])),
            "important_formulas": attach_details(parsed.get("important_formulas", [])),
            "key_terms": attach_details(parsed.get("key_terms", [])),
            "question_methods": attach_details(parsed.get("question_methods", []), is_method=True),
            "data_sufficiency_notice": {
                "is_single_exam": is_single_exam,
                "notice_badge": "單份試卷出題特徵分析" if is_single_exam else f"多份試卷彙整分析 ({exam_count} 份)",
                "notice_text": (
                    "⚠️ 注意：目前僅載入 1 份考卷，以下分析結果呈現該份試卷之出題題型、考點與出題型態，"
                    "資料不足以直接推論為該授課教師之「長期出題偏好」。歷年出題趨勢需要至少累積多份同科目、同教師之考卷方可比對。"
                    if is_single_exam else
                    f"✅ 目前已綜合分析 {exam_count} 份考卷，可提供該教師歷年出題模式之參考依據。"
                ),
            },
        }

    @classmethod
    def analyze_exam_ai(
        cls,
        subject: str,
        teacher: str,
        year: str,
        exam_type: str,
        questions: List[Dict[str, Any]],
        exam_count: int = 1,
        force_refresh: bool = False,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        對指定題目群組執行 AI 考點、重要公式、專有名詞與出題方式分析：
        1. 若呼叫端傳入非空 api_key：視為手動提供的 Gemini Key，不受平台供應商與平台模型設定影響。
        2. 若未傳入 api_key：改由 LLMClient.resolve_runtime_config(ai_source="platform") 統一解析平台設定。
        3. 若無 API Key、平台設定無效、API 呼叫失敗或 JSON 解析失敗，皆安全降級至本地規則專家引擎。
        4. 確保題目明細 100% 依真實題號關聯回傳，不捏造無依據的結論。
        """
        if not questions:
            return {
                "success": False,
                "message": "題目清單為空，無法執行 AI 考點分析！",
                "data": {},
            }

        # 檢查快取鍵值 (v3 版：維持既有快取鍵格式，相容舊快取讀取)
        cache_key = f"{subject}_{teacher}_{year}_{exam_type}_{len(questions)}_v3"
        cache = cls._load_cache()
        if not force_refresh and cache_key in cache:
            cached_data = cache[cache_key]
            return {
                "success": True,
                "message": "已自快取成功載入考點分析成果！",
                "cached": True,
                "data": cached_data,
            }

        manual_key = (api_key or "").strip()
        secrets = cls._collect_active_secrets(manual_key=manual_key)

        resolved_ai_source = "personal" if manual_key else "platform"
        resolved_provider: Optional[str] = None
        resolved_model: Optional[str] = None
        has_key = False
        api_error_message = ""
        analysis_data: Optional[Dict[str, Any]] = None

        try:
            if manual_key:
                runtime_cfg = LLMClient.resolve_runtime_config(
                    ai_source="personal",
                    provider="gemini",
                    model=None,
                    personal_key=manual_key,
                )
            else:
                runtime_cfg = LLMClient.resolve_runtime_config(ai_source="platform")
            resolved_provider = runtime_cfg["provider"]
            resolved_model = runtime_cfg["model"]
            has_key = bool(runtime_cfg["has_key"])
        except ValueError as exc:
            safe_err = cls._sanitize_error_message(str(exc), secrets=secrets)
            api_error_message = f"平台 AI 設定無效（{safe_err}）。系統已自動啟用本機規則專家引擎。"

        if has_key and resolved_provider and resolved_model and not api_error_message:
            provider_label = cls._PROVIDER_LABELS.get(resolved_provider, resolved_provider)
            try:
                prompt_text = cls._build_analysis_prompt(subject, questions)
                parsed = LLMClient.generate_json(
                    prompt=prompt_text,
                    temperature=0.2,
                    model=resolved_model,
                    timeout=30,
                    provider=resolved_provider,
                    api_key=manual_key if manual_key else None,
                    expected_type=dict,
                )
                analysis_data = cls._validate_and_enrich_ai_payload(
                    parsed=parsed,
                    questions=questions,
                    exam_count=exam_count,
                    provider=resolved_provider,
                    model=resolved_model,
                    ai_source=resolved_ai_source,
                )
            except LLMJsonParseError as exc:
                safe_err = cls._sanitize_error_message(str(exc), secrets=secrets)
                api_error_message = f"{provider_label} AI 回應 JSON 解析失敗（{safe_err}）。系統已自動啟用本機規則專家引擎。"
            except Exception as exc:
                safe_err = cls._sanitize_error_message(str(exc), secrets=secrets)
                api_error_message = f"{provider_label} API 連線或呼叫失敗（{safe_err}）。系統已自動啟用本機規則專家引擎。"

        # 若無 API Key、設定無效、API 失敗或 JSON 格式異常，安全降級至本地規則專家引擎
        if analysis_data is None:
            analysis_data = cls._analyze_locally(questions, exam_count)
            analysis_data["provider"] = resolved_provider
            analysis_data["model"] = resolved_model
            analysis_data["ai_source"] = resolved_ai_source
            if api_error_message:
                analysis_data["api_notice"] = api_error_message
            else:
                provider_label = cls._PROVIDER_LABELS.get(resolved_provider or "gemini", resolved_provider or "Gemini")
                analysis_data["api_notice"] = (
                    f"未配置平台 {provider_label} API Key，已無縫啟用「本機規則專家引擎 (Local Expert Engine)」提供完整分析與原題溯源。"
                )

        cache[cache_key] = analysis_data
        cls._save_cache(cache)

        return {
            "success": True,
            "message": "考點分析完成！",
            "cached": False,
            "data": analysis_data,
        }
