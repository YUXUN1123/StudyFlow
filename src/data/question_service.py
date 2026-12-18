# src/data/question_service.py
"""
考題辨識與切割服務層 (Question Splitting & Classification Service) - 第二輪結構增強版。
負責：
1. 題號辨識：
   - 支援「一、二、」、「1. 2.」、「(1) (2)」、「第 X 題」等
   - 避免將題幹內的小數 (如 0.065, 0.4)、百分比或內文數字誤判為題號
2. 結構化題型與組成分析：
   - 選擇題：精準提取 a/b/c/d 或 A/B/C/D 選項，題幹保留
   - 計算題：區分「子題」(如 (1)、(2))，嚴禁將計算題子題當成「題目選項」
3. 數學公式與表格辨識：
   - 辨識分段函數、機率密度/條件機率公式 (如 f(x)={...}, P(X>1|X<4), E(X)=?)
   - 若公式因符號座標排版可能不完整，保留原始結構並標記「公式需要人工確認」
   - 辨識表格資料（如投資報酬機率表），結構化為表格元件並標記審核狀態
4. 保留題目原始文字、所在頁碼、信心度與待確認標記
5. 持久化切割儲存至 JSON，避免重新辨識時資料重複
"""
import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from src.config import BASE_DIR
from src.data.exam_service import _ACTIVE_EXAM_DIR

QUESTIONS_STORAGE_FILE = os.path.join(BASE_DIR, "data", "uploads", "exam_questions.json")

class QuestionService:
    """提供考題切割、分類與儲存查詢服務"""

    @staticmethod
    def _questions_file() -> str:
        scoped = _ACTIVE_EXAM_DIR.get()
        return os.path.join(scoped, "exam_questions.json") if scoped else QUESTIONS_STORAGE_FILE

    @classmethod
    def _ensure_storage(cls):
        """確保儲存檔案存在"""
        qfile = cls._questions_file()
        os.makedirs(os.path.dirname(qfile), exist_ok=True)
        if not os.path.exists(qfile):
            try:
                with open(qfile, "w", encoding="utf-8") as f:
                    json.dump({}, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[QuestionService] 初始化題目儲存檔失敗: {e}")

    @classmethod
    def _load_all(cls) -> Dict[str, List[Dict[str, Any]]]:
        """讀取所有已切割的考卷題目資料，格式：{exam_id: [question_dict, ...]}"""
        cls._ensure_storage()
        try:
            with open(cls._questions_file(), "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[QuestionService] 讀取題目失敗: {e}")
            return {}

    @classmethod
    def _save_all(cls, data: Dict[str, List[Dict[str, Any]]]):
        """寫入儲存所有考卷的題目資料"""
        cls._ensure_storage()
        try:
            with open(cls._questions_file(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[QuestionService] 儲存題目失敗: {e}")

    @classmethod
    def get_questions_by_exam_id(cls, exam_id: str) -> List[Dict[str, Any]]:
        """獲取特定考卷已儲存的切割題目"""
        all_data = cls._load_all()
        return all_data.get(exam_id, [])

    @classmethod
    def delete_questions_by_exam_id(cls, exam_id: str):
        """當考卷被刪除時，同步清理該考卷的題目紀錄"""
        all_data = cls._load_all()
        if exam_id in all_data:
            del all_data[exam_id]
            cls._save_all(all_data)

    # ---------------- 題目切割與結構解析核心演算法 ----------------

    @classmethod
    def extract_subquestions(cls, text_lines: List[str]) -> Tuple[List[str], List[Dict[str, str]]]:
        """
        從計算題或問答題文字中提取子題：
        如：(1). Compute the covariance. (5%)
            (2). Suppose 50% ...
        回傳：(剩餘題幹行, 子題列表 [{sub_num: "(1)", text: "...", score: "(5%)"}])
        特別注意：
        - 保留原始子題完整文字於 text 欄位（包含原有的 (5%)）
        - 同時將配分抽取至 score 欄位供後續結構化使用
        - 在渲染時，若 text 尾端或內容已包含該配分，絕不重覆附加顯示
        """
        sub_pattern = re.compile(r'^\s*(?P<sub_tag>\([1-9]\d{0,1}\)[.、]?)\s*(?P<content>.*)$')
        score_pattern = re.compile(r'\((?:\d+[%分]|共?\d+分)\)')

        stem_lines: List[str] = []
        sub_questions: List[Dict[str, str]] = []
        current_sub: Optional[Dict[str, str]] = None

        for line in text_lines:
            s_line = line.strip()
            if not s_line:
                continue

            m = sub_pattern.match(s_line)
            if m:
                if current_sub:
                    sub_questions.append(current_sub)
                sub_tag = m.group("sub_tag").rstrip(".、")
                content = m.group("content").strip()
                
                # 抽取配分
                score_match = score_pattern.search(content)
                score = score_match.group(0) if score_match else ""

                current_sub = {
                    "sub_number": sub_tag,
                    "text": content,
                    "score": score
                }
            else:
                if current_sub is not None:
                    # 接續上一子題內文
                    current_sub["text"] += " " + s_line
                    # 若上一子題先前沒抓到配分，此行接續時再檢查一次
                    if not current_sub["score"]:
                        score_match = score_pattern.search(current_sub["text"])
                        if score_match:
                            current_sub["score"] = score_match.group(0)
                else:
                    stem_lines.append(s_line)

        if current_sub:
            sub_questions.append(current_sub)

        return stem_lines, sub_questions

    @classmethod
    def extract_table(cls, text_lines: List[str]) -> Tuple[List[str], Optional[Dict[str, Any]]]:
        """
        偵測題目中是否包含多欄位表格或數據陣列（如 Q5 的經濟情況與基金報酬表）
        回傳：(剩餘文字行, 表格字典 {headers: [...], rows: [[...], ...], raw_lines: [...], needs_review: bool})
        """
        table_lines: List[str] = []
        remaining_lines: List[str] = []
        in_table = False

        # 常見表頭特徵關鍵字 (必須為真正的欄位名，非普通單字)
        table_header_keywords = ["prob", "economic condition", "passive fund", "aggressive fund", "frequency", "distribution table"]

        for line in text_lines:
            s_line = line.strip()
            lower_line = s_line.lower()

            # 判斷是否為表格表頭 (如 Prob. Economic Condition Passive Fund X Aggressive Fund Y)
            hit_keywords = sum(1 for kw in table_header_keywords if kw in lower_line)

            if (hit_keywords >= 2 or ("prob" in lower_line and "economic" in lower_line)) and not in_table:
                in_table = True
                table_lines.append(s_line)
                continue

            if in_table:
                # 檢查是否為表格資料列（通常包含數值、百分比、$符號或分類關鍵字）
                is_data_row = bool(re.search(r'(\d+\.?\d*|\$\d+|recession|stable|economy)', lower_line))
                if is_data_row and len(s_line.split()) >= 2:
                    table_lines.append(s_line)
                else:
                    in_table = False
                    remaining_lines.append(s_line)
            else:
                remaining_lines.append(s_line)

        if len(table_lines) >= 2:
            raw_header = table_lines[0]
            if "Prob" in raw_header and "Economic Condition" in raw_header:
                headers = ["Prob.", "Economic Condition", "Passive Fund X", "Aggressive Fund Y"]
            else:
                headers = re.split(r'\s{2,}|\t', raw_header)
                if len(headers) == 1:
                    headers = raw_header.split()

            rows = []
            for r_line in table_lines[1:]:
                m_row = re.match(r'^(?P<prob>\d+\.?\d*)\s+(?P<cond>.+?)\s+(?P<fx>\$\d+)\s+(?P<fy>\$\d+)$', r_line)
                if m_row:
                    rows.append([m_row.group("prob"), m_row.group("cond"), m_row.group("fx"), m_row.group("fy")])
                else:
                    parts = re.split(r'\s{2,}|\t', r_line)
                    if len(parts) < 2:
                        parts = r_line.split()
                    rows.append(parts)

            table_data = {
                "headers": headers,
                "rows": rows,
                "raw_lines": table_lines,
                "needs_review": False
            }
            return remaining_lines, table_data

        return text_lines, None

    @classmethod
    def detect_and_clean_formulas(cls, text_lines: List[str]) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        偵測題幹中的數學公式、機率密度/條件機率或分段函數
        回傳：(剩餘題幹行, 公式列表 [{raw_formula: '...', clean_formula: '...', needs_review: bool, note: '...'}])
        """
        formulas: List[Dict[str, Any]] = []
        remaining_lines: List[str] = []

        # 檢查是否包含分段函數特徵：f(x)={ 或 包含大括號、分段值、條件機率
        has_piecewise = any("f(x)={" in l.replace(" ", "") or "f(x)={" in l for l in text_lines)
        has_math_symbols = any(re.search(r'([𝑋𝑥]\s*=\s*\d+|find\s+P（|find\s+E\(X\)|σX\s*=|\b\d+𝑋!\b|\b6𝑋2\b)', l) for l in text_lines)

        if has_piecewise or has_math_symbols:
            formula_raw_lines = []
            for line in text_lines:
                s_line = line.strip()
                # 判定是否屬於公式行或分段條件行
                is_formula_component = bool(
                    "f(x)" in s_line or "{" in s_line or "}" in s_line or
                    re.search(r'([𝑋𝑥]\s*[=<>]\s*\d+|其他值|\d+𝑋!|6𝑋2|find\s+[PE]\(|σX)', s_line) or
                    re.search(r'^\s*(?:0\.\d+|0)\s+(?:其他值|[𝑋𝑥]\s*=\s*\d+|\d+\s*<\s*[𝑥x]\s*<\s*\d+)', s_line)
                )

                if is_formula_component:
                    formula_raw_lines.append(s_line)
                else:
                    remaining_lines.append(s_line)

            if formula_raw_lines:
                raw_combined = "\n".join(formula_raw_lines)
                
                # 結構化整理分段函數 (針對 Q1 與 Q2 等常見統計分段函數)
                note = "公式包含分數、上下標或分段函數排版，需要人工確認"
                formulas.append({
                    "raw_lines": formula_raw_lines,
                    "raw_text": raw_combined,
                    "needs_review": True,
                    "note": note
                })
                return remaining_lines, formulas

        return text_lines, []

    @classmethod
    def extract_options(cls, text_lines: List[str]) -> Tuple[List[str], List[str]]:
        """
        從題目文字行中提取選擇題選項。
        動態適應選項格式：
        - a) ... b) ... c) ... d)
        - (A) ... (B) ... (C) ... (D) ...
        - A. ... B. ... C. ... D. ...
        - 注意：不再將 (1) (2) 作為選擇題選項提取，避免破壞計算題子題
        回傳：(題幹剩餘文字行, 萃取出的選項列表)
        """
        full_text = "\n".join(text_lines)

        # 1. 偵測第一個選項的風格 (a)、(A)、A. 等 (排除 (1))
        first_match = re.search(r'(?:^|\s+)(?P<opt>a\)|(?:\([aA]\))|[aA]\.)\s*', full_text)
        if not first_match:
            return text_lines, []

        start_opt = first_match.group("opt").strip()

        # 根據起始標籤鎖定該題專屬的選項模式
        if start_opt == "a)":
            pattern_opt = r'(?:^|\s+)([a-d]\))\s*'
        elif start_opt in ["(A)", "(a)"]:
            pattern_opt = r'(?:^|\s+)(\([a-dA-D]\))\s*'
        elif start_opt.endswith("."):
            pattern_opt = r'(?:^|\s+)([a-dA-D]\.)\s*'
        else:
            pattern_opt = r'(?:^|\s+)([a-dA-D]\)|(?:\([a-dA-D]\))|[a-dA-D]\.)\s*'

        matches = list(re.finditer(pattern_opt, full_text))

        # 必須找到 2 個以上符合連續規格的選項標籤
        if len(matches) >= 2:
            first_opt_idx = matches[0].start()
            stem_text = full_text[:first_opt_idx].strip()
            options_str = full_text[first_opt_idx:]

            options = []
            for i in range(len(matches)):
                start = matches[i].start() - first_opt_idx
                end = (matches[i+1].start() - first_opt_idx) if (i + 1 < len(matches)) else len(options_str)
                opt_chunk = options_str[start:end].strip()
                opt_cleaned = " ".join(opt_chunk.split())
                if opt_cleaned:
                    options.append(opt_cleaned)

            stem_lines = [l for l in stem_text.splitlines() if l.strip()]
            return stem_lines, options

        return text_lines, []

    @classmethod
    def classify_question_type(cls, section_title: str, stem: str, options: List[str], sub_questions: List[Any]) -> Tuple[str, str]:
        """
        題型保守初步分類：
        - 選擇題：有 a/b/c/d 選項，或所屬大題明確標示「選擇題」且提取出選項
        - 計算題：大題標示「計算題」，或題目有子題 (1)(2) 且無選擇題選項
        - 是非題：大題標示「是非題」，或題幹包含「(是/否)」、「(True/False)」
        - 填充題：大題標示「填充題」，或題幹包含顯著挖空底線（如「________」、「﹍﹍」）
        - 問答題：大題標示「問答題/簡答題」，或題幹要求解釋說明
        - 其他／待確認：無法確切判定時保守標記
        """
        sec = section_title.strip()
        stem_lower = stem.lower()

        # 若所屬大題為「計算題」
        if "計算題" in sec:
            return "計算題", "高信心 (依所屬計算題大題判定)"

        # 選擇題判定 (依大題或選項)
        if options and len(options) >= 2:
            return "選擇題", "高信心"
        if "選擇題" in sec:
            if options:
                return "選擇題", "高信心"
            else:
                return "選擇題", "待確認 (選擇題大題但未抓到完整選項)"

        # 是非題判定
        if "是非題" in sec or re.search(r'\([ooxx對錯是否]\)|\btrue\s*or\s*false\b', stem_lower):
            return "是非題", "高信心"

        # 填充題判定
        if "填充題" in sec or "________" in stem or "﹍﹍" in stem or re.search(r'is\s+_{3,}', stem):
            return "填充題", "高信心"

        # 計算題判定 (獨立小題若未在大題下)
        if sub_questions or any(w in stem_lower for w in ["compute", "calculate", "find the probability", "find e(x)", "find p(", "求下列"]):
            if not options:
                return "計算題", "高信心"
            else:
                return "選擇題", "高信心 (含計算之選擇題)"

        # 問答題判定
        if any(w in sec for w in ["問答題", "簡答題"]) or any(w in stem_lower for w in ["explain", "describe", "試說明", "請解釋", "為什麼"]):
            return "問答題", "高信心"

        return "其他／待確認", "待確認 (需人工確認題型)"

    @classmethod
    def split_exam_text(cls, full_parsed_text: str) -> List[Dict[str, Any]]:
        """
        精準切割整份考卷為單題物件，並執行結構分離：
        1. 識別大題標題：一、選擇題... 或 二、計算題...
        2. 識別小題號：行首的「1.」～「99.」，支援配分標籤如「1. (8%)」
        3. 依題型執行結構提取：
           - 選擇題：extract_options
           - 計算題：extract_table, extract_subquestions, detect_and_clean_formulas
        """
        questions: List[Dict[str, Any]] = []

        pattern_sec = re.compile(r'^[一二三四五六七八九十]+[、.][^\n]+')
        # 判斷行首題號正則：
        # 行首可有 0~4 個空白，緊接 1~99 的整數（非 0 開頭，避免 0.065），接點號，後接空白或 (數字%)
        pattern_q = re.compile(r'^\s*(?P<num>[1-9]\d{0,1})\s*\.\s*(?P<score>\(\d+[%分]\))?\s*')

        current_section = "未分類大題"
        current_q_num = None
        current_score = ""
        current_lines: List[str] = []
        current_page = 1
        current_raw_block: List[str] = []

        def save_current_question():
            nonlocal current_q_num, current_score, current_lines, current_raw_block, current_page
            if not current_q_num or not current_lines:
                return

            raw_str = "\n".join(current_raw_block)
            is_calc_section = "計算題" in current_section

            options: List[str] = []
            sub_questions: List[Dict[str, str]] = []
            tables: List[Dict[str, Any]] = []
            formulas: List[Dict[str, Any]] = []

            working_lines = list(current_lines)

            if is_calc_section:
                # 1. 計算題先偵測與提取表格
                working_lines, table_obj = cls.extract_table(working_lines)
                if table_obj:
                    tables.append(table_obj)

                # 2. 提取子題 (1)、(2)
                working_lines, sub_questions = cls.extract_subquestions(working_lines)

                # 3. 偵測數學公式與分段函數
                working_lines, formulas = cls.detect_and_clean_formulas(working_lines)

                # 計算題不應有選擇題選項
                options = []
            else:
                # 選擇題大題：提取 a) b) c) d) 選項
                working_lines, options = cls.extract_options(working_lines)

            stem = "\n".join([l for l in working_lines if l.strip()]).strip()
            
            # 若配分在題幹首行（例如 "(6%)The data..."）
            if not current_score and stem.startswith("("):
                m_lead_score = re.match(r'^\((?:\d+[%分]|共?\d+分)\)', stem)
                if m_lead_score:
                    current_score = m_lead_score.group(0)
                    stem = stem[m_lead_score.end():].strip()

            # 題型分類與題目切割信心
            q_type, split_confidence = cls.classify_question_type(current_section, stem, options, sub_questions)

            # 內容審核狀態 (公式、表格、子題等內部排版確認)
            formula_needs_review = any(f.get("needs_review") for f in formulas)
            table_needs_review = any(t.get("needs_review") for t in tables)

            # 明確分離「題目切割信心」與「內容確認狀態」
            content_status_items = []
            if formula_needs_review:
                content_status_items.append("公式待人工確認")
            if table_needs_review:
                content_status_items.append("表格待人工確認")
            if "待確認" in split_confidence or q_type == "其他／待確認":
                content_status_items.append("題型待確認")

            content_status = "、".join(content_status_items) if content_status_items else "內容完整"

            # 大題簡稱
            sec_name = current_section.split('(')[0].split('（')[0].strip()
            display_num = f"{sec_name} - 第 {current_q_num} 題" if current_section != "未分類大題" else f"第 {current_q_num} 題"
            if current_score:
                display_num += f" {current_score}"

            q_obj = {
                "id": f"q_{len(questions) + 1}",
                "index": len(questions) + 1,
                "section": current_section,
                "number": current_q_num,
                "display_number": display_num,
                "score": current_score,
                "stem": stem,
                "options": options,
                "sub_questions": sub_questions,
                "tables": tables,
                "formulas": formulas,
                "has_formula": len(formulas) > 0,
                "formula_needs_review": formula_needs_review,
                "has_table": len(tables) > 0,
                "table_needs_review": table_needs_review,
                "question_type": q_type,
                "split_confidence": split_confidence,       # 題目切割信心 (如：高信心)
                "confidence": split_confidence,             # 向下相容
                "content_status": content_status,           # 內容確認狀態 (如：公式待人工確認、內容完整)
                "page": current_page,
                "raw_text": raw_str
            }
            questions.append(q_obj)

            # 重設狀態
            current_q_num = None
            current_score = ""
            current_lines = []
            current_raw_block = []

        # 逐頁處理
        page_chunks = full_parsed_text.split("--- [第 ")
        for page_chunk in page_chunks:
            if not page_chunk.strip():
                continue

            # 提取頁碼
            try:
                page_header = page_chunk.split(" 頁 /")[0]
                page_idx = int(page_header.strip())
            except Exception:
                page_idx = current_page

            # 僅處理考題內容區
            if "【考題內容】" in page_chunk:
                content_part = page_chunk.split("【考題內容】")[1].split("【頁尾註記】")[0]
            else:
                content_part = page_chunk

            lines = content_part.splitlines()

            for line in lines:
                s_line = line.strip()
                if not s_line:
                    if current_lines:
                        current_lines.append("")
                        current_raw_block.append("")
                    continue

                # 1. 檢查是否為大題標題
                if pattern_sec.match(s_line):
                    save_current_question()
                    current_section = s_line
                    current_page = page_idx
                    current_lines = []
                    current_raw_block = []
                    continue

                # 2. 檢查是否為題號
                m_q = pattern_q.match(line)
                if m_q:
                    # 檢查在大題標題之後、第 1 題之前累積的懸空公式碎片（如 6𝑋2, 𝑋= 1,2,3,4）
                    pending_prefix_lines = []
                    if current_q_num is None and current_lines:
                        pending_prefix_lines = [l for l in current_lines if l.strip()]

                    save_current_question()
                    current_q_num = m_q.group("num")
                    current_score = m_q.group("score") or ""
                    current_page = page_idx

                    rest_of_line = line[m_q.end():].strip()
                    current_raw_block = pending_prefix_lines + [line]
                    current_lines = pending_prefix_lines + ([rest_of_line] if rest_of_line else [])
                    continue

                # 3. 累積題幹、公式、表格或選項行（若在大題內但尚未遇到第一題題號，先累積為懸空前綴行）
                if current_q_num is not None:
                    current_lines.append(s_line)
                    current_raw_block.append(line)
                elif current_section != "未分類大題":
                    current_lines.append(s_line)
                    current_raw_block.append(line)

        # 儲存最後一題
        save_current_question()
        return questions

    @classmethod
    def identify_and_save_exam_questions(cls, exam_id: str, parsed_text: str) -> Dict[str, Any]:
        """
        對指定考卷執行切割辨識並儲存結果。若該考卷已有紀錄，則直接更新覆寫，不產生重複資料。
        """
        if not parsed_text or not parsed_text.strip():
            return {
                "success": False,
                "message": "考卷內容為空，請先確認文字辨識是否正常！",
                "questions": [],
                "stats": {}
            }

        questions = cls.split_exam_text(parsed_text)

        if not questions:
            return {
                "success": False,
                "message": "未能辨識出任何題目，請確認考卷文字中是否包含常規題號！",
                "questions": [],
                "stats": {}
            }

        # 統計資訊
        type_counts: Dict[str, int] = {}
        needs_review_count = 0

        for q in questions:
            t = q["question_type"]
            type_counts[t] = type_counts.get(t, 0) + 1
            if q.get("content_status") != "內容完整":
                needs_review_count += 1

        stats = {
            "total_questions": len(questions),
            "type_counts": type_counts,
            "needs_review_count": needs_review_count
        }

        # 持久化儲存 (以 exam_id 為 key，避免重複)
        all_records = cls._load_all()
        all_records[exam_id] = questions
        cls._save_all(all_records)

        return {
            "success": True,
            "message": f"成功辨識並切割出 {len(questions)} 道題目！",
            "questions": questions,
            "stats": stats
        }

