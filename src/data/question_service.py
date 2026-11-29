# src/data/question_service.py
"""
考題辨識與切割服務層 (Question Splitting & Classification Service)。
負責：
1. 題號辨識：
   - 支援「一、二、」、「1. 2.」、「(1) (2)」、「第 X 題」等
   - 避免將題幹內的小數 (如 0.065, 0.4)、百分比或內文數字誤判為題號
2. 題目與選項解析：
   - 支援同一行或多行的 a) b) c) d)、(A) (B) (C) (D)、A. B. C. D. 等
   - 精準提取題幹與選項列表
3. 題型初步分類：
   - 選擇題、是非題、填充題、計算題、問答題、其他／待確認
   - 若為大題題組（如「二、計算題」所屬的小題），即使內文出現 (1) (2) 或字母，仍精準識別其計算本質
4. 保留題目原始文字、所在頁碼、信心度與待確認標記
5. 持久化切割儲存至 JSON，避免重新辨識時資料重複
"""
import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from src.config import BASE_DIR

QUESTIONS_STORAGE_FILE = os.path.join(BASE_DIR, "data", "uploads", "exam_questions.json")

class QuestionService:
    """提供考題切割、分類與儲存查詢服務"""

    @classmethod
    def _ensure_storage(cls):
        """確保儲存檔案存在"""
        os.makedirs(os.path.dirname(QUESTIONS_STORAGE_FILE), exist_ok=True)
        if not os.path.exists(QUESTIONS_STORAGE_FILE):
            try:
                with open(QUESTIONS_STORAGE_FILE, "w", encoding="utf-8") as f:
                    json.dump({}, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[QuestionService] 初始化題目儲存檔失敗: {e}")

    @classmethod
    def _load_all(cls) -> Dict[str, List[Dict[str, Any]]]:
        """讀取所有已切割的考卷題目資料，格式：{exam_id: [question_dict, ...]}"""
        cls._ensure_storage()
        try:
            with open(QUESTIONS_STORAGE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[QuestionService] 讀取題目失敗: {e}")
            return {}

    @classmethod
    def _save_all(cls, data: Dict[str, List[Dict[str, Any]]]):
        """寫入儲存所有考卷的題目資料"""
        cls._ensure_storage()
        try:
            with open(QUESTIONS_STORAGE_FILE, "w", encoding="utf-8") as f:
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

    # ---------------- 題目切割與選項解析核心演算法 ----------------

    @classmethod
    def extract_options(cls, text_lines: List[str]) -> Tuple[List[str], List[str]]:
        """
        從題目文字行中提取選項。
        動態適應選項格式：
        - a) ... b) ... c) ... d)
        - (A) ... (B) ... (C) ... (D) ...
        - A. ... B. ... C. ... D. ...
        - 自動防禦題目公式內部的字母（如 P(A and B) 不會誤判為選項 B）
        回傳：(題幹剩餘文字行, 萃取出的選項列表)
        """
        full_text = "\n".join(text_lines)

        # 1. 偵測第一個選項的風格 (a)、(A)、A.、(1) 等
        first_match = re.search(r'(?:^|\s+)(?P<opt>a\)|(?:\([aA]\))|[aA]\.|\(1\))\s*', full_text)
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
        elif start_opt == "(1)":
            pattern_opt = r'(?:^|\s+)(\([1-4]\))\s*'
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
    def classify_question_type(cls, section_title: str, stem: str, options: List[str]) -> Tuple[str, str]:
        """
        題型保守初步分類：
        - 選擇題：有 a/b/c/d 選項，或所屬大題明確標示「選擇題」且提取出選項
        - 是非題：大題標示「是非題」，或題幹包含「(是/否)」、「(True/False)」
        - 填充題：大題標示「填充題」，或題幹包含顯著挖空底線（如「________」、「﹍﹍」）
        - 計算題：大題標示「計算題」，或題目要求計算/求值且無選擇題選項
        - 問答題：大題標示「問答題/簡答題」，或題幹要求解釋說明（Explain, Describe, 試說明）
        - 其他／待確認：無法確切判定時保守標記，絕不隨意猜測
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
        if any(w in stem_lower for w in ["compute", "calculate", "find the probability", "find e(x)", "find p(", "求下列"]):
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
        精準切割整份考卷為單題物件：
        1. 識別大題標題：一、選擇題... 或 二、計算題...
        2. 識別小題號：行首的「1.」～「99.」，支援配分標籤如「1. (8%)」
        3. 嚴格防禦題幹內數字誤判：
           - 排除小數（如 0.065, 0.4, 0.3）
           - 小題號必須嚴格從 1 開始，或大於 0
           - 小題號前面最多允許少量前導空白，且後面緊跟點號與空白或配分
        """
        questions: List[Dict[str, Any]] = []

        # 大題正則：一、選擇題... / 二、計算題...
        pattern_sec = re.compile(r'^[一二三四五六七八九十]+[、.][^\n]+')

        # 小題號正則：
        # 行首可有 0~4 個空白，緊接 1~99 的整數（非 0 開頭，避免 0.065），接點號，後接空白或 (數字%)
        pattern_q = re.compile(r'^\s*(?P<num>[1-9]\d{0,1})\s*\.\s*(?P<score>\(\d+[%分]\))?(?:\s+|$)')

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
            
            # 分離選項
            stem_lines, options = cls.extract_options(current_lines)
            stem = "\n".join(stem_lines).strip()
            
            # 題型分類
            q_type, confidence = cls.classify_question_type(current_section, stem, options)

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
                "question_type": q_type,
                "confidence": confidence,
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
                    continue

                # 2. 檢查是否為題號
                m_q = pattern_q.match(line)
                if m_q:
                    # 額外防禦：如果這行是接續在選項後面的小數（例如 0.065），pattern_q 的 [1-9] 已自動排除
                    save_current_question()
                    current_q_num = m_q.group("num")
                    current_score = m_q.group("score") or ""
                    current_page = page_idx

                    # 擷取題號之後的內容
                    rest_of_line = line[m_q.end():].strip()
                    current_raw_block = [line]
                    current_lines = [rest_of_line] if rest_of_line else []
                    continue

                # 3. 累積題幹或選項行
                if current_q_num is not None:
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
            if "待確認" in q["confidence"] or t == "其他／待確認":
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
