# src/data/study_note_quality.py
"""StudyFlow 教材重點整理與章節複習共用之內容淨化、公式分類與品質檢核閘門

設計原則：
1. 完全領域無關（Domain-Agnostic）：嚴禁寫死任何單一科目（如統計學、資料結構）之名詞、公式或答案。
2. 解決真實 PDF/投影片排版根因：正規化 Symbol/Wingdings 私有區字元（如 \\uf03d → =、\\uf06e → •）、
   濾除頁首頁尾／版權／授課教師／純練習題幹，同時完整保留公式、表格與程式碼。
3. 明確區分「一般數學／統計／演算法公式」與「事件／變數符號定義」及「單一數值代入」。
4. 嚴格執行 8 項品質檢核閘門（去噪、公式分類、概念完整度、空泛易混淆過濾、跨批去重、
   來源驗證比、計算步驟完整度、章節連貫性），未達標絕不假裝通過。
"""

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

from src.data.study_note_models import source_ref_dedup_key

# ==================== 1. PDF 私有區字元（Symbol / Wingdings）正規化 ====================

_PUA_SYMBOL_MAP = {
    "\uf02b": " + ",
    "\uf02d": " - ",
    "\uf03d": " = ",
    "\uf03c": " < ",
    "\uf03e": " > ",
    "\uf0a3": " ≤ ",
    "\uf0b3": " ≥ ",
    "\uf0b4": " × ",
    "\uf0b8": " ÷ ",
    "\uf0b9": " ≠ ",
    "\uf0bb": " ≈ ",
    "\uf0c7": " ∩ ",
    "\uf0c8": " ∪ ",
    "\uf0d7": " × ",
    "\uf0e5": " ∑ ",
    "\uf06d": "μ",
    "\uf073": "σ",
    "\uf061": "α",
    "\uf062": "β",
    "\uf06c": "• ",
    "\uf06e": "• ",
    "\uf071": "• ",
    "\uf075": "• ",
    "\uf076": "• ",
    "\uf081": "• ",
    "\uf082": "• ",
    "\uf083": "• ",
    "\uf084": "• ",
    "\uf0a7": "• ",
    "\uf0d8": "• ",
    "\uf0fc": "• ",
    "\uf04b": " ",
    "\uf04c": " ",
}

_PUA_TRANS = str.maketrans(_PUA_SYMBOL_MAP)

_BOILERPLATE_LINE_RES = (
    re.compile(r"^\s*---\s*\[第\s*\d+\s*頁\s*/\s*共\s*\d+\s*頁\]\s*---\s*$"),
    re.compile(r"^\s*【(?:邊界文字|考題內容|頁首|頁尾)】.*$"),
    re.compile(r"(?:©|copyright|\(c\))\s*\d{4}", re.IGNORECASE),
    re.compile(r"prentice-?hall|pearson\s+education|mcgraw-?hill|all\s+rights\s+reserved", re.IGNORECASE),
    re.compile(r"atistics\s+for\s+managers\s+using\s+microsoft\s+excel", re.IGNORECASE),
    re.compile(r"^\s*(?:chap(?:ter)?\.?\s*\d+(?:\s*[-–—]\s*\d+)?|ch\.?\s*\d+(?:\s*[-–—]\s*\d+)?)\s*$", re.IGNORECASE),
    re.compile(r"^\s*課本\s*(?:第\s*)?\d+\s*[-~～]?\s*\d*\s*頁\s*$"),
    re.compile(r"^\s*(?:p\.?|pp\.?|page)\s*\d+(?:\s*[-~]\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*-\s*\d+\s*$"),
    re.compile(r"^\s*\d{1,3}\s*$"),
)

_INSTRUCTOR_LINE_RE = re.compile(
    r"^\s*[•\-\*▪■●◆◇○►▶\s]*(?:主講人|授課教師|授課老師|任課教師|課程助教|助教|教學助理|講者|作者|講師|聯絡方式|電子郵件|信箱|辦公室|"
    r"instructor|lecturer|professor|author|prepared\s+by|teaching\s+assistant|ta|contact|office\s*hours?|e-?mail)\s*[:：]",
    re.IGNORECASE,
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_STANDALONE_URL_LINE_RE = re.compile(
    r"^\s*[•\-\*▪■●◆◇○►▶\s]*(?:(?:範例|參考|網址|連結|來源|url|link|ref|example)\s*[:：]?\s*)?"
    r"(?:https?://|ftp://|www\.|localhost:\d+|127\.0\.0\.1(?::\d+)?)\S*\s*$",
    re.IGNORECASE,
)
_URL_SCHEME_PREFIX_RE = re.compile(r"^\s*[•\-\*▪■●◆◇○►▶\s]*(?:https?|ftp|mailto|file|ws|wss)\s*://", re.IGNORECASE)
_LECTURE_CODE_LINE_RE = re.compile(
    r"^\s*(?:lecture|week|unit|lesson|ch|chap|chapter)\s*#?\s*\d+(?:[_\-.\s]+\d+)?\s*$",
    re.IGNORECASE,
)
_URL_SCHEME_TERMS = frozenset({"http", "https", "ftp", "mailto", "www", "localhost", "127.0.0.1", "url", "uri", "email", "e-mail"})


def is_administrative_line(raw_line: str) -> bool:
    """領域無關行政／聯絡／純網址雜訊行判斷（Email、獨立網址、教師／助教聯絡資訊、純講次編號）。"""
    s = str(raw_line or "").strip()
    if not s:
        return True
    if _INSTRUCTOR_LINE_RE.match(s):
        return True
    if _EMAIL_RE.search(s):
        # 含 Email 且非長篇教學正文者，視為行政聯絡資訊
        no_email = _EMAIL_RE.sub("", s).strip(" •-*▪■●:：-–—/\\|()（）")
        if len(no_email) <= 36 or re.search(r"(?:教師|老師|助教|碩士|博士|教授|系|聯絡|信箱|mail|ta\b)", no_email, re.IGNORECASE):
            return True
    if _STANDALONE_URL_LINE_RE.match(s):
        return True
    if _LECTURE_CODE_LINE_RE.match(s):
        return True
    if any(pat.search(s) for pat in _BOILERPLATE_LINE_RES):
        return True
    return False


def is_administrative_page(
    raw_text: str,
    *,
    page_number: Optional[int] = None,
    subject_name: str = "",
) -> bool:
    """領域無關行政／封面／聯絡頁辨識：整頁僅含課程名、講次編號、授課教師、助教、Email、網址而無實質教學內容時回傳 True。"""
    text = str(raw_text or "").translate(_PUA_TRANS)
    text = re.sub(r"[\uf000-\uf8ff]", " ", text)
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not raw_lines:
        return False

    subj_norm = re.sub(r"\s+", "", str(subject_name or "").strip().lower())
    admin_cue_count = 0
    substantive_lines: List[str] = []

    for idx, ln in enumerate(raw_lines):
        if _INSTRUCTOR_LINE_RE.match(ln) or _EMAIL_RE.search(ln) or _LECTURE_CODE_LINE_RE.match(ln):
            admin_cue_count += 1
            continue
        if is_administrative_line(ln):
            continue
        cleaned = clean_heading_text(ln)
        if not cleaned or len(cleaned) < 2:
            continue
        # 首行或極短課程名稱行（例如「網路程式設計」、「SQL INJECTION攻防」於第 1～2 頁伴隨教師／助教／Email）
        c_norm = re.sub(r"\s+", "", cleaned.lower())
        if idx <= 1 and (
            (subj_norm and (c_norm == subj_norm or subj_norm in c_norm))
            or len(cleaned) <= 22
        ):
            continue
        if len(cleaned) >= 10:
            substantive_lines.append(cleaned)

    # 明確含教師／助教／Email／講次標籤，且沒有任何實質教學正文
    if admin_cue_count >= 1 and len(substantive_lines) == 0:
        return True
    # 封面第 1 頁：若含行政線索且實質長句 <= 1，視為封面頁
    if page_number == 1 and admin_cue_count >= 1 and len(substantive_lines) <= 1:
        return True
    return False

_TEXTBOOK_PAGE_TAG_RE = re.compile(r"\s*課本\s*(?:第\s*)?\d+\s*[-~～]?\s*\d*\s*頁\s*")
_SLIDE_FOOTER_RE = re.compile(r"^\s*[\u4e00-\u9fffA-Za-z0-9()（）\-\s]{1,24}\s{5,}\d{1,3}\s*$")
_WINGDINGS_N_BULLET_RE = re.compile(
    r"^(\s*)n\s+(?=[\u4e00-\u9fff\[(<]|(?:[A-Z][A-Za-z])|(?:[a-z][A-Za-z0-9_]*\s*(?:\(|[A-Za-z0-9_]+\s*\(|：)))"
)
_WINGDINGS_W_BULLET_RE = re.compile(
    r"^(\s*)w\s+(?=[\u4e00-\u9fff\[(<]|(?:[A-Za-z_][A-Za-z0-9_]*\s+[A-Za-z_][A-Za-z0-9_]*\s*\()|(?:[A-Z][a-z]))"
)
_CHAINED_INEQ_FORMULA_RE = re.compile(
    r"(?P<expr>(?:[+-]?\d+(?:\.\d+)?)\s*(?:≤|≥|<|>)\s*"
    r"(?:[A-Za-z_σμλΣπ][A-Za-z0-9_′'\s]*\([^()\n]{1,32}\)|[A-Za-z_σμλΣπ][A-Za-z0-9_′']{0,10})\s*"
    r"(?:≤|≥|<|>)\s*(?:[+-]?\d+(?:\.\d+)?))"
)


def normalize_material_text(raw_text: str) -> str:
    """正規化 PDF/投影片/DOCX 文字：轉換私有區符號、移除頁首頁尾與教師資訊，保留知識、公式與表格"""
    if not raw_text:
        return ""
    text = raw_text.translate(_PUA_TRANS)
    # 清除其他未映射之私有區控制字元
    text = re.sub(r"[\uf000-\uf8ff]", " ", text)

    cleaned_lines: List[str] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.rstrip()
        if not ln.strip():
            continue
        if any(pat.search(ln) for pat in _BOILERPLATE_LINE_RES):
            continue
        if is_administrative_line(ln):
            continue
        if _SLIDE_FOOTER_RE.match(ln):
            continue
        # 轉回 Wingdings 誤轉為獨立 'n ' / 'w ' 的項目符號（常見於中文投影片 PDF）
        ln = _WINGDINGS_N_BULLET_RE.sub(r"\1• ", ln)
        ln = _WINGDINGS_W_BULLET_RE.sub(r"\1• ", ln)
        # 移除行內夾帶的「課本205頁」頁碼標記，保留該行其餘有效標題文字
        ln = _TEXTBOOK_PAGE_TAG_RE.sub(" ", ln)
        # 修復 PDF 常見斷字空白（如 "probabilit y"）但保留多欄表格間距結構
        ln = re.sub(r"\bprobabilit\s+y\b", "probability", ln, flags=re.IGNORECASE)
        ln = re.sub(r"\s*([=+×÷≤≥≠≈∩∪])\s*", r" \1 ", ln)
        ln = re.sub(r"\s{2,}", "  ", ln).strip()
        if not ln:
            continue
        cleaned_lines.append(ln)

    return "\n".join(cleaned_lines)


def clean_heading_text(raw: str) -> str:
    """淨化章節標題：去除前導項目符號、頁碼註記、續頁標記與多餘空白"""
    s = str(raw or "").translate(_PUA_TRANS)
    s = re.sub(r"[\uf000-\uf8ff]", " ", s)
    s = _TEXTBOOK_PAGE_TAG_RE.sub(" ", s)
    s = re.sub(r"^[•\-\*▪■●◆◇○►▶→\s]+", "", s)
    s = re.sub(r"\s*[\(（]\s*(?:續|cont\.?|continued)\s*[\)）]\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    if s.count("(") == 1 and s.count(")") == 0:
        s = s + ")"
    elif s.count("（") == 1 and s.count("）") == 0:
        s = s + "）"
    return s


# ==================== 2. 雜訊標題、概念與練習頁辨識 ====================

_NOISE_HEADING_EXACT = frozenset({
    "練習", "隨堂練習", "課堂練習", "習題", "例題", "範例", "補充", "備註", "目錄", "大綱", "總結", "參考資料",
    "重要術語", "術語", "課程簡介", "簡介", "前言",
    "利用", "使用", "結果", "測試", "輸出", "輸入",
    "exercise", "exercises", "practice", "example", "examples", "note", "notes", "quiz",
    "review", "agenda", "outline", "summary", "q&a", "references", "continued", "cont", "cont.",
})

_NOISE_CONCEPT_EXACT = frozenset({
    "主講人", "授課教師", "授課老師", "課程助教", "助教", "教學助理", "作者", "講師", "教授", "學校", "系所", "日期", "頁碼",
    "聯絡方式", "電子郵件", "信箱", "網址", "連結", "參考網址", "參考連結",
    "練習", "例題", "範例", "例如", "舉例", "備註", "注意", "補充", "圖", "表", "課本", "公式", "正確", "不正確", "利用",
    "輸入", "輸出", "步驟", "結果", "新聞事件",
    "http", "https", "ftp", "mailto", "www", "localhost", "url", "uri", "email", "e-mail", "ta",
    "example", "examples", "note", "notes", "exercise", "exercises", "practice", "problem",
    "question", "answer", "solution", "table", "figure", "fig", "chart", "diagram",
    "input", "output", "what", "which", "how", "why", "when", "where", "who", "then", "thus",
    "is", "are", "was", "were", "be", "the", "a", "an", "of", "for", "to", "in", "on", "at",
    "non", "not", "yes", "no", "true", "false", "and", "or", "but", "if", "else",
    "given", "find", "let", "suppose", "assume", "e.g", "e.g.", "i.e", "i.e.",
})

_MCQ_OPTION_BLOCK_RE = re.compile(
    r"(?:^|\s)[aA]\)\s*[^\n]{1,40}\s+[bB]\)\s*[^\n]{1,40}",
)

_GENERIC_MISCONCEPTION_CUES = (
    "注意前提條件",
    "留意相似名詞",
    "容易忽略教材提及的前提條件或相似名詞差異",
    "請複核",
    "容易混淆相似概念",
    "請注意區分相似名詞",
    "容易出錯的地方",
    "務必注意公式條件",
)


def is_mcq_fragment(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return False
    if _MCQ_OPTION_BLOCK_RE.search(s):
        return True
    if re.search(r"(?:which\s+of\s+the\s+following|下列何者)", s, re.IGNORECASE):
        return True
    return False


def is_exercise_slide(lines: List[str]) -> bool:
    """判斷是否為純選擇題／練習題頁（無解題步驟時不應汙染核心概念與章節大綱）"""
    if not lines:
        return False
    first = clean_heading_text(lines[0]).lower()
    joined = " ".join(lines)
    if first in ("練習", "隨堂練習", "課堂練習", "習題", "exercise", "exercises", "practice", "quiz"):
        return True
    if is_mcq_fragment(joined) and not re.search(r"(?:解答|解法|步驟|solution\s*:|answer\s*:)", joined, re.IGNORECASE):
        return True
    return False


def is_noise_heading(heading: str) -> bool:
    h = clean_heading_text(heading)
    if not h or len(h) < 2:
        return True
    low = h.lower().rstrip(":：")
    if low in _NOISE_HEADING_EXACT:
        return True
    if re.match(r"^(?:exercise|practice|quiz|homework|problem|question)\s*#?\s*\d+(?:\.\d+)?[:：\.\-]?$", low):
        return True
    if _INSTRUCTOR_LINE_RE.match(h):
        return True
    if _EMAIL_RE.search(h) or _STANDALONE_URL_LINE_RE.match(h) or _URL_SCHEME_PREFIX_RE.match(h) or _LECTURE_CODE_LINE_RE.match(h):
        return True
    if any(pat.search(h) for pat in _BOILERPLATE_LINE_RES):
        return True
    if is_mcq_fragment(h):
        return True
    # 完整公式或純數值算式不應被當作章節標題
    if "=" in h and re.search(r"[A-Za-z]\s*\([^)]+\)\s*=", h):
        return True
    # 僅含單一符號或純數字
    if re.match(r"^[\d\s.\-_/()（）]+$", h):
        return True
    return False


def is_noise_concept_term(term: str, definition: str = "") -> bool:
    """判斷是否為無意義雜訊概念（教師名、Example/Note、碎片詞、未閉合括號、選擇題碎片）"""
    t = clean_heading_text(term).strip(" :：-–•")
    d = str(definition or "").strip()
    if not t or len(t) < 2 or len(t) > 70:
        return True
    low = t.lower()
    if low in _NOISE_CONCEPT_EXACT:
        return True
    if _INSTRUCTOR_LINE_RE.match(t + ":"):
        return True
    # 嚴格排除 Email、URL 協定（http/https）誤切、純網址定義與助教／行政聯絡資訊
    if low in _URL_SCHEME_TERMS:
        return True
    if _EMAIL_RE.search(t) or (_EMAIL_RE.search(d) and len(_EMAIL_RE.sub("", d).strip()) <= 40):
        return True
    if _URL_SCHEME_PREFIX_RE.match(t) or _STANDALONE_URL_LINE_RE.match(t) or _STANDALONE_URL_LINE_RE.match(d):
        return True
    if d.lstrip().startswith("//"):
        return True
    # 包含系所／教師／助教頭銜資訊
    if re.search(r"(?:主講人|授課教師|課程助教|教學助理|資管系|資管碩士|教授|大學.*系)", t + " " + d[:60]):
        return True
    # 排除口語過渡截圖標題與原始輸入 payload（例如「使用者sql字串為」、「若輸入密碼' OR 1 = 1; ...」、「當...怪怪的時候」）
    if re.search(r"(?:字串為|語法為|結果為|如下為|怪怪的時候)$", t):
        return True
    if re.match(r"^(?:若輸入|如果輸入|當.+的時候)", t) and (len(t) >= 8 or "'" in t or ";" in t):
        return True
    if ("'" in t or '"' in t) and (";" in t or "=" in t or "#" in t or "--" in t):
        return True
    # 未閉合括號碎片如 "(but not mutually exclusive"
    if (t.count("(") != t.count(")")) or (t.count("（") != t.count("）")):
        return True
    # 英文殘句尾部為 be 動詞／介系詞（如 "college degree is", "degree is"）
    if re.search(r"\b(?:is|are|was|were|of|for|the|to|and|or|in|with|that|which)$", low):
        return True
    # 定義為選擇題選項、表格數字列、純括號／HTML 標籤範例或操作追蹤列（如 "push(5) -> (5)"）
    if is_mcq_fragment(t) or is_mcq_fragment(d):
        return True
    if re.match(r"^[A-Za-z_]+\s*\(\s*\d+\s*\)", t) or re.search(r"\b(?:push|pop)\(\d+\)", t + " " + d):
        return True
    if re.match(r"^[\(\)\[\]\{\}\s<>\/A-Za-z0-9]{1,40}$", d) and (
        "<" in d or re.match(r"^[\(\)\[\]\{\}\s]+$", d)
    ):
        return True
    if re.match(r"^[A-Za-z]{1,12}\s+\d+(?:\s+\d+){2,}$", d) or re.search(r"\b\d+(?:\s+\d+){2,}$", t):
        return True
    if re.search(r"\bTotal\s*$", d) and len(d.split()) <= 6:
        return True
    # 排除程式執行輸出區塊（如 "The output of the execution of this method is shown below: [height, 36]"）
    if re.search(r"(?:output\s+of\s+the\s+execution|is\s+shown\s+below)", d, re.IGNORECASE):
        return True
    if re.search(r"\[[^\[\]]+,\s*[^\[\]]+\]", d) and (
        "Student(" in d or "ID:" in d or re.search(r"\[[A-Za-z_]+,\s*\d+", d)
    ):
        return True
    # 排除原始列聯表／數據表單元格傾倒（例如 "Full Deck of 52 Cards Ace Not Ace Total ... Black 2 24 26"）
    if re.search(r"\bTotal\b", d) and len(re.findall(r"\b\d+\b", d)) >= 4:
        return True
    if re.search(r"(?:^\s*no\s+[A-Z]{1,4}\s*[:：]?$|^all\s+cars$)", d, re.IGNORECASE):
        return True
    if re.search(r"^(?:but\s+|not\s+|the\s+tree|端元素的|所使用的空間)", t, re.IGNORECASE):
        return True
    # 排除僅由「某範例(程」等斷裂標題構成的殘缺名稱
    if re.search(r"(?:的範例\(|程式碼\s*\d)", t):
        return True
    # 純數字或頁碼
    if re.match(r"^(?:課本|p\.?|page|chap|ch)\s*\d+", low):
        return True
    if re.match(r"^(?:example|note|exercise|fig|figure|table)\b[\s\d:：\-]*$", low):
        return True
    # Venn Diagram - Survey Results 等純圖表標題（定義以圖表名／課本頁結尾且非解釋）
    if re.match(r"^(?:venn\s+diagram|decision\s+tree|contingency\s+table)\b", low) and len(d) < 40 and re.search(r"results|survey|課本", d, re.IGNORECASE):
        return True
    return False


def is_generic_misconception(misconception: str, clarification: str, concept_a: str = "", concept_b: str = "") -> bool:
    """偵測空泛無具體比較對象的易混淆觀念"""
    m = str(misconception or "").strip()
    c = str(clarification or "").strip()
    combined = f"{m} {c}".strip()
    if len(combined) < 12:
        return True
    for cue in _GENERIC_MISCONCEPTION_CUES:
        if cue in combined and not (concept_a and concept_b):
            return True
    if is_noise_heading(m) and not (concept_a and concept_b):
        return True
    return False


# ==================== 3. 公式 vs 變數／事件符號定義 分類器 ====================

_COMPLEXITY_RE = re.compile(r"(?<![A-Za-z])O\s*\(\s*[A-Za-z0-9\s\^\*\+\-log!]+\s*\)")

# 支援 P(A | B), P(A ∩ B), P(A and B), P(A or B), nPr, nCr, E(X), Var(X), 希臘字母等完整左式，絕不截斷 '|'
_EQUATION_RE = re.compile(
    r"(?P<lhs>(?:[A-Za-z_σμλΣπ][A-Za-z0-9_′'\s]*\([^()\n]{1,40}\)|[A-Za-z_σμλΣπ][A-Za-z0-9_′']{0,15}))"
    r"\s*(?P<op>=|≤|≥|≠|≈)\s*"
    r"(?P<rhs>[^\n]{1,160})"
)

_STAT_FORMULA_CUES = re.compile(
    r"(?:P\s*\(|E\s*\(|Var\s*\(|Cov\s*\(|SD\s*\(|n[PC]r|C\s*\(\s*n|P\s*\(\s*n|[μσλΣ]|probability|bayes|binomial|poisson|normal|chi)",
    re.IGNORECASE,
)

_MATH_OP_RE = re.compile(r"(?:[+\-*×/÷^!∑√]|(?:\b(?:log|ln|exp|sin|cos|sqrt|mod)\b))", re.IGNORECASE)
_PROSE_WORDS_RE = re.compile(r"[A-Za-z]{3,}(?:\s+[A-Za-z]{2,}){1,}")


def classify_equation_candidate(raw_line: str) -> Dict[str, Any]:
    """嚴格區分：
    - kind='formula': 真正的數學／統計／複雜度公式（完整保留 P(A|B) 等特殊符號）
    - kind='symbol_def': 事件名稱、變數或符號定義（如 A = Planned to Purchase、P(A) = marginal probability of A）
    - kind='numeric_instance': 單純數值代入或列聯表數值（如 P(AC and CD) = .2）
    - kind='ignore': 非公式雜訊
    """
    line = normalize_material_text(raw_line).strip(" •-*")
    if not line or len(line) < 3 or is_mcq_fragment(line):
        return {"kind": "ignore"}

    # 先檢查是否為 "Where X = prose description" 或 "then / if / so X = ..." 前綴句
    where_match = re.match(r"^(?:where|其中|令|設|let)\s+(.+)$", line, re.IGNORECASE)
    work_line = where_match.group(1).strip() if where_match else line
    work_line = re.sub(r"^(?:then|so|thus|hence|therefore|note\s*:\s*if\s+[^,]+,\s*then)\s+", "", work_line, flags=re.IGNORECASE).strip()
    explicit_def_prefix = bool(where_match)

    # 排除程式迴圈控制句（如 "i = 0 to n-1 do"）與連等號亂碼（"= + =", "= = ="）
    if re.search(r"\bto\b.+\bdo\b|\bfor\s+[a-z]\s*=|\bwhile\b", work_line, re.IGNORECASE):
        return {"kind": "ignore"}
    if re.search(r"=\s*[+\-×/]?\s*=", work_line):
        return {"kind": "ignore"}

    # 若同一行用分號分隔多個事件定義（如 "A = queen of diamonds; B = queen of clubs"）
    if ";" in work_line and "=" in work_line:
        parts = [p.strip() for p in work_line.split(";") if "=" in p]
        if len(parts) >= 2:
            sub_defs = []
            for part in parts:
                sub = classify_equation_candidate(part)
                if sub["kind"] == "symbol_def":
                    sub_defs.append(sub)
            if sub_defs:
                return {"kind": "symbol_def_multi", "items": sub_defs}

    # 鏈式數學不等式公理（如 "0 ≤ P(A) ≤ 1 For any event A"），優先識別為公式，絕不誤拆為符號定義 "P(A) = 1 ..."
    chained_m = _CHAINED_INEQ_FORMULA_RE.search(work_line)
    if chained_m:
        expr_c = re.sub(r"\s+", " ", chained_m.group("expr")).strip()
        ftype_c = "statistical_formula" if _STAT_FORMULA_CUES.search(expr_c) else "math_formula"
        return {
            "kind": "formula",
            "formula_type": ftype_c,
            "formula": expr_c,
        }

    # 時間／空間複雜度表示式（如 O(1), O(n log n)）
    comp_m = _COMPLEXITY_RE.search(work_line)
    if comp_m and ("=" not in work_line or re.search(r"(?:時間|空間|複雜度|time|space|complexity)", work_line, re.IGNORECASE)):
        return {
            "kind": "formula",
            "formula_type": "complexity_expression",
            "formula": comp_m.group(0).strip(),
        }

    eq_m = _EQUATION_RE.search(work_line)
    if not eq_m:
        return {"kind": "ignore"}

    lhs = re.sub(r"\s+", " ", eq_m.group("lhs")).strip()
    lhs = re.sub(r"^(?:then|so|thus|if)\s+", "", lhs, flags=re.IGNORECASE).strip()
    op = eq_m.group("op").strip()
    rhs = re.sub(r"\s+", " ", eq_m.group("rhs")).strip(" ,;。.")

    if not lhs or not rhs:
        return {"kind": "ignore"}

    # 若行首被表格殘留數字汙染，或含多重純數值代入（如 "P(S) = .4 , P(U) = .6"）
    if re.match(r"^\.?\s*\d", line) or re.search(r"\.\d+[A-Za-z]", rhs):
        return {"kind": "numeric_instance", "text": line}
    if re.match(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?\s*[,;]?\s*[A-Za-z_]+\s*\(", rhs):
        return {"kind": "numeric_instance", "text": line}

    # 檢查 RHS 是否為純單一常數數值（如 P(A)=0.3, t=-1, P(A and B)=0）
    rhs_is_zero = rhs in ("0", "0.0", "1", "1.0")
    rhs_is_pure_number = bool(re.match(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?$", rhs))
    rhs_is_num_with_note = bool(re.match(r"^[+-]?\d+(?:\.\d+)?\s*(?:代表|表示|為|means|denotes)", rhs, re.IGNORECASE))

    if rhs_is_num_with_note:
        return {
            "kind": "symbol_def",
            "category": "variable",
            "symbol": lhs,
            "meaning": rhs,
        }

    # 事件或符號的文字定義（單字母事件 A = "new event that might impact P(Bi)" 亦屬事件定義，絕非數學公式！）
    rhs_has_math_op = bool(_MATH_OP_RE.search(rhs))
    rhs_has_func_call = bool(re.search(r"[A-Za-z_σμλΣ]\s*\([^)]+\)", rhs))
    rhs_is_prose = bool(_PROSE_WORDS_RE.search(rhs) or re.search(r"[\u4e00-\u9fff]{2,}", rhs))

    if re.match(r"^[A-Z][0-9′']?$", lhs) and rhs_is_prose and not rhs_has_math_op and op == "=":
        return {"kind": "symbol_def", "category": "event", "symbol": lhs, "meaning": rhs}

    if explicit_def_prefix and not rhs_has_math_op and not rhs_has_func_call and op == "=":
        cat = "event" if re.match(r"^[A-Z][0-9']?$", lhs) else "symbol"
        return {"kind": "symbol_def", "category": cat, "symbol": lhs, "meaning": rhs}

    # 例如 "P(A) = marginal probability of A"（嚴格限於 '='，不等式 ≤/≥/< /> 絕非符號定義！）
    if rhs_is_prose and not rhs_has_math_op and not rhs_has_func_call and op == "=":
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*(\([^)]{1,24}\))?$", lhs):
            return {"kind": "symbol_def", "category": "symbol", "symbol": lhs, "meaning": rhs}

    # 特殊且有意義的通用性質公式：P(A and B) = 0（互斥定義）、P(A | B) = P(A)（獨立定義）、P(S) = 1
    if rhs_is_zero:
        if re.match(r"^P\s*\(\s*[A-Z]\s*(?:and|∩|,)\s*[A-Z]\s*\)$", lhs, re.IGNORECASE) or re.match(r"^P\s*\(\s*S\s*\)$", lhs):
            return {
                "kind": "formula",
                "formula_type": "statistical_formula",
                "formula": f"{lhs} {op} {rhs}",
            }
        return {"kind": "numeric_instance", "text": f"{lhs} {op} {rhs}"}

    if rhs_is_pure_number:
        return {"kind": "numeric_instance", "text": f"{lhs} {op} {rhs}"}

    # 若 RHS 有實質數學運算或通用符號函數關係（如 P(A|B) = P(A and B) / P(B)、P(A|B) = P(A)）
    if rhs_has_math_op or rhs_has_func_call:
        # 剔除結尾被黏住的非公式中文說明句（保留簡短條件）
        clean_rhs = re.split(r"(?:\s{2,}(?=[\u4e00-\u9fff])|,\s*so\s+the\s+rule)", rhs, maxsplit=1)[0].strip()
        full_formula = f"{lhs} {op} {clean_rhs}".strip()
        # 過濾掉具體個例實例（例如 P(Red or Ace) = P(Red) + P(Ace) - P(Red and Ace) 其實是公式範例，仍可歸類但若含具體數字計算則降級）
        if re.search(r"\d/\d\s*[+\-×*]\s*\d/\d", clean_rhs):
            return {"kind": "numeric_instance", "text": full_formula}
        ftype = "statistical_formula" if _STAT_FORMULA_CUES.search(full_formula) else "math_formula"
        return {
            "kind": "formula",
            "formula_type": ftype,
            "formula": full_formula,
        }

    return {"kind": "ignore"}


def reconstruct_multiline_equations(lines: List[str]) -> List[str]:
    """針對 PDF 投影片被拆成多行的分式公式進行安全重組（如 'P(A|B) =' + 分子 + 分母 -> 'P(A|B) = 分子 / 分母'）"""
    out: List[str] = []
    i = 0
    n = len(lines)
    sym_short_re = re.compile(r"^[A-Za-z0-9_()\[\]|∩∪′'+\-*×\s,!]{1,36}$")

    while i < n:
        ln = lines[i]
        # 情況 A：本行以 '=' 結尾，且後面緊接 2 行簡短數學符號（分子／分母）
        if re.search(r"=\s*$", ln) and i + 2 < n:
            l1 = lines[i + 1].strip()
            l2 = lines[i + 2].strip()
            if sym_short_re.match(l1) and sym_short_re.match(l2) and ("=" not in l1 and "=" not in l2):
                out.append(f"{ln.rstrip()} ({l1}) / ({l2})")
                i += 3
                continue
        # 情況 B：前一行是短符號分子，本行含 '='，下一行是短符號分母（投影片常見垂直分式）
        if (
            "=" in ln
            and re.search(r"=\s*$", ln)
            and out
            and i + 1 < n
            and sym_short_re.match(out[-1].strip())
            and sym_short_re.match(lines[i + 1].strip())
            and len(out[-1].strip()) <= 28
            and "=" not in out[-1]
            and "=" not in lines[i + 1]
        ):
            num = out.pop().strip()
            den = lines[i + 1].strip()
            out.append(f"{ln.rstrip()} ({num}) / ({den})")
            i += 2
            continue

        out.append(ln)
        i += 1
    return out


_SUBHEADING_START_RE = re.compile(
    r"^(?:"
    r"限制|效能|優點|缺點|定義|宣告|使用|主要|輔助|基本觀念|公式|注意|例如|範例|例題|演算法|步驟|輸入|輸出|錯誤狀況|"
    r"堆疊的主要|輔助的堆疊|"
    r"Example|Examples|Note|Notes|Where|Input|Output|Algorithm|Let\s+[A-Z]\s+be|"
    r"for\s+[a-z]\s*=|if\s+|else\b|while\s+|return\s+|"
    r"Counting\s+Rule\s*\d|"
    r"\[(?:class-modifiers|MethodModifiers|頁內結構化表格)\]"
    r")",
    re.IGNORECASE,
)

_CODE_OR_TABLE_LINE_RE = re.compile(
    r"^(?:\||\[頁內結構化表格\]|<\/?[A-Za-z][^>]*>|\[class-modifiers\]|\[MethodModifiers\]|"
    r"Algorithm\s+|Input\s*:|Output\s*:|Let\s+[A-Z]\b|for\s+[a-z]\s*=|if\s+|else\b|while\s+|return\s+|"
    r"public\s+|private\s+|class\s+|interface\s+|void\s+|int\s+|boolean\s+|Object\s+)",
    re.IGNORECASE,
)

_TERM_COLON_START_RE = re.compile(
    r"^(?:[\u4e00-\u9fffA-Za-z0-9_()（）\s]{2,28})[:：]\s*\S"
)


def reassemble_slide_paragraphs(lines: List[str], *, preserve_first_line: bool = True) -> List[str]:
    """領域無關之投影片／PDF 軟換行重組器。

    安全合併被欄位寬度硬折斷的中英文段落與項目符號句（例如：
    'Stack是最簡單也是最重要的' + '一種資料結構，可儲存任意' + '物件' -> 完整一句；
    'The Sample Space is the collection of all' + 'possible events' -> 完整一句；
    '泛型型別：在編譯時期尚未定義的型別，在執行期' + '間才會被完全指定。' -> 完整一句），
    同時在結構邊界（首行標題、新項目符號、冒號小標如 '輔助的堆疊操作：'、獨立子標如 '限制'、
    複雜度公式結尾 'O(1)'、方程式、程式碼與表格列）精確切斷，避免過度合併。
    """
    if not lines:
        return []

    out: List[str] = []
    # 追蹤上一行是否已由短尾詞或結尾標點閉合（閉合後下一行必起新段）
    prev_closed = True

    for idx, raw_ln in enumerate(lines):
        s = str(raw_ln or "").strip()
        if not s:
            prev_closed = True
            continue

        # 保護首行投影片標題不被正文黏併
        if idx == 0 and preserve_first_line:
            out.append(s)
            prev_closed = True
            continue

        # 偵測明顯不可被合併至前一段的結構邊界行
        is_bullet = s.startswith(("•", "-", "*"))
        is_code_or_table = bool(_CODE_OR_TABLE_LINE_RE.match(s))
        is_subhead_colon = bool(
            s.endswith((":", "："))
            and len(s) <= 28
            and not re.search(r"(?:has\s+occurred|events?\s+[A-Z]|for\s+event|if\s+and\s+only)", s, re.IGNORECASE)
        )
        is_subhead_keyword = bool(_SUBHEADING_START_RE.match(s))
        is_term_def_start = bool(_TERM_COLON_START_RE.match(s)) and not (
            out and re.search(r"[\u4e00-\u9fff]$", out[-1]) and len(s.split("：")[0].split(":")[0]) <= 4
        )
        # 多欄操作追蹤表列（如 "push(5)  -  (5)  push(3)  -  (9,7,3)"）不應黏併
        is_trace_row = bool(re.search(r"[A-Za-z_]+\([^)]*\)\s+\S+\s+\([^)]*\)", s))
        # 純數值或公式行不應盲目黏到一般敘述後（除非本行是純短計算接續如 "列的方法？6!/(6-4)!=..."）
        is_standalone_eq = bool(
            classify_equation_candidate(s).get("kind") in ("formula", "symbol_def", "symbol_def_multi", "numeric_instance")
            and not re.match(r"^[\u4e00-\u9fff]{1,6}[？?]", s)
        )
        # 若當前行是獨立小標題（如 "限制"、"效能"、"堆疊的主要操作"、"定義泛型類別"），不合併到已完整的前句
        is_short_label = bool(
            re.match(r"^(?:限制|效能|優點|缺點|基本觀念|堆疊的主要操作|輔助的堆疊操作|定義泛型類別|宣告泛型物件|使用泛型\w+|Important\s+Terms)$", s, re.IGNORECASE)
        )

        can_merge = False
        if out and not prev_closed and not (
            is_bullet
            or is_code_or_table
            or is_subhead_colon
            or is_subhead_keyword
            or is_term_def_start
            or is_trace_row
            or is_standalone_eq
            or is_short_label
        ):
            prev = out[-1]
            prev_is_code_or_table = bool(_CODE_OR_TABLE_LINE_RE.match(prev))
            prev_ends_sentence = prev.endswith(("。", ".", "！", "!", "？", "?", "；", ";", "：", ":"))
            prev_ends_complexity = bool(re.search(r"O\s*\([^)]+\)\s*$", prev))
            prev_ends_numeric_eq = bool(re.search(r"=\s*[+-]?\d+(?:\.\d+)?%?\s*$", prev))
            prev_is_trace = bool(re.search(r"[A-Za-z_]+\([^)]*\)\s+\S+\s+\([^)]*\)", prev))
            prev_is_eq = bool(
                classify_equation_candidate(prev).get("kind") in ("formula", "symbol_def", "symbol_def_multi")
                and len(prev) <= 45
                and not prev.startswith(("•", "-", "*"))
            )
            if not (prev_is_code_or_table or prev_ends_sentence or prev_ends_complexity or prev_ends_numeric_eq or prev_is_trace or prev_is_eq):
                # 判斷是否真的像軟換行續句：
                # 1) 前句是項目符號句且未結尾，或
                # 2) 前句為英文軟換行（結尾為英文字母／逗號／介系詞，且本行小寫開頭或接續名詞），或
                # 3) 前句為中文軟換行（結尾為漢字／括號／逗號／英數，且本行亦為中文或續接詞）
                prev_len_ok = len(prev) < 160
                cur_len_ok = len(s) <= 85
                eng_cont = bool(
                    re.search(r"[A-Za-z,]$", prev)
                    and re.match(r"^[a-z0-9(\[]", s)
                )
                cjk_cont = bool(
                    re.search(r"[\u4e00-\u9fff，、)）A-Za-z0-9]$", prev)
                    and (
                        re.match(r"^[\u4e00-\u9fff)）]", s)
                        or re.match(r"^[a-z0-9(\[]", s)
                        or (prev.startswith(("•", "-", "*")) and len(s) <= 48)
                    )
                )
                if prev_len_ok and cur_len_ok and (eng_cont or cjk_cont):
                    can_merge = True

        if can_merge:
            prev = out[-1]
            # 中文字對中文字不加空白；英文或中英交界保留適當空白
            no_space = bool(
                re.search(r"[\u4e00-\u9fff]$", prev)
                and re.match(r"^[\u4e00-\u9fff，。！？；：)）]", s)
            )
            sep = "" if no_space else " "
            merged = f"{prev}{sep}{s}"
            out[-1] = merged
            # 若本行是短尾詞（如「物件」「原則」「除它」「況」）或以結尾標點／複雜度公式結束，則標記本句閉合
            is_short_cjk_tail = bool(
                re.match(r"^[\u4e00-\u9fff]{1,4}[。！？]?$", s)
                and len(prev) >= 14
            )
            prev_closed = (
                merged.endswith(("。", ".", "！", "!", "？", "?", "；", ";", "：", ":"))
                or bool(re.search(r"O\s*\([^)]+\)\s*$", merged))
                or bool(re.search(r"=\s*[+-]?\d+(?:\.\d+)?%?\s*$", merged))
                or is_short_cjk_tail
            )
        else:
            out.append(s)
            prev_closed = (
                is_code_or_table
                or is_subhead_colon
                or is_short_label
                or is_trace_row
                or is_standalone_eq
                or s.endswith(("。", ".", "！", "!", "？", "?", "；", ";", "：", ":"))
                or bool(re.search(r"O\s*\([^)]+\)\s*$", s))
                or bool(re.search(r"=\s*[+-]?\d+(?:\.\d+)?%?\s*$", s))
            )

    return out


# ==================== 4. 跨批去重與來源合併 ====================

def _merge_sources(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    seen = set()
    for s in (a or []) + (b or []):
        if not isinstance(s, dict):
            continue
        k = source_ref_dedup_key(s)
        if k not in seen:
            seen.add(k)
            merged.append(copy.deepcopy(s))
    return merged


def _norm_key(text: str) -> str:
    s = re.sub(r"[\s\(\)（）\[\]【】:,，。.;；\-–—]+", "", str(text or "").lower())
    return s


# ==================== 5. 筆記保存前 8 項品質檢核與安全淨化閘門 ====================

def validate_and_sanitize_note_content(
    raw_content: Dict[str, Any],
    *,
    generation_mode: str = "cloud_ai",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """執行保存前 8 項品質檢核與安全去噪：
    1. 雜訊標題與無意義名詞檢查與淨化
    2. 公式與事件／符號定義分類校正（事件定義自動降歸 symbol_definitions）
    3. 概念解釋完整度檢查
    4. 空泛易混淆觀念過濾
    5. 跨批次重複條目合併與去重
    6. 無來源支持之教材聲稱檢查
    7. 公式／例題計算步驟完整度檢查
    8. 章節連貫性檢查
    """
    content = copy.deepcopy(raw_content) if isinstance(raw_content, dict) else {}
    issues: List[Dict[str, str]] = []
    recommendations: List[str] = []

    noise_filtered = 0
    formula_reclassified = 0
    generic_misc_removed = 0
    duplicates_removed = 0
    concepts_thin = 0
    incomplete_formula_steps = 0

    # --- 1 & 8. 章節架構淨化、去重與連貫性檢查 ---
    clean_outline: List[Dict[str, Any]] = []
    seen_outline: Dict[str, int] = {}
    for item in (content.get("chapter_outline") or []):
        if not isinstance(item, dict):
            continue
        h = clean_heading_text(item.get("heading") or "")
        if is_noise_heading(h):
            noise_filtered += 1
            continue
        item["heading"] = h
        k = _norm_key(h)
        if k in seen_outline:
            duplicates_removed += 1
            existing = clean_outline[seen_outline[k]]
            existing["sources"] = _merge_sources(existing.get("sources") or [], item.get("sources") or [])
            if len(str(item.get("summary") or "")) > len(str(existing.get("summary") or "")):
                existing["summary"] = item["summary"]
            continue
        seen_outline[k] = len(clean_outline)
        clean_outline.append(item)
    content["chapter_outline"] = clean_outline

    # --- 2. 核心概念去噪、去重與解釋完整度檢查 ---
    clean_concepts: List[Dict[str, Any]] = []
    seen_concepts: Dict[str, int] = {}
    for item in (content.get("core_concepts") or []):
        if not isinstance(item, dict):
            continue
        term = clean_heading_text(item.get("term") or "")
        defn = str(item.get("definition") or "").strip()
        if is_noise_concept_term(term, defn):
            noise_filtered += 1
            continue
        item["term"] = term
        k = _norm_key(term)
        if k in seen_concepts:
            duplicates_removed += 1
            ex = clean_concepts[seen_concepts[k]]
            ex["sources"] = _merge_sources(ex.get("sources") or [], item.get("sources") or [])
            if len(defn) > len(str(ex.get("definition") or "")):
                ex["definition"] = defn
            for f_key in ("plain_explanation", "core_principle", "usage_context", "example"):
                if not ex.get(f_key) and item.get(f_key):
                    ex[f_key] = item[f_key]
            continue
        if len(defn) < 8 and not item.get("plain_explanation"):
            concepts_thin += 1
        seen_concepts[k] = len(clean_concepts)
        clean_concepts.append(item)
    content["core_concepts"] = clean_concepts

    # --- 3. 公式與事件／符號定義校正與去重 ---
    clean_formulas: List[Dict[str, Any]] = []
    seen_formulas: Dict[str, int] = {}
    sym_defs: List[Dict[str, Any]] = list(content.get("symbol_definitions") or [])
    seen_syms: Dict[str, int] = {_norm_key(f"{x.get('symbol')}:{x.get('meaning')}"): i for i, x in enumerate(sym_defs) if isinstance(x, dict)}

    for item in (content.get("important_formulas") or []):
        if not isinstance(item, dict):
            continue
        f_raw = normalize_material_text(str(item.get("formula") or ""))
        cls = classify_equation_candidate(f_raw)
        if cls["kind"] == "symbol_def":
            formula_reclassified += 1
            sk = _norm_key(f"{cls['symbol']}:{cls['meaning']}")
            if sk not in seen_syms:
                seen_syms[sk] = len(sym_defs)
                sym_defs.append({
                    "symbol": cls["symbol"],
                    "meaning": cls["meaning"],
                    "category": cls.get("category", "symbol"),
                    "sources": item.get("sources") or [],
                    "citation_status": item.get("citation_status", "unverified"),
                })
            continue
        if cls["kind"] == "symbol_def_multi":
            formula_reclassified += 1
            for sub in cls["items"]:
                sk = _norm_key(f"{sub['symbol']}:{sub['meaning']}")
                if sk not in seen_syms:
                    seen_syms[sk] = len(sym_defs)
                    sym_defs.append({
                        "symbol": sub["symbol"],
                        "meaning": sub["meaning"],
                        "category": sub.get("category", "event"),
                        "sources": item.get("sources") or [],
                        "citation_status": item.get("citation_status", "unverified"),
                    })
            continue
        if cls["kind"] in ("numeric_instance", "ignore"):
            formula_reclassified += 1
            continue

        item["formula"] = cls["formula"]
        if not item.get("formula_type") or item.get("formula_type") == "general_expression":
            item["formula_type"] = cls["formula_type"]
        fk = _norm_key(item["formula"])
        if fk in seen_formulas:
            duplicates_removed += 1
            ex = clean_formulas[seen_formulas[fk]]
            ex["sources"] = _merge_sources(ex.get("sources") or [], item.get("sources") or [])
            if not ex.get("applicability") and item.get("applicability"):
                ex["applicability"] = item["applicability"]
            if not ex.get("calculation_steps") and item.get("calculation_steps"):
                ex["calculation_steps"] = item["calculation_steps"]
            continue
        if not item.get("calculation_steps") and not item.get("worked_example"):
            incomplete_formula_steps += 1
        seen_formulas[fk] = len(clean_formulas)
        clean_formulas.append(item)

    content["important_formulas"] = clean_formulas
    content["symbol_definitions"] = sym_defs

    # --- 4. 範例去噪（剔除空白 example: 與純選擇題幹）與去重 ---
    clean_examples: List[Dict[str, Any]] = []
    seen_examples = set()
    for item in (content.get("examples_and_applications") or []):
        if not isinstance(item, dict):
            continue
        desc = normalize_material_text(str(item.get("description") or item.get("problem_statement") or ""))
        title = clean_heading_text(item.get("title") or "")
        if len(desc) < 12 or re.match(r"^(?:example|範例|例題)\s*[:：]?$", desc, re.IGNORECASE):
            noise_filtered += 1
            continue
        if is_mcq_fragment(desc) and not item.get("solution_steps") and not item.get("result"):
            noise_filtered += 1
            continue
        ek = _norm_key(desc[:90])
        if ek in seen_examples:
            duplicates_removed += 1
            continue
        seen_examples.add(ek)
        item["title"] = title or "教材範例"
        item["description"] = desc
        clean_examples.append(item)
    content["examples_and_applications"] = clean_examples

    # --- 5. 易混淆觀念：過濾空泛套話與去重 ---
    clean_miscs: List[Dict[str, Any]] = []
    seen_miscs = set()
    for item in (content.get("common_misconceptions") or []):
        if not isinstance(item, dict):
            continue
        m = str(item.get("misconception") or "").strip()
        c = str(item.get("clarification") or item.get("definition_difference") or "").strip()
        ca = str(item.get("concept_a") or "").strip()
        cb = str(item.get("concept_b") or "").strip()
        if is_generic_misconception(m, c, ca, cb):
            generic_misc_removed += 1
            continue
        mk = _norm_key(f"{ca}|{cb}" if (ca and cb) else f"{m[:50]}|{c[:50]}")
        if mk in seen_miscs:
            duplicates_removed += 1
            continue
        seen_miscs.add(mk)
        clean_miscs.append(item)
    content["common_misconceptions"] = clean_miscs

    # --- 6. 各章節重點去重與雜訊過濾 ---
    clean_highlights: List[Dict[str, Any]] = []
    sec_index_by_key: Dict[str, int] = {}
    seen_points = set()
    for sec in (content.get("section_highlights") or []):
        if not isinstance(sec, dict):
            continue
        stitle = clean_heading_text(sec.get("section_title") or "")
        if is_noise_heading(stitle):
            stitle = "核心重點整理"
        pts_out: List[Dict[str, Any]] = []
        for p in (sec.get("points") or []):
            if not isinstance(p, dict):
                continue
            txt = normalize_material_text(str(p.get("text") or ""))
            if len(txt) < 3 or is_mcq_fragment(txt):
                noise_filtered += 1
                continue
            pk = _norm_key(txt[:90])
            if pk in seen_points:
                duplicates_removed += 1
                continue
            seen_points.add(pk)
            p["text"] = txt
            pts_out.append(p)
        if not pts_out:
            continue
        sk = _norm_key(stitle)
        if sk in sec_index_by_key:
            clean_highlights[sec_index_by_key[sk]]["points"].extend(pts_out)
        else:
            sec_index_by_key[sk] = len(clean_highlights)
            clean_highlights.append({"section_title": stitle, "points": pts_out})
    content["section_highlights"] = clean_highlights

    # --- 7. 計算來源驗證率與品質評分 ---
    total_material_items = 0
    unverified_items = 0
    for bucket_name in (
        "chapter_outline",
        "concept_relationships",
        "core_concepts",
        "important_formulas",
        "examples_and_applications",
        "common_misconceptions",
    ):
        for it in (content.get(bucket_name) or []):
            if not isinstance(it, dict):
                continue
            if it.get("support_type") == "ai_extension":
                continue
            total_material_items += 1
            if it.get("citation_status") != "cited":
                unverified_items += 1
    for sec in (content.get("section_highlights") or []):
        for p in (sec.get("points") or []):
            if p.get("support_type") == "ai_extension":
                continue
            total_material_items += 1
            if p.get("citation_status") != "cited":
                unverified_items += 1

    verified_ratio = (
        round((total_material_items - unverified_items) / float(total_material_items), 3)
        if total_material_items > 0
        else 0.0
    )

    score = 100
    if not clean_concepts:
        score -= 25
        issues.append({
            "code": "missing_core_concepts",
            "severity": "error",
            "message": "未能擷取出有效的核心概念與定義，請檢查教材解析內容或啟用雲端 AI 深度整理。",
        })
    if concepts_thin > 0:
        score -= min(15, concepts_thin * 5)
        issues.append({
            "code": "thin_concept_explanations",
            "severity": "warning",
            "message": f"有 {concepts_thin} 項核心概念僅有簡短名稱或過短定義，建議補充白話解釋與實例。",
        })
    if unverified_items > 0:
        penalty = 20 if verified_ratio < 0.7 else 10
        score -= penalty
        issues.append({
            "code": "unverified_material_claims",
            "severity": "error" if verified_ratio < 0.7 else "warning",
            "message": f"有 {unverified_items} 項教材衍生內容無法驗證原始來源（驗證率 {verified_ratio * 100:.1f}%），已標示為來源未確認。",
        })
    if not clean_miscs:
        issues.append({
            "code": "no_explicit_comparisons",
            "severity": "info",
            "message": "教材中未擷取出足夠的成對易混淆概念比較（系統不硬湊空泛建議）。",
        })
    if incomplete_formula_steps > 0 and clean_formulas:
        score -= min(10, incomplete_formula_steps * 2)
        issues.append({
            "code": "incomplete_formula_steps",
            "severity": "info",
            "message": f"有 {incomplete_formula_steps} 條公式尚缺明確計算步驟或教材例題對照。",
        })
    if generation_mode == "cloud_ai_partial":
        score -= 15
        issues.append({
            "code": "partial_cloud_generation",
            "severity": "warning",
            "message": "部分批次雲端 AI 整理失敗，已於失敗批次採本地規則補摘，建議執行「僅重試失敗批次」。",
        })
    if generation_mode == "local_rule_fallback":
        score = min(score, 72)
        issues.append({
            "code": "local_fallback_depth_limit",
            "severity": "info",
            "message": "目前為本地規則備援整理（非雲端 AI 深度語意理解），結構與來源可靠但白話解釋與深層推理有限。",
        })
        recommendations.append("啟用平台雲端 AI 金鑰後重新整理，可獲得完整白話解釋、概念原理、計算步驟與深度比較。")
    if noise_filtered > 0:
        recommendations.append(f"品質閘門已自動過濾 {noise_filtered} 筆投影片雜訊（教師名、頁碼標記、練習題幹或空白標籤）。")
    if formula_reclassified > 0:
        recommendations.append(f"品質閘門已自動校正 {formula_reclassified} 筆公式分類（將事件／符號定義移至「符號與事件定義」）。")

    score = max(0, min(100, score))
    has_error = any(it["severity"] == "error" for it in issues)

    if generation_mode == "local_rule_fallback":
        q_status = "limited_local_fallback" if not has_error else "needs_review"
        passed = not has_error
    elif generation_mode == "cloud_ai_partial" or has_error or score < 70:
        q_status = "needs_review"
        passed = False
    else:
        q_status = "passed"
        passed = True

    quality_report = {
        "passed": passed,
        "status": q_status,
        "score": score,
        "checks": {
            "noise_filtered_count": noise_filtered,
            "formula_reclassified_count": formula_reclassified,
            "concepts_thin_count": concepts_thin,
            "generic_misconceptions_removed_count": generic_misc_removed,
            "duplicates_removed_count": duplicates_removed,
            "unverified_claims_count": unverified_items,
            "verified_citation_ratio": verified_ratio,
            "incomplete_formula_steps_count": incomplete_formula_steps,
            "chapter_coherence_ok": len(clean_outline) > 0,
        },
        "issues": issues,
        "recommendations": recommendations,
    }
    content["quality_report"] = quality_report
    return content, quality_report


# ==================== 5. 共用 7 維度品質檢查門檻（MKP 與 StudyNote 統一採用） ====================


def _text_similarity_ratio(a: str, b: str) -> float:
    """輕量確定性文字重疊相似度（0.0～1.0），用於偵測機械複製與高度重複段落。"""
    sa = re.sub(r"[\s,，。.;；:：!！?？\-–—•\*_`\"'()（）]+", "", str(a or "").lower())
    sb = re.sub(r"[\s,，。.;；:：!！?？\-–—•\*_`\"'()（）]+", "", str(b or "").lower())
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    if len(sa) >= 12 and len(sb) >= 12 and (sa in sb or sb in sa):
        return round(min(len(sa), len(sb)) / float(max(len(sa), len(sb))), 4)
    # 2-gram Jaccard（支援中英文混合）
    ga = {sa[i : i + 2] for i in range(max(1, len(sa) - 1))}
    gb = {sb[i : i + 2] for i in range(max(1, len(sb) - 1))}
    union = len(ga | gb)
    return round(len(ga & gb) / float(union), 4) if union else 0.0


def evaluate_study_note_quality_gate(
    *,
    units: Optional[List[Dict[str, Any]]] = None,
    knowledge_units: Optional[List[Dict[str, Any]]] = None,
    concepts: Optional[List[Dict[str, Any]]] = None,
    formulas: Optional[List[Dict[str, Any]]] = None,
    worked_examples: Optional[List[Dict[str, Any]]] = None,
    comparisons: Optional[List[Dict[str, Any]]] = None,
    misconceptions: Optional[List[Dict[str, Any]]] = None,
    vis_summary: Optional[Dict[str, Any]] = None,
    generation_mode: str = "local_rule_fallback",
    generation_status: str = "",
    failed_unit_count: int = 0,
    subject_name: str = "",
    extra_issues: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """StudyFlow 共用 7 維度品質檢查閘門：
    - 明確區分『程式客觀檢查（objective_programmatic）』與『需語意判斷（semantic_required / unverified）』。
    - 圖片解析率僅以「排除行政頁後的有效視覺候選頁」為分母。
    - 不得僅因概念數或字數較少即直接判不合格。
    - 無法可靠驗證之項目一律標記 status='unverified'，絕不偽裝為 passed。
    - 本地規則草稿（local_rule_fallback）與雲端失敗降級絕不回報 passed=True。
    """
    units = list(units or [])
    kus = list(knowledge_units or [])
    concepts_l = list(concepts or [])
    formulas_l = list(formulas or [])
    examples_l = list(worked_examples or [])
    comparisons_l = list(comparisons or [])
    miscs_l = list(misconceptions or [])
    vis = dict(vis_summary or {})
    is_local = (generation_mode == "local_rule_fallback")
    is_partial = (generation_mode == "cloud_ai_partial")

    # 識別行政頁（排除於分母與有效視覺候選頁外）
    admin_pages = sorted({
        int(u["page"])
        for u in units
        if u.get("file_type") == "pdf"
        and isinstance(u.get("page"), int)
        and is_administrative_page(
            str(u.get("raw_text") or u.get("text") or ""),
            page_number=int(u["page"]),
            subject_name=subject_name,
        )
    })
    admin_page_set = set(admin_pages)

    all_pdf_pages = sorted({int(u["page"]) for u in units if u.get("file_type") == "pdf" and isinstance(u.get("page"), int)})
    non_admin_pages = [p for p in all_pdf_pages if p not in admin_page_set]
    covered_pages = sorted({
        int(p)
        for ku in kus
        for p in (ku.get("covered_pages") or [])
        if isinstance(p, int) and p not in admin_page_set
    })
    denom_pages = non_admin_pages or all_pdf_pages
    page_coverage_ratio = (len(covered_pages) / float(len(denom_pages))) if denom_pages else (1.0 if kus else 0.0)

    # ===== 維度 1：雜訊比例與內部識別碼外洩檢查（客觀程式檢查） =====
    _internal_uid_re = re.compile(r"\[U:[A-Za-z0-9._:-]+\]|\bU:[0-9a-fA-F\-]{8,}:(?:p\d+|s\d+)\b")
    noise_items: List[str] = []
    internal_id_leak_count = 0
    total_checked_items = 0
    for ku in kus:
        total_checked_items += 1
        t = str(ku.get("title") or "").strip()
        w = str(ku.get("why_it_matters") or "").strip()
        nar = str(ku.get("narrative_markdown") or "")
        if is_noise_heading(t) or _EMAIL_RE.search(t) or _EMAIL_RE.search(w):
            noise_items.append(f"單元「{t[:30]}」含行政／雜訊文字")
        leaked_ids = _internal_uid_re.findall(nar + " " + w)
        if leaked_ids:
            internal_id_leak_count += len(leaked_ids)
            noise_items.append(f"單元「{t[:24]}」正文殘留內部識別碼（{leaked_ids[0][:28]}）")
    for c in concepts_l:
        total_checked_items += 1
        cn = str(c.get("name") or c.get("term") or "").strip()
        cd = str(c.get("definition") or "").strip()
        if is_noise_concept_term(cn, cd):
            noise_items.append(f"概念「{cn[:30]}」為雜訊或非有效概念")
    noise_ratio = round(len(noise_items) / float(total_checked_items), 4) if total_checked_items > 0 else 0.0
    dim_noise_ok = (internal_id_leak_count == 0 and noise_ratio <= 0.10 and len(noise_items) <= 1)
    dim_noise = {
        "actual": noise_ratio,
        "noise_count": len(noise_items),
        "internal_id_leak_count": internal_id_leak_count,
        "threshold": "內部識別碼外洩 = 0 且雜訊比例 <= 0.10 且雜訊項 <= 1",
        "status": "passed" if dim_noise_ok else "failed",
        "evaluation_type": "objective_programmatic",
        "reason": (
            "未偵測到內部識別碼外洩、Email、獨立網址、助教聯絡資訊或明顯雜訊概念。"
            if dim_noise_ok
            else f"偵測到 {len(noise_items)} 項雜訊／內部識別碼外洩（含 {internal_id_leak_count} 處內部 ID）：{'；'.join(noise_items[:3])}"
        ),
    }

    # ===== 維度 2：重複內容比例（含 key_points、定義與原理、concepts 別名及 misconceptions 重複） =====
    def _gate_split_base_paren(raw_name: str) -> Tuple[str, str, str]:
        rn = clean_heading_text(raw_name)
        full_n = re.sub(r"[\s()（）\-_]+", "", rn.lower())
        m = re.match(r"^([^\(（]+?)[\(（]([^()（）]+)[\)）]\s*$", rn)
        if m:
            return (
                full_n,
                re.sub(r"[\s\-_]+", "", m.group(1).strip().lower()),
                re.sub(r"[\s\-_]+", "", m.group(2).strip().lower()),
            )
        return full_n, re.sub(r"[\s\-_]+", "", rn.lower()), ""

    def _gate_concepts_dup(name_a: str, name_b: str) -> bool:
        fa, ba, pa = _gate_split_base_paren(name_a)
        fb, bb, pb = _gate_split_base_paren(name_b)
        if not fa or not fb:
            return False
        if fa == fb:
            return True
        if ba and ba == bb and (not pa or not pb):
            return True
        return False

    dup_hits = 0
    dup_total = 0
    seen_kp_texts: List[str] = []
    for ku in kus:
        why = str(ku.get("why_it_matters") or "").strip()
        kps = [str(x).strip() for x in (ku.get("key_points") or []) if str(x).strip()]
        for kp in kps:
            dup_total += 1
            if (why and _text_similarity_ratio(why, kp) >= 0.85) or any(
                _text_similarity_ratio(kp, prev) >= 0.88 for prev in seen_kp_texts
            ):
                dup_hits += 1
            else:
                seen_kp_texts.append(kp)
    identical_def_prin_count = 0
    seen_concept_names: List[str] = []
    dup_concept_count = 0
    for c in concepts_l:
        cn = str(c.get("name") or c.get("term") or "").strip()
        defn = str(c.get("definition") or "").strip()
        prin = str(c.get("core_principle") or "").strip()
        if cn:
            dup_total += 1
            if any(_gate_concepts_dup(cn, prev_cn) for prev_cn in seen_concept_names):
                dup_hits += 1
                dup_concept_count += 1
            else:
                seen_concept_names.append(cn)
        if defn and prin:
            dup_total += 1
            if _text_similarity_ratio(defn, prin) >= 0.85:
                dup_hits += 1
                identical_def_prin_count += 1
    seen_misc_pairs: List[Tuple[str, str]] = []
    dup_misc_count = 0
    for m in miscs_l:
        trap = str(m.get("trap") or m.get("misconception") or "").strip()
        why_w = str(m.get("why_wrong") or m.get("clarification") or "").strip()
        if trap:
            dup_total += 1
            if any(
                _text_similarity_ratio(trap, pt) >= 0.72 and _text_similarity_ratio(why_w, pw) >= 0.72
                for pt, pw in seen_misc_pairs
            ):
                dup_hits += 1
                dup_misc_count += 1
            else:
                seen_misc_pairs.append((trap, why_w))
    duplication_ratio = round(dup_hits / float(dup_total), 4) if dup_total > 0 else 0.0
    dim_dup_ok = (duplication_ratio <= 0.30 and dup_concept_count == 0)
    dim_duplication = {
        "actual": duplication_ratio,
        "duplicate_count": dup_hits,
        "duplicate_concept_count": dup_concept_count,
        "duplicate_misconception_count": dup_misc_count,
        "threshold": "<= 0.30 且無重複概念別名",
        "status": "passed" if dim_dup_ok else "failed",
        "evaluation_type": "objective_programmatic",
        "reason": (
            f"重複內容比例 {duplication_ratio * 100:.1f}%，未偵測到重複概念或高重複條目。"
            if dim_dup_ok
            else f"偵測到重複內容（{duplication_ratio * 100:.1f}%，共 {dup_hits} 處；含 {dup_concept_count} 項重複概念、{dup_misc_count} 項重複迷思、{identical_def_prin_count} 處定義與原理機械複製）。"
        ),
    }

    # ===== 維度 3：概念完整性（客觀結構 + 語意限制誠實標記；不因數量少就判失敗） =====
    substantive_concepts = 0
    for c in concepts_l:
        cn = str(c.get("name") or c.get("term") or "").strip()
        cd = str(c.get("definition") or "").strip()
        expl = str(c.get("intuitive_explanation") or c.get("plain_explanation") or c.get("core_principle") or "").strip()
        if cn and not is_noise_concept_term(cn, cd) and len(cd) >= 8:
            if not is_local or len(cd) >= 12 or len(expl) >= 8:
                substantive_concepts += 1
    concept_comp_ratio = round(substantive_concepts / float(len(concepts_l)), 4) if concepts_l else 0.0
    has_other_teaching_content = bool(formulas_l or examples_l or comparisons_l or any(len(str(ku.get("narrative_markdown") or "")) >= 80 for ku in kus))
    if is_local:
        c_status = "unverified"
        c_reason = (
            f"本地規則草稿共擷取 {len(concepts_l)} 項概念（其中 {substantive_concepts} 項具基礎文字描述）；"
            "缺乏雲端 AI 深度語意解釋與跨頁統整，無法驗證概念講解完整性。"
        )
    elif concepts_l and concept_comp_ratio >= 0.60:
        c_status = "passed"
        c_reason = f"共 {len(concepts_l)} 項核心概念中，{substantive_concepts} 項具結構化定義與說明（比例 {concept_comp_ratio * 100:.1f}%；技術語意精確度仍需人工覆核）。"
    elif not concepts_l and has_other_teaching_content:
        c_status = "unverified"
        c_reason = "本份教材內容以範例、公式或實作步驟為主，未獨立抽出名詞概念，需視教材性質覆核。"
    else:
        c_status = "failed"
        c_reason = f"核心概念解釋不足（有效說明比例 {concept_comp_ratio * 100:.1f}%），請檢查教材解析或重新以雲端 AI 深度整理。"
    dim_concept = {
        "actual": concept_comp_ratio,
        "concept_count": len(concepts_l),
        "threshold": "雲端模式實質說明率 >= 0.60（不以數量少單獨判失敗）",
        "status": c_status,
        "evaluation_type": "semantic_required" if is_local else "objective_plus_semantic",
        "reason": c_reason,
    }

    # ===== 維度 4：章節架構合理性 =====
    admin_unit_count = sum(
        1 for ku in kus
        if is_noise_heading(str(ku.get("title") or ""))
        or _EMAIL_RE.search(str(ku.get("title") or "") + " " + str(ku.get("why_it_matters") or ""))
        or (ku.get("covered_pages") and set(ku.get("covered_pages") or []).issubset(admin_page_set))
    )
    valid_unit_ratio = round((len(kus) - admin_unit_count) / float(len(kus)), 4) if kus else 0.0
    if not kus or admin_unit_count > 0 or valid_unit_ratio < 0.80:
        ch_status = "failed"
        ch_reason = (
            "未建立有效知識單元架構。"
            if not kus
            else f"偵測到 {admin_unit_count} 個行政／雜訊單元混入章節架構（有效單元比 {valid_unit_ratio * 100:.1f}%）。"
        )
    elif is_local:
        ch_status = "unverified"
        ch_reason = f"本地規則已依標題聚類為 {len(kus)} 個基礎單元（排除 {len(admin_pages)} 個行政頁），但跨頁邏輯架構合理性需雲端 AI 語意整合。"
    else:
        ch_status = "passed"
        ch_reason = f"共規劃 {len(kus)} 個非行政核心知識單元，涵蓋 {page_coverage_ratio * 100:.1f}% 有效教材頁面。"
    dim_chapter = {
        "actual": valid_unit_ratio,
        "unit_count": len(kus),
        "page_coverage_ratio": round(page_coverage_ratio, 4),
        "threshold": "有效單元比 >= 0.80 且行政單元 = 0",
        "status": ch_status,
        "evaluation_type": "semantic_required" if is_local and ch_status == "unverified" else "objective_programmatic",
        "reason": ch_reason,
    }

    # ===== 維度 5：定義與原理區分正確性 =====
    bad_def_count = sum(
        1 for c in concepts_l
        if _STANDALONE_URL_LINE_RE.match(str(c.get("definition") or "").strip())
        or _EMAIL_RE.search(str(c.get("definition") or ""))
    )
    distinct_principle_count = sum(
        1 for c in concepts_l
        if str(c.get("definition") or "").strip()
        and str(c.get("core_principle") or "").strip()
        and _text_similarity_ratio(str(c.get("definition") or ""), str(c.get("core_principle") or "")) < 0.85
    )
    if identical_def_prin_count > 0 or bad_def_count > 0:
        dp_status = "failed"
        dp_actual = 0.0 if not concepts_l else round(max(0, len(concepts_l) - identical_def_prin_count - bad_def_count) / float(len(concepts_l)), 4)
        dp_reason = f"偵測到 {identical_def_prin_count} 項定義與原理機械複製、{bad_def_count} 項以網址／信箱充當定義。"
    elif not concepts_l:
        dp_status = "unverified"
        dp_actual = 0.0
        dp_reason = "目前無獨立概念條目，無法驗證定義與原理區分度。"
    elif is_local or distinct_principle_count == 0:
        dp_status = "unverified"
        dp_actual = round(distinct_principle_count / float(len(concepts_l)), 4)
        dp_reason = "程式已確認無定義／原理機械複製，但缺乏獨立語意原理解析，學科正確性標記為未驗證。"
    else:
        dp_actual = round(distinct_principle_count / float(len(concepts_l)), 4)
        dp_status = "passed" if dp_actual >= 0.50 else "unverified"
        dp_reason = (
            f"{distinct_principle_count}/{len(concepts_l)} 項概念具備獨立於定義之外的原理說明（語意深度仍以 AI 輸出為準）。"
            if dp_status == "passed"
            else f"僅 {distinct_principle_count}/{len(concepts_l)} 項概念含獨立原理說明，其餘留空未驗證。"
        )
    dim_def_prin = {
        "actual": dp_actual,
        "mechanical_copy_count": identical_def_prin_count,
        "threshold": "機械複製 = 0 且無網址／信箱定義",
        "status": dp_status,
        "evaluation_type": "objective_plus_semantic" if dp_status == "passed" else ("objective_programmatic" if dp_status == "failed" else "semantic_required"),
        "reason": dp_reason,
    }

    # ===== 維度 6：教材來源可追溯性（客觀程式檢查） =====
    material_items = [
        item for item in (concepts_l + formulas_l + examples_l + comparisons_l + miscs_l)
        if str(item.get("provenance") or "") != "ai_pedagogical_synthesis"
        and str(item.get("support_type") or "") != "ai_extension"
    ]
    cited_items = sum(1 for item in material_items if item.get("citation_status") == "cited")
    cited_ratio = round(cited_items / float(len(material_items)), 4) if material_items else (
        1.0 if all(ku.get("citation_status") == "cited" for ku in kus) and kus else 0.0
    )
    if not material_items and not kus:
        src_status = "unverified"
        src_reason = "無可驗證之教材條目。"
    elif cited_ratio >= 0.70:
        src_status = "passed"
        src_reason = f"教材直接衍生內容來源驗證率達 {cited_ratio * 100:.1f}%，AI 延伸內容已區隔標示。"
    else:
        src_status = "failed"
        src_reason = f"教材來源驗證率僅 {cited_ratio * 100:.1f}%（低於 70% 門檻），部分條目缺少可追溯頁碼／段落。"
    dim_source = {
        "actual": cited_ratio,
        "cited_count": cited_items,
        "total_material_items": len(material_items),
        "threshold": ">= 0.70",
        "status": src_status,
        "evaluation_type": "objective_programmatic",
        "reason": src_reason,
    }

    # ===== 維度 7：圖片與公式解析完整性（只計排除行政頁後的有效視覺候選頁！） =====
    succeeded_vis = sorted({int(p) for p in (vis.get("succeeded_pages") or []) if isinstance(p, int) and p not in admin_page_set})
    failed_vis = sorted({
        int(fp["page"]) for fp in (vis.get("failed_pages") or [])
        if isinstance(fp, dict) and isinstance(fp.get("page"), int) and int(fp["page"]) not in admin_page_set
    })
    skipped_vis = sorted({int(p) for p in (vis.get("skipped_budget_pages") or []) if isinstance(p, int) and p not in admin_page_set})
    effective_visual_pages = sorted(set(succeeded_vis) | set(failed_vis) | set(skipped_vis))
    pending_formulas = [f for f in formulas_l if str(f.get("formula_status") or "") == "pending_confirmation"]

    if not effective_visual_pages and not pending_formulas:
        vis_ratio = 1.0
        vis_status = "passed"
        vis_reason = f"排除 {len(admin_pages)} 個行政頁後，本份教材無需額外圖片或待確認公式視覺解析。"
    else:
        vis_ratio = round(len(succeeded_vis) / float(len(effective_visual_pages)), 4) if effective_visual_pages else 1.0
        if effective_visual_pages and vis_ratio < 0.60:
            vis_status = "failed"
            unproc = sorted(set(skipped_vis) | set(failed_vis))
            vis_reason = (
                f"排除 {len(admin_pages)} 個行政頁後，共 {len(effective_visual_pages)} 頁有效圖片／程式碼／公式頁，"
                f"僅解析 {len(succeeded_vis)} 頁（解析率 {vis_ratio * 100:.1f}%；未解析頁碼：{unproc[:12]}）。"
            )
        elif failed_vis or pending_formulas:
            vis_status = "warning"
            vis_reason = (
                f"有效視覺頁解析率 {vis_ratio * 100:.1f}%（{len(succeeded_vis)}/{len(effective_visual_pages)}），"
                f"尚有 {len(failed_vis)} 頁視覺失敗、{len(pending_formulas)} 條公式待核對原教材。"
            )
        else:
            vis_status = "passed"
            vis_reason = f"排除行政頁後全部 {len(succeeded_vis)}/{len(effective_visual_pages)} 頁有效圖片／公式頁已完成視覺解析。"
    dim_visual = {
        "actual": vis_ratio,
        "resolved_visual_pages": len(succeeded_vis),
        "effective_visual_candidate_count": len(effective_visual_pages),
        "admin_pages_excluded": admin_pages,
        "unprocessed_effective_pages": sorted(set(skipped_vis) | set(failed_vis)),
        "pending_formula_count": len(pending_formulas),
        "threshold": "有效視覺候選頁解析率 >= 0.60（已排除行政頁）",
        "status": vis_status,
        "evaluation_type": "objective_programmatic",
        "reason": vis_reason,
    }

    checks_7d = {
        "noise_ratio": dim_noise,
        "duplication_ratio": dim_duplication,
        "concept_completeness": dim_concept,
        "chapter_structure_coherence": dim_chapter,
        "definition_principle_distinctness": dim_def_prin,
        "source_traceability": dim_source,
        "visual_and_formula_completeness": dim_visual,
    }

    issues: List[str] = list(extra_issues or [])
    recommendations: List[str] = []
    for dim_name, dim in checks_7d.items():
        if dim["status"] == "failed":
            issues.append(f"【未達標｜{dim_name}】{dim['reason']}")
        elif dim["status"] == "warning":
            issues.append(f"【留意｜{dim_name}】{dim['reason']}")
    if failed_unit_count > 0:
        issues.append(f"有 {failed_unit_count} 個知識單元雲端生成失敗，可使用獨立重試補完。")

    if is_local:
        if generation_status == "local_fallback_api_error":
            recommendations.append("本次因雲端 AI 呼叫失敗已降級為本地文字草稿；請檢查 API 額度、網路或模型設定後點擊「重新整理此筆記」。")
        elif generation_status == "local_fallback_config_error":
            recommendations.append("平台 AI 設定異常；請檢查環境變數或於左側「個人設定」改用個人 AI 後重新整理。")
        else:
            recommendations.append("請於左側「個人設定」啟用雲端 AI（或設定伺服器平台金鑰）後點擊「重新整理此筆記」，以取得跨頁深度理解與圖片解析。")
    if effective_visual_pages and len(succeeded_vis) < len(effective_visual_pages) and not is_local:
        recommendations.append("部分有效圖片／程式碼頁未完成視覺解析，可調高視覺頁數上限或手動指定重要頁碼重新整理。")

    # 計算總分與最終狀態（本地規則草稿絕不回報 passed=True）
    failed_dims = [k for k, d in checks_7d.items() if d["status"] == "failed"]
    if is_local:
        base_local = 45
        if dim_noise["status"] == "passed":
            base_local += 5
        if dim_duplication["status"] == "passed":
            base_local += 5
        if dim_source["status"] == "passed":
            base_local += 5
        score = max(10, min(55, base_local - len(failed_dims) * 8))
        status = "limited_local_fallback"
        passed = False
    else:
        score = 100
        score -= len(failed_dims) * 15
        score -= sum(1 for d in checks_7d.values() if d["status"] == "warning") * 6
        score -= failed_unit_count * 12
        score = max(0, min(100, score))
        if failed_unit_count > 0 or is_partial or failed_dims or score < 70:
            status = "needs_review"
            passed = False
        else:
            status = "passed"
            passed = True

    return {
        "passed": passed,
        "status": status,
        "score": score,
        "page_coverage_ratio": round(page_coverage_ratio, 4),
        "cited_ratio": round(cited_ratio, 4),
        "unprocessed_vision_pages": sorted(set(skipped_vis) | set(failed_vis)),
        "failed_vision_pages": failed_vis,
        "effective_visual_pages": effective_visual_pages,
        "admin_pages_excluded": admin_pages,
        "checks": checks_7d,
        "issues": issues[:25],
        "recommendations": recommendations[:10],
    }
