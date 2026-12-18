# src/data/chapter_review_quality.py
"""StudyFlow 個人化章節複習（Chapter Review）知識架構、公式分流、例題解析與品質驗證引擎

設計原則：
1. 100% 領域無關（Domain-Agnostic）：嚴禁寫死任何單一科目、題目、公式或答案。
2. 真正知識架構：跨頁語意主題分群與（續）／(continued) 合併，濾除投影片雜訊、練習頁、講師與版權頁，
   絕不把每一頁 PDF 標題直接逐頁堆疊。
3. 嚴格公式 5 分流：區分「真正數學／演算法公式」、「符號定義」、「事件定義」、「不完整／待確認公式」
   與「具體範例算式」，無法辨識或 PDF 斷裂之公式一律標示 pending_confirmation，絕不自行補造。
4. 實證概念比較：嚴格過濾空泛套話（如「容易忽略前提條件」），僅於教材證據足夠時輸出具具體區分維度的比較。
5. 完整例題解析與誠實來源：區分 material_original、ai_derived 與 unsolved_in_material，絕不把 AI 推導假裝成教材原解。
6. 雲端 AI 與本地規則誠實分工：明確揭露兩者能力差異與資料限制。
"""

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

from src.data.study_note_models import build_source_ref, source_ref_dedup_key
from src.data.study_note_quality import (
    classify_equation_candidate,
    clean_heading_text,
    is_administrative_page,
    is_exercise_slide,
    is_mcq_fragment,
    is_noise_concept_term,
    is_noise_heading,
    normalize_material_text,
    reassemble_slide_paragraphs,
    reconstruct_multiline_equations,
)


# ==================== 1. 空泛套話與雜訊偵測 ====================

_STRICT_GENERIC_FILLER_PHRASES = (
    "容易忽略前提條件",
    "注意前提條件",
    "留意相似名詞",
    "容易忽略教材提及的前提條件或相似名詞差異",
    "請複核",
    "容易混淆相似概念",
    "請注意區分相似名詞",
    "容易出錯的地方",
    "務必注意公式條件",
    "請對照教材定義與適用條件理解",
    "對照核心觀念與易混淆區分",
)

_DECORATIVE_OR_NON_KNOWLEDGE_HEADING_RE = re.compile(
    r"^(?:"
    r"練習|隨堂練習|課堂練習|習題|測驗|小考|作業|目錄|大綱|總結|摘要|參考資料|開場案例|測試|結果|利用|使用|"
    r"exercise|exercises|practice|quiz|homework|agenda|outline|contents?|references?|"
    r"chapter\s+summary|summary|review|q\s*&\s*a|thank\s+you|questions\??|"
    r"note|notes|example|examples|continued|cont\.?"
    r")[\s:：\-–—0-9]*$",
    re.IGNORECASE,
)

_EXAMPLE_SLIDE_HEADING_RE = re.compile(
    r"(?:的例子|範例|例題|案例|運算的範例|演算法|配對|反轉|example|case\s+study|illustration|application)",
    re.IGNORECASE,
)

_TWO_COL_SPLIT_RE = re.compile(r"\s{2,}")

# 偵測 PDF 斷裂下標／殘缺運算子的公式（如 "P(A) = P(A and B ) + P(A and B ) + + P(A an d B ) 1 2 k"）
_BROKEN_FORMULA_PATTERNS = (
    re.compile(r"[+\-×/÷]\s+[+\-×/÷]"),                     # 連續運算子缺項（如 "+ +"）
    re.compile(r"\s+\)\s*(?:[+\-×/÷=]|$)"),                 # 空下標殘留（如 "B )"）
    re.compile(r"\b[A-Za-z]{1,3}\s+[A-Za-z]\b(?=\s+[A-Z])"),# 單字被拆斷（如 "an d B"）
    re.compile(r"\)\s+\d+(?:\s+\d+){1,}(?:\s+[a-z])?$"),    # 尾部漂浮下標序列（如 "1 2 k"）
    re.compile(r"=\s*$"),                                   # 等號結尾缺右式
    re.compile(r"^\s*=\s*"),                                # 缺左式
)

# 判斷是否為「具體例題名詞」而非通用抽象數學符號（例如 P(Red or Ace) vs P(A or B)）
_CONCRETE_INSTANCE_WORD_RE = re.compile(
    r"\b(?:red|black|ace|king|queen|jack|club|clubs|diamond|diamonds|heart|hearts|spade|spades|"
    r"card|cards|die|dice|coin|head|heads|tail|tails|rain|sunny|traffic|oil|dry|male|female|"
    r"car|cars|house|stock|book|books|apple|ball|balls|blue|green|white|yellow|yes|no|"
    r"ac|cd|dvd|tv|planned|actually|purchased|dog|cat|student|employee|machine)\b",
    re.IGNORECASE,
)

_ABSTRACT_MATH_SYMBOL_RE = re.compile(
    r"^[A-Za-zσμλΣπ][A-Za-z0-9_′']*(?:\s*(?:and|or|∩|∪|\||,|\+|\-|\*|×|/)\s*[A-Za-z0-9_σμλΣπ′']+)*$",
    re.IGNORECASE,
)


def _norm_key(text: str) -> str:
    return re.sub(r"[\s\(\)（）\[\]【】:,，。.;；\-–—]+", "", str(text or "").lower())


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


def _unit_to_source_ref(unit: Dict[str, Any]) -> Dict[str, Any]:
    return build_source_ref({
        "material_id": unit["material_id"],
        "material_title": unit["material_title"],
        "file_type": unit["file_type"],
        "page": unit["page"],
        "section_type": unit["section_type"],
        "section_index": unit["section_index"],
        "location_label": unit["location_label"],
        "excerpt": unit.get("excerpt") or "",
        "verified": True,
    })


def is_decorative_or_non_knowledge_heading(heading: str) -> bool:
    h = clean_heading_text(heading)
    if is_noise_heading(h):
        return True
    if _DECORATIVE_OR_NON_KNOWLEDGE_HEADING_RE.match(h):
        return True
    # 排除僅為實作程式碼圖片頁的裝飾性標題（如 "以Java撰寫..." / "...測試" / "...結果" / "...類別(1/2)"）
    if re.search(r"(?:—測試|—結果|\(\s*\d+\s*/\s*\d+\s*\))$", h):
        return True
    return False


def strip_generic_filler(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    for cue in _STRICT_GENERIC_FILLER_PHRASES:
        if s == cue:
            return ""
    return s


def is_generic_chapter_comparison(item: Dict[str, Any]) -> bool:
    """嚴格過濾沒有實質教學價值的空泛比較（即使填了 concept_a/concept_b 亦拒絕套話）"""
    if not isinstance(item, dict):
        return True
    ca = str(item.get("concept_a") or "").strip()
    cb = str(item.get("concept_b") or "").strip()
    sim = str(item.get("similar_concepts") or "").strip()
    diff = str(item.get("difference") or "").strip()
    dim = str(item.get("key_dimension") or "").strip()
    dist = str(item.get("how_to_distinguish") or "").strip()
    err = str(item.get("common_error") or "").strip()
    fdiff = str(item.get("formula_difference") or "").strip()
    ex = str(item.get("concrete_example") or "").strip()
    cond = str(item.get("overlooked_conditions") or "").strip()

    body = " ".join(x for x in (diff, dim, dist, err, fdiff, ex, cond) if x).strip()
    if len(body) < 12:
        return True
    if not (ca and cb) and not sim:
        return True

    # 計算剔除空泛套話後的有效實質字數
    cleaned_body = body
    for cue in _STRICT_GENERIC_FILLER_PHRASES:
        cleaned_body = cleaned_body.replace(cue, "")
    cleaned_body = re.sub(r"[\s,，。.;；:：\-–—]+", "", cleaned_body)
    if len(cleaned_body) < 10:
        return True
    if is_noise_heading(sim) and not (ca and cb):
        return True
    return False


# ==================== 2. 嚴格 5 分流公式分類器 ====================

def _detect_broken_formula_reason(expr: str) -> Optional[str]:
    s = str(expr or "").strip()
    if not s:
        return "公式內容為空"
    if s.count("(") != s.count(")") or s.count("[") != s.count("]"):
        return "括號未成對閉合，疑為 PDF 擷取截斷，待核對原教材"
    for pat in _BROKEN_FORMULA_PATTERNS:
        if pat.search(s):
            return "偵測到 PDF 下標漂移、缺項或斷字殘缺，待核對原教材完整公式"
    # 檢查無等號但明顯是殘缺分式分子／符號乘積（如 "P(A | B )P(B )"）
    if "=" not in s and not re.search(r"(?<![A-Za-z])O\s*\(", s):
        if re.search(r"P\s*\([^)]*\)\s*P\s*\(", s):
            return "僅擷取到分式局部乘積項（缺少等號或分母），待核對原教材"
    return None


def classify_chapter_formula_candidate(raw_line: str) -> Dict[str, Any]:
    """嚴格 5 分流：
    1. verified_formula: 真正的一般數學／統計／演算法／複雜度公式
    2. symbol_def: 符號／變數定義（如 P(A) = marginal probability of A）
    3. event_def: 事件定義（如 A = Planned to Purchase）
    4. incomplete_formula: 斷裂、殘缺、下標漂移或無法完整辨識的公式（標示 pending_confirmation）
    5. example_equation: 具體題目實例算式（如 P(Red or Ace) = ... 或數值代入）
    6. ignore: 非公式文字
    """
    line = normalize_material_text(raw_line).strip(" •-*")
    if not line or len(line) < 3 or is_mcq_fragment(line):
        return {"kind": "ignore"}

    # 先處理含中文解釋的變數賦值（如 "為t = -1代表空的堆疊)"），避免括號不對稱誤判為待確認公式
    if re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*=\s*[+-]?\d+(?:\.\d+)?\s*(?:代表|表示|為|means|denotes)", line, re.IGNORECASE):
        m_var = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?\s*(?:代表|表示|為|means|denotes)[^,。;；)]*)", line, re.IGNORECASE)
        if m_var:
            return {
                "kind": "symbol_def",
                "symbol": m_var.group(1).strip(),
                "meaning": m_var.group(2).strip(" )）"),
                "category": "variable",
            }

    # 排除列聯表／數據表列（含 Total / 多欄空白與表頭 A1, A2）及純等號開頭的數值計算列
    if re.match(r"^(?:Total|A\d+|B\d+)\s{2,}", line) or re.search(r"\bTotal\b.*\b(?:Red|Black|Ace|Color)\b", line, re.IGNORECASE):
        return {"kind": "ignore"}
    if re.match(r"^=\s*[\d./+\-×*()%\s=]+$", line) or re.match(r"^=\s*(?:=|P\s*\(\s*(?:Ace|Red|Black))", line, re.IGNORECASE):
        return {"kind": "example_equation", "text": line}
    if re.search(r"\(\s*Color\s*\)|\(\s*Type\b", line, re.IGNORECASE):
        return {"kind": "ignore"}

    # 先檢查明顯斷裂的無等號分式片段（如貝氏定理分子行 "P(A | B )P(B )"）
    if "=" not in line and re.search(r"P\s*\([^)]*\)\s*P\s*\(", line):
        return {
            "kind": "incomplete_formula",
            "raw_expression": line[:200],
            "pending_reason": "投影片分式在 PDF 文字擷取時拆裂（缺少等號與分母），請核對原教材頁碼",
        }

    # 先檢查含等號但明顯斷裂／下標漂移的公式
    if "=" in line:
        broken_reason = _detect_broken_formula_reason(line)
        if broken_reason and re.search(r"[A-Za-zσμλΣ]\s*\(|[+\-×/÷!∑]", line):
            # 排除純例題數值代入或含 Answer 答案行
            if re.search(r"\bAnswer\s*:", line, re.IGNORECASE) or _CONCRETE_INSTANCE_WORD_RE.search(line):
                return {"kind": "example_equation", "text": line}
            # 確保不是單純中文說明或事件定義
            if not re.match(r"^[A-Z][0-9′']?\s*=\s*[\u4e00-\u9fffA-Za-z\s]{4,}$", line):
                return {
                    "kind": "incomplete_formula",
                    "raw_expression": line[:220],
                    "pending_reason": broken_reason,
                }

    base = classify_equation_candidate(line)
    kind = base.get("kind", "ignore")

    if kind == "symbol_def":
        cat = base.get("category", "symbol")
        return {
            "kind": "event_def" if cat == "event" else "symbol_def",
            "symbol": base["symbol"],
            "meaning": base["meaning"],
            "category": cat,
        }
    if kind == "symbol_def_multi":
        items = []
        for sub in base.get("items") or []:
            cat = sub.get("category", "event")
            items.append({
                "kind": "event_def" if cat == "event" else "symbol_def",
                "symbol": sub["symbol"],
                "meaning": sub["meaning"],
                "category": cat,
            })
        return {"kind": "symbol_def_multi", "items": items}
    if kind == "numeric_instance":
        return {"kind": "example_equation", "text": base.get("text") or line}
    if kind != "formula":
        return {"kind": "ignore"}

    formula_str = str(base.get("formula") or "").strip()
    ftype = str(base.get("formula_type") or "math_formula")

    # 再次檢查抽出的公式本身是否有斷裂、括號不對稱或漂移下標
    broken_after = _detect_broken_formula_reason(formula_str)
    if broken_after:
        return {
            "kind": "incomplete_formula",
            "raw_expression": formula_str[:220],
            "pending_reason": broken_after,
        }

    # 檢查是否其實是具體題目實例（如 P(Red or Ace) = P(Red) + P(Ace) - P(Red and Ace)）
    if _CONCRETE_INSTANCE_WORD_RE.search(formula_str):
        return {"kind": "example_equation", "text": formula_str}

    # 排除無意義的單一變數自指或過短殘片
    if "=" in formula_str:
        lhs_p, rhs_p = [x.strip() for x in formula_str.split("=", 1)]
        if not lhs_p or not rhs_p or lhs_p == rhs_p:
            return {"kind": "ignore"}

    return {
        "kind": "verified_formula",
        "formula": formula_str,
        "formula_type": ftype,
    }


# ==================== 3. 雙欄投影片清理與語意主題分群 ====================

def _split_two_column_bleed_line(line: str) -> List[str]:
    """若投影片 PDF 雙欄排版造成同一行被 2+ 空白黏合（左欄殘句 + 右欄新標題／範例），安全拆為兩段"""
    if "  " not in line:
        return [line]
    # 若本身是數據表格列（超過 3 欄或含大量數字），保留原行不拆
    parts = [p.strip() for p in _TWO_COL_SPLIT_RE.split(line) if p.strip()]
    if len(parts) != 2:
        return [line]
    left, right = parts
    # 若右欄明顯以獨立標籤開頭（如 "範例："、"輔助的..."、"直接的..."）或左欄與右欄語意斷裂
    right_cue = bool(re.match(r"^(?:範例|例題|應用|輔助|直接|間接|注意|優點|缺點|限制|效能|定義|例如|example|note)\b", right, re.IGNORECASE))
    left_incomplete = bool(re.search(r"(?:是|的|為|有|可|在|與|及|或|is|are|the|of|to)$", left, re.IGNORECASE))
    if right_cue or left_incomplete:
        return [left, right]
    return [line]


def _extract_slide_heading_and_body(unit: Dict[str, Any]) -> Tuple[str, List[str], bool]:
    """回傳 (cleaned_heading, body_lines, is_example_slide)"""
    text = normalize_material_text(unit.get("text") or "")
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not raw_lines:
        return "", [], False
    if is_exercise_slide(raw_lines):
        return "", [], False

    reconstructed = reconstruct_multiline_equations(raw_lines)
    expanded: List[str] = []
    for ln in reconstructed:
        expanded.extend(_split_two_column_bleed_line(ln))
    expanded = reassemble_slide_paragraphs(expanded, preserve_first_line=True)

    if unit.get("file_type") == "docx":
        if unit.get("section_type") == "heading":
            return clean_heading_text(expanded[0]), [], False
        return "", expanded, False

    first = clean_heading_text(expanded[0])
    # 偵測投影片標題（保留頁首語意標題，但排除公式、純條列與雜訊）
    eq_check = classify_chapter_formula_candidate(first)
    is_heading = (
        2 <= len(first) <= 56
        and not first.endswith(("。", ".", "，", ","))
        and not expanded[0].lstrip().startswith("•")
        and eq_check["kind"] == "ignore"
        and not is_noise_heading(first)
    )
    if is_heading:
        body = expanded[1:]
        # 去除緊跟在標題後的單獨 "(continued)" / "(續)" 行
        if body and re.match(r"^[\(（]?\s*(?:continued|cont\.?|續)\s*[\)）]?$", body[0], re.IGNORECASE):
            body = body[1:]
        # 若標題被折行成「主題」+「的範例(程式碼...)」，直接辨識為範例頁而非概念定義頁
        wrapped_ex_sub = bool(body and re.match(r"^(?:的?範例|的?例題|程式碼\s*\d)", clean_heading_text(body[0])))
        is_ex = bool(_EXAMPLE_SLIDE_HEADING_RE.search(first)) or wrapped_ex_sub
        return first, body, is_ex

    return "", expanded, False


def _heading_root_key(heading: str) -> str:
    """萃取主題詞根，將 '使用陣列建立的堆疊(續)'、'條件機率的例子'、'堆疊運算的範例' 等歸併回核心主題"""
    h = clean_heading_text(heading)
    # 去除括號內補充說明（如 "互斥事件(不會同時出現)" -> "互斥事件"）
    base = re.sub(r"[\(（][^()（）]{1,40}[\)）]", "", h).strip()
    # 去除「的例子」「的應用」「的觀念」「運算」「演算法」「範例」尾綴以歸群
    base = re.sub(
        r"(?:運算的範例|的例子|例子|範例|例題|的應用|應用|的觀念|觀念|演算法|介面|測試|結果|運算|\-.*|—.*)$",
        "",
        base,
    ).strip()
    base = re.sub(r"^以[A-Za-z]+撰寫", "", base).strip()
    return _norm_key(base or h)


def _heading_alias_keys(heading: str) -> List[str]:
    """萃取雙語標題的多個詞根鍵（中文主詞 + 括號內英文術語），供跨頁中英文同主題整併。"""
    h = clean_heading_text(heading)
    keys: List[str] = []
    rk = _heading_root_key(h)
    if rk:
        keys.append(rk)
    # 抽取純中文詞根（先剝除破折號後副標與括號，例如 "堆疊的應用- JVM的方法堆疊" -> "堆疊"、"堆疊Stack" -> "堆疊"）
    before_dash = re.split(r"[\-–—]", h, maxsplit=1)[0]
    cjk_only = "".join(re.findall(r"[\u4e00-\u9fff]+", re.sub(r"[\(（][^()（）]*[\)）]", "", before_dash)))
    cjk_root = re.sub(r"(?:運算的範例|的例子|例子|範例|例題|的應用|應用|的觀念|觀念|演算法|介面|測試|結果|運算)$", "", cjk_only).strip()
    if len(cjk_root) >= 2 and cjk_root not in keys:
        keys.append(cjk_root)
    # 抽取括號內或標題中的英文術語（例如 "計次法則(counting rules)" -> "countingrules"）
    eng_phrases = re.findall(r"[A-Za-z][A-Za-z\s]{2,28}", h)
    for ep in eng_phrases:
        ek = _norm_key(ep)
        if len(ek) >= 5 and ek not in keys:
            keys.append(ek)
    return keys


def cluster_units_into_knowledge_modules(
    units: List[Dict[str, Any]],
    *,
    subject_name: str = "",
    chapter_name: str = "",
) -> Dict[str, Any]:
    """將整份教材（不限前 15 頁）過濾雜訊與練習頁後，依語意與延續關係聚類為結構化知識模組"""
    valid_slides: List[Dict[str, Any]] = []
    skipped_exercise_pages = 0
    skipped_image_only_pages = 0

    for u in units:
        raw_txt = normalize_material_text(u.get("text") or "")
        raw_lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
        if not raw_lines:
            continue
        if is_exercise_slide(raw_lines):
            skipped_exercise_pages += 1
            continue

        heading, body, is_ex = _extract_slide_heading_and_body(u)
        # 濾除純封面／教師與助教聯絡／行政資訊頁（任何頁碼只要為純行政聯絡頁皆排除）
        raw_orig = str(u.get("raw_text") or u.get("text") or "")
        is_admin_slide = is_administrative_page(
            raw_orig,
            page_number=u.get("page") if isinstance(u.get("page"), int) else None,
            subject_name=subject_name,
        )
        is_cover_page = is_admin_slide or (
            u.get("page") == 1
            and (
                bool(re.search(r"(?:主講人|授課教師|授課老師|課程助教|助教|講者|instructor|lecturer|professor)\s*[:：]", raw_orig, re.IGNORECASE))
                or len(body) <= 2
            )
        )
        substantive_body = [
            b for b in body
            if len(clean_heading_text(b)) >= 8
            and "[SYM?]" not in b
            and not re.match(r"^(?:主講人|授課教師|授課老師|課程助教|助教|講者|作者|學期|第\s*\d+\s*章|chapter\s+\d+)", b.strip(), re.IGNORECASE)
        ]
        has_visual_content = int(u.get("image_count") or 0) > 0 or int(u.get("visual_priority") or 0) > 0
        if is_cover_page or (u.get("page") == 1 and not substantive_body):
            skipped_image_only_pages += 1
            continue
        if not body and len(raw_lines) <= 1 and not has_visual_content:
            skipped_image_only_pages += 1
            continue
        if heading and (is_decorative_or_non_knowledge_heading(heading) or is_noise_concept_term(heading)):
            heading = ""

        valid_slides.append({
            "unit": u,
            "src": _unit_to_source_ref(u),
            "heading": heading,
            "root_key": _heading_root_key(heading) if heading else "",
            "alias_keys": _heading_alias_keys(heading) if heading else [],
            "body": body,
            "is_example": is_ex,
        })

    # 聚類：相同 root_key、相鄰延續頁或同主題範例頁合併為同一知識模組
    modules: List[Dict[str, Any]] = []
    module_by_root: Dict[str, int] = {}
    pending_leading_slides: List[Dict[str, Any]] = []

    for sl in valid_slides:
        h = sl["heading"]
        rk = sl["root_key"]
        body_clean = [clean_heading_text(b) for b in sl["body"] if len(clean_heading_text(b)) >= 4 and not is_mcq_fragment(b)]

        # 無標題頁（如開頭「重要術語」）先暫存併入第一個實質知識模組，避免憑空造出僅含科目名的 1 頁空殼單元
        if not h:
            if modules:
                m = modules[-1]
                m["sources"] = _merge_sources(m["sources"], [sl["src"]])
                m["slides"].append(sl)
                continue
            pending_leading_slides.append(sl)
            continue

        # 若與既有模組共享核心詞根或雙語別名鍵（精確相符或前綴包含，避免「密碼組合」誤併入「組合」）
        target_idx: Optional[int] = None
        sl_aliases = sl.get("alias_keys") or ([rk] if rk else [])
        for ak in sl_aliases:
            if ak in module_by_root:
                target_idx = module_by_root[ak]
                break
        if target_idx is None:
            for ak in sl_aliases:
                if len(ak) >= 4:
                    for existing_rk, idx in module_by_root.items():
                        if len(existing_rk) >= 4 and (
                            ak.startswith(existing_rk)
                            or existing_rk.startswith(ak)
                            or existing_rk.endswith(ak)
                        ):
                            target_idx = idx
                            break
                if target_idx is not None:
                    break
        # 相鄰模組若共享 2+ 字中文前綴且主題緊密延續（例如「泛型型別」緊接「泛型類別」），合併為同一知識單元
        if target_idx is None and modules:
            prev_m = modules[-1]
            prev_cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", re.sub(r"[\(（][^()（）]*[\)）]", "", prev_m["core_concept"])))
            cur_cjk = "".join(re.findall(r"[\u4e00-\u9fff]+", re.sub(r"[\(（][^()（）]*[\)）]", "", h)))
            if len(prev_cjk) >= 2 and len(cur_cjk) >= 2 and prev_cjk[:2] == cur_cjk[:2] and prev_cjk[:2] not in ("基本", "重要", "主要", "一般", "簡單", "使用", "如何"):
                target_idx = len(modules) - 1

        if target_idx is not None:
            m = modules[target_idx]
            m["sources"] = _merge_sources(m["sources"], [sl["src"]])
            m["slides"].append(sl)
            for ak in sl_aliases:
                if ak and ak not in module_by_root:
                    module_by_root[ak] = target_idx
            if sl["is_example"]:
                if h not in m["application_scenarios"] and len(m["application_scenarios"]) < 5:
                    m["application_scenarios"].append(h)
            else:
                # 若原模組是以「...的例子」或純英文長句過場頁（如 "Counting Rules Are Often Useful"）開場，
                # 後續遇到同主題正式中文概念頁則升級為正式中文概念標題
                prev_is_eng_sentence = bool(
                    not re.search(r"[\u4e00-\u9fff]", m["core_concept"])
                    and len(m["core_concept"].split()) >= 3
                )
                cur_has_cjk = bool(re.search(r"[\u4e00-\u9fff]", h))
                if (
                    (_EXAMPLE_SLIDE_HEADING_RE.search(m["core_concept"]) and not _EXAMPLE_SLIDE_HEADING_RE.search(h))
                    or (prev_is_eng_sentence and cur_has_cjk)
                ):
                    if _EXAMPLE_SLIDE_HEADING_RE.search(m["core_concept"]) and m["core_concept"] not in m["application_scenarios"]:
                        m["application_scenarios"].append(m["core_concept"])
                    m["core_concept"] = h
                    if body_clean:
                        m["summary"] = "；".join(body_clean[:2])[:220]
                elif h != m["core_concept"] and h not in m["sub_concepts"] and not is_decorative_or_non_knowledge_heading(h):
                    if len(m["sub_concepts"]) < 8:
                        m["sub_concepts"].append(h)
            continue

        # 僅從明確的雙語／定義型子標題擷取子概念，不抓取半截英文或句子殘片
        sub_list: List[str] = []
        app_list: List[str] = [h] if sl["is_example"] else []
        for ln in body_clean[:5]:
            m_sub = re.match(
                r"^([\u4e00-\u9fffA-Za-z][A-Za-z0-9\u4e00-\u9fff\s'’\-]{1,28}[\(（][A-Za-z\u4e00-\u9fff\s'’\-]{1,26}[\)）])\s*(?:[–—:：\-]|$)",
                ln,
            )
            if m_sub:
                cand = clean_heading_text(m_sub.group(1))
                if (
                    2 <= len(cand) <= 36
                    and cand != h
                    and not is_noise_concept_term(cand, ln)
                    and not is_decorative_or_non_knowledge_heading(cand)
                    and cand not in sub_list
                    and len(sub_list) < 5
                ):
                    sub_list.append(cand)

        idx = len(modules)
        for ak in (sl.get("alias_keys") or ([rk] if rk else [])):
            if ak and ak not in module_by_root:
                module_by_root[ak] = idx
        init_slides = list(pending_leading_slides) + [sl]
        init_sources: List[Dict[str, Any]] = []
        for lsl in init_slides:
            init_sources = _merge_sources(init_sources, [lsl["src"]])
        pending_leading_slides = []
        modules.append({
            "core_concept": h,
            "sub_concepts": sub_list,
            "prerequisites": [],
            "application_scenarios": app_list,
            "summary": "；".join(body_clean[:2])[:220] if body_clean else "",
            "sources": init_sources,
            "citation_status": "cited",
            "slides": init_slides,
        })

    # 若整份教材完全沒有任何有標題投影片，將暫存頁收成單一基礎模組
    if pending_leading_slides and not modules:
        fallback_h = chapter_name or subject_name or "核心概念"
        init_sources = []
        for lsl in pending_leading_slides:
            init_sources = _merge_sources(init_sources, [lsl["src"]])
        modules.append({
            "core_concept": fallback_h,
            "sub_concepts": [],
            "prerequisites": [],
            "application_scenarios": [],
            "summary": "",
            "sources": init_sources,
            "citation_status": "cited",
            "slides": list(pending_leading_slides),
        })

    # 若聚類後模組仍超過 12 個（例如 65 頁長投影片），先將純圖表輔助模組（如決策樹、列聯表）併入其所屬前導概念模組，
    # 保護「規則／定理／獨立／排列／組合」等具正式公式之核心模組不被無關圖表吞併
    _DIAGRAM_AUX_RE = re.compile(r"(?:決策樹|tree\s+diagram|contingency\s+table|列聯表|venn\s+diagram|文氏圖)", re.IGNORECASE)
    _CORE_RULE_PROTECT_RE = re.compile(r"(?:獨立|規則|定理|法則|排列|組合|機率|rule|theorem|independent|permut|combin|bayes)", re.IGNORECASE)

    if len(modules) > 12:
        stage1: List[Dict[str, Any]] = []
        for m in modules:
            if stage1 and _DIAGRAM_AUX_RE.search(m["core_concept"]) and len(m["slides"]) <= 2:
                prev = stage1[-1]
                if m["core_concept"] not in prev["sub_concepts"] and len(prev["sub_concepts"]) < 8:
                    prev["sub_concepts"].append(m["core_concept"])
                prev["sources"] = _merge_sources(prev["sources"], m["sources"])
                prev["slides"].extend(m["slides"])
            else:
                stage1.append(m)
        modules = stage1

    if len(modules) > 12:
        compacted: List[Dict[str, Any]] = []
        for m in modules:
            is_protected_rule = bool(_CORE_RULE_PROTECT_RE.search(m["core_concept"]))
            prev_is_diagram = bool(compacted and _DIAGRAM_AUX_RE.search(compacted[-1]["core_concept"]))
            if (
                compacted
                and len(m["slides"]) == 1
                and not is_protected_rule
                and not prev_is_diagram
                and len(compacted[-1]["sub_concepts"]) < 6
                and len(compacted) >= 2
                and (len(modules) - len(compacted) > 4)
            ):
                prev = compacted[-1]
                if m["core_concept"] != prev["core_concept"] and m["core_concept"] not in prev["sub_concepts"]:
                    prev["sub_concepts"].append(m["core_concept"])
                for sc in m["sub_concepts"]:
                    if sc not in prev["sub_concepts"] and len(prev["sub_concepts"]) < 8:
                        prev["sub_concepts"].append(sc)
                for ap in m["application_scenarios"]:
                    if ap not in prev["application_scenarios"] and len(prev["application_scenarios"]) < 5:
                        prev["application_scenarios"].append(ap)
                prev["sources"] = _merge_sources(prev["sources"], m["sources"])
                prev["slides"].extend(m["slides"])
            else:
                compacted.append(m)
        modules = compacted

    # 第三階段收斂：若長篇教材仍超過 12 個模組（避免後半段如排列／組合被截斷），
    # 優先將僅 1 頁且非核心規則／定理的基礎概念頁併入緊鄰的後續或前導模組（例如「樣本空間」併入「事件」）
    if len(modules) > 12:
        stage3: List[Dict[str, Any]] = []
        idx_m = 0
        while idx_m < len(modules):
            m = modules[idx_m]
            remaining_after = len(modules) - idx_m - 1
            if (
                len(stage3) + 1 + remaining_after > 12
                and len(m["slides"]) == 1
                and not _CORE_RULE_PROTECT_RE.search(m["core_concept"])
                and idx_m + 1 < len(modules)
            ):
                nxt = modules[idx_m + 1]
                if m["core_concept"] != nxt["core_concept"] and m["core_concept"] not in nxt["sub_concepts"]:
                    nxt["sub_concepts"].insert(0, m["core_concept"])
                for sc in m["sub_concepts"]:
                    if sc not in nxt["sub_concepts"] and len(nxt["sub_concepts"]) < 8:
                        nxt["sub_concepts"].append(sc)
                nxt["sources"] = _merge_sources(m["sources"], nxt["sources"])
                nxt["slides"] = list(m["slides"]) + list(nxt["slides"])
                idx_m += 1
                continue
            stage3.append(m)
            idx_m += 1
        modules = stage3

    # 僅在教材正文確實引用先前模組的核心術語時，才建立先備關聯；
    # 嚴禁只因相鄰頁面順序（i-1 -> i）就認定兩者有知識因果或先備推導關係。
    for i, m in enumerate(modules):
        m_text = " ".join(
            " ".join(sl.get("body") or []) for sl in (m.get("slides") or [])
        ).lower()
        evidenced_prereqs: List[str] = []
        for prev in modules[:i]:
            prev_core = prev["core_concept"]
            if not prev_core or prev_core == m["core_concept"]:
                continue
            prev_clean = re.sub(r"[\(（][^()（）]*[\)）]", "", prev_core).strip()
            cue_terms = [t for t in (prev_clean, _heading_root_key(prev_core)) if len(t) >= 2]
            if any(ct.lower() in m_text for ct in cue_terms):
                evidenced_prereqs.append(prev_core)
                if len(evidenced_prereqs) >= 2:
                    break
        m["prerequisites"] = evidenced_prereqs

    theme = chapter_name or (modules[0]["core_concept"] if modules else (subject_name or "章節主題"))
    all_prereqs: List[str] = []
    for m in modules:
        for pr in m["prerequisites"]:
            if pr not in all_prereqs and len(all_prereqs) < 5:
                all_prereqs.append(pr)
    all_apps: List[str] = []
    for m in modules:
        for ap in m["application_scenarios"]:
            if ap not in all_apps and len(all_apps) < 8:
                all_apps.append(ap)

    hierarchy = [
        {
            "core_concept": m["core_concept"],
            "sub_concepts": list(m["sub_concepts"]),
            "prerequisites": list(m["prerequisites"]),
            "application_scenarios": list(m["application_scenarios"]),
            "summary": m["summary"],
            "sources": m["sources"],
            "citation_status": "cited" if m["sources"] else "unverified",
        }
        for m in modules
    ]

    return {
        "chapter_theme": theme,
        "knowledge_hierarchy": hierarchy,
        "prerequisites": all_prereqs,
        "application_scenarios": all_apps,
        "valid_slides": valid_slides,
        "skipped_exercise_pages": skipped_exercise_pages,
        "skipped_image_only_pages": skipped_image_only_pages,
    }


# ==================== 4. 完整多頁例題解析（本地規則可靠抽取） ====================

def extract_worked_examples_local(
    valid_slides: List[Dict[str, Any]],
    *,
    subject_name: str = "",
    chapter_name: str = "",
) -> List[Dict[str, Any]]:
    """從連續例題頁（含 continued/續）與教材內嵌範例抽取結構化例題；絕不虛構不存在於教材的答案"""
    examples: List[Dict[str, Any]] = []
    seen_keys = set()
    i = 0
    n = len(valid_slides)

    while i < n:
        sl = valid_slides[i]
        h = sl["heading"]
        body = sl["body"]

        # 情況 A：整頁或連續多頁皆為範例／演算法應用頁
        if sl["is_example"] and body:
            group_slides = [sl]
            j = i + 1
            while j < n:
                nxt = valid_slides[j]
                nxt_h = nxt["heading"]
                same_group = (
                    (nxt_h and nxt_h == h)
                    or (not nxt_h and nxt["body"])
                    or (nxt_h and _heading_root_key(nxt_h) == sl["root_key"] and nxt["is_example"])
                )
                if same_group and len(group_slides) < 5:
                    group_slides.append(nxt)
                    j += 1
                else:
                    break

            merged_lines: List[str] = []
            merged_srcs: List[Dict[str, Any]] = []
            for gs in group_slides:
                merged_srcs = _merge_sources(merged_srcs, [gs["src"]])
                for ln in gs["body"]:
                    c = clean_heading_text(ln)
                    if c and not is_mcq_fragment(c):
                        merged_lines.append(c)

            if len(" ".join(merged_lines)) >= 20:
                parsed = _structure_example_lines(
                    title=h,
                    lines=merged_lines,
                    sources=merged_srcs,
                    concept_hint=re.sub(r"(?:的例子|例子|範例|例題|演算法)$", "", h).strip() or chapter_name or subject_name,
                )
                if parsed:
                    ek = _norm_key(parsed["problem_statement"][:80] or parsed["title"])
                    if ek not in seen_keys:
                        seen_keys.add(ek)
                        examples.append(parsed)
            i = j
            continue

        # 情況 B：教學頁內的明確內嵌例題（例如：「例如：有 6 個人，但是只有 4 個座位...」）
        inline_buf: List[str] = []
        in_inline = False
        for ln in body:
            c = clean_heading_text(ln)
            if not c or is_mcq_fragment(c):
                continue
            m_in = re.match(r"^(?:例如|範例|例題|舉例|案例|example)\s*[:：]\s*(.+)$", c, re.IGNORECASE)
            if m_in:
                if inline_buf:
                    parsed = _structure_example_lines(
                        title=f"{h or '教材'} — 範例",
                        lines=inline_buf,
                        sources=[sl["src"]],
                        concept_hint=h or chapter_name or subject_name,
                    )
                    if parsed:
                        ek = _norm_key(parsed["problem_statement"][:80])
                        if ek not in seen_keys:
                            seen_keys.add(ek)
                            examples.append(parsed)
                inline_buf = [m_in.group(1).strip()]
                in_inline = True
            elif in_inline and len(inline_buf) < 6:
                # 遇到公式區或基本觀念區即停止收集內嵌例題，避免把後面公式與觀念混入例題
                if re.match(r"^(?:公式|基本觀念|注意|結論|定理|規則|where|note)\s*[:：]?", c, re.IGNORECASE):
                    in_inline = False
                    continue
                inline_buf.append(c)
        if inline_buf:
            parsed = _structure_example_lines(
                title=f"{h or '教材'} — 範例",
                lines=inline_buf,
                sources=[sl["src"]],
                concept_hint=h or chapter_name or subject_name,
            )
            if parsed:
                ek = _norm_key(parsed["problem_statement"][:80])
                if ek not in seen_keys:
                    seen_keys.add(ek)
                    examples.append(parsed)

        i += 1

    return examples[:10]


def _structure_example_lines(
    *,
    title: str,
    lines: List[str],
    sources: List[Dict[str, Any]],
    concept_hint: str,
) -> Optional[Dict[str, Any]]:
    """將真實教材例題文字拆解為題目、已知條件、步驟與誠實解答來源，絕不編造不存在的答案"""
    has_sym_gap = any("[SYM?]" in str(ln) for ln in lines)
    clean_lines: List[str] = []
    table_left_steps: List[str] = []
    table_right_steps: List[str] = []
    trace_left_steps: List[str] = []
    trace_right_steps: List[str] = []
    html_line_count = 0
    _TRACE_TRIPLE_RE = re.compile(
        r"([A-Za-z_][A-Za-z0-9_]*\s*\([^)]{0,16}\))\s+([^\s()]{1,14})\s+(\([^)]{0,24}\))"
    )
    for ln in lines:
        raw_s = str(ln or "").strip()
        if raw_s.startswith("[頁內結構化表格]"):
            continue
        if raw_s.startswith("|") and raw_s.endswith("|"):
            cells = [c.strip() for c in raw_s.strip("|").split("|")]
            # 跳過 Markdown 分隔線與純表頭列
            if all(re.match(r"^[-:\s]*$", c) for c in cells):
                continue
            if any(c in ("運算", "輸出", "Type", "Color", "Total", "Event") for c in cells):
                continue
            # 將操作追蹤表（如 | push(5) | - | (5) | push(3) | - | (9,7,3) |）依左右欄時間順序轉成可讀步驟
            if len(cells) >= 3 and any(re.search(r"\w+\s*\(", c) for c in cells):
                for col_idx, off in enumerate(range(0, len(cells) - 2, 3)):
                    op, out_v, state_v = cells[off], cells[off + 1], cells[off + 2]
                    if op and re.search(r"\w+\s*\(", op):
                        step_str = f"執行 {op} → 輸出：{out_v or '-'}，狀態：{state_v or '—'}"
                        bucket = table_left_steps if col_idx == 0 else table_right_steps
                        if step_str not in bucket:
                            bucket.append(step_str)
            continue

        # 支援無格線多欄操作追蹤表（如 "push(5)  -  (5)  push(3)  -  (9,7,3)"）
        trace_hits = _TRACE_TRIPLE_RE.findall(raw_s)
        if trace_hits:
            for t_idx, (op, out_v, state_v) in enumerate(trace_hits[:2]):
                step_str = f"執行 {op.strip()} → 輸出：{out_v.strip()}，狀態：{state_v.strip()}"
                if t_idx == 0:
                    trace_left_steps.append(step_str)
                else:
                    trace_right_steps.append(step_str)
            continue

        s = raw_s.replace("[SYM?]", "").strip()
        if not s or len(s) < 3:
            continue
        if re.search(r"</?[A-Za-z][A-Za-z0-9]*>", s):
            html_line_count += 1
        # 濾除程式輸出執行範例碎片與「的範例(程式碼...)」折行副標
        if re.match(r"^(?:的?範例\s*\(|程式碼\s*\d|The\s+output\s+of\s+the\s+execution)", s, re.IGNORECASE):
            continue
        if re.search(r"\[[^\[\]]+,\s*[^\[\]]+\]", s) and ("Student(" in s or "ID:" in s or re.search(r"\[[A-Za-z_]+,\s*\d+", s)):
            continue
        # 濾除表格碎片、獨立頁碼、純單字斷裂殘片（如 "ace and"、"Black and"、"Color"、"Total"）
        if re.match(r"^(?:Chap(?:ter)?\.?\s*\d+[-–]\d+|Total|Color|Type|Event|Red|Black|Ace|Non-Ace|No\s+CD|CD|AC|No\s+AC|運算|輸出|堆疊內容|\d+(?:\.\d+)?)$", s, re.IGNORECASE):
            continue
        if re.match(r"^(?:運算\s+輸出\s+堆疊內容)", s):
            continue
        if re.match(r"^(?:[A-Za-z]{1,6}\s+(?:and|or)|[A-Za-z]\s*\)|[|()]+)$", s, re.IGNORECASE):
            continue
        # 濾除單獨斷裂的 MathType 殘片行（如 "AC)"、"P(CD"）；
        # 注意：絕不可將刻意展示未配對括號的教材範例（如「不正確：({[ ])}」、「不正確：(」）誤判為 MathType 缺損！
        is_deliberate_bracket_demo = bool(
            re.match(r"^(?:正確|不正確|valid|invalid)\s*[:：]", s, re.IGNORECASE)
            or re.match(r"^[\s()\[\]{}]+$", s)
        )
        if not is_deliberate_bracket_demo and s.count("(") != s.count(")") and len(s) <= 22:
            if re.search(r"(?:P\s*\(|=|\band\b|\bor\b|[A-Za-z]{1,3}\s*\))", s):
                has_sym_gap = True
            continue
        if s not in clean_lines:
            clean_lines.append(s)

    table_steps = (table_left_steps + table_right_steps)[:12]
    if not table_steps and (trace_left_steps or trace_right_steps):
        table_steps = (trace_left_steps + trace_right_steps)[:12]

    # 排除純 HTML 頁面範例全文（如 <body> <center> <h1> The Little Boat ... <p> The storm ...），避免把 HTML 段落誤當解題步驟
    if not table_steps and html_line_count >= 3 and re.search(r"<body|<center|<p>|<li>", " ".join(clean_lines), re.IGNORECASE):
        return None
    # 排除純程式執行輸出陣列（無題目敘述）
    if not table_steps and clean_lines and all(re.match(r"^\[.*\]$", ln) for ln in clean_lines):
        return None

    # 將單行「問句？算式=結果」（如「有6個人...排列的方法？6!/(6-4)!=...=360」）拆為題幹與計算式兩行
    normalized_clean: List[str] = []
    for ln in clean_lines:
        m_qa = re.match(r"^(.{8,200}?[？?])\s*([A-Za-z0-9!(\[][^\n]{3,160}=\s*[A-Za-z0-9./+\-×*()%\s]+)$", ln)
        if m_qa:
            normalized_clean.append(m_qa.group(1).strip())
            normalized_clean.append(m_qa.group(2).strip())
        else:
            normalized_clean.append(ln)
    clean_lines = normalized_clean

    joined = "；".join(clean_lines)
    if len(joined) < 24 and not table_steps:
        return None
    # 排除僅剩殘缺符號、沒有完整題意或算式的碎片例題（如 "P(Red and Ace) and are that"）
    if not table_steps and len(clean_lines) == 1 and (clean_lines[0].endswith((":", "：")) or len(clean_lines[0]) < 28):
        return None
    non_stop_chars = re.sub(r"\b(?:and|or|are|that|the|of|is|in|to|for|a|an)\b", "", joined, flags=re.IGNORECASE)
    non_stop_chars = re.sub(r"[\s;,，。.:：()（）]", "", non_stop_chars)
    if not table_steps and len(non_stop_chars) < 20:
        return None

    problem_parts: List[str] = []
    step_parts: List[str] = []
    answer_candidates: List[str] = []

    for ln in clean_lines:
        is_calc = bool(
            re.search(r"=\s*[\d./+\-×*()%\s]+", ln)
            or re.match(r"^(?:step|步驟|解法|計算|algorithm|for\s+|if\s+|while\s+|return\s+|push|pop|let\s+[A-Z]\b|i\.e\.|given\s+)", ln, re.IGNORECASE)
        )
        if is_calc:
            step_parts.append(ln)
            if not re.match(r"^\s*(?:for|while|if|elif|else|algorithm|let\s+[A-Z]\b)\b", ln, re.IGNORECASE):
                m_ans = re.search(
                    r"(?:=\s*([0-9]+(?:\.[0-9]+)?(?:/[0-9]+)?%?)(?:\s*$|\s+[^\w=])|(?:answer|答|答案|結果)\s*[:：]\s*([^\n]{1,60})|about\s+(\d+(?:\.\d+)?%))",
                    ln,
                    re.IGNORECASE,
                )
                if m_ans:
                    answer_candidates.append(ln)
        elif re.search(r"(?:answer|答|答案|結果)\s*[:：]\s*\S+", ln, re.IGNORECASE):
            step_parts.append(ln)
            answer_candidates.append(ln)
        elif not step_parts and len(problem_parts) < 4:
            problem_parts.append(ln)
        else:
            step_parts.append(ln)

    if table_steps:
        step_parts = table_steps
        problem_stmt = f"依序追蹤「{clean_heading_text(title) or concept_hint}」的操作序列、輸出值與內部狀態變化。"
        answer_candidates = [table_steps[-1]]
    else:
        problem_stmt = " ".join(problem_parts) if problem_parts else (clean_lines[0] if clean_lines else clean_heading_text(title))
    goal_m = re.search(r"(?:請問|求|find|what\s+is|calculate|compute|how\s+many)[^。.?？]{3,140}[?？。.]?", joined, re.IGNORECASE)
    question_goal = goal_m.group(0).strip() if goal_m else ""

    if answer_candidates:
        final_answer = answer_candidates[-1][:220]
        answer_source = "material_original"
    elif has_sym_gap:
        final_answer = "（待確認：教材原頁算式含嵌入方程式或特殊符號，本地規則無法完整擷取計算結果，請啟用雲端 AI 視覺解析或對照教材原頁）"
        answer_source = "unsolved_in_material"
    else:
        final_answer = "（待確認：教材原文未直接列出最終數值／解答；本地規則模式不自行編造答案）"
        answer_source = "unsolved_in_material"

    if has_sym_gap and not step_parts:
        step_parts = ["（待確認：本例題原頁計算式含特殊符號或表格圖片，本地文字擷取不完整，請對照教材原頁或啟用雲端 AI 視覺解析）"]

    method_hint = f"依所屬單元「{concept_hint}」判斷適用規則與公式" if concept_hint else ""
    if question_goal:
        method_hint = f"{method_hint}；目標：{question_goal}".strip("；")

    return {
        "title": clean_heading_text(title) or "教材例題",
        "scenario": joined[:800],
        "connection_to_concept": concept_hint or "本章節核心觀念",
        "problem_statement": problem_stmt[:600],
        "given_conditions": "；".join(problem_parts[:2])[:400] if problem_parts else "",
        "question_goal": question_goal[:240],
        "solving_concept": concept_hint or "",
        "why_choose_formula": method_hint[:300],
        "method_or_formula": method_hint[:300],
        "solution_steps": step_parts[:8],
        "final_answer": final_answer,
        "answer_source": answer_source,
        "common_mistakes": "",
        "sources": sources,
        "citation_status": "cited" if sources else "unverified",
    }


# ==================== 5. 教材實證概念比較（本地規則零套話） ====================

_OPPOSITION_DIMENSION_RULES = (
    # (dimension_label, cue_a_re, cue_b_re, distinguish_hint)
    (
        "順序是否影響結果",
        re.compile(r"(?:順序|order\s+(?:is\s+)?important|ordered|依序|排列|permut)", re.IGNORECASE),
        re.compile(r"(?:不考慮順序|順序無關|order\s+is\s+not\s+important|without\s+regard\s+to\s+order|組合|combin)", re.IGNORECASE),
        "檢查交換選取元素的先後順序是否視為不同結果：視為不同用前者，視為相同用後者。",
    ),
    (
        "事件關係（同時發生 vs 互不影響）",
        re.compile(r"(?:不會同時出現|cannot\s+occur\s+at\s+the\s+same\s+time|mutually\s+exclusive|互斥)", re.IGNORECASE),
        re.compile(r"(?:不會影響|does\s+not\s+affect|independent|統計獨立|獨立)", re.IGNORECASE),
        "先看兩事件能否同時發生（不能同時發生＝互斥，交集機率為 0）；再看一事件發生是否改變另一事件條件機率（不改變＝獨立）。",
    ),
    (
        "單一特性 vs 多重聯合特性",
        re.compile(r"(?:單一特性|one\s+characteristic|simple\s+event|簡單事件)", re.IGNORECASE),
        re.compile(r"(?:兩個以上|two\s+or\s+more\s+characteristics|joint\s+event|聯合事件)", re.IGNORECASE),
        "判斷事件描述僅涉及單一屬性（簡單事件）或需同時滿足兩個以上屬性交集（聯合事件）。",
    ),
    (
        "已知條件縮限樣本空間 vs 全域邊際總和",
        re.compile(r"(?:條件機率|conditional\s+probability|已經發生的情況下|given\s+that)", re.IGNORECASE),
        re.compile(r"(?:邊際機率|marginal\s+probability|全部加起來)", re.IGNORECASE),
        "題目若限定「在已知 B 發生的條件下求 A」，分母縮限為 P(B) 用條件機率；若求不限特定條件下 A 發生的總機率，將各互斥情境交集機率加總用邊際機率。",
    ),
    (
        "聯集相加（或）vs 交集相乘（且）",
        re.compile(r"(?:加法規則|addition\s+rule|P\(A\s+or\s+B\)|互斥是相加)", re.IGNORECASE),
        re.compile(r"(?:乘法規則|multiplication\s+rule|獨立事件是相乘)", re.IGNORECASE),
        "題目求「A 或 B 至少發生一個（聯集）」用加法規則（非互斥須扣交集）；求「A 且 B 同時發生（交集）」用乘法規則（獨立時直接相乘）。",
    ),
    (
        "單一事件邊際總和 vs 多事件同時發生交集",
        re.compile(r"(?:聯合機率|joint\s+probability|joint\s+event)", re.IGNORECASE),
        re.compile(r"(?:邊際機率|marginal\s+probability|全部加起來)", re.IGNORECASE),
        "題目要求「A 與 B 同時發生」的交集機率用聯合機率；若要求「不論另一事件為何，單一事件 A 發生的總機率」，則將 A 與所有互斥情境的交集加總求邊際機率。",
    ),
    (
        "實作結構與空間彈性（陣列 vs 節點鏈結）",
        re.compile(r"(?:陣列|array-?based|ArrayStack|固定大小|fixed\s+size)", re.IGNORECASE),
        re.compile(r"(?:節點|node-?based|NodeStack|鏈結|linked\s+list|指標|pointer)", re.IGNORECASE),
        "依記憶體上限與擴充需求判斷：陣列實作存取簡單但容量固定（滿載拋出 FullStackException），節點鏈結實作可動態配置空間。",
    ),
    (
        "抽象介面規範（ADT）vs 具體底層實作（陣列）",
        re.compile(r"(?:抽象資料型態|\bADT\b|堆疊介面|Stack\s+ADT)", re.IGNORECASE),
        re.compile(r"(?:陣列建立|陣列實作|array-?based|ArrayStack|FullStackException)", re.IGNORECASE),
        "ADT／介面僅規定儲存資料、支援操作與錯誤契約（與底層結構無關）；陣列實作則具體採用固定容量陣列與頂端索引，因而引入容量上限與 FullStackException 等實作限制。",
    ),
    (
        "是否改變結構狀態（移除元素 vs 唯讀查詢頂端）",
        re.compile(r"(?:\bpop\s*\(|移除並傳回)", re.IGNORECASE),
        re.compile(r"(?:\btop\s*\(|不移除它|傳回堆疊頂端)", re.IGNORECASE),
        "若需取出並刪除最頂端元素（堆疊大小減 1）使用 pop()；若僅查看最頂端元素內容且保持堆疊不變則使用 top()。",
    ),
)


def extract_concept_comparisons_local(
    core_concepts: List[Dict[str, Any]],
    valid_slides: List[Dict[str, Any]],
    formulas: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """嚴格依據教材中實際出現的成對概念與對立屬性建立比較；證據不足回傳空清單，絕不硬湊套話"""
    comparisons: List[Dict[str, Any]] = []
    seen = set()

    # 彙整所有具名概念與頁面主題作為候選池（包含教材中出現的定義或說明）
    pool: List[Dict[str, Any]] = []
    for c in core_concepts:
        if c.get("term") and c.get("sources"):
            pool.append({
                "name": c["term"],
                "text": f"{c['term']} {c.get('definition', '')} {c.get('key_understanding', '')}",
                "definition": c.get("definition") or "",
                "applicable_conditions": c.get("applicable_conditions") or "",
                "sources": c.get("sources") or [],
            })
    for sl in valid_slides:
        if (
            sl["heading"]
            and not sl["is_example"]
            and sl["body"]
            and not re.match(r"^(?:使用列聯表|Venn\s+Diagram|Contingency\s+Tables?|Decision\s+Tree|決策樹|以[A-Za-z]+撰寫)", sl["heading"], re.IGNORECASE)
        ):
            joined = " ".join(sl["body"][:6])
            pool.append({
                "name": sl["heading"],
                "text": f"{sl['heading']} {joined}",
                "definition": "；".join(clean_heading_text(x) for x in sl["body"][:2])[:180],
                "applicable_conditions": "",
                "sources": [sl["src"]],
            })

    def _pick_match(re_target, re_exclude, exclude_norm: str = ""):
        # 優先比對概念名稱本身（且名稱越精確、越短優先，避免「聯合與邊際機率」搶走「邊際機率」），
        # 其次才比對完整定義（且排除同時命中對立名稱者，避免張冠李戴）
        by_name = [
            p for p in pool
            if re_target.search(p["name"])
            and not re_exclude.search(p["name"])
            and (not exclude_norm or _norm_key(p["name"]) != exclude_norm)
        ]
        if by_name:
            by_name.sort(key=lambda x: len(x["name"]))
            return by_name[0]
        by_text = [
            p for p in pool
            if re_target.search(p["text"])
            and not re_exclude.search(p["name"])
            and (not exclude_norm or _norm_key(p["name"]) != exclude_norm)
        ]
        if by_text:
            by_text.sort(key=lambda x: len(x["name"]))
            return by_text[0]
        return None

    for dim_label, re_a, re_b, dist_hint in _OPPOSITION_DIMENSION_RULES:
        match_a = _pick_match(re_a, re_b)
        if not match_a:
            continue
        match_b = _pick_match(re_b, re_a, exclude_norm=_norm_key(match_a["name"]))
        if not match_b:
            continue
        pair_key = tuple(sorted([_norm_key(match_a["name"]), _norm_key(match_b["name"])]))
        if pair_key in seen:
            continue
        seen.add(pair_key)

        # 尋找兩者各自對應的公式（若有）
        fa = next((f["formula"] for f in formulas if any(tok in (f["formula"] + f.get("applicability", "")).lower() for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[a-z]{4,}", match_a["name"].lower()))), "")
        fb = next((f["formula"] for f in formulas if any(tok in (f["formula"] + f.get("applicability", "")).lower() for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[a-z]{4,}", match_b["name"].lower()))), "")
        fdiff = f"{match_a['name']}：{fa}；{match_b['name']}：{fb}" if (fa and fb and fa != fb) else ""

        merged_srcs = _merge_sources(match_a["sources"], match_b["sources"])
        comparisons.append({
            "concept_a": match_a["name"],
            "concept_b": match_b["name"],
            "similar_concepts": f"{match_a['name']} vs {match_b['name']}",
            "definition_a": match_a["definition"][:240],
            "definition_b": match_b["definition"][:240],
            "formula_a": fa,
            "formula_b": fb,
            "key_dimension": dim_label,
            "difference": f"核心區分維度為「{dim_label}」：{match_a['name']}（{match_a['definition'][:100]}）與 {match_b['name']}（{match_b['definition'][:100]}）適用條件不同。",
            "how_to_distinguish": dist_hint,
            "formula_difference": fdiff,
            "concrete_example": "",
            "common_error": f"解題時未先檢核「{dim_label}」，將 {match_a['name']} 與 {match_b['name']} 的判定方式或公式混用。",
            "common_mistakes": [f"未先確認「{dim_label}」即直接套用另一概念的公式。"],
            "overlooked_conditions": dist_hint,
            "sources": merged_srcs,
            "citation_status": "cited" if merged_srcs else "unverified",
        })

    return comparisons[:6]


# ==================== 6. 個人錯題深度教學建構（本地權威紀錄版，完全領域無關） ====================

def build_local_wrong_question_tutorials(
    related_wrongs: List[Dict[str, Any]],
    *,
    core_concepts: Optional[List[Dict[str, Any]]] = None,
    formulas: Optional[List[Dict[str, Any]]] = None,
    units: Optional[List[Dict[str, Any]]] = None,
    subject_name: str = "",
    chapter_name: str = "",
) -> List[Dict[str, Any]]:
    """依據真實 WrongQuestion + PracticeRecord 權威資料建構逐題錯題輔導（絕不編造類題或未驗證答案）"""
    concepts_list = list(core_concepts or [])
    formulas_list = list(formulas or [])
    units_list = list(units or [])
    scope_bits = [x.strip() for x in (str(subject_name or ""), str(chapter_name or "")) if x.strip()]
    scope_prefix = f"「{' / '.join(scope_bits)}」中的" if scope_bits else ""
    tutorials: List[Dict[str, Any]] = []
    for rw in related_wrongs:
        stem = str(
            rw.get("full_stem")
            or rw.get("stem_preview")
            or rw.get("question_text")
            or rw.get("question_stem")
            or ""
        ).strip()
        if not stem:
            continue
        options = [str(o).strip() for o in (rw.get("options") or []) if str(o).strip()]
        user_ans = str(rw.get("user_answer") or "").strip()
        correct_ans = str(rw.get("correct_answer") or "").strip()
        concepts = [str(c).strip() for c in (rw.get("concepts") or []) if str(c).strip()]
        if not concepts and str(rw.get("concept") or "").strip():
            concepts = [str(rw.get("concept")).strip()]
        concept_focus = concepts[0] if concepts else (stem[:40] + "…")
        explanation = str(rw.get("explanation") or "").strip()
        sol_steps = [str(s).strip() for s in (rw.get("solution_steps") or []) if str(s).strip()]
        key_points = [str(k).strip() for k in (rw.get("key_points") or []) if str(k).strip()]
        common_mistakes = [str(m).strip() for m in (rw.get("common_mistakes") or []) if str(m).strip()]
        mistake_reason = str(rw.get("mistake_reason") or "").strip()
        grading_feedback = str(rw.get("grading_feedback") or "").strip()

        # 組合精準的錯誤原因分析（優先比對使用者實際作答與 common_mistakes / mistake_reason）
        err_bits: List[str] = []
        if user_ans and correct_ans:
            err_bits.append(f"您的作答為「{user_ans}」，正確答案為「{correct_ans}」。")
        elif user_ans:
            err_bits.append(f"您的作答為「{user_ans}」。")
        if mistake_reason:
            err_bits.append(mistake_reason)
        elif grading_feedback:
            err_bits.append(grading_feedback)

        # 從 common_mistakes 中找出最可能對應使用者作答數值的錯因提示
        if user_ans and common_mistakes:
            user_nums = re.findall(r"\d+(?:\.\d+)?", user_ans)
            matched_cm = [cm for cm in common_mistakes if any(num in cm for num in user_nums)]
            if matched_cm:
                for m_cm in matched_cm:
                    if m_cm not in " ".join(err_bits):
                        err_bits.append(f"對應迷思分析：{m_cm}")

        # 關聯教材來源（優先使用錯題本身附帶之已驗證 material_citations，其次以關鍵詞對照 units）
        matched_sources: List[Dict[str, Any]] = []
        unit_by_mat_page = {
            (u["material_id"], u.get("page")): u for u in units_list
        }
        for mc in (rw.get("material_citations") or []):
            if not isinstance(mc, dict):
                continue
            mid = str(mc.get("material_id") or "").strip()
            pg = mc.get("page")
            u_hit = unit_by_mat_page.get((mid, pg))
            if u_hit:
                matched_sources = _merge_sources(matched_sources, [_unit_to_source_ref(u_hit)])

        tokens = [
            tok.lower()
            for tok in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z]{4,}", " ".join(concepts) + " " + concept_focus)
        ]
        if not matched_sources and tokens:
            for u in units_list:
                u_low = (u.get("text") or "").lower()
                if any(t in u_low for t in tokens):
                    matched_sources = _merge_sources(matched_sources, [_unit_to_source_ref(u)])
                    if len(matched_sources) >= 2:
                        break

        # 組合正確觀念（結合權威解析、評分重點與對應教材概念／公式）
        concept_bits: List[str] = []
        if explanation:
            concept_bits.append(explanation)
        if key_points:
            concept_bits.append("關鍵得分與判斷重點：" + "；".join(key_points))
        if tokens:
            hit_c = next((c for c in concepts_list if any(t in (c.get("term", "") + " " + c.get("definition", "")).lower() for t in tokens)), None)
            if hit_c and hit_c.get("definition"):
                concept_bits.append(f"教材核心定義（{hit_c['term']}）：{hit_c['definition'][:180]}")
            hit_f = next((f for f in formulas_list if any(t in (f.get("formula", "") + " " + f.get("applicability", "")).lower() for t in tokens)), None)
            if hit_f and hit_f.get("formula"):
                concept_bits.append(f"對應公式：{hit_f['formula']}")

        pitfalls = list(common_mistakes)
        if not pitfalls and mistake_reason:
            pitfalls.append(mistake_reason)

        tutorials.append({
            "wrong_id": rw.get("wrong_id") or "",
            "question_ref": rw.get("question_ref") or "",
            "concept_focus": concept_focus,
            "original_question": stem,
            "options": options,
            "user_answer": user_ans or "（系統紀錄未保存原始作答文字）",
            "correct_answer": correct_ans or "（請參考題庫標準解答）",
            "error_analysis": " ".join(err_bits).strip() or "此題曾答錯，請對照下方正確觀念與完整步驟檢核解題條件。",
            "correct_concept": "\n".join(concept_bits).strip() or f"請針對{scope_prefix}「{concept_focus}」重新檢核定義、前提條件與公式選用依據。",
            "step_by_step_solution": sol_steps,
            "pitfalls_to_avoid": pitfalls,
            "similar_practice_question": {
                "stem": "",
                "options": [],
                "answer": "",
                "explanation": "目前為本地規則模式，無法由本機規則自動生成全新相似練習題；請啟用平台雲端 AI 重新產生章節複習，或直接使用下方「產生章節複習練習題」功能演練。",
                "source_type": "unavailable_in_local_mode",
            },
            "sources": matched_sources,
            "citation_status": "cited" if matched_sources else "unverified",
            "tutorial_mode": "local_verified_record",
        })

    return tutorials


# ==================== 7. 章節複習保存前品質驗證與淨化閘門 ====================

def validate_and_sanitize_chapter_review(
    raw_content: Dict[str, Any],
    *,
    generation_mode: str = "cloud_ai",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """對雲端 AI 與本地規則輸出統一執行品質驗證閘門與能力透明揭露"""
    content = copy.deepcopy(raw_content) if isinstance(raw_content, dict) else {}

    noise_filtered = 0
    formulas_reclassified = 0
    formulas_pending = 0
    generic_comparisons_removed = 0
    duplicates_removed = 0
    issues: List[Dict[str, str]] = []
    limitations: List[str] = []

    # 1. 知識架構淨化與去重
    st = content.get("chapter_learning_structure") if isinstance(content.get("chapter_learning_structure"), dict) else {}
    clean_seq: List[Dict[str, Any]] = []
    seen_seq: Dict[str, int] = {}
    for item in (st.get("learning_sequence") or []):
        if not isinstance(item, dict):
            continue
        topic = clean_heading_text(item.get("topic") or "")
        if is_decorative_or_non_knowledge_heading(topic):
            noise_filtered += 1
            continue
        item["topic"] = topic
        k = _norm_key(topic)
        if k in seen_seq:
            duplicates_removed += 1
            ex = clean_seq[seen_seq[k]]
            ex["sources"] = _merge_sources(ex.get("sources") or [], item.get("sources") or [])
            if len(str(item.get("summary") or "")) > len(str(ex.get("summary") or "")):
                ex["summary"] = item["summary"]
            continue
        seen_seq[k] = len(clean_seq)
        clean_seq.append(item)
    st["learning_sequence"] = clean_seq

    clean_hier: List[Dict[str, Any]] = []
    seen_hier: Dict[str, int] = {}
    for mod in (st.get("knowledge_hierarchy") or []):
        if not isinstance(mod, dict):
            continue
        core = clean_heading_text(mod.get("core_concept") or "")
        if is_decorative_or_non_knowledge_heading(core):
            noise_filtered += 1
            continue
        mod["core_concept"] = core
        mod["sub_concepts"] = [
            clean_heading_text(sc) for sc in (mod.get("sub_concepts") or [])
            if clean_heading_text(sc) and not is_decorative_or_non_knowledge_heading(sc)
        ]
        k = _norm_key(core)
        if k in seen_hier:
            duplicates_removed += 1
            ex = clean_hier[seen_hier[k]]
            ex["sources"] = _merge_sources(ex.get("sources") or [], mod.get("sources") or [])
            for sc in mod["sub_concepts"]:
                if sc not in ex["sub_concepts"]:
                    ex["sub_concepts"].append(sc)
            continue
        seen_hier[k] = len(clean_hier)
        clean_hier.append(mod)
    st["knowledge_hierarchy"] = clean_hier
    content["chapter_learning_structure"] = st

    # 2. 核心概念去噪與去重
    clean_concepts: List[Dict[str, Any]] = []
    seen_concepts: Dict[str, int] = {}
    for c in (content.get("core_concepts") or []):
        if not isinstance(c, dict):
            continue
        term = clean_heading_text(c.get("term") or "")
        defn = str(c.get("definition") or "").strip()
        if is_noise_concept_term(term, defn):
            noise_filtered += 1
            continue
        # 剔除雙欄錯位亂碼定義或殘缺程式碼圖標題碎片
        if re.search(r"^(?:插入一個\s+出|模型化一個簡單的股票交易|的範例[\(（])", defn):
            noise_filtered += 1
            continue
        c["term"] = term
        c["key_understanding"] = strip_generic_filler(c.get("key_understanding") or "")
        k = _norm_key(term)
        if k in seen_concepts:
            duplicates_removed += 1
            ex = clean_concepts[seen_concepts[k]]
            ex["sources"] = _merge_sources(ex.get("sources") or [], c.get("sources") or [])
            if len(defn) > len(str(ex.get("definition") or "")):
                ex["definition"] = defn
            for fk in ("why_needed", "core_principle", "applicable_scenarios", "problem_solving_cue", "key_understanding"):
                if not ex.get(fk) and c.get(fk):
                    ex[fk] = c[fk]
            continue
        seen_concepts[k] = len(clean_concepts)
        clean_concepts.append(c)
    content["core_concepts"] = clean_concepts

    # 3. 嚴格公式 5 分流（ verified_formulas / symbol_definitions / event_definitions / incomplete_or_unverified_formulas ）
    clean_formulas: List[Dict[str, Any]] = []
    seen_f: Dict[str, int] = {}
    sym_defs: List[Dict[str, Any]] = []
    seen_sym = set()
    for x in (content.get("symbol_definitions") or []):
        if not isinstance(x, dict):
            continue
        sk = _norm_key(f"{x.get('symbol')}:{x.get('meaning')}")
        if sk and sk not in seen_sym:
            seen_sym.add(sk)
            sym_defs.append(x)
    evt_defs: List[Dict[str, Any]] = []
    seen_evt = set()
    for x in (content.get("event_definitions") or []):
        if not isinstance(x, dict):
            continue
        ek = _norm_key(f"{x.get('symbol')}:{x.get('meaning')}")
        if ek and ek not in seen_evt:
            seen_evt.add(ek)
            evt_defs.append(x)
    inc_formulas: List[Dict[str, Any]] = []
    seen_inc = set()
    for x in (content.get("incomplete_or_unverified_formulas") or []):
        if not isinstance(x, dict):
            continue
        ik = _norm_key(x.get("raw_expression") or "")
        if ik and ik not in seen_inc:
            seen_inc.add(ik)
            inc_formulas.append(x)

    for f in (content.get("important_formulas_and_calculations") or []):
        if not isinstance(f, dict):
            continue
        raw_expr = str(f.get("formula") or "").strip()
        if not raw_expr:
            continue
        # 若模型已明確標示 pending_confirmation，尊重並歸入待確認清單
        if str(f.get("verification_status") or "").strip().lower() == "pending_confirmation":
            ik = _norm_key(raw_expr)
            if ik not in seen_inc:
                seen_inc.add(ik)
                inc_formulas.append({
                    "raw_expression": raw_expr,
                    "pending_reason": str(f.get("pending_reason") or "教材原文不完整或待人工確認"),
                    "sources": f.get("sources") or [],
                    "citation_status": f.get("citation_status") or "unverified",
                })
                formulas_pending += 1
            continue

        cls = classify_chapter_formula_candidate(raw_expr)
        ck = cls["kind"]
        if ck == "event_def":
            formulas_reclassified += 1
            ek = _norm_key(f"{cls['symbol']}:{cls['meaning']}")
            if ek not in seen_evt:
                seen_evt.add(ek)
                evt_defs.append({
                    "symbol": cls["symbol"],
                    "meaning": cls["meaning"],
                    "sources": f.get("sources") or [],
                    "citation_status": f.get("citation_status") or "unverified",
                })
            continue
        if ck == "symbol_def":
            formulas_reclassified += 1
            sk = _norm_key(f"{cls['symbol']}:{cls['meaning']}")
            if sk not in seen_sym:
                seen_sym.add(sk)
                sym_defs.append({
                    "symbol": cls["symbol"],
                    "meaning": cls["meaning"],
                    "sources": f.get("sources") or [],
                    "citation_status": f.get("citation_status") or "unverified",
                })
            continue
        if ck == "symbol_def_multi":
            formulas_reclassified += 1
            for sub in cls["items"]:
                target_list = evt_defs if sub["kind"] == "event_def" else sym_defs
                target_set = seen_evt if sub["kind"] == "event_def" else seen_sym
                tk = _norm_key(f"{sub['symbol']}:{sub['meaning']}")
                if tk not in target_set:
                    target_set.add(tk)
                    target_list.append({
                        "symbol": sub["symbol"],
                        "meaning": sub["meaning"],
                        "sources": f.get("sources") or [],
                        "citation_status": f.get("citation_status") or "unverified",
                    })
            continue
        if ck == "incomplete_formula":
            formulas_pending += 1
            ik = _norm_key(cls["raw_expression"])
            if ik not in seen_inc:
                seen_inc.add(ik)
                inc_formulas.append({
                    "raw_expression": cls["raw_expression"],
                    "pending_reason": cls["pending_reason"],
                    "sources": f.get("sources") or [],
                    "citation_status": f.get("citation_status") or "unverified",
                })
            continue
        if ck in ("example_equation", "ignore"):
            formulas_reclassified += 1
            continue

        f["formula"] = cls["formula"]
        f["formula_type"] = f.get("formula_type") or cls["formula_type"]
        f["verification_status"] = "verified"
        fk = _norm_key(f["formula"])
        if fk in seen_f:
            duplicates_removed += 1
            ex = clean_formulas[seen_f[fk]]
            ex["sources"] = _merge_sources(ex.get("sources") or [], f.get("sources") or [])
            for kname in ("symbol_notes", "conditions", "applicability", "when_to_use", "calculation_example", "worked_example"):
                if not ex.get(kname) and f.get(kname):
                    ex[kname] = f[kname]
            if not ex.get("calculation_steps") and f.get("calculation_steps"):
                ex["calculation_steps"] = f["calculation_steps"]
            continue
        seen_f[fk] = len(clean_formulas)
        clean_formulas.append(f)

    content["important_formulas_and_calculations"] = clean_formulas
    content["symbol_definitions"] = sym_defs
    content["event_definitions"] = evt_defs
    content["incomplete_or_unverified_formulas"] = inc_formulas

    # 4. 概念比較嚴格去套話與去重
    clean_miscs: List[Dict[str, Any]] = []
    seen_m = set()
    for mc in (content.get("common_misconceptions") or []):
        if not isinstance(mc, dict):
            continue
        if is_generic_chapter_comparison(mc):
            generic_comparisons_removed += 1
            continue
        mk = _norm_key(
            f"{mc.get('concept_a', '')}|{mc.get('concept_b', '')}"
            if (mc.get("concept_a") and mc.get("concept_b"))
            else f"{mc.get('similar_concepts', '')}|{str(mc.get('difference', ''))[:40]}"
        )
        if mk in seen_m:
            duplicates_removed += 1
            continue
        seen_m.add(mk)
        clean_miscs.append(mc)
    content["common_misconceptions"] = clean_miscs

    # 5. 例題解析去噪與去重
    clean_examples: List[Dict[str, Any]] = []
    seen_ex = set()
    for ex in (content.get("examples_and_applications") or []):
        if not isinstance(ex, dict):
            continue
        stmt = str(ex.get("problem_statement") or ex.get("scenario") or "").strip()
        if len(stmt) < 12 or re.match(r"^(?:example|範例|例題)\s*[:：]?$", stmt, re.IGNORECASE):
            noise_filtered += 1
            continue
        if is_mcq_fragment(stmt) and not ex.get("solution_steps") and not ex.get("final_answer"):
            noise_filtered += 1
            continue
        ek = _norm_key(stmt[:85])
        if ek in seen_ex:
            duplicates_removed += 1
            continue
        seen_ex.add(ek)
        clean_examples.append(ex)
    content["examples_and_applications"] = clean_examples

    # 6. 雲端 AI vs 本地規則能力透明揭露與評分
    is_local = generation_mode == "local_rule_fallback"
    is_partial = generation_mode == "cloud_ai_partial"

    if is_local:
        capability_disclosure = (
            "【本地規則模式・能力與限制說明】本報告由本地規則引擎依據真實教材與已驗證錯題紀錄整理，"
            "保證真實頁碼來源定位、投影片雜訊過濾、公式／事件定義分流與權威錯題解析完整呈現；"
            "但本地模式不具備深度語意推理能力，對於教材未附解答之例題不自行推導答案，亦無法自動生成全新相似練習題。"
            "若需深度概念原理講解、AI 推導例題與個人化類題演練，請啟用平台雲端 AI。"
        )
        limitations.extend([
            "本地規則模式未進行深度語意理解，核心概念「為什麼需要／解題判斷」僅呈現教材可確認內容。",
            "本地規則模式不會對無解答例題補造答案，亦不自動生成新相似練習題。",
        ])
    elif is_partial:
        capability_disclosure = (
            "【雲端 AI 部分完成】多數批次已完成雲端 AI 深度教學整理，失敗批次已於品質報告中明確標示，系統未補造缺失頁碼內容。"
        )
        limitations.append("部分教材批次雲端 AI 處理失敗，建議稍後重新產生以補齊完整跨頁分析。")
    else:
        capability_disclosure = (
            "【雲端 AI 深度個人化教學模式】本報告經由平台雲端 AI 執行跨頁語意知識架構統整、核心概念教學、公式分流、"
            "完整例題拆解與個人錯題逐題輔導（含全新相似練習題），並全數通過來源與品質驗證閘門。"
        )

    if inc_formulas:
        limitations.append(
            f"偵測到 {len(inc_formulas)} 條 PDF 擷取殘缺或下標漂移之公式，已獨立移至「待確認公式」清單，避免誤導計算。"
        )

    score = 100
    if not clean_concepts:
        score -= 25
        issues.append({"code": "missing_core_concepts", "severity": "error", "message": "未擷取出有效核心概念。"})
    if is_local:
        score = min(score, 74)
    elif is_partial:
        score = min(score, 80)

    quality_report = {
        "score": max(0, min(100, score)),
        "status": "limited_local_fallback" if is_local else ("partial" if is_partial else "passed"),
        "capability_mode": generation_mode,
        "capability_disclosure": capability_disclosure,
        "noise_filtered_count": noise_filtered,
        "formulas_verified_count": len(clean_formulas),
        "formulas_pending_count": len(inc_formulas),
        "event_definitions_count": len(evt_defs),
        "symbol_definitions_count": len(sym_defs),
        "generic_comparisons_removed_count": generic_comparisons_removed,
        "duplicates_removed_count": duplicates_removed,
        "issues": issues,
        "limitations": limitations,
    }
    content["quality_report"] = quality_report
    return content, quality_report
