# src/data/parser_service.py
"""
考題文字讀取與解析服務層 (Document Parser Service)。
負責：
1. 使用 PyMuPDF (pymupdf) 讀取 PDF 檔案：
   - 版面區域辨識：區分「頁首考試資訊」、「主要考題內容區」、「左右兩側邊界區」與「頁尾說明」
   - 解決兩側直排裝飾文字（如「請勿在此線以外命題」）干擾主要題目與選項的問題
   - 保留頁首、頁尾、勾選欄位、題號、題目內文、選項 (a/b/c/d) 與數學公式的真實順序
   - 左右邊界文字獨立整理，不混入考題本文
2. 使用 python-docx 讀取 DOCX 檔案（段落與表格文字讀取）
3. 提供統一的解析介面與統計資訊 (頁數/段落數、總字數、讀取狀態)
"""
import base64
import os
import re
from typing import Dict, Any, List, Optional, Sequence, Tuple

TEXTBOOK_PARSER_VERSION = "textbook-v2.0"

# 常見 PowerPoint / Word 項目符號 PUA 字碼（僅在行首出現時可安全轉為項目符號；句中出現仍視為潛在符號遺失）
_SAFE_BULLET_PUA_CODEPOINTS = frozenset({
    0xF06C,  # Wingdings solid circle
    0xF06E,  # Wingdings solid square
    0xF071,  # Wingdings hollow square
    0xF076,  # Wingdings diamond
    0xF0A7,  # Wingdings small square
    0xF0A8,  # Wingdings hollow square
    0xF0B7,  # Symbol bullet
    0xF0D8,  # Wingdings arrow bullet
    0xF0FC,  # Wingdings checkmark
    0xF0A0,  # Wingdings small dot
})

_PUA_CHAR_RE = re.compile(r"[\uE000-\uF8FF]")
_LINE_LEAD_PUA_RE = re.compile(r"^(\s*)([\uE000-\uF8FF])(\s*)")
_BROKEN_SUBSCRIPT_LINE_RE = re.compile(
    r"(?:P\s*\([^)]+\)\s*(?:=|\+)|\b(?:and|or)\s+[A-Za-z]\s*\)\s*(?:\+|\b))"
)
_DANGLING_INDEX_TOKENS_RE = re.compile(
    r"(?:(?:\s+\d){2,}|\s+1\s+2\s+[a-zA-Z]\b|\+\s+\+|\(\s*[A-Za-z]\s*\|\s*[A-Za-z]\s*\))"
)
_MATH_CLUE_RE = re.compile(
    r"(?:P\s*\(|=\s*|\bBayes\b|\bPermutation\b|\bCombination\b|\bProbability\b|公式|定理|排列|組合|機率|複雜度|O\()"
)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_COMMON_CJK_CHARS = frozenset(
    "的一是不了人我在有他這為之大來以個中上們到說國和地也子時道出而要於就下得可你年生"
    "自會那後能對著事其裡所去行過家十用發天如然作方成者多日都三小軍二無同麼經法當起與"
    "好看學進種將還分此心前面又定見只主沒公從知本明力理問體高實相回頭長物水義點文動"
    "全意氣老現新些問感性情外重機正表結間位等第頁章節題目案解說明定義公式定理計算分析"
    "統計機率母體樣本平均數中位數標準差變異數常態分布假設檢定迴歸相關係數隨機變數條件獨立"
    "互斥事件期望值區間估計信賴區間顯著水準誤差資料教材內容重點整理筆記練習錯題診斷計畫"
    "課程學習目標考試範圍概念推導步驟應用範例比較差異特性原則方法系統架構程式設計資料庫"
    "網路演算法函數矩陣向量微積分導數積分極限線性代數經濟需求供給市場價格成本收益效率"
    "物理化學生物歷史地理社會心理管理財務會計行銷策略組織決策評估測量觀察實驗結果結論"
    "因此所以但是如果則若且或非即為是由於透過根據依照包含具有進行使用建立提供顯示確認"
    "檢查驗證測試處理儲存讀取更新刪除新增修改選擇輸入輸出正確錯誤失敗成功完成狀態數量"
    "比例總計最大最小範圍條件限制要求規範標準品質安全隔離權限身分帳號訪客登入登出設定"
    "一二三四五六七八九十百千萬億零兩每各該此其某任全半多少高低長短大小新舊好壞真假對錯"
    "上下左右前後內外中間旁邊遠近早晚快慢難易輕重強弱冷熱明暗清濁正負加減乘除等於大於小於"
    "已知未知假設求證計算推論判斷選擇填空簡答申論是非單選多選分數成績評分回饋建議改善優點"
    "缺點漏選錯選未答作答參考答案解析來源頁碼段落表格圖表圖片符號上下標括號引號標點符號"
    "中文英文數字字母格式編碼字型亂碼正常異常無法可用不可應須必能會要可讓使把被給向往從自"
    "的得地著了過嗎呢吧啊哦嗯呀啦嘛哪誰什麼怎麼為什麼多少幾時哪裡如何是否能否可以應該必須"
    "這那它她們您咱大家彼此互相各自所有全部部分個別單獨共同一般特殊主要次要核心基礎進階"
    "初步深入完整詳細簡略具體抽象客觀主觀直接間接明確模糊穩定動態靜態自動手動本機雲端公開"
)
_CNS_CID_FONT_HINTS = ("msung", "mhei", "mkai")
_GB_CMAP_HINTS = ("unigb", "gb-euc", "gbk-", "gbpc-")
_GB_CID_FONT_HINTS = ("stsong", "stheiti", "stkaiti", "stfangsong")
_CNS_CMAP_HINTS = ("unicns", "b5pc", "eten-b5", "hkscs")


class DocumentParserService:
    """提供 PDF 與 DOCX 考題與教材文字內容擷取"""

    @classmethod
    def detect_chinese_garbled_text(
        cls,
        text: str,
        fonts: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """偵測中文 PDF 文字層是否出現字型 CMap 映射錯亂或大面積亂碼。

        檢查訊號：
        1. PDF 字型與 CMap 編碼不匹配（例如繁體 MSung-Light 誤配簡體 UniGB-UCS2-H）。
        2. 常見中文字比例異常偏低（>= 20 個中文字且常用字命中率 < 28%）。
        3. 出現大量 Unicode 替代字元 U+FFFD。
        """
        raw = str(text or "")
        reasons: List[str] = []
        font_cmap_mismatch = False

        if fonts:
            for f in fonts:
                if not isinstance(f, (list, tuple)) or len(f) < 6:
                    continue
                fname = str(f[3] or "").strip().lower()
                fenc = str(f[5] or "").strip().lower()
                if any(h in fname for h in _CNS_CID_FONT_HINTS) and any(h in fenc for h in _GB_CMAP_HINTS):
                    font_cmap_mismatch = True
                    reasons.append(f"PDF 字型編碼不匹配：{f[3]} 搭配 {f[5]}（繁體字型誤用簡體 CMap）")
                elif any(h in fname for h in _GB_CID_FONT_HINTS) and any(h in fenc for h in _CNS_CMAP_HINTS):
                    font_cmap_mismatch = True
                    reasons.append(f"PDF 字型編碼不匹配：{f[3]} 搭配 {f[5]}（簡體字型誤用繁體 CMap）")

        cjk_chars = _CJK_CHAR_RE.findall(raw)
        cjk_count = len(cjk_chars)
        common_hits = sum(1 for ch in cjk_chars if ch in _COMMON_CJK_CHARS)
        common_ratio = round(common_hits / cjk_count, 4) if cjk_count > 0 else 1.0

        if cjk_count >= 20 and common_ratio < 0.28:
            reasons.append(
                f"中文常用字比例異常偏低（{common_ratio * 100:.1f}%，共 {cjk_count} 個中文字），疑似字元映射錯亂／亂碼"
            )

        fffd_count = raw.count("\ufffd")
        if fffd_count >= 3:
            reasons.append(f"文字層包含 {fffd_count} 個無效替代字元 (U+FFFD)")

        is_garbled = bool(font_cmap_mismatch or (cjk_count >= 20 and common_ratio < 0.28) or fffd_count >= 3)
        return {
            "is_garbled": is_garbled,
            "quality_status": "garbled_text" if is_garbled else "ok",
            "cjk_count": cjk_count,
            "common_cjk_ratio": common_ratio,
            "font_cmap_mismatch": font_cmap_mismatch,
            "reasons": reasons,
        }

    @classmethod
    def _parse_page_layout(cls, page, page_num: int, total_pages: int) -> str:
        """
        對單一 PDF 頁面執行結構化版面區域辨識：
        1. 區分左右兩側邊界區 (Left/Right Margins)，獨立擷取，不混雜入主考題
        2. 主要版面區 (Main Body) 依序分離：
           - 頁首考試資訊 (Header)
           - 核心考題與題型選項 (Exam Content)
           - 頁尾與試題提示 (Footer)
        """
        import pymupdf

        w, h = page.rect.width, page.rect.height

        # 1. 偵測左右兩側邊緣裝飾文字 (寬度約 28 pt，避免直排文字滲入題目中央)
        margin_w = 28.0
        left_clip = pymupdf.Rect(0, 0, margin_w, h)
        right_clip = pymupdf.Rect(w - margin_w, 0, w, h)
        main_clip = pymupdf.Rect(margin_w, 0, w - margin_w, h)

        left_text = page.get_text("text", clip=left_clip, sort=True).replace("\n", "").strip()
        right_text = page.get_text("text", clip=right_clip, sort=True).replace("\n", "").strip()

        # 2. 擷取主要區域文字 (sort=True 依自然閱讀順序)
        main_text = page.get_text("text", clip=main_clip, sort=True)
        main_lines = [l.rstrip() for l in main_text.splitlines() if l.strip()]

        header_lines: List[str] = []
        body_lines: List[str] = []
        footer_lines: List[str] = []

        # 頁首關鍵字詞過濾
        header_keywords = [
            "中原大學", "考試命題紙", "科目名稱：", "開課班級：", "教師簽名：",
            "考試時間：", "課程代碼：", "本份試題共", "可攜帶", "應考",
            "直接在命題紙上作答", "請勿在背面命題", "考試總分：", "上學期", "下學期", "期中", "學期 考試"
        ]

        # 頁尾關鍵字詞過濾
        footer_keywords = [
            "教育理念", "請勿在此線以下命題", "請   勿   在   此   線   以   下   命   題"
        ]

        for line in main_lines:
            stripped = line.strip()
            # 判斷是否屬於頁首資訊 (主要在頁面上半部)
            if any(k in stripped for k in header_keywords) and len(body_lines) == 0:
                header_lines.append(stripped)
            # 判斷是否屬於頁尾提示 (在頁面底部)
            elif any(k in stripped for k in footer_keywords):
                footer_lines.append(stripped)
            else:
                body_lines.append(line)

        # 3. 結構化組裝輸出
        sections = [f"--- [第 {page_num} 頁 / 共 {total_pages} 頁] ---"]

        # 邊界獨立註記（若存在）
        margin_notes = []
        if left_text:
            margin_notes.append(f"左側邊界註記：{left_text}")
        if right_text:
            margin_notes.append(f"右側邊界註記：{right_text}")
        if margin_notes:
            sections.append(f"【邊界文字】{' | '.join(margin_notes)}")

        # 頁首資訊
        if header_lines:
            sections.append("【考試資訊】")
            sections.append("\n".join(header_lines))
            sections.append("")

        # 主要考題內容
        if body_lines:
            sections.append("【考題內容】")
            sections.append("\n".join(body_lines))

        # 頁尾說明
        if footer_lines:
            sections.append("")
            sections.append("【頁尾註記】")
            sections.append("\n".join(footer_lines))

        return "\n".join(sections)

    @classmethod
    def extract_text_from_pdf(cls, file_path: str) -> Dict[str, Any]:
        """
        從 PDF 檔案提取純文字，支援多頁結構化與版面區域辨識。
        """
        import pymupdf

        if not os.path.exists(file_path):
            return {
                "success": False,
                "error": "檔案不存在，請確認該檔案是否已被移動或刪除。",
                "text": "",
                "page_count": 0,
                "char_count": 0
            }

        try:
            doc = pymupdf.open(file_path)
            page_count = len(doc)
            
            if page_count == 0:
                doc.close()
                return {
                    "success": False,
                    "error": "PDF 檔案為空白文件，無任何頁面內容。",
                    "text": "",
                    "page_count": 0,
                    "char_count": 0
                }

            extracted_pages = []
            total_chars = 0

            for page_num in range(page_count):
                page = doc[page_num]
                page_text = cls._parse_page_layout(page, page_num + 1, page_count).strip()
                if page_text:
                    extracted_pages.append(page_text)
                    total_chars += len(page_text)
                else:
                    extracted_pages.append(f"--- [第 {page_num + 1} 頁 / 共 {page_count} 頁] ---\n(本頁無可辨識之文字，可能為純掃描圖片)")

            doc.close()
            full_text = "\n\n".join(extracted_pages)

            if total_chars == 0:
                return {
                    "success": False,
                    "error": "未能提取到任何文字。該 PDF 可能為掃描圖片或純圖像組成，缺少可選取之文字圖層。",
                    "text": full_text,
                    "page_count": page_count,
                    "char_count": 0
                }

            return {
                "success": True,
                "error": None,
                "text": full_text,
                "page_count": page_count,
                "char_count": total_chars
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"讀取 PDF 檔案時發生錯誤：{str(e)}（可能檔案損壞或格式不支援）",
                "text": "",
                "page_count": 0,
                "char_count": 0
            }

    @classmethod
    def extract_text_from_docx(cls, file_path: str) -> Dict[str, Any]:
        """
        從 DOCX 檔案提取純文字（包含段落與表格文字）。
        """
        import docx

        if not os.path.exists(file_path):
            return {
                "success": False,
                "error": "檔案不存在，請確認該檔案是否已被移動或刪除。",
                "text": "",
                "paragraph_count": 0,
                "char_count": 0
            }

        try:
            doc = docx.Document(file_path)
            lines = []
            
            # 讀取段落文字
            for p in doc.paragraphs:
                text = p.text.strip()
                if text:
                    lines.append(text)

            # 讀取表格中的文字（許多老師的考卷以表格排版）
            for table in doc.tables:
                for row in table.rows:
                    row_texts = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_texts:
                        lines.append(" | ".join(row_texts))

            full_text = "\n\n".join(lines)
            total_chars = len("".join(lines))
            paragraph_count = len(lines)

            if total_chars == 0:
                return {
                    "success": False,
                    "error": "DOCX 檔案內容為空，未包含任何段落或表格文字。",
                    "text": "",
                    "paragraph_count": 0,
                    "char_count": 0
                }

            return {
                "success": True,
                "error": None,
                "text": full_text,
                "paragraph_count": paragraph_count,
                "char_count": total_chars
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"讀取 DOCX 檔案時發生錯誤：{str(e)}（可能為舊版 .doc 二進制檔案或檔案損毀）",
                "text": "",
                "paragraph_count": 0,
                "char_count": 0
            }

    @classmethod
    def parse_exam_file(cls, file_path: str) -> Dict[str, Any]:
        """
        根據副檔名自動分派至合適的解析引擎（考卷解析專用，回傳整篇字串）。
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            result = cls.extract_text_from_pdf(file_path)
            result["file_type"] = "PDF"
            return result
        elif ext == ".docx":
            result = cls.extract_text_from_docx(file_path)
            result["file_type"] = "DOCX"
            return result
        else:
            return {
                "success": False,
                "error": f"不支援的檔案副檔名：{ext}，僅支援 .pdf 與 .docx 格式。",
                "text": "",
                "file_type": ext,
                "char_count": 0
            }

    # ==================== 教材專用結構化與視覺分流解析引擎 (Textbook Parser v2) ====================

    @classmethod
    def _extract_textbook_page_blocks(cls, page) -> Tuple[str, bool]:
        """以 PyMuPDF 文字區塊幾何座標依閱讀順序重建教材頁面文字。
        - 自動偵測真正雙欄投影片／講義（左欄先讀完、再讀右欄），避免 sort=True 將左右兩欄黏成同一行。
        - 絕不裁切左右邊界、絕不插入考卷標籤【考題內容】。
        回傳：(raw_text, is_two_column)
        """
        w = float(page.rect.width or 1.0)
        h = float(page.rect.height or 1.0)
        mid_x = w * 0.5
        tol_x = w * 0.04

        raw_blocks = page.get_text("blocks") or []
        text_blocks: List[Dict[str, Any]] = []
        for blk in raw_blocks:
            if len(blk) < 7 or blk[6] != 0:
                continue
            x0, y0, x1, y1, text = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), str(blk[4] or "")
            cleaned_lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
            if not cleaned_lines:
                continue
            joined = "\n".join(cleaned_lines)
            text_blocks.append({
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "text": joined,
                "char_len": len(joined.strip()),
            })

        if not text_blocks:
            return "", False

        # 偵測是否為真實雙欄版面（排除頁尾單純頁碼）
        left_col: List[Dict[str, Any]] = []
        right_col: List[Dict[str, Any]] = []
        other_blocks: List[Dict[str, Any]] = []

        for b in text_blocks:
            is_tiny_footer = b["y0"] >= h * 0.88 and b["char_len"] <= 10
            if not is_tiny_footer and b["x1"] <= mid_x + tol_x:
                left_col.append(b)
            elif not is_tiny_footer and b["x0"] >= mid_x - tol_x:
                right_col.append(b)
            else:
                other_blocks.append(b)

        is_two_column = False
        if left_col and right_col:
            left_chars = sum(b["char_len"] for b in left_col)
            right_chars = sum(b["char_len"] for b in right_col)
            min_ly = min(b["y0"] for b in left_col)
            max_ly = max(b["y1"] for b in left_col)
            min_ry = min(b["y0"] for b in right_col)
            max_ry = max(b["y1"] for b in right_col)
            v_overlap = min(max_ly, max_ry) - max(min_ly, min_ry)
            if left_chars >= 12 and right_chars >= 12 and v_overlap >= 18.0:
                is_two_column = True

        if is_two_column:
            col_top = min(min(b["y0"] for b in left_col), min(b["y0"] for b in right_col))
            above = sorted(
                [b for b in other_blocks if b["y0"] < col_top],
                key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)),
            )
            below = sorted(
                [b for b in other_blocks if b["y0"] >= col_top],
                key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)),
            )
            left_sorted = sorted(left_col, key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)))
            right_sorted = sorted(right_col, key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)))
            ordered = above + left_sorted + right_sorted + below
        else:
            ordered = sorted(text_blocks, key=lambda b: (round(b["y0"], 1), round(b["x0"], 1)))

        raw_text = "\n\n".join(b["text"] for b in ordered).strip()
        return raw_text, is_two_column

    @classmethod
    def _extract_page_tables_markdown(cls, page) -> List[Dict[str, Any]]:
        """安全擷取 PDF 頁面中的結構化表格並轉為 Markdown 格式。"""
        tables_out: List[Dict[str, Any]] = []
        try:
            finder = page.find_tables()
            found_tables = getattr(finder, "tables", None) or []
        except Exception:
            return tables_out

        for idx, tbl in enumerate(found_tables, start=1):
            try:
                rows_raw = tbl.extract() or []
            except Exception:
                continue
            rows: List[List[str]] = []
            for r in rows_raw:
                if not isinstance(r, (list, tuple)):
                    continue
                cleaned_row = [re.sub(r"\s+", " ", str(c or "")).strip() for c in r]
                if any(cleaned_row):
                    rows.append(cleaned_row)
            if len(rows) < 2:
                continue
            col_count = max(len(r) for r in rows)
            if col_count < 2:
                continue
            normalized_rows = [r + [""] * (col_count - len(r)) for r in rows]
            header = normalized_rows[0]
            md_lines = [
                "| " + " | ".join(c.replace("|", "\\|") for c in header) + " |",
                "| " + " | ".join(["---"] * col_count) + " |",
            ]
            for r in normalized_rows[1:]:
                md_lines.append("| " + " | ".join(c.replace("|", "\\|") for c in r) + " |")
            tables_out.append({
                "table_index": idx,
                "row_count": len(normalized_rows),
                "col_count": col_count,
                "markdown": "\n".join(md_lines),
            })
        return tables_out

    @classmethod
    def _analyze_text_pua_and_formulas(cls, raw_text: str) -> Dict[str, Any]:
        """分析原始文字中的 PUA 編碼字元與疑似破損數學公式。
        原則：
        1. 絕不把「刪除所有 PUA 字元」視為已修復公式；僅行首確定為項目符號者轉為 '• '。
        2. 句中或非項目符號之 PUA 一律以顯式標記 '[SYM?]' 保留位置，並標記 suspected_formula_encoding_loss。
        3. 同時偵測垂直分式／下標斷裂（如 'P(A) = P(A and B ) + ... 1 2 k'）。
        """
        pua_chars = _PUA_CHAR_RE.findall(raw_text or "")
        pua_char_count = len(pua_chars)
        non_bullet_pua_count = 0
        out_lines: List[str] = []

        for line in (raw_text or "").splitlines():
            work = line
            m = _LINE_LEAD_PUA_RE.match(work)
            if m and ord(m.group(2)) in _SAFE_BULLET_PUA_CODEPOINTS:
                work = f"{m.group(1)}• {work[m.end():]}"
            # 剩餘 PUA 字元不得靜默刪除：以 [SYM?] 顯式標示，保留可能遺失的數學符號位置
            remaining_pua = _PUA_CHAR_RE.findall(work)
            if remaining_pua:
                non_bullet_pua_count += len(remaining_pua)
                work = _PUA_CHAR_RE.sub("[SYM?]", work)
            out_lines.append(work)

        clean_text = "\n".join(out_lines).strip()
        broken_formula_lines = 0
        for ln in out_lines:
            s = ln.strip()
            if not s:
                continue
            if _BROKEN_SUBSCRIPT_LINE_RE.search(s) and _DANGLING_INDEX_TOKENS_RE.search(s):
                broken_formula_lines += 1
            elif "P(" in s and re.search(r"\+\s+\+|\b[A-Za-z]\s*\)\s*(?:\+|=)?\s*$", s):
                broken_formula_lines += 1
            elif re.search(r"\bP\s*\(\s*[A-Za-z]\s*\|\s*[A-Za-z]\s*\)\s*P\s*\(\s*[A-Za-z]\s*\)", s):
                # 常見貝氏公式分母脫落特徵
                if not re.search(r"/|÷", s):
                    broken_formula_lines += 1

        has_math_clue = bool(_MATH_CLUE_RE.search(clean_text))
        suspected_formula_encoding_loss = bool(
            (non_bullet_pua_count >= 1 and (has_math_clue or non_bullet_pua_count >= 2))
            or broken_formula_lines >= 1
        )

        return {
            "clean_text": clean_text,
            "pua_char_count": pua_char_count,
            "non_bullet_pua_count": non_bullet_pua_count,
            "broken_formula_lines": broken_formula_lines,
            "suspected_formula_encoding_loss": suspected_formula_encoding_loss,
        }

    @classmethod
    def triage_visual_pages(
        cls,
        pages: Sequence[Dict[str, Any]],
        *,
        max_vision_pages: int = 16,
        pinned_pages: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """視覺頁面分流器（Visual Page Triage）：
        - max_vision_pages 預設 16，可依使用者或執行策略自由調整（>= 0）。
        - pinned_pages（使用者手動指定必看頁）最高優先，永不被自動排序擠出。
        - 超過上限時誠實回報 skipped_budget_pages，絕不假裝已看懂未解析頁面。
        """
        if isinstance(max_vision_pages, bool) or not isinstance(max_vision_pages, int) or max_vision_pages < 0:
            raise ValueError(f"max_vision_pages 必須為 >= 0 的整數：{max_vision_pages!r}")

        valid_page_nums = {
            int(p["page"])
            for p in pages
            if isinstance(p, dict) and isinstance(p.get("page"), int) and not isinstance(p.get("page"), bool)
        }
        pinned_ordered: List[int] = []
        seen_pinned = set()
        for pn in (pinned_pages or []):
            if isinstance(pn, bool) or not isinstance(pn, int):
                continue
            if pn in valid_page_nums and pn not in seen_pinned:
                seen_pinned.add(pn)
                pinned_ordered.append(pn)

        from src.data.study_note_quality import is_administrative_page

        candidates: List[Dict[str, Any]] = []
        not_needed: List[int] = []
        admin_excluded: List[int] = []

        for p in pages:
            if not isinstance(p, dict) or not isinstance(p.get("page"), int):
                continue
            pnum = int(p["page"])
            signals = list(p.get("visual_signals") or [])
            priority = int(p.get("visual_priority") or 0)
            is_pinned = pnum in seen_pinned
            is_admin = bool(p.get("is_administrative_page")) or is_administrative_page(
                str(p.get("raw_text") or p.get("text") or ""),
                page_number=pnum,
            )

            if is_pinned:
                reasons = ["user_pinned"] + [s for s in signals if s != "user_pinned"]
                candidates.append({
                    "page": pnum,
                    "reasons": reasons,
                    "priority": 1000 + priority,
                    "is_pinned": True,
                })
            elif is_admin and "suspected_formula_encoding_loss" not in signals and "complex_vector_diagram" not in signals:
                # 行政封面／教師與助教聯絡頁降權排除，不擠佔有效程式碼／圖表頁視覺配額
                admin_excluded.append(pnum)
                not_needed.append(pnum)
            elif signals and priority > 0:
                candidates.append({
                    "page": pnum,
                    "reasons": signals,
                    "priority": priority,
                    "is_pinned": False,
                })
            else:
                not_needed.append(pnum)

        # 依優先級降冪、同優先級依頁碼升冪排序
        candidates.sort(key=lambda item: (-item["priority"], item["page"]))

        # 若 pinned 數量超過 max_vision_pages，仍遵守 max_vision_pages 配額，但先排 pinned
        selected = candidates[:max_vision_pages]
        skipped = candidates[max_vision_pages:]

        return {
            "max_vision_pages": max_vision_pages,
            "pinned_pages": pinned_ordered,
            "selected_pages": selected,
            "skipped_budget_pages": skipped,
            "not_needed_pages": sorted(not_needed),
            "admin_excluded_pages": sorted(admin_excluded),
            "candidate_count": len(candidates),
            "exceeded_budget": len(skipped) > 0,
        }

    @classmethod
    def recommend_page_render_profile(cls, page_info: Dict[str, Any]) -> Dict[str, Any]:
        """依頁面特徵動態決定 PNG 算繪解析度，避免整份教材統一過低或過高。

        - 一般文字投影片：120 DPI / max_dimension 1024 (standard)
        - 掃描／低文字高圖頁：160 DPI / max_dimension 1400 (scan_enhanced)
        - 公式／矩陣／密集表格／複雜向量圖：192 DPI / max_dimension 1600 (high_detail_formula_table)
        """
        signals = set(str(s) for s in (page_info.get("visual_signals") or []))
        text = str(page_info.get("raw_text") or page_info.get("text") or "")
        drawing_cnt = int(page_info.get("drawing_count") or 0)
        image_cnt = int(page_info.get("image_count") or 0)

        high_detail_signals = {
            "suspected_formula_encoding_loss",
            "complex_vector_diagram",
            "dense_table",
            "math_formula_dense",
        }
        has_math_density = bool(
            _MATH_CLUE_RE.search(text)
            and (
                drawing_cnt >= 15
                or len(re.findall(r"[=∑∫∏√±≤≥≠∞∂]|矩陣|matrix|表格|table", text, flags=re.IGNORECASE)) >= 3
            )
        )
        has_dense_table = (text.count("|") >= 6) or (text.count("\t") >= 8)

        if (signals & high_detail_signals) or has_math_density or has_dense_table:
            return {"dpi": 192, "max_dimension": 1600, "profile": "high_detail_formula_table"}

        if (
            "low_text_image_page" in signals
            or "scanned_image_page" in signals
            or (image_cnt > 0 and len(text.strip()) < 120)
        ):
            return {"dpi": 160, "max_dimension": 1400, "profile": "scan_enhanced"}

        return {"dpi": 120, "max_dimension": 1024, "profile": "standard"}

    @classmethod
    def compute_adaptive_vision_budget(
        cls,
        pages: Sequence[Dict[str, Any]],
        *,
        base_budget: int = 16,
        hard_cap: int = 36,
    ) -> Dict[str, Any]:
        """依教材總頁數、掃描頁比例與公式密度計算可控的視覺頁面預算（有明確硬上限）。"""
        total_pages = len(pages)
        if base_budget <= 0 or total_pages <= 0:
            return {
                "base_budget": max(0, int(base_budget)),
                "effective_budget": max(0, int(base_budget)),
                "hard_cap": hard_cap,
                "total_pages": total_pages,
                "scanned_pages": 0,
                "scanned_ratio": 0.0,
                "formula_pages": 0,
                "formula_ratio": 0.0,
                "reason": "base_budget_zero_or_empty",
            }

        scanned_pages = 0
        formula_pages = 0
        candidate_pages = 0
        for p in pages:
            if not isinstance(p, dict):
                continue
            signals = set(str(s) for s in (p.get("visual_signals") or []))
            text = str(p.get("raw_text") or p.get("text") or "")
            img_cnt = int(p.get("image_count") or 0)
            prio = int(p.get("visual_priority") or 0)
            if signals and prio > 0:
                candidate_pages += 1
            if (
                "low_text_image_page" in signals
                or "scanned_image_page" in signals
                or (img_cnt > 0 and len(text.strip()) < 120)
            ):
                scanned_pages += 1
            if "suspected_formula_encoding_loss" in signals or "math_formula_dense" in signals:
                formula_pages += 1

        scanned_ratio = scanned_pages / total_pages
        formula_ratio = formula_pages / total_pages

        bonus = 0
        reason = "base_budget_sufficient"
        if total_pages >= 30 and scanned_ratio >= 0.5:
            bonus = 12
            reason = "long_scanned_pdf_expanded"
        elif total_pages >= 25 and (scanned_ratio >= 0.25 or formula_ratio >= 0.25):
            bonus = 8
            reason = "long_visual_or_formula_dense_expanded"
        elif formula_pages >= 6 or candidate_pages > base_budget:
            bonus = 4
            reason = "moderate_visual_overflow_expanded"

        effective = min(hard_cap, total_pages, base_budget + bonus)
        effective = max(min(base_budget, total_pages), effective)
        return {
            "base_budget": base_budget,
            "effective_budget": effective,
            "hard_cap": hard_cap,
            "total_pages": total_pages,
            "scanned_pages": scanned_pages,
            "scanned_ratio": round(scanned_ratio, 3),
            "formula_pages": formula_pages,
            "formula_ratio": round(formula_ratio, 3),
            "reason": reason,
        }

    @classmethod
    def render_page_png_base64(
        cls,
        file_path: str,
        page_number: int,
        *,
        dpi: int = 120,
        max_dimension: int = 1024,
    ) -> Dict[str, Any]:
        """將 PDF 指定真實頁碼（1-based）算繪為 PNG base64 供雲端多模態模型閱讀。
        失敗時回傳結構化失敗資訊，絕不偽裝成功。
        """
        import pymupdf

        if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
            return {
                "success": False,
                "page": page_number,
                "mime_type": None,
                "base64": "",
                "width": 0,
                "height": 0,
                "byte_size": 0,
                "error": f"無效的頁碼：{page_number!r}",
            }
        if not file_path or not os.path.exists(file_path):
            return {
                "success": False,
                "page": page_number,
                "mime_type": None,
                "base64": "",
                "width": 0,
                "height": 0,
                "byte_size": 0,
                "error": "找不到原始 PDF 檔案，無法執行頁面視覺算繪。",
            }

        try:
            doc = pymupdf.open(file_path)
            try:
                if page_number > len(doc):
                    return {
                        "success": False,
                        "page": page_number,
                        "mime_type": None,
                        "base64": "",
                        "width": 0,
                        "height": 0,
                        "byte_size": 0,
                        "error": f"頁碼 {page_number} 超出 PDF 總頁數（{len(doc)} 頁）。",
                    }
                page = doc[page_number - 1]
                safe_dpi = max(72, min(220, int(dpi)))
                safe_max_dim = max(512, min(1800, int(max_dimension)))
                zoom = max(0.5, min(3.2, float(safe_dpi) / 72.0))
                longest = max(float(page.rect.width or 1.0), float(page.rect.height or 1.0))
                if longest * zoom > safe_max_dim:
                    zoom = safe_max_dim / longest
                mat = pymupdf.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                png_bytes = pix.tobytes("png")
                b64 = base64.b64encode(png_bytes).decode("ascii")
                return {
                    "success": True,
                    "page": page_number,
                    "mime_type": "image/png",
                    "base64": b64,
                    "width": int(pix.width),
                    "height": int(pix.height),
                    "byte_size": len(png_bytes),
                    "error": None,
                }
            finally:
                doc.close()
        except Exception as e:
            return {
                "success": False,
                "page": page_number,
                "mime_type": None,
                "base64": "",
                "width": 0,
                "height": 0,
                "byte_size": 0,
                "error": f"算繪第 {page_number} 頁圖片失敗：{str(e)}",
            }

    @classmethod
    def extract_textbook_pdf(
        cls,
        file_path: str,
        *,
        max_vision_pages: int = 16,
        pinned_pages: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """教材專用結構化 PDF 解析引擎（textbook-v2.0）：
        - 以區塊座標還原單欄／雙欄正確閱讀順序，絕不使用考卷裁切或插入【考題內容】標籤。
        - 保留每頁 raw_text（完整含原始 PUA）與 clean_text（不靜默刪公式符號），並擷取表格 Markdown。
        - 收集圖片、大面積圖片比例、向量圖路徑與公式破損訊號，產出 Visual Page Triage 預覽清單。
        - 向後相容既有 extract_structured_pdf 回傳格式（pages[i] 仍含 page, text, char_count）。
        """
        import pymupdf

        if not os.path.exists(file_path):
            return {
                "success": False,
                "error": "檔案不存在，請確認該檔案是否已被移動或刪除。",
                "parser_version": TEXTBOOK_PARSER_VERSION,
                "pages": [],
                "page_count": 0,
                "char_count": 0,
                "visual_triage": None,
            }

        try:
            doc = pymupdf.open(file_path)
            try:
                page_count = len(doc)
                if page_count == 0:
                    return {
                        "success": False,
                        "error": "PDF 檔案為空白文件，無任何頁面內容。",
                        "parser_version": TEXTBOOK_PARSER_VERSION,
                        "pages": [],
                        "page_count": 0,
                        "char_count": 0,
                        "visual_triage": None,
                    }

                structured_pages: List[Dict[str, Any]] = []
                total_chars = 0

                for page_idx in range(page_count):
                    page = doc[page_idx]
                    pnum = page_idx + 1
                    page_area = max(1.0, float(page.rect.width or 1.0) * float(page.rect.height or 1.0))

                    raw_text, is_two_column = cls._extract_textbook_page_blocks(page)
                    pua_info = cls._analyze_text_pua_and_formulas(raw_text)
                    clean_text = pua_info["clean_text"]
                    try:
                        page_fonts = page.get_fonts(full=True) or []
                    except Exception:
                        page_fonts = []
                    garbled_info = cls.detect_chinese_garbled_text(clean_text, fonts=page_fonts)

                    try:
                        drawing_count = len(page.get_drawings() or [])
                    except Exception:
                        drawing_count = 0

                    # 僅在頁面具足夠框線繪圖時執行表格偵測（略過僅有投影片外框的頁面，兼顧速度與準確度）
                    tables = cls._extract_page_tables_markdown(page) if drawing_count >= 12 else []

                    # 圖片與向量圖視覺資訊
                    images_meta = page.get_images(full=True) or []
                    image_count = len(images_meta)
                    max_img_ratio = 0.0
                    meaningful_image_count = 0
                    try:
                        for info in (page.get_image_info(xrefs=True) or []):
                            bbox = info.get("bbox")
                            if bbox and len(bbox) == 4:
                                iw = max(0.0, float(bbox[2]) - float(bbox[0]))
                                ih = max(0.0, float(bbox[3]) - float(bbox[1]))
                                ratio = (iw * ih) / page_area
                                if ratio > max_img_ratio:
                                    max_img_ratio = ratio
                                if ratio >= 0.04:
                                    meaningful_image_count += 1
                    except Exception:
                        meaningful_image_count = image_count

                    clean_len = len(clean_text)
                    compact_len = len(re.sub(r"\s+", "", clean_text))
                    low_text_image = (compact_len < 150 and image_count >= 1)
                    large_embedded_image = (meaningful_image_count >= 1 and max_img_ratio >= 0.09)
                    complex_vector_diagram = (drawing_count >= 25)
                    suspected_formula_loss = bool(pua_info["suspected_formula_encoding_loss"])

                    visual_signals: List[str] = []
                    visual_priority = 0
                    if low_text_image:
                        visual_signals.append("low_text_image")
                        visual_priority += 100
                    if suspected_formula_loss:
                        visual_signals.append("suspected_formula_encoding_loss")
                        visual_priority += 85 + min(15, int(pua_info["non_bullet_pua_count"]) + int(pua_info["broken_formula_lines"]) * 3)
                    if complex_vector_diagram:
                        visual_signals.append("complex_vector_diagram")
                        visual_priority += 75
                    if large_embedded_image and not low_text_image:
                        visual_signals.append("large_embedded_image")
                        visual_priority += 60
                    from src.data.study_note_quality import is_administrative_page

                    is_admin_page = is_administrative_page(raw_text, page_number=pnum)
                    # 行政封面／教師助教聯絡頁降權排除，避免擠佔有效公式／程式碼／架構圖視覺配額
                    if is_admin_page and visual_priority > 0 and not suspected_formula_loss and not complex_vector_diagram:
                        visual_priority = 0
                    elif pnum == 1 and visual_priority > 0 and not suspected_formula_loss and not complex_vector_diagram:
                        visual_priority = max(10, visual_priority - 60)
                    elif visual_priority > 0 and re.search(r"(?:^|\n)\s*[A-D]\)\s+", clean_text) and re.search(r"\bAnswer\s*:", clean_text, re.IGNORECASE):
                        visual_priority = max(15, visual_priority - 50)

                    # 若有結構化表格，附上清楚標記供下游 AI 與搜尋閱讀（保留 raw_text 不變）
                    display_text = clean_text
                    if tables and len(tables) <= 4:
                        table_blocks = [t["markdown"] for t in tables if t.get("markdown")]
                        if table_blocks:
                            display_text = (
                                f"{clean_text}\n\n[頁內結構化表格]\n" + "\n\n".join(table_blocks)
                            ).strip()

                    total_chars += len(display_text)

                    if garbled_info["is_garbled"]:
                        if "garbled_chinese_text" not in visual_signals:
                            visual_signals.append("garbled_chinese_text")
                        visual_priority = max(visual_priority, 95)

                    structured_pages.append({
                        "page": pnum,
                        "text": display_text,
                        "raw_text": raw_text,
                        "clean_text": clean_text,
                        "char_count": len(display_text),
                        "text_quality": garbled_info["quality_status"],
                        "is_garbled_text": garbled_info["is_garbled"],
                        "garbled_reasons": garbled_info["reasons"],
                        "common_cjk_ratio": garbled_info["common_cjk_ratio"],
                        "is_two_column": is_two_column,
                        "tables": tables,
                        "table_count": len(tables),
                        "image_count": image_count,
                        "meaningful_image_count": meaningful_image_count,
                        "max_image_area_ratio": round(max_img_ratio, 4),
                        "drawing_count": drawing_count,
                        "pua_char_count": pua_info["pua_char_count"],
                        "non_bullet_pua_count": pua_info["non_bullet_pua_count"],
                        "broken_formula_lines": pua_info["broken_formula_lines"],
                        "suspected_formula_encoding_loss": suspected_formula_loss,
                        "is_administrative_page": is_admin_page,
                        "visual_signals": visual_signals,
                        "visual_priority": visual_priority,
                    })

                visual_triage = cls.triage_visual_pages(
                    structured_pages,
                    max_vision_pages=max_vision_pages,
                    pinned_pages=pinned_pages,
                )

                garbled_pages = [p["page"] for p in structured_pages if p.get("is_garbled_text")]
                doc_quality = "garbled_text" if garbled_pages else "ok"
                blocked_downstream = bool(garbled_pages and len(garbled_pages) >= max(1, len(structured_pages) / 2))
                quality_warning = (
                    f"偵測到第 {', '.join(str(x) for x in garbled_pages)} 頁中文文字編碼異常（疑似 PDF 字型 CMap 映射錯亂），"
                    "為避免亂碼污染後續教材重點整理、知識庫與問答，已標記為解析品質不合格；建議改用內嵌正確字型之 PDF 重新匯出後上傳。"
                    if garbled_pages
                    else None
                )

                return {
                    "success": True,
                    "error": None,
                    "parser_version": TEXTBOOK_PARSER_VERSION,
                    "pages": structured_pages,
                    "page_count": page_count,
                    "char_count": total_chars,
                    "text_quality": doc_quality,
                    "garbled_pages": garbled_pages,
                    "blocked_for_downstream": blocked_downstream,
                    "quality_warning": quality_warning,
                    "visual_triage": visual_triage,
                }
            finally:
                doc.close()

        except Exception as e:
            return {
                "success": False,
                "error": f"結構化解析 PDF 教材時發生錯誤：{str(e)}",
                "parser_version": TEXTBOOK_PARSER_VERSION,
                "pages": [],
                "page_count": 0,
                "char_count": 0,
                "visual_triage": None,
            }

    @classmethod
    def extract_structured_pdf(cls, file_path: str) -> Dict[str, Any]:
        """教材結構化 PDF 解析入口（向後相容既有鍵值，底層升級為教材專用 textbook-v2.0 引擎）。"""
        return cls.extract_textbook_pdf(file_path)

    @classmethod
    def extract_structured_docx(cls, file_path: str) -> Dict[str, Any]:
        """
        針對教材之結構化 DOCX 解析：
        - 循序擷取段落與表格
        - 保留段落序號 (paragraph_index)
        - 辨識段落樣式/標題層級 (Heading 1, Heading 2 等)
        - 表格逐行解析並記錄 table_index
        - 不自行推測 DOCX 頁碼
        """
        import docx

        if not os.path.exists(file_path):
            return {
                "success": False,
                "error": "檔案不存在，請確認該檔案是否已被移動或刪除。",
                "sections": [],
                "paragraph_count": 0,
                "table_count": 0,
                "char_count": 0
            }

        try:
            doc = docx.Document(file_path)
            sections: List[Dict[str, Any]] = []
            total_chars = 0
            p_idx = 0

            # 循序擷取段落
            for p in doc.paragraphs:
                text = p.text.strip()
                if text:
                    p_idx += 1
                    p_len = len(text)
                    total_chars += p_len
                    style_name = p.style.name if p.style else "Normal"
                    is_heading = style_name.startswith("Heading") or style_name.startswith("標題")

                    sections.append({
                        "type": "heading" if is_heading else "paragraph",
                        "index": p_idx,
                        "style": style_name,
                        "text": text,
                        "char_count": p_len
                    })

            # 擷取表格
            t_idx = 0
            for table in doc.tables:
                t_idx += 1
                table_rows = []
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        table_rows.append(row_cells)

                if table_rows:
                    t_text = "\n".join([" | ".join(r) for r in table_rows])
                    t_len = len(t_text)
                    total_chars += t_len
                    sections.append({
                        "type": "table",
                        "index": t_idx,
                        "rows": table_rows,
                        "text": t_text,
                        "char_count": t_len
                    })

            return {
                "success": True,
                "error": None,
                "sections": sections,
                "paragraph_count": p_idx,
                "table_count": t_idx,
                "char_count": total_chars
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"結構化解析 DOCX 教材時發生錯誤：{str(e)}",
                "sections": [],
                "paragraph_count": 0,
                "table_count": 0,
                "char_count": 0
            }

    @classmethod
    def parse_material_file(cls, file_path: str) -> Dict[str, Any]:
        """
        教材結構化解析分派入口：
        根據檔案副檔名呼叫對應之結構化提取函式。
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            res = cls.extract_structured_pdf(file_path)
            res["file_type"] = "PDF"
            return res
        elif ext == ".docx":
            res = cls.extract_structured_docx(file_path)
            res["file_type"] = "DOCX"
            return res
        else:
            return {
                "success": False,
                "error": f"不支援的教材檔案格式：{ext}，僅支援 .pdf 與 .docx 格式。",
                "file_type": ext,
                "char_count": 0
            }
