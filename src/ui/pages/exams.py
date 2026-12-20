# src/ui/pages/exams.py
"""
教師考題分析 - 「考題上傳、管理、檢視與題目切割」介面模組。

功能包含：
1. 批量上傳 PDF / DOCX 考題
2. 設定科目、授課教師、考試年份、考試類型
3. 顯示目前已儲存的考題清單表格 (檔名、科目、教師、年份、類型、大小、上傳時間)
4. 選取指定考題進行讀取與雙模式檢視：
   - 模式一【文字辨識模式】：顯示 PyMuPDF / python-docx 提取之結構化文字
   - 模式二【原始考卷預覽】：PDF 使用原生 PDF Viewer 嵌入呈現（支援翻頁、縮放與跳頁）
5. 考題辨識與切割（核心新功能）：
   - 點擊「開始辨識題目」，將整份考卷文字拆解為單題結構
   - 顯示題目總數、題型分布統計與待確認數量
   - 獨立卡片呈現每題：題號、題型、題目內容、選項、辨識狀態、所在頁碼
6. 選取指定考題進行實體檔案、中繼資料與切割題目的完整刪除
7. 清晰的成功與失敗提示訊息
"""
import os
import html
from urllib.parse import quote
import gradio as gr
from typing import List, Tuple, Dict, Any, Optional
from src.data.exam_service import ExamService, exam_storage_scope
from src.data.user_storage_context import UserStorageContext
from src.data.parser_service import DocumentParserService
from src.data.question_service import QuestionService
from src.data.analysis_service import AnalysisService
from src.data.ai_analysis_service import AIAnalysisService
from src.data.mapping_service import MappingService
from src.ui.pages.teacher_style_panel import (
    TeacherStyleUIController,
    render_teacher_style_panel,
)

def _format_exam_table_data() -> Tuple[List[List[str]], List[Tuple[str, str]]]:
    """將現有考題轉為 Dataframe 表格展示格式與 Dropdown 選單項目"""
    records = ExamService.get_all_exams()
    rows = []
    choices = []
    
    for r in records:
        rows.append([
            r.get("filename", ""),
            r.get("subject", ""),
            r.get("teacher", ""),
            str(r.get("year", "")),
            r.get("exam_type", ""),
            r.get("file_size", ""),
            r.get("created_at", "")
        ])
        # 下拉選單顯示識別字串，值綁定 record id
        display_label = f"[{r.get('subject')}] {r.get('filename')} ({r.get('exam_type')}, {r.get('year')}年)"
        choices.append((display_label, r.get("id")))
        
    return rows, choices

def _render_questions_html(questions: List[Dict[str, Any]], stats: Dict[str, Any]) -> str:
    """產生題目切割結果的 HTML 統計與卡片清單 (支援選擇題與計算題差別渲染)"""
    if not questions:
        return """
        <div style="padding: 30px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
            點擊上方「開始辨識題目」後，系統將自動解析各題題號、題型、題目內文、子題、表格與數學公式，並在此呈現結構化題目卡片。
        </div>
        """

    total = stats.get("total_questions", len(questions))
    type_counts = stats.get("type_counts", {})
    needs_review = stats.get("needs_review_count", 0)

    # 1. 頂部統計指標膠囊
    type_pills = "".join([
        f'<span class="sf-badge badge-primary" style="margin-right: 6px; font-size: 12px;">{k}：{v} 題</span>'
        for k, v in type_counts.items()
    ])

    review_pill = f'<span class="sf-badge badge-warning" style="font-size: 12px;">待確認：{needs_review} 題</span>' if needs_review > 0 else '<span class="sf-badge badge-success" style="font-size: 12px;">全部題目已完成初步辨識</span>'

    stats_html = f"""
    <div style="padding: 14px 18px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 16px;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px;">
            <div style="font-size: 15px; font-weight: 700; color: #0F172A;">
                📊 考題切割統計：共成功辨識 <span style="color: #2563EB;">{total}</span> 道題目
            </div>
            <div>
                {review_pill}
            </div>
        </div>
        <div style="display: flex; flex-wrap: wrap; gap: 6px; align-items: center;">
            <span style="font-size: 12px; color: #64748B; font-weight: 600;">題型分佈：</span>
            {type_pills}
        </div>
    </div>
    """

    # 2. 題目卡片清單
    cards_html = []
    for q in questions:
        q_num = q.get("display_number", f"第 {q.get('number')} 題")
        q_type = q.get("question_type", "其他／待確認")
        split_confidence = q.get("split_confidence", q.get("confidence", "待確認"))
        content_status = q.get("content_status", "內容完整" if not ("待確認" in split_confidence or q.get("formula_needs_review") or q.get("table_needs_review")) else "需確認")
        page = q.get("page", 1)
        stem = q.get("stem", "").replace("\n", "<br>")
        options = q.get("options", [])
        sub_questions = q.get("sub_questions", [])
        tables = q.get("tables", [])
        formulas = q.get("formulas", [])
        is_calc = q_type == "計算題"

        # 狀態標籤樣式：分開顯示「題目切割信心」與「內容確認狀態」
        is_split_high = "高信心" in split_confidence
        split_badge = f'<span class="sf-badge badge-success">切割：{split_confidence}</span>' if is_split_high else f'<span class="sf-badge badge-warning">切割：{split_confidence}</span>'
        
        is_content_ok = content_status == "內容完整"
        content_badge = f'<span class="sf-badge badge-success">內容：{content_status}</span>' if is_content_ok else f'<span class="sf-badge badge-warning" style="background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A;">內容：{content_status}</span>'
        
        type_badge = f'<span class="sf-badge badge-primary">{q_type}</span>'

        # 區塊 1：選擇題選項 (僅選擇題顯示，計算題絕對不顯示「題目選項」標籤)
        options_html = ""
        if options and not is_calc:
            opts_items = "".join([f'<li style="margin-bottom: 4px; color: #334155; font-size: 13px;">{opt}</li>' for opt in options])
            options_html = f"""
            <div style="margin-top: 10px; padding: 10px 14px; background: #F1F5F9; border-radius: 6px;">
                <div style="font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 6px;">題目選項：</div>
                <ul style="margin: 0; padding-left: 20px;">
                    {opts_items}
                </ul>
            </div>
            """

        # 區塊 2：計算題子題列表 (如 (1)、(2))
        sub_questions_html = ""
        if sub_questions:
            subs_items = []
            for sub in sub_questions:
                sub_num = sub.get("sub_number", "")
                sub_text = sub.get("text", "")
                sub_score = sub.get("score", "")
                
                # 防禦配分重複：若 sub_text 已經包含 sub_score，則不再額外附加 score pill
                score_pill = ""
                if sub_score and sub_score not in sub_text:
                    score_pill = f' <span class="sf-badge badge-primary" style="font-size: 11px; padding: 1px 6px; margin-left: 4px;">{sub_score}</span>'
                    
                subs_items.append(
                    f'<li style="margin-bottom: 6px; color: #1E293B; font-size: 13px; line-height: 1.5;">'
                    f'<strong style="color: #2563EB;">{sub_num}</strong> {sub_text}{score_pill}</li>'
                )
            sub_questions_html = f"""
            <div style="margin-top: 12px; padding: 12px 14px; background: #EFF6FF; border: 1px solid #DBEAFE; border-radius: 6px;">
                <div style="font-size: 12px; font-weight: 700; color: #1D4ED8; margin-bottom: 6px; display: flex; align-items: center; gap: 6px;">
                    <span>📌 計算題子題：</span>
                </div>
                <ul style="margin: 0; padding-left: 20px;">
                    {"".join(subs_items)}
                </ul>
            </div>
            """

        # 區塊 3：表格與數據結構展示
        tables_html = ""
        if tables:
            for tbl in tables:
                headers = tbl.get("headers", [])
                rows = tbl.get("rows", [])
                raw_lines = tbl.get("raw_lines", [])
                needs_tbl_review = tbl.get("needs_review", False)
                tbl_review_badge = '<span class="sf-badge badge-warning" style="font-size: 11px; margin-left: 8px;">數據待人工確認</span>' if needs_tbl_review else '<span class="sf-badge badge-success" style="font-size: 11px; margin-left: 8px;">表格結構已解析</span>'

                th_cells = "".join([f'<th style="border: 1px solid #CBD5E1; padding: 6px 10px; background: #F8FAFC; text-align: left; font-size: 12px; color: #334155;">{h}</th>' for h in headers])
                tr_rows = []
                for r in rows:
                    td_cells = "".join([f'<td style="border: 1px solid #E2E8F0; padding: 6px 10px; font-size: 13px; color: #1E293B;">{cell}</td>' for cell in r])
                    tr_rows.append(f'<tr>{td_cells}</tr>')

                raw_tbl_text = "\n".join(raw_lines) if raw_lines else ""
                raw_tbl_block = f"""
                <details style="margin-top: 6px; font-size: 12px; color: #64748B;">
                    <summary style="cursor: pointer; color: #2563EB;">檢視表格原始擷取文字</summary>
                    <pre style="margin-top: 4px; padding: 6px 8px; background: #F1F5F9; border-radius: 4px; font-size: 11px; white-space: pre-wrap;">{raw_tbl_text}</pre>
                </details>
                """ if raw_tbl_text else ""

                tables_html += f"""
                <div style="margin-top: 12px; padding: 12px 14px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px;">
                    <div style="font-size: 12px; font-weight: 700; color: #0F172A; margin-bottom: 8px; display: flex; align-items: center;">
                        <span>📊 表格及數據：</span>
                        {tbl_review_badge}
                    </div>
                    <div style="overflow-x: auto;">
                        <table style="width: 100%; border-collapse: collapse; background: #FFFFFF; border-radius: 4px;">
                            <thead><tr>{th_cells}</tr></thead>
                            <tbody>{"".join(tr_rows)}</tbody>
                        </table>
                    </div>
                    {raw_tbl_block}
                </div>
                """

        # 區塊 4：數學公式與分段函數展示
        formulas_html = ""
        if formulas:
            for fml in formulas:
                raw_text = fml.get("raw_text", "")
                needs_fml_review = fml.get("needs_review", False)
                fml_badge = '<span class="sf-badge badge-warning" style="font-size: 11px; margin-left: 8px;">公式需要人工確認</span>' if needs_fml_review else '<span class="sf-badge badge-success" style="font-size: 11px; margin-left: 8px;">公式已提取</span>'
                fml_note = f'<div style="font-size: 12px; color: #D97706; margin-top: 6px; font-weight: 500;">⚠️ {fml.get("note", "公式符號與分段排版建議切換至「原始考卷預覽」對照核對")}</div>' if needs_fml_review else ""

                formulas_html += f"""
                <div style="margin-top: 12px; padding: 12px 14px; background: #FEF3C7; border: 1px solid #FDE68A; border-radius: 6px;">
                    <div style="font-size: 12px; font-weight: 700; color: #92400E; margin-bottom: 6px; display: flex; align-items: center;">
                        <span>📐 數學公式 / 函數定義：</span>
                        {fml_badge}
                    </div>
                    <pre style="margin: 0; padding: 8px 12px; background: #FFFBEB; border: 1px dashed #FCD34D; border-radius: 4px; font-family: 'Fira Code', 'Courier New', monospace; font-size: 13px; color: #78350F; white-space: pre-wrap; line-height: 1.5;">{raw_text}</pre>
                    {fml_note}
                </div>
                """

        stem_block = f"""
        <div style="font-size: 14px; color: #1E293B; line-height: 1.6;">
            {stem}
        </div>
        """ if stem else ""

        card = f"""
        <div style="padding: 16px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 12px; box-shadow: 0 1px 2px 0 rgba(0,0,0,0.03);">
            <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #F1F5F9; padding-bottom: 8px; margin-bottom: 10px; flex-wrap: wrap; gap: 8px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 15px; font-weight: 700; color: #1E293B;">{q_num}</span>
                    {type_badge}
                </div>
                <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                    <span style="font-size: 12px; color: #94A3B8;">第 {page} 頁</span>
                    {split_badge}
                    {content_badge}
                </div>
            </div>
            {stem_block}
            {formulas_html}
            {tables_html}
            {sub_questions_html}
            {options_html}
        </div>
        """
        cards_html.append(card)

    return stats_html + "".join(cards_html)

def _render_analysis_dashboard_html(stats: Dict[str, Any], filter_desc: str) -> str:
    """產生教師考題基礎統計分析儀表板的 HTML"""
    if not stats or stats.get("total_questions", 0) == 0:
        return """
        <div style="padding: 30px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
            💡 該篩選條件下尚無已切割題目的考卷資料。請確認上方考卷是否已執行「✂️ 開始辨識題目」！
        </div>
        """

    exam_count = stats.get("exam_count", 0)
    total_q = stats.get("total_questions", 0)
    type_counts = stats.get("type_counts", {})
    type_percentages = stats.get("type_percentages", {})
    score_analysis = stats.get("score_analysis", {})
    page_dist = stats.get("page_distribution", {})
    exam_summaries = stats.get("exam_summaries", [])

    # 1. 題型分佈進度條與統計卡片
    type_bars = []
    color_palette = {
        "選擇題": "#2563EB",
        "計算題": "#7C3AED",
        "是非題": "#059669",
        "填充題": "#D97706",
        "問答題": "#DC2626",
        "其他／待確認": "#64748B"
    }

    for t, count in type_counts.items():
        pct = type_percentages.get(t, 0.0)
        c = color_palette.get(t, "#3B82F6")
        type_bars.append(f"""
        <div style="margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px;">
                <span style="font-weight: 600; color: #334155;">{t}</span>
                <span style="color: #64748B;">{count} 題 ({pct}%)</span>
            </div>
            <div style="width: 100%; background: #E2E8F0; border-radius: 999px; height: 8px; overflow: hidden;">
                <div style="width: {pct}%; background: {c}; height: 100%; border-radius: 999px;"></div>
            </div>
        </div>
        """)

    # 2. 配分統計分析
    total_id_score = score_analysis.get("total_identifiable_score", 0.0)
    is_score_comp = score_analysis.get("is_score_complete", False)
    type_scores = score_analysis.get("type_scores", {})
    type_score_pcts = score_analysis.get("type_score_percentages", {})

    if total_id_score > 0:
        score_comp_badge = '<span class="sf-badge badge-success" style="font-size: 11px;">配分資料完整</span>' if is_score_comp else '<span class="sf-badge badge-warning" style="font-size: 11px;">部分題目未標記配分</span>'
        score_items = []
        for t, sc in type_scores.items():
            sc_pct = type_score_pcts.get(t, 0.0)
            score_items.append(f"""
            <div style="padding: 8px 12px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; flex: 1; min-width: 120px;">
                <div style="font-size: 12px; color: #64748B;">{t}總分</div>
                <div style="font-size: 16px; font-weight: 700; color: #0F172A;">{sc:.0f} 分 <span style="font-size: 11px; font-weight: 500; color: #2563EB;">({sc_pct}%)</span></div>
            </div>
            """)
        score_block = f"""
        <div style="display: flex; gap: 10px; flex-wrap: wrap; margin-top: 8px;">
            {"".join(score_items)}
        </div>
        <div style="margin-top: 8px; font-size: 12px; color: #64748B;">
            總可辨識總分：<b style="color: #0F172A;">{total_id_score:.0f} 分</b> {score_comp_badge}
        </div>
        """
    else:
        score_block = """
        <div style="padding: 12px; background: #F8FAFC; border-radius: 6px; color: #64748B; font-size: 13px;">
            ⚠️ 查無明確標記之配分資料（未將無配分題目強行視為 0 分）。
        </div>
        """

    # 3. 頁面分布
    page_chips = "".join([
        f'<span style="padding: 4px 10px; background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 6px; font-size: 12px; color: #1D4ED8; margin-right: 6px; margin-bottom: 6px; display: inline-block;">第 {p} 頁：<b>{cnt}</b> 題</span>'
        for p, cnt in page_dist.items()
    ])

    # 4. 考卷明細卡
    exam_badges = "".join([
        f'<li style="margin-bottom: 4px; font-size: 12px; color: #475569;">📄 <b>{e["filename"]}</b> ({e["year"]}, {e["exam_type"]})：共 <b>{e["question_count"]}</b> 題</li>'
        for e in exam_summaries
    ])

    return f"""
    <div style="padding: 18px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 16px; box-shadow: 0 1px 3px 0 rgba(0,0,0,0.05);">
        <!-- 頂部綜覽指標 -->
        <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #F1F5F9; padding-bottom: 12px; margin-bottom: 16px; flex-wrap: wrap; gap: 8px;">
            <div>
                <span style="font-size: 16px; font-weight: 700; color: #0F172A;">📊 教師考題出題風格統計分析</span>
                <span style="font-size: 12px; color: #64748B; margin-left: 8px;">({filter_desc})</span>
            </div>
            <div style="display: flex; gap: 8px;">
                <span class="sf-badge badge-primary">納入考卷：{exam_count} 份</span>
                <span class="sf-badge badge-success">分析總題數：{total_q} 題</span>
            </div>
        </div>

        <!-- 兩欄式數據展示 -->
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 16px;">
            <!-- 題型分佈 -->
            <div style="padding: 14px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px;">
                <div style="font-size: 13px; font-weight: 700; color: #1E293B; margin-bottom: 10px;">🧩 題型比例與題數分佈</div>
                {"".join(type_bars)}
            </div>

            <!-- 配分分析 -->
            <div style="padding: 14px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px;">
                <div style="font-size: 13px; font-weight: 700; color: #1E293B; margin-bottom: 10px;">💰 題型配分結構分析</div>
                {score_block}
                <div style="margin-top: 14px; font-size: 13px; font-weight: 700; color: #1E293B; margin-bottom: 6px;">📄 頁面題目分布</div>
                <div>{page_chips}</div>
            </div>
        </div>

        <!-- 納入考卷列表 -->
        <div style="padding: 10px 14px; background: #F1F5F9; border-radius: 6px;">
            <div style="font-size: 12px; font-weight: 700; color: #334155; margin-bottom: 4px;">📑 統計資料來源考卷：</div>
            <ul style="margin: 0; padding-left: 20px;">
                {exam_badges}
            </ul>
        </div>
    </div>
    """

def _render_analysis_questions_table_data(questions_detail: List[Dict[str, Any]], filter_type: str = "全部題型") -> List[List[str]]:
    """將題目明細轉換為 Dataframe 格式，支援依題型進一步過濾，保留資料來源反查追溯"""
    rows = []
    for q in questions_detail:
        if filter_type != "全部題型" and q.get("question_type") != filter_type:
            continue
        
        # 截取簡潔題目預覽
        stem_preview = q.get("stem", "").replace("\n", " ").strip()
        if len(stem_preview) > 60:
            stem_preview = stem_preview[:60] + "..."
            
        rows.append([
            q.get("display_number", ""),
            q.get("question_type", ""),
            q.get("score_display", ""),
            f"第 {q.get('page', 1)} 頁",
            q.get("exam_filename", ""),
            q.get("year", ""),
            stem_preview
        ])
    return rows

def _render_ai_analysis_html(ai_data: Dict[str, Any], filter_desc: str) -> str:
    """產生 AI 考點、重要公式、專有名詞與出題方式分析的 HTML 介面"""
    if not ai_data:
        return """
        <div style="padding: 30px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
            💡 尚未執行 AI 考點分析。請在下方點擊「🤖 啟動 AI 考點與出題風格深度分析」。
        </div>
        """

    engine = ai_data.get("engine", "AI 統計分析引擎")
    api_notice = ai_data.get("api_notice", "")
    notice = ai_data.get("data_sufficiency_notice", {})
    knowledge_points = ai_data.get("knowledge_points", [])
    extended_concepts = ai_data.get("extended_concepts", [])
    important_formulas = ai_data.get("important_formulas", [])
    key_terms = ai_data.get("key_terms", [])
    question_methods = ai_data.get("question_methods", [])

    # 1. 引擎與資料充足度警告橫幅
    notice_text = notice.get("notice_text", "")
    notice_badge = notice.get("notice_badge", "試卷分析")
    
    api_alert_html = f"""
    <div style="padding: 8px 12px; background: #F1F5F9; border-left: 4px solid #64748B; border-radius: 4px; font-size: 12px; color: #475569; margin-bottom: 12px;">
        ⚙️ <b>分析引擎狀態：</b> {api_notice}
    </div>
    """ if api_notice else ""

    notice_box = f"""
    <div style="padding: 12px 16px; background: #FFFBEB; border: 1px solid #FCD34D; border-radius: 8px; margin-bottom: 16px;">
        <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
            <span class="sf-badge badge-warning" style="font-size: 11px;">{notice_badge}</span>
            <span style="font-size: 13px; font-weight: 700; color: #92400E;">資料充足度與教師偏好評估說明</span>
        </div>
        <div style="font-size: 12px; color: #B45309; line-height: 1.5;">
            {notice_text}
        </div>
    </div>
    """

    # 2. 考卷核心知識點卡片清單（區分主要知識點與題目關聯）
    kp_cards = []
    for kp in knowledge_points:
        name = kp.get("name", "")
        desc = kp.get("description", "")
        freq = kp.get("frequency", 0)
        qs = kp.get("questions", [])
        reasoning = kp.get("reasoning", "")

        q_badges = "".join([
            f'<span style="padding: 2px 8px; background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 4px; font-size: 11px; color: #1D4ED8; margin-right: 4px; margin-bottom: 4px; display: inline-block;" title="{q.get("stem_preview", "")}">{q.get("display_number")} (p.{q.get("page")})</span>'
            for q in qs
        ])

        kp_cards.append(f"""
        <div style="padding: 12px 14px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 10px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="font-size: 14px; font-weight: 700; color: #1E293B;">📌 {name}</span>
                <span class="sf-badge badge-primary" style="font-size: 11px;">作為主要考點 {freq} 題</span>
            </div>
            <div style="font-size: 12px; color: #64748B; margin-bottom: 6px;">{desc}</div>
            <div style="font-size: 12px; color: #334155; margin-bottom: 8px;">
                <b>💡 判定依據：</b> <span style="color: #475569;">{reasoning}</span>
            </div>
            <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 4px;">
                <span style="font-size: 11px; font-weight: 600; color: #64748B;">主要關聯題目：</span>
                {q_badges}
            </div>
        </div>
        """)

    # 3. 涉及之重要公式清單
    fml_cards = []
    for f in important_formulas:
        name = f.get("name", "")
        formula = f.get("formula", "")
        purpose = f.get("purpose", "")
        freq = f.get("frequency", 0)
        qs = f.get("questions", [])
        status = f.get("status", "確定使用")

        status_badge = '<span class="sf-badge badge-warning" style="font-size: 11px;">⚠️ 待人工確認</span>' if status == "待人工確認" else '<span class="sf-badge badge-success" style="font-size: 11px;">✅ 確定使用</span>'

        # 顯示題目編號與其在該題之具體用途
        q_badges_list = []
        for q in qs:
            app_note = q.get("specific_usage", "") or q.get("application", "")
            title_text = f"{q.get('display_number')}: {app_note}" if app_note else q.get("display_number", "")
            q_badges_list.append(
                f'<span style="padding: 2px 8px; background: #FEF3C7; border: 1px solid #FDE68A; border-radius: 4px; font-size: 11px; color: #92400E; margin-right: 4px; margin-bottom: 4px; display: inline-block;" title="{title_text}">{q.get("display_number")} (p.{q.get("page")})</span>'
            )
        q_badges = "".join(q_badges_list)

        fml_cards.append(f"""
        <div style="padding: 12px 14px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 10px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="font-size: 14px; font-weight: 700; color: #92400E;">📐 {name}</span>
                <div style="display: flex; align-items: center; gap: 6px;">
                    {status_badge}
                    <span class="sf-badge badge-warning" style="font-size: 11px;">應用 {freq} 題</span>
                </div>
            </div>
            <div style="padding: 6px 10px; background: #FFFBEB; border: 1px dashed #FCD34D; border-radius: 4px; font-family: 'Fira Code', monospace; font-size: 12px; color: #78350F; margin-bottom: 6px;">
                {formula}
            </div>
            <div style="font-size: 12px; color: #475569; margin-bottom: 6px;"><b>用途說明：</b> {purpose}</div>
            <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 4px;">
                <span style="font-size: 11px; font-weight: 600; color: #64748B;">精確關聯題目：</span>
                {q_badges}
            </div>
        </div>
        """)

    # 4. 延伸涉及概念清單 (作為次要/輔助考點之概念，不混入主要考點)
    ext_cards = []
    for ext in extended_concepts:
        name = ext.get("name", "")
        freq = ext.get("frequency", 0)
        qs = ext.get("questions", [])
        q_badges = "".join([
            f'<span style="padding: 2px 8px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 4px; font-size: 11px; color: #475569; margin-right: 4px; margin-bottom: 4px; display: inline-block;">{q.get("display_number")} (p.{q.get("page")})</span>'
            for q in qs
        ])
        ext_cards.append(f"""
        <div style="padding: 8px 12px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;">
            <div>
                <span style="font-size: 12px; font-weight: 600; color: #334155;">🔹 {name}</span>
                <span style="font-size: 11px; color: #94A3B8; margin-left: 6px;">(延伸涉及 {freq} 題)</span>
            </div>
            <div style="display: flex; flex-wrap: wrap; gap: 4px;">
                {q_badges}
            </div>
        </div>
        """)

    # 5. 專有名詞清單
    term_cards = []
    for t in key_terms:
        term = t.get("term", "")
        meaning = t.get("meaning", "")
        freq = t.get("frequency", 0)
        qs = t.get("questions", [])

        q_badges = "".join([
            f'<span style="padding: 2px 8px; background: #F1F5F9; border: 1px solid #CBD5E1; border-radius: 4px; font-size: 11px; color: #334155; margin-right: 4px; margin-bottom: 4px; display: inline-block;">{q.get("display_number")}</span>'
            for q in qs
        ])

        term_cards.append(f"""
        <div style="padding: 10px 12px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; margin-bottom: 8px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-size: 13px; font-weight: 700; color: #0F172A;">📖 {term}</span>
                <span class="sf-badge badge-neutral" style="font-size: 10px;">現身 {freq} 題</span>
            </div>
            <div style="font-size: 12px; color: #475569; margin-bottom: 6px;">{meaning}</div>
            <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 4px;">
                <span style="font-size: 11px; font-weight: 600; color: #94A3B8;">出處：</span>
                {q_badges}
            </div>
        </div>
        """)

    # 6. 出題方式評估
    method_bars = []
    color_map = {
        "觀念理解": "#3B82F6",
        "公式計算": "#8B5CF6",
        "情境應用": "#10B981",
        "圖表判讀": "#F59E0B",
        "跨觀念整合": "#EF4444"
    }

    for m in question_methods:
        name = m.get("method_name", "")
        desc = m.get("description", "")
        cnt = m.get("count", 0)
        pct = m.get("percentage", 0.0)
        short_name = name.split()[0]
        c = color_map.get(short_name, "#2563EB")

        method_bars.append(f"""
        <div style="margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px;">
                <span style="font-weight: 600; color: #334155;">{name}</span>
                <span style="font-weight: 700; color: #0F172A;">{cnt} 題 ({pct}%)</span>
            </div>
            <div style="width: 100%; background: #E2E8F0; border-radius: 999px; height: 8px; overflow: hidden; margin-bottom: 4px;">
                <div style="width: {pct}%; background: {c}; height: 100%; border-radius: 999px;"></div>
            </div>
            <div style="font-size: 11px; color: #64748B;">{desc}</div>
        </div>
        """)

    return f"""
    <div style="padding: 18px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 16px;">
        <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #F1F5F9; padding-bottom: 12px; margin-bottom: 14px; flex-wrap: wrap; gap: 8px;">
            <div>
                <span style="font-size: 16px; font-weight: 700; color: #0F172A;">🤖 AI 考點與出題型態深度解構</span>
                <span style="font-size: 12px; color: #64748B; margin-left: 8px;">({filter_desc})</span>
            </div>
            <div>
                <span class="sf-badge badge-primary">{engine}</span>
            </div>
        </div>

        {api_alert_html}
        {notice_box}

        <!-- 區塊 1：出題方式分佈 -->
        <div style="padding: 14px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 16px;">
            <div style="font-size: 14px; font-weight: 700; color: #1E293B; margin-bottom: 10px;">🎯 本份考卷出題特徵與思維導向佔比</div>
            {"".join(method_bars)}
        </div>

        <!-- 區塊 2：本份考卷主要知識點與涉及之重要公式 -->
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-bottom: 16px;">
            <div>
                <div style="font-size: 14px; font-weight: 700; color: #1E293B; margin-bottom: 10px;">📚 本份考卷主要知識點 (具題目溯源與依據)</div>
                {"".join(kp_cards)}
            </div>
            <div>
                <div style="font-size: 14px; font-weight: 700; color: #92400E; margin-bottom: 10px;">📐 本份考卷涉及的重要公式與模型規範</div>
                {"".join(fml_cards)}
            </div>
        </div>

        <!-- 區塊 3：延伸涉及之輔助概念 (不混入主要考點) -->
        <div style="padding: 14px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; margin-bottom: 16px;">
            <div style="font-size: 14px; font-weight: 700; color: #1E293B; margin-bottom: 8px;">🌱 延伸涉及之輔助概念清單 (次要考點，非核心獨立題型)</div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 8px;">
                {"".join(ext_cards)}
            </div>
        </div>

        <!-- 區塊 4：重要專有名詞概念 -->
        <div style="padding: 14px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px;">
            <div style="font-size: 14px; font-weight: 700; color: #1E293B; margin-bottom: 10px;">📖 考卷出現之核心專有名詞與意義</div>
            {"".join(term_cards)}
        </div>
    </div>
    """

_EMPTY_MAPPING_HTML = """
<div style="padding: 24px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
    請先在上方選擇「科目 - 授課教師」，再點擊「📚 執行教材對應分析」，系統將自動比對同科目已上傳教材的對應頁碼與段落。
</div>
"""


def _render_material_mapping_html(mapping_data: Dict[str, Any]) -> str:
    """渲染考題與教材對應分析結果 HTML（重用 MappingService 輸出，不自行計算分數）"""
    if not mapping_data or not mapping_data.get("questions"):
        return """
        <div style="padding: 20px; text-align: center; color: #92400E; background: #FEF3C7; border-radius: 8px; border: 1px solid #FCD34D;">
            ⚠️ 找不到該考卷的分析題目資料，請先確認已上傳考卷並完成題目解析。
        </div>
        """

    total_q = mapping_data.get("total_questions", 0)
    high_cnt = mapping_data.get("high_relevance_count", 0)
    partial_cnt = mapping_data.get("partial_relevance_count", 0)
    unmatched_cnt = mapping_data.get("unmatched_count", 0)
    subject = mapping_data.get("subject", "")
    teacher = mapping_data.get("teacher", "")

    summary_html = f"""
    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px;">
        <div style="padding: 12px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; text-align: center;">
            <div style="font-size: 12px; color: #64748B;">分析總題數</div>
            <div style="font-size: 20px; font-weight: 700; color: #0F172A;">{total_q} 題</div>
        </div>
        <div style="padding: 12px; background: #ECFDF5; border: 1px solid #A7F3D0; border-radius: 8px; text-align: center;">
            <div style="font-size: 12px; color: #065F46;">高度相關</div>
            <div style="font-size: 20px; font-weight: 700; color: #059669;">{high_cnt} 題</div>
        </div>
        <div style="padding: 12px; background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 8px; text-align: center;">
            <div style="font-size: 12px; color: #1E40AF;">部分相關</div>
            <div style="font-size: 20px; font-weight: 700; color: #2563EB;">{partial_cnt} 題</div>
        </div>
        <div style="padding: 12px; background: #F1F5F9; border: 1px solid #CBD5E1; border-radius: 8px; text-align: center;">
            <div style="font-size: 12px; color: #475569;">未找到對應教材</div>
            <div style="font-size: 20px; font-weight: 700; color: #64748B;">{unmatched_cnt} 題</div>
        </div>
    </div>
    <div style="font-size: 12px; color: #64748B; margin-bottom: 10px;">
        📌 科目：<b>{html.escape(str(subject))}</b> ｜ 教師：<b>{html.escape(str(teacher))}</b>（僅比對同科目教材）
    </div>
    """

    rows_html = []
    for idx, q in enumerate(mapping_data.get("questions", []), start=1):
        q_num = q.get("display_number") or f"第 {idx} 題"
        primary_topic = q.get("primary_topic") or "未分類考點"
        matches = q.get("matches", [])

        if not matches:
            rows_html.append(f"""
            <div style="padding: 12px; margin-bottom: 8px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <span style="font-weight: 700; color: #1E293B;">{html.escape(str(q_num))}</span>
                    <span style="padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #E2E8F0; color: #475569;">未找到</span>
                </div>
                <div style="font-size: 13px; color: #334155; margin-bottom: 4px;"><b>主要考點：</b>{html.escape(str(primary_topic))}</div>
                <div style="font-size: 12px; color: #64748B;">目前教材中未找到對應內容</div>
            </div>
            """)
            continue

        best = matches[0]
        rel = best.get("relevance", "部分相關")
        badge_bg = "#D1FAE5" if rel == "高度相關" else "#DBEAFE"
        badge_fg = "#065F46" if rel == "高度相關" else "#1E40AF"
        border_col = "#A7F3D0" if rel == "高度相關" else "#BFDBFE"

        match_items_html = []
        for m in matches:
            m_title = html.escape(str(m.get("material_title", "未命名教材")))
            m_loc = html.escape(str(m.get("section_info", "")))
            m_rel = html.escape(str(m.get("relevance", "")))
            m_score = m.get("score", 0.0)
            m_snippet = html.escape(str(m.get("evidence_snippet", "")))
            match_items_html.append(f"""
            <div style="padding: 8px 10px; margin-top: 6px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px;">
                <div style="font-size: 12px; color: #0F172A; font-weight: 600;">
                    📖 {m_title} ｜ <span style="color: #2563EB;">{m_loc}</span> ｜ {m_rel}（{m_score} 分）
                </div>
                <div style="font-size: 12px; color: #475569; margin-top: 4px; line-height: 1.5;">
                    <b>原文證據：</b>{m_snippet}
                </div>
            </div>
            """)

        best_title = html.escape(str(best.get("material_title", "")))
        best_loc = html.escape(str(best.get("section_info", "")))
        best_score = best.get("score", 0.0)
        details_label = f"展開查看全部 {len(matches)} 個對應位置與原文證據"

        rows_html.append(f"""
        <div style="padding: 12px; margin-bottom: 8px; background: #FFFFFF; border: 1px solid {border_col}; border-radius: 8px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-weight: 700; color: #0F172A;">{html.escape(str(q_num))}</span>
                <span style="padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: {badge_bg}; color: {badge_fg};">{html.escape(rel)}（{best_score} 分）</span>
            </div>
            <div style="font-size: 13px; color: #334155; margin-bottom: 4px;"><b>主要考點：</b>{html.escape(str(primary_topic))}</div>
            <div style="font-size: 12px; color: #1E293B;"><b>最佳對應：</b>{best_title}（{best_loc}）</div>
            <details style="margin-top: 6px;">
                <summary style="cursor: pointer; font-size: 12px; color: #2563EB; font-weight: 600;">{details_label}</summary>
                {''.join(match_items_html)}
            </details>
        </div>
        """)

    return summary_html + "".join(rows_html)


def resolve_exam_and_style_dirs(
    auth_identity: Optional[Dict[str, Any]],
    *,
    base_data_dir: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    if not auth_identity:
        return None
    ctx = UserStorageContext.from_identity(auth_identity, base_data_dir=base_data_dir)
    return {
        "owner_user_id": ctx.effective_owner_id,
        "exams_dir": ctx.get_path("exams", ensure_dir=True),
        "teacher_styles_dir": ctx.get_path("teacher_styles", ensure_dir=True),
    }


def render_exams_page(
    app_blocks: Optional[gr.Blocks] = None,
    nav_radio: Optional[gr.Radio] = None,
    page_name: str = "教師考題分析",
    teacher_style_controller: Optional[TeacherStyleUIController] = None,
    page_enter_token: Optional[gr.State] = None,
    ai_session_id_state: Optional[gr.State] = None,
    auth_identity_state: Optional[gr.State] = None,
    guest_data_saved_token: Optional[gr.State] = None,
):
    """渲染教師考題分析中的『考題上傳、管理、檢視、題目切割與教師命題風格分析』頁面"""
    local_ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)
    local_saved_tok = guest_data_saved_token if guest_data_saved_token is not None else gr.State(value=0)
    with gr.Column(visible=False) as page_container:
        # 頁面標題說明
        gr.HTML("""
        <div class="sf-card" style="margin-bottom: 16px;">
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 6px;">
                <span class="sf-badge badge-primary" style="font-size: 13px;">核心功能</span>
                <h2 style="font-size: 20px; font-weight: 700; margin: 0; color: #0F172A;">教師考題分析 - 考題管理與題目切割</h2>
            </div>
            <p style="margin: 0; font-size: 13px; color: #64748B;">
                上傳您修習課程的歷年考古題 (支援 <b>PDF</b> 與 <b>DOCX</b> 格式)。您可以隨時切換<b>「文字辨識模式」</b>與<b>「原始考卷預覽」</b>，並使用<b>「考題辨識與切割」</b>將試卷拆解為獨立題目，掌握出題型態！
            </p>
        </div>
        """)

        # 1. 上傳區塊卡片
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">📤 上傳新考題</h3>
                <span style="font-size: 12px; color: #64748B;">支援一次選取多份檔案</span>
            </div>
            """)

            with gr.Row():
                with gr.Column(scale=2):
                    file_input = gr.File(
                        label="選擇考題檔案 (PDF / DOCX)",
                        file_count="multiple",
                        file_types=[".pdf", ".docx"],
                        type="filepath",
                        interactive=True
                    )
                with gr.Column(scale=3):
                    with gr.Row():
                        subject_input = gr.Textbox(
                            label="科目名稱 *",
                            placeholder="例如：作業系統、演算法、統計學",
                            interactive=True,
                            scale=3
                        )
                        teacher_input = gr.Textbox(
                            label="授課教師",
                            placeholder="例如：陳教授",
                            interactive=True,
                            scale=2
                        )
                    with gr.Row():
                        year_input = gr.Textbox(
                            label="考試年份",
                            placeholder="例如：112、113、2024",
                            interactive=True,
                            scale=2
                        )
                        exam_type_input = gr.Dropdown(
                            label="考試類型 *",
                            choices=["期中考", "期末考", "平時測驗", "小考", "模擬考"],
                            value="期中考",
                            interactive=True,
                            scale=3
                        )

            # 操作按鈕與提示訊息
            with gr.Row():
                upload_btn = gr.Button("開始上傳並儲存", variant="primary", scale=1)
                clear_btn = gr.Button("清空輸入", variant="secondary", scale=0)
            
            status_output = gr.HTML(visible=False)

        # 2. 已儲存考題列表卡片
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">📋 已儲存的考古題清單</h3>
                <span style="font-size: 12px; color: #10B981; font-weight: 600;">本機資料庫已同步</span>
            </div>
            """)

            initial_rows, initial_choices = [], []

            table_output = gr.Dataframe(
                headers=["檔案名稱", "科目", "授課教師", "年份", "類型", "檔案大小", "上傳時間"],
                datatype=["str", "str", "str", "str", "str", "str", "str"],
                value=initial_rows,
                interactive=False,
                wrap=True
            )

        # 3. 考題檢視與管理操作區塊 (包含雙模式切換器)
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">🔍 考題檢視與內容載入</h3>
                <span style="font-size: 12px; color: #3B82F6;">選擇考題與檢視模式，隨時自由切換</span>
            </div>
            """)

            with gr.Row():
                target_dropdown = gr.Dropdown(
                    label="選擇目標考題",
                    choices=initial_choices,
                    interactive=True,
                    scale=4
                )
                read_btn = gr.Button("📖 載入考題內容", variant="primary", scale=2)
                split_btn = gr.Button("✂️ 開始辨識題目", variant="secondary", scale=2)
                delete_btn = gr.Button("🗑️ 刪除此考題", variant="stop", scale=1)

            # 考題基本資訊編輯區塊 (支援自動從內文辨識與手動修改)
            with gr.Group(elem_classes=["sf-card"], visible=True):
                gr.HTML("""
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div style="font-size: 13px; font-weight: 700; color: #1E293B;">📝 考題基本資訊（自動辨識與編輯）</div>
                    <span style="font-size: 12px; color: #64748B;">載入考題時自動自試卷表頭提取，您亦可隨時手動修正</span>
                </div>
                """)
                with gr.Row():
                    edit_subject_input = gr.Textbox(label="科目名稱", placeholder="例如：統計學(一)", scale=3)
                    edit_teacher_input = gr.Textbox(label="授課教師", placeholder="請輸入授課教師姓名", scale=2)
                    edit_year_input = gr.Textbox(label="考試學年度", placeholder="例如：113 學年度", scale=2)
                    edit_exam_type_input = gr.Dropdown(
                        label="考試類型",
                        choices=["期中考", "期末考", "平時測驗", "小考", "模擬考"],
                        value="期中考",
                        scale=2
                    )
                    save_meta_btn = gr.Button("💾 儲存資訊修改", variant="secondary", scale=2)

                edit_meta_status = gr.HTML(visible=False)

            # 解析狀態與中繼資訊橫幅
            parse_status_banner = gr.HTML(visible=False)

            # 摺疊區塊：整合「原始考卷預覽」、「文字辨識模式」與「題目辨識與切割成果」
            with gr.Accordion("📂 展開查看考題內容預覽與辨識切割成果（點擊展開／收合）", open=False):
                # 檢視模式切換選項
                with gr.Row():
                    view_mode_selector = gr.Radio(
                        choices=["文字辨識模式", "原始考卷預覽"],
                        value="文字辨識模式",
                        label="切換檢視模式",
                        interactive=True
                    )

                # 檢視模式容器 1：文字辨識模式
                with gr.Column(visible=True) as text_mode_container:
                    exam_text_display = gr.Textbox(
                        label="考題純文字內容 (依閱讀順序排版)",
                        lines=16,
                        placeholder="選取上方考題後點擊「載入考題內容」，此處將展示程式萃取並重新排版後的文字內容...",
                        interactive=False,
                        visible=True
                    )

                # 檢視模式容器 2：原始考卷預覽
                with gr.Column(visible=False) as original_mode_container:
                    pdf_viewer_html = gr.HTML(
                        value="""
                        <div style="padding: 40px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                            <div style="font-size: 32px; margin-bottom: 8px;">📄</div>
                            <div style="font-size: 15px; font-weight: 600; color: #334155;">尚未載入考卷</div>
                            <div style="font-size: 13px; margin-top: 4px;">請在上方選擇一份 PDF 考題並點擊「載入考題內容」，系統將在此處呈現完整原始試卷排版。</div>
                        </div>
                        """,
                        visible=True
                    )

                # 考題辨識與切割展示區塊
                gr.HTML("""
                <div style="margin-top: 20px; margin-bottom: 8px; border-top: 1px dashed #CBD5E1; padding-top: 14px; display: flex; justify-content: space-between; align-items: center;">
                    <div style="font-size: 14px; font-weight: 700; color: #1E293B;">🧩 考題辨識與切割成果</div>
                    <span style="font-size: 12px; color: #6366F1; font-weight: 600;">Python 規則結構化引擎</span>
                </div>
                """)

                # 切割提示狀態
                split_status_banner = gr.HTML(visible=False)

                # 題目切割展示容器
                questions_display_html = gr.HTML(
                    value=_render_questions_html([], {}),
                    visible=True
                )

        # 4. 教師考題分析 (基礎統計引擎面板)
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">📈 教師出題風格與題型基礎統計分析</h3>
                <span style="font-size: 12px; color: #2563EB; font-weight: 600;">依「科目＋授課教師」獨立歸類</span>
            </div>
            <p style="margin: 0 0 12px 0; font-size: 13px; color: #64748B;">
                選取「科目與授課教師」主群組，並可結合「學年度」與「考試類型」進行精準交叉統計。系統將分析出題題型佔比、配分比重、頁面分布，並提供<b>完整題目明細反查</b>！
            </p>
            """)

            # 初始群組選項（建構期不讀取全域舊資料，改由 page_enter_token 依身分載入）
            initial_group_choices = []
            default_group = None
            init_years = ["全部學年度"]
            init_types = ["全部考試類型"]

            with gr.Row():
                analysis_group_dropdown = gr.Dropdown(
                    label="選擇分析目標 (科目 - 授課教師) *",
                    info="尚無可分析的考題，請先於上方上傳考卷並設定科目與授課教師",
                    choices=initial_group_choices,
                    value=default_group,
                    interactive=True,
                    scale=4
                )
                analysis_year_dropdown = gr.Dropdown(
                    label="學年度篩選",
                    choices=init_years,
                    value="全部學年度",
                    interactive=True,
                    scale=2
                )
                analysis_type_dropdown = gr.Dropdown(
                    label="考試類型篩選",
                    choices=init_types,
                    value="全部考試類型",
                    interactive=True,
                    scale=2
                )
                run_analysis_btn = gr.Button("📊 執行統計分析", variant="primary", scale=2)

            # 統計結果面板
            analysis_dashboard_html = gr.HTML(
                value="""
                <div style="padding: 30px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
                    請在上方選擇「科目 - 授課教師」並點擊「📊 執行統計分析」，系統將為您生成出題題型、配分結構與頁面分布統計。
                </div>
                """,
                visible=True
            )

            # 題目明細反查追溯區塊（可摺疊設計，預設收合以保持版面簡潔）
            with gr.Accordion("📋 展開查看題型詳細題目清單與反查明細（點擊展開／收合）", open=False):
                gr.HTML("""
                <div style="margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;">
                    <div style="font-size: 13px; font-weight: 700; color: #1E293B;">🔍 統計題目明細反查清單</div>
                    <span style="font-size: 12px; color: #64748B;">支援依題型即時切換過濾，點選可反查題目原始內容與頁碼</span>
                </div>
                """)

                with gr.Row():
                    filter_qtype_radio = gr.Radio(
                        choices=["全部題型", "選擇題", "計算題", "是非題", "填充題", "問答題", "其他／待確認"],
                        value="全部題型",
                        label="依題型篩選明細",
                        interactive=True
                    )

                analysis_questions_table = gr.Dataframe(
                    headers=["題號標題", "題型", "配分", "頁碼", "來源考卷", "學年度", "題目內容摘要"],
                    datatype=["str", "str", "str", "str", "str", "str", "str"],
                    value=[],
                    interactive=False,
                    wrap=True
                )

            # 隱藏 state 儲存當前分析的所有詳細題目，供前端快速切換題型過濾
            current_detailed_questions_state = gr.State(value=[])

        # 6. AI 考點與出題型態深度分析 (Phase 2A)
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">🤖 AI 考點與教師出題風格深度分析</h3>
                <span style="font-size: 12px; color: #7C3AED; font-weight: 600;">Phase 2A • 題目溯源與考點解構</span>
            </div>
            <p style="margin: 0 0 12px 0; font-size: 13px; color: #64748B;">
                針對上方選定的考題群組進行進階解構：辨識<b>常考知識點</b>、<b>重要公式</b>、<b>專有名詞</b>與<b>出題思維題型</b>。
                所有分析結果均直接對應原始考卷題號與頁碼，絕不捏造結論。支援可選的 Gemini API Key 輸入或自動本地分析降級。
            </p>
            """)

            with gr.Row():
                ai_api_key_input = gr.Textbox(
                    label="Gemini API Key (可選填，留空自動使用環境變數或平滑降級為本機規則引擎)",
                    placeholder="例如：AIzaSy...",
                    type="password",
                    scale=4
                )
                run_ai_btn = gr.Button("🤖 啟動 AI 考點與出題風格分析", variant="primary", scale=2)

            ai_analysis_dashboard_html = gr.HTML(
                value="""
                <div style="padding: 30px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
                    點擊上方「🤖 啟動 AI 考點與出題風格分析」，系統將分析目前選定考卷的常考知識點、重要公式、專有名詞與出題型態。
                </div>
                """,
                visible=True
            )

        # 6B. 教師命題風格分析（TeacherStyleService 正式串接，供 AI 個人化練習參考）
        render_teacher_style_panel(
            controller=teacher_style_controller,
            nav_radio=nav_radio,
            page_enter_token=page_enter_token,
            app_blocks=app_blocks,
            page_name=page_name,
            ai_session_id_state=ai_session_id_state,
            auth_identity_state=local_ident_state,
        )

        # 7. 考題與教材對應分析 (可收合區塊)
        with gr.Accordion("📚 考題與教材對應分析", open=False):
            gr.HTML("""
            <p style="margin: 0 0 12px 0; font-size: 13px; color: #64748B;">
                依據上方選定的科目、教師與考卷，比對同科目已上傳教材的對應頁碼或 DOCX 段落位置。
            </p>
            """)
            run_mapping_btn = gr.Button("📚 執行教材對應分析", variant="primary")
            mapping_result_html = gr.HTML(value=_EMPTY_MAPPING_HTML)

        # ----------------- 事件處理邏輯 -----------------
        def handle_group_change(selected_group_label):
            """當切換『科目 - 授課教師』時，連動更新可用的學年度與考試類型下拉選單"""
            if not selected_group_label:
                return gr.update(choices=["全部學年度"], value="全部學年度"), gr.update(choices=["全部考試類型"], value="全部考試類型")

            # 拆解 "科目 - 授課教師"
            if " - " in selected_group_label:
                parts = selected_group_label.split(" - ")
                subj = parts[0].strip()
                teacher = parts[1].strip()
            else:
                subj = selected_group_label
                teacher = "未設定教師"

            opts = AnalysisService.get_filter_options(subj, teacher)
            return (
                gr.update(choices=opts["years"], value="全部學年度"),
                gr.update(choices=opts["exam_types"], value="全部考試類型")
            )

        def handle_run_analysis(selected_group_label, selected_year, selected_type):
            """執行基礎統計分析，產出圖表儀表板與詳細題目明細清單"""
            if not selected_group_label:
                msg = """
                <div style="padding: 20px; text-align: center; color: #991B1B; background: #FEE2E2; border-radius: 8px;">
                    ⚠️ 請先選取要分析的「科目 - 授課教師」目標群組！
                </div>
                """
                return msg, [], []

            if " - " in selected_group_label:
                parts = selected_group_label.split(" - ")
                subj = parts[0].strip()
                teacher = parts[1].strip()
            else:
                subj = selected_group_label
                teacher = "未設定教師"

            year = selected_year or "全部學年度"
            exam_t = selected_type or "全部考試類型"

            filter_desc = f"科目：{subj} | 教師：{teacher} | {year} | {exam_t}"
            result = AnalysisService.analyze_exams(
                subject=subj,
                teacher=teacher,
                selected_year=year,
                selected_type=exam_t
            )

            if not result["success"]:
                msg = f"""
                <div style="padding: 20px; text-align: center; color: #92400E; background: #FEF3C7; border-radius: 8px;">
                    ⚠️ {result.get('message', '查無考題資料')}
                </div>
                """
                return msg, [], []

            stats = result["stats"]
            detailed_qs = result["questions_detail"]
            dashboard_html = _render_analysis_dashboard_html(stats, filter_desc)
            table_rows = _render_analysis_questions_table_data(detailed_qs, "全部題型")

            return dashboard_html, table_rows, detailed_qs

        def handle_filter_qtype(selected_qtype, detailed_questions):
            """使用者點選題型單選按鈕時，即時過濾題目明細表格"""
            if not detailed_questions:
                return []
            return _render_analysis_questions_table_data(detailed_questions, selected_qtype)

        def handle_run_ai_analysis(selected_group_label, selected_year, selected_type, api_key):
            """觸發 AI 考點、公式、專有名詞與出題方式深度分析"""
            if not selected_group_label:
                msg = """
                <div style="padding: 20px; text-align: center; color: #991B1B; background: #FEE2E2; border-radius: 8px;">
                    ⚠️ 請先選取要分析的「科目 - 授課教師」目標群組！
                </div>
                """
                return msg

            if " - " in selected_group_label:
                parts = selected_group_label.split(" - ")
                subj = parts[0].strip()
                teacher = parts[1].strip()
            else:
                subj = selected_group_label
                teacher = "未設定教師"

            year = selected_year or "全部學年度"
            exam_t = selected_type or "全部考試類型"

            # 取得基礎統計題目資料
            res = AnalysisService.analyze_exams(
                subject=subj,
                teacher=teacher,
                selected_year=year,
                selected_type=exam_t
            )

            if not res["success"] or not res["questions_detail"]:
                msg = f"""
                <div style="padding: 20px; text-align: center; color: #92400E; background: #FEF3C7; border-radius: 8px;">
                    ⚠️ 該篩選條件下查無題目資料，請先確認是否已執行「✂️ 開始辨識題目」！
                </div>
                """
                return msg

            detailed_qs = res["questions_detail"]
            exam_count = res["stats"].get("exam_count", 1)

            # 執行 AI 分析
            ai_res = AIAnalysisService.analyze_exam_ai(
                subject=subj,
                teacher=teacher,
                year=year,
                exam_type=exam_t,
                questions=detailed_qs,
                exam_count=exam_count,
                api_key=api_key
            )

            filter_desc = f"科目：{subj} | 教師：{teacher} | {year} | {exam_t}"
            if ai_res["success"]:
                return _render_ai_analysis_html(ai_res["data"], filter_desc)
            else:
                return f"""
                <div style="padding: 20px; text-align: center; color: #991B1B; background: #FEE2E2; border-radius: 8px;">
                    ❌ 分析失敗：{ai_res.get('message', '未知錯誤')}
                </div>
                """

        def handle_upload(files, subject, teacher, year, exam_type):
            """處理上傳並更新列表與下拉選單"""
            if not files:
                msg = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ⚠️ 請選擇至少一個考題檔案 (PDF / DOCX)！
                </div>"""
                rows, choices = _format_exam_table_data()
                return msg, gr.update(visible=True), rows, gr.update(choices=choices), files, subject, teacher, year

            if not subject or not subject.strip():
                msg = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ⚠️ 科目名稱為必填項目，請填寫後再上傳！
                </div>"""
                rows, choices = _format_exam_table_data()
                return msg, gr.update(visible=True), rows, gr.update(choices=choices), files, subject, teacher, year

            # 執行儲存
            res = ExamService.save_uploaded_exams(
                file_paths=files,
                subject=subject,
                teacher=teacher,
                year=year,
                exam_type=exam_type
            )

            rows, choices = _format_exam_table_data()
            if res["success"]:
                msg = f"""<div style="padding: 10px 14px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ✅ {res['message']} (檔案已成功儲存至 data/uploads/exams/)
                </div>"""
                return msg, gr.update(visible=True), rows, gr.update(choices=choices), None, "", "", ""
            else:
                msg = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ❌ 上傳失敗：{res['message']}
                </div>"""
                return msg, gr.update(visible=True), rows, gr.update(choices=choices), files, subject, teacher, year

        def handle_read_content(record_id):
            """讀取選定考題，同時準備好純文字結果、原始版面預覽 HTML、已儲存之切割題目，並嘗試自動辨識填入基本資訊欄位"""
            empty_html = """
            <div style="padding: 40px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                <div style="font-size: 14px;">請先選擇一份考題並點擊載入。</div>
            </div>
            """
            if not record_id:
                banner = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ⚠️ 請先從下拉選單中選擇要讀取的考題檔案！
                </div>"""
                return banner, gr.update(visible=True), empty_html, "", _render_questions_html([], {}), "", "", "", "期中考"

            records = ExamService.get_all_exams()
            target = next((r for r in records if r["id"] == record_id), None)

            if not target:
                banner = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 找不到該考題記錄，可能已被刪除！
                </div>"""
                return banner, gr.update(visible=True), "", "", _render_questions_html([], {}), "", "", "", "期中考"

            file_path = target.get("file_path", "")
            filename = target.get("filename", "")
            subject = target.get("subject", "")
            year = target.get("year", "未註明")
            exam_type = target.get("exam_type", "")
            teacher = target.get("teacher", "未指定")
            ext = os.path.splitext(filename)[1].lower()

            # 呼叫解析服務獲取純文字
            result = DocumentParserService.parse_exam_file(file_path)

            # 嘗試自動辨識考題基本資訊（科目、教師、學年度、類型）
            auto_info = ExamService.extract_exam_basic_info(result.get("text", ""))
            
            # 若原中繼資料為預設值或空白，優先帶入自動辨識結果；若使用者已填寫具體資料則保留原值
            edit_subj = subject if (subject and subject != "未指定") else auto_info.get("subject", "")
            if not edit_subj and auto_info.get("subject"):
                edit_subj = auto_info.get("subject")

            edit_teacher = teacher if (teacher and teacher != "未指定") else auto_info.get("teacher", "")
            edit_year = year if (year and year != "未註明") else auto_info.get("year", "")
            edit_type = exam_type if exam_type else auto_info.get("exam_type", "期中考")

            # 構建原始考卷預覽 HTML（使用經 Cookie 驗證的 /api/exams/{exam_id}/preview 路由）
            if ext == ".pdf":
                safe_exam_id = quote(str(record_id or ""), safe="")
                pdf_preview_content = f"""
                <div style="width: 100%; border-radius: 8px; overflow: hidden; border: 1px solid #CBD5E1; background: #525659;">
                    <div style="padding: 8px 14px; background: #1E293B; color: #F8FAFC; font-size: 13px; display: flex; justify-content: space-between; align-items: center;">
                        <span>📑 <b>原始考卷文件：</b> {filename}</span>
                        <span style="font-size: 12px; color: #94A3B8;">支援原生翻頁、縮放與跳頁</span>
                    </div>
                    <iframe 
                        src="/api/exams/{safe_exam_id}/preview#view=FitH" 
                        width="100%" 
                        height="650px" 
                        style="border: none; display: block;"
                    >
                        <p>您的瀏覽器不支援直接嵌入 PDF，請切換至「文字辨識模式」檢視內容。</p>
                    </iframe>
                </div>
                """
            else:
                pdf_preview_content = f"""
                <div style="padding: 50px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                    <div style="font-size: 36px; margin-bottom: 8px;">📝</div>
                    <div style="font-size: 16px; font-weight: 700; color: #1E293B;">目前檔案格式為 DOCX ({filename})</div>
                    <div style="font-size: 13px; color: #64748B; margin-top: 6px; max-width: 520px; margin-left: auto; margin-right: auto; line-height: 1.6;">
                        DOCX 格式目前不提供原始版面預覽。請直接切換至<b>「文字辨識模式」</b>，即可完整閱讀與檢查自段落與表格中擷取之題目文字！
                    </div>
                </div>
                """

            # 讀取該考卷是否已有先前切割的題目
            saved_questions = QuestionService.get_questions_by_exam_id(record_id)
            stats = {}
            if saved_questions:
                type_counts = {}
                needs_review = 0
                for q in saved_questions:
                    t = q["question_type"]
                    type_counts[t] = type_counts.get(t, 0) + 1
                    if q.get("content_status") != "內容完整":
                        needs_review += 1
                stats = {
                    "total_questions": len(saved_questions),
                    "type_counts": type_counts,
                    "needs_review_count": needs_review
                }
            q_html = _render_questions_html(saved_questions, stats)

            if result["success"]:
                file_type = result.get("file_type", "")
                char_count = result.get("char_count", 0)
                extra_info = f"共 {result.get('page_count')} 頁" if "page_count" in result else f"共 {result.get('paragraph_count')} 個段落/資料列"

                banner = f"""<div style="padding: 12px 16px; background: #F0FDF4; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">
                        ✅ 考題載入成功 (狀態：正常讀取 • {file_type} 引擎)
                    </div>
                    <div style="color: #374151; font-size: 13px;">
                        📄 <b>檔案名稱：</b> {filename} &nbsp;|&nbsp; 
                        📚 <b>科目：</b> {edit_subj or subject} &nbsp;|&nbsp; 
                        👨‍🏫 <b>教師：</b> {edit_teacher or teacher} &nbsp;|&nbsp; 
                        📅 <b>學年度：</b> {edit_year or year} &nbsp;|&nbsp; 
                        🏷️ <b>類型：</b> {edit_type or exam_type}
                    </div>
                    <div style="color: #6B7280; font-size: 12px; margin-top: 4px;">
                        📊 統計資訊：已提取 <b>{char_count}</b> 個字元（{extra_info}）。您可以檢視或修改基本資訊，或切換預覽模式進行題目切割。
                    </div>
                </div>"""
                return banner, gr.update(visible=True), pdf_preview_content, result["text"], q_html, edit_subj, edit_teacher, edit_year, edit_type
            else:
                error_msg = result.get("error", "未知讀取錯誤")
                banner = f"""<div style="padding: 12px 16px; background: #FEF2F2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">⚠️ 考題讀取警示</div>
                    <div style="font-size: 12px; color: #B91C1C;">⚠️ <b>說明：</b> {error_msg}</div>
                </div>"""
                return banner, gr.update(visible=True), pdf_preview_content, result.get("text", ""), q_html, edit_subj, edit_teacher, edit_year, edit_type

        def handle_split_questions(record_id):
            """觸發題目切割與題型辨識核心邏輯"""
            if not record_id:
                banner = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ⚠️ 請先從下拉選單中選擇要辨識的考題！
                </div>"""
                return banner, gr.update(visible=True), _render_questions_html([], {})

            records = ExamService.get_all_exams()
            target = next((r for r in records if r["id"] == record_id), None)
            if not target:
                banner = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 找不到該考題記錄！
                </div>"""
                return banner, gr.update(visible=True), _render_questions_html([], {})

            file_path = target.get("file_path", "")
            parse_result = DocumentParserService.parse_exam_file(file_path)

            if not parse_result["success"]:
                banner = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 無法辨識文字：{parse_result.get('error', '未知錯誤')}
                </div>"""
                return banner, gr.update(visible=True), _render_questions_html([], {})

            # 呼叫題目切割服務
            split_result = QuestionService.identify_and_save_exam_questions(record_id, parse_result["text"])

            if split_result["success"]:
                questions = split_result["questions"]
                stats = split_result["stats"]
                q_html = _render_questions_html(questions, stats)

                banner = f"""<div style="padding: 12px 16px; background: #EEF2FF; border: 1px solid #C7D2FE; color: #3730A3; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">
                        🎉 {split_result['message']}
                    </div>
                    <div style="font-size: 12px; color: #4338CA;">
                        題目已結構化切割並儲存。包含題號、題型判定、選項解析與所在頁碼，可往下滾動檢驗每道題目！
                    </div>
                </div>"""
                return banner, gr.update(visible=True), q_html
            else:
                banner = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 切割失敗：{split_result['message']}
                </div>"""
                return banner, gr.update(visible=True), _render_questions_html([], {})

        def handle_switch_mode(selected_mode):
            """即時切換文字辨識模式與原始預覽模式容器的 visible 屬性"""
            if selected_mode == "文字辨識模式":
                return gr.update(visible=True), gr.update(visible=False)
            else:
                return gr.update(visible=False), gr.update(visible=True)

        def handle_delete(record_id):
            """處理刪除記錄並清空讀取內容"""
            if not record_id:
                banner = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ⚠️ 請先從下拉選單中選擇要刪除的考題！
                </div>"""
                rows, choices = _format_exam_table_data()
                return banner, gr.update(visible=True), rows, gr.update(choices=choices, value=None), gr.update(value=""), "", _render_questions_html([], {})

            res = ExamService.delete_exam_by_id(record_id)
            rows, choices = _format_exam_table_data()
            empty_html = """
            <div style="padding: 40px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                <div style="font-size: 14px;">考題已刪除。</div>
            </div>
            """

            if res["success"]:
                banner = f"""<div style="padding: 10px 14px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    🗑️ {res['message']}
                </div>"""
            else:
                banner = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 刪除失敗：{res['message']}
                </div>"""

            return banner, gr.update(visible=True), rows, gr.update(choices=choices, value=None), empty_html, "", _render_questions_html([], {})

        def handle_clear():
            """清空表單與提示"""
            return None, "", "", "", gr.update(visible=False)

        def handle_save_meta(record_id, subject, teacher, year, exam_type):
            """保存使用者對已載入考題的基本資訊修改，並同步更新表格"""
            if not record_id:
                msg = """<div style="padding: 8px 12px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 6px; font-size: 12px; margin-top: 8px;">
                    ⚠️ 請先選取考題並載入後再儲存修改！
                </div>"""
                rows, choices = _format_exam_table_data()
                return msg, gr.update(visible=True), rows, gr.update(choices=choices)

            res = ExamService.update_exam_metadata(
                record_id=record_id,
                subject=subject,
                teacher=teacher,
                year=year,
                exam_type=exam_type
            )
            rows, choices = _format_exam_table_data()
            if res["success"]:
                msg = f"""<div style="padding: 8px 12px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 6px; font-size: 12px; margin-top: 8px;">
                    ✅ {res['message']}
                </div>"""
            else:
                msg = f"""<div style="padding: 8px 12px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 6px; font-size: 12px; margin-top: 8px;">
                    ❌ 儲存失敗：{res['message']}
                </div>"""
            return msg, gr.update(visible=True), rows, gr.update(choices=choices, value=record_id)

        def _scoped_exam(fn):
            def _wrapped(*args):
                ident = args[-1]
                dirs = resolve_exam_and_style_dirs(ident)
                if dirs:
                    if teacher_style_controller is not None:
                        from src.data.teacher_style_repository import JsonTeacherStyleRepository
                        from src.data.teacher_style_service import TeacherStyleService
                        ts_repo = JsonTeacherStyleRepository(storage_dir=dirs["teacher_styles_dir"])
                        if getattr(teacher_style_controller, "service", None) is not None:
                            teacher_style_controller.service = TeacherStyleService(repository=ts_repo)
                    with exam_storage_scope(dirs["exams_dir"]):
                        return fn(*args[:-1])
                return fn(*args[:-1])
            return _wrapped

        def _build_analysis_target_updates():
            """依據目前身分的考題資料，重建「科目 - 授課教師」與篩選下拉選單更新物件。"""
            groups = AnalysisService.get_subject_teacher_groups()
            group_choices = [g["label"] for g in groups]
            if group_choices:
                def_group = group_choices[0]
                fg = groups[0]
                opts = AnalysisService.get_filter_options(fg["subject"], fg["teacher"])
                return (
                    gr.update(choices=group_choices, value=def_group, info=""),
                    gr.update(choices=opts["years"], value="全部學年度"),
                    gr.update(choices=opts["exam_types"], value="全部考試類型"),
                )
            return (
                gr.update(
                    choices=[],
                    value=None,
                    info="尚無可分析的考題，請先於上方上傳考卷並設定科目與授課教師",
                ),
                gr.update(choices=["全部學年度"], value="全部學年度"),
                gr.update(choices=["全部考試類型"], value="全部考試類型"),
            )

        # 綁定上傳按鈕
        def _handle_upload_with_targets(f, s, t, y, et):
            res = handle_upload(f, s, t, y, et)
            g_upd, y_upd, t_upd = _build_analysis_target_updates()
            return (*res, g_upd, y_upd, t_upd)

        _scoped_upload = _scoped_exam(_handle_upload_with_targets)

        def _on_upload_exam_with_reminder(f, s, t, y, et, ident, cur_saved_tok):
            res = _scoped_upload(f, s, t, y, et, ident)
            ok = "✅" in str(res[0] if isinstance(res, tuple) and res else "")
            tok_upd = ((cur_saved_tok or 0) + 1) if ok else gr.skip()
            return (*res, tok_upd)

        upload_btn.click(
            fn=_on_upload_exam_with_reminder,
            inputs=[file_input, subject_input, teacher_input, year_input, exam_type_input, local_ident_state, local_saved_tok],
            outputs=[
                status_output, status_output, table_output, target_dropdown, file_input, subject_input, teacher_input, year_input,
                analysis_group_dropdown, analysis_year_dropdown, analysis_type_dropdown, local_saved_tok,
            ]
        )

        # 綁定載入考題內容按鈕 (輸出增加基本資訊 4 個編輯欄位)
        read_btn.click(
            fn=_scoped_exam(handle_read_content),
            inputs=[target_dropdown, local_ident_state],
            outputs=[
                parse_status_banner, parse_status_banner, pdf_viewer_html, exam_text_display, questions_display_html,
                edit_subject_input, edit_teacher_input, edit_year_input, edit_exam_type_input
            ]
        )

        # 綁定基本資訊儲存修改按鈕（同步刷新分析目標下拉選單）
        def _handle_save_meta_with_targets(record_id, subject, teacher, year, exam_type):
            res = handle_save_meta(record_id, subject, teacher, year, exam_type)
            g_upd, y_upd, t_upd = _build_analysis_target_updates()
            return (*res, g_upd, y_upd, t_upd)

        save_meta_btn.click(
            fn=_scoped_exam(_handle_save_meta_with_targets),
            inputs=[target_dropdown, edit_subject_input, edit_teacher_input, edit_year_input, edit_exam_type_input, local_ident_state],
            outputs=[
                edit_meta_status, edit_meta_status, table_output, target_dropdown,
                analysis_group_dropdown, analysis_year_dropdown, analysis_type_dropdown,
            ]
        )

        # 綁定開始辨識題目按鈕
        split_btn.click(
            fn=_scoped_exam(handle_split_questions),
            inputs=[target_dropdown, local_ident_state],
            outputs=[split_status_banner, split_status_banner, questions_display_html]
        )

        # 綁定檢視模式切換器
        view_mode_selector.change(
            fn=handle_switch_mode,
            inputs=[view_mode_selector],
            outputs=[text_mode_container, original_mode_container]
        )

        # 綁定刪除按鈕（同步刷新分析目標下拉選單）
        def _handle_delete_with_targets(record_id):
            res = handle_delete(record_id)
            g_upd, y_upd, t_upd = _build_analysis_target_updates()
            return (*res, g_upd, y_upd, t_upd)

        delete_btn.click(
            fn=_scoped_exam(_handle_delete_with_targets),
            inputs=[target_dropdown, local_ident_state],
            outputs=[
                parse_status_banner, parse_status_banner, table_output, target_dropdown, pdf_viewer_html, exam_text_display, questions_display_html,
                analysis_group_dropdown, analysis_year_dropdown, analysis_type_dropdown,
            ]
        )

        # 綁定清空按鈕
        clear_btn.click(
            fn=handle_clear,
            inputs=[],
            outputs=[file_input, subject_input, teacher_input, year_input, status_output]
        )

        # 綁定分析目標群組切換 (連動學年度與考試類型下拉)
        analysis_group_dropdown.change(
            fn=_scoped_exam(handle_group_change),
            inputs=[analysis_group_dropdown, local_ident_state],
            outputs=[analysis_year_dropdown, analysis_type_dropdown]
        )

        # 綁定執行統計分析按鈕
        run_analysis_btn.click(
            fn=_scoped_exam(handle_run_analysis),
            inputs=[analysis_group_dropdown, analysis_year_dropdown, analysis_type_dropdown, local_ident_state],
            outputs=[analysis_dashboard_html, analysis_questions_table, current_detailed_questions_state]
        )

        # 綁定題型篩選單選鈕 (即時過濾題目明細表格)
        filter_qtype_radio.change(
            fn=handle_filter_qtype,
            inputs=[filter_qtype_radio, current_detailed_questions_state],
            outputs=[analysis_questions_table]
        )

        # 綁定啟動 AI 考點分析按鈕
        run_ai_btn.click(
            fn=_scoped_exam(handle_run_ai_analysis),
            inputs=[analysis_group_dropdown, analysis_year_dropdown, analysis_type_dropdown, ai_api_key_input, local_ident_state],
            outputs=[ai_analysis_dashboard_html]
        )

        # 考題與教材對應分析事件處理
        def handle_run_mapping(selected_group_label, selected_year, selected_type):
            if not selected_group_label:
                return """<div style="padding: 16px; color: #92400E; background: #FEF3C7; border-radius: 8px;">⚠️ 請先選擇「科目 - 授課教師」。</div>"""
            if " - " in selected_group_label:
                parts = selected_group_label.split(" - ")
                subj = parts[0].strip()
                teacher = parts[1].strip()
            else:
                subj = selected_group_label
                teacher = "未設定教師"

            all_exams = ExamService.get_all_exams()
            matched_exam = next(
                (
                    e for e in all_exams
                    if (e.get("subject", "").strip() or "未設定科目") == subj
                    and (e.get("teacher", "").strip() or "未設定教師") == teacher
                    and (selected_year == "全部學年度" or (e.get("year", "").strip() or "未註明學年度") == selected_year)
                    and (selected_type == "全部考試類型" or (e.get("exam_type", "").strip() or "未指定類型") == selected_type)
                ),
                None
            )
            if not matched_exam:
                return """<div style="padding: 16px; color: #92400E; background: #FEF3C7; border-radius: 8px;">⚠️ 查無符合篩選條件的考卷紀錄。</div>"""

            exam_id = matched_exam.get("id") or matched_exam.get("exam_id")
            mapping_data = MappingService.map_exam_topics_to_materials(
                exam_id=exam_id,
                subject=subj,
                teacher=teacher,
                year=selected_year or "全部學年度",
                exam_type=selected_type or "全部考試類型",
            )
            return _render_material_mapping_html(mapping_data)

        def handle_reset_mapping():
            return _EMPTY_MAPPING_HTML

        run_mapping_btn.click(
            fn=_scoped_exam(handle_run_mapping),
            inputs=[analysis_group_dropdown, analysis_year_dropdown, analysis_type_dropdown, local_ident_state],
            outputs=[mapping_result_html]
        )
        analysis_group_dropdown.change(fn=handle_reset_mapping, inputs=[], outputs=[mapping_result_html])
        analysis_year_dropdown.change(fn=handle_reset_mapping, inputs=[], outputs=[mapping_result_html])
        analysis_type_dropdown.change(fn=handle_reset_mapping, inputs=[], outputs=[mapping_result_html])

        def _on_exams_page_enter(ident):
            dirs = resolve_exam_and_style_dirs(ident)
            empty_pdf = """<div style="padding: 40px; text-align: center; color: #94A3B8;">請先從上方選單選擇考題，再點擊「載入與檢視考題內容」。</div>"""
            empty_questions = """<div style="padding: 30px; text-align: center; color: #94A3B8;">請先從上方選取一份考題，再點擊「🧩 開始辨識與切割題目」按鈕。</div>"""
            empty_dash = """
                <div style="padding: 30px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
                    請選擇上方的分析目標與篩選條件後，點擊「📊 執行統計分析」查看報表。
                </div>
                """
            empty_ai = """
                <div style="padding: 25px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
                    點擊上方「🤖 啟動 AI 考點與出題風格分析」，系統將分析目前選定考卷的常考知識點、重要公式、專有名詞與出題型態。
                </div>
                """
            if not dirs:
                return (
                    [],
                    gr.update(choices=[], value=None),
                    gr.update(choices=[], value=None),
                    gr.update(choices=["全部學年度"], value="全部學年度"),
                    gr.update(choices=["全部考試類型"], value="全部考試類型"),
                    empty_pdf,
                    "",
                    empty_questions,
                    empty_dash,
                    empty_ai,
                    _EMPTY_MAPPING_HTML,
                    "",
                    "",
                    "",
                    "期中考",
                )
            if teacher_style_controller is not None:
                from src.data.teacher_style_repository import JsonTeacherStyleRepository
                from src.data.teacher_style_service import TeacherStyleService
                ts_repo = JsonTeacherStyleRepository(storage_dir=dirs["teacher_styles_dir"])
                if getattr(teacher_style_controller, "service", None) is not None:
                    teacher_style_controller.service = TeacherStyleService(repository=ts_repo)
            with exam_storage_scope(dirs["exams_dir"]):
                rows, choices = _format_exam_table_data()
                group_upd, year_upd, type_upd = _build_analysis_target_updates()
            return (
                rows,
                gr.update(choices=choices, value=None),
                group_upd,
                year_upd,
                type_upd,
                empty_pdf,
                "",
                empty_questions,
                empty_dash,
                empty_ai,
                _EMPTY_MAPPING_HTML,
                "",
                "",
                "",
                "期中考",
            )

        if page_enter_token is not None:
            page_enter_token.change(
                fn=_on_exams_page_enter,
                inputs=[local_ident_state],
                outputs=[
                    table_output,
                    target_dropdown,
                    analysis_group_dropdown,
                    analysis_year_dropdown,
                    analysis_type_dropdown,
                    pdf_viewer_html,
                    exam_text_display,
                    questions_display_html,
                    analysis_dashboard_html,
                    ai_analysis_dashboard_html,
                    mapping_result_html,
                    edit_subject_input,
                    edit_teacher_input,
                    edit_year_input,
                    edit_exam_type_input,
                ],
                queue=False,
            )

    return page_container
