# src/ui/pages/materials.py
"""
教材管理頁面 (Materials Management Page)。

負責：
1. 教材上傳（PDF、DOCX）：所屬科目、授課教師、章節、週次，並顯示解析狀態與頁數/區塊數。
2. 教材列表：
   - 支援依科目即時篩選教材清單
   - 顯示教材名稱、科目、教師、章節/週次、檔案格式、頁數/區塊數、解析狀態
   - 選取教材載入詳細內容
   - 修改教材基本資訊（科目、教師、章節、週次）
   - 安全刪除教材（連同實體檔案與解析快取一併清理）
3. 教材內容檢視（可摺疊設計）：
   - 原始檔案預覽：PDF 內嵌預覽（支援多頁縮放翻頁），DOCX 顯示完整檔案元資訊與下載/預覽提示
   - 文字解析內容：PDF 依頁碼摺疊分頁顯示；DOCX 依段落、標題層級與表格排版展示
"""

import os
import urllib.parse
import gradio as gr
from typing import List, Dict, Any, Optional, Tuple
from src.data.material_service import MaterialService, material_storage_scope
from src.data.user_storage_context import UserStorageContext
from src.config import MATERIAL_UPLOADS_DIR
from src.ui.pages.taxonomy_panel import (
    TaxonomyManagementController,
    render_taxonomy_management_panel,
)

def _format_materials_table_data(subject_filter: str = "全部科目") -> Tuple[List[List[str]], List[Tuple[str, str]]]:
    """
    格式化教材表格資料與下拉選單項目。
    回傳：(表格行列表, 下拉選單 choices [(顯示標籤, material_id)])
    """
    if not subject_filter or subject_filter == "全部科目":
        materials = MaterialService.get_all_materials()
    else:
        materials = MaterialService.get_materials_by_subject(subject_filter)

    rows = []
    choices = []

    for m in materials:
        m_id = m.get("material_id", "")
        orig_name = m.get("original_filename", "")
        subj = m.get("subject", "")
        teacher = m.get("teacher", "") or "未指定"
        
        chap = m.get("chapter", "")
        week = m.get("week", "")
        chap_week_display = " - ".join([p for p in [chap, week] if p]) or "未標註"

        file_type = m.get("file_type", "")
        page_count = m.get("page_count")
        section_count = m.get("section_count", 0)

        if file_type == "PDF":
            extent_display = f"{page_count} 頁" if page_count is not None else "頁數未知"
        else:
            extent_display = f"{section_count} 區塊 (段落/表格)"

        status = m.get("parse_status", "未解析")
        if file_type == "PDF" and status == "已解析":
            ocr_st = MaterialService.get_material_ocr_status(m_id)
            if ocr_st.get("state") and ocr_st["state"] != "not_needed":
                status = f"{status}｜{ocr_st['label']}"
        size_display = m.get("file_size_display", "")
        upload_time = m.get("upload_time", "")

        rows.append([
            orig_name,
            subj,
            teacher,
            chap_week_display,
            file_type,
            extent_display,
            status,
            size_display,
            upload_time
        ])

        label = f"[{subj}] {orig_name} ({chap_week_display})"
        choices.append((label, m_id))

    return rows, choices

def _render_parsed_content_html(
    content: Dict[str, Any],
    filename: str,
    ocr_status: Optional[Dict[str, Any]] = None,
) -> str:
    """
    產生結構化解析內容的 HTML：
    - PDF：依頁碼產生摺疊卡片，顯示每頁文字與字數
    - DOCX：依標題層級、段落與表格展示
    """
    if not content:
        return """
        <div style="padding: 30px; text-align: center; color: #64748B; background: #F8FAFC; border-radius: 8px; border: 1px dashed #CBD5E1;">
            💡 尚未載入教材或此教材未包含結構化解析內容。
        </div>
        """

    file_type = content.get("file_type", "未知")

    if file_type == "PDF":
        pages = content.get("pages", [])
        total_pages = content.get("page_count", len(pages))
        total_chars = content.get("char_count", 0)

        if not pages:
            return """
            <div style="padding: 20px; text-align: center; color: #94A3B8; background: #F8FAFC; border-radius: 8px;">
                (本 PDF 教材無可萃取之文字，可能為純掃描圖片)
            </div>
            """

        ocr_banner_html = ""
        if isinstance(ocr_status, dict) and ocr_status.get("state") not in (None, "not_needed"):
            st = ocr_status["state"]
            pal = {
                "not_started": ("#92400E", "#FFFBEB", "#FCD34D"),
                "processing": ("#1E40AF", "#EFF6FF", "#93C5FD"),
                "completed": ("#166534", "#F0FDF4", "#86EFAC"),
                "completed_with_failures": ("#9A3412", "#FFF7ED", "#FDBA74"),
            }
            fg, bg, bd = pal.get(st, ("#334155", "#F8FAFC", "#CBD5E1"))
            ocr_banner_html = (
                f'<div class="sf-ocr-status-banner" data-ocr-state="{st}" '
                f'style="margin-bottom: 10px; padding: 9px 12px; border-radius: 6px; '
                f'background: {bg}; border: 1px solid {bd}; color: {fg}; font-size: 12.5px;">'
                f'<b>本機 OCR 狀態：</b>{ocr_status.get("label", "")} '
                f'（總頁數：{ocr_status.get("total_pages", total_pages)} ｜ '
                f'已完成：{ocr_status.get("succeeded_pages", 0)}/{ocr_status.get("total_ocr_pages", 0)} 頁 ｜ '
                f'待辨識：{ocr_status.get("pending_pages", 0)} 頁 ｜ '
                f'失敗：{ocr_status.get("failed_pages", 0)} 頁；可點擊「重新整理」或重新載入查看最新進度）'
                "</div>"
            )

        page_blocks = []
        page_cache_map = content.get("page_cache") if isinstance(content.get("page_cache"), dict) else {}
        for p in pages:
            p_num = p.get("page", 1)
            p_text = p.get("text", "")
            p_chars = p.get("char_count", len(p_text))
            pc_item = page_cache_map.get(str(p_num)) if isinstance(page_cache_map, dict) else None
            pc_st = str(pc_item.get("extraction_status") or "").lower() if isinstance(pc_item, dict) else ""
            if not p_text.strip() and pc_st == "pending":
                empty_hint = '<span style="color: #2563EB;">(本頁為掃描圖片頁，背景本機 OCR 待辨識中…)</span>'
            elif not p_text.strip() and pc_st == "failed":
                empty_hint = '<span style="color: #DC2626;">(本頁本機 OCR 辨識失敗，已保留原檔並可於後續重試)</span>'
            else:
                empty_hint = '<span style="color: #94A3B8;">(本頁無文字)</span>'
            
            # 轉換文字換行為 HTML
            safe_text = p_text.replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")

            page_blocks.append(f"""
            <details style="margin-bottom: 10px; border: 1px solid #E2E8F0; border-radius: 8px; background: #FFFFFF; overflow: hidden;" {"open" if p_num == 1 else ""}>
                <summary style="padding: 10px 14px; background: #F8FAFC; cursor: pointer; font-size: 13px; font-weight: 700; color: #1E293B; display: flex; justify-content: space-between; align-items: center;">
                    <span>📄 第 {p_num} 頁</span>
                    <span style="font-size: 11px; color: #64748B; font-weight: 500;">字數：{p_chars} 字</span>
                </summary>
                <div style="padding: 12px 16px; font-size: 13px; color: #334155; line-height: 1.6; background: #FFFFFF; max-height: 350px; overflow-y: auto; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                    {safe_text or empty_hint}
                </div>
            </details>
            """)

        return f"""
        <div style="padding: 14px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #F1F5F9; padding-bottom: 8px;">
                <div>
                    <span style="font-size: 14px; font-weight: 700; color: #0F172A;">📖 {filename} (PDF 結構化逐頁解析)</span>
                    <span style="font-size: 12px; color: #64748B; margin-left: 8px;">共 {total_pages} 頁，總計 {total_chars} 字</span>
                </div>
                <span class="sf-badge badge-primary">PDF 逐頁檢視</span>
            </div>
            {ocr_banner_html}
            {"".join(page_blocks)}
        </div>
        """

    elif file_type == "DOCX":
        sections = content.get("sections", [])
        p_count = content.get("paragraph_count", 0)
        t_count = content.get("table_count", 0)
        total_chars = content.get("char_count", 0)

        section_blocks = []
        for s in sections:
            s_type = s.get("type", "paragraph")
            s_text = s.get("text", "")
            safe_text = s_text.replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")

            if s_type == "heading":
                style = s.get("style", "Heading")
                section_blocks.append(f"""
                <div style="margin-top: 14px; margin-bottom: 6px; padding: 4px 8px; background: #EFF6FF; border-left: 4px solid #2563EB; border-radius: 4px;">
                    <div style="font-size: 13px; font-weight: 700; color: #1D4ED8;">📌 [{style}] {safe_text}</div>
                </div>
                """)
            elif s_type == "table":
                t_idx = s.get("index", 1)
                rows = s.get("rows", [])
                table_rows_html = []
                for r_idx, r in enumerate(rows):
                    cells_html = "".join([f"<td style='padding: 6px 10px; border: 1px solid #CBD5E1; font-size: 12px;'>{c}</td>" for c in r])
                    bg = "#F8FAFC" if r_idx == 0 else "#FFFFFF"
                    font_weight = "bold" if r_idx == 0 else "normal"
                    table_rows_html.append(f"<tr style='background: {bg}; font-weight: {font_weight};'>{cells_html}</tr>")
                
                table_html = f"<table style='width: 100%; border-collapse: collapse; margin-top: 6px; margin-bottom: 10px;'>{''.join(table_rows_html)}</table>"
                section_blocks.append(f"""
                <details style="margin-bottom: 10px; border: 1px solid #CBD5E1; border-radius: 6px; background: #FFFFFF;" open>
                    <summary style="padding: 6px 10px; background: #F1F5F9; font-size: 12px; font-weight: 700; color: #334155; cursor: pointer;">
                        📊 表格 {t_idx} (共 {len(rows)} 列)
                    </summary>
                    <div style="padding: 8px; overflow-x: auto;">
                        {table_html}
                    </div>
                </details>
                """)
            else:
                section_blocks.append(f"""
                <div style="font-size: 13px; color: #334155; line-height: 1.6; margin-bottom: 6px; padding: 2px 4px;">
                    {safe_text}
                </div>
                """)

        return f"""
        <div style="padding: 14px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #F1F5F9; padding-bottom: 8px;">
                <div>
                    <span style="font-size: 14px; font-weight: 700; color: #0F172A;">📄 {filename} (DOCX 結構化段落與表格)</span>
                    <span style="font-size: 12px; color: #64748B; margin-left: 8px;">共 {p_count} 段落、{t_count} 個表格，總計 {total_chars} 字</span>
                </div>
                <span class="sf-badge badge-success">Word 段落檢視</span>
            </div>
            <div style="max-height: 450px; overflow-y: auto; padding-right: 6px;">
                {"".join(section_blocks)}
            </div>
        </div>
        """

    return f"<div style='padding: 20px; color: #64748B;'>未知檔案格式：{file_type}</div>"

def _resolve_material_dir(auth_identity: Optional[Dict[str, Any]]) -> Optional[str]:
    if not auth_identity:
        return None
    ctx = UserStorageContext.from_identity(auth_identity)
    return ctx.get_path("materials", ensure_dir=True)


def render_materials_page(
    *,
    taxonomy_controller: Optional[TaxonomyManagementController] = None,
    auth_identity_state: Optional[gr.State] = None,
    page_enter_token: Optional[gr.State] = None,
    guest_data_saved_token: Optional[gr.State] = None,
):
    """渲染 StudyFlow 教材管理頁面（含預設收合之彈性科目分類管理・AI 建議審核・舊資料整併面板）"""
    ident_state = auth_identity_state if auth_identity_state is not None else gr.State(value=None)
    local_saved_tok = guest_data_saved_token if guest_data_saved_token is not None else gr.State(value=0)
    with gr.Column(visible=False) as page_container:
        # 頁面標題說明
        gr.HTML("""
        <div class="sf-card" style="margin-bottom: 16px;">
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 6px;">
                <span class="sf-badge badge-primary" style="font-size: 13px;">Phase 2</span>
                <h2 style="font-size: 20px; font-weight: 700; margin: 0; color: #0F172A;">教材管理 - 課程講義與投影片存儲</h2>
            </div>
            <p style="margin: 0; font-size: 13px; color: #64748B;">
                上傳並管理您修習課程的<b>教材、投影片與講義</b> (支援 <b>PDF</b> 與 <b>DOCX</b> 格式)。
                系統將自動進行<b>逐頁結構化解析</b>，保留真實頁碼、章節與表格，作為後續「考題考點對應教材內容」的知識基石！
            </p>
        </div>
        """)

        # 1. 上傳新教材卡片
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">📤 上傳新教材 (講義 / 投影片 / 筆記)</h3>
                <span style="font-size: 12px; color: #64748B;">支援 PDF 與 Word 格式</span>
            </div>
            """)

            with gr.Row():
                with gr.Column(scale=2):
                    upload_file_input = gr.File(
                        label="選擇教材檔案 (PDF / DOCX) *",
                        file_count="single",
                        file_types=[".pdf", ".docx"],
                        type="filepath",
                        interactive=True
                    )
                with gr.Column(scale=3):
                    with gr.Row():
                        upload_subject_input = gr.Textbox(
                            label="所屬科目名稱 * (必填)",
                            placeholder="例如：統計學、作業系統、資料結構",
                            interactive=True,
                            scale=3
                        )
                        upload_teacher_input = gr.Textbox(
                            label="授課教師 (選填)",
                            placeholder="請輸入授課教師姓名",
                            interactive=True,
                            scale=2
                        )
                    with gr.Row():
                        upload_chapter_input = gr.Textbox(
                            label="章節名稱 (選填)",
                            placeholder="例如：Ch3 機率分配、Week 4 Slide",
                            interactive=True,
                            scale=3
                        )
                        upload_week_input = gr.Textbox(
                            label="教學週次 (選填)",
                            placeholder="例如：第 3 週、W4",
                            interactive=True,
                            scale=2
                        )

            with gr.Row():
                upload_submit_btn = gr.Button("🚀 上傳並執行結構化解析", variant="primary", scale=1)
                upload_clear_btn = gr.Button("清空輸入", variant="secondary", scale=0)

            upload_status_banner = gr.HTML(visible=False)

        # 2. 已儲存教材列表卡片 (支援科目即時篩選)
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">📚 已儲存的教材清單</h3>
                <span style="font-size: 12px; color: #10B981; font-weight: 600;">本機結構化資料庫已連線</span>
            </div>
            """)

            # 初始科目清單與表格資料
            # 建構期不讀取全域舊教材，改由 page_enter_token 依當前身分載入
            initial_subjects = ["全部科目"]
            initial_rows, initial_choices = [], []

            with gr.Row():
                subject_filter_dropdown = gr.Dropdown(
                    label="🔍 依科目篩選教材列表",
                    choices=initial_subjects,
                    value="全部科目",
                    interactive=True,
                    scale=3
                )
                refresh_list_btn = gr.Button("🔄 重新整理清單", variant="secondary", scale=1)

            materials_table_output = gr.Dataframe(
                headers=["教材名稱", "科目", "教師", "章節／週次", "格式", "頁數 / 區塊", "解析狀態", "檔案大小", "上傳時間"],
                datatype=["str", "str", "str", "str", "str", "str", "str", "str", "str"],
                value=initial_rows,
                interactive=False,
                wrap=True
            )

        # 3. 教材選取、管理與內容檢視區塊
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">🔍 教材選取與結構化內容檢視</h3>
                <span style="font-size: 12px; color: #2563EB;">支援原始版面預覽與分頁/分段文字解析</span>
            </div>
            """)

            with gr.Row():
                target_material_dropdown = gr.Dropdown(
                    label="選擇目標教材 *",
                    choices=initial_choices,
                    interactive=True,
                    scale=4
                )
                load_material_btn = gr.Button("📖 載入教材內容", variant="primary", scale=2)
                delete_material_btn = gr.Button("🗑️ 刪除此教材", variant="stop", scale=1)

            # 教材基本資訊修改子卡片
            with gr.Group(elem_classes=["sf-card"], visible=True):
                gr.HTML("""
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div style="font-size: 13px; font-weight: 700; color: #1E293B;">📝 教材基本資訊修改</div>
                    <span style="font-size: 12px; color: #64748B;">選取教材載入後，您可隨時修正科目、教師、章節或週次</span>
                </div>
                """)
                with gr.Row():
                    edit_m_subject = gr.Textbox(label="科目名稱 *", scale=3)
                    edit_m_teacher = gr.Textbox(label="授課教師", scale=2)
                    edit_m_chapter = gr.Textbox(label="章節名稱", scale=3)
                    edit_m_week = gr.Textbox(label="教學週次", scale=2)
                    save_m_meta_btn = gr.Button("💾 儲存資訊修改", variant="secondary", scale=2)

                edit_m_status = gr.HTML(visible=False)

            # 操作狀態橫幅
            material_action_status = gr.HTML(visible=False)

            # 雙模式檢視切換器
            with gr.Row():
                material_view_mode_selector = gr.Radio(
                    choices=["文字解析內容 (逐頁/分段)", "原始檔案預覽"],
                    value="文字解析內容 (逐頁/分段)",
                    label="切換教材檢視模式",
                    interactive=True
                )

            # 檢視容器 1：結構化文字解析內容 (可摺疊 Accordion 設計)
            with gr.Column(visible=True) as parsed_view_container:
                with gr.Accordion("📑 展開查看結構化文字解析與逐頁/分段內容（點擊展開／收合）", open=True):
                    parsed_content_html = gr.HTML(
                        value=_render_parsed_content_html({}, ""),
                        visible=True
                    )

            # 檢視容器 2：原始檔案預覽
            with gr.Column(visible=False) as original_view_container:
                with gr.Accordion("📄 展開查看原始文件預覽視窗（點擊展開／收合）", open=True):
                    file_preview_html = gr.HTML(
                        value="""
                        <div style="padding: 40px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                            <div style="font-size: 32px; margin-bottom: 8px;">📄</div>
                            <div style="font-size: 15px; font-weight: 600; color: #334155;">尚未載入教材</div>
                            <div style="font-size: 13px; margin-top: 4px;">請在上方下拉選單選取一份教材並點擊「載入教材內容」，系統將在此處呈現原始版面。</div>
                        </div>
                        """,
                        visible=True
                    )

        # ----------------- 事件互動邏輯 -----------------

        def handle_upload_material(file_obj, subject, teacher, chapter, week, current_filter):
            """處理新教材上傳與結構化解析"""
            if not file_obj:
                msg = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ⚠️ 請先選取要上傳的教材檔案 (PDF 或 DOCX)！
                </div>"""
                return msg, gr.update(visible=True), gr.update(), gr.update(), gr.update(), file_obj, subject, teacher, chapter, week

            res = MaterialService.save_material(
                temp_file_path=file_obj,
                subject=subject,
                teacher=teacher,
                chapter=chapter,
                week=week,
                auto_parse=True
            )

            # 更新表格與下拉選單
            new_subjects = ["全部科目"] + MaterialService.get_all_subjects()
            rows, choices = _format_materials_table_data(current_filter)

            if res["success"]:
                data = res["data"]
                extent_info = f"共 {data['page_count']} 頁" if data['file_type'] == "PDF" else f"共 {data['section_count']} 個段落/表格"
                msg = f"""<div style="padding: 12px 16px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">🎉 {res['message']}</div>
                    <div style="font-size: 12px; color: #15803D;">
                        檔案類型：<b>{data['file_type']}</b> ｜ 規格：<b>{extent_info}</b> ｜ 解析狀態：<b>{data['parse_status']}</b> ｜ 儲存至本地教材庫
                    </div>
                </div>"""
                return msg, gr.update(visible=True), rows, gr.update(choices=choices), gr.update(choices=new_subjects), None, "", "", "", ""
            else:
                msg = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ❌ 上傳失敗：{res['message']}
                </div>"""
                return msg, gr.update(visible=True), rows, gr.update(choices=choices), gr.update(choices=new_subjects), file_obj, subject, teacher, chapter, week

        def handle_filter_subject(selected_subject):
            """依科目過濾教材列表與下拉選項"""
            rows, choices = _format_materials_table_data(selected_subject)
            return rows, gr.update(choices=choices, value=None)

        def handle_refresh(selected_subject):
            """重新整理教材列表與科目選單"""
            new_subjects = ["全部科目"] + MaterialService.get_all_subjects()
            rows, choices = _format_materials_table_data(selected_subject)
            return rows, gr.update(choices=choices, value=None), gr.update(choices=new_subjects, value=selected_subject)

        def handle_load_material(material_id):
            """載入選定教材之原始預覽與文字解析內容，並帶入資訊編輯框"""
            empty_preview = """
            <div style="padding: 40px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                請先選取一份教材並點擊載入。
            </div>
            """
            empty_parsed = _render_parsed_content_html({}, "")

            if not material_id:
                banner = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ⚠️ 請先從下拉選單中選擇一份教材！
                </div>"""
                return banner, gr.update(visible=True), empty_parsed, empty_preview, "", "", "", ""

            m = MaterialService.get_material_by_id(material_id)
            if not m:
                banner = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 找不到該教材紀錄，可能已被刪除！
                </div>"""
                return banner, gr.update(visible=True), empty_parsed, empty_preview, "", "", "", ""

            filename = m.get("original_filename", "")
            file_path = m.get("file_path", "")
            stored_name = m.get("stored_filename", "")
            file_type = m.get("file_type", "")

            # 1. 讀取結構化文字解析內容與真實本機 OCR 狀態
            content = MaterialService.get_material_content(material_id) or {}
            ocr_st = MaterialService.get_material_ocr_status(material_id)
            parsed_html = _render_parsed_content_html(content, filename, ocr_status=ocr_st)

            # 2. 準備原始檔案預覽 HTML（使用經伺服器端 Session 驗證的專屬預覽路由，支援中文／特殊字元與跨使用者嚴格隔離）
            safe_mid = urllib.parse.quote(str(material_id), safe="")
            if file_type == "PDF":
                pdf_url = f"/api/materials/{safe_mid}/preview#view=FitH"
                preview_html = f"""
                <div style="width: 100%; border: 1px solid #E2E8F0; border-radius: 8px; overflow: hidden; background: #525659; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">
                    <div style="padding: 8px 12px; background: #1E293B; color: #FFFFFF; font-size: 12px; display: flex; justify-content: space-between; align-items: center;">
                        <span>📄 <b>PDF 原始預覽：</b> {filename}</span>
                        <a href="{pdf_url}" target="_blank" style="color: #60A5FA; text-decoration: none; font-size: 12px;">在新分頁開啟 ↗</a>
                    </div>
                    <iframe src="{pdf_url}" style="width: 100%; height: 600px; border: none;" type="application/pdf"></iframe>
                </div>
                """
            else:
                docx_url = f"/api/materials/{safe_mid}/preview"
                preview_html = f"""
                <div style="padding: 30px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; text-align: center;">
                    <div style="font-size: 36px; margin-bottom: 8px;">📝</div>
                    <div style="font-size: 15px; font-weight: 700; color: #1E293B; margin-bottom: 4px;">{filename} (Word 文件)</div>
                    <div style="font-size: 12px; color: #64748B; margin-bottom: 14px;">
                        Word 文件不支援瀏覽器原生直接渲染，已將所有段落、標題與表格完整轉譯於「文字解析內容」視窗！
                    </div>
                    <a href="{docx_url}" target="_blank" style="display: inline-block; padding: 8px 16px; background: #2563EB; color: #FFFFFF; border-radius: 6px; font-size: 13px; text-decoration: none; font-weight: 600;">
                        📥 下載原始 Word 檔案
                    </a>
                </div>
                """

            banner = f"""<div style="padding: 10px 14px; background: #EEF2FF; border: 1px solid #C7D2FE; color: #3730A3; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                ✅ 已成功載入教材「<b>{filename}</b>」，結構化解析內容與預覽已就緒。
            </div>"""

            return (
                banner,
                gr.update(visible=True),
                parsed_html,
                preview_html,
                m.get("subject", ""),
                m.get("teacher", ""),
                m.get("chapter", ""),
                m.get("week", "")
            )

        def handle_save_material_meta(material_id, subject, teacher, chapter, week, current_filter):
            """儲存使用者修改的教材中繼資訊"""
            if not material_id:
                msg = """<div style="padding: 8px 12px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 6px; font-size: 12px; margin-top: 8px;">
                    ⚠️ 請先選取教材並載入後再進行修改！
                </div>"""
                return msg, gr.update(visible=True), gr.update(), gr.update(), gr.update()

            res = MaterialService.update_material_metadata(
                material_id=material_id,
                subject=subject,
                teacher=teacher,
                chapter=chapter,
                week=week
            )

            new_subjects = ["全部科目"] + MaterialService.get_all_subjects()
            rows, choices = _format_materials_table_data(current_filter)

            if res["success"]:
                msg = f"""<div style="padding: 8px 12px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 6px; font-size: 12px; margin-top: 8px;">
                    ✅ {res['message']}
                </div>"""
            else:
                msg = f"""<div style="padding: 8px 12px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 6px; font-size: 12px; margin-top: 8px;">
                    ❌ 儲存失敗：{res['message']}
                </div>"""

            return msg, gr.update(visible=True), rows, gr.update(choices=choices, value=material_id), gr.update(choices=new_subjects)

        def handle_delete_material(material_id, current_filter):
            """處理刪除教材並清空預覽"""
            if not material_id:
                banner = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ⚠️ 請先從下拉選單中選擇欲刪除的教材！
                </div>"""
                rows, choices = _format_materials_table_data(current_filter)
                return banner, gr.update(visible=True), rows, gr.update(choices=choices, value=None), _render_parsed_content_html({}, ""), "", "", "", "", ""

            res = MaterialService.delete_material(material_id)
            new_subjects = ["全部科目"] + MaterialService.get_all_subjects()
            rows, choices = _format_materials_table_data(current_filter)

            empty_preview = """
            <div style="padding: 40px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                教材已刪除。
            </div>
            """
            empty_parsed = _render_parsed_content_html({}, "")

            if res["success"]:
                banner = f"""<div style="padding: 10px 14px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    🗑️ {res['message']}
                </div>"""
            else:
                banner = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 刪除失敗：{res['message']}
                </div>"""

            return banner, gr.update(visible=True), rows, gr.update(choices=choices, value=None), empty_parsed, empty_preview, "", "", "", ""

        def handle_switch_view_mode(selected_mode):
            """切換文字解析內容與原始預覽視窗"""
            if "文字解析" in selected_mode:
                return gr.update(visible=True), gr.update(visible=False)
            else:
                return gr.update(visible=False), gr.update(visible=True)

        def handle_clear_inputs():
            """清空上傳欄位"""
            return None, "", "", "", "", gr.update(visible=False)

        # ----------------- 事件綁定 -----------------
        def _scoped(fn):
            def _wrapped(*args):
                ident = args[-1]
                with material_storage_scope(_resolve_material_dir(ident)):
                    return fn(*args[:-1])
            return _wrapped

        # 1. 上傳按鈕
        def _on_upload_material_with_reminder(f, s, t, c, w, flt, ident, cur_saved_tok):
            with material_storage_scope(_resolve_material_dir(ident)):
                res = handle_upload_material(f, s, t, c, w, flt)
            ok = "✅" in str(res[0] if isinstance(res, tuple) and res else "")
            tok_upd = ((cur_saved_tok or 0) + 1) if ok else gr.skip()
            return (*res, tok_upd)

        upload_submit_btn.click(
            fn=_on_upload_material_with_reminder,
            inputs=[upload_file_input, upload_subject_input, upload_teacher_input, upload_chapter_input, upload_week_input, subject_filter_dropdown, ident_state, local_saved_tok],
            outputs=[
                upload_status_banner, upload_status_banner, materials_table_output, target_material_dropdown, subject_filter_dropdown,
                upload_file_input, upload_subject_input, upload_teacher_input, upload_chapter_input, upload_week_input, local_saved_tok,
            ]
        )

        # 清空按鈕
        upload_clear_btn.click(
            fn=handle_clear_inputs,
            inputs=[],
            outputs=[upload_file_input, upload_subject_input, upload_teacher_input, upload_chapter_input, upload_week_input, upload_status_banner]
        )

        # 2. 科目篩選選單切換
        subject_filter_dropdown.change(
            fn=_scoped(handle_filter_subject),
            inputs=[subject_filter_dropdown, ident_state],
            outputs=[materials_table_output, target_material_dropdown]
        )

        # 重新整理按鈕
        refresh_list_btn.click(
            fn=_scoped(handle_refresh),
            inputs=[subject_filter_dropdown, ident_state],
            outputs=[materials_table_output, target_material_dropdown, subject_filter_dropdown]
        )

        # 3. 載入教材按鈕
        load_material_btn.click(
            fn=_scoped(handle_load_material),
            inputs=[target_material_dropdown, ident_state],
            outputs=[
                material_action_status, material_action_status, parsed_content_html, file_preview_html,
                edit_m_subject, edit_m_teacher, edit_m_chapter, edit_m_week
            ]
        )

        # 4. 儲存修改按鈕
        save_m_meta_btn.click(
            fn=_scoped(handle_save_material_meta),
            inputs=[target_material_dropdown, edit_m_subject, edit_m_teacher, edit_m_chapter, edit_m_week, subject_filter_dropdown, ident_state],
            outputs=[edit_m_status, edit_m_status, materials_table_output, target_material_dropdown, subject_filter_dropdown]
        )

        # 5. 刪除教材按鈕
        delete_material_btn.click(
            fn=_scoped(handle_delete_material),
            inputs=[target_material_dropdown, subject_filter_dropdown, ident_state],
            outputs=[
                material_action_status, material_action_status, materials_table_output, target_material_dropdown,
                parsed_content_html, file_preview_html, edit_m_subject, edit_m_teacher, edit_m_chapter, edit_m_week
            ]
        )

        # 6. 檢視模式切換器
        material_view_mode_selector.change(
            fn=handle_switch_view_mode,
            inputs=[material_view_mode_selector],
            outputs=[parsed_view_container, original_view_container]
        )

        # 7. 彈性科目分類管理、AI 分類建議審核與舊資料整併確認（預設收合，融入教材管理頁）
        render_taxonomy_management_panel(controller=taxonomy_controller)

        def _on_materials_page_enter(ident):
            mat_dir = _resolve_material_dir(ident)
            empty_parsed = "<div style='padding: 24px; text-align: center; color: #94A3B8;'>請先從上方選取一份教材，再點擊「📖 載入與檢視教材內容」。</div>"
            empty_preview = "<div style='padding: 24px; text-align: center; color: #94A3B8;'>請先從上方選取一份教材，再點擊「📖 載入與檢視教材內容」。</div>"
            if not mat_dir:
                return (
                    [],
                    gr.update(choices=[], value=None),
                    gr.update(choices=["全部科目"], value="全部科目"),
                    gr.update(value="", visible=False),
                    empty_parsed,
                    empty_preview,
                    "",
                    "",
                    "",
                    "",
                )
            with material_storage_scope(mat_dir):
                subjects = ["全部科目"] + MaterialService.get_all_subjects()
                rows, choices = _format_materials_table_data("全部科目")
            return (
                rows,
                gr.update(choices=choices, value=None),
                gr.update(choices=subjects, value="全部科目"),
                gr.update(value="", visible=False),
                empty_parsed,
                empty_preview,
                "",
                "",
                "",
                "",
            )

        if page_enter_token is not None:
            page_enter_token.change(
                fn=_on_materials_page_enter,
                inputs=[ident_state],
                outputs=[
                    materials_table_output,
                    target_material_dropdown,
                    subject_filter_dropdown,
                    material_action_status,
                    parsed_content_html,
                    file_preview_html,
                    edit_m_subject,
                    edit_m_teacher,
                    edit_m_chapter,
                    edit_m_week,
                ],
                queue=False,
            )

    return page_container
