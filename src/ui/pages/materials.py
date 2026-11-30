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
import gradio as gr
from typing import List, Dict, Any, Tuple
from src.data.material_service import MaterialService
from src.config import MATERIAL_UPLOADS_DIR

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

def _render_parsed_content_html(content: Dict[str, Any], filename: str) -> str:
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

        page_blocks = []
        for p in pages:
            p_num = p.get("page", 1)
            p_text = p.get("text", "")
            p_chars = p.get("char_count", len(p_text))
            
            # 轉換文字換行為 HTML
            safe_text = p_text.replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")

            page_blocks.append(f"""
            <details style="margin-bottom: 10px; border: 1px solid #E2E8F0; border-radius: 8px; background: #FFFFFF; overflow: hidden;" {"open" if p_num == 1 else ""}>
                <summary style="padding: 10px 14px; background: #F8FAFC; cursor: pointer; font-size: 13px; font-weight: 700; color: #1E293B; display: flex; justify-content: space-between; align-items: center;">
                    <span>📄 第 {p_num} 頁</span>
                    <span style="font-size: 11px; color: #64748B; font-weight: 500;">字數：{p_chars} 字</span>
                </summary>
                <div style="padding: 12px 16px; font-size: 13px; color: #334155; line-height: 1.6; background: #FFFFFF; max-height: 350px; overflow-y: auto; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                    {safe_text or '<span style="color: #94A3B8;">(本頁無文字)</span>'}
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

def render_materials_page():
    """渲染 StudyFlow 教材管理頁面"""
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
                            placeholder="例如：皮世明、陳教授",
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
            initial_subjects = ["全部科目"] + MaterialService.get_all_subjects()
            initial_rows, initial_choices = _format_materials_table_data("全部科目")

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

            # 1. 讀取結構化文字解析內容
            content = MaterialService.get_material_content(material_id) or {}
            parsed_html = _render_parsed_content_html(content, filename)

            # 2. 準備原始檔案預覽 HTML
            if file_type == "PDF":
                pdf_url = f"/file={file_path.replace(os.sep, '/')}"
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
                docx_url = f"/file={file_path.replace(os.sep, '/')}"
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

        # 1. 上傳按鈕
        upload_submit_btn.click(
            fn=handle_upload_material,
            inputs=[upload_file_input, upload_subject_input, upload_teacher_input, upload_chapter_input, upload_week_input, subject_filter_dropdown],
            outputs=[
                upload_status_banner, upload_status_banner, materials_table_output, target_material_dropdown, subject_filter_dropdown,
                upload_file_input, upload_subject_input, upload_teacher_input, upload_chapter_input, upload_week_input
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
            fn=handle_filter_subject,
            inputs=[subject_filter_dropdown],
            outputs=[materials_table_output, target_material_dropdown]
        )

        # 重新整理按鈕
        refresh_list_btn.click(
            fn=handle_refresh,
            inputs=[subject_filter_dropdown],
            outputs=[materials_table_output, target_material_dropdown, subject_filter_dropdown]
        )

        # 3. 載入教材按鈕
        load_material_btn.click(
            fn=handle_load_material,
            inputs=[target_material_dropdown],
            outputs=[
                material_action_status, material_action_status, parsed_content_html, file_preview_html,
                edit_m_subject, edit_m_teacher, edit_m_chapter, edit_m_week
            ]
        )

        # 4. 儲存修改按鈕
        save_m_meta_btn.click(
            fn=handle_save_material_meta,
            inputs=[target_material_dropdown, edit_m_subject, edit_m_teacher, edit_m_chapter, edit_m_week, subject_filter_dropdown],
            outputs=[edit_m_status, edit_m_status, materials_table_output, target_material_dropdown, subject_filter_dropdown]
        )

        # 5. 刪除教材按鈕
        delete_material_btn.click(
            fn=handle_delete_material,
            inputs=[target_material_dropdown, subject_filter_dropdown],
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

    return page_container
