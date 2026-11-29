# src/ui/pages/exams.py
"""
教師考題分析 - 「考題上傳、管理與雙模式檢視」介面模組。

功能包含：
1. 批量上傳 PDF / DOCX 考題
2. 設定科目、授課教師、考試年份、考試類型
3. 顯示目前已儲存的考題清單表格 (檔名、科目、教師、年份、類型、大小、上傳時間)
4. 選取指定考題進行讀取與雙模式檢視：
   - 模式一【文字辨識模式】：顯示 PyMuPDF / python-docx 提取之結構化文字，供使用者閱讀、檢查及後續 AI 分析
   - 模式二【原始考卷預覽】：PDF 使用原生 PDF Viewer 嵌入呈現（保留原排版、表格、公式與選項，支援翻頁、縮放與跳頁）
   - 提供 Radio 單選模式切換按鈕，使用者可隨時切換，不重新解析、共用同份選取考題
5. 選取指定考題進行實體檔案與資料庫刪除
6. 清晰的成功與失敗提示訊息
"""
import os
from urllib.parse import quote
import gradio as gr
from typing import List, Tuple
from src.data.exam_service import ExamService
from src.data.parser_service import DocumentParserService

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

def render_exams_page():
    """渲染教師考題分析中的『考題上傳、管理與解析』頁面"""
    with gr.Column(visible=False) as page_container:
        # 頁面標題說明
        gr.HTML("""
        <div class="sf-card" style="margin-bottom: 16px;">
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 6px;">
                <span class="sf-badge badge-primary" style="font-size: 13px;">核心功能</span>
                <h2 style="font-size: 20px; font-weight: 700; margin: 0; color: #0F172A;">教師考題分析 - 考題管理與檢視</h2>
            </div>
            <p style="margin: 0; font-size: 13px; color: #64748B;">
                上傳您修習課程的歷年考古題 (支援 <b>PDF</b> 與 <b>DOCX</b> 格式)。提供<b>「文字辨識模式」</b>（供檢視純文字、公式標註與後續 AI 分析）與<b>「原始考卷預覽」</b>（保留排版、表格與圖表，支援縮放與翻頁）兩種可隨時切換的檢視模式。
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

            initial_rows, initial_choices = _format_exam_table_data()

            table_output = gr.Dataframe(
                headers=["檔案名稱", "科目", "授課教師", "年份", "類型", "檔案大小", "上傳時間"],
                datatype=["str", "str", "str", "str", "str", "str", "str"],
                value=initial_rows,
                interactive=False,
                wrap=True
            )

        # 3. 考題檢視與管理操作區塊 (核心：單選模式切換器)
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">🔍 考題檢視與管理</h3>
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
                delete_btn = gr.Button("🗑️ 刪除此考題", variant="stop", scale=1)

            # 檢視模式切換選項
            with gr.Row():
                view_mode_selector = gr.Radio(
                    choices=["文字辨識模式", "原始考卷預覽"],
                    value="文字辨識模式",
                    label="切換檢視模式",
                    interactive=True
                )
            
            # 解析狀態與中繼資訊橫幅
            parse_status_banner = gr.HTML(visible=False)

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

        # ----------------- 事件處理邏輯 -----------------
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
            """讀取選定考題，同時準備好純文字結果與原始版面預覽 HTML"""
            if not record_id:
                banner = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ⚠️ 請先從下拉選單中選擇要讀取的考題檔案！
                </div>"""
                empty_html = """
                <div style="padding: 40px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                    <div style="font-size: 14px;">請先選擇一份考題並點擊載入。</div>
                </div>
                """
                return banner, gr.update(visible=True), empty_html, ""

            records = ExamService.get_all_exams()
            target = next((r for r in records if r["id"] == record_id), None)

            if not target:
                banner = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 找不到該考題記錄，可能已被刪除！
                </div>"""
                return banner, gr.update(visible=True), "", ""

            file_path = target.get("file_path", "")
            filename = target.get("filename", "")
            subject = target.get("subject", "")
            year = target.get("year", "未註明")
            exam_type = target.get("exam_type", "")
            teacher = target.get("teacher", "未指定")
            ext = os.path.splitext(filename)[1].lower()

            # 呼叫解析服務獲取純文字
            result = DocumentParserService.parse_exam_file(file_path)

            # 構建原始考卷預覽 HTML
            if ext == ".pdf":
                # 將反斜線轉為正斜線，並做 URL 編碼避免檔名中文或空格導致瀏覽器 404
                norm_path = os.path.abspath(file_path).replace("\\", "/")
                encoded_path = quote(norm_path, safe="/:")
                # Gradio 6.x 中，靜態檔案端點為 /gradio_api/file=
                pdf_preview_content = f"""
                <div style="width: 100%; border-radius: 8px; overflow: hidden; border: 1px solid #CBD5E1; background: #525659;">
                    <div style="padding: 8px 14px; background: #1E293B; color: #F8FAFC; font-size: 13px; display: flex; justify-content: space-between; align-items: center;">
                        <span>📑 <b>原始考卷文件：</b> {filename}</span>
                        <span style="font-size: 12px; color: #94A3B8;">支援原生翻頁、縮放與跳頁</span>
                    </div>
                    <iframe 
                        src="/gradio_api/file={encoded_path}#view=FitH" 
                        width="100%" 
                        height="650px" 
                        style="border: none; display: block;"
                    >
                        <p>您的瀏覽器不支援直接嵌入 PDF，請切換至「文字辨識模式」檢視內容。</p>
                    </iframe>
                </div>
                """
            else:
                # DOCX 提示
                pdf_preview_content = f"""
                <div style="padding: 50px 20px; text-align: center; background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; color: #64748B;">
                    <div style="font-size: 36px; margin-bottom: 8px;">📝</div>
                    <div style="font-size: 16px; font-weight: 700; color: #1E293B;">目前檔案格式為 DOCX ({filename})</div>
                    <div style="font-size: 13px; color: #64748B; margin-top: 6px; max-width: 520px; margin-left: auto; margin-right: auto; line-height: 1.6;">
                        DOCX 格式目前不提供原始版面預覽。請直接切換至<b>「文字辨識模式」</b>，即可完整閱讀與檢查自段落與表格中擷取之題目文字！
                    </div>
                </div>
                """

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
                        📚 <b>科目：</b> {subject} &nbsp;|&nbsp; 
                        👨‍🏫 <b>教師：</b> {teacher} &nbsp;|&nbsp; 
                        📅 <b>年份：</b> {year} 年 &nbsp;|&nbsp; 
                        🏷️ <b>類型：</b> {exam_type}
                    </div>
                    <div style="color: #6B7280; font-size: 12px; margin-top: 4px;">
                        📊 統計資訊：已提取 <b>{char_count}</b> 個字元（{extra_info}）。您可以自由切換下方的「文字辨識模式」或「原始考卷預覽」。
                    </div>
                </div>"""
                return banner, gr.update(visible=True), pdf_preview_content, result["text"]
            else:
                error_msg = result.get("error", "未知讀取錯誤")
                banner = f"""<div style="padding: 12px 16px; background: #FEF2F2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">
                        ⚠️ 考題讀取警示
                    </div>
                    <div style="color: #374151; font-size: 13px; margin-bottom: 4px;">
                        📄 <b>檔案名稱：</b> {filename} &nbsp;|&nbsp; 
                        📚 <b>科目：</b> {subject} &nbsp;|&nbsp; 
                        📅 <b>年份：</b> {year} 年
                    </div>
                    <div style="font-size: 12px; color: #B91C1C;">
                        ⚠️ <b>說明：</b> {error_msg}
                    </div>
                </div>"""
                return banner, gr.update(visible=True), pdf_preview_content, result.get("text", "")

        def handle_switch_mode(selected_mode):
            """
            即時切換文字辨識模式與原始預覽模式容器的 visible 屬性
            不需重新載入檔案，共用現有資料
            """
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
                return banner, gr.update(visible=True), rows, gr.update(choices=choices, value=None), gr.update(value=""), ""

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

            return banner, gr.update(visible=True), rows, gr.update(choices=choices, value=None), empty_html, ""

        def handle_clear():
            """清空表單與提示"""
            return None, "", "", "", gr.update(visible=False)

        # 綁定上傳按鈕
        upload_btn.click(
            fn=handle_upload,
            inputs=[file_input, subject_input, teacher_input, year_input, exam_type_input],
            outputs=[status_output, status_output, table_output, target_dropdown, file_input, subject_input, teacher_input, year_input]
        )

        # 綁定載入考題內容按鈕 (輸出至 狀態橫幅、PDF 原生檢視器、純文字框)
        read_btn.click(
            fn=handle_read_content,
            inputs=[target_dropdown],
            outputs=[parse_status_banner, parse_status_banner, pdf_viewer_html, exam_text_display]
        )

        # 綁定檢視模式切換器 (切換兩個容器的 visible 屬性)
        view_mode_selector.change(
            fn=handle_switch_mode,
            inputs=[view_mode_selector],
            outputs=[text_mode_container, original_mode_container]
        )

        # 綁定刪除按鈕
        delete_btn.click(
            fn=handle_delete,
            inputs=[target_dropdown],
            outputs=[parse_status_banner, parse_status_banner, table_output, target_dropdown, pdf_viewer_html, exam_text_display]
        )

        # 綁定清空按鈕
        clear_btn.click(
            fn=handle_clear,
            inputs=[],
            outputs=[file_input, subject_input, teacher_input, year_input, status_output]
        )

    return page_container
