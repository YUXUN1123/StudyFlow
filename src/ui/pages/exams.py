# src/ui/pages/exams.py
"""
教師考題分析 - 「考題上傳與管理」介面模組。

功能包含：
1. 批量上傳 PDF / DOCX 考題
2. 設定科目、授課教師、考試年份、考試類型
3. 顯示目前已儲存的考題清單表格 (檔名、科目、教師、年份、類型、大小、上傳時間)
4. 選取指定考題進行「考題內容讀取與文字預覽」(支援 PyMuPDF 與 python-docx)
5. 顯示檔案名稱、科目、年份、讀取狀態與結構化文字
6. 選取指定考題進行實體檔案與資料庫刪除
7. 清晰的成功與失敗提示訊息
"""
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
                <h2 style="font-size: 20px; font-weight: 700; margin: 0; color: #0F172A;">教師考題分析 - 考題上傳與內容讀取</h2>
            </div>
            <p style="margin: 0; font-size: 13px; color: #64748B;">
                上傳您修習課程的歷年考古題 (支援 <b>PDF</b> 與 <b>DOCX</b> 格式)。您可以隨時點選已儲存的考題並「讀取考題內容」，確認系統是否精準擷取考題文字與題型結構。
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
                            placeholder="例如：作業系統、演算法、線性代數",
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

        # 3. 考題內容讀取與管理操作區塊 (核心新增)
        with gr.Group(elem_classes=["sf-card"]):
            gr.HTML("""
            <div class="sf-card-header" style="margin-bottom: 12px;">
                <h3 class="sf-card-title">🔍 考題操作：內容讀取與檔案管理</h3>
                <span style="font-size: 12px; color: #3B82F6;">選擇下方考題進行文字解析或刪除</span>
            </div>
            """)

            with gr.Row():
                target_dropdown = gr.Dropdown(
                    label="選擇目標考題",
                    choices=initial_choices,
                    interactive=True,
                    scale=4
                )
                read_btn = gr.Button("📖 讀取考題內容", variant="primary", scale=2)
                delete_btn = gr.Button("🗑️ 刪除此考題", variant="stop", scale=1)
            
            # 解析狀態與中繼資訊橫幅
            parse_status_banner = gr.HTML(visible=False)

            # 考題內容展示區 (以大文字框呈現，支援滾動與複製)
            exam_text_display = gr.Textbox(
                label="考題文字內容預覽",
                lines=14,
                placeholder="選取上方考題後點擊「讀取考題內容」，此處將展示程式萃取的題目純文字...",
                interactive=False,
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
            """讀取選定考題的純文字內容並回傳中繼狀態"""
            if not record_id:
                banner = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ⚠️ 請先從下拉選單中選擇要讀取的考題檔案！
                </div>"""
                return banner, gr.update(visible=True), ""

            records = ExamService.get_all_exams()
            target = next((r for r in records if r["id"] == record_id), None)

            if not target:
                banner = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 找不到該考題記錄，可能已被刪除！
                </div>"""
                return banner, gr.update(visible=True), ""

            file_path = target.get("file_path", "")
            filename = target.get("filename", "")
            subject = target.get("subject", "")
            year = target.get("year", "未註明")
            exam_type = target.get("exam_type", "")
            teacher = target.get("teacher", "未指定")

            # 呼叫解析服務
            result = DocumentParserService.parse_exam_file(file_path)

            if result["success"]:
                file_type = result.get("file_type", "")
                char_count = result.get("char_count", 0)
                extra_info = f"共 {result.get('page_count')} 頁" if "page_count" in result else f"共 {result.get('paragraph_count')} 個段落/資料列"

                banner = f"""<div style="padding: 12px 16px; background: #F0FDF4; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">
                        ✅ 考題讀取成功 (狀態：正常辨識 • {file_type} 解析引擎)
                    </div>
                    <div style="color: #374151; font-size: 13px;">
                        📄 <b>檔案名稱：</b> {filename} &nbsp;|&nbsp; 
                        📚 <b>科目：</b> {subject} &nbsp;|&nbsp; 
                        👨‍🏫 <b>教師：</b> {teacher} &nbsp;|&nbsp; 
                        📅 <b>年份：</b> {year} 年 &nbsp;|&nbsp; 
                        🏷️ <b>類型：</b> {exam_type}
                    </div>
                    <div style="color: #6B7280; font-size: 12px; margin-top: 4px;">
                        📊 統計資訊：辨識出 <b>{char_count}</b> 個字元（{extra_info}）
                    </div>
                </div>"""
                return banner, gr.update(visible=True), result["text"]
            else:
                error_msg = result.get("error", "未知讀取錯誤")
                banner = f"""<div style="padding: 12px 16px; background: #FEF2F2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">
                        ❌ 考題讀取失敗 (狀態：無法提取文字)
                    </div>
                    <div style="color: #374151; font-size: 13px; margin-bottom: 4px;">
                        📄 <b>檔案名稱：</b> {filename} &nbsp;|&nbsp; 
                        📚 <b>科目：</b> {subject} &nbsp;|&nbsp; 
                        📅 <b>年份：</b> {year} 年
                    </div>
                    <div style="font-size: 12px; color: #B91C1C;">
                        ⚠️ <b>原因：</b> {error_msg}
                    </div>
                </div>"""
                return banner, gr.update(visible=True), result.get("text", "")

        def handle_delete(record_id):
            """處理刪除記錄並清空讀取內容"""
            if not record_id:
                banner = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ⚠️ 請先從下拉選單中選擇要刪除的考題！
                </div>"""
                rows, choices = _format_exam_table_data()
                return banner, gr.update(visible=True), rows, gr.update(choices=choices, value=None), gr.update(value="")

            res = ExamService.delete_exam_by_id(record_id)
            rows, choices = _format_exam_table_data()

            if res["success"]:
                banner = f"""<div style="padding: 10px 14px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    🗑️ {res['message']}
                </div>"""
            else:
                banner = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-bottom: 12px;">
                    ❌ 刪除失敗：{res['message']}
                </div>"""

            return banner, gr.update(visible=True), rows, gr.update(choices=choices, value=None), ""

        def handle_clear():
            """清空表單與提示"""
            return None, "", "", "", gr.update(visible=False)

        # 綁定上傳按鈕
        upload_btn.click(
            fn=handle_upload,
            inputs=[file_input, subject_input, teacher_input, year_input, exam_type_input],
            outputs=[status_output, status_output, table_output, target_dropdown, file_input, subject_input, teacher_input, year_input]
        )

        # 綁定讀取考題內容按鈕
        read_btn.click(
            fn=handle_read_content,
            inputs=[target_dropdown],
            outputs=[parse_status_banner, parse_status_banner, exam_text_display]
        )

        # 綁定刪除按鈕
        delete_btn.click(
            fn=handle_delete,
            inputs=[target_dropdown],
            outputs=[parse_status_banner, parse_status_banner, table_output, target_dropdown, exam_text_display]
        )

        # 綁定清空按鈕
        clear_btn.click(
            fn=handle_clear,
            inputs=[],
            outputs=[file_input, subject_input, teacher_input, year_input, status_output]
        )

    return page_container
