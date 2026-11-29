# src/ui/pages/exams.py
"""
教師考題分析 - 「考題上傳與管理」介面模組。

功能包含：
1. 批量上傳 PDF / DOCX 考題
2. 設定科目、授課教師、考試年份、考試類型
3. 顯示目前已儲存的考題清單表格 (檔名、科目、教師、年份、類型、大小、上傳時間)
4. 選取指定考題進行實體檔案與資料庫刪除
5. 清晰的成功與失敗提示訊息
"""
import gradio as gr
from typing import List, Tuple
from src.data.exam_service import ExamService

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
    """渲染教師考題分析中的『考題上傳與管理』頁面"""
    with gr.Column(visible=False) as page_container:
        # 頁面標題說明
        gr.HTML("""
        <div class="sf-card" style="margin-bottom: 16px;">
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 6px;">
                <span class="sf-badge badge-primary" style="font-size: 13px;">核心功能</span>
                <h2 style="font-size: 20px; font-weight: 700; margin: 0; color: #0F172A;">教師考題分析 - 考題上傳與管理</h2>
            </div>
            <p style="margin: 0; font-size: 13px; color: #64748B;">
                上傳您修習課程的歷年考古題、期中考、期末考及平時測驗 (支援 <b>PDF</b> 與 <b>DOCX</b> 格式)。檔案將妥善儲存於本機資料夾，作為後續教師命題偏好分析的訓練依據。
            </p>
        </div>
        """)

        # 上傳區塊卡片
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

        # 已儲存考題列表卡片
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

            # 刪除考題區塊
            gr.HTML("<div style='height: 10px;'></div>")
            with gr.Row():
                delete_dropdown = gr.Dropdown(
                    label="選擇欲刪除的考題檔案",
                    choices=initial_choices,
                    interactive=True,
                    scale=4
                )
                delete_btn = gr.Button("刪除選取考題", variant="stop", scale=1)
            
            delete_status_output = gr.HTML(visible=False)

        # ----------------- 事件處理邏輯 -----------------
        def handle_upload(files, subject, teacher, year, exam_type):
            """處理上傳並更新列表"""
            if not files:
                msg = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ⚠️ 請選擇至少一個考題檔案 (PDF / DOCX)！
                </div>"""
                rows, choices = _format_exam_table_data()
                return msg, gr.update(visible=True), rows, gr.update(choices=choices, value=None), files, subject, teacher, year

            if not subject or not subject.strip():
                msg = """<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ⚠️ 科目名稱為必填項目，請填寫後再上傳！
                </div>"""
                rows, choices = _format_exam_table_data()
                return msg, gr.update(visible=True), rows, gr.update(choices=choices, value=None), files, subject, teacher, year

            # 執行儲存
            res = ExamService.save_uploaded_exams(
                file_paths=files,
                subject=subject,
                teacher=teacher,
                year=year,
                exam_type=exam_type
            )

            if res["success"]:
                msg = f"""<div style="padding: 10px 14px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ✅ {res['message']} (檔案已成功儲存至 data/uploads/exams/)
                </div>"""
                # 上傳成功清空檔案輸入與表單
                rows, choices = _format_exam_table_data()
                return msg, gr.update(visible=True), rows, gr.update(choices=choices, value=None), None, "", "", ""
            else:
                msg = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ❌ 上傳失敗：{res['message']}
                </div>"""
                rows, choices = _format_exam_table_data()
                return msg, gr.update(visible=True), rows, gr.update(choices=choices, value=None), files, subject, teacher, year

        def handle_delete(record_id):
            """處理刪除記錄"""
            if not record_id:
                msg = """<div style="padding: 10px 14px; background: #FEF3C7; border: 1px solid #FCD34D; color: #92400E; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ⚠️ 請先從下拉選單中選擇要刪除的考題！
                </div>"""
                rows, choices = _format_exam_table_data()
                return msg, gr.update(visible=True), rows, gr.update(choices=choices, value=None)

            res = ExamService.delete_exam_by_id(record_id)
            if res["success"]:
                msg = f"""<div style="padding: 10px 14px; background: #DCFCE7; border: 1px solid #86EFAC; color: #166534; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    🗑️ {res['message']}
                </div>"""
            else:
                msg = f"""<div style="padding: 10px 14px; background: #FEE2E2; border: 1px solid #FCA5A5; color: #991B1B; border-radius: 8px; font-size: 13px; margin-top: 10px;">
                    ❌ 刪除失敗：{res['message']}
                </div>"""

            rows, choices = _format_exam_table_data()
            return msg, gr.update(visible=True), rows, gr.update(choices=choices, value=None)

        def handle_clear():
            """清空表單與提示"""
            return None, "", "", "", gr.update(visible=False), gr.update(visible=False)

        # 綁定上傳按鈕
        upload_btn.click(
            fn=handle_upload,
            inputs=[file_input, subject_input, teacher_input, year_input, exam_type_input],
            outputs=[status_output, status_output, table_output, delete_dropdown, file_input, subject_input, teacher_input, year_input]
        )

        # 綁定刪除按鈕
        delete_btn.click(
            fn=handle_delete,
            inputs=[delete_dropdown],
            outputs=[delete_status_output, delete_status_output, table_output, delete_dropdown]
        )

        # 綁定清空按鈕
        clear_btn.click(
            fn=handle_clear,
            inputs=[],
            outputs=[file_input, subject_input, teacher_input, year_input, status_output, delete_status_output]
        )

    return page_container
