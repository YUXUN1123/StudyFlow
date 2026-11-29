# src/data/mock_data.py
"""
首頁各區塊所需的展示資料。
集中在此處，避免 UI 檔案被大段假資料佔據，未來轉移至 SQLite 或 Supabase 時也容易對照。
"""

MOCK_TODAY_TASKS = [
    {"id": 1, "course": "作業系統", "title": "複習虛擬記憶體分頁機制 (Paging)", "duration": "45 分鐘", "status": "進行中"},
    {"id": 2, "course": "演算法", "title": "動態規劃經典題 3 題實作", "duration": "60 分鐘", "status": "未開始"},
    {"id": 3, "course": "線性代數", "title": "特徵值與特徵向量定理推導", "duration": "30 分鐘", "status": "未開始"},
]

MOCK_UPCOMING_EXAMS = [
    {"course": "作業系統", "type": "第二次期中考", "days_left": 5, "date": "12/04 (三)", "location": "資工館 101"},
    {"course": "演算法", "type": "期末考", "days_left": 14, "date": "12/13 (五)", "location": "工四館 204"},
    {"course": "線性代數", "type": "隨堂測驗", "days_left": 2, "date": "12/01 (日)", "location": "線上系統"},
]

MOCK_COURSES = [
    {"id": "CS301", "name": "作業系統", "teacher": "陳教授", "materials_count": 8, "exam_analyzed": True, "progress": 68},
    {"id": "CS202", "name": "演算法分析與設計", "teacher": "林教授", "materials_count": 12, "exam_analyzed": True, "progress": 55},
    {"id": "MATH201", "name": "線性代數", "teacher": "黃教授", "materials_count": 6, "exam_analyzed": False, "progress": 82},
    {"id": "CS405", "name": "計算機網路", "teacher": "張教授", "materials_count": 4, "exam_analyzed": False, "progress": 30},
]

MOCK_EXAM_ANALYSIS = {
    "course": "作業系統",
    "teacher": "陳教授",
    "sample_source": "111~113 學年度共 5 份考古題 + 4 次平時測驗",
    "focus_summary": "特別偏好概念比較題與追蹤演算法步驟。名詞解釋佔分約 20%，計算題約 40%。",
    "top_concepts": [
        {"name": "Page Replacement (LRU / FIFO / Optimal)", "freq": "高頻（每份必考）", "rate": "95%"},
        {"name": "Process Synchronization & Semaphore", "freq": "高頻", "rate": "88%"},
        {"name": "CPU Scheduling (SJF, RR 甘特圖計算)", "freq": "中高頻", "rate": "75%"},
    ],
    "suggested_action": "建議針對『分頁置換計算題』進行弱點加強，過去兩年平均失分率達 35%。"
}

MOCK_LEARNING_PROGRESS = {
    "weekly_goal_hours": 18,
    "completed_hours": 12.5,
    "completion_rate": 70,
    "streak_days": 6,
    "total_questions_practiced": 142,
    "accuracy_rate": 78
}

MOCK_RECENT_MISTAKES = [
    {"id": "M01", "course": "作業系統", "topic": "LRU 缺頁次數計算", "mistake_reason": "忘記第 1 次載入不計為命中", "date": "昨天"},
    {"id": "M02", "course": "演算法", "topic": "0/1 背包問題空間壓縮", "mistake_reason": "迴圈方向寫反導致重複放入", "date": "前天"},
    {"id": "M03", "course": "線性代數", "topic": "矩陣對角化正交基底", "mistake_reason": "Gram-Schmidt 正交化步驟計算粗心", "date": "3 天前"},
]
