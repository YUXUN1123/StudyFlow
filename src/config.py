# src/config.py
"""系統全域設定與導覽頁面設定"""

import os

APP_TITLE = "StudyFlow"
APP_SUBTITLE = "AI 個人化學習管理平台"

# 基礎專案路徑
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 考題上傳儲存路徑
EXAM_UPLOADS_DIR = os.path.join(BASE_DIR, "data", "uploads", "exams")

# 考題中繼資料儲存檔 (JSON 格式，便於日後遷移至 SQLite / Supabase)
EXAM_METADATA_FILE = os.path.join(BASE_DIR, "data", "uploads", "exams_metadata.json")

# 教材上傳實體檔案儲存路徑
MATERIAL_UPLOADS_DIR = os.path.join(BASE_DIR, "data", "uploads", "materials")

# 教材中繼資料儲存檔
MATERIAL_METADATA_FILE = os.path.join(BASE_DIR, "data", "uploads", "materials_metadata.json")

# 教材結構化解析內容儲存檔 (分離管理，避免中繼資料檔案膨脹)
MATERIAL_CONTENT_FILE = os.path.join(BASE_DIR, "data", "uploads", "materials_content.json")

# 考題與教材對應結果儲存檔
EXAM_MATERIAL_MAPPING_FILE = os.path.join(BASE_DIR, "data", "uploads", "exam_material_mappings.json")

# 導覽項目定義 (標籤, 圖示/簡稱)
NAVIGATION_PAGES = [
    "首頁",
    "我的課程",
    "教材管理",
    "教師考題分析",
    "AI 學習輔助",
    "個人化練習",
    "錯題管理",
    "讀書規劃",
    "行事曆",
    "個人設定",
]
