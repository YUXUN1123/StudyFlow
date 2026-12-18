# src/config.py
"""系統全域設定與導覽頁面設定"""

import os

APP_TITLE = "StudyFlow"
APP_SUBTITLE = "AI 個人化學習管理平台"

# 基礎專案路徑
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_local_env(env_path: str = None) -> dict:
    """使用 Python 標準庫載入專案根目錄 .env（不覆蓋已存在之系統環境變數，絕不輸出金鑰內容）。

    回傳僅含安全中繼資訊：{"loaded": bool, "path": str, "keys_applied": int}
    """
    target = env_path if env_path is not None else os.path.join(BASE_DIR, ".env")
    if not target or not os.path.isfile(target):
        return {"loaded": False, "path": target, "keys_applied": 0}

    applied = 0
    try:
        with open(target, "r", encoding="utf-8-sig") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if not key or not key.replace("_", "").isalnum() or key[0].isdigit():
                    continue
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                # 跳過空值範本列（避免直接複製 .env.example 後空鍵汙染 os.environ），且嚴格不覆蓋既有系統環境變數
                if not val:
                    continue
                if key not in os.environ:
                    os.environ[key] = val
                    applied += 1
    except OSError:
        return {"loaded": False, "path": target, "keys_applied": 0}
    return {"loaded": True, "path": target, "keys_applied": applied}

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

# AI 學習助教對話管理本機儲存目錄 (主檔位於 threads/，查詢索引為 index.json)
CONVERSATION_STORAGE_DIR = os.path.join(BASE_DIR, "data", "local", "conversations")

# 學習資料夾（Learning Workspace）本機儲存目錄 (主檔位於 items/，查詢索引為 index.json)
WORKSPACE_STORAGE_DIR = os.path.join(BASE_DIR, "data", "local", "workspaces")

# 教師命題風格分析本機儲存目錄 (主檔位於 profiles/，查詢索引為 index.json)
TEACHER_STYLES_DIR = os.path.join(BASE_DIR, "data", "local", "teacher_styles")

# AI 自主生成個人化練習題組本機儲存目錄 (主檔位於 sets/，查詢索引為 index.json；與原始考古題庫完全分離)
AI_PRACTICE_DIR = os.path.join(BASE_DIR, "data", "local", "ai_practice")

# 個人化練習與錯題管理本機儲存檔 (Sprint 1: 採原子寫入與壞檔隔離備份)
QUESTION_ANSWERS_FILE = os.path.join(BASE_DIR, "data", "local", "question_answers.json")
WRONG_QUESTIONS_FILE = os.path.join(BASE_DIR, "data", "local", "wrong_questions.json")
PRACTICE_RECORDS_FILE = os.path.join(BASE_DIR, "data", "local", "practice_records.json")

# 個人化讀書規劃與行事曆本機儲存目錄 (主檔位於 plans/，查詢索引為 index.json)
STUDY_PLANS_DIR = os.path.join(BASE_DIR, "data", "local", "study_plans")

# 彈性科目分類系統本機儲存目錄 (科目主檔位於 subjects/、AI 建議位於 suggestions/，查詢索引為 index.json)
TAXONOMY_STORAGE_DIR = os.path.join(BASE_DIR, "data", "local", "taxonomy")

# AI 學習助教教材重點筆記本機儲存目錄 (筆記主檔位於 notes/，查詢索引為 index.json)
STUDY_NOTES_DIR = os.path.join(BASE_DIR, "data", "local", "study_notes")

# AI 學習助教個人化章節複習本機儲存目錄 (複習主檔位於 reviews/，查詢索引為 index.json)
CHAPTER_REVIEWS_DIR = os.path.join(BASE_DIR, "data", "local", "chapter_reviews")

# 共用 AI 深度教材理解核心（MaterialKnowledgePack）本機快取儲存目錄 (主檔位於 packs/，查詢索引為 index.json)
KNOWLEDGE_PACKS_DIR = os.path.join(BASE_DIR, "data", "local", "knowledge_packs")

# 學習文件與 PDF 匯出暫存目錄
EXPORT_TEMP_DIR = os.path.join(BASE_DIR, "data", "local", "exports")

# 使用者帳號與 Google OIDC 身分儲存目錄
USERS_STORAGE_DIR = os.path.join(BASE_DIR, "data", "local", "users")


def get_google_oauth_config() -> dict:
    """從環境變數安全讀取 Google OIDC 與 Session 設定（絕不寫死任何 Secret）。"""
    env_mode = str(os.environ.get("STUDYFLOW_ENV") or "development").strip().lower()
    return {
        "env": env_mode,
        "is_production": env_mode in ("prod", "production"),
        "client_id": str(os.environ.get("GOOGLE_CLIENT_ID") or "").strip(),
        "client_secret": str(os.environ.get("GOOGLE_CLIENT_SECRET") or "").strip(),
        "redirect_uri": str(os.environ.get("GOOGLE_REDIRECT_URI") or "http://127.0.0.1:7860/auth/google/callback").strip(),
        "session_secret": str(
            os.environ.get("STUDYFLOW_SESSION_SECRET")
            or os.environ.get("SESSION_SECRET")
            or ""
        ).strip(),
    }


# Web Push VAPID 環境變數預設讀取（模組載入時僅供常數參考；執行期請一律呼叫 get_vapid_config()）
VAPID_PUBLIC_KEY = str(os.environ.get("VAPID_PUBLIC_KEY") or "").strip()
VAPID_PRIVATE_KEY = str(os.environ.get("VAPID_PRIVATE_KEY") or "").strip()
VAPID_SUBJECT = str(os.environ.get("VAPID_SUBJECT") or "").strip()


def get_vapid_config() -> dict:
    """從環境變數即時讀取 Web Push VAPID 設定（私鑰絕不輸出至前端、一般日誌或 API 回應）。"""
    pub = str(os.environ.get("VAPID_PUBLIC_KEY") or "").strip()
    priv = str(os.environ.get("VAPID_PRIVATE_KEY") or "").strip()
    subj = str(os.environ.get("VAPID_SUBJECT") or "").strip()
    return {
        "public_key": pub,
        "private_key": priv,
        "subject": subj,
        "configured": bool(pub and priv and subj),
    }

# 導覽項目定義 (標籤, 圖示/簡稱)
NAVIGATION_PAGES = [
    "首頁",
    "我的課程",
    "教材管理",
    "教師考題分析",
    "AI 學習助教",
    "個人化練習",
    "錯題管理",
    "學習診斷",
    "讀書規劃",
    "行事曆",
    "個人設定",
]
