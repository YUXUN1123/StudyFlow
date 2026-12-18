---
title: StudyFlow
emoji: 📚
colorFrom: blue
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
---

# StudyFlow - AI 個人化學習管理平台

StudyFlow 是一個以「**教師考題分析**」為核心的 AI 個人化學習管理平台。

## 專案核心理念
使用者可以上傳自己的教材、老師歷年考題及平時測驗，透過 AI 分析教師的出題方向、常考觀念及題型，再結合個人學習狀況，提供個人化練習、錯題管理及讀書規劃。

---

## 專案架構說明

```text
StudyFlow/
├── .gitignore              # Git 忽略清單（排除 venv、快取、環境變數等）
├── requirements.txt        # 專案套件依賴清單
├── README.md               # 專案說明與啟動指南
├── app.py                  # 應用程式進入點（介面整合與頁面路由）
│
└── src/                    # 原始碼目錄
    ├── __init__.py
    ├── config.py           # 系統配置與導覽頁面清單
    │
    ├── data/               # 資料處理與服務層（未來可平滑切換至 SQLite / Supabase）
    │   ├── __init__.py
    │   ├── mock_data.py    # 集中管理的示範資料
    │   └── service.py      # 資料服務抽象介面 (DataService)
    │
    └── ui/                 # 視覺與介面層
        ├── __init__.py
        ├── styles.py       # 自訂 CSS 現代質感與響應式樣式
        ├── components/     # 共用 UI 元件（如 sidebar 導覽列）
        │   ├── __init__.py
        │   └── sidebar.py
        └── pages/          # 各子頁面（首頁儀表板、各功能佔位模組）
            ├── __init__.py
            ├── home.py
            └── placeholder.py
```

---

## 快速啟動方式

### 1. 啟用虛擬環境 (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. 安裝套件（若尚未安裝）

```powershell
pip install -r requirements.txt
```

### 3. 啟動網站

```powershell
python app.py
```

### 4. 開啟瀏覽器檢視

打開瀏覽器前往：`http://127.0.0.1:7860` 即可看到 StudyFlow 學習管理平台介面。
