# StudyFlow — 全產品功能盤點與完整建構藍圖

> **盤點日期**：2026-12-13  
> **盤點性質**：嚴格唯讀程式碼、資料結構、UI、服務層與測試內容盤點（未修改任何既有程式碼、未觸碰 `data/`、未呼叫真實雲端 API）  
> **目前自動化測試基線**：21 個測試檔、**401 / 401** 項單元與整合測試通過（全為本機 Mock 與暫存環境驗證）

---

## 一、目前 StudyFlow 的整體架構

StudyFlow 目前是一個以 **Python + Gradio（>=5.0）+ 本機 JSON 檔案儲存** 建構的單體本機原型平台，主要依賴僅 3 個外部套件（`gradio`、`PyMuPDF`、`python-docx`，詳見 `requirements.txt`）。

### 1.1 系統分層概觀

| 系統層級 | 主要路徑與核心檔案 | 現況摘要 |
|---|---|---|
| **應用入口與佈局** | `app.py`、`src/config.py`、`src/ui/styles.py`、`src/ui/components/sidebar.py` | 單一 `gr.Blocks` 透過左側 `nav_radio` 切換 10 個頁面的 `visible` 屬性；已實作 5 個實質功能頁 + 1 個假資料首頁 + 4 個佔位頁。 |
| **前端 UI 層** | `src/ui/pages/`：`home.py`、`materials.py`、`exams.py`、`ai_assistant.py`、`practice.py`、`mistakes.py`、`placeholder.py` | 採亮色 Professional Academic 風格；`ai_assistant.py`、`practice.py`、`mistakes.py` 已拆出 Controller 類別便於測試；`materials.py`、`exams.py` 仍為函式內閉包事件處理。 |
| **AI 閘道與共用基礎層** | `src/data/llm_client.py`、`src/data/material_scope_resolver.py` | 全部 5 大 AI 服務已統一收斂至 `LLMClient`（Gemini / OpenAI / Anthropic），支援 Platform AI 與 Personal AI 隔離、安全模型驗證與錯誤遮罩；`MaterialScopeResolver` 為全域科目與 Workspace 白名單單一真相來源。 |
| **核心領域服務層** | `material_service.py`、`parser_service.py`、`exam_service.py`、`question_service.py`、`analysis_service.py`、`ai_analysis_service.py`、`mapping_service.py`、`qa_service.py`、`conversation_service.py`、`workspace_service.py`、`teacher_style_service.py`、`ai_question_generator_service.py`、`ai_grading_service.py`、`practice_service.py`、`wrong_question_service.py` | 後端服務成熟度遠高於前端 UI。多項高階領域服務（如 `WorkspaceService`、`TeacherStyleService`、對話分類修正與 `web` 來源欄位）已在後端完成或預留，但前端尚未全面打通。 |
| **持久化儲存層** | `data/uploads/*`（舊版直接 JSON 讀寫）、`data/local/*`（新版 Repository 原子寫入＋壞檔備份＋索引自動修復） | **新舊兩代儲存架構並存**：對話、Workspace、教師風格、AI 題組、錯題與練習紀錄皆採原子寫入與壞檔隔離；教材、考卷、題目與舊版考題快取仍採直接 `open(..., "w")` 寫入，無資料庫與多使用者分區。 |
| **假資料層（遺留）** | `src/data/service.py`、`src/data/mock_data.py` | 僅被 `src/ui/pages/home.py` 呼叫，導致首頁儀表板完全是靜態寫死假資料，未連接任何真實服務。 |

### 1.2 目前 10 個導覽頁面實際狀態

| 導覽頁面（`src/config.py`） | 對應檔案 | 狀態分類 | 真實狀況 |
|---|---|---|---|
| 首頁 | `src/ui/pages/home.py` | **僅有 UI** | 100% 讀取 `DataService` 靜態假資料，未串接真實教材、考卷、錯題或練習數據；卡片上「查看完整報告 →」「管理全部 →」皆為純文字無法點擊。 |
| 我的課程 | `src/ui/pages/placeholder.py` | **尚未實作** | 佔位頁；系統中甚至沒有 `Course` 資料實體，僅靠各檔案自由輸入 `subject` 字串關聯。 |
| 教材管理 | `src/ui/pages/materials.py` | **已完成** | 可上傳、解析（PDF/DOCX）、預覽、修改中繼資料、依科目篩選、刪除教材。 |
| 教師考題分析 | `src/ui/pages/exams.py` | **部分完成** | 上傳、切割、基礎統計、單/多卷 AI 考點分析、教材頁面對應皆可操作，但與「個人化練習用的 `TeacherStyleService`」未打通，且舊規則含特定考卷寫死邏輯。 |
| AI 學習助教 | `src/ui/pages/ai_assistant.py` | **部分完成** | 多輪對話、三種教學模式、教材檢索頁碼引用、歷史管理、右側導覽與 Platform/Personal AI 完備；但**無網路搜尋、無 AI 自動分類＋使用者修正閉環、無自訂分類層級、無 Workspace 切換 UI**。 |
| 個人化練習 | `src/ui/pages/practice.py` | **部分完成** | AI 自主出題、自動批改、`needs_review` 零污染、原始考古題練習、錯題跨頁重練皆可用；但**無 PDF 練習卷匯出／平板作答流程、無 UI 觸發教師風格建立、無真實雲端實測**。 |
| 錯題管理 | `src/ui/pages/mistakes.py` | **部分完成** | 錯題清單、來源/範圍/科目/狀態篩選、詳情檢視、狀態與筆記編輯、跨頁重練、待複核單筆重批皆可用；但**缺弱點診斷報表，且尚未串接 AI 助教追問與讀書規劃**。 |
| 讀書規劃 | `src/ui/pages/placeholder.py` | **尚未實作** | 僅佔位頁，無任何後端服務或資料模型。 |
| 行事曆 | `src/ui/pages/placeholder.py` | **尚未實作** | 僅佔位頁，無任何後端服務或資料模型。 |
| 個人設定 | `src/ui/pages/placeholder.py` | **尚未實作** | 僅佔位頁，無使用者設定模型或持久化。 |
| （未列於導覽）學習資料夾 | `src/data/workspace_*.py` | **僅有後端** | 完整的 Workspace CRUD、教材多對多關聯與併發鎖定已實作，但全站無任何 UI 建立／管理畫面。 |

---

## 二、六大功能模組完成度總覽

| # | 功能模組 | 整體狀態 | 後端完成度 | 前端 UI 完成度 | 跨模組串接 | 核心缺口一句話總結 |
|---|---|---|---|---|---|---|
| 1 | **教材管理** | **已完成**（基礎版） | 高 | 高 | 良好（已供考題對應、AI 助教、AI 出題讀取） | 缺格式擴充（PPTX/圖片 OCR/Markdown）、原子寫入保護、與學習資料夾/課程的介面綁定。 |
| 2 | **教師考題分析** | **部分完成** | 高（兩套並存） | 中高 | 斷裂（`AIAnalysisService` 與 `TeacherStyleService` 分離） | 使用者無法從 UI 觸發 `TeacherStyleService` 建立命題風格供出題使用；本地規則過度針對單一統計學期中考寫死。 |
| 3 | **AI 學習助教** | **部分完成** | 中高 | 中高 | 中（已連教材、Workspace 後端，未連錯題/學習檔案） | 缺**網路搜尋與來源可信度判斷**、**自動領域分類與使用者修正迴圈**、**三種彈性分類模式 UI**、**Workspace 對話切換 UI**。 |
| 4 | **個人化練習** | **部分完成** | 高 | 中高 | 良好（已連教材、錯題、Workspace 篩選） | 缺**PDF 練習卷匯出與平板手寫/回傳批改流程**、缺教師風格建立入口、缺練習診斷回饋至讀書規劃。 |
| 5 | **錯題管理與學習診斷** | **部分完成** | 中高 | 中高 | 部分（已雙向連個人化練習，未連 AI 助教與讀書規劃） | 錯題 CRUD 與待複核重批完備，但**「學習診斷 / 知識弱點分析」尚未實作**，也無法一鍵送至 AI 助教講解。 |
| 6 | **AI 讀書規劃與行事曆** | **尚未實作** | 無 | 無（佔位頁） | 無 | 學習目標、考試日程、AI 排程、任務清單、行事曆檢視與依弱點動態重排皆未開發。 |

---

## 三、各模組與整體系統詳細功能盤點

### 模組 1：教材管理

| 子功能 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 教材上傳、修改、刪除、預覽 | **已完成** | `src/data/material_service.py` (`MaterialService.save_material` / `update_material_metadata` / `delete_material` / `get_material_content`)、`src/ui/pages/materials.py` (`render_materials_page`、`handle_upload_material`、`handle_load_material`、`handle_save_material_meta`、`handle_delete_material`) | 完整 CRUD：上傳並儲存實體檔案、編輯科目/教師/章節/週次、雙模式預覽（結構化逐頁分段＋原檔預覽）、刪除時連同實體檔與解析內容一併移除。 | 無兩步刪除確認；刪除教材不會自動清理 `WorkspaceService.prune_material_links()` 與 `exam_material_mappings.json` 的舊關聯。 |
| PDF / DOCX 格式支援與擷取 | **部分完成** | `src/data/parser_service.py` (`DocumentParserService`)、`src/data/material_service.py` | 支援 `.pdf`（PyMuPDF 逐頁文字＋版面邊界過濾）與 `.docx`（python-docx 段落、標題與表格循序擷取），並分離保存至 `materials_content.json`。 | 不支援 `.pptx`、純圖片／掃描版 PDF OCR、Markdown 或純文字筆記；PDF 公式排版錯亂無視覺/多模態解析。 |
| 科目與教材管理 | **部分完成** | `src/ui/pages/materials.py`、`src/data/material_service.py` | 可依自由輸入的 `subject` 字串篩選教材清單。 | 沒有統一的 `Course` 實體，科目名稱靠手動輸入容易拼寫分歧（僅靠 `MappingService.is_subject_compatible` 容錯）；也無法從教材頁直接加入 Workspace。 |
| 教材索引與跨模組串接 | **已完成**（關鍵字級） | `src/data/material_scope_resolver.py` (`MaterialScopeResolver`)、`src/data/qa_service.py`、`src/data/mapping_service.py`、`src/data/ai_question_generator_service.py` | 已被考題對應、AI 學習助教與 AI 出題服務直接讀取；支援中英雙語關鍵字與同義詞比對，保留真實 PDF 頁碼與 DOCX section index。 | 僅有規則／關鍵字檢索，尚無語意向量索引（Embedding / Hybrid Retrieval）；面對大份數教材跨章節語意檢索能力有限。 |

---

### 模組 2：教師考題分析

| 子功能 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 考題上傳與中繼資料管理 | **已完成** | `src/data/exam_service.py` (`ExamService`)、`src/ui/pages/exams.py` (`handle_upload`、`handle_save_meta`、`handle_delete`) | 多檔 PDF/DOCX 上傳、編輯科目/教師/學年度/考試類型、刪除考卷（同步刪題目）。 | 無考卷所屬課程/Workspace 綁定；不支援照片/掃描考卷 OCR。 |
| 題目辨識與結構化切割 | **部分完成** | `src/data/question_service.py` (`QuestionService`)、`src/data/parser_service.py` | 辨識中文大題與數字題號、拆出選擇題選項、計算題子題 `(1)/(2)`、部分公式與表格，並標示信心度與待人工確認。 | 表格與版面規則偏向中原大學統計學考卷特徵（`parser_service.py` 甚至含特定校名/頁首關鍵字，`question_service.py` 表格表頭偏向財金/統計英文詞）；泛用他科試卷準確率待強化，且 UI 無人工編修切割結果之功能。 |
| 基礎統計與跨卷篩選 | **已完成** | `src/data/analysis_service.py` (`AnalysisService.get_subject_teacher_groups` / `analyze_exams`)、`src/ui/pages/exams.py` | 嚴格依「科目＋教師」分組，支援「學年度」與「考試類型」交叉篩選，統計題型比例、配分比例（缺配分不當 0）、每頁分布與題目反查。 | 缺乏多學期趨勢折線／比較視覺化圖表。 |
| AI 考點分析與教材頁面對應 | **部分完成** | `src/data/ai_analysis_service.py` (`AIAnalysisService.analyze_exam_ai` / `_analyze_locally`)、`src/data/mapping_service.py` (`MappingService.map_exam_topics_to_materials`)、`src/ui/pages/exams.py` | 已於 Step 2B 接入共用 `LLMClient`（支援平台 Gemini/OpenAI/Anthropic 與手動 Gemini Key），將考點/公式/名詞反查掛接至真實題號，並可將考點對應至教材頁碼。 | `_classify_question_pedagogy()`（L105–L478）仍包含大量針對單一份統計學期中考題號 1–20 / 計算題 1–11 寫死的本地規則；`exams.py` UI 文案仍寫死 Gemini API Key 且無 `force_refresh` 按鈕。 |
| **教師命題風格分析（供 AI 出題使用）** | **僅有後端** | `src/data/teacher_style_service.py` (`TeacherStyleService`)、`src/data/teacher_style_repository.py` (`JsonTeacherStyleRepository`) | 後端完整實作：多卷嚴格同科同師驗證、確定性統計＋AI 語意 10 維度風格分析、單卷誠實警告、可信度分級、增量快取與版本歷史（`version_history`）。 | **全站 UI 沒有任何按鈕可以觸發 `TeacherStyleService.analyze_or_update_style()`**！`practice.py` 只能讀取已存在的風格檔，導致使用者在介面中無法從已上傳考卷產生風格檔給個人化練習使用。 |

---

### 模組 3：AI 學習助教（深入盤點）

#### 3A. 通用 AI 教學
| 能力項目 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 無教材也能教學 | **已完成** | `src/data/qa_service.py` (`answer_question`：`free_tutor` / `hybrid_tutor`)、`src/ui/pages/ai_assistant.py` | 使用者可「不指定科目」直接提問；有雲端 AI 時提供繁體中文概念解釋、生活例子、公式與延伸建議；無 Key 時提供通用學習架構與提醒。 | 雲端真實教學品質尚未以真實 LLM 金鑰實機評測。 |
| 自動理解問題與動態調整教學方式 | **部分完成** | `src/data/qa_service.py` (`analyze_question_intent`、`_build_tutor_prompt`) | 規則式拆解子問題、辨識 6 類題型（概念/原因/公式計算/程式流程/比較/追問）及「舉例/逐步/換個方式」偏好，動態組裝系統教學 Prompt。 | 問題意圖辨識仍為本機正規表達式規則；無法記憶使用者長期偏好的教學深度／風格（無使用者學習檔案）。 |
| 自動辨識科目、領域與知識主題 | **尚未實作**（僅有資料結構預留） | `src/data/conversation_models.py` (`Classification` 模型)、`src/data/conversation_service.py` (`update_classification` / `set_ai_classification`) | `ConversationService` 後端具備保存 `subject` / `unit` / `concept` / `extra_labels` 與 `revision_history` 的資料能力。 | **提問流程（`QAService` / `ConversationService.ask_new_question`）目前完全不會呼叫 AI 或規則自動推論問題所屬科目、單元與知識概念**，也不會自動寫入 `Classification`！ |

#### 3B. 網路搜尋
| 能力項目 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 必要時搜尋網路資料、引用網址與判斷可信度 | **尚未實作**（僅預留欄位與渲染） | `src/data/conversation_models.py` (`MessageSource` 預留 `source_type="web"`, `url`, `domain`, `trust_tier`)、`src/data/conversation_service.py` (`web_sources` 參數透傳)、`src/ui/pages/ai_assistant.py`（可渲染已傳入之 `web` 來源標籤） | 僅有資料模型欄位與 HTML 顯示預留。 | **完全沒有網路搜尋引擎串接（Search Provider）、觸發判斷器、網頁摘要擷取、可信度評分引擎，也未將網路資料送入 Prompt 與教材／一般知識三層區分。** |

#### 3C. 個人教材整合
| 能力項目 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 可選用或不用教材、優先參考老師教材與真實出處 | **已完成**（文字檢索級） | `src/data/qa_service.py` (`retrieve_relevant_chunks`、`validate_tutor_response`)、`src/data/material_scope_resolver.py`、`src/ui/pages/ai_assistant.py` | 支援不指定科目、指定科目全部教材、指定單一教材三種切換；Prompt 明確區分「教材依據」與「AI 知識補充」，並由後端驗證頁碼／檔名存在性防止幻覺。 | 缺語意向量檢索（目前僅關鍵字/雙語詞彙匹配）；缺「整合教材＋網路＋一般知識」三元合成；尚未在 AI 助教 UI 開放選擇 Workspace 作為教材範圍。 |

#### 3D. 個人化分類
| 能力項目 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 不強迫選科目 | **已完成** | `src/ui/pages/ai_assistant.py` (`SUBJECT_UNSPECIFIED_VALUE = "__UNSPECIFIED__"`) | 預設「不指定科目」即可提問。 | — |
| 三種分類模式（不分類 / 一般大分類 / 多層或自訂分類深度） | **尚未實作**（僅後端有基礎扁平分類欄位） | `src/data/conversation_models.py` (`Classification`)、`src/data/conversation_service.py` (`update_classification` / `get_classification`)、`src/data/workspace_service.py` | 後端能對對話記錄單層 `subject` / `unit` / `concept` / `extra_labels`，並保護使用者手動指定不被 AI 覆蓋。 | **無分類模式偏好設定（無分類 / 簡易 / 多層 / 自訂結構）**、**無使用者自訂分類樹模型與 UI**、**AI 助教介面沒有任何查看或修改對話分類的元件**，也**沒有將使用者修正紀錄回饋給 AI 作為後續分類參考（few-shot / 個人分類詞彙表）**。 |

#### 3E. 多輪對話與學習紀錄
| 能力項目 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 上下文延續、對話持久化、歷史管理與回顧 | **已完成**（單機本機版） | `src/data/conversation_repository.py`、`src/data/conversation_service.py`、`src/ui/pages/ai_assistant.py` | 新問題獨立對話、追問帶最近 5 輪歷史、重整自動恢復、失敗安全重試、防覆蓋 `view_epoch`、歷史列表分頁／依科目篩選／封存還原／兩步軟刪除、右側浮動問題導覽與 Markdown 安全渲染。 | 缺「跨對話全文／概念搜尋」、缺「重命名對話標題 UI」、缺「將對話移入／移出學習資料夾 UI」、缺「由錯題或教材一鍵開啟助教對話」入口。 |

---

### 模組 4：個人化練習

| 子功能 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| AI 自主生成全新練習題＋四重品質閘門 | **已完成**（後端＋UI，待實機雲端驗證） | `src/data/ai_question_generator_service.py` (`AIQuestionGeneratorService`、`AIQuestionValidator`、`SafeMathEvaluator`)、`src/data/ai_practice_repository.py`、`src/ui/pages/practice.py` | 依全域科目或 Workspace 允許教材，自訂題數（1–20）、難度（自動/基礎/中等/進階）、題型（選擇/是非/計算/簡答）、單元概念、可選教師風格，經結構、教材引用、答案一致性與查重四重驗證後生成新題組。 | 尚未以真實雲端 API 實測生成品質與通過率（**需要確認**）；若無雲端 Key 無法出新題（設計上刻意不造假題）。 |
| 上傳考古題與原始考題練習 | **已完成** | `src/data/practice_service.py`、`src/ui/pages/practice.py`（考卷練習模式）、`src/ui/pages/exams.py` | 可從教師考題分析已切割的考古題抽題練習、登錄並確認答案鍵（僅 `is_verified=True` 自動判分）、未確認或計算題採自評或暫不評估。 | 考卷上傳入口僅在「教師考題分析」頁，未在練習頁提供快速跳轉引導。 |
| 參考教師出題風格生成練習 | **部分完成** | `src/data/ai_question_generator_service.py` (`_resolve_teacher_style`)、`src/ui/pages/practice.py`（教師風格下拉選單＋可信度誠實卡片） | 後端與練習頁皆可讀取已保存的 `TeacherStyleProfile` 並套入出題 Prompt，誠實顯示可信度與低樣本警告。 | 因缺少 UI 建立教師風格的按鈕，真實操作下風格選單永遠顯示「目前範圍尚無教師出題風格分析資料」。 |
| **PDF 練習卷匯出與平板作答流程** | **尚未實作** | 無 | 目前僅支援網頁表單逐題互動輸入文字／選項。 | **完全尚未實作**：無 PDF 練習卷排版匯出（含題目卷／解析卷）、無平板手寫 PDF 上傳或拍照作答回傳、無多模態手寫算式辨識批改流程。 |
| AI 自動批改與 `needs_review` 零污染 | **已完成**（文字作答版，待實機雲端驗證） | `src/data/ai_grading_service.py` (`AIGradingService`)、`src/data/practice_service.py` (`submit_ai_answer` / `regrade_ai_practice_record`) | 選擇／是非確定性自動判分；計算題拆解步驟與數值比對＋AI 語意評分；簡答題採關鍵概念語意評估；無法可靠判斷或 AI 失敗轉 `needs_review` 且嚴格不污染錯題與正確率；重複提交具 `submission_id` 冪等防重送。 | 缺手寫／圖片作答批改；待複核紀錄尚不支援「人工確認改判（標記為答對／答錯並寫入成績）」功能，目前只能「AI 重新批改」。 |
| 練習結果串接錯題管理 | **已完成** | `src/data/practice_service.py` (`_sync_ai_wrong_book`)、`src/data/wrong_question_service.py` | 確定答錯自動寫入錯題本（保留題目快照與教材引用）；錯題重練答對可更新複習狀態；`needs_review` 獨立存放於待複核清單。 | 尚未串接「學習診斷弱點引擎」與「讀書規劃排程」。 |

---

### 模組 5：錯題管理與學習診斷

| 子功能 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 錯題保存、篩選、詳情與編輯 | **已完成** | `src/data/wrong_question_service.py` (`WrongQuestionService`)、`src/ui/pages/mistakes.py` (`MistakesController`、`render_mistakes_page`) | 支援全部／AI 生成／考古題來源篩選、全域／Workspace 篩選、科目／題型／複習狀態篩選；可檢視完整批改詳情、教材引用與原題快照；可編輯錯誤原因、筆記、複習狀態與刪除。 | 錯誤原因欄位目前僅為手動自由輸入文字，缺乏結構化錯因分類統計（如觀念不清／計算失誤／審題錯誤／公式記錯）。 |
| 錯題重新練習與待複核重批 | **已完成** | `src/ui/pages/mistakes.py`、`src/ui/pages/practice.py`、`app.py` (`practice_target_wrong_id_state`) | 點擊錯題「重新練習」可跨頁精準帶入 `wrong_id` 進入練習頁重練（支援原題刪除後快照重練）；待複核紀錄可單筆呼叫 `regrade_ai_practice_record()` 保留完整重批歷程。 | 待複核清單缺人工裁決（手動標為正確／錯誤）與平台 AI 狀態列提示。 |
| **錯誤原因分析與知識弱點學習診斷** | **尚未實作** | `src/data/practice_service.py` (`get_practice_stats` 僅提供基礎統計：各科／各題型正確率) | 僅有練習次數、答對率、待複核數與錯題數的基礎統計。 | **無跨練習＋跨錯題的「知識概念弱點掌握度模型（Mastery / Weakness Diagnostic Engine）」**、無 AI 錯因歸納診斷報告、無個人學習雷達／薄弱考點排序頁面。 |
| 與 AI 助教及讀書規劃串接 | **尚未實作** | 無 | 錯題管理頁目前僅能跳轉至「個人化練習」。 | 無法在錯題詳情頁點擊「問 AI 學習助教這題」自動帶入題目、學生錯誤作答與教材來源；亦未將弱點概念輸送給讀書規劃模組。 |

---

### 模組 6：AI 讀書規劃與行事曆

| 子功能 | 狀態 | 相關檔案與主要元件 | 目前實際能做到什麼 | 尚缺少什麼 |
|---|---|---|---|---|
| 學習目標與考試日期管理 | **尚未實作** | `src/ui/pages/placeholder.py`（佔位頁） | 無任何資料模型、服務或 UI。 | 需建立學習目標、考試日期、每日可用讀書時段之資料模型與 CRUD 介面。 |
| AI 動態讀書進度規劃 | **尚未實作** | 無 | 無。 | 需串接 `LLMClient`＋確定性排程演算法，依據考試倒數、課程教材份量、考題高頻考點與錯題弱點產出每日／每週讀書計畫。 |
| 行事曆與任務完成追蹤 | **尚未實作** | `src/ui/pages/placeholder.py`（佔位頁）、`src/ui/pages/home.py`（假資料展示） | 僅首頁有寫死假資料示範外觀。 | 需建立 `StudyPlan`、`StudyTask`、`CalendarEvent` 儲存層與週／月行事曆、任務勾選完成、進度統計與逾期自動重排。 |
| 依練習與錯題弱點動態調整規劃 | **尚未實作** | 無 | 無。 | 需讀取 `WrongQuestionService`、`PracticeService` 與學習診斷結果，於弱點更新或任務落後時動態調整後續讀書安排。 |

---

### 系統整體基礎設施盤點（十項系統層面檢查）

| # | 系統面向 | 狀態 | 相關檔案與實況 | 主要限制與缺口 |
|---|---|---|---|---|
| 1 | **使用者與帳號管理** | **尚未實作** | 僅 `conversation_models.py` 預留 `owner_user_id`、`workspace_models.py` 預留 `owner_user_id` 欄位。 | 無註冊、登入、密碼雜湊、OAuth、Session/JWT 驗證與權限控制。 |
| 2 | **使用者個人設定** | **尚未實作** | `src/ui/pages/placeholder.py`（「個人設定」佔位頁）。 | 無 `UserSettings` 資料層：無法持久化個人分類模式偏好、預設教學模式、預設學習風格、介面偏好等。 |
| 3 | **個人資料與學習資料保存** | **部分完成** | `data/local/*`（原子寫入＋壞檔備份＋索引修復）與 `data/uploads/*`（直接 JSON 覆寫）。 | `material_service.py`、`exam_service.py`、`question_service.py`、`ai_analysis_service.py`、`mapping_service.py` 仍未採原子寫入與鎖定；全專案無統一關聯式資料庫（SQLite / PostgreSQL）。 |
| 4 | **科目、教材、考卷與學習紀錄關聯** | **部分完成** | `src/config.py`、各服務 `subject` 字串 + `WorkspaceService`（`material_links` + `workspace_id`）。 | 缺少頂層 `Course` 實體，科目靠自由文字比對容易分裂；Workspace 與 `Exam` 尚無關聯；刪除教材／考卷時跨模組關聯清理不完整。 |
| 5 | **AI 模型管理與 Platform / Personal AI** | **已完成**（待實機雲端驗證） | `src/data/llm_client.py` + 5 大 AI 服務 + 401 項回歸測試。 | 已統一 `STUDYFLOW_PLATFORM_PROVIDER`、`STUDYFLOW_PLATFORM_MODEL` 與 Personal AI 隔離；但尚未經真實雲端 API 實測（特別是 `gemini-3.5-flash-lite` / `gemini-3.8-flash`），且無平台使用額度／速率限制控管。 |
| 6 | **API 設定與錯誤處理** | **已完成**（後端統一） | `src/data/llm_client.py` (`_classify_http_error`、`sanitize_error_message`)、`ai_assistant.py`、`practice.py`、`ai_analysis_service.py` 等。 | HTTP 401/403/429/5xx 分類、fail-closed 與敏感資訊遮罩一致；`test_qa_service.py` 24 處舊測試用 `clear=False` 易受宿主環境污染；`exams.py` / `mistakes.py` 缺平台狀態提示。 |
| 7 | **多使用者資料隔離** | **尚未實作** | 僅在部分模型預留 `owner_user_id`；`AIAssistantController` 具備同程序分頁 `session_id` 隔離。 | 所有服務讀寫同一份 `data/` JSON 檔，**目前嚴格屬於單人本機系統**，不具備多使用者隔離與多程序併發安全（僅程序內 `threading.Lock`）。 |
| 8 | **前端 UI 與操作流程** | **部分完成** | `app.py` + 6 個實作/半實作頁 + 4 個佔位頁。 | Gradio 適合快速原型與表單操作，但高度客製化互動（如行事曆拖曳、平板手寫畫布、多層自訂分類樹、跨頁深連結跳轉、複雜表格與狀態同步）在 Gradio 中維護成本極高（`ai_assistant.py` 已達 3,347 行、`practice.py` 已達 2,974 行）。 |
| 9 | **後端服務與資料庫** | **部分完成** | 15 個 `src/data/*_service.py` 與 4 個 `Base*Repository` 抽象介面。 | **好消息**：新階段服務已採用 Repository 模式且不依賴 Gradio（純 Python Service），未來遷移至 SQLite / PostgreSQL + FastAPI API 層極為有利；但舊服務（教材、考卷、題目）仍為 classmethod 靜態耦合。 |
| 10 | **從 Gradio 原型轉型正式 Web 平台可行性** | **高可行性（但需分層演進）** | 後端邏輯幾乎已與 Gradio 解耦（`src/data/` 零 `import gradio`）。 | 只要在 `src/data/` 外包一層 **FastAPI REST API** 並以 **SQLite/PostgreSQL Repository** 取代 JSON Repository，前端即可平滑升級為 **Next.js / React + TypeScript**（保留全部經過 401 項測試驗證的商業邏輯，無須重寫核心引擎）。 |

---

## 四、功能完成狀態總清單

### ✅ 已完成（可直接沿用）
1. 教材 CRUD（上傳 PDF/DOCX、結構化逐頁／分段解析、預覽、編輯中繼資料、刪除、科目篩選）
2. 考題上傳、PDF/DOCX 文字擷取、基礎題型／配分統計與跨學年度篩選
3. 考題與教材頁面對應引擎（`MappingService`）
4. AI 學習助教三種教學模式、問題意圖拆解、教材檢索頁碼引用、來源幻覺核對、本地規則教學備援
5. AI 學習助教多輪對話持久化、失敗安全重試、歷史清單管理（分頁、篩選、封存、還原、兩步軟刪除）、右側浮動導覽與安全 Markdown 渲染
6. AI 個人化練習題生成引擎（含四重品質驗證閘門）與前端作答介面
7. 選擇／是非／計算／簡答自動批改引擎與 `needs_review` 零污染機制
8. 原始考古題練習與答案鍵確認機制
9. 錯題管理 CRUD、篩選、詳情檢視、跨頁精準重練（含快照重練）與待複核重批
10. 統一多供應商 `LLMClient`（Gemini / OpenAI / Anthropic）、Platform AI 與 Personal AI 隔離、統一敏感資訊遮罩

### 🟡 部分完成（需補齊關鍵能力或 UI）
1. **首頁儀表板**（僅有 UI 假資料，需串接真實各模組數據）
2. **教師考題分析**（缺 UI 觸發 `TeacherStyleService`、缺去統計學寫死規則、缺通用表格／題目編修、UI 仍寫死 Gemini 文案）
3. **AI 學習助教**（缺自動分類寫入、缺網路搜尋、缺三種分類模式與修改分類 UI、缺 Workspace 選擇 UI、缺對話更名 UI）
4. **個人化練習**（缺 PDF 練習卷匯出與平板作答流程、缺待複核人工改判）
5. **錯題管理與學習診斷**（缺知識弱點診斷分析、缺一鍵轉問 AI 助教）
6. **資料儲存一致性**（舊模組尚未採原子寫入與跨模組刪除級聯清理）

### 🟠 僅有後端（已有完整服務與測試，缺少 UI）
1. **學習資料夾（Learning Workspace）**：`workspace_models.py`、`workspace_repository.py`、`workspace_service.py`（完整 CRUD、教材多對多關聯、對話關聯）
2. **教師命題風格分析建立流程**：`teacher_style_service.py`（完整分析、快取、版本歷史）
3. **對話分類模型與修正歷程**：`conversation_models.py` (`Classification`)、`conversation_service.py` (`update_classification` / `set_ai_classification`)

### ⚪ 僅有 UI（空殼或假資料）
1. **首頁儀表板**（`src/ui/pages/home.py`，靜態假資料）

### ❌ 尚未實作
1. **AI 讀書規劃引擎**（學習目標、考試日程、AI 排程、依弱點動態調整）
2. **行事曆與讀書任務管理**（行事曆檢視、任務勾選、學習時數與連續天數追蹤）
3. **我的課程管理模組**（統一 `Course` 實體，取代自由輸入字串）
4. **AI 學習助教 — 網路搜尋與來源可信度評估**
5. **AI 學習助教 — AI 自動分類＋三種彈性分類模式＋修正學習回饋**
6. **學習診斷與知識弱點報告**
7. **個人化練習 — PDF 練習卷匯出與平板手寫作答批改流程**
8. **個人設定頁面與偏好持久化**
9. **使用者帳號驗證、多使用者資料隔離與正式資料庫（SQLite / PostgreSQL）**

### 🔍 需要確認（現有測試無法充分證明實機可用）
1. **真實雲端 API 實機連線與模型可用性**：尤其 `GeminiProvider.DEFAULT_MODEL = "gemini-3.5-flash-lite"` 與 `"gemini-3.8-flash"` 尚未對真實 Google API 驗證。
2. **AI 自主出題與 AI 自動批改之真實 LLM 品質**：四重驗證閘門與計算／簡答批改在真實 GPT / Gemini / Claude 輸出下的通過率與延遲尚未實測。
3. **跨模組瀏覽器端到端操作**：Step 3 後尚未啟動 `app.py` 實機瀏覽器驗收。

---

## 五、模組間的資料串接現況

```mermaid
flowchart LR
    M["教材管理\nMaterialService"] -->|"已串接"| MAP["考題教材對應\nMappingService"]
    M -->|"已串接"| QA["AI 學習助教\nQAService"]
    M -->|"已串接"| GEN["AI 出題\nAIQuestionGenerator"]
    M -->|"後端已串接\n缺 UI"| WS["學習資料夾\nWorkspaceService"]

    E["教師考題分析\nExam/QuestionService"] -->|"已串接"| MAP
    E -->|"已串接"| PR["考古題練習\nPracticeService"]
    E -->|"僅後端已串接\n無 UI 按鈕"| TS["教師風格分析\nTeacherStyleService"]
    TS -->|"已串接\n因無資料而閒置"| GEN

    GEN -->|"已串接"| GR["AI 自動批改\nAIGradingService"]
    GR -->|"已串接"| PR
    PR -->|"已串接\n(零污染)"| WR["錯題管理\nWrongQuestionService"]
    WR -->|"跨頁重練已串接"| PR

    WR -.->|"斷裂：未串接"| DIAG["學習診斷（未實作）"]
    WR -.->|"斷裂：未串接"| QA
    DIAG -.->|"斷裂：未實作"| PLAN["AI 讀書規劃與行事曆（未實作）"]
    PLAN -.->|"斷裂：未串接"| HOME["首頁儀表板（目前假資料）"]
```

**已打通的主幹**：教材 → AI 助教；教材 → AI 出題 → AI 批改 → 練習紀錄 ↔ 錯題管理（含跨頁重練）；考題 → 統計分析 → 考題教材對應。  
**主要斷裂點**：
1. 考題分析 UI ↛ `TeacherStyleService`（導致個人化練習的教師風格參考無法在 UI 走完閉環）。
2. `WorkspaceService` 後端 ↛ 全站 UI（無法建立與管理資料夾，導致 `ai_assistant.py` 與 `practice.py` 的資料夾能力無入口）。
3. 錯題管理／練習紀錄 ↛ 學習診斷 ↛ AI 學習助教 ↛ AI 讀書規劃與行事曆 ↛ 首頁儀表板。
4. 教材／考卷／練習／對話之間沒有統一的 `Course` 實體，全靠自由輸入的科目字串鬆散關聯。

---

## 六、UI 與後端之間的缺口總表

| 後端已存在能力 | 對應 UI 缺口 |
|---|---|
| `WorkspaceService`（建立、改名、刪除、教材多對多關聯、移動對話） | 無「學習資料夾」頁面；`materials.py` 無法將教材加入資料夾；`ai_assistant.py` 無法在資料夾內開對話或移動對話。 |
| `TeacherStyleService.analyze_or_update_style()` | `exams.py` 與 `practice.py` 皆無觸發分析／更新教師風格的按鈕與介面。 |
| `ConversationService.update_classification()` / `rename_conversation()` | `ai_assistant.py` 無法查看／修改對話分類，也無手動更名對話標題按鈕。 |
| `AIAnalysisService.analyze_exam_ai(..., force_refresh=True)` | `exams.py` 無法勾選強制重新分析以繞過舊快取，且文案仍寫死 Gemini API Key。 |
| `PracticeService` / `WrongQuestionService` / `MaterialService` 真實數據 | `home.py` 仍全部顯示 `mock_data.py` 靜態假資料。 |
| `LLMClient.resolve_runtime_config(ai_source="platform")` | `exams.py` 與 `mistakes.py` 待複核重批區缺少平台 AI 狀態顯示。 |

---

## 七、目前架構的限制

1. **單人本機 JSON 架構**：無真正資料庫與多程序併發保護（`threading.Lock` 僅限單程序），無法直接上線供多使用者同時存取；且新舊模組混用「原子寫入 Repository」與「直接覆寫 JSON」。
2. **Gradio 單頁元件膨脹**：`ai_assistant.py`（3,347 行）與 `practice.py`（2,974 行）已達 Gradio 狀態管理與複雜互動的維護邊界；未來的「行事曆拖曳」、「多層分類樹」、「平板 PDF 手寫批改」若硬塞在 Gradio 中將大幅降低體驗與可維護性。
3. **自由文字科目耦合**：缺乏 `Course` 實體，同一門課輸入「統計學」與「統計學(一)」時僅靠啟發式相容函式補救。
4. **舊版單卷寫死規則殘留**：`ai_analysis_service.py`（本地分類規則）與 `parser_service.py` / `question_service.py`（中原大學頁首與財金表格關鍵字）對非統計學考卷的泛化能力有限。
5. **關鍵字檢索上限**：教材檢索尚未導入語意向量檢索（Embedding），長講義與跨章節抽象提問召回率受限。
6. **未經真實雲端 API 實測**：所有測試皆為 Mock；且 `test_qa_service.py` 24 處舊測試用 `clear=False`，易受本機環境變數干擾。

---

## 八、完整開發藍圖與建議順序

原則：**先打通已投資 80% 的後端閉環 → 補齊「AI 助教」與「學習診斷＋讀書規劃＋行事曆」把產品拼圖補齊 → 接上真實首頁儀表板形成完整單人產品 → 升級資料與多使用者平台架構 → 全面實機測試與部署**。

> 下方明確區分 **[必要 — 完整產品核心]** 與 **[進階 — 可視時程延後]**。

### Phase A：核心功能補完（讓現有與核心規劃模組全部可用）
- **A1. 統一課程與學習資料夾 UI（[必要]）**
  - 建立 `CourseService`（取代分散的手寫科目字串，向後相容既有 `subject`）與「我的課程」頁面。
  - 補齊「學習資料夾（Workspace）」管理 UI（建立／改名／刪除、關聯教材、檢視關聯對話與題組），直接複用已完成之 `WorkspaceService`。
- **A2. 打通教師命題風格分析 UI 與去寫死化（[必要]）**
  - 在 `exams.py`（與 `practice.py` 導引）加入「建立／更新教師命題風格」按鈕，直接接上既有 `TeacherStyleService`。
  - 修正 `exams.py` 平台 AI 文案、狀態列與 `force_refresh` 開關；泛化 `ai_analysis_service.py` 本地規則，逐步降低對單一考卷題號寫死的依賴。
- **A3. 學習診斷與錯題弱點分析引擎（[必要]）**
  - 新增 `LearningDiagnosticsService`：整合 `PracticeService` 與 `WrongQuestionService`，計算各科目／各知識概念掌握度、結構化錯因分布、薄弱考點排行。
  - 在「錯題管理」新增「學習診斷總覽」區塊，並補上「待複核人工裁決（標為正確／錯誤）」。
- **A4. AI 讀書規劃與行事曆完整實作（[必要]）**
  - 新增 `StudyPlanRepository` / `StudyPlanService` / `CalendarService`（採與 `Workspace` / `Conversation` 一致的原子寫入 Repository 規範）。
  - 實作「讀書規劃」頁（設定考試日期、學習目標、可用時數 → AI 依考點權重＋弱點診斷自動排程＋一鍵動態重排）與「行事曆」頁（任務列表、週／月視圖、完成狀態勾選、逾期調整）。
- **A5. 個人化練習 PDF 匯出與平板作答流程（[進階 — 可排於 Phase A 末段或 Phase C]）**
  - 新增 `PracticeExportService`：將 AI 生成題組／考古題匯出為乾淨排版 PDF 練習卷（含題目卷與解析卷）。
  - 支援使用者於平板書寫後上傳作答 PDF／圖片，透過支援多模態視覺之雲端 LLM（擴充 `LLMClient` 圖片輸入）完成批改。

### Phase B：AI 學習助教完整升級（實現產品核心差異化）
- **B1. AI 自動領域／主題分類與個人化彈性分類系統（[必要]）**
  - 建立 `TaxonomyService` 與使用者分類設定（支援三種模式：**不分類** / **簡易大分類** / **多層或自訂分類樹**）。
  - 升級 `ConversationService` 提問流程：於回答完成後由 AI 自動辨識科目、單元與概念寫入既有 `Classification` 模型；不強迫選科目。
  - 在 `ai_assistant.py` 補上「檢視與修正 AI 分類」及「自訂對話標題」UI；將使用者修正紀錄作為個人分類偏好參考（few-shot context）注入後續分類判斷。
- **B2. 網路搜尋與三元來源整合（[必要]）**
  - 新增 `WebSearchService`（可插拔 Search Provider 介面，如 Tavily / Serper / Google Search API，統一由後端環境變數管理金鑰、無金鑰時安全停用）。
  - 加入「搜尋觸發判斷器」與「來源相關性／可信度評級（`official` / `academic` / `reference` / `general`）」寫入既有 `MessageSource(source_type="web")`。
  - 升級 `QAService` Prompt 與回覆呈現，清楚區分並融合三種來源：**課程教材**、**網路檢索資料**、**AI 一般知識**。
- **B3. AI 助教與 Workspace 深度整合 ＋ 語意檢索強化（[必要 / 進階]）**
  - [必要] 在 `ai_assistant.py` 補上 Workspace 切換與移動對話 UI，直接對接既有 `ConversationService` 白名單隔離。
  - [進階] 導入輕量本機向量檢索（Hybrid BM25 + Embedding）提升大型 PDF 教材跨頁召回準度。

### Phase C：各模組全面整合（形成真正的學習閉環）
- **C1. 真實首頁儀表板（[必要]）**
  - 移除 `home.py` 對 `DataService` 假資料的依賴，改接真實的 `StudyPlanService`（今日任務／連續天數）、`CalendarService`（近期考試倒數）、`CourseService` / `MaterialService`、`TeacherStyleService`（重點考題報告）、`WrongQuestionService` / `LearningDiagnosticsService`（近期錯題與弱點）與 `PracticeService`（答對率），並讓所有卡片「查看完整報告 →」可真實跳轉頁面。
- **C2. 跨模組一鍵導流（[必要]）**
  - 錯題詳情頁 →「問 AI 學習助教這題」（自動帶入題幹、學生錯誤作答、解析與教材引用開新對話）。
  - 學習診斷弱點 →「針對此弱點產生 AI 練習題」＆「排入讀書規劃」。
  - 考題教材對應結果 →「跳至 AI 助教深入學習此考點」＆「產生模擬練習題」。
  - 刪除教材／考卷時自動同步清理 Workspace 連結與對應快取（資料一致性守衛）。

### Phase D：帳號、個人設定、資料與平台架構完善
- **D1. 個人設定頁與偏好持久化（[必要]）**
  - 實作「個人設定」頁（取代佔位頁）：保存分類模式偏好、預設 AI 教學模式、學習風格偏好、每日預設讀書時段等（絕不持久化個人 API Key）。
- **D2. 正式資料庫遷移（SQLite 優先，保留 PostgreSQL 介面）（[必要 — 正式產品階段]）**
  - 將既有 `Base*Repository` 實作 SQLite 版本，並把舊版直接 JSON 讀寫服務（`MaterialService`、`ExamService`、`QuestionService`、`MappingService`）統一收編至交易安全的 SQLite 儲存層，解決多程序併發寫入與檔案鎖定問題。
- **D3. 使用者帳號驗證與多使用者隔離（[必要 — 正式上線前]）**
  - 實作 `AuthService`（帳號註冊／登入、安全密碼雜湊、Session/JWT），將所有資料表／查詢全面強制加上 `owner_user_id` 過濾與權限檢查，加上平台 AI 使用額度（Rate Limit / Quota）控管。
- **D4. Web 平台架構轉型（[進階 — 正式產品化]）**
  - 以 **FastAPI** 包裝現有純 Python `src/data/` 服務層，前端以 **Next.js / React** 逐步取代 Gradio，徹底解鎖行事曆互動、自訂分類樹、平板手寫畫布與正式部署能力。

### Phase E：完整測試與品質優化
- **E1. 真實雲端 API 煙霧測試與模型校正**：以真實 Gemini / OpenAI / Anthropic 金鑰實測所有 5 大 AI 服務，確認 `GeminiProvider.DEFAULT_MODEL` 等模型 ID 實機可用並調校 Prompt 品質與超時設定。
- **E2. 測試隔離修補與全鏈路測試**：修正 `test_qa_service.py` 24 處 `clear=False` 宿主環境依賴；補齊計算題跨模組測試與新模組（學習診斷、讀書規劃、行事曆、網路搜尋、自動分類、Workspace UI）完整自動化測試。
- **E3. 真實瀏覽器端到端（E2E）驗收與效能調優**：涵蓋完整學習流程（上傳教材＋考卷 → 分析風格 → AI 助教學習 → AI 出題作答與批改 → 錯題診斷 → 自動調整讀書規劃）。

### Phase F：展示與部署準備
- **F1. Git 版本整理與分階段乾淨提交**：將目前累積的 48 個檔案依模組整理並建立穩定版本標籤。
- **F2. 環境變數與部署文件**：提供正式部署指南（PowerShell / Linux / Docker 環境變數範例、API Key 安全管理、備份與資料遷移腳本，絕不含任何真實金鑰）。
- **F3. 展示資料集與 Demo 劇本**：準備乾淨隔離的示範課程／教材／考卷劇本，確保展示流程流暢穩定。

---

## 九、各 Phase 工作範圍與依賴關係

```mermaid
flowchart TD
    A["Phase A：核心功能補完\n(課程/Workspace UI、風格按鈕、學習診斷、讀書規劃與行事曆)"]
    B["Phase B：AI 助教完整升級\n(自動分類＋彈性分類模式、網路搜尋、三元來源融合)"]
    C["Phase C：全模組整合\n(真實首頁儀表板、跨模組一鍵導流、級聯清理)"]
    D["Phase D：帳號、設定與平台架構\n(個人設定、SQLite/DB、Auth 多人隔離、FastAPI/Web 演進)"]
    E["Phase E：完整測試與品質優化\n(真實雲端 API 實測、E2E 驗收、環境隔離修正)"]
    F["Phase F：展示與部署準備\n(Git 整理、部署文件、Demo 劇本)"]

    A --> C
    B --> C
    A --> D
    C --> D
    C --> E
    D --> E
    E --> F
```

| Phase | 預估工作量 | 前置依賴 | 完成後里程碑 |
|---|---|---|---|
| **Phase A** | 大（核心新功能最多） | 無（直接沿用現有後端） | 六大模組全部具備實際功能與介面（消除所有功能佔位頁，除個人設定） |
| **Phase B** | 中～大 | 依賴 Phase A1 的課程／Workspace 概念對齊 | AI 學習助教達成最終定位（通用＋網路＋教材＋彈性個人化分類） |
| **Phase C** | 中 | 依賴 Phase A 與 Phase B | 首頁全面真資料化，六大模組形成完整「學 → 練 → 診 → 排」學習閉環 |
| **Phase D** | 大（架構升級） | 依賴 Phase A–C 資料模型定型 | 具備個人設定、正式資料庫、多使用者帳號隔離與正式 Web 轉型基礎 |
| **Phase E** | 中 | 依賴 Phase A–D | 全功能通過真實雲端 API、自動化測試與瀏覽器 E2E 驗收 |
| **Phase F** | 小 | 依賴 Phase E | 產品可正式展示、交付與部署 |

> **備註**：若近期目標為單人完整可用原型展示，**Phase A → Phase B → Phase C → Phase D1（個人設定）→ Phase E → Phase F** 即可交付完整產品；**Phase D2–D4（SQLite/PostgreSQL、多使用者 Auth、FastAPI+React 轉型）** 可在產品功能驗證完成後接續執行。

---

## 十、所有尚未完成的工作清單（完整待辦 Backlog）

### 1. 核心功能補完（Phase A）
- [ ] 建立統一 `Course` 資料模型與「我的課程」管理頁（取代自由文字科目）
- [ ] 建立「學習資料夾（Learning Workspace）」管理 UI（建立／改名／刪除／關聯教材／檢視所屬內容）
- [ ] 在考題分析／個人化練習 UI 加入「建立／更新教師命題風格」操作按鈕（接上既有 `TeacherStyleService`）
- [ ] 改善 `exams.py`：更新平台 AI 文案、顯示平台狀態列、加入 `force_refresh` 選項
- [ ] 泛化 `ai_analysis_service.py` 本地規則與 `question_service.py` 切割規則（移除單一統計學考卷寫死依賴，新增人工編修切割結果）
- [ ] 實作 `LearningDiagnosticsService`（知識概念掌握度、結構化錯因分類統計、弱點排行）並整合至「錯題管理」頁
- [ ] 錯題管理待複核清單新增「人工裁決（標為正確／錯誤）」與平台 AI 狀態列
- [ ] 實作 `StudyPlanService` 與「讀書規劃」頁面（學習目標、考試日期、可用時間、AI 自動排程與動態重排）
- [ ] 實作 `CalendarService` 與「行事曆」頁面（週／月檢視、讀書任務完成狀態與學習時數追蹤）
- [ ] `[進階]` 實作個人化練習「PDF 練習卷匯出（題目卷＋解析卷）」與「平板作答上傳＋多模態批改」流程

### 2. AI 學習助教完整升級（Phase B）
- [ ] 實作 AI 自動辨識問題科目、單元與知識主題，並自動寫入 `ConversationService` 既有 `Classification` 模型
- [ ] 實作個人化三種分類模式（不分類 / 簡易大分類 / 多層或自訂分類樹）之資料模型與管理 UI
- [ ] 在 `ai_assistant.py` 加入「查看與修正 AI 分類」與「手動更名對話標題」介面
- [ ] 實作「AI 參考使用者過去分類修正紀錄」的個人化回饋機制
- [ ] 實作 `WebSearchService`（可插拔 Search Provider、搜尋觸發判斷、來源相關性與可信度評級）
- [ ] 升級 `QAService` Prompt 與引用呈現，清楚區分並融合「課程教材＋網路資料＋AI 一般知識」
- [ ] 在 `ai_assistant.py` 補上 Workspace 對話範圍選擇與移入／移出資料夾 UI
- [ ] `[進階]` 導入語意向量檢索（Hybrid Retrieval）與跨對話全文／概念搜尋

### 3. 全模組整合（Phase C）
- [ ] 重構 `src/ui/pages/home.py`，移除 `mock_data.py` 假資料並全面接上六大模組真實資料與跨頁導流按鈕
- [ ] 實作「錯題詳情 → 一鍵問 AI 學習助教」跨頁導流（自動帶入題目、錯誤作答與教材）
- [ ] 實作「學習診斷弱點 → 一鍵出 AI 練習題 / 加入讀書規劃」跨頁導流
- [ ] 實作「考題教材對應 → 一鍵進入 AI 助教或練習」導流
- [ ] 補齊刪除教材／考卷時的跨模組級聯清理（自動更新 Workspace `material_links` 與考題對應快取）

### 4. 系統、帳號與架構完善（Phase D）
- [ ] 實作「個人設定」頁面與 `UserSettings` 持久化（分類模式、教學偏好、每日讀書時段等）
- [ ] 統一舊版儲存模組（教材、考卷、題目、對應、舊快取）改採原子寫入，並規劃遷移至 SQLite / PostgreSQL
- [ ] 實作使用者帳號註冊／登入驗證（`AuthService`）與全資料層 `owner_user_id` 多使用者隔離
- [ ] 加入平台 AI 額度控管（Rate Limit / Quota）與稽核統計
- [ ] `[進階]` 以 FastAPI 包裝 `src/data/` 服務層，逐步將前端從 Gradio 轉型為正式 Web 應用（React / Next.js）

### 5. 測試、品質與部署（Phase E–F）
- [ ] 使用真實雲端 API 金鑰執行最小煙霧測試，驗證三家 Provider 與 `gemini-3.5-flash-lite` / `gemini-3.8-flash` 實機可用性
- [ ] 修正 `test_qa_service.py` 24 處 `clear=False` 宿主環境污染問題，並補齊計算題跨模組整合測試
- [ ] 補齊新增模組之自動化測試與完整瀏覽器 E2E 驗收
- [ ] 整理目前 48 個未提交檔案並依模組分批進行 Git 版本管理
- [ ] 撰寫部署環境變數文件與 Demo 展示劇本
