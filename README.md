# FinRAG API — 金融／ESG 文件混合檢索與防幻覺問答系統

[![Pipeline Tests](https://github.com/cyl121/esg-financial-rag/actions/workflows/test.yml/badge.svg)](https://github.com/cyl121/esg-financial-rag/actions/workflows/test.yml)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-3.8--flash%20%7C%20embedding--2-4285F4?logo=google&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/UI-Tailwind%20CSS%20%7C%20FinTech-38BDF8?logo=tailwindcss&logoColor=white)

> 專為金融年報、ESG 永續報告書打造的輕量級 **混合檢索（Hybrid RAG）** 與 **防幻覺問答服務**。  
> 結合 **BM25 關鍵字 + `gemini-embedding-2` 向量語意（RRF 融合）**，並透過 **`gemini-3.8-flash` Structured Outputs 與逐字原文引用查核**，確保每一個數字與結論皆有頁碼可稽；查無依據時主動拒答，杜絕生成幻覺。

---

## 專案簡介與核心亮點

在金融財報與 ESG 永續報告問答場景中，傳統純向量 RAG 常面臨兩大痛點：**精確數字／專有名詞（如 `12,345 tCO2e`、`範疇一`）容易漏檢**，以及 **大型語言模型在原文找不到答案時傾向自行臆測（幻覺）**。本專案針對上述痛點設計了完整端對端防線：

### 1. 金融／ESG PDF 專項解析與頁碼精準保留

- 使用 `pypdf` 逐頁擷取文字並正規化多餘空白與換行，自動略過空白頁與純掃描圖片頁，不讓後續頁碼偏移。
- 採固定 **500 字切塊、100 字重疊** 策略，確保跨句數據不被截斷；每一個 `Chunk` 皆嚴格保留來源純檔名與 **1-based 對應紙本頁碼**。

### 2. BM25 + `gemini-embedding-2` 混合檢索（RRF 融合排序）

- **財報專用中英數分詞（`rank-bm25`）**：英文與數值以整詞保留（含小數、百分比與單位如 `tCO2e`），並同時索引**含千分位與去千分位**數值（如 `12,345` 與 `12345` 皆可命中）；中文則同時建立單字與相鄰雙字詞（Bigram）索引。
- **語意向量檢索（`gemini-embedding-2`）**：採用官方建議的 **768 維** 輸出與任務前綴格式（文件 `title: {檔名} | text: {內容}`、查詢 `task: question answering | query: {問題}`），經 **L2 正規化** 後以 `numpy` 內積高效計算餘弦相似度。
- **RRF（Reciprocal Rank Fusion）倒數排名融合**：以公式 `score = Σ 1 / (60 + rank)` 融合兩路候選池排名，無需調校異質分數尺度即可兼顧專有名詞命中與口語理解；若查詢時向量服務異常，系統會自動**優雅降級（Graceful Degradation）**為純 BM25 檢索，維持服務可用性。

### 3. `gemini-3.8-flash` 結構化輸出與雙重防幻覺查核

- **第一道防線（System Prompt + Structured Outputs）**：生成溫度固定設為 `0.0`，透過 `google-genai` SDK 的 `response_schema=AskResponse` 強制模型輸出標準 JSON；系統指令明確限定只能依據 `<documents>` 標籤內的原文回答，並防範文件內容夾帶的 Prompt Injection 指令。
- **第二道防線（Pydantic 驗證 + 逐字引用核對 `_verify_citations`）**：
  - `AskResponse` 驗證器強制「非拒答必有答案且至少附帶一筆引用；拒答則強制清除引用」。
  - 後端進一步核對每一筆引用的 `page` 是否真實存在於檢索切塊中，且去空白後的 `excerpt` 必須為該頁原文的**逐字子字串**。任何編造頁碼或竄改文字的引用皆會被剔除；若所有引用均未通過查核，系統立即強制改為標準拒答（`is_abstained: true`，回覆「`文件中查無相關資訊`」）。

### 4. 資安防護與工程韌性設計

- **防路徑穿越（Path Traversal）與上傳防呆**：`sanitize_filename` 與 `Chunk` 模型雙重阻擋 `/`、`\`、`..` 路徑符號；`POST /upload` 驗證 `.pdf` 副檔名、`%PDF` 檔案魔術位元組（Magic Bytes）與 1,000 頁上限，並以 **1 MB 分段讀取**嚴格控管 **10 MB 檔案上限**（超限立即中止回 `HTTP 413`），避免惡意大檔耗盡記憶體。
- **前端全面防 XSS**：前端介面所有動態文字（檔名、提問、AI 回答、引用頁碼、原文摘錄、錯誤訊息）一律透過 `document.createElement` 與 `textContent` 渲染，完全不使用 `innerHTML` 拼接外部資料。
- **429 限流長退避重試與批次節流**：`GeminiEmbedder` 以每批 **50 個切塊** 呼叫 API，多批次間自動間隔 **1 秒** 錯開請求（單批查詢不額外延遲）；若遇到 `429 / RESOURCE_EXHAUSTED` 限流，自動改用 **15 秒 → 30 秒** 長退避重試（一般暫時性錯誤維持 1 秒 → 2 秒短退避），顯著提升免費額度環境下的索引建立成功率。
- **機密隔離與乾淨錯誤回應**：API 金鑰統一由 `.env` 透過 `os.getenv("GEMINI_API_KEY")` 讀取，絕不寫死或寫入日誌（Log）；全域例外處理器與自訂例外將錯誤轉換為明確 HTTP 狀態碼（`400 / 409 / 413 / 422 / 503 / 500`），絕不外洩系統路徑或內部堆疊追蹤（Traceback）。

---

## 系統架構圖

```mermaid
flowchart TD
    subgraph UploadFlow["文件上傳與索引建立流程 (POST /upload)"]
        U1["使用者拖曳或選擇 PDF 檔案"] --> U2["安全驗證: .pdf 副檔名 / 10MB 分段上限 / 檔名路徑清理"]
        U2 --> U3["pypdf 逐頁解析與切塊 (500字, 重疊100字, 保留 1-based 頁碼)"]
        U3 --> U4["建立 BM25 關鍵字索引 (中英數分詞與千分位雙索引)"]
        U3 --> U5["gemini-embedding-2 向量化 (每批50筆, 批間1秒間隔, 429 限流 15s/30s 退避)"]
        U5 --> U6["L2 正規化並寫入 NumPy 向量矩陣"]
        U4 --> U7["執行緒鎖原子替換索引 (HybridRetriever)"]
        U6 --> U7
    end

    subgraph AskFlow["混合檢索與防幻覺問答流程 (POST /ask)"]
        Q1["使用者輸入問題與 top_k"] --> Q2["BM25 關鍵字檢索排序"]
        Q1 --> Q3["gemini-embedding-2 查詢向量與餘弦相似度排序"]
        U7 -.-> Q2
        U7 -.-> Q3
        Q2 --> Q4["RRF 倒數排名融合 (k=60) 取 Top-K 切塊"]
        Q3 --> Q4
        Q4 --> Q5["組裝標註來源與頁碼的 documents Prompt"]
        Q5 --> Q6["gemini-3.8-flash 生成 (temperature=0.0, Structured Outputs)"]
        Q6 --> Q7["雙重防幻覺查核: Pydantic 驗證 + 逐字原文與頁碼比對"]
        Q7 -- "查核通過且有依據" --> Q8["回傳 AskResponse (答案 + 頁碼與原文摘錄卡片)"]
        Q7 -- "無相關資訊或查核失敗" --> Q9["強制拒答 (is_abstained=true: 文件中查無相關資訊)"]
    end
```

---

## 介面展示

前端介面採 **Stripe / 現代 FinTech** 視覺風格與左右雙欄佈局（左欄提供 PDF 拖曳上傳、索引指標卡片與一鍵建議提問；右欄提供對話視窗、可折疊來源頁碼引用卡片與琥珀色防幻覺拒答安全提示框），並內建 **白天／深夜雙模式切換**（以 `localStorage` 自動記憶使用者偏好）與上傳中／思考中 Loading 動畫。

| 白天模式（Light Mode） | 深夜模式（Dark Mode） |
| :---: | :---: |
| ![FinRAG 白天模式介面](docs/images/demo-light.png) | ![FinRAG 深夜模式介面](docs/images/demo-dark.png) |

>

---

## 技術棧（Tech Stack）

| 類別 | 採用技術 / 套件 | 用途說明 |
| :--- | :--- | :--- |
| **後端框架** | `FastAPI`、`Uvicorn`、`python-multipart` | 高效能 Web API、檔案上傳串流處理與自動 Swagger 文件（`/docs`） |
| **生成模型** | `google-genai`（`gemini-3.8-flash`） | 依據檢索原文生成繁體中文回答，搭配 Structured Outputs 強制輸出 JSON |
| **向量模型** | `google-genai`（`gemini-embedding-2`） | 將文件切塊與問題轉為 768 維語意向量 |
| **混合檢索** | `rank-bm25`、`NumPy` | BM25Okapi 關鍵字計分、L2 正規化餘弦相似度計算與 RRF 排名融合 |
| **PDF 解析** | `pypdf` | 逐頁擷取 PDF 文字並精準保留 1-based 頁碼 |
| **資料驗證** | `Pydantic v2` | 定義 `Chunk`、`AskRequest`、`Citation`、`AskResponse` 與防幻覺驗證規則 |
| **前端介面** | `Tailwind CSS (CDN)` + 原生 JavaScript | 零建置流程的現代 FinTech 雙欄介面、日夜模式與防 XSS DOM 渲染 |
| **組態與測試** | `python-dotenv`、Python 內建 `unittest` | `.env` 環境變數載入與全離線自動化端對端測試 |

---

## API 端點一覽

| 方法與路徑 | 說明 | 關鍵回傳 / 狀態碼 |
| :--- | :--- | :--- |
| `GET /` | 現代 FinTech 前端問答介面（`static/index.html`） | `200 text/html` |
| `GET /docs` | FastAPI 互動式 Swagger API 文件 | `200 text/html` |
| `POST /upload` | 上傳 `.pdf` 檔案（上限 10 MB），解析切塊並建立混合索引 | `200`（檔名、有效頁數、切塊數）／`400`、`413`、`503` |
| `POST /ask` | 傳入 `{"question": "...", "top_k": 5}` 進行混合檢索與防幻覺問答 | `200 AskResponse`（含 `is_abstained` 與 `citations`）／`409`、`422`、`503` |

---

## 專案目錄結構

```text
fin-rag-api/
├── src/
│   ├── main.py            # FastAPI 進入點（GET /、POST /upload、POST /ask 與全域例外處理）
│   ├── schemas.py         # Pydantic 資料模型（Chunk、AskRequest、Citation、AskResponse）
│   ├── ingestion.py       # PDF 逐頁解析、檔名路徑清理與固定字數重疊切塊（保留 1-based 頁碼）
│   ├── retriever.py       # BM25 + gemini-embedding-2 混合檢索、RRF 融合與 429 限流退避重試
│   └── generator.py       # gemini-3.8-flash Structured Outputs 生成與逐字原文引用查核
├── static/
│   └── index.html         # 現代 FinTech 雙欄前端介面（日夜模式、拖曳上傳、引用卡片、拒答提示）
├── tests/
│   └── test_pipeline.py   # 全離線自動化測試（頁碼保留、429 退避、正常引用與拒答、API 端點）
├── docs/
│   ├── plan.md            # 專案實作藍圖與開發進度紀錄
│   └── images/            # README 介面展示截圖放置目錄（demo-light.png / demo-dark.png）
├── data/                  # 測試用金融／ESG PDF 放置目錄（.gitignore 已排除 *.pdf）
├── .env.example           # 環境變數設定範本
├── requirements.txt       # Python 相依套件清單
└── README.md              # 專案說明文件
```

---

## 本機快速啟動指南

### 環境需求

- **Python 3.10 以上**
- 一組有效的 **Google Gemini API Key**

### 1. 建立虛擬環境並安裝套件

**Windows（PowerShell）：**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux：**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 設定環境變數

將 `.env.example` 複製為 `.env`，並將裡面的 `your_gemini_api_key_here` 替換為您的實際 Gemini API Key：

**Windows（PowerShell）：**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux：**

```bash
cp .env.example .env
```

編輯 `.env`：

```env
GEMINI_API_KEY=您的實際金鑰
```

### 3. 啟動服務

```bash
uvicorn src.main:app --reload
```

啟動成功後，開啟瀏覽器前往：

- **現代 FinTech 前端介面**：`http://127.0.0.1:8000`
- **Swagger API 測試介面**：`http://127.0.0.1:8000/docs`

> **Windows 連接埠被佔用提示**：若啟動時遇到 `8000` 埠已被其他程式佔用（例如出現 `WinError 10013` 或 `10048` 錯誤），請改用 `--port 8001` 啟動：
>
> ```powershell
> uvicorn src.main:app --reload --port 8001
> ```
>
> 啟動後改開啟 `http://127.0.0.1:8001` 與 `http://127.0.0.1:8001/docs` 即可。

### 4. 執行自動化測試

本專案使用 Python 內建 `unittest`，全數 10 項測試皆採**記憶體內建 PDF 與離線模擬函式**，不讀取 `.env`、不消耗任何 Gemini API 額度：

```bash
python -m unittest -v tests/test_pipeline.py
```

或直接執行腳本：

```bash
python tests/test_pipeline.py
```
