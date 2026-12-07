# 實作計畫：fin-rag-api（金融文件混合檢索與防幻覺 RAG 服務）

- **狀態**：待執行
- **最後更新**：2026-12-07
- **負責模型**：規劃 (Gemini Pro) / 實作與資安檢查 (Claude 桌面端) / 寫入與測試 (Antigravity - Gemini)

---

## 1. 任務目標 (Objective)

建立一個可運行的 FastAPI 後端服務，支援上傳金融/ESG PDF 文件並進行問答。系統透過「BM25 關鍵字 + 向量語意」混合檢索提升財報專有名詞與數字的命中率，並透過 Pydantic 強制輸出「答案、引用頁碼、原文摘錄」，若文件中無相關資訊則強制拒答以防止幻覺。

- 目標：完成從 PDF 解析、混合檢索、防幻覺生成到 FastAPI 端點的完整 MVP 管線。
- 預期產出：可在本機啟動的 FastAPI 服務（含 `/upload` 與 `/ask` 端點）與基礎測試腳本。

---

## 2. 檔案異動範圍與紅線 (Scope & Constraints)

- **允許新增的檔案**：
  - `requirements.txt`
  - `src/schemas.py`（Pydantic 資料模型定義）
  - `src/ingestion.py`（PDF 解析與保留頁碼切塊）
  - `src/retriever.py`（BM25 + Gemini Embedding 混合檢索與 RRF 排序）
  - `src/generator.py`（Gemini 防幻覺回答生成）
  - `src/main.py`（FastAPI 進入點與路由）
  - `tests/test_pipeline.py`（端對端測試）
  - `static/index.html`（現代 FinTech 前端介面
- **允許修改的檔案**：
  - 僅限上述新增檔案。
- **禁止動到的檔案 / 資料夾（紅線）**：
  - `.env`、`AI_RULES.md`、`tests/test_api.py`、`data/` 內的原始檔案。
- **技術與套件限制**：
  - 使用已驗證可連通的 `google-genai` SDK，**生成模型固定使用 `gemini-3.8-flash`**，**向量模型固定使用 `gemini-embedding-2`**。
  - 僅新增以下輕量套件至 `requirements.txt`：`fastapi`、`uvicorn`、`python-multipart`、`pypdf`、`rank-bm25`、`numpy`、`pydantic`、`python-dotenv`、`google-genai`。

---

## 3. 實作步驟 (Step-by-Step)
>
> 請由上到下依序執行，每完成一步即停下回報並打勾。

- [x] **Step 1：建立套件清單與資料模型（`requirements.txt`、`src/schemas.py`）**
  - 具體做法：建立 `requirements.txt`；在 `src/schemas.py` 用 Pydantic 定義 `Chunk`（含 `text`, `page`, `source`）、`AskRequest`（`question`, `top_k`）與 `AskResponse`（`answer`, `is_abstained`, `citations` 列表含頁碼與原文摘錄）。
  - 涉及檔案：`requirements.txt`、`src/schemas.py`

- [x] **Step 2：PDF 解析與頁碼切塊（`src/ingestion.py`）**
  - 具體做法：使用 `pypdf` 逐頁讀取 PDF，將每頁文字依固定字數（例如 500 字、重疊 100 字）切塊，並確保每個 `Chunk` 都精準保留來源檔名與頁碼（1-based）。需處理空白頁與檔案毀損例外。
  - 涉及檔案：`src/ingestion.py`

- [x] **Step 3：混合檢索核心（`src/retriever.py`）**
  - 具體做法：實作 `HybridRetriever` 類別。同時建立 BM25 索引（以簡單中英文分詞處理）與向量索引（呼叫 Gemini Embedding API 並以 `numpy` 計算餘弦相似度）。查詢時以 RRF（Reciprocal Rank Fusion）合併兩者分數，回傳前 `top_k` 個 `Chunk`。
  - 涉及檔案：`src/retriever.py`

- [x] **Step 4：防幻覺生成模組（`src/generator.py`）**
  - 具體做法：將檢索到的 `Chunk` 連同頁碼組裝成 Prompt，呼叫 `gemini-3.8-flash` 並使用 Structured Outputs 對應 `AskResponse`。Prompt 必須嚴格規定：「僅能依據提供的原文回答；若原文無答案，必須將 `is_abstained` 設為 `True` 並回覆『文件中查無相關資訊』」。
  - 涉及檔案：`src/generator.py`

- [x] **Step 5：FastAPI 後端服務（`src/main.py`）**
  - 具體做法：建立 FastAPI 應用程式，啟動時統一呼叫 `load_dotenv()` 載入環境變數，並串接 Step 2 ~ Step 4 的模組。
    - `POST /upload`：只接受 `.pdf` 副檔名、檔案大小上限 10MB（分段讀取，超過即中止，避免記憶體耗盡），檔名只保留純檔名以防路徑穿越；解析切塊後建立混合檢索索引。
    - `POST /ask`：接收 `AskRequest`，先以混合檢索取得 `top_k` 個切塊，再交由生成模組回答，回傳 `AskResponse`。
    - 錯誤處理：將各模組例外轉為清楚的 HTTP 狀態碼（400 / 409 / 413 / 503 / 500），不暴露內部堆疊追蹤。
  - 涉及檔案：`src/main.py`

- [x] **Step 6：基礎測試腳本（`tests/test_pipeline.py`）**
  - 具體做法：撰寫測試腳本，驗證：(1) 切塊功能是否正確保留頁碼；(2) 針對文件內容提問能回傳帶頁碼的答案；(3) 針對文件外無關問題（例如「明天台北天氣如何？」）能正確觸發拒答（`is_abstained == True`）。
  - 涉及檔案：`tests/test_pipeline.py`

---

## 4. 資安與防呆檢核 (Security & Quality Checklist)

- [ ] **敏感資訊隔離**：`GEMINI_API_KEY` 統一由 `.env` 透過 `os.getenv` 讀取，絕無寫死在程式碼中。
- [ ] **檔案上傳安全**：`/upload` 端點嚴格驗證副檔名為 `.pdf` 並限制檔案大小，避免路徑穿越（Path Traversal）或記憶體耗盡。
- [ ] **錯誤處理**：所有外部 API 呼叫與 PDF 讀取皆有 `try-except`，回傳清楚的 HTTP 狀態碼，不將系統內部堆疊追蹤直接暴露給使用者。

---

## 5. 驗收標準 (Acceptance Criteria)

1. 執行 `pip install -r requirements.txt` 無報錯。
2. 執行 `uvicorn src.main:app --reload` 可正常啟動服務，且瀏覽器開啟 `http://127.0.0.1:8000/docs` 可看到 Swagger 介面。
3. 上傳任一份金融/ESG PDF（放於 `data/` 供測試）後，問文件內問題能回傳正確答案與頁碼；問文件外問題會正確拒答。

---

## 6. 執行紀錄與卡關回報 (由 Antigravity 填寫)

- **完成進度**：Step 1 ~ Step 7 已全部完成（含 `static/index.html` 現代 FinTech 日夜雙模式介面與 `src/main.py` `GET /` 路由）；已通過離線路由檢查（`GET /` 與 `GET /docs`）與 `tests/test_pipeline.py` 10 項離線測試（未讀取 `.env` 或呼叫真實 API）。
- **遇到的問題 / 需人類確認的事項**：
  - （Step 3 回報時發現）第 3 節有兩個重複的 Step 4（`gemini-3.5-flash-lite` 與 `gemini-3.8-flash`）。
    - ✅ 已解決（2026-12-07）：依使用者指示保留 `gemini-3.8-flash` 版本，已刪除重複段落。
  - （Step 4 回報時發現）第 3 節缺少 Step 5（`src/main.py`）。
    - ✅ 已解決（2026-12-07）：依使用者指示補回 Step 5（FastAPI 後端服務）。

- [x] **Step 7：現代 FinTech 前端介面（`static/index.html` 與 `src/main.py`）**
  - **視覺風格**：臨摹 Stripe / 現代 FinTech 風格，使用 Tailwind CSS CDN 與原生 JavaScript（不引入 Node.js 建置流程）。
  - **日夜雙模式（Light / Dark Mode）**：
    - 右上角提供切換按鈕，並以 `localStorage` 記住使用者偏好。
    - **白天模式**：清爽灰白底（`#F6F9FC`）、純白卡片、深海藍主色（`#0A2540`）搭配金融藍按鈕（`#635BFF` 或 `#0F62FE`）。
    - **深夜模式**：深岩灰底（`#0B1120`）、微光細邊框（`#1E293B`）、高對比文字與柔和藍綠高亮。
  - **操作流程（左右雙欄）**：
    - **左欄（文件管理）**：拖曳／點擊上傳 PDF（顯示 10MB 限制）、上傳進度與狀態卡片（檔名、有效頁數、切塊數）、一鍵點擊的「建議提問」晶片按鈕。
    - **右欄（問答與引用）**：乾淨的對話視窗、回答下方以折疊或獨立卡片顯示「來源頁碼與原文摘錄」；若 `is_abstained == true`，改以琥珀色／安全提示框標示「文件中查無相關資訊」。
  - **後端對接**：在 `src/main.py` 新增 `GET /` 路由回傳 `static/index.html`，保留 `/docs` 供開發者測試。
