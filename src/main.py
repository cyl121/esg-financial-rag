"""fin-rag-api 的 FastAPI 進入點（系統的「服務櫃台」）。

這支程式負責接收外部的 HTTP 請求，並把工作分派給各模組：
GET / 提供現代 FinTech 前端操作介面（static/index.html），
/upload 交給 ingestion（解析 PDF）與 retriever（建立索引），
/ask 交給 retriever（找相關段落）與 generator（產生防幻覺回答）。
同時把各模組的錯誤轉成清楚的 HTTP 狀態碼，不讓內部錯誤細節外洩給使用者。

啟動方式：uvicorn src.main:app --reload
"""

import logging
from pathlib import Path

from dotenv import load_dotenv

# 啟動時統一載入 .env：必須放在其他模組使用環境變數之前執行。
# 程式只透過 os.getenv 取用其中的值，不會印出或記錄 .env 的內容；
# load_dotenv 預設不會覆蓋系統中已存在的同名環境變數。
load_dotenv()

from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.generator import GeminiGenerator, GeneratorError  # noqa: E402
from src.ingestion import IngestionError, parse_pdf_bytes, sanitize_filename  # noqa: E402
from src.retriever import HybridRetriever, RetrieverError  # noqa: E402
from src.schemas import AskRequest, AskResponse  # noqa: E402

# 設定 Log 格式，讓各模組的 logger.info / warning 能顯示在終端機上
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 上傳檔案大小上限：10MB
READ_BLOCK_BYTES = 1024 * 1024  # 每次只讀 1MB，邊讀邊檢查大小，超過上限就立刻停止
# 前端單頁介面路徑：以本檔案位置往上一層找 static/index.html，確保從任何資料夾啟動都能找到
INDEX_HTML_PATH = Path(__file__).resolve().parent.parent / "static" / "index.html"

app = FastAPI(
    title="fin-rag-api",
    description="金融 / ESG 文件混合檢索與防幻覺問答服務",
    version="0.1.0",
)

# 全服務共用一組檢索器與產生器（建立時不會連線，第一次真正使用時才讀取金鑰）
retriever = HybridRetriever()
generator = GeminiGenerator()


class UploadResponse(BaseModel):
    """/upload 端點的回應格式。

    欄位：
        filename：清理後的檔名（不含路徑）。
        num_chunks：這份 PDF 被切成幾塊。
        num_pages_with_text：有成功抽出文字的頁數（空白頁、純圖片頁不算）。
        message：給使用者看的處理結果說明。
    """

    filename: str
    num_chunks: int = Field(..., ge=0)
    num_pages_with_text: int = Field(..., ge=0)
    message: str


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """最後一道防線：攔截所有沒被處理到的例外。

    輸入：request 為發生錯誤的請求；exc 為例外物件。
    回傳：統一的 500 錯誤回應。
    為什麼：避免 Python 堆疊追蹤（含伺服器路徑等內部資訊）直接回傳給使用者。
    """
    # 只記錄錯誤類型與請求路徑，不記錄可能含有使用者資料的完整訊息
    logger.error("未預期錯誤：%s（%s）", type(exc).__name__, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "伺服器發生未預期錯誤，請稍後再試"})


def _read_upload_limited(file: UploadFile) -> bytes:
    """分段讀取上傳檔案，超過 MAX_UPLOAD_BYTES 就中止。

    輸入：file 為 FastAPI 的上傳檔案物件。
    回傳：完整的檔案位元組。
    例外：檔案超過上限時拋出 HTTP 413；讀取失敗時拋出 HTTP 400。
    為什麼：若一次 read() 整個檔案，惡意上傳超大檔會把伺服器記憶體吃光。
    """
    buffer = bytearray()
    try:
        while True:
            block = file.file.read(READ_BLOCK_BYTES)
            if not block:
                break  # 讀到檔案結尾
            buffer.extend(block)
            if len(buffer) > MAX_UPLOAD_BYTES:
                # 一超過上限就停止讀取，不再浪費記憶體與時間
                raise HTTPException(status_code=413, detail="檔案超過 10MB 上限")
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("讀取上傳檔案失敗：%s", type(exc).__name__)
        raise HTTPException(status_code=400, detail="無法讀取上傳的檔案") from None
    return bytes(buffer)


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """回傳現代 FinTech 前端介面（static/index.html）。

    回傳：static/index.html 的檔案回應（保留 /docs 供開發者測試 API）。
    例外：若前端檔案遺失則回傳 HTTP 404，不暴露伺服器內部路徑。
    """
    # 防呆：檔案不存在時回傳友善 404，避免直接噴出系統路徑
    if not INDEX_HTML_PATH.is_file():
        raise HTTPException(status_code=404, detail="找不到前端介面檔案")
    return FileResponse(INDEX_HTML_PATH, media_type="text/html; charset=utf-8")


@app.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(..., description="要上傳的 PDF 檔案（上限 10MB）")) -> UploadResponse:
    """上傳一份 PDF，解析後建立檢索索引。

    輸入：file 為使用者上傳的 PDF 檔案。
    回傳：UploadResponse（檔名、切塊數、有文字的頁數）。
    注意：目前每次上傳都會「取代」先前的索引，也就是只針對最新上傳的那份文件問答。

    這裡刻意用一般 def（不是 async def）：PDF 解析與 Embedding API 呼叫都很耗時，
    FastAPI 會把一般函式放到背景執行緒執行，才不會卡住其他請求。
    """
    # 只保留純檔名，防止路徑穿越（Path Traversal），例如 "../../etc/passwd.pdf"
    filename = sanitize_filename(file.filename or "")
    # 第一關：副檔名必須是 .pdf（不分大小寫）；檔案內容是否真的是 PDF 由 ingestion 再檢查
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只接受 .pdf 檔案")

    # 第二關：若瀏覽器有提供檔案大小，先快速擋掉明顯過大的檔案，省下讀取時間
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="檔案超過 10MB 上限")

    data = _read_upload_limited(file)

    try:
        chunks = parse_pdf_bytes(data, filename)
    except IngestionError as exc:
        # IngestionError 的訊息本來就設計成可安全顯示給使用者
        raise HTTPException(status_code=400, detail=str(exc)) from None

    try:
        retriever.build_index(chunks)
    except RetrieverError as exc:
        # 建立索引失敗多半是 Embedding 服務暫時無法使用，回 503 表示「稍後再試」
        raise HTTPException(status_code=503, detail=str(exc)) from None

    # 用 set 計算不重複的頁碼數量，得到「有文字的頁數」
    num_pages = len({c.page for c in chunks})
    return UploadResponse(
        filename=filename,
        num_chunks=len(chunks),
        num_pages_with_text=num_pages,
        message="上傳成功，已建立索引，可以開始提問",
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """針對已上傳的文件提問。

    輸入：request 為 AskRequest（問題與 top_k），格式由 Pydantic 自動驗證，
          不合格（例如空問題、top_k 超出範圍）會自動回 422。
    回傳：AskResponse（答案、是否拒答、引用頁碼與原文摘錄）。

    同樣使用一般 def，讓耗時的 API 呼叫在背景執行緒中執行。
    """
    # 還沒上傳任何文件就提問 → 回 409（目前狀態無法處理此請求）
    if not retriever.is_ready:
        raise HTTPException(status_code=409, detail="尚未建立索引，請先上傳文件")

    try:
        chunks = retriever.search(request.question, request.top_k)
    except RetrieverError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    try:
        return generator.generate(request.question, chunks)
    except GeneratorError as exc:
        # 生成失敗多半是 API 服務或金鑰設定問題，回 503 表示服務暫時無法使用
        raise HTTPException(status_code=503, detail=str(exc)) from None
