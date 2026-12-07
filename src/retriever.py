"""混合檢索核心：BM25 關鍵字 + Gemini Embedding 向量語意，以 RRF 融合排序。

這支程式是系統的「搜尋引擎」：收到使用者問題後，從所有 PDF 切塊中找出最相關的
幾段交給生成模組。它同時用「關鍵字比對」與「語意相似度」兩種方式搜尋，
再把兩邊的排名合併，兼顧財報數字的精準命中與口語提問的理解能力。

- BM25：簡易中英文分詞（英文/數字整詞、中文單字 + 雙字詞），
  提升財報專有名詞與數字的命中率。
- 向量：gemini-embedding-2，以 numpy 計算餘弦相似度。
  依官方建議，文件用 "title: {檔名} | text: {內容}"，
  查詢用 "task: question answering | query: {問題}" 的前綴格式
  （gemini-embedding-2 不支援 task_type 參數）。
- RRF：score = sum(1 / (rrf_k + rank))，rank 從 1 起算。

金鑰一律透過 os.getenv("GEMINI_API_KEY") 讀取，程式內不寫死、不記錄。
"""

import logging
import os
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.schemas import Chunk

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 768                       # 官方建議值之一（768 / 1536 / 3072）
EMBED_BATCH_SIZE = 50                     # 每次 API 請求的切塊數
EMBED_BATCH_DELAY = 1.0                   # 批次之間的等待秒數，避免免費額度瞬間觸發限流
EMBED_MAX_RETRIES = 3                     # API 偶發失敗時最多重試幾次
EMBED_RATE_LIMIT_BACKOFFS = (15.0, 30.0)  # 遇到 429 限流時的重試等待秒數（第 1 次 15 秒、第 2 次 30 秒）
RRF_K = 60                                # RRF 公式的平滑常數，60 是論文與業界最常用的預設值
MAX_TOP_K = 20                            # 一次最多回傳幾個切塊（與 schemas.py 一致）

# 英文單字 / 數字（含 1,234.5、12.3%、tCO2e 這類）
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?")
# CJK 統一漢字（含擴充 A 區與相容漢字），用來抓出「一整串連續的中文字」
_CJK_RUN_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]+")

# 型別別名：「輸入一串文字、回傳向量矩陣」的函式，方便測試時注入假的向量函式
EmbedFn = Callable[[List[str]], np.ndarray]


class RetrieverError(Exception):
    """檢索失敗時拋出；訊息可安全回傳給使用者。

    錯誤訊息不含金鑰、路徑或內部堆疊，可以直接顯示在 API 回應裡。
    """


def tokenize(text: str) -> List[str]:
    """簡易中英文分詞：英文/數字整詞，中文取單字與相鄰雙字詞。

    輸入：text 為任意文字（切塊內容或使用者問題）。
    回傳：切好的詞（token）列表，供 BM25 計算關鍵字分數。
    例如「碳排放 12,345 tCO2e」→ ["12,345", "12345", "tco2e", "碳", "排", "放", "碳排", "排放"]
    """
    # 全部轉小寫，讓 "ESG" 與 "esg" 視為同一個詞
    text = (text or "").lower()
    tokens: List[str] = []
    for tok in _ASCII_TOKEN_RE.findall(text):
        tokens.append(tok)
        # 同時加入去除千分位的數字，讓 "12,345" 與 "12345" 都能命中
        if "," in tok:
            tokens.append(tok.replace(",", ""))
    for run in _CJK_RUN_RE.findall(text):
        # 中文沒有空格分詞，所以同時加入「單字」與「相鄰兩字」：
        # 單字提高召回率，雙字詞（如「營收」）讓完整詞彙命中時分數更高
        tokens.extend(run)
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """把每一列向量的長度縮放成 1（L2 正規化）。

    輸入：matrix 為二維矩陣，每一列是一個向量。
    回傳：正規化後的矩陣。長度皆為 1 後，兩向量的內積就等於餘弦相似度。
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # 防呆：全零向量長度為 0，若直接相除會出現除以零，所以改成除以 1
    norms[norms == 0] = 1.0
    return matrix / norms


def _is_rate_limit_error(exc: Exception) -> bool:
    """判斷例外是否屬於 429 請求過多（Rate Limit / RESOURCE_EXHAUSTED）錯誤。

    輸入：exc 為呼叫 API 時捕獲的例外物件。
    回傳：True 表示遇到限流，應改用較長的退避時間等待後重試；False 表示一般錯誤。
    """
    # google-genai 的 ClientError 會把 HTTP 狀態碼放在 code，其他 HTTP 套件可能放在 status_code
    if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
        return True
    # Google API 限流時的標準錯誤狀態字樣為 RESOURCE_EXHAUSTED
    if str(getattr(exc, "status", "") or "").upper() == "RESOURCE_EXHAUSTED":
        return True
    # 防呆保底：若例外來自底層包裝，透過文字檢查是否含 429 或 RESOURCE_EXHAUSTED（僅供內部判斷，不寫入 Log）
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


class GeminiEmbedder:
    """gemini-embedding-2 的薄封裝；延遲建立 client，並做批次與重試。

    負責把文字轉成向量（一串數字），語意越接近的文字，向量方向也越接近。
    """

    def __init__(self, model: str = EMBEDDING_MODEL, dim: int = EMBEDDING_DIM):
        """初始化向量模型設定。

        輸入：model 為模型名稱；dim 為輸出向量的維度。
        注意：這裡不马上連線，等第一次真的需要時才建立 client。
        """
        self.model = model
        self.dim = dim
        self._client = None  # 延遲建立：匯入模組或離線測試時不會因沒有金鑰而報錯

    def _get_client(self):
        """取得（必要時建立）Gemini client。

        回傳：genai.Client 物件；未設定金鑰或建立失敗時拋出 RetrieverError。
        """
        if self._client is None:
            # 金鑰一律從環境變數讀取，絕不寫死在程式碼裡
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RetrieverError("伺服器未設定 GEMINI_API_KEY 環境變數")
            try:
                # 在函式內才匯入，讓沒裝 SDK 的離線測試環境也能匯入本模組
                from google import genai
                self._client = genai.Client(api_key=api_key)
            except Exception as exc:
                # 只記錄錯誤類型，避免錯誤訊息中夥帶金鑰等敏感資訊
                logger.error("建立 Gemini client 失敗：%s", type(exc).__name__)
                raise RetrieverError("無法初始化向量模型服務") from None
        return self._client

    def embed(self, texts: List[str]) -> np.ndarray:
        """把一串文字轉成向量。

        輸入：texts 為文字列表。
        回傳：形狀為（文字數, dim）的 numpy 矩陣，第 i 列對應第 i 段文字。
        """
        # 防呆：沒有文字就不呼叫 API，直接回傳空矩陣（省錢也避免 API 報錯）
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        from google.genai import types

        client = self._get_client()
        config = types.EmbedContentConfig(output_dimensionality=self.dim)
        vectors: List[List[float]] = []

        # 分批送出：一次送太多會超過 API 單次請求上限
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            # 從第 2 批開始先短暫等待，將請求錯開，避免免費額度瞬間超限（單批查詢不會多等）
            if start > 0 and EMBED_BATCH_DELAY > 0:
                time.sleep(EMBED_BATCH_DELAY)
            batch = texts[start:start + EMBED_BATCH_SIZE]
            # 每段文字各自包成 Content，才會得到「每段一個」向量（而非聚合成一個）
            contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in batch]
            vectors.extend(self._embed_batch(client, contents, config, len(batch)))

        return np.asarray(vectors, dtype=np.float32)

    def _embed_batch(self, client, contents, config, expected: int) -> List[List[float]]:
        """送出一批 Embedding 請求，失敗時自動重試。

        輸入：client 為 Gemini client；contents 為這批文字；config 為向量設定；
              expected 為預期回傳的向量數量。
        回傳：向量列表；重試全部失敗時拋出 RetrieverError。
        """
        last_exc: Optional[Exception] = None
        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            try:
                result = client.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
                embeddings = result.embeddings or []
                # 防呆：回傳數量對不上時若硬用，切塊與向量會錯位，檢索結果會全部亂掉
                if len(embeddings) != expected:
                    raise RetrieverError("向量模型回傳數量不符")
                return [list(e.values) for e in embeddings]
            except RetrieverError:
                raise  # 資料錯誤重試也沒用，直接往外拋
            except Exception as exc:
                last_exc = exc
                is_rate_limit = _is_rate_limit_error(exc)
                if attempt < EMBED_MAX_RETRIES:
                    if is_rate_limit:
                        # 遇到 429 限流需要較長冷卻時間（依序等 15 秒、30 秒），讓配額視窗恢復
                        backoff_idx = min(attempt - 1, len(EMBED_RATE_LIMIT_BACKOFFS) - 1)
                        wait_seconds = EMBED_RATE_LIMIT_BACKOFFS[backoff_idx]
                        logger.warning(
                            "Embedding 遇到 429 限流（第 %d/%d 次），等待 %.0f 秒後重試：%s",
                            attempt, EMBED_MAX_RETRIES, wait_seconds, type(exc).__name__,
                        )
                    else:
                        # 一般暫時性錯誤維持短指數退避：依序等 1、2 秒再重試，給伺服器喘息時間
                        wait_seconds = 2 ** (attempt - 1)
                        logger.warning(
                            "Embedding 呼叫失敗（第 %d/%d 次），等待 %.0f 秒後重試：%s",
                            attempt, EMBED_MAX_RETRIES, wait_seconds, type(exc).__name__,
                        )
                    time.sleep(wait_seconds)
                else:
                    logger.warning(
                        "Embedding 呼叫失敗（第 %d/%d 次）：%s",
                        attempt, EMBED_MAX_RETRIES, type(exc).__name__,
                    )
        logger.error("Embedding 重試後仍失敗：%s", type(last_exc).__name__)
        if last_exc is not None and _is_rate_limit_error(last_exc):
            raise RetrieverError("向量模型觸發請求上限（429 限流），重試後仍失敗，請稍後再試") from None
        raise RetrieverError("向量模型服務暫時無法使用，請稍後再試") from None


class HybridRetriever:
    """BM25 + 向量的混合檢索器，以 RRF 融合結果。

    使用方式：先呼叫 build_index() 建立索引，之後用 search() 查詢。
    """

    def __init__(
        self,
        embed_fn: Optional[EmbedFn] = None,
        rrf_k: int = RRF_K,
    ):
        """初始化檢索器。

        輸入：
            embed_fn：文字轉向量的函式；不給就用 Gemini。
            rrf_k：RRF 公式的平滑常數。
        """
        # embed_fn 可注入假的向量函式供離線測試；預設使用 Gemini
        self._embed_fn: EmbedFn = embed_fn or GeminiEmbedder().embed
        self.rrf_k = rrf_k
        # 執行緒鎖：防止「一邊重建索引、一邊有人查詢」時讀到不一致的資料
        self._lock = threading.Lock()
        self._chunks: List[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._vectors: Optional[np.ndarray] = None

    @property
    def is_ready(self) -> bool:
        """索引是否已建好、可以查詢（回傳 True / False）。"""
        return bool(self._chunks) and self._bm25 is not None and self._vectors is not None

    @property
    def size(self) -> int:
        """目前索引中的切塊數量。"""
        return len(self._chunks)

    @staticmethod
    def _doc_text(chunk: Chunk) -> str:
        """把切塊包成 gemini-embedding-2 建議的「文件」格式，提高向量品質。"""
        return f"title: {chunk.source} | text: {chunk.text}"

    @staticmethod
    def _query_text(question: str) -> str:
        """把問題包成 gemini-embedding-2 建議的「問答查詢」格式。"""
        return f"task: question answering | query: {question}"

    def build_index(self, chunks: Sequence[Chunk]) -> None:
        """建立（取代）BM25 與向量索引。

        輸入：chunks 為所有要被搜尋的切塊。
        回傳：無；內容為空或向量數量不符時拋出 RetrieverError。
        """
        chunks = list(chunks or [])
        if not chunks:
            raise RetrieverError("沒有可建立索引的內容")

        # 切不出任何詞的切塊補一個佔位詞，避免 BM25 遇到空文件出錯，也保持索引順序一致
        tokenized = [tokenize(c.text) or ["<empty>"] for c in chunks]
        bm25 = BM25Okapi(tokenized)

        vectors = self._embed_fn([self._doc_text(c) for c in chunks])
        vectors = np.asarray(vectors, dtype=np.float32)
        # 防呆：必須是二維矩陣，且「一個切塊對一個向量」
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise RetrieverError("向量索引建立失敗：向量數量與切塊數不符")
        vectors = _l2_normalize(vectors)  # 先正規化，查詢時用內積就能快速算出餘弦相似度

        # 全部建好後才一次替換，避免查詢讀到半成品
        with self._lock:
            self._chunks = chunks
            self._bm25 = bm25
            self._vectors = vectors
        logger.info("索引建立完成：%d 個切塊", len(chunks))

    def _bm25_ranking(self, bm25: BM25Okapi, question: str, limit: int) -> List[int]:
        """用 BM25 關鍵字分數排序。

        輸入：bm25 為索引；question 為問題；limit 為最多取幾筆。
        回傳：依分數高到低排列的切塊編號列表（完全沒命中的不列入）。
        """
        tokens = tokenize(question)
        if not tokens:
            return []
        scores = bm25.get_scores(tokens)
        order = np.argsort(-scores)[:limit]  # 加負號再排序 = 由高到低排
        # 分數為 0 代表一個關鍵字都沒命中，不應參與排名
        return [int(i) for i in order if scores[i] > 0]

    def _vector_ranking(self, vectors: np.ndarray, question: str, limit: int) -> List[int]:
        """用向量餘弦相似度排序。

        輸入：vectors 為已正規化的文件向量；question 為問題；limit 為最多取幾筆。
        回傳：依相似度高到低排列的切塊編號列表；向量服務失敗時回傳空列表。
        """
        try:
            q = np.asarray(self._embed_fn([self._query_text(question)]), dtype=np.float32)
        except RetrieverError as exc:
            # 查詢向量失敗時降級為純 BM25，服務不中斷
            logger.warning("查詢向量失敗，降級為純 BM25：%s", exc)
            return []
        # 防呆：查詢向量必須剛好一筆、且維度跟文件向量一樣，否則無法相乘
        if q.ndim != 2 or q.shape[0] != 1 or q.shape[1] != vectors.shape[1]:
            logger.warning("查詢向量維度不符，降級為純 BM25")
            return []
        q = _l2_normalize(q)[0]
        sims = vectors @ q  # 已正規化，內積即餘弦相似度
        return [int(i) for i in np.argsort(-sims)[:limit]]

    def search(self, question: str, top_k: int = 5) -> List[Chunk]:
        """混合檢索，回傳 RRF 分數最高的 top_k 個 Chunk。

        輸入：question 為使用者問題；top_k 為要回傳幾個切塊（1 ~ MAX_TOP_K）。
        回傳：最相關的 Chunk 列表（由最相關排到較不相關）。
        例外：問題為空、top_k 超出範圍或尚未建立索引時拋出 RetrieverError。
        """
        question = (question or "").strip()
        if not question:
            raise RetrieverError("問題不可為空")
        if not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise RetrieverError(f"top_k 必須介於 1 與 {MAX_TOP_K} 之間")

        # 在鎖內一次拿到三份資料的「同一版本」，之後就算索引被重建也不影響這次查詢
        with self._lock:
            chunks, bm25, vectors = self._chunks, self._bm25, self._vectors
        if not chunks or bm25 is None or vectors is None:
            raise RetrieverError("尚未建立索引，請先上傳文件")

        # 各路取較大的候選池再融合
        # （至少 20 筆或 top_k 的 4 倍，但不超過切塊總數），讓兩邊的排名有足夠交集
        pool = min(len(chunks), max(top_k * 4, 20))
        rankings = [
            self._bm25_ranking(bm25, question, pool),
            self._vector_ranking(vectors, question, pool),
        ]

        # RRF（Reciprocal Rank Fusion）：每個切塊在每一路的得分 = 1 / (rrf_k + 名次)，
        # 再把兩路分數相加。只看「名次」不看原始分數，
        # 所以不必煩惱 BM25 分數與餘弦相似度的量級不同；兩邊都排前面的切塊會勝出。
        fused: Dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        # 依融合後總分由高到低排序，取前 top_k 名
        best = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
        return [chunks[i] for i in best]
