"""混合檢索核心：BM25 關鍵字 + Gemini Embedding 向量語意，以 RRF 融合排序。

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
EMBEDDING_DIM = 768          # 官方建議值之一（768 / 1536 / 3072）
EMBED_BATCH_SIZE = 50        # 每次 API 請求的切塊數
EMBED_MAX_RETRIES = 3
RRF_K = 60
MAX_TOP_K = 20

# 英文單字 / 數字（含 1,234.5、12.3%、tCO2e 這類）
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?")
# CJK 統一漢字
_CJK_RUN_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]+")

EmbedFn = Callable[[List[str]], np.ndarray]


class RetrieverError(Exception):
    """檢索失敗時拋出；訊息可安全回傳給使用者。"""


def tokenize(text: str) -> List[str]:
    """簡易中英文分詞：英文/數字整詞，中文取單字與相鄰雙字詞。"""
    text = (text or "").lower()
    tokens: List[str] = []
    for tok in _ASCII_TOKEN_RE.findall(text):
        tokens.append(tok)
        # 同時加入去除千分位的數字，讓 "12,345" 與 "12345" 都能命中
        if "," in tok:
            tokens.append(tok.replace(",", ""))
    for run in _CJK_RUN_RE.findall(text):
        tokens.extend(run)
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class GeminiEmbedder:
    """gemini-embedding-2 的薄封裝；延遲建立 client，並做批次與重試。"""

    def __init__(self, model: str = EMBEDDING_MODEL, dim: int = EMBEDDING_DIM):
        self.model = model
        self.dim = dim
        self._client = None

    def _get_client(self):
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RetrieverError("伺服器未設定 GEMINI_API_KEY 環境變數")
            try:
                from google import genai
                self._client = genai.Client(api_key=api_key)
            except Exception as exc:
                logger.error("建立 Gemini client 失敗：%s", type(exc).__name__)
                raise RetrieverError("無法初始化向量模型服務") from None
        return self._client

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        from google.genai import types

        client = self._get_client()
        config = types.EmbedContentConfig(output_dimensionality=self.dim)
        vectors: List[List[float]] = []

        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start:start + EMBED_BATCH_SIZE]
            # 每段文字各自包成 Content，才會得到「每段一個」向量（而非聚合成一個）
            contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in batch]
            vectors.extend(self._embed_batch(client, contents, config, len(batch)))

        return np.asarray(vectors, dtype=np.float32)

    def _embed_batch(self, client, contents, config, expected: int) -> List[List[float]]:
        last_exc: Optional[Exception] = None
        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            try:
                result = client.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
                embeddings = result.embeddings or []
                if len(embeddings) != expected:
                    raise RetrieverError("向量模型回傳數量不符")
                return [list(e.values) for e in embeddings]
            except RetrieverError:
                raise
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Embedding 呼叫失敗（第 %d/%d 次）：%s",
                    attempt, EMBED_MAX_RETRIES, type(exc).__name__,
                )
                if attempt < EMBED_MAX_RETRIES:
                    time.sleep(2 ** (attempt - 1))
        logger.error("Embedding 重試後仍失敗：%s", type(last_exc).__name__)
        raise RetrieverError("向量模型服務暫時無法使用，請稍後再試")


class HybridRetriever:
    """BM25 + 向量的混合檢索器，以 RRF 融合結果。"""

    def __init__(
        self,
        embed_fn: Optional[EmbedFn] = None,
        rrf_k: int = RRF_K,
    ):
        # embed_fn 可注入假的向量函式供離線測試；預設使用 Gemini
        self._embed_fn: EmbedFn = embed_fn or GeminiEmbedder().embed
        self.rrf_k = rrf_k
        self._lock = threading.Lock()
        self._chunks: List[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._vectors: Optional[np.ndarray] = None

    @property
    def is_ready(self) -> bool:
        return bool(self._chunks) and self._bm25 is not None and self._vectors is not None

    @property
    def size(self) -> int:
        return len(self._chunks)

    @staticmethod
    def _doc_text(chunk: Chunk) -> str:
        return f"title: {chunk.source} | text: {chunk.text}"

    @staticmethod
    def _query_text(question: str) -> str:
        return f"task: question answering | query: {question}"

    def build_index(self, chunks: Sequence[Chunk]) -> None:
        """建立（取代）BM25 與向量索引。"""
        chunks = list(chunks or [])
        if not chunks:
            raise RetrieverError("沒有可建立索引的內容")

        tokenized = [tokenize(c.text) or ["<empty>"] for c in chunks]
        bm25 = BM25Okapi(tokenized)

        vectors = self._embed_fn([self._doc_text(c) for c in chunks])
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise RetrieverError("向量索引建立失敗：向量數量與切塊數不符")
        vectors = _l2_normalize(vectors)

        # 全部建好後才一次替換，避免查詢讀到半成品
        with self._lock:
            self._chunks = chunks
            self._bm25 = bm25
            self._vectors = vectors
        logger.info("索引建立完成：%d 個切塊", len(chunks))

    def _bm25_ranking(self, bm25: BM25Okapi, question: str, limit: int) -> List[int]:
        tokens = tokenize(question)
        if not tokens:
            return []
        scores = bm25.get_scores(tokens)
        order = np.argsort(-scores)[:limit]
        return [int(i) for i in order if scores[i] > 0]

    def _vector_ranking(self, vectors: np.ndarray, question: str, limit: int) -> List[int]:
        try:
            q = np.asarray(self._embed_fn([self._query_text(question)]), dtype=np.float32)
        except RetrieverError as exc:
            # 查詢向量失敗時降級為純 BM25，服務不中斷
            logger.warning("查詢向量失敗，降級為純 BM25：%s", exc)
            return []
        if q.ndim != 2 or q.shape[0] != 1 or q.shape[1] != vectors.shape[1]:
            logger.warning("查詢向量維度不符，降級為純 BM25")
            return []
        q = _l2_normalize(q)[0]
        sims = vectors @ q  # 已正規化，內積即餘弦相似度
        return [int(i) for i in np.argsort(-sims)[:limit]]

    def search(self, question: str, top_k: int = 5) -> List[Chunk]:
        """混合檢索，回傳 RRF 分數最高的 top_k 個 Chunk。"""
        question = (question or "").strip()
        if not question:
            raise RetrieverError("問題不可為空")
        if not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise RetrieverError(f"top_k 必須介於 1 與 {MAX_TOP_K} 之間")

        with self._lock:
            chunks, bm25, vectors = self._chunks, self._bm25, self._vectors
        if not chunks or bm25 is None or vectors is None:
            raise RetrieverError("尚未建立索引，請先上傳文件")

        # 各路取較大的候選池再融合
        pool = min(len(chunks), max(top_k * 4, 20))
        rankings = [
            self._bm25_ranking(bm25, question, pool),
            self._vector_ranking(vectors, question, pool),
        ]

        fused: Dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        best = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
        return [chunks[i] for i in best]
