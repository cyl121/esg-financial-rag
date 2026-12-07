"""fin-rag-api 基礎端對端測試腳本（Step 6）。

這支程式負責在「完全離線、不讀取 .env、不呼叫真實 API」的前提下，驗證整個 RAG
管線的核心功能是否正常運作：包含 PDF 切塊保留頁碼、429 限流長退避與批次間隔、
正常問答附引用頁碼、無關問題強制拒答，以及 FastAPI 的 /upload 與 /ask 端點。

執行方式：
- python -m unittest -v tests/test_pipeline.py
- python tests/test_pipeline.py
"""

import hashlib
import io
import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import call, patch

import numpy as np
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

# 將專案根目錄加入模組搜尋路徑，確保無論用 python tests/test_pipeline.py 或
# python -m unittest 執行，都能正確匯入 src 底下的模組
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generator import GeminiGenerator  # noqa: E402
from src.ingestion import IngestionError, parse_pdf_bytes  # noqa: E402
from src.retriever import (  # noqa: E402
    EMBED_BATCH_DELAY,
    EMBED_BATCH_SIZE,
    GeminiEmbedder,
    HybridRetriever,
    RetrieverError,
)
from src.schemas import ABSTAIN_MESSAGE  # noqa: E402


def _escape_pdf_text(text: str) -> str:
    """跳脫 PDF 文字指令中的特殊字元，避免產生的測試 PDF 語法壞掉。

    輸入：text 為要寫入 PDF 的純文字（限 ASCII）。
    回傳：把反斜線與小括號加上跳脫符號後的字串。
    """
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_sample_pdf(pages: List[str]) -> bytes:
    """在記憶體中動態產生多頁測試用 PDF，不依賴 data/ 資料夾的外部大檔。

    輸入：pages 為每一頁的文字列表；空字串 "" 會建立空白頁（用來測試跳過空白頁）。
    回傳：完整有效的 PDF 位元組內容。
    """
    writer = PdfWriter()
    # 使用 PDF 內建標準字型 Helvetica，不需要額外安裝字型套件即可被 pypdf 正確讀取
    font_ref = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )

    for page_text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if not page_text:
            continue  # 空白頁不寫入文字串流，用來驗證解析器會跳過空白頁但不影響後續頁碼

        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        # 把長文字拆成多行寫入 PDF 串流，避免單行過長超出頁面邊界
        lines = [page_text[i:i + 80] for i in range(0, len(page_text), 80)]
        commands = ["BT", "/F1 11 Tf", "72 740 Td", "14 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            # 第一行直接繪製，之後每一行用 T* 往下換行
            commands.append(f"({escaped}) Tj" if idx == 0 else f"T* ({escaped}) Tj")
        commands.append("ET")

        stream = DecodedStreamObject()
        stream.set_data("\n".join(commands).encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_fake_embed(dim: int = 16):
    """建立可重現的假向量函式，供離線測試使用（不呼叫 Gemini API）。

    輸入：dim 為假向量的維度（預設 16）。
    回傳：接受文字列表、回傳固定隨機向量的函式。
    為什麼：用文字的 MD5 雜湊當作隨機種子，讓相同文字永遠對應相同向量，測試結果穩定可重現。
    """
    def _embed(texts: List[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            seed = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
            vectors.append(np.random.default_rng(seed).normal(size=dim))
        return np.asarray(vectors, dtype=np.float32)

    return _embed


def _build_default_test_pdf() -> bytes:
    """建立一份固定 4 頁的測試 PDF（含空白頁與長文字頁）。

    回傳：4 頁測試 PDF 的位元組內容：
        第 1 頁：2024 年範疇一溫室氣體排放量（12,345 tCO2e）。
        第 2 頁：空白頁。
        第 3 頁：超過 650 字元的長文字（用於驗證同頁切多塊時頁碼皆為 3）。
        第 4 頁：董事會人數與獨立董事資訊。
    """
    long_page_3 = " ".join(
        [f"Renewable energy initiative record {i:02d} achieved target." for i in range(1, 16)]
    )
    return _build_sample_pdf(
        [
            "2024 Scope 1 GHG emissions: 12,345 tCO2e, reduced by 5 percent year over year.",
            "",
            long_page_3,
            "Board of Directors has 9 members including 4 independent directors in 2024.",
        ]
    )


class _FakeRateLimitError(Exception):
    """模擬 google-genai 遇到 429 限流時拋出的 ClientError。

    透過 code=429 與 status="RESOURCE_EXHAUSTED" 對應真實 SDK 例外的屬性結構。
    """

    def __init__(self, message: str = "Too Many Requests"):
        super().__init__(message)
        self.code = 429
        self.status = "RESOURCE_EXHAUSTED"


class TestIngestionPagePreservation(unittest.TestCase):
    """驗證 Step 2：PDF 解析、切塊與 1-based 頁碼保留。"""

    def test_chunks_preserve_1_based_page_and_skip_blank_pages(self) -> None:
        """確認多頁 PDF 切塊後保留正確 1-based 頁碼、跳過空白頁且清除路徑穿越檔名。"""
        pdf_bytes = _build_default_test_pdf()
        # 故意夾帶 "../../secret/" 路徑，驗證 sanitize_filename 會只保留純檔名
        chunks = parse_pdf_bytes(
            pdf_bytes,
            filename="../../secret/report_2024.pdf",
            chunk_size=500,
            overlap=100,
        )

        self.assertTrue(chunks, "應該至少切出一個 Chunk")
        # 每個切塊的來源都只能是純檔名，不可含路徑符號
        self.assertTrue(all(c.source == "report_2024.pdf" for c in chunks))

        pages_present = {c.page for c in chunks}
        # 第 2 頁是空白頁應被略過，第 1、3、4 頁的頁碼必須精準保留（不可因略過空白頁而偏移）
        self.assertEqual(pages_present, {1, 3, 4})

        # 第 3 頁超過 650 字元，以 chunk_size=500 切塊應至少產生 2 個切塊，且全部標記第 3 頁
        page3_chunks = [c for c in chunks if c.page == 3]
        self.assertGreaterEqual(len(page3_chunks), 2)
        self.assertTrue(all(c.page == 3 for c in page3_chunks))

    def test_invalid_pdf_raises_ingestion_error(self) -> None:
        """確認空檔案與非 PDF 內容都會被擋下並拋出 IngestionError。"""
        with self.assertRaises(IngestionError):
            parse_pdf_bytes(b"", "empty.pdf")
        with self.assertRaises(IngestionError):
            parse_pdf_bytes(b"plain text, not a pdf", "fake.pdf")


class TestRetrieverRateLimit(unittest.TestCase):
    """驗證 Step 3 優化：GeminiEmbedder 的批次間隔與 429 限流長退避重試。"""

    @staticmethod
    def _make_fake_client(side_effects):
        """建立假的 Gemini client，依序套用 side_effects（可為例外或成功回傳值）。

        輸入：side_effects 為函式或例外列表；若遇到例外就拋出，否則回傳對應數量的假向量。
        回傳：具備 models.embed_content 方法的假 client 物件。
        """
        calls = {"count": 0}

        def _embed_content(model, contents, config):
            idx = calls["count"]
            calls["count"] += 1
            action = side_effects[idx] if idx < len(side_effects) else "ok"
            if isinstance(action, Exception):
                raise action
            # 回傳與輸入筆數相符的假向量，符合 GeminiEmbedder 的數量防呆檢查
            embeddings = [SimpleNamespace(values=[0.1, 0.2, 0.3, 0.4]) for _ in contents]
            return SimpleNamespace(embeddings=embeddings)

        return SimpleNamespace(models=SimpleNamespace(embed_content=_embed_content))

    def test_batch_delay_between_multiple_batches(self) -> None:
        """確認多批次會在批次之間等待 EMBED_BATCH_DELAY，單批次則不額外等待。"""
        embedder = GeminiEmbedder(dim=4)
        fake_client = self._make_fake_client(["ok", "ok", "ok"])

        with patch.object(embedder, "_get_client", return_value=fake_client), patch(
            "src.retriever.time.sleep"
        ) as mock_sleep:
            # 超過單批上限（EMBED_BATCH_SIZE + 5）→ 分 2 批，批間應等待 1 次 EMBED_BATCH_DELAY
            texts = [f"chunk {i}" for i in range(EMBED_BATCH_SIZE + 5)]
            vectors = embedder.embed(texts)
            self.assertEqual(vectors.shape, (EMBED_BATCH_SIZE + 5, 4))
            self.assertEqual(mock_sleep.call_args_list, [call(EMBED_BATCH_DELAY)])

            # 單批次（1 筆文字，模擬 /ask 查詢）→ 不應等待
            mock_sleep.reset_mock()
            single = embedder.embed(["single query"])
            self.assertEqual(single.shape, (1, 4))
            mock_sleep.assert_not_called()

    def test_rate_limit_429_uses_long_backoff_and_recovers(self) -> None:
        """確認連續遇到兩次 429 時會依序等待 15 秒、30 秒，第 3 次成功即正常回傳。"""
        embedder = GeminiEmbedder(dim=4)
        fake_client = self._make_fake_client(
            [_FakeRateLimitError(), _FakeRateLimitError(), "ok"]
        )

        with patch.object(embedder, "_get_client", return_value=fake_client), patch(
            "src.retriever.time.sleep"
        ) as mock_sleep:
            vectors = embedder.embed(["hello"])
            self.assertEqual(vectors.shape, (1, 4))
            # 驗證 429 重試依序等待 15 秒與 30 秒
            self.assertEqual(mock_sleep.call_args_list, [call(15.0), call(30.0)])

    def test_rate_limit_429_exhausted_raises_retriever_error(self) -> None:
        """確認 3 次重試皆遇 429 時拋出含 429 提示的 RetrieverError。"""
        embedder = GeminiEmbedder(dim=4)
        fake_client = self._make_fake_client(
            [_FakeRateLimitError(), _FakeRateLimitError(), _FakeRateLimitError()]
        )

        with patch.object(embedder, "_get_client", return_value=fake_client), patch(
            "src.retriever.time.sleep"
        ) as mock_sleep:
            with self.assertRaises(RetrieverError) as ctx:
                embedder.embed(["hello"])
            self.assertIn("429", str(ctx.exception))
            self.assertEqual(mock_sleep.call_args_list, [call(15.0), call(30.0)])

    def test_non_429_error_keeps_short_backoff(self) -> None:
        """確認一般非 429 錯誤仍維持原本的短退避（第 1 次失敗等 1 秒）。"""
        embedder = GeminiEmbedder(dim=4)
        fake_client = self._make_fake_client([RuntimeError("network blip"), "ok"])

        with patch.object(embedder, "_get_client", return_value=fake_client), patch(
            "src.retriever.time.sleep"
        ) as mock_sleep:
            vectors = embedder.embed(["hello"])
            self.assertEqual(vectors.shape, (1, 4))
            self.assertEqual(mock_sleep.call_args_list, [call(1)])


class TestEndToEndPipeline(unittest.TestCase):
    """驗證 Step 2 ~ Step 4 串接：正常問答附引用、無關問題拒答、防幻覺引用查核。"""

    def setUp(self) -> None:
        """每個測試前重新解析測試 PDF 並建立離線混合檢索索引。"""
        self.chunks = parse_pdf_bytes(_build_default_test_pdf(), "esg_2024.pdf")
        self.retriever = HybridRetriever(embed_fn=_make_fake_embed())
        self.retriever.build_index(self.chunks)

    def test_in_document_question_returns_answer_with_citations(self) -> None:
        """針對文件內問題提問，應回傳非拒答答案並附上正確頁碼與原文摘錄。"""
        retrieved = self.retriever.search("2024 Scope 1 GHG emissions", top_k=3)
        self.assertTrue(retrieved)

        def _fake_generate(prompt: str, system_instruction: str) -> str:
            # 確認系統指令有明確要求拒答訊息
            self.assertIn(ABSTAIN_MESSAGE, system_instruction)
            # 從檢索到的 Prompt 中找出第 1 頁的原文片段作為逐字引用
            match = re.search(r"第 (\d+) 頁）\n(.*?12,345 tCO2e[^\n]*)", prompt)
            self.assertIsNotNone(match, "檢索結果應包含第 1 頁的 Scope 1 排放數據")
            page_no = int(match.group(1))
            excerpt = match.group(2).strip()
            return json.dumps(
                {
                    "answer": "2024 年範疇一溫室氣體排放量為 12,345 tCO2e。",
                    "is_abstained": False,
                    "citations": [{"page": page_no, "excerpt": excerpt}],
                },
                ensure_ascii=False,
            )

        generator = GeminiGenerator(generate_fn=_fake_generate)
        response = generator.generate("2024 Scope 1 GHG emissions?", retrieved)

        self.assertFalse(response.is_abstained)
        self.assertTrue(response.answer.strip())
        self.assertGreaterEqual(len(response.citations), 1)
        self.assertEqual(response.citations[0].page, 1)
        self.assertIn("12,345 tCO2e", response.citations[0].excerpt)

    def test_out_of_scope_question_triggers_abstention(self) -> None:
        """針對文件外無關問題（「明天台北天氣如何？」），應正確觸發拒答。"""
        retrieved = self.retriever.search("明天台北天氣如何？", top_k=3)

        def _fake_abstain(prompt: str, system_instruction: str) -> str:
            return json.dumps(
                {
                    "answer": ABSTAIN_MESSAGE,
                    "is_abstained": True,
                    "citations": [],
                },
                ensure_ascii=False,
            )

        generator = GeminiGenerator(generate_fn=_fake_abstain)
        response = generator.generate("明天台北天氣如何？", retrieved)

        self.assertTrue(response.is_abstained)
        self.assertEqual(response.answer, ABSTAIN_MESSAGE)
        self.assertEqual(response.citations, [])

    def test_hallucinated_citation_is_forced_to_abstain(self) -> None:
        """若 AI 編造不存在的頁碼或竄改原文摘錄，引用查核應強制改為拒答。"""
        retrieved = self.retriever.search("Board of Directors", top_k=3)

        def _fake_hallucination(prompt: str, system_instruction: str) -> str:
            # 故意回傳不存在的第 99 頁，測試 _verify_citations 的防幻覺機制
            return json.dumps(
                {
                    "answer": "董事會共有 99 位董事。",
                    "is_abstained": False,
                    "citations": [{"page": 99, "excerpt": "Board of Directors has 99 members."}],
                },
                ensure_ascii=False,
            )

        generator = GeminiGenerator(generate_fn=_fake_hallucination)
        response = generator.generate("How many directors?", retrieved)

        self.assertTrue(response.is_abstained)
        self.assertEqual(response.answer, ABSTAIN_MESSAGE)
        self.assertEqual(response.citations, [])


class TestFastAPIEndpoints(unittest.TestCase):
    """驗證 Step 5 FastAPI /upload 與 /ask 端點（離線測試，不讀取 .env）。"""

    def test_fastapi_upload_and_ask_endpoints(self) -> None:
        """透過 TestClient 驗證上傳 PDF、正常問答附頁碼、以及無關問題觸發拒答。"""
        # 關鍵防呆：匯入 src.main 之前先攔截 load_dotenv，確保測試全程不讀取 .env
        with patch("dotenv.load_dotenv", return_value=False):
            import src.main as main_module

        # 備份原本的全域實例，測試結束後於 finally 還原，避免汙染其他測試
        orig_retriever = main_module.retriever
        orig_generator = main_module.generator

        def _fake_generate(prompt: str, system_instruction: str) -> str:
            # 若問題問天氣（文件外問題），回傳標準拒答；否則從原文抓出第 1 頁引用回覆
            if "天氣" in prompt:
                return json.dumps(
                    {"answer": ABSTAIN_MESSAGE, "is_abstained": True, "citations": []},
                    ensure_ascii=False,
                )
            match = re.search(r"第 (\d+) 頁）\n(.*?12,345 tCO2e[^\n]*)", prompt)
            page_no = int(match.group(1))
            excerpt = match.group(2).strip()
            return json.dumps(
                {
                    "answer": "2024 年範疇一溫室氣體排放量為 12,345 tCO2e。",
                    "is_abstained": False,
                    "citations": [{"page": page_no, "excerpt": excerpt}],
                },
                ensure_ascii=False,
            )

        try:
            main_module.retriever = HybridRetriever(embed_fn=_make_fake_embed())
            main_module.generator = GeminiGenerator(generate_fn=_fake_generate)
            client = TestClient(main_module.app, raise_server_exceptions=False)

            # 1. 上傳記憶體 PDF（含路徑穿越檔名），應成功並清除路徑
            pdf_bytes = _build_default_test_pdf()
            up = client.post(
                "/upload",
                files={"file": ("../../evil/esg_2024.pdf", pdf_bytes, "application/pdf")},
            )
            self.assertEqual(up.status_code, 200)
            up_body = up.json()
            self.assertEqual(up_body["filename"], "esg_2024.pdf")
            self.assertEqual(up_body["num_pages_with_text"], 3)
            self.assertGreaterEqual(up_body["num_chunks"], 4)

            # 2. 針對文件內問題提問 → HTTP 200，非拒答且附第 1 頁引用
            ask_ok = client.post(
                "/ask",
                json={"question": "2024 Scope 1 GHG emissions", "top_k": 5},
            )
            self.assertEqual(ask_ok.status_code, 200)
            ok_body = ask_ok.json()
            self.assertFalse(ok_body["is_abstained"])
            self.assertEqual(ok_body["citations"][0]["page"], 1)

            # 3. 針對文件外無關問題提問 → HTTP 200，強制拒答且無引用
            ask_out = client.post(
                "/ask",
                json={"question": "明天台北天氣如何？", "top_k": 5},
            )
            self.assertEqual(ask_out.status_code, 200)
            out_body = ask_out.json()
            self.assertTrue(out_body["is_abstained"])
            self.assertEqual(out_body["answer"], ABSTAIN_MESSAGE)
            self.assertEqual(out_body["citations"], [])
        finally:
            main_module.retriever = orig_retriever
            main_module.generator = orig_generator


if __name__ == "__main__":
    unittest.main(verbosity=2)
