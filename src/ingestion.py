"""PDF 解析與保留頁碼的切塊模組。

主要入口：
- parse_pdf_bytes(data, filename)：解析上傳的 PDF 位元組（供 /upload 使用）。
- parse_pdf_file(path)：解析本機 PDF 檔案（供測試使用）。

每個 Chunk 都保留來源檔名（僅檔名）與 1-based 頁碼。
空白頁會被略過；檔案毀損、加密或非 PDF 時拋出 IngestionError，
錯誤訊息不包含系統路徑或內部堆疊。
"""

import io
import logging
import re
from pathlib import Path, PureWindowsPath
from typing import List, Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.schemas import Chunk

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
# 避免超大文件耗盡記憶體 / CPU
MAX_PAGES = 1000

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n\s*\n+")


class IngestionError(Exception):
    """PDF 無法解析時拋出；訊息可安全回傳給使用者。"""


def sanitize_filename(filename: str) -> str:
    """只保留檔名部分，移除任何路徑（同時處理 / 與 \\ 分隔符）。"""
    name = PureWindowsPath(str(filename or "")).name
    name = name.replace("..", "").strip()
    return name or "uploaded.pdf"


def _normalize_text(text: str) -> str:
    """壓縮多餘空白，保留段落換行。"""
    text = _WHITESPACE_RE.sub(" ", text)
    text = _BLANK_LINES_RE.sub("\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """依固定字數切塊，相鄰切塊重疊 overlap 個字。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必須大於 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必須介於 0 與 chunk_size - 1 之間")

    text = text.strip()
    if not text:
        return []

    step = chunk_size - overlap
    pieces: List[str] = []
    for start in range(0, len(text), step):
        piece = text[start:start + chunk_size].strip()
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(text):
            break
    return pieces


def _open_reader(stream: io.BytesIO) -> PdfReader:
    try:
        reader = PdfReader(stream, strict=False)
    except (PdfReadError, ValueError, TypeError, OSError) as exc:
        logger.warning("PDF 開啟失敗：%s", type(exc).__name__)
        raise IngestionError("無法解析 PDF，檔案可能已毀損或不是有效的 PDF") from None
    except Exception as exc:  # pypdf 對毀損檔案可能拋出各種例外
        logger.warning("PDF 開啟發生未預期錯誤：%s", type(exc).__name__)
        raise IngestionError("無法解析 PDF，檔案可能已毀損或不是有效的 PDF") from None

    if reader.is_encrypted:
        try:
            # 嘗試以空密碼解密（許多 PDF 只設了權限密碼）
            if not reader.decrypt(""):
                raise IngestionError("PDF 已加密，無法讀取")
        except IngestionError:
            raise
        except Exception:
            raise IngestionError("PDF 已加密，無法讀取") from None
    return reader


def parse_pdf_bytes(
    data: bytes,
    filename: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """解析 PDF 位元組並回傳帶頁碼的 Chunk 列表。"""
    if not data:
        raise IngestionError("檔案內容為空")
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise IngestionError("檔案不是有效的 PDF")

    source = sanitize_filename(filename)
    reader = _open_reader(io.BytesIO(data))

    try:
        num_pages = len(reader.pages)
    except Exception:
        raise IngestionError("無法解析 PDF，檔案可能已毀損或不是有效的 PDF") from None
    if num_pages == 0:
        raise IngestionError("PDF 沒有任何頁面")
    if num_pages > MAX_PAGES:
        raise IngestionError(f"PDF 頁數超過上限（{MAX_PAGES} 頁）")

    chunks: List[Chunk] = []
    for index in range(num_pages):
        page_no = index + 1  # 1-based
        try:
            raw = reader.pages[index].extract_text() or ""
        except Exception as exc:
            # 單頁失敗不中斷整份文件
            logger.warning("第 %d 頁擷取失敗，已略過：%s", page_no, type(exc).__name__)
            continue

        text = _normalize_text(raw)
        if not text:
            continue  # 空白頁或純圖片頁

        for piece in chunk_text(text, chunk_size, overlap):
            chunks.append(Chunk(text=piece, page=page_no, source=source))

    if not chunks:
        raise IngestionError("PDF 中沒有可擷取的文字（可能是掃描影像檔）")

    logger.info("已解析 %s：%d 頁，%d 個切塊", source, num_pages, len(chunks))
    return chunks


def parse_pdf_file(
    path: Union[str, Path],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """讀取本機 PDF 檔案並切塊。"""
    file_path = Path(path)
    if file_path.suffix.lower() != ".pdf":
        raise IngestionError("只接受 .pdf 檔案")
    try:
        data = file_path.read_bytes()
    except OSError:
        raise IngestionError("無法讀取檔案") from None
    return parse_pdf_bytes(data, file_path.name, chunk_size, overlap)
