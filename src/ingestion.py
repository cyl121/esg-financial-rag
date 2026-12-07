"""PDF 解析與保留頁碼的切塊模組（系統的「資料入口」）。

這支程式負責把使用者上傳的 PDF 讀進來，逐頁抽出文字，再切成一段一段的小塊
（Chunk），交給檢索模組建立索引。每一塊都會記住「來自哪個檔案的第幾頁」，
之後 AI 回答時才能精準標出引用頁碼。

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

# 每塊預設 500 字；相鄰兩塊重疊 100 字，避免一句話剛好被切斷而查不到
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
# 避免超大文件耗盡記憶體 / CPU
MAX_PAGES = 1000

# 正規表達式：比對連續的空白、Tab 等（不含換行），用來壓成單一空白
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
# 正規表達式：比對「換行 + 中間只有空白 + 又換行」的多個空行，用來壓成單一換行
_BLANK_LINES_RE = re.compile(r"\n\s*\n+")


class IngestionError(Exception):
    """PDF 無法解析時拋出；訊息可安全回傳給使用者。

    錯誤訊息刻意寫成一般使用者看得懂的中文，且不包含伺服器路徑或堆疊資訊。
    """


def sanitize_filename(filename: str) -> str:
    """只保留檔名部分，移除任何路徑（同時處理 / 與 \\ 分隔符）。

    輸入：filename 為使用者提供的檔名（可能被惡意夾帶路徑，例如 ../../etc/passwd）。
    回傳：清理後的純檔名；若清完變成空字串，回傳預設名稱 "uploaded.pdf"。
    """
    # 用 Windows 路徑規則解析，因為它同時認得 / 與 \ 兩種分隔符，最保險
    name = PureWindowsPath(str(filename or "")).name
    # 再把殘留的 ".." 拿掉，防止路徑穿越（Path Traversal）攻擊
    name = name.replace("..", "").strip()
    return name or "uploaded.pdf"


def _normalize_text(text: str) -> str:
    """壓縮多餘空白，保留段落換行。

    輸入：text 為 PDF 剛抽出來的原始文字（常有大量多餘空白與空行）。
    回傳：整理過的乾淨文字。
    """
    text = _WHITESPACE_RE.sub(" ", text)  # 連續空白 → 一個空白
    text = _BLANK_LINES_RE.sub("\n", text)  # 多個空行 → 一個換行
    # 每一行再去掉頭尾空白，最後整段也去掉頭尾空白
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """依固定字數切塊，相鄰切塊重疊 overlap 個字。

    輸入：
        text：要切的整頁文字。
        chunk_size：每塊最多幾個字。
        overlap：相鄰兩塊重疊幾個字（必須小於 chunk_size）。
    回傳：切好的文字片段列表；文字為空時回傳空列表。
    """
    # 防呆：參數不合理時直接報錯，避免下面的迴圈跑不停或切出怪結果
    if chunk_size <= 0:
        raise ValueError("chunk_size 必須大於 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必須介於 0 與 chunk_size - 1 之間")

    text = text.strip()
    if not text:
        return []

    # 每次往前移動的距離 = 塊長 - 重疊長度（例如 500 - 100 = 每次前進 400 字）
    step = chunk_size - overlap
    pieces: List[str] = []
    for start in range(0, len(text), step):
        piece = text[start:start + chunk_size].strip()
        if piece:
            pieces.append(piece)
        # 這一塊已經涵蓋到文字結尾，就不必再切，避免產生只有重疊內容的多餘小塊
        if start + chunk_size >= len(text):
            break
    return pieces


def _open_reader(stream: io.BytesIO) -> PdfReader:
    """開啟 PDF 並處理加密狀況。

    輸入：stream 為 PDF 內容的記憶體串流。
    回傳：可以開始讀取頁面的 PdfReader；無法開啟時拋出 IngestionError。
    """
    try:
        # strict=False：對格式有小瑕疵的 PDF 寬容一點，盡量讀得出來
        reader = PdfReader(stream, strict=False)
    except (PdfReadError, ValueError, TypeError, OSError) as exc:
        # Log 只記錄錯誤類型名稱，不記錄完整訊息，避免洩漏內部資訊
        logger.warning("PDF 開啟失敗：%s", type(exc).__name__)
        # from None：切斷原始例外鏈，讓使用者看不到內部堆疊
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
            raise  # 上面自己丟的錯誤，原樣往外傳
        except Exception:
            # 解密過程中的其他意外（例如不支援的加密演算法），統一包成友善訊息
            raise IngestionError("PDF 已加密，無法讀取") from None
    return reader


def parse_pdf_bytes(
    data: bytes,
    filename: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
    """解析 PDF 位元組並回傳帶頁碼的 Chunk 列表。

    輸入：
        data：PDF 檔案的原始位元組（例如使用者上傳的內容）。
        filename：原始檔名（會被清理成純檔名）。
        chunk_size / overlap：切塊大小與重疊字數。
    回傳：所有頁面切好的 Chunk 列表，每塊都帶有檔名與頁碼。
    例外：檔案為空、不是 PDF、毀損、加密、頁數過多或完全沒有文字時拋出 IngestionError。
    """
    if not data:
        raise IngestionError("檔案內容為空")
    # 真正的 PDF 檔一開頭一定是 "%PDF"；只看副檔名不可靠，所以檢查檔案內容的開頭
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise IngestionError("檔案不是有效的 PDF")

    source = sanitize_filename(filename)
    reader = _open_reader(io.BytesIO(data))

    try:
        num_pages = len(reader.pages)
    except Exception:
        # 有些毀損檔案在「數頁數」時才會出錯，所以這裡也要防護
        raise IngestionError("無法解析 PDF，檔案可能已毀損或不是有效的 PDF") from None
    if num_pages == 0:
        raise IngestionError("PDF 沒有任何頁面")
    if num_pages > MAX_PAGES:
        raise IngestionError(f"PDF 頁數超過上限（{MAX_PAGES} 頁）")

    chunks: List[Chunk] = []
    for index in range(num_pages):
        page_no = index + 1  # 1-based：程式從 0 開始數，但人類習慣從第 1 頁開始
        try:
            # extract_text() 可能回傳 None，用 or "" 轉成空字串避免後續出錯
            raw = reader.pages[index].extract_text() or ""
        except Exception as exc:
            # 單頁失敗不中斷整份文件
            logger.warning("第 %d 頁擷取失敗，已略過：%s", page_no, type(exc).__name__)
            continue

        text = _normalize_text(raw)
        if not text:
            continue  # 空白頁或純圖片頁

        # 把這一頁切成數塊，每塊都標上同一個頁碼與檔名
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
    """讀取本機 PDF 檔案並切塊。

    輸入：
        path：本機 PDF 檔案路徑（字串或 Path 物件皆可）。
        chunk_size / overlap：切塊大小與重疊字數。
    回傳：與 parse_pdf_bytes 相同的 Chunk 列表。
    例外：副檔名不是 .pdf 或檔案讀不到時拋出 IngestionError。
    """
    file_path = Path(path)
    # 先用副檔名快速擋掉明顯不是 PDF 的檔案（內容檢查交給 parse_pdf_bytes）
    if file_path.suffix.lower() != ".pdf":
        raise IngestionError("只接受 .pdf 檔案")
    try:
        data = file_path.read_bytes()
    except OSError:
        # 不把完整路徑放進錯誤訊息，避免洩漏系統資料夾結構
        raise IngestionError("無法讀取檔案") from None
    return parse_pdf_bytes(data, file_path.name, chunk_size, overlap)
