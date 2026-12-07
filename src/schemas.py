"""fin-rag-api 的 Pydantic 資料模型（整個系統共用的「資料格式說明書」）。

這支程式定義了系統裡各模組之間傳遞資料的固定格式：PDF 切塊、使用者提問、
AI 回答與引用來源。所有模組都依照這裡的格式交換資料，Pydantic 會自動幫忙
檢查欄位型別與數值範圍，不合格的資料會直接被擋下來。

- Chunk：PDF 切塊後的最小檢索單位（保留來源檔名與 1-based 頁碼）。
- AskRequest：/ask 端點的輸入。
- Citation：回答所引用的頁碼與原文摘錄。
- AskResponse：/ask 端點的輸出，同時作為 LLM Structured Output 的 schema。
  透過驗證器強制「有答案必有引用、拒答則不得附引用」，以防止幻覺。
"""

from typing import List

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# 拒答時的固定回覆文字（Step 4 的 Prompt 與此常數保持一致）
ABSTAIN_MESSAGE = "文件中查無相關資訊"

# 問題長度上限，避免過長輸入造成資源耗盡
MAX_QUESTION_LENGTH = 1000
# 一次最多檢索幾個切塊；設上限是為了避免 Prompt 過長、API 費用暴增
MAX_TOP_K = 20


class Chunk(BaseModel):
    """PDF 文字切塊。

    一份 PDF 會被切成很多小段，每一段就是一個 Chunk，是檢索時的最小單位。

    欄位：
        text：這一小段的原文內容（不可為空）。
        page：這段文字來自 PDF 的第幾頁（從 1 開始算，方便對照紙本頁碼）。
        source：來源檔名（只留檔名，不含資料夾路徑）。
    """

    # 自動去掉字串前後多餘的空白，避免「看起來一樣、實際不同」的資料
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(..., min_length=1, description="切塊的原文內容")
    page: int = Field(..., ge=1, description="來源頁碼（1-based）")  # ge=1：頁碼至少是 1
    source: str = Field(..., min_length=1, description="來源檔名（僅檔名，不含路徑）")

    @field_validator("source")
    @classmethod
    def _no_path_in_source(cls, v: str) -> str:
        """檢查 source 欄位只能是單純檔名。

        輸入：v 為待檢查的檔名字串。
        回傳：檢查通過時原樣回傳；含路徑符號時拋出 ValueError。
        """
        # 只保留檔名，避免把系統路徑暴露給使用者
        # 出現 /、\ 或 ..（上一層資料夾）就代表夾帶了路徑，一律拒絕
        if "/" in v or "\\" in v or ".." in v:
            raise ValueError("source 只能是檔名，不可包含路徑")
        return v


class AskRequest(BaseModel):
    """/ask 端點輸入（使用者送進來的提問）。

    欄位：
        question：使用者的問題（1 ~ MAX_QUESTION_LENGTH 個字）。
        top_k：希望檢索幾個最相關的切塊來回答（預設 5，最多 MAX_TOP_K）。
    """

    # 自動去掉問題前後的空白，避免只輸入空白鍵也被當成有效問題
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,  # 限制長度，防止惡意塞入超長文字
        description="使用者問題",
    )
    # 預設取 5 個切塊；ge/le 限制範圍在 1 ~ MAX_TOP_K 之間
    top_k: int = Field(5, ge=1, le=MAX_TOP_K, description="檢索回傳的切塊數量")


class Citation(BaseModel):
    """回答所依據的原文引用。

    欄位：
        page：引用內容所在的頁碼（從 1 開始）。
        excerpt：從原文逐字摘錄、能支持答案的句子。
    """

    page: int = Field(..., ge=1, description="引用頁碼（1-based）")
    excerpt: str = Field(..., min_length=1, description="支持答案的原文摘錄（逐字引用）")


class AskResponse(BaseModel):
    """/ask 端點輸出；亦作為 Gemini Structured Output 的回應格式。

    Gemini 會被要求「照這個格式」回覆 JSON，再由 Pydantic 驗證，
    因此這個類別同時扮演「API 回應格式」與「AI 回答規格」兩種角色。

    欄位：
        answer：依據文件產生的答案；拒答時固定為 ABSTAIN_MESSAGE。
        is_abstained：True 代表文件中找不到答案（拒答）。
        citations：答案引用的頁碼與原文摘錄列表。
    """

    answer: str = Field(..., description="依據文件內容產生的答案；拒答時為固定訊息")
    is_abstained: bool = Field(
        ..., description="文件中無相關資訊時為 True（拒答）"
    )
    # default_factory=list：沒給值時預設為空列表（每個物件各自一份，不會互相共用）
    citations: List[Citation] = Field(
        default_factory=list, description="答案引用的頁碼與原文摘錄"
    )

    @model_validator(mode="after")
    def _enforce_grounding(self) -> "AskResponse":
        """防幻覺檢查：確保「回答」一定有「出處」。

        在所有欄位都驗證完之後（mode="after"）執行。
        回傳：通過檢查（或被修正）後的自己；不合規則時拋出 ValueError。
        """
        if self.is_abstained:
            # 拒答：答案固定為拒答訊息，且不得附帶任何引用
            # （就算 AI 拒答時還亂附內容，也在這裡強制清乾淨）
            self.answer = ABSTAIN_MESSAGE
            self.citations = []
        else:
            # 非拒答：必須有答案且至少一筆引用，否則視為未落地的回答
            if not self.answer.strip():
                raise ValueError("非拒答時 answer 不可為空")
            if not self.citations:
                raise ValueError("非拒答時必須至少提供一筆 citations（頁碼與原文摘錄）")
        return self

    @classmethod
    def abstain(cls) -> "AskResponse":
        """建立標準拒答回應。

        不需要任何參數；回傳一個 is_abstained=True、答案為固定拒答訊息、
        沒有引用的 AskResponse，方便其他模組在出錯或查無資料時直接使用。
        """
        return cls(answer=ABSTAIN_MESSAGE, is_abstained=True, citations=[])
