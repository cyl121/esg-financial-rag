"""fin-rag-api 的 Pydantic 資料模型。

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
MAX_TOP_K = 20


class Chunk(BaseModel):
    """PDF 文字切塊。"""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(..., min_length=1, description="切塊的原文內容")
    page: int = Field(..., ge=1, description="來源頁碼（1-based）")
    source: str = Field(..., min_length=1, description="來源檔名（僅檔名，不含路徑）")

    @field_validator("source")
    @classmethod
    def _no_path_in_source(cls, v: str) -> str:
        # 只保留檔名，避免把系統路徑暴露給使用者
        if "/" in v or "\\" in v or ".." in v:
            raise ValueError("source 只能是檔名，不可包含路徑")
        return v


class AskRequest(BaseModel):
    """/ask 端點輸入。"""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="使用者問題",
    )
    top_k: int = Field(5, ge=1, le=MAX_TOP_K, description="檢索回傳的切塊數量")


class Citation(BaseModel):
    """回答所依據的原文引用。"""

    page: int = Field(..., ge=1, description="引用頁碼（1-based）")
    excerpt: str = Field(..., min_length=1, description="支持答案的原文摘錄（逐字引用）")


class AskResponse(BaseModel):
    """/ask 端點輸出；亦作為 Gemini Structured Output 的回應格式。"""

    answer: str = Field(..., description="依據文件內容產生的答案；拒答時為固定訊息")
    is_abstained: bool = Field(
        ..., description="文件中無相關資訊時為 True（拒答）"
    )
    citations: List[Citation] = Field(
        default_factory=list, description="答案引用的頁碼與原文摘錄"
    )

    @model_validator(mode="after")
    def _enforce_grounding(self) -> "AskResponse":
        if self.is_abstained:
            # 拒答：答案固定為拒答訊息，且不得附帶任何引用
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
        """建立標準拒答回應。"""
        return cls(answer=ABSTAIN_MESSAGE, is_abstained=True, citations=[])
