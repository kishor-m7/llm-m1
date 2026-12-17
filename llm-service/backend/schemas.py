
from datetime import date as Date

from pydantic import BaseModel, Field, ConfigDict


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The question sent to the AI"
    )

    system_prompt: str = Field(
        default="You are a helpful AI assistant.",
        max_length=3000
    )


class ExtractRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Text from which information must be extracted"
    )


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    amount: float | None = None
    currency: str | None = None
    date: Date | None = None


class ExtractedData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payments: list[Payment] = Field(default_factory=list)

class RAGRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Question about the indexed document"
    )