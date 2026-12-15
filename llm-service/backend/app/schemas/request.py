"""Pydantic schemas for chat, structured extraction, and system endpoints."""

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, validator


def model_to_dict(model: BaseModel) -> dict[str, Any]:
    """Serialize a Pydantic model cleanly across Pydantic v1 and v2."""
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=16000, description="User prompt to send to the LLM.")
    stream: bool = Field(default=True, description="Whether to stream tokens via Server-Sent Events.")
    system_prompt: Optional[str] = Field(
        default=None,
        max_length=4000,
        description="Optional system instruction prepended to the conversation.",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature.")
    max_tokens: int = Field(default=1024, ge=1, le=8192, description="Maximum tokens to generate.")

    @validator("message")
    def validate_non_empty_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must not be empty or whitespace only.")
        return cleaned


class ChatResponse(BaseModel):
    response: str = Field(..., description="Generated assistant text.")
    provider: str = Field(..., description="Provider that generated the response.")
    model: str = Field(..., description="Model identifier used by the provider.")
    latency_ms: float = Field(..., ge=0.0, description="End-to-end generation latency in milliseconds.")
    cached: bool = Field(default=False, description="Whether the response was served from cache.")
    fallback_used: bool = Field(default=False, description="Whether a fallback provider was used.")
    attempted_providers: list[str] = Field(default_factory=list, description="Ordered list of providers attempted.")


class ExtractRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=16000,
        description="Unstructured text to extract structured payment/event fields from.",
    )

    @validator("text")
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty or whitespace only.")
        return cleaned


class ExtractedData(BaseModel):
    name: Optional[str] = Field(default=None, description="Extracted person or entity name.")
    amount: Optional[Union[int, float]] = Field(default=None, description="Extracted numeric monetary amount.")
    date: Optional[str] = Field(default=None, description="Extracted date expression.")

    @validator("name", "date", pre=True)
    def normalize_optional_strings(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None

    @validator("amount", pre=True)
    def normalize_amount(cls, value: Any) -> Optional[Union[int, float]]:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("amount must be numeric, not boolean.")
        if isinstance(value, (int, float)):
            return int(value) if float(value).is_integer() else float(value)
        if isinstance(value, str):
            cleaned = value.replace(",", "").strip()
            for symbol in ("₹", "$", "€", "£", "INR", "USD", "rupees", "rs.", "rs"):
                cleaned = cleaned.replace(symbol, "").replace(symbol.upper(), "").strip()
            if not cleaned:
                return None
            number = float(cleaned)
            return int(number) if number.is_integer() else number
        raise ValueError("amount must be a valid number.")


class ExtractResponse(BaseModel):
    name: Optional[str] = Field(default=None, description="Extracted person or entity name.")
    amount: Optional[Union[int, float]] = Field(default=None, description="Extracted numeric amount.")
    date: Optional[str] = Field(default=None, description="Extracted date string.")
    provider: str = Field(..., description="Provider that performed the extraction.")
    model: str = Field(..., description="Model identifier used for extraction.")
    latency_ms: float = Field(..., ge=0.0, description="End-to-end extraction latency in milliseconds.")
    cached: bool = Field(default=False, description="Whether the extraction was served from cache.")
    fallback_used: bool = Field(default=False, description="Whether a fallback provider was used.")
    missing_fields: list[str] = Field(
        default_factory=list,
        description="List of target fields that were not found in the source text.",
    )


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"] = Field(..., description="Conversation role ('user' or 'assistant').")
    content: str = Field(..., min_length=1, max_length=16000, description="Message text.")


HistoryMessage = HistoryTurn


class AnswerRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "What does BERT stand for?",
            }
        }
    )

    question: str = Field(..., min_length=1, max_length=4000, description="User question to answer from documents.")
    history: list[HistoryTurn] = Field(
        default_factory=list,
        description="Prior conversation turns for follow-up query rewriting.",
    )

    @validator("question")
    def validate_non_empty_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty or whitespace only.")
        return cleaned


class SourceRef(BaseModel):
    source: str = Field(..., description="Source document filename.")
    page_number: int = Field(..., ge=1, description="1-based source page number.")


class Citation(BaseModel):
    source: str = Field(..., description="Source document filename.")
    page: int = Field(..., ge=1, description="1-based source page number.")
    quote: str = Field(..., description="Supporting excerpt from the verified chunk.")


class AnswerResponse(BaseModel):
    status: str = Field(..., description="'success' when grounded, 'not_found' when refused.")
    answer: str = Field(..., description="Grounded answer or refusal message.")
    sources: list[SourceRef] = Field(default_factory=list, description="Deduplicated source references in rank order.")
    found: bool = Field(..., description="True when grounded in retrieved chunks, False when refused.")
    citations: list[Citation] = Field(default_factory=list, description="Verified citations from sent chunks.")
