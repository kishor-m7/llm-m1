"""Base abstractions and domain exceptions for LLM providers."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Optional


class ProviderError(Exception):
    """Base exception for provider failures."""

    def __init__(self, provider: str, message: str, status_code: Optional[int] = None) -> None:
        self.provider = provider
        self.message = message
        self.status_code = status_code
        super().__init__(f"[{provider}] {message}")


class ProviderConfigError(ProviderError):
    """Raised when a provider is missing required configuration such as an API key."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request exceeds the configured timeout."""


class ProviderRateLimitError(ProviderError):
    """Raised when a provider rejects a request due to rate limiting (HTTP 429)."""


class ProviderAuthError(ProviderError):
    """Raised when a provider rejects credentials (HTTP 401/403)."""


@dataclass(frozen=True)
class ProviderResult:
    """Normalized non-streaming response from an LLM provider."""

    content: str
    provider: str
    model: str


class BaseLLMProvider(ABC):
    """Uniform async interface implemented by Gemini, Groq, and NVIDIA providers."""

    name: str
    model: str

    def __init__(self, api_key: str, model: str, timeout: float = 30.0) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout = timeout

    def is_configured(self) -> bool:
        if not self.api_key:
            return False
        placeholder_prefixes = ("your_", "changeme", "replace_", "example_")
        return not self.api_key.lower().startswith(placeholder_prefixes)

    def _ensure_configured(self) -> None:
        if not self.is_configured():
            raise ProviderConfigError(self.name, "API key is not configured.")

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> ProviderResult:
        """Generate a complete response from the provider."""

    @abstractmethod
    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Stream incremental text chunks from the provider."""
        yield ""  # pragma: no cover
