"""Centralized LLM fallback router enforcing Gemini -> Groq -> NVIDIA priority."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import logging
import time
from typing import Callable, Optional

from app.providers.base import BaseLLMProvider, ProviderError

logger = logging.getLogger(__name__)


class AllProvidersFailedError(Exception):
    """Raised when every configured provider in the fallback chain fails."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        details = "; ".join(f"{provider}: {reason}" for provider, reason in errors.items())
        super().__init__(f"All LLM providers failed. Details: {details}")


@dataclass
class RoutedResponse:
    content: str
    provider: str
    model: str
    latency_ms: float
    fallback_used: bool
    attempted_providers: list[str] = field(default_factory=list)


@dataclass
class RoutedStream:
    provider: str
    model: str
    fallback_used: bool
    attempted_providers: list[str]
    stream: AsyncIterator[str]
    started_at: float


class FallbackRouter:
    """Routes LLM calls sequentially through providers in priority order."""

    def __init__(
        self,
        providers: list[BaseLLMProvider],
        sanitizer: Optional[Callable[[str], str]] = None,
    ) -> None:
        if not providers:
            raise ValueError("FallbackRouter requires at least one provider.")
        self.providers = providers
        self._sanitize = sanitizer or (lambda text: text)

    def _safe_reason(self, exc: Exception) -> str:
        raw = exc.message if isinstance(exc, ProviderError) else str(exc)
        return self._sanitize(raw)

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> RoutedResponse:
        attempted: list[str] = []
        errors: dict[str, str] = {}
        started_at = time.perf_counter()

        for index, provider in enumerate(self.providers):
            attempted.append(provider.name)
            try:
                result = await provider.generate(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
                latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
                return RoutedResponse(
                    content=result.content,
                    provider=result.provider,
                    model=result.model,
                    latency_ms=latency_ms,
                    fallback_used=index > 0,
                    attempted_providers=attempted,
                )
            except Exception as exc:
                reason = self._safe_reason(exc)
                errors[provider.name] = reason
                logger.warning(
                    "Provider '%s' failed during generate (attempt %d/%d): %s",
                    provider.name,
                    index + 1,
                    len(self.providers),
                    reason,
                )

        raise AllProvidersFailedError(errors)

    async def start_stream(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> RoutedStream:
        """Select the first working provider by pulling the opening chunk before streaming."""
        attempted: list[str] = []
        errors: dict[str, str] = {}
        started_at = time.perf_counter()

        for index, provider in enumerate(self.providers):
            attempted.append(provider.name)
            try:
                raw_stream = provider.stream(
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                first_chunk = await raw_stream.__anext__()

                async def _chained_stream(
                    initial: str = first_chunk,
                    iterator: AsyncIterator[str] = raw_stream,
                ) -> AsyncIterator[str]:
                    yield initial
                    async for chunk in iterator:
                        yield chunk

                return RoutedStream(
                    provider=provider.name,
                    model=provider.model,
                    fallback_used=index > 0,
                    attempted_providers=attempted,
                    stream=_chained_stream(),
                    started_at=started_at,
                )
            except StopAsyncIteration:
                reason = "Provider closed stream without emitting content."
                errors[provider.name] = reason
                logger.warning("Provider '%s' returned an empty stream.", provider.name)
            except Exception as exc:
                reason = self._safe_reason(exc)
                errors[provider.name] = reason
                logger.warning(
                    "Provider '%s' failed during stream startup (attempt %d/%d): %s",
                    provider.name,
                    index + 1,
                    len(self.providers),
                    reason,
                )

        raise AllProvidersFailedError(errors)
