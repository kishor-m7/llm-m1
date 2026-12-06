"""Groq provider adapter using the official AsyncGroq SDK."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any, Optional

from app.providers.base import (
    BaseLLMProvider,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResult,
    ProviderTimeoutError,
)


class GroqProvider(BaseLLMProvider):
    """First fallback LLM provider backed by the Groq API."""

    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        timeout: float = 30.0,
        client: Optional[Any] = None,
    ) -> None:
        super().__init__(api_key=api_key, model=model, timeout=timeout)
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        self._ensure_configured()
        try:
            from groq import AsyncGroq
        except ImportError as exc:
            raise ProviderError(
                self.name,
                "groq SDK is not installed. Run 'pip install groq'.",
            ) from exc
        self._client = AsyncGroq(api_key=self.api_key, timeout=self.timeout)
        return self._client

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _classify_error(self, exc: Exception) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            return ProviderTimeoutError(self.name, f"Request timed out after {self.timeout}s.")

        status_code = getattr(exc, "status_code", None)
        message = str(exc)
        lowered = message.lower()

        if status_code == 429 or "429" in lowered or "rate limit" in lowered:
            return ProviderRateLimitError(self.name, "Rate limit exceeded.", status_code=429)
        if status_code in (401, 403) or "invalid api key" in lowered or "unauthorized" in lowered:
            return ProviderAuthError(self.name, "Authentication failed.", status_code=status_code or 401)
        if "timeout" in lowered or "timed out" in lowered:
            return ProviderTimeoutError(self.name, f"Request timed out after {self.timeout}s.")

        return ProviderError(self.name, f"Generation failed: {message}", status_code=status_code)

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> ProviderResult:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(**kwargs),
                timeout=self.timeout,
            )
            choices = getattr(response, "choices", None) or []
            if not choices:
                raise ProviderError(self.name, "Provider returned no choices.")
            content = (getattr(choices[0].message, "content", None) or "").strip()
            if not content:
                raise ProviderError(self.name, "Provider returned an empty response.")
            return ProviderResult(content=content, provider=self.name, model=self.model)
        except Exception as exc:
            raise self._classify_error(exc) from exc

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        try:
            stream_response = await asyncio.wait_for(
                client.chat.completions.create(**kwargs),
                timeout=self.timeout,
            )
            async for chunk in stream_response:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None) if delta else None
                if text:
                    yield text
        except Exception as exc:
            raise self._classify_error(exc) from exc
