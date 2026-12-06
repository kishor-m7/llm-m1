"""Google Gemini provider adapter using the official google-genai SDK."""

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


class GeminiProvider(BaseLLMProvider):
    """Primary LLM provider backed by the Google Gemini API."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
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
            from google import genai
        except ImportError as exc:
            raise ProviderError(
                self.name,
                "google-genai SDK is not installed. Run 'pip install google-genai'.",
            ) from exc
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_config(
        self,
        *,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> Any:
        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        try:
            from google.genai import types

            return types.GenerateContentConfig(**config_kwargs)
        except ImportError:
            return config_kwargs

    def _classify_error(self, exc: Exception) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            return ProviderTimeoutError(self.name, f"Request timed out after {self.timeout}s.")

        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        message = str(exc)
        lowered = message.lower()

        if status_code == 429 or "429" in lowered or "rate limit" in lowered or "quota" in lowered:
            return ProviderRateLimitError(self.name, "Rate limit or quota exceeded.", status_code=429)
        if status_code in (401, 403) or "api key" in lowered or "unauthorized" in lowered or "permission" in lowered:
            return ProviderAuthError(self.name, "Authentication failed.", status_code=status_code or 401)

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
        config = self._build_config(
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                ),
                timeout=self.timeout,
            )
            content = (getattr(response, "text", None) or "").strip()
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
        config = self._build_config(
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
        )

        try:
            stream_response = await asyncio.wait_for(
                client.aio.models.generate_content_stream(
                    model=self.model,
                    contents=prompt,
                    config=config,
                ),
                timeout=self.timeout,
            )
            async for chunk in stream_response:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
        except Exception as exc:
            raise self._classify_error(exc) from exc
