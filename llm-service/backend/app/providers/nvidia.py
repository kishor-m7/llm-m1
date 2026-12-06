"""NVIDIA NIM provider adapter using async HTTPX against the OpenAI-compatible API."""

from collections.abc import AsyncIterator
import json
from typing import Any, Optional

import httpx

from app.providers.base import (
    BaseLLMProvider,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResult,
    ProviderTimeoutError,
)


class NvidiaProvider(BaseLLMProvider):
    """Second fallback LLM provider backed by NVIDIA's OpenAI-compatible NIM API."""

    name = "nvidia"

    def __init__(
        self,
        api_key: str,
        model: str = "meta/llama-3.1-8b-instruct",
        base_url: str = "https://integrate.api.nvidia.com/v1",
        timeout: float = 30.0,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        super().__init__(api_key=api_key, model=model, timeout=timeout)
        self.base_url = base_url.rstrip("/")
        self._external_client = http_client

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        if response.status_code == 429:
            raise ProviderRateLimitError(self.name, "Rate limit exceeded.", status_code=429)
        if response.status_code in (401, 403):
            raise ProviderAuthError(self.name, "Authentication failed.", status_code=response.status_code)
        raise ProviderError(
            self.name,
            f"Upstream HTTP error {response.status_code}.",
            status_code=response.status_code,
        )

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> ProviderResult:
        if self._external_client is None:
            self._ensure_configured()

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        url = f"{self.base_url}/chat/completions"

        try:
            if self._external_client is not None:
                response = await self._external_client.post(url, headers=self._headers(), json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(url, headers=self._headers(), json=payload)

            self._raise_for_status(response)
            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                raise ProviderError(self.name, "Provider returned no choices.")
            content = (choices[0].get("message", {}).get("content") or "").strip()
            if not content:
                raise ProviderError(self.name, "Provider returned an empty response.")
            return ProviderResult(content=content, provider=self.name, model=self.model)
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(self.name, f"Request timed out after {self.timeout}s.") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"HTTP transport error: {exc}") from exc
        except (ValueError, KeyError) as exc:
            raise ProviderError(self.name, f"Malformed response payload: {exc}") from exc

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        if self._external_client is None:
            self._ensure_configured()

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        url = f"{self.base_url}/chat/completions"
        headers = {**self._headers(), "Accept": "text/event-stream"}

        async def _consume(client: httpx.AsyncClient) -> AsyncIterator[str]:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                self._raise_for_status(response)
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw_data = line[len("data:") :].strip()
                    if raw_data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        yield text

        try:
            if self._external_client is not None:
                async for text in _consume(self._external_client):
                    yield text
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    async for text in _consume(client):
                        yield text
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(self.name, f"Streaming request timed out after {self.timeout}s.") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, f"Streaming HTTP transport error: {exc}") from exc
