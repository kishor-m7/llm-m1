"""Unit tests for Gemini, Groq, and NVIDIA providers using mocked SDK/HTTP clients."""

import asyncio
from collections.abc import AsyncIterator
import json
from types import SimpleNamespace
import unittest

import httpx

from app.providers.base import (
    ProviderAuthError,
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.nvidia import NvidiaProvider


async def _async_iter(items):
    for item in items:
        yield item


class TestGeminiProvider(unittest.IsolatedAsyncioTestCase):
    async def test_gemini_generate_success(self) -> None:
        async def fake_generate_content(**kwargs):
            return SimpleNamespace(text="Machine learning lets computers learn from data.")

        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
        )
        provider = GeminiProvider(api_key="test-key", model="gemini-2.5-flash", client=fake_client)

        result = await provider.generate("Explain machine learning")
        self.assertEqual(result.provider, "gemini")
        self.assertEqual(result.model, "gemini-2.5-flash")
        self.assertIn("Machine learning", result.content)

    async def test_gemini_stream_success(self) -> None:
        async def fake_generate_content_stream(**kwargs):
            return _async_iter([SimpleNamespace(text="Hello "), SimpleNamespace(text="world!")])

        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=fake_generate_content_stream))
        )
        provider = GeminiProvider(api_key="test-key", client=fake_client)

        chunks = [chunk async for chunk in provider.stream("Say hello")]
        self.assertEqual(chunks, ["Hello ", "world!"])

    async def test_gemini_rate_limit_error(self) -> None:
        async def fake_generate_content(**kwargs):
            err = RuntimeError("429 Resource exhausted: quota exceeded")
            err.code = 429
            raise err

        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
        )
        provider = GeminiProvider(api_key="test-key", client=fake_client)

        with self.assertRaises(ProviderRateLimitError):
            await provider.generate("Hi")

    async def test_gemini_missing_key_raises_config_error(self) -> None:
        provider = GeminiProvider(api_key="your_gemini_api_key_here")
        with self.assertRaises(ProviderConfigError):
            await provider.generate("Hi")


class TestGroqProvider(unittest.IsolatedAsyncioTestCase):
    async def test_groq_generate_success(self) -> None:
        async def fake_create(**kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Groq response text"))]
            )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        )
        provider = GroqProvider(api_key="test-key", model="llama-3.3-70b-versatile", client=fake_client)

        result = await provider.generate("Hello")
        self.assertEqual(result.provider, "groq")
        self.assertEqual(result.content, "Groq response text")

    async def test_groq_stream_success(self) -> None:
        async def fake_create(**kwargs):
            return _async_iter(
                [
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Fast "))]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="tokens"))]),
                ]
            )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        )
        provider = GroqProvider(api_key="test-key", client=fake_client)

        chunks = [chunk async for chunk in provider.stream("Stream this")]
        self.assertEqual(chunks, ["Fast ", "tokens"])

    async def test_groq_timeout_error(self) -> None:
        async def fake_create(**kwargs):
            await asyncio.sleep(0.2)

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
        )
        provider = GroqProvider(api_key="test-key", timeout=0.01, client=fake_client)

        with self.assertRaises(ProviderTimeoutError):
            await provider.generate("Slow request")


class TestNvidiaProvider(unittest.IsolatedAsyncioTestCase):
    async def test_nvidia_generate_success(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "NVIDIA NIM answer"}}]},
            )

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = NvidiaProvider(api_key="nvapi-test", http_client=client)
            result = await provider.generate("Hello NVIDIA")

        self.assertEqual(result.provider, "nvidia")
        self.assertEqual(result.content, "NVIDIA NIM answer")

    async def test_nvidia_stream_success(self) -> None:
        sse_body = (
            f"data: {json.dumps({'choices': [{'delta': {'content': 'Chunk 1 '}}]})}\n\n"
            f"data: {json.dumps({'choices': [{'delta': {'content': 'Chunk 2'}}]})}\n\n"
            "data: [DONE]\n\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_body.encode("utf-8"),
            )

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = NvidiaProvider(api_key="nvapi-test", http_client=client)
            chunks = [chunk async for chunk in provider.stream("Stream test")]

        self.assertEqual(chunks, ["Chunk 1 ", "Chunk 2"])

    async def test_nvidia_auth_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": "Unauthorized"})

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            provider = NvidiaProvider(api_key="bad-key", http_client=client)
            with self.assertRaises(ProviderAuthError):
                await provider.generate("Hello")


if __name__ == "__main__":
    unittest.main()
