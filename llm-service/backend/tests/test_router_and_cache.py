"""Unit tests for FallbackRouter priority, secret sanitization, and ResponseCache TTL behavior."""

from collections.abc import AsyncIterator
import time
from typing import Optional
import unittest

from app.providers.base import BaseLLMProvider, ProviderError, ProviderRateLimitError, ProviderResult
from app.services.cache import ResponseCache
from app.services.router import AllProvidersFailedError, FallbackRouter


class StubProvider(BaseLLMProvider):
    def __init__(
        self,
        name: str,
        model: str = "stub-model",
        response: Optional[str] = None,
        chunks: Optional[list[str]] = None,
        error: Optional[Exception] = None,
    ) -> None:
        super().__init__(api_key="stub-key", model=model)
        self.name = name
        self._response = response or f"Response from {name}"
        self._chunks = chunks if chunks is not None else [f"Part1-{name} ", f"Part2-{name}"]
        self._error = error
        self.calls = 0

    async def generate(self, prompt: str, **kwargs) -> ProviderResult:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return ProviderResult(content=self._response, provider=self.name, model=self.model)

    async def stream(self, prompt: str, **kwargs) -> AsyncIterator[str]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        for chunk in self._chunks:
            yield chunk


class TestFallbackRouter(unittest.IsolatedAsyncioTestCase):
    async def test_primary_provider_succeeds_without_fallback(self) -> None:
        gemini = StubProvider("gemini", response="Gemini reply")
        groq = StubProvider("groq", response="Groq reply")
        nvidia = StubProvider("nvidia", response="NVIDIA reply")

        router = FallbackRouter([gemini, groq, nvidia])
        result = await router.generate("Hello")

        self.assertEqual(result.provider, "gemini")
        self.assertFalse(result.fallback_used)
        self.assertEqual(result.attempted_providers, ["gemini"])
        self.assertEqual(groq.calls, 0)
        self.assertEqual(nvidia.calls, 0)

    async def test_fallback_from_gemini_to_groq(self) -> None:
        gemini = StubProvider("gemini", error=ProviderRateLimitError("gemini", "429 limit"))
        groq = StubProvider("groq", response="Groq fallback reply")
        nvidia = StubProvider("nvidia")

        router = FallbackRouter([gemini, groq, nvidia])
        result = await router.generate("Hello")

        self.assertEqual(result.provider, "groq")
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.attempted_providers, ["gemini", "groq"])
        self.assertEqual(nvidia.calls, 0)

    async def test_fallback_from_gemini_and_groq_to_nvidia(self) -> None:
        gemini = StubProvider("gemini", error=ProviderError("gemini", "Down"))
        groq = StubProvider("groq", error=ProviderError("groq", "Timeout"))
        nvidia = StubProvider("nvidia", response="NVIDIA final fallback")

        router = FallbackRouter([gemini, groq, nvidia])
        result = await router.generate("Hello")

        self.assertEqual(result.provider, "nvidia")
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.attempted_providers, ["gemini", "groq", "nvidia"])

    async def test_all_providers_fail_sanitizes_secrets(self) -> None:
        secret_key = "SUPER_SECRET_KEY_12345"
        gemini = StubProvider("gemini", error=ProviderError("gemini", f"Failed with {secret_key}"))
        groq = StubProvider("groq", error=ProviderError("groq", "Rate limited"))

        router = FallbackRouter(
            [gemini, groq],
            sanitizer=lambda text: text.replace(secret_key, "[REDACTED]"),
        )

        with self.assertRaises(AllProvidersFailedError) as ctx:
            await router.generate("Hello")

        self.assertNotIn(secret_key, str(ctx.exception))
        self.assertIn("[REDACTED]", ctx.exception.errors["gemini"])

    async def test_stream_fallback_when_primary_fails(self) -> None:
        gemini = StubProvider("gemini", error=ProviderError("gemini", "Stream failed"))
        groq = StubProvider("groq", chunks=["Hello ", "from Groq"])

        router = FallbackRouter([gemini, groq])
        routed = await router.start_stream("Stream me")
        chunks = [c async for c in routed.stream]

        self.assertEqual(routed.provider, "groq")
        self.assertTrue(routed.fallback_used)
        self.assertEqual(chunks, ["Hello ", "from Groq"])


class TestResponseCache(unittest.TestCase):
    def test_cache_hit_and_miss_with_normalization(self) -> None:
        cache = ResponseCache(ttl_seconds=60)
        key1 = cache.build_key("chat", "  Explain   Machine Learning ")
        key2 = cache.build_key("chat", "explain machine learning")

        self.assertEqual(key1, key2)
        self.assertIsNone(cache.get(key1))

        cache.set(key1, {"content": "Cached answer"})
        self.assertEqual(cache.get(key2), {"content": "Cached answer"})

        stats = cache.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)

    def test_cache_ttl_expiration(self) -> None:
        cache = ResponseCache(ttl_seconds=1)
        key = cache.build_key("chat", "short lived")
        cache.set(key, {"content": "temp"})
        self.assertIsNotNone(cache.get(key))

        # Force expiration without sleeping a full second
        cache._store[key].expires_at = time.monotonic() - 1
        self.assertIsNone(cache.get(key))


if __name__ == "__main__":
    unittest.main()
