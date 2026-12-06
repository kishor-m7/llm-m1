"""End-to-end FastAPI endpoint tests for /health, /models, /chat, and /extract."""

import json
import unittest

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers.base import ProviderError, ProviderRateLimitError
from app.services.cache import ResponseCache
from tests.test_router_and_cache import StubProvider


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        event_name = "message"
        data_payload = None
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_payload = json.loads(line[len("data:") :].strip())
        if data_payload is not None:
            events.append((event_name, data_payload))
    return events


class TestEndpoints(unittest.TestCase):
    def _build_client(self, providers, ttl_seconds: int = 300) -> TestClient:
        settings = Settings(
            APP_ENV="test",
            GEMINI_API_KEY="test-gemini-key",
            GROQ_API_KEY="test-groq-key",
            NVIDIA_API_KEY="",
        )
        app = create_app(
            settings=settings,
            providers=providers,
            cache=ResponseCache(ttl_seconds=ttl_seconds),
        )
        return TestClient(app)

    def test_health_and_models_endpoints(self) -> None:
        client = self._build_client([StubProvider("gemini"), StubProvider("groq"), StubProvider("nvidia")])

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        models = client.get("/models")
        self.assertEqual(models.status_code, 200)
        data = models.json()
        self.assertEqual(data["fallback_order"], ["gemini", "groq", "nvidia"])
        # Ensure API keys are never exposed in /models
        self.assertNotIn("test-gemini-key", models.text)
        self.assertNotIn("test-groq-key", models.text)

    def test_chat_non_streaming_and_cache_hit(self) -> None:
        gemini = StubProvider("gemini", response="Machine learning finds patterns in data.")
        client = self._build_client([gemini])

        first = client.post("/chat", json={"message": "Explain machine learning", "stream": False})
        self.assertEqual(first.status_code, 200)
        first_body = first.json()
        self.assertEqual(first_body["provider"], "gemini")
        self.assertFalse(first_body["cached"])
        self.assertEqual(gemini.calls, 1)

        # Repeated normalized prompt should hit cache without calling provider again
        second = client.post("/chat", json={"message": "  explain   machine learning ", "stream": False})
        self.assertEqual(second.status_code, 200)
        second_body = second.json()
        self.assertTrue(second_body["cached"])
        self.assertEqual(second_body["response"], first_body["response"])
        self.assertEqual(gemini.calls, 1)

    def test_chat_streaming_sse_and_fallback(self) -> None:
        gemini = StubProvider("gemini", error=ProviderRateLimitError("gemini", "Quota hit"))
        groq = StubProvider("groq", chunks=["Streaming ", "works!"])
        client = self._build_client([gemini, groq])

        response = client.post("/chat", json={"message": "Test streaming", "stream": True})
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertEqual(response.headers["x-llm-provider"], "groq")

        events = _parse_sse_events(response.text)
        event_names = [name for name, _ in events]
        self.assertIn("metadata", event_names)
        self.assertIn("chunk", event_names)
        self.assertIn("done", event_names)

        chunks = [payload["content"] for name, payload in events if name == "chunk"]
        self.assertEqual("".join(chunks), "Streaming works!")

        metadata = next(payload for name, payload in events if name == "metadata")
        self.assertEqual(metadata["provider"], "groq")
        self.assertTrue(metadata["fallback_used"])

    def test_chat_empty_input_returns_422(self) -> None:
        client = self._build_client([StubProvider("gemini")])
        response = client.post("/chat", json={"message": "   ", "stream": False})
        self.assertEqual(response.status_code, 422)

    def test_chat_all_providers_fail_returns_503_and_does_not_cache(self) -> None:
        gemini = StubProvider("gemini", error=ProviderError("gemini", "Down"))
        groq = StubProvider("groq", error=ProviderError("groq", "Rate limit"))
        nvidia = StubProvider("nvidia", error=ProviderError("nvidia", "Timeout"))
        client = self._build_client([gemini, groq, nvidia])

        response = client.post("/chat", json={"message": "Hello", "stream": False})
        self.assertEqual(response.status_code, 503)

        health = client.get("/health").json()
        self.assertEqual(health["cache"]["entries"], 0)

    def test_extract_endpoint_valid_json(self) -> None:
        gemini = StubProvider(
            "gemini",
            response='{"name": "Rahul", "amount": 500, "date": "3 Dec"}',
        )
        client = self._build_client([gemini])

        response = client.post("/extract", json={"text": "Rahul paid 500 rupees on 3 Dec."})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["name"], "Rahul")
        self.assertEqual(body["amount"], 500)
        self.assertEqual(body["date"], "3 Dec")
        self.assertEqual(body["provider"], "gemini")
        self.assertEqual(body["missing_fields"], [])

    def test_extract_endpoint_handles_missing_fields_and_code_fences(self) -> None:
        gemini = StubProvider(
            "gemini",
            response='```json\n{"name": "Asha", "amount": null, "date": "10 Jan"}\n```',
        )
        client = self._build_client([gemini])

        response = client.post("/extract", json={"text": "Asha visited on 10 Jan."})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["name"], "Asha")
        self.assertIsNone(body["amount"])
        self.assertEqual(body["date"], "10 Jan")
        self.assertEqual(body["missing_fields"], ["amount"])

    def test_extract_endpoint_rejects_unstructured_paragraph(self) -> None:
        gemini = StubProvider(
            "gemini",
            response="Sure! Rahul paid 500 rupees on December 3rd.",
        )
        client = self._build_client([gemini])

        response = client.post("/extract", json={"text": "Rahul paid 500 rupees on 3 Dec."})
        self.assertEqual(response.status_code, 502)


if __name__ == "__main__":
    unittest.main()
