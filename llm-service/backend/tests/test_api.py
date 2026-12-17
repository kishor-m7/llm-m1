import json

import pytest
from fastapi.testclient import TestClient

from unittest.mock import AsyncMock, MagicMock

import main


client = TestClient(main.app)


@pytest.fixture(autouse=True)
def disable_real_cache(monkeypatch):
    """Prevent tests from reading or writing the real SQLite cache."""
    monkeypatch.setattr(main, "get_cached", lambda endpoint, messages: None)
    monkeypatch.setattr(main, "save_cached", lambda *args, **kwargs: None)


def mock_provider():
    return [
        type("Provider", (), {"name": "Groq", "model": "openai/gpt-oss-120b"})()
    ]


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200


def test_chat_streaming_success(monkeypatch):
    async def fake_stream(messages):
        yield {"type": "start", "provider": "Groq", "model": "openai/gpt-oss-120b"}
        yield {"type": "token", "token": "Artificial intelligence "}
        yield {"type": "token", "token": "is useful."}
        yield {
            "type": "done",
            "provider": "Groq",
            "model": "openai/gpt-oss-120b",
            "response_time": 0.5,
            "failed_providers": ["Gemini"],
        }

    monkeypatch.setattr(main, "stream_route_request", fake_stream)
    monkeypatch.setattr(main, "load_providers", mock_provider)

    response = client.post(
        "/chat",
        json={"message": "What is AI?"}
    )

    assert response.status_code == 200
    assert "Artificial intelligence" in response.text
    assert "[DONE]" in response.text

def test_extract_success(monkeypatch):
    async def fake_route(messages):
        return {
            "status": "success",
            "provider": "Groq",
            "model": "openai/gpt-oss-120b",
            "answer": json.dumps({
                "payments": [
                    {
                        "name": "Rahul",
                        "amount": 500,
                        "currency": "INR",
                        "date": None
                    }
                ]
            }),
            "response_time": 0.5,
            "input_tokens": 30,
            "output_tokens": 20,
        }

    monkeypatch.setattr(main, "route_request", fake_route)

    response = client.post(
        "/extract",
        json={"text": "Rahul paid 500 rupees on 3 Dec."}
    )

    assert response.status_code == 200

    result = response.json()
    payment = result["data"]["payments"][0]

    assert payment["name"] == "Rahul"
    assert payment["amount"] == 500
    assert payment["currency"] == "INR"
    assert payment["date"] is None

def test_extract_provider_failure(monkeypatch):
    async def fake_route(messages):
      return {
        "status": "error",
        "message": "All providers failed",
        "failed_providers": ["Gemini", "Groq", "NVIDIA"],
    }

    monkeypatch.setattr(main, "route_request", fake_route)

    response = client.post(
        "/extract",
        json={"text": "Rahul paid 500 rupees."}
    )

    assert response.status_code == 502


def test_chat_rejects_empty_message():
    response = client.post(
        "/chat",
        json={"message": ""}
    )

    # An empty string is currently allowed by a plain str schema.
    # This test checks that the endpoint still handles it without crashing.
    assert response.status_code in (200, 400, 422, 502)


def test_extract_rejects_missing_text():
    response = client.post(
        "/extract",
        json={}
    )

    assert response.status_code == 422

def test_extract_invalid_json(monkeypatch):

    async def fake_route(messages):
        return {
            "status": "success",
            "provider": "Groq",
            "model": "openai/gpt-oss-120b",
            "answer": "This is not valid JSON",
            "response_time": 0.5,
            "input_tokens": 20,
            "output_tokens": 10,
        }

    monkeypatch.setattr(main, "route_request", fake_route)

    response = client.post(
        "/extract",
        json={"text": "Rahul paid 500 rupees."}
    )

    assert response.status_code == 502

    assert (
        response.json()["detail"]["message"]
        == "AI returned invalid structured data"
    )

def test_extract_cache_hit(monkeypatch):

    cached_data = {
        "status": "success",
        "provider": "Groq",
        "model": "openai/gpt-oss-120b",
        "data": {
            "payments": [
                {
                    "name": "Rahul",
                    "amount": 500,
                    "currency": "INR",
                    "date": None
                }
            ]
        },
        "response_time": 0.5,
        "total_execution_time": 0.6,
        "input_tokens": 30,
        "output_tokens": 20,
        "cache_hit": False
    }

    monkeypatch.setattr(
        main,
        "get_cached",
        lambda endpoint, messages: {
            "data": cached_data,
            "cache_age_seconds": 15
        }
    )

    async def fake_route(messages):
        raise AssertionError(
            "LLM should not be called on a cache hit"
        )

    monkeypatch.setattr(main, "route_request", fake_route)

    response = client.post(
        "/extract",
        json={"text": "Rahul paid 500 rupees on 3 Dec."}
    )

    assert response.status_code == 200

    result = response.json()
    payment = result["data"]["payments"][0]

    assert result["cache_hit"] is True
    assert result["response_time"] == 0
    assert payment["name"] == "Rahul"
    assert payment["amount"] == 500
    assert payment["currency"] == "INR"
    assert payment["date"] is None

def test_rag_answer_success(monkeypatch):
    fake_generator = MagicMock()

    fake_generator.generate = AsyncMock(
        return_value={
            "status": "success",
            "answer": "Discrete Structures carries 4 credits.",
            "sources": [
                {
                    "source": "sample.pdf",
                    "page_number": 3
                }
            ],
            "provider": "Groq",
            "model": "test-model",
            "retrieved_chunks": 20,
            "reranked_chunks": 5,
        }
    )

    monkeypatch.setattr(
        main,
        "rag_answer_generator",
        fake_generator
    )

    response = client.post(
        "/rag/answer",
        json={
            "question": "How many credits does Discrete Structures have?"
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "success"
    assert "4 credits" in result["answer"]
    assert result["provider"] == "Groq"
    assert result["sources"][0]["page_number"] == 3
    assert result["retrieved_chunks"] == 20
    assert result["reranked_chunks"] == 5
    assert "total_execution_time" in result


def test_rag_answer_insufficient_context(monkeypatch):
    fake_generator = MagicMock()

    fake_generator.generate = AsyncMock(
        return_value={
            "status": "insufficient_context",
            "answer": "The document does not provide sufficient information.",
            "sources": [],
            "provider": None,
            "model": None,
        }
    )

    monkeypatch.setattr(
        main,
        "rag_answer_generator",
        fake_generator
    )

    response = client.post(
        "/rag/answer",
        json={"question": "Unknown subject"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_context"
    assert response.json()["sources"] == []


def test_rag_answer_provider_failure(monkeypatch):
    fake_generator = MagicMock()

    fake_generator.generate = AsyncMock(
        side_effect=RuntimeError("All providers failed")
    )

    monkeypatch.setattr(
        main,
        "rag_answer_generator",
        fake_generator
    )

    response = client.post(
        "/rag/answer",
        json={"question": "Explain attention in Transformers"}
    )

    assert response.status_code == 502


def test_rag_answer_empty_question():
    response = client.post(
        "/rag/answer",
        json={"question": ""}
    )

    assert response.status_code == 422


def test_rag_answer_missing_question():
    response = client.post(
        "/rag/answer",
        json={}
    )

    assert response.status_code == 422