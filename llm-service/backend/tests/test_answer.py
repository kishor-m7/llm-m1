"""Tests for Lab 2 RAG pipeline: /answer, query rewriting, gate, citations, quality check, and chunking."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.cache import ResponseCache
from app.services.rag.citations import verify_and_build_citations
from app.services.rag.embedder import Embedder, local_hash_embed
from app.services.rag.pipeline import RAGPipeline, REFUSAL_ANSWER
from app.services.rag.reranker import Reranker
from app.services.rag.store import Chunk, LocalVectorStore
from ingest.chunker import chunk_pages
from ingest.parser import ParsedPage, check_section_title
from tests.test_router_and_cache import StubProvider


def _make_sample_store(tmp_path) -> LocalVectorStore:
    chunks = [
        Chunk(
            chunk_id="c1",
            source="guide.pdf",
            section="Gateway Architecture",
            page=2,
            page_type="text",
            text="The response cache uses a default TTL of 300 seconds and holds up to 500 entries.",
            header_text="Document: guide.pdf | Section: Gateway Architecture | Page: 2",
        ),
        Chunk(
            chunk_id="c2",
            source="guide.pdf",
            section="Routing Policy",
            page=4,
            page_type="text",
            text="Requests route through Gemini first, then Groq, then NVIDIA NIM.",
            header_text="Document: guide.pdf | Section: Routing Policy | Page: 4",
        ),
    ]
    vectors = local_hash_embed([f"{c.header_text}\n{c.text}" for c in chunks], dim=128)
    store = LocalVectorStore(tmp_path / "chunks.json", tmp_path / "vectors.npy")
    store.save(chunks, vectors)
    return store


def test_answer_endpoint_grounded_and_strips_hallucinated_citations(tmp_path) -> None:
    store = _make_sample_store(tmp_path)
    stub = StubProvider(
        "gemini",
        response="The cache TTL is 300 seconds [p.2] and not 999 [p.99].",
    )
    settings = Settings(
        APP_ENV="test",
        EMBEDDING_PROVIDER="local_hash",
        RERANKER_PROVIDER="lexical",
        RERANK_THRESHOLD=0.10,
    )
    app = create_app(
        settings=settings,
        providers=[stub],
        cache=ResponseCache(ttl_seconds=300),
    )
    # Inject test store + local_hash embedder matching dim=128
    app.state.rag_pipeline = RAGPipeline(
        settings=settings,
        router=app.state.router,
        cache=app.state.cache,
        store=store,
        embedder=Embedder(provider="local_hash", local_dim=128),
        reranker=Reranker(provider="lexical"),
    )
    client = TestClient(app)

    res = client.post("/answer", json={"question": "What is the response cache TTL?"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "success"
    assert body["found"] is True
    assert "[p.2]" in body["answer"]
    assert "[p.99]" not in body["answer"]
    assert "Sources:\n- guide.pdf, page 2" in body["answer"]
    assert len(body["sources"]) >= 1
    assert body["sources"][0] == {"source": "guide.pdf", "page_number": 2}
    assert len(body["citations"]) == 1
    assert body["citations"][0]["source"] == "guide.pdf"
    assert body["citations"][0]["page"] == 2


def test_gate_refusal_skips_llm_call(tmp_path) -> None:
    store = _make_sample_store(tmp_path)
    stub = StubProvider("gemini", response="Should never be called.")
    settings = Settings(
        APP_ENV="test",
        EMBEDDING_PROVIDER="local_hash",
        RERANKER_PROVIDER="lexical",
        RERANK_THRESHOLD=0.95,  # High threshold forces gate refusal
    )
    app = create_app(settings=settings, providers=[stub], cache=ResponseCache(ttl_seconds=0))
    app.state.rag_pipeline = RAGPipeline(
        settings=settings,
        router=app.state.router,
        cache=app.state.cache,
        store=store,
        embedder=Embedder(provider="local_hash", local_dim=128),
        reranker=Reranker(provider="lexical"),
    )
    client = TestClient(app)

    res = client.post("/answer", json={"question": "What is the Berlin Wi-Fi password?"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "not_found"
    assert body["found"] is False
    assert body["answer"] == REFUSAL_ANSWER
    assert body["sources"] == []
    assert body["citations"] == []
    assert "Sources:" not in body["answer"]
    assert stub.calls == 0


def test_followup_rewriting_uses_history(tmp_path) -> None:
    store = _make_sample_store(tmp_path)
    # First call: rewriter; second call: answer generator
    stub = StubProvider("gemini", response="What is the response cache TTL? [p.2]")
    settings = Settings(
        APP_ENV="test",
        EMBEDDING_PROVIDER="local_hash",
        RERANKER_PROVIDER="lexical",
        RERANK_THRESHOLD=0.05,
    )
    app = create_app(settings=settings, providers=[stub], cache=ResponseCache(ttl_seconds=0))
    app.state.rag_pipeline = RAGPipeline(
        settings=settings,
        router=app.state.router,
        cache=app.state.cache,
        store=store,
        embedder=Embedder(provider="local_hash", local_dim=128),
        reranker=Reranker(provider="lexical"),
    )
    client = TestClient(app)

    res = client.post(
        "/answer",
        json={
            "question": "What is its default TTL?",
            "history": [
                {"role": "user", "content": "Tell me about the response cache."},
                {"role": "assistant", "content": "It stores normalized prompt responses."},
            ],
        },
    )
    assert res.status_code == 200
    assert stub.calls == 2  # 1 rewrite + 1 answer


def test_verify_and_build_citations_strips_unverified_pages() -> None:
    sent = [
        Chunk(
            chunk_id="c1",
            source="doc.pdf",
            section="Intro",
            page=3,
            page_type="text",
            text="Valid excerpt on page three.",
            header_text="Document: doc.pdf | Section: Intro | Page: 3",
        )
    ]
    cleaned, citations = verify_and_build_citations("Fact A [p.3] and Fact B [p.12].", sent)
    assert "[p.3]" in cleaned
    assert "[p.12]" not in cleaned
    assert len(citations) == 1
    assert citations[0].page == 3


def test_section_title_quality_check() -> None:
    flagged_digits, reason_digits = check_section_title("12345")
    assert flagged_digits is True
    assert reason_digits == "needs a person to check"

    flagged_short, reason_short = check_section_title("A1")
    assert flagged_short is True
    assert reason_short == "needs a person to check"

    ok_flag, ok_reason = check_section_title("Architecture Overview")
    assert ok_flag is False
    assert ok_reason == ""


def test_table_chunking_keeps_table_intact() -> None:
    long_table = "| ColA | ColB |\n| --- | --- |\n" + "\n".join(
        f"| row_{i}_alpha | value_{i}_beta_gamma_delta |" for i in range(60)
    )
    pages = [
        ParsedPage(
            source="report.pdf",
            page=7,
            page_type="table",
            section="Metrics Table",
            text=long_table,
        )
    ]
    chunks = chunk_pages(pages, chunk_words=120, overlap_words=30)
    assert len(chunks) == 1
    assert chunks[0].page_type == "table"
    assert chunks[0].text == long_table.strip()
