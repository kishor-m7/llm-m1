"""Generate a starter sample vector store when data/raw/ contains no PDFs."""

from __future__ import annotations

import asyncio
from pathlib import Path

from app.config import get_settings
from app.services.rag.embedder import Embedder
from app.services.rag.store import Chunk, LocalVectorStore


STARTER_CHUNKS: list[Chunk] = [
    Chunk(
        chunk_id="sample-p1-c0",
        source="sample_handbook.pdf",
        section="Gateway Routing & Timeouts",
        page=1,
        page_type="text",
        text=(
            "The Multi-Provider LLM Gateway routes requests sequentially through Gemini first, "
            "then Groq, and finally NVIDIA NIM as the third fallback provider. The standard API "
            "request timeout for gateway providers is 30 seconds (PROVIDER_TIMEOUT_SECONDS=30.0)."
        ),
        header_text="Document: sample_handbook.pdf | Section: Gateway Routing & Timeouts | Page: 1",
    ),
    Chunk(
        chunk_id="sample-p2-c0",
        source="sample_handbook.pdf",
        section="Response Caching",
        page=2,
        page_type="text",
        text=(
            "The in-memory response cache uses a default TTL of 300 seconds (CACHE_TTL_SECONDS=300) "
            "and holds up to 500 entries (CACHE_MAX_SIZE=500) using LRU eviction."
        ),
        header_text="Document: sample_handbook.pdf | Section: Response Caching | Page: 2",
    ),
    Chunk(
        chunk_id="sample-p3-c0",
        source="sample_handbook.pdf",
        section="Chunking & Hybrid Retrieval",
        page=3,
        page_type="text",
        text=(
            "Text and scanned pages are split into 120 words per chunk with 30 words overlap. "
            "Hybrid retrieval combines BM25 keyword search and vector cosine similarity search "
            "merged using Reciprocal Rank Fusion (RRF)."
        ),
        header_text="Document: sample_handbook.pdf | Section: Chunking & Hybrid Retrieval | Page: 3",
    ),
    Chunk(
        chunk_id="sample-p4-c0",
        source="sample_handbook.pdf",
        section="Retrieval & Reranking",
        page=4,
        page_type="text",
        text=(
            "The retriever fetches 20 candidates (RAG_TOP_K_RETRIEVE=20) before reranking. "
            "The reranker narrows those down to the top 5 chunks (RAG_TOP_K_RERANK=5) sent to the LLM."
        ),
        header_text="Document: sample_handbook.pdf | Section: Retrieval & Reranking | Page: 4",
    ),
    Chunk(
        chunk_id="sample-p5-c0",
        source="sample_handbook.pdf",
        section="Relevance Gate & Citation Verification",
        page=5,
        page_type="text",
        text=(
            "When the best rerank score is below RERANK_THRESHOLD, the gate refuses without calling "
            "the LLM and returns 'I don't know. I could not find this in the document.' "
            "Any hallucinated [p.X] page tags not present in the 5 sent chunks are stripped by citation verification."
        ),
        header_text="Document: sample_handbook.pdf | Section: Relevance Gate & Citation Verification | Page: 5",
    ),
    Chunk(
        chunk_id="sample-p6-c0",
        source="sample_handbook.pdf",
        section="PDF Parsing & Quality Checks",
        page=6,
        page_type="text",
        text=(
            "A PDF page with fewer than 20 extracted words is routed to Gemini Vision OCR or pytesseract fallback. "
            "The section title quality check flags any section title that is digits-only or has fewer than 3 letters "
            "with needs_review=True and review_reason='needs a person to check'."
        ),
        header_text="Document: sample_handbook.pdf | Section: PDF Parsing & Quality Checks | Page: 6",
    ),
    Chunk(
        chunk_id="sample-p7-c0",
        source="sample_handbook.pdf",
        section="Model Configuration Table",
        page=7,
        page_type="table",
        text=(
            "| Component | Provider | Model |\n"
            "| --- | --- | --- |\n"
            "| Embedding | nvidia | nvidia/nv-embedqa-e5-v5 |\n"
            "| Reranker | nvidia | nvidia/nv-rerankqa-mistral-4b-v3 |\n"
            "| Evaluation Judge | groq | llama-3.3-70b-versatile |"
        ),
        header_text="Document: sample_handbook.pdf | Section: Model Configuration Table | Page: 7",
    ),
    Chunk(
        chunk_id="sample-p8-c0",
        source="sample_handbook.pdf",
        section="Deployment & Parsing Table",
        page=8,
        page_type="table",
        text=(
            "| Setting / Tool | Value / Purpose |\n"
            "| --- | --- |\n"
            "| Render Free Tier RAM Limit | 512 MB |\n"
            "| Table Extraction Library | pdfplumber (Markdown tables) |\n"
            "| Default RERANK_THRESHOLD | 0.25 |"
        ),
        header_text="Document: sample_handbook.pdf | Section: Deployment & Parsing Table | Page: 8",
    ),
    Chunk(
        chunk_id="sample-p9-c0",
        source="sample_handbook.pdf",
        section="Scanned Operations Memo",
        page=9,
        page_type="scan",
        text=(
            "Q4 Architecture Review Sign-off: Approved by Priya Nair, Principal Platform Architect. "
            "The incident response SLA for P1 gateway outages is 15 minutes."
        ),
        header_text="Document: sample_handbook.pdf | Section: Scanned Operations Memo | Page: 9",
    ),
    Chunk(
        chunk_id="sample-p10-c0",
        source="sample_handbook.pdf",
        section="Scanned Storage Architecture Note",
        page=10,
        page_type="scan",
        text=(
            "Local vector persistence uses chunks.json and vectors.npy. "
            "When VECTOR_STORE_BACKEND is set to pgvector, PostgreSQL requires the pgvector (vector) extension."
        ),
        header_text="Document: sample_handbook.pdf | Section: Scanned Storage Architecture Note | Page: 10",
    ),
    Chunk(
        chunk_id="sample-p11-c0",
        source="sample_handbook.pdf",
        section="Scanned API Contract Addendum",
        page=11,
        page_type="scan",
        text=(
            "The Document Q&A RAG pipeline is exposed at POST /answer. "
            "The maximum allowed length for a question on POST /answer is 4000 characters."
        ),
        header_text="Document: sample_handbook.pdf | Section: Scanned API Contract Addendum | Page: 11",
    ),
]


async def build_starter_store() -> None:
    settings = get_settings()
    embedder = Embedder.from_settings(settings)
    texts = [f"{c.header_text}\n{c.text}" for c in STARTER_CHUNKS]
    vectors = await embedder.embed_texts(texts, input_type="passage")
    store = LocalVectorStore(Path(settings.CHUNKS_PATH), Path(settings.VECTORS_PATH))
    store.save(STARTER_CHUNKS, vectors)
    print(f"Saved {len(STARTER_CHUNKS)} starter chunks to {settings.CHUNKS_PATH} and {settings.VECTORS_PATH}")


if __name__ == "__main__":
    asyncio.run(build_starter_store())
