"""End-to-end RAGPipeline orchestrating rewrite, cache, retrieval, rerank, gate, and citations."""

from __future__ import annotations

import logging
from typing import Optional

from app.config import Settings
from app.schemas.request import AnswerResponse, HistoryMessage
from app.services.cache import ResponseCache
from app.services.rag.citations import build_sources_and_footer, verify_and_build_citations
from app.services.rag.embedder import Embedder
from app.services.rag.reranker import Reranker
from app.services.rag.retriever import HybridRetriever
from app.services.rag.rewriter import rewrite_question
from app.services.rag.store import Chunk, VectorStore, build_vector_store
from app.services.router import FallbackRouter

logger = logging.getLogger(__name__)

REFUSAL_ANSWER = "I don't know. I could not find this in the document."

_ANSWER_SYSTEM_PROMPT = (
    "You are a grounded document Q&A assistant. Answer the user's question using ONLY the provided numbered excerpts.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using [p.X] where X is the exact page number of the excerpt.\n"
    "2. Never invent page numbers or facts not present in the excerpts.\n"
    "3. If the excerpts do not contain the answer, respond exactly with: "
    f'"{REFUSAL_ANSWER}"'
)


def _format_chunks_prompt(question: str, chunks: list[Chunk]) -> str:
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] {chunk.header_text}\n"
            f"Content:\n{chunk.text}"
        )
    context = "\n\n---\n\n".join(blocks)
    return f"Excerpts:\n{context}\n\nQuestion: {question}\n\nAnswer (with [p.X] citations):"


class RAGPipeline:
    """Grounded RAG pipeline with query rewriting, hybrid retrieval, reranking, gating, and citations."""

    def __init__(
        self,
        *,
        settings: Settings,
        router: FallbackRouter,
        cache: ResponseCache,
        store: Optional[VectorStore] = None,
        embedder: Optional[Embedder] = None,
        reranker: Optional[Reranker] = None,
    ) -> None:
        self.settings = settings
        self.router = router
        self.cache = cache
        self.store = store if store is not None else build_vector_store(settings)
        self.embedder = embedder if embedder is not None else Embedder.from_settings(settings)
        self.reranker = reranker if reranker is not None else Reranker.from_settings(settings)
        self.retriever = HybridRetriever(self.store, self.embedder)

    async def answer(
        self,
        question: str,
        history: Optional[list[HistoryMessage]] = None,
        *,
        use_hybrid: bool = True,
        use_rerank: bool = True,
        use_gate: bool = True,
        use_rewrite: bool = True,
        use_cache: bool = True,
    ) -> AnswerResponse:
        history_list = list(history or [])
        standalone_query = (
            await rewrite_question(question, history_list, self.router)
            if use_rewrite and history_list
            else question.strip()
        )

        cache_key = ResponseCache.build_key("rag_answer", standalone_query)
        if use_cache:
            cached_payload = self.cache.get(cache_key)
            if cached_payload is not None:
                return AnswerResponse(**cached_payload)

        mode = "hybrid" if use_hybrid else "vector_only"
        candidates = await self.retriever.retrieve(
            standalone_query,
            top_k=self.settings.RAG_TOP_K_RETRIEVE,
            mode=mode,
        )

        if not candidates:
            response = AnswerResponse(
                status="not_found",
                answer=REFUSAL_ANSWER,
                sources=[],
                found=False,
                citations=[],
            )
            if use_cache:
                self.cache.set(cache_key, response.model_dump() if hasattr(response, "model_dump") else response.dict())
            return response

        if use_rerank:
            top_chunks = await self.reranker.rerank(
                standalone_query,
                candidates,
                top_k=self.settings.RAG_TOP_K_RERANK,
            )
        else:
            top_chunks = candidates[: self.settings.RAG_TOP_K_RERANK]

        best_score = top_chunks[0].score if top_chunks else 0.0
        if use_gate and best_score < self.settings.RERANK_THRESHOLD:
            logger.info(
                "RAG gate refused query (best_score=%.4f < threshold=%.4f)",
                best_score,
                self.settings.RERANK_THRESHOLD,
            )
            response = AnswerResponse(
                status="not_found",
                answer=REFUSAL_ANSWER,
                sources=[],
                found=False,
                citations=[],
            )
            if use_cache:
                self.cache.set(cache_key, response.model_dump() if hasattr(response, "model_dump") else response.dict())
            return response

        sent_chunks = [item.chunk for item in top_chunks]
        prompt = _format_chunks_prompt(standalone_query, sent_chunks)
        routed = await self.router.generate(
            prompt,
            system_prompt=_ANSWER_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=768,
        )

        raw_answer = routed.content.strip()
        if REFUSAL_ANSWER.lower() in raw_answer.lower() or not raw_answer:
            response = AnswerResponse(
                status="not_found",
                answer=REFUSAL_ANSWER,
                sources=[],
                found=False,
                citations=[],
            )
        else:
            verified_answer, citations = verify_and_build_citations(raw_answer, sent_chunks)
            sources, footer = build_sources_and_footer(sent_chunks)
            final_answer = f"{verified_answer}\n\n{footer}" if footer else verified_answer
            response = AnswerResponse(
                status="success",
                answer=final_answer,
                sources=sources,
                found=True,
                citations=citations,
            )

        if use_cache:
            self.cache.set(cache_key, response.model_dump() if hasattr(response, "model_dump") else response.dict())
        return response
