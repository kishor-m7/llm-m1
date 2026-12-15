"""Hybrid retriever combining BM25 + vector cosine search via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import re
from typing import Literal

from rank_bm25 import BM25Okapi

from app.services.rag.embedder import Embedder
from app.services.rag.store import Chunk, ScoredChunk, VectorStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """Retrieves candidate chunks using hybrid (BM25 + vector RRF) or vector_only mode."""

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        self._chunks = self.store.all_chunks()
        if not self._chunks:
            self._bm25 = None
            return
        corpus = [_tokenize(f"{c.header_text} {c.text}") for c in self._chunks]
        self._bm25 = BM25Okapi(corpus)

    def _bm25_search(self, query: str, top_k: int) -> list[ScoredChunk]:
        if self._bm25 is None or not self._chunks:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            ScoredChunk(chunk=self._chunks[idx], score=float(scores[idx]))
            for idx in ranked_indices
            if scores[idx] > 0.0
        ]

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 20,
        mode: Literal["hybrid", "vector_only"] = "hybrid",
        rrf_k: int = 60,
    ) -> list[ScoredChunk]:
        if not self._chunks:
            self.refresh_bm25()
        if not self._chunks:
            return []

        query_vec = await self.embedder.embed_query(query)
        vector_hits = self.store.search(query_vec, top_k=top_k)

        if mode == "vector_only":
            return vector_hits[:top_k]

        bm25_hits = self._bm25_search(query, top_k=top_k)
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, Chunk] = {}

        for rank, item in enumerate(vector_hits, start=1):
            cid = item.chunk.chunk_id
            chunk_map[cid] = item.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, item in enumerate(bm25_hits, start=1):
            cid = item.chunk.chunk_id
            chunk_map[cid] = item.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        merged = sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
        return [ScoredChunk(chunk=chunk_map[cid], score=score) for cid, score in merged]
