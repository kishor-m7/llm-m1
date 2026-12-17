"""Hybrid retrieval combining BM25, dense vector search, and Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

from rag.embeddings import EmbeddingService
from rag.vector_store import VectorStore

DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 20


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase searchable tokens."""
    return re.findall(r"\b\w+\b", text.lower())


class Retriever:
    """Hybrid retrieval using BM25, vector search and RRF."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()
        self.rrf_k = rrf_k

    def _get_corpus(self) -> list[dict[str, Any]]:
        """Load all indexed documents from the vector store."""
        if hasattr(self.vector_store, "all_chunks"):
            return [
                item
                for item in self.vector_store.all_chunks()
                if str(item.get("text", "")).strip()
            ]
        return []

    def _bm25_search(
        self,
        query: str,
        corpus: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Retrieve documents using keyword relevance."""
        if not corpus:
            return []

        tokenized_corpus = [tokenize(item["text"]) for item in corpus]
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []
        for index in ranked_indices:
            if scores[index] <= 0:
                continue

            result = corpus[index].copy()
            result["bm25_score"] = float(scores[index])
            results.append(result)

            if len(results) >= top_k:
                break

        return results

    def _rrf_fusion(
        self,
        vector_results: list[dict[str, Any]],
        bm25_results: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Combine ranked results using Reciprocal Rank Fusion."""
        fused: dict[str, dict[str, Any]] = {}

        for ranked_list in (vector_results, bm25_results):
            for rank, result in enumerate(ranked_list, start=1):
                chunk_id = result["chunk_id"]
                if chunk_id not in fused:
                    fused[chunk_id] = result.copy()
                    fused[chunk_id]["rrf_score"] = 0.0

                fused[chunk_id]["rrf_score"] += 1.0 / (self.rrf_k + rank)
                if "bm25_score" in result:
                    fused[chunk_id]["bm25_score"] = result["bm25_score"]

        results = sorted(
            fused.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )
        return results[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_CANDIDATES,
    ) -> list[dict[str, Any]]:
        """Retrieve candidates using BM25 and vector search."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.embedding_service.embed_query(query)
        vector_results = self.vector_store.search(
            query_embedding=query_embedding,
            n_results=top_k,
        )

        for result in vector_results:
            result["similarity"] = 1.0 - result["distance"]

        corpus = self._get_corpus()
        if not corpus:
            corpus = [
                {
                    "chunk_id": result["chunk_id"],
                    "text": result["text"],
                    "metadata": result.get("metadata", {}),
                }
                for result in vector_results
            ]

        bm25_results = self._bm25_search(query, corpus, top_k)
        return self._rrf_fusion(vector_results, bm25_results, top_k)


if __name__ == "__main__":
    retriever = Retriever()
    questions = [
        "What is a Recurrent Neural Network (RNN) designed for?",
        "What does BERT stand for?",
        "What are the three gates in an LSTM?",
        "How does multi-head attention work?",
    ]

    for question in questions:
        print("\n" + "=" * 70)
        print("QUESTION:", question)
        results = retriever.retrieve(question, top_k=20)
        for rank, result in enumerate(results[:5], start=1):
            print(f"\nRank: {rank}")
            print("Chunk:", result["chunk_id"])
            print("Page:", result["metadata"]["page_number"])
            print("RRF score:", round(result["rrf_score"], 5))
            print("BM25 score:", round(result.get("bm25_score", 0.0), 4))
            print("Vector similarity:", result.get("similarity"))
            print("Text:", result["text"][:350])
