
from typing import Any

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Rerank retrieved document chunks using a Cross-Encoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load_model(self):
        """Load the Cross-Encoder only when first needed."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
            )

        return self._model

    def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Score and reorder retrieved chunks for a given query."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not results:
            return []

        for result in results:
            if not isinstance(result.get("text"), str):
                raise ValueError("Every result must contain text.")

            if not result["text"].strip():
                raise ValueError("Result text cannot be empty.")

        model = self._load_model()

        pairs = [
            (query, result["text"])
            for result in results
        ]

        scores = model.predict(pairs)

        if len(scores) != len(results):
            raise ValueError(
                "The reranker must return one score per result."
            )

        reranked_results = []

        for result, score in zip(results, scores):
            updated_result = result.copy()
            updated_result["rerank_score"] = float(score)
            reranked_results.append(updated_result)

        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        if top_k is not None:
            reranked_results = reranked_results[:top_k]

        return reranked_results


if __name__ == "__main__":
    from rag.retriever import Retriever

    query = "How many credits does Discrete Structures have?"

    print("Retrieving candidate chunks...")
    retriever = Retriever()
    results = retriever.retrieve(query, top_k=20)

    print("Reranking candidates...")
    reranker = Reranker()
    reranked = reranker.rerank(query, results, top_k=5)

    print("\nFINAL RANKING")

    for rank, result in enumerate(reranked, start=1):
        print("\nRank:", rank)
        print("Chunk ID:", result["chunk_id"])
        print("Page:", result["metadata"]["page_number"])
        print("Rerank score:", round(result["rerank_score"], 4))
        print("Text:", result["text"][:500])
