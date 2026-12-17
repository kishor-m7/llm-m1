
from typing import Any

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32


class EmbeddingService:
    """
    Generates normalized semantic embeddings using
    a Sentence Transformer model.

    The model loads only when the first embedding is requested.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load_model(self):
        """Load the embedding model only when required."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )

        return self._model

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[list[float]]:
        """Convert multiple text strings into embeddings."""

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip()
               for text in texts):
            raise ValueError("All input texts must be non-empty strings.")

        model = self._load_model()

        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()

        return [
            [float(value) for value in vector]
            for vector in embeddings
        ]

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a single user query."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        return self.embed_texts([query])[0]


if __name__ == "__main__":
    service = EmbeddingService()

    sample_texts = [
        "Discrete Structures is a four-credit course.",
        "The course carries 4 credits.",
        "Machine learning uses algorithms to learn from data.",
    ]

    vectors = service.embed_texts(sample_texts)

    print("Model:", service.model_name)
    print("Number of embeddings:", len(vectors))
    print("Embedding dimensions:", len(vectors[0]))
    print("First vector sample:", vectors[0][:10])
    print("Query vector dimensions:",
          len(service.embed_query("How many credits is Discrete Structures?")))
