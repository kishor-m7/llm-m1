
import pytest

from rag.embeddings import EmbeddingService


class FakeEmbeddingModel:
    """Simulates a Sentence Transformer model."""

    def encode(
        self,
        texts,
        batch_size,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar,
    ):
        return [
            [0.6, 0.8, 0.0]
            for _ in texts
        ]


def create_test_service():
    service = EmbeddingService()
    service._model = FakeEmbeddingModel()
    return service


def test_model_loads_lazily():
    service = EmbeddingService()

    assert service._model is None


def test_multiple_text_embeddings():
    service = create_test_service()

    embeddings = service.embed_texts([
        "Discrete Structures",
        "Machine Learning",
    ])

    assert len(embeddings) == 2
    assert len(embeddings[0]) == 3


def test_query_embedding():
    service = create_test_service()

    embedding = service.embed_query(
        "How many credits does Discrete Structures have?"
    )

    assert len(embedding) == 3
    assert embedding == [0.6, 0.8, 0.0]


def test_empty_text_list():
    service = EmbeddingService()

    assert service.embed_texts([]) == []


def test_empty_query():
    service = create_test_service()

    with pytest.raises(ValueError):
        service.embed_query("")


def test_blank_document_text():
    service = create_test_service()

    with pytest.raises(ValueError):
        service.embed_texts(["Discrete Structures", "  "])


def test_invalid_batch_size():
    service = create_test_service()

    with pytest.raises(ValueError):
        service.embed_texts(
            ["Discrete Structures"],
            batch_size=0,
        )


def test_default_model_name():
    service = EmbeddingService()

    assert service.model_name == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
