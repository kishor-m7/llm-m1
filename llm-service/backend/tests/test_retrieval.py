
import pytest

from rag.retriever import Retriever


class FakeEmbeddingService:
    def embed_query(self, query):
        return [0.6, 0.8, 0.0]


class FakeVectorStore:
    def search(self, query_embedding, n_results):
        assert query_embedding == [0.6, 0.8, 0.0]

        results = [
            {
                "chunk_id": "sample-p3-c1",
                "text": "Discrete Structures has 4 credits.",
                "metadata": {
                    "source": "sample.pdf",
                    "page_number": 3,
                },
                "distance": 0.1,
            },
            {
                "chunk_id": "sample-p4-c1",
                "text": "Machine Learning uses algorithms.",
                "metadata": {
                    "source": "sample.pdf",
                    "page_number": 4,
                },
                "distance": 0.4,
            },
        ]

        return results[:n_results]


@pytest.fixture
def retriever():
    return Retriever(
        embedding_service=FakeEmbeddingService(),
        vector_store=FakeVectorStore(),
    )


def test_retrieval_returns_results(retriever):
    results = retriever.retrieve(
        "How many credits does Discrete Structures have?"
    )

    assert len(results) == 2


def test_query_embedding_is_used(retriever):
    results = retriever.retrieve("Tell me about Discrete Structures")

    assert results[0]["chunk_id"] == "sample-p3-c1"


def test_similarity_calculation(retriever):
    results = retriever.retrieve("Discrete Structures")

    assert results[0]["similarity"] == pytest.approx(0.9)
    assert results[1]["similarity"] == pytest.approx(0.6)


def test_metadata_is_preserved(retriever):
    results = retriever.retrieve("Discrete Structures")

    assert results[0]["metadata"]["page_number"] == 3
    assert results[0]["metadata"]["source"] == "sample.pdf"


def test_top_k_limit(retriever):
    results = retriever.retrieve("Discrete Structures", top_k=1)

    assert len(results) == 1


def test_empty_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("Discrete Structures", top_k=0)


def test_no_results(retriever):
    class EmptyVectorStore:
        def search(self, query_embedding, n_results):
            return []

    empty_retriever = Retriever(
        embedding_service=FakeEmbeddingService(),
        vector_store=EmptyVectorStore(),
    )

    results = empty_retriever.retrieve("Unknown subject")

    assert results == []
