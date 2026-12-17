import pytest

from rag.vector_store import DEFAULT_COLLECTION_NAME, VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(
        persist_directory=tmp_path / "test_vector_db",
        collection_name="test_deep_learning",
    )


def sample_chunks():
    return [
        {
            "chunk_id": "Module_VI_Deep learning Models.pdf-p2-c1",
            "source": "Module_VI_Deep learning Models.pdf",
            "page_number": 2,
            "text": "Recurrent Neural Networks are designed for sequential data.",
        },
        {
            "chunk_id": "Module_VI_Deep learning Models.pdf-p13-c1",
            "source": "Module_VI_Deep learning Models.pdf",
            "page_number": 13,
            "text": "BERT stands for Bidirectional Encoder Representations from Transformers.",
        },
    ]


def sample_embeddings():
    return [
        [0.6, 0.8, 0.0],
        [0.0, 0.8, 0.6],
    ]


def test_default_collection_name():
    assert DEFAULT_COLLECTION_NAME == "deep_learning_models"


def test_database_initialization(store):
    assert store.count() == 0
    assert (store.persist_directory / "chroma.sqlite3").exists()


def test_add_chunks(store):
    count = store.add_chunks(sample_chunks(), sample_embeddings())

    assert count == 2
    assert store.count() == 2


def test_search_returns_results(store):
    store.add_chunks(sample_chunks(), sample_embeddings())

    results = store.search(query_embedding=[0.6, 0.8, 0.0], n_results=2)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "Module_VI_Deep learning Models.pdf-p2-c1"


def test_metadata_preserved(store):
    store.add_chunks(sample_chunks(), sample_embeddings())

    results = store.search(query_embedding=[0.6, 0.8, 0.0], n_results=1)
    metadata = results[0]["metadata"]

    assert metadata["source"] == "Module_VI_Deep learning Models.pdf"
    assert metadata["page_number"] == 2


def test_mismatched_chunk_and_embedding_count(store):
    with pytest.raises(ValueError):
        store.add_chunks(sample_chunks(), [[0.6, 0.8, 0.0]])


def test_empty_query_embedding(store):
    with pytest.raises(ValueError):
        store.search([])


def test_invalid_number_of_results(store):
    with pytest.raises(ValueError):
        store.search(query_embedding=[0.6, 0.8, 0.0], n_results=0)


def test_upsert_does_not_duplicate_records(store):
    chunks = sample_chunks()
    embeddings = sample_embeddings()

    store.add_chunks(chunks, embeddings)
    store.add_chunks(chunks, embeddings)

    assert store.count() == 2


def test_reset_clears_records(store):
    store.add_chunks(sample_chunks(), sample_embeddings())
    assert store.count() == 2

    store.reset()

    assert store.count() == 0


def test_empty_database_search(store):
    results = store.search(query_embedding=[0.6, 0.8, 0.0])
    assert results == []
