
import pytest

from rag.reranker import Reranker


class FakeCrossEncoder:
    def predict(self, pairs):
        # Higher score for more relevant text.
        scores = []

        for query, text in pairs:
            if "Discrete Structures" in text:
                scores.append(9.0)
            elif "Mathematics" in text:
                scores.append(5.0)
            else:
                scores.append(1.0)

        return scores


@pytest.fixture
def reranker():
    instance = Reranker()
    instance._model = FakeCrossEncoder()
    return instance


def sample_results():
    return [
        {
            "chunk_id": "chunk-1",
            "text": "General course information.",
            "metadata": {"page_number": 1},
            "similarity": 0.8,
        },
        {
            "chunk_id": "chunk-2",
            "text": "Discrete Structures has 4 credits.",
            "metadata": {"page_number": 3},
            "similarity": 0.7,
        },
        {
            "chunk_id": "chunk-3",
            "text": "Mathematics curriculum details.",
            "metadata": {"page_number": 4},
            "similarity": 0.9,
        },
    ]


def test_reranker_loads_lazily():
    instance = Reranker()

    assert instance._model is None


def test_rerank_orders_results(reranker):
    results = reranker.rerank(
        "How many credits does Discrete Structures have?",
        sample_results(),
    )

    assert results[0]["chunk_id"] == "chunk-2"
    assert results[1]["chunk_id"] == "chunk-3"
    assert results[2]["chunk_id"] == "chunk-1"


def test_rerank_adds_scores(reranker):
    results = reranker.rerank(
        "Discrete Structures",
        sample_results(),
    )

    for result in results:
        assert "rerank_score" in result


def test_top_k_limit(reranker):
    results = reranker.rerank(
        "Discrete Structures",
        sample_results(),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk-2"


def test_empty_results(reranker):
    results = reranker.rerank(
        "Discrete Structures",
        [],
    )

    assert results == []


def test_empty_query(reranker):
    with pytest.raises(ValueError):
        reranker.rerank("", sample_results())


def test_invalid_top_k(reranker):
    with pytest.raises(ValueError):
        reranker.rerank(
            "Discrete Structures",
            sample_results(),
            top_k=0,
        )


def test_missing_result_text(reranker):
    invalid_results = [{"chunk_id": "bad-chunk"}]

    with pytest.raises(ValueError):
        reranker.rerank("Discrete Structures", invalid_results)


def test_empty_result_text(reranker):
    invalid_results = [{"text": "  "}]

    with pytest.raises(ValueError):
        reranker.rerank("Discrete Structures", invalid_results)


def test_original_results_are_not_modified(reranker):
    original = sample_results()

    reranker.rerank("Discrete Structures", original)

    assert all("rerank_score" not in item for item in original)


def test_reranker_model_name():
    instance = Reranker()

    assert instance.model_name == (
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
