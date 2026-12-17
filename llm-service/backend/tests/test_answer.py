
import asyncio

import pytest

from rag.answer import AnswerGenerator, _is_refusal


class FakeRetriever:
    def retrieve(self, query, top_k):
        return [
            {
                "chunk_id": "chunk-1",
                "text": "24BSMA201 Discrete Structures has 4 credits.",
                "metadata": {
                    "source": "sample.pdf",
                    "page_number": 3,
                },
                "distance": 0.1,
                "similarity": 0.9,
            },
            {
                "chunk_id": "chunk-2",
                "text": "Discrete Structures is taught in Semester II.",
                "metadata": {
                    "source": "sample.pdf",
                    "page_number": 3,
                },
                "distance": 0.2,
                "similarity": 0.8,
            },
        ][:top_k]


class FakeReranker:
    def rerank(self, query, results, top_k=None):
        return results[:top_k]


class FakeLLMRouter:
    def __init__(self):
        self.received_messages = None

    async def __call__(self, messages):
        self.received_messages = messages

        return {
            "status": "success",
            "answer": (
                "Discrete Structures carries 4 credits. "
                "[Source: sample.pdf, Page 3]"
            ),
            "provider": "Groq",
            "model": "test-model",
            "total_execution_time": 0.5,
            "attempts": 1,
            "failed_providers": [],
        }


def create_generator():
    fake_router = FakeLLMRouter()

    generator = AnswerGenerator(
        retriever=FakeRetriever(),
        reranker=FakeReranker(),
        llm_router=fake_router,
        retrieval_top_k=5,
        final_top_k=2,
    )

    return generator, fake_router


def test_answer_generation():
    generator, _ = create_generator()

    result = asyncio.run(
        generator.generate(
            "How many credits does Discrete Structures have?"
        )
    )

    assert result["status"] == "success"
    assert "4 credits" in result["answer"]


def test_source_information():
    generator, _ = create_generator()

    result = asyncio.run(
        generator.generate("Tell me about Discrete Structures")
    )

    assert result["sources"] == [
        {
            "source": "sample.pdf",
            "page_number": 3,
        }
    ]


def test_provider_metadata():
    generator, _ = create_generator()

    result = asyncio.run(
        generator.generate("How many credits?")
    )

    assert result["provider"] == "Groq"
    assert result["model"] == "test-model"


def test_context_is_sent_to_llm():
    generator, fake_router = create_generator()

    asyncio.run(
        generator.generate("How many credits?")
    )

    messages = fake_router.received_messages

    assert messages is not None
    assert len(messages) == 2

    user_content = messages[1]["content"]

    assert "Discrete Structures" in user_content
    assert "sample.pdf" in user_content
    assert "Page: 3" in user_content


def test_retrieved_and_reranked_counts():
    generator, _ = create_generator()

    result = asyncio.run(
        generator.generate("How many credits?")
    )

    assert result["retrieved_chunks"] == 2
    assert result["reranked_chunks"] == 2


def test_empty_question():
    generator, _ = create_generator()

    with pytest.raises(ValueError):
        asyncio.run(generator.generate(""))


def test_no_retrieved_results():
    class EmptyRetriever:
        def retrieve(self, query, top_k):
            return []

    fake_router = FakeLLMRouter()

    generator = AnswerGenerator(
        retriever=EmptyRetriever(),
        reranker=FakeReranker(),
        llm_router=fake_router,
    )

    result = asyncio.run(
        generator.generate("Unknown subject")
    )

    assert result["status"] == "insufficient_context"
    assert result["sources"] == []
    assert fake_router.received_messages is None


def test_llm_router_failure():
    async def failing_router(messages):
        return {
            "answer": None,
            "provider": None,
            "model": None,
        }

    generator = AnswerGenerator(
        retriever=FakeRetriever(),
        reranker=FakeReranker(),
        llm_router=failing_router,
    )

    with pytest.raises(RuntimeError):
        asyncio.run(
            generator.generate("How many credits?")
        )


def test_invalid_retrieval_top_k():
    with pytest.raises(ValueError):
        AnswerGenerator(retrieval_top_k=0)


def test_invalid_final_top_k():
    with pytest.raises(ValueError):
        AnswerGenerator(final_top_k=0)


def test_out_of_scope_refusal_omits_sources():
    async def refusal_router(messages):
        return {
            "status": "success",
            "answer": (
                "The retrieved evidence is insufficient to answer who the GOAT of football is."
            ),
            "provider": "Groq",
            "model": "test-model",
            "total_execution_time": 0.3,
            "attempts": 1,
            "failed_providers": [],
        }

    generator = AnswerGenerator(
        retriever=FakeRetriever(),
        reranker=FakeReranker(),
        llm_router=refusal_router,
        retrieval_top_k=5,
        final_top_k=2,
    )

    result = asyncio.run(generator.generate("Who is the GOAT of football?"))

    assert result["status"] == "success"
    assert result["sources"] == []
    assert "Sources:" not in result["answer"]


def test_grounded_answer_includes_sources_and_footer():
    generator, _ = create_generator()

    result = asyncio.run(
        generator.generate("How many credits does Discrete Structures have?")
    )

    assert result["status"] == "success"
    assert result["sources"] == [{"source": "sample.pdf", "page_number": 3}]
    assert "Sources:" in result["answer"]
    assert "- sample.pdf, page 3" in result["answer"]


@pytest.mark.parametrize(
    "text",
    [
        "The evidence is insufficient to answer this question.",
        "The provided text does not contain any information about football.",
        "The document does not contain enough information on this topic.",
        "This topic is not mentioned in the provided excerpts.",
        "I cannot answer based on the provided evidence.",
        "I don't know. I could not find this in the document.",
    ],
)
def test_is_refusal_detects_variants(text):
    assert _is_refusal(text) is True


def test_is_refusal_false_for_grounded_answer():
    assert _is_refusal("BERT stands for Bidirectional Encoder Representations from Transformers.") is False
