
import re
from typing import Any, Callable

from rag.retriever import Retriever
from rag.reranker import Reranker
from rag.prompts import RAG_SYSTEM_PROMPT, build_rag_prompt


INSUFFICIENT_ANSWER = (
    "I don't know. I could not find this in the document."
)

_REFUSAL_PHRASES = (
    "insufficient to answer",
    "evidence is insufficient",
    "insufficient evidence",
    "insufficient information",
    "does not contain any information",
    "does not contain enough information",
    "not mentioned in the provided",
    "cannot answer based on the provided",
    "could not find this in the document",
    "couldn't find sufficient supporting information",
    "evidence cannot support an answer",
    "not provided in the retrieved",
    "not present in the retrieved",
    "not found in the provided",
    "cannot find any information",
)


def _is_refusal(text: str) -> bool:
    """Return True when the generated answer indicates insufficient evidence."""
    lowered = (text or "").strip().lower()
    if not lowered:
        return True
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


class AnswerGenerator:
    """Generate grounded answers using retrieved document evidence."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        reranker: Reranker | None = None,
        llm_router: Callable | None = None,
        retrieval_top_k: int = 20,
        final_top_k: int = 5,
        min_rerank_score: float | None = None,
    ):
        if retrieval_top_k <= 0:
            raise ValueError(
                "retrieval_top_k must be greater than zero."
            )

        if final_top_k <= 0:
            raise ValueError(
                "final_top_k must be greater than zero."
            )

        self.retriever = retriever or Retriever()
        self.reranker = reranker or Reranker()
        self.llm_router = llm_router
        self.retrieval_top_k = retrieval_top_k
        self.final_top_k = final_top_k
        self.min_rerank_score = min_rerank_score

    def _validate_history(
        self,
        history: list[dict] | None,
    ) -> list[dict]:
        """Validate and limit previous conversation messages."""

        if history is None:
            return []

        if not isinstance(history, list):
            raise ValueError("History must be a list.")

        validated = []

        for message in history:
            if not isinstance(message, dict):
                raise ValueError("History messages must be dictionaries.")

            role = message.get("role")
            content = message.get("content")

            if role not in ("user", "assistant"):
                raise ValueError(
                    "History roles must be user or assistant."
                )

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    "History message content cannot be empty."
                )

            validated.append({
                "role": role,
                "content": content.strip(),
            })

        # Keep only the latest eight messages.
        return validated[-8:]

    def _build_retrieval_query(
        self,
        question: str,
        history: list[dict],
    ) -> str:
        """Add recent user questions to help retrieve follow-ups."""

        previous_questions = [
            message["content"]
            for message in history
            if message["role"] == "user"
        ]

        # Recent questions help resolve short follow-up references.
        previous_questions = previous_questions[-2:]

        return " ".join(previous_questions + [question]).strip()

    def _build_context(
        self,
        results: list[dict[str, Any]],
    ) -> str:
        """Combine retrieved chunks with their source references."""

        context_parts = []

        for index, result in enumerate(results, start=1):
            metadata = result.get("metadata", {})

            source = metadata.get("source", "Unknown source")
            page = metadata.get("page_number", "Unknown page")

            context_parts.append(
                f"""
[Evidence {index}]
Source: {source}
Page: {page}

Content:
{result["text"]}
"""
            )

        return "\n".join(context_parts)

    def _get_sources(
        self,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return unique source-document and page references."""

        sources = []
        seen = set()

        for result in results:
            metadata = result.get("metadata", {})

            source = metadata.get("source")
            page = metadata.get("page_number")

            if not source or page is None:
                continue

            key = (source, page)

            if key not in seen:
                seen.add(key)
                sources.append({
                    "source": source,
                    "page_number": page,
                })

        return sources

    def _append_citations(
        self,
        answer: str,
        sources: list[dict[str, Any]],
    ) -> str:
        """Append citations constructed from retrieved metadata."""

        # Remove citations supplied by the model; the server owns them.
        answer = re.sub(
            r"\[Source:\s*[^\]]+\]",
            "",
            answer,
            flags=re.IGNORECASE,
        ).strip()

        if not sources:
            return answer

        citation_lines = []

        for source in sources:
            citation_lines.append(
                f"- {source['source']}, page {source['page_number']}"
            )

        return (
            answer
            + "\n\nSources:\n"
            + "\n".join(citation_lines)
        )

    async def generate(
        self,
        question: str,
        history: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Retrieve evidence, rerank it and generate a grounded answer."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "Question must be a non-empty string."
            )

        question = question.strip()
        history = self._validate_history(history)

        retrieval_query = self._build_retrieval_query(
            question,
            history,
        )

        # STEP 1: Retrieve hybrid-search candidates.
        retrieved_results = self.retriever.retrieve(
            retrieval_query,
            top_k=self.retrieval_top_k,
        )

        if not retrieved_results:
            return {
                "status": "insufficient_context",
                "answer": INSUFFICIENT_ANSWER,
                "sources": [],
                "provider": None,
                "model": None,
                "retrieved_chunks": 0,
                "reranked_chunks": 0,
            }

        # STEP 2: Rerank candidates.
        reranked_results = self.reranker.rerank(
            retrieval_query,
            retrieved_results,
            top_k=self.final_top_k,
        )

        if not reranked_results:
            return {
                "status": "insufficient_context",
                "answer": INSUFFICIENT_ANSWER,
                "sources": [],
                "provider": None,
                "model": None,
                "retrieved_chunks": len(retrieved_results),
                "reranked_chunks": 0,
            }

        # STEP 3: Optional score-based abstention.
        if self.min_rerank_score is not None:
            best_score = reranked_results[0].get("rerank_score")

            if (
                best_score is None
                or best_score < self.min_rerank_score
            ):
                return {
                    "status": "insufficient_context",
                    "answer": INSUFFICIENT_ANSWER,
                    "sources": [],
                    "provider": None,
                    "model": None,
                    "retrieved_chunks": len(retrieved_results),
                    "reranked_chunks": len(reranked_results),
                }

        # STEP 4: Build evidence and verified source references.
        context = self._build_context(reranked_results)
        sources = self._get_sources(reranked_results)

        user_prompt = build_rag_prompt(
            question=question,
            context=context,
            history=history,
        )

        messages = [
            {
                "role": "system",
                "content": RAG_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        # STEP 5: Call the existing provider router.
        if self.llm_router is None:
            from router import route_request
            router_function = route_request
        else:
            router_function = self.llm_router

        response = await router_function(messages)

        if not isinstance(response, dict):
            raise RuntimeError(
                "LLM router returned an unexpected response."
            )

        answer = response.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError(
                "LLM provider failed to generate an answer."
            )

        # STEP 6: Append citations only when the answer is grounded (not a refusal).
        if _is_refusal(answer):
            sources = []
            answer = self._append_citations(answer, [])
        else:
            answer = self._append_citations(answer, sources)

        return {
            "status": "success",
            "answer": answer,
            "sources": sources,
            "provider": response.get("provider"),
            "model": response.get("model"),
            "retrieved_chunks": len(retrieved_results),
            "reranked_chunks": len(reranked_results),
            "total_execution_time": response.get(
                "total_execution_time"
            ),
            "attempts": response.get("attempts"),
            "failed_providers": response.get("failed_providers"),
        }


if __name__ == "__main__":
    import asyncio

    async def main():
        generator = AnswerGenerator()

        question = (
            "What does BERT stand for?"
        )

        result = await generator.generate(question)

        print("Status:", result["status"])
        print("Answer:", result["answer"])
        print("Sources:", result["sources"])
        print("Provider:", result.get("provider"))
        print("Model:", result.get("model"))

    asyncio.run(main())
