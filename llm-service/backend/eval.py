"""
M2 retrieval evaluation.
- Baseline: vector-only top-5.
- Improved: hybrid retrieval (BM25 + vector + RRF), then rerank top-5.
- Scan/OCR cases remain pending until OCR is implemented and verified.
- Unanswerable cases can optionally be checked with the live LLM using --check-unanswerable.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from rag.embeddings import EmbeddingService
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from rag.reranker import Reranker
from rag.answer import AnswerGenerator

ROOT = Path(__file__).resolve().parent
GOLDEN_PATH = ROOT / "golden.json"
REPORT_PATH = ROOT / "eval_results.json"


def page_of(item):
    metadata = item.get("metadata") or {}
    value = metadata.get("page_number")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def hit_expected_page(results, expected_pages):
    if not expected_pages:
        return False
    expected = {int(p) for p in expected_pages}
    return any(page_of(item) in expected for item in results)


async def check_unanswerable(question: str, generator: AnswerGenerator):
    result = await generator.generate(question)
    return result.get("status") == "insufficient_context", result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-unanswerable", action="store_true",
                        help="Call the configured LLM provider for the six unanswerable questions.")
    args = parser.parse_args()

    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    embedding_service = EmbeddingService()
    vector_store = VectorStore()
    retriever = Retriever(embedding_service=embedding_service, vector_store=vector_store)
    reranker = Reranker()

    answer_generator = None
    rows = []
    skipped_scan = 0
    unanswerable_checked = 0
    unanswerable_passed = 0

    for case in cases:
        if case["evaluation_status"] != "ready":
            skipped_scan += 1
            rows.append({"id": case["id"], "category": case["category"], "status": "pending_ocr"})
            continue

        if case["category"] == "unanswerable":
            if not args.check_unanswerable:
                rows.append({"id": case["id"], "category": "unanswerable", "status": "not_run_use_--check-unanswerable"})
                continue
            if answer_generator is None:
                answer_generator = AnswerGenerator(
                    retriever=retriever, reranker=reranker, retrieval_top_k=20, final_top_k=5
                )
            started = time.perf_counter()
            passed, response = asyncio.run(check_unanswerable(case["question"], answer_generator))
            elapsed = round(time.perf_counter() - started, 3)
            unanswerable_checked += 1
            unanswerable_passed += int(passed)
            rows.append({
                "id": case["id"], "category": "unanswerable",
                "status": "pass" if passed else "fail",
                "observed_status": response.get("status"),
                "latency_seconds": elapsed
            })
            continue

        question = case["question"]
        expected_pages = case["expected_pages"]

        started = time.perf_counter()
        query_vector = embedding_service.embed_query(question)
        vector_results = vector_store.search(query_vector, n_results=5)
        baseline_seconds = round(time.perf_counter() - started, 3)
        baseline_hit = hit_expected_page(vector_results, expected_pages)

        started = time.perf_counter()
        candidates = retriever.retrieve(question, top_k=20)
        improved_results = reranker.rerank(question, candidates, top_k=5)
        improved_seconds = round(time.perf_counter() - started, 3)
        improved_hit = hit_expected_page(improved_results, expected_pages)

        rows.append({
            "id": case["id"],
            "category": case["category"],
            "expected_pages": expected_pages,
            "baseline_vector_hit_at_5": baseline_hit,
            "improved_hybrid_rerank_hit_at_5": improved_hit,
            "baseline_latency_seconds": baseline_seconds,
            "improved_latency_seconds": improved_seconds,
            "retrieved_pages": [page_of(x) for x in improved_results]
        })

    evaluated = [r for r in rows if "improved_hybrid_rerank_hit_at_5" in r]
    baseline_hits = sum(r["baseline_vector_hit_at_5"] for r in evaluated)
    improved_hits = sum(r["improved_hybrid_rerank_hit_at_5"] for r in evaluated)
    count = len(evaluated)

    summary = {
        "total_questions": len(cases),
        "text_and_table_questions_evaluated": count,
        "scan_questions_pending_ocr": skipped_scan,
        "unanswerable_questions_checked": unanswerable_checked,
        "unanswerable_abstention_passes": unanswerable_passed,
        "baseline_vector_hit_at_5": round(baseline_hits / count, 4) if count else None,
        "improved_hybrid_rerank_hit_at_5": round(improved_hits / count, 4) if count else None,
        "baseline_hits": baseline_hits,
        "improved_hits": improved_hits,
        "results": rows
    }

    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    print(f"\nDetailed results saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
