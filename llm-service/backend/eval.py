"""Evaluation harness comparing Baseline vs Improved RAG pipelines and enforcing CI score gates."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Optional

from app.config import Settings, get_settings
from app.providers.base import BaseLLMProvider, ProviderResult
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.nvidia import NvidiaProvider
from app.services.cache import ResponseCache
from app.services.rag.embedder import Embedder
from app.services.rag.pipeline import RAGPipeline, REFUSAL_ANSWER
from app.services.rag.reranker import Reranker
from app.services.rag.store import LocalVectorStore
from app.services.router import FallbackRouter


class OfflineEvalProvider(BaseLLMProvider):
    """Deterministic extractive provider used when no live LLM API keys are configured (e.g. CI)."""

    name = "offline_eval"

    def __init__(self) -> None:
        self.model = "extractive-fallback"
        self.timeout = 5.0

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> ProviderResult:
        # Extract the first excerpt's page and content from the formatted prompt
        import re

        pages = re.findall(r"Page:\s*(\d+)", prompt)
        page_tag = f" [p.{pages[0]}]" if pages else ""
        content_match = re.search(r"Content:\n(.+?)(?:\n\n---|\n\nQuestion:)", prompt, re.DOTALL)
        excerpt = content_match.group(1).strip() if content_match else ""
        snippet = " ".join(excerpt.split()[:45])
        return ProviderResult(
            content=f"{snippet}{page_tag}".strip(),
            provider=self.name,
            model=self.model,
        )

    async def stream(self, prompt: str, **kwargs):
        yield (await self.generate(prompt)).content


def _build_eval_router(settings: Settings) -> FallbackRouter:
    providers: list[BaseLLMProvider] = []
    if Settings.is_key_configured(settings.GEMINI_API_KEY):
        providers.append(GeminiProvider(settings.GEMINI_API_KEY, settings.GEMINI_MODEL, settings.PROVIDER_TIMEOUT_SECONDS))
    if Settings.is_key_configured(settings.GROQ_API_KEY):
        providers.append(GroqProvider(settings.GROQ_API_KEY, settings.GROQ_MODEL, settings.PROVIDER_TIMEOUT_SECONDS))
    if Settings.is_key_configured(settings.NVIDIA_API_KEY):
        providers.append(NvidiaProvider(settings.NVIDIA_API_KEY, settings.NVIDIA_MODEL, settings.NVIDIA_BASE_URL, settings.PROVIDER_TIMEOUT_SECONDS))
    providers.append(OfflineEvalProvider())
    return FallbackRouter(providers=providers, sanitizer=settings.sanitize_text)


def _build_judge_provider(settings: Settings) -> Optional[BaseLLMProvider]:
    jp = (settings.JUDGE_PROVIDER or "").strip().lower()
    if jp == "groq" and Settings.is_key_configured(settings.GROQ_API_KEY):
        return GroqProvider(settings.GROQ_API_KEY, settings.JUDGE_MODEL, settings.PROVIDER_TIMEOUT_SECONDS)
    if jp == "gemini" and Settings.is_key_configured(settings.GEMINI_API_KEY):
        return GeminiProvider(settings.GEMINI_API_KEY, settings.JUDGE_MODEL, settings.PROVIDER_TIMEOUT_SECONDS)
    if jp == "nvidia" and Settings.is_key_configured(settings.NVIDIA_API_KEY):
        return NvidiaProvider(settings.NVIDIA_API_KEY, settings.JUDGE_MODEL, settings.NVIDIA_BASE_URL, settings.PROVIDER_TIMEOUT_SECONDS)
    return None


def _is_answerable(item: dict[str, Any]) -> bool:
    if "answerable" in item:
        return bool(item["answerable"])
    item_type = str(item.get("type") or item.get("category") or "").strip().lower()
    return item_type != "unanswerable"


async def _judge_answer(
    item: dict[str, Any],
    predicted_answer: str,
    found: bool,
    judge_provider: Optional[BaseLLMProvider],
) -> bool:
    answerable = _is_answerable(item)
    if not answerable:
        # Unanswerable: must refuse
        return (not found) or ("i don't know" in predicted_answer.lower())

    # Answerable: if refused, it's a false refusal (wrong_idk)
    if not found or "i don't know" in predicted_answer.lower():
        return False

    if judge_provider is not None:
        prompt = (
            f"Question: {item['question']}\n"
            f"Expected key answer: {item['expected_answer']}\n"
            f"Model answer: {predicted_answer}\n\n"
            "Does the model answer contain the correct information matching the expected key answer? "
            "Reply ONLY with YES or NO."
        )
        try:
            res = await judge_provider.generate(prompt, temperature=0.0, max_tokens=8)
            return "yes" in res.content.strip().lower()
        except Exception:
            pass

    # Deterministic token-overlap fallback judge for offline CI
    expected_tokens = {tok for tok in item["expected_answer"].lower().replace(",", "").split() if len(tok) > 1}
    pred_lower = predicted_answer.lower()
    if not expected_tokens:
        return True
    hits = sum(1 for tok in expected_tokens if tok in pred_lower)
    return (hits / len(expected_tokens)) >= 0.4


@dataclass
class ModeMetrics:
    name: str
    total: int
    correct: int
    score: float
    correct_idk: int
    wrong_idk: int
    unanswerable_leaks: int
    median_ms: float
    p95_ms: float
    est_cost_usd: float


async def run_mode(
    name: str,
    items: list[dict[str, Any]],
    pipeline: RAGPipeline,
    judge_provider: Optional[BaseLLMProvider],
    *,
    use_hybrid: bool,
    use_rerank: bool,
    use_gate: bool,
    use_rewrite: bool,
) -> ModeMetrics:
    latencies: list[float] = []
    correct = 0
    correct_idk = 0
    wrong_idk = 0
    unanswerable_leaks = 0
    total_chars = 0

    for item in items:
        t0 = time.perf_counter()
        res = await pipeline.answer(
            item["question"],
            use_hybrid=use_hybrid,
            use_rerank=use_rerank,
            use_gate=use_gate,
            use_rewrite=use_rewrite,
            use_cache=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)
        total_chars += len(item["question"]) + len(res.answer)

        is_ok = await _judge_answer(item, res.answer, res.found, judge_provider)
        if is_ok:
            correct += 1

        if not _is_answerable(item):
            if not res.found or "i don't know" in res.answer.lower():
                correct_idk += 1
            else:
                unanswerable_leaks += 1
        else:
            if not res.found or "i don't know" in res.answer.lower():
                wrong_idk += 1

    sorted_lat = sorted(latencies) if latencies else [0.0]
    median_ms = round(statistics.median(sorted_lat), 2)
    p95_idx = min(len(sorted_lat) - 1, max(0, int(0.95 * len(sorted_lat)) - 1))
    p95_ms = round(sorted_lat[p95_idx], 2)
    est_tokens = total_chars / 4.0
    est_cost_usd = round((est_tokens / 1_000_000) * 0.20, 6)

    return ModeMetrics(
        name=name,
        total=len(items),
        correct=correct,
        score=round(correct / max(1, len(items)), 4),
        correct_idk=correct_idk,
        wrong_idk=wrong_idk,
        unanswerable_leaks=unanswerable_leaks,
        median_ms=median_ms,
        p95_ms=p95_ms,
        est_cost_usd=est_cost_usd,
    )


def write_report(metrics_list: list[ModeMetrics], report_path: Path) -> None:
    lines = [
        "# RAG Evaluation Report",
        "",
        "| Mode | Score | Correct / Total | correct_idk | wrong_idk | Unanswerable Leaks | Median Latency (ms) | p95 Latency (ms) | Est. Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in metrics_list:
        lines.append(
            f"| {m.name} | {m.score:.2f} | {m.correct}/{m.total} | {m.correct_idk} | "
            f"{m.wrong_idk} | {m.unanswerable_leaks} | {m.median_ms} | {m.p95_ms} | ${m.est_cost_usd:.6f} |"
        )
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    golden_path = Path(args.golden)
    items: list[dict[str, Any]] = json.loads(golden_path.read_text(encoding="utf-8"))
    if args.n is not None and args.n > 0:
        # Take a balanced slice if n < len(items)
        items = items[: args.n]

    store = LocalVectorStore(settings.CHUNKS_PATH, settings.VECTORS_PATH)
    # Match store vector dimension if using local_hash
    embedder = Embedder.from_settings(settings)
    if embedder._effective_provider() == "local_hash" and store._vectors is not None and store._vectors.size > 0:
        embedder.local_dim = int(store._vectors.shape[1])

    router = _build_eval_router(settings)
    reranker = Reranker.from_settings(settings)
    pipeline = RAGPipeline(
        settings=settings,
        router=router,
        cache=ResponseCache(ttl_seconds=0),
        store=store,
        embedder=embedder,
        reranker=reranker,
    )
    judge = _build_judge_provider(settings)

    results: list[ModeMetrics] = []
    if args.mode == "compare":
        baseline = await run_mode(
            "Baseline (vector_only)",
            items,
            pipeline,
            judge,
            use_hybrid=False,
            use_rerank=False,
            use_gate=False,
            use_rewrite=False,
        )
        results.append(baseline)

    improved = await run_mode(
        "Improved (hybrid+rerank+gate)",
        items,
        pipeline,
        judge,
        use_hybrid=True,
        use_rerank=True,
        use_gate=True,
        use_rewrite=True,
    )
    results.append(improved)

    write_report(results, Path(args.report))
    for m in results:
        print(
            f"{m.name}: score={m.score:.2f} ({m.correct}/{m.total}), "
            f"correct_idk={m.correct_idk}, wrong_idk={m.wrong_idk}, "
            f"median={m.median_ms}ms, p95={m.p95_ms}ms"
        )

    if args.min_score is not None and improved.score < args.min_score:
        print(f"FAIL: score {improved.score:.2f} < min-score {args.min_score:.2f}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Lab 2 RAG pipeline.")
    parser.add_argument("--golden", type=str, default="golden.json", help="Path to golden.json.")
    parser.add_argument("--report", type=str, default="report.md", help="Output markdown report path.")
    parser.add_argument("--mode", choices=["improved", "compare"], default="improved", help="Evaluation mode.")
    parser.add_argument("--n", type=int, default=None, help="Number of golden questions to evaluate.")
    parser.add_argument("--min-score", type=float, default=None, help="Minimum passing score for CI gate.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
