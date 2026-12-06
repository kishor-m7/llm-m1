"""Benchmark script to measure actual latency across Gemini, Groq, and NVIDIA providers.

Usage (from backend/):
    python scripts/benchmark_latency.py
"""

import asyncio
from statistics import mean
import sys
import time
from pathlib import Path

# Allow running directly via `python scripts/benchmark_latency.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.main import build_default_providers

BENCHMARK_PROMPTS = [
    "Explain machine learning in two concise sentences.",
    "What is the difference between HTTP and WebSockets in two sentences?",
    "Summarize why API gateways use fallback routing in two sentences.",
]


async def benchmark_provider(provider) -> dict[str, object]:
    if not provider.is_configured():
        return {
            "provider": provider.name,
            "model": provider.model,
            "status": "SKIPPED (API key not configured)",
            "latencies_ms": [],
        }

    latencies_ms: list[float] = []
    errors: list[str] = []

    for prompt in BENCHMARK_PROMPTS:
        started = time.perf_counter()
        try:
            await provider.generate(prompt, temperature=0.2, max_tokens=128)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            latencies_ms.append(elapsed_ms)
        except Exception as exc:
            errors.append(str(exc))

    return {
        "provider": provider.name,
        "model": provider.model,
        "status": "OK" if latencies_ms else f"FAILED ({'; '.join(errors)})",
        "latencies_ms": latencies_ms,
    }


async def main() -> None:
    settings = get_settings()
    providers = build_default_providers(settings)

    print("Running latency benchmark with identical prompts (temperature=0.2, max_tokens=128)...\n")
    print("| Provider | Model | Min (ms) | Avg (ms) | Max (ms) | Status |")
    print("| :--- | :--- | ---: | ---: | ---: | :--- |")

    for provider in providers:
        result = await benchmark_provider(provider)
        latencies = result["latencies_ms"]
        if latencies:
            print(
                f"| {result['provider']} | `{result['model']}` | "
                f"{min(latencies):.2f} | {mean(latencies):.2f} | {max(latencies):.2f} | {result['status']} |"
            )
        else:
            print(f"| {result['provider']} | `{result['model']}` | - | - | - | {result['status']} |")


if __name__ == "__main__":
    asyncio.run(main())
