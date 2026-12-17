import asyncio
import csv
import time
from pathlib import Path
from statistics import mean
from datetime import datetime

from config import load_providers
from providers import generate_response, stream_response


TRIALS = 3

MESSAGES = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant. Be concise."
    },
    {
        "role": "user",
        "content": (
            "Explain Artificial Intelligence, Machine Learning "
            "and Deep Learning. Give one practical example of each."
        )
    }
]

OUTPUT_FILE = Path("benchmark_results.csv")


async def benchmark_provider(provider):

    results = []

    print("\n" + "=" * 60)
    print(f"PROVIDER: {provider.name}")
    print(f"MODEL: {provider.model}")
    print("=" * 60)

    for trial in range(1, TRIALS + 1):

        print(f"\nTrial {trial}/{TRIALS}")

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "provider": provider.name,
            "model": provider.model,
            "trial": trial,
            "status": "FAILED",
            "response_time_seconds": None,
            "input_tokens": None,
            "output_tokens": None,
            "stream_status": "FAILED",
            "ttft_seconds": None,
            "stream_total_seconds": None,
            "stream_characters": None,
            "error": ""
        }

        # ---------------------------------
        # 1. Non-streaming benchmark
        # ---------------------------------

        try:

            result = await generate_response(
                provider.name,
                MESSAGES
            )

            row["status"] = "SUCCESS"
            row["response_time_seconds"] = result["response_time"]
            row["input_tokens"] = result["input_tokens"]
            row["output_tokens"] = result["output_tokens"]

            print(
                "Response time:",
                result["response_time"],
                "seconds"
            )

            print("Input tokens:", result["input_tokens"])
            print("Output tokens:", result["output_tokens"])

        except Exception as error:

            row["error"] = (
                f"{type(error).__name__}: {str(error)[:300]}"
            )

            print("Non-streaming FAILED:", row["error"])

        # ---------------------------------
        # 2. Streaming benchmark
        # ---------------------------------

        stream_start = time.perf_counter()
        first_token_time = None
        characters = 0

        try:

            async for token in stream_response(
                provider.name,
                MESSAGES
            ):

                current_time = time.perf_counter()

                if first_token_time is None:
                    first_token_time = current_time

                characters += len(token)

            stream_end = time.perf_counter()

            if first_token_time is None:
                raise ValueError("Empty streaming response")

            ttft = first_token_time - stream_start
            total = stream_end - stream_start

            row["stream_status"] = "SUCCESS"
            row["ttft_seconds"] = round(ttft, 3)
            row["stream_total_seconds"] = round(total, 3)
            row["stream_characters"] = characters

            print("Time to first token:", round(ttft, 3), "seconds")
            print("Streaming duration:", round(total, 3), "seconds")
            print("Streamed characters:", characters)

        except Exception as error:

            stream_error = (
                f"{type(error).__name__}: {str(error)[:300]}"
            )

            row["error"] = (
                row["error"] + " | " + stream_error
                if row["error"]
                else stream_error
            )

            print("Streaming FAILED:", stream_error)

        results.append(row)

    return results


def save_results(results):

    if not results:
        print("No benchmark results to save.")
        return

    fieldnames = list(results[0].keys())

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", OUTPUT_FILE.resolve())


def display_summary(results):

    print("\n")
    print("=" * 75)
    print("LLM BENCHMARK SUMMARY")
    print("=" * 75)

    providers = sorted(set(row["provider"] for row in results))

    for provider in providers:

        provider_rows = [
            row for row in results
            if row["provider"] == provider
        ]

        successful = [
            row for row in provider_rows
            if row["status"] == "SUCCESS"
        ]

        streamed = [
            row for row in provider_rows
            if row["stream_status"] == "SUCCESS"
        ]

        print(f"\nProvider: {provider}")
        print(
            f"Successful requests: "
            f"{len(successful)}/{len(provider_rows)}"
        )

        if successful:

            response_times = [
                row["response_time_seconds"]
                for row in successful
            ]

            print(
                "Average response time:",
                round(mean(response_times), 3),
                "seconds"
            )

            input_tokens = [
                row["input_tokens"]
                for row in successful
                if row["input_tokens"] is not None
            ]

            output_tokens = [
                row["output_tokens"]
                for row in successful
                if row["output_tokens"] is not None
            ]

            if input_tokens:
                print("Average input tokens:", round(mean(input_tokens), 1))

            if output_tokens:
                print("Average output tokens:", round(mean(output_tokens), 1))

        if streamed:

            ttft_values = [
                row["ttft_seconds"]
                for row in streamed
            ]

            stream_times = [
                row["stream_total_seconds"]
                for row in streamed
            ]

            print(
                "Average TTFT:",
                round(mean(ttft_values), 3),
                "seconds"
            )

            print(
                "Average streaming duration:",
                round(mean(stream_times), 3),
                "seconds"
            )


async def main():

    providers = load_providers()

    if not providers:
        print("No providers configured.")
        return

    print("\nLLM PERFORMANCE BENCHMARK")
    print("Trials per provider:", TRIALS)
    print("Configured providers:", len(providers))

    all_results = []

    for provider in providers:

        results = await benchmark_provider(provider)
        all_results.extend(results)

    save_results(all_results)
    display_summary(all_results)


if __name__ == "__main__":
    asyncio.run(main())