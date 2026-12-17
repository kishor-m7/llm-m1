
import time

from config import load_providers
from providers import generate_response


# Provider priority
PROVIDER_PRIORITY = [
    "Gemini",
    "Groq",
    "NVIDIA"
]


async def route_request(messages):

    start_time = time.perf_counter()

    providers = load_providers()

    available_providers = {
        provider.name
        for provider in providers
    }

    attempts = []
    failed_providers = []

    # Try providers according to priority
    for provider_name in PROVIDER_PRIORITY:

        if provider_name not in available_providers:
            continue

        attempt_start = time.perf_counter()

        print(f"\nTrying provider: {provider_name}")

        try:

            result = await generate_response(
                provider_name,
                messages
            )

            attempt_time = round(
                time.perf_counter() - attempt_start,
                3
            )

            attempts.append({
                "provider": provider_name,
                "status": "success",
                "time": attempt_time
            })

            total_time = round(
                time.perf_counter() - start_time,
                3
            )

            print(f"SUCCESS: {provider_name}")

            return {
                **result,
                "total_execution_time": total_time,
                "attempts": attempts,
                "failed_providers": failed_providers,
                "status": "success",
                "cache_hit": False
            }

        except Exception as error:

            attempt_time = round(
                time.perf_counter() - attempt_start,
                3
            )

            error_message = (
                f"{type(error).__name__}: {str(error)[:500]}"
            )

            failed_providers.append({
                "provider": provider_name,
                "error": error_message
            })

            attempts.append({
                "provider": provider_name,
                "status": "failed",
                "time": attempt_time,
                "error": error_message
            })

            print(
                f"FAILED: {provider_name} - {error_message}"
            )

            # Continue to next provider
            continue

    total_time = round(
        time.perf_counter() - start_time,
        3
    )

    return {
        "status": "error",
        "answer": None,
        "provider": None,
        "model": None,
        "response_time": None,
        "total_execution_time": total_time,
        "input_tokens": None,
        "output_tokens": None,
        "attempts": attempts,
        "failed_providers": failed_providers,
        "cache_hit": False,
        "error": "All configured AI providers failed."
    }


import asyncio

from providers import stream_response


async def stream_route_request(messages):

    providers = load_providers()

    available = {
        provider.name for provider in providers
    }

    failed_providers = []

    for provider_name in PROVIDER_PRIORITY:

        if provider_name not in available:
            continue

        print(f"Streaming attempt: {provider_name}")

        started = False
        start_time = time.perf_counter()

        try:

            async for token in stream_response(
                provider_name,
                messages
            ):

                if not started:
                    started = True

                    yield {
                        "type": "start",
                        "provider": provider_name
                    }

                yield {
                    "type": "token",
                    "token": token
                }

            if not started:
                raise ValueError("Empty streaming response")

            yield {
                "type": "done",
                "provider": provider_name,
                "response_time": round(
                    time.perf_counter() - start_time, 3
                ),
                "failed_providers": failed_providers
            }

            return

        except asyncio.CancelledError:
            raise

        except Exception as error:

            error_message = (
                f"{type(error).__name__}: {str(error)[:500]}"
            )

            failed_providers.append({
                "provider": provider_name,
                "error": error_message
            })

            print(
                f"Streaming failed: {provider_name}: "
                f"{error_message}"
            )

            if started:

                # A partial answer has already been sent.
                # Switching providers could corrupt the answer.
                yield {
                    "type": "error",
                    "provider": provider_name,
                    "message": "Streaming interrupted."
                }

                return

            # No token was sent, so trying another provider is safe.
            continue

    yield {
        "type": "error",
        "message": "All configured providers failed.",
        "failed_providers": failed_providers
    }
