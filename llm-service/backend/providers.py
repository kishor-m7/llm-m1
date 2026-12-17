
import time

from openai import AsyncOpenAI

from config import load_providers


PROVIDERS = load_providers()

CLIENTS = {}

for provider in PROVIDERS:

    CLIENTS[provider.name] = AsyncOpenAI(
        api_key=provider.api_key,
        base_url=provider.base_url,
        timeout=45.0,
        max_retries=0,
    )


async def generate_response(provider_name, messages):

    if provider_name not in CLIENTS:
        raise ValueError(
            f"Provider {provider_name} is not configured"
        )

    provider = next(
        p for p in PROVIDERS
        if p.name == provider_name
    )

    client = CLIENTS[provider_name]

    start_time = time.perf_counter()

    response = await client.chat.completions.create(
        model=provider.model,
        messages=messages,
        temperature=0.2,
        max_tokens=4096,
    )

    elapsed_time = time.perf_counter() - start_time

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("Provider returned an empty response")

    usage = response.usage

    return {
        "provider": provider.name,
        "model": provider.model,
        "answer": answer,
        "response_time": round(elapsed_time, 3),
        "input_tokens": (
            usage.prompt_tokens if usage else None
        ),
        "output_tokens": (
            usage.completion_tokens if usage else None
        ),
    }

async def stream_response(provider_name, messages):

    if provider_name not in CLIENTS:
        raise ValueError(
            f"Provider {provider_name} is not configured"
        )

    provider = next(
        p for p in PROVIDERS
        if p.name == provider_name
    )

    client = CLIENTS[provider_name]

    stream = await client.chat.completions.create(
        model=provider.model,
        messages=messages,
        temperature=0.2,
        max_tokens=4096,
        stream=True
    )

    try:
        async for chunk in stream:

            if not chunk.choices:
                continue

            content = chunk.choices[0].delta.content

            if content:
                yield content

    finally:
        await stream.close()

