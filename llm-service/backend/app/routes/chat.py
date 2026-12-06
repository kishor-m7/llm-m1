"""Chat API routes supporting Server-Sent Events streaming, fallback routing, and caching."""

from collections.abc import AsyncIterator
import json
import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.schemas.request import ChatRequest, ChatResponse
from app.services.cache import ResponseCache
from app.services.router import AllProvidersFailedError, FallbackRouter

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Chat"])


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest, request: Request) -> Any:
    llm_router: FallbackRouter = request.app.state.router
    cache: ResponseCache = request.app.state.cache
    settings = request.app.state.settings

    cache_key = cache.build_key(
        "chat",
        payload.message,
        system_prompt=payload.system_prompt,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )

    started_at = time.perf_counter()
    cached_entry = cache.get(cache_key)

    if not payload.stream:
        if cached_entry is not None:
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            return ChatResponse(
                response=cached_entry["content"],
                provider=cached_entry["provider"],
                model=cached_entry["model"],
                latency_ms=latency_ms,
                cached=True,
                fallback_used=cached_entry["fallback_used"],
                attempted_providers=cached_entry["attempted_providers"],
            )

        try:
            result = await llm_router.generate(
                payload.message,
                system_prompt=payload.system_prompt,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            )
        except AllProvidersFailedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "All LLM providers failed to generate a response.",
                    "providers": exc.errors,
                },
            ) from exc

        cache.set(
            cache_key,
            {
                "content": result.content,
                "provider": result.provider,
                "model": result.model,
                "fallback_used": result.fallback_used,
                "attempted_providers": result.attempted_providers,
            },
        )
        return ChatResponse(
            response=result.content,
            provider=result.provider,
            model=result.model,
            latency_ms=result.latency_ms,
            cached=False,
            fallback_used=result.fallback_used,
            attempted_providers=result.attempted_providers,
        )

    # Streaming mode (Server-Sent Events)
    if cached_entry is not None:
        async def _cached_event_stream() -> AsyncIterator[str]:
            yield _format_sse(
                "metadata",
                {
                    "provider": cached_entry["provider"],
                    "model": cached_entry["model"],
                    "fallback_used": cached_entry["fallback_used"],
                    "attempted_providers": cached_entry["attempted_providers"],
                    "cached": True,
                },
            )
            yield _format_sse("chunk", {"content": cached_entry["content"]})
            latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
            yield _format_sse(
                "done",
                {
                    "provider": cached_entry["provider"],
                    "model": cached_entry["model"],
                    "latency_ms": latency_ms,
                    "fallback_used": cached_entry["fallback_used"],
                    "cached": True,
                },
            )

        return StreamingResponse(
            _cached_event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-LLM-Provider": cached_entry["provider"],
                "X-Cache-Status": "HIT",
            },
        )

    try:
        routed_stream = await llm_router.start_stream(
            payload.message,
            system_prompt=payload.system_prompt,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
    except AllProvidersFailedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "All LLM providers failed to start streaming.",
                "providers": exc.errors,
            },
        ) from exc

    async def _live_event_stream() -> AsyncIterator[str]:
        collected_chunks: list[str] = []
        yield _format_sse(
            "metadata",
            {
                "provider": routed_stream.provider,
                "model": routed_stream.model,
                "fallback_used": routed_stream.fallback_used,
                "attempted_providers": routed_stream.attempted_providers,
                "cached": False,
            },
        )
        try:
            async for chunk in routed_stream.stream:
                collected_chunks.append(chunk)
                yield _format_sse("chunk", {"content": chunk})

            full_text = "".join(collected_chunks).strip()
            if full_text:
                cache.set(
                    cache_key,
                    {
                        "content": full_text,
                        "provider": routed_stream.provider,
                        "model": routed_stream.model,
                        "fallback_used": routed_stream.fallback_used,
                        "attempted_providers": routed_stream.attempted_providers,
                    },
                )

            latency_ms = round((time.perf_counter() - routed_stream.started_at) * 1000, 2)
            yield _format_sse(
                "done",
                {
                    "provider": routed_stream.provider,
                    "model": routed_stream.model,
                    "latency_ms": latency_ms,
                    "fallback_used": routed_stream.fallback_used,
                    "cached": False,
                },
            )
        except Exception as exc:
            safe_error = settings.sanitize_text(str(exc))
            logger.error("Streaming interrupted on provider '%s': %s", routed_stream.provider, safe_error)
            yield _format_sse(
                "error",
                {
                    "provider": routed_stream.provider,
                    "error": "Streaming interrupted before completion.",
                },
            )

    return StreamingResponse(
        _live_event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-LLM-Provider": routed_stream.provider,
            "X-Cache-Status": "MISS",
        },
    )
