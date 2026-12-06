"""Structured extraction API route converting unstructured text into validated JSON."""

import json
import logging
import re
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import ValidationError

from app.schemas.request import ExtractedData, ExtractRequest, ExtractResponse
from app.services.cache import ResponseCache
from app.services.router import AllProvidersFailedError, FallbackRouter

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Extract"])

EXTRACTION_SYSTEM_PROMPT = (
    "You are a precise information extraction engine. "
    "Extract the following fields from the user's text and return ONLY a valid JSON object "
    "with no markdown formatting, no prose, and no extra keys:\n"
    '{"name": string or null, "amount": number or null, "date": string or null}\n'
    "Rules:\n"
    "- 'name': person or entity name if present, otherwise null.\n"
    "- 'amount': numeric value only (no currency symbol or text) if present, otherwise null.\n"
    "- 'date': date expression as written in the text if present, otherwise null."
)


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Extracted JSON must be an object.")
    return parsed


def _validate_extracted(data: dict[str, Any]) -> ExtractedData:
    if hasattr(ExtractedData, "model_validate"):
        return ExtractedData.model_validate(data)
    return ExtractedData.parse_obj(data)


@router.post("/extract", response_model=ExtractResponse)
async def extract_endpoint(payload: ExtractRequest, request: Request) -> ExtractResponse:
    llm_router: FallbackRouter = request.app.state.router
    cache: ResponseCache = request.app.state.cache

    cache_key = cache.build_key("extract", payload.text)
    started_at = time.perf_counter()
    cached_entry = cache.get(cache_key)

    if cached_entry is not None:
        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
        return ExtractResponse(
            name=cached_entry["name"],
            amount=cached_entry["amount"],
            date=cached_entry["date"],
            provider=cached_entry["provider"],
            model=cached_entry["model"],
            latency_ms=latency_ms,
            cached=True,
            fallback_used=cached_entry["fallback_used"],
            missing_fields=cached_entry["missing_fields"],
        )

    try:
        routed = await llm_router.generate(
            f"Extract structured fields from this text:\n{payload.text}",
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=256,
            json_mode=True,
        )
    except AllProvidersFailedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "All LLM providers failed during extraction.",
                "providers": exc.errors,
            },
        ) from exc

    try:
        raw_dict = parse_json_payload(routed.content)
        validated = _validate_extracted(raw_dict)
    except (json.JSONDecodeError, ValueError, ValidationError) as exc:
        logger.warning("Failed to validate extraction output from '%s': %s", routed.provider, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "LLM returned invalid structured data.",
                "provider": routed.provider,
                "reason": str(exc),
            },
        ) from exc

    missing_fields = [
        field_name
        for field_name in ("name", "amount", "date")
        if getattr(validated, field_name) is None
    ]

    cache.set(
        cache_key,
        {
            "name": validated.name,
            "amount": validated.amount,
            "date": validated.date,
            "provider": routed.provider,
            "model": routed.model,
            "fallback_used": routed.fallback_used,
            "missing_fields": missing_fields,
        },
    )

    return ExtractResponse(
        name=validated.name,
        amount=validated.amount,
        date=validated.date,
        provider=routed.provider,
        model=routed.model,
        latency_ms=routed.latency_ms,
        cached=False,
        fallback_used=routed.fallback_used,
        missing_fields=missing_fields,
    )
