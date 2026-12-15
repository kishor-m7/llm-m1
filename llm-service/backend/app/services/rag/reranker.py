"""Reranker service using NVIDIA NIM reranking with lexical/code overlap fallback."""

from __future__ import annotations

import logging
import math
import re

import httpx

from app.config import Settings
from app.services.rag.store import ScoredChunk

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9_./-]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with",
}


def lexical_overlap_score(query: str, text: str) -> float:
    """Compute normalized lexical + identifier overlap score in [0, 1]."""
    q_tokens = [t for t in _WORD_RE.findall(query.lower()) if t not in _STOPWORDS]
    if not q_tokens:
        q_tokens = _WORD_RE.findall(query.lower())
    if not q_tokens:
        return 0.0

    doc_tokens = set(_WORD_RE.findall(text.lower()))
    if not doc_tokens:
        return 0.0

    matched = sum(1 for tok in q_tokens if tok in doc_tokens)
    recall = matched / len(set(q_tokens))
    # Small boost when exact multi-word phrase or code identifier appears verbatim
    phrase_boost = 0.15 if query.strip().lower() in text.lower() else 0.0
    return min(1.0, round(recall + phrase_boost, 4))


class Reranker:
    """Reranks retrieved candidate chunks down to top_k."""

    def __init__(
        self,
        *,
        provider: str = "nvidia",
        nvidia_api_key: str = "",
        model: str = "nvidia/nemotron-3.5-rerank-1b",
        timeout: float = 30.0,
    ) -> None:
        self.provider = (provider or "lexical").strip().lower()
        self.nvidia_api_key = nvidia_api_key
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_settings(cls, settings: Settings) -> "Reranker":
        return cls(
            provider=settings.RERANKER_PROVIDER,
            nvidia_api_key=settings.NVIDIA_API_KEY,
            model=settings.RERANKER_MODEL,
            timeout=settings.PROVIDER_TIMEOUT_SECONDS,
        )

    async def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        *,
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []

        if self.provider == "nvidia" and Settings.is_key_configured(self.nvidia_api_key):
            try:
                return await self._rerank_nvidia(query, candidates, top_k=top_k)
            except Exception as exc:
                logger.warning(
                    "NVIDIA reranking failed (%s: %s), falling back to lexical overlap",
                    type(exc).__name__,
                    exc or "no message",
                )

        scored = [
            ScoredChunk(
                chunk=item.chunk,
                score=lexical_overlap_score(query, f"{item.chunk.header_text}\n{item.chunk.text}"),
            )
            for item in candidates
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    async def _rerank_nvidia(
        self,
        query: str,
        candidates: list[ScoredChunk],
        *,
        top_k: int,
    ) -> list[ScoredChunk]:
        model_slug = self.model.strip("/")
        url = f"https://ai.api.nvidia.com/v1/retrieval/{model_slug}/reranking"
        headers = {
            "Authorization": f"Bearer {self.nvidia_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "query": {"text": query},
            "passages": [{"text": f"{c.chunk.header_text}\n{c.chunk.text}"} for c in candidates],
        }
        async with httpx.AsyncClient(timeout=min(self.timeout, 10.0)) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()

        rankings = body.get("rankings", [])
        reranked: list[ScoredChunk] = []
        for entry in rankings:
            idx = int(entry["index"])
            logit = float(entry.get("logit", 0.0))
            if 0 <= idx < len(candidates):
                # Map raw logits outside [0, 1] into (0, 1) via sigmoid for consistent thresholding
                prob = logit if 0.0 <= logit <= 1.0 else 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
                reranked.append(ScoredChunk(chunk=candidates[idx].chunk, score=round(prob, 4)))

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]
