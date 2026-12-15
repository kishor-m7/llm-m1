"""Async embedding service supporting NVIDIA NIM, Gemini, and local hash fallback."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Literal, Optional

import httpx
import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def local_hash_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    """Deterministic L2-normalized bag-of-words + bigram hash embedding for offline tests."""
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            continue
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            matrix[row_idx, bucket] += sign
        norm = float(np.linalg.norm(matrix[row_idx]))
        if norm > 0.0:
            matrix[row_idx] /= norm
    return matrix


class Embedder:
    """Async text embedder with NVIDIA NIM, Gemini, and deterministic local_hash support."""

    def __init__(
        self,
        *,
        provider: str = "gemini",
        nvidia_api_key: str = "",
        nvidia_model: str = "nvidia/llama-3.2-nv-embedqa-1b-v2",
        nvidia_base_url: str = "https://integrate.api.nvidia.com/v1",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-embedding-001",
        timeout: float = 30.0,
        local_dim: int = 384,
    ) -> None:
        self.provider = (provider or "local_hash").strip().lower()
        self.nvidia_api_key = nvidia_api_key
        self.nvidia_model = nvidia_model
        self.nvidia_base_url = nvidia_base_url.rstrip("/")
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.timeout = timeout
        self.local_dim = local_dim

    @classmethod
    def from_settings(cls, settings: Settings) -> "Embedder":
        return cls(
            provider=settings.EMBEDDING_PROVIDER,
            nvidia_api_key=settings.NVIDIA_API_KEY,
            nvidia_model=settings.EMBEDDING_MODEL,
            nvidia_base_url=settings.NVIDIA_BASE_URL,
            gemini_api_key=settings.GEMINI_API_KEY,
            gemini_model=settings.GEMINI_EMBEDDING_MODEL,
            timeout=settings.PROVIDER_TIMEOUT_SECONDS,
        )

    def _effective_provider(self) -> str:
        if self.provider == "local_hash":
            return "local_hash"
        if self.provider == "nvidia" and Settings.is_key_configured(self.nvidia_api_key):
            return "nvidia"
        if self.provider == "gemini" and Settings.is_key_configured(self.gemini_api_key):
            return "gemini"
        # Graceful fallback if API key is missing
        if Settings.is_key_configured(self.nvidia_api_key):
            return "nvidia"
        if Settings.is_key_configured(self.gemini_api_key):
            return "gemini"
        return "local_hash"

    async def embed_texts(
        self,
        texts: list[str],
        *,
        input_type: Literal["query", "passage"] = "passage",
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.local_dim), dtype=np.float32)

        active = self._effective_provider()
        if active == "nvidia":
            try:
                return await self._embed_nvidia(texts, input_type=input_type)
            except Exception as exc:
                logger.warning("NVIDIA embedding failed, falling back: %s", exc)
                if Settings.is_key_configured(self.gemini_api_key):
                    try:
                        return await self._embed_gemini(texts)
                    except Exception as g_exc:
                        logger.warning("Gemini embedding fallback failed: %s", g_exc)
        elif active == "gemini":
            try:
                return await self._embed_gemini(texts)
            except Exception as exc:
                logger.warning("Gemini embedding failed, falling back: %s", exc)
                if Settings.is_key_configured(self.nvidia_api_key):
                    try:
                        return await self._embed_nvidia(texts, input_type=input_type)
                    except Exception as n_exc:
                        logger.warning("NVIDIA embedding fallback failed: %s", n_exc)

        return local_hash_embed(texts, dim=self.local_dim)

    async def embed_query(self, query: str) -> np.ndarray:
        vectors = await self.embed_texts([query], input_type="query")
        return vectors[0]

    async def _embed_nvidia(
        self,
        texts: list[str],
        *,
        input_type: Literal["query", "passage"],
    ) -> np.ndarray:
        url = f"{self.nvidia_base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.nvidia_api_key}",
            "Content-Type": "application/json",
        }
        all_vectors: list[list[float]] = []
        batch_size = 32
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                payload = {
                    "input": batch,
                    "model": self.nvidia_model,
                    "encoding_format": "float",
                    "input_type": input_type,
                    "truncate": "END",
                }
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
                data = sorted(body["data"], key=lambda item: item["index"])
                all_vectors.extend(item["embedding"] for item in data)
        return np.asarray(all_vectors, dtype=np.float32)

    async def _embed_gemini(self, texts: list[str]) -> np.ndarray:
        from google import genai

        def _sync_embed() -> np.ndarray:
            client = genai.Client(api_key=self.gemini_api_key)
            vectors: list[list[float]] = []
            for text in texts:
                result = client.models.embed_content(
                    model=self.gemini_model,
                    contents=text,
                )
                vectors.append(list(result.embeddings[0].values))
            arr = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            safe_norms = np.where(norms == 0.0, 1.0, norms)
            return arr / safe_norms

        return await asyncio.to_thread(_sync_embed)
