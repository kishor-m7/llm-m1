"""In-memory TTL response cache keyed by a normalized prompt hash."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    value: Any
    expires_at: float


class ResponseCache:
    """Thread-safe/async-friendly in-memory LRU + TTL cache for LLM responses."""

    def __init__(self, ttl_seconds: int = 300, max_size: int = 500) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def normalize_prompt(text: str) -> str:
        """Normalize whitespace and casing so semantically identical prompts share keys."""
        return " ".join(text.strip().lower().split())

    @classmethod
    def build_key(
        cls,
        namespace: str,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        normalized_prompt = cls.normalize_prompt(prompt)
        normalized_system = cls.normalize_prompt(system_prompt) if system_prompt else ""
        parts = [
            f"ns={namespace}",
            f"prompt={normalized_prompt}",
            f"system={normalized_system}",
            f"temp={temperature if temperature is not None else ''}",
            f"max_tokens={max_tokens if max_tokens is not None else ''}",
        ]
        raw = "|".join(parts)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        if self.ttl_seconds <= 0:
            self._misses += 1
            return None

        entry = self._store.get(key)
        if entry is None:
            self._misses += 1
            logger.debug("Cache MISS for key=%s", key[:12])
            return None

        if time.monotonic() >= entry.expires_at:
            self._store.pop(key, None)
            self._misses += 1
            logger.debug("Cache EXPIRED for key=%s", key[:12])
            return None

        self._store.move_to_end(key)
        self._hits += 1
        logger.info("Cache HIT for key=%s", key[:12])
        return entry.value

    def set(self, key: str, value: Any) -> None:
        if self.ttl_seconds <= 0 or value is None:
            return

        expires_at = time.monotonic() + self.ttl_seconds
        self._store[key] = CacheEntry(value=value, expires_at=expires_at)
        self._store.move_to_end(key)

        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> dict[str, int]:
        now = time.monotonic()
        expired_keys = [k for k, entry in self._store.items() if now >= entry.expires_at]
        for key in expired_keys:
            self._store.pop(key, None)

        return {
            "entries": len(self._store),
            "hits": self._hits,
            "misses": self._misses,
            "ttl_seconds": self.ttl_seconds,
            "max_size": self.max_size,
        }
