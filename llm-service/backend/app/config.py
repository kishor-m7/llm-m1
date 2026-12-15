"""Centralized configuration loader for the Multi-Provider LLM Gateway."""

from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_ROOT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(_ROOT_ENV_PATH)
load_dotenv()


def _get_float(name: str, default: float, allow_zero: bool = False) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
        if allow_zero:
            return value if value >= 0 else default
        return value if value > 0 else default
    except ValueError:
        return default


def _get_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
        return value if value >= minimum else default
    except ValueError:
        return default


@dataclass
class Settings:
    """Application settings loaded from environment variables."""

    APP_NAME: str = field(default_factory=lambda: os.getenv("APP_NAME", "Multi-Provider LLM Gateway"))
    APP_VERSION: str = field(default_factory=lambda: os.getenv("APP_VERSION", "1.0.0"))
    APP_ENV: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    LOG_LEVEL: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    CORS_ORIGINS: str = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    )

    GEMINI_API_KEY: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    GROQ_API_KEY: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    NVIDIA_API_KEY: str = field(default_factory=lambda: os.getenv("NVIDIA_API_KEY", ""))

    GEMINI_MODEL: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    GROQ_MODEL: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    NVIDIA_MODEL: str = field(default_factory=lambda: os.getenv("NVIDIA_MODEL", "meta/llama-3.1-8b-instruct"))
    NVIDIA_BASE_URL: str = field(
        default_factory=lambda: os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    )

    PROVIDER_TIMEOUT_SECONDS: float = field(default_factory=lambda: _get_float("PROVIDER_TIMEOUT_SECONDS", 30.0))
    CACHE_TTL_SECONDS: int = field(default_factory=lambda: _get_int("CACHE_TTL_SECONDS", 300, minimum=0))
    CACHE_MAX_SIZE: int = field(default_factory=lambda: _get_int("CACHE_MAX_SIZE", 500, minimum=1))

    # RAG Pipeline settings
    EMBEDDING_PROVIDER: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "gemini"))
    EMBEDDING_MODEL: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "nvidia/llama-3.2-nv-embedqa-1b-v2"))
    GEMINI_EMBEDDING_MODEL: str = field(default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"))
    RERANKER_PROVIDER: str = field(default_factory=lambda: os.getenv("RERANKER_PROVIDER", "nvidia"))
    RERANKER_MODEL: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL", "nvidia/nemotron-3.5-rerank-1b"))
    RERANK_THRESHOLD: float = field(default_factory=lambda: _get_float("RERANK_THRESHOLD", 0.25, allow_zero=True))
    RAG_TOP_K_RETRIEVE: int = field(default_factory=lambda: _get_int("RAG_TOP_K_RETRIEVE", 20, minimum=1))
    RAG_TOP_K_RERANK: int = field(default_factory=lambda: _get_int("RAG_TOP_K_RERANK", 5, minimum=1))
    VECTOR_STORE_BACKEND: str = field(default_factory=lambda: os.getenv("VECTOR_STORE_BACKEND", "local"))
    DATABASE_URL: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    STORE_DIR: str = field(
        default_factory=lambda: os.getenv("STORE_DIR", str(Path(__file__).resolve().parents[1] / "data" / "store"))
    )
    CHUNKS_PATH: str = field(
        default_factory=lambda: os.getenv(
            "CHUNKS_PATH",
            str(Path(os.getenv("STORE_DIR", str(Path(__file__).resolve().parents[1] / "data" / "store"))) / "chunks.json"),
        )
    )
    VECTORS_PATH: str = field(
        default_factory=lambda: os.getenv(
            "VECTORS_PATH",
            str(Path(os.getenv("STORE_DIR", str(Path(__file__).resolve().parents[1] / "data" / "store"))) / "vectors.npy"),
        )
    )
    JUDGE_PROVIDER: str = field(default_factory=lambda: os.getenv("JUDGE_PROVIDER", "groq"))
    JUDGE_MODEL: str = field(default_factory=lambda: os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile"))

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @staticmethod
    def is_key_configured(key: str) -> bool:
        cleaned = (key or "").strip()
        if not cleaned:
            return False
        placeholder_prefixes = ("your_", "changeme", "replace_", "example_")
        return not cleaned.lower().startswith(placeholder_prefixes)

    @property
    def configured_secrets(self) -> list[str]:
        """Return non-empty configured secrets for log/error redaction."""
        keys = [self.GEMINI_API_KEY, self.GROQ_API_KEY, self.NVIDIA_API_KEY]
        return [k.strip() for k in keys if self.is_key_configured(k)]

    def sanitize_text(self, text: str) -> str:
        """Redact any configured API keys from logs or error messages."""
        sanitized = text
        for secret in self.configured_secrets:
            if secret and secret in sanitized:
                sanitized = sanitized.replace(secret, "[REDACTED]")
        return sanitized

    def provider_status(self) -> list[dict[str, Any]]:
        """Return non-sensitive provider availability metadata."""
        return [
            {
                "priority": 1,
                "provider": "gemini",
                "model": self.GEMINI_MODEL,
                "configured": self.is_key_configured(self.GEMINI_API_KEY),
            },
            {
                "priority": 2,
                "provider": "groq",
                "model": self.GROQ_MODEL,
                "configured": self.is_key_configured(self.GROQ_API_KEY),
            },
            {
                "priority": 3,
                "provider": "nvidia",
                "model": self.NVIDIA_MODEL,
                "configured": self.is_key_configured(self.NVIDIA_API_KEY),
            },
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
