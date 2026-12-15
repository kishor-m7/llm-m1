"""FastAPI application entrypoint for the Multi-Provider LLM Gateway."""

from datetime import datetime, timezone
import logging
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.providers.base import BaseLLMProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.nvidia import NvidiaProvider
from app.routes.answer import router as answer_router
from app.routes.chat import router as chat_router
from app.routes.extract import router as extract_router
from app.services.cache import ResponseCache
from app.services.rag import RAGPipeline
from app.services.rag.store import VectorStore
from app.services.router import FallbackRouter


def build_default_providers(settings: Settings) -> list[BaseLLMProvider]:
    """Instantiate providers in strict fallback priority: Gemini -> Groq -> NVIDIA."""
    return [
        GeminiProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_MODEL,
            timeout=settings.PROVIDER_TIMEOUT_SECONDS,
        ),
        GroqProvider(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            timeout=settings.PROVIDER_TIMEOUT_SECONDS,
        ),
        NvidiaProvider(
            api_key=settings.NVIDIA_API_KEY,
            model=settings.NVIDIA_MODEL,
            base_url=settings.NVIDIA_BASE_URL,
            timeout=settings.PROVIDER_TIMEOUT_SECONDS,
        ),
    ]


def create_app(
    *,
    settings: Optional[Settings] = None,
    providers: Optional[list[BaseLLMProvider]] = None,
    cache: Optional[ResponseCache] = None,
    vector_store: Optional[VectorStore] = None,
    rag_pipeline: Optional[RAGPipeline] = None,
) -> FastAPI:
    app_settings = settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, app_settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger(__name__)

    app = FastAPI(
        title=app_settings.APP_NAME,
        version=app_settings.APP_VERSION,
        description=(
            "Production-style Multi-Provider LLM Gateway supporting streaming chat, "
            "structured extraction, Gemini -> Groq -> NVIDIA fallback routing, and TTL caching."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    active_providers = providers if providers is not None else build_default_providers(app_settings)
    app.state.settings = app_settings
    app.state.router = FallbackRouter(
        providers=active_providers,
        sanitizer=app_settings.sanitize_text,
    )
    app.state.cache = cache if cache is not None else ResponseCache(
        ttl_seconds=app_settings.CACHE_TTL_SECONDS,
        max_size=app_settings.CACHE_MAX_SIZE,
    )
    app.state.rag_pipeline = rag_pipeline if rag_pipeline is not None else RAGPipeline(
        settings=app_settings,
        router=app.state.router,
        cache=app.state.cache,
        store=vector_store,
    )

    app.include_router(chat_router)
    app.include_router(extract_router)
    app.include_router(answer_router)

    @app.get("/", tags=["System"])
    async def root() -> dict[str, str]:
        return {
            "message": "Multi-Provider LLM Gateway is running",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", tags=["System"])
    async def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": app_settings.APP_NAME,
            "version": app_settings.APP_VERSION,
            "environment": app_settings.APP_ENV,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cache": app.state.cache.stats(),
            "indexed_chunks": len(app.state.rag_pipeline.store.all_chunks()),
            "embedding_provider": app_settings.EMBEDDING_PROVIDER,
        }

    @app.get("/models", tags=["System"])
    async def list_models() -> dict[str, Any]:
        return {
            "fallback_order": [provider.name for provider in app.state.router.providers],
            "providers": app_settings.provider_status(),
        }

    logger.info("Initialized %s v%s (%s)", app_settings.APP_NAME, app_settings.APP_VERSION, app_settings.APP_ENV)
    return app


app = create_app()
