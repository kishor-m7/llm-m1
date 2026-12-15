"""Document Q&A endpoint (POST /answer) backed by the RAGPipeline."""

import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.request import AnswerRequest, AnswerResponse
from app.services.router import AllProvidersFailedError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["RAG"])


@router.post("/answer", response_model=AnswerResponse)
async def answer_question(payload: AnswerRequest, request: Request) -> AnswerResponse:
    rag_pipeline = request.app.state.rag_pipeline
    try:
        return await rag_pipeline.answer(
            question=payload.question,
            history=payload.history,
        )
    except AllProvidersFailedError as exc:
        logger.error("All LLM providers failed during /answer: %s", exc)
        raise HTTPException(
            status_code=503,
            detail={
                "error": "All configured LLM providers failed.",
                "details": str(exc),
            },
        ) from exc
