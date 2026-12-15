"""Follow-up query rewriter using the Lab 1 FallbackRouter."""

from __future__ import annotations

import logging
from typing import Sequence

from app.schemas.request import HistoryMessage
from app.services.router import FallbackRouter

logger = logging.getLogger(__name__)

_REWRITE_SYSTEM_PROMPT = (
    "You rewrite follow-up questions into standalone search queries for a document QA system. "
    "Resolve pronouns and references using the conversation history. "
    "Return ONLY the standalone question with no preamble, quotes, or explanation."
)


async def rewrite_question(
    question: str,
    history: Sequence[HistoryMessage],
    router: FallbackRouter,
) -> str:
    """Rewrite a follow-up question into a standalone query when history is non-empty."""
    cleaned = question.strip()
    if not history:
        return cleaned

    recent_turns = history[-6:]
    transcript = "\n".join(f"{turn.role.capitalize()}: {turn.content.strip()}" for turn in recent_turns)
    prompt = (
        f"Conversation history:\n{transcript}\n\n"
        f"Follow-up question: {cleaned}\n\n"
        "Standalone question:"
    )

    try:
        routed = await router.generate(
            prompt,
            system_prompt=_REWRITE_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=128,
        )
        rewritten = routed.content.strip().strip('"').strip("'")
        return rewritten if rewritten else cleaned
    except Exception as exc:
        logger.warning("Query rewriting failed, using original question: %s", exc)
        return cleaned
