"""Citation verification and hallucinated [p.X] tag stripping."""

from __future__ import annotations

import re

from app.schemas.request import Citation
from app.services.rag.store import Chunk

_PAGE_TAG_RE = re.compile(r"\[p\.(\d+)\]")


def _extract_quote(chunk: Chunk, max_chars: int = 200) -> str:
    cleaned = " ".join(chunk.text.strip().split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def verify_and_build_citations(
    raw_answer: str,
    sent_chunks: list[Chunk],
) -> tuple[str, list[Citation]]:
    """Strip unverified [p.X] tags and build Citation objects strictly from sent_chunks."""
    chunks_by_page: dict[int, list[Chunk]] = {}
    for chunk in sent_chunks:
        chunks_by_page.setdefault(chunk.page, []).append(chunk)

    valid_pages = set(chunks_by_page.keys())
    cited_pages_in_order: list[int] = []

    def _filter_tag(match: re.Match[str]) -> str:
        page_num = int(match.group(1))
        if page_num not in valid_pages:
            return ""
        if page_num not in cited_pages_in_order:
            cited_pages_in_order.append(page_num)
        return match.group(0)

    cleaned_answer = _PAGE_TAG_RE.sub(_filter_tag, raw_answer)
    # Collapse any double spaces left behind after stripping invalid [p.X] tags
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()
    cleaned_answer = re.sub(r"\s+([.,;:])", r"\1", cleaned_answer)

    citations: list[Citation] = []
    seen_chunk_ids: set[str] = set()
    for page_num in cited_pages_in_order:
        for chunk in chunks_by_page[page_num]:
            if chunk.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk.chunk_id)
                citations.append(
                    Citation(
                        source=chunk.source,
                        page=chunk.page,
                        quote=_extract_quote(chunk),
                    )
                )
                break

    return cleaned_answer, citations
