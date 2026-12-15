"""Citation verification and hallucinated [p.X] tag stripping."""

from __future__ import annotations

import re

from app.schemas.request import Citation, SourceRef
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


def build_sources_and_footer(sent_chunks: list[Chunk]) -> tuple[list[SourceRef], str]:
    """Build deduplicated SourceRef list in retrieval rank order and a formatted Sources footer."""
    seen: set[tuple[str, int]] = set()
    sources: list[SourceRef] = []

    for chunk in sent_chunks:
        source_name = (
            getattr(chunk, "source", None)
            or getattr(chunk, "file_name", None)
            or getattr(chunk, "doc_name", None)
            or "Module_VI_Deep learning Models.pdf"
        )
        page_num = int(getattr(chunk, "page", None) or getattr(chunk, "page_number", 1))
        key = (source_name, page_num)
        if key not in seen:
            seen.add(key)
            sources.append(SourceRef(source=source_name, page_number=page_num))

    if not sources:
        return [], ""

    footer_lines = ["Sources:", *[f"- {src.source}, page {src.page_number}" for src in sources]]
    return sources, "\n".join(footer_lines)
