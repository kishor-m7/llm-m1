"""Document chunker keeping tables intact and splitting text/scan pages with overlap."""

from __future__ import annotations

import hashlib

from app.services.rag.store import Chunk
from ingest.parser import ParsedPage


def _make_header(source: str, section: str, page: int) -> str:
    return f"Document: {source} | Section: {section} | Page: {page}"


def _make_chunk_id(source: str, page: int, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{source}:{page}:{index}:{text[:80]}".encode("utf-8")).hexdigest()[:12]
    return f"{source}-p{page}-c{index}-{digest}"


def chunk_pages(
    pages: list[ParsedPage],
    *,
    chunk_words: int = 120,
    overlap_words: int = 30,
) -> list[Chunk]:
    """Chunk parsed pages: keep table pages intact as a single chunk; split text/scan with overlap."""
    chunks: list[Chunk] = []

    for page in pages:
        cleaned_text = page.text.strip()
        if not cleaned_text:
            continue

        header = _make_header(page.source, page.section, page.page)

        # Keep table chunks intact as a single chunk
        if page.page_type == "table":
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(page.source, page.page, 0, cleaned_text),
                    source=page.source,
                    section=page.section,
                    page=page.page,
                    page_type=page.page_type,
                    text=cleaned_text,
                    header_text=header,
                    needs_review=page.needs_review,
                    review_reason=page.review_reason,
                )
            )
            continue

        words = cleaned_text.split()
        if len(words) <= chunk_words:
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(page.source, page.page, 0, cleaned_text),
                    source=page.source,
                    section=page.section,
                    page=page.page,
                    page_type=page.page_type,
                    text=cleaned_text,
                    header_text=header,
                    needs_review=page.needs_review,
                    review_reason=page.review_reason,
                )
            )
            continue

        step = max(1, chunk_words - overlap_words)
        chunk_idx = 0
        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if not window:
                break
            chunk_text = " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(page.source, page.page, chunk_idx, chunk_text),
                    source=page.source,
                    section=page.section,
                    page=page.page,
                    page_type=page.page_type,
                    text=chunk_text,
                    header_text=header,
                    needs_review=page.needs_review,
                    review_reason=page.review_reason,
                )
            )
            chunk_idx += 1
            if start + chunk_words >= len(words):
                break

    return chunks
