"""CLI script to parse PDFs in --input-dir, replace old vectors, embed, and save to store."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.services.rag.embedder import Embedder
from app.services.rag.store import Chunk, build_vector_store
from ingest.chunker import chunk_pages
from ingest.parser import parse_pdf

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


async def index_directory(input_dir: Path) -> list[Chunk]:
    settings = get_settings()
    store = build_vector_store(settings)
    embedder = Embedder.from_settings(settings)

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", input_dir)
        return []

    all_new_chunks: list[Chunk] = []
    for pdf_path in pdf_files:
        logger.info("Parsing %s ...", pdf_path.name)
        removed = store.delete_by_source(pdf_path.name)
        if removed:
            logger.info("Deleted %d stale chunks for %s", removed, pdf_path.name)

        pages = parse_pdf(pdf_path, settings=settings)
        chunks = chunk_pages(pages)
        all_new_chunks.extend(chunks)

    if not all_new_chunks:
        logger.warning("No chunks produced from %s", input_dir)
        return []

    texts_to_embed = [f"{c.header_text}\n{c.text}" for c in all_new_chunks]
    logger.info("Embedding %d chunks using provider=%s ...", len(all_new_chunks), embedder._effective_provider())
    new_vectors = await embedder.embed_texts(texts_to_embed, input_type="passage")

    # Merge with any remaining chunks from other sources in local store
    existing_chunks = store.all_chunks()
    if existing_chunks and hasattr(store, "_vectors") and getattr(store, "_vectors") is not None and store._vectors.size > 0:
        combined_chunks = existing_chunks + all_new_chunks
        combined_vectors = np.vstack([store._vectors, new_vectors])
        store.save(combined_chunks, combined_vectors)
    else:
        store.save(all_new_chunks, new_vectors)

    flagged = [c for c in all_new_chunks if c.needs_review]
    logger.info("Indexed %d chunks (%d flagged with needs_review=True).", len(all_new_chunks), len(flagged))
    for chunk in flagged:
        logger.warning(
            "NEEDS_REVIEW: %s (p.%d, section=%r) -> %s",
            chunk.source,
            chunk.page,
            chunk.section,
            chunk.review_reason,
        )
    return all_new_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs from input directory into the vector store.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"), help="Directory containing PDFs.")
    args = parser.parse_args()
    asyncio.run(index_directory(args.input_dir))


if __name__ == "__main__":
    main()
