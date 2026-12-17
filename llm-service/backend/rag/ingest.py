"""Document ingestion script parsing PDF, chunking, embedding, and storing vectors."""

from __future__ import annotations

from pathlib import Path

from rag.chunker import chunk_pages
from rag.embeddings import EmbeddingService
from rag.parser import parse_pdf
from rag.vector_store import VectorStore

PDF_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "documents"
    / "Module_VI_Deep learning Models.pdf"
)


def ingest_document(
    pdf_path: Path = PDF_PATH,
    rebuild: bool = False,
) -> dict:
    """Parse, chunk, embed and store a PDF document."""
    print("\n========== DOCUMENT INGESTION ==========")

    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    print("\n1. Parsing PDF...")
    pages = parse_pdf(pdf_path)
    print(f"Pages extracted: {len(pages)}")

    print("\n2. Creating chunks...")
    chunks = chunk_pages(pages)
    print(f"Chunks generated: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks were generated.")

    print("\n3. Generating embeddings...")
    embedding_service = EmbeddingService()
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_service.embed_texts(texts)

    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    print(f"Embeddings generated: {len(embeddings)}")

    print("\n4. Preparing Vector Store...")
    store = VectorStore()
    if rebuild:
        store.reset()

    print("\n5. Storing chunks...")
    stored = store.add_chunks(chunks, embeddings)
    total = store.count()

    print("\n========== INGESTION SUMMARY ==========")
    print(f"PDF path: {pdf_path}")
    print(f"PDF pages: {len(pages)}")
    print(f"Generated chunks: {len(chunks)}")
    print(f"Stored chunks: {stored}")
    print(f"Database records: {total}")
    print(f"Database directory: {store.persist_directory}")

    if total != len(chunks):
        raise RuntimeError(f"Expected {len(chunks)} records but found {total}.")

    print("\nINGESTION SUCCESSFUL!")

    return {
        "pages": len(pages),
        "chunks": len(chunks),
        "stored": stored,
        "database_count": total,
        "database_dir": str(store.persist_directory),
    }


if __name__ == "__main__":
    ingest_document(rebuild=True)
