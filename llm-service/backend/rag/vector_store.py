"""Persistent vector storage using ChromaDB."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "vector_db"
DEFAULT_COLLECTION_NAME = "deep_learning_models"


class VectorStore:
    """Persistent vector storage using ChromaDB."""

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_DB_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> int:
        """Store chunk text, metadata and corresponding embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        if not chunks:
            return 0

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for chunk in chunks:
            required_fields = ("chunk_id", "source", "page_number", "text")
            if any(field not in chunk for field in required_fields):
                raise ValueError(
                    "Each chunk must contain chunk_id, source, page_number and text."
                )
            if not str(chunk["text"]).strip():
                raise ValueError("Chunk text cannot be empty.")

            ids.append(str(chunk["chunk_id"]))
            documents.append(str(chunk["text"]))
            metadatas.append(
                {
                    "source": str(chunk["source"]),
                    "page_number": int(chunk["page_number"]),
                }
            )

        for embedding in embeddings:
            if not embedding:
                raise ValueError("Embeddings cannot be empty.")
            if not all(isinstance(value, (int, float)) for value in embedding):
                raise ValueError("Embedding values must be numeric.")

        dimensions = {len(embedding) for embedding in embeddings}
        if len(dimensions) != 1:
            raise ValueError("All embeddings must have the same dimensions.")

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def all_chunks(self) -> list[dict[str, Any]]:
        """Return all stored chunks and metadata from ChromaDB."""
        stored = self.collection.get(include=["documents", "metadatas"])
        ids = stored.get("ids", [])
        documents = stored.get("documents", [])
        metadatas = stored.get("metadatas", [])

        corpus: list[dict[str, Any]] = []
        for index, chunk_id in enumerate(ids):
            text = documents[index]
            if not text or not str(text).strip():
                continue
            corpus.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadatas[index] or {},
                }
            )
        return corpus

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict[str, Any]]:
        """Find the nearest stored chunks to a query embedding."""
        if not query_embedding:
            raise ValueError("Query embedding cannot be empty.")

        if n_results <= 0:
            raise ValueError("n_results must be greater than zero.")

        if not all(isinstance(value, (int, float)) for value in query_embedding):
            raise ValueError("Query embedding must contain numbers.")

        total = self.collection.count()
        if total == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, total),
            include=["documents", "metadatas", "distances"],
        )

        matches: list[dict[str, Any]] = []
        for index, chunk_id in enumerate(results["ids"][0]):
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "text": results["documents"][0][index],
                    "metadata": results["metadatas"][0][index],
                    "distance": results["distances"][0][index],
                }
            )
        return matches

    def count(self) -> int:
        """Return the number of stored chunks."""
        return self.collection.count()


if __name__ == "__main__":
    from rag.chunker import chunk_pages
    from rag.embeddings import EmbeddingService
    from rag.parser import parse_pdf

    pdf_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "documents"
        / "Module_VI_Deep learning Models.pdf"
    )

    print("1. Parsing PDF...")
    pages = parse_pdf(pdf_path)

    print("2. Creating chunks...")
    chunks = chunk_pages(pages)

    print("3. Generating embeddings...")
    embedding_service = EmbeddingService()
    embeddings = embedding_service.embed_texts([chunk["text"] for chunk in chunks])

    print("4. Storing vectors in ChromaDB...")
    store = VectorStore()
    store.reset()
    stored = store.add_chunks(chunks, embeddings)

    print(f"\nChunks processed: {stored}")
    print(f"Total records in database: {store.count()}")
    print(f"Vector database: {store.persist_directory}")
