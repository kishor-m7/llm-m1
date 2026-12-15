"""Vector store abstractions for local JSON+NumPy storage and Postgres pgvector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Single indexed document chunk with provenance and review metadata."""

    chunk_id: str
    source: str
    section: str
    page: int
    page_type: str
    text: str
    header_text: str
    needs_review: bool = False
    review_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            source=str(data.get("source", "")),
            section=str(data.get("section", "")),
            page=int(data.get("page", 1)),
            page_type=str(data.get("page_type", "text")),
            text=str(data.get("text", "")),
            header_text=str(data.get("header_text", "")),
            needs_review=bool(data.get("needs_review", False)),
            review_reason=str(data.get("review_reason", "")),
        )


@dataclass
class ScoredChunk:
    """Chunk paired with a similarity or rerank score."""

    chunk: Chunk
    score: float


class VectorStore(Protocol):
    """Protocol implemented by local and pgvector stores."""

    def all_chunks(self) -> list[Chunk]: ...
    def search(self, query_vector: np.ndarray, top_k: int = 20) -> list[ScoredChunk]: ...
    def save(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def delete_by_source(self, source: str) -> int: ...


class LocalVectorStore:
    """Local file-backed vector store using chunks.json + vectors.npy."""

    def __init__(self, chunks_path: str | Path, vectors_path: str | Path) -> None:
        self.chunks_path = Path(chunks_path)
        self.vectors_path = Path(vectors_path)
        self._chunks: list[Chunk] = []
        self._vectors: Optional[np.ndarray] = None
        self.load()

    def load(self) -> None:
        if self.chunks_path.exists() and self.vectors_path.exists():
            raw = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            self._chunks = [Chunk.from_dict(item) for item in raw]
            vectors = np.load(self.vectors_path)
            self._vectors = np.asarray(vectors, dtype=np.float32)
            if self._vectors.ndim == 1 and len(self._chunks) == 1:
                self._vectors = self._vectors.reshape(1, -1)
        else:
            self._chunks = []
            self._vectors = np.zeros((0, 0), dtype=np.float32)

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def save(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
        self.vectors_path.parent.mkdir(parents=True, exist_ok=True)

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1 and len(chunks) == 1:
            arr = arr.reshape(1, -1)

        self.chunks_path.write_text(
            json.dumps([c.to_dict() for c in chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        np.save(self.vectors_path, arr)
        self._chunks = list(chunks)
        self._vectors = arr

    def delete_by_source(self, source: str) -> int:
        if not self._chunks:
            return 0
        keep_indices = [i for i, chunk in enumerate(self._chunks) if chunk.source != source]
        removed = len(self._chunks) - len(keep_indices)
        if removed == 0:
            return 0
        new_chunks = [self._chunks[i] for i in keep_indices]
        new_vectors = (
            self._vectors[keep_indices]
            if self._vectors is not None and len(keep_indices) > 0
            else np.zeros((0, 0), dtype=np.float32)
        )
        self.save(new_chunks, new_vectors)
        return removed

    def search(self, query_vector: np.ndarray, top_k: int = 20) -> list[ScoredChunk]:
        if not self._chunks or self._vectors is None or self._vectors.size == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if self._vectors.shape[1] != q.shape[0]:
            logger.warning(
                "Vector dimension mismatch: store=%d vs query=%d",
                self._vectors.shape[1],
                q.shape[0],
            )
            return []

        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        q_unit = q / q_norm

        norms = np.linalg.norm(self._vectors, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        mat_unit = self._vectors / safe_norms

        scores = mat_unit @ q_unit
        k = min(top_k, len(self._chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        return [
            ScoredChunk(chunk=self._chunks[int(idx)], score=float(scores[int(idx)]))
            for idx in top_indices
        ]


class PgVectorStore:
    """PostgreSQL pgvector-backed store for production deployments."""

    def __init__(self, database_url: str) -> None:
        if not database_url:
            raise ValueError("DATABASE_URL is required when VECTOR_STORE_BACKEND='pgvector'.")
        self.database_url = database_url

    def _connect(self):
        try:
            import psycopg  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for PgVectorStore. Install psycopg[binary] to use pgvector."
            ) from exc
        return psycopg.connect(self.database_url)

    def ensure_schema(self, dim: int) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS rag_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        source TEXT NOT NULL,
                        section TEXT NOT NULL,
                        page INTEGER NOT NULL,
                        page_type TEXT NOT NULL,
                        text TEXT NOT NULL,
                        header_text TEXT NOT NULL,
                        needs_review BOOLEAN NOT NULL DEFAULT FALSE,
                        review_reason TEXT NOT NULL DEFAULT '',
                        embedding vector({int(dim)})
                    );
                    """
                )
            conn.commit()

    def all_chunks(self) -> list[Chunk]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT chunk_id, source, section, page, page_type, text, header_text, needs_review, review_reason "
                    "FROM rag_chunks ORDER BY page, chunk_id;"
                )
                rows = cur.fetchall()
        return [
            Chunk(
                chunk_id=row[0],
                source=row[1],
                section=row[2],
                page=int(row[3]),
                page_type=row[4],
                text=row[5],
                header_text=row[6],
                needs_review=bool(row[7]),
                review_reason=row[8],
            )
            for row in rows
        ]

    def delete_by_source(self, source: str) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM rag_chunks WHERE source = %s;", (source,))
                deleted = cur.rowcount or 0
            conn.commit()
        return int(deleted)

    def save(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        arr = np.asarray(vectors, dtype=np.float32)
        self.ensure_schema(arr.shape[1])
        with self._connect() as conn:
            with conn.cursor() as cur:
                for chunk, vec in zip(chunks, arr):
                    vec_literal = "[" + ",".join(f"{float(v):.6f}" for v in vec) + "]"
                    cur.execute(
                        """
                        INSERT INTO rag_chunks (
                            chunk_id, source, section, page, page_type,
                            text, header_text, needs_review, review_reason, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            source = EXCLUDED.source,
                            section = EXCLUDED.section,
                            page = EXCLUDED.page,
                            page_type = EXCLUDED.page_type,
                            text = EXCLUDED.text,
                            header_text = EXCLUDED.header_text,
                            needs_review = EXCLUDED.needs_review,
                            review_reason = EXCLUDED.review_reason,
                            embedding = EXCLUDED.embedding;
                        """,
                        (
                            chunk.chunk_id,
                            chunk.source,
                            chunk.section,
                            chunk.page,
                            chunk.page_type,
                            chunk.text,
                            chunk.header_text,
                            chunk.needs_review,
                            chunk.review_reason,
                            vec_literal,
                        ),
                    )
            conn.commit()

    def search(self, query_vector: np.ndarray, top_k: int = 20) -> list[ScoredChunk]:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        vec_literal = "[" + ",".join(f"{float(v):.6f}" for v in q) + "]"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, source, section, page, page_type, text, header_text,
                           needs_review, review_reason, 1 - (embedding <=> %s::vector) AS score
                    FROM rag_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (vec_literal, vec_literal, top_k),
                )
                rows = cur.fetchall()
        return [
            ScoredChunk(
                chunk=Chunk(
                    chunk_id=row[0],
                    source=row[1],
                    section=row[2],
                    page=int(row[3]),
                    page_type=row[4],
                    text=row[5],
                    header_text=row[6],
                    needs_review=bool(row[7]),
                    review_reason=row[8],
                ),
                score=float(row[9]),
            )
            for row in rows
        ]


def build_vector_store(settings: Any, *, base_dir: Optional[Path] = None) -> VectorStore:
    """Create the configured vector store backend."""
    backend = (getattr(settings, "VECTOR_STORE_BACKEND", "local") or "local").strip().lower()
    if backend == "pgvector":
        return PgVectorStore(settings.DATABASE_URL)

    root = base_dir or Path(__file__).resolve().parents[3]
    chunks_path = Path(settings.CHUNKS_PATH)
    vectors_path = Path(settings.VECTORS_PATH)
    if not chunks_path.is_absolute():
        chunks_path = root / chunks_path
    if not vectors_path.is_absolute():
        vectors_path = root / vectors_path
    return LocalVectorStore(chunks_path=chunks_path, vectors_path=vectors_path)
