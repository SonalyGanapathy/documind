"""Vector stores for document chunks.

PgVectorStore    - production store: PostgreSQL + pgvector with an HNSW index
InMemoryVectorStore - for local experiments and tests (no database needed)

Both expose the same interface, so the API and agent don't care which is used.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from langchain_core.documents import Document


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


@dataclass
class DocumentInfo:
    id: str
    filename: str
    chunks: int
    created_at: datetime


class VectorStore(Protocol):
    def add_document(self, filename: str, chunks: list[Document]) -> DocumentInfo: ...
    def search(self, query: str, k: int) -> list[Document]: ...
    def list_documents(self) -> list[DocumentInfo]: ...
    def delete_document(self, document_id: str) -> bool: ...
    def close(self) -> None: ...


# ---------- PostgreSQL + pgvector ----------

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          UUID PRIMARY KEY,
    filename    TEXT NOT NULL,
    chunks      INTEGER NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    source       TEXT NOT NULL,
    page         INTEGER,
    content      TEXT NOT NULL,
    embedding    vector({dim}) NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
"""


class PgVectorStore:
    def __init__(self, database_url: str, embedder: Embedder, dim: int = 1536):
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        self.embedder = embedder
        self.dim = dim

        # The extension must exist before register_vector can find the type.
        import psycopg

        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

        self.pool = ConnectionPool(
            database_url, min_size=1, max_size=10, configure=register_vector, open=True
        )
        with self.pool.connection() as conn:
            conn.execute(SCHEMA_SQL.format(dim=dim))

    def add_document(self, filename: str, chunks: list[Document]) -> DocumentInfo:
        import numpy as np

        doc_id = uuid.uuid4()
        embeddings = self.embedder.embed_documents([c.page_content for c in chunks])

        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute(
                "INSERT INTO documents (id, filename, chunks) VALUES (%s, %s, %s) "
                "RETURNING created_at",
                (doc_id, filename, len(chunks)),
            ).fetchone()
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (document_id, source, page, content, embedding) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    [
                        (
                            doc_id,
                            c.metadata.get("source", filename),
                            c.metadata.get("page"),
                            c.page_content,
                            np.array(e, dtype=np.float32),
                        )
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )
        return DocumentInfo(str(doc_id), filename, len(chunks), row[0])

    def search(self, query: str, k: int) -> list[Document]:
        import numpy as np

        vector = np.array(self.embedder.embed_query(query), dtype=np.float32)
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT content, source, page, 1 - (embedding <=> %s) AS score "
                "FROM chunks ORDER BY embedding <=> %s LIMIT %s",
                (vector, vector, k),
            ).fetchall()
        return [
            Document(
                page_content=content,
                metadata={"source": source, "page": page, "score": float(score)},
            )
            for content, source, page, score in rows
        ]

    def list_documents(self) -> list[DocumentInfo]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, filename, chunks, created_at FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [DocumentInfo(str(r[0]), r[1], r[2], r[3]) for r in rows]

    def delete_document(self, document_id: str) -> bool:
        try:
            doc_uuid = uuid.UUID(document_id)
        except ValueError:
            return False
        with self.pool.connection() as conn:
            result = conn.execute("DELETE FROM documents WHERE id = %s", (doc_uuid,))
            return result.rowcount > 0

    def close(self) -> None:
        self.pool.close()


# ---------- In-memory ----------


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


@dataclass
class _Entry:
    document_id: str
    doc: Document
    vector: list[float]


@dataclass
class InMemoryVectorStore:
    embedder: Embedder
    _entries: list[_Entry] = field(default_factory=list)
    _documents: dict[str, DocumentInfo] = field(default_factory=dict)

    def add_document(self, filename: str, chunks: list[Document]) -> DocumentInfo:
        doc_id = str(uuid.uuid4())
        vectors = self.embedder.embed_documents([c.page_content for c in chunks])
        self._entries.extend(_Entry(doc_id, c, v) for c, v in zip(chunks, vectors, strict=True))
        info = DocumentInfo(doc_id, filename, len(chunks), datetime.now(UTC))
        self._documents[doc_id] = info
        return info

    def search(self, query: str, k: int) -> list[Document]:
        qv = self.embedder.embed_query(query)
        scored = sorted(self._entries, key=lambda e: _cosine(qv, e.vector), reverse=True)[:k]
        return [
            Document(
                page_content=e.doc.page_content,
                metadata={**e.doc.metadata, "score": _cosine(qv, e.vector)},
            )
            for e in scored
        ]

    def list_documents(self) -> list[DocumentInfo]:
        return sorted(self._documents.values(), key=lambda d: d.created_at, reverse=True)

    def delete_document(self, document_id: str) -> bool:
        if document_id not in self._documents:
            return False
        del self._documents[document_id]
        self._entries = [e for e in self._entries if e.document_id != document_id]
        return True

    def close(self) -> None:
        pass
