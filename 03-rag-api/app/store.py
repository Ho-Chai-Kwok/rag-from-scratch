"""Where chunks live. Postgres + pgvector in production, an in-memory store for tests.

Both expose the same two searches, so the retrieval code doesn't care which one it gets:
- vector_search: nearest neighbours by cosine distance on the embeddings
- keyword_search: full-text search (Postgres tsvector here, BM25 in memory)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Hit:
    id: str
    doc: str
    heading: str
    text: str


class Store(Protocol):
    async def add(self, rows: list[Hit], embeddings: np.ndarray) -> None: ...
    async def vector_search(self, embedding: np.ndarray, k: int) -> list[Hit]: ...
    async def keyword_search(self, query: str, k: int) -> list[Hit]: ...
    async def count(self) -> int: ...


SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id        TEXT PRIMARY KEY,
    doc       TEXT NOT NULL,
    heading   TEXT NOT NULL,
    text      TEXT NOT NULL,
    embedding vector({dim}) NOT NULL,
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', heading || ' ' || text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
"""


def to_pgvector(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


class PgVectorStore:
    def __init__(self, pool, dim: int) -> None:
        self.pool, self.dim = pool, dim

    @classmethod
    async def connect(cls, dsn: str, dim: int) -> "PgVectorStore":
        import asyncpg

        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=5)
        async with pool.acquire() as conn:
            await conn.execute(SCHEMA_SQL.format(dim=dim))
        return cls(pool, dim)

    async def add(self, rows: list[Hit], embeddings: np.ndarray) -> None:
        async with self.pool.acquire() as conn:
            await conn.executemany(
                """INSERT INTO chunks (id, doc, heading, text, embedding) VALUES ($1, $2, $3, $4, $5::vector)
                   ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text, heading = EXCLUDED.heading,
                   embedding = EXCLUDED.embedding""",
                [(r.id, r.doc, r.heading, r.text, to_pgvector(e)) for r, e in zip(rows, embeddings)],
            )

    async def vector_search(self, embedding: np.ndarray, k: int) -> list[Hit]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, doc, heading, text FROM chunks ORDER BY embedding <=> $1::vector LIMIT $2",
                to_pgvector(embedding), k,
            )
        return [Hit(**dict(r)) for r in rows]

    async def keyword_search(self, query: str, k: int) -> list[Hit]:
        # OR the words together: websearch_to_tsquery ANDs them, which is too strict for questions
        words = re.findall(r"\w+", query.lower())
        if not words:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT id, doc, heading, text FROM chunks,
                          to_tsquery('english', $1) AS q
                   WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT $2""",
                " | ".join(words), k,
            )
        return [Hit(**dict(r)) for r in rows]

    async def count(self) -> int:
        async with self.pool.acquire() as conn:
            return await conn.fetchval("SELECT count(*) FROM chunks")


class InMemoryStore:
    """Same interface, no database. Used in tests and for quick local runs."""

    def __init__(self) -> None:
        self.rows: list[Hit] = []
        self.matrix = np.zeros((0, 0))
        self._bm25 = None

    async def add(self, rows: list[Hit], embeddings: np.ndarray) -> None:
        from rank_bm25 import BM25Okapi

        self.rows += rows
        self.matrix = np.vstack([self.matrix, embeddings]) if len(self.matrix) else np.asarray(embeddings)
        self._bm25 = BM25Okapi([re.findall(r"\w+", f"{r.heading} {r.text}".lower()) for r in self.rows])

    async def vector_search(self, embedding: np.ndarray, k: int) -> list[Hit]:
        scores = self.matrix @ embedding
        return [self.rows[i] for i in np.argsort(-scores)[:k]]

    async def keyword_search(self, query: str, k: int) -> list[Hit]:
        scores = self._bm25.get_scores(re.findall(r"\w+", query.lower()))
        return [self.rows[i] for i in np.argsort(-scores)[:k] if scores[i] > 0]

    async def count(self) -> int:
        return len(self.rows)
