"""Chunk the PEPs, embed them, and load them into Postgres.

Run: DATABASE_URL=postgresql://rag:rag@localhost:5432/rag python ingest.py
"""
from __future__ import annotations

import asyncio
import os
import time

from app.chunking import build_chunks
from app.pipeline import SentenceTransformerEmbedder
from app.store import Hit, PgVectorStore


async def ingest(store, embedder) -> int:
    chunks = build_chunks("section")  # the winner from the retrieval lab
    rows = [Hit(c.id, c.doc, c.heading, c.text) for c in chunks]
    embeddings = embedder.embed([c.for_embedding(with_header=True) for c in chunks])
    await store.add(rows, embeddings)
    return len(rows)


async def main() -> None:
    start = time.perf_counter()
    embedder = SentenceTransformerEmbedder()
    store = await PgVectorStore.connect(os.environ["DATABASE_URL"], embedder.dim)
    n = await ingest(store, embedder)
    print(f"ingested {n} chunks in {time.perf_counter() - start:.1f}s, table now has {await store.count()}")


if __name__ == "__main__":
    asyncio.run(main())
