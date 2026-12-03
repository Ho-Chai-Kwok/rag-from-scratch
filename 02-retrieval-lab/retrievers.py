"""BM25, dense, hybrid (reciprocal rank fusion) and reranked retrieval."""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from chunking import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Chunk]: ...


class BM25Retriever:
    """Keyword search. Great at exact terms like '__annotations__' or 'pyi'."""

    def __init__(self, chunks: list[Chunk], with_header: bool = False) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.for_embedding(with_header)) for c in chunks])

    def search(self, query: str, k: int = 10) -> list[Chunk]:
        scores = self.bm25.get_scores(tokenize(query))
        return [self.chunks[i] for i in np.argsort(-scores)[:k]]


class DenseRetriever:
    """Embedding search. Good when the question uses different words from the document."""

    _model = None

    def __init__(self, chunks: list[Chunk], with_header: bool = False) -> None:
        from sentence_transformers import SentenceTransformer

        if DenseRetriever._model is None:
            DenseRetriever._model = SentenceTransformer(EMBED_MODEL)
        self.chunks = chunks
        texts = [c.for_embedding(with_header) for c in chunks]
        self.matrix = self._model.encode(texts, normalize_embeddings=True, batch_size=64)

    def search(self, query: str, k: int = 10) -> list[Chunk]:
        q = self._model.encode([query], normalize_embeddings=True)[0]
        scores = self.matrix @ q  # cosine similarity, since both sides are normalised
        return [self.chunks[i] for i in np.argsort(-scores)[:k]]


def reciprocal_rank_fusion(rankings: list[list[Chunk]], k: int = 60) -> list[Chunk]:
    """Combine ranked lists without having to calibrate their scores.

    Each chunk gets 1 / (k + rank) from every list it appears in. A chunk that
    is decent in both lists beats one that is top of one list and missing from the other.
    """
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
            by_id[chunk.id] = chunk
    return [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]


class HybridRetriever:
    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, pool: int = 30) -> None:
        self.bm25, self.dense, self.pool = bm25, dense, pool

    def search(self, query: str, k: int = 10) -> list[Chunk]:
        fused = reciprocal_rank_fusion([self.bm25.search(query, self.pool), self.dense.search(query, self.pool)])
        return fused[:k]


class RerankedRetriever:
    """Get a wide set of candidates cheaply, then score each (query, chunk) pair with a cross-encoder."""

    _model = None

    def __init__(self, first_stage: Retriever, candidates: int = 20) -> None:
        from sentence_transformers import CrossEncoder

        if RerankedRetriever._model is None:
            RerankedRetriever._model = CrossEncoder(RERANK_MODEL)
        self.first_stage, self.candidates = first_stage, candidates

    def search(self, query: str, k: int = 10) -> list[Chunk]:
        pool = self.first_stage.search(query, self.candidates)
        scores = self._model.predict([(query, c.text) for c in pool])
        return [pool[i] for i in np.argsort(-scores)[:k]]
