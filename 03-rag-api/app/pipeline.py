"""Retrieval and generation: hybrid search, reranking, and a cited answer from Claude."""
from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .store import Hit, Store

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}

SYSTEM = (
    "You answer questions about Python using only the numbered sources provided.\n"
    "- Cite sources inline like [1] or [2][3], right after the claim they support.\n"
    "- If the sources don't contain the answer, reply exactly: I couldn't find that in the documents.\n"
    "- Don't add facts from outside the sources, even if you know them.\n"
    "- Two or three sentences is usually enough."
)
NOT_FOUND = "I couldn't find that in the documents."


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=64)


class CrossEncoderReranker:
    def __init__(self, name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name)

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.text) for h in hits])
        return [hits[i] for i in np.argsort(-scores)[:k]]


def rrf(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    scores: dict[str, float] = {}
    by_id: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1 / (k + rank)
            by_id[hit.id] = hit
    return [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]


@dataclass
class Answer:
    answer: str
    sources: list[Hit]
    cited: list[int]
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    timings_ms: dict[str, float] = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, store: Store, embedder: Embedder, llm: Any, reranker: Any = None,
                 model: str = MODEL, pool: int = 30, candidates: int = 20) -> None:
        self.store, self.embedder, self.llm, self.reranker = store, embedder, llm, reranker
        self.model, self.pool, self.candidates = model, pool, candidates

    async def retrieve(self, question: str, k: int = 5) -> list[Hit]:
        # embedding and reranking are CPU-bound, so run them off the event loop
        q = (await asyncio.to_thread(self.embedder.embed, [question]))[0]
        dense, keyword = await asyncio.gather(
            self.store.vector_search(q, self.pool), self.store.keyword_search(question, self.pool)
        )
        fused = rrf([keyword, dense])
        if self.reranker is None:
            return fused[:k]
        return await asyncio.to_thread(self.reranker.rerank, question, fused[: self.candidates], k)

    def build_prompt(self, question: str, hits: list[Hit]) -> str:
        sources = "\n\n".join(
            f'<source n="{n}" doc="{h.doc}" section="{h.heading}">\n{h.text}\n</source>'
            for n, h in enumerate(hits, start=1)
        )
        return f"{sources}\n\nQuestion: {question}"

    async def generate(self, question: str, hits: list[Hit]) -> tuple[str, int, int]:
        kwargs: dict[str, Any] = dict(
            model=self.model, max_tokens=2048, system=SYSTEM,
            messages=[{"role": "user", "content": self.build_prompt(question, hits)}],
            output_config={"effort": "low"},
        )
        if self.model in FALLBACK_MODELS:
            resp = await self.llm.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = await self.llm.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            text = "The model declined to answer this question."
        else:
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return text, resp.usage.input_tokens, resp.usage.output_tokens

    async def ask(self, question: str, k: int = 5) -> Answer:
        t0 = time.perf_counter()
        hits = await self.retrieve(question, k)
        t1 = time.perf_counter()
        text, inp, out = await self.generate(question, hits)
        t2 = time.perf_counter()
        p_in, p_out = PRICES.get(self.model, (0.0, 0.0))
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(hits)})
        return Answer(text, hits, cited, inp, out, (inp * p_in + out * p_out) / 1e6,
                      {"retrieve": (t1 - t0) * 1000, "generate": (t2 - t1) * 1000})
