"""FastAPI service: ask questions about the Python PEPs, get cited answers.

Run locally (needs Postgres with pgvector, see docker-compose.yml):
    uvicorn app.main:app --reload
"""
from __future__ import annotations

import json
import logging
import os
import statistics
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .cache import AnswerCache
from .pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("rag-api")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=5, ge=1, le=10)


class Source(BaseModel):
    n: int
    doc: str
    section: str
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    cited: list[int]
    cached: bool
    latency_ms: float
    cost_usd: float


class Stats:
    def __init__(self) -> None:
        self.latencies: list[float] = []
        self.cost = 0.0
        self.input_tokens = self.output_tokens = 0


async def build_default_pipeline() -> RAGPipeline:
    import anthropic

    from .pipeline import CrossEncoderReranker, SentenceTransformerEmbedder
    from .store import PgVectorStore

    if "DATABASE_URL" not in os.environ:
        raise RuntimeError("set DATABASE_URL, e.g. postgresql://rag:rag@localhost:5432/rag")
    embedder = SentenceTransformerEmbedder()
    store = await PgVectorStore.connect(os.environ["DATABASE_URL"], embedder.dim)
    reranker = CrossEncoderReranker() if os.getenv("RERANK", "1") == "1" else None
    return RAGPipeline(store, embedder, anthropic.AsyncAnthropic(), reranker)


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    state: dict = {"cache": AnswerCache(), "stats": Stats()}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["pipeline"] = pipeline or await build_default_pipeline()
        log.info(json.dumps({"event": "startup", "chunks": await state["pipeline"].store.count()}))
        yield

    app = FastAPI(title="PEP RAG API", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "chunks": await state["pipeline"].store.count()}

    @app.get("/stats")
    async def stats():
        s, c = state["stats"], state["cache"]
        lat = sorted(s.latencies)
        return {
            "requests": len(lat),
            "cache_hits": c.hits,
            "cache_misses": c.misses,
            "p50_ms": statistics.median(lat) if lat else None,
            "p95_ms": lat[int(0.95 * (len(lat) - 1))] if lat else None,
            "input_tokens": s.input_tokens,
            "output_tokens": s.output_tokens,
            "total_cost_usd": round(s.cost, 5),
        }

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest):
        start = time.perf_counter()
        key = f"{req.k}:{req.question}"
        result = state["cache"].get(key)
        cached = result is not None
        if not cached:
            try:
                result = await state["pipeline"].ask(req.question, req.k)
            except Exception as err:  # the SDK raises typed errors; the client only needs to know it failed
                log.exception("generation failed")
                raise HTTPException(status_code=502, detail="the language model call failed") from err
            state["cache"].set(key, result)
        latency = (time.perf_counter() - start) * 1000

        s = state["stats"]
        s.latencies.append(latency)
        if not cached:
            s.cost += result.cost
            s.input_tokens += result.input_tokens
            s.output_tokens += result.output_tokens
        log.info(json.dumps({
            "event": "ask", "question": req.question[:120], "cached": cached,
            "latency_ms": round(latency, 1), "cost_usd": 0 if cached else round(result.cost, 6),
            "timings_ms": {k: round(v, 1) for k, v in result.timings_ms.items()}, "cited": result.cited,
        }))
        return AskResponse(
            answer=result.answer,
            sources=[Source(n=n, doc=h.doc, section=h.heading, excerpt=h.text[:300])
                     for n, h in enumerate(result.sources, start=1)],
            cited=result.cited,
            cached=cached,
            latency_ms=round(latency, 1),
            cost_usd=0.0 if cached else round(result.cost, 6),
        )

    return app


app = create_app()
