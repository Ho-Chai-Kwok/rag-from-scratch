"""Offline tests: in-memory store, a toy embedder, and a fake async Claude client."""
from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.cache import AnswerCache  # noqa: E402
from app.chunking import build_chunks  # noqa: E402
from app.main import create_app  # noqa: E402
from app.pipeline import RAGPipeline, rrf  # noqa: E402
from app.store import Hit, InMemoryStore  # noqa: E402
from eval.run_eval import evaluate  # noqa: E402


class HashEmbedder:
    """Bag of hashed words. Not smart, but deterministic and good enough for tests."""

    dim = 256

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-9, None)


class FakeAsyncClaude:
    def __init__(self, text="Use 4 spaces per indentation level [1].", judge=None):
        self.calls = []
        self.text, self.judge = text, judge

        async def create(**kw):
            self.calls.append(kw)
            body = self.judge if "format" in kw.get("output_config", {}) else self.text
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=body)],
                                   usage=SimpleNamespace(input_tokens=1000, output_tokens=50))

        self.messages = SimpleNamespace(create=create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


@pytest.fixture(scope="module")
def pipeline():
    store, embedder = InMemoryStore(), HashEmbedder()
    chunks = build_chunks("section")
    asyncio.run(store.add([Hit(c.id, c.doc, c.heading, c.text) for c in chunks],
                          embedder.embed([c.text for c in chunks])))
    return RAGPipeline(store, embedder, FakeAsyncClaude())


def test_rrf_merges_lists():
    a, b, c = (Hit(i, "d", "h", "t") for i in "abc")
    assert [h.id for h in rrf([[a, b], [c, b]])][0] == "b"


def test_cache_normalises_and_expires():
    cache = AnswerCache(ttl_seconds=60)
    cache.set("How do I indent?", "x")
    assert cache.get("how do i indent") == "x"
    expired = AnswerCache(ttl_seconds=-1)
    expired.set("q", "x")
    assert expired.get("q") is None


def test_pipeline_retrieves_relevant_chunk(pipeline):
    hits = asyncio.run(pipeline.retrieve("How many spaces per indentation level?", k=5))
    assert any(h.doc == "pep-0008" for h in hits)


def test_ask_endpoint_and_cache(pipeline):
    with TestClient(create_app(pipeline)) as client:
        first = client.post("/ask", json={"question": "How many spaces should I indent with?"})
        assert first.status_code == 200
        body = first.json()
        assert body["cited"] == [1] and not body["cached"] and body["cost_usd"] > 0
        second = client.post("/ask", json={"question": "how many spaces should i indent with"}).json()
        assert second["cached"] and second["cost_usd"] == 0
        stats = client.get("/stats").json()
        assert stats["cache_hits"] == 1 and stats["requests"] == 2
        assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_generation_uses_fallbacks(pipeline):
    asyncio.run(pipeline.ask("What are stub files?"))
    assert pipeline.llm.calls[-1]["fallbacks"] == "default"


def test_eval_harness(pipeline):
    judge = FakeAsyncClaude(judge='{"reasoning": "supported", "faithful": true, "correct": true}')
    items = [{"id": 1, "question": "How many spaces per indentation level?", "doc": "pep-0008",
              "evidence": "4 spaces per indentation level", "answer": "4 spaces"}]
    summary = asyncio.run(evaluate(pipeline, judge, items))
    assert summary["faithfulness"] == 1.0 and summary["answers_with_citations"] == 1.0
    assert "format" in judge.calls[0]["output_config"]
