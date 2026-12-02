from types import SimpleNamespace

import chromadb
import pytest

from rag import answer, build_prompt, chunk, get_collection, ingest, retrieve


@pytest.fixture(scope="module")
def collection():
    col = get_collection(chromadb.EphemeralClient())
    ingest(col)
    return col


def test_chunks_respect_size():
    pieces = chunk("word " * 1000, size=200, overlap=40)
    assert all(len(p) <= 200 for p in pieces)
    assert len(pieces) > 20


def test_ingest_is_idempotent(collection):
    before = collection.count()
    ingest(collection)
    assert collection.count() == before


def test_retrieval_finds_the_right_pep(collection):
    hits = retrieve(collection, "How many spaces per indentation level?", k=4)
    assert any(h["doc"] == "pep-0008" for h in hits)


def test_prompt_numbers_sources():
    prompt = build_prompt("q?", [{"text": "a", "doc": "pep-0008", "title": "Style"}, {"text": "b", "doc": "x", "title": "y"}])
    assert '<source n="1"' in prompt and '<source n="2"' in prompt and prompt.endswith("Question: q?")


def test_answer_uses_fallbacks_and_reads_text():
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="Use 4 spaces [1].")])

    fake = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    assert answer("q", [{"text": "t", "doc": "d", "title": "t"}], client=fake) == "Use 4 spaces [1]."
    assert calls[0]["fallbacks"] == "default"
