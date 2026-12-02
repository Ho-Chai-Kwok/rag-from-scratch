"""The simplest RAG pipeline I could write that still does it properly.

ingest: split documents into chunks, embed them, store them in Chroma
ask:    embed the question, pull the closest chunks, and have Claude answer
        from those chunks only, citing which ones it used

Run:
    python rag.py ingest
    python rag.py ask "How many spaces should I indent with?"
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DATA = Path(__file__).resolve().parent.parent / "data"
DB_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION = "peps"
MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

SYSTEM = (
    "You answer questions about Python using only the numbered sources provided. "
    "Cite the sources you used like [1] or [2][3] right after the claim they support. "
    "If the sources don't contain the answer, say you couldn't find it in the documents. "
    "Don't use outside knowledge. Keep answers short."
)


def chunk(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Fixed-size chunks with overlap, cut at whitespace so words aren't split."""
    pieces, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            space = text.rfind(" ", start + size - 100, end)
            end = space if space > start else end
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [p for p in pieces if p]


def get_collection(client=None):
    client = client or chromadb.PersistentClient(path=str(DB_PATH))
    embed = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return client.get_or_create_collection(COLLECTION, embedding_function=embed, metadata={"hnsw:space": "cosine"})


def ingest(collection, folder: Path = DATA) -> int:
    ids, docs, metas = [], [], []
    for path in sorted(folder.glob("pep-*.rst")):
        text = path.read_text(encoding="utf-8")
        title = re.search(r"^Title:\s*(.+)$", text, re.MULTILINE)
        for i, piece in enumerate(chunk(text)):
            ids.append(f"{path.stem}#{i}")
            docs.append(piece)
            metas.append({"doc": path.stem, "title": title.group(1) if title else path.stem})
    # upsert so re-running ingest doesn't duplicate anything
    for start in range(0, len(ids), 256):
        collection.upsert(ids=ids[start:start + 256], documents=docs[start:start + 256],
                          metadatas=metas[start:start + 256])
    return len(ids)


def retrieve(collection, question: str, k: int = 4) -> list[dict]:
    res = collection.query(query_texts=[question], n_results=k)
    return [{"id": i, "text": d, "doc": m["doc"], "title": m["title"], "distance": dist}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]


def build_prompt(question: str, sources: list[dict]) -> str:
    blocks = "\n\n".join(
        f'<source n="{n}" doc="{s["doc"]}" title="{s["title"]}">\n{s["text"]}\n</source>'
        for n, s in enumerate(sources, start=1)
    )
    return f"{blocks}\n\nQuestion: {question}"


def answer(question: str, sources: list[dict], client=None) -> str:
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(question, sources)}],
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        return "The model declined to answer this one."
    return "".join(b.text for b in resp.content if b.type == "text")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=4)
    args = ap.parse_args()

    collection = get_collection()
    if args.cmd == "ingest":
        print(f"stored {ingest(collection)} chunks in {DB_PATH}")
        return
    sources = retrieve(collection, args.question, args.k)
    print(answer(args.question, sources))
    print("\nsources:")
    for n, s in enumerate(sources, start=1):
        print(f"  [{n}] {s['doc']} ({s['title']}), distance {s['distance']:.3f}")


if __name__ == "__main__":
    main()
