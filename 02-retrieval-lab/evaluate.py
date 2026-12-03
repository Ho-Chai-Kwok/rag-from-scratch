"""Grid of chunking strategy x retriever, scored on the 30-question eval set.

A retrieved chunk counts as a hit if it comes from the right document AND
contains the evidence sentence for that question. Everything runs locally,
no API key needed.

Run: python evaluate.py   (writes results.md)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from chunking import DATA, STRATEGIES, Chunk, build_chunks
from retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever

HERE = Path(__file__).resolve().parent


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def is_hit(chunk: Chunk, item: dict) -> bool:
    return chunk.doc == item["doc"] and norm(item["evidence"]) in norm(chunk.text)


def score(retriever, items: list[dict], k: int = 10) -> dict[str, float]:
    hit1 = hit5 = rr = 0.0
    start = time.perf_counter()
    misses = []
    for item in items:
        results = retriever.search(item["question"], k)
        rank = next((i for i, c in enumerate(results, start=1) if is_hit(c, item)), None)
        hit1 += rank == 1
        hit5 += rank is not None and rank <= 5
        rr += 1 / rank if rank else 0
        if rank is None or rank > 5:
            misses.append(item["id"])
    n = len(items)
    return {"hit@1": hit1 / n, "hit@5": hit5 / n, "mrr@10": rr / n,
            "ms_per_query": (time.perf_counter() - start) / n * 1000, "misses": misses}


def load_eval(path: Path = DATA / "eval_set.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    items = load_eval()
    rows = []
    for strategy in STRATEGIES:
        for with_header in (False, True):
            chunks = build_chunks(strategy)
            bm25 = BM25Retriever(chunks, with_header)
            dense = DenseRetriever(chunks, with_header)
            hybrid = HybridRetriever(bm25, dense)
            retrievers = {"bm25": bm25, "dense": dense, "hybrid": hybrid, "hybrid+rerank": RerankedRetriever(hybrid)}
            for name, r in retrievers.items():
                m = score(r, items)
                label = f"{strategy}{' +header' if with_header else ''}"
                rows.append((label, len(chunks), name, m))
                print(f"{label:18s} {len(chunks):4d} chunks  {name:14s} hit@1 {m['hit@1']:.2f}  "
                      f"hit@5 {m['hit@5']:.2f}  mrr {m['mrr@10']:.3f}  {m['ms_per_query']:.0f}ms")

    lines = ["# Retrieval results", "", f"{len(items)} questions. A hit means the chunk is from the right PEP "
             "and contains the evidence text.", "",
             "| chunking | chunks | retriever | hit@1 | hit@5 | MRR@10 | ms/query |", "|---|---|---|---|---|---|---|"]
    for label, n, name, m in rows:
        lines.append(f"| {label} | {n} | {name} | {m['hit@1']:.2f} | {m['hit@5']:.2f} | {m['mrr@10']:.3f} "
                     f"| {m['ms_per_query']:.0f} |")
    best = max(rows, key=lambda r: (r[3]["mrr@10"], r[3]["hit@5"]))
    lines += ["", f"Best: {best[0]} with {best[2]}. Questions it still missed in the top 5: {best[3]['misses']}"]
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print(f"\nbest: {best[0]} / {best[2]}, misses {best[3]['misses']}")


if __name__ == "__main__":
    main()
