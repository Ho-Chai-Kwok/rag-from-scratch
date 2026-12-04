# RAG from scratch

Retrieval-augmented generation, built up in three steps. They get harder as they go, and the last one is a deployable API with an eval suite.

| # | project | level | what it covers |
|---|---|---|---|
| 01 | [Basic RAG](01-basic-rag) | beginner | chunking, embeddings, Chroma, grounded answers with citations |
| 02 | [Retrieval lab](02-retrieval-lab) | intermediate | chunking strategies, BM25, dense, hybrid search with RRF, cross-encoder reranking, retrieval metrics |
| 03 | [PEP chatbot API](03-rag-api) | advanced | pgvector, Postgres full-text, async FastAPI, caching, logging, cost tracking, LLM-as-judge evals, Docker |

## The data

`data/` holds 8 Python Enhancement Proposals, downloaded from the official python/peps repository. PEPs are placed in the public domain. `data/eval_set.jsonl` is my 30-question eval set, with the source PEP, an exact evidence phrase and a reference answer for each question.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Project 02 runs fully offline. Projects 01 and 03 need `ANTHROPIC_API_KEY` to generate answers, but their tests don't.

## The short version of what I learned

1. Measure retrieval on its own first. My best setup went from 77% to 97% hit@5 without touching the prompt or the model.
2. Chunk along the document's own structure. It helped every retriever.
3. Don't assume embeddings beat keywords. On technical docs, BM25 won. A reranker on top of both was the biggest single improvement.
4. Grade faithfulness and correctness separately, and read the judge's reasoning, not just its score.

Part of my [AI engineering roadmap](https://github.com/Ho-Chai-Kwok/ai-engineering-roadmap).
