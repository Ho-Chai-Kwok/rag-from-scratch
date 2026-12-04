# PEP chatbot API: production-style RAG with evals

Level: advanced. This is the portfolio project for the RAG section.

A FastAPI service that answers questions about Python's PEPs with cited sources. It takes the best setup from the [retrieval lab](../02-retrieval-lab) (section chunks, hybrid search, cross-encoder reranker), stores everything in Postgres with pgvector, and comes with an evaluation suite that uses an LLM as a judge.

## Architecture

```
POST /ask
  -> answer cache (normalised question, TTL + LRU)
  -> embed question (MiniLM, in a worker thread)
  -> in parallel: pgvector cosine search  +  Postgres full-text search
  -> reciprocal rank fusion -> cross-encoder rerank -> top 5
  -> Claude, with numbered sources and strict "only from the sources" rules
  -> answer, citations, sources, latency and cost, logged as one JSON line
```

- **Postgres does both searches.** One table holds the text, a `vector(384)` column with an HNSW index, and a generated `tsvector` column with a GIN index. No second search service to run. Postgres full-text ranking isn't exactly BM25, but it is close enough for hybrid fusion.
- **Async all the way.** The database calls run concurrently with `asyncio.gather`, Claude is called with the async client, and the CPU-heavy embedding and reranking run in a thread so they don't block the event loop.
- **Production basics.** Pydantic validation on input, a 502 with a clean message if the model call fails, a JSON log line per request with stage timings and cost, a `/stats` endpoint with p50/p95 latency, cache hit rate, tokens and spend.
- **Refusal fallbacks** are turned on for the generation model, so a declined request is retried on a fallback model in the same call instead of failing.

## Evaluation

`eval/run_eval.py` runs the whole pipeline on the 30-question eval set and reports:

| metric | how it's measured |
|---|---|
| retrieval hit@5 | evidence sentence is in the sources the model saw (no LLM) |
| faithfulness | LLM judge: is every claim in the answer supported by the sources? |
| correctness | LLM judge: does the answer agree with my reference answer? |
| citation rate | share of answers with at least one valid `[n]` citation |
| out-of-scope abstention | 3 questions the PEPs can't answer; the bot should say so |
| cost per answer | from token usage |

The judge is `claude-haiku-5-5` with a JSON schema for its verdict and a reasoning field written before the verdict. Using a cheaper model to grade a stronger one is normal practice. A judge also needs checking: I read the judge's reasoning on every failure in `eval/results.md` rather than trusting the number blindly.

Faithfulness and correctness are kept separate on purpose. "Right answer, but from the model's memory" is a failure for a RAG system, because next time the memory might be wrong.

## Run it

```bash
export ANTHROPIC_API_KEY=...
docker compose up -d db
pip install -r requirements.txt
export DATABASE_URL=postgresql://rag:rag@localhost:5432/rag
python ingest.py
uvicorn app.main:app --reload

curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How should I compare a value to None?"}'

python -m eval.run_eval     # writes eval/results.md
pytest tests                # offline, no database or API key needed
```

Or run everything in containers with `docker compose up --build`, then `docker compose exec api python ingest.py`.

## Deploying

The API container reads `PORT` and `DATABASE_URL`, so it runs on Render, Railway, Fly.io or Cloud Run. For the database, any managed Postgres with the pgvector extension works (Neon and Supabase both support it). Run `python ingest.py` once against it.

## Status and limits

- The offline tests cover the API, caching, fusion, citation parsing and the eval script, using an in-memory store with the same interface as the Postgres one.
- The corpus is 8 documents. The design would hold for thousands, but the eval set would need to grow with it.
- The cache is per process. With several replicas it should move to Redis.
