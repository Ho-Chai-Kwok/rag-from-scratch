# Retrieval lab: chunking, hybrid search and reranking

Level: intermediate

In RAG, if retrieval misses, the answer is wrong no matter how good the model is. So this project ignores generation entirely and measures retrieval on its own. It runs fully offline, no API key, in under a minute.

## The eval set

`data/eval_set.jsonl` has 30 questions I wrote about the 8 PEPs. Each one has the PEP it should come from and an **evidence string**: a short exact phrase from the document that answers it ("4 spaces per indentation level", "Errors should never pass silently"). A retrieved chunk is a hit only if it comes from the right PEP and contains that phrase. A test checks every evidence string actually exists in the corpus, which caught one mistake in my first draft.

Metrics: hit@1 (right chunk first), hit@5 (right chunk in the top 5, which is what the model actually sees), and MRR@10.

## What I compared

**Chunking**

- `fixed_400` and `fixed_800`: fixed character windows with overlap
- `section`: split on the RST headings so each chunk is one section, with long sections split further
- `+header`: prepend the PEP name and section title to each chunk before indexing (a cheap version of "contextual retrieval")

**Retrievers**

- `bm25`: keyword search with `rank_bm25`
- `dense`: `all-MiniLM-L6-v2` embeddings, cosine similarity
- `hybrid`: BM25 and dense combined with reciprocal rank fusion
- `hybrid+rerank`: the top 20 hybrid results re-scored by a cross-encoder (`ms-marco-MiniLM-L-6-v2`)

## Results

| chunking | chunks | retriever | hit@1 | hit@5 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| fixed_400 | 824 | dense | 0.43 | 0.70 | 0.537 | 38 |
| fixed_800 | 402 | dense | 0.53 | 0.77 | 0.655 | 5 |
| fixed_800 | 402 | bm25 | 0.60 | 0.80 | 0.687 | 0 |
| fixed_800 | 402 | hybrid | 0.63 | 0.80 | 0.724 | 6 |
| fixed_800 | 402 | hybrid+rerank | 0.73 | 0.90 | 0.804 | 86 |
| section | 309 | bm25 | 0.67 | 0.90 | 0.767 | 0 |
| section | 309 | dense | 0.57 | 0.80 | 0.654 | 5 |
| section | 309 | hybrid | 0.60 | 0.90 | 0.749 | 5 |
| section | 309 | hybrid+rerank | **0.83** | **0.97** | **0.889** | 137 |
| section +header | 309 | bm25 | 0.77 | 0.93 | 0.824 | 0 |
| section +header | 309 | hybrid+rerank | **0.83** | **0.97** | **0.889** | 138 |

The full grid of 24 runs is in [results.md](results.md). The first dense query includes model warm-up, which is why one row says 38ms.

## What I learned

1. **Chunking mattered as much as the retriever.** Moving from fixed windows to sections lifted every retriever. Fixed windows cut sentences and separate rules from their headings.
2. **BM25 beat dense embeddings here, every time.** I didn't expect that. The questions are full of exact technical terms (`__annotations__`, `.pyi`, `# type: ignore`) and the RST markup confuses a small general-purpose embedding model. On messier, more conversational questions I'd expect dense to do better, which is the whole argument for hybrid.
3. **Hybrid isn't automatically better than its best half.** With a weak dense retriever, fusion sometimes dragged BM25 down. RRF assumes both lists are worth listening to.
4. **The reranker was the biggest single win**, taking hit@1 from 0.60 to 0.83 on section chunks. It costs around 130ms a query on a laptop CPU, which is fine for a chatbot.
5. **Headers helped BM25 a lot** (hit@1 0.67 to 0.77) and did little for the reranked setup, which already reads the full chunk.

The one question the best setup still misses (q22, whether type hints are checked at runtime) is phrased very differently from the sentence that answers it. That's the kind of case to add more of to an eval set.

## Run it

```bash
pip install -r ../requirements.txt
python evaluate.py   # downloads two small models from Hugging Face on first run
pytest
```
