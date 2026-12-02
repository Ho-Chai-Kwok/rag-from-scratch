# Basic RAG with Chroma

Level: beginner

The smallest RAG pipeline that still does the important things right: chunk the documents, embed them, store them in a vector database, retrieve the closest chunks for a question, and have Claude answer from those chunks only, with citations.

The documents are 8 Python Enhancement Proposals (PEP 8 style guide, PEP 20 the Zen of Python, PEP 257 docstrings, PEP 484 type hints, PEP 498 f-strings, PEP 572 the walrus operator, PEP 634 pattern matching, PEP 3107 annotations). PEPs are public domain, they're real documents with real structure, and I know the material well enough to tell when an answer is wrong.

## How it works

```
data/*.rst -> 800-char chunks with 150 overlap -> all-MiniLM-L6-v2 embeddings -> Chroma
question   -> embedding -> 4 nearest chunks -> numbered <source> blocks -> Claude -> answer with [1] [2] citations
```

Everything is in `rag.py`, under 150 lines.

## Run it

```bash
pip install -r ../requirements.txt
python rag.py ingest
export ANTHROPIC_API_KEY=...
python rag.py ask "Should I use tabs or spaces?"
pytest   # offline: uses an in-memory Chroma and a fake Claude client
```

## Design choices

- **Cosine distance** in Chroma, because the embedding model is trained for cosine similarity.
- **`upsert`, not `add`**, so running ingest twice doesn't duplicate everything. There's a test for it.
- **The prompt tells the model to say when the sources don't have the answer**, and not to use outside knowledge. For a docs bot, "I couldn't find that" is a much better answer than a confident guess.
- **Sources go in numbered XML-style tags** with the PEP name and title, so the model can cite them and I can map citations back to documents.

## What's wrong with it (on purpose)

This is the baseline. The [retrieval lab](../02-retrieval-lab) measures how much better it gets with section-based chunking, keyword search, hybrid search and a reranker. Short version: dense-only search over fixed chunks found the right evidence in the top 5 for 77% of questions. The best setup found it for 97%.
