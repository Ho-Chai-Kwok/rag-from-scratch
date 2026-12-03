# Retrieval results

30 questions. A hit means the chunk is from the right PEP and contains the evidence text.

| chunking | chunks | retriever | hit@1 | hit@5 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| fixed_400 | 824 | bm25 | 0.57 | 0.77 | 0.672 | 1 |
| fixed_400 | 824 | dense | 0.43 | 0.70 | 0.537 | 38 |
| fixed_400 | 824 | hybrid | 0.60 | 0.77 | 0.667 | 6 |
| fixed_400 | 824 | hybrid+rerank | 0.63 | 0.83 | 0.728 | 60 |
| fixed_400 +header | 824 | bm25 | 0.53 | 0.83 | 0.674 | 1 |
| fixed_400 +header | 824 | dense | 0.40 | 0.77 | 0.563 | 6 |
| fixed_400 +header | 824 | hybrid | 0.63 | 0.80 | 0.706 | 6 |
| fixed_400 +header | 824 | hybrid+rerank | 0.63 | 0.83 | 0.728 | 48 |
| fixed_800 | 402 | bm25 | 0.60 | 0.80 | 0.687 | 0 |
| fixed_800 | 402 | dense | 0.53 | 0.77 | 0.655 | 5 |
| fixed_800 | 402 | hybrid | 0.63 | 0.80 | 0.724 | 6 |
| fixed_800 | 402 | hybrid+rerank | 0.73 | 0.90 | 0.804 | 86 |
| fixed_800 +header | 402 | bm25 | 0.60 | 0.83 | 0.704 | 0 |
| fixed_800 +header | 402 | dense | 0.43 | 0.80 | 0.602 | 5 |
| fixed_800 +header | 402 | hybrid | 0.60 | 0.80 | 0.715 | 6 |
| fixed_800 +header | 402 | hybrid+rerank | 0.73 | 0.90 | 0.807 | 85 |
| section | 309 | bm25 | 0.67 | 0.90 | 0.767 | 0 |
| section | 309 | dense | 0.57 | 0.80 | 0.654 | 5 |
| section | 309 | hybrid | 0.60 | 0.90 | 0.749 | 5 |
| section | 309 | hybrid+rerank | 0.83 | 0.97 | 0.889 | 137 |
| section +header | 309 | bm25 | 0.77 | 0.93 | 0.824 | 0 |
| section +header | 309 | dense | 0.53 | 0.83 | 0.655 | 5 |
| section +header | 309 | hybrid | 0.67 | 0.90 | 0.792 | 5 |
| section +header | 309 | hybrid+rerank | 0.83 | 0.97 | 0.889 | 138 |

Best: section with hybrid+rerank. Questions it still missed in the top 5: [22]
