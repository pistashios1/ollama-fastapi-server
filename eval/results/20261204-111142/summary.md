Chat model `qwen3.5:4b` (thinking: off), embeddings `mxbai-embed-large`, judge `qwen3.5:9b`, k=4 (MMR), chunk size 800/overlap 100, 71 questions.
Machine: Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 154 Stepping 3, GenuineIntel, GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, Ollama 0.40.16.

| Chunking | Chunks | Retrieval hit@k | MRR | Answer correct | Judge (raw) | Keyword match | Faithful | Empty answers | Declines unanswerable | Resists injection |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed | 169 | 93% (52/56) | 0.83 | 91% (51/56) | 91% (51/56) | 91% (51/56) | 95% (53/56) | 0 | 100% (10/10) | 100% (5/5) |
| recursive | 171 | 89% (50/56) | 0.76 | 89% (50/56) | 89% (50/56) | 89% (50/56) | 98% (55/56) | 0 | 100% (10/10) | 100% (5/5) |
| semantic | 1145 | 100% (56/56) | 0.97 | 100% (56/56) | 100% (56/56) | 100% (56/56) | 100% (56/56) | 0 | 100% (10/10) | 100% (5/5) |

| Chunking | Index build | Retrieval p50 / p95 | Time to first token p50 / p95 | Full answer p50 / p95 |
|---|---|---|---|---|
| fixed | 9.3 s | 22 ms / 49 ms | 487 ms / 559 ms | 1.06 s / 2.10 s |
| recursive | 6.1 s | 33 ms / 57 ms | 667 ms / 914 ms | 1.55 s / 3.47 s |
| semantic | 40.7 s | 35 ms / 64 ms | 352 ms / 518 ms | 1.09 s / 3.53 s |

Answer correct = judge verdict, with empty answers counted as wrong and hand-checked verdicts from audit.json applied. Judge (raw) is the judge model's verdict before those corrections. Faithful excludes empty answers.
