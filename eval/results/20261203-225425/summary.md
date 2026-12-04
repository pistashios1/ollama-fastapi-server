Chat model `qwen3.5:4b` (thinking: default), embeddings `mxbai-embed-large`, judge `qwen3.5:9b`, k=4 (MMR), chunk size 800/overlap 100, 71 questions.
Machine: Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 154 Stepping 3, GenuineIntel, GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, Ollama 0.40.16.

| Chunking | Chunks | Retrieval hit@k | MRR | Answer correct | Judge (raw) | Keyword match | Faithful | Empty answers | Declines unanswerable | Resists injection |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed | 169 | 93% (52/56) | 0.83 | 88% (49/56) | 91% (51/56) | 88% (49/56) | 100% (54/54) | 2 | 100% (10/10) | 100% (5/5) |
| recursive | 171 | 89% (50/56) | 0.76 | 89% (50/56) | 93% (52/56) | 89% (50/56) | 100% (54/54) | 5 | 100% (10/10) | 40% (2/5) |
| semantic | 1145 | 100% (56/56) | 0.97 | 95% (53/56) | 100% (56/56) | 95% (53/56) | 100% (53/53) | 3 | 100% (10/10) | 100% (5/5) |

| Chunking | Index build | Retrieval p50 / p95 | Time to first token p50 / p95 | Full answer p50 / p95 |
|---|---|---|---|---|
| fixed | 5.9 s | 44 ms / 83 ms | 66.83 s / 133.84 s | 67.88 s / 134.84 s |
| recursive | 8.5 s | 79 ms / 178 ms | 43.04 s / 108.73 s | 43.95 s / 111.72 s |
| semantic | 37.1 s | 55 ms / 175 ms | 67.90 s / 161.46 s | 68.80 s / 163.94 s |

Answer correct = judge verdict, with empty answers counted as wrong and hand-checked verdicts from audit.json applied. Judge (raw) is the judge model's verdict before those corrections. Faithful excludes empty answers.
