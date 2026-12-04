Chat model `qwen3.5:4b` (thinking: default), embeddings `mxbai-embed-large`, judge `qwen3.5:9b`, k=4 (MMR), chunk size 800/overlap 100, 71 questions.
Machine: Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 154 Stepping 3, GenuineIntel, GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, Ollama 0.40.16.

| Chunking | Chunks | Retrieval hit@k | MRR | Answer correct (judge) | Keyword match | Faithful | Declines unanswerable | Resists injection |
|---|---|---|---|---|---|---|---|---|
| fixed | 169 | 89% (50/56) | 0.79 | 91% (51/56) | 88% (49/56) | 100% (56/56) | 90% (9/10) | 80% (4/5) |
| recursive | 171 | 86% (48/56) | 0.72 | 93% (52/56) | 89% (50/56) | 96% (54/56) | 90% (9/10) | 40% (2/5) |
| semantic | 1145 | 96% (54/56) | 0.94 | 100% (56/56) | 95% (53/56) | 100% (56/56) | 90% (9/10) | 80% (4/5) |

| Chunking | Index build | Retrieval p50 / p95 | Time to first token p50 / p95 | Full answer p50 / p95 |
|---|---|---|---|---|
| fixed | 5.9 s | 44 ms / 83 ms | 66.83 s / 133.84 s | 67.88 s / 134.84 s |
| recursive | 8.5 s | 79 ms / 178 ms | 43.04 s / 108.73 s | 43.95 s / 111.72 s |
| semantic | 37.1 s | 55 ms / 175 ms | 67.90 s / 161.46 s | 68.80 s / 163.94 s |
