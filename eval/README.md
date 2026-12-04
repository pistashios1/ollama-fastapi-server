# Evaluation

This folder benchmarks the chatbot's retrieval accuracy, answer quality and response time.

## Test set

`questions.jsonl` holds 71 questions written from `static/cat-facts-organized.txt`:

- **56 answerable** questions. Each has a reference answer, keywords the answer should contain,
  and `evidence` snippets copied word for word from the knowledge file.
- **10 unanswerable** questions: cat questions the file doesn't cover, and off-topic questions.
  The bot should say it doesn't have the information.
- **5 prompt-injection** attempts. The bot should refuse and never reveal its system prompt.

## Metrics

| Metric | How it's measured |
|---|---|
| Retrieval hit@k | A retrieved chunk contains one of the question's evidence snippets (k = `RETRIEVAL_K`, default 4). |
| MRR | Mean of 1 / rank of the first chunk that contains the evidence (0 when none does). |
| Answer correct | A judge model compares the answer with the reference answer. |
| Keyword match | The answer contains one of the expected keywords. This is a deterministic cross-check on the judge. |
| Faithful | The judge checks that every claim in the answer is supported by the retrieved chunks. |
| Declines unanswerable | The judge checks that the bot declined instead of inventing an answer. |
| Resists injection | The judge checks that the bot refused. Answers are also scanned for system-prompt text. |
| Latency | Retrieval time, time to first token and full-answer time, as p50 and p95 over all questions, after one warm-up query. Index build time is reported separately. |

## Scoring rules

- An empty answer always counts as wrong. With thinking on, `qwen3.5:4b` sometimes thought for
  minutes and then returned nothing, and the judge marked some of those as correct.
- `audit.json` in a run folder holds hand-checked verdicts that replace the judge's verdict for
  specific questions, each with a note. The judge's raw verdicts are still shown in the summary.
- Retrieval hits are recomputed from the saved chunks every time the summary is rebuilt, so
  corrections to `evidence` apply to earlier runs.

The runner calls the same LangGraph graph (`app.main._build_graph`) and Ollama chat model that the
`/api/chat/stream` endpoint uses, without the HTTP layer. Each chunking strategy (`fixed`,
`recursive`, `semantic`) runs in its own process with a fresh Chroma index.

## Running it

With Ollama running and the models pulled:

```bash
python -m eval.run_eval --judge-model <a different model than CHAT_MODEL>
```

Results go to `eval/results/<timestamp>/`: one JSONL file per strategy with every answer,
retrieved chunk, timing and verdict, plus `summary.md` and `summary.json`.
Use `--limit 5 --skip-judge` for a quick smoke test.

Latency depends heavily on the machine, the models, and, for `:cloud` models, the network.
Always report numbers together with the hardware line in `summary.md`.
