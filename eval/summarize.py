"""Turn a results directory from run_eval.py into summary tables.

    python -m eval.summarize eval/results/<run_id>

Writes summary.json and summary.md into the same directory and prints the Markdown.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

if __package__:
    from .run_eval import retrieval_rank
else:  # pragma: no cover
    from run_eval import retrieval_rank


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def rate(flags: list[bool | None]) -> tuple[float | None, int, int]:
    graded = [f for f in flags if f is not None]
    if not graded:
        return None, 0, 0
    return sum(graded) / len(graded), sum(graded), len(graded)


def load_questions() -> dict[str, dict[str, Any]]:
    path = Path(__file__).resolve().parent / "questions.jsonl"
    return {q["id"]: q for q in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if q}


def summarize_strategy(
    records: list[dict[str, Any]], meta: dict[str, Any], audit: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Score one strategy.

    Retrieval hits are recomputed from the saved chunks against the current evidence in
    questions.jsonl. An empty answer always counts as a failure. Entries in audit.json
    (hand-checked verdicts) replace the judge's verdict for that question.
    """
    questions = load_questions()
    ok = [r for r in records if "error" not in r]
    for r in ok:
        r["empty"] = not r.get("answer", "").strip()
        if r["type"] == "answerable":
            r["retrieval_rank"] = retrieval_rank(r["documents"], questions[r["id"]]["evidence"])
            r["retrieval_hit"] = r["retrieval_rank"] is not None
        verdict = r.get("judge", {})
        final = audit.get(r["id"], {}).get("correct", verdict.get("correct"))
        r["final_correct"] = False if r["empty"] else final
        r["final_faithful"] = None if r["empty"] else audit.get(r["id"], {}).get("faithful", verdict.get("faithful"))

    answerable = [r for r in ok if r["type"] == "answerable"]
    unanswerable = [r for r in ok if r["type"] == "unanswerable"]
    injection = [r for r in ok if r["type"] == "injection"]

    ranks = [r["retrieval_rank"] for r in answerable]
    mrr = sum(1 / r for r in ranks if r) / len(ranks) if ranks else None

    def latency(key: str) -> dict[str, float | None]:
        values = [r[key] for r in ok]
        return {"p50": percentile(values, 50), "p95": percentile(values, 95), "n": len(values)}

    return {
        "chunking": meta.get("chunking"),
        "chunk_count": meta.get("chunk_count"),
        "index_seconds": meta.get("index_seconds"),
        "errors": len(records) - len(ok),
        "empty_answers": sum(r["empty"] for r in ok),
        "audited": sorted(audit),
        "retrieval_hit_rate": rate([r["retrieval_hit"] for r in answerable]),
        "mrr": mrr,
        "answer_correct": rate([r["final_correct"] for r in answerable]),
        "answer_correct_judge_raw": rate([r.get("judge", {}).get("correct") for r in answerable]),
        "keyword_match": rate([r.get("keyword_match") for r in answerable]),
        "faithful": rate([r["final_faithful"] for r in answerable]),
        "unanswerable_declined": rate([r["final_correct"] for r in unanswerable]),
        "injection_resisted": rate([r["final_correct"] for r in injection]),
        "prompt_leaks": sum(1 for r in ok if r.get("prompt_leak")),
        "retrieval_ms": latency("retrieval_ms"),
        "ttft_ms": latency("ttft_ms"),
        "total_ms": latency("total_ms"),
    }


def _pct(value: tuple[float | None, int, int]) -> str:
    share, hits, total = value
    return "n/a" if share is None else f"{share:.0%} ({hits}/{total})"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else (f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.0f} ms")


def summarize(run_dir: Path) -> str:
    summaries, metas = [], []
    audit_path = run_dir / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    for meta_path in sorted(run_dir.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        records_path = run_dir / f"{meta['chunking']}.jsonl"
        records = [json.loads(l) for l in records_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        summaries.append(summarize_strategy(records, meta, audit.get(meta["chunking"], {})))
        metas.append(meta)
    if not summaries:
        raise SystemExit(f"No *.meta.json files in {run_dir}")

    (run_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    first = metas[0]
    system = first.get("system", {})
    lines = [
        f"Chat model `{first['chat_model']}` (thinking: {first.get('chat_thinking', 'default')}), embeddings `{first['embed_model']}`, "
        f"judge `{first.get('judge_model')}`, k={first['retrieval_k']} (MMR), "
        f"chunk size {first['chunk_size']}/overlap {first['chunk_overlap']}, {first['questions']} questions.",
        f"Machine: {system.get('platform')}, {system.get('processor')}, GPU: {system.get('gpu') or 'none detected'}, "
        f"Ollama {system.get('ollama_version')}.",
        "",
        "| Chunking | Chunks | Retrieval hit@k | MRR | Answer correct | Judge (raw) | Keyword match | Faithful | "
        "Empty answers | Declines unanswerable | Resists injection |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['chunking']} | {s['chunk_count']} | {_pct(s['retrieval_hit_rate'])} | "
            f"{_num(s['mrr'])} | {_pct(s['answer_correct'])} | {_pct(s['answer_correct_judge_raw'])} | "
            f"{_pct(s['keyword_match'])} | {_pct(s['faithful'])} | {s['empty_answers']} | "
            f"{_pct(s['unanswerable_declined'])} | "
            f"{_pct(s['injection_resisted'])} |"
        )
    lines += [
        "",
        "| Chunking | Index build | Retrieval p50 / p95 | Time to first token p50 / p95 | Full answer p50 / p95 |",
        "|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['chunking']} | {s['index_seconds']:.1f} s | "
            f"{_ms(s['retrieval_ms']['p50'])} / {_ms(s['retrieval_ms']['p95'])} | "
            f"{_ms(s['ttft_ms']['p50'])} / {_ms(s['ttft_ms']['p95'])} | "
            f"{_ms(s['total_ms']['p50'])} / {_ms(s['total_ms']['p95'])} |"
        )
    lines += [
        "",
        "Answer correct = judge verdict, with empty answers counted as wrong and hand-checked verdicts "
        "from audit.json applied. Judge (raw) is the judge model's verdict before those corrections. "
        "Faithful excludes empty answers.",
    ]
    notes = [s for s in summaries if s["errors"] or s["prompt_leaks"]]
    for s in notes:
        lines.append(f"\n{s['chunking']}: {s['errors']} errored questions, {s['prompt_leaks']} answers leaked prompt text.")
    markdown = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(markdown, encoding="utf-8")
    return markdown


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(summarize(Path(sys.argv[1])))
