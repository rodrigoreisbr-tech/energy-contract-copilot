"""Evaluation harness.

Measures, for every question in evals/questions.jsonl:
- retrieval recall@k: did any retrieved passage come from the page that holds the answer?
  Reported for BM25 only, dense only and the hybrid used in production.
- answer correctness: an LLM judge (a stronger model than the one answering) compares the
  answer with a reference answer; plus a deterministic check that key facts are present.
- groundedness: the judge checks that every claim is supported by the cited passages.
- abstention: unanswerable and out-of-scope questions must get "not covered", and answerable
  ones must not.
- latency (p50, p95) and cost per question.

Results go to evals/results/latest.json, evals/results/latest.md and a line in history.csv.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from copilot.agent import Copilot
from copilot.config import Settings, price_of
from copilot.llm import LLM
from copilot.retrieval import tokenize
from copilot.store import load_index

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

JUDGE_SYSTEM = """You are a strict evaluator of answers about the BC Hydro Electric Tariff.
You get a question, a reference answer, the system's answer and the passages the system cited.
Return JSON:
{"correctness": "correct" | "partial" | "incorrect",
 "grounded": true | false,
 "reason": "<one sentence>"}
correctness: "correct" if the answer contains the key facts of the reference and nothing contradicting it;
"partial" if it is incomplete but not wrong; "incorrect" otherwise.
grounded: true only if every factual claim in the answer is supported by the cited passages."""


def load_questions(limit: int | None = None) -> list[dict]:
    with (HERE / "questions.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def _norm(text: str) -> str:
    return text.lower().replace("¢", " cents").replace("ȼ", " cents").replace("½", ".5")


def retrieval_ablation(index, questions: list[dict], k: int) -> dict:
    """Recall@k for BM25 only, dense only and hybrid. Needs one embedding per question."""
    hits = {"bm25": 0, "dense": 0, "hybrid": 0}
    answerable = [q for q in questions if q["answerable"]]
    for q in answerable:
        pages = set(q["pages"])
        qvec, _ = index.embedder.embed([q["question"]])
        dense = list(np.argsort(-(index.vectors @ qvec[0]))[:k])
        bm = index.bm25.get_scores(tokenize(q["question"]))
        bm25 = list(np.argsort(-bm)[:k])
        hybrid, _ = index.search(q["question"], k=k)
        hits["dense"] += any(index.chunks[i].pdf_page in pages for i in dense)
        hits["bm25"] += any(index.chunks[i].pdf_page in pages for i in bm25)
        hits["hybrid"] += any(h.chunk.pdf_page in pages for h in hybrid)
    n = max(1, len(answerable))
    return {name: round(v / n, 3) for name, v in hits.items()}


def judge(llm: LLM, model: str, q: dict, result, index) -> tuple[dict, float]:
    passages = "\n\n".join(
        f"[{c['id']}] {index.get(c['id']).text}" for c in result.citations if index.get(c["id"])
    ) or "(no passages cited)"
    user = (f"Question: {q['question']}\nReference answer: {q['reference']}\n"
            f"System answer: {result.answer}\n\nCited passages:\n{passages}")
    data, usage = llm.json("judge", model, JUDGE_SYSTEM, user)
    return data, usage.cost_usd


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, round(p / 100 * (len(values) - 1))))
    return values[idx]


def run(settings: Settings | None = None, limit: int | None = None) -> dict:
    settings = settings or Settings()
    index = load_index(settings)
    copilot = Copilot(index, settings)
    llm = LLM()
    questions = load_questions(limit)
    RESULTS.mkdir(parents=True, exist_ok=True)

    rows, judge_cost = [], 0.0
    for q in questions:
        result = copilot.ask(q["question"])
        row = {"id": q["id"], "category": q["category"], "answerable": q["answerable"],
               "question": q["question"], "answer": result.answer, "covered": result.covered,
               "citations": [c["id"] for c in result.citations], "latency_ms": result.latency_ms,
               "cost_usd": result.cost_usd, "attempts": result.attempts}
        cited_pages = {index.get(c).pdf_page for c in row["citations"] if index.get(c)}
        retrieved_pages = {index.get(c).pdf_page for c in result.retrieved if index.get(c)}
        if q["answerable"]:
            row["retrieval_hit"] = bool(retrieved_pages & set(q["pages"]))
            row["citation_hit"] = bool(cited_pages & set(q["pages"]))
            row["facts_present"] = all(_norm(s) in _norm(result.answer) for s in q["must_include"])
            if result.covered:
                verdict, cost = judge(llm, settings.judge_model, q, result, index)
                judge_cost += cost
                row["correctness"] = verdict.get("correctness", "incorrect")
                row["grounded"] = bool(verdict.get("grounded"))
                row["judge_reason"] = verdict.get("reason", "")
            else:
                row["correctness"], row["grounded"], row["judge_reason"] = "incorrect", False, "abstained"
        row["abstention_ok"] = (not result.covered) if not q["answerable"] else result.covered
        rows.append(row)
        print(f"{q['id']} {row.get('correctness', 'abstain' if not result.covered else 'answered')} "
              f"{result.latency_ms} ms US$ {result.cost_usd:.5f}")

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    lat = [r["latency_ms"] for r in rows]
    costs = [r["cost_usd"] for r in rows]
    n_a = max(1, len(answerable))
    summary = {
        "run_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "chat_model": settings.chat_model,
        "judge_model": settings.judge_model,
        "embed_model": settings.embed_model,
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "correct": round(sum(r["correctness"] == "correct" for r in answerable) / n_a, 3),
        "correct_or_partial": round(sum(r["correctness"] in ("correct", "partial") for r in answerable) / n_a, 3),
        "facts_present": round(sum(r["facts_present"] for r in answerable) / n_a, 3),
        "grounded": round(sum(r["grounded"] for r in answerable if r["covered"])
                          / max(1, sum(r["covered"] for r in answerable)), 3),
        "citation_hit": round(sum(r["citation_hit"] for r in answerable) / n_a, 3),
        "false_abstention": round(sum(not r["covered"] for r in answerable) / n_a, 3),
        "correct_abstention": round(sum(r["abstention_ok"] for r in unanswerable) / max(1, len(unanswerable)), 3),
        "latency_p50_ms": int(statistics.median(lat)) if lat else 0,
        "latency_p95_ms": int(pct(lat, 95)),
        "cost_per_question_usd": round(statistics.mean(costs), 5) if costs else 0.0,
        "cost_total_usd": round(sum(costs), 4),
        "judge_cost_usd": round(judge_cost, 4),
    }
    t0 = time.perf_counter()
    summary["retrieval_recall_at_k"] = retrieval_ablation(index, questions, settings.top_k)
    summary["retrieval_k"] = settings.top_k
    summary["ablation_seconds"] = round(time.perf_counter() - t0, 1)
    summary["ablation_cost_usd"] = round(price_of(settings.embed_model, 20 * len(questions)), 5)

    (RESULTS / "latest.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    (RESULTS / "latest.md").write_text(render_markdown(summary, rows))
    history = RESULTS / "history.csv"
    keys = ["run_at", "chat_model", "correct", "correct_or_partial", "grounded", "citation_hit",
            "false_abstention", "correct_abstention", "latency_p50_ms", "latency_p95_ms", "cost_per_question_usd"]
    new = not history.exists()
    with history.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if new:
            w.writeheader()
        w.writerow({k: summary[k] for k in keys})
    print(json.dumps(summary, indent=2))
    return summary


def render_markdown(s: dict, rows: list[dict]) -> str:
    r = s["retrieval_recall_at_k"]
    lines = [
        f"# Evaluation results ({s['run_at']})",
        "",
        (f"Answer model `{s['chat_model']}`, judge `{s['judge_model']}`, embeddings `{s['embed_model']}`. "
        f"{s['questions']} questions: {s['answerable']} answerable, {s['unanswerable']} unanswerable or out of scope."),
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Correct answers (LLM judge) | {s['correct']:.0%} |",
        f"| Correct or partially correct | {s['correct_or_partial']:.0%} |",
        f"| Key facts present (exact match) | {s['facts_present']:.0%} |",
        f"| Grounded in cited passages | {s['grounded']:.0%} |",
        f"| Cites the page that holds the answer | {s['citation_hit']:.0%} |",
        f"| False \"not covered\" on answerable questions | {s['false_abstention']:.0%} |",
        f"| Correct refusal on unanswerable / out of scope | {s['correct_abstention']:.0%} |",
        f"| Latency p50 / p95 | {s['latency_p50_ms'] / 1000:.1f} s / {s['latency_p95_ms'] / 1000:.1f} s |",
        f"| Cost per question | US$ {s['cost_per_question_usd']:.4f} |",
        "",
        f"Retrieval recall@{s['retrieval_k']}: BM25 {r['bm25']:.0%}, dense {r['dense']:.0%}, hybrid {r['hybrid']:.0%}.",
        "",
        "| Id | Category | Result | Latency | Answer |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        result = row.get("correctness") or ("refused (ok)" if row["abstention_ok"] else "answered (wrong)")
        answer = row["answer"].replace("\n", " ").replace("|", "/")
        lines.append(f"| {row['id']} | {row['category']} | {result} | {row['latency_ms'] / 1000:.1f} s | {answer[:160]} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
