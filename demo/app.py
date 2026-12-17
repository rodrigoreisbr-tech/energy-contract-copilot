"""Gradio demo for Hugging Face Spaces.

Example questions show answers recorded in the latest eval run (no API call, no cost).
New questions call the real agent only when OPENAI_API_KEY is set, with hard limits:
DEMO_DAILY_LIMIT questions per day for the whole Space and DEMO_SESSION_LIMIT per visitor.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import threading
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
for candidate in (HERE / "src", HERE.parent / "src"):
    if candidate.exists():
        sys.path.insert(0, str(candidate))
RAW = "https://raw.githubusercontent.com/rodrigoreisbr-tech/energy-contract-copilot/main/demo/"


def _fetch(name: str, dest: Path) -> None:
    """On Hugging Face Spaces the index and examples come from the GitHub repo, so the Space stays 3 files."""
    if not dest.exists():
        import urllib.request

        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RAW + name, dest)


if "COPILOT_DATA_DIR" not in os.environ:
    for candidate in (HERE / "data", HERE.parent / "data"):
        if (candidate / "index" / "chunks.jsonl").exists():
            os.environ["COPILOT_DATA_DIR"] = str(candidate)
            break
    else:
        for name in ("chunks.jsonl", "vectors.npy", "stats.json"):
            _fetch(f"index/{name}", HERE / "data" / "index" / name)
        os.environ["COPILOT_DATA_DIR"] = str(HERE / "data")
_fetch("examples.json", HERE / "examples.json")

PDF_URL = ("https://www.bchydro.com/content/dam/BCHydro/customer-portal/documents/corporate/"
           "tariff-filings/electric-tariff/bchydro-electric-tariff.pdf")
REPO_URL = "https://github.com/rodrigoreisbr-tech/energy-contract-copilot"
DAILY_LIMIT = int(os.getenv("DEMO_DAILY_LIMIT", "150"))
SESSION_LIMIT = int(os.getenv("DEMO_SESSION_LIMIT", "8"))
MAX_CHARS = 300
LIVE = bool(os.getenv("OPENAI_API_KEY"))

DATA = json.loads((HERE / "examples.json").read_text())
EXAMPLES = {e["question"]: e for e in DATA["examples"]}
S = DATA["summary"]

_lock = threading.Lock()
_usage = {"day": dt.date.today(), "count": 0}
_copilot = None


def _agent():
    global _copilot
    if _copilot is None:
        from copilot.agent import Copilot
        from copilot.config import Settings
        from copilot.store import load_index

        settings = Settings()
        _copilot = Copilot(load_index(settings), settings)
    return _copilot


def _take_quota() -> bool:
    with _lock:
        today = dt.date.today()
        if _usage["day"] != today:
            _usage.update(day=today, count=0)
        if _usage["count"] >= DAILY_LIMIT:
            return False
        _usage["count"] += 1
        return True


def _render(answer: str, covered: bool, citations: list[dict], latency_ms: int, cost: float,
            attempts: int, origin: str) -> tuple[str, str]:
    if covered:
        lines = [answer, "", "**Sources**"]
        for c in citations:
            lines.append(f"- `{c['id']}` [{c['source']}]({PDF_URL}#page={c['pdf_page']})"
                         f" · effective {c['effective']}")
    else:
        lines = [f"**Not covered.** {answer}",
                 "", "The agent refuses instead of guessing when the tariff has no supporting passage."]
    meta = f"{origin} · {latency_ms / 1000:.1f} s · US$ {cost:.5f} · {attempts} retrieval pass(es)"
    return "\n".join(lines), meta


def ask(question: str, used: int):
    question = (question or "").strip()
    if not question:
        return "Type a question or pick an example.", "", used
    ex = EXAMPLES.get(question)
    if ex:
        md, meta = _render(ex["answer"], ex["covered"], ex["citations"], ex["latency_ms"], ex["cost_usd"],
                           ex["attempts"], f"Recorded in the eval run of {DATA['run_at']} (judge: {ex['judge']})")
        return md, meta, used
    if not LIVE:
        return ("Live questions are turned off in this Space. The examples above show recorded answers; "
                f"to ask anything, run it locally: {REPO_URL}"), "", used
    if len(question) > MAX_CHARS:
        return f"Questions are limited to {MAX_CHARS} characters.", "", used
    if used >= SESSION_LIMIT:
        return f"Limit of {SESSION_LIMIT} live questions per visit reached. Run it locally: {REPO_URL}", "", used
    if not _take_quota():
        return f"Daily limit of live questions reached. Try again tomorrow or run it locally: {REPO_URL}", "", used
    r = _agent().ask(question)
    cites = [{**c, "pdf_page": c["source"].rsplit("PDF p. ", 1)[-1].rstrip(")")} for c in r.citations]
    md, meta = _render(r.answer, r.covered, cites, r.latency_ms, r.cost_usd, r.attempts,
                       f"Live · {os.getenv('COPILOT_CHAT_MODEL', 'gpt-4.1-mini')}")
    return md, meta, used + 1


INTRO = f"""
# Energy Contract Copilot
Grounded answers about the **BC Hydro Electric Tariff** (261 pages, approved by the BC Utilities Commission).
Every claim cites a clause and page, and the agent says so when the tariff does not cover the question.

**Latest eval ({S['questions']} questions):** {S['correct'] * 100:.0f}% correct · {S['grounded'] * 100:.0f}% grounded ·
{S['correct_abstention'] * 100:.0f}% correct refusals · p50 {S['latency_p50_ms'] / 1000:.1f} s ·
US$ {S['cost_per_question_usd']:.4f} per question. Code, tests and full results: [GitHub]({REPO_URL}).
"""

with gr.Blocks(title="Energy Contract Copilot") as demo:
    gr.Markdown(INTRO)
    used = gr.State(0)
    q = gr.Textbox(label="Question", placeholder="How far back can BC Hydro back-bill me?", lines=2,
                   max_length=MAX_CHARS)
    btn = gr.Button("Ask", variant="primary")
    out = gr.Markdown()
    meta = gr.Markdown()
    gr.Examples(examples=[[e["question"]] for e in DATA["examples"]], inputs=q, label="Examples (recorded answers)")
    gr.Markdown(
        "LangGraph agent: hybrid retrieval (BM25 + embeddings), evidence grading, one query rewrite at most, "
        "citations verified in code. "
        + ("Live questions use a capped daily budget." if LIVE else "Live questions are off in this Space."))
    btn.click(ask, [q, used], [out, meta, used])
    q.submit(ask, [q, used], [out, meta, used])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(theme=gr.themes.Soft())
