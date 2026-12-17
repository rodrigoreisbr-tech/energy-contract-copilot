# Energy Contract Copilot

**Grounded answers about electricity billing rules, with a citation for every claim, a refusal when the document does not say, and a number for how well it works.**

An AI agent over the official [BC Hydro Electric Tariff](https://www.bchydro.com/electric_tariff) (261 pages of terms, charges and rate schedules approved by the BC Utilities Commission). Ask it *"How far back can BC Hydro back-bill me?"* and it answers in seconds, cites the clause and page, and says so when the tariff does not cover the question.

[![ci](https://github.com/rodrigoreisbr-tech/energy-contract-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/rodrigoreisbr-tech/energy-contract-copilot/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue)
![langgraph](https://img.shields.io/badge/agent-LangGraph-1f6feb)
![mcp](https://img.shields.io/badge/MCP-server-6e40c9)
[![demo](https://img.shields.io/badge/demo-live-0f7b4f)](https://rodrigoreisbr-tech.github.io/energy-contract-copilot/)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97-Space-ffcc4d)](https://huggingface.co/spaces/rodrigoreisbr-tech/energy-contract-copilot)

```text
$ copilot ask "I moved into a rental and my bill is overdue. What fees can BC Hydro add?"

BC Hydro can add a Late Payment Charge of 1.5% per month (equivalent to 19.6% per annum
compounded monthly) on an overdue balance of $30.00 or greater. When a change of Customer on an
account occurs, an Account Charge of $13.50 applies to the new Customer, except if the new
Customer is the spouse of the former Customer ...
  [p081-0] Terms and Conditions, Section 11, page 11-3, clause 11.4 Miscellaneous Standard Charges (PDF p. 81)
  [p051-0] Terms and Conditions, Section 6, page 6-3, clause 6.3 Late Payment Charge (PDF p. 51)

5005 ms | US$ 0.00152 | 1 retrieval pass(es)
```

## Demo

**Try it:** [live demo page](https://rodrigoreisbr-tech.github.io/energy-contract-copilot/) · [Hugging Face Space](https://huggingface.co/spaces/rodrigoreisbr-tech/energy-contract-copilot) (recorded answers from the latest eval run, with citations linked to the tariff PDF).

![demo](docs/demo.gif)

The demo in [`demo/app.py`](demo/app.py) shows answers recorded in the latest eval run at zero cost, and answers new questions live only when an API key is set, under a daily and per-visit cap.

```bash
uv pip install -e . gradio
python demo/app.py
```

## Why this exists

I lead IT, data and AI at an energy management company in Brazil, where we validate transmission invoices and energy contracts for our clients. The hard part of putting AI on regulated documents is not getting an answer: it is **getting an answer you can trust, prove and pay for**. This project shows the pattern I use in production, on a public document anyone can check:

1. **Retrieve** with hybrid search, because users type both "late fee" and "section 6.3".
2. **Grade** the evidence before answering, so loosely related text does not become a confident answer.
3. **Cite or refuse**: every sentence points to a passage; invented citations are dropped; no valid citation means "not covered".
4. **Measure**: an evaluation set with an LLM judge, latency and cost per question, run on every change.

## Results

Latest run on 33 questions (29 answerable, 4 unanswerable or out of scope). Full table per question in [`evals/results/latest.md`](evals/results/latest.md).

| Metric | Value |
| --- | --- |
| Correct answers (LLM judge, `gpt-4.1`) | **97%** (the other 3% partially correct) |
| Key facts present (exact string match) | 100% |
| Grounded: every claim supported by the cited passage | 100% |
| Cites the page that holds the answer | 100% |
| Correct refusal on unanswerable and out-of-scope questions | **100%** |
| Wrong "not covered" on answerable questions | 0% |
| Latency p50 / p95 | 2.8 s / 5.0 s |
| Cost per question (`gpt-4.1-mini`) | **US$ 0.0012** |
| One-time indexing cost (261 pages, 370 passages) | US$ 0.0018 |

Retrieval recall@6: BM25 alone 97%, dense alone 100%, hybrid 100%. The hybrid keeps exact matches on rate schedule numbers and clause ids that dense search can miss on other phrasings.

> Honest limits: 33 questions is a starter set, written by me from the document, mostly single-hop. The next step is a harder multi-hop set (for example "what would a 900 kWh month cost on RS 1101?") and questions written by people who did not read the tariff.

## Architecture

```mermaid
flowchart LR
    PDF[BC Hydro Electric Tariff PDF] --> P[Parse pages<br/>header, clause, page]
    P --> C[370 citable passages]
    C --> B[BM25 index]
    C --> E[Embeddings<br/>text-embedding-3-small]
    subgraph Agent [LangGraph agent]
        direction LR
        R[retrieve<br/>hybrid + RRF] --> G{grade<br/>evidence}
        G -- weak, first try --> W[rewrite query] --> R
        G -- enough --> A[answer<br/>cite passage ids]
        A --> V[verify<br/>drop unknown ids]
    end
    B --> R
    E --> R
    V --> OUT[Answer + citations<br/>cost + latency]
    MCP[MCP server<br/>search_tariff / get_passage / ask_tariff] --> Agent
    EV[Eval harness<br/>LLM judge + metrics] --> Agent
```

| Piece | File | What it does |
| --- | --- | --- |
| Ingestion | [`src/copilot/ingest.py`](src/copilot/ingest.py) | Reads each page header (part, revision date, page label), strips regulator boilerplate, tracks the active clause (`5.7.2 Under-billing`, `RS 1101 ...`), splits long pages into overlapping windows |
| Retrieval | [`src/copilot/retrieval.py`](src/copilot/retrieval.py) | BM25 + cosine similarity merged with Reciprocal Rank Fusion; offline hash embedder for tests |
| Agent | [`src/copilot/agent.py`](src/copilot/agent.py) | LangGraph state machine: retrieve, grade, rewrite (max once), answer, verify |
| Cost tracking | [`src/copilot/llm.py`](src/copilot/llm.py) | Tokens, US$ and milliseconds for every model call |
| MCP server | [`src/copilot/mcp_server.py`](src/copilot/mcp_server.py) | Exposes the tariff to Claude Desktop, Claude Code or any MCP client |
| Evals | [`evals/run.py`](evals/run.py) | Judge, exact-match facts, groundedness, refusal, retrieval ablation, latency, cost, history |
| Tests | [`tests/`](tests) | 13 offline tests with a scripted LLM, run in CI without an API key |

## Design decisions

- **Grade before answering.** One extra cheap call filters the 6 retrieved passages down to the ones that actually help. It is what makes the 100% refusal score possible without hurting answerable questions.
- **Citations are verified in code, not trusted.** The model must cite passage ids it was given; anything else is removed, and an answer left without a valid citation becomes "not covered".
- **One rewrite, not a loop.** Bounded cost and latency. The graph makes the retry path explicit and testable.
- **Small model answers, larger model judges.** `gpt-4.1-mini` keeps a question at about a tenth of a cent; `gpt-4.1` grades the answers so the judge is stronger than the system it evaluates.
- **No vector database.** 370 passages fit in a NumPy array (about 2 MB). The index interface is small enough to swap in pgvector or Azure AI Search when the corpus grows.
- **The PDF is not in the repo.** `copilot ingest` downloads it from bchydro.com, so the data always comes from the official source.

## Run it

```bash
git clone https://github.com/rodrigoreisbr-tech/energy-contract-copilot
cd energy-contract-copilot
uv venv && uv pip install -e ".[dev]"      # or: python -m venv .venv && pip install -e ".[dev]"
cp .env.example .env                       # add OPENAI_API_KEY

copilot ingest                             # downloads the tariff and builds the index (~US$ 0.002)
copilot ask "What is the residential basic charge?"
copilot eval                               # runs the 33-question evaluation (~US$ 0.10 including the judge)
pytest -q                                  # offline tests, no key needed
```

If bchydro.com blocks the automated download, save the PDF from the [tariff page](https://www.bchydro.com/electric_tariff) and run `copilot ingest --pdf path/to/bchydro-electric-tariff.pdf`.

With Docker:

```bash
docker build -t energy-contract-copilot .
docker run --rm --env-file .env -v "$PWD/data:/app/data" energy-contract-copilot ingest
docker run --rm --env-file .env -v "$PWD/data:/app/data" energy-contract-copilot ask "When is my bill due?"
```

### Use it from Claude (MCP)

Add to `claude_desktop_config.json` (or `claude mcp add` in Claude Code):

```json
{
  "mcpServers": {
    "bc-hydro-tariff": {
      "command": "/path/to/energy-contract-copilot/.venv/bin/copilot",
      "args": ["mcp"],
      "env": { "OPENAI_API_KEY": "..." }
    }
  }
}
```

Tools: `search_tariff` (passages with citations, no LLM cost), `get_passage` (full text by id), `ask_tariff` (the full agent).

## What I would add next

- Multi-hop and calculation questions (a bill estimate tool that the agent calls instead of doing math in text).
- Tracing with Langfuse or OpenTelemetry, and the eval running in CI on a schedule with a fixed budget.
- Version awareness: the tariff changes several times a year; keep each revision and answer "as of" a date.
- The same pipeline on a Brazilian regulation (ANEEL REN 1000/2021), in Portuguese.

## Data and disclaimer

The tariff is a public document published by BC Hydro and accepted by the BC Utilities Commission. This project is not affiliated with or endorsed by BC Hydro. Answers are informational; the official tariff prevails.

---

Built by [Rodrigo Reis](https://www.linkedin.com/in/rodrigoreisbr/), Head of IT | Data & AI. Licensed under MIT. · More projects and case studies at [godatablue.com](https://www.godatablue.com/en/projects/)
