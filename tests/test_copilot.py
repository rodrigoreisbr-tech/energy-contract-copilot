"""Offline tests: no API key, no network. CI runs these on every push."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from copilot.agent import NOT_COVERED, Copilot
from copilot.config import Settings, price_of
from copilot.ingest import chunk_pages, parse_page
from copilot.llm import Usage
from copilot.retrieval import HashEmbedder, HybridIndex, rrf, tokenize

PAGE_TERMS = """BC Hydro
Terms and Conditions, Section 5 - Revision 10
Effective: September 1, 2026
Page 5-5
ACCEPTED:
ORDER NO.
REGISTRAR
5.7.2 Under-billing
In every case of under-billing BC Hydro will back-bill the Customer for the duration of the error up to a maximum of:
1. Six months for Residential Service, Small General Service, or Irrigation Service; and
2. One year for all other Services.
5.7.3 Over-billing
BC Hydro will refund to the Customer all money incorrectly collected for the duration of the error.
"""

PAGE_RATE = """BC Hydro
Rate Schedule 1101 - Revision 3
Effective: April 1, 2026
Page 1
RATE SCHEDULE 1101 - RESIDENTIAL SERVICE
Rate Basic Charge: 23.44 cents per day
Step 1: First 675 kWh per month @ 11.87 cents per kWh
Step 2: Additional kWh per month @ 14.08 cents per kWh
"""

PAGE_TOC = """BC Hydro
Table of Contents - Revision 26
Effective: July 1, 2026
Page i
1. Interpretation and Definitions ........ 1-1
"""


def build_index():
    chunks = chunk_pages([PAGE_TOC, PAGE_TERMS, PAGE_RATE], size=400, overlap=60)
    index, _ = HybridIndex.build(chunks, HashEmbedder())
    return chunks, index


# ingestion -------------------------------------------------------------------
def test_parse_page_extracts_header_and_drops_boilerplate():
    meta, body = parse_page(PAGE_TERMS, 41)
    assert meta == {"part": "Terms and Conditions, Section 5", "effective": "September 1, 2026", "page_label": "5-5"}
    assert not any(line.startswith(("ACCEPTED", "ORDER", "REGISTRAR")) for line in body)


def test_chunks_skip_table_of_contents_and_keep_citations():
    chunks, _ = build_index()
    assert all(c.pdf_page != 1 for c in chunks)
    first = chunks[0]
    assert first.clause.startswith("5.7.2")
    assert "PDF p. 2" in first.citation and "page 5-5" in first.citation
    rate = next(c for c in chunks if c.pdf_page == 3)
    assert rate.clause.startswith("RS 1101")


def test_long_pages_are_split_with_overlap():
    long_page = PAGE_TERMS + "\n".join(f"Line {i} about security deposits and billing." for i in range(80))
    chunks = chunk_pages([long_page], size=500, overlap=100)
    assert len(chunks) > 3
    assert all(len(c.text) <= 600 for c in chunks)
    assert chunks[1].text.splitlines()[0] in chunks[0].text  # carry-over line


# retrieval -------------------------------------------------------------------
def test_tokenize_keeps_clause_numbers():
    assert "5.7.2" in tokenize("See section 5.7.2 (Under-billing)")


def test_rrf_rewards_agreement():
    scores = rrf([[1, 2, 3], [3, 1, 2]])
    assert max(scores, key=scores.get) == 1


def test_hybrid_search_finds_rate_page():
    _, index = build_index()
    hits, _ = index.search("residential basic charge per day", k=2)
    assert hits[0].chunk.pdf_page == 3


def test_price_of():
    assert price_of("gpt-4.1-mini", 1_000_000, 1_000_000) == 2.0
    assert price_of("unknown-model", 100, 100) == 0.0


# agent -----------------------------------------------------------------------
class FakeLLM:
    """Scripted LLM: returns canned JSON per step and records the calls."""

    def __init__(self, script):
        self.script = script
        self.calls = []

    def json(self, step, model, system, user, temperature=0.0):
        self.calls.append(step)
        value = self.script[step]
        data = value(user) if callable(value) else value
        return data, Usage(step, model, 100, 20, price_of(model, 100, 20), 5)


def ids_in(user: str) -> list[str]:
    import re

    return re.findall(r"\[(p\d{3}-\d+)\]", user)


def test_agent_answers_with_valid_citation():
    _, index = build_index()
    llm = FakeLLM({
        "grade": lambda u: {"relevant": ids_in(u)[:1], "in_scope": True},
        "answer": lambda u: {"answer": "Six months [x].", "citations": ids_in(u)[:1], "covered": True},
    })
    result = Copilot(index, Settings(), llm).ask("How far back can a residential customer be back-billed?")
    assert result.covered and result.answer.startswith("Six months")
    assert result.citations and result.citations[0]["source"]
    assert result.cost_usd > 0 and llm.calls == ["grade", "answer"]


def test_agent_rejects_invented_citations():
    _, index = build_index()
    llm = FakeLLM({
        "grade": lambda u: {"relevant": ids_in(u)[:1], "in_scope": True},
        "answer": {"answer": "Made up.", "citations": ["p999-9"], "covered": True},
    })
    result = Copilot(index, Settings(), llm).ask("anything")
    assert not result.covered and result.answer == NOT_COVERED


def test_agent_rewrites_once_then_gives_up():
    _, index = build_index()
    llm = FakeLLM({
        "grade": {"relevant": [], "in_scope": True},
        "rewrite": {"query": "Back-billing Under-billing"},
        "answer": {"answer": "", "citations": [], "covered": False},
    })
    result = Copilot(index, Settings(), llm).ask("money owed after meter mistake")
    assert llm.calls == ["grade", "rewrite", "grade"]
    assert result.attempts == 2 and result.answer == NOT_COVERED


def test_agent_refuses_out_of_scope_without_answer_call():
    _, index = build_index()
    llm = FakeLLM({"grade": {"relevant": [], "in_scope": False}})
    result = Copilot(index, Settings(), llm).ask("Write a poem about Vancouver")
    assert llm.calls == ["grade"] and not result.covered


# MCP -------------------------------------------------------------------------
def test_mcp_server_exposes_three_tools():
    from copilot.mcp_server import server

    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {"search_tariff", "get_passage", "ask_tariff"}


def test_mcp_search_tool_returns_citations(monkeypatch):
    from copilot import mcp_server

    _, index = build_index()
    monkeypatch.setattr(mcp_server, "_copilot", lambda: SimpleNamespace(index=index))
    out = mcp_server.search_tariff("basic charge per day", k=1)
    assert out[0]["source"].startswith("Rate Schedule 1101")
    assert mcp_server.get_passage("nope")["error"]
