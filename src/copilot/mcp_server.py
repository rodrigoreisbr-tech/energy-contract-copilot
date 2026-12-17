"""MCP server: exposes the tariff to Claude Desktop, Claude Code or any MCP client.

Tools:
- search_tariff: hybrid search, returns passages with citations (no LLM call, no cost).
- get_passage: full text of one passage by id.
- ask_tariff: the full agent, a grounded answer with citations, cost and latency.
"""

from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from .agent import Copilot
from .config import Settings
from .store import load_index

server = MCPServer(
    name="energy-contract-copilot",
    instructions="Answers questions about the BC Hydro Electric Tariff with citations to the official document.",
)


@lru_cache(maxsize=1)
def _copilot() -> Copilot:
    settings = Settings()
    return Copilot(load_index(settings), settings)


@server.tool()
def search_tariff(query: str, k: int = 5) -> list[dict]:
    """Search the BC Hydro Electric Tariff. Returns passages with their official citation."""
    hits, _ = _copilot().index.search(query, k=max(1, min(k, 10)))
    return [{"id": h.chunk.id, "source": h.chunk.citation, "effective": h.chunk.effective,
             "text": h.chunk.text} for h in hits]


@server.tool()
def get_passage(passage_id: str) -> dict:
    """Return one passage of the tariff by id (for example p041-0)."""
    chunk = _copilot().index.get(passage_id)
    if chunk is None:
        return {"error": f"Unknown passage id: {passage_id}"}
    return {"id": chunk.id, "source": chunk.citation, "effective": chunk.effective, "text": chunk.text}


@server.tool()
def ask_tariff(question: str) -> dict:
    """Answer a question about the BC Hydro Electric Tariff, citing the passages used."""
    r = _copilot().ask(question)
    return {"answer": r.answer, "covered": r.covered, "citations": r.citations,
            "cost_usd": r.cost_usd, "latency_ms": r.latency_ms}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
