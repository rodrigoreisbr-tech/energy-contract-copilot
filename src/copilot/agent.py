"""LangGraph agent: retrieve, grade, optionally rewrite and retry, answer with citations, verify.

    START -> retrieve -> grade --(enough evidence)--> answer -> verify -> END
                          ^          |
                          |   (weak, first try)
                          +-- rewrite

Design choices:
- The grader is an LLM call that keeps only chunks that actually help. It is the main
  defence against confident answers built on loosely related text.
- One query rewrite at most, to bound cost and latency.
- The answer must cite chunk ids it was given. The verifier drops unknown ids and turns an
  answer with no valid citation into an explicit "not covered" reply.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings, price_of
from .llm import LLM, Usage, usage_totals
from .retrieval import Hit, HybridIndex

NOT_COVERED = "The BC Hydro Electric Tariff does not answer this question."

GRADE_SYSTEM = """You grade search results for a question about the BC Hydro Electric Tariff.
For each passage decide if it contains information needed to answer the question.
Return JSON: {"relevant": ["<id>", ...], "in_scope": true|false}.
in_scope is false when the question is not about BC Hydro electricity service, billing, rates or terms."""

REWRITE_SYSTEM = """Rewrite the user's question as a search query for the BC Hydro Electric Tariff.
Use the tariff's own vocabulary (Rate Schedule, Basic Charge, Security Deposit, Back-billing,
Termination of Service, Minimum Charge, Demand Charge, Extension Fee). Keep numbers exactly.
Return JSON: {"query": "..."}"""

ANSWER_SYSTEM = """You answer questions about the BC Hydro Electric Tariff using ONLY the passages provided.
Rules:
- Every factual sentence must end with the id of the passage that supports it, in square brackets, like [p041-0].
- Quote numbers, prices and time limits exactly as written in the passage.
- If the passages do not contain the answer, set "covered" to false and leave "answer" empty.
- Be concise: at most 5 sentences.
Return JSON: {"answer": "...", "citations": ["p041-0", ...], "covered": true|false}"""


class State(TypedDict, total=False):
    question: str
    query: str
    attempts: int
    hits: list[Hit]
    relevant: list[Hit]
    in_scope: bool
    answer: str
    citations: list[str]
    covered: bool
    usage: list[Usage]
    embed_tokens: int


@dataclass
class Result:
    question: str
    answer: str
    covered: bool
    citations: list[dict] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    query: str = ""
    attempts: int = 1
    latency_ms: int = 0
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    calls: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _passages(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk.id}] {h.chunk.citation}\n{h.chunk.text}" for h in hits)


class Copilot:
    def __init__(self, index: HybridIndex, settings: Settings | None = None, llm: LLM | None = None):
        self.index = index
        self.settings = settings or Settings()
        self.llm = llm or LLM()
        self.graph = self._build()

    # nodes -----------------------------------------------------------------
    def _retrieve(self, state: State) -> State:
        hits, tokens = self.index.search(state["query"], k=self.settings.top_k)
        return {"hits": hits, "embed_tokens": state.get("embed_tokens", 0) + tokens}

    def _grade(self, state: State) -> State:
        user = f"Question: {state['question']}\n\nPassages:\n{_passages(state['hits'])}"
        data, usage = self.llm.json("grade", self.settings.chat_model, GRADE_SYSTEM, user)
        keep = set(data.get("relevant", []))
        relevant = [h for h in state["hits"] if h.chunk.id in keep]
        return {"relevant": relevant, "in_scope": bool(data.get("in_scope", True)),
                "usage": state.get("usage", []) + [usage]}

    def _rewrite(self, state: State) -> State:
        data, usage = self.llm.json("rewrite", self.settings.chat_model, REWRITE_SYSTEM, state["question"])
        return {"query": data.get("query") or state["question"], "attempts": state.get("attempts", 1) + 1,
                "usage": state.get("usage", []) + [usage]}

    def _answer(self, state: State) -> State:
        if not state.get("in_scope", True) or not state.get("relevant"):
            return {"answer": "", "citations": [], "covered": False}
        user = f"Question: {state['question']}\n\nPassages:\n{_passages(state['relevant'])}"
        data, usage = self.llm.json("answer", self.settings.chat_model, ANSWER_SYSTEM, user)
        return {"answer": (data.get("answer") or "").strip(), "citations": list(data.get("citations") or []),
                "covered": bool(data.get("covered")), "usage": state.get("usage", []) + [usage]}

    def _verify(self, state: State) -> State:
        allowed = {h.chunk.id for h in state.get("relevant", [])}
        valid = [c for c in state.get("citations", []) if c in allowed]
        if not state.get("covered") or not valid or not state.get("answer"):
            return {"answer": NOT_COVERED, "citations": [], "covered": False}
        return {"citations": valid}

    def _after_grade(self, state: State) -> str:
        if not state.get("in_scope", True):
            return "answer"
        if not state.get("relevant") and state.get("attempts", 1) < 2:
            return "rewrite"
        return "answer"

    def _build(self):
        g = StateGraph(State)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade", self._grade)
        g.add_node("rewrite", self._rewrite)
        g.add_node("answer", self._answer)
        g.add_node("verify", self._verify)
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self._after_grade, {"rewrite": "rewrite", "answer": "answer"})
        g.add_edge("rewrite", "retrieve")
        g.add_edge("answer", "verify")
        g.add_edge("verify", END)
        return g.compile()

    # public ------------------------------------------------------------------
    def ask(self, question: str) -> Result:
        start = time.perf_counter()
        state: State = self.graph.invoke({"question": question, "query": question, "attempts": 1, "usage": []})
        ms = int((time.perf_counter() - start) * 1000)
        totals = usage_totals(state.get("usage", []))
        embed_cost = price_of(self.index.embedder.model, state.get("embed_tokens", 0))
        by_id = {h.chunk.id: h.chunk for h in state.get("relevant", [])}
        return Result(
            question=question,
            answer=state.get("answer", NOT_COVERED),
            covered=bool(state.get("covered")),
            citations=[{"id": c, "source": by_id[c].citation, "effective": by_id[c].effective}
                       for c in state.get("citations", []) if c in by_id],
            retrieved=[h.chunk.id for h in state.get("hits", [])],
            query=state.get("query", question),
            attempts=state.get("attempts", 1),
            latency_ms=ms,
            cost_usd=round(totals["cost_usd"] + embed_cost, 6),
            tokens_in=totals["tokens_in"],
            tokens_out=totals["tokens_out"],
            calls=totals["calls"],
        )
