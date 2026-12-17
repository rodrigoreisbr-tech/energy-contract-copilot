"""Thin OpenAI wrapper that records tokens, cost and latency for every call."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

from .config import price_of


@dataclass
class Usage:
    step: str
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: int


class LLM:
    def __init__(self, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client = client

    def json(self, step: str, model: str, system: str, user: str, temperature: float = 0.0) -> tuple[dict, Usage]:
        start = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        ms = int((time.perf_counter() - start) * 1000)
        u = resp.usage
        usage = Usage(step, model, u.prompt_tokens, u.completion_tokens,
                      price_of(model, u.prompt_tokens, u.completion_tokens), ms)
        try:
            data = json.loads(resp.choices[0].message.content or "{}")
        except json.JSONDecodeError:
            data = {}
        return data, usage


def usage_totals(usages: list[Usage]) -> dict:
    return {
        "tokens_in": sum(u.tokens_in for u in usages),
        "tokens_out": sum(u.tokens_out for u in usages),
        "cost_usd": round(sum(u.cost_usd for u in usages), 6),
        "llm_ms": sum(u.latency_ms for u in usages),
        "calls": [asdict(u) for u in usages],
    }
