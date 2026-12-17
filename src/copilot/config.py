"""Settings and model prices. Everything can be overridden with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]

# USD per 1M tokens (input, output). Update when the provider changes prices.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}


def price_of(model: str, tokens_in: int, tokens_out: int = 0) -> float:
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return (tokens_in * p_in + tokens_out * p_out) / 1_000_000


@dataclass(frozen=True)
class Settings:
    chat_model: str = field(default_factory=lambda: os.getenv("COPILOT_CHAT_MODEL", "gpt-4.1-mini"))
    judge_model: str = field(default_factory=lambda: os.getenv("COPILOT_JUDGE_MODEL", "gpt-4.1"))
    embed_model: str = field(default_factory=lambda: os.getenv("COPILOT_EMBED_MODEL", "text-embedding-3-small"))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("COPILOT_DATA_DIR", ROOT / "data")))
    top_k: int = 6
    min_relevance: float = 0.30

    @property
    def pdf_path(self) -> Path:
        return self.data_dir / "bchydro-electric-tariff.pdf"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "index" / "chunks.jsonl"

    @property
    def vectors_path(self) -> Path:
        return self.data_dir / "index" / "vectors.npy"
