"""Hybrid retrieval: BM25 for exact terms (rate numbers, clause ids) plus dense vectors
for meaning, merged with Reciprocal Rank Fusion."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
_STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "if", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "which", "who", "will", "with", "do", "does", "can", "i", "my", "me", "we", "our"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> tuple[np.ndarray, int]:
        """Return (unit-normalized vectors, tokens used)."""


class OpenAIEmbedder:
    def __init__(self, model: str, client=None):
        from openai import OpenAI

        self.model = model
        self.client = client or OpenAI()

    def embed(self, texts: list[str]) -> tuple[np.ndarray, int]:
        vectors, tokens = [], 0
        for start in range(0, len(texts), 128):
            resp = self.client.embeddings.create(model=self.model, input=texts[start:start + 128])
            vectors.extend(d.embedding for d in resp.data)
            tokens += resp.usage.total_tokens
        arr = np.asarray(vectors, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True), tokens


class HashEmbedder:
    """Deterministic, offline embedder for tests and CI. Not semantic, only lexical."""

    model = "hash-256"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> tuple[np.ndarray, int]:
        arr = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                arr[i, h % self.dim] += 1.0
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms, 0


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum(1 / (k + rank))."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return scores


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self._by_id = {c.id: c for c in chunks}
        self.bm25 = BM25Okapi([tokenize(self._doc_text(c)) for c in chunks])

    @staticmethod
    def _doc_text(c: Chunk) -> str:
        return f"{c.part} {c.clause}\n{c.text}"

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> tuple[HybridIndex, int]:
        vectors, tokens = embedder.embed([cls._doc_text(c) for c in chunks])
        return cls(chunks, vectors, embedder), tokens

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def search(self, query: str, k: int = 6, pool: int = 30) -> tuple[list[Hit], int]:
        qvec, tokens = self.embedder.embed([query])
        dense = self.vectors @ qvec[0]
        dense_order = list(np.argsort(-dense)[:pool])
        bm = self.bm25.get_scores(tokenize(query))
        bm_order = [i for i in np.argsort(-bm)[:pool] if bm[i] > 0]
        fused = rrf([bm_order, dense_order])
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        hits = [
            Hit(
                chunk=self.chunks[i],
                score=fused[i],
                dense=float(dense[i]),
                bm25_rank=bm_order.index(i) + 1 if i in bm_order else None,
                dense_rank=dense_order.index(i) + 1 if i in dense_order else None,
            )
            for i in top
        ]
        return hits, tokens
