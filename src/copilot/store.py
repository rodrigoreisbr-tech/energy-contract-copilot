"""Download the official PDF, build the index once and load it from disk afterwards."""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np

from .config import Settings, price_of
from .ingest import SOURCE_URL, chunk_pages, load_chunks, read_pdf, save_chunks
from .retrieval import Embedder, HybridIndex, OpenAIEmbedder


def download_pdf(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "Mozilla/5.0 (energy-contract-copilot)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if "pdf" not in resp.headers.get("Content-Type", ""):
            raise RuntimeError(
                "bchydro.com did not return a PDF (automated downloads are sometimes blocked). "
                f"Download it in a browser from {SOURCE_URL} and run: copilot ingest --pdf <path>"
            )
        with dest.open("wb") as f:
            shutil.copyfileobj(resp, f)
    return dest


def build_index(settings: Settings, pdf: Path | None = None, embedder: Embedder | None = None) -> dict:
    if pdf is not None:
        settings.pdf_path.parent.mkdir(parents=True, exist_ok=True)
        if pdf.resolve() != settings.pdf_path.resolve():
            shutil.copyfile(pdf, settings.pdf_path)
    elif not settings.pdf_path.exists():
        download_pdf(settings.pdf_path)
    pages = read_pdf(settings.pdf_path)
    chunks = chunk_pages(pages)
    embedder = embedder or OpenAIEmbedder(settings.embed_model)
    index, tokens = HybridIndex.build(chunks, embedder)
    save_chunks(chunks, settings.chunks_path)
    np.save(settings.vectors_path, index.vectors)
    stats = {
        "pages": len(pages),
        "chunks": len(chunks),
        "embed_model": embedder.model,
        "embed_tokens": tokens,
        "embed_cost_usd": round(price_of(embedder.model, tokens), 4),
    }
    (settings.chunks_path.parent / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_index(settings: Settings, embedder: Embedder | None = None) -> HybridIndex:
    if not settings.chunks_path.exists():
        raise FileNotFoundError("Index not found. Run: copilot ingest")
    chunks = load_chunks(settings.chunks_path)
    vectors = np.load(settings.vectors_path)
    return HybridIndex(chunks, vectors, embedder or OpenAIEmbedder(settings.embed_model))
