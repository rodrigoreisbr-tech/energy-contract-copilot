"""Turn the BC Hydro Electric Tariff PDF into citable chunks.

Each PDF page carries a header such as:

    BC Hydro
    Terms and Conditions, Section 5 - Revision 10
    Effective: September 1, 2026
    Page 5-5

The chunker keeps that header as metadata (part, effective date, page label), strips
the regulator boilerplate (ACCEPTED, ORDER NO., REGISTRAR, signatures), tracks the most
recent numbered clause (for example "5.7.2 Under-billing") and splits long pages into
overlapping windows. Every chunk can be cited back to a page of the official document.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

SOURCE_URL = (
    "https://www.bchydro.com/content/dam/BCHydro/customer-portal/documents/corporate/"
    "tariff-filings/electric-tariff/bchydro-electric-tariff.pdf"
)

# en dash and em dash by code point, so the source stays ASCII
_DASH = "[" + chr(0x2013) + chr(0x2014) + "-]"
_PART_RE = re.compile(rf"^(Terms and Conditions, Section\s*\d+|Rate Schedules?\s+[\d, ]+\d|Index|Table of Contents"
                      rf"|Electric Tariff, Title Page|Terms and Conditions, Title Page|Rate Schedules, Title Page)"
                      rf"\s*{_DASH}?\s*(Revision\s*\d+|Original)?", re.IGNORECASE)
_EFFECTIVE_RE = re.compile(r"^Effective:\s*(.+?)\s*$", re.IGNORECASE)
_PAGE_RE = re.compile(rf"^(?:Section\s+[\w-]+\s*{_DASH}\s*)?Page\s+([\w-]+)\s*$", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,3})\s+([A-Z][^\n]{2,80}?)\s*$")
_RATE_TITLE_RE = re.compile(r"^RATE SCHEDULES?\s+(\d{4}(?:,\s*\d{4})*)\s*" + _DASH + r"\s*(.+)$")
_BOILERPLATE = re.compile(
    r"^(ACCEPTED:?.*|ORDER\s*NO\.?:?.*|ORDE|R NO\.|REG ?ISTRAR|COMMISSION SECRETARY|ACTING COMMISSION SECRETARY"
    r"|Electronically signed by.*|BC Hydro)\s*$",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    id: str
    part: str
    clause: str
    page_label: str
    pdf_page: int
    effective: str
    text: str

    @property
    def citation(self) -> str:
        where = f"{self.part}, page {self.page_label}" if self.page_label else self.part
        if self.clause:
            where += f", clause {self.clause}"
        return f"{where} (PDF p. {self.pdf_page})"


def _clean_lines(raw: str) -> list[str]:
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or _BOILERPLATE.match(line):
            continue
        lines.append(line)
    return lines


def parse_page(raw: str, pdf_page: int) -> tuple[dict, list[str]]:
    """Split one page into header metadata and body lines."""
    lines = _clean_lines(raw)
    meta = {"part": "", "effective": "", "page_label": ""}
    body: list[str] = []
    for i, line in enumerate(lines):
        if i < 6 and not meta["part"] and (m := _PART_RE.match(line)):
            meta["part"] = m.group(1).strip().rstrip(",")
            continue
        if i < 6 and not meta["effective"] and (m := _EFFECTIVE_RE.match(line)):
            meta["effective"] = m.group(1)
            continue
        if i < 6 and not meta["page_label"] and (m := _PAGE_RE.match(line)):
            meta["page_label"] = m.group(1)
            continue
        body.append(line)
    meta["part"] = re.sub(r"\s+", " ", meta["part"]) or f"PDF page {pdf_page}"
    return meta, body


def _line_windows(lines: list[tuple[str, str]], size: int, overlap: int) -> list[list[tuple[str, str]]]:
    """Group (line, clause) pairs into windows of about `size` chars with `overlap` chars of carry-over."""
    windows, current, length = [], [], 0
    for item in lines:
        if current and length + len(item[0]) > size:
            windows.append(current)
            carry, carried = [], 0
            for prev in reversed(current):
                if carried + len(prev[0]) > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev[0]) + 1
            current, length = carry, carried
        current.append(item)
        length += len(item[0]) + 1
    if current:
        windows.append(current)
    return windows


def chunk_pages(pages: list[str], size: int = 1400, overlap: int = 200, skip_front_matter: bool = True) -> list[Chunk]:
    chunks: list[Chunk] = []
    clause = ""
    last_part = ""
    for idx, raw in enumerate(pages, start=1):
        meta, body = parse_page(raw, idx)
        part = meta["part"]
        if skip_front_matter and re.match(r"(Table of Contents|Index|.*Title Page)", part, re.IGNORECASE):
            continue
        if part != last_part:
            clause, last_part = "", part
        rate = next((m for line in body[:6] if (m := _RATE_TITLE_RE.match(line))), None)
        if rate:
            clause = f"RS {rate.group(1)} {rate.group(2).strip().title()}"
        tagged: list[tuple[str, str]] = []
        for line in body:
            m = _CLAUSE_RE.match(line)
            if m and not rate:
                clause = f"{m.group(1)} {m.group(2).strip()}"
            tagged.append((line, clause))
        if sum(len(t[0]) for t in tagged) < 40:
            continue
        for n, window in enumerate(_line_windows(tagged, size, overlap)):
            chunks.append(
                Chunk(
                    id=f"p{idx:03d}-{n}",
                    part=part,
                    clause=window[0][1],
                    page_label=meta["page_label"],
                    pdf_page=idx,
                    effective=meta["effective"],
                    text="\n".join(t[0] for t in window).strip(),
                )
            )
    return chunks


def read_pdf(path: Path) -> list[str]:
    import logging

    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    return [page.extract_text() or "" for page in PdfReader(str(path)).pages]


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
