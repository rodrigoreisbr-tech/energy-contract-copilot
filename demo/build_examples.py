"""Build demo/examples.json from the latest eval run, so the demo shows real, judged answers at zero cost.

Run after `copilot eval`:  python demo/build_examples.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PICK = ["q01", "q05", "q13", "q17", "q22", "q28", "q30", "q33"]


def main() -> None:
    run = json.loads((ROOT / "evals/results/latest.json").read_text())
    chunks = {}
    for line in (ROOT / "data/index/chunks.jsonl").read_text().splitlines():
        c = json.loads(line)
        chunks[c["id"]] = c
    rows = {r["id"]: r for r in run["rows"]}
    examples = []
    for qid in PICK:
        r = rows[qid]
        cites = []
        for cid in r.get("citations", []):
            c = chunks[cid]
            where = f"{c['part']}, page {c['page_label']}" if c["page_label"] else c["part"]
            if c["clause"]:
                where += f", clause {c['clause']}"
            cites.append({"id": cid, "source": f"{where} (PDF p. {c['pdf_page']})",
                          "pdf_page": c["pdf_page"], "effective": c["effective"]})
        examples.append({
            "id": qid, "category": r["category"], "question": r["question"], "answer": r["answer"],
            "covered": r["covered"], "citations": cites, "latency_ms": r["latency_ms"],
            "cost_usd": r["cost_usd"], "attempts": r.get("attempts", 1),
            "judge": r.get("correctness") or ("correct refusal" if r.get("abstention_ok") else ""),
        })
    out = {"run_at": run["summary"]["run_at"], "summary": run["summary"], "examples": examples}
    (ROOT / "demo/examples.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"{len(examples)} examples written")


if __name__ == "__main__":
    main()
