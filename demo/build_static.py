"""Build a zero-dependency static demo (docs/index.html) from demo/examples.json.

Served by GitHub Pages (main branch, /docs) and by a static Hugging Face Space.
Run after demo/build_examples.py:  python demo/build_static.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_URL = ("https://www.bchydro.com/content/dam/BCHydro/customer-portal/documents/corporate/"
           "tariff-filings/electric-tariff/bchydro-electric-tariff.pdf")
REPO_URL = "https://github.com/rodrigoreisbr-tech/energy-contract-copilot"

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Energy Contract Copilot: grounded answers over the BC Hydro Electric Tariff</title>
<meta name="description" content="LangGraph agent that answers questions about the BC Hydro Electric Tariff with a citation for every claim and a refusal when the document does not say. Recorded answers from the latest evaluation run.">
<style>
:root{--bg:#f7f8fa;--card:#fff;--text:#14171f;--muted:#5b6474;--line:#e3e6ec;--accent:#4f46e5;--ok:#0f7b4f;--warn:#a15c07;--chip:#eef0f6}
@media (prefers-color-scheme:dark){:root{--bg:#0d1017;--card:#161a23;--text:#e8ebf1;--muted:#9aa3b2;--line:#262c38;--accent:#818cf8;--ok:#34d399;--warn:#fbbf24;--chip:#1f2430}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:860px;margin:0 auto;padding:40px 20px 60px}
h1{font-size:28px;margin:0 0 8px}
p.lead{color:var(--muted);margin:0 0 20px}
a{color:var(--accent)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:0 0 28px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.stat b{display:block;font-size:22px}
.stat span{color:var(--muted);font-size:13px}
h2{font-size:15px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:0 0 10px}
.qs{display:flex;flex-direction:column;gap:8px;margin:0 0 24px}
button.q{all:unset;cursor:pointer;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
button.q:hover,button.q:focus-visible{border-color:var(--accent)}
button.q[aria-pressed=true]{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
button.q small{display:inline-block;margin-right:8px;padding:1px 8px;border-radius:99px;background:var(--chip);color:var(--muted);font-size:12px}
.answer{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;min-height:120px}
.answer .q{font-weight:600;margin:0 0 10px}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:2px 9px;border-radius:99px;margin-bottom:10px}
.badge.ok{color:var(--ok);border:1px solid var(--ok)}
.badge.no{color:var(--warn);border:1px solid var(--warn)}
.answer ul{padding-left:20px;margin:8px 0}
.answer code{background:var(--chip);padding:1px 6px;border-radius:5px;font-size:13px}
.meta{color:var(--muted);font-size:13px;margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
footer{color:var(--muted);font-size:14px;margin-top:32px}
</style>
</head>
<body>
<main>
<h1>Energy Contract Copilot</h1>
<p class="lead">Grounded answers about the <b>BC Hydro Electric Tariff</b> (261 pages, approved by the BC Utilities Commission). Every claim cites a clause and page, and the agent refuses when the tariff does not cover the question. The answers below were recorded in the evaluation run of __RUN_AT__ and graded by an LLM judge.</p>
<div class="stats">
<div class="stat"><b>__CORRECT__%</b><span>correct answers</span></div>
<div class="stat"><b>__GROUNDED__%</b><span>claims grounded in the cited passage</span></div>
<div class="stat"><b>__REFUSAL__%</b><span>correct refusals</span></div>
<div class="stat"><b>__P50__ s</b><span>median latency</span></div>
<div class="stat"><b>US$ __COST__</b><span>cost per question</span></div>
</div>
<h2>Pick a question</h2>
<div class="qs" id="qs"></div>
<section class="answer" id="answer" aria-live="polite"></section>
<footer>LangGraph agent: hybrid retrieval (BM25 + embeddings), evidence grading, at most one query rewrite, citations verified in code. Code, tests, MCP server and the full evaluation: <a href="__REPO__">GitHub</a>. To ask any question, run it locally.</footer>
</main>
<script>
const DATA = __DATA__;
const PDF = "__PDF__";
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const qs = document.getElementById("qs"), out = document.getElementById("answer");
function show(i){
  const e = DATA[i];
  qs.querySelectorAll("button").forEach((b,j)=>b.setAttribute("aria-pressed", j===i));
  let h = `<p class="q">${esc(e.question)}</p>`;
  if (e.covered){
    h += `<span class="badge ok">Answered with citations</span><p>${esc(e.answer)}</p><b>Sources</b><ul>`;
    for (const c of e.citations) h += `<li><code>${esc(c.id)}</code> <a href="${PDF}#page=${c.pdf_page}" target="_blank" rel="noopener">${esc(c.source)}</a> · effective ${esc(c.effective)}</li>`;
    h += "</ul>";
  } else {
    h += `<span class="badge no">Refused</span><p>${esc(e.answer)}</p><p>No passage supports an answer, so the agent says so instead of guessing.</p>`;
  }
  h += `<div class="meta">Judge: ${esc(e.judge)} · ${(e.latency_ms/1000).toFixed(1)} s · US$ ${e.cost_usd.toFixed(5)} · ${e.attempts} retrieval pass(es)</div>`;
  out.innerHTML = h;
}
DATA.forEach((e,i)=>{
  const b = document.createElement("button");
  b.className = "q"; b.type = "button";
  b.innerHTML = `<small>${esc(e.category.replaceAll("_"," "))}</small>${esc(e.question)}`;
  b.onclick = () => show(i);
  qs.appendChild(b);
});
show(0);
</script>
</body>
</html>
"""


def main() -> None:
    data = json.loads((ROOT / "demo/examples.json").read_text())
    s = data["summary"]
    html = (TEMPLATE
            .replace("__RUN_AT__", data["run_at"])
            .replace("__CORRECT__", f"{s['correct'] * 100:.0f}")
            .replace("__GROUNDED__", f"{s['grounded'] * 100:.0f}")
            .replace("__REFUSAL__", f"{s['correct_abstention'] * 100:.0f}")
            .replace("__P50__", f"{s['latency_p50_ms'] / 1000:.1f}")
            .replace("__COST__", f"{s['cost_per_question_usd']:.4f}")
            .replace("__REPO__", REPO_URL)
            .replace("__PDF__", PDF_URL)
            .replace("__DATA__", json.dumps(data["examples"], ensure_ascii=False).replace("</", "<\\/")))
    (ROOT / "docs/index.html").write_text(html)
    print("docs/index.html written")


if __name__ == "__main__":
    main()
