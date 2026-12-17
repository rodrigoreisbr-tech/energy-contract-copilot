"""Command line: copilot ingest | ask | eval | mcp"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="copilot", description="Grounded Q&A over the BC Hydro Electric Tariff")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="download the tariff PDF, chunk it and build the index")
    p_ing.add_argument("--pdf", type=Path, help="use a local copy of the PDF instead of downloading it")
    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    p_eval = sub.add_parser("eval", help="run the evaluation set")
    p_eval.add_argument("--limit", type=int)
    sub.add_parser("mcp", help="run the MCP server on stdio")
    args = parser.parse_args(argv)

    import logging

    logging.getLogger("httpx").setLevel(logging.WARNING)

    from .config import Settings

    settings = Settings()
    if args.cmd == "ingest":
        from .store import build_index

        print(json.dumps(build_index(settings, args.pdf), indent=2))
    elif args.cmd == "ask":
        from .agent import Copilot
        from .store import load_index

        result = Copilot(load_index(settings), settings).ask(args.question)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(result.answer)
            for c in result.citations:
                print(f"  [{c['id']}] {c['source']} (effective {c['effective']})")
            print(f"\n{result.latency_ms} ms | US$ {result.cost_usd:.5f} | {result.attempts} retrieval pass(es)")
    elif args.cmd == "eval":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from evals.run import run

        run(settings, limit=args.limit)
    elif args.cmd == "mcp":
        from .mcp_server import main as serve

        serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
