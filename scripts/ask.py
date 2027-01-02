"""CLI entry point to ask the Multi-Agent Research and Analytics Copilot a question."""

from __future__ import annotations

import argparse
import json

from copilot.agents import create_copilot_from_settings
from copilot.config import Settings


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Ask the Multi-Agent Copilot a question.")
    parser.add_argument("question", type=str, help="Natural language financial analysis question.")
    parser.add_argument(
        "--ticker", action="append", default=[], help="Optional ticker filter (repeatable)."
    )
    parser.add_argument(
        "--fiscal-year", type=int, default=None, help="Optional fiscal year filter."
    )
    parser.add_argument(
        "--json", action="store_true", dest="as_json", help="Print raw JSON output."
    )
    return parser.parse_args()


def main() -> None:
    """Invoke the compiled LangGraph workflow and display results."""
    args = parse_args()
    settings = Settings()
    graph, provider = create_copilot_from_settings(settings)
    result = graph.invoke(
        {
            "question": args.question,
            "filter_tickers": [t.upper() for t in args.ticker],
            "filter_fiscal_year": args.fiscal_year,
            "trace": [],
        }
    )

    if args.as_json:
        print(json.dumps(result, indent=2, default=str))
        return

    print(
        f"\n=== Provider: {provider} | Route: {result.get('route')} ({result.get('route_method')}) ==="
    )
    print(f"Rationale: {result.get('route_rationale')}")
    sql_res = result.get("sql_result")
    if sql_res:
        print(f"\n--- SQL ({sql_res.get('row_count', 0)} rows) ---")
        print(sql_res.get("sql", ""))
        if sql_res.get("error"):
            print(f"SQL ERROR: {sql_res['error']}")

    rag_hits = result.get("rag_results") or []
    if rag_hits:
        print(f"\n--- 10-K Chunks Retrieved: {len(rag_hits)} ---")
        for hit in rag_hits[:3]:
            print(f"  {hit.get('citation')} score={hit.get('score')} file={hit.get('source_file')}")

    print(
        f"\n--- Critic: approved={result.get('critic_approved')} "
        f"score={result.get('critic_score')} method={result.get('critic_method')} ---"
    )
    print("\n=== Answer ===")
    print(result.get("final_answer", ""))


if __name__ == "__main__":
    main()
