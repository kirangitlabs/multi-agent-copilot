"""Hybrid retrieval smoke test (not an accuracy benchmark) over Qdrant."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from copilot.config import Settings
from copilot.ingest.vector_store import HybridVectorStore

SMOKE_TEST_QUERIES: list[dict[str, object]] = [
    {
        "query": "JPMorgan credit risk factors",
        "filter_ticker": "JPM",
        "expected_ticker": "JPM",
        "acceptable_sections": ["Item 1A"],
        "expected_keywords": ["credit", "risk"],
    },
    {
        "query": "Apple supply chain manufacturing concentration risks",
        "filter_ticker": "AAPL",
        "expected_ticker": "AAPL",
        "acceptable_sections": ["Item 1A"],
        "expected_keywords": ["supply", "suppliers", "components", "manufacturing"],
    },
    {
        "query": "Microsoft Azure cloud revenue growth operating income",
        "filter_ticker": "MSFT",
        "expected_ticker": "MSFT",
        "acceptable_sections": ["Item 7"],
        "expected_keywords": ["cloud", "azure", "revenue", "operating"],
    },
    {
        "query": "Amazon Web Services AWS competition and cloud infrastructure",
        "filter_ticker": "AMZN",
        "expected_ticker": "AMZN",
        "acceptable_sections": ["Item 1", "Item 1A", "Item 7"],
        "expected_keywords": ["aws", "cloud", "competition", "technology"],
    },
    {
        "query": "Bank of America interest rate risk sensitivity net interest income",
        "filter_ticker": "BAC",
        "expected_ticker": "BAC",
        "acceptable_sections": ["Item 7", "Item 7A"],
        "expected_keywords": ["interest rate", "net interest", "sensitivity"],
    },
    {
        "query": "Goldman Sachs investment banking global banking markets business",
        "filter_ticker": "GS",
        "expected_ticker": "GS",
        "acceptable_sections": ["Item 1"],
        "expected_keywords": ["global banking", "markets", "investment banking"],
    },
    {
        "query": "Pfizer patent expiration oncology pipeline risks",
        "filter_ticker": "PFE",
        "expected_ticker": "PFE",
        "acceptable_sections": ["Item 1A", "Item 7"],
        "expected_keywords": ["patent", "oncology", "pipeline", "exclusivity"],
    },
    {
        "query": "Walmart e-commerce omnichannel comparable sales growth",
        "filter_ticker": "WMT",
        "expected_ticker": "WMT",
        "acceptable_sections": ["Item 7"],
        "expected_keywords": ["comparable sales", "ecommerce", "e-commerce", "omnichannel"],
    },
]


def main() -> None:
    """Execute the 8 smoke-test queries and save results/retrieval_check.json."""
    settings = Settings()
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    store = HybridVectorStore(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        collection_name=settings.qdrant_collection,
        embedding_model=settings.embedding_model,
        sparse_model=settings.sparse_model,
    )

    records: list[dict[str, object]] = []
    passed_count = 0

    for item in SMOKE_TEST_QUERIES:
        query = str(item["query"])
        ticker = str(item["filter_ticker"])
        expected_ticker = str(item["expected_ticker"])
        acceptable_sections = list(item["acceptable_sections"])  # type: ignore[arg-type]
        expected_keywords = [str(k).lower() for k in item["expected_keywords"]]  # type: ignore[attr-defined]

        results = store.hybrid_search(query=query, ticker=ticker, limit=5)
        top_sections = [r.section for r in results]
        combined_text = " ".join(r.text.lower() for r in results)

        ticker_match = all(r.ticker == expected_ticker for r in results) and len(results) > 0
        section_hit = any(sec in acceptable_sections for sec in top_sections)
        keyword_hits = [kw for kw in expected_keywords if kw in combined_text]
        keyword_hit = len(keyword_hits) > 0
        passed = ticker_match and section_hit and keyword_hit
        if passed:
            passed_count += 1

        print(
            f"[{'PASS' if passed else 'FAIL'}] {query!r} "
            f"(ticker={ticker}, sections={top_sections}, kw_hits={keyword_hits})"
        )

        records.append(
            {
                "query": query,
                "filter_ticker": ticker,
                "expected_ticker": expected_ticker,
                "acceptable_sections": acceptable_sections,
                "expected_keywords": expected_keywords,
                "ticker_match": ticker_match,
                "section_hit_at_5": section_hit,
                "keyword_hits_at_5": keyword_hits,
                "passed": passed,
                "results": [
                    {
                        "chunk_id": r.chunk_id,
                        "score": round(r.score, 4),
                        "ticker": r.ticker,
                        "fiscal_year": r.fiscal_year,
                        "section": r.section,
                        "source_file": r.source_file,
                        "snippet": r.text[:220],
                    }
                    for r in results
                ],
            }
        )

    output = {
        "kind": "smoke_test",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_queries": len(SMOKE_TEST_QUERIES),
        "passed": passed_count,
        "queries": records,
    }
    out_path = settings.results_dir / "retrieval_check.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSmoke test: {passed_count}/{len(SMOKE_TEST_QUERIES)} passed -> {out_path}")


if __name__ == "__main__":
    main()
