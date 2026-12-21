"""Parse 10-K HTML filings, validate sections, chunk, and index into Qdrant."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from copilot.config import Settings
from copilot.ingest.chunker import (
    DocumentChunk,
    chunk_filing_with_stats,
    compute_chunk_stats,
)
from copilot.ingest.html_parser import DEFAULT_MIN_SECTION_CHARS, FilingParseResult, parse_10k_file
from copilot.ingest.vector_store import HybridVectorStore


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Parse and index 10-K HTML filings into Qdrant.")
    parser.add_argument(
        "--min-section-chars",
        type=int,
        default=DEFAULT_MIN_SECTION_CHARS,
        help="Minimum character count required per target 10-K section.",
    )
    parser.add_argument("--chunk-size", type=int, default=1500, help="Chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in characters.")
    return parser.parse_args()


def main() -> None:
    """Parse 10-Ks, validate sections/sentinels/duplicates, and upsert chunks to Qdrant."""
    args = parse_args()
    settings = Settings()
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = settings.results_dir / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    companies_df = pd.read_csv(settings.raw_data_dir / "structured" / "companies.csv")
    company_names = dict(zip(companies_df["ticker"], companies_df["name"], strict=True))

    filings = [f for f in manifest["filings"] if f.get("local_path")]
    parsed_results: list[FilingParseResult] = []
    filing_reports: list[dict[str, object]] = []

    print(f"Parsing {len(filings)} 10-K HTML filings (min_section_chars={args.min_section_chars})...")
    for item in filings:
        path = Path(item["local_path"])
        res = parse_10k_file(
            path=path,
            ticker=item["ticker"],
            fiscal_year=int(item["fiscal_year"]),
            report_date=str(item["report_date"]),
            min_section_chars=args.min_section_chars,
        )
        parsed_results.append(res)
        status = "PASS" if res.passed else "FAIL"
        print(
            f"  [{status}] {res.ticker} FY{res.fiscal_year} ({res.report_date}) "
            f"dup={res.duplicate_rate}: {res.char_counts}"
        )
        filing_reports.append(
            {
                "ticker": res.ticker,
                "fiscal_year": res.fiscal_year,
                "report_date": res.report_date,
                "source_file": res.source_file,
                "passed": res.passed,
                "missing_or_short": res.missing_or_short,
                "max_length_warnings": res.max_length_warnings,
                "sentinel_hits": res.sentinel_hits,
                "duplicate_rate": res.duplicate_rate,
                "waivers_applied": res.waivers_applied,
                "char_counts": res.char_counts,
            }
        )

    failed_filings = [r for r in filing_reports if not r["passed"]]
    report_path = settings.results_dir / "ingest_report.json"

    if failed_filings:
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "FAILED_VALIDATION",
            "min_section_chars": args.min_section_chars,
            "filings_total": len(filing_reports),
            "filings_failed": len(failed_filings),
            "failed_details": failed_filings,
            "filings": filing_reports,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"\n[ERROR] {len(failed_filings)} filing(s) failed validation. "
            f"See {report_path}. Stopping without ingesting."
        )
        sys.exit(1)

    store = HybridVectorStore(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        collection_name=settings.qdrant_collection,
        embedding_model=settings.embedding_model,
        sparse_model=settings.sparse_model,
    )
    store.ensure_collection()

    all_chunks: list[DocumentChunk] = []
    agg_counts = {"dropped_numeric": 0, "merged_short": 0, "dropped_short": 0}
    t0 = time.perf_counter()

    for res, rep in zip(parsed_results, filing_reports, strict=True):
        company_name = str(company_names.get(res.ticker, res.ticker))
        chunks, c_counts = chunk_filing_with_stats(
            parsed=res,
            company_name=company_name,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        for k in agg_counts:
            agg_counts[k] += c_counts[k]

        store.delete_filing_points(ticker=res.ticker, fiscal_year=res.fiscal_year)
        upserted = store.upsert_chunks(chunks)
        rep["chunk_count"] = upserted
        all_chunks.extend(chunks)
        print(f"  Indexed {upserted} chunks for {res.ticker} FY{res.fiscal_year}")

    elapsed = round(time.perf_counter() - t0, 2)
    points_count = store.count_points()
    dist = compute_chunk_stats(
        all_chunks,
        dropped_numeric=agg_counts["dropped_numeric"],
        merged_short=agg_counts["merged_short"],
        dropped_short=agg_counts["dropped_short"],
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "SUCCESS",
        "collection": settings.qdrant_collection,
        "embedding_model": settings.embedding_model,
        "sparse_model": settings.sparse_model,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "min_section_chars": args.min_section_chars,
        "filings_total": len(filing_reports),
        "filings_failed": 0,
        "total_chunks_upserted": dist.total_chunks,
        "qdrant_points_count": points_count,
        "embed_and_upsert_seconds": elapsed,
        "chunk_stats": {
            "dropped_numeric_chunks": dist.dropped_numeric_chunks,
            "merged_short_chunks": dist.merged_short_chunks,
            "dropped_short_chunks": dist.dropped_short_chunks,
            "min_chars": dist.min_chars,
            "median_chars": dist.median_chars,
            "p95_chars": dist.p95_chars,
            "max_chars": dist.max_chars,
        },
        "filings": filing_reports,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nIngestion complete:")
    print(f"  Filings parsed       : {len(filing_reports)}")
    print(f"  Total chunks         : {dist.total_chunks}")
    print(f"  Qdrant points count  : {points_count}")
    print(f"  Chunk len (min/med/p95/max): {dist.min_chars}/{dist.median_chars}/{dist.p95_chars}/{dist.max_chars}")
    print(f"  Dropped numeric/short: {dist.dropped_numeric_chunks}/{dist.dropped_short_chunks} (merged: {dist.merged_short_chunks})")
    print(f"  Embed + upsert time  : {elapsed}s")
    print(f"  Report saved to      : {report_path}")


if __name__ == "__main__":
    main()
