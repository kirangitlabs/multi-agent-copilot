"""Download 10-K HTML filings, SEC XBRL financials, and yfinance market data."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from copilot.config import DEFAULT_TICKERS, Settings
from copilot.data.market_client import fetch_company_profile, fetch_stock_prices
from copilot.data.sec_client import SecEdgarClient, extract_annual_financials


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download SEC 10-K HTML filings and structured financial datasets."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="List of stock tickers to download.",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=3,
        help="Number of recent fiscal years per company (default: 3).",
    )
    parser.add_argument(
        "--skip-html",
        action="store_true",
        help="Skip downloading 10-K HTML filings.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing downloaded files.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the data acquisition pipeline and write results/data_manifest.json."""
    args = parse_args()
    settings = Settings()
    user_agent = settings.require_sec_user_agent()

    tickers = [t.upper() for t in args.tickers]
    raw_dir = settings.raw_data_dir
    html_dir = raw_dir / "10k"
    structured_dir = raw_dir / "structured"
    structured_dir.mkdir(parents=True, exist_ok=True)
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    company_rows: list[dict[str, object]] = []
    financial_rows: list[dict[str, object]] = []
    price_frames: list[pd.DataFrame] = []
    filing_manifest: list[dict[str, object]] = []

    with SecEdgarClient(
        user_agent=user_agent,
        rate_limit_per_sec=settings.sec_rate_limit_per_sec,
    ) as sec:
        print("Fetching SEC ticker-to-CIK mapping...")
        ticker_to_cik = sec.fetch_ticker_to_cik()

        for ticker in tickers:
            cik = ticker_to_cik.get(ticker)
            if not cik:
                print(f"[WARN] CIK not found for {ticker}, skipping SEC data.")
                continue

            print(f"[{ticker}] CIK={cik} — fetching 10-K metadata...")
            filings = sec.fetch_10k_filings(ticker=ticker, cik=cik, count=args.years)

            for filing in filings:
                saved_path: Path | None = None
                if not args.skip_html:
                    saved_path = sec.download_filing_html(
                        filing=filing,
                        output_dir=html_dir,
                        overwrite=args.overwrite,
                    )
                filing_manifest.append(
                    {
                        **asdict(filing),
                        "local_path": str(saved_path) if saved_path else None,
                        "size_bytes": saved_path.stat().st_size if saved_path else None,
                    }
                )

            print(f"[{ticker}] Fetching SEC XBRL companyfacts...")
            facts = sec.fetch_company_facts(cik=cik)
            fin_records = extract_annual_financials(
                ticker=ticker,
                cik=cik,
                company_facts=facts,
                years=args.years,
            )
            for rec in fin_records:
                financial_rows.append(asdict(rec))

            print(f"[{ticker}] Fetching yfinance profile and stock prices...")
            profile = fetch_company_profile(ticker)
            company_rows.append(asdict(profile))

            prices_df = fetch_stock_prices(ticker, period=f"{max(args.years, 1)}y", interval="1d")
            if not prices_df.empty:
                price_frames.append(prices_df)

    companies_df = pd.DataFrame(company_rows)
    financials_df = pd.DataFrame(financial_rows)
    prices_all_df = (
        pd.concat(price_frames, ignore_index=True)
        if price_frames
        else pd.DataFrame(columns=["ticker", "date", "open", "high", "low", "close", "volume"])
    )

    companies_path = structured_dir / "companies.csv"
    financials_path = structured_dir / "financials.csv"
    prices_path = structured_dir / "stock_prices.csv"

    companies_df.to_csv(companies_path, index=False)
    financials_df.to_csv(financials_path, index=False)
    prices_all_df.to_csv(prices_path, index=False)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tickers": tickers,
        "years_requested": args.years,
        "counts": {
            "html_filings": len([f for f in filing_manifest if f["local_path"] is not None]),
            "companies_rows": len(companies_df),
            "financials_rows": len(financials_df),
            "stock_prices_rows": len(prices_all_df),
        },
        "files": {
            "companies_csv": str(companies_path),
            "financials_csv": str(financials_path),
            "stock_prices_csv": str(prices_path),
        },
        "filings": filing_manifest,
    }
    manifest_path = settings.results_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nDownload complete:")
    print(f"  10-K HTML filings : {manifest['counts']['html_filings']}")
    print(f"  companies.csv     : {manifest['counts']['companies_rows']} rows")
    print(f"  financials.csv    : {manifest['counts']['financials_rows']} rows")
    print(f"  stock_prices.csv  : {manifest['counts']['stock_prices_rows']} rows")
    print(f"  Manifest saved to : {manifest_path}")


if __name__ == "__main__":
    main()
