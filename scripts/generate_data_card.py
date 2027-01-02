"""Generate docs/data_card.md from the actual downloaded dataset."""

from __future__ import annotations

import json

import pandas as pd

from copilot.config import Settings


def _format_schema_table(df: pd.DataFrame) -> str:
    """Format DataFrame columns and dtypes as a Markdown table."""
    lines = ["| Column | Dtype | Non-Null Count |", "|---|---|---|"]
    for col in df.columns:
        lines.append(f"| `{col}` | `{df[col].dtype}` | {int(df[col].notna().sum())} |")
    return "\n".join(lines)


def build_data_card(
    manifest: dict[str, object],
    companies: pd.DataFrame,
    financials: pd.DataFrame,
    prices: pd.DataFrame,
) -> str:
    """Build the Markdown content for docs/data_card.md."""
    counts = manifest["counts"]  # type: ignore[index]
    filings = manifest["filings"]  # type: ignore[index]

    fy_summary_lines = [
        "| Ticker | Name | Sector | Fiscal Years (XBRL) | Period Ends | 10-K HTML Files |",
        "|---|---|---|---|---|---|",
    ]
    for _, row in companies.iterrows():
        ticker = str(row["ticker"])
        comp_fin = financials[financials["ticker"] == ticker].sort_values("fiscal_year")
        fys = ", ".join(str(int(y)) for y in comp_fin["fiscal_year"].tolist())
        ends = ", ".join(str(d) for d in comp_fin["period_end"].tolist())
        html_count = sum(
            1
            for f in filings
            if f["ticker"] == ticker and f.get("local_path")  # type: ignore[attr-defined]
        )
        fy_summary_lines.append(
            f"| {ticker} | {row['name']} | {row['sector']} | {fys or 'N/A'} | {ends or 'N/A'} | {html_count} |"
        )
    fy_table = "\n".join(fy_summary_lines)

    # Determine common fiscal years present in financials.csv for grounded SQL questions
    year_counts = financials["fiscal_year"].value_counts().sort_index(ascending=False)
    common_years = [int(y) for y, c in year_counts.items() if c >= 5]
    y_latest = common_years[0] if common_years else int(financials["fiscal_year"].max())
    y_prev = common_years[1] if len(common_years) > 1 else y_latest - 1

    min_price_date = str(prices["date"].min()) if not prices.empty else "N/A"
    max_price_date = str(prices["date"].max()) if not prices.empty else "N/A"

    return f"""# Dataset Card: Public-Company Financial Analysis

Generated automatically by `scripts/generate_data_card.py` from `results/data_manifest.json` and `data/raw/structured/*.csv`.

## 1. Sources & Licenses
- **SEC EDGAR 10-K Filings (HTML)**: Downloaded from `https://www.sec.gov/Archives/edgar/data/` via SEC Submissions API (`data.sec.gov`). Public domain U.S. government filings (no copyright restrictions). **Note:** Filings are stored as raw **HTML** (not PDF); Phase 2 will parse and chunk the HTML sections.
- **SEC EDGAR XBRL `companyfacts`**: Downloaded from `https://data.sec.gov/api/xbrl/companyfacts/`. Primary source for `financials.csv` so all reported figures match the official 10-K filings. Public domain.
- **Yahoo Finance (`yfinance`)**: Used **only** for `companies.csv` (company metadata) and `stock_prices.csv` (historical daily OHLCV from `{min_price_date}` to `{max_price_date}`). Provided for personal/educational portfolio research use.

## 2. Fiscal Year Alignment Note
> **Important:** Fiscal years differ by company. For example, banks (`JPM`, `BAC`, `GS`) and `AMZN`/`PFE`/`JNJ`/`UNH` typically end in December, `MSFT` ends in June, `AAPL` ends in September, and `WMT` ends in January. Always check `period_end` alongside `fiscal_year` when comparing cross-company periods.

## 3. Dataset Inventory & Row Counts
- **10-K HTML Filings**: {counts["html_filings"]} files under `data/raw/10k/{{TICKER}}/`
- **`companies.csv`**: {len(companies)} rows
- **`financials.csv`**: {len(financials)} rows
- **`stock_prices.csv`**: {len(prices)} rows (`{min_price_date}` to `{max_price_date}`)

### Company & Fiscal Year Coverage
{fy_table}

## 4. Table Schemas

### `companies.csv` ({len(companies)} rows)
{_format_schema_table(companies)}

### `financials.csv` ({len(financials)} rows)
{_format_schema_table(financials)}

### `stock_prices.csv` ({len(prices)} rows)
{_format_schema_table(prices)}

---

## 5. Benchmark Questions (30 Total)

### Documents-Only (RAG over 10-K HTML) — 10 Questions
1. What are JPMorgan Chase's (`JPM`) main risk factors described in its latest 10-K?
2. How does Apple (`AAPL`) describe its supply chain and manufacturing concentration risks in its latest 10-K?
3. What cybersecurity governance and risk management processes does Microsoft (`MSFT`) disclose in its latest 10-K?
4. How does Amazon (`AMZN`) describe competition in its AWS cloud segment in its latest 10-K?
5. What regulatory capital requirements and stress-test risks does Bank of America (`BAC`) highlight in its latest 10-K?
6. How does Goldman Sachs (`GS`) describe its business segments and revenue model in Item 1 of its latest 10-K?
7. What patent expiration and pipeline risks does Pfizer (`PFE`) disclose in its latest 10-K?
8. How does Walmart (`WMT`) describe its e-commerce and omnichannel strategy in its latest 10-K?
9. What litigation or product liability contingencies does Johnson & Johnson (`JNJ`) report in its latest 10-K?
10. How does UnitedHealth Group (`UNH`) describe medical cost trend and regulatory risks in its latest 10-K?

### Database-Only (Text-to-SQL over PostgreSQL) — 10 Questions
1. Which company had the highest net income in fiscal year {y_latest}?
2. Which company had the highest revenue growth (percentage) from {y_prev} to {y_latest}?
3. List all companies in the Financials sector along with their total assets and total liabilities in {y_latest}.
4. Which company had the largest percentage drop in net income from {y_prev} to {y_latest}?
5. Rank all 10 companies by diluted EPS (`eps_diluted`) in {y_latest} from highest to lowest.
6. What was the average closing stock price and total trading volume for `AAPL` in {y_latest}?
7. Which Healthcare company (`PFE`, `JNJ`, `UNH`) had the highest revenue per employee (using `financials.revenue` for {y_latest} and `companies.employees`)?
8. Which stock had the highest single-day closing price gain (percentage) in `stock_prices`?
9. What is the debt-to-assets ratio (`total_liabilities / total_assets`) for each company in {y_latest}?
10. Which 3 companies had the highest net profit margin (`net_income / revenue`) in {y_latest}?

### Hybrid (Both RAG + SQL) — 10 Questions
1. Which bank (`JPM`, `BAC`, `GS`) had the biggest drop (or smallest growth) in net income between {y_prev} and {y_latest}, and what reasons does its 10-K give?
2. Which company had the highest revenue in {y_latest}, and what key growth drivers does its 10-K MD&A highlight?
3. Compare the {y_latest} net profit margins of `AAPL` and `MSFT` from the database, and summarize how each company explains its margin performance in its 10-K.
4. Which Healthcare company saw the steepest decline in net income from {y_prev} to {y_latest}, and what operational or product factors does its 10-K cite?
5. Find the company with the highest `total_liabilities / total_assets` ratio in {y_latest}, and explain its capital structure and leverage risks from its 10-K.
6. Which Retail/Consumer company (`AMZN`, `WMT`) had faster revenue growth from {y_prev} to {y_latest}, and what strategic initiatives does its 10-K credit?
7. Identify the company with the largest stock price drawdown in `stock_prices` during {y_latest}, and check what macro or company-specific risks its 10-K warns about.
8. Which company had the highest diluted EPS growth from {y_prev} to {y_latest}, and what does its 10-K say about share repurchases or earnings drivers?
9. Compare `JPM` and `BAC` by {y_latest} total assets in SQL, and summarize how their 10-Ks describe interest rate sensitivity.
10. Which Technology company (`AAPL`, `MSFT`) had higher R&D or AI investment emphasis in its latest 10-K, and how did its net income change from {y_prev} to {y_latest}?
"""


def main() -> None:
    """Load downloaded data and write docs/data_card.md."""
    settings = Settings()
    manifest_path = settings.results_dir / "data_manifest.json"
    structured_dir = settings.raw_data_dir / "structured"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    companies = pd.read_csv(structured_dir / "companies.csv")
    financials = pd.read_csv(structured_dir / "financials.csv")
    prices = pd.read_csv(structured_dir / "stock_prices.csv")

    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    card_path = settings.docs_dir / "data_card.md"
    card_path.write_text(
        build_data_card(manifest, companies, financials, prices),
        encoding="utf-8",
    )
    print(f"Data card written to {card_path}")


if __name__ == "__main__":
    main()
