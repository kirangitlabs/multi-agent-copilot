# Dataset Card: Public-Company Financial Analysis

Generated automatically by `scripts/generate_data_card.py` from `results/data_manifest.json` and `data/raw/structured/*.csv`.

## 1. Sources & Licenses
- **SEC EDGAR 10-K Filings (HTML)**: Downloaded from `https://www.sec.gov/Archives/edgar/data/` via SEC Submissions API (`data.sec.gov`). Public domain U.S. government filings (no copyright restrictions). **Note:** Filings are stored as raw **HTML** (not PDF); Phase 2 will parse and chunk the HTML sections.
- **SEC EDGAR XBRL `companyfacts`**: Downloaded from `https://data.sec.gov/api/xbrl/companyfacts/`. Primary source for `financials.csv` so all reported figures match the official 10-K filings. Public domain.
- **Yahoo Finance (`yfinance`)**: Used **only** for `companies.csv` (company metadata) and `stock_prices.csv` (historical daily OHLCV from `2023-12-21` to `2026-12-21`). Provided for personal/educational portfolio research use.

## 2. Fiscal Year Alignment Note
> **Important:** Fiscal years differ by company. For example, banks (`JPM`, `BAC`, `GS`) and `AMZN`/`PFE`/`JNJ`/`UNH` typically end in December, `MSFT` ends in June, `AAPL` ends in September, and `WMT` ends in January. Always check `period_end` alongside `fiscal_year` when comparing cross-company periods.

## 3. Dataset Inventory & Row Counts
- **10-K HTML Filings**: 30 files under `data/raw/10k/{TICKER}/`
- **`companies.csv`**: 10 rows
- **`financials.csv`**: 30 rows
- **`stock_prices.csv`**: 7520 rows (`2023-12-21` to `2026-12-21`)

### Company & Fiscal Year Coverage
| Ticker | Name | Sector | Fiscal Years (XBRL) | Period Ends | 10-K HTML Files |
|---|---|---|---|---|---|
| JPM | JPMorgan Chase & Co. | Financial Services | 2023, 2024, 2025 | 2023-12-31, 2024-12-31, 2025-12-31 | 3 |
| BAC | Bank of America Corporation | Financial Services | 2023, 2024, 2025 | 2023-12-31, 2024-12-31, 2025-12-31 | 3 |
| GS | The Goldman Sachs Group, Inc. | Financial Services | 2023, 2024, 2025 | 2023-12-31, 2024-12-31, 2025-12-31 | 3 |
| AAPL | Apple Inc. | Technology | 2024, 2025, 2026 | 2024-09-28, 2025-09-27, 2026-09-26 | 3 |
| MSFT | Microsoft Corporation | Technology | 2024, 2025, 2026 | 2024-06-30, 2025-06-30, 2026-06-30 | 3 |
| AMZN | Amazon.com, Inc. | Consumer Cyclical | 2023, 2024, 2025 | 2023-12-31, 2024-12-31, 2025-12-31 | 3 |
| WMT | Walmart Inc. | Consumer Defensive | 2024, 2025, 2026 | 2024-01-31, 2025-01-31, 2026-01-31 | 3 |
| PFE | Pfizer Inc. | Healthcare | 2023, 2024, 2025 | 2023-12-31, 2024-12-31, 2025-12-31 | 3 |
| JNJ | Johnson & Johnson | Healthcare | 2023, 2024, 2025 | 2023-12-31, 2024-12-29, 2025-12-28 | 3 |
| UNH | UnitedHealth Group Incorporated | Healthcare | 2023, 2024, 2025 | 2023-12-31, 2024-12-31, 2025-12-31 | 3 |

## 4. Table Schemas

### `companies.csv` (10 rows)
| Column | Dtype | Non-Null Count |
|---|---|---|
| `ticker` | `str` | 10 |
| `name` | `str` | 10 |
| `sector` | `str` | 10 |
| `industry` | `str` | 10 |
| `hq_city` | `str` | 10 |
| `hq_state` | `str` | 10 |
| `hq_country` | `str` | 10 |
| `employees` | `int64` | 10 |

### `financials.csv` (30 rows)
| Column | Dtype | Non-Null Count |
|---|---|---|
| `ticker` | `str` | 30 |
| `cik` | `int64` | 30 |
| `fiscal_year` | `int64` | 30 |
| `period_end` | `str` | 30 |
| `filed_date` | `str` | 30 |
| `revenue` | `float64` | 30 |
| `net_income` | `float64` | 30 |
| `total_assets` | `float64` | 30 |
| `total_liabilities` | `float64` | 30 |
| `eps_diluted` | `float64` | 30 |

### `stock_prices.csv` (7520 rows)
| Column | Dtype | Non-Null Count |
|---|---|---|
| `ticker` | `str` | 7520 |
| `date` | `str` | 7520 |
| `open` | `float64` | 7520 |
| `high` | `float64` | 7520 |
| `low` | `float64` | 7520 |
| `close` | `float64` | 7520 |
| `volume` | `int64` | 7520 |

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
1. Which company had the highest net income in fiscal year 2025?
2. Which company had the highest revenue growth (percentage) from 2024 to 2025?
3. List all companies in the Financials sector along with their total assets and total liabilities in 2025.
4. Which company had the largest percentage drop in net income from 2024 to 2025?
5. Rank all 10 companies by diluted EPS (`eps_diluted`) in 2025 from highest to lowest.
6. What was the average closing stock price and total trading volume for `AAPL` in 2025?
7. Which Healthcare company (`PFE`, `JNJ`, `UNH`) had the highest revenue per employee (using `financials.revenue` for 2025 and `companies.employees`)?
8. Which stock had the highest single-day closing price gain (percentage) in `stock_prices`?
9. What is the debt-to-assets ratio (`total_liabilities / total_assets`) for each company in 2025?
10. Which 3 companies had the highest net profit margin (`net_income / revenue`) in 2025?

### Hybrid (Both RAG + SQL) — 10 Questions
1. Which bank (`JPM`, `BAC`, `GS`) had the biggest drop (or smallest growth) in net income between 2024 and 2025, and what reasons does its 10-K give?
2. Which company had the highest revenue in 2025, and what key growth drivers does its 10-K MD&A highlight?
3. Compare the 2025 net profit margins of `AAPL` and `MSFT` from the database, and summarize how each company explains its margin performance in its 10-K.
4. Which Healthcare company saw the steepest decline in net income from 2024 to 2025, and what operational or product factors does its 10-K cite?
5. Find the company with the highest `total_liabilities / total_assets` ratio in 2025, and explain its capital structure and leverage risks from its 10-K.
6. Which Retail/Consumer company (`AMZN`, `WMT`) had faster revenue growth from 2024 to 2025, and what strategic initiatives does its 10-K credit?
7. Identify the company with the largest stock price drawdown in `stock_prices` during 2025, and check what macro or company-specific risks its 10-K warns about.
8. Which company had the highest diluted EPS growth from 2024 to 2025, and what does its 10-K say about share repurchases or earnings drivers?
9. Compare `JPM` and `BAC` by 2025 total assets in SQL, and summarize how their 10-Ks describe interest rate sensitivity.
10. Which Technology company (`AAPL`, `MSFT`) had higher R&D or AI investment emphasis in its latest 10-K, and how did its net income change from 2024 to 2025?
