"""Deterministic read-only SQL templates used when no LLM API key is configured."""

from __future__ import annotations

import re
from collections.abc import Sequence

_TICKER_SAFE_RE = re.compile(r"^[A-Z0-9.\-]{1,10}$")


def _ticker_in_clause(tickers: Sequence[str] | None, column: str = "f.ticker") -> str:
    """Build a safe SQL IN-filter clause for validated uppercase ticker symbols."""
    safe = [t.upper() for t in (tickers or []) if _TICKER_SAFE_RE.match(t.upper())]
    if not safe:
        return ""
    quoted = ", ".join(f"'{t}'" for t in dict.fromkeys(safe))
    return f"AND {column} IN ({quoted})"


def _yoy_growth_sql(metric: str, alias: str, ticker_filter: str, order: str, max_rows: int) -> str:
    """Build a reusable 2024-to-2025 year-over-year percentage change query."""
    denom = f"NULLIF(ABS(f24.{metric}), 0)" if metric != "revenue" else f"NULLIF(f24.{metric}, 0)"
    return (
        f"SELECT f25.ticker, c.name, f24.{metric} AS {metric}_2024, f25.{metric} AS {metric}_2025, "
        f"ROUND(((f25.{metric} - f24.{metric}) / {denom}) * 100, 2) AS {alias} "
        "FROM financials f25 "
        "JOIN financials f24 ON f25.ticker = f24.ticker AND f24.fiscal_year = 2024 "
        "JOIN companies c ON c.ticker = f25.ticker "
        f"WHERE f25.fiscal_year = 2025 {ticker_filter} "
        f"ORDER BY {alias} {order} NULLS LAST LIMIT {int(max_rows)}"
    )


def _stock_summary_sql(year: int, ticker_filter: str, max_rows: int) -> str:
    """Build an annual stock price summary query."""
    return (
        "SELECT ticker, COUNT(*) AS trading_days, "
        "ROUND(AVG(close)::numeric, 2) AS avg_close, "
        "ROUND(MIN(close)::numeric, 2) AS min_close, "
        "ROUND(MAX(close)::numeric, 2) AS max_close, "
        "SUM(volume) AS total_volume "
        f"FROM stock_prices WHERE EXTRACT(YEAR FROM date) = {int(year)} {ticker_filter} "
        f"GROUP BY ticker ORDER BY avg_close DESC LIMIT {int(max_rows)}"
    )


def fallback_sql_for_question(
    question: str,
    tickers: Sequence[str] | None = None,
    fiscal_years: Sequence[int] | None = None,
    max_rows: int = 50,
) -> str:
    """Generate a deterministic read-only SQL query for common financial questions."""
    q = question.lower()
    year = int(fiscal_years[-1]) if fiscal_years else 2025
    lim = int(max_rows)
    f_filter = _ticker_in_clause(tickers, "f.ticker")
    f25_filter = _ticker_in_clause(tickers, "f25.ticker")

    if "revenue growth" in q or ("growth" in q and "revenue" in q):
        return _yoy_growth_sql("revenue", "revenue_growth_pct", f25_filter, "DESC", lim)

    if ("drop" in q or "decline" in q or "change" in q) and "net income" in q:
        return _yoy_growth_sql("net_income", "net_income_change_pct", f25_filter, "ASC", lim)

    if "eps" in q and "growth" in q:
        return _yoy_growth_sql("eps_diluted", "eps_growth_pct", f25_filter, "DESC", lim)

    if "eps" in q:
        return (
            "SELECT f.ticker, c.name, f.fiscal_year, f.eps_diluted "
            "FROM financials f JOIN companies c ON c.ticker = f.ticker "
            f"WHERE f.fiscal_year = {year} {f_filter} "
            f"ORDER BY f.eps_diluted DESC NULLS LAST LIMIT {lim}"
        )

    if "margin" in q:
        return (
            "SELECT f.ticker, c.name, f.fiscal_year, f.revenue, f.net_income, "
            "ROUND((f.net_income / NULLIF(f.revenue, 0)) * 100, 2) AS net_profit_margin_pct "
            "FROM financials f JOIN companies c ON c.ticker = f.ticker "
            f"WHERE f.fiscal_year = {year} {f_filter} "
            f"ORDER BY net_profit_margin_pct DESC NULLS LAST LIMIT {lim}"
        )

    if "debt" in q or "liabilities / total_assets" in q or "leverage" in q:
        return (
            "SELECT f.ticker, c.name, f.fiscal_year, f.total_liabilities, f.total_assets, "
            "ROUND(f.total_liabilities / NULLIF(f.total_assets, 0), 4) AS debt_to_assets_ratio "
            "FROM financials f JOIN companies c ON c.ticker = f.ticker "
            f"WHERE f.fiscal_year = {year} {f_filter} "
            f"ORDER BY debt_to_assets_ratio DESC NULLS LAST LIMIT {lim}"
        )

    if "per employee" in q or "employees" in q:
        sector_or_ticker = "AND LOWER(c.sector) LIKE '%health%'" if "healthcare" in q else f_filter
        return (
            "SELECT f.ticker, c.name, c.sector, f.revenue, c.employees, "
            "ROUND(f.revenue / NULLIF(c.employees, 0), 2) AS revenue_per_employee "
            "FROM financials f JOIN companies c ON c.ticker = f.ticker "
            f"WHERE f.fiscal_year = {year} {sector_or_ticker} "
            f"ORDER BY revenue_per_employee DESC NULLS LAST LIMIT {lim}"
        )

    if "single-day" in q or "biggest gain" in q or "highest single-day" in q:
        return (
            "WITH daily AS ("
            "  SELECT ticker, date, close, "
            "  LAG(close) OVER (PARTITION BY ticker ORDER BY date) AS prev_close "
            "  FROM stock_prices"
            ") "
            "SELECT ticker, date, prev_close, close, "
            "ROUND(((close - prev_close) / NULLIF(prev_close, 0)) * 100, 2) AS pct_gain "
            "FROM daily WHERE prev_close IS NOT NULL ORDER BY pct_gain DESC LIMIT 10"
        )

    if any(tok in q for tok in ("stock", "closing", "price", "volume", "drawdown")):
        return _stock_summary_sql(year, _ticker_in_clause(tickers, "ticker"), lim)

    if "financials sector" in q or "banks" in q or "total assets" in q:
        clause = f_filter or (
            "AND LOWER(c.sector) LIKE '%financ%'" if ("financial" in q or "bank" in q) else ""
        )
        return (
            "SELECT f.ticker, c.name, c.sector, f.fiscal_year, f.total_assets, f.total_liabilities "
            "FROM financials f JOIN companies c ON c.ticker = f.ticker "
            f"WHERE f.fiscal_year = {year} {clause} "
            f"ORDER BY f.total_assets DESC NULLS LAST LIMIT {lim}"
        )

    if "net income" in q:
        return (
            "SELECT f.ticker, c.name, f.fiscal_year, f.period_end, f.revenue, f.net_income, "
            "f.eps_diluted FROM financials f JOIN companies c ON c.ticker = f.ticker "
            f"WHERE f.fiscal_year = {year} {f_filter} "
            f"ORDER BY f.net_income DESC NULLS LAST LIMIT {lim}"
        )

    return (
        "SELECT f.ticker, c.name, c.sector, f.fiscal_year, f.period_end, "
        "f.revenue, f.net_income, f.total_assets, f.total_liabilities, f.eps_diluted "
        "FROM financials f JOIN companies c ON c.ticker = f.ticker "
        f"WHERE f.fiscal_year = {year} {f_filter} "
        f"ORDER BY f.revenue DESC NULLS LAST LIMIT {lim}"
    )
