"""PostgreSQL schema creation, read-only role setup, and idempotent upserts."""

from __future__ import annotations

from typing import Iterable

import psycopg
from psycopg import sql

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS companies (
    ticker VARCHAR(16) PRIMARY KEY,
    name TEXT NOT NULL,
    sector TEXT NOT NULL,
    industry TEXT NOT NULL,
    hq_city TEXT NOT NULL,
    hq_state TEXT NOT NULL DEFAULT '',
    hq_country TEXT NOT NULL,
    employees BIGINT
);

CREATE TABLE IF NOT EXISTS financials (
    ticker VARCHAR(16) NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    cik VARCHAR(10) NOT NULL,
    fiscal_year INTEGER NOT NULL,
    period_end DATE NOT NULL,
    filed_date DATE NOT NULL,
    revenue NUMERIC(20, 2),
    net_income NUMERIC(20, 2),
    total_assets NUMERIC(20, 2),
    total_liabilities NUMERIC(20, 2),
    eps_diluted NUMERIC(12, 4),
    PRIMARY KEY (ticker, fiscal_year)
);

CREATE TABLE IF NOT EXISTS stock_prices (
    ticker VARCHAR(16) NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    date DATE NOT NULL,
    open NUMERIC(14, 4) NOT NULL,
    high NUMERIC(14, 4) NOT NULL,
    low NUMERIC(14, 4) NOT NULL,
    close NUMERIC(14, 4) NOT NULL,
    volume BIGINT NOT NULL,
    PRIMARY KEY (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_companies_sector ON companies(sector);
CREATE INDEX IF NOT EXISTS idx_financials_fiscal_year ON financials(fiscal_year);
CREATE INDEX IF NOT EXISTS idx_stock_prices_date ON stock_prices(date);
"""

COMMENTS_DDL = """
COMMENT ON TABLE companies IS 'Public company metadata from Yahoo Finance.';
COMMENT ON COLUMN companies.ticker IS 'Stock ticker symbol (primary key, uppercase).';
COMMENT ON COLUMN companies.name IS 'Full legal company name.';
COMMENT ON COLUMN companies.sector IS 'GICS-style sector (e.g. Financial Services, Technology, Healthcare, Consumer Defensive/Cyclical).';
COMMENT ON COLUMN companies.industry IS 'Specific industry classification.';
COMMENT ON COLUMN companies.hq_city IS 'Headquarters city.';
COMMENT ON COLUMN companies.hq_state IS 'Headquarters state or province.';
COMMENT ON COLUMN companies.hq_country IS 'Headquarters country.';
COMMENT ON COLUMN companies.employees IS 'Full-time employee count (BIGINT).';

COMMENT ON TABLE financials IS 'Annual 10-K financial metrics from SEC XBRL companyfacts.';
COMMENT ON COLUMN financials.ticker IS 'Company ticker symbol (FK to companies.ticker).';
COMMENT ON COLUMN financials.cik IS '10-digit zero-padded SEC Central Index Key.';
COMMENT ON COLUMN financials.fiscal_year IS 'Fiscal year derived from period_end (note: fiscal year-end months vary by company).';
COMMENT ON COLUMN financials.period_end IS 'Fiscal period end date (DATE).';
COMMENT ON COLUMN financials.filed_date IS 'SEC 10-K filing date (DATE).';
COMMENT ON COLUMN financials.revenue IS 'Annual total revenue in USD (NUMERIC(20,2)).';
COMMENT ON COLUMN financials.net_income IS 'Annual net income in USD (NUMERIC(20,2)).';
COMMENT ON COLUMN financials.total_assets IS 'Total assets at period end in USD (NUMERIC(20,2)).';
COMMENT ON COLUMN financials.total_liabilities IS 'Total liabilities at period end in USD (NUMERIC(20,2)).';
COMMENT ON COLUMN financials.eps_diluted IS 'Diluted earnings per share in USD/share (NUMERIC(12,4)).';

COMMENT ON TABLE stock_prices IS 'Daily adjusted OHLCV stock prices from Yahoo Finance.';
COMMENT ON COLUMN stock_prices.ticker IS 'Company ticker symbol (FK to companies.ticker).';
COMMENT ON COLUMN stock_prices.date IS 'Trading date (DATE).';
COMMENT ON COLUMN stock_prices.open IS 'Adjusted opening price in USD (NUMERIC(14,4)).';
COMMENT ON COLUMN stock_prices.high IS 'Adjusted intraday high price in USD (NUMERIC(14,4)).';
COMMENT ON COLUMN stock_prices.low IS 'Adjusted intraday low price in USD (NUMERIC(14,4)).';
COMMENT ON COLUMN stock_prices.close IS 'Adjusted closing price in USD (NUMERIC(14,4)).';
COMMENT ON COLUMN stock_prices.volume IS 'Daily share trading volume (BIGINT).';
"""


def init_schema_and_ro_role(
    dsn: str,
    ro_user: str,
    ro_password: str,
    db_name: str,
    rw_user: str,
) -> None:
    """Create tables, indexes, column comments, and hardened read-only role."""
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_DDL)
            cur.execute(COMMENTS_DDL)

            cur.execute(
                "SELECT 1 FROM pg_roles WHERE rolname = %s",
                (ro_user,),
            )
            if cur.fetchone() is None:
                cur.execute(
                    sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {}").format(
                        sql.Identifier(ro_user),
                        sql.Literal(ro_password),
                    )
                )
            else:
                cur.execute(
                    sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(
                        sql.Identifier(ro_user),
                        sql.Literal(ro_password),
                    )
                )

            cur.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
            cur.execute(
                sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                    sql.Identifier(db_name),
                    sql.Identifier(ro_user),
                )
            )
            cur.execute(
                sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(
                    sql.Identifier(ro_user)
                )
            )
            cur.execute(
                sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(
                    sql.Identifier(ro_user)
                )
            )
            cur.execute(
                sql.SQL(
                    "ALTER DEFAULT PRIVILEGES FOR ROLE {} IN SCHEMA public "
                    "GRANT SELECT ON TABLES TO {}"
                ).format(sql.Identifier(rw_user), sql.Identifier(ro_user))
            )
            cur.execute(
                sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(
                    sql.Identifier(ro_user)
                )
            )
            cur.execute(
                sql.SQL("ALTER ROLE {} SET statement_timeout = '10s'").format(
                    sql.Identifier(ro_user)
                )
            )
        conn.commit()


def upsert_companies(dsn: str, rows: Iterable[tuple[object, ...]]) -> int:
    """Idempotently upsert company rows into PostgreSQL."""
    data = list(rows)
    if not data:
        return 0
    query = """
    INSERT INTO companies (ticker, name, sector, industry, hq_city, hq_state, hq_country, employees)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (ticker) DO UPDATE SET
        name = EXCLUDED.name,
        sector = EXCLUDED.sector,
        industry = EXCLUDED.industry,
        hq_city = EXCLUDED.hq_city,
        hq_state = EXCLUDED.hq_state,
        hq_country = EXCLUDED.hq_country,
        employees = EXCLUDED.employees
    """
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.executemany(query, data)
        conn.commit()
    return len(data)


def upsert_financials(dsn: str, rows: Iterable[tuple[object, ...]]) -> int:
    """Idempotently upsert annual financial rows into PostgreSQL."""
    data = list(rows)
    if not data:
        return 0
    query = """
    INSERT INTO financials (
        ticker, cik, fiscal_year, period_end, filed_date,
        revenue, net_income, total_assets, total_liabilities, eps_diluted
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (ticker, fiscal_year) DO UPDATE SET
        cik = EXCLUDED.cik,
        period_end = EXCLUDED.period_end,
        filed_date = EXCLUDED.filed_date,
        revenue = EXCLUDED.revenue,
        net_income = EXCLUDED.net_income,
        total_assets = EXCLUDED.total_assets,
        total_liabilities = EXCLUDED.total_liabilities,
        eps_diluted = EXCLUDED.eps_diluted
    """
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.executemany(query, data)
        conn.commit()
    return len(data)


def upsert_stock_prices(dsn: str, rows: Iterable[tuple[object, ...]]) -> int:
    """Idempotently upsert daily stock price rows into PostgreSQL."""
    data = list(rows)
    if not data:
        return 0
    query = """
    INSERT INTO stock_prices (ticker, date, open, high, low, close, volume)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (ticker, date) DO UPDATE SET
        open = EXCLUDED.open,
        high = EXCLUDED.high,
        low = EXCLUDED.low,
        close = EXCLUDED.close,
        volume = EXCLUDED.volume
    """
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.executemany(query, data)
        conn.commit()
    return len(data)
