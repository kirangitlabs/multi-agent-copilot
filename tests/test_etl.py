"""Unit tests for PySpark ETL cleaning and data quality checks."""

from __future__ import annotations

import pytest
from pyspark.sql import SparkSession

from copilot.etl.spark_etl import (
    clean_companies_df,
    clean_financials_df,
    clean_stock_prices_df,
    create_spark_session,
    run_quality_checks,
)


@pytest.fixture(scope="module")
def spark() -> SparkSession:
    """Create a shared local SparkSession for unit tests."""
    session = create_spark_session("copilot-etl-tests")
    yield session
    session.stop()


def test_clean_companies_logs_nulls_and_duplicates(spark: SparkSession) -> None:
    """clean_companies_df should trim, deduplicate, and log dropped rows."""
    raw = spark.createDataFrame(
        [
            (" jpm ", "JPMorgan Chase", "Financials", "Banks", "New York", "NY", "US", "300000"),
            ("JPM", "JPMorgan Duplicate", "Financials", "Banks", "New York", "NY", "US", "300000"),
            ("", "Missing Ticker", "Tech", "Software", "Seattle", "WA", "US", "100"),
        ],
        ["ticker", "name", "sector", "industry", "hq_city", "hq_state", "hq_country", "employees"],
    )
    res = clean_companies_df(raw)
    assert res.raw_count == 3
    assert res.clean_count == 1
    assert res.dropped_reasons["null_or_empty_ticker"] == 1
    assert res.dropped_reasons["duplicate_ticker"] == 1


def test_clean_financials_and_stock_prices_log_drops(spark: SparkSession) -> None:
    """clean_financials_df and clean_stock_prices_df should enforce FK and valid prices."""
    companies_raw = spark.createDataFrame(
        [("JPM", "JPMorgan Chase", "Financials", "Banks", "NY", "NY", "US", "300000")],
        ["ticker", "name", "sector", "industry", "hq_city", "hq_state", "hq_country", "employees"],
    )
    companies_res = clean_companies_df(companies_raw)

    fin_raw = spark.createDataFrame(
        [
            (
                "JPM",
                "19617",
                "2024",
                "2024-12-31",
                "2025-02-14",
                "177556000000",
                "58471000000",
                "4002814000000",
                "3658056000000",
                "19.75",
            ),
            ("ORPHAN", "999", "2024", "2024-12-31", "2025-02-14", "100", "10", "50", "20", "1.0"),
        ],
        [
            "ticker",
            "cik",
            "fiscal_year",
            "period_end",
            "filed_date",
            "revenue",
            "net_income",
            "total_assets",
            "total_liabilities",
            "eps_diluted",
        ],
    )
    fin_res = clean_financials_df(fin_raw, companies_res.df)
    assert fin_res.clean_count == 1
    assert fin_res.dropped_reasons["missing_company_fk"] == 1
    row = fin_res.df.collect()[0]
    assert row["cik"] == "0000019617"
    assert isinstance(row["fiscal_year"], int)

    prices_raw = spark.createDataFrame(
        [
            ("JPM", "2024-01-02", "170.0", "172.0", "169.0", "171.5", "1000"),
            ("JPM", "2024-01-03", "-5.0", "172.0", "169.0", "171.5", "1000"),
            ("ORPHAN", "2024-01-02", "10.0", "11.0", "9.0", "10.5", "500"),
        ],
        ["ticker", "date", "open", "high", "low", "close", "volume"],
    )
    prices_res = clean_stock_prices_df(prices_raw, companies_res.df)
    assert prices_res.clean_count == 1
    assert prices_res.dropped_reasons["non_positive_price_or_negative_volume"] == 1
    assert prices_res.dropped_reasons["missing_company_fk"] == 1

    checks = run_quality_checks(companies_res.df, fin_res.df, prices_res.df)
    assert all(checks.values())
