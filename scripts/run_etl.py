"""Run PySpark ETL and idempotently load cleaned tables into PostgreSQL."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import psycopg

from copilot.config import Settings
from copilot.etl.postgres_loader import (
    init_schema_and_ro_role,
    upsert_companies,
    upsert_financials,
    upsert_stock_prices,
)
from copilot.etl.spark_etl import create_spark_session, run_spark_etl


def _row_to_tuple(row: object, cols: list[str]) -> tuple[object, ...]:
    """Extract ordered tuple from a PySpark Row."""
    return tuple(row[col] for col in cols)  # type: ignore[index]


def main() -> None:
    """Execute PySpark ETL, load PostgreSQL, and write results/etl_report.json."""
    settings = Settings()
    structured_dir = settings.raw_data_dir / "structured"
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session()
    try:
        companies_res, financials_res, prices_res, checks = run_spark_etl(
            spark=spark,
            structured_dir=structured_dir,
        )

        comp_cols = [
            "ticker",
            "name",
            "sector",
            "industry",
            "hq_city",
            "hq_state",
            "hq_country",
            "employees",
        ]
        fin_cols = [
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
        ]
        price_cols = ["ticker", "date", "open", "high", "low", "close", "volume"]

        comp_rows = [_row_to_tuple(r, comp_cols) for r in companies_res.df.collect()]
        fin_rows = [_row_to_tuple(r, fin_cols) for r in financials_res.df.collect()]
        price_rows = [_row_to_tuple(r, price_cols) for r in prices_res.df.collect()]
    finally:
        spark.stop()

    init_schema_and_ro_role(
        dsn=settings.postgres_dsn,
        ro_user=settings.postgres_ro_user,
        ro_password=settings.postgres_ro_password,
        db_name=settings.postgres_db,
        rw_user=settings.postgres_user,
    )

    upsert_companies(settings.postgres_dsn, comp_rows)
    upsert_financials(settings.postgres_dsn, fin_rows)
    upsert_stock_prices(settings.postgres_dsn, price_rows)

    with psycopg.connect(settings.postgres_ro_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM companies")
            pg_companies = int(cur.fetchone()[0])  # type: ignore[index]
            cur.execute("SELECT COUNT(*) FROM financials")
            pg_financials = int(cur.fetchone()[0])  # type: ignore[index]
            cur.execute("SELECT COUNT(*) FROM stock_prices")
            pg_prices = int(cur.fetchone()[0])  # type: ignore[index]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tables": {
            "companies": companies_res.to_dict(),
            "financials": financials_res.to_dict(),
            "stock_prices": prices_res.to_dict(),
        },
        "quality_checks": checks,
        "postgres_row_counts": {
            "companies": pg_companies,
            "financials": pg_financials,
            "stock_prices": pg_prices,
        },
    }
    report_path = settings.results_dir / "etl_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("ETL complete:")
    print(f"  companies    : {companies_res.raw_count} raw -> {pg_companies} in Postgres")
    print(f"  financials   : {financials_res.raw_count} raw -> {pg_financials} in Postgres")
    print(f"  stock_prices : {prices_res.raw_count} raw -> {pg_prices} in Postgres")
    print(f"  Report saved : {report_path}")


if __name__ == "__main__":
    main()
