"""PySpark ETL pipeline for cleaning and validating structured financial CSVs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType, IntegerType, LongType


@dataclass
class TableCleaningResult:
    """Cleaned DataFrame and explicit audit log of dropped/deduplicated rows."""

    df: DataFrame
    raw_count: int
    clean_count: int
    dropped_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize counts and drop reasons for etl_report.json."""
        return {
            "raw_count": self.raw_count,
            "clean_count": self.clean_count,
            "dropped_total": self.raw_count - self.clean_count,
            "dropped_reasons": self.dropped_reasons,
        }


def create_spark_session(app_name: str = "copilot-etl") -> SparkSession:
    """Create a local PySpark session."""
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )


def _standardize_columns(df: DataFrame) -> DataFrame:
    """Lowercase and strip column names."""
    for col_name in df.columns:
        clean_name = col_name.strip().lower().replace(" ", "_")
        if clean_name != col_name:
            df = df.withColumnRenamed(col_name, clean_name)
    return df


def clean_companies_df(df: DataFrame) -> TableCleaningResult:
    """Clean companies DataFrame and log any dropped/deduplicated rows."""
    df = _standardize_columns(df)
    raw_count = df.count()
    reasons: dict[str, int] = {}

    df = (
        df.withColumn("ticker", F.upper(F.trim(F.col("ticker"))))
        .withColumn("name", F.trim(F.col("name")))
        .withColumn("sector", F.coalesce(F.trim(F.col("sector")), F.lit("Unknown")))
        .withColumn("industry", F.coalesce(F.trim(F.col("industry")), F.lit("Unknown")))
        .withColumn("hq_city", F.coalesce(F.trim(F.col("hq_city")), F.lit("Unknown")))
        .withColumn("hq_state", F.coalesce(F.trim(F.col("hq_state")), F.lit("")))
        .withColumn("hq_country", F.coalesce(F.trim(F.col("hq_country")), F.lit("United States")))
        .withColumn("employees", F.col("employees").cast(LongType()))
    )

    null_pk_df = df.filter(F.col("ticker").isNull() | (F.col("ticker") == ""))
    null_pk_count = null_pk_df.count()
    if null_pk_count > 0:
        reasons["null_or_empty_ticker"] = null_pk_count
    df = df.filter(F.col("ticker").isNotNull() & (F.col("ticker") != ""))

    before_dedup = df.count()
    df = df.dropDuplicates(["ticker"])
    dedup_count = before_dedup - df.count()
    if dedup_count > 0:
        reasons["duplicate_ticker"] = dedup_count

    return TableCleaningResult(
        df=df,
        raw_count=raw_count,
        clean_count=df.count(),
        dropped_reasons=reasons,
    )


def clean_financials_df(
    df: DataFrame,
    valid_tickers_df: DataFrame,
) -> TableCleaningResult:
    """Clean financials DataFrame, enforce types and company FK, and log drops."""
    df = _standardize_columns(df)
    raw_count = df.count()
    reasons: dict[str, int] = {}

    df = (
        df.withColumn("ticker", F.upper(F.trim(F.col("ticker"))))
        .withColumn("cik", F.lpad(F.trim(F.col("cik").cast("string")), 10, "0"))
        .withColumn("fiscal_year", F.col("fiscal_year").cast(IntegerType()))
        .withColumn("period_end", F.to_date(F.col("period_end")))
        .withColumn("filed_date", F.to_date(F.col("filed_date")))
        .withColumn("revenue", F.col("revenue").cast(DecimalType(20, 2)))
        .withColumn("net_income", F.col("net_income").cast(DecimalType(20, 2)))
        .withColumn("total_assets", F.col("total_assets").cast(DecimalType(20, 2)))
        .withColumn("total_liabilities", F.col("total_liabilities").cast(DecimalType(20, 2)))
        .withColumn("eps_diluted", F.col("eps_diluted").cast(DecimalType(12, 4)))
    )

    null_pk = df.filter(F.col("ticker").isNull() | F.col("fiscal_year").isNull()).count()
    if null_pk > 0:
        reasons["null_primary_key"] = null_pk
    df = df.filter(F.col("ticker").isNotNull() & F.col("fiscal_year").isNotNull())

    before_fk = df.count()
    df = df.join(valid_tickers_df.select("ticker").distinct(), on="ticker", how="inner")
    fk_dropped = before_fk - df.count()
    if fk_dropped > 0:
        reasons["missing_company_fk"] = fk_dropped

    before_dedup = df.count()
    df = df.dropDuplicates(["ticker", "fiscal_year"])
    dedup_count = before_dedup - df.count()
    if dedup_count > 0:
        reasons["duplicate_ticker_fiscal_year"] = dedup_count

    return TableCleaningResult(
        df=df,
        raw_count=raw_count,
        clean_count=df.count(),
        dropped_reasons=reasons,
    )


def _filter_invalid_prices(df: DataFrame, reasons: dict[str, int]) -> DataFrame:
    """Drop rows with null PKs, non-positive OHLC prices, or negative volume."""
    null_pk = df.filter(F.col("ticker").isNull() | F.col("date").isNull()).count()
    if null_pk > 0:
        reasons["null_primary_key"] = null_pk
    df = df.filter(F.col("ticker").isNotNull() & F.col("date").isNotNull())

    invalid_price_cond = (
        F.col("open").isNull()
        | F.col("high").isNull()
        | F.col("low").isNull()
        | F.col("close").isNull()
        | (F.col("open") <= 0)
        | (F.col("high") <= 0)
        | (F.col("low") <= 0)
        | (F.col("close") <= 0)
        | F.col("volume").isNull()
        | (F.col("volume") < 0)
    )
    bad_prices = df.filter(invalid_price_cond).count()
    if bad_prices > 0:
        reasons["non_positive_price_or_negative_volume"] = bad_prices
    return df.filter(~invalid_price_cond)


def _enforce_fk_and_dedup(
    df: DataFrame,
    valid_tickers_df: DataFrame,
    pk_cols: list[str],
    dedup_reason: str,
    reasons: dict[str, int],
) -> DataFrame:
    """Enforce company ticker foreign key and drop duplicate primary keys with drop counts."""
    before_fk = df.count()
    df = df.join(valid_tickers_df.select("ticker").distinct(), on="ticker", how="inner")
    fk_dropped = before_fk - df.count()
    if fk_dropped > 0:
        reasons["missing_company_fk"] = fk_dropped

    before_dedup = df.count()
    df = df.dropDuplicates(pk_cols)
    dedup_count = before_dedup - df.count()
    if dedup_count > 0:
        reasons[dedup_reason] = dedup_count
    return df


def clean_stock_prices_df(
    df: DataFrame,
    valid_tickers_df: DataFrame,
) -> TableCleaningResult:
    """Clean stock_prices DataFrame, drop invalid/negative prices, and log drops."""
    df = _standardize_columns(df)
    raw_count = df.count()
    reasons: dict[str, int] = {}

    df = (
        df.withColumn("ticker", F.upper(F.trim(F.col("ticker"))))
        .withColumn("date", F.to_date(F.col("date")))
        .withColumn("open", F.col("open").cast(DecimalType(14, 4)))
        .withColumn("high", F.col("high").cast(DecimalType(14, 4)))
        .withColumn("low", F.col("low").cast(DecimalType(14, 4)))
        .withColumn("close", F.col("close").cast(DecimalType(14, 4)))
        .withColumn("volume", F.col("volume").cast(LongType()))
    )
    df = _filter_invalid_prices(df, reasons)
    df = _enforce_fk_and_dedup(
        df, valid_tickers_df, ["ticker", "date"], "duplicate_ticker_date", reasons
    )
    return TableCleaningResult(
        df=df,
        raw_count=raw_count,
        clean_count=df.count(),
        dropped_reasons=reasons,
    )


def run_quality_checks(
    companies_df: DataFrame,
    financials_df: DataFrame,
    prices_df: DataFrame,
) -> dict[str, Any]:
    """Run explicit post-cleaning data quality assertions."""
    neg_prices = prices_df.filter(
        (F.col("open") <= 0)
        | (F.col("high") <= 0)
        | (F.col("low") <= 0)
        | (F.col("close") <= 0)
        | (F.col("volume") < 0)
    ).count()

    orphan_fin = (
        financials_df.select("ticker")
        .distinct()
        .join(companies_df.select("ticker").distinct(), on="ticker", how="left_anti")
        .count()
    )
    orphan_prices = (
        prices_df.select("ticker")
        .distinct()
        .join(companies_df.select("ticker").distinct(), on="ticker", how="left_anti")
        .count()
    )

    checks = {
        "no_non_positive_prices_or_negative_volume": neg_prices == 0,
        "all_financials_tickers_in_companies": orphan_fin == 0,
        "all_stock_price_tickers_in_companies": orphan_prices == 0,
        "non_empty_companies": companies_df.count() > 0,
        "non_empty_financials": financials_df.count() > 0,
        "non_empty_stock_prices": prices_df.count() > 0,
    }
    if not all(checks.values()):
        raise ValueError(f"Data quality checks failed: {checks}")
    return checks


def run_spark_etl(
    spark: SparkSession,
    structured_dir: Path,
) -> tuple[TableCleaningResult, TableCleaningResult, TableCleaningResult, dict[str, Any]]:
    """Read CSVs, clean them with PySpark, and run quality checks."""
    companies_raw = spark.read.csv(
        str(structured_dir / "companies.csv"), header=True, inferSchema=False
    )
    financials_raw = spark.read.csv(
        str(structured_dir / "financials.csv"), header=True, inferSchema=False
    )
    prices_raw = spark.read.csv(
        str(structured_dir / "stock_prices.csv"), header=True, inferSchema=False
    )

    companies_res = clean_companies_df(companies_raw)
    financials_res = clean_financials_df(financials_raw, companies_res.df)
    prices_res = clean_stock_prices_df(prices_raw, companies_res.df)

    checks = run_quality_checks(companies_res.df, financials_res.df, prices_res.df)
    return companies_res, financials_res, prices_res, checks
