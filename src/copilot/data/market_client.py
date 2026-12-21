"""Market and company profile client using yfinance."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class CompanyProfile:
    """Structured company metadata for the `companies` table."""

    ticker: str
    name: str
    sector: str
    industry: str
    hq_city: str
    hq_state: str
    hq_country: str
    employees: int | None


def fetch_company_profile(ticker: str) -> CompanyProfile:
    """Fetch company metadata from Yahoo Finance via yfinance."""
    yf_ticker = yf.Ticker(ticker)
    info = yf_ticker.info or {}
    employees_raw = info.get("fullTimeEmployees")
    employees = int(employees_raw) if employees_raw is not None else None
    return CompanyProfile(
        ticker=ticker.upper(),
        name=str(info.get("longName") or info.get("shortName") or ticker.upper()),
        sector=str(info.get("sector") or "Unknown"),
        industry=str(info.get("industry") or "Unknown"),
        hq_city=str(info.get("city") or "Unknown"),
        hq_state=str(info.get("state") or ""),
        hq_country=str(info.get("country") or "United States"),
        employees=employees,
    )


def fetch_stock_prices(
    ticker: str,
    period: str = "3y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch historical OHLCV stock prices from Yahoo Finance."""
    yf_ticker = yf.Ticker(ticker)
    hist = yf_ticker.history(period=period, interval=interval, auto_adjust=True)
    if hist.empty:
        return pd.DataFrame(
            columns=["ticker", "date", "open", "high", "low", "close", "volume"]
        )

    df = hist.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df["date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
    df["ticker"] = ticker.upper()
    renamed = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
    return renamed[cols].copy()
