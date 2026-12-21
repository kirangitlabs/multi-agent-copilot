"""Tests for yfinance market client."""

from unittest.mock import MagicMock, patch

import pandas as pd

from copilot.data.market_client import fetch_company_profile, fetch_stock_prices


@patch("copilot.data.market_client.yf.Ticker")
def test_fetch_company_profile(mock_ticker_cls: MagicMock) -> None:
    """fetch_company_profile should map yfinance info to CompanyProfile."""
    mock_instance = MagicMock()
    mock_instance.info = {
        "longName": "Apple Inc.",
        "sector": "Technology",
        "industry": "Consumer Electronics",
        "city": "Cupertino",
        "state": "CA",
        "country": "United States",
        "fullTimeEmployees": 161000,
    }
    mock_ticker_cls.return_value = mock_instance

    profile = fetch_company_profile("aapl")
    assert profile.ticker == "AAPL"
    assert profile.name == "Apple Inc."
    assert profile.sector == "Technology"
    assert profile.employees == 161000


@patch("copilot.data.market_client.yf.Ticker")
def test_fetch_stock_prices(mock_ticker_cls: MagicMock) -> None:
    """fetch_stock_prices should return normalized OHLCV columns."""
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    hist_df = pd.DataFrame(
        {
            "Open": [185.0, 184.0],
            "High": [188.0, 186.0],
            "Low": [184.0, 183.0],
            "Close": [185.64, 184.25],
            "Volume": [1000000, 950000],
        },
        index=pd.Index(dates, name="Date"),
    )
    mock_instance = MagicMock()
    mock_instance.history.return_value = hist_df
    mock_ticker_cls.return_value = mock_instance

    df = fetch_stock_prices("msft")
    assert list(df.columns) == ["ticker", "date", "open", "high", "low", "close", "volume"]
    assert len(df) == 2
    assert df.iloc[0]["ticker"] == "MSFT"
    assert df.iloc[0]["date"] == "2024-01-02"
