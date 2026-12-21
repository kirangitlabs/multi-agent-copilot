"""Tests for SEC EDGAR client, rate limiter, and XBRL parser."""

from pathlib import Path

import httpx
import pytest

from copilot.data.sec_client import (
    FilingMetadata,
    RateLimiter,
    SecEdgarClient,
    extract_annual_financials,
)


class FakeClock:
    """Deterministic clock for testing RateLimiter without real sleeping."""

    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_rate_limiter_enforces_minimum_interval() -> None:
    """RateLimiter should sleep when calls occur faster than max_per_second."""
    clock = FakeClock(initial=100.0)
    limiter = RateLimiter(max_per_second=5.0, time_func=clock.time, sleep_func=clock.sleep)

    # First call should not sleep
    slept_1 = limiter.wait()
    assert slept_1 == 0.0
    assert clock.sleeps == []

    # Second call 0.05s later should sleep 0.15s (min_interval = 0.2s)
    clock.now += 0.05
    slept_2 = limiter.wait()
    assert pytest.approx(slept_2, rel=1e-6) == 0.15
    assert len(clock.sleeps) == 1

    # Third call 0.5s later should not sleep
    clock.now += 0.5
    slept_3 = limiter.wait()
    assert slept_3 == 0.0
    assert len(clock.sleeps) == 1


def test_rate_limiter_rejects_non_positive_rate() -> None:
    """RateLimiter should reject zero or negative rates."""
    with pytest.raises(ValueError, match="positive"):
        RateLimiter(max_per_second=0.0)


def test_sec_client_requires_valid_user_agent() -> None:
    """SecEdgarClient should reject missing or invalid User-Agent."""
    with pytest.raises(ValueError, match="User-Agent"):
        SecEdgarClient(user_agent="InvalidAgent")


def test_fetch_ticker_to_cik_and_10k_filings(tmp_path: Path) -> None:
    """SecEdgarClient should parse ticker-to-CIK, 10-K metadata, and download HTML."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] == "TestUser test@domain.com"
        url = str(request.url)
        if "company_tickers.json" in url:
            return httpx.Response(
                200,
                json={"0": {"cik_str": 19617, "ticker": "JPM", "title": "JPMorgan Chase"}},
            )
        if "submissions/CIK0000019617.json" in url:
            return httpx.Response(
                200,
                json={
                    "filings": {
                        "recent": {
                            "form": ["10-Q", "10-K", "10-K"],
                            "accessionNumber": [
                                "0000019617-24-000001",
                                "0000019617-24-000222",
                                "0000019617-23-000111",
                            ],
                            "filingDate": ["2024-05-01", "2024-02-16", "2023-02-21"],
                            "reportDate": ["2024-03-31", "2023-12-31", "2022-12-31"],
                            "primaryDocument": ["q1.htm", "jpm-20231231.htm", "jpm-20221231.htm"],
                        }
                    }
                },
            )
        if "jpm-20231231.htm" in url:
            return httpx.Response(200, text="<html><body>10-K Content</body></html>")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(
        transport=transport,
        headers={"User-Agent": "TestUser test@domain.com"},
    )
    clock = FakeClock()
    limiter = RateLimiter(max_per_second=10.0, time_func=clock.time, sleep_func=clock.sleep)

    with SecEdgarClient(
        user_agent="TestUser test@domain.com",
        http_client=http_client,
        rate_limiter=limiter,
    ) as client:
        mapping = client.fetch_ticker_to_cik()
        assert mapping["JPM"] == "0000019617"

        filings = client.fetch_10k_filings(ticker="JPM", cik=mapping["JPM"], count=2)
        assert len(filings) == 2
        assert isinstance(filings[0], FilingMetadata)
        assert filings[0].fiscal_year == 2023
        assert filings[0].primary_document == "jpm-20231231.htm"

        saved = client.download_filing_html(filings[0], output_dir=tmp_path)
        assert saved.exists()
        assert "10-K Content" in saved.read_text(encoding="utf-8")


def test_extract_annual_financials() -> None:
    """extract_annual_financials should filter full-year 10-K XBRL facts."""
    sample_facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "form": "10-K",
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-16",
                                "val": 158104000000,
                            },
                            {
                                "form": "10-Q",
                                "start": "2023-10-01",
                                "end": "2023-12-31",
                                "filed": "2024-01-15",
                                "val": 38000000000,
                            },
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "form": "10-K",
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-16",
                                "val": 49552000000,
                            }
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "form": "10-K",
                                "fp": "FY",
                                "end": "2023-12-31",
                                "filed": "2024-02-16",
                                "val": 3875393000000,
                            }
                        ]
                    }
                },
                "Liabilities": {
                    "units": {
                        "USD": [
                            {
                                "form": "10-K",
                                "fp": "FY",
                                "end": "2023-12-31",
                                "filed": "2024-02-16",
                                "val": 3547515000000,
                            }
                        ]
                    }
                },
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            {
                                "form": "10-K",
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "filed": "2024-02-16",
                                "val": 16.23,
                            }
                        ]
                    }
                },
            }
        }
    }

    records = extract_annual_financials("JPM", "0000019617", sample_facts, years=3)
    assert len(records) == 1
    rec = records[0]
    assert rec.fiscal_year == 2023
    assert rec.revenue == 158104000000.0
    assert rec.net_income == 49552000000.0
    assert rec.total_assets == 3875393000000.0
    assert rec.total_liabilities == 3547515000000.0
    assert rec.eps_diluted == 16.23
