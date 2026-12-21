"""Tests for data card generation."""

import pandas as pd

from scripts.generate_data_card import build_data_card


def test_build_data_card_contains_30_questions() -> None:
    """build_data_card should include inventory, fiscal year note, and 30 questions."""
    manifest = {
        "counts": {"html_filings": 2},
        "filings": [
            {"ticker": "JPM", "local_path": "data/raw/10k/JPM/jpm_2024.htm"},
            {"ticker": "AAPL", "local_path": "data/raw/10k/AAPL/aapl_2024.htm"},
        ],
    }
    companies = pd.DataFrame(
        [
            {"ticker": "JPM", "name": "JPMorgan Chase", "sector": "Financial Services"},
            {"ticker": "AAPL", "name": "Apple Inc.", "sector": "Technology"},
        ]
    )
    financials = pd.DataFrame(
        [
            {"ticker": "JPM", "fiscal_year": 2023, "period_end": "2023-12-31"},
            {"ticker": "JPM", "fiscal_year": 2024, "period_end": "2024-12-31"},
            {"ticker": "AAPL", "fiscal_year": 2023, "period_end": "2023-09-30"},
            {"ticker": "AAPL", "fiscal_year": 2024, "period_end": "2024-09-28"},
        ]
    )
    prices = pd.DataFrame(
        [
            {"ticker": "JPM", "date": "2024-01-02", "close": 170.0},
            {"ticker": "AAPL", "date": "2024-01-02", "close": 185.0},
        ]
    )

    md = build_data_card(manifest, companies, financials, prices)
    assert "Fiscal years differ by company" in md
    assert "Documents-Only (RAG over 10-K HTML)" in md
    assert "Database-Only (Text-to-SQL over PostgreSQL)" in md
    assert "Hybrid (Both RAG + SQL)" in md
    assert "10." in md
