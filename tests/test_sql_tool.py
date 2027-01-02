"""Unit tests for read-only SQL validation and fallback SQL generation."""

import pytest

from copilot.eval.benchmark import UNSAFE_SQL_CASES, VALID_SQL_CASES
from copilot.tools.sql_tool import (
    SQLValidationError,
    fallback_sql_for_question,
    validate_read_only_sql,
)


@pytest.mark.parametrize("stmt", UNSAFE_SQL_CASES)
def test_validate_read_only_sql_blocks_unsafe_queries(stmt: str) -> None:
    """All DDL, DML, multi-statement, and dangerous functions must be blocked."""
    with pytest.raises(SQLValidationError):
        validate_read_only_sql(stmt)


@pytest.mark.parametrize("stmt", VALID_SQL_CASES)
def test_validate_read_only_sql_allows_valid_queries_and_enforces_limit(stmt: str) -> None:
    """Valid SELECT/WITH queries should pass with LIMIT enforced."""
    sanitized = validate_read_only_sql(stmt, max_rows=25)
    assert "LIMIT" in sanitized.upper()
    assert not sanitized.endswith(";")


def test_validate_read_only_sql_ignores_keywords_inside_comments() -> None:
    """Single-line comments containing keywords should not cause false positives."""
    sql = "SELECT ticker, revenue FROM financials -- do not drop anything\nORDER BY revenue DESC"
    sanitized = validate_read_only_sql(sql, max_rows=10)
    assert sanitized.endswith("LIMIT 10")


def test_fallback_sql_templates_are_always_valid_and_read_only() -> None:
    """Every deterministic fallback template must pass strict validation."""
    prompts = [
        "Which company had the highest revenue growth from 2024 to 2025?",
        "Which bank had the biggest drop in net income from 2024 to 2025?",
        "Rank companies by eps growth from 2024 to 2025",
        "Rank all companies by diluted EPS in 2025",
        "Compare the 2025 net profit margins of AAPL and MSFT",
        "What is the debt-to-assets ratio for each company in 2025?",
        "Which Healthcare company had the highest revenue per employee in 2025?",
        "Which stock had the highest single-day closing price gain?",
        "What was the average closing stock price for AAPL in 2025?",
        "List all companies in the Financials sector along with total assets",
        "Which company had the highest net income in 2025?",
        "Show me company financials overview",
    ]
    for prompt in prompts:
        raw = fallback_sql_for_question(prompt, tickers=["AAPL"], fiscal_years=[2025])
        validated = validate_read_only_sql(raw, max_rows=50)
        assert validated.upper().startswith(("SELECT", "WITH"))
