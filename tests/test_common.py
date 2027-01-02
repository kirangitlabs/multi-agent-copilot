"""Unit tests for shared utility helpers and SQL template sanitization."""

from pathlib import Path

from copilot.common import extract_json_object, utc_now_iso, write_json_report
from copilot.tools.sql_templates import _ticker_in_clause, fallback_sql_for_question


def test_extract_json_object_parses_fenced_and_embedded_json() -> None:
    """extract_json_object should parse plain, fenced, and prose-wrapped JSON objects."""
    assert extract_json_object('{"route": "sql"}') == {"route": "sql"}
    assert extract_json_object('```json\n{"route": "docs"}\n```') == {"route": "docs"}
    assert extract_json_object('Result: {"approved": true, "score": 1.0} done.') == {
        "approved": True,
        "score": 1.0,
    }
    assert extract_json_object("no json here") is None
    assert extract_json_object("   ") is None


def test_utc_now_iso_and_write_json_report(tmp_path: Path) -> None:
    """write_json_report should create parent dirs and persist valid JSON."""
    ts = utc_now_iso()
    assert "T" in ts
    target = tmp_path / "nested" / "report.json"
    written = write_json_report(target, {"status": "ok", "ts": ts})
    assert written == target
    assert target.exists()
    assert '"status": "ok"' in target.read_text(encoding="utf-8")


def test_ticker_in_clause_sanitizes_untrusted_values() -> None:
    """Invalid ticker strings must be ignored to prevent SQL injection in templates."""
    assert _ticker_in_clause(["aapl", "JPM'; DROP TABLE companies;--", "msft"]) == (
        "AND f.ticker IN ('AAPL', 'MSFT')"
    )
    assert _ticker_in_clause(["'; DELETE FROM financials;--"]) == ""
    sql = fallback_sql_for_question("highest revenue growth", tickers=["JPM", "bad';--"])
    assert "DROP" not in sql.upper()
    assert "'JPM'" in sql
