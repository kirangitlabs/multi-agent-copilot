"""Safe read-only Text-to-SQL engine over PostgreSQL."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import psycopg
import sqlparse

from copilot.tools.sql_templates import fallback_sql_for_question

__all__ = [
    "ALLOWED_TABLES",
    "SQLQueryResult",
    "SQLValidationError",
    "SafeSQLEngine",
    "fallback_sql_for_question",
    "validate_read_only_sql",
]

ALLOWED_TABLES: frozenset[str] = frozenset({"companies", "financials", "stock_prices"})

_FORBIDDEN_KEYWORDS_RE = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|"
    r"COPY|EXECUTE|EXEC|CALL|VACUUM|ANALYZE|REINDEX|LOCK|SET|RESET|"
    r"BEGIN|COMMIT|ROLLBACK|SAVEPOINT|COMMENT|SECURITY|LISTEN|NOTIFY|"
    r"PG_SLEEP|PG_TERMINATE_BACKEND|PG_CANCEL_BACKEND|DBLINK|LO_IMPORT|LO_EXPORT"
    r")\b",
    re.IGNORECASE,
)
_LIMIT_RE = re.compile(r"\bLIMIT\s+\d+\b", re.IGNORECASE)
_SELECT_INTO_RE = re.compile(r"\bSELECT\b[\s\S]*?\bINTO\b", re.IGNORECASE)
_SQL_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE)


class SQLValidationError(ValueError):
    """Raised when generated SQL violates read-only safety guardrails."""


@dataclass(frozen=True)
class SQLQueryResult:
    """Structured outcome of a validated read-only SQL query."""

    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error: str | None = None
    source: str = "postgres"

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "sql": self.sql,
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "error": self.error,
            "source": self.source,
        }


def _strip_sql_comments_and_literals(query: str) -> str:
    """Strip string literals and SQL comments before keyword checks."""
    no_block = re.sub(r"/\*[\s\S]*?\*/", " ", query)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    return re.sub(r"'(?:''|[^'])*'", "''", no_line)


def _strip_markdown_fences(raw_sql: str) -> str:
    """Remove surrounding ```sql markdown fences if present."""
    cleaned = raw_sql.strip()
    return _SQL_FENCE_RE.sub("", cleaned).strip() if cleaned.startswith("```") else cleaned


def validate_read_only_sql(raw_sql: str, max_rows: int = 50) -> str:
    """Validate that SQL is a single read-only SELECT/WITH query and enforce LIMIT."""
    cleaned = _strip_markdown_fences(raw_sql)
    if not cleaned:
        raise SQLValidationError("SQL query is empty.")
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise SQLValidationError("Multiple SQL statements are not allowed.")

    parsed = [stmt for stmt in sqlparse.parse(cleaned) if str(stmt).strip()]
    if len(parsed) != 1:
        raise SQLValidationError("Exactly one SQL statement is required.")

    stmt_type = parsed[0].get_type()
    first_token = cleaned.lstrip("(").split(None, 1)[0].upper() if cleaned.split() else ""
    if stmt_type not in {"SELECT", "UNKNOWN"} or first_token not in {"SELECT", "WITH"}:
        raise SQLValidationError(f"Only SELECT/WITH queries are allowed (got {stmt_type}).")

    inspectable = _strip_sql_comments_and_literals(cleaned)
    match = _FORBIDDEN_KEYWORDS_RE.search(inspectable)
    if match:
        raise SQLValidationError(f"Forbidden SQL keyword detected: {match.group(1).upper()}")
    if _SELECT_INTO_RE.search(inspectable):
        raise SQLValidationError("SELECT INTO is not allowed.")
    if not _LIMIT_RE.search(inspectable):
        cleaned = f"{cleaned} LIMIT {int(max_rows)}"
    return cleaned


def _json_safe_value(value: Any) -> Any:
    """Convert PostgreSQL Python types into JSON-serializable values."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


class SafeSQLEngine:
    """Executes validated read-only SQL queries strictly over the copilot_ro role."""

    def __init__(self, ro_dsn: str, max_rows: int = 50, timeout_seconds: int = 10) -> None:
        self.ro_dsn = ro_dsn
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds

    def get_schema_description(self) -> str:
        """Read schema metadata and column comments from PostgreSQL."""
        query = """
        SELECT c.table_name, c.column_name, c.data_type, pgd.description
        FROM information_schema.columns c
        LEFT JOIN pg_catalog.pg_statio_all_tables st
            ON st.relname = c.table_name AND st.schemaname = c.table_schema
        LEFT JOIN pg_catalog.pg_description pgd
            ON pgd.objoid = st.relid AND pgd.objsubid = c.ordinal_position
        WHERE c.table_schema = 'public'
        ORDER BY c.table_name, c.ordinal_position
        """
        grouped: dict[str, list[str]] = {}
        try:
            with psycopg.connect(self.ro_dsn, connect_timeout=5) as conn, conn.cursor() as cur:
                cur.execute(query)
                for table_name, col_name, data_type, comment in cur.fetchall():
                    if table_name not in ALLOWED_TABLES:
                        continue
                    desc = f" -- {comment}" if comment else ""
                    grouped.setdefault(str(table_name), []).append(
                        f"  - {col_name} ({data_type}){desc}"
                    )
        except psycopg.Error:
            return self.static_schema_description()

        if not grouped:
            return self.static_schema_description()
        lines = ["PostgreSQL public schema (read-only):"]
        for table_name, cols in grouped.items():
            lines.append(f"Table `{table_name}`:")
            lines.extend(cols)
        return "\n".join(lines)

    @staticmethod
    def static_schema_description() -> str:
        """Return compact static schema description when DB introspection is unavailable."""
        return (
            "PostgreSQL public schema (read-only):\n"
            "Table `companies`: ticker (PK), name, sector, industry, hq_city, hq_state, hq_country, employees\n"
            "Table `financials`: ticker (FK), cik, fiscal_year, period_end, filed_date, revenue, net_income, "
            "total_assets, total_liabilities, eps_diluted (PK: ticker, fiscal_year)\n"
            "Table `stock_prices`: ticker (FK), date, open, high, low, close, volume (PK: ticker, date)\n"
            "Note: Fiscal year-end months vary (AAPL=Sep, MSFT=Jun, WMT=Jan, banks/others=Dec)."
        )

    def execute(self, raw_sql: str) -> SQLQueryResult:
        """Validate and execute a single read-only SQL query."""
        try:
            safe_sql = validate_read_only_sql(raw_sql, max_rows=self.max_rows)
        except SQLValidationError as exc:
            return SQLQueryResult(sql=raw_sql.strip(), error=str(exc))

        try:
            with psycopg.connect(
                self.ro_dsn,
                connect_timeout=5,
                options=f"-c statement_timeout={self.timeout_seconds * 1000}",
            ) as conn:
                conn.read_only = True
                with conn.cursor() as cur:
                    cur.execute(safe_sql)
                    columns = [desc.name for desc in (cur.description or [])]
                    fetched = cur.fetchmany(self.max_rows + 1)
            truncated = len(fetched) > self.max_rows
            rows = [
                {col: _json_safe_value(val) for col, val in zip(columns, row, strict=True)}
                for row in fetched[: self.max_rows]
            ]
            return SQLQueryResult(
                sql=safe_sql,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
            )
        except psycopg.Error as exc:
            return SQLQueryResult(sql=safe_sql, error=str(exc).strip())
