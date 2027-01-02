"""Formatting, deterministic fallback synthesis, citation building, and rule-based critic."""

from __future__ import annotations

import re
from typing import Any

from copilot.agents.state import CopilotState, CriticReview

CITATION_RE = re.compile(r"\[(?:PostgreSQL|[A-Z]{1,6}\s+FY\d{4}\s+Item\s+\w+)\]")
_FALLBACK_NOTE = (
    "*Note: Generated in deterministic fallback mode (no `GEMINI_API_KEY` configured). "
    "All figures and excerpts come directly from PostgreSQL and Qdrant.*\n\n"
)


def format_sql_context(sql_result: dict[str, Any] | None) -> str:
    """Format SQL query and rows into compact prompt context."""
    if not sql_result:
        return "No SQL query executed."
    if sql_result.get("error"):
        return f"SQL Query:\n{sql_result.get('sql', '')}\nError: {sql_result['error']}"

    columns = sql_result.get("columns", [])
    rows = sql_result.get("rows", [])
    if not rows:
        return f"SQL Query:\n{sql_result.get('sql', '')}\nReturned 0 rows."

    header = " | ".join(str(c) for c in columns)
    body_lines = [" | ".join(str(r.get(c, "")) for c in columns) for r in rows[:25]]
    note = f"\n... ({len(rows) - 25} more rows)" if len(rows) > 25 else ""
    return (
        f"SQL Query:\n{sql_result.get('sql', '')}\n"
        f"Rows ({len(rows)}):\n{header}\n" + "\n".join(body_lines) + note
    )


def format_rag_context(rag_results: list[dict[str, Any]], rag_error: str | None = None) -> str:
    """Format retrieved 10-K chunks into compact prompt context with citation tags."""
    if rag_error:
        return f"Document retrieval error: {rag_error}"
    if not rag_results:
        return "No 10-K document chunks retrieved."

    blocks: list[str] = []
    for item in rag_results:
        default_cite = f"[{item.get('ticker')} FY{item.get('fiscal_year')} {item.get('section')}]"
        citation = item.get("citation", default_cite)
        snippet = str(item.get("text", "")).strip()
        blocks.append(f"{citation} (score={item.get('score')}):\n{snippet}")
    return "\n\n---\n\n".join(blocks)


def _format_number(value: Any) -> str:
    """Format large numeric values compactly for fallback prose answers."""
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, float):
        if abs(value) >= 1_000_000_000:
            return f"${value / 1_000_000_000:,.2f}B"
        if abs(value) >= 1_000_000:
            return f"${value / 1_000_000:,.2f}M"
        return f"{value:,.2f}"
    if isinstance(value, int) and abs(value) >= 1_000_000:
        return f"{value:,}"
    return str(value)


def _format_sql_fallback_section(sql_result: dict[str, Any]) -> str:
    """Render deterministic markdown section for SQL query output."""
    if sql_result.get("error"):
        return (
            "### Quantitative Analysis (PostgreSQL)\n"
            f"- Query failed or was blocked by safety guardrails: `{sql_result['error']}` [PostgreSQL]"
        )
    rows = sql_result.get("rows") or []
    cols = sql_result.get("columns") or []
    if not rows:
        return (
            "### Quantitative Findings (PostgreSQL)\n- No matching rows were returned [PostgreSQL]."
        )

    bullets = [
        "- " + " | ".join(f"**{c}**: {_format_number(row.get(c))}" for c in cols) + " [PostgreSQL]"
        for row in rows[:10]
    ]
    extra = f"\n\n*(Showing top 10 of {len(rows)} rows.)*" if len(rows) > 10 else ""
    return "### Quantitative Findings (PostgreSQL)\n" + "\n".join(bullets) + extra


def _format_rag_fallback_section(
    rag_results: list[dict[str, Any]],
    rag_error: str | None,
) -> str:
    """Render deterministic markdown section for retrieved 10-K excerpts."""
    if rag_error:
        return (
            "### Qualitative Findings (SEC 10-K Filings)\n"
            f"- Document search was unavailable: `{rag_error}`"
        )
    if not rag_results:
        return (
            "### Qualitative Findings (SEC 10-K Filings)\n"
            "- No relevant 10-K chunks were found in Qdrant for this query."
        )
    bullets = []
    for item in rag_results[:4]:
        text = " ".join(str(item.get("text", "")).split())
        excerpt = text[:320] + ("..." if len(text) > 320 else "")
        bullets.append(f"- {excerpt} {item.get('citation', '')}")
    return "### Qualitative Findings (SEC 10-K Filings)\n" + "\n".join(bullets)


def build_fallback_draft(state: CopilotState) -> str:
    """Synthesize a grounded, cited answer deterministically when no LLM key is set."""
    sections: list[str] = []
    route = state.get("route", "both")
    sql_result = state.get("sql_result")

    if route in {"sql", "both"} and sql_result:
        sections.append(_format_sql_fallback_section(sql_result))
    if route in {"docs", "both"}:
        sections.append(
            _format_rag_fallback_section(state.get("rag_results") or [], state.get("rag_error"))
        )
    if not sections:
        return "No data sources returned evidence for this question."
    return _FALLBACK_NOTE + "\n\n".join(sections)


def rule_based_critic(state: CopilotState) -> CriticReview:
    """Verify citation presence, tool error handling, and grounding without an LLM."""
    draft = state.get("draft_answer", "")
    route = state.get("route", "both")
    rag_results = state.get("rag_results") or []
    sql_result = state.get("sql_result") or {}
    issues: list[str] = []
    suggestions: list[str] = []

    citations_found = CITATION_RE.findall(draft)
    has_sql_rows = bool(sql_result.get("rows"))
    if not draft.strip():
        issues.append("Draft answer is empty.")
        suggestions.append("Synthesize an answer from available tool outputs.")
    if route in {"sql", "both"} and has_sql_rows and "[PostgreSQL]" not in draft:
        issues.append("SQL rows are present but [PostgreSQL] citation is missing.")
        suggestions.append("Add [PostgreSQL] inline citations for quantitative figures.")
    if (
        route in {"docs", "both"}
        and rag_results
        and not any(c != "[PostgreSQL]" for c in citations_found)
    ):
        issues.append("10-K chunks were retrieved but no [TICKER FYXXXX Item X] citation appears.")
        suggestions.append("Cite retrieved 10-K excerpts inline with their exact citation tag.")

    if has_sql_rows:
        cols = sql_result.get("columns", [])
        rows = sql_result.get("rows", [])
        period_ends = {str(r.get("period_end")) for r in rows if r.get("period_end")}
        if (
            "fiscal_year" in cols
            and len({r.get("ticker") for r in rows if r.get("ticker")}) > 1
            and not period_ends
            and "fiscal year" not in draft.lower()
        ):
            suggestions.append("Consider noting differing fiscal year-end dates across companies.")

    score = max(0.0, round(1.0 - 0.35 * len(issues), 2))
    return CriticReview(
        approved=not issues,
        score=score,
        issues=issues,
        suggestions=suggestions,
        method="rule",
    )


def build_citations(state: CopilotState) -> list[dict[str, Any]]:
    """Collect structured provenance citations from SQL and RAG outputs."""
    citations: list[dict[str, Any]] = []
    sql_result = state.get("sql_result")
    if sql_result and not sql_result.get("error") and sql_result.get("rows"):
        citations.append(
            {
                "label": "[PostgreSQL]",
                "source_type": "postgres",
                "snippet": f"{sql_result.get('row_count', 0)} rows returned from SQL query.",
            }
        )
    for item in state.get("rag_results") or []:
        text = " ".join(str(item.get("text", "")).split())
        citations.append(
            {
                "label": item.get("citation", ""),
                "source_type": "10-K",
                "ticker": item.get("ticker"),
                "fiscal_year": item.get("fiscal_year"),
                "section": item.get("section"),
                "source_file": item.get("source_file"),
                "score": item.get("score"),
                "snippet": text[:240],
            }
        )
    return citations
