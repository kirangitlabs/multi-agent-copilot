"""Individual LangGraph node implementations for the multi-agent copilot."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from copilot.agents.formatting import (
    build_citations,
    build_fallback_draft,
    format_rag_context,
    format_sql_context,
    rule_based_critic,
)
from copilot.agents.prompts import CRITIC_SYSTEM_PROMPT, SQL_SYSTEM_PROMPT, WRITER_SYSTEM_PROMPT
from copilot.agents.router import route_question
from copilot.agents.state import CopilotState, CriticReview
from copilot.common import extract_json_object
from copilot.llm import extract_text_content
from copilot.tools.rag_tool import RAGSearchTool, serialize_search_result
from copilot.tools.sql_tool import SafeSQLEngine, SQLQueryResult, fallback_sql_for_question

logger = logging.getLogger(__name__)
NodeFn = Callable[[CopilotState], dict[str, Any]]


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def make_router_node(chat_model: Any | None, provider: str, max_revisions: int) -> NodeFn:
    """Create the router node classifying docs / sql / both."""

    def router_node(state: CopilotState) -> dict[str, Any]:
        t0 = time.perf_counter()
        decision = route_question(state["question"], chat_model=chat_model)
        merged_tickers = list(dict.fromkeys((state.get("filter_tickers") or []) + decision.tickers))
        filter_year = state.get("filter_fiscal_year")
        years = [filter_year] if filter_year is not None else decision.fiscal_years
        return {
            "route": decision.route,
            "route_rationale": decision.rationale,
            "route_method": decision.method,
            "tickers": merged_tickers,
            "fiscal_years": years,
            "section": decision.section,
            "max_revisions": state.get("max_revisions", max_revisions),
            "revision_count": 0,
            "provider": provider,
            "trace": [
                {
                    "node": "router",
                    "route": decision.route,
                    "method": decision.method,
                    "tickers": merged_tickers,
                    "fiscal_years": years,
                    "section": decision.section,
                    "duration_ms": _elapsed_ms(t0),
                }
            ],
        }

    return router_node


def make_rag_agent_node(rag_tool: RAGSearchTool) -> NodeFn:
    """Create the Qdrant hybrid retrieval agent node."""

    def rag_agent_node(state: CopilotState) -> dict[str, Any]:
        t0 = time.perf_counter()
        fiscal_years = state.get("fiscal_years") or []
        fiscal_year = fiscal_years[-1] if len(fiscal_years) == 1 else None
        try:
            hits = rag_tool.search(
                query=state["question"],
                tickers=state.get("tickers") or None,
                fiscal_year=fiscal_year,
                section=state.get("section"),
            )
            if not hits and (fiscal_year is not None or state.get("section") is not None):
                hits = rag_tool.search(
                    query=state["question"], tickers=state.get("tickers") or None
                )
            serialized = [serialize_search_result(h) for h in hits]
            error: str | None = None
        except Exception as exc:  # noqa: BLE001
            serialized = []
            error = str(exc)
        return {
            "rag_results": serialized,
            "rag_error": error,
            "trace": [
                {
                    "node": "rag_agent",
                    "hits": len(serialized),
                    "error": error,
                    "duration_ms": _elapsed_ms(t0),
                }
            ],
        }

    return rag_agent_node


def _run_llm_sql_with_retry(
    chat_model: Any,
    sql_engine: SafeSQLEngine,
    question: str,
    tickers: list[str] | None,
    fiscal_years: list[int] | None,
) -> tuple[SQLQueryResult, int]:
    """Generate and execute SQL via LLM, retrying once on database or validation errors."""
    schema = sql_engine.get_schema_description()
    last_error = ""
    result = SQLQueryResult(sql="", error="SQL execution did not run.")
    for attempt in range(1, 3):
        prompt = f"Schema:\n{schema}\n\nQuestion: {question}"
        if last_error:
            prompt += f"\n\nPrevious SQL failed with error:\n{last_error}\nFix the SQL."
        try:
            resp = chat_model.invoke([("system", SQL_SYSTEM_PROMPT), ("human", prompt)])
            sql_text = extract_text_content(resp)
        except Exception as exc:  # noqa: BLE001
            logger.debug("LLM SQL generation failed; using fallback template: %s", exc)
            sql_text = fallback_sql_for_question(
                question=question,
                tickers=tickers,
                fiscal_years=fiscal_years,
                max_rows=sql_engine.max_rows,
            )
        result = sql_engine.execute(sql_text)
        if not result.error:
            return result, attempt
        last_error = result.error
    return result, 2


def make_sql_agent_node(sql_engine: SafeSQLEngine, chat_model: Any | None) -> NodeFn:
    """Create the read-only PostgreSQL Text-to-SQL agent node."""

    def sql_agent_node(state: CopilotState) -> dict[str, Any]:
        t0 = time.perf_counter()
        question = state["question"]
        tickers = state.get("tickers") or None
        fiscal_years = state.get("fiscal_years") or None
        if chat_model is None:
            sql_text = fallback_sql_for_question(
                question=question,
                tickers=tickers,
                fiscal_years=fiscal_years,
                max_rows=sql_engine.max_rows,
            )
            result = sql_engine.execute(sql_text)
            attempts = 1
        else:
            result, attempts = _run_llm_sql_with_retry(
                chat_model, sql_engine, question, tickers, fiscal_years
            )
        return {
            "sql_result": result.to_dict(),
            "sql_attempts": attempts,
            "trace": [
                {
                    "node": "sql_agent",
                    "attempts": attempts,
                    "row_count": result.row_count,
                    "error": result.error,
                    "duration_ms": _elapsed_ms(t0),
                }
            ],
        }

    return sql_agent_node


def make_draft_writer_node(chat_model: Any | None) -> NodeFn:
    """Create the draft writer node synthesizing SQL and 10-K evidence."""

    def draft_writer_node(state: CopilotState) -> dict[str, Any]:
        t0 = time.perf_counter()
        issues = state.get("critic_issues") or []
        suggestions = state.get("critic_suggestions") or []
        if chat_model is None:
            draft = build_fallback_draft(state)
        else:
            sql_ctx = format_sql_context(state.get("sql_result"))
            rag_ctx = format_rag_context(state.get("rag_results") or [], state.get("rag_error"))
            feedback = (
                f"\n\nCritic Feedback from Previous Draft (address all points):\n"
                f"Issues: {issues}\nSuggestions: {suggestions}"
                if issues or suggestions
                else ""
            )
            prompt = (
                f"Question: {state['question']}\n\n"
                f"SQL Evidence:\n{sql_ctx}\n\n"
                f"10-K Evidence:\n{rag_ctx}{feedback}"
            )
            try:
                resp = chat_model.invoke([("system", WRITER_SYSTEM_PROMPT), ("human", prompt)])
                draft = extract_text_content(resp)
            except Exception as exc:  # noqa: BLE001
                logger.debug("LLM writer failed; using fallback draft: %s", exc)
                draft = build_fallback_draft(state)
        return {
            "draft_answer": draft,
            "revision_count": state.get("revision_count", 0) + (1 if issues else 0),
            "trace": [
                {
                    "node": "draft_writer",
                    "chars": len(draft),
                    "is_revision": bool(issues),
                    "duration_ms": _elapsed_ms(t0),
                }
            ],
        }

    return draft_writer_node


def make_critic_node(chat_model: Any | None) -> NodeFn:
    """Create the critic node checking citations and grounding."""

    def critic_node(state: CopilotState) -> dict[str, Any]:
        t0 = time.perf_counter()
        review = rule_based_critic(state)
        if chat_model is not None and review.approved:
            sql_ctx = format_sql_context(state.get("sql_result"))
            rag_ctx = format_rag_context(state.get("rag_results") or [], state.get("rag_error"))
            prompt = (
                f"Question: {state['question']}\n\n"
                f"Draft Answer:\n{state.get('draft_answer', '')}\n\n"
                f"SQL Evidence:\n{sql_ctx}\n\n10-K Evidence:\n{rag_ctx}"
            )
            try:
                resp = chat_model.invoke([("system", CRITIC_SYSTEM_PROMPT), ("human", prompt)])
                payload = extract_json_object(extract_text_content(resp))
                if payload and isinstance(payload.get("approved"), bool):
                    review = CriticReview(
                        approved=payload["approved"],
                        score=float(payload.get("score", 1.0 if payload["approved"] else 0.5)),
                        issues=[str(i) for i in payload.get("issues", [])],
                        suggestions=[str(s) for s in payload.get("suggestions", [])],
                        method="llm",
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug("LLM critic failed; keeping rule review: %s", exc)
        return {
            "critic_approved": review.approved,
            "critic_score": review.score,
            "critic_issues": review.issues,
            "critic_suggestions": review.suggestions,
            "critic_method": review.method,
            "trace": [
                {
                    "node": "critic",
                    "approved": review.approved,
                    "score": review.score,
                    "issues": review.issues,
                    "method": review.method,
                    "duration_ms": _elapsed_ms(t0),
                }
            ],
        }

    return critic_node


def make_final_writer_node() -> NodeFn:
    """Create the terminal node assembling final answer and structured citations."""

    def final_writer_node(state: CopilotState) -> dict[str, Any]:
        t0 = time.perf_counter()
        citations = build_citations(state)
        final_text = state.get("draft_answer", "").strip() or (
            "Unable to generate an answer from the available data sources."
        )
        return {
            "final_answer": final_text,
            "citations": citations,
            "trace": [
                {
                    "node": "final_writer",
                    "citations_count": len(citations),
                    "duration_ms": _elapsed_ms(t0),
                }
            ],
        }

    return final_writer_node
