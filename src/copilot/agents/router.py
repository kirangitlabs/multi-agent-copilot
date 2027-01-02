"""Rule-based and LLM-assisted query router for docs / sql / both."""

from __future__ import annotations

import logging
import re
from typing import Any

from copilot.agents.prompts import ROUTER_SYSTEM_PROMPT
from copilot.agents.state import RouteDecision, RouteType
from copilot.common import extract_json_object
from copilot.llm import extract_text_content
from copilot.tools.rag_tool import extract_entities

logger = logging.getLogger(__name__)

_SQL_STRONG_RE = re.compile(
    r"\b("
    r"highest|lowest|largest|smallest|steepest|fastest|biggest|"
    r"rank|ranking|top\s+\d+|average|avg|sum|total\s+trading\s+volume|"
    r"single-day|closing\s+price|stock\s+price|trading\s+volume|drawdown|"
    r"revenue\s+growth|eps\s+growth|percentage|percent|pct|"
    r"debt-to-assets|margin|margins|ratio|per\s+employee|"
    r"compare\b.*\b(total\s+assets|margins?|revenue|net\s+income|eps)|"
    r"net\s+income|total\s+assets|total\s+liabilities|eps_diluted|stock_prices|"
    r"list\s+all\s+companies|which\s+\d+\s+companies|"
    r"change\s+from\s+202\d\s+to\s+202\d|"
    r"drop\s+in\s+net\s+income|decline\s+in\s+net\s+income"
    r")\b",
    re.IGNORECASE,
)

_DOCS_STRONG_RE = re.compile(
    r"\b("
    r"10-k|item\s*1a?|item\s*7a?|md&a|"
    r"risk\s+factors?|risks?|warnings?|warns?|describes?|describe|"
    r"discloses?|disclose|highlights?|highlight|explains?|explain|explaining|"
    r"credits?|credit|says?\s+about|cite|cites|reasons?|"
    r"supply\s+chain|manufacturing|concentration|cybersecurity|governance|"
    r"competition|regulatory|capital\s+requirements|stress-test|"
    r"business\s+segments?|revenue\s+model|patent|pipeline|"
    r"e-commerce|omnichannel|strategy|strategic\s+initiatives?|"
    r"litigation|product\s+liability|contingencies|medical\s+cost|"
    r"growth\s+drivers?|margin\s+performance|operational\s+or\s+product|"
    r"capital\s+structure|leverage\s+risks?|macro|share\s+repurchases?|"
    r"earnings\s+drivers?|interest\s+rate\s+sensitivity|r&d|ai\s+investment"
    r")\b",
    re.IGNORECASE,
)

_VALID_ROUTES: frozenset[str] = frozenset({"docs", "sql", "both"})


def route_question_rules(question: str) -> RouteDecision:
    """Deterministically route a financial question to 'docs', 'sql', or 'both'."""
    entities = extract_entities(question)
    has_sql = bool(_SQL_STRONG_RE.search(question))
    has_docs = bool(_DOCS_STRONG_RE.search(question))

    route: RouteType
    if has_sql and has_docs:
        route = "both"
        rationale = (
            "Question combines quantitative database metrics with qualitative 10-K disclosures."
        )
    elif has_sql:
        route = "sql"
        rationale = "Question asks for structured financial metrics, rankings, ratios, or prices."
    elif has_docs:
        route = "docs"
        rationale = (
            "Question asks for qualitative disclosures, risks, or strategy from 10-K filings."
        )
    else:
        route = "both"
        rationale = (
            "Ambiguous question; defaulting to both 10-K search and SQL lookup for coverage."
        )

    return RouteDecision(
        route=route,
        tickers=entities.tickers,
        fiscal_years=entities.fiscal_years,
        section=entities.section,
        rationale=rationale,
        method="rule",
    )


def _parse_llm_route_payload(
    payload: dict[str, Any],
    fallback_tickers: list[str],
    fallback_years: list[int],
    fallback_section: str | None,
) -> RouteDecision | None:
    """Validate and coerce an LLM JSON routing payload into a RouteDecision."""
    raw_route = payload.get("route")
    if raw_route not in _VALID_ROUTES:
        return None
    tickers = [
        str(t).upper() for t in (payload.get("tickers") or fallback_tickers) if isinstance(t, str)
    ]
    years = [int(y) for y in (payload.get("fiscal_years") or fallback_years) if str(y).isdigit()]
    section = payload.get("section") or fallback_section
    return RouteDecision(
        route=raw_route,
        tickers=list(dict.fromkeys(tickers)),
        fiscal_years=sorted(set(years)),
        section=str(section) if isinstance(section, str) else None,
        rationale=str(payload.get("rationale", "Routed by LLM.")),
        method="llm",
    )


def route_question(question: str, chat_model: Any | None = None) -> RouteDecision:
    """Route a question using the LLM when available, falling back cleanly to rules."""
    if chat_model is None:
        return route_question_rules(question)

    entities = extract_entities(question)
    try:
        response = chat_model.invoke(
            [("system", ROUTER_SYSTEM_PROMPT), ("human", f"Question: {question}")]
        )
        payload = extract_json_object(extract_text_content(response))
        if payload:
            parsed = _parse_llm_route_payload(
                payload, entities.tickers, entities.fiscal_years, entities.section
            )
            if parsed is not None:
                return parsed
    except Exception as exc:  # noqa: BLE001
        logger.debug("LLM routing failed; using rules: %s", exc)

    return route_question_rules(question).model_copy(update={"method": "rule_fallback"})
