"""Typed state and output models for the LangGraph multi-agent copilot."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

RouteType = Literal["docs", "sql", "both"]


class RouteDecision(BaseModel):
    """Router output deciding which agent branch(es) to invoke."""

    route: RouteType = Field(description="One of: docs, sql, both.")
    tickers: list[str] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)
    section: str | None = None
    rationale: str = ""
    method: str = "rule"


class CriticReview(BaseModel):
    """Critic verification verdict on the draft answer."""

    approved: bool = True
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    method: str = "rule"


class CitationItem(BaseModel):
    """Structured provenance citation returned alongside the final answer."""

    label: str
    source_type: Literal["10-K", "postgres"]
    ticker: str | None = None
    fiscal_year: int | None = None
    section: str | None = None
    source_file: str | None = None
    score: float | None = None
    snippet: str = ""


class CopilotState(TypedDict, total=False):
    """Shared graph state flowing through LangGraph nodes."""

    question: str
    filter_tickers: list[str]
    filter_fiscal_year: int | None
    route: RouteType
    route_rationale: str
    route_method: str
    tickers: list[str]
    fiscal_years: list[int]
    section: str | None

    # Tool outputs
    rag_results: list[dict[str, Any]]
    rag_error: str | None
    sql_result: dict[str, Any] | None
    sql_attempts: int

    # Generation & verification
    draft_answer: str
    critic_approved: bool
    critic_score: float
    critic_issues: list[str]
    critic_suggestions: list[str]
    critic_method: str
    revision_count: int
    max_revisions: int

    # Final output & trace
    final_answer: str
    citations: list[dict[str, Any]]
    trace: Annotated[list[dict[str, Any]], operator.add]
    provider: str
