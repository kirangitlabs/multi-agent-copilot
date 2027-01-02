"""Pydantic request and response schemas for the FastAPI copilot service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Input payload for POST /ask."""

    question: str = Field(..., min_length=3, max_length=1000, description="Financial question.")
    tickers: list[str] = Field(default_factory=list, description="Optional ticker filters.")
    fiscal_year: int | None = Field(default=None, ge=2020, le=2030)


class AskResponse(BaseModel):
    """Structured output returned by POST /ask."""

    question: str
    answer: str
    route: str
    route_rationale: str
    route_method: str
    provider: str
    tickers: list[str] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)
    sql_result: dict[str, Any] | None = None
    rag_results: list[dict[str, Any]] = Field(default_factory=list)
    rag_error: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    critic_approved: bool = True
    critic_score: float = 1.0
    critic_issues: list[str] = Field(default_factory=list)
    critic_method: str = "rule"
    trace: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0


class CompanyItem(BaseModel):
    """Company metadata row returned by GET /companies."""

    ticker: str
    name: str
    sector: str
    industry: str
    hq_city: str
    hq_state: str
    hq_country: str
    employees: int | None = None


class HealthResponse(BaseModel):
    """Service liveness status."""

    status: str
    provider: str
    version: str = "0.1.0"


class ReadinessResponse(BaseModel):
    """Dependency readiness status for PostgreSQL and Qdrant."""

    ready: bool
    postgres: dict[str, Any]
    qdrant: dict[str, Any]
