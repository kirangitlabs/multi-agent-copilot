"""FastAPI application serving the Multi-Agent Research and Analytics Copilot."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from copilot.api.schemas import (
    AskRequest,
    AskResponse,
    CompanyItem,
    HealthResponse,
    ReadinessResponse,
)
from copilot.api.service import (
    CopilotService,
    check_postgres,
    check_qdrant,
    fetch_companies,
    load_metrics_reports,
)
from copilot.config import Settings

logger = logging.getLogger("copilot.api")
STATIC_DIR = Path(__file__).parent / "static"


def _to_ask_response(
    question: str,
    result: dict[str, Any],
    provider: str,
    latency_ms: float,
) -> AskResponse:
    """Map raw LangGraph output dict into the AskResponse API schema."""
    return AskResponse(
        question=question,
        answer=str(result.get("final_answer", "")),
        route=str(result.get("route", "both")),
        route_rationale=str(result.get("route_rationale", "")),
        route_method=str(result.get("route_method", "rule")),
        provider=str(result.get("provider", provider)),
        tickers=list(result.get("tickers") or []),
        fiscal_years=list(result.get("fiscal_years") or []),
        sql_result=result.get("sql_result"),
        rag_results=list(result.get("rag_results") or []),
        rag_error=result.get("rag_error"),
        citations=list(result.get("citations") or []),
        critic_approved=bool(result.get("critic_approved", True)),
        critic_score=float(result.get("critic_score", 1.0)),
        critic_issues=list(result.get("critic_issues") or []),
        critic_method=str(result.get("critic_method", "rule")),
        trace=list(result.get("trace") or []),
        latency_ms=latency_ms,
    )


def create_app(
    settings: Settings | None = None,
    compiled_graph: Any | None = None,
    provider_override: str | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or Settings()
    service = CopilotService(
        cfg, compiled_graph=compiled_graph, provider_override=provider_override
    )
    app = FastAPI(
        title="Multi-Agent Research & Analytics Copilot",
        version="0.1.0",
        description=(
            "LangGraph multi-agent copilot routing financial questions across "
            "Qdrant hybrid RAG (SEC 10-K filings) and read-only PostgreSQL Text-to-SQL."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        """Serve the single-page research copilot web UI."""
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="UI assets not found.")
        return FileResponse(index_path)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Liveness check endpoint."""
        return HealthResponse(status="ok", provider=service.active_provider)

    @app.get(
        "/ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse, "description": "Dependency not ready"}},
    )
    def ready() -> JSONResponse:
        """Readiness check verifying PostgreSQL and Qdrant (returns 503 when unready)."""
        pg = check_postgres(cfg)
        qd = check_qdrant(cfg)
        payload = ReadinessResponse(
            ready=bool(pg.get("ok") and qd.get("ok")),
            postgres=pg,
            qdrant=qd,
        )
        return JSONResponse(
            status_code=200 if payload.ready else 503,
            content=payload.model_dump(),
        )

    @app.get("/companies", response_model=list[CompanyItem])
    def list_companies() -> list[CompanyItem]:
        """List all tracked public companies from PostgreSQL."""
        try:
            return fetch_companies(cfg)
        except psycopg.Error as exc:
            raise HTTPException(status_code=503, detail=f"PostgreSQL unavailable: {exc}") from exc

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        """Return measured JSON reports saved in results/*.json."""
        return {"results": load_metrics_reports(cfg.results_dir)}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        """Execute the LangGraph multi-agent workflow for a financial question."""
        t0 = time.perf_counter()
        question = request.question.strip()
        graph, provider = service.get_graph()
        try:
            result = graph.invoke(
                {
                    "question": question,
                    "filter_tickers": [t.upper() for t in request.tickers],
                    "filter_fiscal_year": request.fiscal_year,
                    "trace": [],
                }
            )
        except Exception as exc:
            logger.exception("Copilot workflow failed")
            raise HTTPException(status_code=500, detail=f"Workflow failed: {exc}") from exc
        return _to_ask_response(
            question, result, provider, round((time.perf_counter() - t0) * 1000, 1)
        )

    return app


app = create_app()
