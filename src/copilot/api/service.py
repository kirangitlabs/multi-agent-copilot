"""Service helpers for FastAPI health checks, company queries, metrics, and lazy graph init."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psycopg
from qdrant_client import QdrantClient

from copilot.agents import create_copilot_from_settings
from copilot.api.schemas import CompanyItem
from copilot.config import Settings
from copilot.llm import resolve_llm_provider

REPORT_FILES: tuple[str, ...] = (
    "data_manifest.json",
    "etl_report.json",
    "ingest_report.json",
    "retrieval_check.json",
    "eval_report.json",
    "lora_report.json",
)


class CopilotService:
    """Lazy runtime container holding the compiled LangGraph and active provider name."""

    def __init__(
        self,
        settings: Settings,
        compiled_graph: Any | None = None,
        provider_override: str | None = None,
    ) -> None:
        self.settings = settings
        self._graph = compiled_graph
        self._provider = provider_override

    @property
    def active_provider(self) -> str:
        """Return currently resolved LLM provider without initializing Qdrant/Postgres."""
        return self._provider or resolve_llm_provider(self.settings)

    def get_graph(self) -> tuple[Any, str]:
        """Lazily build and cache the compiled LangGraph workflow."""
        if self._graph is None:
            self._graph, self._provider = create_copilot_from_settings(self.settings)
        return self._graph, self.active_provider


def check_postgres(settings: Settings) -> dict[str, Any]:
    """Verify read-only connectivity and row counts in PostgreSQL."""
    try:
        with (
            psycopg.connect(settings.postgres_ro_dsn, connect_timeout=3) as conn,
            conn.cursor() as cur,
        ):
            cur.execute("SELECT COUNT(*) FROM companies")
            companies = int(cur.fetchone()[0])  # type: ignore[index]
            cur.execute("SELECT COUNT(*) FROM financials")
            financials = int(cur.fetchone()[0])  # type: ignore[index]
            cur.execute("SELECT COUNT(*) FROM stock_prices")
            prices = int(cur.fetchone()[0])  # type: ignore[index]
        return {
            "ok": True,
            "companies": companies,
            "financials": financials,
            "stock_prices": prices,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def check_qdrant(settings: Settings) -> dict[str, Any]:
    """Verify connectivity and point count in Qdrant."""
    try:
        client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=3)
        if not client.collection_exists(settings.qdrant_collection):
            return {
                "ok": False,
                "collection": settings.qdrant_collection,
                "points": 0,
                "error": "Collection missing",
            }
        info = client.get_collection(settings.qdrant_collection)
        return {
            "ok": True,
            "collection": settings.qdrant_collection,
            "points": int(info.points_count or 0),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "collection": settings.qdrant_collection, "error": str(exc)}


def fetch_companies(settings: Settings) -> list[CompanyItem]:
    """Query tracked public companies from PostgreSQL."""
    with psycopg.connect(settings.postgres_ro_dsn, connect_timeout=3) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT ticker, name, sector, industry, hq_city, hq_state, hq_country, employees "
            "FROM companies ORDER BY ticker"
        )
        rows = cur.fetchall()
    return [
        CompanyItem(
            ticker=str(r[0]),
            name=str(r[1]),
            sector=str(r[2]),
            industry=str(r[3]),
            hq_city=str(r[4]),
            hq_state=str(r[5]),
            hq_country=str(r[6]),
            employees=int(r[7]) if r[7] is not None else None,
        )
        for r in rows
    ]


def load_metrics_reports(results_dir: Path) -> dict[str, Any]:
    """Load compact JSON summaries from results/*.json."""
    reports: dict[str, Any] = {}
    for filename in REPORT_FILES:
        path = results_dir / filename
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if filename == "data_manifest.json":
            reports[filename] = {
                "generated_at": data.get("generated_at"),
                "tickers": data.get("tickers"),
                "counts": data.get("counts"),
            }
        elif filename == "ingest_report.json":
            reports[filename] = {k: v for k, v in data.items() if k != "filings"}
        else:
            reports[filename] = data
    return reports
