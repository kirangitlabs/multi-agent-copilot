"""Unit tests for FastAPI endpoints using TestClient and stubbed graph."""

from fastapi.testclient import TestClient

from copilot.agents.graph import build_copilot_graph
from copilot.api.app import create_app
from copilot.config import Settings
from copilot.tools.rag_tool import RAGSearchTool
from tests.test_agents import StubSQLEngine, StubVectorStore


def _make_client() -> TestClient:
    graph = build_copilot_graph(
        rag_tool=RAGSearchTool(store=StubVectorStore()),  # type: ignore[arg-type]
        sql_engine=StubSQLEngine(),  # type: ignore[arg-type]
        chat_model=None,
        provider="fallback",
    )
    app = create_app(
        settings=Settings(llm_provider="fallback"),
        compiled_graph=graph,
        provider_override="fallback",
    )
    return TestClient(app)


def test_health_and_ui_endpoints() -> None:
    """GET /health and GET / should return 200 OK."""
    client = _make_client()
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["provider"] == "fallback"

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Multi-Agent Research" in ui.text


def test_ask_endpoint_returns_structured_cited_response() -> None:
    """POST /ask should return route, answer, citations, critic verdict, and trace."""
    client = _make_client()
    res = client.post(
        "/ask",
        json={
            "question": "Compare 2025 net profit margins of AAPL and MSFT and explain from their 10-K.",
            "tickers": [],
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["route"] == "both"
    assert payload["critic_approved"] is True
    assert "[PostgreSQL]" in payload["answer"]
    assert len(payload["citations"]) >= 2
    assert len(payload["trace"]) >= 5


def test_metrics_endpoint_returns_json() -> None:
    """GET /metrics should return results dict from results/*.json."""
    client = _make_client()
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "results" in res.json()


def test_ready_returns_503_when_unready_and_200_when_ready(monkeypatch: object) -> None:
    """GET /ready must return HTTP 503 when dependencies are down for K8s readiness probes."""
    import importlib

    import pytest

    app_module = importlib.import_module("copilot.api.app")
    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    client = _make_client()
    monkeypatch.setattr(app_module, "check_postgres", lambda _cfg: {"ok": False, "error": "down"})
    monkeypatch.setattr(app_module, "check_qdrant", lambda _cfg: {"ok": False, "error": "missing"})
    res_down = client.get("/ready")
    assert res_down.status_code == 503
    assert res_down.json()["ready"] is False

    monkeypatch.setattr(app_module, "check_postgres", lambda _cfg: {"ok": True})
    monkeypatch.setattr(app_module, "check_qdrant", lambda _cfg: {"ok": True})
    res_up = client.get("/ready")
    assert res_up.status_code == 200
    assert res_up.json()["ready"] is True
