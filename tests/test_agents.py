"""Unit tests for router, LangGraph workflow, parallel fan-out, and critic loop."""

from copilot.agents.graph import build_copilot_graph
from copilot.agents.router import route_question_rules
from copilot.ingest.vector_store import SearchResult
from copilot.tools.rag_tool import RAGSearchTool
from copilot.tools.sql_tool import SQLQueryResult


class StubVectorStore:
    """Fake Qdrant vector store returning deterministic 10-K hits."""

    def hybrid_search(
        self,
        query: str,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
        limit: int = 5,
    ) -> list[SearchResult]:
        t = ticker or "AAPL"
        return [
            SearchResult(
                chunk_id=f"{t}-0",
                score=0.88,
                text="Services gross margin expanded due to favorable mix and scale.",
                ticker=t,
                company=f"{t} Inc.",
                fiscal_year=fiscal_year or 2025,
                section=section or "Item 7",
                source_file=f"data/raw/10k/{t}/{t}_2025.htm",
            )
        ]


class StubSQLEngine:
    """Fake read-only SQL engine returning deterministic financial rows."""

    max_rows = 50

    def get_schema_description(self) -> str:
        return "Table financials(ticker, fiscal_year, revenue, net_income)"

    def execute(self, raw_sql: str) -> SQLQueryResult:
        return SQLQueryResult(
            sql=raw_sql,
            columns=["ticker", "net_profit_margin_pct"],
            rows=[
                {"ticker": "MSFT", "net_profit_margin_pct": 35.1},
                {"ticker": "AAPL", "net_profit_margin_pct": 24.3},
            ],
            row_count=2,
        )


def test_router_rules_classifies_docs_sql_and_both() -> None:
    """Rule router should separate qualitative, quantitative, and hybrid queries."""
    assert route_question_rules("What are JPM's main risk factors in its 10-K?").route == "docs"
    assert route_question_rules("Rank all 10 companies by diluted EPS in 2025.").route == "sql"
    hybrid = route_question_rules(
        "Compare the 2025 net profit margins of AAPL and MSFT and explain how each 10-K describes margin performance."
    )
    assert hybrid.route == "both"
    assert hybrid.tickers == ["AAPL", "MSFT"]


def test_langgraph_both_route_fans_out_and_merges_traces() -> None:
    """Hybrid question should execute both rag_agent and sql_agent and cite both sources."""
    graph = build_copilot_graph(
        rag_tool=RAGSearchTool(store=StubVectorStore()),  # type: ignore[arg-type]
        sql_engine=StubSQLEngine(),  # type: ignore[arg-type]
        chat_model=None,
        provider="fallback",
    )
    out = graph.invoke(
        {
            "question": "Compare the 2025 net profit margins of AAPL and MSFT and explain margin performance from 10-K.",
            "trace": [],
        }
    )
    nodes = [step["node"] for step in out["trace"]]
    assert "router" in nodes
    assert "rag_agent" in nodes
    assert "sql_agent" in nodes
    assert "draft_writer" in nodes
    assert "critic" in nodes
    assert "final_writer" in nodes
    assert out["critic_approved"] is True
    assert "[PostgreSQL]" in out["final_answer"]
    assert "Item 7]" in out["final_answer"]


def test_langgraph_sql_only_skips_rag() -> None:
    """SQL-only query should skip rag_agent."""
    graph = build_copilot_graph(
        rag_tool=RAGSearchTool(store=StubVectorStore()),  # type: ignore[arg-type]
        sql_engine=StubSQLEngine(),  # type: ignore[arg-type]
        chat_model=None,
        provider="fallback",
    )
    out = graph.invoke(
        {"question": "Which company had the highest net income in 2025?", "trace": []}
    )
    nodes = [step["node"] for step in out["trace"]]
    assert out["route"] == "sql"
    assert "sql_agent" in nodes
    assert "rag_agent" not in nodes


def test_langgraph_llm_mode_executes_router_sql_writer_and_critic() -> None:
    """LLM-mode graph should parse JSON router/critic outputs and synthesize cited prose."""

    class FakeResponse:
        def __init__(self, content: str) -> None:
            self.content = content

    class FakeChatModel:
        def invoke(self, messages: list[tuple[str, str]]) -> FakeResponse:
            system_msg = messages[0][1].lower()
            if "routing agent" in system_msg:
                return FakeResponse(
                    '{"route": "both", "tickers": ["MSFT"], "fiscal_years": [2025], "rationale": "hybrid"}'
                )
            if "postgresql analyst" in system_msg:
                return FakeResponse(
                    "SELECT ticker, net_income FROM financials WHERE fiscal_year = 2025 LIMIT 5"
                )
            if "qa critic" in system_msg:
                return FakeResponse(
                    '{"approved": true, "score": 0.95, "issues": [], "suggestions": []}'
                )
            return FakeResponse(
                "MSFT reported strong margin performance [PostgreSQL] driven by cloud mix [MSFT FY2025 Item 7]."
            )

    graph = build_copilot_graph(
        rag_tool=RAGSearchTool(store=StubVectorStore()),  # type: ignore[arg-type]
        sql_engine=StubSQLEngine(),  # type: ignore[arg-type]
        chat_model=FakeChatModel(),
        provider="gemini",
    )
    out = graph.invoke(
        {
            "question": "Compare MSFT margin and explain drivers from its 10-K.",
            "trace": [],
        }
    )
    assert out["route"] == "both"
    assert out["route_method"] == "llm"
    assert out["critic_method"] == "llm"
    assert out["critic_approved"] is True
    assert out["critic_score"] == 0.95
    assert "[PostgreSQL]" in out["final_answer"]
    assert "[MSFT FY2025 Item 7]" in out["final_answer"]
