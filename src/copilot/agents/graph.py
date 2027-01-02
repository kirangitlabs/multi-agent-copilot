"""LangGraph multi-agent research and analytics copilot graph assembly."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from copilot.agents.nodes import (
    make_critic_node,
    make_draft_writer_node,
    make_final_writer_node,
    make_rag_agent_node,
    make_router_node,
    make_sql_agent_node,
)
from copilot.agents.state import CopilotState
from copilot.common import build_vector_store
from copilot.config import Settings
from copilot.llm import build_chat_model, configure_langsmith, resolve_llm_provider
from copilot.tools.rag_tool import RAGSearchTool
from copilot.tools.sql_tool import SafeSQLEngine


def _route_branches(state: CopilotState) -> list[str]:
    """Select RAG, SQL, or parallel fan-out branches from the router decision."""
    route = state.get("route", "both")
    if route == "docs":
        return ["rag_agent"]
    if route == "sql":
        return ["sql_agent"]
    return ["rag_agent", "sql_agent"]


def build_copilot_graph(
    rag_tool: RAGSearchTool,
    sql_engine: SafeSQLEngine,
    chat_model: Any | None = None,
    provider: str = "fallback",
    max_revisions: int = 1,
) -> Any:
    """Construct and compile the LangGraph multi-agent copilot workflow."""

    def should_revise(state: CopilotState) -> str:
        approved = state.get("critic_approved", True)
        rev_count = state.get("revision_count", 0)
        max_rev = state.get("max_revisions", max_revisions)
        return "draft_writer" if (not approved and rev_count < max_rev) else "final_writer"

    graph = StateGraph(CopilotState)
    nodes = (
        ("router", make_router_node(chat_model, provider, max_revisions)),
        ("rag_agent", make_rag_agent_node(rag_tool)),
        ("sql_agent", make_sql_agent_node(sql_engine, chat_model)),
        ("draft_writer", make_draft_writer_node(chat_model)),
        ("critic", make_critic_node(chat_model)),
        ("final_writer", make_final_writer_node()),
    )
    for node_name, node_fn in nodes:
        # mypy does not match TypedDict(total=False) + Annotated reducers to LangGraph's Protocol stub
        graph.add_node(node_name, node_fn)  # type: ignore[call-overload]

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", _route_branches, ["rag_agent", "sql_agent"])
    graph.add_edge("rag_agent", "draft_writer")
    graph.add_edge("sql_agent", "draft_writer")
    graph.add_edge("draft_writer", "critic")
    graph.add_conditional_edges(
        "critic",
        should_revise,
        {"draft_writer": "draft_writer", "final_writer": "final_writer"},
    )
    graph.add_edge("final_writer", END)
    return graph.compile()


def create_copilot_from_settings(settings: Settings | None = None) -> tuple[Any, str]:
    """Wire together Qdrant RAG tool, read-only SQL engine, LLM, and LangGraph."""
    cfg = settings or Settings()
    configure_langsmith(cfg)
    provider = resolve_llm_provider(cfg)
    chat_model = build_chat_model(cfg)

    rag_tool = RAGSearchTool(store=build_vector_store(cfg), default_top_k=cfg.rag_top_k)
    sql_engine = SafeSQLEngine(ro_dsn=cfg.postgres_ro_dsn, max_rows=cfg.sql_max_rows)
    compiled = build_copilot_graph(
        rag_tool=rag_tool,
        sql_engine=sql_engine,
        chat_model=chat_model,
        provider=provider,
        max_revisions=cfg.max_critic_revisions,
    )
    return compiled, provider
