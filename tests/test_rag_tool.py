"""Unit tests for RAG entity extraction, citation formatting, and multi-ticker search."""

from copilot.ingest.vector_store import SearchResult
from copilot.tools.rag_tool import RAGSearchTool, extract_entities, format_chunk_citation


class FakeVectorStore:
    """Minimal in-memory fake matching HybridVectorStore.hybrid_search."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def hybrid_search(
        self,
        query: str,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
        limit: int = 5,
    ) -> list[SearchResult]:
        self.calls.append(
            {
                "query": query,
                "ticker": ticker,
                "fiscal_year": fiscal_year,
                "section": section,
                "limit": limit,
            }
        )
        t = ticker or "AAPL"
        return [
            SearchResult(
                chunk_id=f"{t}-1",
                score=0.9,
                text=f"{t} excerpt about {query}",
                ticker=t,
                company=f"{t} Corp",
                fiscal_year=fiscal_year or 2025,
                section=section or "Item 1A",
                source_file=f"data/raw/10k/{t}/{t}_2025.htm",
            )
        ]


def test_extract_entities_tickers_years_and_section() -> None:
    """Should recognize tickers, company aliases, years, and Item sections."""
    entities = extract_entities("Compare Apple and Microsoft risks in Item 1A for 2024 and 2025.")
    assert entities.tickers == ["AAPL", "MSFT"]
    assert entities.fiscal_years == [2024, 2025]
    assert entities.section == "Item 1A"


def test_format_chunk_citation() -> None:
    """Citation format should be compact and deterministic."""
    hit = SearchResult(
        chunk_id="id-1",
        score=0.5,
        text="sample",
        ticker="JPM",
        company="JPMorgan Chase",
        fiscal_year=2025,
        section="Item 7A",
        source_file="jpm.htm",
    )
    assert format_chunk_citation(hit) == "[JPM FY2025 Item 7A]"


def test_rag_tool_fans_out_across_multiple_tickers() -> None:
    """Multi-ticker search should query each ticker separately and deduplicate."""
    fake = FakeVectorStore()
    tool = RAGSearchTool(store=fake, default_top_k=4)  # type: ignore[arg-type]
    results = tool.search("margin performance", tickers=["AAPL", "MSFT"])
    assert len(fake.calls) == 2
    assert {r.ticker for r in results} == {"AAPL", "MSFT"}


def test_vector_store_hybrid_search_fast_fails_when_collection_missing() -> None:
    """hybrid_search should raise RuntimeError immediately without loading embedding models."""
    import pytest

    from copilot.ingest.vector_store import HybridVectorStore

    class MissingCollectionClient:
        def collection_exists(self, _name: str) -> bool:
            return False

    store = HybridVectorStore(client=MissingCollectionClient())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="does not exist"):
        store.hybrid_search("credit risk", ticker="JPM")
    assert store._dense_model is None
    assert store._sparse_model is None
