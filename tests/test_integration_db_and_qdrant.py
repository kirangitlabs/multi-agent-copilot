"""Integration tests requiring running PostgreSQL and Qdrant Docker services."""

import psycopg
import pytest

from copilot.config import Settings
from copilot.ingest.vector_store import HybridVectorStore


@pytest.mark.integration
def test_copilot_ro_cannot_insert_update_or_drop() -> None:
    """Read-only role copilot_ro must allow SELECT but reject INSERT, UPDATE, DROP."""
    settings = Settings()
    with psycopg.connect(settings.postgres_ro_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM companies")
            count = cur.fetchone()[0]
            assert count > 0

        for stmt in (
            (
                "INSERT INTO companies (ticker, name, sector, industry, hq_city, hq_state, hq_country) "
                "VALUES ('TEST', 'Test Co', 'Tech', 'Soft', 'NYC', 'NY', 'US')"
            ),
            "UPDATE companies SET sector = 'Hacked' WHERE ticker = 'JPM'",
            "DROP TABLE companies",
        ):
            with pytest.raises(psycopg.Error), conn.cursor() as cur:
                cur.execute(stmt)
            conn.rollback()


@pytest.mark.integration
def test_qdrant_hybrid_search_returns_chunks_with_metadata() -> None:
    """Hybrid search filtered to ticker=JPM should return JPM chunks with source metadata."""
    settings = Settings()
    store = HybridVectorStore(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        collection_name=settings.qdrant_collection,
        embedding_model=settings.embedding_model,
        sparse_model=settings.sparse_model,
    )
    results = store.hybrid_search(
        query="JPMorgan credit risk factors",
        ticker="JPM",
        limit=5,
    )
    assert len(results) > 0
    for hit in results:
        assert hit.ticker == "JPM"
        assert hit.section in {"Item 1", "Item 1A", "Item 7", "Item 7A"}
        assert hit.source_file.endswith(".htm") or hit.source_file.endswith(".html")
        assert hit.fiscal_year > 2020
        assert len(hit.text) > 50
