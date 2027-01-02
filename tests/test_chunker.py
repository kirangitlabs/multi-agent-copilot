"""Unit tests for document chunker and deterministic UUID5 IDs."""

from copilot.ingest.chunker import chunk_filing, make_chunk_id
from copilot.ingest.html_parser import FilingParseResult


def test_make_chunk_id_is_deterministic() -> None:
    """UUID5 chunk IDs should be deterministic for identical inputs and differ otherwise."""
    id_a = make_chunk_id("jpm", 2025, "Item 1A", 0)
    id_b = make_chunk_id("JPM", 2025, "Item 1A", 0)
    id_c = make_chunk_id("JPM", 2025, "Item 1A", 1)
    assert id_a == id_b
    assert id_a != id_c


def test_chunk_filing_attaches_metadata() -> None:
    """chunk_filing should attach full provenance metadata to every chunk."""
    parsed = FilingParseResult(
        ticker="MSFT",
        fiscal_year=2026,
        report_date="2026-06-30",
        source_file="data/raw/10k/MSFT/MSFT_2026.htm",
        sections={"Item 1": ("Cloud computing and AI infrastructure growth. " * 40).strip()},
        char_counts={"Item 1": 1800},
        missing_or_short=[],
        passed=True,
    )
    chunks = chunk_filing(
        parsed, company_name="Microsoft Corporation", chunk_size=500, chunk_overlap=50
    )
    assert len(chunks) >= 3
    first = chunks[0]
    assert first.ticker == "MSFT"
    assert first.company == "Microsoft Corporation"
    assert first.fiscal_year == 2026
    assert first.section == "Item 1"
    assert first.source_file == "data/raw/10k/MSFT/MSFT_2026.htm"
    assert first.chunk_index == 0
    assert first.chunk_id == make_chunk_id("MSFT", 2026, "Item 1", 0)
