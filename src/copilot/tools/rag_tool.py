"""Hybrid RAG search tool over Qdrant SEC 10-K chunks."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from copilot.config import DEFAULT_TICKERS
from copilot.ingest.vector_store import HybridVectorStore, SearchResult

COMPANY_NAME_TO_TICKER: dict[str, str] = {
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "chase": "JPM",
    "bank of america": "BAC",
    "bofa": "BAC",
    "goldman": "GS",
    "goldman sachs": "GS",
    "apple": "AAPL",
    "microsoft": "MSFT",
    "azure": "MSFT",
    "amazon": "AMZN",
    "aws": "AMZN",
    "walmart": "WMT",
    "pfizer": "PFE",
    "johnson & johnson": "JNJ",
    "johnson and johnson": "JNJ",
    "unitedhealth": "UNH",
    "united health": "UNH",
}

_SECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bitem\s*1a\b", re.IGNORECASE), "Item 1A"),
    (re.compile(r"\bitem\s*7a\b", re.IGNORECASE), "Item 7A"),
    (re.compile(r"\bitem\s*1\b(?!a)", re.IGNORECASE), "Item 1"),
    (re.compile(r"\bitem\s*7\b(?!a)", re.IGNORECASE), "Item 7"),
]

_YEAR_RE = re.compile(r"\b(202[0-9])\b")


@dataclass(frozen=True)
class ExtractedEntities:
    """Lightweight deterministic entity extraction for routing and filtering."""

    tickers: list[str]
    fiscal_years: list[int]
    section: str | None


def extract_entities(
    question: str,
    known_tickers: Sequence[str] = DEFAULT_TICKERS,
) -> ExtractedEntities:
    """Extract tickers, fiscal years, and optional 10-K Item section from a question."""
    q_lower = question.lower()
    found_tickers: list[str] = []

    for ticker in known_tickers:
        pattern = rf"\b{re.escape(ticker)}\b"
        if (
            re.search(pattern, question, flags=re.IGNORECASE)
            and ticker.upper() not in found_tickers
        ):
            found_tickers.append(ticker.upper())

    for alias, ticker in COMPANY_NAME_TO_TICKER.items():
        if alias in q_lower and ticker not in found_tickers:
            found_tickers.append(ticker)

    years = sorted({int(y) for y in _YEAR_RE.findall(question)})

    section: str | None = None
    for pat, label in _SECTION_PATTERNS:
        if pat.search(question):
            section = label
            break

    return ExtractedEntities(tickers=found_tickers, fiscal_years=years, section=section)


def format_chunk_citation(result: SearchResult) -> str:
    """Format a compact deterministic citation tag for a retrieved 10-K chunk."""
    return f"[{result.ticker} FY{result.fiscal_year} {result.section}]"


def serialize_search_result(result: SearchResult) -> dict[str, object]:
    """Convert SearchResult dataclass to a JSON-serializable dictionary."""
    return {
        "chunk_id": result.chunk_id,
        "citation": format_chunk_citation(result),
        "score": round(result.score, 4),
        "ticker": result.ticker,
        "company": result.company,
        "fiscal_year": result.fiscal_year,
        "section": result.section,
        "source_file": result.source_file,
        "text": result.text,
    }


class RAGSearchTool:
    """High-level hybrid retrieval tool supporting multi-ticker searches."""

    def __init__(self, store: HybridVectorStore, default_top_k: int = 5) -> None:
        self.store = store
        self.default_top_k = default_top_k

    def search(
        self,
        query: str,
        tickers: Sequence[str] | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Run hybrid search, fan out across multiple tickers if provided, and deduplicate."""
        limit = top_k or self.default_top_k
        unique_tickers = list(dict.fromkeys(t.upper() for t in (tickers or [])))

        if not unique_tickers:
            return self.store.hybrid_search(
                query=query,
                fiscal_year=fiscal_year,
                section=section,
                limit=limit,
            )

        if len(unique_tickers) == 1:
            return self.store.hybrid_search(
                query=query,
                ticker=unique_tickers[0],
                fiscal_year=fiscal_year,
                section=section,
                limit=limit,
            )

        per_ticker_limit = max(2, (limit + len(unique_tickers) - 1) // len(unique_tickers))
        combined: list[SearchResult] = []
        seen_ids: set[str] = set()
        for ticker in unique_tickers:
            hits = self.store.hybrid_search(
                query=query,
                ticker=ticker,
                fiscal_year=fiscal_year,
                section=section,
                limit=per_ticker_limit,
            )
            for hit in hits:
                if hit.chunk_id not in seen_ids:
                    seen_ids.add(hit.chunk_id)
                    combined.append(hit)

        combined.sort(key=lambda r: r.score, reverse=True)
        return combined[:limit]
