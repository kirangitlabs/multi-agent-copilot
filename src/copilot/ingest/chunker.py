"""Recursive text chunking with numeric/short chunk filtering and length stats."""

from __future__ import annotations

import statistics
import uuid
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from copilot.ingest.html_parser import FilingParseResult


@dataclass(frozen=True)
class DocumentChunk:
    """A single text chunk with full provenance metadata.

    `chunk_index` is 0-indexed within each `(ticker, fiscal_year, section)`.
    """

    chunk_id: str
    text: str
    ticker: str
    company: str
    fiscal_year: int
    section: str
    source_file: str
    chunk_index: int


@dataclass(frozen=True)
class ChunkingStats:
    """Measured chunk quality and length distribution statistics."""

    total_chunks: int
    dropped_numeric_chunks: int
    merged_short_chunks: int
    dropped_short_chunks: int
    min_chars: int
    median_chars: int
    p95_chars: int
    max_chars: int


def make_chunk_id(ticker: str, fiscal_year: int, section: str, chunk_index: int) -> str:
    """Generate deterministic UUID5 from ticker + fiscal_year + section + chunk_index."""
    key = f"{ticker.upper()}:{fiscal_year}:{section}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))


def _is_mostly_numeric(text: str) -> bool:
    """Return True if a chunk is dominated by numbers/punctuation rather than prose."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return True
    digits = sum(1 for ch in non_ws if ch.isdigit())
    alpha = sum(1 for ch in non_ws if ch.isalpha())
    return (digits / len(non_ws)) > 0.35 or (alpha / len(non_ws)) < 0.30


def _filter_section_pieces(
    raw_pieces: list[str],
    chunk_size: int,
    min_chunk_chars: int,
    counts: dict[str, int],
) -> list[str]:
    """Drop numeric-only pieces and merge or drop short trailing fragments."""
    filtered: list[str] = []
    for piece in raw_pieces:
        if _is_mostly_numeric(piece):
            counts["dropped_numeric"] += 1
            continue
        if len(piece) < min_chunk_chars:
            if filtered and len(filtered[-1]) + 1 + len(piece) <= chunk_size + min_chunk_chars:
                filtered[-1] = f"{filtered[-1]}\n{piece}"
                counts["merged_short"] += 1
            else:
                counts["dropped_short"] += 1
            continue
        filtered.append(piece)
    return filtered


def chunk_filing_with_stats(
    parsed: FilingParseResult,
    company_name: str,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    min_chunk_chars: int = 200,
) -> tuple[list[DocumentChunk], dict[str, int]]:
    """Split parsed 10-K sections into cleaned, overlapping chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[DocumentChunk] = []
    counts = {"dropped_numeric": 0, "merged_short": 0, "dropped_short": 0}

    for section, text in parsed.sections.items():
        raw_pieces = [p.strip() for p in splitter.split_text(text) if p.strip()]
        filtered = _filter_section_pieces(raw_pieces, chunk_size, min_chunk_chars, counts)
        for idx, piece in enumerate(filtered):
            chunks.append(
                DocumentChunk(
                    chunk_id=make_chunk_id(parsed.ticker, parsed.fiscal_year, section, idx),
                    text=piece,
                    ticker=parsed.ticker,
                    company=company_name,
                    fiscal_year=parsed.fiscal_year,
                    section=section,
                    source_file=parsed.source_file,
                    chunk_index=idx,
                )
            )
    return chunks, counts


def chunk_filing(
    parsed: FilingParseResult,
    company_name: str,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    min_chunk_chars: int = 200,
) -> list[DocumentChunk]:
    """Convenience wrapper returning only the cleaned chunks."""
    chunks, _ = chunk_filing_with_stats(
        parsed=parsed,
        company_name=company_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=min_chunk_chars,
    )
    return chunks


def compute_chunk_stats(
    chunks: list[DocumentChunk],
    dropped_numeric: int = 0,
    merged_short: int = 0,
    dropped_short: int = 0,
) -> ChunkingStats:
    """Compute min/median/p95/max length distribution over chunks."""
    if not chunks:
        return ChunkingStats(0, dropped_numeric, merged_short, dropped_short, 0, 0, 0, 0)
    lengths = sorted(len(c.text) for c in chunks)
    p95_idx = min(len(lengths) - 1, int(0.95 * (len(lengths) - 1)))
    return ChunkingStats(
        total_chunks=len(lengths),
        dropped_numeric_chunks=dropped_numeric,
        merged_short_chunks=merged_short,
        dropped_short_chunks=dropped_short,
        min_chars=lengths[0],
        median_chars=int(statistics.median(lengths)),
        p95_chars=lengths[p95_idx],
        max_chars=lengths[-1],
    )
