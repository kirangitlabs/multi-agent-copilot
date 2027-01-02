"""Shared utility helpers reused across ETL, ingestion, agents, API, and scripts."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from copilot.config import Settings
from copilot.ingest.vector_store import HybridVectorStore

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def write_json_report(path: Path, payload: dict[str, Any]) -> Path:
    """Ensure parent directories exist and write a formatted JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract and parse the first JSON object from free-form LLM text."""
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = _JSON_OBJ_RE.search(cleaned)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def build_vector_store(settings: Settings) -> HybridVectorStore:
    """Construct a HybridVectorStore from application settings."""
    return HybridVectorStore(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        collection_name=settings.qdrant_collection,
        embedding_model=settings.embedding_model,
        sparse_model=settings.sparse_model,
    )
