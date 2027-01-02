"""Qdrant hybrid vector store (dense bge-small + sparse BM25 with IDF)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from copilot.ingest.chunker import DocumentChunk


@dataclass(frozen=True)
class SearchResult:
    """Single hybrid search hit with score and source metadata."""

    chunk_id: str
    score: float
    text: str
    ticker: str
    company: str
    fiscal_year: int
    section: str
    source_file: str


class HybridVectorStore:
    """Qdrant hybrid store supporting dense + BM25 sparse vectors and RRF fusion."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "sec_10k_chunks",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        sparse_model: str = "Qdrant/bm25",
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.sparse_model_name = sparse_model
        self.client = client or QdrantClient(host=host, port=port, timeout=60)
        self._dense_model: TextEmbedding | None = None
        self._sparse_model: SparseTextEmbedding | None = None

    @property
    def dense_model(self) -> TextEmbedding:
        """Lazy-load dense embedding model."""
        if self._dense_model is None:
            self._dense_model = TextEmbedding(model_name=self.embedding_model_name)
        return self._dense_model

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        """Lazy-load sparse BM25 embedding model."""
        if self._sparse_model is None:
            self._sparse_model = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse_model

    def ensure_collection(self, vector_size: int = 384) -> None:
        """Create collection with dense + IDF sparse vectors and payload indexes."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

        for field_name, schema_type in (
            ("ticker", models.PayloadSchemaType.KEYWORD),
            ("fiscal_year", models.PayloadSchemaType.INTEGER),
            ("section", models.PayloadSchemaType.KEYWORD),
        ):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=schema_type,
            )

    def delete_filing_points(self, ticker: str, fiscal_year: int) -> None:
        """Delete existing points for a (ticker, fiscal_year) before re-upserting."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="ticker",
                            match=models.MatchValue(value=ticker.upper()),
                        ),
                        models.FieldCondition(
                            key="fiscal_year",
                            match=models.MatchValue(value=int(fiscal_year)),
                        ),
                    ]
                )
            ),
            wait=True,
        )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        batch_size: int = 64,
    ) -> int:
        """Embed and upsert chunks into Qdrant in batches."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        dense_vectors = [vec.tolist() for vec in self.dense_model.embed(texts)]
        sparse_vectors = list(self.sparse_model.embed(texts))

        points: list[models.PointStruct] = []
        for chunk, d_vec, s_vec in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        "dense": d_vec,
                        "sparse": models.SparseVector(
                            indices=s_vec.indices.tolist(),
                            values=s_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "ticker": chunk.ticker,
                        "company": chunk.company,
                        "fiscal_year": chunk.fiscal_year,
                        "section": chunk.section,
                        "source_file": chunk.source_file,
                        "chunk_id": chunk.chunk_id,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                )
            )

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )
        return len(points)

    def count_points(self) -> int:
        """Return exact point count in the collection."""
        info = self.client.get_collection(self.collection_name)
        return int(info.points_count or 0)

    @staticmethod
    def _build_search_filter(
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
    ) -> models.Filter | None:
        """Build a Qdrant metadata filter from optional ticker, year, and section."""
        must: list[models.Condition] = []
        if ticker is not None:
            must.append(
                models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker.upper()))
            )
        if fiscal_year is not None:
            must.append(
                models.FieldCondition(
                    key="fiscal_year", match=models.MatchValue(value=int(fiscal_year))
                )
            )
        if section is not None:
            must.append(
                models.FieldCondition(key="section", match=models.MatchValue(value=section))
            )
        return models.Filter(must=must) if must else None

    @staticmethod
    def _to_search_result(point: models.ScoredPoint) -> SearchResult:
        """Convert a Qdrant ScoredPoint into a typed SearchResult."""
        payload: dict[str, Any] = point.payload or {}
        return SearchResult(
            chunk_id=str(payload.get("chunk_id", point.id)),
            score=float(point.score),
            text=str(payload.get("text", "")),
            ticker=str(payload.get("ticker", "")),
            company=str(payload.get("company", "")),
            fiscal_year=int(payload.get("fiscal_year", 0)),
            section=str(payload.get("section", "")),
            source_file=str(payload.get("source_file", "")),
        )

    def hybrid_search(
        self,
        query: str,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        section: str | None = None,
        limit: int = 5,
    ) -> list[SearchResult]:
        """Run dense + sparse BM25 hybrid search with RRF fusion and metadata filters."""
        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Qdrant collection '{self.collection_name}' does not exist. "
                "Run `python scripts/run_ingest.py` first."
            )
        query_filter = self._build_search_filter(
            ticker=ticker, fiscal_year=fiscal_year, section=section
        )
        dense_vec = next(iter(self.dense_model.embed([query]))).tolist()
        sparse_raw = next(iter(self.sparse_model.embed([query])))
        sparse_vec = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )
        prefetch_limit = max(limit * 4, 20)
        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec, using="dense", limit=prefetch_limit, filter=query_filter
                ),
                models.Prefetch(
                    query=sparse_vec, using="sparse", limit=prefetch_limit, filter=query_filter
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [self._to_search_result(pt) for pt in response.points]
