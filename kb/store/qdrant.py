from __future__ import annotations

import math
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    DatetimeRange,
    Distance,
    FieldCondition,
    Filter,
    FusionQuery,
    Fusion,
    MatchText,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    TextIndexParams,
    TextIndexType,
    TokenizerType,
    VectorParams,
)

from kb.config import Config
from kb.models import ScoredResult, SearchFilters

COLLECTION_SUMMARIES = "parent_summaries"
COLLECTION_CHUNKS = "child_chunks"


def _dense_of(vector) -> list[float] | None:
    if isinstance(vector, dict):
        return vector.get("dense")
    return vector


def _cosine(a: list[float], b: list[float] | None) -> float:
    if not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _day_bound(value: str, end: bool) -> str:
    """Accept YYYY-MM-DD or full ISO; widen a bare date to the whole day."""
    if len(value) == 10:
        return f"{value}T23:59:59.999999+00:00" if end else f"{value}T00:00:00+00:00"
    return value


def build_filter(filters: SearchFilters | None) -> Filter | None:
    """Translate SearchFilters into a Qdrant payload filter (None if empty)."""
    if filters is None or filters.is_empty():
        return None
    must: list = []
    if filters.platform:
        must.append(FieldCondition(key="platform", match=MatchValue(value=filters.platform)))
    if filters.type:
        must.append(FieldCondition(key="type", match=MatchValue(value=filters.type)))
    if filters.author:
        must.append(FieldCondition(
            key="author_search", match=MatchText(text=filters.author.lower().lstrip("@")),
        ))
    for key, lo, hi in (
        ("posted_at", filters.since, filters.until),
        ("imported_at", filters.imported_since, filters.imported_until),
    ):
        if lo or hi:
            must.append(FieldCondition(key=key, range=DatetimeRange(
                gte=_day_bound(lo, end=False) if lo else None,
                lte=_day_bound(hi, end=True) if hi else None,
            )))
    return Filter(must=must)


# Payload indexes for filterable fields. Only a Qdrant server uses them; the
# embedded (path) mode filters by scanning and warns if asked to index.
PAYLOAD_INDEXES = {
    "platform": PayloadSchemaType.KEYWORD,
    "type": PayloadSchemaType.KEYWORD,
    "document_id": PayloadSchemaType.KEYWORD,
    "source": PayloadSchemaType.KEYWORD,
    "posted_at": PayloadSchemaType.DATETIME,
    "imported_at": PayloadSchemaType.DATETIME,
    "author_search": TextIndexParams(
        type=TextIndexType.TEXT, tokenizer=TokenizerType.PREFIX, lowercase=True,
    ),
}


class QdrantStore:
    def __init__(self, config: Config) -> None:
        self._remote = bool(config.qdrant_url)
        if self._remote:
            self._client = AsyncQdrantClient(url=config.qdrant_url)
        else:
            self._client = AsyncQdrantClient(path=str(Path(config.qdrant_path).expanduser()))
        self._config = config

    async def setup(self) -> None:
        """Create collections if they don't exist."""
        response = await self._client.get_collections()
        existing = {c.name for c in response.collections}
        for name in (COLLECTION_SUMMARIES, COLLECTION_CHUNKS):
            if name not in existing:
                await self._client.create_collection(
                    collection_name=name,
                    vectors_config={"dense": VectorParams(
                        size=self._config.embedding_dimensions,
                        distance=Distance.COSINE,
                    )},
                    sparse_vectors_config={"sparse": SparseVectorParams()},
                )
        if self._remote:
            await self._ensure_indexes()

    async def _ensure_indexes(self) -> None:
        for name in (COLLECTION_SUMMARIES, COLLECTION_CHUNKS):
            info = await self._client.get_collection(name)
            have = set((info.payload_schema or {}).keys())
            for field_name, schema in PAYLOAD_INDEXES.items():
                if field_name not in have:
                    await self._client.create_payload_index(name, field_name, field_schema=schema)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def upsert_summary(
        self,
        document_id: str,
        dense: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        payload: dict,
    ) -> None:
        await self._client.upsert(
            collection_name=COLLECTION_SUMMARIES,
            points=[PointStruct(
                id=document_id,
                vector={
                    "dense": dense,
                    "sparse": SparseVector(indices=sparse_indices, values=sparse_values),
                },
                payload=payload,
            )],
        )

    async def upsert_chunks(self, points: list[dict]) -> None:
        """points: list of {id, dense, sparse_indices, sparse_values, payload}"""
        await self._client.upsert(
            collection_name=COLLECTION_CHUNKS,
            points=[
                PointStruct(
                    id=p["id"],
                    vector={
                        "dense": p["dense"],
                        "sparse": SparseVector(
                            indices=p["sparse_indices"],
                            values=p["sparse_values"],
                        ),
                    },
                    payload=p["payload"],
                )
                for p in points
            ],
        )

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    async def delete_by_document_id(self, document_id: str) -> tuple[int, int]:
        """Delete all points for a document. Returns (summaries_deleted, chunks_deleted)."""
        doc_filter = Filter(must=[
            FieldCondition(key="document_id", match=MatchValue(value=document_id))
        ])

        before_s = await self._client.count(COLLECTION_SUMMARIES, count_filter=doc_filter)
        before_c = await self._client.count(COLLECTION_CHUNKS, count_filter=doc_filter)

        await self._client.delete(COLLECTION_SUMMARIES, points_selector=doc_filter)
        await self._client.delete(COLLECTION_CHUNKS, points_selector=doc_filter)

        return before_s.count, before_c.count

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    async def hybrid_query(
        self,
        collection: str,
        dense: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        limit: int,
        candidate_limit: int,
        filters: SearchFilters | None = None,
    ) -> list[ScoredResult]:
        qfilter = build_filter(filters)
        results = await self._client.query_points(
            collection_name=collection,
            prefetch=[
                Prefetch(query=dense, using="dense", limit=candidate_limit, filter=qfilter),
                Prefetch(
                    query=SparseVector(indices=sparse_indices, values=sparse_values),
                    using="sparse",
                    limit=candidate_limit,
                    filter=qfilter,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            query_filter=qfilter,
            limit=limit,
            with_payload=True,
            with_vectors=["dense"],
        )
        level = "summary" if collection == COLLECTION_SUMMARIES else "chunk"
        return [
            ScoredResult(
                point_id=str(r.id),
                document_id=r.payload.get("document_id", str(r.id)),
                level=level,
                score=r.score,
                text=r.payload.get("text", ""),
                payload=r.payload,
                similarity=_cosine(dense, _dense_of(r.vector)),
            )
            for r in results.points
        ]

    # ------------------------------------------------------------------
    # Bootstrap
    # ------------------------------------------------------------------

    async def fetch_all_texts(self) -> dict[str, dict[str, str]]:
        """
        Returns texts for BM25 corpus bootstrap.
        {
          "summaries": { point_id: text, ... },
          "chunks":    { point_id: text, ... },
        }
        """
        summaries: dict[str, str] = {}
        chunks: dict[str, str] = {}

        offset = None
        while True:
            result, offset = await self._client.scroll(
                COLLECTION_SUMMARIES,
                limit=100,
                offset=offset,
                with_payload=True,
            )
            for p in result:
                summaries[str(p.id)] = p.payload.get("text", "")
            if offset is None:
                break

        offset = None
        while True:
            result, offset = await self._client.scroll(
                COLLECTION_CHUNKS,
                limit=100,
                offset=offset,
                with_payload=True,
            )
            for p in result:
                chunks[str(p.id)] = p.payload.get("text", "")
            if offset is None:
                break

        return {"summaries": summaries, "chunks": chunks}

    async def fetch_all_documents(self) -> list[dict]:
        """Return full payloads from parent_summaries for session rehydration."""
        documents = []
        offset = None
        while True:
            result, offset = await self._client.scroll(
                COLLECTION_SUMMARIES,
                limit=100,
                offset=offset,
                with_payload=True,
            )
            for p in result:
                documents.append(p.payload)
            if offset is None:
                break
        return documents

    async def collection_stats(self) -> dict:
        s = await self._client.get_collection(COLLECTION_SUMMARIES)
        c = await self._client.get_collection(COLLECTION_CHUNKS)
        return {
            "summaries": s.points_count,
            "chunks": c.points_count,
        }
