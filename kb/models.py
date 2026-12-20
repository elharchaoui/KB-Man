from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


@dataclass
class Document:
    document_id: str
    title: str
    source: str                              # URL or "user"
    type: Literal["url", "text", "code", "post"]
    tags: list[str] = field(default_factory=list)
    added_at: datetime = field(default_factory=datetime.utcnow)
    fetched_at: datetime | None = None       # URL only


@dataclass
class ScoredResult:
    point_id: str
    document_id: str
    level: Literal["summary", "chunk"]
    score: float                 # RRF fusion score: ranking only (scale depends on rank)
    text: str
    payload: dict
    similarity: float = 0.0      # dense cosine vs. the query: thresholds apply to this


@dataclass
class IterationRecord:
    iteration: int
    query: str
    results: list[ScoredResult]
    converged: bool
    convergence_ratio: float


@dataclass
class RetrievalOutput:
    iterations: list[IterationRecord]
    final_results: list[ScoredResult]        # deduplicated across iterations


@dataclass
class AddResult:
    document_id: str
    title: str
    type: Literal["url", "text", "code", "post"]
    parent_stored: int
    child_chunks_stored: int
    auto_tags: list[str] = field(default_factory=list)


@dataclass
class DeleteResult:
    document_id: str
    deleted_summaries: int
    deleted_chunks: int


@dataclass
class SearchFilters:
    """Payload filters for search. All set fields must match (AND)."""
    platform: str | None = None          # "x" | "linkedin"
    author: str | None = None            # substring of author name or handle (case-insensitive)
    type: str | None = None              # "url" | "text" | "code" | "post"
    since: str | None = None             # ISO date, inclusive, on posted_at
    until: str | None = None             # ISO date, inclusive, on posted_at
    imported_since: str | None = None    # ISO date, inclusive, on imported_at
    imported_until: str | None = None    # ISO date, inclusive, on imported_at

    def is_empty(self) -> bool:
        return not any((self.platform, self.author, self.type, self.since, self.until,
                        self.imported_since, self.imported_until))
