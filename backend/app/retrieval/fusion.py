"""Reciprocal Rank Fusion (RRF) for combining retriever results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass
class FusedResult:
    """A chunk with its fused score and its rank in each retriever that found it."""

    chunk_id: str
    score: float = 0.0
    ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]],
    k: int = 60,
    limit: int | None = None,
) -> list[FusedResult]:
    """Merge ranked chunk ids from several retrievers, best first.

    Each retriever adds 1 / (k + rank) to a chunk's score, with ranks starting at 1.
    A larger k narrows the gap between top and lower ranks. If a retriever returns
    the same chunk twice, only its best rank counts. Ties break on chunk id.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")

    results: dict[str, FusedResult] = {}
    for retriever, chunk_ids in rankings.items():
        for rank, chunk_id in enumerate(chunk_ids, start=1):
            result = results.setdefault(chunk_id, FusedResult(chunk_id))
            if retriever in result.ranks:
                continue
            result.ranks[retriever] = rank
            result.score += 1.0 / (k + rank)

    ordered = sorted(results.values(), key=lambda r: (-r.score, r.chunk_id))
    return ordered[:limit]
