"""Retrieval metrics at document level: was the right page retrieved, and how high?

Results are parent chunks; several can come from one page. Each page counts once, at the
rank of its first parent, because the question is whether the right page was found.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import mean


def ranked_documents(result_urls: Sequence[str]) -> list[str]:
    """Result URLs in order with repeats removed."""
    return list(dict.fromkeys(result_urls))


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if relevant & set(ranked[:k]) else 0.0


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the relevant pages in the top k. For multi-page questions this is
    the one that matters: an answer needs every page, not just one of them."""
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for rank, url in enumerate(ranked, start=1):
        if url in relevant:
            return 1.0 / rank
    return 0.0


def average(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(mean(present), 4) if present else None
