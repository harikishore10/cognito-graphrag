"""Retrieval metrics at document level: was the right page retrieved, and how high?

Results are parent chunks; several can come from one page. Each page counts once, at the
rank of its first parent, because the question is whether the right page was found.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

from app.evaluation.dataset import GRADE_REQUIRED, GRADE_SUPPORTING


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


# ---- graded metrics over evidence groups
#
# A question's evidence is a list of groups: every group is needed, any page in a group
# satisfies it. Pages in a group have grade 2, supporting pages grade 1, the rest 0.
# Recall counts satisfied groups, not pages, so a question whose group lists three
# interchangeable pages is fully recalled by any one of them.


@dataclass(frozen=True)
class RetrievalScores:
    hit: float  # 1 if at least one group is satisfied in the top k
    recall: float  # satisfied groups / groups, in the top k
    precision: float  # relevant pages (grade > 0) in the top k / k
    reciprocal_rank: float  # 1 / rank of the first relevant page, over the whole ranking
    ndcg: float  # graded, at k; see ndcg_at_k
    all_required: float  # 1 if every group is satisfied in the top k
    last_required_rank: int | None  # rank at which the last group is satisfied, if ever


def group_ranks(ranked: Sequence[str], groups: Sequence[Sequence[str]]) -> list[int | None]:
    """For each group, the 1-based rank of its first page in the ranking, or None."""
    position = {url: rank for rank, url in reversed(list(enumerate(ranked, start=1)))}
    ranks = []
    for group in groups:
        found = [position[u] for u in group if u in position]
        ranks.append(min(found) if found else None)
    return ranks


def groups_recall_at_k(ranked: Sequence[str], groups: Sequence[Sequence[str]], k: int) -> float:
    if not groups:
        return 0.0
    ranks = group_ranks(ranked, groups)
    return sum(1 for r in ranks if r is not None and r <= k) / len(groups)


def all_groups_at_k(ranked: Sequence[str], groups: Sequence[Sequence[str]], k: int) -> float:
    last = last_required_rank(ranked, groups)
    return 1.0 if last is not None and last <= k else 0.0


def last_required_rank(ranked: Sequence[str], groups: Sequence[Sequence[str]]) -> int | None:
    """Rank by which every group has been satisfied: how deep a reader must go to have all
    the evidence. None if some group is never satisfied, or if there are no groups."""
    ranks = group_ranks(ranked, groups)
    if not ranks or any(r is None for r in ranks):
        return None
    return max(r for r in ranks if r is not None)


def precision_at_k(ranked: Sequence[str], grades: dict[str, int], k: int) -> float:
    """Relevant pages in the top k over k. The denominator stays k when fewer pages came
    back, so returning nothing is not rewarded. A question with one relevant page can
    score at most 1/k; compare precision between retrievers, not against 1."""
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(1 for url in ranked[:k] if grades.get(url, 0) > 0) / k


def graded_reciprocal_rank(ranked: Sequence[str], grades: dict[str, int]) -> float:
    for rank, url in enumerate(ranked, start=1):
        if grades.get(url, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked: Sequence[str],
    groups: Sequence[Sequence[str]],
    supporting: Sequence[str],
    k: int,
) -> float:
    """nDCG@k with gain 2^grade - 1 and discount log2(rank + 1).

    Each group earns its grade-2 gain once, at its first page; a second page from the
    same group adds nothing, because it carries evidence already retrieved. Supporting
    pages earn the grade-1 gain. The ideal ranking is one page per group, then every
    supporting page, so the score lies in [0, 1].
    """
    if k <= 0:
        raise ValueError("k must be positive")
    group_of = {url: i for i, group in enumerate(groups) for url in group}
    support = set(supporting) - set(group_of)
    seen: set[int] = set()
    dcg = 0.0
    for rank, url in enumerate(ranked[:k], start=1):
        if url in group_of:
            if group_of[url] in seen:
                continue
            seen.add(group_of[url])
            gain = 2**GRADE_REQUIRED - 1
        elif url in support:
            gain = 2**GRADE_SUPPORTING - 1
        else:
            continue
        dcg += gain / math.log2(rank + 1)
    ideal_gains = [2**GRADE_REQUIRED - 1] * len(groups) + [2**GRADE_SUPPORTING - 1] * len(support)
    idcg = sum(g / math.log2(r + 1) for r, g in enumerate(ideal_gains[:k], start=1))
    return dcg / idcg if idcg else 0.0


def score_ranking(
    ranked: Sequence[str],
    groups: Sequence[Sequence[str]],
    supporting: Sequence[str],
    k: int,
) -> RetrievalScores:
    """Every retrieval metric for one question. ``ranked`` must already be page-level
    (see ranked_documents). Questions without evidence groups have nothing to score."""
    if not groups:
        raise ValueError("a question without evidence groups has no retrieval target")
    grades = dict.fromkeys(supporting, GRADE_SUPPORTING)
    grades.update({url: GRADE_REQUIRED for group in groups for url in group})
    recall = groups_recall_at_k(ranked, groups, k)
    return RetrievalScores(
        hit=1.0 if recall > 0 else 0.0,
        recall=recall,
        precision=precision_at_k(ranked, grades, k),
        reciprocal_rank=graded_reciprocal_rank(ranked, grades),
        ndcg=ndcg_at_k(ranked, groups, supporting, k),
        all_required=all_groups_at_k(ranked, groups, k),
        last_required_rank=last_required_rank(ranked, groups),
    )
