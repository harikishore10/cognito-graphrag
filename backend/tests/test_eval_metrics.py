import math

import pytest

from app.evaluation.metrics import (
    all_groups_at_k,
    group_ranks,
    groups_recall_at_k,
    last_required_rank,
    ndcg_at_k,
    precision_at_k,
    score_ranking,
)

A, B, B2, C, X, Y = "a", "b", "b2", "c", "x", "y"


def dcg(gains):
    return sum(g / math.log2(r + 1) for r, g in enumerate(gains, start=1))


# ---- single-document questions


def test_single_page_found_first():
    s = score_ranking([A, X, Y], [[A]], [], k=3)
    assert (s.hit, s.recall, s.all_required, s.reciprocal_rank, s.ndcg) == (1, 1, 1, 1, 1)
    assert s.precision == pytest.approx(1 / 3)
    assert s.last_required_rank == 1


def test_single_page_found_lower_and_beyond_k():
    s = score_ranking([X, Y, A], [[A]], [], k=3)
    assert s.hit == 1 and s.reciprocal_rank == pytest.approx(1 / 3)
    assert s.ndcg == pytest.approx((3 / math.log2(4)) / 3)
    beyond = score_ranking([X, Y, A], [[A]], [], k=2)
    assert beyond.hit == 0 and beyond.recall == 0 and beyond.ndcg == 0 and beyond.precision == 0
    assert beyond.reciprocal_rank == pytest.approx(1 / 3)  # MRR looks at the full ranking
    assert beyond.last_required_rank == 3


def test_missing_relevant_document():
    s = score_ranking([X, Y], [[A]], [], k=5)
    assert (s.hit, s.recall, s.precision, s.reciprocal_rank, s.ndcg) == (0, 0, 0, 0, 0)
    assert s.all_required == 0 and s.last_required_rank is None


def test_empty_retrieval():
    s = score_ranking([], [[A], [B]], [C], k=5)
    assert (s.hit, s.recall, s.precision, s.reciprocal_rank, s.ndcg, s.all_required) == (
        0, 0, 0, 0, 0, 0,
    )  # fmt: skip
    assert s.last_required_rank is None


def test_any_page_in_a_group_satisfies_it():
    # Three interchangeable pages: any one is full recall, not a third of it.
    s = score_ranking([X, B2], [[B, B2, C]], [], k=2)
    assert s.recall == 1 and s.hit == 1 and s.reciprocal_rank == 0.5
    # A second page from the same group is relevant (precision) but adds no new evidence.
    both = score_ranking([B, B2], [[B, B2]], [], k=2)
    assert both.precision == 1 and both.ndcg == 1


# ---- multi-hop: every group is needed


def test_multi_hop_needs_every_group():
    groups = [[A], [B, B2]]
    half = score_ranking([A, X, Y, B2], groups, [], k=3)
    assert half.hit == 1 and half.recall == 0.5
    assert half.all_required == 0  # one hop retrieved is not an answer
    assert half.last_required_rank == 4  # the second hop turns up at rank 4

    full = score_ranking([B2, X, A], groups, [], k=3)
    assert full.recall == 1 and full.all_required == 1 and full.last_required_rank == 3
    assert full.ndcg == pytest.approx(dcg([3, 0, 3]) / dcg([3, 3]))


def test_group_rank_helpers():
    groups = [[A], [B, B2], [C]]
    ranked = [B2, X, A, B]
    assert group_ranks(ranked, groups) == [3, 1, None]
    assert groups_recall_at_k(ranked, groups, 3) == pytest.approx(2 / 3)
    assert last_required_rank(ranked, groups) is None
    assert last_required_rank(ranked, groups[:2]) == 3
    assert all_groups_at_k(ranked, groups[:2], 2) == 0 and all_groups_at_k(ranked, groups[:2], 3)
    assert last_required_rank(ranked, []) is None and groups_recall_at_k(ranked, [], 3) == 0


# ---- graded relevance: required 2, supporting 1, other 0


def test_ndcg_grades_supporting_pages_below_required():
    groups, supporting = [[A]], [C]
    best = ndcg_at_k([A, C], groups, supporting, k=5)
    swapped = ndcg_at_k([C, A], groups, supporting, k=5)
    only_support = ndcg_at_k([C, X], groups, supporting, k=5)
    assert best == pytest.approx(1)
    assert swapped == pytest.approx(dcg([1, 3]) / dcg([3, 1])) and swapped < best
    assert only_support == pytest.approx(1 / dcg([3, 1])) and 0 < only_support < swapped


def test_ndcg_stays_in_range():
    groups, supporting = [[A, B]], [C]
    for ranked in ([A, B, C], [B, A, C, X], [C, A], [X, Y], []):
        assert 0 <= ndcg_at_k(ranked, groups, supporting, k=3) <= 1


def test_ndcg_ideal_is_cut_at_k():
    # Two groups but k=1: one perfect page is the best possible at that depth.
    assert ndcg_at_k([A], [[A], [B]], [], k=1) == 1


def test_precision_counts_supporting_pages_and_keeps_k_denominator():
    grades = {A: 2, C: 1}
    assert precision_at_k([A, C, X, Y], grades, 4) == 0.5
    assert precision_at_k([A], grades, 5) == 0.2  # a short ranking is not rewarded
    assert precision_at_k([], grades, 5) == 0


def test_mrr_counts_a_supporting_page():
    s = score_ranking([X, C, A], [[A]], [C], k=3)
    assert s.reciprocal_rank == 0.5 and s.hit == 1


# ---- guards


def test_bad_arguments():
    with pytest.raises(ValueError):
        score_ranking([A], [], [], k=5)  # unanswerable: nothing to score
    with pytest.raises(ValueError):
        precision_at_k([A], {A: 2}, 0)
    with pytest.raises(ValueError):
        ndcg_at_k([A], [[A]], [], 0)
