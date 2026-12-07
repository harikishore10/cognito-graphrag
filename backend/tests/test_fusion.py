import pytest

from app.retrieval.fusion import reciprocal_rank_fusion


def test_agreement_beats_a_single_top_rank():
    results = reciprocal_rank_fusion(
        {"bm25": ["a", "b"], "vector": ["c", "b"], "graph": ["d", "b"]}
    )
    assert results[0].chunk_id == "b"
    assert results[0].ranks == {"bm25": 2, "vector": 2, "graph": 2}


def test_score_matches_formula():
    results = reciprocal_rank_fusion({"bm25": ["a"], "vector": ["b", "a"]}, k=60)
    assert results[0].chunk_id == "a"
    assert results[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_duplicate_in_one_retriever_counts_once():
    results = reciprocal_rank_fusion({"bm25": ["a", "a"]})
    assert results[0].score == pytest.approx(1 / 61)


def test_ties_are_deterministic_and_limit_applies():
    results = reciprocal_rank_fusion({"bm25": ["b"], "vector": ["a"]}, limit=1)
    assert [r.chunk_id for r in results] == ["a"]


def test_empty_retrievers_return_nothing():
    assert reciprocal_rank_fusion({"bm25": [], "graph": []}) == []


def test_negative_arguments_are_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({}, k=-1)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({}, limit=-1)
