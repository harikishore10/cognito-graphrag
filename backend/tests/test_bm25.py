import math

import pytest

from app.retrieval.bm25 import BM25Index, BM25Registry, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Graph-DB is FAST, isn't it?") == ["graph-db", "fast", "isn't"]


def test_rare_term_outranks_common_term():
    index = BM25Index()
    index.upsert_document(
        "d1",
        [
            ("c1", "graph database graph"),
            ("c2", "relational database"),
            ("c3", "document database"),
        ],
    )
    assert index.search("graph database")[0] == "c1"
    assert index.search("relational")[0] == "c2"


def test_shorter_chunk_wins_at_equal_tf():
    index = BM25Index()
    index.upsert_document("d1", [("short", "cypher query"), ("long", "cypher " + "filler " * 30)])
    assert index.search("cypher") == ["short", "long"]


def test_upsert_replaces_and_remove_cleans_up():
    index = BM25Index()
    index.upsert_document("d1", [("c1", "alpha beta")])
    index.upsert_document("d1", [("c2", "gamma")])
    assert index.search("alpha") == []
    assert index.search("gamma") == ["c2"]
    index.remove_document("d1")
    assert len(index) == 0
    assert index.search("gamma") == []
    assert index._total_length == 0 and not index._postings


def test_registry_isolates_users():
    registry = BM25Registry()
    registry.for_user("alice").upsert_document("d1", [("c1", "secret plans")])
    assert registry.for_user("bob").search("secret") == []
    assert registry.for_user("alice").search("secret") == ["c1"]


def test_score_matches_okapi_formula():
    index = BM25Index(k1=1.2, b=0.75)
    index.upsert_document("d", [("a", "x y"), ("b", "y z z z")])
    n, df, avg_len = 2, 1, 3.0
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * 1 * (1.2 + 1) / (1 + 1.2 * (1 - 0.75 + 0.75 * 2 / avg_len))
    assert index.scores("x") == {"a": pytest.approx(expected)}
