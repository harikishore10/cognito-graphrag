import json
from datetime import UTC, datetime

import httpx
import pytest

from app.config import Settings
from app.evaluation.dataset import EvalQuestion
from app.evaluation.report import (
    REPORT_FORMAT,
    comparability,
    compare_retrieval,
    corpus_snapshot,
    read_report,
    retrieval_config,
    run_metadata,
    to_json,
    write_report,
)
from app.evaluation.runner import (
    abstention,
    evaluate_retrieval,
    markdown,
    summarise,
)

A, B, B2, C, X = (f"https://e.org/{p}" for p in ("a", "b", "b2", "c", "x"))

QUESTIONS = [
    EvalQuestion("s1", "single", "What is on page A?", "a", ((A,),)),
    EvalQuestion("i1", "identifier", "What does `k1` control?", "b", ((B, B2),)),
    EvalQuestion("m1", "multi_hop", "Who links A to C?", "c", ((A,), (C,)), (X,)),
    EvalQuestion("u1", "unanswerable", "How many layers has A?", None),
    EvalQuestion("o1", "off_topic", "What is the capital of Australia?", None),
]

# Canned rankings per (question, mode). Each page appears as a parent chunk; repeats
# collapse to the first rank, like real results.
RANKINGS = {
    ("What is on page A?", "vector"): [X, A],
    ("What is on page A?", "bm25"): [A, A, X],
    ("What does `k1` control?", "vector"): [X],
    ("What does `k1` control?", "bm25"): [B2],
    ("Who links A to C?", "vector"): [A, X, B, B2, C, C],
    ("Who links A to C?", "bm25"): [C, A],
    ("How many layers has A?", "vector"): [A],
    ("How many layers has A?", "bm25"): [],
    ("What is the capital of Australia?", "vector"): [],
    ("What is the capital of Australia?", "bm25"): [],
}


def fake_api(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    urls = RANKINGS[(body["query"], body["mode"])][: body["limit"]]
    return httpx.Response(200, json={"results": [{"url": u} for u in urls]})


@pytest.fixture
def retrieval():
    with httpx.Client(transport=httpx.MockTransport(fake_api), base_url="http://t") as client:
        return evaluate_retrieval(client, QUESTIONS, ("vector", "bm25"), k=2, depth=5)


# ---- per-question rows


def test_rows_score_answerable_questions_only(retrieval):
    rows = {(r["id"], r["mode"]): r for r in retrieval}
    assert len(rows) == len(QUESTIONS) * 2

    single = rows["s1", "bm25"]
    assert single["ranked"] == [{"url": A, "grade": 2}, {"url": X, "grade": 0}]
    assert single["reciprocal_rank"] == 1 and single["precision"] == 0.5

    multi_vec = rows["m1", "vector"]
    assert multi_vec["ranked"][1] == {"url": X, "grade": 1}  # supporting page
    assert multi_vec["recall"] == 0.5 and multi_vec["all_required"] == 0
    assert multi_vec["last_required_rank"] == 5 and multi_vec["groups"] == 2
    assert rows["m1", "bm25"]["all_required"] == 1

    for qid in ("u1", "o1"):
        assert "recall" not in rows[qid, "vector"] and "hit" not in rows[qid, "bm25"]
    assert rows["u1", "vector"]["returned"] == 1 and rows["o1", "vector"]["returned"] == 0


def test_depth_must_cover_k():
    with pytest.raises(ValueError):
        evaluate_retrieval(httpx.Client(), QUESTIONS, k=10, depth=5)
    with pytest.raises(ValueError):
        evaluate_retrieval(httpx.Client(), QUESTIONS, k=5, depth=50)


# ---- summaries are per category, never pooled


def test_summary_is_split_by_category(retrieval):
    summary = summarise(retrieval, [], k=2)
    vector, bm25 = summary["retrieval"]["vector"], summary["retrieval"]["bm25"]
    assert list(vector) == ["single", "identifier", "multi_hop", "unanswerable", "off_topic"]
    assert "all" not in vector

    assert vector["single"] == {
        "n": 1, "hit@2": 1.0, "recall@2": 1.0, "precision@2": 0.5, "mrr": 0.5,
        "ndcg@2": round(3 / 1.584962500721156 / 3, 4),
    }  # fmt: skip
    assert bm25["identifier"]["hit@2"] == 1.0 and vector["identifier"]["hit@2"] == 0.0
    # Multi-hop completion only appears where questions need more than one group.
    assert "all_required@2" not in vector["single"]
    assert vector["multi_hop"]["all_required@2"] == 0.0
    assert bm25["multi_hop"]["all_required@2"] == 1.0
    assert vector["multi_hop"]["mean_last_required_rank"] == 5
    assert vector["multi_hop"]["all_required_found_rate"] == 1.0

    assert vector["unanswerable"] == {"n": 1, "empty_retrieval_rate": 0.0}
    assert bm25["unanswerable"] == {"n": 1, "empty_retrieval_rate": 1.0}
    assert vector["off_topic"]["empty_retrieval_rate"] == 1.0

    table = markdown(summary)
    assert "**multi_hop** (n=1)" in table and "all_required@2" in table
    assert "**off_topic** (n=1): share of questions where search returned nothing" in table
    assert "**single** (n=1)" in table and "| bm25 | 1.00 |" in table


# ---- unanswerable questions: abstention, not answer quality


def answer(category="unanswerable", sources=(), verdict=None, error=None):
    return {
        "category": category,
        "sources": list(sources),
        "verdict": verdict,
        "error": error,
        "citations": [],
        "latency_ms": 10,
    }


def test_abstention_outcomes():
    assert abstention(answer()) == "abstained"  # no sources: the fixed no-sources reply
    src = [{"n": 1}]
    assert abstention(answer(sources=src, verdict={"declined": True})) == "abstained"
    assert abstention(answer(sources=src, verdict={"declined": False})) == "answered"
    assert abstention(answer(sources=src)) is None  # no judge: cannot tell
    assert abstention(answer(error="boom")) is None


def test_answer_summary_for_unanswerable_questions():
    src = [{"n": 1}]
    rows = [
        answer(),
        answer(sources=src, verdict={"declined": False}),
        answer(sources=src),
        answer(category="off_topic", sources=src, verdict={"declined": True}),
    ]
    for r in rows:
        r["abstention"] = abstention(r)
    summary = summarise([], rows, k=5)["answers"]
    assert summary["unanswerable"] == {
        "n": 3, "errors": 0, "p50_latency_ms": 10,
        "abstention_rate": 0.5, "false_answer_rate": 0.5, "undetermined": 1,
    }  # fmt: skip
    assert summary["off_topic"]["abstention_rate"] == 1.0
    assert "correctness" not in summary["unanswerable"]  # no answer-quality score invented


# ---- reproducibility metadata


DOCS = [
    {"url": A, "status": "ready", "content_hash": "h1"},
    {"url": B, "status": "ready", "content_hash": "h2"},
    {"url": C, "status": "failed", "content_hash": None},
]


def test_corpus_snapshot_identifies_indexed_content():
    snap = corpus_snapshot(DOCS)
    assert snap["ready_documents"] == 2 and snap["other_documents"] == 1
    assert snap["content_hashes_known"] is True
    assert corpus_snapshot(list(reversed(DOCS)))["snapshot_id"] == snap["snapshot_id"]
    changed = [dict(DOCS[0], content_hash="h1-edited"), *DOCS[1:]]
    assert corpus_snapshot(changed)["snapshot_id"] != snap["snapshot_id"]
    # A failed page is not part of what was indexed.
    assert corpus_snapshot(DOCS[:2])["snapshot_id"] == snap["snapshot_id"]
    assert corpus_snapshot([{"url": A, "status": "ready"}])["content_hashes_known"] is False


def make_run(overrides=None):
    config = retrieval_config(Settings(), modes=["vector", "bm25"], k=2, depth=5, source="test")
    run = run_metadata(
        label="t",
        dataset={"sha256": "d1", "questions": 5},
        corpus=corpus_snapshot(DOCS),
        retrieval=config,
        api="http://t",
        run_id="run-1",
        timestamp=datetime(2026, 12, 15, 9, 30, tzinfo=UTC),
    )
    for (section, key), value in (overrides or {}).items():
        run[section][key] = value
    return run


def test_run_metadata_records_what_was_measured():
    run = make_run()
    assert run["format"] == REPORT_FORMAT and run["run_id"] == "run-1"
    assert run["timestamp"] == "2026-12-15T09:30:00+00:00"
    assert run["dataset"]["sha256"] == "d1"
    assert run["corpus"]["snapshot_id"] == corpus_snapshot(DOCS)["snapshot_id"]
    r = run["retrieval"]
    assert r["embedding_model"] == "BAAI/bge-small-en-v1.5" and r["k"] == 2
    assert r["modes"] == ["vector", "bm25"] and r["rrf_k"] == 60 and r["depth"] == 5

    fresh = run_metadata(label="x", dataset={}, corpus={}, retrieval={})
    again = run_metadata(label="x", dataset={}, corpus={}, retrieval={})
    assert fresh["run_id"] != again["run_id"] and fresh["timestamp"].endswith("+00:00")


def test_report_json_round_trip(tmp_path, retrieval):
    report = {
        "run": make_run(),
        "summary": summarise(retrieval, [], k=2),
        "retrieval": retrieval,
        "answers": [],
    }
    path = tmp_path / "results" / "t.json"
    write_report(report, path)
    assert read_report(path) == json.loads(to_json(report)) == report

    with pytest.raises(ValueError):
        to_json({"x": float("nan")})
    (tmp_path / "other.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not an evaluation report"):
        read_report(tmp_path / "other.json")


# ---- comparing strategies and runs


def test_comparability_requires_same_dataset_corpus_k_and_model():
    assert comparability(make_run(), make_run()) == []
    problems = comparability(make_run(), make_run({("dataset", "sha256"): "d2"}))
    assert problems == ["dataset.sha256 differs: 'd1' vs 'd2'"]
    assert comparability(make_run(), make_run({("retrieval", "k"): 5}))
    assert comparability(make_run(), make_run({("corpus", "snapshot_id"): None}))


def test_compare_modes_within_a_run(retrieval):
    report = {"run": make_run(), "summary": summarise(retrieval, [], k=2)}
    rows = {
        (r["category"], r["metric"]): r for r in compare_retrieval(report, report, "vector", "bm25")
    }
    assert rows["identifier", "hit@2"]["delta"] == 1.0
    assert rows["multi_hop", "all_required@2"]["delta"] == 1.0
    assert rows["single", "mrr"] == {
        "category": "single", "metric": "mrr", "a": 0.5, "b": 1.0, "delta": 0.5, "n": 1,
    }  # fmt: skip
    assert ("unanswerable", "empty_retrieval_rate") in rows
    assert all(metric not in ("n", "n_multi_group") for _, metric in rows)
