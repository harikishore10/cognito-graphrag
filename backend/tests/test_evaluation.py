import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.evaluation.dataset import DatasetValidationError, EvalQuestion, load_dataset
from app.evaluation.judge import Judge, parse_json
from app.evaluation.metrics import hit_at_k, ranked_documents, recall_at_k, reciprocal_rank
from app.evaluation.runner import (
    evaluate_answers,
    evaluate_retrieval,
    markdown,
    ragas_rows,
    summarise,
)
from app.main import create_app
from app.storage.memory import MemoryStore
from tests.conftest import ARTICLE, FakeLLM, article_html

# ---- metrics


def test_metrics_dedupe_pages_and_score_ranks():
    ranked = ranked_documents(["a", "a", "b", "c", "b"])
    assert ranked == ["a", "b", "c"]
    assert hit_at_k(ranked, {"c"}, 2) == 0.0 and hit_at_k(ranked, {"c"}, 3) == 1.0
    assert recall_at_k(ranked, {"a", "c", "z"}, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, {"b", "c"}) == 0.5
    assert reciprocal_rank(ranked, {"z"}) == 0.0


# ---- dataset


def test_shipped_dataset_is_valid():
    from pathlib import Path

    backend = Path(__file__).parents[1]
    lines = (backend / "scripts" / "demo_urls.txt").read_text().splitlines()
    seeded = [u for u in (line.split("#", 1)[0].strip() for line in lines) if u]
    # Every evidence page must be seeded, or its questions can never be answered.
    dataset = load_dataset(backend / "eval" / "dataset.jsonl", corpus_urls=seeded)
    assert dataset.schema == "v1" and len(dataset) >= 40
    assert set(dataset.categories()) == {"single", "multi_hop", "unanswerable"}
    assert all(len(q.evidence_groups) >= 2 for q in dataset if q.category == "multi_hop")


def test_dataset_rejects_inconsistent_rows(tmp_path):
    bad = tmp_path / "d.jsonl"
    bad.write_text(
        json.dumps(
            {"id": "x", "kind": "single", "question": "q", "reference": None, "relevant_urls": []}
        )
    )
    with pytest.raises(DatasetValidationError):
        load_dataset(bad)


# ---- judge


class ScriptedLLM:
    model_id = "judge"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    async def stream(self, system, prompt, usage):
        self.prompts.append(prompt)
        usage.input_tokens, usage.output_tokens = 10, 5
        yield self.replies.pop(0)


def test_judge_scores_faithfulness_and_correctness():
    llm = ScriptedLLM(
        [
            'Here you go: {"claims": [{"claim": "a", "supported": true},'
            ' {"claim": "b", "supported": false}]}',
            '```json\n{"score": 0.5, "reason": "misses date"}\n```',
        ]
    )
    judge = Judge(llm)
    v = asyncio.run(judge.judge("Q?", "A [1].", ["source text"], "ref"))
    assert v.faithfulness == 0.5 and v.correctness == 0.5 and v.error is None
    assert "[1] source text" in llm.prompts[0]
    assert judge.input_tokens == 20


def test_judge_refusal_and_bad_output():
    v = asyncio.run(Judge(ScriptedLLM(['{"declined": true}'])).judge("Q?", "Not found.", [], None))
    assert v.declined is True and v.faithfulness is None
    v = asyncio.run(Judge(ScriptedLLM(["no json here"])).judge("Q?", "A", ["s"], "ref"))
    assert v.error and v.faithfulness is None


def test_parse_json_edge_cases():
    assert parse_json('x {"a": {"b": 1}} y') == {"a": {"b": 1}}
    with pytest.raises(ValueError):
        parse_json("[1, 2]")


# ---- end to end through the real app with fakes


def test_runner_against_the_app(embedder):
    llm = FakeLLM()
    app = create_app(Settings(), store=MemoryStore(), embedder=embedder, llm=llm)
    items = [
        EvalQuestion(
            "q1",
            "single",
            "How does Neo4j store data?",
            "As nodes and relationships.",
            (("https://e.com/neo4j",),),
        ),
        EvalQuestion("q2", "unanswerable", "What is the capital of Australia?", None),
    ]
    with TestClient(app) as c:
        doc = c.post(
            "/documents", json={"url": "https://e.com/neo4j", "html": article_html(ARTICLE)}
        ).json()
        import time

        while c.get(f"/documents/{doc['id']}").json()["status"] != "ready":
            time.sleep(0.02)

        retrieval = evaluate_retrieval(c, items, k=5)
        judge = Judge(
            ScriptedLLM(
                [
                    '{"claims": [{"claim": "x", "supported": true}]}',
                    '{"score": 1}',
                    '{"declined": true}',
                ]
            )
        )
        answers = evaluate_answers(c, items, judge)

    assert {r["mode"] for r in retrieval} == {"hybrid", "vector", "bm25"}
    scored = [r for r in retrieval if r["id"] == "q1"]
    assert len(scored) == 3 and all(r["hit"] == 1.0 for r in scored)  # every mode finds it
    assert all("hit" not in r for r in retrieval if r["id"] == "q2")  # nothing to rank
    assert answers[0]["citations"] == [1] and answers[0]["verdict"]["correctness"] == 1.0
    assert answers[1]["verdict"]["declined"] is True
    assert answers[1]["abstention"] == "abstained"

    summary = summarise(retrieval, answers, k=5)
    assert "all" not in summary["retrieval"]["hybrid"]  # no cross-category aggregate
    assert summary["retrieval"]["hybrid"]["single"]["hit@5"] == 1.0
    assert summary["answers"]["single"]["faithfulness"] == 1.0
    assert summary["answers"]["unanswerable"]["abstention_rate"] == 1.0
    assert summary["answers"]["unanswerable"]["false_answer_rate"] == 0.0
    table = markdown(summary)
    assert "**single** (n=1)" in table and "| hybrid | 1.00 |" in table
    assert "### Answers" in table
    assert ragas_rows(answers) == [
        {
            "user_input": "How does Neo4j store data?",
            "retrieved_contexts": [answers[0]["sources"][0]["text"]],
            "response": answers[0]["answer"],
            "reference": "As nodes and relationships.",
        }
    ]


def test_threshold_suggestion():
    from app.evaluation.runner import suggest_threshold

    sims = [{"answerable": True, "top": v} for v in (0.70, 0.72, 0.80, 0.85)] + [
        {"answerable": False, "top": v} for v in (0.40, 0.50)
    ]
    s = suggest_threshold(sims)
    assert s["separated"] and s["suggested"] == pytest.approx(0.6)
    overlap = suggest_threshold(sims + [{"answerable": False, "top": 0.9}])
    assert not overlap["separated"] and overlap["suggested"] == 0.7
    assert suggest_threshold(sims[:4])["suggested"] is None
