import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.evaluation.judge import Judge, parse_json
from app.evaluation.metrics import hit_at_k, ranked_documents, recall_at_k, reciprocal_rank
from app.evaluation.runner import (
    Item,
    evaluate_answers,
    evaluate_retrieval,
    load_dataset,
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

    items = load_dataset(Path(__file__).parents[1] / "eval" / "dataset.jsonl")
    assert len(items) >= 40 and len({i.id for i in items}) == len(items)
    kinds = {i.kind for i in items}
    assert kinds == {"single", "multi", "unanswerable"}
    assert all(len(i.relevant_urls) >= 2 for i in items if i.kind == "multi")
    seed = (Path(__file__).parents[1] / "scripts" / "demo_urls.txt").read_text()
    assert all(url in seed for i in items for url in i.relevant_urls)  # every page gets seeded


def test_dataset_rejects_inconsistent_rows(tmp_path):
    bad = tmp_path / "d.jsonl"
    bad.write_text(
        json.dumps(
            {"id": "x", "kind": "single", "question": "q", "reference": None, "relevant_urls": []}
        )
    )
    with pytest.raises(ValueError):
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
        Item(
            "q1",
            "single",
            "How does Neo4j store data?",
            "As nodes and relationships.",
            ["https://e.com/neo4j"],
        ),
        Item("q2", "unanswerable", "What is the capital of Australia?", None, []),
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
    assert all(r["hit"] == 1.0 for r in retrieval)  # one page; every mode finds it
    assert answers[0]["citations"] == [1] and answers[0]["verdict"]["correctness"] == 1.0
    assert answers[1]["verdict"]["declined"] is True

    summary = summarise(retrieval, answers, k=5)
    assert summary["retrieval"]["hybrid"]["all"]["hit@5"] == 1.0
    assert summary["answers"]["single"]["faithfulness"] == 1.0
    assert summary["answers"]["unanswerable"]["declined_rate"] == 1.0
    table = markdown(summary)
    assert "| hybrid | 1 | 1.00 |" in table and "### Answers" in table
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

    sims = [{"kind": "single", "top": v} for v in (0.70, 0.72, 0.80, 0.85)] + [
        {"kind": "unanswerable", "top": v} for v in (0.40, 0.50)
    ]
    s = suggest_threshold(sims)
    assert s["separated"] and s["suggested"] == pytest.approx(0.6)
    overlap = suggest_threshold(sims + [{"kind": "unanswerable", "top": 0.9}])
    assert not overlap["separated"] and overlap["suggested"] == 0.7
    assert suggest_threshold(sims[:4])["suggested"] is None
