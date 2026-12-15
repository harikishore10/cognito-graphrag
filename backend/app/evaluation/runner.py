"""Runs the evaluation set against a running API, over HTTP like any client.

Retrieval: every question through /search in each mode. Questions with evidence groups are
scored at page level (see metrics.score_ranking); unanswerable and off-topic questions
record only whether search returned anything, since nothing there is relevant.
Answers: every question through /ask (hybrid), optionally graded by the judge.

Summaries are kept per category. There is no score across all categories: a mean over
single-page lookups and multi-hop questions would hide exactly the differences the
evaluation exists to measure.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import httpx

from app.evaluation.dataset import (
    ANSWERABLE_CATEGORIES,
    CATEGORIES,
    EvalQuestion,
)
from app.evaluation.judge import Judge
from app.evaluation.metrics import average, ranked_documents, score_ranking

MODES = ("hybrid", "vector", "bm25")
MAX_DEPTH = 20  # the most results /search returns


def evaluate_retrieval(
    client: httpx.Client,
    questions: Sequence[EvalQuestion],
    modes: Sequence[str] = MODES,
    k: int = 5,
    depth: int = MAX_DEPTH,
) -> list[dict[str, Any]]:
    """One row per question and mode. ``depth`` results are fetched so ranks beyond k
    (the last required page of a multi-hop question, say) are still known."""
    if not 1 <= k <= depth <= MAX_DEPTH:
        raise ValueError(f"need 1 <= k <= depth <= {MAX_DEPTH}, got k={k}, depth={depth}")
    rows = []
    for q in questions:
        grades = q.grades()
        for mode in modes:
            r = client.post("/search", json={"query": q.question, "limit": depth, "mode": mode})
            r.raise_for_status()
            ranked = ranked_documents([hit["url"] for hit in r.json()["results"]])
            row: dict[str, Any] = {
                "id": q.id,
                "category": q.category,
                "mode": mode,
                "returned": len(ranked),
                "ranked": [{"url": url, "grade": grades.get(url, 0)} for url in ranked],
            }
            if q.evidence_groups:
                row["groups"] = len(q.evidence_groups)
                row.update(asdict(score_ranking(ranked, q.evidence_groups, q.supporting_urls, k)))
            rows.append(row)
    return rows


def top_similarities(client: httpx.Client, questions: Sequence[EvalQuestion]) -> list[dict]:
    """Best vector similarity per question, for answerable and unanswerable alike."""
    rows = []
    for q in questions:
        r = client.post("/search", json={"query": q.question, "limit": 1, "mode": "vector"})
        r.raise_for_status()
        results = r.json()["results"]
        sims = [m["similarity"] for m in results[0]["matched"]] if results else []
        rows.append(
            {
                "id": q.id,
                "category": q.category,
                "answerable": q.answerable,
                "top": max(sims) if sims else None,
            }
        )
    return rows


def suggest_threshold(similarities: Sequence[dict]) -> dict:
    """A min-similarity that keeps ~95% of answerable questions' best match and, if the two
    groups separate, sits halfway to the highest-scoring unanswerable question."""
    answerable = sorted(s["top"] for s in similarities
                        if s["answerable"] and s["top"] is not None)  # fmt: skip
    unanswerable = [s["top"] for s in similarities
                    if not s["answerable"] and s["top"] is not None]  # fmt: skip
    if not answerable or not unanswerable:
        return {"suggested": None, "reason": "need both answerable and unanswerable questions"}
    keep_95 = answerable[int(0.05 * len(answerable))]
    worst_off_topic = max(unanswerable)
    separated = keep_95 > worst_off_topic
    return {
        "suggested": round((keep_95 + worst_off_topic) / 2 if separated else keep_95, 3),
        "answerable_p05": round(keep_95, 3),
        "answerable_mean": average(answerable),
        "unanswerable_max": round(worst_off_topic, 3),
        "separated": separated,
    }


def evaluate_answers(
    client: httpx.Client,
    questions: Sequence[EvalQuestion],
    judge: Judge | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> list[dict]:
    rows = []
    for q in questions:
        r = client.post("/ask", json={"question": q.question})
        r.raise_for_status()
        events = parse_sse(r.text)
        sources = next((d["sources"] for e, d in events if e == "sources"), [])
        answer = "".join(d["text"] for e, d in events if e == "token").strip()
        done = next((d for e, d in events if e == "done"), None)
        error = next((d["message"] for e, d in events if e == "error"), None)
        row = {
            "id": q.id,
            "category": q.category,
            "question": q.question,
            "reference": q.reference,
            "answer": answer,
            "sources": [{"n": s["n"], "url": s["url"], "text": s["text"]} for s in sources],
            "citations": done["citations"] if done else [],
            "latency_ms": done["latency_ms"] if done else None,
            "cached": done["cached"] if done else None,
            "error": error,
        }
        if judge is not None and error is None:
            verdict = asyncio.run(
                judge.judge(q.question, answer, [s["text"] for s in sources], q.reference)
            )
            row["verdict"] = asdict(verdict)
        if not q.answerable:
            row["abstention"] = abstention(row)
        rows.append(row)
        progress(f"{q.id} {'ERROR ' + error if error else 'ok'}")
    return rows


def abstention(row: dict) -> str | None:
    """How an unanswerable question was handled: 'abstained', 'answered' (a false answer)
    or None when it cannot be told. No sources means the API's fixed no-sources reply, so
    that is an abstention without a judge; otherwise the judge's refusal check decides."""
    if row.get("error"):
        return None
    if not row["sources"]:
        return "abstained"
    declined = (row.get("verdict") or {}).get("declined")
    if declined is None:
        return None
    return "abstained" if declined else "answered"


def summarise(
    retrieval: Sequence[dict],
    answers: Sequence[dict],
    k: int,
    similarities: Sequence[dict] = (),
) -> dict:
    summary: dict = {"k": k, "retrieval": {}, "answers": {}}
    if similarities:
        summary["similarity_threshold"] = suggest_threshold(similarities)
    for mode in dict.fromkeys(r["mode"] for r in retrieval):
        by_category = {}
        for category in CATEGORIES:
            rows = [r for r in retrieval if r["mode"] == mode and r["category"] == category]
            if rows:
                by_category[category] = _retrieval_entry(rows, k)
        summary["retrieval"][mode] = by_category

    for category in CATEGORIES:
        rows = [a for a in answers if a["category"] == category]
        if rows:
            summary["answers"][category] = _answer_entry(rows)
    return summary


def _retrieval_entry(rows: Sequence[dict], k: int) -> dict:
    scored = [r for r in rows if "recall" in r]
    entry: dict[str, Any] = {"n": len(rows)}
    if not scored:
        # Nothing is relevant: the useful signal is whether search came back empty,
        # which sends /ask down its no-sources path without a model call.
        entry["empty_retrieval_rate"] = average([0.0 if r["returned"] else 1.0 for r in rows])
        return entry
    entry.update(
        {
            f"hit@{k}": average([r["hit"] for r in scored]),
            f"recall@{k}": average([r["recall"] for r in scored]),
            f"precision@{k}": average([r["precision"] for r in scored]),
            "mrr": average([r["reciprocal_rank"] for r in scored]),
            f"ndcg@{k}": average([r["ndcg"] for r in scored]),
        }
    )
    if any(r["groups"] > 1 for r in scored):
        multi = [r for r in scored if r["groups"] > 1]
        found = [r["last_required_rank"] for r in multi if r["last_required_rank"] is not None]
        entry[f"all_required@{k}"] = average([r["all_required"] for r in multi])
        entry["all_required_found_rate"] = average(
            [0.0 if r["last_required_rank"] is None else 1.0 for r in multi]
        )
        entry["mean_last_required_rank"] = average(found)
        entry["n_multi_group"] = len(multi)
    return entry


def _answer_entry(rows: Sequence[dict]) -> dict:
    latencies = sorted(a["latency_ms"] for a in rows if a["latency_ms"] is not None)
    entry: dict[str, Any] = {
        "n": len(rows),
        "errors": sum(1 for a in rows if a["error"]),
        "p50_latency_ms": latencies[len(latencies) // 2] if latencies else None,
    }
    if rows[0]["category"] in ANSWERABLE_CATEGORIES:
        verdicts = [a.get("verdict") or {} for a in rows]
        entry["faithfulness"] = average([v.get("faithfulness") for v in verdicts])
        entry["correctness"] = average([v.get("correctness") for v in verdicts])
        entry["cited_rate"] = average([1.0 if a["citations"] else 0.0 for a in rows])
    else:
        outcomes = [a.get("abstention") for a in rows]
        decided = [o for o in outcomes if o is not None]
        entry["abstention_rate"] = average([1.0 if o == "abstained" else 0.0 for o in decided])
        entry["false_answer_rate"] = average([1.0 if o == "answered" else 0.0 for o in decided])
        entry["undetermined"] = len(outcomes) - len(decided)
    return entry


def markdown(summary: dict) -> str:
    k = summary["k"]
    lines = [f"### Retrieval (page level, k={k})"]
    metrics = [
        f"hit@{k}",
        f"recall@{k}",
        f"precision@{k}",
        "mrr",
        f"ndcg@{k}",
        f"all_required@{k}",
        "mean_last_required_rank",
    ]
    for category in CATEGORIES:
        modes = {m: c[category] for m, c in summary["retrieval"].items() if category in c}
        if not modes:
            continue
        n = next(iter(modes.values()))["n"]
        if category not in ANSWERABLE_CATEGORIES:
            lines += ["", f"**{category}** (n={n}): share of questions where search returned "
                      "nothing: " + ", ".join(f"{m} {_fmt(e.get('empty_retrieval_rate'))}"
                                              for m, e in modes.items())]  # fmt: skip
            continue
        shown = [m for m in metrics if any(m in e for e in modes.values())]
        lines += [
            "",
            f"**{category}** (n={n})",
            "",
            "| Mode | " + " | ".join(shown) + " |",
            "|---" * (len(shown) + 1) + "|",
        ]
        for mode, e in modes.items():
            lines.append(f"| {mode} | " + " | ".join(_fmt(e.get(m)) for m in shown) + " |")

    calibration = summary.get("similarity_threshold")
    if calibration and calibration.get("suggested") is not None:
        verdict = "groups separate" if calibration["separated"] else "groups overlap"
        lines += [
            "",
            f"Vector similarity of the best match: answerable p05 {calibration['answerable_p05']}"
            f", unanswerable max {calibration['unanswerable_max']} ({verdict}). "
            f"Suggested COGNITO_VECTOR_MIN_SIMILARITY={calibration['suggested']}",
        ]
    if summary["answers"]:
        lines += [
            "",
            "### Answers (hybrid)",
            "",
            "| Category | n | Faithfulness | Correctness | Cited | Abstained | False answer "
            "| Undetermined | p50 latency |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for category, a in summary["answers"].items():
            latency = a["p50_latency_ms"]
            lines.append(
                f"| {category} | {a['n']} | {_fmt(a.get('faithfulness'))} | "
                f"{_fmt(a.get('correctness'))} | {_fmt(a.get('cited_rate'))} | "
                f"{_fmt(a.get('abstention_rate'))} | {_fmt(a.get('false_answer_rate'))} | "
                f"{a.get('undetermined', '–')} | "
                f"{'–' if latency is None else f'{latency} ms'} |"
            )
    return "\n".join(lines)


def ragas_rows(answers: Sequence[dict]) -> list[dict]:
    """The same answers in RAGAS's SingleTurnSample field names, for scoring with RAGAS."""
    return [
        {
            "user_input": a["question"],
            "retrieved_contexts": [s["text"] for s in a["sources"]],
            "response": a["answer"],
            "reference": a["reference"],
        }
        for a in answers
        if a["reference"] is not None and not a["error"]
    ]


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields and "data" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "–"
    return f"{value:.2f}"
