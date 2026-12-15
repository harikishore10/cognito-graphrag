"""Runs the evaluation set against a running API, over HTTP like any client.

Retrieval: every answerable question through /search in each mode, scored at document level.
Answers: every question through /ask, optionally graded by the judge.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from app.evaluation.judge import Judge
from app.evaluation.metrics import (
    average,
    hit_at_k,
    ranked_documents,
    recall_at_k,
    reciprocal_rank,
)

MODES = ("hybrid", "vector", "bm25")
KINDS = ("single", "multi", "unanswerable")


@dataclass(frozen=True)
class Item:
    id: str
    kind: str
    question: str
    reference: str | None
    relevant_urls: list[str]


def load_dataset(path: Path) -> list[Item]:
    items = [Item(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
    for item in items:
        if item.kind not in KINDS:
            raise ValueError(f"{item.id}: unknown kind {item.kind!r}")
        if (item.kind == "unanswerable") != (item.reference is None):
            raise ValueError(f"{item.id}: only unanswerable questions may lack a reference")
    return items


def evaluate_retrieval(
    client: httpx.Client, items: Sequence[Item], modes: Sequence[str] = MODES, k: int = 5
) -> list[dict]:
    rows = []
    for item in items:
        if not item.relevant_urls:
            continue
        relevant = set(item.relevant_urls)
        for mode in modes:
            r = client.post("/search", json={"query": item.question, "limit": 20, "mode": mode})
            r.raise_for_status()
            ranked = ranked_documents([hit["url"] for hit in r.json()["results"]])
            rows.append(
                {
                    "id": item.id,
                    "kind": item.kind,
                    "mode": mode,
                    "hit": hit_at_k(ranked, relevant, k),
                    "recall": recall_at_k(ranked, relevant, k),
                    "rr": reciprocal_rank(ranked, relevant),
                    "ranked": ranked[:k],
                }
            )
    return rows


def top_similarities(client: httpx.Client, items: Sequence[Item]) -> list[dict]:
    """Best vector similarity per question, for answerable and unanswerable alike."""
    rows = []
    for item in items:
        r = client.post("/search", json={"query": item.question, "limit": 1, "mode": "vector"})
        r.raise_for_status()
        results = r.json()["results"]
        sims = [m["similarity"] for m in results[0]["matched"]] if results else []
        rows.append({"id": item.id, "kind": item.kind, "top": max(sims) if sims else None})
    return rows


def suggest_threshold(similarities: Sequence[dict]) -> dict:
    """A min-similarity that keeps ~95% of answerable questions' best match and, if the two
    groups separate, sits halfway to the highest-scoring unanswerable question."""
    answerable = sorted(s["top"] for s in similarities
                        if s["kind"] != "unanswerable" and s["top"] is not None)  # fmt: skip
    unanswerable = [s["top"] for s in similarities
                    if s["kind"] == "unanswerable" and s["top"] is not None]  # fmt: skip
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
    items: Sequence[Item],
    judge: Judge | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> list[dict]:
    rows = []
    for item in items:
        r = client.post("/ask", json={"question": item.question})
        r.raise_for_status()
        events = parse_sse(r.text)
        sources = next((d["sources"] for e, d in events if e == "sources"), [])
        answer = "".join(d["text"] for e, d in events if e == "token").strip()
        done = next((d for e, d in events if e == "done"), None)
        error = next((d["message"] for e, d in events if e == "error"), None)
        row = {
            "id": item.id,
            "kind": item.kind,
            "question": item.question,
            "reference": item.reference,
            "answer": answer,
            "sources": [{"n": s["n"], "url": s["url"], "text": s["text"]} for s in sources],
            "citations": done["citations"] if done else [],
            "latency_ms": done["latency_ms"] if done else None,
            "cached": done["cached"] if done else None,
            "error": error,
        }
        if judge is not None and error is None:
            verdict = asyncio.run(
                judge.judge(item.question, answer, [s["text"] for s in sources], item.reference)
            )
            row["verdict"] = asdict(verdict)
        rows.append(row)
        progress(f"{item.id} {'ERROR ' + error if error else 'ok'}")
    return rows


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
        by_kind = {}
        for kind in ("all", "single", "multi"):
            rows = [r for r in retrieval if r["mode"] == mode and kind in ("all", r["kind"])]
            if rows:
                by_kind[kind] = {
                    "n": len(rows),
                    f"hit@{k}": average([r["hit"] for r in rows]),
                    f"recall@{k}": average([r["recall"] for r in rows]),
                    "mrr": average([r["rr"] for r in rows]),
                }
        summary["retrieval"][mode] = by_kind

    if answers:
        for kind in ("all", *KINDS):
            rows = [a for a in answers if kind in ("all", a["kind"])]
            if not rows:
                continue
            verdicts = [a.get("verdict") or {} for a in rows]
            latencies = sorted(a["latency_ms"] for a in rows if a["latency_ms"] is not None)
            entry = {
                "n": len(rows),
                "errors": sum(1 for a in rows if a["error"]),
                "faithfulness": average([v.get("faithfulness") for v in verdicts]),
                "correctness": average([v.get("correctness") for v in verdicts]),
                "cited_rate": average([1.0 if a["citations"] else 0.0 for a in rows]),
                "p50_latency_ms": latencies[len(latencies) // 2] if latencies else None,
            }
            declined = [v["declined"] for v in verdicts if v.get("declined") is not None]
            if declined:
                entry["declined_rate"] = average([1.0 if d else 0.0 for d in declined])
            summary["answers"][kind] = entry
    return summary


def markdown(summary: dict) -> str:
    k = summary["k"]
    lines = [
        f"### Retrieval (document level, k={k})",
        "",
        f"| Mode | Questions | Hit@{k} | Recall@{k} | MRR | Recall@{k} multi-page |",
        "|---|---|---|---|---|---|",
    ]
    for mode, kinds in summary["retrieval"].items():
        overall, multi = kinds.get("all", {}), kinds.get("multi", {})
        lines.append(
            f"| {mode} | {overall.get('n')} | {_fmt(overall.get(f'hit@{k}'))} | "
            f"{_fmt(overall.get(f'recall@{k}'))} | {_fmt(overall.get('mrr'))} | "
            f"{_fmt(multi.get(f'recall@{k}'))} |"
        )
    calibration = summary.get("similarity_threshold")
    if calibration and calibration.get("suggested") is not None:
        verdict = "groups separate" if calibration["separated"] else "groups overlap"
        lines += [
            "",
            f"Vector similarity of the best match: answerable p05 {calibration['answerable_p05']}"
            f", off-topic max {calibration['unanswerable_max']} ({verdict}). "
            f"Suggested COGNITO_VECTOR_MIN_SIMILARITY={calibration['suggested']}",
        ]
    if summary["answers"]:
        lines += [
            "",
            "### Answers (hybrid)",
            "",
            "| Questions | n | Faithfulness | Correctness | Cited | Declined | p50 latency |",
            "|---|---|---|---|---|---|---|",
        ]
        for kind, a in summary["answers"].items():
            lines.append(
                f"| {kind} | {a['n']} | {_fmt(a['faithfulness'])} | {_fmt(a['correctness'])} | "
                f"{_fmt(a['cited_rate'])} | {_fmt(a.get('declined_rate'))} | "
                f"{a['p50_latency_ms'] if a['p50_latency_ms'] is not None else '–'} ms |"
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


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"
