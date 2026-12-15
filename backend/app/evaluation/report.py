"""Reproducible evaluation runs: metadata, JSON export and run-to-run comparison.

A run report is plain JSON:

    {"run": {...metadata...}, "summary": {...}, "retrieval": [...], "answers": [...]}

``run`` says what was measured: run ID, timestamp, dataset hash, corpus snapshot,
retrieval configuration and embedding model. Two reports are comparable only when their
dataset hash, corpus snapshot, k and embedding model match; ``comparability`` lists any
difference instead of hiding it.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPORT_FORMAT = 2  # bump when the JSON layout changes incompatibly

# Run fields that must match for two runs' numbers to be compared.
COMPARABLE_FIELDS = (
    ("dataset", "sha256"),
    ("corpus", "snapshot_id"),
    ("retrieval", "k"),
    ("retrieval", "embedding_model"),
)


def corpus_snapshot(documents: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Identify the indexed corpus from the API's document list.

    The ID hashes each ready page's URL with the hash of the content that was chunked,
    so re-ingesting a page whose text changed gives a new ID. It identifies what was
    indexed, not which revision of a page was fetched; record that separately if needed.
    """
    ready = sorted(
        (str(d["url"]), str(d.get("content_hash") or ""))
        for d in documents
        if d.get("status") == "ready"
    )
    digest = hashlib.sha256(json.dumps(ready, separators=(",", ":")).encode()).hexdigest()
    return {
        "snapshot_id": digest,
        "ready_documents": len(ready),
        "other_documents": len(documents) - len(ready),
        "content_hashes_known": all(h for _, h in ready),
    }


def run_metadata(
    *,
    label: str,
    dataset: Mapping[str, Any],
    corpus: Mapping[str, Any],
    retrieval: Mapping[str, Any],
    api: str | None = None,
    run_id: str | None = None,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    return {
        "format": REPORT_FORMAT,
        "run_id": run_id or uuid.uuid4().hex,
        "label": label,
        "timestamp": (timestamp or datetime.now(UTC)).isoformat(timespec="seconds"),
        "api": api,
        "dataset": dict(dataset),
        "corpus": dict(corpus),
        "retrieval": dict(retrieval),
    }


def retrieval_config(
    settings: Any, *, modes: Sequence[str], k: int, depth: int, source: str
) -> dict[str, Any]:
    """The settings that shape retrieval. ``source`` says where they were read from:
    the evaluation reads them from its own environment, which must match the API's."""
    return {
        "modes": list(modes),
        "k": k,
        "depth": depth,
        "embedding_model": settings.embedding_model,
        "embedding_dim": settings.embedding_dim,
        "search_candidates": settings.search_candidates,
        "rrf_k": settings.rrf_k,
        "vector_min_similarity": settings.vector_min_similarity,
        "config_source": source,
    }


def to_json(report: Mapping[str, Any]) -> str:
    """Serialise a report. Fails on values JSON cannot represent (NaN, objects) instead of
    writing a file that another tool cannot read back."""
    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=False)


def write_report(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(report) + "\n", encoding="utf-8")


def read_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or "run" not in report or "summary" not in report:
        raise ValueError(f"{path} is not an evaluation report (no 'run' and 'summary')")
    return report


def comparability(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Reasons two runs' numbers should not be compared. Empty when they can be."""
    problems = []
    for section, key in COMPARABLE_FIELDS:
        left = a.get(section, {}).get(key)
        right = b.get(section, {}).get(key)
        if left is None or right is None or left != right:
            problems.append(f"{section}.{key} differs: {left!r} vs {right!r}")
    return problems


def compare_retrieval(
    a: Mapping[str, Any], b: Mapping[str, Any], mode_a: str, mode_b: str
) -> list[dict[str, Any]]:
    """Per-category metric differences, b minus a, for one mode of each run (or two
    modes of the same run). Categories or metrics missing on either side are skipped."""
    left = a["summary"]["retrieval"].get(mode_a, {})
    right = b["summary"]["retrieval"].get(mode_b, {})
    rows = []
    for category in left:
        if category not in right:
            continue
        for metric, va in left[category].items():
            vb = right[category].get(metric)
            if (
                _is_count(metric)
                or not isinstance(va, int | float)
                or not isinstance(vb, int | float)
            ):
                continue
            rows.append(
                {
                    "category": category,
                    "metric": metric,
                    "a": va,
                    "b": vb,
                    "delta": round(vb - va, 4),
                    "n": left[category].get("n"),
                }
            )
    return rows


def _is_count(metric: str) -> bool:
    """Question counts ("n", "n_multi_group") describe the sample; they are not metrics."""
    return metric == "n" or metric.startswith("n_")
