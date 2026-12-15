"""Evaluation dataset: schema, loading and validation.

A dataset is a JSONL file with one question per line. Two schemas are accepted.

Schema v2 (``category`` field):

    {"id": "m01", "category": "multi_hop", "question": "...", "reference": "...",
     "evidence_groups": [["https://a"], ["https://b", "https://b-mirror"]],
     "acceptable_urls": ["https://c"], ...}

- ``evidence_groups``: every group is needed to answer. Any one URL in a group satisfies
  that group, so a group lists alternative pages that carry the same evidence.
- ``acceptable_urls`` (optional): pages that may be listed alongside the group URLs. A URL
  that is in no group is a supporting page: relevant (grade 1) but it satisfies no group.
- ``required_urls`` (optional): must be a subset of the group URLs.
- ``answerable`` (optional): must agree with the category.
- Any other field (``key_facts``, ``evidence``, ``hop`` ...) is kept in ``extra``.
  ``evidence`` entries, if present, must point at a group URL.

Schema v1 (``kind`` field: single | multi | unanswerable, flat ``relevant_urls``) is
converted on load: a v1 ``multi`` question needs every listed page, so each URL becomes
its own group and the category is ``multi_hop``.

Validation collects every problem in the file and raises one ``DatasetValidationError``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

ANSWERABLE_CATEGORIES = ("single", "identifier", "multi_hop", "synthesis")
UNANSWERABLE_CATEGORIES = ("unanswerable", "off_topic")
CATEGORIES = ANSWERABLE_CATEGORIES + UNANSWERABLE_CATEGORIES

# Number of evidence groups each answerable category needs: (minimum, maximum or None).
GROUP_COUNTS: Mapping[str, tuple[int, int | None]] = MappingProxyType(
    {
        "single": (1, 1),
        "identifier": (1, 1),
        "multi_hop": (2, None),
        "synthesis": (1, None),
    }
)

V1_KINDS = {"single": "single", "multi": "multi_hop", "unanswerable": "unanswerable"}

# Relevance grades used by the ranking metrics.
GRADE_REQUIRED = 2  # the page satisfies one of the question's evidence groups
GRADE_SUPPORTING = 1  # listed as acceptable, but satisfies no group
GRADE_IRRELEVANT = 0

_KNOWN_FIELDS = {
    "id",
    "category",
    "question",
    "reference",
    "answerable",
    "evidence_groups",
    "required_urls",
    "acceptable_urls",
}
_MIN_QUESTION_CHARS = 8


class DatasetValidationError(ValueError):
    """Raised with every problem found in a dataset, one per line of the message."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__(f"{len(self.errors)} dataset error(s):\n" + "\n".join(self.errors))


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    category: str
    question: str
    reference: str | None
    evidence_groups: tuple[tuple[str, ...], ...] = ()
    supporting_urls: tuple[str, ...] = ()  # graded 1: relevant, but satisfy no group
    extra: Mapping[str, Any] = field(default_factory=dict, compare=False)

    @property
    def answerable(self) -> bool:
        return self.category in ANSWERABLE_CATEGORIES

    @property
    def kind(self) -> str:
        """The v1 name of the field, kept for callers that still group by it."""
        return self.category

    @property
    def group_urls(self) -> set[str]:
        return {url for group in self.evidence_groups for url in group}

    @property
    def relevant_urls(self) -> list[str]:
        """Every graded page, required first, in dataset order."""
        urls = [url for group in self.evidence_groups for url in group]
        return list(dict.fromkeys([*urls, *self.supporting_urls]))

    def grades(self) -> dict[str, int]:
        """URL -> relevance grade. Pages not in the map are irrelevant (grade 0)."""
        grades = dict.fromkeys(self.supporting_urls, GRADE_SUPPORTING)
        grades.update(dict.fromkeys(self.group_urls, GRADE_REQUIRED))
        return grades


@dataclass(frozen=True)
class Dataset:
    questions: tuple[EvalQuestion, ...]
    schema: str  # "v1" or "v2"
    sha256: str  # of the file bytes: identifies the exact dataset a run used
    source: str  # file name

    def __len__(self) -> int:
        return len(self.questions)

    def __iter__(self):
        return iter(self.questions)

    def categories(self) -> dict[str, int]:
        counts = Counter(q.category for q in self.questions)
        return {c: counts[c] for c in CATEGORIES if counts[c]}

    def metadata(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "sha256": self.sha256,
            "schema": self.schema,
            "questions": len(self.questions),
            "categories": self.categories(),
        }


def load_dataset(path: Path, corpus_urls: Iterable[str] | None = None) -> Dataset:
    """Load and validate a dataset file.

    With ``corpus_urls``, every evidence URL must also be one of them, which catches
    questions about pages that were never seeded.
    """
    raw = path.read_bytes()
    rows: list[tuple[int, Any]] = []
    errors: list[str] = []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append((n, json.loads(line)))
        except json.JSONDecodeError as e:
            errors.append(f"line {n}: invalid JSON ({e.msg})")
    if errors:
        raise DatasetValidationError(errors)
    questions, schema = parse_rows(rows, corpus_urls)
    return Dataset(
        questions=tuple(questions),
        schema=schema,
        sha256=hashlib.sha256(raw).hexdigest(),
        source=path.name,
    )


def parse_rows(
    rows: Sequence[tuple[int, Any]], corpus_urls: Iterable[str] | None = None
) -> tuple[list[EvalQuestion], str]:
    """Validate parsed rows (line number, object). Returns the questions and the schema."""
    if not rows:
        raise DatasetValidationError(["dataset is empty"])
    errors: list[str] = []
    schemas = {_schema_of(obj) for _, obj in rows}
    if len(schemas) > 1:
        raise DatasetValidationError(["rows mix schema v1 ('kind') and v2 ('category')"])
    schema = schemas.pop()
    corpus = set(corpus_urls) if corpus_urls is not None else None

    questions: list[EvalQuestion] = []
    seen: dict[str, int] = {}
    for n, obj in rows:
        where = f"line {n}"
        if not isinstance(obj, dict):
            errors.append(f"{where}: expected a JSON object")
            continue
        if isinstance(obj.get("id"), str) and obj["id"].strip():
            where = f"line {n} ({obj['id']})"
            if obj["id"] in seen:
                errors.append(f"{where}: duplicate id, first used on line {seen[obj['id']]}")
            else:
                seen[obj["id"]] = n
        before = len(errors)
        obj = _from_v1(obj, where, errors) if schema == "v1" else obj
        question = _parse_v2(obj, where, errors, corpus) if obj is not None else None
        if question is not None and len(errors) == before:
            questions.append(question)
    if errors:
        raise DatasetValidationError(errors)
    return questions, schema


def _schema_of(obj: Any) -> str:
    if isinstance(obj, dict) and "kind" in obj and "category" not in obj:
        return "v1"
    return "v2"


def _from_v1(obj: dict, where: str, errors: list[str]) -> dict | None:
    kind = obj.get("kind")
    if kind not in V1_KINDS:
        errors.append(f"{where}: unknown v1 kind {kind!r}, expected one of {sorted(V1_KINDS)}")
        return None
    urls = obj.get("relevant_urls", [])
    if not isinstance(urls, list):
        errors.append(f"{where}: relevant_urls must be a list")
        return None
    out = {k: v for k, v in obj.items() if k not in ("kind", "relevant_urls")}
    out["category"] = V1_KINDS[kind]
    out["evidence_groups"] = [[u] for u in urls]
    return out


def _parse_v2(
    obj: dict, where: str, errors: list[str], corpus: set[str] | None
) -> EvalQuestion | None:
    start = len(errors)

    qid = obj.get("id")
    if not isinstance(qid, str) or not qid.strip():
        errors.append(f"{where}: 'id' must be a non-empty string")
    elif qid != qid.strip():
        errors.append(f"{where}: 'id' has leading or trailing whitespace")

    category = obj.get("category")
    if category not in CATEGORIES:
        errors.append(f"{where}: unknown category {category!r}, expected one of {CATEGORIES}")
        return None

    text = obj.get("question")
    if not isinstance(text, str) or len(text.strip()) < _MIN_QUESTION_CHARS:
        errors.append(f"{where}: 'question' must be text of at least {_MIN_QUESTION_CHARS} chars")

    answerable = category in ANSWERABLE_CATEGORIES
    if "answerable" in obj and obj["answerable"] is not answerable:
        errors.append(
            f"{where}: 'answerable' is {obj['answerable']!r} but category {category!r} "
            f"is {'answerable' if answerable else 'unanswerable'}"
        )

    reference = obj.get("reference")
    if answerable and (not isinstance(reference, str) or not reference.strip()):
        errors.append(f"{where}: an answerable question needs a non-empty 'reference'")
    if not answerable and reference is not None:
        errors.append(f"{where}: an {category} question must have 'reference': null")

    groups = _parse_groups(obj.get("evidence_groups", []), where, errors)
    if groups is not None:
        if answerable:
            low, high = GROUP_COUNTS[category]
            if len(groups) < low or (high is not None and len(groups) > high):
                want = f"exactly {low}" if low == high else f"at least {low}"
                errors.append(
                    f"{where}: category {category!r} needs {want} evidence group(s), "
                    f"got {len(groups)}"
                )
        elif groups:
            errors.append(f"{where}: an {category} question must have no evidence groups")

    group_urls = {u for g in groups or () for u in g}
    required = _url_list(obj, "required_urls", where, errors)
    acceptable = _url_list(obj, "acceptable_urls", where, errors)
    if required is not None and not set(required) <= group_urls:
        missing = sorted(set(required) - group_urls)
        errors.append(f"{where}: required_urls not in any evidence group: {missing}")
    if required and acceptable and set(required) & set(acceptable):
        both = sorted(set(required) & set(acceptable))
        errors.append(f"{where}: URLs both required and acceptable: {both}")
    if not answerable and (required or acceptable):
        errors.append(f"{where}: an {category} question must list no relevant URLs")
    supporting = [u for u in acceptable or [] if u not in group_urls]

    _check_evidence(obj.get("evidence"), group_urls, where, errors)
    if corpus is not None:
        outside = sorted((group_urls | set(supporting)) - corpus)
        if outside:
            errors.append(f"{where}: URLs not in the corpus: {outside}")

    if len(errors) > start:
        return None
    return EvalQuestion(
        id=qid,
        category=category,
        question=text.strip(),
        reference=reference,
        evidence_groups=tuple(tuple(g) for g in groups or ()),
        supporting_urls=tuple(dict.fromkeys(supporting)),
        extra=MappingProxyType({k: v for k, v in obj.items() if k not in _KNOWN_FIELDS}),
    )


def _parse_groups(value: Any, where: str, errors: list[str]) -> list[list[str]] | None:
    if not isinstance(value, list):
        errors.append(f"{where}: 'evidence_groups' must be a list of lists of URLs")
        return None
    groups: list[list[str]] = []
    owner: dict[str, int] = {}
    ok = True
    for i, group in enumerate(value, start=1):
        if not isinstance(group, list) or not group:
            errors.append(f"{where}: evidence group {i} must be a non-empty list of URLs")
            ok = False
            continue
        if len(set(group)) != len(group):
            errors.append(f"{where}: evidence group {i} repeats a URL")
            ok = False
        for url in group:
            if not _valid_url(url):
                errors.append(f"{where}: evidence group {i} has an invalid URL: {url!r}")
                ok = False
            elif url in owner and owner[url] != i:
                errors.append(f"{where}: {url} is in evidence groups {owner[url]} and {i}")
                ok = False
            else:
                owner[url] = i
        groups.append(group)
    return groups if ok else None


def _url_list(obj: dict, key: str, where: str, errors: list[str]) -> list[str] | None:
    if key not in obj:
        return None
    value = obj[key]
    if not isinstance(value, list):
        errors.append(f"{where}: {key!r} must be a list of URLs")
        return None
    bad = [u for u in value if not _valid_url(u)]
    if bad:
        errors.append(f"{where}: {key!r} has invalid URLs: {bad}")
        return None
    return value


def _check_evidence(value: Any, group_urls: set[str], where: str, errors: list[str]) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        errors.append(f"{where}: 'evidence' must be a list")
        return
    for i, ev in enumerate(value, start=1):
        if not isinstance(ev, dict) or not isinstance(ev.get("url"), str):
            errors.append(f"{where}: evidence {i} needs a 'url'")
        elif ev["url"] not in group_urls:
            errors.append(f"{where}: evidence {i} cites {ev['url']}, which is in no group")
        elif "quote" in ev and (not isinstance(ev["quote"], str) or not ev["quote"].strip()):
            errors.append(f"{where}: evidence {i} has an empty quote")


def _valid_url(url: Any) -> bool:
    if not isinstance(url, str) or not url or url != url.strip() or any(c.isspace() for c in url):
        return False
    parts = urlsplit(url)
    return parts.scheme in ("http", "https") and bool(parts.netloc) and not parts.fragment
