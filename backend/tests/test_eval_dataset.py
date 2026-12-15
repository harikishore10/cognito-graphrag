import json

import pytest

from app.evaluation.dataset import (
    CATEGORIES,
    GRADE_REQUIRED,
    GRADE_SUPPORTING,
    DatasetValidationError,
    load_dataset,
)

A = "https://example.org/wiki/A"
B = "https://example.org/wiki/B"
B2 = "https://mirror.example.org/wiki/B"
C = "https://example.org/wiki/C"


def row(**overrides):
    base = {
        "id": "s01",
        "category": "single",
        "question": "What does page A say about apples?",
        "reference": "Apples are red.",
        "evidence_groups": [[A]],
    }
    base.update(overrides)
    return {k: v for k, v in base.items() if v is not ...}


def write(tmp_path, rows, name="d.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def errors_of(tmp_path, rows, **kwargs):
    with pytest.raises(DatasetValidationError) as e:
        load_dataset(write(tmp_path, rows), **kwargs)
    return e.value.errors


def all_categories():
    return [
        row(),
        row(id="i01", category="identifier", question="What is the value of `bm25.k1`?"),
        row(
            id="m01",
            category="multi_hop",
            question="Who chairs the lab at the university B names?",
            evidence_groups=[[A], [B, B2]],
            required_urls=[A],
            acceptable_urls=[B, B2, C],
            evidence=[{"url": A, "quote": "..."}, {"url": B2, "quote": "..."}],
            hop={"type": "bridge"},
        ),
        row(
            id="y01", category="synthesis", question="Compare A and B.", evidence_groups=[[A], [B]]
        ),
        row(
            id="u01",
            category="unanswerable",
            question="How many layers does A have?",
            reference=None,
            evidence_groups=[],
        ),
        row(
            id="o01",
            category="off_topic",
            question="What is the capital of Australia?",
            reference=None,
            evidence_groups=...,
        ),
    ]


# ---- valid datasets


def test_every_category_loads_with_extras_kept(tmp_path):
    ds = load_dataset(write(tmp_path, all_categories()))
    assert ds.schema == "v2" and len(ds) == 6
    assert ds.categories() == dict.fromkeys(CATEGORIES, 1)
    by_id = {q.id: q for q in ds}

    m = by_id["m01"]
    assert m.evidence_groups == ((A,), (B, B2)) and m.answerable
    assert m.supporting_urls == (C,)  # acceptable but in no group
    assert m.grades() == {A: GRADE_REQUIRED, B: GRADE_REQUIRED, B2: GRADE_REQUIRED,
                          C: GRADE_SUPPORTING}  # fmt: skip
    assert m.extra["hop"] == {"type": "bridge"} and "evidence" in m.extra
    assert m.relevant_urls == [A, B, B2, C]

    u, o = by_id["u01"], by_id["o01"]
    assert not u.answerable and not o.answerable
    assert u.evidence_groups == () and o.grades() == {}


def test_metadata_hash_tracks_file_bytes(tmp_path):
    rows = all_categories()
    first = load_dataset(write(tmp_path, rows, "a.jsonl"))
    same = load_dataset(write(tmp_path, rows, "b.jsonl"))
    rows[0]["reference"] = "Apples are green."
    changed = load_dataset(write(tmp_path, rows, "c.jsonl"))
    assert first.sha256 == same.sha256 != changed.sha256
    meta = first.metadata()
    assert meta["schema"] == "v2" and meta["questions"] == 6 and meta["source"] == "a.jsonl"
    assert meta["categories"]["multi_hop"] == 1


def test_v1_rows_are_converted(tmp_path):
    rows = [
        {"id": "q1", "kind": "single", "question": "What is A about?", "reference": "x",
         "relevant_urls": [A]},
        {"id": "q2", "kind": "multi", "question": "How do A and B relate?", "reference": "y",
         "relevant_urls": [A, B]},
        {"id": "q3", "kind": "unanswerable", "question": "Capital of Australia?",
         "reference": None, "relevant_urls": []},
    ]  # fmt: skip
    ds = load_dataset(write(tmp_path, rows))
    assert ds.schema == "v1"
    q1, q2, q3 = ds.questions
    assert q1.category == "single" and q1.evidence_groups == ((A,),)
    # A v1 multi-page question needs every page: one group each.
    assert q2.category == "multi_hop" and q2.evidence_groups == ((A,), (B,))
    assert q3.category == "unanswerable" and q3.kind == "unanswerable"


def test_corpus_check_accepts_seeded_pages(tmp_path):
    ds = load_dataset(write(tmp_path, all_categories()), corpus_urls=[A, B, B2, C])
    assert len(ds) == 6


# ---- invalid datasets: every problem is reported, with its line


def test_duplicate_ids(tmp_path):
    errs = errors_of(tmp_path, [row(), row(question="Another question about A?")])
    assert errs == ["line 2 (s01): duplicate id, first used on line 1"]


def test_unknown_category_and_v1_kind(tmp_path):
    assert "unknown category 'trivia'" in errors_of(tmp_path, [row(category="trivia")])[0]
    v1 = {"id": "q", "kind": "weird", "question": "Some question?", "reference": "r",
          "relevant_urls": []}  # fmt: skip
    assert "unknown v1 kind 'weird'" in errors_of(tmp_path, [v1])[0]


def test_mixed_schemas_are_rejected(tmp_path):
    v1 = {"id": "q", "kind": "single", "question": "Some question?", "reference": "r",
          "relevant_urls": [A]}  # fmt: skip
    assert "mix schema" in errors_of(tmp_path, [row(), v1])[0]


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"id": ""}, "'id' must be a non-empty string"),
        ({"id": 7}, "'id' must be a non-empty string"),
        ({"id": " s01"}, "leading or trailing whitespace"),
        ({"question": "  "}, "'question' must be text"),
        ({"question": "Why?"}, "'question' must be text"),
        ({"question": ...}, "'question' must be text"),
        ({"reference": None}, "needs a non-empty 'reference'"),
        ({"reference": " "}, "needs a non-empty 'reference'"),
        ({"answerable": False}, "'answerable' is False"),
    ],
)
def test_invalid_fields(tmp_path, overrides, message):
    errs = errors_of(tmp_path, [row(**overrides)])
    assert any(message in e for e in errs), errs


@pytest.mark.parametrize(
    "url",
    ["ftp://example.org/x", "example.org/x", "https://", "https://e.org/a b",
     "https://e.org/x#section", " https://e.org/x", 42, ""],
)  # fmt: skip
def test_invalid_urls(tmp_path, url):
    errs = errors_of(tmp_path, [row(evidence_groups=[[url]])])
    assert any("invalid URL" in e for e in errs), errs


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"evidence_groups": []}, "needs exactly 1 evidence group(s), got 0"),
        ({"evidence_groups": [[A], [B]]}, "needs exactly 1 evidence group(s), got 2"),
        ({"category": "multi_hop", "evidence_groups": [[A, B]]}, "needs at least 2"),
        ({"category": "synthesis", "evidence_groups": []}, "needs at least 1"),
        ({"evidence_groups": [[]]}, "group 1 must be a non-empty list"),
        ({"evidence_groups": [A]}, "group 1 must be a non-empty list"),
        ({"evidence_groups": "x"}, "must be a list of lists"),
        ({"evidence_groups": [[A, A]]}, "repeats a URL"),
        (
            {"category": "multi_hop", "evidence_groups": [[A, B], [B, C]]},
            f"{B} is in evidence groups 1 and 2",
        ),
        ({"required_urls": [B]}, "required_urls not in any evidence group"),
        ({"required_urls": [A], "acceptable_urls": [A]}, "both required and acceptable"),
        ({"acceptable_urls": "x"}, "'acceptable_urls' must be a list"),
        ({"acceptable_urls": ["nope"]}, "'acceptable_urls' has invalid URLs"),
        ({"evidence": [{"url": B, "quote": "q"}]}, f"cites {B}, which is in no group"),
        ({"evidence": [{"quote": "q"}]}, "evidence 1 needs a 'url'"),
        ({"evidence": [{"url": A, "quote": " "}]}, "empty quote"),
        ({"evidence": "x"}, "'evidence' must be a list"),
    ],
)
def test_evidence_group_consistency(tmp_path, overrides, message):
    errs = errors_of(tmp_path, [row(**overrides)])
    assert any(message in e for e in errs), errs


@pytest.mark.parametrize("category", ["unanswerable", "off_topic"])
def test_unanswerable_questions_carry_no_answer_or_evidence(tmp_path, category):
    base = {"category": category, "reference": None, "evidence_groups": []}
    assert any(
        "must have 'reference': null" in e
        for e in errors_of(tmp_path, [row(**{**base, "reference": "Canberra"})])
    )
    assert any(
        "must have no evidence groups" in e
        for e in errors_of(tmp_path, [row(**{**base, "evidence_groups": [[A]]})])
    )
    assert any(
        "must list no relevant URLs" in e
        for e in errors_of(tmp_path, [row(**{**base, "acceptable_urls": [A]})])
    )
    assert any(
        "'answerable' is True" in e
        for e in errors_of(tmp_path, [row(**{**base, "answerable": True})])
    )


def test_urls_outside_the_corpus(tmp_path):
    errs = errors_of(tmp_path, all_categories(), corpus_urls=[A, B, B2])
    assert errs == [f"line 3 (m01): URLs not in the corpus: ['{C}']"]


def test_all_errors_reported_at_once(tmp_path):
    rows = [row(), row(id="s02", category="nope"), row(id="s03", reference=None), row()]
    errs = errors_of(tmp_path, rows)
    assert len(errs) == 3
    assert [e.split(":")[0] for e in errs] == ["line 2 (s02)", "line 3 (s03)", "line 4 (s01)"]


def test_malformed_files(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "s01"\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="line 1: invalid JSON"):
        load_dataset(path)
    path.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="dataset is empty"):
        load_dataset(path)
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="expected a JSON object"):
        load_dataset(path)
