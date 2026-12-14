import random

import pytest

from app.ingest.chunking import chunk_document


def words(text):
    return len(text.split())


def sentence(i, n=10):
    return f"Start{i} " + " ".join([f"w{i}"] * (n - 2)) + f" end{i}."


def test_sections_split_parents_and_are_recorded():
    text = "# Intro\n\nFirst para here.\n\n## Details\n\nSecond para here."
    parents = chunk_document(text, words, child_max_tokens=50, parent_max_tokens=100)
    assert [(p.section, p.text) for p in parents] == [
        ("Intro", "First para here."),
        ("Details", "Second para here."),
    ]


def test_children_respect_limit_and_overlap_by_one_sentence():
    text = " ".join(sentence(i) for i in range(6))  # 6 sentences x 10 words
    parents = chunk_document(text, words, child_max_tokens=25, parent_max_tokens=200)
    children = [c.text for p in parents for c in p.children]
    assert all(words(c) <= 25 for c in children)
    # Each child after the first starts with the last sentence of the one before.
    for prev, cur in zip(children, children[1:], strict=False):
        assert cur.startswith(prev.split(". ")[-1].rstrip("."))
    assert "end5." in children[-1]


def test_parents_respect_limit_and_cover_all_text():
    text = "\n\n".join(sentence(i, 20) for i in range(10))
    parents = chunk_document(text, words, child_max_tokens=30, parent_max_tokens=60)
    assert all(p.token_count <= 60 for p in parents)
    joined = " ".join(p.text for p in parents)
    assert all(f"end{i}." in joined for i in range(10))


def test_positions_are_document_wide():
    text = "\n\n".join(sentence(i, 20) for i in range(6))
    parents = chunk_document(text, words, child_max_tokens=20, parent_max_tokens=40)
    assert [p.position for p in parents] == list(range(len(parents)))
    positions = [c.position for p in parents for c in p.children]
    assert positions == list(range(len(positions)))


def test_oversized_sentence_is_split_on_words():
    text = " ".join(f"x{i}" for i in range(100)) + "."
    parents = chunk_document(text, words, child_max_tokens=30, parent_max_tokens=40)
    assert all(c.token_count <= 30 for p in parents for c in p.children)
    assert sum(p.token_count for p in parents) == 100


def test_list_items_stay_on_their_own_lines():
    text = "Shopping:\n\n- eggs\n- milk\n- bread"
    [parent] = chunk_document(text, words, child_max_tokens=20, parent_max_tokens=50)
    assert parent.text == "Shopping:\n\n- eggs\n- milk\n- bread"


def test_heading_only_and_empty_input_give_no_chunks():
    assert chunk_document("", words) == []
    assert chunk_document("# Lonely heading", words) == []


def test_invalid_sizes_rejected():
    with pytest.raises(ValueError):
        chunk_document("text", words, child_max_tokens=100, parent_max_tokens=50)


def test_split_sentence_keeps_repeated_spaces_and_tabs():
    # Over the child limit, within the parent limit: only the children are split.
    text = "Alpha  beta " + " ".join(f"w{i}" for i in range(8)) + "  gamma\tdelta \t end."
    [parent] = chunk_document(text, words, child_max_tokens=8, parent_max_tokens=20)
    assert parent.text == text
    assert len(parent.children) > 1
    for child in parent.children:
        assert child.text in parent.text
        assert child.text == child.text.strip()
    assert parent.children[0].text.startswith("Alpha  beta ")
    assert parent.children[-1].text.endswith("gamma\tdelta \t end.")


def test_unit_split_across_parents_keeps_its_whitespace():
    # Over the parent limit: the parents themselves are pieces of one sentence.
    text = "".join(f"x{i}" + ("\t" if i % 3 == 0 else "  ") for i in range(100)).rstrip() + "."
    parents = chunk_document(text, words, child_max_tokens=8, parent_max_tokens=20)
    assert len(parents) > 1
    for parent in parents:
        assert parent.text in text
        assert all(c.text in parent.text for c in parent.children)
    assert sum(p.token_count for p in parents) == 100


def test_split_table_row_keeps_rows_on_their_own_lines():
    rows = [
        "| a | b |",
        "| " + " |  ".join(f"c{i}" for i in range(5)) + " |",
        "|\tx |\ty |",
    ]
    text = "\n".join(rows)
    [parent] = chunk_document(text, words, child_max_tokens=10, parent_max_tokens=60)
    assert parent.text == text
    assert len(parent.children) > 1
    # The row's last piece, a lone "|", must still join the next row with a newline.
    assert all(c.text in parent.text for c in parent.children)


@pytest.mark.parametrize("overlap", [0, 1, 2])
@pytest.mark.parametrize("child_max", [3, 5, 8])
def test_children_stay_verbatim_with_irregular_whitespace(overlap, child_max):
    text = "\n\n".join(
        [
            "# Notes",
            "First  sentence\there has  odd   spacing. Second one\t\tis short.",
            "- item  one has several  words in it\n- item\ttwo",
            "| k |  v |\n| " + " |\t".join(f"cell{i}" for i in range(12)) + " |",
            "Tail\u00a0text with a non-breaking  space and more words to split up.",
        ]
    )
    parents = chunk_document(
        text,
        words,
        child_max_tokens=child_max,
        parent_max_tokens=child_max * 4,
        child_overlap_sentences=overlap,
    )
    for parent in parents:
        for child in parent.children:
            assert child.text in parent.text, (child.text, parent.text)
        # Whitespace inside a line comes from the source, never invented or collapsed.
        for line in parent.text.split("\n"):
            assert line in text, (line, text)


def test_inline_numbered_sentences_are_prose():
    # "3) Do this." starts like a list item, but it is a sentence in a prose paragraph.
    text = "Plain text. 3) Do this. 4) Then that."
    [parent] = chunk_document(text, words, child_max_tokens=6, parent_max_tokens=20)
    assert parent.text == text
    assert [c.text for c in parent.children] == [
        "Plain text. 3) Do this.",
        "3) Do this. 4) Then that.",
    ]


def test_numbered_sentences_split_across_parents_join_as_prose():
    # The second parent holds only numbered sentences; it is still a run of prose.
    text = "Plain intro sentence here. 1) Alpha beta gamma. 2) Delta epsilon zeta. 3) Eta theta."
    parents = chunk_document(text, words, child_max_tokens=4, parent_max_tokens=8)
    assert [p.text for p in parents] == [
        "Plain intro sentence here. 1) Alpha beta gamma.",
        "2) Delta epsilon zeta. 3) Eta theta.",
    ]
    for parent in parents:
        assert parent.text in text
        assert all(c.text in parent.text for c in parent.children)


def test_numbered_sentence_split_across_children_joins_as_prose():
    # "3) ..." is cut into pieces at the child level; its last piece shares a child with
    # "4) ...", and no prose sentence fits in that child. Both must join with a space, as
    # they do in the parent.
    long_step = "3) " + " ".join(f"t{i}" for i in range(12)) + "."
    long_tail = "Plain " + " ".join(f"u{i}" for i in range(9)) + "."
    text = f"Plain t21. Plain t1 t7. {long_step} 4) t35 t3. {long_tail}"
    [parent] = chunk_document(
        text, words, child_max_tokens=10, parent_max_tokens=45, child_overlap_sentences=0
    )
    assert parent.text == text
    assert "t9 t10 t11. 4) t35 t3." in [c.text for c in parent.children]
    assert all(c.text in parent.text for c in parent.children)


@pytest.mark.parametrize("seed", range(5))
def test_mixed_prose_and_numbered_sentences_stay_verbatim(seed):
    rng = random.Random(seed)
    for _ in range(200):
        text = " ".join(
            (f"{i + 1}) " if rng.random() < 0.6 else "Plain ")
            + " ".join(f"t{rng.randint(0, 50)}" for _ in range(rng.randint(1, 12)))
            + "."
            for i in range(rng.randint(2, 8))
        )
        child_max = rng.randint(2, 12)
        parents = chunk_document(
            text,
            words,
            child_max_tokens=child_max,
            parent_max_tokens=child_max + rng.randint(5, 40),
            child_overlap_sentences=rng.randint(0, 2),
        )
        for parent in parents:
            assert parent.text in text, (parent.text, text)
            for child in parent.children:
                assert child.text in parent.text, (child.text, parent.text)


def test_every_child_is_verbatim_inside_its_parent():
    paras = ["\n\n".join(" ".join(sentence(j) for j in range(i, i + 3)) for i in range(0, 12, 3))]
    for overlap in (0, 1, 2):
        parents = chunk_document(
            paras[0],
            words,
            child_max_tokens=25,
            parent_max_tokens=70,
            child_overlap_sentences=overlap,
        )
        for p in parents:
            assert all(c.text in p.text for c in p.children), (overlap, p.text)
