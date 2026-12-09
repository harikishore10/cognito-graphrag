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
