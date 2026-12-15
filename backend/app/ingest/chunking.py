"""Parent-child chunking.

Small child chunks are embedded and ranked, so a match points at a specific passage.
Each child belongs to a larger parent, and the parent is what goes to the LLM, so the
answer sees the surrounding context. Parents never cross a heading.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

TokenCounter = Callable[[str], int]

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
# Split after . ! or ? followed by whitespace and an uppercase letter, digit or quote.
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])")
# A list item or table row: kept on its own line rather than split into sentences.
_LINE_ITEM = re.compile(r"\s*([-*+|]|\d+[.)])\s")


class _Unit(str):
    """A sentence, list item or table row, or a piece of one that was cut on whitespace.

    `line_item` is decided once per source block in _block_units: True for every unit of
    a list or table block, False for every unit of prose. Any subset of a paragraph (a
    parent, or a child inside it) is then joined the same way, even when a prose sentence
    happens to start like "3) " or a piece of a split row is a lone "|".

    `gap` is set only on a piece after the first of a split unit: the whitespace that came
    before it, so consecutive pieces rejoin to the exact original text. None otherwise.
    """

    gap: str | None
    line_item: bool

    def __new__(cls, text: str, line_item: bool, gap: str | None = None) -> _Unit:
        unit = super().__new__(cls, text)
        unit.line_item = line_item
        unit.gap = gap
        return unit


@dataclass
class ChildChunk:
    position: int  # order within the document
    text: str
    token_count: int


@dataclass
class ParentChunk:
    position: int
    section: str | None  # nearest heading above, if any
    text: str
    token_count: int
    children: list[ChildChunk] = field(default_factory=list)


def chunk_document(
    text: str,
    count_tokens: TokenCounter,
    *,
    child_max_tokens: int = 128,
    parent_max_tokens: int = 384,
    child_overlap_sentences: int = 1,
) -> list[ParentChunk]:
    if not 0 < child_max_tokens <= parent_max_tokens:
        raise ValueError("need 0 < child_max_tokens <= parent_max_tokens")

    parents: list[ParentChunk] = []
    child_position = 0
    for section, sentences in _sections(text):
        for group in _pack(sentences, count_tokens, parent_max_tokens):
            parent_text = _join(group)
            parent = ParentChunk(
                position=len(parents),
                section=section,
                text=parent_text,
                token_count=count_tokens(parent_text),
            )
            for child_sentences in _pack(
                group, count_tokens, child_max_tokens, overlap=child_overlap_sentences
            ):
                child_text = _join(child_sentences)
                parent.children.append(
                    ChildChunk(child_position, child_text, count_tokens(child_text))
                )
                child_position += 1
            parents.append(parent)
    return parents


def _sections(text: str) -> Iterator[tuple[str | None, list[str]]]:
    """Yield (heading, units) per section. A unit is a sentence; a paragraph break is ''."""
    section: str | None = None
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        heading = _HEADING.match(block) if "\n" not in block else None
        if heading:
            if any(units):
                yield section, _trim(units)
            section, units = heading.group(2), []
            continue
        if units:
            units.append("")  # paragraph boundary
        units.extend(_block_units(block))
    if any(units):
        yield section, _trim(units)


def _block_units(block: str) -> list[str]:
    lines = block.splitlines()
    # Lists and tables: one line per unit, splitting sentences would mangle them.
    if all(_LINE_ITEM.match(line) for line in lines):
        return [_Unit(line.strip(), line_item=True) for line in lines if line.strip()]
    flat = " ".join(line.strip() for line in lines)
    return [_Unit(s.strip(), line_item=False) for s in _SENTENCE_END.split(flat) if s.strip()]


def _trim(units: list[str]) -> list[str]:
    while units and units[-1] == "":
        units.pop()
    while units and units[0] == "":
        units.pop(0)
    return units


def _pack(
    units: list[str], count_tokens: TokenCounter, max_tokens: int, overlap: int = 0
) -> Iterator[list[str]]:
    """Greedily group units up to max_tokens; paragraph breaks are kept inside a group.

    A unit longer than max_tokens is split on words. With overlap, each group starts with
    the last `overlap` sentences of the previous group.
    """
    units = [piece for u in units for piece in _split_oversized(u, count_tokens, max_tokens)]
    current: list[str] = []
    for unit in units:
        if unit == "":
            if current:
                current.append(unit)
            continue
        candidate = current + [unit]
        if current and count_tokens(_join(candidate)) > max_tokens:
            yield _trim(list(current))
            current = _tail(current, overlap) + [unit]
            # Drop the carried sentences again if they push the group over the limit.
            while len(current) > 1 and count_tokens(_join(current)) > max_tokens:
                current.pop(0)
            current = _trim(current)
        else:
            current = candidate
    if any(current):
        yield _trim(current)


def _tail(units: list[str], sentences: int) -> list[str]:
    """The last `sentences` sentences, keeping paragraph breaks so the text stays verbatim."""
    tail: list[str] = []
    count = 0
    for unit in reversed(units):
        if count == sentences:
            break
        tail.append(unit)
        if unit:
            count += 1
    return _trim(tail[::-1]) + ([""] if units and units[-1] == "" and count else [])


def _split_oversized(unit: str, count_tokens: TokenCounter, max_tokens: int) -> list[str]:
    """Cut a unit over max_tokens into pieces on whitespace.

    Each piece is an exact slice of the unit, and remembers the whitespace before it, so
    _join restores the original text (repeated spaces, tabs) wherever pieces meet again.
    """
    if unit == "" or count_tokens(unit) <= max_tokens:
        return [unit]
    spans: list[tuple[int, int]] = []  # (start, end) of each piece in the unit
    for word in re.finditer(r"\S+", unit):
        if spans and count_tokens(unit[spans[-1][0] : word.end()]) > max_tokens:
            spans.append(word.span())
        elif spans:
            spans[-1] = (spans[-1][0], word.end())
        else:
            spans.append(word.span())
    # A unit that is itself a piece (split again at the child level) passes on its gap.
    first_gap = unit.gap if isinstance(unit, _Unit) else None
    line_item = _is_line_item(unit)
    return [
        _Unit(unit[start:end], line_item, first_gap if i == 0 else unit[spans[i - 1][1] : start])
        for i, (start, end) in enumerate(spans)
    ]


def _is_line_item(unit: str) -> bool:
    # Never re-detected from the text: only _block_units knows what block a unit came from.
    return isinstance(unit, _Unit) and unit.line_item


def _join(units: list[str]) -> str:
    """Join sentences with spaces and paragraphs with blank lines."""
    paragraphs, current = [], []
    for unit in units:
        if unit == "":
            if current:
                paragraphs.append(current)
            current = []
        else:
            current.append(unit)
    if current:
        paragraphs.append(current)
    return "\n\n".join(_join_paragraph(p) for p in paragraphs)


def _join_paragraph(units: list[str]) -> str:
    # List items and table rows keep their own lines; a piece of a split unit rejoins
    # its predecessor with the whitespace that originally separated them.
    separator = "\n" if all(_is_line_item(u) for u in units) else " "
    parts: list[str] = []
    for i, unit in enumerate(units):
        if i:
            gap = unit.gap if isinstance(unit, _Unit) else None
            parts.append(separator if gap is None else gap)
        parts.append(unit)
    return "".join(parts)
