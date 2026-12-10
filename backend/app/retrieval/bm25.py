"""In-memory Okapi BM25 over child chunks, one index per user.

Postgres full-text ranking (ts_rank) is not BM25: it has no IDF and no length
normalisation of the same kind. At personal-knowledge scale (thousands of chunks per
user) a dictionary of postings is small, so the index lives in process memory and is
rebuilt from the database at startup. The database stays the source of truth.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable

_TOKEN = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i in is it its of on or "
    "she that the their them they this to was were will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)  # term -> chunk -> tf
        self._lengths: dict[str, int] = {}  # chunk -> token count
        self._doc_chunks: dict[str, list[str]] = {}  # document -> its chunk ids
        self._chunk_terms: dict[str, list[str]] = {}  # chunk -> distinct terms, for removal
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._lengths)

    def upsert_document(self, document_id: str, chunks: Iterable[tuple[str, str]]) -> None:
        """Index (chunk_id, text) pairs for a document, replacing any earlier version."""
        self.remove_document(document_id)
        ids = []
        for chunk_id, text in chunks:
            tokens = tokenize(text)
            counts = Counter(tokens)
            for term, tf in counts.items():
                self._postings[term][chunk_id] = tf
            self._chunk_terms[chunk_id] = list(counts)
            self._lengths[chunk_id] = len(tokens)
            self._total_length += len(tokens)
            ids.append(chunk_id)
        self._doc_chunks[document_id] = ids

    def remove_document(self, document_id: str) -> None:
        for chunk_id in self._doc_chunks.pop(document_id, []):
            for term in self._chunk_terms.pop(chunk_id, []):
                postings = self._postings[term]
                postings.pop(chunk_id, None)
                if not postings:
                    del self._postings[term]
            self._total_length -= self._lengths.pop(chunk_id, 0)

    def search(self, query: str, limit: int = 20) -> list[str]:
        """Chunk ids ranked by BM25 score, best first. Ties break on chunk id."""
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))
        return [chunk_id for chunk_id, _ in ranked[:limit]]

    def scores(self, query: str) -> dict[str, float]:
        """BM25 score of every chunk that shares at least one term with the query."""
        n = len(self._lengths)
        if n == 0:
            return {}
        avg_length = self._total_length / n or 1.0
        scores: dict[str, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for chunk_id, tf in postings.items():
                norm = self.k1 * (1 - self.b + self.b * self._lengths[chunk_id] / avg_length)
                scores[chunk_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return dict(scores)


class BM25Registry:
    """One BM25Index per user, so searches never cross users."""

    def __init__(self) -> None:
        self._indexes: dict[str, BM25Index] = defaultdict(BM25Index)

    def for_user(self, user_id: str) -> BM25Index:
        return self._indexes[user_id]
