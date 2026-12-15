"""Storage interface for documents and their chunks.

Postgres + pgvector in deployment, an in-memory store for tests and local runs.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol


class Status(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True)
class Document:
    id: str
    user_id: str
    url: str
    title: str | None
    status: Status
    error: str | None
    content_hash: str | None  # hash of the content currently chunked, None if never ready
    revision: int  # bumped on every save, so a stale background job cannot overwrite a newer one
    chunk_count: int
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ParentRecord:
    id: str
    position: int
    section: str | None
    text: str
    token_count: int


@dataclass(frozen=True)
class ChunkRecord:
    id: str
    parent_id: str
    position: int
    text: str
    token_count: int
    embedding: Sequence[float]


@dataclass(frozen=True)
class IndexedChunk:
    user_id: str
    document_id: str
    chunk_id: str
    text: str


@dataclass(frozen=True)
class ChunkHit:
    """A child chunk with the parent and document it belongs to, for search results."""

    chunk_id: str
    document_id: str
    parent_id: str
    text: str
    parent_text: str
    section: str | None
    url: str
    title: str | None


class DocumentStore(Protocol):
    async def save_source(self, user_id: str, url: str, title: str | None, html: str) -> Document:
        """Create the document, or reset an existing one with the same URL, as pending."""
        ...

    async def get(self, user_id: str, document_id: str) -> Document | None: ...

    async def claim(self, document_id: str) -> tuple[Document, str] | None:
        """Mark a pending document as processing; return it with its HTML."""
        ...

    async def complete(
        self,
        document_id: str,
        revision: int,
        *,
        title: str | None,
        content: str,
        content_hash: str,
        parents: Sequence[ParentRecord],
        chunks: Sequence[ChunkRecord],
    ) -> bool:
        """Replace the document's chunks and mark it ready.

        Returns False, changing nothing, if the document was saved again since `revision`.
        """
        ...

    async def mark_unchanged(self, document_id: str, revision: int, title: str | None) -> bool:
        """Mark ready without touching chunks, because the content has not changed."""
        ...

    async def fail(self, document_id: str, revision: int, error: str) -> None: ...

    async def unfinished(self) -> list[str]:
        """Ids of documents left pending or processing, e.g. by a crash."""
        ...

    async def list_documents(self, user_id: str) -> list[Document]:
        """The user's documents, newest first."""
        ...

    async def delete(self, user_id: str, document_id: str) -> bool:
        """Delete a document and its chunks. False if the user has no such document."""
        ...

    async def vector_search(
        self, user_id: str, embedding: Sequence[float], limit: int
    ) -> list[tuple[str, float]]:
        """(chunk id, cosine similarity) for the user's nearest chunks, nearest first."""
        ...

    async def fetch_chunks(self, user_id: str, chunk_ids: Sequence[str]) -> dict[str, ChunkHit]:
        """The user's chunks among chunk_ids, with parent and document. Unknown ids are skipped."""
        ...

    def iter_chunks(self) -> AsyncIterator[IndexedChunk]:
        """Every stored chunk, for rebuilding the BM25 indexes at startup."""
        ...

    async def close(self) -> None: ...
