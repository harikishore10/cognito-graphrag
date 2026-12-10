"""In-memory DocumentStore for tests and running without a database."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime

from app.storage.base import (
    ChunkRecord,
    Document,
    IndexedChunk,
    ParentRecord,
    Status,
)


class MemoryStore:
    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}
        self._html: dict[str, str] = {}
        self.content: dict[str, str] = {}
        self.parents: dict[str, list[ParentRecord]] = {}
        self.chunks: dict[str, list[ChunkRecord]] = {}
        self._lock = asyncio.Lock()

    async def save_source(self, user_id: str, url: str, title: str | None, html: str) -> Document:
        async with self._lock:
            now = datetime.now(UTC)
            existing = next(
                (d for d in self._docs.values() if d.user_id == user_id and d.url == url), None
            )
            if existing:
                doc = replace(
                    existing,
                    title=title or existing.title,
                    status=Status.PENDING,
                    error=None,
                    revision=existing.revision + 1,
                    updated_at=now,
                )
            else:
                doc = Document(
                    id=str(uuid.uuid4()),
                    user_id=user_id,
                    url=url,
                    title=title,
                    status=Status.PENDING,
                    error=None,
                    content_hash=None,
                    revision=1,
                    chunk_count=0,
                    created_at=now,
                    updated_at=now,
                )
            self._docs[doc.id] = doc
            self._html[doc.id] = html
            return doc

    async def get(self, user_id: str, document_id: str) -> Document | None:
        doc = self._docs.get(document_id)
        return doc if doc and doc.user_id == user_id else None

    async def claim(self, document_id: str) -> tuple[Document, str] | None:
        async with self._lock:
            doc = self._docs.get(document_id)
            html = self._html.get(document_id)
            if not doc or html is None or doc.status not in (Status.PENDING, Status.PROCESSING):
                return None
            doc = self._touch(doc, status=Status.PROCESSING)
            return doc, html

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
        async with self._lock:
            doc = self._docs.get(document_id)
            if not doc or doc.revision != revision:
                return False
            self.content[document_id] = content
            self.parents[document_id] = list(parents)
            self.chunks[document_id] = list(chunks)
            self._html.pop(document_id, None)
            self._touch(
                doc,
                title=title or doc.title,
                status=Status.READY,
                content_hash=content_hash,
                chunk_count=len(chunks),
            )
            return True

    async def mark_unchanged(self, document_id: str, revision: int, title: str | None) -> bool:
        async with self._lock:
            doc = self._docs.get(document_id)
            if not doc or doc.revision != revision:
                return False
            self._html.pop(document_id, None)
            self._touch(doc, title=title or doc.title, status=Status.READY)
            return True

    async def fail(self, document_id: str, revision: int, error: str) -> None:
        async with self._lock:
            doc = self._docs.get(document_id)
            if doc and doc.revision == revision:
                self._html.pop(document_id, None)
                self._touch(doc, status=Status.FAILED, error=error)

    async def unfinished(self) -> list[str]:
        return [
            d.id
            for d in self._docs.values()
            if d.status in (Status.PENDING, Status.PROCESSING) and d.id in self._html
        ]

    async def iter_chunks(self) -> AsyncIterator[IndexedChunk]:
        for document_id, chunks in list(self.chunks.items()):
            user_id = self._docs[document_id].user_id
            for chunk in chunks:
                yield IndexedChunk(user_id, document_id, chunk.id, chunk.text)

    async def close(self) -> None:
        pass

    def _touch(self, doc: Document, **changes: object) -> Document:
        doc = replace(doc, updated_at=datetime.now(UTC), **changes)
        self._docs[doc.id] = doc
        return doc
