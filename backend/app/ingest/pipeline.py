"""The save flow: store the HTML and answer at once, then process in the background."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass

from app.cache import CorpusVersions
from app.config import Settings
from app.ingest.chunking import ParentChunk, chunk_document
from app.ingest.embedding import Embedder
from app.ingest.extract import ExtractionError, extract
from app.retrieval.bm25 import BM25Registry
from app.storage.base import ChunkRecord, Document, DocumentStore, ParentRecord

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Processed:
    title: str | None
    content: str
    content_hash: str
    parents: list[ParentRecord]
    chunks: list[ChunkRecord]


class IngestService:
    def __init__(
        self,
        store: DocumentStore,
        embedder: Embedder,
        bm25: BM25Registry,
        settings: Settings,
        executor: Executor | None = None,
        versions: CorpusVersions | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.settings = settings
        self.versions = versions or CorpusVersions()
        # One worker: ONNX Runtime already uses every core for a batch, and a second
        # concurrent job would only double peak memory on a small instance.
        self._executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        self._tasks: set[asyncio.Task[None]] = set()

    async def save(self, user_id: str, url: str, title: str | None, html: str) -> Document:
        """Persist the page and queue processing. This is all the request waits for."""
        doc = await self.store.save_source(user_id, url, title, html)
        self.schedule(doc.id)
        return doc

    async def delete(self, user_id: str, document_id: str) -> bool:
        deleted = await self.store.delete(user_id, document_id)
        if deleted:
            self.bm25.for_user(user_id).remove_document(document_id)
            self.versions.bump(user_id)
        return deleted

    def schedule(self, document_id: str) -> None:
        task = asyncio.create_task(self.process(document_id), name=f"ingest:{document_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def process(self, document_id: str) -> None:
        claimed = await self.store.claim(document_id)
        if claimed is None:
            return
        doc, html = claimed
        try:
            loop = asyncio.get_running_loop()
            extracted_title, content, content_hash = await loop.run_in_executor(
                self._executor, _extract, html, doc.url
            )
            title = doc.title or extracted_title
            if content_hash == doc.content_hash:
                # Same content as the version already indexed: skip chunking and embedding.
                await self.store.mark_unchanged(doc.id, doc.revision, title)
                return

            processed = await loop.run_in_executor(
                self._executor, self._chunk_and_embed, title, content, content_hash
            )
            stored = await self.store.complete(
                doc.id,
                doc.revision,
                title=processed.title,
                content=processed.content,
                content_hash=processed.content_hash,
                parents=processed.parents,
                chunks=processed.chunks,
            )
            if stored:
                self.bm25.for_user(doc.user_id).upsert_document(
                    doc.id, [(c.id, c.text) for c in processed.chunks]
                )
                self.versions.bump(doc.user_id)
            else:
                log.info(
                    "document %s was saved again while processing; dropped stale result", doc.id
                )
        except ExtractionError as exc:
            await self.store.fail(doc.id, doc.revision, str(exc))
        except Exception:
            log.exception("processing document %s failed", doc.id)
            await self.store.fail(doc.id, doc.revision, "internal error while processing the page")

    def _chunk_and_embed(self, title: str | None, content: str, content_hash: str) -> Processed:
        s = self.settings
        tree = chunk_document(
            content,
            self.embedder.count_tokens,
            child_max_tokens=s.child_max_tokens,
            parent_max_tokens=s.parent_max_tokens,
            child_overlap_sentences=s.child_overlap_sentences,
        )
        parents, children = _to_records(tree)
        vectors = self.embedder.embed_passages(
            [_embedding_text(title, section, text) for section, text in children]
        )
        chunks = [
            ChunkRecord(
                id=child_id,
                parent_id=parent_id,
                position=child.position,
                text=child.text,
                token_count=child.token_count,
                embedding=vector,
            )
            for (child_id, parent_id, child), vector in zip(
                _child_ids(tree, parents), vectors, strict=True
            )
        ]
        return Processed(title, content, content_hash, parents, chunks)

    async def resume_unfinished(self) -> int:
        """Re-queue documents a previous process left half-done."""
        ids = await self.store.unfinished()
        for document_id in ids:
            self.schedule(document_id)
        return len(ids)

    async def rebuild_bm25(self) -> int:
        grouped: dict[tuple[str, str], list[tuple[str, str]]] = {}
        async for chunk in self.store.iter_chunks():
            grouped.setdefault((chunk.user_id, chunk.document_id), []).append(
                (chunk.chunk_id, chunk.text)
            )
        for (user_id, document_id), chunks in grouped.items():
            self.bm25.for_user(user_id).upsert_document(document_id, chunks)
        return sum(len(c) for c in grouped.values())

    async def drain(self) -> None:
        """Wait for queued jobs; used by tests and on shutdown."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def _extract(html: str, url: str) -> tuple[str | None, str, str]:
    extracted = extract(html, url)
    content_hash = hashlib.sha256(extracted.text.encode()).hexdigest()
    return extracted.title, extracted.text, content_hash


def _to_records(tree: list[ParentChunk]) -> tuple[list[ParentRecord], list[tuple[str | None, str]]]:
    parents = [
        ParentRecord(str(uuid.uuid4()), p.position, p.section, p.text, p.token_count) for p in tree
    ]
    children = [(p.section, c.text) for p in tree for c in p.children]
    return parents, children


def _child_ids(tree: list[ParentChunk], parents: list[ParentRecord]):
    for parent, record in zip(tree, parents, strict=True):
        for child in parent.children:
            yield str(uuid.uuid4()), record.id, child


def _embedding_text(title: str | None, section: str | None, text: str) -> str:
    """Prefix the title and section so a chunk like 'It was released in 2019' stays findable."""
    context = " > ".join(part for part in (title, section) if part)
    return f"{context}\n\n{text}" if context else text
