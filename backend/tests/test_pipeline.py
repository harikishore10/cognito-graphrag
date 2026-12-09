import asyncio

import pytest
from app.config import Settings
from app.ingest.extract import ExtractionError, extract
from app.ingest.pipeline import IngestService
from app.retrieval.bm25 import BM25Registry
from app.storage.base import Status
from app.storage.memory import MemoryStore

from tests.conftest import ARTICLE, article_html

pytestmark = pytest.mark.anyio

URL = "https://example.com/neo4j"


def make_service(embedder, store=None, **settings):
    settings = Settings(child_max_tokens=30, parent_max_tokens=60, **settings)
    return IngestService(store or MemoryStore(), embedder, BM25Registry(), settings)


def test_extract_drops_boilerplate_and_keeps_title():
    result = extract(article_html(ARTICLE), URL)
    assert result.title == "Graph databases"
    assert "Cypher" in result.text
    assert "Subscribe" not in result.text and "All rights reserved" not in result.text


def test_extract_rejects_empty_pages():
    with pytest.raises(ExtractionError):
        extract("<html><body><nav>Home</nav></body></html>", URL)


async def test_save_returns_pending_then_becomes_ready(embedder):
    service = make_service(embedder)
    doc = await service.save("u1", URL, None, article_html(ARTICLE))
    assert doc.status is Status.PENDING
    await service.drain()

    ready = await service.store.get("u1", doc.id)
    assert ready.status is Status.READY
    assert ready.title == "Graph databases"
    assert ready.chunk_count == len(service.store.chunks[doc.id]) > 1

    chunks = service.store.chunks[doc.id]
    parent_ids = {p.id for p in service.store.parents[doc.id]}
    assert all(c.parent_id in parent_ids and len(c.embedding) == 384 for c in chunks)
    assert all(c.token_count <= 30 for c in chunks)


async def test_saved_chunks_are_searchable_with_bm25(embedder):
    service = make_service(embedder)
    doc = await service.save("u1", URL, None, article_html(ARTICLE))
    await service.drain()
    [top, *_] = service.bm25.for_user("u1").search("cypher declarative language")
    chunk = next(c for c in service.store.chunks[doc.id] if c.id == top)
    assert "Cypher" in chunk.text
    assert service.bm25.for_user("someone-else").search("cypher") == []


async def test_resaving_same_content_skips_embedding(embedder):
    service = make_service(embedder)
    html = article_html(ARTICLE)
    first = await service.save("u1", URL, None, html)
    await service.drain()
    chunk_ids = [c.id for c in service.store.chunks[first.id]]

    second = await service.save("u1", URL, None, html + "<!-- tracking pixel changed -->")
    await service.drain()

    assert second.id == first.id and second.revision == 2
    assert embedder.passage_calls == 1
    assert [c.id for c in service.store.chunks[first.id]] == chunk_ids
    assert (await service.store.get("u1", first.id)).status is Status.READY


async def test_changed_content_replaces_chunks_in_store_and_bm25(embedder):
    service = make_service(embedder)
    doc = await service.save("u1", URL, None, article_html(ARTICLE))
    await service.drain()
    await service.save("u1", URL, None, article_html(["Kuzu is an embedded graph database."] * 3))
    await service.drain()

    assert embedder.passage_calls == 2
    assert all("Kuzu" in c.text for c in service.store.chunks[doc.id])
    assert service.bm25.for_user("u1").search("cypher") == []
    assert service.bm25.for_user("u1").search("kuzu")


async def test_stale_job_does_not_overwrite_newer_save(embedder):
    store = MemoryStore()
    doc = await store.save_source("u1", URL, None, article_html(ARTICLE))
    claimed_doc, html = await store.claim(doc.id)
    await store.save_source("u1", URL, None, article_html(["Newer text about Kuzu."] * 3))

    ok = await store.complete(
        doc.id,
        claimed_doc.revision,
        title=None,
        content="old",
        content_hash="h",
        parents=[],
        chunks=[],
    )
    assert ok is False
    assert (await store.get("u1", doc.id)).status is Status.PENDING


async def test_unextractable_page_fails_with_reason(embedder):
    service = make_service(embedder)
    doc = await service.save("u1", URL, None, "<html><body></body></html>")
    await service.drain()
    failed = await service.store.get("u1", doc.id)
    assert failed.status is Status.FAILED
    assert "no main content" in failed.error


async def test_embedding_crash_marks_failed_without_leaking_details(embedder):
    def boom(texts):
        raise RuntimeError("onnx exploded at /secret/path")

    embedder.embed_passages = boom
    service = make_service(embedder)
    doc = await service.save("u1", URL, None, article_html(ARTICLE))
    await service.drain()
    failed = await service.store.get("u1", doc.id)
    assert failed.status is Status.FAILED
    assert "secret" not in failed.error


async def test_startup_resumes_unfinished_and_rebuilds_bm25(embedder):
    store = MemoryStore()
    done = make_service(embedder, store)
    await done.save("u1", URL, None, article_html(ARTICLE))
    await done.drain()
    # Simulate a crash: a document saved but never processed.
    orphan = await store.save_source("u1", "https://example.com/other", None, article_html(ARTICLE))

    restarted = make_service(embedder, store)
    assert await restarted.rebuild_bm25() > 0
    assert restarted.bm25.for_user("u1").search("cypher")
    assert await restarted.resume_unfinished() == 1
    await restarted.drain()
    assert (await store.get("u1", orphan.id)).status is Status.READY


async def test_other_users_cannot_read_a_document(embedder):
    service = make_service(embedder)
    doc = await service.save("u1", URL, None, article_html(ARTICLE))
    assert await service.store.get("u2", doc.id) is None
    await asyncio.sleep(0)
    await service.drain()
