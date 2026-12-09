"""Integration tests against a real Postgres with pgvector.

Skipped unless COGNITO_TEST_DATABASE_URL is set. Point it at a throwaway database:
the tests drop and recreate every table in it.

    docker compose up -d postgres
    COGNITO_TEST_DATABASE_URL=postgresql://cognito:cognito@localhost:5432/cognito python -m pytest
"""

import os

import psycopg
import pytest

from app.config import Settings
from app.ingest.pipeline import IngestService
from app.retrieval.bm25 import BM25Registry
from app.storage.base import Status
from tests.conftest import ARTICLE, article_html

DB_URL = os.environ.get("COGNITO_TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(not DB_URL, reason="COGNITO_TEST_DATABASE_URL not set"),
]
URL = "https://example.com/neo4j"


@pytest.fixture
async def store():
    from app.storage.postgres import PostgresStore

    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, parent_chunks, documents, schema_migrations")
    s = await PostgresStore.connect(DB_URL)
    yield s
    await s.close()


def service(store, embedder):
    settings = Settings(child_max_tokens=30, parent_max_tokens=60)
    return IngestService(store, embedder, BM25Registry(), settings)


async def test_migrations_are_idempotent(store):
    from app.storage.postgres import migrate

    await migrate(DB_URL)
    with psycopg.connect(DB_URL) as conn:
        assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone()[0] == 1


async def test_full_save_flow_and_vector_search(store, embedder):
    svc = service(store, embedder)
    doc = await svc.save("u1", URL, None, article_html(ARTICLE))
    assert doc.status is Status.PENDING and doc.revision == 1
    await svc.drain()

    ready = await store.get("u1", doc.id)
    assert ready.status is Status.READY and ready.chunk_count > 1
    assert ready.title == "Graph databases"

    query = embedder.embed_query("cypher declarative language sql")
    with psycopg.connect(DB_URL) as conn:
        import numpy as np
        from pgvector.psycopg import register_vector

        register_vector(conn)
        rows = conn.execute(
            "SELECT text FROM chunks WHERE user_id = %s ORDER BY embedding <=> %s LIMIT 1",
            ("u1", np.asarray(query, dtype=np.float32)),
        ).fetchall()
        source = conn.execute(
            "SELECT source_html, content FROM documents WHERE id = %s", (doc.id,)
        ).fetchone()
    assert "Cypher" in rows[0][0]
    assert source[0] is None and "Neo4j" in source[1]  # raw HTML dropped, content kept


async def test_resave_bumps_revision_and_replaces_chunks(store, embedder):
    svc = service(store, embedder)
    first = await svc.save("u1", URL, "Mine", article_html(ARTICLE))
    await svc.drain()
    second = await svc.save(
        "u1", URL, None, article_html(["Kuzu is an embedded graph database."] * 3)
    )
    assert second.id == first.id and second.revision == 2
    assert second.title == "Mine"  # kept when the new save has none
    await svc.drain()

    with psycopg.connect(DB_URL) as conn:
        texts = [
            r[0]
            for r in conn.execute("SELECT text FROM chunks WHERE document_id = %s", (first.id,))
        ]
        parents = conn.execute(
            "SELECT count(*) FROM parent_chunks WHERE document_id = %s", (first.id,)
        ).fetchone()[0]
    assert texts and all("Kuzu" in t for t in texts)
    assert parents >= 1


async def test_stale_complete_is_rejected(store, embedder):
    doc = await store.save_source("u1", URL, None, "<p>x</p>")
    claimed, _ = await store.claim(doc.id)
    await store.save_source("u1", URL, None, "<p>y</p>")
    assert not await store.complete(
        doc.id, claimed.revision, title=None, content="c", content_hash="h", parents=[], chunks=[]
    )
    assert not await store.mark_unchanged(doc.id, claimed.revision, None)


async def test_restart_rebuilds_bm25_and_resumes(store, embedder):
    svc = service(store, embedder)
    await svc.save("u1", URL, None, article_html(ARTICLE))
    await svc.drain()
    orphan = await store.save_source("u1", "https://example.com/b", None, article_html(ARTICLE))

    restarted = service(store, embedder)
    assert await restarted.rebuild_bm25() > 0
    assert restarted.bm25.for_user("u1").search("cypher")
    assert await restarted.resume_unfinished() == 1
    await restarted.drain()
    assert (await store.get("u1", orphan.id)).status is Status.READY


async def test_user_isolation_and_bad_ids(store, embedder):
    doc = await store.save_source("u1", URL, None, "<p>x</p>")
    assert await store.get("u2", doc.id) is None
    assert await store.get("u1", "not-a-uuid") is None


async def test_hybrid_search_list_and_delete(store, embedder):
    from app.retrieval.search import SearchService

    svc = service(store, embedder)
    doc = await svc.save("u1", URL, None, article_html(ARTICLE))
    other = await svc.save("u2", URL, None, article_html(ARTICLE))
    await svc.drain()
    search = SearchService(store, embedder, svc.bm25)

    hits = await search.search("u1", "Cypher declarative language")
    assert hits and all(h.document_id == doc.id for h in hits)
    assert "Cypher" in hits[0].text and hits[0].url == URL
    assert [d.id for d in await store.list_documents("u1")] == [doc.id]

    assert await svc.delete("u1", doc.id)
    assert await search.search("u1", "Cypher") == []
    assert await search.search("u2", "Cypher")  # other user's copy untouched
    assert not await svc.delete("u1", other.id)  # can't delete another user's document
