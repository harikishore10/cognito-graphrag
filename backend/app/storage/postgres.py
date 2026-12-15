"""DocumentStore on PostgreSQL with pgvector (Amazon RDS in deployment, Docker locally)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from importlib import resources

import numpy as np
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.storage.base import (
    ChunkHit,
    ChunkRecord,
    Document,
    IndexedChunk,
    ParentRecord,
    Status,
)

_DOC_COLUMNS = """
    d.id::text AS id, d.user_id, d.url, d.title, d.status, d.error, d.content_hash,
    d.revision, d.created_at, d.updated_at,
    (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count
"""


class PostgresStore:
    def __init__(self, pool: AsyncConnectionPool, iterative_scan: bool = False) -> None:
        self._pool = pool
        # pgvector >= 0.8 can keep scanning the HNSW graph until enough rows pass the
        # user_id filter. Older versions filter after the scan and may return too few.
        self._iterative_scan = iterative_scan

    @classmethod
    async def connect(cls, url: str, max_size: int = 5) -> PostgresStore:
        await migrate(url)
        pool = AsyncConnectionPool(
            url,
            min_size=1,
            max_size=max_size,
            open=False,
            kwargs={"row_factory": dict_row},
            configure=register_vector_async,
        )
        await pool.open(wait=True)
        async with pool.connection() as conn:
            row = await (
                await conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).fetchone()
        return cls(pool, iterative_scan=_version(row["extversion"]) >= (0, 8))

    async def save_source(self, user_id: str, url: str, title: str | None, html: str) -> Document:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    """
                    INSERT INTO documents AS d (id, user_id, url, title, status, source_html)
                    VALUES (%s, %s, %s, %s, 'pending', %s)
                    ON CONFLICT (user_id, url) DO UPDATE SET
                        title = COALESCE(EXCLUDED.title, d.title),
                        status = 'pending',
                        error = NULL,
                        source_html = EXCLUDED.source_html,
                        revision = d.revision + 1,
                        updated_at = now()
                    RETURNING d.id
                    """,
                    (uuid.uuid4(), user_id, url, title, html),
                )
            ).fetchone()
            return await self._fetch(conn, str(row["id"]))

    async def get(self, user_id: str, document_id: str) -> Document | None:
        if not _is_uuid(document_id):
            return None
        async with self._pool.connection() as conn:
            doc = await self._fetch(conn, document_id)
            return doc if doc and doc.user_id == user_id else None

    async def claim(self, document_id: str) -> tuple[Document, str] | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    """
                    UPDATE documents SET status = 'processing', updated_at = now()
                    WHERE id = %s AND status IN ('pending', 'processing')
                      AND source_html IS NOT NULL
                    RETURNING source_html
                    """,
                    (document_id,),
                )
            ).fetchone()
            if row is None:
                return None
            return await self._fetch(conn, document_id), row["source_html"]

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
        async with self._pool.connection() as conn, conn.transaction():
            # FOR UPDATE: a concurrent save waits for this transaction, then bumps revision.
            row = await (
                await conn.execute(
                    "SELECT user_id, revision FROM documents WHERE id = %s FOR UPDATE",
                    (document_id,),
                )
            ).fetchone()
            if row is None or row["revision"] != revision:
                return False

            await conn.execute("DELETE FROM parent_chunks WHERE document_id = %s", (document_id,))
            async with conn.cursor() as cur:
                await cur.executemany(
                    """
                    INSERT INTO parent_chunks
                        (id, document_id, position, section, text, token_count)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (p.id, document_id, p.position, p.section, p.text, p.token_count)
                        for p in parents
                    ],
                )
                await cur.executemany(
                    """
                    INSERT INTO chunks (id, document_id, parent_id, user_id,
                                        position, text, token_count, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            c.id,
                            document_id,
                            c.parent_id,
                            row["user_id"],
                            c.position,
                            c.text,
                            c.token_count,
                            np.asarray(c.embedding, dtype=np.float32),
                        )
                        for c in chunks
                    ],
                )
            await conn.execute(
                """
                UPDATE documents SET
                    title = COALESCE(%s, title), status = 'ready', error = NULL,
                    content = %s, content_hash = %s, source_html = NULL, updated_at = now()
                WHERE id = %s
                """,
                (title, content, content_hash, document_id),
            )
            return True

    async def mark_unchanged(self, document_id: str, revision: int, title: str | None) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE documents SET
                    title = COALESCE(%s, title), status = 'ready', error = NULL,
                    source_html = NULL, updated_at = now()
                WHERE id = %s AND revision = %s
                """,
                (title, document_id, revision),
            )
            return cur.rowcount == 1

    async def fail(self, document_id: str, revision: int, error: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE documents SET status = 'failed', error = %s, source_html = NULL,
                    updated_at = now()
                WHERE id = %s AND revision = %s
                """,
                (error[:2000], document_id, revision),
            )

    async def unfinished(self) -> list[str]:
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT id::text AS id FROM documents
                    WHERE status IN ('pending', 'processing') AND source_html IS NOT NULL
                    ORDER BY updated_at
                    """
                )
            ).fetchall()
            return [r["id"] for r in rows]

    async def list_documents(self, user_id: str) -> list[Document]:
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    f"SELECT {_DOC_COLUMNS} FROM documents d WHERE d.user_id = %s "
                    "ORDER BY d.created_at DESC",
                    (user_id,),
                )
            ).fetchall()
            return [_document(row) for row in rows]

    async def delete(self, user_id: str, document_id: str) -> bool:
        if not _is_uuid(document_id):
            return False
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM documents WHERE id = %s AND user_id = %s", (document_id, user_id)
            )
            return cur.rowcount == 1

    async def vector_search(
        self, user_id: str, embedding: Sequence[float], limit: int
    ) -> list[tuple[str, float]]:
        async with self._pool.connection() as conn, conn.transaction():
            # Candidate list size; must be >= limit or HNSW returns at most ef_search rows.
            await conn.execute(f"SET LOCAL hnsw.ef_search = {max(100, int(limit) * 2)}")
            if self._iterative_scan:
                await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = await (
                await conn.execute(
                    """
                    SELECT id::text AS id, 1 - (embedding <=> %(q)s) AS similarity
                    FROM chunks
                    WHERE user_id = %(user)s
                    ORDER BY embedding <=> %(q)s
                    LIMIT %(limit)s
                    """,
                    {
                        "q": np.asarray(embedding, dtype=np.float32),
                        "user": user_id,
                        "limit": limit,
                    },
                )
            ).fetchall()
            return [(r["id"], float(r["similarity"])) for r in rows]

    async def fetch_chunks(self, user_id: str, chunk_ids: Sequence[str]) -> dict[str, ChunkHit]:
        ids = [i for i in chunk_ids if _is_uuid(i)]
        if not ids:
            return {}
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT c.id::text AS chunk_id, c.document_id::text AS document_id,
                           p.id::text AS parent_id, c.text, p.text AS parent_text, p.section,
                           d.url, d.title
                    FROM chunks c
                    JOIN parent_chunks p ON p.id = c.parent_id
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.user_id = %s AND c.id = ANY(%s::uuid[])
                    """,
                    (user_id, ids),
                )
            ).fetchall()
            return {row["chunk_id"]: ChunkHit(**row) for row in rows}

    async def iter_chunks(self) -> AsyncIterator[IndexedChunk]:
        async with self._pool.connection() as conn, conn.cursor(name="all_chunks") as cur:
            await cur.execute(
                "SELECT user_id, document_id::text AS document_id, id::text AS id, text "
                "FROM chunks ORDER BY document_id, position"
            )
            async for row in cur:
                yield IndexedChunk(row["user_id"], row["document_id"], row["id"], row["text"])

    async def close(self) -> None:
        await self._pool.close()

    async def _fetch(self, conn: AsyncConnection, document_id: str) -> Document | None:
        row = await (
            await conn.execute(
                f"SELECT {_DOC_COLUMNS} FROM documents d WHERE d.id = %s", (document_id,)
            )
        ).fetchone()
        return _document(row) if row else None


async def migrate(url: str) -> None:
    """Apply SQL files in storage/migrations in name order, each once."""
    files = sorted(
        (f for f in resources.files("app.storage.migrations").iterdir() if f.name.endswith(".sql")),
        key=lambda f: f.name,
    )
    async with await AsyncConnection.connect(url, autocommit=True) as conn:
        # One migrator at a time, even if several instances start together.
        await conn.execute("SELECT pg_advisory_lock(746_221)")
        try:
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            applied = {
                r[0]
                for r in await (await conn.execute("SELECT name FROM schema_migrations")).fetchall()
            }
            for f in files:
                if f.name in applied:
                    continue
                async with conn.transaction():
                    await conn.execute(f.read_text())
                    await conn.execute(
                        "INSERT INTO schema_migrations (name) VALUES (%s)", (f.name,)
                    )
        finally:
            await conn.execute("SELECT pg_advisory_unlock(746_221)")


def _document(row: dict) -> Document:
    return Document(**{**row, "status": Status(row["status"])})


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(".")[:2] if part.isdigit())


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True
