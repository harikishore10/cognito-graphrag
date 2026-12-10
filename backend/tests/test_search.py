import pytest

from app.config import Settings
from app.ingest.pipeline import IngestService
from app.retrieval.bm25 import BM25Registry
from app.retrieval.search import SearchService
from app.storage.memory import MemoryStore
from tests.conftest import ARTICLE, article_html

pytestmark = pytest.mark.anyio

POSTGRES_ARTICLE = [
    "PostgreSQL is a relational database known for standards compliance. "
    "It supports extensions such as pgvector for similarity search.",
    "The pgvector extension adds a vector column type and HNSW indexes. "
    "Approximate nearest neighbour queries use the distance operators.",
    "Vacuum reclaims storage occupied by dead tuples after updates and deletes.",
]


async def setup(embedder, store=None, **settings):
    store = store or MemoryStore()
    bm25 = BM25Registry()
    ingest = IngestService(
        store, embedder, bm25, Settings(child_max_tokens=25, parent_max_tokens=50, **settings)
    )
    for url, paras, title in [
        ("https://e.com/neo4j", ARTICLE, "Graph databases"),
        ("https://e.com/pg", POSTGRES_ARTICLE, "PostgreSQL"),
    ]:
        await ingest.save("u1", url, None, article_html(paras, title))
    await ingest.drain()
    return ingest, SearchService(store, embedder, bm25, candidates=20)


async def test_finds_the_right_document_with_ranks(embedder):
    _, search = await setup(embedder)
    hits = await search.search("u1", "Cypher declarative query language")
    assert hits[0].title == "Graph databases"
    assert "Cypher" in hits[0].text
    best = hits[0].matched[0]
    assert set(best.ranks) <= {"vector", "bm25"} and best.ranks
    assert hits[0].score == best.score


async def test_results_are_unique_parents_sorted_and_limited(embedder):
    _, search = await setup(embedder)
    hits = await search.search("u1", "database", limit=2)
    assert len(hits) == 2
    assert len({h.parent_id for h in hits}) == 2
    assert hits[0].score >= hits[1].score
    for hit in hits:
        assert all(m.text in hit.text for m in hit.matched)  # children sit inside parent


async def test_other_users_see_nothing(embedder):
    _, search = await setup(embedder)
    assert await search.search("u2", "Cypher") == []


async def test_deleted_document_disappears_from_both_retrievers(embedder):
    ingest, search = await setup(embedder)
    [pg] = [d for d in await ingest.store.list_documents("u1") if d.title == "PostgreSQL"]
    assert await ingest.delete("u1", pg.id)
    hits = await search.search("u1", "pgvector HNSW vacuum")
    assert all(h.document_id != pg.id for h in hits)
    assert ingest.bm25.for_user("u1").search("pgvector") == []
    assert not await ingest.delete("u1", pg.id)  # already gone


async def test_no_documents_no_results(embedder):
    search = SearchService(MemoryStore(), embedder, BM25Registry())
    assert await search.search("u1", "anything") == []


async def test_single_retriever_modes(embedder):
    _, search = await setup(embedder)
    for mode in ("vector", "bm25"):
        hits = await search.search("u1", "Cypher declarative query language", retrievers=(mode,))
        assert hits and all(set(m.ranks) == {mode} for h in hits for m in h.matched)
    with pytest.raises(ValueError):
        await search.search("u1", "x", retrievers=())
    with pytest.raises(ValueError):
        await search.search("u1", "x", retrievers=("graph",))


async def test_min_similarity_drops_unrelated_vector_hits(embedder):
    ingest, search = await setup(embedder)
    hits = await search.search("u1", "zebra savanna migration", retrievers=("vector",))
    assert hits and all(m.similarity is not None for h in hits for m in h.matched)
    strict = SearchService(ingest.store, embedder, ingest.bm25, min_similarity=0.5)
    assert await strict.search("u1", "zebra savanna migration", retrievers=("vector",)) == []
    assert await strict.search("u1", "Cypher declarative query language")
