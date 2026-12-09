"""Hybrid search: vector and BM25 in parallel, fused with RRF, grouped up to parent chunks."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from app.ingest.embedding import Embedder
from app.retrieval.bm25 import BM25Registry
from app.retrieval.fusion import reciprocal_rank_fusion
from app.storage.base import DocumentStore


@dataclass
class MatchedChunk:
    chunk_id: str
    text: str
    score: float
    ranks: dict[str, int]  # retriever -> 1-based rank, only for retrievers that found it


@dataclass
class SearchHit:
    """A parent chunk: the unit of context handed to the LLM."""

    parent_id: str
    document_id: str
    url: str
    title: str | None
    section: str | None
    text: str
    score: float  # fused score of its best child
    matched: list[MatchedChunk] = field(default_factory=list)


class SearchService:
    def __init__(
        self,
        store: DocumentStore,
        embedder: Embedder,
        bm25: BM25Registry,
        *,
        candidates: int = 30,
        rrf_k: int = 60,
        embedding_cache_size: int = 512,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.candidates = candidates
        self.rrf_k = rrf_k
        # Query embeddings depend only on the text, so repeated questions skip the model.
        self._embed_query = lru_cache(maxsize=embedding_cache_size)(self._embed_uncached)

    async def search(self, user_id: str, query: str, limit: int = 5) -> list[SearchHit]:
        vector_ids, bm25_ids = await asyncio.gather(
            self._vector(user_id, query),
            asyncio.to_thread(self.bm25.for_user(user_id).search, query, self.candidates),
        )
        fused = reciprocal_rank_fusion({"vector": vector_ids, "bm25": bm25_ids}, k=self.rrf_k)
        chunks = await self.store.fetch_chunks(user_id, [f.chunk_id for f in fused])

        # fused is best first, so the first child seen for a parent is its best one.
        hits: dict[str, SearchHit] = {}
        for result in fused:
            chunk = chunks.get(result.chunk_id)
            if chunk is None:  # deleted since the BM25 index saw it
                continue
            hit = hits.get(chunk.parent_id)
            if hit is None:
                if len(hits) == limit:
                    continue
                hit = hits[chunk.parent_id] = SearchHit(
                    parent_id=chunk.parent_id,
                    document_id=chunk.document_id,
                    url=chunk.url,
                    title=chunk.title,
                    section=chunk.section,
                    text=chunk.parent_text,
                    score=result.score,
                )
            hit.matched.append(
                MatchedChunk(chunk.chunk_id, chunk.text, result.score, dict(result.ranks))
            )
        return list(hits.values())

    async def _vector(self, user_id: str, query: str) -> list[str]:
        embedding = await asyncio.to_thread(self._embed_query, query)
        return await self.store.vector_search(user_id, embedding, self.candidates)

    def _embed_uncached(self, query: str) -> Sequence[float]:
        return tuple(self.embedder.embed_query(query))
