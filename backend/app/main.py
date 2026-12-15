"""Cognito API entry point."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import ask, documents, search
from app.cache import CorpusVersions, TTLCache
from app.config import Settings, get_settings
from app.generation.ask import AskService
from app.generation.llm import LLM, BedrockLLM
from app.ingest.embedding import Embedder, FastEmbedEmbedder
from app.ingest.pipeline import IngestService
from app.retrieval.bm25 import BM25Registry
from app.retrieval.search import SearchService
from app.storage.base import DocumentStore
from app.storage.memory import MemoryStore

log = logging.getLogger("cognito")


async def open_store(settings: Settings) -> DocumentStore:
    if settings.database_url:
        from app.storage.postgres import PostgresStore

        return await PostgresStore.connect(settings.database_url, settings.db_pool_max_size)
    log.warning("COGNITO_DATABASE_URL is not set: using an in-memory store, lost on restart")
    return MemoryStore()


def create_app(
    settings: Settings | None = None,
    store: DocumentStore | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own store, embedder and LLM."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active_store = store or await open_store(settings)
        active_embedder = embedder or FastEmbedEmbedder(
            settings.embedding_model, settings.embedding_dim, settings.embedding_batch_size
        )
        bm25 = BM25Registry()
        versions = CorpusVersions()
        ingest = IngestService(active_store, active_embedder, bm25, settings, versions=versions)
        search_service = SearchService(
            active_store,
            active_embedder,
            bm25,
            candidates=settings.search_candidates,
            rrf_k=settings.rrf_k,
            embedding_cache_size=settings.query_embedding_cache_size,
            min_similarity=settings.vector_min_similarity,
        )
        active_llm = llm or BedrockLLM(
            settings.bedrock_model_id,
            settings.bedrock_region,
            max_tokens=settings.max_output_tokens,
            temperature=settings.temperature,
        )
        app.state.settings = settings
        app.state.ingest = ingest
        app.state.search = search_service
        app.state.ask = AskService(
            search_service,
            active_llm,
            active_embedder.count_tokens,
            versions,
            context_budget=settings.context_token_budget,
            candidate_parents=settings.ask_candidate_parents,
            cache=TTLCache(settings.answer_cache_size, settings.answer_cache_ttl_seconds),
        )
        indexed = await ingest.rebuild_bm25()
        resumed = await ingest.resume_unfinished()
        log.info("BM25 rebuilt over %d chunks; resumed %d unfinished documents", indexed, resumed)
        try:
            yield
        finally:
            ingest.shutdown()
            await active_store.close()

    app = FastAPI(title="Cognito", version="0.4.0", lifespan=lifespan)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(ask.router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
