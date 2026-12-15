from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app.api.documents import UserId
from app.retrieval.search import SearchService

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=5, ge=1, le=20)
    # Single-retriever modes exist for evaluation; the app always uses hybrid.
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"


class MatchedChunkOut(BaseModel):
    chunk_id: str
    text: str
    score: float
    ranks: dict[str, int]
    similarity: float | None


class SearchHitOut(BaseModel):
    parent_id: str
    document_id: str
    url: str
    title: str | None
    section: str | None
    text: str
    score: float
    matched: list[MatchedChunkOut]


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHitOut]


def get_search(request: Request) -> SearchService:
    return request.app.state.search


Search = Annotated[SearchService, Depends(get_search)]


@router.post("/search", response_model=SearchResponse)
async def search(body: SearchRequest, service: Search, user_id: UserId) -> SearchResponse:
    """Hybrid search over the user's saved pages.

    Each result is a parent chunk. `matched` lists the child chunks that hit, with
    their rank in each retriever, which shows why the result came back.
    """
    query = body.query.strip()
    retrievers = ("vector", "bm25") if body.mode == "hybrid" else (body.mode,)
    hits = await service.search(user_id, query, body.limit, retrievers) if query else []
    return SearchResponse(
        query=query,
        results=[SearchHitOut.model_validate(h, from_attributes=True) for h in hits],
    )
