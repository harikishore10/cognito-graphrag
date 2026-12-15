from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import AnyHttpUrl, BaseModel, Field

from app.ingest.pipeline import IngestService
from app.storage.base import Document, Status

router = APIRouter(prefix="/documents", tags=["documents"])


class SaveRequest(BaseModel):
    url: AnyHttpUrl
    title: str | None = Field(default=None, max_length=500)
    html: str = Field(min_length=1)


class DocumentOut(BaseModel):
    id: str
    url: str
    title: str | None
    status: Status
    error: str | None
    chunk_count: int
    # Hash of the text that is currently chunked; evaluation runs hash these to identify
    # the corpus they measured.
    content_hash: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, doc: Document) -> DocumentOut:
        return cls(
            id=doc.id,
            url=doc.url,
            title=doc.title,
            status=doc.status,
            error=doc.error,
            chunk_count=doc.chunk_count,
            content_hash=doc.content_hash,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )


def get_ingest(request: Request) -> IngestService:
    return request.app.state.ingest


def get_user_id(request: Request) -> str:
    # Replaced by JWT verification when auth lands.
    return request.app.state.settings.dev_user_id


Ingest = Annotated[IngestService, Depends(get_ingest)]
UserId = Annotated[str, Depends(get_user_id)]


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=DocumentOut)
async def save_document(body: SaveRequest, ingest: Ingest, user_id: UserId) -> DocumentOut:
    """Save a page. Returns at once with status 'pending'; poll GET /documents/{id}."""
    if len(body.html.encode()) > ingest.settings.max_html_bytes:
        raise HTTPException(413, "page HTML is too large")
    title = body.title.strip() if body.title and body.title.strip() else None
    doc = await ingest.save(user_id, str(body.url), title, body.html)
    return DocumentOut.of(doc)


@router.get("", response_model=list[DocumentOut])
async def list_documents(ingest: Ingest, user_id: UserId) -> list[DocumentOut]:
    return [DocumentOut.of(d) for d in await ingest.store.list_documents(user_id)]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: str, ingest: Ingest, user_id: UserId) -> None:
    if not await ingest.delete(user_id, document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(document_id: str, ingest: Ingest, user_id: UserId) -> DocumentOut:
    doc = await ingest.store.get(user_id, document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")
    return DocumentOut.of(doc)
