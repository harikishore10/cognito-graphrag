"""POST /ask: the answer streamed as Server-Sent Events.

Events, in order:
    sources  {"sources": [{"n", "title", "url", "section", "document_id", "parent_id", "text"}]}
    token    {"text": "..."}                       (repeated)
    done     {"citations": [1, 3], "cached", "usage", "latency_ms", "model"}
or, instead of done:
    error    {"message": "..."}
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.documents import UserId
from app.generation.ask import (
    AskEvent,
    AskService,
    DoneEvent,
    ErrorEvent,
    SourcesEvent,
    TokenEvent,
)

log = logging.getLogger(__name__)
router = APIRouter(tags=["ask"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def get_ask(request: Request) -> AskService:
    return request.app.state.ask


Ask = Annotated[AskService, Depends(get_ask)]


@router.post("/ask", response_class=StreamingResponse)
async def ask(body: AskRequest, service: Ask, user_id: UserId) -> StreamingResponse:
    events = service.ask(user_id, body.question.strip())
    return StreamingResponse(
        _sse(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _sse(events: AsyncIterator[AskEvent]) -> AsyncIterator[str]:
    try:
        async for event in events:
            yield _format(event)
    except Exception:
        # Headers are already sent, so report the failure in-stream rather than as a 500.
        log.exception("ask stream failed")
        yield _encode("error", {"message": "Something went wrong while answering."})


def _format(event: AskEvent) -> str:
    match event:
        case TokenEvent(text):
            return _encode("token", {"text": text})
        case SourcesEvent(sources):
            return _encode(
                "sources",
                {
                    "sources": [
                        {
                            "n": s.number,
                            "title": s.hit.title,
                            "url": s.hit.url,
                            "section": s.hit.section,
                            "document_id": s.hit.document_id,
                            "parent_id": s.hit.parent_id,
                            "text": s.text,
                        }
                        for s in sources
                    ]
                },
            )
        case DoneEvent():
            payload = asdict(event)
            return _encode("done", payload)
        case ErrorEvent(message):
            return _encode("error", {"message": message})
    raise TypeError(f"unknown event {event!r}")


def _encode(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
