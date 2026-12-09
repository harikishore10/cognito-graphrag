"""Question answering: retrieve, pack sources, stream a grounded answer, cache it."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.cache import CorpusVersions, TTLCache
from app.generation.context import (
    SYSTEM_PROMPT,
    Source,
    build_prompt,
    cited_numbers,
    pack_sources,
)
from app.generation.llm import LLM, LLMError, Usage
from app.ingest.chunking import TokenCounter
from app.retrieval.search import SearchService

log = logging.getLogger(__name__)

NO_SOURCES_ANSWER = "I couldn't find anything about that in your saved pages."


@dataclass(frozen=True)
class SourcesEvent:
    sources: list[Source]


@dataclass(frozen=True)
class TokenEvent:
    text: str


@dataclass(frozen=True)
class DoneEvent:
    citations: list[int]
    cached: bool
    usage: Usage
    latency_ms: int
    model: str | None


@dataclass(frozen=True)
class ErrorEvent:
    message: str


AskEvent = SourcesEvent | TokenEvent | DoneEvent | ErrorEvent


@dataclass
class _CachedAnswer:
    sources: list[Source]
    answer: str
    citations: list[int] = field(default_factory=list)


class AskService:
    def __init__(
        self,
        search: SearchService,
        llm: LLM,
        count_tokens: TokenCounter,
        versions: CorpusVersions,
        *,
        context_budget: int = 1100,
        candidate_parents: int = 6,
        cache: TTLCache[_CachedAnswer] | None = None,
    ) -> None:
        self.search = search
        self.llm = llm
        self.count_tokens = count_tokens
        self.versions = versions
        self.context_budget = context_budget
        self.candidate_parents = candidate_parents
        self.cache: TTLCache[_CachedAnswer] = cache or TTLCache(256, 3600)

    async def ask(self, user_id: str, question: str) -> AsyncIterator[AskEvent]:
        started = time.perf_counter()
        key = (user_id, _normalise(question), self.versions.get(user_id), self.llm.model_id)

        if (cached := self.cache.get(key)) is not None:
            yield SourcesEvent(cached.sources)
            yield TokenEvent(cached.answer)
            yield DoneEvent(cached.citations, True, Usage(), _ms(started), self.llm.model_id)
            return

        hits = await self.search.search(user_id, question, self.candidate_parents)
        sources = pack_sources(hits, self.count_tokens, self.context_budget)
        yield SourcesEvent(sources)
        if not sources:
            # Nothing to ground an answer in: don't pay for a model call.
            yield TokenEvent(NO_SOURCES_ANSWER)
            yield DoneEvent([], False, Usage(), _ms(started), None)
            return

        usage = Usage()
        parts: list[str] = []
        try:
            async for text in self.llm.stream(
                SYSTEM_PROMPT, build_prompt(question, sources), usage
            ):
                parts.append(text)
                yield TokenEvent(text)
        except LLMError as exc:
            yield ErrorEvent(str(exc))
            return

        answer = "".join(parts)
        citations = cited_numbers(answer, sources)
        log.info(
            "ask user=%s model=%s in=%d out=%d stop=%s sources=%d cited=%d",
            user_id, self.llm.model_id, usage.input_tokens, usage.output_tokens,
            usage.stop_reason, len(sources), len(citations),
        )  # fmt: skip
        if usage.stop_reason in (None, "end_turn", "stop_sequence"):
            self.cache.set(key, _CachedAnswer(sources, answer, citations))
        yield DoneEvent(citations, False, usage, _ms(started), self.llm.model_id)


def _normalise(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?.! ")


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
