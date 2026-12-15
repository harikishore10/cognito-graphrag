"""In-process caches. Single API instance by design (see the BM25 index), so no Redis."""

from __future__ import annotations

import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

V = TypeVar("V")


class TTLCache(Generic[V]):
    """LRU with a time-to-live per entry."""

    def __init__(
        self, maxsize: int, ttl_seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.maxsize, self.ttl, self._clock = maxsize, ttl_seconds, clock
        self._data: OrderedDict[Hashable, tuple[float, V]] = OrderedDict()

    def get(self, key: Hashable) -> V | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        expires, value = entry
        if self._clock() >= expires:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: Hashable, value: V) -> None:
        if self.maxsize <= 0:
            return
        self._data[key] = (self._clock() + self.ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class CorpusVersions:
    """A counter per user, bumped whenever their indexed content changes.

    Cache keys include it, so a new or deleted page invalidates that user's cached
    answers without tracking which answers used which page.
    """

    def __init__(self) -> None:
        self._versions: dict[str, int] = defaultdict(int)

    def get(self, user_id: str) -> int:
        return self._versions[user_id]

    def bump(self, user_id: str) -> None:
        self._versions[user_id] += 1
