"""A small TTL + LRU cache for answers.

The same questions come up again and again in a docs chatbot, and every miss
costs an LLM call. Keys are normalised so "How do I indent?" and
"how do i indent" share an entry.
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict
from typing import Any


def normalise(question: str) -> str:
    return re.sub(r"[^\w\s]", "", question.lower()).strip()


class AnswerCache:
    def __init__(self, max_items: int = 500, ttl_seconds: float = 3600) -> None:
        self.max_items, self.ttl = max_items, ttl_seconds
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key: str) -> Any | None:
        key = normalise(key)
        item = self._data.get(key)
        if item is None or time.monotonic() - item[0] > self.ttl:
            self._data.pop(key, None)
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return item[1]

    def set(self, key: str, value: Any) -> None:
        key = normalise(key)
        self._data[key] = (time.monotonic(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)
