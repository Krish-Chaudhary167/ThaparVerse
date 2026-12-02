"""In-memory TTL response cache keyed by normalized query and corpus signature."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

from config import CACHE_TTL_S


def corpus_signature(path: Path) -> str:
    """Return a short signature that invalidates cache entries when the index changes."""
    if not path.exists():
        return "missing"
    stat = path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def make_cache_key(prefix: str, query: str, history: list[dict] | None = None, extra: str = "") -> str:
    payload = json.dumps(
        {"p": prefix, "q": query.strip().lower(), "h": history or [], "e": extra},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """Simple bounded TTL cache safe for single-process FastAPI."""

    def __init__(self, ttl_s: int = CACHE_TTL_S, max_entries: int = 256) -> None:
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._store: dict[str, tuple[float, dict]] = {}

    def get(self, key: str) -> dict | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, value = item
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return copy.deepcopy(value)

    def set(self, key: str, value: dict) -> None:
        if len(self._store) >= self._max_entries:
            oldest_key = min(self._store, key=lambda k: self._store[k][0])
            self._store.pop(oldest_key, None)
        self._store[key] = (time.monotonic() + self._ttl_s, copy.deepcopy(value))
