"""Request-scoped cache for deduplicating Qdrant calls within a single request.

Usage::

    from backend.rag.request_cache import request_cache_scope, get_cached, set_cached

    with request_cache_scope():
        key = f"vector_search:{hash(query)}"
        cached = get_cached(key)
        if cached is not None:
            return cached
        result = qdrant_client.search(...)
        set_cached(key, result)
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_REQUEST_CACHE: ContextVar[dict | None] = ContextVar("request_cache", default=None)
_REQUEST_CACHE_DEPTH: ContextVar[int] = ContextVar("request_cache_depth", default=0)
_CACHE_MISS = object()


def _current_depth() -> int:
    return int(_REQUEST_CACHE_DEPTH.get() or 0)


@contextmanager
def request_cache_scope():
    """Create a request-scoped cache. Nested scopes reuse the same cache."""
    depth = _current_depth()
    active_cache = _REQUEST_CACHE.get()
    if depth <= 0 or not isinstance(active_cache, dict):
        active_cache = {}
        cache_token = _REQUEST_CACHE.set(active_cache)
    else:
        cache_token = None
    depth_token = _REQUEST_CACHE_DEPTH.set(depth + 1)
    try:
        yield active_cache
    finally:
        _REQUEST_CACHE_DEPTH.reset(depth_token)
        if cache_token is not None and depth <= 0:
            _REQUEST_CACHE.reset(cache_token)


def get_cached(key: str, default=None):
    """Return cached value or *default* if the key is not present."""
    cache = _REQUEST_CACHE.get()
    if cache is None:
        return default
    return cache.get(key, default)


def set_cached(key: str, value):
    """Store a value in the request-scoped cache."""
    cache = _REQUEST_CACHE.get()
    if cache is not None:
        cache[key] = value


def cache_active() -> bool:
    """Return True if a request cache scope is currently active."""
    return isinstance(_REQUEST_CACHE.get(), dict)


def cache_miss_sentinel():
    return _CACHE_MISS
