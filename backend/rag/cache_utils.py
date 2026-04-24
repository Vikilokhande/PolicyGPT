import copy
import hashlib
import json
import re
import time
from collections import OrderedDict
from threading import RLock

from . import config

ANSWER_CACHE_VERSION = "v4_retrieval_quality"
MIN_ANSWER_CACHE_RETRIEVED_CHUNKS = max(3, int(config.MIN_VECTOR_RESULTS_TO_KEEP))
_INTERROGATIVE_CACHE_BYPASS_RE = re.compile(r"\b(?:what|how|when)\b", flags=re.IGNORECASE)


class TTLAnswerCache:
    def __init__(self, *, ttl_seconds: int, max_items: int):
        self._ttl_seconds = ttl_seconds
        self._max_items = max_items
        self._lock = RLock()
        self._entries = OrderedDict()

    def _prune_expired(self, now: float):
        expired_keys = [
            key
            for key, (expires_at, _value) in self._entries.items()
            if expires_at <= now
        ]
        for key in expired_keys:
            self._entries.pop(key, None)

        while len(self._entries) > self._max_items:
            self._entries.popitem(last=False)

    def get(self, key: str):
        now = time.time()

        with self._lock:
            self._prune_expired(now)
            entry = self._entries.get(key)
            if not entry:
                return None

            expires_at, value = entry
            if expires_at <= now:
                self._entries.pop(key, None)
                return None

            self._entries.move_to_end(key)
            return copy.deepcopy(value)

    def set(self, key: str, value):
        now = time.time()
        expires_at = now + self._ttl_seconds

        with self._lock:
            self._entries[key] = (expires_at, copy.deepcopy(value))
            self._entries.move_to_end(key)
            self._prune_expired(now)

    def delete(self, key: str):
        with self._lock:
            self._entries.pop(key, None)

    def clear(self):
        with self._lock:
            self._entries.clear()


ANSWER_CACHE = TTLAnswerCache(
    ttl_seconds=config.ANSWER_CACHE_TTL_SECONDS,
    max_items=config.ANSWER_CACHE_MAX_ITEMS,
)


def _normalize_question(question: str) -> str:
    return " ".join(str(question or "").split()).strip().lower()


def should_bypass_cache_for_question(question: str) -> bool:
    return bool(_INTERROGATIVE_CACHE_BYPASS_RE.search(_normalize_question(question)))


def _normalize_document_ids(document_ids) -> list[str]:
    normalized_ids = []
    seen_ids = set()

    for document_id in document_ids or []:
        normalized_id = str(document_id or "").strip()
        if not normalized_id or normalized_id in seen_ids:
            continue
        seen_ids.add(normalized_id)
        normalized_ids.append(normalized_id)

    return normalized_ids


def _normalize_chunk_ids(chunk_ids) -> list[str]:
    normalized_ids = []
    seen_ids = set()

    for chunk_id in chunk_ids or []:
        normalized_id = str(chunk_id or "").strip()
        if not normalized_id or normalized_id in seen_ids:
            continue
        seen_ids.add(normalized_id)
        normalized_ids.append(normalized_id)

    return normalized_ids


def build_answer_cache_key(
    *,
    user_id,
    user_role: str,
    question: str,
    scope: str,
    document_id: str,
    version,
    document_ids=None,
    chunk_ids=None,
) -> str:
    normalized_question = _normalize_question(question)
    query_hash = hashlib.sha256(normalized_question.encode("utf-8")).hexdigest()
    payload = {
        "user_id": str(user_id or "").strip(),
        "user_role": str(user_role or "").strip().lower(),
        "question": normalized_question,
        "query_hash": query_hash,
        "scope": str(scope or "").strip().lower(),
        "document_id": str(document_id or "").strip(),
        "document_ids": _normalize_document_ids(document_ids or []),
        "chunk_ids": _normalize_chunk_ids(chunk_ids or []),
        "version": str(version or ANSWER_CACHE_VERSION).strip() or ANSWER_CACHE_VERSION,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_answer_cache_payload(
    *,
    answer_text: str,
    sources,
    retrieved_chunks: int,
    document_ids,
    chunk_ids,
    timestamp: float | None = None,
) -> dict[str, object]:
    normalized_sources = [
        str(source or "").strip()
        for source in sources or []
        if str(source or "").strip()
    ]
    return {
        "answer": str(answer_text or "").strip(),
        "sources": normalized_sources,
        "retrieved_chunks": max(int(retrieved_chunks or 0), 0),
        "document_ids": _normalize_document_ids(document_ids),
        "chunk_ids": _normalize_chunk_ids(chunk_ids),
        "timestamp": float(time.time() if timestamp is None else timestamp),
    }


def _cache_invalidation_reason(
    cached_value,
    *,
    current_document_ids=None,
    current_chunk_ids=None,
    current_retrieved_chunks: int | None = None,
) -> str:
    if not isinstance(cached_value, dict):
        return "legacy_payload"

    answer_text = str(cached_value.get("answer") or "").strip()
    if not answer_text:
        return "empty_answer"
    if "not found" in answer_text.lower():
        return "not_found_answer"

    if not isinstance(cached_value.get("sources"), list):
        return "invalid_sources"
    if not list(cached_value.get("sources") or []):
        return "missing_sources"

    try:
        retrieved_chunks = int(cached_value.get("retrieved_chunks") or 0)
    except (TypeError, ValueError):
        return "invalid_retrieved_chunks"

    if retrieved_chunks < MIN_ANSWER_CACHE_RETRIEVED_CHUNKS:
        return "insufficient_retrieved_chunks"

    cached_document_ids = _normalize_document_ids(cached_value.get("document_ids") or [])
    if not cached_document_ids:
        return "missing_document_ids"
    cached_chunk_ids = _normalize_chunk_ids(cached_value.get("chunk_ids") or [])
    if not cached_chunk_ids:
        return "missing_chunk_ids"

    if current_retrieved_chunks is not None and int(current_retrieved_chunks) < MIN_ANSWER_CACHE_RETRIEVED_CHUNKS:
        return "current_retrieval_too_small"

    if current_document_ids is not None:
        normalized_current_document_ids = _normalize_document_ids(current_document_ids)
        if cached_document_ids != normalized_current_document_ids:
            return "document_ids_mismatch"
    if current_chunk_ids is not None:
        normalized_current_chunk_ids = _normalize_chunk_ids(current_chunk_ids)
        if cached_chunk_ids != normalized_current_chunk_ids:
            return "chunk_ids_mismatch"

    return ""


def get_cached_answer(
    cache_key: str,
    *,
    current_document_ids=None,
    current_chunk_ids=None,
    current_retrieved_chunks: int | None = None,
) -> tuple[dict[str, object] | None, str]:
    cached_value = ANSWER_CACHE.get(cache_key)
    if cached_value is None:
        return None, "miss"

    invalidation_reason = _cache_invalidation_reason(
        cached_value,
        current_document_ids=current_document_ids,
        current_chunk_ids=current_chunk_ids,
        current_retrieved_chunks=current_retrieved_chunks,
    )
    if invalidation_reason:
        ANSWER_CACHE.delete(cache_key)
        return None, invalidation_reason

    return cached_value, ""


def set_cached_answer(cache_key: str, cache_value: dict[str, object]):
    if not cache_key or not isinstance(cache_value, dict):
        return

    normalized_payload = build_answer_cache_payload(
        answer_text=str(cache_value.get("answer") or "").strip(),
        sources=cache_value.get("sources") or [],
        retrieved_chunks=int(cache_value.get("retrieved_chunks") or 0),
        document_ids=cache_value.get("document_ids") or [],
        chunk_ids=cache_value.get("chunk_ids") or [],
        timestamp=cache_value.get("timestamp"),
    )
    if not normalized_payload["answer"]:
        return

    ANSWER_CACHE.set(cache_key, normalized_payload)


def clear_answer_cache():
    ANSWER_CACHE.clear()
