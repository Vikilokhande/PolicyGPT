"""
qdrant_resilience.py
====================
Production-grade Qdrant resilience layer.

Provides:
  • Retry with exponential back-off   (3 attempts, base 0.5 s, max 8 s)
  • Per-call timeouts                 (configurable via env vars)
  • Circuit-breaker                   (5 consecutive failures → 60 s pause)
  • Token-bucket rate limiter         (configurable RPS cap)
  • Dead-connection recovery          (new QdrantClient on WinError/ReadTimeout)
  • Batch-size enforcement            (max QDRANT_BATCH_SIZE points per upsert)
  • Structured log_event() on every
    retry, open/close, and fallback

Usage
-----
  from backend.rag.qdrant_resilience import QdrantResilience, get_qdrant_resilience

  rs = get_qdrant_resilience()          # singleton
  rs.upsert(collection_name, points)
  rs.delete(collection_name, selector)
  rs.count(collection_name, filter)
  rs.scroll(collection_name, ...)
  rs.search(collection_name, ...)
"""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from backend.rag.logging_utils import log_event

# Import lazily to avoid circular import at module load time
def _get_metrics():
    try:
        from backend.core.metrics import metrics_collector
        return metrics_collector
    except Exception:
        return None

logger = logging.getLogger(__name__)

# ─────────────────────────── tunables ────────────────────────────────────────
def _ei(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, default)).strip())
    except (ValueError, TypeError):
        return default


def _ef(name: str, default: float) -> float:
    try:
        return float(str(os.getenv(name, default)).strip())
    except (ValueError, TypeError):
        return default


QDRANT_URL            = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY        = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION     = os.getenv("QDRANT_COLLECTION_NAME", "documents")
QDRANT_VECTOR_SIZE    = _ei("QDRANT_VECTOR_SIZE", 384)

BATCH_SIZE            = _ei("QDRANT_BATCH_SIZE", 50)       # points per upsert
MAX_RETRIES           = _ei("QDRANT_MAX_RETRIES", 3)
RETRY_BASE_S          = _ef("QDRANT_RETRY_BASE_S", 0.5)
RETRY_MAX_S           = _ef("QDRANT_RETRY_MAX_S", 8.0)

WRITE_TIMEOUT_S       = _ef("QDRANT_WRITE_TIMEOUT_S", 15.0)
READ_TIMEOUT_S        = _ef("QDRANT_READ_TIMEOUT_S", 8.0)

CB_FAILURE_THRESHOLD  = _ei("QDRANT_CB_FAILURES", 5)       # trips breaker
CB_OPEN_DURATION_S    = _ef("QDRANT_CB_OPEN_S", 60.0)     # pause while open

RATE_LIMIT_RPS        = _ef("QDRANT_RATE_LIMIT_RPS", 20.0) # max calls/second


# ─────────────────────────── helpers ─────────────────────────────────────────
def _is_transient(exc: Exception) -> bool:
    """Returns True for errors that are safe to retry."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "10054",          # WinError — connection reset by peer
            "10061",          # WinError — connection refused
            "readtimeout",
            "connecttimeout",
            "timed out",
            "connection reset",
            "connection aborted",
            "connection closed",
            "remotedisconnected",
            "broken pipe",
            "econnreset",
            "timeout",
        )
    )


def _backoff(attempt: int) -> float:
    delay = min(RETRY_BASE_S * (2 ** attempt), RETRY_MAX_S)
    # add ±10 % jitter to avoid thundering herd
    import random
    return delay * (0.9 + 0.2 * random.random())


# ─────────────────────────── rate limiter ────────────────────────────────────
class _TokenBucket:
    """Simple thread-safe token-bucket rate limiter."""

    def __init__(self, rate: float) -> None:
        self._rate   = max(rate, 0.1)
        self._tokens = self._rate
        self._last   = time.monotonic()
        self._lock   = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now     = time.monotonic()
                elapsed = now - self._last
                self._last   = now
                self._tokens = min(self._rate, self._tokens + elapsed * self._rate)
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_for = (1.0 - self._tokens) / self._rate

            time.sleep(wait_for)


# ─────────────────────────── circuit breaker ─────────────────────────────────
class _CircuitBreaker:
    """Simple 3-state circuit breaker (CLOSED → OPEN → HALF-OPEN → CLOSED)."""

    CLOSED    = "CLOSED"
    OPEN      = "OPEN"
    HALF_OPEN = "HALF_OPEN"

    def __init__(self, failure_threshold: int, open_duration_s: float) -> None:
        self._threshold    = failure_threshold
        self._open_dur     = open_duration_s
        self._state        = self.CLOSED
        self._failure_count = 0
        self._open_since   = 0.0
        self._lock         = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._state == self.OPEN:
                if time.monotonic() - self._open_since >= self._open_dur:
                    self._state = self.HALF_OPEN
                    log_event("CIRCUIT_BREAKER", state="HALF_OPEN", action="probing")
                    return False
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            if self._state == self.HALF_OPEN:
                log_event("CIRCUIT_BREAKER", state="CLOSED", action="recovered")
            self._state         = self.CLOSED
            self._failure_count = 0

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            if self._failure_count >= self._threshold and self._state != self.OPEN:
                self._state      = self.OPEN
                self._open_since = time.monotonic()
                log_event(
                    "CIRCUIT_BREAKER",
                    state="OPEN",
                    failure_count=self._failure_count,
                    open_duration_s=self._open_dur,
                )

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count


# ─────────────────────────── resilience class ────────────────────────────────
class QdrantResilience:
    """
    Thread-safe, resilient wrapper around QdrantClient.

    All Qdrant I/O should go through this class rather than using the raw
    client directly.  Callers receive clean Python exceptions; connection
    management and retry logic are handled internally.
    """

    def __init__(self) -> None:
        self._lock    = threading.RLock()
        self._client: QdrantClient | None = None
        self._cb      = _CircuitBreaker(CB_FAILURE_THRESHOLD, CB_OPEN_DURATION_S)
        self._bucket  = _TokenBucket(RATE_LIMIT_RPS)
        self._request_id_counter = 0

    # ── connection management ──────────────────────────────────────────────
    def _make_client(self) -> QdrantClient:
        return QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=READ_TIMEOUT_S,
        )

    def _get_client(self) -> QdrantClient:
        with self._lock:
            if self._client is None:
                self._client = self._make_client()
            return self._client

    def _reset_client(self) -> None:
        with self._lock:
            self._client = None

    # ── core retry wrapper ─────────────────────────────────────────────────
    def _call(
        self,
        operation: str,
        fn,
        *args,
        document_id: str = "",
        allow_unfiltered: bool = False,
        batch_id: str = "",
        **kwargs,
    ) -> Any:
        """
        Execute *fn(*args, **kwargs)* with retry/circuit-breaker/rate-limit.

        Raises the last exception if all retries are exhausted.
        """
        if self._cb.is_open:
            raise RuntimeError(
                f"[CIRCUIT_OPEN] Qdrant circuit breaker is OPEN — "
                f"skipping {operation}. Will retry in ~{CB_OPEN_DURATION_S}s."
            )

        with self._lock:
            self._request_id_counter += 1
            req_id = self._request_id_counter
        request_id = f"{operation}:{req_id}"

        last_exc: Exception | None = None
        for attempt in range(MAX_RETRIES):
            self._bucket.acquire()   # rate-limit
            try:
                client = self._get_client()
                result = fn(client, *args, **kwargs)
                self._cb.record_success()
                if attempt > 0:
                    log_event(
                        "QDRANT_RETRY_SUCCESS",
                        operation=operation,
                        attempt=attempt,
                        request_id=request_id,
                        document_id=document_id,
                        batch_id=batch_id,
                    )
                m = _get_metrics()
                if m is not None:
                    m.record_qdrant_call(success=True, retries=attempt)
                return result
            except Exception as exc:
                last_exc = exc
                transient = _is_transient(exc)
                self._cb.record_failure()

                log_event(
                    "QDRANT_RETRY",
                    operation=operation,
                    attempt=attempt,
                    max_retries=MAX_RETRIES,
                    transient=transient,
                    error=str(exc)[:300],
                    request_id=request_id,
                    document_id=document_id,
                    batch_id=batch_id,
                    circuit_state=self._cb.state,
                )

                if transient:
                    # Dead connection — force reconnect on next attempt
                    self._reset_client()

                if attempt < MAX_RETRIES - 1:
                    delay = _backoff(attempt)
                    time.sleep(delay)
                else:
                    break

        log_event(
            "QDRANT_EXHAUSTED",
            operation=operation,
            attempts=MAX_RETRIES,
            error=str(last_exc)[:300],
            request_id=request_id,
            document_id=document_id,
            batch_id=batch_id,
        )
        m = _get_metrics()
        if m is not None:
            m.record_qdrant_call(success=False, retries=MAX_RETRIES)
        raise last_exc  # type: ignore[misc]

    # ── public API ─────────────────────────────────────────────────────────
    def ensure_collection(self) -> None:
        """Create collection if it does not exist."""
        def _fn(client: QdrantClient) -> None:
            if not client.collection_exists(QDRANT_COLLECTION):
                client.create_collection(
                    collection_name=QDRANT_COLLECTION,
                    vectors_config=VectorParams(
                        size=QDRANT_VECTOR_SIZE,
                        distance=Distance.COSINE,
                    ),
                )
                log_event("QDRANT_COLLECTION_CREATED", collection=QDRANT_COLLECTION)

        self._call("ensure_collection", _fn)

    def ensure_payload_indexes(self) -> None:
        """Create keyword indexes required by retrieval filters (idempotent)."""
        self.ensure_collection()
        for field in ("document_id", "tenant_id", "document_type", "user_id", "visibility"):
            def _fn(client: QdrantClient, _field=field) -> None:
                try:
                    client.create_payload_index(
                        collection_name=QDRANT_COLLECTION,
                        field_name=_field,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                except Exception as exc:
                    if "already exists" in str(exc).lower() or "conflict" in str(exc).lower():
                        return  # idempotent — index exists, fine
                    raise

            self._call("ensure_payload_index", _fn)

    def upsert(
        self,
        points: list[PointStruct],
        *,
        document_id: str = "",
        batch_id: str = "",
    ) -> None:
        """
        Upsert *points* in micro-batches of BATCH_SIZE with retry per batch.
        Raises on unrecoverable failure after all retries.
        """
        if not points:
            return

        total   = len(points)
        done    = 0
        batches = [points[i : i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]

        for b_idx, batch in enumerate(batches):
            b_id = batch_id or str(uuid.uuid4())[:8]
            batch_label = f"{b_id}:{b_idx+1}/{len(batches)}"

            def _fn(client: QdrantClient, _batch=batch) -> None:
                client.upsert(
                    collection_name=QDRANT_COLLECTION,
                    points=_batch,
                    wait=True,                  # synchronous — confirm written
                )

            self._call(
                "upsert_batch",
                _fn,
                document_id=document_id,
                batch_id=batch_label,
            )
            done += len(batch)
            log_event(
                "QDRANT_BATCH_UPSERTED",
                document_id=document_id,
                batch=batch_label,
                batch_size=len(batch),
                total_done=done,
                total=total,
            )

    def delete_by_document_id(self, document_id: str) -> None:
        """Delete all points whose payload.document_id == document_id."""
        doc_id = str(document_id or "").strip()
        if not doc_id:
            return

        selector = Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))]
        )

        def _fn(client: QdrantClient) -> None:
            client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=selector,
                wait=True,
            )

        self._call("delete_by_document_id", _fn, document_id=doc_id)
        log_event("QDRANT_DELETED", document_id=doc_id)

    def count(self, document_id: str | None = None) -> int:
        """
        Count points, optionally filtered by document_id.
        Returns 0 on failure (caller decides how to handle).
        """
        count_filter: Filter | None = None
        if document_id:
            count_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=str(document_id).strip()),
                    )
                ]
            )

        def _fn(client: QdrantClient) -> int:
            result = client.count(
                collection_name=QDRANT_COLLECTION,
                count_filter=count_filter,
                exact=True,
            )
            return int(result.count if hasattr(result, "count") else result)

        try:
            return self._call("count", _fn, document_id=document_id or "")
        except Exception as exc:
            log_event("QDRANT_COUNT_FAILED", document_id=document_id or "", error=str(exc)[:200])
            return 0

    def scroll(
        self,
        *,
        document_id: str | None = None,
        offset=None,
        limit: int = 1000,
        with_vectors: bool = False,
    ):
        """
        Paginated scroll, optionally filtered by document_id.
        Returns (points, next_offset).
        """
        scroll_filter: Filter | None = None
        if document_id:
            scroll_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=str(document_id).strip()),
                    )
                ]
            )

        def _fn(client: QdrantClient):
            return client.scroll(
                collection_name=QDRANT_COLLECTION,
                scroll_filter=scroll_filter,
                offset=offset,
                limit=limit,
                with_payload=True,
                with_vectors=with_vectors,
            )

        return self._call("scroll", _fn, document_id=document_id or "")

    def search(
        self,
        query_vector: list[float],
        *,
        k: int,
        query_filter: Filter | None = None,
        document_id: str = "",
        allow_unfiltered: bool = False,
    ):
        """Vector similarity search with optional filter."""
        if query_filter is None and not allow_unfiltered:
            log_event(
                "QDRANT_SEARCH_NO_FILTER",
                k=k,
                document_id=document_id,
                detail="search called without filter — returning empty to prevent global leak",
            )
            return []

        if query_filter is not None:
            try:
                self.ensure_payload_indexes()
            except Exception as exc:
                log_event(
                    "QDRANT_INDEX_ENSURE_FAILED",
                    document_id=document_id,
                    k=k,
                    error=str(exc)[:300],
                )

        def _fn(client: QdrantClient):
            # client.search() was removed in qdrant_client >= 1.7.x
            # Use query_points() which is the current stable API
            request_kwargs = dict(
                collection_name=QDRANT_COLLECTION,
                query=query_vector,
                limit=k,
                with_payload=True,
                with_vectors=False,
            )
            if query_filter is not None:
                request_kwargs["query_filter"] = query_filter
            result = client.query_points(
                **request_kwargs,
            )
            # query_points returns a QueryResponse with .points attribute
            return result.points if hasattr(result, "points") else result

        return self._call(
            "search",
            _fn,
            document_id=document_id,
            allow_unfiltered=allow_unfiltered,
        )

    def verify_document_indexed(
        self,
        document_id: str,
        expected_chunk_ids: list[str],
        *,
        max_attempts: int = 3,
        delay_s: float = 1.0,
    ) -> tuple[bool, int]:
        """
        Retry-safe verification of indexed chunks.

        Uses scroll-by-ID rather than count() to avoid eventual-consistency
        races on Qdrant Cloud.

        Returns (success: bool, found_count: int).
        """
        doc_id = str(document_id or "").strip()
        expected_set = set(str(cid) for cid in expected_chunk_ids if cid)
        if not expected_set:
            return True, 0

        found_count = 0
        for attempt in range(max_attempts):
            if attempt > 0:
                time.sleep(delay_s * attempt)

            try:
                all_points: list = []
                next_off = None

                while True:
                    points, next_off = self.scroll(
                        document_id=doc_id,
                        offset=next_off,
                        limit=500,
                    )
                    all_points.extend(points)
                    if next_off is None:
                        break

                found_ids  = {str(p.id) for p in all_points}
                found_count = len(found_ids)
                missing    = expected_set - found_ids
                extra      = found_ids - expected_set

                log_event(
                    "QDRANT_VERIFY",
                    document_id=doc_id,
                    attempt=attempt,
                    expected=len(expected_set),
                    found=found_count,
                    missing_count=len(missing),
                    extra_count=len(extra),
                )

                if not missing:
                    return True, found_count

            except Exception as exc:
                log_event(
                    "QDRANT_VERIFY_ERROR",
                    document_id=doc_id,
                    attempt=attempt,
                    error=str(exc)[:200],
                )

        # Final attempt failed — report what was found
        log_event(
            "QDRANT_VERIFY_FAILED",
            document_id=doc_id,
            attempts=max_attempts,
            expected=len(expected_set),
            found=found_count,
        )
        return False, found_count

    def circuit_is_open(self) -> bool:
        return self._cb.is_open

    def circuit_state(self) -> str:
        return self._cb.state

    def circuit_failure_count(self) -> int:
        return self._cb.failure_count


# ─────────────────────────── singleton ───────────────────────────────────────
_RESILIENCE_INSTANCE: QdrantResilience | None = None
_RESILIENCE_LOCK = threading.Lock()


def get_qdrant_resilience() -> QdrantResilience:
    """Return the process-wide QdrantResilience singleton."""
    global _RESILIENCE_INSTANCE
    if _RESILIENCE_INSTANCE is None:
        with _RESILIENCE_LOCK:
            if _RESILIENCE_INSTANCE is None:
                _RESILIENCE_INSTANCE = QdrantResilience()
    return _RESILIENCE_INSTANCE
