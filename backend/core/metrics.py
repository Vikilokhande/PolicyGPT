"""
metrics.py
==========
Lightweight in-process metrics collector for the PolicyGPT backend.

No external dependency (Prometheus, StatsD, etc.) required.
Metrics are exposed via the /health endpoint and logged periodically.

Tracked metrics
---------------
  indexing_total_success      — cumulative successful indexings
  indexing_total_failure      — cumulative failed indexings
  indexing_latency_ms_total   — sum of latencies (for computing avg)
  indexing_latency_ms_count   — number of samples

  qdrant_total_calls          — total Qdrant calls attempted
  qdrant_total_failures       — total Qdrant failures
  qdrant_retry_total          — total retry attempts

  embedding_total_calls       — total embedding batches
  embedding_total_failures    — total embedding batch failures
  embedding_latency_ms_total  — sum of embedding latencies

  queue_jobs_created          — cumulative enqueued jobs
  queue_jobs_completed        — cumulative completed jobs
  queue_jobs_failed           — cumulative permanently failed jobs
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import NamedTuple


_RATE_WINDOW_S    = 60.0   # sliding window for per-minute rates
_MAX_RATE_SAMPLES = 1200   # keep up to 1200 timestamps in each ring buffer


class _RateWindow:
    """Thread-safe sliding window counter for per-minute rates."""

    def __init__(self) -> None:
        self._lock   = threading.Lock()
        self._times: deque[float] = deque(maxlen=_MAX_RATE_SAMPLES)

    def record(self) -> None:
        with self._lock:
            self._times.append(time.monotonic())

    def rate_per_minute(self) -> float:
        cutoff = time.monotonic() - _RATE_WINDOW_S
        with self._lock:
            count = sum(1 for t in self._times if t >= cutoff)
        return count * (60.0 / _RATE_WINDOW_S)


class MetricsCollector:
    """
    Thread-safe in-process metric store.

    Usage::

        from backend.core.metrics import metrics_collector
        metrics_collector.record_qdrant_call(success=True, retries=1)
        metrics_collector.record_indexing_success("42", chunk_count=120)
        snapshot = metrics_collector.snapshot()
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

        # ── indexing ──────────────────────────────────────────────────────
        self.indexing_success         = 0
        self.indexing_failure         = 0
        self._latency_ms_total        = 0.0
        self._latency_ms_count        = 0
        self._latency_samples: deque[float] = deque(maxlen=100)

        # ── qdrant ───────────────────────────────────────────────────────
        self.qdrant_calls             = 0
        self.qdrant_failures          = 0
        self.qdrant_retries           = 0
        self._qdrant_failure_rate     = _RateWindow()

        # ── embedding ────────────────────────────────────────────────────
        self.embedding_calls          = 0
        self.embedding_failures       = 0
        self._embed_latency_ms_total  = 0.0
        self._embed_latency_ms_count  = 0

        # ── queue ────────────────────────────────────────────────────────
        self.queue_created            = 0
        self.queue_completed          = 0
        self.queue_failed             = 0
        self.ingestion_attempts       = 0
        self.ingestion_duplicates     = 0

        # ── process start ───────────────────────────────────────────────
        self._started_at              = time.time()

    # ─── indexing ─────────────────────────────────────────────────────────

    def record_indexing_success(self, document_id: str, *, chunk_count: int, latency_ms: float = 0.0) -> None:
        with self._lock:
            self.indexing_success += 1
            if latency_ms > 0:
                self._latency_ms_total += latency_ms
                self._latency_ms_count += 1
                self._latency_samples.append(latency_ms)

    def record_indexing_failure(self, document_id: str, error: str) -> None:
        with self._lock:
            self.indexing_failure += 1

    # ─── qdrant ───────────────────────────────────────────────────────────

    def record_qdrant_call(self, *, success: bool, retries: int = 0) -> None:
        with self._lock:
            self.qdrant_calls    += 1
            self.qdrant_retries  += retries
            if not success:
                self.qdrant_failures += 1
                self._qdrant_failure_rate.record()

    # ─── embedding ───────────────────────────────────────────────────────

    def record_embedding_batch(self, *, success: bool, latency_ms: float = 0.0) -> None:
        with self._lock:
            self.embedding_calls += 1
            if not success:
                self.embedding_failures += 1
            else:
                self._embed_latency_ms_total += latency_ms
                self._embed_latency_ms_count += 1

    # ─── queue ───────────────────────────────────────────────────────────

    def record_queue_created(self) -> None:
        with self._lock:
            self.queue_created += 1

    def record_queue_completed(self) -> None:
        with self._lock:
            self.queue_completed += 1

    def record_queue_failed(self) -> None:
        with self._lock:
            self.queue_failed += 1

    def record_ingestion_attempt(self) -> None:
        with self._lock:
            self.ingestion_attempts += 1

    def record_ingestion_duplicate(self) -> None:
        with self._lock:
            self.ingestion_duplicates += 1

    # ─── snapshot ─────────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        with self._lock:
            avg_latency_ms = (
                self._latency_ms_total / self._latency_ms_count
                if self._latency_ms_count > 0
                else 0.0
            )
            p95_latency_ms = (
                sorted(self._latency_samples)[int(len(self._latency_samples) * 0.95)]
                if len(self._latency_samples) >= 5
                else avg_latency_ms
            )
            avg_embed_ms = (
                self._embed_latency_ms_total / self._embed_latency_ms_count
                if self._embed_latency_ms_count > 0
                else 0.0
            )
            qdrant_failure_rate_pct = (
                round(self.qdrant_failures / self.qdrant_calls * 100, 2)
                if self.qdrant_calls > 0
                else 0.0
            )
            duplicate_rate = (
                self.ingestion_duplicates / self.ingestion_attempts
                if self.ingestion_attempts > 0
                else 0.0
            )
            return {
                "uptime_s":                round(time.time() - self._started_at, 1),
                "indexing": {
                    "total_success":       self.indexing_success,
                    "total_failure":       self.indexing_failure,
                    "latency_avg_ms":      round(avg_latency_ms, 2),
                    "latency_p95_ms":      round(p95_latency_ms, 2),
                },
                "qdrant": {
                    "total_calls":         self.qdrant_calls,
                    "total_failures":      self.qdrant_failures,
                    "failure_rate_pct":    qdrant_failure_rate_pct,
                    "failure_rate_per_min": round(self._qdrant_failure_rate.rate_per_minute(), 2),
                    "total_retries":       self.qdrant_retries,
                },
                "embedding": {
                    "total_calls":         self.embedding_calls,
                    "total_failures":      self.embedding_failures,
                    "latency_avg_ms":      round(avg_embed_ms, 2),
                    "embedding_count":     self.embedding_calls,
                },
                "queue": {
                    "created":             self.queue_created,
                    "completed":           self.queue_completed,
                    "failed":              self.queue_failed,
                },
                "ingestion": {
                    "attempts":            self.ingestion_attempts,
                    "duplicates":          self.ingestion_duplicates,
                    "duplicate_rate":      round(duplicate_rate, 4),
                },
            }


# ─── singleton ────────────────────────────────────────────────────────────────
metrics_collector = MetricsCollector()
