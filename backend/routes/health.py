"""
routes/health.py
================
/health — deep health check endpoint.

Returns structured JSON with:
  • qdrant status (connected / degraded / unavailable + circuit state)
  • mysql status (connected / unavailable)
  • queue status (pending / processing / failed counts)
  • metrics snapshot (indexing latency, Qdrant failure rate, retries)
  • system info (uptime, circuit breaker state)
"""
from __future__ import annotations

import logging
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)


def _check_qdrant() -> dict:
    try:
        from backend.rag.qdrant_resilience import get_qdrant_resilience
        rs = get_qdrant_resilience()

        circuit_state   = rs.circuit_state()
        circuit_open    = rs.circuit_is_open()
        failure_count   = rs.circuit_failure_count()

        if circuit_open:
            return {
                "status":         "degraded",
                "circuit":        circuit_state,
                "failure_count":  failure_count,
                "detail":         "Circuit breaker is OPEN — writes paused",
            }

        # Try a lightweight collection count to verify connectivity
        count = rs.count()
        return {
            "status":        "connected",
            "circuit":       circuit_state,
            "failure_count": failure_count,
            "collection_count": count,
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "detail": str(exc)[:200],
        }


def _check_mysql() -> dict:
    try:
        from backend.db import SessionLocal
        from sqlalchemy import text
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return {"status": "connected"}
    except Exception as exc:
        return {"status": "unavailable", "detail": str(exc)[:200]}


def _check_queue() -> dict:
    try:
        from backend.core.indexing_queue import queue_stats
        stats = queue_stats()
        pending    = stats.get("pending", 0)
        processing = stats.get("processing", 0)
        failed     = stats.get("failed", 0)
        done       = stats.get("done", 0)
        return {
            "pending":    pending,
            "processing": processing,
            "failed":     failed,
            "done":       done,
            "healthy":    failed == 0,
        }
    except Exception as exc:
        return {"status": "unavailable", "detail": str(exc)[:200]}


def _check_metrics() -> dict:
    try:
        from backend.core.metrics import metrics_collector
        return metrics_collector.snapshot()
    except Exception:
        return {}


@router.get("/health")
def health_check():
    """
    Deep health check.

    Returns HTTP 200 if all systems are operational,
    HTTP 503 if Qdrant or MySQL is unavailable.
    """
    start = time.perf_counter()

    qdrant_status = _check_qdrant()
    mysql_status  = _check_mysql()
    queue_status  = _check_queue()
    metrics       = _check_metrics()

    overall_ok = (
        qdrant_status.get("status") in ("connected", "degraded")
        and mysql_status.get("status") == "connected"
    )

    payload = {
        "status":  "healthy" if overall_ok else "unhealthy",
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "systems": {
            "qdrant": qdrant_status,
            "mysql":  mysql_status,
            "queue":  queue_status,
        },
        "metrics": metrics,
    }

    status_code = 200 if overall_ok else 503
    return JSONResponse(content=payload, status_code=status_code)


@router.get("/health/metrics")
def health_metrics():
    """Metrics-only endpoint for monitoring dashboards."""
    try:
        from backend.core.metrics import metrics_collector
        return metrics_collector.snapshot()
    except Exception as exc:
        return JSONResponse(
            content={"error": str(exc)},
            status_code=500,
        )


@router.get("/health/queue")
def health_queue():
    """Queue status shortcut."""
    return _check_queue()
