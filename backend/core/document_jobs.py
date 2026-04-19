"""
document_jobs.py
================
Background indexing job management.

Concurrency model
-----------------
  • BoundedIndexingPool caps simultaneous indexing to INDEXING_CONCURRENCY
    (default 2).  Callers block on acquire() — they are always called from
    daemon threads, so this is safe.
  • _RUNNING_DOCUMENT_JOBS tracks active (document_id, job_name) pairs so
    that duplicate jobs for the same document are rejected.

This prevents the "19 threads hammering Qdrant simultaneously" pattern that
caused the original timeout cascade.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from backend.db import SessionLocal
from backend.pdf_utils import load_document_pages_for_processing
from backend.services.document_loader import cleanup_file
from backend.services.document_service import get_document_by_id, update_embedding_result
from backend.services.document_status import (
    DOCUMENT_STATUS_ACTIVE,
    DOCUMENT_STATUS_FAILED,
    DOCUMENT_STATUS_FAILED_TEMP,
    DOCUMENT_STATUS_INDEXING,
)
from backend.core.indexing_queue import (
    enqueue_indexing_job,
    mark_job_done,
    mark_job_failed,
    sha256_of_file,
    sha256_of_bytes,
    start_queue_worker,
)

from .document_indexing import index_uploaded_document, prepare_uploaded_documents
from .document_lifecycle import (
    VECTOR_COLLECTION_NAME,
    _cleanup_failed_document_state,
    _document_display_name,
    _write_status_fresh_session,
    reindex_document_now,
)

logger = logging.getLogger(__name__)

# ─────────────────────────── concurrency controls ────────────────────────────

INDEXING_CONCURRENCY: int = max(
    1, int(os.getenv("INDEXING_CONCURRENCY", "2"))
)

_INDEXING_SEMAPHORE = threading.Semaphore(INDEXING_CONCURRENCY)

_DOCUMENT_JOB_LOCK     = threading.RLock()
_RUNNING_DOCUMENT_JOBS: set[tuple[str, str]] = set()


# ─────────────────────────── cache invalidation helper ───────────────────────

def _invalidate_document_lifecycle_caches() -> None:
    from backend.services.document_runtime_cache import refresh_document_runtime_cache
    from backend.rag.rag_cache_version import bump_vector_cache_version

    bump_vector_cache_version()
    refresh_document_runtime_cache()


# ─────────────────────────── job tracking ────────────────────────────────────

def _begin_document_job(document_id: int | str, job_name: str) -> bool:
    """Register a job; return False if already running."""
    key = (str(document_id or "").strip(), str(job_name or "job"))
    if not key[0]:
        return False
    with _DOCUMENT_JOB_LOCK:
        if key in _RUNNING_DOCUMENT_JOBS:
            return False
        _RUNNING_DOCUMENT_JOBS.add(key)
        return True


def _finish_document_job(document_id: int | str, job_name: str) -> None:
    key = (str(document_id or "").strip(), str(job_name or "job"))
    with _DOCUMENT_JOB_LOCK:
        _RUNNING_DOCUMENT_JOBS.discard(key)


def is_document_job_running(document_id: int | str) -> bool:
    nid = str(document_id or "").strip()
    if not nid:
        return False
    with _DOCUMENT_JOB_LOCK:
        return any(jdoc == nid for jdoc, _ in _RUNNING_DOCUMENT_JOBS)


# ─────────────────────────── upload embedding job ────────────────────────────

def start_document_embedding_job(
    document_id: int,
    user_id: int,
    user_role: str,
    stored_document: dict,
    *,
    tenant_id: str = "default",
    rollback_metadata_on_failure: bool = False,
    file_bytes: bytes | None = None,
) -> None:
    """
    Fire-and-forget: embed a freshly uploaded document.

    1. Hash the file for deduplication.
    2. Persist a job to MySQL (survives restart).
    3. Start the queue worker (if not already running).
    4. Also start a direct thread for immediate processing
       (worker loop handles retry if thread fails).
    """
    if not _begin_document_job(document_id, "embed"):
        return

    # Compute file hash for deduplication
    document_hash: str | None = None
    try:
        local_path = stored_document.get("local_path")
        if file_bytes:
            document_hash = sha256_of_bytes(file_bytes)
        elif local_path and Path(str(local_path)).exists():
            document_hash = sha256_of_file(str(local_path))
    except Exception:
        logger.warning("Could not compute document_hash for %s", document_id, exc_info=True)

    # Persist the job (returns None if duplicate)
    job_id = enqueue_indexing_job(
        document_id,
        document_hash=document_hash,
        tenant_id=tenant_id,
        stored_document=stored_document,
        skip_if_active=True,
    )
    if job_id is None:
        logger.info(
            "start_document_embedding_job: skipped (duplicate hash) document_id=%s", document_id
        )
        _finish_document_job(document_id, "embed")
        return

    try:
        from backend.core.metrics import metrics_collector
        metrics_collector.record_queue_created()
    except Exception:
        pass

    # Ensure the persistent queue worker is running
    start_queue_worker()

    def runner() -> None:
        _INDEXING_SEMAPHORE.acquire()
        local_path = Path(stored_document["local_path"])

        try:
            # ── Step 1: read record ──────────────────────────────────────
            with SessionLocal() as session:
                document_record = get_document_by_id(document_id, db=session)
                if not document_record:
                    logger.error("Embedding job: document %s not found — skipping.", document_id)
                    return
                filename = document_record.filename

            # ── Step 2: mark INDEXING ────────────────────────────────────
            _write_status_fresh_session(filename, status=DOCUMENT_STATUS_INDEXING)
            _invalidate_document_lifecycle_caches()

            # ── Step 3: load + index (no session open) ───────────────────
            # Re-read record for metadata (short-lived session)
            with SessionLocal() as session:
                document_record = get_document_by_id(document_id, db=session)

            loaded_documents = load_document_pages_for_processing(
                document_record,
                processing_role=user_role,
            )
            prepared_documents = prepare_uploaded_documents(
                loaded_documents,
                stored_document,
                str(document_record.id),
                user_id=user_id,
                user_role=user_role,
                tenant_id=tenant_id,
            )
            chunk_count = index_uploaded_document(prepared_documents)

            # ── Step 4: mark ACTIVE (fresh session) ─────────────────────
            from backend.rag.vector_store import embedding_model_name

            final_status = DOCUMENT_STATUS_ACTIVE if chunk_count > 0 else DOCUMENT_STATUS_INDEXING
            _write_status_fresh_session(filename, status=final_status, chunk_count=chunk_count)
            _invalidate_document_lifecycle_caches()

        except Exception as exc:
            logger.exception("Embedding failed for document %s: %s", document_id, type(exc).__name__)

            # Determine transient vs permanent failure
            from backend.rag.qdrant_resilience import get_qdrant_resilience
            is_transient = (
                "circuit_open" in str(exc).lower()
                or "circuit breaker" in str(exc).lower()
                or get_qdrant_resilience().circuit_is_open()
            )
            fail_status = DOCUMENT_STATUS_FAILED_TEMP if is_transient else DOCUMENT_STATUS_FAILED

            # Best-effort: clean up partial vectors
            try:
                from .document_indexing import delete_document_vectors
                delete_document_vectors(document_id)
            except Exception:
                logger.warning("Could not remove partial vectors for %s", document_id, exc_info=True)

            if rollback_metadata_on_failure:
                try:
                    # Re-read record for cleanup (short-lived session)
                    with SessionLocal() as session:
                        document_record = get_document_by_id(document_id, db=session)
                    if document_record:
                        _cleanup_failed_document_state(document_record, stored_document)
                except Exception:
                    logger.warning("cleanup_failed_document_state failed for %s", document_id, exc_info=True)
            else:
                # Read filename for status update
                try:
                    with SessionLocal() as session:
                        document_record = get_document_by_id(document_id, db=session)
                    if document_record:
                        _write_status_fresh_session(document_record.filename, status=fail_status, chunk_count=0)
                except Exception:
                    logger.warning("Could not write fail status for %s", document_id, exc_info=True)

            _invalidate_document_lifecycle_caches()

        finally:
            if stored_document.get("should_cleanup_local"):
                cleanup_file(local_path)
            _finish_document_job(document_id, "embed")
            _INDEXING_SEMAPHORE.release()

    threading.Thread(target=runner, daemon=True, name=f"embed:{document_id}").start()


# ─────────────────────────── reindex job ─────────────────────────────────────

def start_document_reindex_job(
    document_id: int,
    *,
    user_id: int,
    force: bool = False,
) -> None:
    """
    Fire-and-forget: reindex an existing document.

    Also blocks on _INDEXING_SEMAPHORE for global concurrency control.
    """
    if not _begin_document_job(document_id, "reindex"):
        return

    def runner() -> None:
        _INDEXING_SEMAPHORE.acquire()
        try:
            reindex_document_now(document_id, user_id=user_id, force=force)
        except FileNotFoundError:
            logger.warning(
                "REINDEX_SOURCE_MISSING | document_id=%s — source file not found. "
                "Removing orphaned record.",
                document_id,
            )
            try:
                from .document_lifecycle import delete_document_everywhere
                delete_document_everywhere(document_id)
            except Exception:
                logger.warning(
                    "Could not auto-delete orphaned document %s", document_id, exc_info=True
                )
        except Exception as exc:
            logger.warning(
                "REINDEX_FAILED | document_id=%s error=%s", document_id, type(exc).__name__
            )
        finally:
            _finish_document_job(document_id, "reindex")
            _INDEXING_SEMAPHORE.release()

    threading.Thread(target=runner, daemon=True, name=f"reindex:{document_id}").start()


__all__ = [
    "is_document_job_running",
    "start_document_embedding_job",
    "start_document_reindex_job",
]
