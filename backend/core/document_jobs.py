"""
document_jobs.py
================
Queue-only document indexing entrypoints.

All upload/reindex requests converge on the durable MySQL queue so retries,
deduplication, and worker ownership are handled in one place.
"""
from __future__ import annotations

import logging
from pathlib import Path

from backend.db import SessionLocal
from backend.services.document_ingestion_runtime import log_ingestion_trace, new_ingestion_request_id
from backend.services.document_service import get_document_by_id

from .indexing_queue import (
    enqueue_indexing_job,
    has_active_job,
    sha256_of_bytes,
    sha256_of_file,
    start_queue_worker,
)

logger = logging.getLogger(__name__)


def is_document_job_running(document_id: int | str) -> bool:
    return has_active_job(document_id)


def start_document_embedding_job(
    document_id: int,
    user_id: int,
    user_role: str,
    stored_document: dict,
    *,
    tenant_id: str = "default",
    rollback_metadata_on_failure: bool = False,
    file_bytes: bytes | None = None,
    request_id: str | None = None,
    source: str = "upload",
) -> None:
    del user_id, user_role, rollback_metadata_on_failure

    trace_request_id = str(request_id or new_ingestion_request_id())
    document_hash: str | None = None

    try:
        local_path = stored_document.get("local_path")
        if file_bytes:
            document_hash = sha256_of_bytes(file_bytes)
        elif local_path and Path(str(local_path)).exists():
            document_hash = sha256_of_file(str(local_path))
    except Exception:
        logger.warning("Could not compute document_hash for %s", document_id, exc_info=True)

    job_id = enqueue_indexing_job(
        document_id,
        document_hash=document_hash,
        tenant_id=tenant_id,
        stored_document={
            "request_id": trace_request_id,
            "source": source,
            "operation_type": "upload",
            "force": False,
        },
        skip_if_active=True,
    )

    log_ingestion_trace(
        request_id=trace_request_id,
        document_id=str(document_id),
        filename=str(stored_document.get("stored_filename") or ""),
        document_hash=document_hash or "",
        operation_type="enqueue_document_index",
        source=source,
        insert_attempted=True,
        insert_skipped=job_id is None,
        queued_job_id=job_id or "",
    )

    if job_id is None:
        return

    try:
        from backend.core.metrics import metrics_collector

        metrics_collector.record_queue_created()
    except Exception:
        pass

    start_queue_worker()


def start_document_reindex_job(
    document_id: int,
    *,
    user_id: int,
    force: bool = False,
    request_id: str | None = None,
    source: str = "reindex",
) -> None:
    del user_id

    trace_request_id = str(request_id or new_ingestion_request_id())
    document_hash = None
    filename = ""
    tenant_id = "default"

    with SessionLocal() as session:
        document_record = get_document_by_id(document_id, db=session)
        if document_record is None:
            raise ValueError(f"Document {document_id} was not found.")
        filename = str(document_record.filename or "")
        tenant_id = str(getattr(document_record, "tenant_id", None) or "default")
        document_hash = str(getattr(document_record, "document_hash", None) or "").strip() or None

    job_id = enqueue_indexing_job(
        document_id,
        document_hash=document_hash,
        tenant_id=tenant_id,
        stored_document={
            "request_id": trace_request_id,
            "source": source,
            "operation_type": "reindex",
            "force": bool(force),
        },
        skip_if_active=not force,
    )

    log_ingestion_trace(
        request_id=trace_request_id,
        document_id=str(document_id),
        filename=filename,
        document_hash=document_hash or "",
        operation_type="enqueue_document_reindex",
        source=source,
        insert_attempted=True,
        insert_skipped=job_id is None,
        queued_job_id=job_id or "",
    )

    if job_id is None:
        return

    start_queue_worker()


__all__ = [
    "is_document_job_running",
    "start_document_embedding_job",
    "start_document_reindex_job",
]
