"""
indexing_queue.py
=================
MySQL-backed durable queue for all document indexing work.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String, Text, inspect, text
from sqlalchemy.orm import Session

from backend.core.query_activity import (
    query_active_count,
    query_pause_reason,
    query_pause_sleep_seconds,
    query_traffic_active,
)
from backend.db import Base, SessionLocal, engine
from backend.pdf_utils import load_document_pages_for_processing
from backend.rag.logging_utils import log_event
from backend.services.document_ingestion_runtime import (
    log_ingestion_trace,
    named_database_lock,
    new_ingestion_request_id,
)
from backend.services.document_service import get_document_by_id

logger = logging.getLogger(__name__)

QUEUE_TB = "indexing_queue"
MAX_RETRIES = int(os.getenv("JOB_MAX_RETRIES", "3"))
CLAIM_TIMEOUT = int(os.getenv("JOB_CLAIM_TIMEOUT_S", "1800"))
WORKER_POLL_S = float(os.getenv("JOB_POLL_INTERVAL_S", "10"))

STATUS_PENDING = "pending"
STATUS_PROCESSING = "processing"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
ACTIVE_JOB_STATUSES = (STATUS_PENDING, STATUS_PROCESSING)


class IndexingJob(Base):
    __tablename__ = QUEUE_TB

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(64), unique=True, nullable=False, index=True)
    document_id = Column(Integer, nullable=False, index=True)
    document_hash = Column(String(64), nullable=True, index=True)
    tenant_id = Column(String(255), nullable=False, default="default")
    status = Column(String(32), nullable=False, default=STATUS_PENDING, index=True)
    attempt_count = Column(Integer, nullable=False, default=0)
    max_retries = Column(Integer, nullable=False, default=MAX_RETRIES)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)
    next_attempt_at = Column(DateTime(timezone=True), nullable=False)
    payload_json = Column(Text, nullable=True)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _backoff_seconds(attempt: int) -> int:
    import random

    delay = min(30 * (2 ** attempt), 600)
    return int(delay * (0.8 + 0.4 * random.random()))


def _queue_index_exists(connection, *, table_name: str, index_name: str) -> bool:
    try:
        row = connection.execute(
            text(
                "SELECT 1 "
                "FROM information_schema.statistics "
                "WHERE table_schema = DATABASE() "
                "AND table_name = :table_name "
                "AND index_name = :index_name "
                "LIMIT 1"
            ),
            {"table_name": table_name, "index_name": index_name},
        ).first()
        return row is not None
    except Exception:
        try:
            indexes = inspect(connection).get_indexes(table_name)
            return any(str(index.get("name") or "") == index_name for index in indexes)
        except Exception:
            return False


def ensure_queue_schema() -> None:
    try:
        Base.metadata.create_all(bind=engine, tables=[IndexingJob.__table__])
        with engine.begin() as conn:
            desired_indexes = {
                "idx_iq_status_next": "CREATE INDEX idx_iq_status_next ON indexing_queue (status, next_attempt_at)",
                "idx_iq_document_status": "CREATE INDEX idx_iq_document_status ON indexing_queue (document_id, status, next_attempt_at)",
                "idx_iq_hash_status": "CREATE INDEX idx_iq_hash_status ON indexing_queue (document_hash, status, next_attempt_at)",
            }
            for index_name, ddl in desired_indexes.items():
                if not _queue_index_exists(conn, table_name=QUEUE_TB, index_name=index_name):
                    conn.execute(text(ddl))
    except Exception as exc:
        logger.warning("ensure_queue_schema: %s", exc)


def sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_of_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_active_job(document_id: int, document_hash: str | None, db: Session):
    by_document = db.execute(
        text(
            "SELECT id, job_id, status, document_id, document_hash "
            "FROM indexing_queue "
            "WHERE document_id = :document_id "
            "AND status IN ('pending', 'processing') "
            "ORDER BY id DESC "
            "LIMIT 1"
        ),
        {"document_id": int(document_id)},
    ).mappings().first()
    if by_document is not None:
        return by_document

    if not document_hash:
        return None

    return db.execute(
        text(
            "SELECT id, job_id, status, document_id, document_hash "
            "FROM indexing_queue "
            "WHERE document_hash = :document_hash "
            "AND status IN ('pending', 'processing') "
            "ORDER BY id DESC "
            "LIMIT 1"
        ),
        {"document_hash": document_hash},
    ).mappings().first()


def has_active_job(document_id: int | str) -> bool:
    try:
        normalized_id = int(str(document_id).strip())
    except (TypeError, ValueError):
        return False

    with SessionLocal() as db:
        return _find_active_job(normalized_id, None, db) is not None


def enqueue_indexing_job(
    document_id: int,
    *,
    document_hash: str | None = None,
    tenant_id: str = "default",
    stored_document: dict | None = None,
    skip_if_active: bool = True,
) -> str | None:
    payload = dict(stored_document or {})
    request_id = str(payload.get("request_id") or new_ingestion_request_id())
    source = str(payload.get("source") or "queue_enqueue")
    operation_type = str(payload.get("operation_type") or "index")

    with SessionLocal() as db:
        try:
            with named_database_lock(
                scope="index-queue-enqueue",
                resource=f"document:{int(document_id)}",
                timeout_seconds=10.0,
                session=db,
            ):
                active_job = _find_active_job(document_id, document_hash, db)
                if skip_if_active and active_job is not None:
                    log_ingestion_trace(
                        request_id=request_id,
                        document_id=str(document_id),
                        document_hash=document_hash or "",
                        operation_type="enqueue_indexing_job",
                        source=source,
                        insert_attempted=True,
                        insert_skipped=True,
                        existing_doc_found=True,
                        existing_job_id=str(active_job.get("job_id") or ""),
                        existing_job_status=str(active_job.get("status") or ""),
                    )
                    return None

                job_id = str(uuid.uuid4())
                now = _utcnow()
                job = IndexingJob(
                    job_id=job_id,
                    document_id=document_id,
                    document_hash=document_hash,
                    tenant_id=tenant_id,
                    status=STATUS_PENDING,
                    attempt_count=0,
                    max_retries=MAX_RETRIES,
                    error_message=None,
                    created_at=now,
                    updated_at=now,
                    next_attempt_at=now,
                    payload_json=json.dumps(payload),
                )
                db.add(job)
                db.commit()

                log_event(
                    "QUEUE_JOB_CREATED",
                    job_id=job_id,
                    document_id=document_id,
                    document_hash=document_hash,
                    tenant_id=tenant_id,
                )
                log_ingestion_trace(
                    request_id=request_id,
                    document_id=str(document_id),
                    document_hash=document_hash or "",
                    operation_type=f"enqueue_{operation_type}",
                    source=source,
                    insert_attempted=True,
                    insert_skipped=False,
                    existing_doc_found=active_job is not None,
                    queued_job_id=job_id,
                )
                return job_id
        except Exception as exc:
            db.rollback()
            logger.exception("enqueue_indexing_job failed for document_id=%s: %s", document_id, exc)
            return None


def claim_next_job() -> dict | None:
    now = _utcnow()
    with SessionLocal() as db:
        try:
            db.execute(
                text(
                    "UPDATE indexing_queue "
                    "SET status = 'pending', updated_at = :now "
                    "WHERE status = 'processing' "
                    "AND updated_at < :timeout_threshold "
                    "AND attempt_count < max_retries"
                ),
                {
                    "now": now,
                    "timeout_threshold": datetime.fromtimestamp(time.time() - CLAIM_TIMEOUT, tz=timezone.utc),
                },
            )
            db.commit()

            row = db.execute(
                text(
                    "SELECT id, job_id, document_id, document_hash, tenant_id, "
                    "attempt_count, max_retries, payload_json "
                    "FROM indexing_queue "
                    "WHERE status = 'pending' "
                    "AND next_attempt_at <= :now "
                    "ORDER BY created_at ASC "
                    "LIMIT 1 "
                    "FOR UPDATE SKIP LOCKED"
                ),
                {"now": now},
            ).mappings().first()

            if row is None:
                return None

            row_dict = dict(row)
            db.execute(
                text(
                    "UPDATE indexing_queue "
                    "SET status = 'processing', "
                    "attempt_count = attempt_count + 1, "
                    "updated_at = :now "
                    "WHERE id = :id"
                ),
                {"now": now, "id": row_dict["id"]},
            )
            db.commit()
            row_dict["attempt_count"] = int(row_dict["attempt_count"]) + 1
            return row_dict
        except Exception as exc:
            db.rollback()
            logger.exception("claim_next_job failed: %s", exc)
            return None


def mark_job_done(job_id: str) -> None:
    with SessionLocal() as db:
        try:
            db.execute(
                text(
                    "UPDATE indexing_queue "
                    "SET status = 'done', updated_at = :now, error_message = NULL "
                    "WHERE job_id = :jid"
                ),
                {"now": _utcnow(), "jid": job_id},
            )
            db.commit()
        except Exception as exc:
            db.rollback()
            logger.warning("mark_job_done failed for %s: %s", job_id, exc)


def mark_job_failed(job_id: str, error: str, *, attempt_count: int, max_retries: int) -> None:
    now = _utcnow()
    if attempt_count < max_retries:
        delay_s = _backoff_seconds(attempt_count)
        next_attempt = datetime.fromtimestamp(time.time() + delay_s, tz=timezone.utc)
        new_status = STATUS_PENDING
    else:
        next_attempt = now
        new_status = STATUS_FAILED

    with SessionLocal() as db:
        try:
            db.execute(
                text(
                    "UPDATE indexing_queue "
                    "SET status = :status, "
                    "updated_at = :now, "
                    "next_attempt_at = :next_attempt_at, "
                    "error_message = :error_message "
                    "WHERE job_id = :job_id"
                ),
                {
                    "status": new_status,
                    "now": now,
                    "next_attempt_at": next_attempt,
                    "error_message": str(error)[:2000],
                    "job_id": job_id,
                },
            )
            db.commit()
        except Exception as exc:
            db.rollback()
            logger.warning("mark_job_failed failed for %s: %s", job_id, exc)


def queue_stats() -> dict:
    try:
        with SessionLocal() as db:
            rows = db.execute(
                text("SELECT status, COUNT(*) AS cnt FROM indexing_queue GROUP BY status")
            ).mappings().all()
        return {row["status"]: int(row["cnt"]) for row in rows}
    except Exception as exc:
        logger.warning("queue_stats failed: %s", exc)
        return {}


_WORKER_STARTED = False
_WORKER_LOCK = threading.Lock()
_PROCESSING_ENABLED = threading.Event()


def enable_queue_processing() -> None:
    _PROCESSING_ENABLED.set()


def disable_queue_processing() -> None:
    _PROCESSING_ENABLED.clear()


def _document_already_indexed(document_record, *, force: bool) -> bool:
    if force or document_record is None:
        return False

    from backend.core.document_indexing import _verified_vector_entry_count
    from backend.services.document_status import DOCUMENT_STATUS_ACTIVE, normalize_document_status

    normalized_status = normalize_document_status(document_record.embedding_status)
    if normalized_status != DOCUMENT_STATUS_ACTIVE:
        return False
    if int(document_record.chunk_count or 0) <= 0:
        return False
    return _verified_vector_entry_count(document_record.id) > 0


def _worker_loop() -> None:
    from backend.core.document_indexing import delete_document_vectors, index_uploaded_document
    from backend.core.document_lifecycle import _refresh_document_runtime_state, _write_status_fresh_session
    from backend.rag.qdrant_resilience import get_qdrant_resilience
    from backend.services.document_status import (
        DOCUMENT_STATUS_ACTIVE,
        DOCUMENT_STATUS_FAILED,
        DOCUMENT_STATUS_FAILED_TEMP,
        DOCUMENT_STATUS_INDEXING,
    )

    logger.info("IndexingQueue worker started (poll_interval=%ss)", WORKER_POLL_S)

    while True:
        try:
            if not _PROCESSING_ENABLED.is_set():
                time.sleep(min(WORKER_POLL_S, 1.0))
                continue

            if query_traffic_active():
                sleep_s = query_pause_sleep_seconds()
                log_event(
                    "QUEUE_WORKER_PAUSED",
                    reason=query_pause_reason() or "query_active",
                    sleep_s=sleep_s,
                    active_queries=query_active_count(),
                )
                time.sleep(sleep_s)
                continue

            qdrant_resilience = get_qdrant_resilience()
            if qdrant_resilience.circuit_is_open():
                log_event("QUEUE_WORKER_PAUSED", reason="circuit_open", sleep_s=WORKER_POLL_S * 3)
                time.sleep(WORKER_POLL_S * 3)
                continue

            job = claim_next_job()
            if job is None:
                time.sleep(WORKER_POLL_S)
                continue

            payload = json.loads(job.get("payload_json") or "{}")
            request_id = str(payload.get("request_id") or new_ingestion_request_id())
            source = str(payload.get("source") or "queue_worker")
            operation_type = str(payload.get("operation_type") or "index")
            force = bool(payload.get("force"))
            job_id = str(job["job_id"])
            document_id = int(job["document_id"])
            document_hash = str(job.get("document_hash") or "")
            attempt_count = int(job["attempt_count"])
            max_retries = int(job["max_retries"])
            worker_id = threading.current_thread().name

            log_ingestion_trace(
                request_id=request_id,
                document_id=str(document_id),
                document_hash=document_hash,
                operation_type=f"worker_{operation_type}",
                source=source,
                worker_id=worker_id,
                indexing_started=True,
                retry_triggered=attempt_count > 1,
                queued_job_id=job_id,
                attempt_count=attempt_count,
                max_retries=max_retries,
            )

            try:
                with named_database_lock(
                    scope="document-index",
                    resource=str(document_id),
                    timeout_seconds=10.0,
                ):
                    with SessionLocal() as db:
                        document_record = get_document_by_id(document_id, db=db)
                    if document_record is None:
                        raise ValueError(f"Document {document_id} not found in MySQL")

                    filename = str(document_record.filename or "")
                    if _document_already_indexed(document_record, force=force):
                        mark_job_done(job_id)
                        log_ingestion_trace(
                            request_id=request_id,
                            document_id=str(document_id),
                            filename=filename,
                            document_hash=document_hash,
                            operation_type=f"worker_{operation_type}",
                            source=source,
                            worker_id=worker_id,
                            indexing_started=False,
                            indexing_completed=True,
                            insert_skipped=True,
                            skip_reason="already_indexed",
                        )
                        continue

                    _write_status_fresh_session(filename, status=DOCUMENT_STATUS_INDEXING, chunk_count=0)
                    _refresh_document_runtime_state()

                    loaded_documents = load_document_pages_for_processing(
                        document_record,
                        processing_role="management" if (document_record.document_type or "policy") == "policy" else "employee",
                    )
                    chunk_count = index_uploaded_document(loaded_documents)

                    _write_status_fresh_session(
                        filename,
                        status=DOCUMENT_STATUS_ACTIVE,
                        chunk_count=chunk_count,
                    )
                    _refresh_document_runtime_state()
                    mark_job_done(job_id)

                    try:
                        from backend.core.metrics import metrics_collector

                        metrics_collector.record_indexing_success(
                            document_id=str(document_id),
                            chunk_count=chunk_count,
                        )
                    except Exception:
                        pass

                    log_ingestion_trace(
                        request_id=request_id,
                        document_id=str(document_id),
                        filename=filename,
                        document_hash=document_hash,
                        operation_type=f"worker_{operation_type}",
                        source=source,
                        worker_id=worker_id,
                        indexing_completed=True,
                        retry_triggered=attempt_count > 1,
                        chunk_count=chunk_count,
                        queued_job_id=job_id,
                    )
            except Exception as exc:
                is_transient = qdrant_resilience.circuit_is_open() or "circuit" in str(exc).lower()
                fail_status = DOCUMENT_STATUS_FAILED_TEMP if is_transient else DOCUMENT_STATUS_FAILED

                try:
                    with SessionLocal() as db:
                        document_record = get_document_by_id(document_id, db=db)
                    if document_record is not None:
                        _write_status_fresh_session(
                            document_record.filename,
                            status=fail_status,
                            chunk_count=0,
                        )
                except Exception:
                    logger.debug("Could not write failure status for document %s", document_id, exc_info=True)

                try:
                    delete_document_vectors(document_id)
                except Exception:
                    logger.debug("Could not clean partial vectors for document %s", document_id, exc_info=True)

                _refresh_document_runtime_state()
                mark_job_failed(job_id, str(exc), attempt_count=attempt_count, max_retries=max_retries)

                try:
                    from backend.core.metrics import metrics_collector

                    metrics_collector.record_indexing_failure(str(document_id), str(exc))
                except Exception:
                    pass

                log_ingestion_trace(
                    request_id=request_id,
                    document_id=str(document_id),
                    document_hash=document_hash,
                    operation_type=f"worker_{operation_type}",
                    source=source,
                    worker_id=worker_id,
                    indexing_completed=False,
                    retry_triggered=attempt_count > 1,
                    queued_job_id=job_id,
                    error=str(exc),
                    fail_status=fail_status,
                )
        except Exception as loop_exc:
            logger.exception("QUEUE_WORKER_LOOP_ERROR: %s", loop_exc)
            time.sleep(WORKER_POLL_S)


def start_queue_worker() -> None:
    global _WORKER_STARTED
    with _WORKER_LOCK:
        if _WORKER_STARTED:
            return
        _WORKER_STARTED = True

    ensure_queue_schema()
    threading.Thread(
        target=_worker_loop,
        daemon=True,
        name="indexing-queue-worker",
    ).start()
    logger.info("Durable indexing queue worker started.")

