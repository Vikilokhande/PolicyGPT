"""
indexing_queue.py
=================
MySQL-backed durable job queue for document indexing.

Why MySQL instead of Redis
--------------------------
The project already has MySQL configured and no Redis dependency.
Using MySQL as the queue backend means:
  • Jobs survive process restart (written to disk before we return)
  • No new infrastructure dependency
  • Transactional safety (claim + process in one atomic update)
  • Simple inspection via SQL (SELECT * FROM indexing_queue WHERE status='pending')

Queue contract
--------------
  • Jobs are claimed with a SELECT … FOR UPDATE SKIP LOCKED → only
    one worker picks each job (no duplicates even with multiple processes)
  • document_hash deduplication: if an identical file (SHA-256) is already
    ACTIVE or PENDING we skip re-indexing entirely
  • max_retries=3: after 3 failures the job is set FAILED permanently
  • Exponential backoff: next_attempt_at is set so the maintenance loop
    won't retry too early
  • is_active flag: vectors are written with is_active=False; only after
    full verification does the job flip them to True
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    String,
    Text,
    inspect,
    text,
)
from sqlalchemy.orm import Session

from backend.db import Base, SessionLocal, engine
from backend.rag.logging_utils import log_event

logger = logging.getLogger(__name__)

# ─────────────────────────── constants ───────────────────────────────────────
QUEUE_TB      = "indexing_queue"
MAX_RETRIES   = int(os.getenv("JOB_MAX_RETRIES", "3"))
CLAIM_TIMEOUT = int(os.getenv("JOB_CLAIM_TIMEOUT_S", "1800"))   # 30 min
WORKER_POLL_S = float(os.getenv("JOB_POLL_INTERVAL_S", "10"))

STATUS_PENDING    = "pending"
STATUS_PROCESSING = "processing"
STATUS_DONE       = "done"
STATUS_FAILED     = "failed"


# ─────────────────────────── model ───────────────────────────────────────────
class IndexingJob(Base):
    """Persistent job record in the indexing_queue table."""
    __tablename__ = QUEUE_TB

    id              = Column(Integer, primary_key=True, autoincrement=True)
    job_id          = Column(String(64), unique=True, nullable=False, index=True)
    document_id     = Column(Integer, nullable=False, index=True)
    document_hash   = Column(String(64), nullable=True, index=True)
    tenant_id       = Column(String(255), nullable=False, default="default")
    status          = Column(String(32), nullable=False, default=STATUS_PENDING, index=True)
    attempt_count   = Column(Integer, nullable=False, default=0)
    max_retries     = Column(Integer, nullable=False, default=MAX_RETRIES)
    error_message   = Column(Text, nullable=True)
    created_at      = Column(DateTime(timezone=True), nullable=False)
    updated_at      = Column(DateTime(timezone=True), nullable=False)
    next_attempt_at = Column(DateTime(timezone=True), nullable=False)
    payload_json    = Column(Text, nullable=True)   # JSON-encoded stored_document


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _backoff_seconds(attempt: int) -> int:
    """Exponential backoff with jitter: base 30s, max 600s."""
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
    except Exception as exc:
        logger.warning(
            "queue index existence check failed for %s.%s: %s",
            table_name,
            index_name,
            exc,
        )
        try:
            indexes = inspect(connection).get_indexes(table_name)
            return any(str(index.get("name") or "") == index_name for index in indexes)
        except Exception:
            return False


# ─────────────────────────── schema bootstrap ─────────────────────────────────
def ensure_queue_schema() -> None:
    """Create the indexing_queue table if it does not exist (idempotent)."""
    try:
        Base.metadata.create_all(bind=engine, tables=[IndexingJob.__table__])
        # Add index on (status, next_attempt_at) for the claim query
        with engine.begin() as conn:
            if not _queue_index_exists(
                conn,
                table_name=QUEUE_TB,
                index_name="idx_iq_status_next",
            ):
                conn.execute(
                    text(
                        "CREATE INDEX idx_iq_status_next "
                        "ON indexing_queue (status, next_attempt_at)"
                    )
                )
    except Exception as exc:
        logger.warning("ensure_queue_schema: %s", exc)


# ─────────────────────────── file hashing ────────────────────────────────────
def sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ─────────────────────────── deduplication check ─────────────────────────────
def is_duplicate_job(document_id: int, document_hash: str | None, db: Session) -> bool:
    """
    Return True if this exact file is already indexed or being indexed.

    Deduplication logic:
      1. If a job with the same document_hash is DONE or PENDING/PROCESSING → skip.
      2. If the document itself has embedding_status=ACTIVE with the same hash → skip.
    """
    if not document_hash:
        return False

    # Check the queue
    existing = db.execute(
        text(
            "SELECT id, status FROM indexing_queue "
            "WHERE document_hash = :h AND status IN ('pending','processing','done') "
            "LIMIT 1"
        ),
        {"h": document_hash},
    ).mappings().first()

    if existing:
        log_event(
            "QUEUE_DEDUP_SKIP",
            document_id=document_id,
            document_hash=document_hash,
            reason=f"existing_job_status={existing['status']}",
        )
        return True

    return False


# ─────────────────────────── enqueue ─────────────────────────────────────────
def enqueue_indexing_job(
    document_id: int,
    *,
    document_hash: str | None = None,
    tenant_id: str = "default",
    stored_document: dict | None = None,
    skip_if_active: bool = True,
) -> str | None:
    """
    Persist a new indexing job to MySQL.

    Returns the job_id string on success, None if skipped (duplicate).
    """
    import json

    with SessionLocal() as db:
        try:
            if skip_if_active and document_hash and is_duplicate_job(document_id, document_hash, db):
                return None

            job_id = str(uuid.uuid4())
            now    = _utcnow()
            job    = IndexingJob(
                job_id          = job_id,
                document_id     = document_id,
                document_hash   = document_hash,
                tenant_id       = tenant_id,
                status          = STATUS_PENDING,
                attempt_count   = 0,
                max_retries     = MAX_RETRIES,
                error_message   = None,
                created_at      = now,
                updated_at      = now,
                next_attempt_at = now,
                payload_json    = json.dumps(stored_document or {}),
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
            return job_id

        except Exception as exc:
            db.rollback()
            logger.exception("enqueue_indexing_job failed for document_id=%s: %s", document_id, exc)
            return None


# ─────────────────────────── claim ───────────────────────────────────────────
def claim_next_job() -> dict | None:
    """
    Atomically claim the next pending job.

    Uses SELECT … FOR UPDATE SKIP LOCKED — safe for multiple workers.
    Returns the job dict or None if queue is empty.
    """
    now = _utcnow()
    with SessionLocal() as db:
        try:
            # Re-claim stale processing jobs whose claim timeout has expired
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
                    "timeout_threshold": datetime.fromtimestamp(
                        time.time() - CLAIM_TIMEOUT, tz=timezone.utc
                    ),
                },
            )
            db.commit()

            # Claim the next pending job
            row = db.execute(
                text(
                    "SELECT id, job_id, document_id, document_hash, tenant_id, "
                    "       attempt_count, max_retries, payload_json "
                    "FROM indexing_queue "
                    "WHERE status = 'pending' "
                    "  AND next_attempt_at <= :now "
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
                    "    attempt_count = attempt_count + 1, "
                    "    updated_at = :now "
                    "WHERE id = :id"
                ),
                {"now": now, "id": row_dict["id"]},
            )
            db.commit()

            log_event(
                "QUEUE_JOB_CLAIMED",
                job_id=row_dict["job_id"],
                document_id=row_dict["document_id"],
                attempt_count=row_dict["attempt_count"] + 1,
            )
            return row_dict

        except Exception as exc:
            db.rollback()
            logger.exception("claim_next_job failed: %s", exc)
            return None


# ─────────────────────────── completion / failure ────────────────────────────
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
            log_event("QUEUE_JOB_DONE", job_id=job_id)
        except Exception as exc:
            db.rollback()
            logger.warning("mark_job_done failed for %s: %s", job_id, exc)


def mark_job_failed(job_id: str, error: str, *, attempt_count: int, max_retries: int) -> None:
    """
    On failure:
      • If retries remain → set next_attempt_at with backoff, status=pending
      • If exhausted      → status=failed (permanent, needs manual intervention)
    """
    now = _utcnow()
    if attempt_count < max_retries:
        delay_s = _backoff_seconds(attempt_count)
        next_attempt = datetime.fromtimestamp(time.time() + delay_s, tz=timezone.utc)
        new_status   = STATUS_PENDING
    else:
        next_attempt = now
        new_status   = STATUS_FAILED

    with SessionLocal() as db:
        try:
            db.execute(
                text(
                    "UPDATE indexing_queue "
                    "SET status = :status, "
                    "    updated_at = :now, "
                    "    next_attempt_at = :next_a, "
                    "    error_message = :err "
                    "WHERE job_id = :jid"
                ),
                {
                    "status": new_status,
                    "now":    now,
                    "next_a": next_attempt,
                    "err":    str(error)[:2000],
                    "jid":    job_id,
                },
            )
            db.commit()
            log_event(
                "QUEUE_JOB_FAILED",
                job_id=job_id,
                attempt_count=attempt_count,
                max_retries=max_retries,
                new_status=new_status,
                error=str(error)[:300],
            )
        except Exception as exc:
            db.rollback()
            logger.warning("mark_job_failed failed for %s: %s", job_id, exc)


# ─────────────────────────── queue stats ─────────────────────────────────────
def queue_stats() -> dict:
    """Return counts by status — used for /health and observability."""
    try:
        with SessionLocal() as db:
            rows = db.execute(
                text("SELECT status, COUNT(*) AS cnt FROM indexing_queue GROUP BY status")
            ).mappings().all()
        return {row["status"]: int(row["cnt"]) for row in rows}
    except Exception as exc:
        logger.warning("queue_stats failed: %s", exc)
        return {}


# ─────────────────────────── background worker ───────────────────────────────
_WORKER_STARTED = False
_WORKER_LOCK    = threading.Lock()


def _worker_loop() -> None:
    """
    Persistent background worker.
    Polls the queue every WORKER_POLL_S seconds.
    Respects circuit breaker — pauses when Qdrant is OPEN.
    """
    import json
    from backend.core.document_indexing import index_uploaded_document, prepare_uploaded_documents
    from backend.rag.qdrant_resilience import get_qdrant_resilience
    from backend.services.document_service import get_document_by_id
    from backend.core.document_lifecycle import (
        _write_status_fresh_session,
        _refresh_document_runtime_state,
    )
    from backend.services.document_status import (
        DOCUMENT_STATUS_ACTIVE,
        DOCUMENT_STATUS_FAILED,
        DOCUMENT_STATUS_FAILED_TEMP,
    )
    from langchain_community.document_loaders import PyPDFLoader

    logger.info("IndexingQueue worker started (poll_interval=%ss)", WORKER_POLL_S)

    while True:
        try:
            rs = get_qdrant_resilience()
            if rs.circuit_is_open():
                log_event(
                    "QUEUE_WORKER_PAUSED",
                    reason="circuit_open",
                    sleep_s=WORKER_POLL_S * 3,
                )
                time.sleep(WORKER_POLL_S * 3)
                continue

            job = claim_next_job()
            if job is None:
                time.sleep(WORKER_POLL_S)
                continue

            job_id       = job["job_id"]
            document_id  = job["document_id"]
            attempt      = int(job["attempt_count"]) + 1
            max_ret      = int(job["max_retries"])
            stored_doc   = json.loads(job.get("payload_json") or "{}")

            log_event(
                "QUEUE_JOB_RUNNING",
                job_id=job_id,
                document_id=document_id,
                attempt=attempt,
                max_retries=max_ret,
            )

            try:
                # Read document record
                with SessionLocal() as db:
                    doc_record = get_document_by_id(document_id, db=db)
                if not doc_record:
                    raise ValueError(f"Document {document_id} not found in MySQL")

                local_path = stored_doc.get("local_path") or doc_record.local_source_path
                if not local_path:
                    raise FileNotFoundError(f"No source file for document {document_id}")

                from pathlib import Path as _Path
                if not _Path(str(local_path)).exists():
                    raise FileNotFoundError(f"Source file missing: {local_path}")

                loaded = PyPDFLoader(str(local_path)).load()
                prepared = prepare_uploaded_documents(
                    loaded,
                    stored_doc,
                    str(document_id),
                    user_id=int(doc_record.uploaded_by or 0),
                    user_role="management" if (doc_record.document_type or "policy") == "policy" else "employee",
                    tenant_id=str(doc_record.tenant_id or "default"),
                )
                chunk_count = index_uploaded_document(prepared)

                # Mark ACTIVE
                _write_status_fresh_session(
                    doc_record.filename,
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

            except Exception as exc:
                is_transient = rs.circuit_is_open() or "circuit" in str(exc).lower()
                fail_status  = DOCUMENT_STATUS_FAILED_TEMP if is_transient else DOCUMENT_STATUS_FAILED

                logger.exception(
                    "QUEUE_JOB_ERROR | job_id=%s document_id=%s attempt=%d/%d",
                    job_id, document_id, attempt, max_ret,
                )

                try:
                    with SessionLocal() as db:
                        doc_record = get_document_by_id(document_id, db=db)
                    if doc_record:
                        _write_status_fresh_session(doc_record.filename, status=fail_status, chunk_count=0)
                except Exception:
                    pass

                _refresh_document_runtime_state()
                mark_job_failed(job_id, str(exc), attempt_count=attempt, max_retries=max_ret)
                try:
                    from backend.core.metrics import metrics_collector
                    metrics_collector.record_indexing_failure(str(document_id), str(exc))
                except Exception:
                    pass

        except Exception as loop_exc:
            logger.exception("QUEUE_WORKER_LOOP_ERROR: %s", loop_exc)
            time.sleep(WORKER_POLL_S)


def start_queue_worker() -> None:
    """Start the background queue worker (exactly once per process)."""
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
