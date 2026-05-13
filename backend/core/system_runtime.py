import logging
import threading
import time

from sqlalchemy import inspect, text

from backend.db import Base, engine, ensure_policy_documents_schema
from backend.rag.bm25_index import ensure_bm25_index_loaded
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_service import list_documents_for_processing
from backend.services.document_status import (
    DOCUMENT_STATUS_FAILED,
    DOCUMENT_STATUS_FAILED_TEMP,
    DOCUMENT_STATUS_INDEXING,
    normalize_document_status,
)
from backend.services.supabase_storage import SupabaseStorageError, has_cached_pdf_list, list_pdfs

from .documents import is_document_job_running, start_document_reindex_job
from .indexing_queue import disable_queue_processing, enable_queue_processing, start_queue_worker
from .query_activity import (
    query_active_count,
    query_pause_reason,
    query_pause_sleep_seconds,
    query_traffic_active,
)
from .rag import VECTOR_COLLECTION_NAME, _validate_vector_integrity, embedding_model_name, get_vector_db, log_event, logger as rag_logger
from .system_sync import synchronize_document_services

logger = logging.getLogger(__name__)

SYSTEM_TABLES = ("users", "chat_history", "policy_documents")
_MAINTENANCE_LOCK = threading.RLock()
_MAINTENANCE_STARTED = False
_STARTUP_LOCK = threading.RLock()
_STARTUP_COMPLETED = False
_STARTUP_STATUS = {}
_SYNC_INTERVAL_SECONDS = 300
_ORPHAN_CLEANUP_INTERVAL_SECONDS = max(_SYNC_INTERVAL_SECONDS, 1800)
_LAST_ORPHAN_CLEANUP_AT = 0.0
_RETRY_LIMIT = 3


def clean_orphan_embeddings(*, force: bool = False):
    global _LAST_ORPHAN_CLEANUP_AT
    if query_traffic_active():
        log_event(
            "ORPHAN_CLEANUP_PAUSED",
            reason=query_pause_reason() or "query_active",
            active_queries=query_active_count(),
        )
        return ()

    now = time.monotonic()
    if not force and _LAST_ORPHAN_CLEANUP_AT:
        if (now - _LAST_ORPHAN_CLEANUP_AT) < _ORPHAN_CLEANUP_INTERVAL_SECONDS:
            return ()

    started = time.perf_counter()
    active_ids = _validate_vector_integrity(cleanup_terminal_statuses=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    _LAST_ORPHAN_CLEANUP_AT = time.monotonic()
    log_event("orphan_embedding_cleaner", active_count=len(active_ids or ()), elapsed_ms=elapsed_ms)
    return active_ids


def retry_failed_indexing_documents(
    *,
    limit: int | None = None,
    min_age_seconds: float = 60.0,
    source: str = "background_retry",
):
    statuses_to_retry = [DOCUMENT_STATUS_FAILED, DOCUMENT_STATUS_FAILED_TEMP, DOCUMENT_STATUS_INDEXING]
    retry_documents = list_documents_for_processing(statuses=statuses_to_retry)
    queued_ids = []
    cutoff_seconds = time.time() - float(min_age_seconds)
    effective_limit = _RETRY_LIMIT if limit is None else limit

    for document in retry_documents:
        if effective_limit is not None and len(queued_ids) >= int(effective_limit):
            break
        if is_document_job_running(document.id):
            continue

        last_processed = getattr(document, "last_processed", None)
        if last_processed is not None and min_age_seconds > 0:
            try:
                if last_processed.timestamp() >= cutoff_seconds:
                    continue
            except Exception:
                pass

        try:
            start_document_reindex_job(
                int(document.id),
                user_id=int(document.uploaded_by or 0),
                request_id=None,
                source=source,
            )
            queued_ids.append(int(document.id))
        except Exception:
            logger.warning("Could not retry indexing for document %s", document.id, exc_info=True)

    log_event("failed_indexing_retry", count=len(queued_ids), document_ids=queued_ids, source=source)
    return queued_ids


def validate_metadata_consistency():
    from backend.db import SessionLocal
    from backend.models import Document

    updated_rows = 0
    with SessionLocal() as session:
        documents = session.query(Document).all()
        for document in documents:
            normalized_status = normalize_document_status(document.embedding_status)
            if document.embedding_status != normalized_status:
                document.embedding_status = normalized_status
                updated_rows += 1
            if not document.original_filename:
                document.original_filename = document.filename or ""
                updated_rows += 1
            if not document.vector_collection:
                document.vector_collection = VECTOR_COLLECTION_NAME
                updated_rows += 1
            if document.chunk_count is None or int(document.chunk_count or 0) < 0:
                document.chunk_count = 0
                updated_rows += 1
        if updated_rows:
            session.commit()

    if updated_rows:
        from .system_sync import _invalidate_runtime_state

        _invalidate_runtime_state()

    log_event("metadata_validator", updated_rows=updated_rows)
    return updated_rows


def validate_system():
    status = {
        "db_ready": False,
        "vector_ready": False,
        "embedding_ready": False,
        "supabase_ready": False,
        "tables_ready": False,
        "missing_tables": [],
        "vector_collection": VECTOR_COLLECTION_NAME,
        "embedding_model": embedding_model_name(),
    }

    try:
        inspector = inspect(engine)
        missing_tables = [table for table in SYSTEM_TABLES if not inspector.has_table(table)]
        status["missing_tables"] = missing_tables
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        status["db_ready"] = True
        status["tables_ready"] = not missing_tables
    except Exception:
        rag_logger.exception("System validation failed for MySQL.")

    try:
        vector_db = get_vector_db()
        try:
            vector_db.get_collection(VECTOR_COLLECTION_NAME)
            status["vector_ready"] = True
        except Exception as exc:
            rag_logger.warning("Qdrant operation failed: %s", exc)
            status["vector_ready"] = False
            rag_logger.exception("System validation failed for Qdrant.")
    except Exception:
        rag_logger.exception("System validation failed for Qdrant.")

    try:
        from backend.rag.vector_store import get_embeddings

        get_embeddings()
        status["embedding_ready"] = True
    except Exception:
        rag_logger.exception("System validation failed for embeddings.")

    try:
        status["supabase_ready"] = has_cached_pdf_list()
    except Exception:
        logger.warning("System validation failed for Supabase storage.")

    return status


def _background_maintenance_loop(*, initial_delay_seconds: float = 0.0):
    if initial_delay_seconds > 0:
        time.sleep(initial_delay_seconds)

    while True:
        cycle_started = time.perf_counter()
        try:
            if query_traffic_active():
                sleep_s = query_pause_sleep_seconds()
                log_event(
                    "BACKGROUND_MAINTENANCE_PAUSED",
                    reason=query_pause_reason() or "query_active",
                    sleep_s=sleep_s,
                    active_queries=query_active_count(),
                )
                time.sleep(sleep_s)
                continue

            synchronize_document_services()
            clean_orphan_embeddings()
            retry_failed_indexing_documents(source="background_retry")
            log_event("background_maintenance_cycle", elapsed_ms=round((time.perf_counter() - cycle_started) * 1000, 2))
        except Exception:
            rag_logger.exception("Background maintenance cycle failed.")
        time.sleep(_SYNC_INTERVAL_SECONDS)


def start_background_maintenance_jobs(*, initial_delay_seconds: float = 0.0):
    global _MAINTENANCE_STARTED
    with _MAINTENANCE_LOCK:
        if _MAINTENANCE_STARTED:
            return
        thread = threading.Thread(
            target=_background_maintenance_loop,
            kwargs={"initial_delay_seconds": float(initial_delay_seconds or 0.0)},
            daemon=True,
            name="document-maintenance",
        )
        thread.start()
        _MAINTENANCE_STARTED = True


def warm_runtime_dependencies():
    global _STARTUP_COMPLETED, _STARTUP_STATUS
    with _STARTUP_LOCK:
        if _STARTUP_COMPLETED:
            return dict(_STARTUP_STATUS)

        startup_status = {
            "db_ready": False,
            "vector_ready": False,
            "embedding_ready": False,
            "sync_ready": False,
            "queue_worker_ready": False,
            "queue_processing_enabled": False,
            "queued_document_count": 0,
            "snapshots_ready": False,
        }

        disable_queue_processing()
        try:
            try:
                ensure_policy_documents_schema()
                Base.metadata.create_all(bind=engine)
                refresh_document_runtime_cache()
                startup_status["db_ready"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: DB initialization failed.", exc_info=True)

            try:
                from backend.rag.qdrant_resilience import get_qdrant_resilience

                get_qdrant_resilience().initialize_collection()
                get_vector_db()
                startup_status["vector_ready"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: Qdrant connect failed.", exc_info=True)

            try:
                from backend.rag.vector_store import get_embeddings

                get_embeddings()
                startup_status["embedding_ready"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: embedding model load failed.", exc_info=True)

            try:
                list_pdfs(force_refresh=True)
            except SupabaseStorageError:
                logger.warning("Runtime warmup: Supabase refresh skipped.")

            try:
                synchronize_document_services()
                startup_status["sync_ready"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: document sync failed.", exc_info=True)

            try:
                clean_orphan_embeddings(force=True)
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: orphan cleanup failed.", exc_info=True)

            try:
                queued = retry_failed_indexing_documents(
                    limit=None,
                    min_age_seconds=0.0,
                    source="startup_retry",
                )
                startup_status["queued_document_count"] = len(queued)
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: retry queue population failed.", exc_info=True)

            try:
                start_queue_worker()
                startup_status["queue_worker_ready"] = True
                enable_queue_processing()
                startup_status["queue_processing_enabled"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: queue worker startup failed.", exc_info=True)

            try:
                from backend.rag.vector_store import get_active_document_ids_snapshot, get_vector_documents_snapshot

                get_active_document_ids_snapshot()
                get_vector_documents_snapshot()
                ensure_bm25_index_loaded(reason="startup")
                startup_status["snapshots_ready"] = True
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: snapshot warmup failed.", exc_info=True)

            start_background_maintenance_jobs(initial_delay_seconds=_SYNC_INTERVAL_SECONDS)
            validation = validate_system()
            log_event("system_validation", **validation)
            log_event(
                "runtime_warmup_ready",
                mode="sequenced",
                queued_document_count=startup_status["queued_document_count"],
                queue_worker_ready=startup_status["queue_worker_ready"],
                queue_processing_enabled=startup_status["queue_processing_enabled"],
            )

            _STARTUP_STATUS = dict(startup_status)
            _STARTUP_COMPLETED = True
            return dict(startup_status)
        except Exception:
            rag_logger.exception("Runtime warmup failed.")
            raise

