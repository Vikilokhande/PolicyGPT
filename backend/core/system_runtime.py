import logging
import threading
import time

from sqlalchemy import inspect, text

from backend.db import engine
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_service import has_pending_documents, list_documents_for_processing
from backend.services.document_status import DOCUMENT_STATUS_FAILED, DOCUMENT_STATUS_INDEXING, normalize_document_status
from backend.services.supabase_storage import SupabaseStorageError, has_cached_pdf_list, list_pdfs

from .documents import is_document_job_running, start_document_reindex_job
from .rag import VECTOR_COLLECTION_NAME, _validate_vector_integrity, embedding_model_name, get_vector_db, log_event, logger as rag_logger
from .system_sync import synchronize_document_services
from backend.services.document_status import (
    DOCUMENT_STATUS_FAILED,
    DOCUMENT_STATUS_FAILED_TEMP,
    DOCUMENT_STATUS_INDEXING,
    RETRYABLE_DOCUMENT_STATUSES,
    normalize_document_status,
)

logger = logging.getLogger(__name__)
SYSTEM_TABLES = ("users", "chat_history", "policy_documents")
_MAINTENANCE_LOCK = threading.RLock()
_MAINTENANCE_STARTED = False
_SYNC_INTERVAL_SECONDS = 300
# Max documents to queue per maintenance cycle (prevents stampede on 100s of docs)
_RETRY_LIMIT = 3



def clean_orphan_embeddings():
    started = time.perf_counter()
    active_ids = _validate_vector_integrity(cleanup_terminal_statuses=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    log_event("orphan_embedding_cleaner", active_count=len(active_ids or ()), elapsed_ms=elapsed_ms)
    log_event("ORPHAN_EMBEDDING_CLEANER", active_count=len(active_ids or ()), elapsed_ms=elapsed_ms)
    return active_ids


def retry_failed_indexing_documents():
    # Retry FAILED, FAILED_TEMP, and stale INDEXING documents
    statuses_to_retry = [DOCUMENT_STATUS_FAILED, DOCUMENT_STATUS_FAILED_TEMP, DOCUMENT_STATUS_INDEXING]
    retry_documents = list_documents_for_processing(statuses=statuses_to_retry)
    queued_ids = []
    cutoff_seconds = time.time() - 60.0

    for document in retry_documents:
        if len(queued_ids) >= _RETRY_LIMIT:
            break
        if is_document_job_running(document.id):
            continue

        last_processed = getattr(document, "last_processed", None)
        if last_processed is not None:
            try:
                if last_processed.timestamp() >= cutoff_seconds:
                    continue
            except Exception:
                pass

        try:
            start_document_reindex_job(int(document.id), user_id=int(document.uploaded_by or 0))
            queued_ids.append(int(document.id))
        except Exception:
            logger.warning("Could not retry indexing for document %s", document.id, exc_info=True)

    log_event("failed_indexing_retry", count=len(queued_ids), document_ids=queued_ids)
    log_event("FAILED_INDEXING_RETRY", count=len(queued_ids), document_ids=queued_ids)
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
    log_event("METADATA_VALIDATOR", updated_rows=updated_rows)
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
        except Exception as e:
            rag_logger.warning(f"Qdrant operation failed: {str(e)}")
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


def _background_maintenance_loop():
    while True:
        cycle_started = time.perf_counter()
        try:
            synchronize_document_services()
            clean_orphan_embeddings()
            validate_metadata_consistency()
            retry_failed_indexing_documents()
            log_event("background_maintenance_cycle", elapsed_ms=round((time.perf_counter() - cycle_started) * 1000, 2))
        except Exception:
            rag_logger.exception("Background maintenance cycle failed.")
        time.sleep(_SYNC_INTERVAL_SECONDS)


def start_background_maintenance_jobs():
    global _MAINTENANCE_STARTED
    with _MAINTENANCE_LOCK:
        if _MAINTENANCE_STARTED:
            return
        thread = threading.Thread(target=_background_maintenance_loop, daemon=True)
        thread.start()
        _MAINTENANCE_STARTED = True


def warm_runtime_dependencies():
    """
    Non-blocking startup warmup.

    Critical path (synchronous, fast):
      • DB schema init
      • document runtime cache refresh

    Heavy work (async, daemon thread):
      • Supabase PDF list refresh
      • Qdrant collection check
      • Document sync
      • Snapshot warmup
      • Pending reindex queue

    The API is ready to accept requests before the daemon thread finishes.
    Qdrant being unavailable at startup no longer crashes the app.
    """
    # Fast synchronous setup
    try:
        refresh_document_runtime_cache()
    except Exception:
        rag_logger.warning("warm_runtime_dependencies: cache refresh failed (non-fatal).")

    def _async_warmup():
        try:
            try:
                list_pdfs(force_refresh=True)
            except SupabaseStorageError:
                logger.warning("Runtime warmup: Supabase refresh skipped.")

            validation = validate_system()
            log_event("system_validation", **validation)

            from backend.rag.vector_store import get_embeddings, get_vector_documents_snapshot

            try:
                get_embeddings()
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: embedding model load failed.")

            try:
                synchronize_document_services()
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: document sync failed.", exc_info=True)

            try:
                get_vector_db()
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: Qdrant connect failed (non-fatal).")

            try:
                pending_documents = has_pending_documents()
                if pending_documents:
                    logger.info("Pending document embeddings detected. Queuing incremental reindex.")
                    retry_failed_indexing_documents()
            except Exception:
                rag_logger.warning("warm_runtime_dependencies: pending check failed.", exc_info=True)

            try:
                clean_orphan_embeddings()
            except Exception:
                pass

            try:
                validate_metadata_consistency()
            except Exception:
                pass

            try:
                get_vector_documents_snapshot()
            except Exception:
                pass

            start_background_maintenance_jobs()
            log_event(
                "runtime_warmup_ready",
                mode="async",
                snapshot_warmed=True,
            )
        except Exception:
            rag_logger.exception("Async runtime warmup failed.")

    threading.Thread(target=_async_warmup, daemon=True, name="warmup").start()
