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

logger = logging.getLogger(__name__)
SYSTEM_TABLES = ("users", "chat_history", "policy_documents")
_MAINTENANCE_LOCK = threading.RLock()
_MAINTENANCE_STARTED = False
_SYNC_INTERVAL_SECONDS = 300
_RETRY_LIMIT = 2


def clean_orphan_embeddings():
    started = time.perf_counter()
    active_ids = _validate_vector_integrity(cleanup_terminal_statuses=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    log_event("orphan_embedding_cleaner", active_count=len(active_ids or ()), elapsed_ms=elapsed_ms)
    log_event("ORPHAN_EMBEDDING_CLEANER", active_count=len(active_ids or ()), elapsed_ms=elapsed_ms)
    return active_ids


def retry_failed_indexing_documents():
    retry_documents = list_documents_for_processing(statuses=[DOCUMENT_STATUS_FAILED, DOCUMENT_STATUS_INDEXING])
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
        vector_db._collection.count()
        status["vector_ready"] = True
    except Exception:
        rag_logger.exception("System validation failed for Chroma.")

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
    try:
        try:
            list_pdfs(force_refresh=True)
        except SupabaseStorageError:
            logger.warning("Runtime warmup skipped forced Supabase refresh; continuing with cached metadata.")
        validation = validate_system()
        log_event("system_validation", **validation)
        from backend.rag.vector_store import get_embeddings, get_vector_documents_snapshot, rebuild_vector_db

        get_embeddings()
        refresh_document_runtime_cache()
        synchronize_document_services()
        pending_documents = has_pending_documents()
        if pending_documents:
            logger.info("Pending document embeddings detected. Rebuilding vector database.")
            from .rag import get_policy_chunks

            get_policy_chunks.cache_clear()
            get_vector_db.cache_clear()
            rebuild_vector_db()
        else:
            get_vector_db()

        clean_orphan_embeddings()
        validate_metadata_consistency()
        retry_failed_indexing_documents()
        get_vector_documents_snapshot()
        start_background_maintenance_jobs()
        log_event(
            "runtime_warmup_ready",
            mode="vector-only",
            source_loading_skipped=not pending_documents,
            snapshot_warmed=True,
        )
    except Exception:
        rag_logger.exception("Runtime warmup failed.")
