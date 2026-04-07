import logging
from pathlib import Path

from sqlalchemy import inspect, text

from backend.db import SessionLocal, engine
from backend.models import Document
from backend.services.document_loader import cleanup_file
from backend.services.document_service import has_pending_documents
from backend.services.supabase_storage import SupabaseStorageError, list_pdfs
from backend.services.vector_context import sync_document_contexts, unregister_document_context
from backend.rag.vector_store import get_vector_documents_snapshot

from .rag import (
    _validate_vector_integrity,
    VECTOR_COLLECTION_NAME,
    bump_vector_cache_version,
    invalidate_vector_integrity_cache,
    embedding_model_name,
    get_embeddings,
    get_policy_chunks,
    get_vector_db,
    log_event,
    logger as rag_logger,
    rebuild_vector_db,
)

logger = logging.getLogger(__name__)
SYSTEM_TABLES = ("users", "chat_history", "policy_documents")


def _supabase_pdf_names():
    try:
        items = list_pdfs()
    except SupabaseStorageError:
        raise

    resolved_names = set()

    for item in items or []:
        name = ""
        if isinstance(item, dict):
            name = (
                item.get("name")
                or item.get("filename")
                or item.get("path")
                or item.get("Key")
                or ""
            )
        else:
            name = getattr(item, "name", None) or str(item or "")

        normalized_name = Path(str(name or "")).name.strip()
        if normalized_name.lower().endswith(".pdf"):
            resolved_names.add(normalized_name)

    return resolved_names


def synchronize_document_services():
    from .documents import delete_document_vectors

    supabase_names = None
    try:
        supabase_names = _supabase_pdf_names()
    except SupabaseStorageError:
        logger.warning("Startup document synchronization skipped Supabase comparison.")

    runtime_contexts = {}
    removed_documents = []
    metadata_changed = False

    with SessionLocal() as session:
        documents = session.query(Document).all()

        for document in documents:
            document_id = str(document.id)
            if (document.storage_backend or "").strip().lower() != "supabase":
                runtime_contexts[document_id] = {
                    "filename": document.filename or "",
                    "original_filename": document.original_filename or "",
                    "document_scope": document.document_type or "policy",
                    "user_id": document.uploaded_by if document.document_type != "policy" else "",
                }
                continue

            if supabase_names is None:
                runtime_contexts[document_id] = {
                    "filename": document.filename or "",
                    "original_filename": document.original_filename or "",
                    "document_scope": document.document_type or "policy",
                    "user_id": document.uploaded_by if document.document_type != "policy" else "",
                }
                continue

            file_present = bool((document.filename or "").strip() and document.filename in supabase_names)
            if file_present:
                runtime_contexts[document_id] = {
                    "filename": document.filename or "",
                    "original_filename": document.original_filename or "",
                    "document_scope": document.document_type or "policy",
                    "user_id": document.uploaded_by if document.document_type != "policy" else "",
                }
                continue

            removed_documents.append(
                {
                    "document_id": document_id,
                    "filename": document.filename or "",
                    "local_source_path": document.local_source_path or "",
                }
            )
            session.delete(document)
            metadata_changed = True

        if metadata_changed:
            session.commit()

    context_changed = sync_document_contexts(runtime_contexts)
    if context_changed:
        log_event("document_context_synchronized", count=len(runtime_contexts))

    for removed_document in removed_documents:
        document_id = removed_document["document_id"]
        filename = removed_document["filename"]
        local_source_path = removed_document["local_source_path"]

        if local_source_path:
            cleanup_file(local_source_path)

        try:
            delete_document_vectors(document_id)
        except Exception:
            logger.warning(
                "Could not remove vectors for metadata/storage mismatch on document %s.",
                document_id,
                exc_info=True,
            )
        try:
            unregister_document_context(document_id)
        except Exception:
            logger.warning(
                "Could not remove runtime context for storage-missing document %s.",
                document_id,
                exc_info=True,
            )
        log_event(
            "document_storage_mismatch",
            document_id=document_id,
            filename=filename,
            action="deleted_metadata_vectors_and_context",
        )

    if metadata_changed or removed_documents or context_changed:
        get_policy_chunks.cache_clear()
        invalidate_vector_integrity_cache()
        bump_vector_cache_version()

    return frozenset(runtime_contexts.keys())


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
        get_embeddings()
        status["embedding_ready"] = True
    except Exception:
        rag_logger.exception("System validation failed for embeddings.")

    try:
        list_pdfs()
        status["supabase_ready"] = True
    except SupabaseStorageError:
        logger.warning("System validation failed for Supabase storage.")
    except Exception:
        rag_logger.exception("Unexpected Supabase validation failure.")

    return status


def warm_runtime_dependencies():
    try:
        validation = validate_system()
        log_event("system_validation", **validation)
        get_embeddings()
        synchronize_document_services()
        pending_documents = has_pending_documents()
        if pending_documents:
            logger.info("Pending document embeddings detected. Rebuilding vector database.")
            get_policy_chunks.cache_clear()
            get_vector_db.cache_clear()
            rebuild_vector_db()
        else:
            get_vector_db()

        _validate_vector_integrity()
        get_vector_documents_snapshot()
        log_event(
            "runtime_warmup_ready",
            mode="vector-only",
            source_loading_skipped=not pending_documents,
            snapshot_warmed=True,
        )
    except Exception:
        rag_logger.exception("Runtime warmup failed.")
