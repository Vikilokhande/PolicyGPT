import logging

from sqlalchemy import inspect, text

from backend.db import engine
from backend.services.document_service import has_pending_documents
from backend.services.supabase_storage import SupabaseStorageError, list_pdfs

from .rag import (
    VECTOR_COLLECTION_NAME,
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
        if has_pending_documents():
            logger.info("Pending document embeddings detected. Rebuilding vector database.")
            get_policy_chunks.cache_clear()
            get_vector_db.cache_clear()
            rebuild_vector_db()
        else:
            get_policy_chunks()
            get_vector_db()
    except Exception:
        rag_logger.exception("Runtime warmup failed.")
