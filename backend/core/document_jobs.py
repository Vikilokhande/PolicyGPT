import logging
import threading
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from backend.db import SessionLocal
from backend.services.document_loader import cleanup_file
from backend.services.document_service import get_document_by_id, update_embedding_result
from backend.services.document_status import (
    DOCUMENT_STATUS_ACTIVE,
    DOCUMENT_STATUS_FAILED,
    DOCUMENT_STATUS_INDEXING,
)

from .document_indexing import index_uploaded_document, prepare_uploaded_documents
from .document_lifecycle import (
    VECTOR_COLLECTION_NAME,
    _cleanup_failed_document_state,
    _document_display_name,
    reindex_document_now,
)

logger = logging.getLogger(__name__)
_DOCUMENT_JOB_LOCK = threading.RLock()
_RUNNING_DOCUMENT_JOBS = set()


def _invalidate_document_lifecycle_caches():
    from backend.services.document_runtime_cache import refresh_document_runtime_cache
    from backend.rag.rag_cache_version import bump_vector_cache_version

    bump_vector_cache_version()
    refresh_document_runtime_cache()


def _begin_document_job(document_id: int | str, job_name: str) -> bool:
    normalized_document_id = str(document_id or "").strip()
    if not normalized_document_id:
        return False

    with _DOCUMENT_JOB_LOCK:
        job_key = (normalized_document_id, str(job_name or "job"))
        if job_key in _RUNNING_DOCUMENT_JOBS:
            return False
        _RUNNING_DOCUMENT_JOBS.add(job_key)
        return True


def _finish_document_job(document_id: int | str, job_name: str):
    normalized_document_id = str(document_id or "").strip()
    if not normalized_document_id:
        return
    with _DOCUMENT_JOB_LOCK:
        _RUNNING_DOCUMENT_JOBS.discard((normalized_document_id, str(job_name or "job")))


def is_document_job_running(document_id: int | str) -> bool:
    normalized_document_id = str(document_id or "").strip()
    if not normalized_document_id:
        return False
    with _DOCUMENT_JOB_LOCK:
        return any(job_document_id == normalized_document_id for job_document_id, _job_name in _RUNNING_DOCUMENT_JOBS)


def start_document_embedding_job(
    document_id: int,
    user_id: int,
    user_role: str,
    stored_document: dict,
    *,
    rollback_metadata_on_failure: bool = False,
):
    if not _begin_document_job(document_id, "embed"):
        return

    def runner():
        local_path = Path(stored_document["local_path"])
        with SessionLocal() as session:
            document_record = get_document_by_id(document_id, db=session)

            try:
                if not document_record:
                    logger.error("Embedding job skipped because document %s was not found.", document_id)
                    return

                update_embedding_result(
                    document_record.filename,
                    embedding_status=DOCUMENT_STATUS_INDEXING,
                    vector_collection=VECTOR_COLLECTION_NAME,
                    db=session,
                )
                session.commit()
                _invalidate_document_lifecycle_caches()

                loaded_documents = PyPDFLoader(str(local_path)).load()
                if not loaded_documents:
                    raise ValueError("Uploaded PDF has no readable text.")

                prepared_documents = prepare_uploaded_documents(
                    loaded_documents,
                    stored_document,
                    str(document_record.id),
                    user_id=user_id,
                    user_role=user_role,
                )
                chunk_count = index_uploaded_document(prepared_documents)
                from backend.rag.vector_store import embedding_model_name

                update_embedding_result(
                    document_record.filename,
                    embedding_status=DOCUMENT_STATUS_INDEXING if chunk_count <= 0 else DOCUMENT_STATUS_ACTIVE,
                    chunk_count=chunk_count,
                    embedding_model=embedding_model_name(),
                    vector_collection=VECTOR_COLLECTION_NAME,
                    db=session,
                )
                session.commit()
                _invalidate_document_lifecycle_caches()
                session.refresh(document_record)
            except Exception:
                session.rollback()
                logger.exception("Embedding failed for document %s", document_id)
                if document_record is not None:
                    from .document_indexing import delete_document_vectors

                    try:
                        delete_document_vectors(document_record.id)
                    except Exception:
                        logger.warning(
                            "Could not fully remove vectors after embedding failure for document %s.",
                            document_record.id,
                            exc_info=True,
                        )
                    if rollback_metadata_on_failure:
                        _cleanup_failed_document_state(document_record, stored_document)
                    else:
                        update_embedding_result(
                            document_record.filename,
                            embedding_status=DOCUMENT_STATUS_FAILED,
                            chunk_count=0,
                            vector_collection=VECTOR_COLLECTION_NAME,
                            db=session,
                        )
                        session.commit()
                        _invalidate_document_lifecycle_caches()
            finally:
                if stored_document.get("should_cleanup_local"):
                    cleanup_file(local_path)
                _finish_document_job(document_id, "embed")

    threading.Thread(target=runner, daemon=True).start()


def start_document_reindex_job(document_id: int, *, user_id: int, force: bool = False):
    if not _begin_document_job(document_id, "reindex"):
        return

    def runner():
        try:
            reindex_document_now(document_id, user_id=user_id, force=force)
        finally:
            _finish_document_job(document_id, "reindex")

    threading.Thread(target=runner, daemon=True).start()


__all__ = [
    "is_document_job_running",
    "start_document_embedding_job",
    "start_document_reindex_job",
]
