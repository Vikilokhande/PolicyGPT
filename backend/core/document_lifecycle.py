import logging

from backend.db import SessionLocal
from backend.pdf_utils import load_document_pages_for_processing
from backend.rag.rag_cache_version import bump_vector_cache_version
from backend.rag.vector_store import embedding_model_name
from backend.services.document_loader import cleanup_file
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_service import (
    delete_document_record,
    get_document_by_id,
    update_embedding_result,
)
from backend.services.document_status import (
    DOCUMENT_STATUS_ACTIVE,
    DOCUMENT_STATUS_DELETING,
    DOCUMENT_STATUS_FAILED,
    DOCUMENT_STATUS_INDEXING,
    normalize_document_status,
    public_document_status,
)
from backend.services.storage_adapter import delete_document_asset
from backend.services.vector_context import unregister_document_context

from .document_indexing import (
    _verified_vector_entry_count,
    delete_document_vectors,
    index_uploaded_document,
)

logger = logging.getLogger(__name__)
VECTOR_COLLECTION_NAME = "docktalk_assistant"


def _refresh_document_runtime_state():
    bump_vector_cache_version()
    refresh_document_runtime_cache()


def _cleanup_failed_document_state(document_record, stored_document: dict):
    local_path = stored_document.get("local_path")
    if local_path:
        cleanup_file(local_path)

    stored_filename = stored_document.get("stored_filename")
    if stored_filename:
        try:
            delete_document_asset(
                storage_backend=stored_document.get("storage_backend") or "local",
                file_name=stored_filename,
                local_source_path=stored_document.get("local_path") or "",
            )
        except Exception:
            logger.warning(
                "Could not remove failed uploaded file %s from backing storage.",
                stored_filename,
                exc_info=True,
            )

    try:
        delete_document_vectors(document_record.id)
    except Exception:
        logger.warning("Could not fully remove vectors for failed document %s.", document_record.id, exc_info=True)

    try:
        unregister_document_context(document_record.id)
    except Exception:
        logger.warning("Could not remove runtime context for failed document %s.", document_record.id, exc_info=True)


def delete_document_everywhere(document_id: int | str):
    with SessionLocal() as session:
        document_record = get_document_by_id(document_id, db=session)
        if not document_record:
            return None

        normalized_document_id = str(document_record.id)
        local_source_path = str(document_record.local_source_path or "")
        stored_filename = str(document_record.filename or "")
        storage_backend = str(document_record.storage_backend or "").strip().lower()

        update_embedding_result(document_record.filename, embedding_status=DOCUMENT_STATUS_DELETING, db=session)
        session.commit()
        _refresh_document_runtime_state()

        cleanup_errors = []
        try:
            if local_source_path:
                cleanup_file(local_source_path)
        except Exception as exc:
            cleanup_errors.append(f"local:{exc}")

        if stored_filename:
            try:
                delete_document_asset(
                    storage_backend=storage_backend or "local",
                    file_name=stored_filename,
                    local_source_path=local_source_path,
                )
            except Exception as exc:
                cleanup_errors.append(f"storage:{exc}")

        try:
            delete_document_vectors(normalized_document_id)
        except Exception as exc:
            cleanup_errors.append(f"vectors:{exc}")

        try:
            unregister_document_context(normalized_document_id)
        except Exception as exc:
            cleanup_errors.append(f"context:{exc}")

        _refresh_document_runtime_state()
        if cleanup_errors:
            logger.warning("Deferred deletion required for document %s: %s", normalized_document_id, cleanup_errors)
            raise RuntimeError("; ".join(cleanup_errors))

        delete_document_record(normalized_document_id, db=session)
        session.commit()
        _refresh_document_runtime_state()
        return document_record


def serialize_document(document):
    return {
        "document_id": str(document.id),
        "filename": document.original_filename or document.filename,
        "stored_filename": document.filename,
        "source_link": document.url or "",
        "embedding_status": public_document_status(document.embedding_status),
        "chunk_count": document.chunk_count,
        "vector_collection": document.vector_collection or VECTOR_COLLECTION_NAME,
        "embedding_model": document.embedding_model or embedding_model_name(),
        "document_type": document.document_type,
        "file_size": document.file_size or 0,
        "uploaded_by": document.uploaded_by,
        "upload_date": document.upload_date.isoformat() if document.upload_date else None,
    }


def _document_processing_role(document_record) -> str:
    return "management" if (document_record.document_type or "policy") == "policy" else "employee"


def _document_display_name(document_record) -> str:
    return str(
        getattr(document_record, "original_filename", None)
        or getattr(document_record, "filename", None)
        or ""
    ).strip()


def _is_document_already_indexed(document_record) -> bool:
    if document_record is None:
        return False
    if normalize_document_status(document_record.embedding_status) != DOCUMENT_STATUS_ACTIVE:
        return False
    if int(document_record.chunk_count or 0) <= 0:
        return False
    return _verified_vector_entry_count(document_record.id) > 0


def reindex_document_now(document_id: int, *, user_id: int = 0, force: bool = False):
    with SessionLocal() as session:
        document_record = get_document_by_id(document_id, db=session)
        if not document_record:
            raise ValueError(f"Document {document_id} was not found.")

        document_name = _document_display_name(document_record)
        if not force and _is_document_already_indexed(document_record):
            return {
                "document_id": int(document_record.id),
                "document_name": document_name,
                "chunk_count": int(document_record.chunk_count or 0),
                "skipped": True,
            }

        try:
            update_embedding_result(
                document_record.filename,
                embedding_status=DOCUMENT_STATUS_INDEXING,
                chunk_count=0,
                vector_collection=VECTOR_COLLECTION_NAME,
                db=session,
            )
            session.commit()
            _refresh_document_runtime_state()

            prepared_documents = load_document_pages_for_processing(
                document_record,
                processing_role=_document_processing_role(document_record),
            )
            chunk_count = index_uploaded_document(prepared_documents)
            update_embedding_result(
                document_record.filename,
                embedding_status=DOCUMENT_STATUS_ACTIVE,
                chunk_count=chunk_count,
                embedding_model=embedding_model_name(),
                vector_collection=VECTOR_COLLECTION_NAME,
                db=session,
            )
            session.commit()
            _refresh_document_runtime_state()
            session.refresh(document_record)
            return {
                "document_id": int(document_record.id),
                "document_name": document_name,
                "chunk_count": int(chunk_count),
                "skipped": False,
            }
        except Exception:
            session.rollback()
            logger.exception("Reindex failed for document %s", document_id)
            try:
                delete_document_vectors(document_record.id)
            except Exception:
                logger.warning(
                    "Could not fully remove vectors after reindex failure for document %s.",
                    document_record.id,
                    exc_info=True,
                )
            update_embedding_result(
                document_record.filename,
                embedding_status=DOCUMENT_STATUS_FAILED,
                chunk_count=0,
                vector_collection=VECTOR_COLLECTION_NAME,
                db=session,
            )
            session.commit()
            _refresh_document_runtime_state()
            raise


__all__ = [
    "_cleanup_failed_document_state",
    "_document_display_name",
    "_document_processing_role",
    "delete_document_everywhere",
    "reindex_document_now",
    "serialize_document",
]
