import logging
import threading
import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from backend.db import SessionLocal
from backend.pdf_utils import load_document_pages_for_processing
from backend.services.document_loader import cleanup_file
from backend.services.document_service import delete_document_record, get_document_by_id, update_embedding_result
from backend.services.supabase_storage import delete_pdf
from backend.services.vector_context import unregister_document_context

from .rag import (
    VECTOR_COLLECTION_NAME,
    bump_vector_cache_version,
    embedding_model_name,
    get_vector_db,
    invalidate_vector_integrity_cache,
    log_event,
    normalize_document_id,
    normalize_role,
    persist_vector_db,
    split_policy_documents,
)

logger = logging.getLogger(__name__)


def prepare_uploaded_documents(
    raw_documents,
    stored_document,
    document_id: str,
    *,
    user_id: int,
    user_role: str,
):
    normalized_role = normalize_role(user_role)
    access = "management" if normalized_role == "management" else "employee"
    document_scope = "policy" if normalized_role == "management" else "user_upload"

    for page in raw_documents:
        page.metadata["source"] = stored_document["stored_filename"]
        page.metadata["source_name"] = stored_document["original_filename"]
        page.metadata["filename"] = stored_document["stored_filename"]
        page.metadata["document_id"] = document_id
        page.metadata["document_filename"] = stored_document["stored_filename"]
        page.metadata["user_id"] = str(user_id) if document_scope == "user_upload" else ""
        page.metadata["uploaded_by"] = str(user_id)
        page.metadata["document_scope"] = document_scope
        page.metadata["document_type"] = "policy" if document_scope == "policy" else "user_upload"
        page.metadata["access"] = access
        page.metadata["source_url"] = stored_document.get("public_url") or ""

    return raw_documents


def _delete_vectors_for_document(vector_db, document_id: int | str):
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return normalized_document_id

    try:
        vector_db._collection.delete(where={"document_id": normalized_document_id})
        return normalized_document_id
    except Exception:
        logger.warning(
            "Filtered vector delete failed for document %s; retrying by explicit ids.",
            normalized_document_id,
            exc_info=True,
        )

    try:
        records = vector_db._collection.get(include=["metadatas"])
        ids_to_delete = [
            record_id
            for record_id, metadata in zip(records.get("ids", []) or [], records.get("metadatas", []) or [])
            if metadata and normalize_document_id(metadata.get("document_id")) == normalized_document_id
        ]
        if ids_to_delete:
            vector_db._collection.delete(ids=ids_to_delete)
    except Exception:
        logger.warning(
            "Explicit id cleanup failed for document %s",
            normalized_document_id,
            exc_info=True,
        )

    return normalized_document_id


def _verified_vector_entry_count(document_id: int | str) -> int:
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return 0

    vector_db = get_vector_db()

    try:
        records = vector_db._collection.get(
            where={"document_id": normalized_document_id},
            include=["metadatas"],
        )
        return len(records.get("ids", []) or [])
    except Exception:
        logger.warning(
            "Filtered vector verification failed for document %s; retrying by explicit metadata scan.",
            normalized_document_id,
            exc_info=True,
        )

    try:
        records = vector_db._collection.get(include=["metadatas"])
        return sum(
            1
            for metadata in records.get("metadatas", []) or []
            if metadata and normalize_document_id(metadata.get("document_id")) == normalized_document_id
        )
    except Exception:
        logger.warning(
            "Explicit vector verification failed for document %s.",
            normalized_document_id,
            exc_info=True,
        )
        return 0


def _cleanup_failed_document_state(document_record, stored_document: dict):
    local_path = stored_document.get("local_path")
    if local_path:
        cleanup_file(local_path)

    if stored_document.get("storage_backend") == "supabase":
        stored_filename = stored_document.get("stored_filename")
        if stored_filename:
            try:
                delete_pdf(stored_filename)
            except Exception:
                logger.warning(
                    "Could not remove failed uploaded file %s from Supabase.",
                    stored_filename,
                    exc_info=True,
                )

    try:
        delete_document_vectors(document_record.id)
    except Exception:
        logger.warning(
            "Could not fully remove vectors for failed document %s.",
            document_record.id,
            exc_info=True,
        )

    try:
        unregister_document_context(document_record.id)
    except Exception:
        logger.warning(
            "Could not remove runtime context for failed document %s.",
            document_record.id,
            exc_info=True,
        )


def index_uploaded_document(raw_documents):
    started = time.perf_counter()
    chunks = split_policy_documents(raw_documents)

    if not chunks:
        return 0

    vector_db = get_vector_db()
    target_document_id = normalize_document_id(chunks[0].metadata.get("document_id"))
    for chunk in chunks:
        chunk.metadata["document_id"] = normalize_document_id(chunk.metadata.get("document_id"))
        chunk.metadata["user_id"] = normalize_document_id(chunk.metadata.get("user_id"))
        chunk.metadata["uploaded_by"] = normalize_document_id(chunk.metadata.get("uploaded_by"))

    _delete_vectors_for_document(vector_db, target_document_id)

    vector_db.add_documents(chunks)
    persist_vector_db(vector_db)
    verified_count = _verified_vector_entry_count(target_document_id)
    if verified_count < len(chunks):
        raise RuntimeError(
            f"Vector verification failed for document {target_document_id}: "
            f"expected at least {len(chunks)} entries, found {verified_count}."
        )

    invalidate_vector_integrity_cache()
    bump_vector_cache_version()
    log_event(
        "VECTOR_TIME",
        operation="index_uploaded_document",
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        chunk_count=len(chunks),
        document_id=target_document_id,
    )

    return len(chunks)


def delete_document_vectors(document_id: int | str):
    started = time.perf_counter()
    normalized_document_id = normalize_document_id(document_id)
    vector_db = get_vector_db()
    _delete_vectors_for_document(vector_db, normalized_document_id)
    persist_vector_db(vector_db)

    if _verified_vector_entry_count(normalized_document_id) > 0:
        _delete_vectors_for_document(vector_db, normalized_document_id)
        persist_vector_db(vector_db)

    remaining_entries = _verified_vector_entry_count(normalized_document_id)
    if remaining_entries > 0:
        raise RuntimeError(
            f"Vector cleanup failed for document {normalized_document_id}: "
            f"{remaining_entries} entries still present."
        )

    invalidate_vector_integrity_cache()
    bump_vector_cache_version()
    log_event(
        "VECTOR_DELETED",
        document_id=normalized_document_id,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return normalized_document_id


def delete_document_embeddings(document_id: int | str):
    return delete_document_vectors(document_id)


def serialize_document(document):
    return {
        "document_id": str(document.id),
        "filename": document.original_filename or document.filename,
        "stored_filename": document.filename,
        "source_link": document.url or "",
        "embedding_status": document.embedding_status,
        "chunk_count": document.chunk_count,
        "vector_collection": document.vector_collection or VECTOR_COLLECTION_NAME,
        "embedding_model": document.embedding_model or embedding_model_name(),
        "document_type": document.document_type,
        "file_size": document.file_size or 0,
        "uploaded_by": document.uploaded_by,
        "upload_date": document.upload_date.isoformat() if document.upload_date else None,
    }


def start_document_embedding_job(
    document_id: int,
    user_id: int,
    user_role: str,
    stored_document: dict,
    *,
    rollback_metadata_on_failure: bool = False,
):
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
                    embedding_status="processing",
                    vector_collection=VECTOR_COLLECTION_NAME,
                    db=session,
                )
                session.commit()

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

                update_embedding_result(
                    document_record.filename,
                    embedding_status="processing",
                    chunk_count=chunk_count,
                    db=session,
                )
                session.commit()

                update_embedding_result(
                    document_record.filename,
                    embedding_status="completed",
                    chunk_count=chunk_count,
                    embedding_model=embedding_model_name(),
                    vector_collection=VECTOR_COLLECTION_NAME,
                    db=session,
                )
                session.commit()
                session.refresh(document_record)

                log_event(
                    "embedding_complete",
                    user_id=user_id,
                    document_id=document_record.id,
                    filename=document_record.filename,
                    chunk_count=chunk_count,
                    vector_collection=document_record.vector_collection,
                )
            except Exception:
                session.rollback()
                logger.exception("Embedding failed for document %s", document_id)
                log_event(
                    "embedding_failure",
                    document_id=document_id,
                    filename=getattr(document_record, "filename", ""),
                )
                if document_record is not None:
                    if rollback_metadata_on_failure:
                        _cleanup_failed_document_state(document_record, stored_document)
                        try:
                            delete_document_record(document_record.id, db=session)
                            session.commit()
                            log_event(
                                "embedding_failure_rollback",
                                document_id=document_record.id,
                                filename=document_record.filename,
                            )
                        except Exception:
                            session.rollback()
                            logger.warning(
                                "Could not roll back failed metadata for document %s.",
                                document_record.id,
                                exc_info=True,
                            )
                    else:
                        update_embedding_result(
                            document_record.filename,
                            embedding_status="failed",
                            chunk_count=0,
                            vector_collection=VECTOR_COLLECTION_NAME,
                            db=session,
                        )
                        session.commit()
            finally:
                if stored_document.get("should_cleanup_local"):
                    cleanup_file(local_path)

    threading.Thread(target=runner, daemon=True).start()


def start_document_reindex_job(document_id: int, *, user_id: int):
    def runner():
        with SessionLocal() as session:
            document_record = get_document_by_id(document_id, db=session)

            try:
                if not document_record:
                    logger.error("Reindex skipped because document %s was not found.", document_id)
                    return

                update_embedding_result(
                    document_record.filename,
                    embedding_status="processing",
                    chunk_count=0,
                    vector_collection=VECTOR_COLLECTION_NAME,
                    db=session,
                )
                session.commit()

                prepared_documents = load_document_pages_for_processing(document_record)
                chunk_count = index_uploaded_document(prepared_documents)

                update_embedding_result(
                    document_record.filename,
                    embedding_status="completed",
                    chunk_count=chunk_count,
                    embedding_model=embedding_model_name(),
                    vector_collection=VECTOR_COLLECTION_NAME,
                    db=session,
                )
                session.commit()
                session.refresh(document_record)

                log_event(
                    "reindex_complete",
                    user_id=user_id,
                    document_id=document_record.id,
                    filename=document_record.filename,
                    chunk_count=chunk_count,
                    vector_collection=document_record.vector_collection,
                )
            except Exception:
                session.rollback()
                logger.exception("Reindex failed for document %s", document_id)
                log_event(
                    "reindex_failure",
                    user_id=user_id,
                    document_id=document_id,
                    filename=getattr(document_record, "filename", ""),
                )
                if document_record is not None:
                    update_embedding_result(
                        document_record.filename,
                        embedding_status="failed",
                        chunk_count=0,
                        vector_collection=VECTOR_COLLECTION_NAME,
                        db=session,
                    )
                    session.commit()

    threading.Thread(target=runner, daemon=True).start()
