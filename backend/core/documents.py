import logging
import threading
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from backend.db import SessionLocal
from backend.services.document_loader import cleanup_file
from backend.services.document_service import get_document_by_id, update_embedding_result

from .rag import (
    VECTOR_COLLECTION_NAME,
    bump_vector_cache_version,
    embedding_model_name,
    get_vector_db,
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


def index_uploaded_document(raw_documents):
    chunks = split_policy_documents(raw_documents)

    if not chunks:
        return 0

    vector_db = get_vector_db()
    target_document_id = normalize_document_id(chunks[0].metadata.get("document_id"))
    try:
        vector_db._collection.delete(where={"document_id": target_document_id})
    except Exception:
        logger.warning(
            "Could not clear existing vectors for document %s",
            target_document_id,
            exc_info=True,
        )

    vector_db.add_documents(chunks)
    persist_vector_db(vector_db)
    bump_vector_cache_version()

    return len(chunks)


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


def start_document_embedding_job(document_id: int, user_id: int, user_role: str, stored_document: dict):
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
