import logging
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.db import SessionLocal
from backend.models import Document
from backend.services.document_ingestion_runtime import (
    log_ingestion_trace,
    multi_resource_lock,
    new_ingestion_request_id,
)
from backend.services.document_runtime_cache import (
    invalidate_document_runtime_cache,
    refresh_document_runtime_cache,
)
from backend.services.document_status import (
    DOCUMENT_STATUS_ACTIVE,
    DOCUMENT_STATUS_FAILED,
    DOCUMENT_STATUS_INDEXING,
    normalize_document_status,
)

logger = logging.getLogger(__name__)
_UNSET = object()


def _utcnow():
    return datetime.now(timezone.utc)


def get_document_by_filename(filename: str, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        return (
            session.query(Document)
            .filter(Document.filename == filename)
            .order_by(Document.id.desc())
            .first()
        )
    finally:
        if owns_session:
            session.close()


def get_document_by_id(document_id: int | str, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        try:
            normalized_id = int(str(document_id).strip())
        except (TypeError, ValueError):
            return None

        return (
            session.query(Document)
            .filter(Document.id == normalized_id)
            .first()
        )
    finally:
        if owns_session:
            session.close()


def get_documents_by_ids(document_ids, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        normalized_ids = []

        for document_id in document_ids or []:
            try:
                normalized_ids.append(int(str(document_id).strip()))
            except (TypeError, ValueError):
                continue

        if not normalized_ids:
            return {}

        documents = (
            session.query(Document)
            .filter(Document.id.in_(normalized_ids))
            .all()
        )
        return {str(document.id): document for document in documents}
    finally:
        if owns_session:
            session.close()


def get_document_by_original_filename(original_filename: str, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        return (
            session.query(Document)
            .filter(Document.original_filename == original_filename)
            .order_by(Document.id.desc())
            .first()
        )
    finally:
        if owns_session:
            session.close()


def upsert_document(
    *,
    filename: str,
    original_filename: str,
    url: str | None,
    storage_backend: str,
    local_source_path: str | None = None,
    embedding_status: str = DOCUMENT_STATUS_INDEXING,
    uploaded_by: int | None = None,
    document_type: str = "policy",
    file_size: int = 0,
    embedding_model: str | None = None,
    vector_collection: str | None = None,
    document_hash: str | None = None,
    tenant_id: str = "default",
    request_id: str | None = None,
    source: str = "document_service",
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()
    trace_request_id = str(request_id or new_ingestion_request_id())

    try:
        normalized_url = url or ""
        normalized_hash = str(document_hash or "").strip() or None
        normalized_tenant_id = str(tenant_id or "default").strip() or "default"
        lock_resources = [filename]
        if normalized_hash:
            lock_resources.append(normalized_hash)

        with multi_resource_lock(
            scope="document-registration",
            resources=lock_resources,
            timeout_seconds=10.0,
            session=session,
        ):
            existing_document = (
                session.query(Document)
                .filter(Document.filename == filename)
                .first()
            )

            hash_match = None
            if normalized_hash:
                hash_match = (
                    session.query(Document)
                    .filter(Document.document_hash == normalized_hash)
                    .order_by(Document.id.asc())
                    .first()
                )

            session.execute(
                text(
                    "INSERT INTO policy_documents ("
                    "filename, original_filename, supabase_url, storage_backend, local_source_path, "
                    "uploaded_by, document_type, file_size, embedding_status, chunk_count, "
                    "embedding_model, vector_collection, tenant_id, document_hash"
                    ") VALUES ("
                    ":filename, :original_filename, :url, :storage_backend, :local_source_path, "
                    ":uploaded_by, :document_type, :file_size, :embedding_status, 0, "
                    ":embedding_model, :vector_collection, :tenant_id, :document_hash"
                    ") "
                    "ON DUPLICATE KEY UPDATE "
                    "id = LAST_INSERT_ID(id), "
                    "original_filename = VALUES(original_filename), "
                    "supabase_url = VALUES(supabase_url), "
                    "storage_backend = VALUES(storage_backend), "
                    "local_source_path = VALUES(local_source_path), "
                    "uploaded_by = VALUES(uploaded_by), "
                    "document_type = VALUES(document_type), "
                    "file_size = VALUES(file_size), "
                    "embedding_status = VALUES(embedding_status), "
                    "embedding_model = COALESCE(VALUES(embedding_model), embedding_model), "
                    "vector_collection = COALESCE(VALUES(vector_collection), vector_collection), "
                    "tenant_id = COALESCE(VALUES(tenant_id), tenant_id), "
                    "document_hash = COALESCE(VALUES(document_hash), document_hash)"
                ),
                {
                    "filename": filename,
                    "original_filename": original_filename,
                    "url": normalized_url,
                    "storage_backend": storage_backend,
                    "local_source_path": local_source_path,
                    "uploaded_by": uploaded_by,
                    "document_type": document_type,
                    "file_size": int(file_size or 0),
                    "embedding_status": normalize_document_status(embedding_status),
                    "embedding_model": embedding_model,
                    "vector_collection": vector_collection,
                    "tenant_id": normalized_tenant_id,
                    "document_hash": normalized_hash,
                },
            )
            document_id = session.execute(text("SELECT LAST_INSERT_ID()")).scalar()
            document = (
                session.query(Document)
                .filter(Document.id == int(document_id))
                .first()
            )
            if document is None:
                raise RuntimeError(f"Document upsert did not return a row for {filename}")

            log_ingestion_trace(
                request_id=trace_request_id,
                document_id=str(getattr(document, "id", "") or ""),
                filename=filename,
                document_hash=normalized_hash or "",
                operation_type="document_upsert",
                source=source,
                existing_doc_found=existing_document is not None,
                insert_attempted=True,
                insert_skipped=existing_document is not None,
                hash_match_document_id=str(getattr(hash_match, "id", "") or ""),
                hash_match_filename=str(getattr(hash_match, "filename", "") or ""),
            )

        if owns_session:
            session.commit()
            session.refresh(document)
            refresh_document_runtime_cache()
        else:
            invalidate_document_runtime_cache()

        return document
    except Exception:
        if owns_session:
            session.rollback()
        logger.exception("Could not upsert document metadata for %s", filename)
        raise
    finally:
        if owns_session:
            session.close()


def update_document_record(
    document_id: int | str,
    *,
    filename=_UNSET,
    original_filename=_UNSET,
    url=_UNSET,
    storage_backend=_UNSET,
    local_source_path=_UNSET,
    embedding_status=_UNSET,
    uploaded_by=_UNSET,
    document_type=_UNSET,
    file_size=_UNSET,
    chunk_count=_UNSET,
    embedding_model=_UNSET,
    vector_collection=_UNSET,
    document_hash=_UNSET,
    tenant_id=_UNSET,
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        document = get_document_by_id(document_id, db=session)

        if document is None:
            return None

        if filename is not _UNSET:
            document.filename = filename
        if original_filename is not _UNSET:
            document.original_filename = original_filename
        if url is not _UNSET:
            document.url = url or ""
        if storage_backend is not _UNSET:
            document.storage_backend = storage_backend
        if local_source_path is not _UNSET:
            document.local_source_path = local_source_path
        if embedding_status is not _UNSET:
            document.embedding_status = normalize_document_status(embedding_status)
            document.last_processed = _utcnow()
        if uploaded_by is not _UNSET:
            document.uploaded_by = uploaded_by
        if document_type is not _UNSET:
            document.document_type = document_type
        if file_size is not _UNSET:
            document.file_size = file_size
        if chunk_count is not _UNSET:
            document.chunk_count = chunk_count
        if embedding_model is not _UNSET:
            document.embedding_model = embedding_model
        if vector_collection is not _UNSET:
            document.vector_collection = vector_collection
        if document_hash is not _UNSET:
            document.document_hash = str(document_hash or "").strip() or None
        if tenant_id is not _UNSET:
            document.tenant_id = str(tenant_id or "default").strip() or "default"

        if owns_session:
            session.commit()
            session.refresh(document)
            refresh_document_runtime_cache()
        else:
            invalidate_document_runtime_cache()

        return document
    except Exception:
        if owns_session:
            session.rollback()
        logger.exception("Could not update document metadata for %s", document_id)
        raise
    finally:
        if owns_session:
            session.close()


def delete_document_record(document_id: int | str, db: Session | None = None):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        document = get_document_by_id(document_id, db=session)

        if document is None:
            return None

        session.delete(document)

        if owns_session:
            session.commit()
            refresh_document_runtime_cache()
        else:
            invalidate_document_runtime_cache()

        return document
    except Exception:
        if owns_session:
            session.rollback()
        logger.exception("Could not delete document %s", document_id)
        raise
    finally:
        if owns_session:
            session.close()


def list_documents_for_processing(
    *,
    statuses: list[str] | None = None,
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        query = session.query(Document)

        if statuses:
            query = query.filter(
                Document.embedding_status.in_(
                    [normalize_document_status(status) for status in statuses]
                )
            )
        else:
            query = query.filter(Document.embedding_status == DOCUMENT_STATUS_ACTIVE)

        return query.order_by(Document.upload_date.asc(), Document.id.asc()).all()
    finally:
        if owns_session:
            session.close()


def update_embedding_result(
    filename: str,
    *,
    embedding_status: str,
    chunk_count: int | None = None,
    embedding_model: str | None = None,
    vector_collection: str | None = None,
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        document = (
            session.query(Document)
            .filter(Document.filename == filename)
            .first()
        )

        if document is None:
            return None

        document.embedding_status = normalize_document_status(embedding_status)
        document.last_processed = _utcnow()

        if chunk_count is not None:
            document.chunk_count = chunk_count

        if embedding_model is not None:
            document.embedding_model = embedding_model

        if vector_collection is not None:
            document.vector_collection = vector_collection

        if owns_session:
            session.commit()
            session.refresh(document)
            refresh_document_runtime_cache()
        else:
            invalidate_document_runtime_cache()

        return document
    except Exception:
        if owns_session:
            session.rollback()
        logger.exception("Could not update embedding status for %s", filename)
        raise
    finally:
        if owns_session:
            session.close()


def sync_embedding_results(chunk_counts: dict[str, int], failed_filenames: set[str]):
    with SessionLocal() as session:
        try:
            now = _utcnow()
            all_filenames = set(chunk_counts) | set(failed_filenames)

            if not all_filenames:
                return

            documents = (
                session.query(Document)
                .filter(Document.filename.in_(all_filenames))
                .all()
            )

            for document in documents:
                document.last_processed = now

                if document.filename in failed_filenames:
                    document.embedding_status = DOCUMENT_STATUS_FAILED
                    document.chunk_count = 0
                    continue

                document.embedding_status = DOCUMENT_STATUS_ACTIVE
                document.chunk_count = chunk_counts.get(document.filename, 0)
                if not document.vector_collection:
                    import os as _os
                    document.vector_collection = _os.getenv("QDRANT_COLLECTION_NAME", "documents")

            session.commit()
            refresh_document_runtime_cache()
        except Exception:
            session.rollback()
            logger.exception("Could not sync embedding metadata.")
            raise


def has_pending_documents():
    with SessionLocal() as session:
        return (
            session.query(Document)
            .filter(Document.embedding_status == DOCUMENT_STATUS_INDEXING)
            .first()
            is not None
        )
