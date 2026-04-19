import logging
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.db import SessionLocal
from backend.models import Document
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
    db: Session | None = None,
):
    owns_session = db is None
    session = db or SessionLocal()

    try:
        normalized_url = url or ""
        document = (
            session.query(Document)
            .filter(Document.filename == filename)
            .first()
        )

        if document is None:
            document = Document(
                filename=filename,
                original_filename=original_filename,
                url=normalized_url,
                storage_backend=storage_backend,
                local_source_path=local_source_path,
                embedding_status=normalize_document_status(embedding_status),
                uploaded_by=uploaded_by,
                document_type=document_type,
                file_size=file_size,
                embedding_model=embedding_model,
                vector_collection=vector_collection,
            )
            session.add(document)
        else:
            document.original_filename = original_filename
            document.url = normalized_url
            document.storage_backend = storage_backend
            document.local_source_path = local_source_path
            document.embedding_status = normalize_document_status(embedding_status)
            document.uploaded_by = uploaded_by
            document.document_type = document_type
            document.file_size = file_size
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
