import logging
import time

from backend.pdf_utils import load_document_pages_for_processing
from backend.rag.chunking import split_policy_documents
from backend.rag.logging_utils import log_event
from backend.rag.normalization import normalize_document_id, normalize_role
from backend.rag.rag_cache_version import bump_vector_cache_version
from backend.rag.vector_store import (
    get_vector_db,
    persist_vector_db,
)
from backend.rag.vector_adapter import get_vector_store_adapter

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
        page.metadata["local_source_path"] = stored_document.get("local_path") or ""
        page.metadata["user_id"] = str(user_id) if document_scope == "user_upload" else ""
        page.metadata["uploaded_by"] = str(user_id)
        page.metadata["document_scope"] = document_scope
        page.metadata["scope"] = document_scope
        page.metadata["document_type"] = "policy" if document_scope == "policy" else "user_upload"
        page.metadata["access"] = access
        page.metadata["source_url"] = stored_document.get("public_url") or ""
        page_number = page.metadata.get("page")
        page.metadata["page_number"] = page_number + 1 if isinstance(page_number, int) else None

    return raw_documents


def _delete_vectors_for_document(vector_db, document_id: int | str):
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return normalized_document_id

    try:
        get_vector_store_adapter(vector_db).delete_document(normalized_document_id)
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
        logger.warning("Explicit id cleanup failed for document %s", normalized_document_id, exc_info=True)

    return normalized_document_id


def _verified_vector_entry_count(document_id: int | str) -> int:
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return 0

    vector_db = get_vector_db()
    try:
        records = vector_db._collection.get(where={"document_id": normalized_document_id}, include=["metadatas"])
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
        logger.warning("Explicit vector verification failed for document %s.", normalized_document_id, exc_info=True)
        return 0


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
        chunk.metadata["source_name"] = str(
            chunk.metadata.get("source_name")
            or chunk.metadata.get("source")
            or chunk.metadata.get("filename")
            or ""
        ).strip()
        chunk.metadata["document_scope"] = str(
            chunk.metadata.get("document_scope")
            or chunk.metadata.get("scope")
            or chunk.metadata.get("document_type")
            or "policy"
        ).strip().lower()
        chunk.metadata["scope"] = chunk.metadata["document_scope"]
        chunk.metadata["document_type"] = str(
            chunk.metadata.get("document_type")
            or chunk.metadata["document_scope"]
            or "policy"
        ).strip().lower()
        chunk.metadata["access"] = str(chunk.metadata.get("access") or "employee").strip().lower()
        page_value = chunk.metadata.get("page")
        if not isinstance(page_value, int):
            page_number = chunk.metadata.get("page_number")
            chunk.metadata["page"] = page_number - 1 if isinstance(page_number, int) and page_number > 0 else 0

    _delete_vectors_for_document(vector_db, target_document_id)
    get_vector_store_adapter(vector_db).add_documents(
        chunks,
        ids=[str(chunk.metadata.get("chunk_id") or "") for chunk in chunks],
    )
    persist_vector_db(vector_db)
    verified_count = _verified_vector_entry_count(target_document_id)
    if verified_count < len(chunks):
        raise RuntimeError(
            f"Vector verification failed for document {target_document_id}: expected at least {len(chunks)} entries, found {verified_count}."
        )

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
            f"Vector cleanup failed for document {normalized_document_id}: {remaining_entries} entries still present."
        )

    bump_vector_cache_version()
    log_event(
        "VECTOR_DELETED",
        document_id=normalized_document_id,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
    )
    return normalized_document_id


def delete_document_embeddings(document_id: int | str):
    return delete_document_vectors(document_id)


__all__ = [
    "delete_document_embeddings",
    "delete_document_vectors",
    "index_uploaded_document",
    "load_document_pages_for_processing",
    "prepare_uploaded_documents",
    "_verified_vector_entry_count",
]
