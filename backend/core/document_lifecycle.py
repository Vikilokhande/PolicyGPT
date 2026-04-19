"""
document_lifecycle.py
=====================
Document lifecycle management — reindex, delete.

Session discipline (critical)
------------------------------
Every function opens and closes its OWN session.
NO session is held open during Qdrant I/O.

Pattern for every write:
  1.  Open session → read record → close session
  2.  Do Qdrant work (no session)
  3.  Open FRESH session → write MySQL → close session

This eliminates:
  • StaleDataError (rollback then reuse same session)
  • Deadlocks (DB transaction held during network I/O)
  • Cascading failures (one bad session blocks everything)
"""
from __future__ import annotations

import logging
import os

from backend.db import SessionLocal
from backend.pdf_utils import load_document_pages_for_processing
from backend.rag.qdrant_resilience import get_qdrant_resilience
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
    DOCUMENT_STATUS_FAILED_TEMP,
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

VECTOR_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "documents")


# ─────────────────────────── cache helpers ───────────────────────────────────

def _refresh_document_runtime_state() -> None:
    bump_vector_cache_version()
    refresh_document_runtime_cache()


# ─────────────────────────── MySQL write helpers ─────────────────────────────

def _write_status_fresh_session(filename: str, *, status: str, chunk_count: int | None = None) -> None:
    """
    Write embedding_status to MySQL using a BRAND NEW session.

    Never reuses the session that may have just been rolled back.
    """
    with SessionLocal() as session:
        try:
            update_embedding_result(
                filename,
                embedding_status=status,
                chunk_count=chunk_count,
                vector_collection=VECTOR_COLLECTION_NAME,
                db=session,
            )
            session.commit()
        except Exception:
            session.rollback()
            logger.exception(
                "_write_status_fresh_session: failed to write status=%s for %s", status, filename
            )
            raise


# ─────────────────────────── failed-state cleanup ────────────────────────────

def _cleanup_failed_document_state(document_record, stored_document: dict) -> None:
    """Remove local file and vectors for a document that failed during upload."""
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
                "_cleanup_failed_document_state: could not remove storage file %s",
                stored_filename,
                exc_info=True,
            )

    try:
        delete_document_vectors(document_record.id)
    except Exception:
        logger.warning(
            "_cleanup_failed_document_state: could not remove vectors for %s",
            document_record.id,
            exc_info=True,
        )

    try:
        unregister_document_context(document_record.id)
    except Exception:
        pass


# ─────────────────────────── delete everywhere ───────────────────────────────

def delete_document_everywhere(document_id: int | str):
    """
    Remove a document from MySQL, Qdrant, and storage.

    Uses separate sessions for each DB write — never holds a session
    during Qdrant I/O.

    Returns a dict with the deleted document record and any non-fatal cleanup
    warnings so API callers can report success accurately.
    """
    # ── Step A: read record ──────────────────────────────────────────────
    with SessionLocal() as session:
        document_record = get_document_by_id(document_id, db=session)
        if not document_record:
            return {"document": None, "warnings": []}

        normalized_document_id = str(document_record.id)
        local_source_path      = str(document_record.local_source_path or "")
        stored_filename        = str(document_record.filename or "")
        storage_backend        = str(document_record.storage_backend or "").strip().lower()
        filename               = document_record.filename

    # ── Step B: mark DELETING (fresh session) ───────────────────────────
    _write_status_fresh_session(filename, status=DOCUMENT_STATUS_DELETING)
    _refresh_document_runtime_state()

    # ── Step C: Qdrant + storage cleanup (no session open) ──────────────
    cleanup_errors: list[str] = []

    if local_source_path:
        try:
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

    # ── Step D: delete MySQL record (fresh session) ──────────────────────
    with SessionLocal() as session:
        try:
            delete_document_record(normalized_document_id, db=session)
            session.commit()
        except Exception:
            session.rollback()
            logger.exception("delete_document_everywhere: failed to delete MySQL record for %s", normalized_document_id)
            raise

    _refresh_document_runtime_state()

    if cleanup_errors:
        logger.warning(
            "delete_document_everywhere: partial errors for %s: %s",
            normalized_document_id,
            cleanup_errors,
        )

    return {
        "document": document_record,
        "warnings": cleanup_errors,
    }


# ─────────────────────────── serialisation ───────────────────────────────────

def serialize_document(document):
    return {
        "document_id":       str(document.id),
        "filename":          document.original_filename or document.filename,
        "stored_filename":   document.filename,
        "source_link":       document.url or "",
        "embedding_status":  public_document_status(document.embedding_status),
        "chunk_count":       document.chunk_count,
        "vector_collection": document.vector_collection or VECTOR_COLLECTION_NAME,
        "embedding_model":   document.embedding_model or embedding_model_name(),
        "document_type":     document.document_type,
        "file_size":         document.file_size or 0,
        "uploaded_by":       document.uploaded_by,
        "upload_date":       document.upload_date.isoformat() if document.upload_date else None,
    }


# ─────────────────────────── helpers ─────────────────────────────────────────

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


# ─────────────────────────── reindex ─────────────────────────────────────────

def reindex_document_now(document_id: int, *, user_id: int = 0, force: bool = False) -> dict:
    """
    Reindex a single document.

    Session discipline:
      • Session A — read record, set INDEXING
      • (no session) — load pages + index in Qdrant
      • Session B — set ACTIVE / FAILED / FAILED_TEMP

    On circuit-breaker-open failure the status is set to FAILED_TEMP so the
    maintenance loop retries it when Qdrant recovers.
    """
    # ── Session A: read the document record ─────────────────────────────
    with SessionLocal() as session:
        document_record = get_document_by_id(document_id, db=session)
        if not document_record:
            raise ValueError(f"Document {document_id} was not found.")

        document_name  = _document_display_name(document_record)
        filename       = document_record.filename
        current_status = document_record.embedding_status
        chunk_count_db = int(document_record.chunk_count or 0)

    # ── Skip check ───────────────────────────────────────────────────────
    if not force and normalize_document_status(current_status) == DOCUMENT_STATUS_ACTIVE and chunk_count_db > 0:
        if _is_document_already_indexed(document_id):
            return {
                "document_id":   int(document_id),
                "document_name": document_name,
                "chunk_count":   chunk_count_db,
                "skipped":       True,
            }

    # ── Mark INDEXING (fresh session) ────────────────────────────────────
    _write_status_fresh_session(filename, status=DOCUMENT_STATUS_INDEXING, chunk_count=0)
    _refresh_document_runtime_state()

    # ── No session open from here until we write the final status ────────
    try:
        # Reload document record for processing role info (read-only, short-lived)
        with SessionLocal() as session:
            document_record = get_document_by_id(document_id, db=session)

        prepared_documents = load_document_pages_for_processing(
            document_record,
            processing_role=_document_processing_role(document_record),
        )
        chunk_count = index_uploaded_document(prepared_documents)

    except Exception as exc:
        # Determine if this is a transient (circuit-open) failure
        is_transient = (
            "circuit_open" in str(exc).lower()
            or "circuit breaker" in str(exc).lower()
            or get_qdrant_resilience().circuit_is_open()
        )

        fail_status = DOCUMENT_STATUS_FAILED_TEMP if is_transient else DOCUMENT_STATUS_FAILED

        logger.exception(
            "reindex_document_now: failed for document %s (status=%s)", document_id, fail_status
        )

        # Best-effort: clean up any partial vectors
        try:
            delete_document_vectors(document_id)
        except Exception:
            logger.warning(
                "reindex_document_now: partial vector cleanup failed for %s", document_id, exc_info=True
            )

        # Write failure status in a FRESH session — never reuse the one that may have failed
        try:
            _write_status_fresh_session(filename, status=fail_status, chunk_count=0)
        except Exception:
            logger.exception(
                "reindex_document_now: could not write failure status for document %s", document_id
            )

        _refresh_document_runtime_state()
        raise

    # ── Indexing succeeded — write ACTIVE in a fresh session ─────────────
    _write_status_fresh_session(
        filename,
        status=DOCUMENT_STATUS_ACTIVE,
        chunk_count=chunk_count,
    )
    _refresh_document_runtime_state()

    # Re-read to get fresh data for the return value
    with SessionLocal() as session:
        document_record = get_document_by_id(document_id, db=session)
        final_chunk_count = int(getattr(document_record, "chunk_count", None) or chunk_count)

    return {
        "document_id":   int(document_id),
        "document_name": document_name,
        "chunk_count":   final_chunk_count,
        "skipped":       False,
    }


__all__ = [
    "_cleanup_failed_document_state",
    "_document_display_name",
    "_document_processing_role",
    "delete_document_everywhere",
    "reindex_document_now",
    "serialize_document",
]
