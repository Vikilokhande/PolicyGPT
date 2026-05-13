"""
document_indexing.py
====================
Production-grade indexing pipeline.

Strict 6-step flow (per document):
  1. Chunk raw pages
  2. Stamp metadata (document_id, tenant_id, etc.)
  3. Delete existing vectors for this document  ← idempotent cleanup
  4. Embed + upsert in micro-batches (50 chunks at a time)
  5. Verify via chunk IDs (retry-safe, eventual-consistency aware)
  6. ONLY THEN update MySQL status to ACTIVE

On any failure:
  • Delete partial vectors (best-effort, logged)
  • Caller is responsible for writing FAILED / FAILED_TEMP to MySQL
    using a FRESH session (never the session that just rolled back)

Session discipline
------------------
  This module does NOT open any SQLAlchemy sessions.
  All DB interaction is owned by the calling layer (document_lifecycle.py /
  document_jobs.py), which passes records and receives chunk counts back.
"""
from __future__ import annotations

import logging
import time
import uuid

from backend.core.query_activity import (
    query_active_count,
    query_pause_reason,
    query_pause_sleep_seconds,
    query_traffic_active,
)
from backend.core.vector_activity import acquire_vector_write
from backend.pdf_utils import load_document_pages_for_processing
from backend.rag.chunking import split_policy_documents
from backend.rag.logging_utils import log_event
from backend.rag.normalization import normalize_document_id, normalize_role
from backend.rag.rag_cache_version import bump_vector_cache_version
from backend.rag.vector_adapter import (
    QdrantVectorStoreAdapter,
    expected_chunk_ids,
    make_chunk_id,
    get_vector_store_adapter,
)
from backend.rag.qdrant_resilience import get_qdrant_resilience
from backend.rag.config import VECTOR_COLLECTION_NAME

logger = logging.getLogger(__name__)


def _wait_for_query_idle(*, document_id: str, stage: str) -> None:
    while query_traffic_active():
        sleep_s = query_pause_sleep_seconds()
        log_event(
            "INDEXING_PAUSED",
            document_id=document_id,
            stage=stage,
            reason=query_pause_reason() or "query_active",
            active_queries=query_active_count(),
            sleep_s=sleep_s,
        )
        time.sleep(sleep_s)


# ─────────────────────────── metadata stamping ────────────────────────────────

def prepare_uploaded_documents(
    raw_documents,
    stored_document: dict,
    document_id: str,
    *,
    user_id: int,
    user_role: str,
    tenant_id: str = "default",
):
    """Stamp all page metadata fields required by the indexing pipeline."""
    normalized_role     = normalize_role(user_role)
    document_scope      = "policy" if normalized_role in {"admin", "hr"} else "user_upload"
    access              = "employee"
    visibility          = "company" if document_scope == "policy" else "private"
    normalized_tenant   = str(tenant_id or "default").strip()
    normalized_doc_id   = str(document_id).strip()

    for page in raw_documents:
        page.metadata["source"]              = stored_document["stored_filename"]
        page.metadata["source_name"]         = stored_document["original_filename"]
        page.metadata["filename"]            = stored_document["stored_filename"]
        page.metadata["document_id"]         = normalized_doc_id
        page.metadata["document_filename"]   = stored_document["stored_filename"]
        page.metadata["local_source_path"]   = stored_document.get("local_path") or ""
        page.metadata["user_id"]             = str(user_id) if document_scope == "user_upload" else ""
        page.metadata["uploaded_by"]         = str(user_id)
        page.metadata["tenant_id"]           = normalized_tenant
        page.metadata["document_scope"]      = document_scope
        page.metadata["scope"]               = document_scope
        page.metadata["document_type"]       = "policy" if document_scope == "policy" else "user_upload"
        page.metadata["visibility"]          = visibility
        page.metadata["access"]              = access
        page.metadata["source_url"]          = stored_document.get("public_url") or ""
        page_number = page.metadata.get("page")
        page.metadata["page_number"] = page_number + 1 if isinstance(page_number, int) else None

    return raw_documents


# ─────────────────────────── payload index ───────────────────────────────────

def _ensure_payload_indexes() -> None:
    """Create required keyword payload indexes for retrieval filters (idempotent)."""
    try:
        get_qdrant_resilience().ensure_payload_indexes()
    except Exception as exc:
        logger.warning("_ensure_payload_indexes: failed (non-fatal): %s", exc)


# ─────────────────────────── chunk metadata normalisation ────────────────────

def _normalize_chunk_metadata(chunk, target_document_id: str) -> None:
    """Mutate *chunk.metadata* to ensure all required fields are canonical."""
    md = chunk.metadata

    md["document_id"]    = normalize_document_id(md.get("document_id")) or target_document_id
    md["tenant_id"]      = str(md.get("tenant_id") or "default").strip()
    md["user_id"]        = str(md.get("user_id") or "").strip()
    md["uploaded_by"]    = str(md.get("uploaded_by") or "").strip()
    md["source_name"]    = str(
        md.get("source_name") or md.get("source") or md.get("filename") or ""
    ).strip()
    scope = str(
        md.get("document_scope") or md.get("scope") or md.get("document_type") or "policy"
    ).strip().lower()
    md["document_scope"] = scope
    md["scope"]          = scope
    md["document_type"]  = str(md.get("document_type") or scope or "policy").strip().lower()
    visibility = str(md.get("visibility") or "").strip().lower()
    if visibility not in {"company", "private"}:
        visibility = "company" if md["document_type"] == "policy" else "private"
    md["visibility"]     = visibility
    md["access"]         = str(md.get("access") or "employee").strip().lower()

    # Normalise page number to 0-indexed int
    page_value = md.get("page")
    if not isinstance(page_value, int):
        page_number = md.get("page_number")
        md["page"] = page_number - 1 if isinstance(page_number, int) and page_number > 0 else 0


# ─────────────────────────── vector delete ───────────────────────────────────

def _delete_vectors_for_document(document_id: int | str) -> str:
    """
    Remove all Qdrant points for *document_id*.

    Returns the normalised document_id string.
    Logs warnings on failure but does NOT raise — callers treat this as
    best-effort cleanup.
    """
    normalized = normalize_document_id(document_id)
    if not normalized:
        return normalized or ""

    try:
        get_qdrant_resilience().delete_by_document_id(normalized)
        log_event("VECTOR_DELETE_OK", document_id=normalized)
    except Exception as exc:
        logger.warning("_delete_vectors_for_document: failed for %s: %s", normalized, exc)

    return normalized


# ─────────────────────────── vector count / verify ───────────────────────────

def _verified_vector_entry_count(document_id: int | str) -> int:
    """
    Count vectors for *document_id* using a paginated scroll.

    Uses the resilience layer's paginated scroll (no 10 000-point cap)
    instead of the Qdrant count() API which is subject to eventual-consistency
    delays on Cloud.
    """
    rs = get_qdrant_resilience()
    normalized = normalize_document_id(document_id)
    if not normalized:
        return 0

    total   = 0
    next_off = None
    try:
        while True:
            points, next_off = rs.scroll(
                document_id=normalized,
                offset=next_off,
                limit=500,
            )
            total += len(points)
            if next_off is None:
                break
    except Exception as exc:
        logger.warning("_verified_vector_entry_count: scroll failed for %s: %s", normalized, exc)
    return total


# ─────────────────────────── main indexing function ──────────────────────────

def index_uploaded_document(raw_documents) -> int:
    """
    Full indexing pipeline for a set of prepared raw documents.

    Steps:
      1. Chunk
      2. Normalise metadata
      3. Assign deterministic chunk IDs
      4. Delete existing vectors (idempotent)
      5. Embed + upsert (retried, batched)
      6. Verify via chunk IDs (retry-safe)
      7. Bump cache version

    Returns chunk_count on success.
    Raises RuntimeError if verification fails after all retries.
    """
    started = time.perf_counter()
    request_id = str(uuid.uuid4())[:12]

    chunks = split_policy_documents(raw_documents)
    if not chunks:
        logger.warning("index_uploaded_document: no chunks produced — aborting.")
        return 0

    target_document_id = normalize_document_id(chunks[0].metadata.get("document_id"))
    if not target_document_id:
        raise ValueError("index_uploaded_document: first chunk has no document_id")

    log_event(
        "INDEXING_STARTED",
        document_id=target_document_id,
        chunk_count=len(chunks),
        request_id=request_id,
    )

    # Step 2: Normalise all chunk metadata
    for chunk in chunks:
        _normalize_chunk_metadata(chunk, target_document_id)

    # Step 3: Assign deterministic chunk IDs
    chunk_ids = [make_chunk_id(target_document_id, i) for i in range(len(chunks))]
    for chunk, cid in zip(chunks, chunk_ids):
        chunk.metadata["chunk_id"] = cid

    # Step 4: Delete existing vectors (safe to redo on retry)
    vector_write_token = acquire_vector_write()
    try:
        _wait_for_query_idle(document_id=target_document_id, stage="delete_existing_vectors")
        _delete_vectors_for_document(target_document_id)

        # Step 5: Upsert via adapter (micro-batched, retried)
        embed_start = time.perf_counter()
        try:
            _wait_for_query_idle(document_id=target_document_id, stage="upsert_vectors")
            adapter = get_vector_store_adapter()
            adapter.add_documents(
                chunks,
                ids=chunk_ids,
                document_id=target_document_id,
                batch_id=f"idx:{target_document_id}:{request_id}",
                wait=False,
            )
            embed_ms = round((time.perf_counter() - embed_start) * 1000, 2)
            try:
                from backend.core.metrics import metrics_collector
                metrics_collector.record_embedding_batch(success=True, latency_ms=embed_ms)
            except Exception:
                pass
        except Exception:
            embed_ms = round((time.perf_counter() - embed_start) * 1000, 2)
            try:
                from backend.core.metrics import metrics_collector
                metrics_collector.record_embedding_batch(success=False, latency_ms=embed_ms)
            except Exception:
                pass
            raise

        # Step 6: Retry-safe verification via chunk IDs
        _wait_for_query_idle(document_id=target_document_id, stage="verify_vectors")
        rs = get_qdrant_resilience()
        ok, found = rs.verify_document_indexed(
            target_document_id,
            chunk_ids,
            max_attempts=3,
            delay_s=1.5,
        )
    finally:
        vector_write_token.release()

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    if not ok:
        log_event(
            "INDEXING_VERIFICATION_FAILED",
            document_id=target_document_id,
            expected=len(chunk_ids),
            found=found,
            elapsed_ms=elapsed_ms,
            request_id=request_id,
        )
        raise RuntimeError(
            f"Vector verification failed for document {target_document_id}: "
            f"expected {len(chunk_ids)} chunks, confirmed {found}."
        )

    from backend.rag.bm25_index import replace_document_chunks

    replace_document_chunks(target_document_id, chunks)

    # Step 7: Bump cache
    bump_vector_cache_version()

    log_event(
        "INDEXING_COMPLETE",
        document_id=target_document_id,
        chunk_count=len(chunks),
        verified_count=found,
        elapsed_ms=elapsed_ms,
        request_id=request_id,
    )

    try:
        from backend.core.metrics import metrics_collector
        metrics_collector.record_indexing_success(
            document_id=target_document_id, chunk_count=len(chunks), latency_ms=elapsed_ms
        )
    except Exception:
        pass

    return len(chunks)


# ─────────────────────────── vector deletion (public) ────────────────────────

def delete_document_vectors(document_id: int | str) -> str:
    """
    Delete all vectors for *document_id* and verify deletion.

    Raises RuntimeError if vectors remain after deletion.
    """
    started = time.perf_counter()
    normalized = _delete_vectors_for_document(document_id)

    # Verify deletion
    remaining = _verified_vector_entry_count(normalized)
    if remaining > 0:
        # One retry
        _delete_vectors_for_document(normalized)
        remaining = _verified_vector_entry_count(normalized)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    if remaining > 0:
        raise RuntimeError(
            f"Vector cleanup failed for document {normalized}: "
            f"{remaining} entries still present after retry."
        )

    from backend.rag.bm25_index import remove_document_chunks

    remove_document_chunks(normalized)

    bump_vector_cache_version()
    log_event("VECTOR_DELETED", document_id=normalized, elapsed_ms=elapsed_ms)
    return normalized


# keep legacy alias
delete_document_embeddings = delete_document_vectors


__all__ = [
    "delete_document_embeddings",
    "delete_document_vectors",
    "expected_chunk_ids",
    "index_uploaded_document",
    "load_document_pages_for_processing",
    "make_chunk_id",
    "prepare_uploaded_documents",
    "_verified_vector_entry_count",
]
