import logging
from pathlib import Path

from backend.db import SessionLocal
from backend.models import Document
from backend.services.document_ingestion_runtime import (
    log_ingestion_trace,
    named_database_lock,
    new_ingestion_request_id,
)
from backend.services.document_loader import cleanup_file
from backend.services.document_runtime_cache import invalidate_document_runtime_cache, refresh_document_runtime_cache
from backend.services.document_service import upsert_document
from backend.services.document_status import (
    DOCUMENT_STATUS_ACTIVE,
    DOCUMENT_STATUS_DELETED,
    DOCUMENT_STATUS_DELETING,
    DOCUMENT_STATUS_INDEXING,
    normalize_document_status,
)
from backend.services.storage_adapter import delete_document_asset
from backend.services.supabase_storage import (
    SupabaseStorageError,
    _fallback_public_url,
    get_cached_pdf_list,
    has_cached_pdf_list,
    refresh_pdf_list_cache,
)
from backend.services.vector_context import sync_document_contexts, unregister_document_context

from .documents import delete_document_vectors, is_document_job_running, start_document_reindex_job
from .query_activity import query_active_count, query_pause_reason, query_traffic_active
from .rag import VECTOR_COLLECTION_NAME, bump_vector_cache_version, get_policy_chunks, invalidate_vector_integrity_cache, log_event

logger = logging.getLogger(__name__)


def import_unregistered_supabase_documents(*, source: str = "supabase_import") -> int:
    request_id = new_ingestion_request_id()
    try:
        with named_database_lock(scope="supabase-import", resource="global", timeout_seconds=0.0):
            try:
                items = refresh_pdf_list_cache()
            except SupabaseStorageError:
                logger.warning("import_unregistered_supabase_documents: could not list Supabase bucket - skipping.")
                return 0

            if not items:
                return 0

            supabase_filenames: set[str] = set()
            for item in items:
                if isinstance(item, dict):
                    name = item.get("name") or item.get("filename") or item.get("path") or item.get("Key") or ""
                else:
                    name = getattr(item, "name", None) or str(item or "")
                normalized = Path(str(name or "")).name.strip()
                if normalized.lower().endswith(".pdf"):
                    supabase_filenames.add(normalized)

            if not supabase_filenames:
                return 0

            with SessionLocal() as session:
                existing_filenames = {
                    row.filename
                    for row in session.query(Document.filename).all()
                    if row.filename
                }

            unregistered = supabase_filenames - existing_filenames
            if not unregistered:
                log_event(
                    "supabase_import_scan",
                    supabase_count=len(supabase_filenames),
                    mysql_count=len(existing_filenames),
                    unregistered_count=0,
                )
                return 0

            log_event(
                "supabase_import_found",
                supabase_count=len(supabase_filenames),
                mysql_count=len(existing_filenames),
                unregistered_count=len(unregistered),
                unregistered_files=sorted(unregistered),
            )

            import re as _re
            import requests as _requests
            from backend.services.supabase_storage import (
                _get_client as _get_supabase_client,
                _resolve_signed_url as _get_signed_url,
                get_storage_auth_headers,
            )

            imported_count = 0
            for filename in sorted(unregistered):
                file_request_id = new_ingestion_request_id()
                try:
                    try:
                        _client = _get_supabase_client()
                        verify_url = _get_signed_url(_client, filename) or _fallback_public_url(filename)
                    except Exception:
                        verify_url = _fallback_public_url(filename)

                    try:
                        head_resp = _requests.head(
                            verify_url,
                            headers=get_storage_auth_headers(),
                            timeout=8,
                            allow_redirects=True,
                        )
                        if head_resp.status_code not in {200, 206}:
                            logger.warning(
                                "SUPABASE_IMPORT_SKIP | file=%s status=%s - not accessible, skipping registration.",
                                filename,
                                head_resp.status_code,
                            )
                            continue
                    except Exception as verify_exc:
                        logger.warning(
                            "SUPABASE_IMPORT_SKIP | file=%s error=%s - could not verify, skipping registration.",
                            filename,
                            verify_exc,
                        )
                        continue

                    public_url = _fallback_public_url(filename)
                    original_filename = _re.sub(r"^\d{13}_", "", filename)
                    document_record = upsert_document(
                        filename=filename,
                        original_filename=original_filename,
                        url=public_url,
                        storage_backend="supabase",
                        local_source_path=None,
                        embedding_status=DOCUMENT_STATUS_INDEXING,
                        uploaded_by=None,
                        document_type="policy",
                        file_size=0,
                        vector_collection=VECTOR_COLLECTION_NAME,
                        tenant_id="default",
                        request_id=file_request_id,
                        source=source,
                    )
                    imported_count += 1
                    log_event(
                        "supabase_document_imported",
                        filename=filename,
                        original_filename=original_filename,
                        document_id=str(document_record.id),
                        public_url=public_url,
                    )
                    log_ingestion_trace(
                        request_id=file_request_id,
                        document_id=str(document_record.id),
                        filename=filename,
                        operation_type="supabase_document_registered",
                        source=source,
                        insert_attempted=True,
                        insert_skipped=False,
                    )
                    start_document_reindex_job(
                        int(document_record.id),
                        user_id=0,
                        request_id=file_request_id,
                        source=source,
                    )
                except Exception:
                    logger.warning("import_unregistered_supabase_documents: failed to register %s", filename, exc_info=True)

            if imported_count:
                log_event("supabase_import_complete", newly_registered=imported_count)
                refresh_document_runtime_cache()

            return imported_count
    except TimeoutError:
        log_ingestion_trace(
            request_id=request_id,
            operation_type="supabase_import_lock_skipped",
            source=source,
            insert_skipped=True,
        )
        return 0


def _supabase_pdf_names():
    if not has_cached_pdf_list():
        raise SupabaseStorageError("Supabase list cache is not initialized.")

    items = get_cached_pdf_list()
    resolved_names = set()
    for item in items or []:
        if isinstance(item, dict):
            name = item.get("name") or item.get("filename") or item.get("path") or item.get("Key") or ""
        else:
            name = getattr(item, "name", None) or str(item or "")

        normalized_name = Path(str(name or "")).name.strip()
        if normalized_name.lower().endswith(".pdf"):
            resolved_names.add(normalized_name)

    return resolved_names


def _vector_document_entry_counts():
    from backend.rag.vector_store import get_vector_db

    try:
        vector_db = get_vector_db()
        try:
            all_payloads = []
            next_offset = None
            while True:
                scroll_kwargs = dict(
                    collection_name=VECTOR_COLLECTION_NAME,
                    limit=1000,
                    with_payload=True,
                    with_vectors=False,
                )
                if next_offset is not None:
                    scroll_kwargs["offset"] = next_offset
                points, next_offset = vector_db.scroll(**scroll_kwargs)
                all_payloads.extend([point.payload for point in points])
                if next_offset is None:
                    break
            records = {"metadatas": all_payloads}
        except Exception as exc:
            logger.warning("Qdrant paginated scroll failed: %s", exc)
            records = {"metadatas": []}
    except Exception:
        logger.warning("Could not scan vector metadata during maintenance.", exc_info=True)
        return {}, False

    counts = {}
    for metadata in records.get("metadatas", []) or []:
        document_id = str((metadata or {}).get("document_id") or "").strip()
        if document_id:
            counts[document_id] = counts.get(document_id, 0) + 1

    log_event(
        "VECTOR_ENTRY_SCAN",
        total_points=sum(counts.values()),
        distinct_document_ids=len(counts),
        document_ids=sorted(counts.keys()),
    )
    return counts, True


def _sorted_document_ids(document_ids):
    def sort_key(value):
        normalized = str(value or "").strip()
        return (0, int(normalized)) if normalized.isdigit() else (1, normalized)

    return sorted({str(value).strip() for value in document_ids or [] if str(value).strip()}, key=sort_key)


def _build_runtime_context(document):
    return {
        "filename": document.filename or "",
        "original_filename": document.original_filename or "",
        "document_scope": document.document_type or "policy",
        "user_id": document.uploaded_by if document.document_type != "policy" else "",
    }


def _storage_document_present(document, supabase_names):
    storage_backend = str(document.storage_backend or "").strip().lower()
    if storage_backend == "supabase":
        if supabase_names is None:
            return True
        return bool((document.filename or "").strip() and document.filename in supabase_names)

    import re as _re
    from pathlib import Path as _Path

    if document.filename and _re.match(r"^\d{13}_", _Path(document.filename).name):
        if supabase_names is None:
            return True
        return bool(document.filename in supabase_names)

    local_source_path = str(document.local_source_path or "").strip()
    if local_source_path:
        return Path(local_source_path).exists()
    return False


def _invalidate_runtime_state():
    get_policy_chunks.cache_clear()
    invalidate_document_runtime_cache()
    invalidate_vector_integrity_cache()
    bump_vector_cache_version()
    refresh_document_runtime_cache()


def _queue_reindex_candidates(document_ids, *, limit: int | None = None, source: str = "document_sync"):
    queued_ids = []
    normalized_ids = sorted(
        {int(str(item).strip()) for item in document_ids or [] if str(item).strip().isdigit()}
    )
    for document_id in normalized_ids:
        if limit is not None and len(queued_ids) >= limit:
            break
        if is_document_job_running(document_id):
            continue
        try:
            start_document_reindex_job(document_id, user_id=0, request_id=new_ingestion_request_id(), source=source)
            queued_ids.append(document_id)
        except Exception:
            logger.warning("Could not queue background reindex for document %s", document_id, exc_info=True)

    if queued_ids:
        log_event("document_reindex_queued", document_ids=queued_ids, count=len(queued_ids))
    return queued_ids


def synchronize_document_services():
    request_id = new_ingestion_request_id()
    try:
        with named_database_lock(scope="document-sync", resource="global", timeout_seconds=0.0):
            if query_traffic_active():
                log_event(
                    "DOCUMENT_SYNC_PAUSED",
                    reason=query_pause_reason() or "query_active",
                    active_queries=query_active_count(),
                )
                return set()

            try:
                newly_imported = import_unregistered_supabase_documents(source="system_sync")
                if newly_imported:
                    logger.info(
                        "synchronize_document_services: imported %d previously unregistered Supabase document(s)",
                        newly_imported,
                    )
            except Exception:
                logger.warning("synchronize_document_services: Supabase import step failed", exc_info=True)

            supabase_names = None
            try:
                supabase_names = _supabase_pdf_names()
            except SupabaseStorageError:
                logger.warning("Document synchronization skipped Supabase comparison; using cached metadata only.")

            vector_entry_counts, vector_scan_ready = _vector_document_entry_counts()
            runtime_contexts = {}
            removed_documents = []
            mysql_active_document_ids = set()
            metadata_changed = False
            vector_recovery_ids = []
            vector_state_conflict_ids = []

            with SessionLocal() as session:
                documents = session.query(Document).order_by(Document.id.asc()).all()
                for document in documents:
                    document_id = str(document.id)
                    normalized_status = normalize_document_status(document.embedding_status)
                    if document.embedding_status != normalized_status:
                        document.embedding_status = normalized_status
                        metadata_changed = True

                    if not document.original_filename:
                        document.original_filename = document.filename or ""
                        metadata_changed = True
                    if not document.vector_collection:
                        document.vector_collection = VECTOR_COLLECTION_NAME
                        metadata_changed = True
                    normalized_chunk_count = max(0, int(document.chunk_count or 0))
                    if document.chunk_count is None or int(document.chunk_count or 0) != normalized_chunk_count:
                        document.chunk_count = normalized_chunk_count
                        metadata_changed = True

                    if not _storage_document_present(document, supabase_names):
                        removed_documents.append(
                            {
                                "document_id": document_id,
                                "filename": document.filename or "",
                                "local_source_path": document.local_source_path or "",
                                "storage_backend": document.storage_backend or "",
                                "reason": "storage_missing",
                            }
                        )
                        session.delete(document)
                        metadata_changed = True
                        continue

                    if normalized_status in {DOCUMENT_STATUS_DELETING, DOCUMENT_STATUS_DELETED}:
                        removed_documents.append(
                            {
                                "document_id": document_id,
                                "filename": document.filename or "",
                                "local_source_path": document.local_source_path or "",
                                "storage_backend": document.storage_backend or "",
                                "reason": "terminal_delete_cleanup",
                            }
                        )
                        session.delete(document)
                        metadata_changed = True
                        continue

                    mysql_active_document_ids.add(document_id)
                    vector_count = int(vector_entry_counts.get(document_id, 0)) if vector_scan_ready else None
                    chunk_count = int(document.chunk_count or 0)
                    active_job_running = is_document_job_running(document_id) if vector_scan_ready else False
                    if vector_scan_ready:
                        if normalized_status == DOCUMENT_STATUS_ACTIVE:
                            if vector_count > 0 and chunk_count != vector_count:
                                document.chunk_count = vector_count
                                metadata_changed = True
                            if vector_count <= 0:
                                if document.embedding_status != DOCUMENT_STATUS_INDEXING:
                                    document.embedding_status = DOCUMENT_STATUS_INDEXING
                                    metadata_changed = True
                                if document.chunk_count != 0:
                                    document.chunk_count = 0
                                    metadata_changed = True
                                vector_recovery_ids.append(document_id)
                        else:
                            if vector_count <= 0 and chunk_count != 0:
                                document.chunk_count = 0
                                metadata_changed = True
                            if active_job_running and document.embedding_status != DOCUMENT_STATUS_INDEXING:
                                document.embedding_status = DOCUMENT_STATUS_INDEXING
                                metadata_changed = True
                            if vector_count > 0 and not active_job_running:
                                vector_state_conflict_ids.append(document_id)

                    runtime_contexts[document_id] = _build_runtime_context(document)

                if metadata_changed:
                    session.commit()

            context_changed = sync_document_contexts(runtime_contexts)
            for removed_document in removed_documents:
                document_id = removed_document["document_id"]
                filename = str(removed_document.get("filename") or "")
                local_source_path = str(removed_document.get("local_source_path") or "")
                storage_backend = str(removed_document.get("storage_backend") or "").strip().lower()
                reason = removed_document.get("reason") or "document_sync_cleanup"

                if local_source_path:
                    cleanup_file(local_source_path)
                if filename and reason == "terminal_delete_cleanup":
                    try:
                        delete_document_asset(
                            storage_backend=storage_backend or "local",
                            file_name=filename,
                            local_source_path=local_source_path,
                        )
                    except Exception:
                        logger.warning("Could not remove storage file for document %s", document_id, exc_info=True)

                try:
                    delete_document_vectors(document_id)
                except Exception:
                    logger.warning("Could not remove vectors for document %s during sync", document_id, exc_info=True)

                try:
                    unregister_document_context(document_id)
                except Exception:
                    logger.warning("Could not remove runtime context for document %s", document_id, exc_info=True)

                log_event("document_storage_mismatch", document_id=document_id, filename=filename, action=reason)

            if metadata_changed or removed_documents or context_changed:
                _invalidate_runtime_state()

            recovery_ids = _sorted_document_ids(vector_recovery_ids)
            queued_reindex_ids = _queue_reindex_candidates(recovery_ids, source="document_sync")
            if vector_state_conflict_ids:
                log_event(
                    "document_vector_state_conflict",
                    document_ids=_sorted_document_ids(vector_state_conflict_ids),
                    count=len(vector_state_conflict_ids),
                )
            log_event("SYNC_GAP", missing_count=len(recovery_ids), missing_ids=recovery_ids, vector_scan_ready=vector_scan_ready)
            log_event(
                "document_sync_complete",
                active_count=len(mysql_active_document_ids),
                removed_count=len(removed_documents),
                reindex_candidates=len(recovery_ids),
                queued_reindex_count=len(queued_reindex_ids),
                metadata_changed=metadata_changed,
                context_changed=context_changed,
            )
            return mysql_active_document_ids
    except TimeoutError:
        log_ingestion_trace(
            request_id=request_id,
            operation_type="document_sync_lock_skipped",
            source="system_sync",
            insert_skipped=True,
        )
        return set()
