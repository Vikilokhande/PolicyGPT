## Ingestion Audit Report

### Race conditions found

- `document_service.upsert_document()` used a check-then-insert flow on `policy_documents.filename`, which allowed concurrent inserts to collide on the unique key.
- `system_runtime.warm_runtime_dependencies()`, `routes/system.py` startup hooks, and import-time app warmups could all trigger sync/index work independently during startup.
- `document_jobs.start_document_embedding_job()` both enqueued a durable job and spawned a direct indexing thread.
- `document_jobs.start_document_reindex_job()` bypassed the durable queue entirely and spawned standalone reindex threads.
- `system_sync.synchronize_document_services()` and `system_runtime.retry_failed_indexing_documents()` could both launch reindex work for the same document.
- `system_sync.synchronize_document_services()` promoted documents to `ACTIVE` based only on vector presence, which could mark a document active before the queue worker finished verification.

### Duplicate insertion / retry paths removed

- Upload indexing, manual reindexing, sync recovery, startup retry, and background retry now converge on the same MySQL-backed queue.
- Direct indexing threads were removed from `document_jobs.py`.
- Duplicate startup warmup in `routes/system.py` was removed.
- Import-time queue-worker startup in `backend/app.py` was removed.

### Consistency hardening added

- Document registration now uses DB-backed named locks plus atomic `INSERT ... ON DUPLICATE KEY UPDATE`.
- Queue enqueue now locks by document id and skips when an active pending/processing job already exists.
- Queue worker acquires a document-level lock before indexing so the same document cannot be indexed concurrently.
- Startup now runs in one sequenced path:
  1. DB/schema/cache
  2. Qdrant initialization
  3. Embedding model preload
  4. Document sync/import
  5. Retry queue population
  6. Queue worker enablement
- Sync no longer promotes non-active documents to `ACTIVE` based on partial vector state.

### Residual risks / follow-up

- `tests/test_document_ingestion_guard.py` currently fails before execution because of an existing circular import between `backend.rag.vector_adapter` and `backend.rag.vector_runtime`.
- Existing duplicate rows or stale vectors already present in production data still need a one-time cleanup run.
- If multiple app processes are deployed, the new named locks protect registration/indexing, but queue throughput remains intentionally serialized per process during recovery-heavy periods.
