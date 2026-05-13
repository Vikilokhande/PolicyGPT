## Hardened Ingestion Flow

1. Preprocess input document bytes.
2. Generate SHA-256 content hash.
3. Exact duplicate lookup by `(tenant_id, document_type, document_hash)`.
4. Semantic duplicate lookup (embedding cosine similarity threshold).
5. Normalize and validate metadata payload.
6. Insert/update document row in DB transaction.
7. Mark embedding status as `indexing`.
8. Enqueue durable indexing job.
9. Async indexing worker generates and upserts embeddings.
10. Verification gate marks document `active` only after vector verification.

### Failure behavior

- If duplicate detected -> return `409` with reason and existing `document_id`.
- If metadata/insert fails -> rollback DB transaction and cleanup stored file.
- If embedding fails -> mark `failed`/`failed_temp`, cleanup partial vectors, retain metadata.

## Determinism / Integrity Guards

- Content hash persisted on each document row.
- Duplicate rejection before storage write.
- Queue-level hash dedupe still active as secondary guard.
- Deterministic chunk IDs enforce idempotent vector upserts.
- Cache invalidation after metadata/indexing updates.

## Checklist

- [ ] `document_hash` populated for all active docs.
- [ ] No duplicate hash groups remain.
- [ ] Semantic duplicate cleanup run in dry-run and apply mode.
- [ ] For every active document, vector count > 0.
- [ ] API returns meaningful 409 duplicate responses.
- [ ] Metrics expose ingestion duplicate rate and embedding counts.
