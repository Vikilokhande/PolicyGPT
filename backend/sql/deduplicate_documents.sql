-- 1) Exact duplicate detection by tenant + document type + hash.
SELECT
  tenant_id,
  document_type,
  document_hash,
  COUNT(*) AS duplicate_count,
  GROUP_CONCAT(id ORDER BY id ASC) AS document_ids
FROM policy_documents
WHERE document_hash IS NOT NULL AND document_hash <> ''
GROUP BY tenant_id, document_type, document_hash
HAVING COUNT(*) > 1;

-- 2) Canonical row per scoped hash group (lowest id).
WITH canonical AS (
  SELECT MIN(id) AS canonical_id, tenant_id, document_type, document_hash
  FROM policy_documents
  WHERE document_hash IS NOT NULL AND document_hash <> ''
  GROUP BY tenant_id, document_type, document_hash
)
SELECT p.*
FROM policy_documents p
JOIN canonical c
  ON c.tenant_id = p.tenant_id
 AND c.document_type = p.document_type
 AND c.document_hash = p.document_hash
WHERE p.id <> c.canonical_id;

-- 3) Delete duplicate rows (after backing up and cleaning vectors).
-- WARNING: Run only after deleting embeddings for duplicate IDs.
WITH canonical AS (
  SELECT MIN(id) AS canonical_id, tenant_id, document_type, document_hash
  FROM policy_documents
  WHERE document_hash IS NOT NULL AND document_hash <> ''
  GROUP BY tenant_id, document_type, document_hash
)
DELETE p
FROM policy_documents p
JOIN canonical c
  ON c.tenant_id = p.tenant_id
 AND c.document_type = p.document_type
 AND c.document_hash = p.document_hash
WHERE p.id <> c.canonical_id;

-- 4) Metadata consistency checks.
SELECT id, filename, original_filename, document_hash, tenant_id, document_type, upload_date
FROM policy_documents
WHERE filename IS NULL
   OR filename = ''
   OR original_filename IS NULL
   OR original_filename = ''
   OR tenant_id IS NULL
   OR tenant_id = '';

-- 5) Backfill defaults.
UPDATE policy_documents
SET tenant_id = 'default'
WHERE tenant_id IS NULL OR tenant_id = '';

UPDATE policy_documents
SET document_type = 'policy'
WHERE document_type IS NULL OR document_type = '';
