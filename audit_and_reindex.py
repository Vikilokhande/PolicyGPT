from pathlib import Path

from backend.core.documents import reindex_document_now
from backend.db import SessionLocal
from backend.models import Document
from backend.rag.vector_store import vector_store_indexed_document_ids
from backend.services.document_status import (
    DOCUMENT_STATUS_DELETED,
    DOCUMENT_STATUS_DELETING,
    normalize_document_status,
)
from backend.services.supabase_storage import SupabaseStorageError, list_pdfs


def _sorted_document_ids(document_ids):
    def sort_key(value):
        normalized = str(value or "").strip()
        if normalized.isdigit():
            return (0, int(normalized))
        return (1, normalized)

    return sorted({str(value).strip() for value in document_ids or [] if str(value).strip()}, key=sort_key)


def _supabase_pdf_names():
    try:
        items = list_pdfs(force_refresh=True)
    except SupabaseStorageError:
        return None

    resolved_names = set()
    for item in items or []:
        if isinstance(item, dict):
            name = (
                item.get("name")
                or item.get("filename")
                or item.get("path")
                or item.get("Key")
                or ""
            )
        else:
            name = getattr(item, "name", None) or str(item or "")

        normalized_name = Path(str(name or "")).name.strip()
        if normalized_name.lower().endswith(".pdf"):
            resolved_names.add(normalized_name)

    return resolved_names


def _storage_document_present(document, supabase_names):
    storage_backend = str(document.storage_backend or "").strip().lower()

    if storage_backend == "supabase":
        if supabase_names is None:
            return True
        return bool((document.filename or "").strip() and document.filename in supabase_names)

    local_source_path = str(document.local_source_path or "").strip()
    return bool(local_source_path and Path(local_source_path).exists())


def _active_mysql_documents():
    supabase_names = _supabase_pdf_names()

    with SessionLocal() as session:
        documents = session.query(Document).order_by(Document.id.asc()).all()

    active_documents = []
    for document in documents:
        normalized_status = normalize_document_status(document.embedding_status)
        if normalized_status in {DOCUMENT_STATUS_DELETING, DOCUMENT_STATUS_DELETED}:
            continue
        if not _storage_document_present(document, supabase_names):
            continue
        active_documents.append(document)

    return active_documents


def main():
    active_documents = _active_mysql_documents()
    mysql_ids = {str(document.id) for document in active_documents}
    indexed_ids = vector_store_indexed_document_ids()
    missing_ids = _sorted_document_ids(mysql_ids - indexed_ids)

    print(f"MySQL active documents: {len(mysql_ids)}")
    print(f"Chroma indexed documents: {len(indexed_ids)}")
    print(f"Missing document ids: {missing_ids}")

    if not missing_ids:
        print("No missing documents detected. Nothing to reindex.")
        return 0

    failures = []
    for document in active_documents:
        document_id = str(document.id)
        if document_id not in missing_ids:
            continue

        document_name = document.original_filename or document.filename or document_id
        print(f"Reindexing {document_id} | {document_name}")
        try:
            result = reindex_document_now(int(document_id), user_id=0, force=False)
            print(
                f"Indexed {document_id} | {result['document_name']} | "
                f"chunk_count={result['chunk_count']} | skipped={result['skipped']}"
            )
        except Exception as exc:
            failures.append((document_id, document_name, str(exc)))
            print(f"FAILED {document_id} | {document_name} | {exc}")

    indexed_after = vector_store_indexed_document_ids()
    remaining_missing = _sorted_document_ids(mysql_ids - indexed_after)

    print(f"Remaining missing ids after reindex: {remaining_missing}")
    if failures:
        print("Failures:")
        for document_id, document_name, detail in failures:
            print(f"- {document_id} | {document_name} | {detail}")

    return 0 if not failures and not remaining_missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
