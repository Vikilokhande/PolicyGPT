from pathlib import Path
import logging

from backend.config import LOCAL_MIGRATION_SOURCE
from backend.db import Base, SessionLocal, engine, ensure_policy_documents_schema
from backend.services.document_status import DOCUMENT_STATUS_INDEXING
from backend.services.document_service import (
    get_document_by_original_filename,
    upsert_document,
)
from backend.services.supabase_storage import SupabaseStorageError, upload_pdf

logger = logging.getLogger(__name__)


def migrate_documents():
    source_dir = Path(LOCAL_MIGRATION_SOURCE)

    if not source_dir.exists():
        print(f"Source folder not found: {source_dir}")
        return

    ensure_policy_documents_schema()
    Base.metadata.create_all(bind=engine)

    uploaded = 0
    skipped = 0
    failed = 0

    with SessionLocal() as db:
        for pdf_path in sorted(source_dir.glob("*.pdf")):
            existing = get_document_by_original_filename(pdf_path.name, db=db)

            if existing and existing.url:
                skipped += 1
                print(f"Skipping existing document: {pdf_path.name}")
                continue

            try:
                upload_result = upload_pdf(pdf_path.read_bytes(), pdf_path.name)
                upsert_document(
                    filename=upload_result["filename"],
                    original_filename=pdf_path.name,
                    url=upload_result["public_url"],
                    storage_backend="supabase",
                    local_source_path=None,
                    embedding_status=DOCUMENT_STATUS_INDEXING,
                    db=db,
                )
                uploaded += 1
                print(f"Migrated: {pdf_path.name} -> {upload_result['filename']}")
            except (SupabaseStorageError, ValueError, OSError) as exc:
                failed += 1
                logger.warning("Could not migrate %s: %s", pdf_path, exc)
                print(f"Failed: {pdf_path.name} ({exc})")

        db.commit()

    print(
        f"Migration complete. Uploaded: {uploaded}, skipped: {skipped}, failed: {failed}"
    )


if __name__ == "__main__":
    migrate_documents()
