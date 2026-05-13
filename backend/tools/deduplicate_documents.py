from __future__ import annotations

import argparse
import logging
from collections import defaultdict

from sqlalchemy import func

from backend.db import SessionLocal
from backend.models import Document
from backend.core.document_indexing import delete_document_vectors, _verified_vector_entry_count
from backend.core.document_jobs import start_document_reindex_job
from backend.rag.rag_cache_version import bump_vector_cache_version
from backend.routes.query_cache import invalidate_response_caches
from backend.services.document_runtime_cache import refresh_document_runtime_cache
from backend.services.document_ingestion_guard import compute_document_hash
from backend.rag.vector_adapter import text_similarity

logger = logging.getLogger("backend.tools.deduplicate")


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(levelname)s %(message)s")


def _best_text_key(document: Document) -> str:
    return " ".join(
        [
            str(document.original_filename or ""),
            str(document.filename or ""),
            str(document.document_hash or ""),
        ]
    ).strip()


def _exact_duplicate_groups(session):
    rows = (
        session.query(Document.document_hash, func.count(Document.id))
        .filter(Document.document_hash.isnot(None))
        .group_by(Document.document_hash)
        .having(func.count(Document.id) > 1)
        .all()
    )
    groups = []
    for document_hash, _count in rows:
        docs = (
            session.query(Document)
            .filter(Document.document_hash == document_hash)
            .order_by(Document.id.asc())
            .all()
        )
        if len(docs) > 1:
            groups.append(docs)
    return groups


def _semantic_duplicate_groups(session, threshold: float):
    docs = (
        session.query(Document)
        .order_by(Document.id.asc())
        .all()
    )
    grouped = defaultdict(list)
    consumed = set()
    for doc in docs:
        if doc.id in consumed:
            continue
        base_key = _best_text_key(doc)
        if not base_key:
            continue
        cluster = [doc]
        for candidate in docs:
            if candidate.id == doc.id or candidate.id in consumed:
                continue
            score = float(text_similarity(base_key, _best_text_key(candidate)) or 0.0)
            if score >= threshold:
                cluster.append(candidate)
                consumed.add(candidate.id)
        if len(cluster) > 1:
            grouped[doc.id] = cluster
    return list(grouped.values())


def _safe_hash_backfill(doc: Document) -> str | None:
    try:
        if doc.document_hash:
            return doc.document_hash
        path = str(doc.local_source_path or "").strip()
        if not path:
            return None
        with open(path, "rb") as handle:
            digest = compute_document_hash(handle.read())
        return digest
    except Exception:
        return None


def _delete_duplicate_doc(session, duplicate: Document, *, dry_run: bool) -> None:
    logger.info("Removing duplicate doc_id=%s filename=%s", duplicate.id, duplicate.filename)
    if dry_run:
        return
    try:
        delete_document_vectors(duplicate.id)
    except Exception as exc:
        logger.warning("Vector cleanup warning for doc_id=%s: %s", duplicate.id, exc)
    session.delete(duplicate)


def run_cleanup(*, semantic_threshold: float, dry_run: bool) -> None:
    with SessionLocal() as session:
        docs = session.query(Document).all()
        for document in docs:
            digest = _safe_hash_backfill(document)
            if digest and document.document_hash != digest:
                document.document_hash = digest
        if not dry_run:
            session.commit()

        exact_groups = _exact_duplicate_groups(session)
        logger.info("Exact duplicate groups: %s", len(exact_groups))
        for group in exact_groups:
            canonical = group[0]
            for duplicate in group[1:]:
                _delete_duplicate_doc(session, duplicate, dry_run=dry_run)
            if not dry_run:
                canonical.embedding_status = "indexing"

        semantic_groups = _semantic_duplicate_groups(session, semantic_threshold)
        logger.info("Semantic duplicate groups: %s", len(semantic_groups))
        for group in semantic_groups:
            canonical = group[0]
            for duplicate in group[1:]:
                _delete_duplicate_doc(session, duplicate, dry_run=dry_run)
            if not dry_run:
                canonical.embedding_status = "indexing"

        if not dry_run:
            session.commit()

            # Requeue canonical docs with missing vectors to enforce 1:1 mapping.
            canonicals = session.query(Document).filter(Document.embedding_status == "indexing").all()
            for canonical in canonicals:
                vector_count = _verified_vector_entry_count(canonical.id)
                if vector_count <= 0:
                    start_document_reindex_job(int(canonical.id), user_id=int(canonical.uploaded_by or 0), force=True)
                else:
                    canonical.embedding_status = "active"

            session.commit()
            bump_vector_cache_version()
            invalidate_response_caches()
            refresh_document_runtime_cache()

    logger.info("Cleanup complete. dry_run=%s", dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(description="Deduplicate documents and resync embeddings.")
    parser.add_argument("--semantic-threshold", type=float, default=0.95)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    _configure_logging(args.verbose)
    run_cleanup(semantic_threshold=float(args.semantic_threshold), dry_run=bool(args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
