"""
fix_leave_policy.py
─────────────────────────────────────────────────────────────────────────────
Diagnostic and repair script for the Leave Policy retrieval failure.

Run with:
    cd policy_app
    .venv\Scripts\python fix_leave_policy.py

What it does:
  1. Lists all documents in MySQL and their embedding status
  2. Lists all document_ids currently indexed in ChromaDB
  3. Detects which documents are missing from Chroma
  4. Identifies the Leave_Policy document row and shows its URL/filename
  5. Triggers reindexing for any missing documents
─────────────────────────────────────────────────────────────────────────────
"""

import sys
from pathlib import Path

from backend.db import SessionLocal
from backend.models import Document
from backend.rag.vector_store import vector_store_indexed_document_ids


def _fmt(label, value, width=22):
    return f"  {label:<{width}}: {value}"


def main():
    print("\n" + "=" * 72)
    print("  LEAVE POLICY DIAGNOSTIC REPORT")
    print("=" * 72)

    # ── Step 1: MySQL document inventory ──────────────────────────────────
    print("\n[1] MySQL Document Inventory")
    print("-" * 72)
    with SessionLocal() as session:
        documents = session.query(Document).order_by(Document.id.asc()).all()

    leave_docs = []
    for doc in documents:
        is_leave = bool(
            "leave" in (doc.original_filename or "").lower()
            or "leave" in (doc.filename or "").lower()
        )
        tag = " ← LEAVE POLICY" if is_leave else ""
        print(f"  [{doc.id:>3}] {doc.original_filename or doc.filename:<45} "
              f"status={doc.embedding_status or '?':<12} "
              f"backend={doc.storage_backend or '?':<10}{tag}")
        if is_leave:
            leave_docs.append(doc)

    print(f"\n  Total MySQL documents: {len(documents)}")
    print(f"  Leave-related docs found: {len(leave_docs)}")

    # ── Step 2: ChromaDB index inventory ─────────────────────────────────
    print("\n[2] ChromaDB Index Inventory")
    print("-" * 72)
    indexed_ids = vector_store_indexed_document_ids()
    print(f"  Indexed document IDs: {sorted(indexed_ids)}")
    print(f"  Total indexed: {len(indexed_ids)}")

    # ── Step 3: Gap analysis ─────────────────────────────────────────────
    print("\n[3] Gap Analysis")
    print("-" * 72)
    mysql_ids = {str(doc.id) for doc in documents}
    missing_from_chroma = mysql_ids - indexed_ids
    extra_in_chroma = indexed_ids - mysql_ids

    if missing_from_chroma:
        print(f"  ❌ Missing from ChromaDB: {sorted(missing_from_chroma)}")
    else:
        print("  ✅ All MySQL docs are indexed in ChromaDB")

    if extra_in_chroma:
        print(f"  ⚠️  Stale in ChromaDB (not in MySQL): {sorted(extra_in_chroma)}")

    # ── Step 4: Leave Policy detail ───────────────────────────────────────
    if leave_docs:
        print("\n[4] Leave Policy Document Details")
        print("-" * 72)
        for doc in leave_docs:
            print(_fmt("id", doc.id))
            print(_fmt("original_filename", doc.original_filename))
            print(_fmt("filename", doc.filename))
            print(_fmt("url", (doc.url or "")[:120]))
            print(_fmt("storage_backend", doc.storage_backend))
            print(_fmt("embedding_status", doc.embedding_status))
            print(_fmt("local_source_path", doc.local_source_path))
            print(_fmt("in_chroma", str(doc.id) in indexed_ids))
            print()

    # ── Step 5: Reindex missing documents ────────────────────────────────
    if missing_from_chroma:
        print("\n[5] Reindexing Missing Documents")
        print("-" * 72)
        from backend.core.documents import reindex_document_now
        for doc in documents:
            if str(doc.id) not in missing_from_chroma:
                continue
            name = doc.original_filename or doc.filename or str(doc.id)
            print(f"  → Reindexing [{doc.id}] {name} ...")
            try:
                result = reindex_document_now(int(doc.id), user_id=0, force=True)
                status = "✅ OK" if not result.get("skipped") else "⚠️  skipped"
                print(f"    {status} chunk_count={result.get('chunk_count', 0)}")
            except Exception as exc:
                print(f"    ❌ FAILED: {exc}")
    else:
        print("\n[5] No reindexing needed — all documents indexed ✅")

    # ── Final summary ─────────────────────────────────────────────────────
    indexed_after = vector_store_indexed_document_ids()
    print("\n" + "=" * 72)
    print(f"  Final indexed document count: {len(indexed_after)}")
    print(f"  Indexed IDs: {sorted(indexed_after)}")
    print("=" * 72 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
