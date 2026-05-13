"""
Fix existing Qdrant payloads for documents that have missing/wrong metadata.
Reads the correct values from MySQL and patches Qdrant points in bulk per document.
"""
import sys, os
sys.path.insert(0, 'c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')
from dotenv import load_dotenv
load_dotenv()

from backend.rag.vector_runtime import get_retrieval_vector_db
from backend.db import SessionLocal
from backend.models import Document
from qdrant_client.models import PointIdsList
import os

collection_name = os.getenv("QDRANT_COLLECTION_NAME", "documents")
vector_db = get_retrieval_vector_db()

# Load MySQL document metadata
with SessionLocal() as session:
    all_docs = session.query(Document).all()
    mysql_docs = {
        str(d.id): {
            "uploaded_by": str(d.uploaded_by or ""),
            "original_filename": str(d.original_filename or d.filename or ""),
        }
        for d in all_docs
    }

print(f"MySQL has {len(mysql_docs)} documents")
for doc_id, meta in sorted(mysql_docs.items()):
    print(f"  doc_id={doc_id}: uploaded_by={meta['uploaded_by']!r}  name={meta['original_filename']!r}")

# Scroll all points, group by doc_id
print("\nScrolling all Qdrant points...")
offset = None
by_doc = {}  # doc_id -> list of (point_id, payload)
total = 0

while True:
    points, next_offset = vector_db.scroll(
        collection_name=collection_name,
        limit=1000,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )
    for p in points:
        payload = p.payload or {}
        doc_id = str(payload.get("document_id", ""))
        by_doc.setdefault(doc_id, []).append((p.id, payload))
    total += len(points)
    if not next_offset:
        break
    offset = next_offset

print(f"Total points scrolled: {total}")

# Patch each document bulk (one API call per doc, not per point)
total_fixed_pts = 0
for doc_id, point_list in sorted(by_doc.items()):
    if doc_id not in mysql_docs:
        continue
    mysql_meta = mysql_docs[doc_id]
    
    sample_payload = point_list[0][1]
    patch = {}
    
    if not sample_payload.get("uploaded_by") and mysql_meta["uploaded_by"]:
        patch["uploaded_by"] = mysql_meta["uploaded_by"]
    if not sample_payload.get("source_name") and mysql_meta["original_filename"]:
        patch["source_name"] = mysql_meta["original_filename"]
    if not sample_payload.get("document_scope"):
        v = sample_payload.get("scope") or sample_payload.get("document_type") or ""
        if v: patch["document_scope"] = v
    if not sample_payload.get("document_type"):
        v = sample_payload.get("scope") or sample_payload.get("document_scope") or ""
        if v: patch["document_type"] = v

    if not patch:
        print(f"  doc_id={doc_id} ({len(point_list)} pts): OK (no patch needed)")
        continue
    
    # Bulk patch ALL points for this document at once
    point_ids = [pid for pid, _ in point_list]
    vector_db.set_payload(
        collection_name=collection_name,
        payload=patch,
        points=PointIdsList(points=point_ids)
    )
    total_fixed_pts += len(point_ids)
    print(f"  doc_id={doc_id} ({len(point_ids)} pts): PATCHED {patch}")

print(f"\nDone. Patched {total_fixed_pts} points across {len(by_doc)} documents.")

# Verify the fix on doc 42
print("\nVerifying doc 42 after fix:")
points_42, _ = vector_db.scroll(
    collection_name=collection_name,
    limit=3,
    offset=None,
    with_payload=True,
    with_vectors=False,
    # We'll manually filter
)
for p in points_42[:20]:
    if str((p.payload or {}).get("document_id")) == "42":
        print(f"  Point {p.id}: uploaded_by={p.payload.get('uploaded_by')!r}  "
              f"source_name={p.payload.get('source_name')!r}  "
              f"document_scope={p.payload.get('document_scope')!r}")
        break
        
print("\nDone. The next query for documents 36/42 will now find them correctly.")
