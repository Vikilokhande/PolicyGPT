import sys, os
sys.path.insert(0, 'c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')
from dotenv import load_dotenv
load_dotenv()

from backend.rag.vector_runtime import get_retrieval_vector_db
import os

vector_db = get_retrieval_vector_db()
collection_name = os.getenv("QDRANT_COLLECTION_NAME", "documents")

# ── 1. List all unique document_ids in Qdrant ───────────────────────────
print("=" * 60)
print("ALL DOCUMENTS IN QDRANT:")
print("=" * 60)

offset = None
doc_counts = {}
doc_samples = {}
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
        doc_id = str(payload.get("document_id", "MISSING"))
        access = payload.get("access", "")
        source = payload.get("source_name", "") or payload.get("source", "")
        user_id = payload.get("user_id", "")
        scope = payload.get("scope", "")
        doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
        if doc_id not in doc_samples:
            doc_samples[doc_id] = {
                "access": access,
                "source_name": source,
                "user_id": user_id,
                "scope": scope,
            }
    total += len(points)
    if not next_offset:
        break
    offset = next_offset

print(f"Total chunks in Qdrant: {total}")
print()
for doc_id, count in sorted(doc_counts.items()):
    s = doc_samples[doc_id]
    print(f"  doc_id={doc_id:5s}  chunks={count:4d}  "
          f"access={s['access']:12s}  scope={s['scope']:12s}  "
          f"user_id={repr(s['user_id']):6s}  source_name={repr(s['source_name'])}")

# ── 2. Check retrieval_tiers filter for user-document ──────────────────
print()
print("=" * 60)
print("FILTER CHECK FOR scope=my-document:")
print("=" * 60)

from backend.rag.filters import tier_filter_payload
# Simulate what retrieval_vector_search.py does for scope=my-document
for doc_id in sorted(doc_counts.keys()):
    filt = tier_filter_payload("document", "management", "18", doc_id)
    print(f"  doc_id={doc_id} -> filter={filt}")
