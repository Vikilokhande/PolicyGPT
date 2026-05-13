import re

content = open("backend/core/system_sync.py", encoding="utf-8").read()

# Find the exact function text
start_marker = "def _vector_document_entry_counts():"
end_marker = "    return counts, True"

start_idx = content.find(start_marker)
if start_idx == -1:
    print("START NOT FOUND")
    exit(1)

# find the first occurrence of end_marker after start_idx
end_idx = content.find(end_marker, start_idx)
if end_idx == -1:
    print("END NOT FOUND")
    exit(1)

end_idx += len(end_marker)

old_func = content[start_idx:end_idx]
print("OLD:\n" + old_func + "\n---")

new_func = '''def _vector_document_entry_counts():
    from backend.rag.vector_store import get_vector_db

    try:
        vector_db = get_vector_db()
        try:
            # Paginate through ALL Qdrant points.
            # A 1000-point single-page cap misses documents when PDFs have many chunks
            # (e.g. 19 docs x 80 chunks = 1520+ points, so only ~12 docs were ever seen).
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
                all_payloads.extend([p.payload for p in points])
                if next_offset is None:
                    break  # No more pages
            records = {"metadatas": all_payloads}
        except Exception as e:
            logger.warning(f"Qdrant paginated scroll failed: {str(e)}")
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
    return counts, True'''

content = content[:start_idx] + new_func + content[end_idx:]
open("backend/core/system_sync.py", "w", encoding="utf-8").write(content)
print("PATCHED OK")
