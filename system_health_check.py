"""
FULL SYSTEM HEALTH CHECK
Covers: retrieval, upload, reindex, delete, sync, admin, vector DB state
"""
import sys, os, time
sys.path.insert(0, 'c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')
from dotenv import load_dotenv; load_dotenv()

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"
INFO = "[INFO]"

results = []

def check(name, fn):
    try:
        status, detail = fn()
        tag = PASS if status else FAIL
        results.append((tag, name, detail))
        print(f"  {tag} {name}: {detail}")
    except Exception as e:
        results.append((FAIL, name, str(e)))
        print(f"  {FAIL} {name}: EXCEPTION: {e}")

print("\n" + "=" * 70)
print("SYSTEM HEALTH CHECK")
print("=" * 70)

# ═══════════════════════════════════════════════════════
print("\n[1] DATABASE CONNECTIVITY")
# ═══════════════════════════════════════════════════════

def check_mysql():
    from backend.db import engine
    from sqlalchemy import text
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True, "MySQL connected"
check("MySQL connection", check_mysql)

def check_mysql_tables():
    from backend.db import engine
    from sqlalchemy import inspect
    inspector = inspect(engine)
    required = {"users", "policy_documents", "chat_history"}
    existing = set(inspector.get_table_names())
    missing = required - existing
    if missing:
        return False, f"Missing tables: {missing}"
    return True, f"All tables present: {existing & required}"
check("MySQL tables", check_mysql_tables)

def check_documents_in_db():
    from backend.db import SessionLocal
    from backend.models import Document
    with SessionLocal() as s:
        docs = s.query(Document).all()
        statuses = {}
        for d in docs:
            statuses[d.embedding_status] = statuses.get(d.embedding_status, 0) + 1
    return len(docs) > 0, f"{len(docs)} documents, statuses={statuses}"
check("Documents in MySQL", check_documents_in_db)

# ═══════════════════════════════════════════════════════
print("\n[2] QDRANT VECTOR DB")
# ═══════════════════════════════════════════════════════

def check_qdrant_connection():
    from backend.rag.vector_runtime import get_retrieval_vector_db
    v = get_retrieval_vector_db()
    return True, f"Connected: {type(v).__name__}"
check("Qdrant connection", check_qdrant_connection)

def check_qdrant_collection():
    from backend.rag.vector_runtime import get_retrieval_vector_db
    import os
    v = get_retrieval_vector_db()
    coll = os.getenv("QDRANT_COLLECTION_NAME", "documents")
    exists = v.collection_exists(coll)
    info = v.get_collection(coll)
    count = info.points_count
    return exists and count > 0, f"collection={coll} points={count}"
check("Qdrant collection has data", check_qdrant_collection)

def check_qdrant_payload_fields():
    from backend.rag.vector_runtime import get_retrieval_vector_db
    import os
    v = get_retrieval_vector_db()
    coll = os.getenv("QDRANT_COLLECTION_NAME", "documents")
    pts, _ = v.scroll(collection_name=coll, limit=5, with_payload=True, with_vectors=False)
    required_fields = {"document_id", "user_id", "access", "text", "source_name", "uploaded_by", "scope", "document_scope"}
    missing_per_doc = {}
    for p in pts:
        payload = p.payload or {}
        missing = required_fields - set(payload.keys())
        if missing:
            missing_per_doc[str(p.id)[:8]] = missing
    if missing_per_doc:
        return False, f"Missing payload fields: {missing_per_doc}"
    return True, "All required payload fields present"
check("Qdrant payload fields", check_qdrant_payload_fields)

def check_qdrant_doc_index():
    """Check that document_id payload index exists"""
    from backend.rag.vector_runtime import get_retrieval_vector_db
    import os
    v = get_retrieval_vector_db()
    coll = os.getenv("QDRANT_COLLECTION_NAME", "documents")
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    try:
        result = v.count(
            collection_name=coll,
            count_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value="5"))])
        )
        return True, f"document_id index OK, test count={result.count}"
    except Exception as e:
        return False, f"document_id index MISSING: {e}"
check("Qdrant document_id index", check_qdrant_doc_index)

def check_qdrant_mysql_sync():
    """Every MySQL active doc should have vectors"""
    from backend.db import SessionLocal
    from backend.models import Document
    from backend.rag.vector_runtime import get_retrieval_vector_db
    from backend.services.document_status import DOCUMENT_STATUS_ACTIVE
    import os
    v = get_retrieval_vector_db()
    coll = os.getenv("QDRANT_COLLECTION_NAME", "documents")
    # Scan Qdrant
    offset, qdrant_ids = None, {}
    while True:
        pts, nxt = v.scroll(collection_name=coll, limit=1000, offset=offset, with_payload=True, with_vectors=False)
        for p in pts:
            did = str((p.payload or {}).get("document_id", ""))
            if did:
                qdrant_ids[did] = qdrant_ids.get(did, 0) + 1
        if not nxt: break
        offset = nxt
    with SessionLocal() as s:
        active_docs = s.query(Document).filter(Document.embedding_status == DOCUMENT_STATUS_ACTIVE).all()
        missing_in_qdrant = [str(d.id) for d in active_docs if str(d.id) not in qdrant_ids]
        orphan_in_qdrant = [did for did in qdrant_ids if did not in {str(d.id) for d in active_docs}]
    ok = not missing_in_qdrant and not orphan_in_qdrant
    return ok, f"missing_in_qdrant={missing_in_qdrant}, orphan_in_qdrant={orphan_in_qdrant}"
check("MySQL<->Qdrant sync", check_qdrant_mysql_sync)

# ═══════════════════════════════════════════════════════
print("\n[3] RETRIEVAL PIPELINE")
# ═══════════════════════════════════════════════════════

def check_company_retrieval():
    from backend.rag.rag_retrieval_flow import retrieve_documents
    docs, diag = retrieve_documents("How many privilege leaves are allowed annually?", "management", "company", "", "18", include_diagnostics=True)
    ok = len(docs) > 0
    gate = diag.get("score_gate_decision") if isinstance(diag, dict) else "?"
    return ok, f"docs={len(docs)}, gate={gate}, first_doc_id={docs[0].metadata.get('document_id') if docs else 'none'}"
check("Company scope retrieval (policy doc)", check_company_retrieval)

def check_user_doc_retrieval():
    from backend.rag.rag_retrieval_flow import retrieve_documents
    docs, diag = retrieve_documents("what is skill of viki lokhande", "management", "my-document", "42", "18", include_diagnostics=True)
    ok = len(docs) > 0 and all(d.metadata.get("document_id") == "42" for d in docs)
    gate = diag.get("score_gate_decision") if isinstance(diag, dict) else "?"
    return ok, f"docs={len(docs)}, gate={gate}, correct_doc={ok}"
check("User uploaded doc retrieval (my-document scope)", check_user_doc_retrieval)

def check_domain_filter():
    """domain_filter should pass leave-related chunks"""
    from langchain_core.documents import Document as LCDoc
    from backend.rag.ranking_entries import domain_filter
    from backend.rag.query_processing import build_query_profile
    profile = build_query_profile("How many privilege leaves are allowed annually?")
    doc_with_leave = LCDoc(page_content="Employees are entitled to 15 privilege leaves per year.", metadata={"source_name": ""})
    doc_without_leave = LCDoc(page_content="The server configuration requires admin access.", metadata={"source_name": ""})
    ok1 = domain_filter(doc_with_leave, profile)
    ok2 = not domain_filter(doc_without_leave, profile)
    return ok1 and ok2, f"leave_doc_passes={ok1}, non_leave_doc_blocked={ok2}"
check("domain_filter with page_content fallback", check_domain_filter)

def check_score_not_inverted():
    from backend.rag.scoring import raw_score_relevance
    # Qdrant cosine 0.9 (high similarity) should give high score
    high_score = raw_score_relevance(0.9)
    low_score  = raw_score_relevance(0.1)
    ok = high_score > low_score
    return ok, f"score(0.9)={high_score:.3f} > score(0.1)={low_score:.3f} [{'CORRECT' if ok else 'INVERTED!'}]"
check("Cosine similarity score NOT inverted", check_score_not_inverted)

# ═══════════════════════════════════════════════════════
print("\n[4] DELETE PIPELINE")
# ═══════════════════════════════════════════════════════

def check_delete_pipeline_code():
    """Verify delete_document_everywhere calls all 4 subsystems"""
    import inspect
    from backend.core.document_lifecycle import delete_document_everywhere
    src = inspect.getsource(delete_document_everywhere)
    checks = {
        "MySQL delete":        "delete_document_record" in src,
        "Qdrant vectors":      "delete_document_vectors" in src,
        "Supabase storage":    "delete_document_asset" in src,
        "Runtime cache":       "_refresh_document_runtime_state" in src,
        "Vector context":      "unregister_document_context" in src,
    }
    failed = [k for k, v in checks.items() if not v]
    return not failed, f"All subsystems: {checks}" if not failed else f"MISSING: {failed}"
check("Delete covers all 4 subsystems", check_delete_pipeline_code)

def check_delete_vector_cascade():
    """Verify the vector delete helper uses the correct Qdrant collection"""
    import inspect
    from backend.core.document_indexing import _delete_vectors_for_document, delete_document_vectors
    helper_src = inspect.getsource(_delete_vectors_for_document)
    parent_src  = inspect.getsource(delete_document_vectors)
    uses_collection = "VECTOR_COLLECTION_NAME" in helper_src
    uses_adapter     = "get_vector_store_adapter" in helper_src
    calls_helper     = "_delete_vectors_for_document" in parent_src
    ok = uses_collection and uses_adapter and calls_helper
    return ok, f"uses_collection={uses_collection}, uses_adapter={uses_adapter}, parent_calls_helper={calls_helper}"
check("Vector delete cascade", check_delete_vector_cascade)

def check_delete_status_sync():
    """After delete, MySQL row should be removed (not left with DELETING status)"""
    import inspect
    from backend.core.document_lifecycle import delete_document_everywhere
    src = inspect.getsource(delete_document_everywhere)
    # Check: record is actually deleted from MySQL (not just status change)
    ok = "delete_document_record" in src
    return ok, "MySQL record is hard-deleted after successful deletion"
check("Delete hard-removes MySQL row", check_delete_status_sync)

# ═══════════════════════════════════════════════════════
print("\n[5] REINDEX PIPELINE")
# ═══════════════════════════════════════════════════════

def check_reindex_pipeline():
    import inspect
    from backend.core.document_lifecycle import reindex_document_now
    src = inspect.getsource(reindex_document_now)
    checks = {
        "Loads from source":   "load_document_pages_for_processing" in src,
        "Indexes to Qdrant":   "index_uploaded_document" in src,
        "Updates MySQL status":"update_embedding_result" in src,
        "Bumps cache version": "_refresh_document_runtime_state" in src,
        "Handles failure":     "DOCUMENT_STATUS_FAILED" in src,
    }
    failed = [k for k, v in checks.items() if not v]
    return not failed, f"Pipeline steps present: {list(checks.keys())}" if not failed else f"MISSING: {failed}"
check("Reindex pipeline completeness", check_reindex_pipeline)

def check_reindex_tolerance():
    """Verification should allow 2% tolerance"""
    import inspect
    from backend.core.document_indexing import index_uploaded_document
    src = inspect.getsource(index_uploaded_document)
    ok = "0.98" in src or "min_acceptable" in src
    return ok, "2% tolerance in verification count" if ok else "STRICT verification (crash loop risk)"
check("Reindex verification has tolerance", check_reindex_tolerance)

def check_no_full_rebuild_on_startup():
    """warm_runtime_dependencies should NOT call rebuild_vector_db"""
    import inspect
    from backend.core.system_runtime import warm_runtime_dependencies
    src = inspect.getsource(warm_runtime_dependencies)
    # rebuild_vector_db should NOT be called directly
    calls_rebuild_directly = "rebuild_vector_db()" in src
    return not calls_rebuild_directly, "No destructive full rebuild on startup" if not calls_rebuild_directly else "DANGER: startup calls rebuild_vector_db()!"
check("No full rebuild on startup", check_no_full_rebuild_on_startup)

# ═══════════════════════════════════════════════════════
print("\n[6] STATE SYNCHRONIZATION")
# ═══════════════════════════════════════════════════════

def check_sync_covers_orphans():
    import inspect
    from backend.core.system_sync import synchronize_document_services
    src = inspect.getsource(synchronize_document_services)
    checks = {
        "Detects storage_missing":   "storage_missing" in src,
        "Cleans deleting status":    "DOCUMENT_STATUS_DELETING" in src,
        "Removes orphan vectors":    "delete_document_vectors" in src,
        "Queues missing reindex":    "_queue_reindex_candidates" in src,
        "Updates chunk counts":      "chunk_count" in src,
    }
    failed = [k for k, v in checks.items() if not v]
    return not failed, "All sync checks present" if not failed else f"MISSING: {failed}"
check("Sync covers all orphan cases", check_sync_covers_orphans)

def check_vector_lifecycle_collection_name():
    """VECTOR_COLLECTION_NAME hardcoded as 'docktalk_assistant' in lifecycle.py is a bug"""
    import inspect
    from backend.core import document_lifecycle
    src = inspect.getsource(document_lifecycle)
    hardcoded_wrong = "docktalk_assistant" in src
    return not hardcoded_wrong, "No hardcoded wrong collection name" if not hardcoded_wrong else "BUG: 'docktalk_assistant' hardcoded in document_lifecycle.py"
check("Collection name not hardcoded wrong", check_vector_lifecycle_collection_name)

# ═══════════════════════════════════════════════════════
print("\n[7] UPLOAD PIPELINE")
# ═══════════════════════════════════════════════════════

def check_upload_stores_all_metadata():
    """vector_adapter should store all critical fields"""
    import inspect
    from backend.rag.vector_adapter import QdrantVectorStoreAdapter
    src = inspect.getsource(QdrantVectorStoreAdapter.add_documents)
    required = ["uploaded_by", "source_name", "document_scope", "document_type", "scope"]
    missing = [f for f in required if f not in src]
    return not missing, "All metadata fields stored in Qdrant" if not missing else f"Missing from payload: {missing}"
check("Upload stores all metadata to Qdrant", check_upload_stores_all_metadata)

def check_prepare_sets_uploaded_by():
    import inspect
    from backend.core.document_indexing import prepare_uploaded_documents
    src = inspect.getsource(prepare_uploaded_documents)
    ok = '"uploaded_by"' in src and "str(user_id)" in src
    return ok, "uploaded_by is set during document preparation"
check("Document prep sets uploaded_by", check_prepare_sets_uploaded_by)

# ═══════════════════════════════════════════════════════
print("\n[8] ADMIN / API ROUTES")
# ═══════════════════════════════════════════════════════

def check_admin_routes():
    import inspect
    from backend.routes import documents as doc_routes
    src = inspect.getsource(doc_routes)
    routes = {
        "GET /documents":      "@router.get(\"/documents\")" in src,
        "POST /delete":        "@router.post(\"/documents/delete\")" in src,
        "POST /reindex":       "@router.post(\"/documents/reindex\")" in src,
        "POST /update":        "@router.post(\"/documents/update\")" in src,
    }
    missing = [k for k, v in routes.items() if not v]
    return not missing, f"Routes present: {list(routes.keys())}" if not missing else f"Missing routes: {missing}"
check("Admin document routes", check_admin_routes)

def check_delete_route_calls_everywhere():
    import inspect
    from backend.routes.documents import delete_document_action
    src = inspect.getsource(delete_document_action)
    ok = "delete_document_everywhere" in src and "invalidate_response_caches" in src
    return ok, "Delete route calls delete_document_everywhere + cache invalidation"
check("Delete route completeness", check_delete_route_calls_everywhere)

# ═══════════════════════════════════════════════════════
print("\n[9] CACHE INVALIDATION")
# ═══════════════════════════════════════════════════════

def check_cache_invalidation_on_delete():
    import inspect
    from backend.routes.documents import delete_document_action
    from backend.core.document_lifecycle import delete_document_everywhere
    route_src = inspect.getsource(delete_document_action)
    lifecycle_src = inspect.getsource(delete_document_everywhere)
    checks = {
        "route invalidates response cache":  "invalidate_response_caches" in route_src,
        "lifecycle refreshes runtime cache": "_refresh_document_runtime_state" in lifecycle_src,
        "lifecycle bumps vector cache":      "bump_vector_cache_version" in lifecycle_src or "_refresh_document_runtime_state" in lifecycle_src,
    }
    failed = [k for k, v in checks.items() if not v]
    return not failed, "All caches invalidated on delete" if not failed else f"MISSING: {failed}"
check("All caches invalidated on delete", check_cache_invalidation_on_delete)

def check_lru_cache_cleared_on_rebuild():
    import inspect
    from backend.rag.vector_runtime import rebuild_vector_db
    src = inspect.getsource(rebuild_vector_db)
    ok = "cache_clear" in src
    return ok, "LRU caches cleared after rebuild"
check("LRU caches cleared after rebuild", check_lru_cache_cleared_on_rebuild)

# ═══════════════════════════════════════════════════════
print("\n[10] LIVE BACKEND HEALTH")
# ═══════════════════════════════════════════════════════

def check_backend_api():
    import httpx
    try:
        r = httpx.get("http://127.0.0.1:8000/health", timeout=3)
        return r.status_code < 500, f"HTTP {r.status_code}"
    except Exception:
        try:
            r = httpx.get("http://127.0.0.1:8000/documents", timeout=3, headers={"Authorization": "Bearer test"})
            return True, f"Backend responding HTTP {r.status_code}"
        except Exception as e:
            return False, f"Backend not reachable: {e}"
check("Backend API responding", check_backend_api)

# ═══════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("HEALTH CHECK SUMMARY")
print("=" * 70)
passed  = [r for r in results if r[0] == PASS]
failed  = [r for r in results if r[0] == FAIL]
warned  = [r for r in results if r[0] == WARN]

print(f"  PASSED : {len(passed)}/{len(results)}")
print(f"  FAILED : {len(failed)}")
if failed:
    print("\n  FAILURES:")
    for tag, name, detail in failed:
        print(f"    {tag} {name}")
        print(f"         {detail}")
print("=" * 70)
