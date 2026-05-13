import sys, os
sys.path.insert(0, 'c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')
from dotenv import load_dotenv
load_dotenv()

# ── Simulate a "my-document" query about the newly uploaded doc ──────────
# From Qdrant scan: recently uploaded docs are doc_id=36 and doc_id=42
# User 18 is asking, but doc 36 belongs to user_id=5
# doc 42 has user_id='' (not linked to any user)

QUESTION = "what is skill of viki lokhande"
USER_ROLE = "management"
USER_ID   = "18"

print("=" * 65)
print(f"QUESTION: {QUESTION}")
print(f"USER_ID : {USER_ID}  USER_ROLE: {USER_ROLE}")
print("=" * 65)

# ── Check each doc accessibility ─────────────────────────────────────────
from backend.rag.filters import tier_filter_payload, matches_chunk_scope, user_documents_filter
from backend.rag.normalization import normalize_document_id

for doc_id, doc_name, d_access, d_uid, d_scope in [
    ("36", "Viki_Lokhande_report_.pdf", "employee", "5",  "user_upload"),
    ("42", "new_viki_resume.pdf",        "management","",   "policy"),
]:
    print(f"\n--- doc_id={doc_id} ({doc_name}) ---")
    print(f"  stored: access={d_access}, user_id={d_uid!r}, scope={d_scope}")
    
    # Filter for my-document scope with this doc_id
    filt_doc = tier_filter_payload("document", USER_ROLE, USER_ID, doc_id)
    print(f"  tier=document filter: {filt_doc}")
    
    # Filter for user scope
    filt_user = user_documents_filter(USER_ID)
    print(f"  user_documents_filter({USER_ID}): {filt_user}")
    
    # Simulate chunk metadata and check matches_chunk_scope
    from langchain_core.documents import Document
    fake_chunk = Document(
        page_content="skills python java",
        metadata={
            "document_id": doc_id,
            "access": d_access,
            "user_id": d_uid,
            "uploaded_by": d_uid,
            "document_scope": d_scope,
            "scope": d_scope,
            "document_type": d_scope,
            "source_name": doc_name,
        }
    )
    
    for scope_val in ["my-document", "company", "all"]:
        result = matches_chunk_scope(fake_chunk, USER_ROLE, scope_val, doc_id, USER_ID)
        print(f"  matches_chunk_scope(scope={scope_val!r}, doc_id={doc_id!r}, user_id={USER_ID!r}) = {result}")

# ── Now check: what Qdrant filter is built for scope=my-document query? ──
print("\n" + "=" * 65)
print("FILTER BUILT FOR scope=my-document, no specific document_id:")
print("=" * 65)
from backend.rag.retrieval_vector_search import vector_candidates
# Check what filter is built for all_documents scope
from backend.rag.filters import all_documents_filter
f_all = all_documents_filter(USER_ROLE, USER_ID)
print(f"all_documents_filter: {f_all}")

# What about the tier_filter_payload for 'document' tier without document_id?
f_doc_notid = tier_filter_payload("document", USER_ROLE, USER_ID, "")
print(f"tier_filter(document, no doc_id): {f_doc_notid}")

# ── Check if doc 42 would match user_documents_filter(18) ──────────────
print("\n" + "=" * 65)
print("WHY doc 42 (new_viki_resume) doesn't show up for user 18:")
print("=" * 65)
print(f"  doc_42.user_id='' (empty) -- user_documents_filter needs user_id='18' OR uploaded_by='18'")
print(f"  doc_42.uploaded_by='' (empty) -- mismatch")
print(f"  doc_36.user_id='5' -- user_documents_filter(18) needs user_id='18', mismatch")
print(f"  doc_36.uploaded_by='5' -- mismatch")
print()
print("  VERDICT: Neither doc matches user_id=18 in Qdrant metadata!")
print("  FIX: Check what user_id is stored in MySQL for the newly uploaded documents.")

# ── Check MySQL for document ownership ──────────────────────────────────
print("\n" + "=" * 65)
print("MYSQL: Document ownership check:")
print("=" * 65)
from backend.db import SessionLocal
from backend.models import Document

with SessionLocal() as session:
    docs = session.query(Document).filter(Document.id.in_([36, 42])).all()
    if not docs:
        docs = session.query(Document).order_by(Document.id.desc()).limit(5).all()
    for d in docs:
        print(f"  id={d.id} name={d.original_filename!r} "
              f"uploaded_by={d.uploaded_by!r} status={d.embedding_status!r}")
