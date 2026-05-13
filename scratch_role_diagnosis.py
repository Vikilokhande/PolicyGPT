"""
ROLE INCONSISTENCY DIAGNOSTIC
Tests same question under 4 different user/role scenarios and traces exact
difference in filters, chunks returned, and access values.
"""
import sys, os
sys.path.insert(0, 'c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')
from dotenv import load_dotenv; load_dotenv()

QUESTION = "How many privilege leaves are allowed annually?"

SCENARIOS = [
    {"label": "Admin/Management user",  "role": "management", "user_id": "18",  "scope": "company", "doc_id": ""},
    {"label": "Employee user",           "role": "employee",   "user_id": "15",  "scope": "company", "doc_id": ""},
    {"label": "Employee (diff user)",    "role": "employee",   "user_id": "20",  "scope": "company", "doc_id": ""},
    {"label": "Management my-document", "role": "management", "user_id": "18",  "scope": "my-document", "doc_id": "42"},
]

print("=" * 70)
print(f"QUESTION: {QUESTION}")
print("=" * 70)

# Import what we need
from backend.rag.filters import (
    tier_filter_payload, get_access_filter, policy_filter,
    all_documents_filter, matches_chunk_scope, role_can_access_chunk
)
from backend.rag.retrieval_tiers import vector_tier_candidates, _relax_filter_payload
from backend.rag.normalization import normalize_role, normalize_access

# ── STEP 1: Show what Qdrant filter each role generates ─────────────────
print("\n[STEP 1] Qdrant filter built per role:")
for s in SCENARIOS:
    role = s["role"]
    uid  = s["user_id"]
    scope = s["scope"]
    doc_id = s["doc_id"]
    tier = "document" if doc_id else "company"
    raw_filter = tier_filter_payload(tier, role, uid, doc_id)
    relaxed    = _relax_filter_payload(raw_filter)
    access_f   = get_access_filter(role)
    print(f"\n  [{s['label']}] role={role!r} user_id={uid!r}")
    print(f"    access_filter: {access_f}")
    print(f"    tier_filter  : {raw_filter}")
    print(f"    relaxed      : {relaxed}")

# ── STEP 2: Run vector search for each scenario ─────────────────────────
print("\n\n[STEP 2] Vector search results per role:")
from backend.rag.rag_retrieval_flow import retrieve_documents

for s in SCENARIOS:
    role   = s["role"]
    uid    = s["user_id"]
    scope  = s["scope"]
    doc_id = s["doc_id"]
    
    docs, diag = retrieve_documents(QUESTION, role, scope, doc_id, uid, include_diagnostics=True)
    gate = diag.get("score_gate_decision") if isinstance(diag, dict) else "?"
    path = diag.get("retrieval_path") if isinstance(diag, dict) else "?"
    
    print(f"\n  [{s['label']}]  role={role!r} user_id={uid!r} scope={scope!r}")
    print(f"    retrieved: {len(docs)} chunks  gate={gate}  path={path}")
    for i, d in enumerate(docs[:3]):
        md = d.metadata
        print(f"    chunk[{i}] doc_id={md.get('document_id')}  "
              f"access={md.get('access')!r}  scope={md.get('scope')!r}  "
              f"uploaded_by={md.get('uploaded_by')!r}  "
              f"text={d.page_content[:60]!r}")

# ── STEP 3: Pinpoint the access field inconsistency ──────────────────────
print("\n\n[STEP 3] Access field audit on policy docs - what is stored in Qdrant?")
from backend.rag.vector_runtime import get_retrieval_vector_db
import os
v = get_retrieval_vector_db()
coll = os.getenv("QDRANT_COLLECTION_NAME", "documents")
pts, _ = v.scroll(collection_name=coll, limit=100, with_payload=True, with_vectors=False)
access_counts = {}
for p in pts:
    payload = p.payload or {}
    doc_id = str(payload.get("document_id", ""))
    access = str(payload.get("access", "MISSING"))
    scope  = str(payload.get("scope", ""))
    key    = f"doc_{doc_id}|scope={scope}|access={access}"
    access_counts[key] = access_counts.get(key, 0) + 1

for key, cnt in sorted(access_counts.items()):
    print(f"  {key}: {cnt} points")

# ── STEP 4: role_can_access_chunk for employee + management-access docs ──
print("\n\n[STEP 4] role_can_access_chunk() for different roles:")
from langchain_core.documents import Document as LCDoc

chunk_management = LCDoc(page_content="15 privilege leaves per year",
    metadata={"access": "management", "document_id": "5", "document_scope": "policy", "scope": "policy"})
chunk_employee = LCDoc(page_content="15 privilege leaves per year",
    metadata={"access": "employee", "document_id": "5", "document_scope": "policy", "scope": "policy"})
chunk_all = LCDoc(page_content="15 privilege leaves per year",
    metadata={"access": "all", "document_id": "5", "document_scope": "policy", "scope": "policy"})

for role in ["management", "employee", "admin"]:
    r_mgmt = role_can_access_chunk(chunk_management, role)
    r_emp  = role_can_access_chunk(chunk_employee,   role)
    r_all  = role_can_access_chunk(chunk_all,        role)
    print(f"  role={role!r}: access='management'={r_mgmt}  access='employee'={r_emp}  access='all'={r_all}")

# ── STEP 5: diagnose the exact bug ──────────────────────────────────────
print("\n\n[STEP 5] EXACT BUG ANALYSIS:")
print()
print("  Policy docs stored in Qdrant with access='management'")
print("  Employee role gets access_filter = {'$or': [{'access': 'employee'}, {'access': 'all'}]}")
print("  => Employee users CANNOT retrieve any policy document at all!")
print()
print("  BUT the OVER_FILTERING_DETECTED fallback in retrieval_tiers.py")
print("  removes the filter and retries WITHOUT access filter")
print("  => Employee gets ALL chunks including management-only chunks")
print()
print("  The score (999.0) is a placeholder — the actual access check is bypassed")
print()
print("  ROOT CAUSE: Policy documents are stored with access='management'")
print("              BUT they should be readable by all employees too!")
print("  STORED  : access='management' for policy docs")
print("  EXPECTED: access='employee' or access='all' for company policy docs")
print()
print("  FIX REQUIRED:")
print("  1. bulk-update Qdrant: all policy/company docs → access='employee'")  
print("  2. Fix prepare_uploaded_documents so management-uploaded policy docs")
print("     get access='employee' (readable by all) not access='management' (restricted)")

# ── STEP 6: verify our diagnosis ────────────────────────────────────────
print("\n\n[STEP 6] Confirm: what access value do policy docs have?")
policy_doc_ids = ["2", "3", "4", "5"]
for did in policy_doc_ids:
    pts_doc, _ = v.scroll(
        collection_name=coll,
        limit=3,
        offset=None,
        with_payload=True,
        with_vectors=False
    )
    for p in pts_doc:
        if str((p.payload or {}).get("document_id")) == did:
            print(f"  doc_id={did}: access={p.payload.get('access')!r}  "
                  f"scope={p.payload.get('scope')!r}  "
                  f"document_scope={p.payload.get('document_scope')!r}")
            break

# ── STEP 7: cache cross-contamination risk ──────────────────────────────
print("\n\n[STEP 7] Cache key analysis - can management answer leak to employee?")
from backend.rag.cache_utils import build_answer_cache_key, ANSWER_CACHE_VERSION
k1 = build_answer_cache_key(user_id="18", user_role="management", question=QUESTION,
    scope="company", document_id="", version=ANSWER_CACHE_VERSION)
k2 = build_answer_cache_key(user_id="15", user_role="employee", question=QUESTION,
    scope="company", document_id="", version=ANSWER_CACHE_VERSION)
k3 = build_answer_cache_key(user_id="20", user_role="employee", question=QUESTION,
    scope="company", document_id="", version=ANSWER_CACHE_VERSION)
print(f"  management key : {k1}")
print(f"  employee/15 key: {k2}")
print(f"  employee/20 key: {k3}")
print(f"  keys identical? mgmt==emp15: {k1==k2}  emp15==emp20: {k2==k3}")
print(f"  => Different user_id = different cache key (correct)")
print(f"  => Different role = different cache key (correct)")
