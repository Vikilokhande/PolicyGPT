"""
HR POLICY RETRIEVAL + CROSS-CACHE HIT VERIFICATION
Tests:
  1. HR policy docs retrieved correctly by management vs employee
  2. No cross-role cache leakage (employee cannot hit management's cache)
  3. No cross-user cache leakage (user A's answer not served to user B)
  4. Cache miss/hit cycle is per-user-per-role isolated
"""
import sys, os
sys.path.insert(0, 'c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')
from dotenv import load_dotenv; load_dotenv()

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"
results = []

def check(name, fn):
    try:
        ok, detail = fn()
        tag = PASS if ok else FAIL
        results.append((tag, name, detail))
        print(f"  {tag} {name}")
        print(f"       {detail}")
    except Exception as e:
        results.append((FAIL, name, str(e)))
        print(f"  {FAIL} {name}")
        print(f"       EXCEPTION: {e}")
        import traceback; traceback.print_exc()

from backend.rag.rag_retrieval_flow import retrieve_documents
from backend.rag.cache_utils import (
    ANSWER_CACHE, ANSWER_CACHE_VERSION,
    build_answer_cache_key, set_cached_answer, get_cached_answer,
    build_answer_cache_payload, clear_answer_cache
)

HR_QUESTIONS = [
    "How many privilege leaves are allowed annually?",
    "What is the leave encashment policy?",
    "Who approves leave requests?",
    "What is the notice period for resignation?",
]

SCENARIOS = [
    {"label": "Management/Admin",  "role": "management", "user_id": "18"},
    {"label": "Employee user-15",  "role": "employee",   "user_id": "15"},
    {"label": "Employee user-20",  "role": "employee",   "user_id": "20"},
]

# ── Phase 1: HR retrieval consistency across roles ──────────────────────
print("\n" + "="*68)
print("PHASE 1: HR POLICY RETRIEVAL PER ROLE")
print("="*68)

def check_hr_retrieval_per_role():
    """All roles should retrieve HR/Leave policy doc (doc_id=5)"""
    role_results = {}
    for s in SCENARIOS:
        docs, diag = retrieve_documents(
            HR_QUESTIONS[0], s["role"], "company", "", s["user_id"],
            include_diagnostics=True
        )
        gate = diag.get("score_gate_decision") if isinstance(diag, dict) else "?"
        doc_ids = list({d.metadata.get("document_id") for d in docs})
        role_results[s["label"]] = {
            "doc_count": len(docs), "gate": gate, "doc_ids": doc_ids,
            "access_values": list({d.metadata.get("access") for d in docs})
        }
    
    all_retrieved = all(r["doc_count"] > 0 for r in role_results.values())
    all_passed = all(r["gate"] == "passed" for r in role_results.values())
    consistent = len({str(sorted(r["doc_ids"])) for r in role_results.values()}) == 1
    detail_lines = [f"{lbl}: docs={r['doc_count']} gate={r['gate']} doc_ids={r['doc_ids']} access={r['access_values']}"
                    for lbl, r in role_results.items()]
    detail = " | ".join(detail_lines) + f" | consistent={consistent}"
    return all_retrieved and all_passed and consistent, detail

check("HR leave policy retrieval - all roles consistent", check_hr_retrieval_per_role)

def check_hr_multiple_questions():
    """4 different HR questions should all return doc_id=5 (Leave_Policy) or doc_id=3 (HR_POLICY)"""
    HR_DOC_IDS = {"3", "5"}
    all_ok = True
    detail_parts = []
    for q in HR_QUESTIONS:
        for s in SCENARIOS:
            docs, _ = retrieve_documents(q, s["role"], "company", "", s["user_id"], include_diagnostics=True)
            doc_ids = {d.metadata.get("document_id") for d in docs}
            hit_hr = bool(doc_ids & HR_DOC_IDS)
            if not hit_hr and docs:
                all_ok = False
            detail_parts.append(f"Q={q[:30]!r}|{s['role']}:docs={len(docs)},hr_hit={hit_hr}")
    return all_ok, " | ".join(detail_parts)

check("HR multiple questions all routes to HR docs", check_hr_multiple_questions)


# ── Phase 2: Cross-role cache isolation ────────────────────────────────
print("\n" + "="*68)
print("PHASE 2: CROSS-ROLE CACHE ISOLATION")
print("="*68)

def check_cache_keys_per_role():
    """Each role+user combination must produce a unique cache key"""
    Q = HR_QUESTIONS[0]
    keys = {}
    for s in SCENARIOS:
        key = build_answer_cache_key(
            user_id=s["user_id"],
            user_role=s["role"],
            question=Q,
            scope="company",
            document_id="",
            version=ANSWER_CACHE_VERSION,
        )
        keys[s["label"]] = key
    
    all_unique = len(set(keys.values())) == len(keys)
    detail = " | ".join(f"{lbl}={k[:12]}..." for lbl, k in keys.items())
    detail += f" | all_unique={all_unique}"
    return all_unique, detail

check("Cache keys unique per role+user", check_cache_keys_per_role)


def check_no_cross_role_cache_hit():
    """Storing management cache must NOT be returned for employee lookup"""
    clear_answer_cache()
    Q = HR_QUESTIONS[0]
    doc_ids = ["5"]
    
    # Write a management-user cache entry
    mgmt_key = build_answer_cache_key(
        user_id="18", user_role="management", question=Q,
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    payload = build_answer_cache_payload(
        answer_text="Management answer: 15 privilege leaves per year.",
        sources=["Leave_Policy.pdf"],
        retrieved_chunks=5,
        document_ids=doc_ids,
    )
    set_cached_answer(mgmt_key, payload)
    
    # Employee key must MISS
    emp_key = build_answer_cache_key(
        user_id="15", user_role="employee", question=Q,
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    emp_result, emp_status = get_cached_answer(emp_key)
    mgmt_result, mgmt_status = get_cached_answer(mgmt_key)
    
    emp_miss  = emp_result is None
    mgmt_hit  = mgmt_result is not None
    no_leak   = emp_miss and mgmt_hit
    detail = (f"mgmt_hit={mgmt_hit}(status={mgmt_status}) | "
              f"emp15_miss={emp_miss}(status={emp_status}) | "
              f"no_cross_leak={no_leak}")
    clear_answer_cache()
    return no_leak, detail

check("Management cache NOT served to employee (cross-role block)", check_no_cross_role_cache_hit)


def check_no_cross_user_cache_hit():
    """User-A's answer must NOT be served to User-B even if same role"""
    clear_answer_cache()
    Q = HR_QUESTIONS[0]
    doc_ids = ["5"]
    
    # Write employee-15 cache entry
    user15_key = build_answer_cache_key(
        user_id="15", user_role="employee", question=Q,
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    payload = build_answer_cache_payload(
        answer_text="Employee15 answer: 15 privilege leaves.",
        sources=["Leave_Policy.pdf"],
        retrieved_chunks=5,
        document_ids=doc_ids,
    )
    set_cached_answer(user15_key, payload)
    
    # User-20 (same role) must MISS
    user20_key = build_answer_cache_key(
        user_id="20", user_role="employee", question=Q,
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    user20_result, user20_status = get_cached_answer(user20_key)
    user15_result, user15_status = get_cached_answer(user15_key)
    
    cross_miss = user20_result is None
    orig_hit   = user15_result is not None
    no_leak    = cross_miss and orig_hit
    detail = (f"user15_hit={orig_hit}(status={user15_status}) | "
              f"user20_miss={cross_miss}(status={user20_status}) | "
              f"no_cross_leak={no_leak}")
    clear_answer_cache()
    return no_leak, detail

check("User-15 cache NOT served to User-20 (cross-user block)", check_no_cross_user_cache_hit)


def check_same_user_same_role_cache_hit():
    """Same user same role SHOULD get a cache hit on second request"""
    clear_answer_cache()
    Q = HR_QUESTIONS[0]
    doc_ids = ["5"]
    
    key = build_answer_cache_key(
        user_id="15", user_role="employee", question=Q,
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    payload = build_answer_cache_payload(
        answer_text="Employees get 15 privilege leaves per year.",
        sources=["Leave_Policy.pdf"],
        retrieved_chunks=5,
        document_ids=doc_ids,
    )
    set_cached_answer(key, payload)
    
    result, status = get_cached_answer(key, current_document_ids=doc_ids)
    hit = result is not None and status == ""
    detail = f"cache_hit={hit} status={status!r} answer_preview={str(result.get('answer',''))[:60] if result else 'None'}"
    clear_answer_cache()
    return hit, detail

check("Same user+role DOES get cache hit (positive case)", check_same_user_same_role_cache_hit)


def check_scope_isolation():
    """company scope cache key != my-document scope cache key"""
    Q = HR_QUESTIONS[0]
    k_company = build_answer_cache_key(
        user_id="18", user_role="management", question=Q,
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    k_mydoc = build_answer_cache_key(
        user_id="18", user_role="management", question=Q,
        scope="my-document", document_id="42", version=ANSWER_CACHE_VERSION,
    )
    isolated = k_company != k_mydoc
    return isolated, f"company_key={k_company[:12]}... mydoc_key={k_mydoc[:12]}... isolated={isolated}"

check("scope=company vs scope=my-document cache keys isolated", check_scope_isolation)


def check_document_id_isolation():
    """Queries for different document_ids produce different keys"""
    Q = HR_QUESTIONS[0]
    k_doc3 = build_answer_cache_key(
        user_id="18", user_role="management", question=Q,
        scope="my-document", document_id="3", version=ANSWER_CACHE_VERSION,
    )
    k_doc5 = build_answer_cache_key(
        user_id="18", user_role="management", question=Q,
        scope="my-document", document_id="5", version=ANSWER_CACHE_VERSION,
    )
    isolated = k_doc3 != k_doc5
    return isolated, f"doc3_key={k_doc3[:12]}... doc5_key={k_doc5[:12]}... isolated={isolated}"

check("Different document_ids produce different cache keys", check_document_id_isolation)


def check_case_insensitive_question_same_key():
    """Same question with different casing should hit SAME cache"""
    k1 = build_answer_cache_key(
        user_id="15", user_role="employee",
        question="How many privilege leaves are allowed annually?",
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    k2 = build_answer_cache_key(
        user_id="15", user_role="employee",
        question="HOW MANY PRIVILEGE LEAVES ARE ALLOWED ANNUALLY?",
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    k3 = build_answer_cache_key(
        user_id="15", user_role="employee",
        question="  how many privilege  leaves are allowed annually?  ",
        scope="company", document_id="", version=ANSWER_CACHE_VERSION,
    )
    same = (k1 == k2 == k3)
    return same, f"lowercase==UPPER=={' extra spaces '}: {same}"

check("Case+whitespace-insensitive question → same cache key", check_case_insensitive_question_same_key)


def check_not_found_answer_not_cached():
    """'Not found' style answers must NOT be cached"""
    from backend.rag.cache_utils import _cache_invalidation_reason
    bad_payload = {
        "answer": "The information was not found in the uploaded documents.",
        "sources": ["Leave_Policy.pdf"],
        "retrieved_chunks": 5,
        "document_ids": ["5"],
    }
    reason = _cache_invalidation_reason(bad_payload)
    should_invalidate = reason != ""
    return should_invalidate, f"not_found_answer invalidation_reason={reason!r}"

check("'Not found' answers rejected from cache", check_not_found_answer_not_cached)


def check_insufficient_chunks_not_cached():
    """Answers with <MIN_CHUNKS retrieved must NOT be cached"""
    from backend.rag.cache_utils import _cache_invalidation_reason, MIN_ANSWER_CACHE_RETRIEVED_CHUNKS
    sparse_payload = {
        "answer": "Employees get 15 privilege leaves.",
        "sources": ["Leave_Policy.pdf"],
        "retrieved_chunks": 1,  # below minimum
        "document_ids": ["5"],
    }
    reason = _cache_invalidation_reason(sparse_payload)
    should_invalidate = reason != ""
    return should_invalidate, f"MIN_CACHE_CHUNKS={MIN_ANSWER_CACHE_RETRIEVED_CHUNKS}, retrieved=1, invalidation_reason={reason!r}"

check("Insufficient chunks (<MIN) rejected from cache", check_insufficient_chunks_not_cached)


# ── Phase 3: HR doc access by employee (the fix we just made) ────────────
print("\n" + "="*68)
print("PHASE 3: EMPLOYEE DIRECT ACCESS TO HR/POLICY DOCS")
print("="*68)

def check_employee_accesses_hr_policy():
    """Employee must directly retrieve HR policy WITHOUT fallback bypass"""
    Q = "What is the interview process in HR policy?"
    docs, diag = retrieve_documents(Q, "employee", "company", "", "15", include_diagnostics=True)
    path = diag.get("retrieval_path") if isinstance(diag, dict) else "?"
    gate = diag.get("score_gate_decision") if isinstance(diag, dict) else "?"
    # Check none of the chunks required a bypass of access filter
    access_vals = {d.metadata.get("access") for d in docs}
    doc_ids     = {d.metadata.get("document_id") for d in docs}
    # All chunks should have access='employee' now (not getting management chunks via bypass)
    no_mgmt_access_bypass = "management" not in access_vals or not docs
    ok = len(docs) > 0 and gate == "passed"
    detail = (f"docs={len(docs)} gate={gate} path={path!r} "
              f"doc_ids={doc_ids} access_vals={access_vals} "
              f"no_bypass_needed={no_mgmt_access_bypass}")
    return ok and no_mgmt_access_bypass, detail

check("Employee retrieves HR policy directly (no bypass)", check_employee_accesses_hr_policy)


def check_access_field_in_qdrant():
    """All Qdrant policy points must have access='employee' (not 'management')"""
    from backend.rag.vector_runtime import get_retrieval_vector_db
    v = get_retrieval_vector_db()
    coll = os.getenv("QDRANT_COLLECTION_NAME", "documents")
    offset, access_dist = None, {}
    while True:
        pts, nxt = v.scroll(collection_name=coll, limit=1000, offset=offset, with_payload=True, with_vectors=False)
        for p in pts:
            acc = str((p.payload or {}).get("access", "MISSING"))
            access_dist[acc] = access_dist.get(acc, 0) + 1
        if not nxt: break
        offset = nxt
    mgmt_count = access_dist.get("management", 0)
    emp_count  = access_dist.get("employee", 0)
    ok = mgmt_count == 0
    detail = f"access distribution={access_dist} | management_count={mgmt_count} (must be 0)"
    return ok, detail

check("Qdrant: zero points with access='management'", check_access_field_in_qdrant)


# ── SUMMARY ─────────────────────────────────────────────────────────────
print("\n" + "="*68)
print("SUMMARY")
print("="*68)
passed = [r for r in results if r[0] == PASS]
failed = [r for r in results if r[0] == FAIL]
print(f"  PASSED: {len(passed)}/{len(results)}")
print(f"  FAILED: {len(failed)}")
if failed:
    print("\n  FAILURES:")
    for tag, name, detail in failed:
        print(f"    {tag} {name}")
        print(f"         {detail}")
print("="*68)
