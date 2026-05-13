"""
Isolation pipeline unit tests — no server required.
Run: python test_isolation.py
"""
import sys
sys.path.insert(0, '.')

from backend.rag.filters import tier_filter_payload, matches_chunk_scope
from langchain_core.documents import Document

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        print(f"  PASS: {name}")
        PASS += 1
    else:
        print(f"  FAIL: {name} — {detail}")
        FAIL += 1

print("\n=== FILTER CONSTRUCTION TESTS ===")

# T1: tier='document' raises ValueError when document_id is empty
try:
    tier_filter_payload('document', 'default', 'user1', '')
    check("T1 document requires document_id", False, "no ValueError raised")
except ValueError:
    check("T1 document requires document_id", True)

# T2: tier='document' filter contains document_id
f = tier_filter_payload('document', 'default', 'user1', '42')
check("T2 document filter has document_id",
      any(c.get('key') == 'document_id' and c['match']['value'] == '42' for c in f['must']),
      f"filter={f}")

# T3: tier='user' filter includes uploaded_by
f = tier_filter_payload('user', 'default', '7', '')
check("T3 user filter has uploaded_by",
      any(c.get('key') == 'uploaded_by' and c['match']['value'] == '7' for c in f['must']),
      f"filter={f}")

# T4: tier='user' with document_id has both document_id AND uploaded_by
f = tier_filter_payload('user', 'default', '7', '42')
keys = {c.get('key') for c in f['must']}
check("T4 user+docid filter has both keys",
      'uploaded_by' in keys and 'document_id' in keys, f"keys={keys}")

# T5: tier='company' does NOT include uploaded_by (company docs open to all employees)
f = tier_filter_payload('company', 'default', '7', '')
check("T5 company tier has no uploaded_by",
      not any(c.get('key') == 'uploaded_by' for c in (f or {}).get('must', [])),
      f"filter={f}")

print("\n=== IN-MEMORY OWNERSHIP ISOLATION TESTS ===")

chunk_other_user = Document(page_content='policy content', metadata={
    'document_id': '42', 'tenant_id': 'default',
    'document_scope': 'user_upload', 'uploaded_by': '99',
})
chunk_same_user = Document(page_content='my doc', metadata={
    'document_id': '42', 'tenant_id': 'default',
    'document_scope': 'user_upload', 'uploaded_by': '7',
})
chunk_policy = Document(page_content='leave policy', metadata={
    'document_id': '10', 'tenant_id': 'default',
    'document_scope': 'policy', 'uploaded_by': '1',
})
chunk_other_tenant = Document(page_content='other company', metadata={
    'document_id': '5', 'tenant_id': 'tenant_xyz',
    'document_scope': 'policy', 'uploaded_by': '1',
})

# T6: Employee cannot see another employee's upload
check("T6 other user_upload blocked from employee view",
      not matches_chunk_scope(chunk_other_user, 'default', 'my-document', '42', '7'))

# T7: Employee can see their own upload
check("T7 own user_upload accessible",
      matches_chunk_scope(chunk_same_user, 'default', 'my-document', '42', '7'))

# T8: Admin (empty user_id) can see all user_uploads
check("T8 management bypass — sees other user_upload",
      matches_chunk_scope(chunk_other_user, 'default', 'company', '', ''))

# T9: Policy docs accessible to all employees
check("T9 policy doc accessible to employee",
      matches_chunk_scope(chunk_policy, 'default', 'company', '', '7'))

# T10: Policy docs accessible to admin
check("T10 policy doc accessible to admin",
      matches_chunk_scope(chunk_policy, 'default', 'company', '', ''))

# T11: Cross-tenant blocked
check("T11 cross-tenant access blocked",
      not matches_chunk_scope(chunk_other_tenant, 'default', 'company', '', ''))

# T12: Wrong document_id blocked (strict scope)
chunk_wrong_doc = Document(page_content='other doc', metadata={
    'document_id': '999', 'tenant_id': 'default',
    'document_scope': 'user_upload', 'uploaded_by': '7',
})
check("T12 wrong document_id blocked in strict scope",
      not matches_chunk_scope(chunk_wrong_doc, 'default', 'my-document', '42', '7'))

print(f"\n=== RESULTS: {PASS} passed, {FAIL} failed ===\n")
sys.exit(0 if FAIL == 0 else 1)
