"""Verify all 3 fixes are in-process."""
import sys; sys.path.insert(0,'c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app')
from dotenv import load_dotenv; load_dotenv()

from backend.rag.normalization import infer_access_from_source
from backend.rag.rag_query_models import Query, query_scope

# Fix 1
r1 = infer_access_from_source('security_policy.pdf')
r2 = infer_access_from_source('HR_Management_Policy.pdf')
r3 = infer_access_from_source('Leave_Policy.pdf')
ok1 = r1 == 'employee' and r2 == 'employee' and r3 == 'employee'
print(f"[{'PASS' if ok1 else 'FAIL'}] infer_access_from_source: security={r1!r} HR={r2!r} Leave={r3!r}")

# Fix 2
q = Query(question='test', scope='all')
scope, doc_id = query_scope(q)
ok2 = scope == 'company'
print(f"[{'PASS' if ok2 else 'FAIL'}] scope=all -> {scope!r}")

# Fix 3
from backend.core.document_indexing import prepare_uploaded_documents
from langchain_core.documents import Document
pages = [Document(page_content='test', metadata={'page': 0})]
stored = {'stored_filename': 'test.pdf', 'original_filename': 'test.pdf', 'public_url': ''}
result = prepare_uploaded_documents(pages, stored, '99', user_id=18, user_role='management')
got_access = result[0].metadata['access']
got_scope  = result[0].metadata['document_scope']
ok3 = got_access == 'employee' and got_scope == 'policy'
print(f"[{'PASS' if ok3 else 'FAIL'}] Management upload: access={got_access!r} scope={got_scope!r}")

if ok1 and ok2 and ok3:
    print("\nAll 3 fixes verified. Restart backend to go live.")
else:
    print("\nSOME FIXES FAILED - check output above")
