import sys; sys.path.insert(0,'c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app')
from dotenv import load_dotenv; load_dotenv()

QUESTION = "what is skill of viki lokhande"
USER_ROLE = "management"
USER_ID   = "18"
DOC_ID    = "42"

print(f"Testing: scope=my-document, doc_id={DOC_ID}, user_id={USER_ID}")

from backend.rag.rag_retrieval_flow import retrieve_documents
docs, diag = retrieve_documents(QUESTION, USER_ROLE, "my-document", DOC_ID, USER_ID, include_diagnostics=True)
print(f"returned docs : {len(docs)}")
if isinstance(diag, dict):
    print(f"path          : {diag.get('retrieval_path')}")
    print(f"score_gate    : {diag.get('score_gate_decision')}")
    print(f"best_score    : {diag.get('best_combined_score')}")
    print(f"cache_skip    : {diag.get('cache_skip_reason')}")
for i, d in enumerate(docs):
    print(f"doc[{i}] id={d.metadata.get('document_id')} page={d.metadata.get('page')} text={d.page_content[:120]!r}")

# Also try with company scope to see if doc 42 shows without specifying doc_id
print()
print("Testing: scope=company, no doc_id:")
docs2, diag2 = retrieve_documents(QUESTION, USER_ROLE, "company", "", USER_ID, include_diagnostics=True)
print(f"returned docs : {len(docs2)}")
for i, d in enumerate(docs2):
    print(f"doc[{i}] id={d.metadata.get('document_id')} name={d.metadata.get('source_name')} text={d.page_content[:80]!r}")
