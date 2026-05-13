"""
1. Show what company_policy_detailed_1.pdf (doc_id=164) actually contains
2. Test targeted search WITH document_id filter
3. Test ambiguous question vs specific question
"""
import os, sys, io
sys.path.insert(0, ".")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from dotenv import load_dotenv
load_dotenv()

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
coll = os.getenv("QDRANT_COLLECTION_NAME", "documents")

print("=== company_policy_detailed_1.pdf content (doc_id=164) first 5 chunks ===")
hits, _ = client.scroll(coll, limit=5, with_payload=True,
    scroll_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value="164"))]))
for h in hits:
    text = str(h.payload.get("text") or "")[:200].replace("\n", " ")
    print(f"  page={h.payload.get('page')}  text: {text}")
    print()

from backend.rag.rag_retrieval_flow import retrieve_documents

# Test 1: ambiguous question, no doc filter  (what user asked)
print("\n=== TEST 1: 'What does this document describe?' — no doc scope ===")
docs, diag = retrieve_documents(
    "What does this document describe?",
    user_role="employee", scope="company",
    document_id="", user_id="",
    include_diagnostics=True, tenant_id="default",
)
print(f"  Retrieved {len(docs)}  gate={diag.get('score_gate_decision')}")
for doc in docs[:3]:
    src = str(doc.metadata.get("source_name",""))[:45]
    did = doc.metadata.get("document_id","?")
    text = str(doc.page_content or "")[:100].replace("\n"," ")
    print(f"  doc={did} src={src}  text: {text}")

# Test 2: same question but scoped to company_policy_detailed_1 (doc_id=164)
print("\n=== TEST 2: Same question — scoped to doc_id=164 ===")
docs2, diag2 = retrieve_documents(
    "What does this document describe?",
    user_role="employee", scope="my-document",
    document_id="164", user_id="",
    include_diagnostics=True, tenant_id="default",
)
print(f"  Retrieved {len(docs2)}  gate={diag2.get('score_gate_decision')}")
for doc in docs2[:3]:
    src = str(doc.metadata.get("source_name",""))[:45]
    did = doc.metadata.get("document_id","?")
    text = str(doc.page_content or "")[:100].replace("\n"," ")
    print(f"  doc={did} src={src}  text: {text}")

# Test 3: more specific version of the question
print("\n=== TEST 3: More specific question without doc scope ===")
docs3, diag3 = retrieve_documents(
    "What does the company policy detailed document describe?",
    user_role="employee", scope="company",
    document_id="", user_id="",
    include_diagnostics=True, tenant_id="default",
)
print(f"  Retrieved {len(docs3)}  gate={diag3.get('score_gate_decision')}")
for doc in docs3[:3]:
    src = str(doc.metadata.get("source_name",""))[:45]
    did = doc.metadata.get("document_id","?")
    text = str(doc.page_content or "")[:100].replace("\n"," ")
    print(f"  doc={did} src={src}  text: {text}")

print("\nDONE.")
