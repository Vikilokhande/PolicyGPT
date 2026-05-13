"""
Pipeline diagnostic - traces exactly where IT-policy results are dropped.
"""
import os, sys
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv()

# Patch encoding for Windows terminals
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

questions = [
    "Who does the IT policy apply to?",
    "What happens if IT policy is violated?",
    "Who owns the IT policy document?",
    "What is the purpose of the IT policy document?",
]

print("=== STAGE 1: Direct adapter search (tenant_id=default) ===")
from backend.rag.vector_adapter import get_vector_store_adapter
from backend.rag.filters import tier_filter_payload

adapter = get_vector_store_adapter()

for q in questions:
    print(f"\nQ: {q}")
    # Simulate what tier_filter_payload builds for tier='company', tenant_id='default'
    fp = tier_filter_payload("company", "default", "", "")
    print(f"  filter: {fp}")
    results = adapter.similarity_search_with_score(q, k=10, filter_payload=fp)
    print(f"  adapter returned {len(results)} results")
    for doc, score in results[:3]:
        src = str(doc.metadata.get("source_name", ""))[:40]
        did = doc.metadata.get("document_id", "?")
        print(f"    score={score:.3f} doc={did} src={src}")

print("\n\n=== STAGE 2: Full pipeline retrieve_documents ===")
from backend.rag.rag_retrieval_flow import retrieve_documents

for q in questions:
    print(f"\nQ: {q}")
    try:
        docs, diag = retrieve_documents(
            q,
            user_role="employee",
            scope="company",
            document_id="",
            user_id="",
            include_diagnostics=True,
            tenant_id="default",
        )
        print(f"  Retrieved: {len(docs)} docs")
        print(f"  score_gate_decision: {diag.get('score_gate_decision')}")
        print(f"  retrieval_path: {diag.get('retrieval_path')}")
        print(f"  best_combined_score: {diag.get('best_combined_score')}")
        for doc in docs[:2]:
            src = str(doc.metadata.get("source_name", ""))[:40]
            did = doc.metadata.get("document_id", "?")
            text = str(doc.page_content or "")[:100].replace("\n", " ")
            print(f"    doc={did} src={src}")
            print(f"    text: {text}")
    except Exception as exc:
        print(f"  ERROR: {exc}")

print("\n\nDONE.")
