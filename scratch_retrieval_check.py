"""Quick retrieval-only validation for the 4 leave questions."""
import os, sys
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, ".")

from backend.rag.rag_retrieval_flow import retrieve_documents

QUESTIONS = [
    "What happens if all leave balances are exhausted?",
    "What should employees do before taking leave?",
    "What is the maximum number of privilege leave days that can be carried forward?",
    "What happens to unused casual or sick leave?",
]

for idx, q in enumerate(QUESTIONS, 1):
    print(f"\n{'='*80}")
    print(f"Q{idx}: {q}")
    print(f"{'='*80}")
    try:
        docs, diag = retrieve_documents(q, "employee", scope="company", user_id="1", include_diagnostics=True)
        print(f"  Chunks: {len(docs)} | gate: {diag.get('score_gate_decision')} | best_score: {diag.get('best_combined_score')}")
        for ci, doc in enumerate(docs[:3]):
            meta = getattr(doc, "metadata", {}) or {}
            text = " ".join(str(getattr(doc, "page_content", "") or "").split()).strip()
            print(f"  [{ci+1}] page={meta.get('page','?')} | {text[:200]}...")
        if not docs:
            print(f"  >> STILL FAILING: 0 chunks retrieved")
    except Exception as e:
        print(f"  ERROR: {e}")

print("\nDone.")
