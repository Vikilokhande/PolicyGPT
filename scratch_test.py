import sys
from pathlib import Path
sys.path.append('c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')

from dotenv import load_dotenv
load_dotenv()

from backend.rag.retrieval_tiers import vector_tier_candidates
from backend.rag.vector_runtime import get_retrieval_vector_db

print("Direct get_retrieval_vector_db check:")
db = get_retrieval_vector_db()
print(f"db is None: {db is None}")

print("Running vector_tier_candidates...")
try:
    results = vector_tier_candidates(
        question="What does my uploaded document say about approvals?",
        tier="company",
        user_role="management",
        scope="company",
        document_id="",
        user_id="18"
    )
    print("SUCCESS!")
    print(results)
except Exception as e:
    import traceback
    traceback.print_exc()
