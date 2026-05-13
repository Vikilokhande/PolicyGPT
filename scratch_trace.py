import sys, os
sys.path.insert(0, 'c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')
from dotenv import load_dotenv
load_dotenv()

QUESTION = "How many privilege leaves are allowed annually?"
USER_ROLE = "management"
SCOPE = "company"
USER_ID = "18"

print("=" * 70)
print(f"QUESTION: {QUESTION}")
print("=" * 70)

# ── Step 1: Query Profile ───────────────────────────────────────────────
from backend.rag.query_processing import build_query_profile
profile = build_query_profile(QUESTION)
print("\n[STEP 1] QUERY PROFILE")
print(f"  normalized_question  : {profile['normalized_question']}")
print(f"  query_terms          : {list(profile['query_terms'])}")
print(f"  ranked_terms         : {list(profile['ranked_terms'])}")
print(f"  specific_focus_terms : {list(profile['specific_focus_terms'])}")
print(f"  main_keywords        : {list(profile['main_keywords'])}")
print(f"  domain_hint          : {profile['domain_hint']}")
print(f"  asks_numeric_answer  : {profile['asks_numeric_answer']}")
print(f"  required_policy_dom  : {list(profile['required_policy_domains'])}")
print(f"  prefer_company_pol   : {profile['prefer_company_policy']}")
print(f"  grounding_qterms     : {list(profile['grounding_query_terms'])}")

# ── Step 2: Raw Qdrant Search ───────────────────────────────────────────
print("\n[STEP 2] RAW QDRANT SEARCH (no filters)")
from backend.rag.vector_runtime import get_retrieval_vector_db, get_embeddings
from backend.rag import config as rag_config

vector_db = get_retrieval_vector_db()
embeddings = get_embeddings()
query_vector = embeddings.embed_query(QUESTION)

from qdrant_client.models import QueryRequest
raw_results = vector_db.query_points(
    collection_name=os.getenv("QDRANT_COLLECTION_NAME", "documents"),
    query=query_vector,
    limit=10,
    with_payload=True,
).points
print(f"  Raw Qdrant hits: {len(raw_results)}")
for i, hit in enumerate(raw_results):
    p = hit.payload or {}
    print(f"  [{i}] score={hit.score:.4f} doc_id={p.get('document_id')} page={p.get('page')} "
          f"access={p.get('access')} text_preview={str(p.get('text',''))[:80]!r}")

# ── Step 3: Scoring each raw hit ────────────────────────────────────────
print("\n[STEP 3] SCORING EACH RAW HIT")
from langchain_core.documents import Document
from backend.rag.ranking_entries import build_candidate_entry
from backend.rag.scoring import raw_score_relevance

for i, hit in enumerate(raw_results):
    p = hit.payload or {}
    doc = Document(page_content=str(p.get("text", "")), metadata=p)
    raw_sim = raw_score_relevance(hit.score)
    entry = build_candidate_entry(profile, doc, hit.score)
    if entry:
        print(f"  [{i}] qdrant_score={hit.score:.4f} → vector_sim={raw_sim:.4f} "
              f"keyword={entry['keyword_score']:.4f} similarity={entry['similarity']:.4f} "
              f"phrase_boost={entry['phrase_boost']:.4f} passes_filter=YES")
    else:
        print(f"  [{i}] qdrant_score={hit.score:.4f} -> entry=None (filtered by build_candidate_entry/domain_filter)")

# ── Step 4: has_sufficient_topic_match ─────────────────────────────────
print("\n[STEP 4] TOPIC MATCH CHECK")
from backend.rag.ranking_entries import scored_candidate_entries
from backend.rag.ranking import best_entry_similarity, has_sufficient_topic_match

candidates = []
for hit in raw_results:
    p = hit.payload or {}
    doc = Document(page_content=str(p.get("text", "")), metadata=p)
    candidates.append((doc, hit.score))

entries = scored_candidate_entries(QUESTION, candidates)
best_sim = best_entry_similarity(entries)
threshold = rag_config.MIN_CANDIDATE_SIMILARITY
topic_ok  = has_sufficient_topic_match(QUESTION, candidates)

print(f"  scored entries       : {len(entries)}")
print(f"  best_similarity      : {best_sim:.4f}")
print(f"  MIN_CANDIDATE_SIM    : {threshold}")
print(f"  has_sufficient_match : {topic_ok}  ← if False → select_if_topic_match returns []")

if entries:
    print("\n  Top 5 after scoring:")
    for e in entries[:5]:
        print(f"    doc_id={e['document_id']} sim={e['similarity']:.4f} "
              f"keyword={e['keyword_score']:.4f} vec={e['vector_similarity']:.4f}")

# ── Step 5: Full retrieve_documents ────────────────────────────────────
print("\n[STEP 5] FULL retrieve_documents()")
try:
    from backend.rag.rag_retrieval_flow import retrieve_documents
    docs, diag = retrieve_documents(
        QUESTION, USER_ROLE, SCOPE, "", USER_ID, include_diagnostics=True
    )
    print(f"  returned docs        : {len(docs)}")
    print(f"  retrieval_path       : {diag.get('retrieval_path', 'N/A') if isinstance(diag, dict) else 'N/A'}")
    print(f"  best_combined_score  : {diag.get('best_combined_score', '?') if isinstance(diag, dict) else '?'}")
    print(f"  score_gate_decision  : {diag.get('score_gate_decision', '?') if isinstance(diag, dict) else '?'}")
    print(f"  cache_skip_reason    : {diag.get('cache_skip_reason', '?') if isinstance(diag, dict) else '?'}")
    for j, d in enumerate(docs):
        print(f"  doc[{j}] page={d.metadata.get('page')} text={d.page_content[:100]!r}")
except Exception as exc:
    import traceback
    print("  FAILED:")
    traceback.print_exc()

print("\n" + "=" * 70)
print("TRACE COMPLETE")
print("=" * 70)
