import sys, os, re
sys.path.insert(0, 'c:\\Users\\vikil\\OneDrive\\Pictures\\Desktop\\policy_app')
from dotenv import load_dotenv
load_dotenv()

QUESTION = "How many privilege leaves are allowed annually?"

from backend.rag.query_processing import build_query_profile
from backend.rag.ranking_entries import build_candidate_entry, domain_filter, _looks_like_toc_page
from backend.rag.scoring import raw_score_relevance
from backend.rag.vector_runtime import get_retrieval_vector_db, get_embeddings
from langchain_core.documents import Document
import os

profile = build_query_profile(QUESTION)
vector_db = get_retrieval_vector_db()
embeddings = get_embeddings()
query_vector = embeddings.embed_query(QUESTION)

raw_results = vector_db.query_points(
    collection_name=os.getenv("QDRANT_COLLECTION_NAME", "documents"),
    query=query_vector,
    limit=10,
    with_payload=True,
).points

print(f"Profile domain_hint  : {profile['domain_hint']}")
print(f"Profile query_terms  : {list(profile['query_terms'])}")
print()

for i, hit in enumerate(raw_results):
    p = hit.payload or {}
    doc = Document(page_content=str(p.get("text", "")), metadata=p)

    page_content = doc.page_content or ""
    source_name  = str(p.get("source_name", "") or "").strip().lower()
    normalized_source = re.sub(r"[^a-z0-9]+", " ", source_name).strip()
    source_terms = set(normalized_source.split())
    raw_page = page_content.lower()
    page_text = re.sub(r"[^a-z0-9]+", " ", raw_page).strip()

    # Check domain_filter manually
    domain_pass = domain_filter(doc, profile)
    # Check _looks_like_toc_page
    toc_fail = _looks_like_toc_page(page_text, raw_page)
    # Check forward/leave exclusion
    forward_fail = (
        "forward" in (profile.get("phrase_query_terms") or ())
        and "forward" in page_text
        and "leave" not in page_text
    )

    print(f"[{i}] score={hit.score:.4f} doc_id={p.get('document_id')} page={p.get('page')}")
    print(f"     source_name   : {repr(source_name)}")
    print(f"     normalized_src: {repr(normalized_source)}")
    print(f"     domain_hint   : {profile['domain_hint']}")
    print(f"     domain_pass   : {domain_pass}   <-- 'leave' in source: {'leave' in normalized_source}")
    print(f"     toc_fail      : {toc_fail}")
    print(f"     forward_fail  : {forward_fail}")
    print(f"     text_preview  : {repr(page_text[:100])}")
    print()
