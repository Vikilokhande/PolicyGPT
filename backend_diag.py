"""
Diagnostic: test IT policy retrieval directly against Qdrant.
"""
import os, sys
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv()

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, SearchRequest
from langchain_community.embeddings import HuggingFaceEmbeddings

client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
coll = os.getenv("QDRANT_COLLECTION_NAME", "documents")

questions = [
    "Who does the IT policy apply to?",
    "What happens if IT policy is violated?",
    "Who owns the IT policy document?",
    "What is the purpose of the IT policy document?",
]

print("Loading embedding model ...")
model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
try:
    emb = HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"local_files_only": True})
except Exception:
    emb = HuggingFaceEmbeddings(model_name=model_name)
print("Model loaded.\n")

for q in questions:
    print("=" * 70)
    print("QUESTION:", q)
    vec = emb.embed_query(q)

    # Test 1: No filter
    results = client.query_points(
        collection_name=coll,
        query=vec,
        limit=5,
        with_payload=True,
    )
    print("\n  [No filter - top 5]")
    for h in results.points:
        src = str(h.payload.get("source_name") or h.payload.get("source") or "")[:45]
        tid = h.payload.get("tenant_id", "MISSING")
        did = h.payload.get("document_id", "?")
        print(f"    score={h.score:.3f}  tid={tid}  doc={did}  src={src}")

    # Test 2: tenant_id=default filter
    results2 = client.query_points(
        collection_name=coll,
        query=vec,
        limit=5,
        with_payload=True,
        query_filter=Filter(must=[
            FieldCondition(key="tenant_id", match=MatchValue(value="default"))
        ]),
    )
    print("\n  [tenant_id=default filter - top 5]")
    for h in results2.points:
        src = str(h.payload.get("source_name") or h.payload.get("source") or "")[:45]
        did = h.payload.get("document_id", "?")
        text = str(h.payload.get("text") or "")[:150].replace("\n", " ")
        print(f"    score={h.score:.3f}  doc={did}  src={src}")
        print(f"    text: {text}")
    print()

print("=" * 70)
print("DONE.")
