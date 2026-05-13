"""Trace the 3 bug scenarios from user report."""
import sys; sys.path.insert(0,'c:/Users/vikil/OneDrive/Pictures/Desktop/policy_app')
from dotenv import load_dotenv; load_dotenv()
import os
from backend.rag.vector_runtime import get_retrieval_vector_db
from backend.db import SessionLocal
from backend.models import Document, User

coll = os.getenv('QDRANT_COLLECTION_NAME','documents')
v = get_retrieval_vector_db()

# ==== 1. Users and documents ====
print("=== MySQL Users ===")
with SessionLocal() as s:
    all_users = s.query(User).all()
    user_map  = {u.id: u for u in all_users}
    for u in all_users:
        print(f"  id={u.id} username={u.username!r} role={u.role!r}")

print()
print("=== MySQL Documents (uploaded_by) ===")
with SessionLocal() as s:
    for d in s.query(Document).all():
        owner = user_map.get(d.uploaded_by)
        print(f"  doc_id={d.id} uploaded_by={d.uploaded_by} owner={getattr(owner,'username','?')!r} "
              f"file={d.filename[:45]} status={d.embedding_status}")

# ==== 2. Qdrant user-uploaded docs ====
print()
print("=== Qdrant user-uploaded docs (scope != policy/company) ===")
all_pts, offset = [], None
while True:
    pts, nxt = v.scroll(collection_name=coll, limit=1000, offset=offset, with_payload=True, with_vectors=False)
    all_pts.extend(pts)
    if not nxt: break
    offset = nxt

user_pts = [p for p in all_pts if (p.payload or {}).get('document_scope') not in ('policy','company')]
by_uid = {}
for p in user_pts:
    pl = p.payload or {}
    uid = str(pl.get('uploaded_by','') or pl.get('user_id',''))
    by_uid.setdefault(uid, []).append(pl)

if not user_pts:
    print("  (none found — all docs have scope=policy/company)")
for uid, payloads in sorted(by_uid.items()):
    ex = payloads[0]
    print(f"  uploaded_by={uid!r}: {len(payloads)} pts | doc_id={ex.get('document_id')} "
          f"source={ex.get('source_name','')[:40]!r} scope={ex.get('document_scope')!r} "
          f"access={ex.get('access')!r} user_id={ex.get('user_id')!r}")

# ==== 3. my-document scope isolation test ====
print()
print("=== my-document scope: retrieval per user ===")
from backend.rag.rag_retrieval_flow import retrieve_documents

with SessionLocal() as s:
    all_docs  = s.query(Document).all()
    user_docs = {}
    for d in all_docs:
        if d.embedding_status == 'ACTIVE':
            user_docs.setdefault(str(d.uploaded_by), []).append(d)

for u in all_users:
    udocs = user_docs.get(str(u.id), [])
    if not udocs:
        continue
    doc_id = str(udocs[0].id)
    result, diag = retrieve_documents(
        "what does my uploaded document say about approvals",
        u.role, "my-document", doc_id, str(u.id),
        include_diagnostics=True
    )
    gate = diag.get("score_gate_decision") if isinstance(diag, dict) else "?"
    retrieved_ids = {d.metadata.get("document_id") for d in result}
    wrong = retrieved_ids - {doc_id}
    print(f"  user={u.username!r}(id={u.id}) role={u.role!r} expected_doc={doc_id}")
    print(f"    retrieved={len(result)} gate={gate!r} correct_doc={doc_id in retrieved_ids} WRONG_DOCS={wrong or 'none'}")
    for i, d in enumerate(result[:2]):
        md = d.metadata
        print(f"    chunk[{i}] doc_id={md.get('document_id')} uploaded_by={md.get('uploaded_by')!r} "
              f"source={md.get('source_name','')[:35]!r}")

# ==== 4. 'hi' should NOT retrieve docs ====
print()
print("=== 'hi' — should return nothing (conversational) ===")
from backend.rag.query_processing import classify_query_intent
intent = classify_query_intent("hi")
print(f"  skip_retrieval_hint={intent.get('skip_retrieval')} classification={intent.get('classification')!r}")
result_hi, diag_hi = retrieve_documents("hi","employee","company","","16",include_diagnostics=True)
print(f"  docs={len(result_hi)} gate={diag_hi.get('score_gate_decision')!r}")
for d in result_hi[:2]:
    print(f"  PROBLEM: returns doc_id={d.metadata.get('document_id')} source={d.metadata.get('source_name','')[:40]!r}")

# ==== 5. Employee 'leave exceeds balance' ====
print()
print("=== 'leave exceeds balance' - employee ===")
result_l, diag_l = retrieve_documents(
    "What happens if leave exceeds balance", "employee","company","","16", include_diagnostics=True
)
gate_l = diag_l.get("score_gate_decision") if isinstance(diag_l, dict) else "?"
print(f"  docs={len(result_l)} gate={gate_l!r}")
for d in result_l[:2]:
    print(f"  doc_id={d.metadata.get('document_id')!r} source={d.metadata.get('source_name','')[:40]!r} "
          f"access={d.metadata.get('access')!r}")
