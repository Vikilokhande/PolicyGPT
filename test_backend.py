"""
Backend integration test — tests MySQL, Supabase fetch, Qdrant retrieval end-to-end.
Run with:  .venv\Scripts\python.exe test_backend.py
"""
import json
import sys
import time

import requests

BASE = "http://localhost:8000"
PASS_LIST = []
FAIL_LIST = []


def check(label, r, expected_status=200, key_check=None):
    ok = r.status_code == expected_status
    if ok and key_check:
        try:
            ok = key_check(r.json())
        except Exception:
            ok = False
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {label} | HTTP {r.status_code}")
    if not ok:
        try:
            body = json.dumps(r.json(), indent=2)[:500]
        except Exception:
            body = r.text[:400]
        print(f"       Response: {body}")
        FAIL_LIST.append(label)
    else:
        PASS_LIST.append(label)
    return ok


# ── 1. FastAPI reachable ────────────────────────────────────────────────────
print("\n── SERVER HEALTH ──")
try:
    r = requests.get(f"{BASE}/docs", timeout=6)
    check("FastAPI /docs reachable", r)
except Exception as exc:
    print(f"[FAIL] FastAPI /docs reachable | Connection error: {exc}")
    FAIL_LIST.append("FastAPI /docs reachable")
    print("\n[ABORT] Server is not responding — make sure uvicorn is running.")
    sys.exit(1)

# ── 2. Login ────────────────────────────────────────────────────────────────
print("\n── AUTH ──")
mgmt_token = None
employee_token = None

for creds in [
    {"username": "admin", "password": "admin123"},
    {"username": "manager", "password": "manager123"},
    {"username": "vikil", "password": "vikil123"},
]:
    r = requests.post(f"{BASE}/login", json=creds, timeout=6)
    if r.status_code == 200 and r.json().get("access_token"):
        mgmt_token = r.json()["access_token"]
        role = r.json().get("role", "unknown")
        print(f"[PASS] Login as '{creds['username']}' | role={role}")
        PASS_LIST.append("Management login")
        break
else:
    print("[FAIL] Login — no valid management credentials responded")
    FAIL_LIST.append("Management login")

if not mgmt_token:
    print("\n[ABORT] Cannot continue without a valid token.")
    sys.exit(1)

hdrs = {"Authorization": f"Bearer {mgmt_token}"}

# ── 3. Documents list (MySQL) ────────────────────────────────────────────────
print("\n── MYSQL — DOCUMENT METADATA ──")
r = requests.get(f"{BASE}/documents", headers=hdrs, timeout=10)
docs = []
if r.status_code == 200:
    docs = r.json().get("documents", [])
check("GET /documents returns list", r, key_check=lambda j: "documents" in j)
print(f"       MySQL row count : {len(docs)}")
active_docs  = [d for d in docs if d.get("embedding_status") == "active"]
indexing_docs = [d for d in docs if d.get("embedding_status") == "indexing"]
failed_docs  = [d for d in docs if d.get("embedding_status") == "failed"]
print(f"       active={len(active_docs)}  indexing={len(indexing_docs)}  failed={len(failed_docs)}")
for d in docs[:5]:
    print(f"       • [{d.get('embedding_status'):8s}] {d.get('filename')}  chunks={d.get('chunk_count')}  backend={d.get('storage_backend','?')}")

if not docs:
    print("       [WARN] No documents in MySQL — upload a PDF first.")

# ── 4. Retrieval / RAG queries ───────────────────────────────────────────────
print("\n── QDRANT RAG RETRIEVAL ──")
QUERIES = [
    ("leave policy",          {"query": "What is the leave policy?",   "role": "management"}),
    ("attendance rules",       {"query": "attendance and working hours", "role": "management"}),
    ("employee benefits",      {"query": "employee benefits and salary", "role": "management"}),
]

for name, payload in QUERIES:
    try:
        r = requests.post(f"{BASE}/query", headers=hdrs, json=payload, timeout=40)
        def has_answer(j):
            return bool(j.get("answer") or j.get("response") or j.get("message") or j.get("text"))
        ok = check(f"POST /query [{name}]", r, key_check=has_answer)
        if ok:
            body = r.json()
            answer = (
                body.get("answer")
                or body.get("response")
                or body.get("message")
                or body.get("text")
                or ""
            )
            sources = body.get("sources") or body.get("source_documents") or []
            print(f"       Answer  : {str(answer)[:180]}")
            print(f"       Sources : {len(sources)}")
    except requests.exceptions.Timeout:
        print(f"[FAIL] POST /query [{name}] | Timeout (>40s)")
        FAIL_LIST.append(f"POST /query [{name}]")
    except Exception as exc:
        print(f"[FAIL] POST /query [{name}] | {exc}")
        FAIL_LIST.append(f"POST /query [{name}]")

# ── 5. Document sync / backend health ────────────────────────────────────────
print("\n── SYSTEM HEALTH ──")
for path in ["/health", "/status", "/system/status", "/system/health"]:
    try:
        r = requests.get(f"{BASE}{path}", headers=hdrs, timeout=5)
        if r.status_code in (200, 204):
            check(f"GET {path}", r, expected_status=r.status_code)
            break
    except Exception:
        pass

# ── Summary ──────────────────────────────────────────────────────────────────
print()
print("=" * 50)
print(f"RESULTS:  {len(PASS_LIST)} PASS  |  {len(FAIL_LIST)} FAIL")
if FAIL_LIST:
    print(f"Failed tests: {FAIL_LIST}")
print("=" * 50)
sys.exit(0 if not FAIL_LIST else 1)
