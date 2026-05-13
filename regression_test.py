"""
RAG Pipeline Regression Test Suite
===================================
Tests the 8 Q&A pairs + contamination test after the semantic overhaul.
"""

import json
import sys
import time
import requests

BASE_URL = "http://localhost:8000"

# ── Step 1: Authenticate ──────────────────────────────────
def authenticate():
    """Get auth token."""
    for creds in [
        {"username": "test_admin", "password": "adminpassword"},
        {"username": "admin", "password": "admin"},
        {"username": "test_employee", "password": "employeepassword"},
    ]:
        for endpoint in ["/auth/login", "/login"]:
            try:
                resp = requests.post(f"{BASE_URL}{endpoint}", json=creds, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    token = data.get("token") or data.get("access_token")
                    if token:
                        print(f"  AUTH OK: {creds['username']} via {endpoint}")
                        return token
            except Exception:
                continue
    print("  AUTH FAILED: tried all known credentials")
    return None


def ask_question(token, question, timeout=60):
    """Send a question and get the answer (non-streaming)."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {"question": question}
    try:
        resp = requests.post(f"{BASE_URL}/ask", json=payload, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return {"error": f"HTTP {resp.status_code}: {resp.text[:300]}"}
        data = resp.json()
        answer = data.get("answer") or data.get("response") or ""
        sources = data.get("sources") or []
        source = data.get("source") or {}
        return {
            "answer": answer,
            "sources": sources,
            "source": source,
            "document_name": data.get("document_name", ""),
            "page_number": data.get("page_number"),
            "raw": data,
        }
    except requests.exceptions.Timeout:
        return {"error": "TIMEOUT after 60s"}
    except Exception as e:
        return {"error": str(e)}


def check_answer(result, expected_keywords, question_label):
    """Check if answer contains expected keywords."""
    if "error" in result:
        return False, f"ERROR: {result['error']}"
    answer = str(result.get("answer") or "").lower()
    found = []
    missing = []
    for kw in expected_keywords:
        if kw.lower() in answer:
            found.append(kw)
        else:
            missing.append(kw)
    passed = len(found) > 0
    status = "PASS" if passed else "FAIL"
    return passed, f"{status}: found={found}, missing={missing}"


def check_contamination(result, banned_keywords, question_label):
    """Check that answer does NOT contain banned keywords."""
    if "error" in result:
        return False, f"ERROR: {result['error']}"
    answer = str(result.get("answer") or "").lower()
    source_text = json.dumps(result.get("sources", []), default=str).lower()
    doc_name = str(result.get("document_name") or "").lower()
    combined = f"{answer} {source_text} {doc_name}"
    contaminated = [kw for kw in banned_keywords if kw.lower() in combined]
    passed = len(contaminated) == 0
    status = "PASS" if passed else "CONTAMINATED"
    return passed, f"{status}: {'clean' if passed else f'found banned: {contaminated}'}"


# ── Main Test Runner ──────────────────────────────────────
def main():
    print("=" * 70)
    print("RAG PIPELINE REGRESSION TEST SUITE")
    print("=" * 70)
    
    print("\n[1/4] Authenticating...")
    token = authenticate()
    if not token:
        print("FATAL: Cannot authenticate. Aborting.")
        sys.exit(1)
    
    # ── Test Set 1: 8 Regression Q&A Pairs ────────────────
    print("\n[2/4] Running 8 Regression Q&A Pairs...")
    print("-" * 60)
    
    regression_tests = [
        {
            "question": "What is the entitlement for casual and sick leave per year?",
            "expected": ["12"],
            "label": "Q1: casual/sick leave entitlement",
        },
        {
            "question": "How many privilege leave days are allowed per year?",
            "expected": ["22"],
            "label": "Q2: privilege leave days",
        },
        {
            "question": "What happens to unused casual or sick leave?",
            "expected": ["lapse"],
            "label": "Q3: unused leave policy",
        },
        {
            "question": "Maximum privilege leave carry forward?",
            "expected": ["90"],
            "label": "Q4: max PL carry forward",
        },
        {
            "question": "What must employees do before taking leave?",
            "expected": ["approval", "prior"],
            "label": "Q5: pre-leave requirements",
        },
        {
            "question": "What happens when leave balances are exhausted?",
            "expected": ["leave without pay", "without pay"],
            "label": "Q6: exhausted leave",
        },
        {
            "question": "What leave type should be used when an employee is unwell?",
            "expected": ["sick"],
            "label": "Q7: sick leave for illness",
        },
        {
            "question": "What type of leave is used for unplanned personal commitments?",
            "expected": ["casual"],
            "label": "Q8: casual leave for personal",
        },
    ]
    
    passed_count = 0
    failed_count = 0
    
    for i, test in enumerate(regression_tests, 1):
        print(f"\n  [{i}/8] {test['label']}")
        print(f"    Q: {test['question']}")
        start = time.time()
        result = ask_question(token, test["question"])
        elapsed = time.time() - start
        passed, detail = check_answer(result, test["expected"], test["label"])
        answer_preview = str(result.get("answer", ""))[:200]
        print(f"    A: {answer_preview}")
        print(f"    {detail} ({elapsed:.1f}s)")
        if passed:
            passed_count += 1
        else:
            failed_count += 1
    
    # ── Test Set 2: Contamination Tests ───────────────────
    print("\n\n[3/4] Running Contamination Tests...")
    print("-" * 60)
    
    contamination_tests = [
        {
            "question": "What is workstation policy purpose?",
            "banned": ["leave policy", "casual leave", "sick leave", "privilege leave", "provident fund"],
            "label": "Contamination: workstation → no leave chunks",
        },
        {
            "question": "What is the purpose of password policy?",
            "banned": ["leave policy", "casual leave", "provident fund", "gratuity"],
            "label": "Contamination: password → no leave/HR chunks",
        },
    ]
    
    contam_passed = 0
    contam_failed = 0
    
    for i, test in enumerate(contamination_tests, 1):
        print(f"\n  [{i}/{len(contamination_tests)}] {test['label']}")
        print(f"    Q: {test['question']}")
        start = time.time()
        result = ask_question(token, test["question"])
        elapsed = time.time() - start
        passed, detail = check_contamination(result, test["banned"], test["label"])
        answer_preview = str(result.get("answer", ""))[:200]
        print(f"    A: {answer_preview}")
        sources = result.get("sources", [])
        if sources:
            for s in sources[:3]:
                if isinstance(s, dict):
                    print(f"    SRC: {s.get('document_name', '')} p{s.get('page', '?')}")
                else:
                    print(f"    SRC: {s}")
        print(f"    {detail} ({elapsed:.1f}s)")
        if passed:
            contam_passed += 1
        else:
            contam_failed += 1
    
    # ── Summary ───────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("REGRESSION TEST SUMMARY")
    print("=" * 70)
    print(f"  Q&A Tests:           {passed_count}/8 passed, {failed_count}/8 failed")
    print(f"  Contamination Tests: {contam_passed}/{len(contamination_tests)} passed, {contam_failed}/{len(contamination_tests)} failed")
    total = passed_count + contam_passed
    total_tests = 8 + len(contamination_tests)
    print(f"  TOTAL:               {total}/{total_tests}")
    
    if failed_count == 0 and contam_failed == 0:
        print("\n  ✅ ALL TESTS PASSED")
    else:
        print(f"\n  ❌ {failed_count + contam_failed} TEST(S) FAILED")
    
    print("=" * 70)
    return 0 if (failed_count == 0 and contam_failed == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
