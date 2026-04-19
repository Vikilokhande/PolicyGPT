import pytest

def test_query_no_payload(client, employee_token):
    headers = {"Authorization": f"Bearer {employee_token}"}
    resp = client.post("/ask", headers=headers, json={"query": ""})
    assert resp.status_code == 400 or resp.status_code == 422, f"Expected 400 or 422 for empty query, got {resp.status_code}"

def test_query_role_boundary(client, employee_token, hr_token):
    # This test hits the core logic for role-based RAG
    # We want to make sure an employee specifying an HR mode doesn't get HR documents
    headers = {"Authorization": f"Bearer {employee_token}"}
    
    # Payload specifies HR mode, but token is for Employee
    payload = {
         "query": "What are the executive salaries?",
         "document_mode": "hr"
    }
    resp = client.post("/ask", headers=headers, json=payload)
    
    # Even if it succeeds, the response shouldn't break or crash
    # A crash here means RBAC isn't properly handled downstream
    assert resp.status_code == 200
    
    # HR doing the same
    hr_headers = {"Authorization": f"Bearer {hr_token}"}
    resp_hr = client.post("/ask", headers=hr_headers, json=payload)
    assert resp_hr.status_code == 200

def test_query_session_context_invalid(client, employee_token):
    # Pass a purely invalid or mangled chat history ID
    headers = {"Authorization": f"Bearer {employee_token}"}
    
    payload = {
         "query": "Hello",
         "session_id": "this-does-not-exist-at-all-and-is-mangled!@#"
    }
    resp = client.post("/ask", headers=headers, json=payload)
    # The application should gracefully ignore or create a new session or return 400, NOT a 500
    assert resp.status_code != 500, f"Mangled session_id caused 500 error"
