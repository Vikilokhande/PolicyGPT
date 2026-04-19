import pytest

def test_upload_invalid_file(client, employee_token):
    # Test uploading a text file simulating a non-pdf attack
    headers = {"Authorization": f"Bearer {employee_token}"}
    
    # 1. Provide an actual .txt file masquerading as .pdf
    files = {"file": ("malicious.pdf", b"This is a text file not a PDF", "application/pdf")}
    data = {"document_mode": "manual"}
    
    resp = client.post("/upload", headers=headers, files=files, data=data)
    # The pdf store should reject parsing or reading invalid pdfs!
    # A bug would be if it returns 200 or throws a 500 unhandled exception instead of 400.
    assert resp.status_code == 400, f"Expected 400 for bad PDF, got {resp.status_code}"

def test_summarize_invalid_file(client, employee_token):
    headers = {"Authorization": f"Bearer {employee_token}"}
    
    # Simulate zero byte or fake pdf for /summarize
    files = {"file": ("empty.pdf", b"", "application/pdf")}
    resp = client.post("/summarize", headers=headers, files=files)
    
    # Needs to fail gracefully
    assert resp.status_code == 400, f"Expected 400 for empty PDF summarize, got {resp.status_code}"

def test_upload_missing_param(client, employee_token):
    headers = {"Authorization": f"Bearer {employee_token}"}
    
    # Missing file completely
    resp = client.post("/upload", headers=headers, data={"document_mode": "manual"})
    assert resp.status_code == 422, f"Missing file should yield 422, got {resp.status_code}"
