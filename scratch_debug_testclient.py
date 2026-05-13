import sys
print("starting...")
try:
    from backend.app import app
    print("imported app")
    from fastapi.testclient import TestClient
    print("imported TestClient")
    client = TestClient(app)
    print("created Client")
    resp = client.get("/")
    print("status", resp.status_code)
except Exception as e:
    print(f"Error: {e}")
