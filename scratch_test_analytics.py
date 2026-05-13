from backend.app import app
from fastapi.testclient import TestClient

client = TestClient(app)
employee_payload = {
    "username": "test_employee",
    "password": "employeepassword"
}
resp = client.post("/auth/login", json=employee_payload)
token = resp.json().get("token")
print(f"Token: {token[:20]}...")

headers = {"Authorization": f"Bearer {token}"}
resp_analytics = client.get("/analytics/admin", headers=headers)
print("status:", resp_analytics.status_code)
print("response:", resp_analytics.text)

