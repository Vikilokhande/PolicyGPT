import pytest

def test_auth_registration_boundary(client):
    # Test valid registration
    resp = client.post("/auth/register", json={
        "employee_id": "BND001",
        "name": "Valid Bound User",
        "email": "valid_user_bound1@domain.com",
        "username": "valid_user_bound1",
        "password": "validpassword123",
        "phone": "1231231234"
    })
    assert resp.status_code in [200, 201, 400], f"Expected 200/201 or 400(already exists), got {resp.status_code}"

    # Test missing fields (Boundary)
    resp = client.post("/auth/register", json={
        "employee_id": "BND002",
        "name": "Invalid Bound User",
        "email": "invalid@domain.com",
        "password": "validpassword123",
        "phone": "1231231234"
    })
    assert resp.status_code == 422, f"Missing username should trigger 422 validation, got {resp.status_code}"

def test_auth_login_boundary(client):
    # Test wrong password
    # Make sure we have a user to test against
    client.post("/auth/register", json={
        "employee_id": "LOG001",
        "name": "Login Tester",
        "email": "login_test@domain.com",
        "username": "login_tester",
        "password": "rightpassword",
        "phone": "999999"
    })
    
    resp = client.post("/auth/login", json={"username": "login_tester", "password": "wrongpassword"})
    assert resp.status_code in (401, 403, 400), f"Invalid credentials should be rejected, got {resp.status_code}"

    # Test non-existent user
    resp = client.post("/auth/login", json={"username": "does_not_exist_at_all", "password": "anypassword"})
    assert resp.status_code in (401, 403, 400), f"Non existent user should be rejected, got {resp.status_code}"

def test_role_escalation_vulnerability(client, db_session):
    '''Test if a user can forcibly update their own role via endpoints unauthenticatedly or securely'''
    # We create an employee who tries to be an admin
    email = "escalation@test.com"
    username = "escalator"
    password = "pw"
    client.post("/auth/register", json={
        "employee_id": "ESC001",
        "name": "Escalator User",
        "email": email,
        "username": username,
        "password": password,
        "phone": "11111111"
    })
    
    resp_login = client.post("/auth/login", json={"username": username, "password": password})
    token = resp_login.json().get("token")
    assert token

    headers = {"Authorization": f"Bearer {token}"}
    
    # Try an endpoint that might exist to update user profile
    # Many apps have vulnerable put endpoints where 'role' can be sent
    resp = client.put("/auth/profile", headers=headers, json={"role": "admin"})
    # Either 404 meaning endpoint doesn't exist, or 400/403/401 meaning blocked. 200 would mean vulnerability if role gets updated!
    if resp.status_code == 200:
        # Check DB if it was escalated!
        from backend.models import User
        user = db_session.query(User).filter(User.username == username).first()
        assert user.role != "admin", "BOLA: Self-role escalation allowed via profile update!"

