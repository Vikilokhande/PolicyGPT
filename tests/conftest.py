import pytest
from fastapi.testclient import TestClient
from backend.app import app
from backend.db import get_db, SessionLocal
from backend.models import User
import pytest_asyncio

@pytest.fixture(scope="module")
def client():
    # Use the real db for now, to find actual bugs in the real configurations as requested by user.
    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture(scope="module")
def db_session():
    # Provide a simple db session for creating mock users
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Provide an admin payload fixture
@pytest.fixture(scope="function")
def admin_token(client, db_session):
    # To reliably test, we can register an admin user, then get token
    email = "testadmin@company.com"
    username = "test_admin"
    password = "adminpassword"
    
    # Check if exists, to avoid unique constraint if test rerun
    existing = db_session.query(User).filter(User.email == email).first()
    if not existing:
        client.post("/auth/register", json={
            "employee_id": "ADM001",
            "name": "Admin User",
            "email": email,
            "username": username,
            "password": password,
            "phone": "555-0000"
        })
        new_user = db_session.query(User).filter(User.email == email).first()
        if new_user:
            new_user.role = 'management' # Admin role is management internally
            db_session.commit()
            
    response = client.post("/auth/login", json={"username": username, "password": password})
    return response.json().get("token")

@pytest.fixture(scope="function")
def employee_token(client, db_session):
    email = "testemployee@company.com"
    username = "test_employee"
    password = "employeepassword"
    
    existing = db_session.query(User).filter(User.email == email).first()
    if not existing:
        client.post("/auth/register", json={
            "employee_id": "EMP001",
            "name": "Employee User",
            "email": email,
            "username": username,
            "password": password,
            "phone": "555-1111"
        })
    
    response = client.post("/auth/login", json={"username": username, "password": password})
    return response.json().get("token")

@pytest.fixture(scope="function")
def hr_token(client, db_session):
    email = "testhr@company.com"
    username = "test_hr"
    password = "hrpassword"
    
    existing = db_session.query(User).filter(User.email == email).first()
    if not existing:
        client.post("/auth/register", json={
            "employee_id": "HR001",
            "name": "HR User",
            "email": email,
            "username": username,
            "password": password,
            "phone": "555-2222"
        })
        new_user = db_session.query(User).filter(User.email == email).first()
        if new_user:
            new_user.role = 'management'
            db_session.commit()
            
    response = client.post("/auth/login", json={"username": username, "password": password})
    return response.json().get("token")
