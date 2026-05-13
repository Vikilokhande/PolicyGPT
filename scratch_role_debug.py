import sys
from backend.db import SessionLocal
from backend.models import User
from backend.rag.normalization import normalize_role

db = SessionLocal()
emps = db.query(User).all()
for emp in emps:
    print(f"User: {emp.username}, Role in DB: {emp.role}, Normalized: {normalize_role(emp.role)}")
