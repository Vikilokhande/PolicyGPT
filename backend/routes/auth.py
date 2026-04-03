import base64
import hashlib
import hmac
import json
import os

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.db import get_db
from backend.models import Role, User

router = APIRouter(prefix="/auth", tags=["auth"])

security = HTTPBearer(auto_error=False)

TOKEN_SECRET = os.getenv("AUTH_SECRET_KEY", "policy-app-secret")
ROLE_ALIASES = {
    "employee": Role.employee,
    "admin": Role.management,
    "hr": Role.management,
    "management": Role.management,
}
VALID_PORTAL_ROLES = {"employee", "admin", "management", "hr"}


def role_to_value(role):
    return role.value if hasattr(role, "value") else role


def resolve_portal_role(user: User) -> str:
    portal_role = str(getattr(user, "portal_role", "") or "").strip().lower()

    if portal_role in VALID_PORTAL_ROLES:
        return portal_role

    return str(role_to_value(user.role) or "employee").strip().lower()


def normalize_role_input(role):
    value = role_to_value(role)

    if value is None:
        return Role.employee

    normalized = ROLE_ALIASES.get(str(value).strip().lower())

    if normalized is None:
        raise HTTPException(400, "Role must be employee, admin, hr, or management.")

    return normalized


class AuthPayload(BaseModel):
    username: str
    password: str


class RegisterPayload(BaseModel):
    employee_id: str
    name: str
    username: str
    email: str
    phone: str
    password: str
    role: str = "employee"


def hash_password(password: str):
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, hashed: str):
    return hmac.compare_digest(
        hashlib.sha256(password.encode()).hexdigest(),
        hashed,
    )


def sign_payload(payload: dict):
    raw = json.dumps(payload).encode()
    signature = hmac.new(
        TOKEN_SECRET.encode(),
        raw,
        hashlib.sha256,
    ).hexdigest()
    return base64.urlsafe_b64encode(raw).decode() + "." + signature


def read_token(token: str):
    try:
        encoded, signature = token.split(".")
        raw = base64.urlsafe_b64decode(encoded)
    except Exception as exc:
        raise HTTPException(401, "Invalid token") from exc

    expected = hmac.new(
        TOKEN_SECRET.encode(),
        raw,
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected):
        raise HTTPException(401, "Invalid token")

    return json.loads(raw.decode())


def serialize_user(user: User):
    portal_role = resolve_portal_role(user)
    return {
        "employee_id": user.employee_id,
        "name": user.name,
        "username": user.username,
        "email": user.email,
        "phone": user.phone,
        "role": portal_role,
        "token": sign_payload(
            {
                "username": user.username,
                "role": portal_role,
            }
        ),
    }


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
):
    if not credentials:
        raise HTTPException(401, "Auth required")

    payload = read_token(credentials.credentials)
    username = payload.get("username")

    user = db.query(User).filter(User.username == username).first()

    if not user:
        raise HTTPException(401, "User not found")

    return user


def require_admin(current_user: User = Depends(get_current_user)):
    if normalize_role_input(current_user.role) != Role.management:
        raise HTTPException(403, "Admin only")

    return current_user


@router.post("/register")
def register(data: RegisterPayload, db: Session = Depends(get_db)):
    if not data.username or not data.password:
        raise HTTPException(400, "Username and password required")

    if db.query(User).filter(User.username == data.username).first():
        raise HTTPException(400, "Username exists")

    if db.query(User).filter(User.employee_id == data.employee_id).first():
        raise HTTPException(400, "Employee ID exists")

    if db.query(User).filter(User.email == data.email).first():
        raise HTTPException(400, "Email exists")

    try:
        user = User(
            employee_id=data.employee_id,
            name=data.name,
            username=data.username,
            email=data.email,
            phone=data.phone,
            password=hash_password(data.password),
            role=normalize_role_input(data.role),
            portal_role=(data.role or "employee").strip().lower(),
        )

        db.add(user)
        db.commit()
        db.refresh(user)
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        raise HTTPException(500, "Registration failed.") from exc

    return serialize_user(user)


@router.post("/login")
def login(data: AuthPayload, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == data.username).first()

    if not user:
        raise HTTPException(401, "Invalid credentials")

    if not verify_password(data.password, user.password):
        raise HTTPException(401, "Invalid credentials")

    return serialize_user(user)


@router.get("/me")
def me(current_user: User = Depends(get_current_user)):
    return {
        "employee_id": current_user.employee_id,
        "username": current_user.username,
        "name": current_user.name,
        "email": current_user.email,
        "phone": current_user.phone,
        "role": resolve_portal_role(current_user),
    }


@router.get("/test")
def test():
    return {"auth": "working"}
