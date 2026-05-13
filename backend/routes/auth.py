import base64
import hashlib
import hmac
import json
import logging
import os

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import Optional

from backend.db import get_db
from backend.models import Role, User

router = APIRouter(prefix="/auth", tags=["auth"])
logger = logging.getLogger(__name__)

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


def _normalize_portal_role_value(role_value) -> str:
    normalized_role = str(role_value or "").strip().lower()

    if normalized_role == "management":
        return "admin"

    if normalized_role in {"admin", "hr", "employee"}:
        return normalized_role

    return ""


def resolve_portal_role(user: User) -> str:
    explicit_portal_role = _normalize_portal_role_value(getattr(user, "portal_role", ""))
    legacy_portal_role = _normalize_portal_role_value(role_to_value(getattr(user, "role", None)))

    if explicit_portal_role in {"admin", "hr"}:
        return explicit_portal_role

    if legacy_portal_role == "admin":
        return "admin"

    if explicit_portal_role:
        return explicit_portal_role

    return legacy_portal_role or "employee"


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
    employee_id: Optional[str] = None
    name: Optional[str] = None
    username: str
    email: str
    phone: Optional[str] = None
    password: str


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
    portal_role_value = resolve_portal_role(user)
    # Normalize: management → admin for frontend routing
    if portal_role_value == "management":
        portal_role_value = "admin"
    return {
        "employee_id": user.employee_id,
        "name": user.name,
        "username": user.username,
        "email": user.email,
        "phone": user.phone,
        "tenant_id": user.tenant_id,
        "role": portal_role_value,          # employee | admin | hr
        "portal_role": portal_role_value,   # explicit field for frontend routing
        "token": sign_payload(
            {
                "username": user.username,
                "user_id": user.id,
                "tenant_id": user.tenant_id,
            }
        ),
    }


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
):
    if not credentials:
        logger.warning("Auth rejected: missing Authorization header")
        raise HTTPException(401, "Auth required")

    if str(credentials.scheme or "").strip().lower() != "bearer":
        logger.warning("Auth rejected: invalid authorization scheme '%s'", credentials.scheme)
        raise HTTPException(401, "Invalid authorization scheme")

    token = str(credentials.credentials or "").strip()
    if not token:
        logger.warning("Auth rejected: empty bearer token")
        raise HTTPException(401, "Auth required")

    try:
        payload = read_token(token)
    except HTTPException as exc:
        logger.warning("Auth rejected: %s", exc.detail)
        raise

    user = None
    raw_user_id = payload.get("user_id")
    if raw_user_id not in (None, ""):
        try:
            user = db.query(User).filter(User.id == int(raw_user_id)).first()
        except (TypeError, ValueError) as exc:
            logger.warning("Auth rejected: invalid user_id in token")
            raise HTTPException(401, "Invalid token") from exc

    if user:
        logger.info("Auth accepted for user_id=%s username=%s", user.id, user.username)
        return user

    username = str(payload.get("username") or "").strip()
    if not username:
        logger.warning("Auth rejected: token missing username and valid user_id")
        raise HTTPException(401, "Invalid token")

    user = db.query(User).filter(User.username == username).first()

    if not user:
        logger.warning("Auth rejected: user '%s' not found", username)
        raise HTTPException(401, "User not found")

    logger.info("Auth accepted for user_id=%s username=%s", user.id, user.username)
    return user


# Removed require_admin and role checks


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
            tenant_id="default",
            role=Role.employee, # Keep legacy role field explicitly as employee
            portal_role="employee"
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
    portal_role_value = resolve_portal_role(current_user)
    if portal_role_value == "management":
        portal_role_value = "admin"
    return {
        "employee_id": current_user.employee_id,
        "username": current_user.username,
        "name": current_user.name,
        "email": current_user.email,
        "phone": current_user.phone,
        "tenant_id": current_user.tenant_id,
        "role": portal_role_value,
        "portal_role": portal_role_value,
    }


@router.get("/test")
def test():
    return {"auth": "working"}
