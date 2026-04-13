import threading

from fastapi import APIRouter

from backend.core import validate_system, warm_runtime_dependencies

router = APIRouter(tags=["system"])


@router.on_event("startup")
def warm_runtime():
    threading.Thread(target=warm_runtime_dependencies, daemon=True).start()


@router.get("/")
def home():
    return {"status": "running"}


@router.get("/system/health")
def system_health():
    return validate_system()
