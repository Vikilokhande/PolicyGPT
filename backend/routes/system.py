import threading

from fastapi import APIRouter, Depends, HTTPException
from backend.models import User
from backend.routes.auth import get_current_user

from backend.core import validate_system, warm_runtime_dependencies
from backend.core.rag import normalize_role

router = APIRouter(tags=["system"])


@router.on_event("startup")
def warm_runtime():
    threading.Thread(target=warm_runtime_dependencies, daemon=True).start()


@router.get("/")
def home():
    return {"status": "running"}


@router.get("/system/health")
def system_health():
    return {"status": "online"}


@router.post("/admin/sync-supabase")
def sync_supabase_documents(current_user: User = Depends(get_current_user)):
    """
    Admin-only: Scan Supabase bucket and import any documents not yet
    registered in MySQL. Also queues them for vector indexing.
    This normally runs automatically every maintenance cycle, but can
    be triggered manually after a bulk upload to Supabase.
    """
    user_role = normalize_role(current_user.role)
    if user_role != "management":
        raise HTTPException(status_code=403, detail="Admin access required.")

    try:
        from backend.core.system_sync import import_unregistered_supabase_documents
        imported = import_unregistered_supabase_documents()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sync failed: {exc}") from exc

    return {
        "status": "ok",
        "newly_registered": imported,
        "message": f"Imported {imported} document(s) from Supabase. They will be indexed shortly.",
    }
