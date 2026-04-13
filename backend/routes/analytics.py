from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core import normalize_role
from backend.db import get_db
from backend.models import ChatHistory, Document, User

from .auth import get_current_user

router = APIRouter(tags=["analytics"])


@router.get("/analytics/admin")
def admin_analytics(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if normalize_role(current_user.role) != "management":
        raise HTTPException(status_code=403, detail="Admin access required.")
    return {
        "total_users": db.query(User).count(),
        "total_documents": db.query(Document).count(),
        "total_queries": db.query(ChatHistory).count(),
    }


@router.get("/analytics/hr")
def hr_analytics(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if normalize_role(current_user.role) != "management":
        raise HTTPException(status_code=403, detail="HR access required.")

    active_employee_ids = {user_id for (user_id,) in db.query(ChatHistory.user_id).distinct().all()}
    document_usage_rows = db.query(ChatHistory.document_name).filter(ChatHistory.document_name.isnot(None)).all()
    document_usage = {}
    for (document_name,) in document_usage_rows:
        if document_name:
            document_usage[document_name] = document_usage.get(document_name, 0) + 1

    return {
        "active_employees": len(active_employee_ids),
        "query_frequency": db.query(ChatHistory).count(),
        "document_usage": [
            {"filename": name, "count": count}
            for name, count in sorted(document_usage.items(), key=lambda item: item[1], reverse=True)[:10]
        ],
    }
