import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.db import get_db
from backend.models import HrReply, HrRequest, User

from .auth import get_current_user

router = APIRouter(tags=["hr"])
logger = logging.getLogger(__name__)


class CreateRequestBody(BaseModel):
    subject: str
    description: str = ""
    priority: str = "medium"


class ReplyBody(BaseModel):
    request_id: int
    message: str


class UpdateStatusBody(BaseModel):
    request_id: int
    status: str


def _serialize_request(req, replies=None):
    return {
        "id": req.id,
        "requesterId": req.requester_id,
        "requesterName": req.requester_name,
        "requesterEmail": req.requester_email or "",
        "subject": req.subject,
        "description": req.description or "",
        "priority": req.priority,
        "status": req.status,
        "createdAt": req.created_at.isoformat() if req.created_at else "",
        "updatedAt": req.updated_at.isoformat() if req.updated_at else "",
        "replies": replies or [],
    }


def _serialize_reply(reply):
    return {
        "id": reply.id,
        "requestId": reply.request_id,
        "userId": reply.user_id,
        "userName": reply.user_name,
        "userRole": reply.user_role,
        "message": reply.message,
        "createdAt": reply.created_at.isoformat() if reply.created_at else "",
    }


@router.post("/hr/requests")
def create_request(
    body: CreateRequestBody,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        req = HrRequest(
            requester_id=current_user.id,
            requester_name=current_user.name or current_user.username or "",
            requester_email=current_user.email or "",
            subject=body.subject.strip(),
            description=body.description.strip(),
            priority=body.priority.strip() or "medium",
            status="open",
            tenant_id=getattr(current_user, "tenant_id", "default") or "default",
        )
        db.add(req)
        db.commit()
        db.refresh(req)
    except Exception as exc:
        db.rollback()
        logger.error("HR request creation failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=503,
            detail="Unable to save the HR request. The database may be temporarily unavailable. Please try again.",
        )
    logger.info("HR request created id=%s by user_id=%s", req.id, current_user.id)
    return {"request": _serialize_request(req)}


@router.get("/hr/requests")
def list_requests(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    from backend.core import normalize_role

    role = normalize_role(current_user.role)

    try:
        if role in ("admin", "hr", "management"):
            requests = (
                db.query(HrRequest)
                .order_by(HrRequest.updated_at.desc())
                .all()
            )
        else:
            requests = (
                db.query(HrRequest)
                .filter(HrRequest.requester_id == current_user.id)
                .order_by(HrRequest.updated_at.desc())
                .all()
            )

        result = []
        for req in requests:
            replies_rows = (
                db.query(HrReply)
                .filter(HrReply.request_id == req.id)
                .order_by(HrReply.created_at.asc())
                .all()
            )
            result.append(
                _serialize_request(req, [_serialize_reply(r) for r in replies_rows])
            )
    except Exception as exc:
        logger.error("HR list_requests failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=503, detail="Unable to load HR requests. Database may be temporarily unavailable.")

    return {"requests": result}


@router.post("/hr/reply")
def reply_to_request(
    body: ReplyBody,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    req = db.query(HrRequest).filter(HrRequest.id == body.request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Request not found")

    reply = HrReply(
        request_id=body.request_id,
        user_id=current_user.id,
        user_name=current_user.name or current_user.username or "",
        user_role=getattr(current_user, "portal_role", "hr") or "hr",
        message=body.message.strip(),
    )
    try:
        db.add(reply)
        db.commit()
        db.refresh(reply)
    except Exception as exc:
        db.rollback()
        logger.error("HR reply creation failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=503, detail="Unable to save reply. Database may be temporarily unavailable.")
    logger.info("HR reply id=%s for request_id=%s by user_id=%s", reply.id, body.request_id, current_user.id)
    return {"reply": _serialize_reply(reply)}


@router.post("/hr/requests/status")
def update_request_status(
    body: UpdateStatusBody,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    req = db.query(HrRequest).filter(HrRequest.id == body.request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Request not found")

    req.status = body.status.strip()
    try:
        db.commit()
        db.refresh(req)
    except Exception as exc:
        db.rollback()
        logger.error("HR status update failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=503, detail="Unable to update request status. Database may be temporarily unavailable.")
    logger.info("HR request id=%s status updated to '%s' by user_id=%s", req.id, req.status, current_user.id)
    return {"request": _serialize_request(req)}
