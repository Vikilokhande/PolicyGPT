import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from backend.core import Query, log_event
from backend.db import get_db, SessionLocal
from backend.models import User

from .auth import get_current_user
from .query_handlers import handle_ask_request, handle_sources_request

router = APIRouter(tags=["query"])
logger = logging.getLogger(__name__)


@router.post("/ask")
def ask(
    data: Query,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user is None:
        logger.warning("ASK rejected: missing current_user from auth dependency")
        raise HTTPException(401, "Auth required")

    logger.info(
        "ASK auth context user_id=%s username=%s question=%s",
        current_user.id,
        current_user.username,
        str(getattr(data, "question", "") or "").strip()[:200],
    )
    try:
        log_event(
            "ASK_AUTH_CONTEXT",
            user_id=current_user.id,
            username=current_user.username,
            path="/ask",
        )
    except Exception as exc:
        logger.warning("log_event failed: %s", exc)

    # ── KEY FIX: release the DB connection BEFORE the LLM call ──────────
    # The Depends(get_db) session is only needed for auth validation above.
    # Close it now so the connection returns to the pool immediately.
    # handle_ask_request will use SessionLocal (a factory) to create
    # short-lived sessions only when it needs DB access.
    db.close()

    return handle_ask_request(data, request, current_user, db_factory=SessionLocal)


@router.post("/sources")
def sources(
    data: Query,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return handle_sources_request(data, current_user, db, request=request)
