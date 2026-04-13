from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.core import Query
from backend.db import get_db
from backend.models import User

from .auth import get_current_user
from .query_handlers import handle_ask_request, handle_sources_request

router = APIRouter(tags=["query"])


@router.post("/ask")
def ask(
    data: Query,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return handle_ask_request(data, request, current_user, db)


@router.post("/sources")
def sources(
    data: Query,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return handle_sources_request(data, current_user, db)
