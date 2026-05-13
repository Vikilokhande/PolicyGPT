import logging
import threading
import time

from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.core import log_event, save_chat_history
from backend.models import Document, User
from backend.rag import config as rag_config
from backend.services.document_loader import cleanup_file
from backend.services.document_service import get_document_by_id
from backend.services.storage_adapter import delete_document_asset
from .auth import resolve_portal_role

logger = logging.getLogger(__name__)
NO_RELEVANT_INFORMATION_MESSAGE = rag_config.NO_RELEVANT_INFORMATION_MESSAGE
SMALL_TALK_REDIRECT_MESSAGE = rag_config.SMALL_TALK_REDIRECT_MESSAGE


class DocumentActionPayload(BaseModel):
    document_id: int | str | None = None
    id: int | str | None = None

    @property
    def resolved_document_id(self) -> int | None:
        for raw_value in (self.document_id, self.id):
            if raw_value is None:
                continue

            normalized = str(raw_value).strip()
            if not normalized:
                continue

            try:
                parsed = int(normalized)
            except (TypeError, ValueError):
                continue

            if parsed > 0:
                return parsed

        return None


class ChatRenamePayload(BaseModel):
    conversation_id: str
    title: str


class ChatDeletePayload(BaseModel):
    conversation_id: str


def action_payload(success: bool, message: str, **extra):
    return {"success": success, "message": message, **extra}


def action_error(status_code: int, message: str, **extra):
    return JSONResponse(status_code=status_code, content=action_payload(False, message, **extra))


def normalize_title(value: str) -> str:
    return " ".join((value or "").split()).strip()[:255]


def normalize_document_mode(value: str) -> str:
    return "temporary" if str(value or "").strip().lower() == "temporary" else "permanent"


def resolve_upload_document_type(current_user: User, document_mode: str) -> str:
    portal_role = resolve_portal_role(current_user)
    normalized_mode = normalize_document_mode(document_mode)
    if portal_role == "admin":
        return "user_upload" if normalized_mode == "temporary" else "policy"
    if portal_role == "hr":
        return "user_upload"
    return "user_upload"


def document_processing_role(document: Document) -> str:
    return "management" if (document.document_type or "policy") == "policy" else "employee"


def document_owner_id(document: Document, fallback_user_id: int) -> int:
    return int(document.uploaded_by or fallback_user_id)


def can_manage_document(current_user: User, document: Document) -> bool:
    if resolve_portal_role(current_user) == "admin":
        return True
    return int(document.uploaded_by or 0) == int(current_user.id or 0)


def authorized_document(document_id: str, current_user: User, db: Session):
    document = get_document_by_id(document_id, db=db)
    if not document:
        return None, action_error(404, "Document not found.")
    if not can_manage_document(current_user, document):
        return None, action_error(403, "You do not have access to this document action.")
    return document, None


def cleanup_document_storage(document: Document):
    delete_document_asset(
        storage_backend=document.storage_backend or "local",
        file_name=document.filename or "",
        local_source_path=(document.local_source_path or "").strip(),
    )


def cleanup_failed_upload(stored_document: dict):
    local_path = stored_document.get("local_path")
    if local_path:
        cleanup_file(local_path)

    stored_filename = stored_document.get("stored_filename")
    if not stored_filename:
        return

    try:
        delete_document_asset(
            storage_backend=stored_document.get("storage_backend") or "local",
            file_name=stored_filename,
            local_source_path=stored_document.get("local_path") or "",
        )
    except Exception:
        logger.warning("Could not remove orphaned uploaded file %s from backing storage.", stored_filename, exc_info=True)


def save_chat_history_safely(
    db_or_factory,
    user_id: int,
    question: str,
    answer: str,
    details,
    *,
    conversation_id: str = "",
    conversation_title: str = "",
):
    """Save chat history using either a live session or a session factory.

    When *db_or_factory* is a callable (db_factory), a **new** short-lived
    session is created, used, and immediately closed.  This prevents holding
    a DB connection open during LLM generation inside streaming generators.
    """
    if callable(db_or_factory):
        # db_factory path — create an isolated, short-lived session.
        db = db_or_factory()
        try:
            save_chat_history(
                db,
                user_id,
                question,
                answer,
                details,
                conversation_id=conversation_id,
                conversation_title=conversation_title,
            )
        except Exception:
            db.rollback()
            logger.warning("Could not save chat history for user %s", user_id, exc_info=True)
        finally:
            db.close()
    else:
        # Legacy path — caller provided a live session.
        try:
            save_chat_history(
                db_or_factory,
                user_id,
                question,
                answer,
                details,
                conversation_id=conversation_id,
                conversation_title=conversation_title,
            )
        except Exception:
            db_or_factory.rollback()
            logger.warning("Could not save chat history for user %s", user_id, exc_info=True)


def log_total_query_time(*, user_id: int, role: str, scope: str, document_id: str, request_started: float, result: str):
    payload = {
        "user_id": user_id,
        "role": role,
        "scope": scope,
        "document_id": document_id,
        "elapsed_ms": round((time.perf_counter() - request_started) * 1000, 2),
        "result": result,
    }
    log_event("TOTAL_QUERY_TIME", **payload)
    log_event("QUERY_TOTAL_TIME", **payload)
    log_event("total_pipeline_time", **payload)


def log_llm_time(*, user_id: int, role: str, scope: str, document_id: str, elapsed_ms: float, answer_chars: int):
    payload = {
        "user_id": user_id,
        "role": role,
        "scope": scope,
        "document_id": document_id,
        "elapsed_ms": elapsed_ms,
        "answer_chars": answer_chars,
    }
    log_event("LLM_TIME", **payload)
    log_event("LLM_TIME_MS", **payload)
    log_event("llm_time", **payload)


def log_context_build_time(*, user_id: int, role: str, scope: str, document_id: str, elapsed_ms: float, question_count: int, context_tokens: int):
    log_event(
        "context_build_time",
        user_id=user_id,
        role=role,
        scope=scope,
        document_id=document_id,
        elapsed_ms=elapsed_ms,
        question_count=question_count,
        context_tokens=context_tokens,
    )


def log_source_resolve_time(*, user_id: int, role: str, scope: str, document_id: str, elapsed_ms: float, question_count: int):
    log_event(
        "source_resolve_time",
        user_id=user_id,
        role=role,
        scope=scope,
        document_id=document_id,
        elapsed_ms=elapsed_ms,
        question_count=question_count,
    )


def streaming_response(body, headers, *, use_sse: bool):
    response_headers = dict(headers or {})
    if use_sse:
        response_headers.setdefault("Cache-Control", "no-cache, no-transform")
        response_headers.setdefault("Connection", "keep-alive")
        response_headers.setdefault("X-Accel-Buffering", "no")
    return StreamingResponse(
        body,
        media_type="text/event-stream" if use_sse else "text/plain",
        headers=response_headers,
    )


def single_message_stream(message: str, *, use_sse: bool, status_event_builder, token_event_builder, complete_event_builder, status: str = "generating", status_message: str = "", answer_payload: dict | None = None):
    if not use_sse:
        return iter([message])

    def event_stream():
        if status_message:
            yield status_event_builder(status, status_message)
        if message:
            yield token_event_builder(message)
        yield complete_event_builder(answer_payload=answer_payload)

    return event_stream()
