from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.core import log_event, normalize_conversation_id
from backend.db import get_db
from backend.models import ChatHistory, User

from .auth import get_current_user, resolve_portal_role
from .common import ChatDeletePayload, ChatRenamePayload, action_error, action_payload, normalize_title
from .query_cache import cached_poll_response, invalidate_response_caches

router = APIRouter(tags=["chat"])


@router.get("/chat-history")
def chat_history(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user_role = resolve_portal_role(current_user)

    def build_history_payload():
        query = db.query(ChatHistory)
        if user_role != "admin":
            query = query.filter(ChatHistory.user_id == current_user.id)
        history = query.order_by(ChatHistory.created_at.asc(), ChatHistory.id.asc()).all()
        return {
            "history": [
                {
                    "id": item.id,
                    "conversation_id": normalize_conversation_id(item.conversation_id) or f"legacy:{item.id}",
                    "conversation_title": item.conversation_title or item.question,
                    "question": item.question,
                    "answer": item.answer,
                    "document_name": item.document_name,
                    "page_number": item.page_number,
                    "created_at": item.created_at.isoformat() if item.created_at else None,
                    "highlighted_pdf_path": None,
                    "highlight_boxes": [],
                }
                for item in history
            ]
        }

    return cached_poll_response(endpoint="/chat-history", user_id=current_user.id, user_role=user_role, builder=build_history_payload)


@router.post("/chat-history/rename")
def rename_chat_history(data: ChatRenamePayload, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    conversation_id = normalize_conversation_id(data.conversation_id)
    title = normalize_title(data.title)
    if not conversation_id:
        return action_error(400, "Conversation ID is required.")
    if not title:
        return action_error(400, "Conversation title is required.")

    query = db.query(ChatHistory).filter(ChatHistory.conversation_id == conversation_id)
    if resolve_portal_role(current_user) != "admin":
        query = query.filter(ChatHistory.user_id == current_user.id)
    updated_rows = query.update({"conversation_title": title}, synchronize_session=False)
    if not updated_rows:
        return action_error(404, "Conversation not found.")

    db.commit()
    invalidate_response_caches()
    log_event("chat_history_renamed", user_id=current_user.id, conversation_id=conversation_id, updated_rows=updated_rows)
    return action_payload(True, "Conversation renamed successfully.", conversation_id=conversation_id, title=title)


@router.post("/chat-history/delete")
def delete_chat_history(data: ChatDeletePayload, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    conversation_id = normalize_conversation_id(data.conversation_id)
    if not conversation_id:
        return action_error(400, "Conversation ID is required.")

    query = db.query(ChatHistory).filter(ChatHistory.conversation_id == conversation_id)
    if resolve_portal_role(current_user) != "admin":
        query = query.filter(ChatHistory.user_id == current_user.id)
    deleted_rows = query.delete(synchronize_session=False)
    if not deleted_rows:
        return action_error(404, "Conversation not found.")

    db.commit()
    invalidate_response_caches()
    log_event("chat_history_deleted", user_id=current_user.id, conversation_id=conversation_id, deleted_rows=deleted_rows)
    return action_payload(True, "Conversation deleted successfully.", conversation_id=conversation_id, deleted_rows=deleted_rows)
