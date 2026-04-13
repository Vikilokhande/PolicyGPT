import re
import time

from sqlalchemy.orm import Session

from backend.models import ChatHistory

from .normalization import normalize_conversation_id


def default_conversation_title(question: str) -> str:
    normalized = re.sub(r"\s+", " ", (question or "").strip())
    if not normalized:
        return "New chat"
    return normalized[:255]


def resolve_conversation_title(title: str, question: str) -> str:
    normalized = re.sub(r"\s+", " ", (title or "").strip())
    return normalized[:255] if normalized else default_conversation_title(question)


def save_chat_history(
    db: Session,
    user_id: int,
    question: str,
    answer: str,
    details,
    *,
    conversation_id: str = "",
    conversation_title: str = "",
):
    chat = ChatHistory(
        user_id=user_id,
        conversation_id=normalize_conversation_id(conversation_id) or f"legacy:{int(time.time() * 1000)}:{user_id}",
        conversation_title=resolve_conversation_title(conversation_title, question),
        question=question,
        answer=answer,
        document_name=details["document_name"],
        page_number=details["page_number"],
    )
    db.add(chat)
    db.commit()
