from typing import Optional

from pydantic import BaseModel

from .normalization import normalize_document_id


class Query(BaseModel):
    question: Optional[str] = ""
    scope: Optional[str] = "all"
    document_id: Optional[str] = ""
    conversation_id: Optional[str] = ""
    conversation_title: Optional[str] = ""


def query_scope(data: Query):
    scope = (data.scope or "all").strip().lower()
    if scope not in {"all", "company", "my-document"}:
        scope = "all"

    document_id = normalize_document_id(data.document_id)
    if scope != "my-document":
        document_id = ""
    elif not document_id:
        scope = "company"
    return scope, document_id


def page_number(document):
    if not document:
        return None
    page = document.metadata.get("page")
    return page + 1 if isinstance(page, int) else None
