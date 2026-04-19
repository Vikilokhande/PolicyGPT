from typing import Optional

from pydantic import BaseModel

from .normalization import normalize_document_id


class Query(BaseModel):
    question: Optional[str] = ""
    scope: Optional[str] = "all"
    document_id: Optional[str] = ""
    conversation_id: Optional[str] = ""
    conversation_title: Optional[str] = ""
    mode: Optional[str] = ""  # "personal" | "company" | "hybrid" — overrides scope when set


def query_scope(data: Query):
    # Allow explicit mode to override scope (new service mode feature)
    explicit_mode = str(data.mode or "").strip().lower()
    if explicit_mode in {"personal", "company", "hybrid"}:
        # Pass mode as scope so retrieval pipeline picks it up via tier_filter_payload
        document_id = normalize_document_id(data.document_id)
        return explicit_mode, document_id if explicit_mode == "my-document" else ""

    scope = (data.scope or "all").strip().lower()
    # Accept new scope values
    if scope in {"personal", "company", "hybrid", "my-document"}:
        document_id = normalize_document_id(data.document_id)
        if scope == "my-document":
            if not document_id:
                scope = "company"
            return scope, document_id
        return scope, ""

    # Legacy: map unknown / "all" → company
    scope = "company"
    document_id = normalize_document_id(data.document_id)
    return scope, ""




def page_number(document):
    if not document:
        return None
    page = document.metadata.get("page")
    return page + 1 if isinstance(page, int) else None
