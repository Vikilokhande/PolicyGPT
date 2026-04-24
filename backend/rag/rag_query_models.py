from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from .normalization import normalize_document_id


class Query(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    question: Optional[str] = Field(default="", alias="query")
    scope: Optional[str] = "all"
    document_id: Optional[str] = ""
    conversation_id: Optional[str] = Field(default="", alias="session_id")
    conversation_title: Optional[str] = ""
    mode: Optional[str] = Field(default="", alias="document_mode")


def query_scope(data: Query):
    scope = (data.scope or "all").strip().lower()
    document_id = normalize_document_id(data.document_id)

    if scope == "my-document" and document_id:
        return scope, document_id

    # Allow explicit mode to override scope (new service mode feature)
    explicit_mode = str(data.mode or "").strip().lower()
    if explicit_mode in {"personal", "company", "hybrid"}:
        # Pass mode as scope so retrieval pipeline picks it up via tier_filter_payload
        return explicit_mode, ""

    # Accept new scope values
    if scope in {"personal", "company", "hybrid", "my-document"}:
        if scope == "my-document":
            if not document_id:
                scope = "company"
            return scope, document_id
        return scope, ""

    # Legacy: map unknown / "all" to company
    scope = "company"
    document_id = normalize_document_id(data.document_id)
    return scope, ""


def page_number(document):
    if not document:
        return None
    page = document.metadata.get("page")
    return page + 1 if isinstance(page, int) else None
