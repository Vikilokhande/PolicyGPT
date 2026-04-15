import re
from functools import lru_cache
from pathlib import Path

from . import config


def normalize_document_id(value) -> str:
    if value is None:
        return ""

    return str(value).strip()


def normalize_conversation_id(value) -> str:
    if value is None:
        return ""

    return str(value).strip()


def normalize_role(role) -> str:
    value = getattr(role, "value", role)

    if value is None:
        return "employee"

    normalized = str(value).strip().lower()
    return "management" if normalized in config.MANAGEMENT_ROLE_ALIASES else "employee"


def normalize_access(value) -> str:
    normalized = str(value or "").strip().lower()
    return normalized or "employee"


def normalize_scope(value) -> str:
    normalized = str(value or "").strip().lower()
    return normalized or "policy"


def normalize_document_type(value) -> str:
    return str(value or "").strip().lower()


def normalize_storage_backend(value) -> str:
    return str(value or "").strip().lower()


def normalize_optional_int(value):
    normalized = normalize_document_id(value)

    if not normalized:
        return None

    try:
        return int(normalized)
    except (TypeError, ValueError):
        return None


def source_name(source: str) -> str:
    if not source:
        return ""

    file_name = Path(source).name
    return re.sub(r"^\d{10,}_", "", file_name)


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


@lru_cache(maxsize=32768)
def cached_normalize_text(value: str) -> str:
    return normalize_text(value)


def chunk_id_key(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    chunk_id = metadata.get("chunk_id") or metadata.get("id")

    if chunk_id:
        return str(chunk_id)

    doc_id = metadata.get("document_id", "")
    page = metadata.get("page", "")
    content_hash = hash((document.page_content or "")[:200])

    return f"{doc_id}:{page}:{content_hash}"


def infer_access_from_source(source: str) -> str:
    normalized_source = normalize_text(source_name(source))
    management_keywords = ["security", "confidential", "admin", "management"]

    if any(keyword in normalized_source for keyword in management_keywords):
        return "management"

    return "employee"


def candidate_key(document):
    page_number = document.metadata.get("page")
    content_key = cached_normalize_text(document.page_content or "")[:240]

    return (
        normalize_document_id(document.metadata.get("document_id")),
        page_number if isinstance(page_number, int) else -1,
        document.metadata.get("source") or "",
        content_key,
    )


def candidate_sort_key(document):
    return candidate_key(document)
