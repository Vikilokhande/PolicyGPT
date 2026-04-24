import logging
import re
from hashlib import sha1
from functools import lru_cache
from pathlib import Path

from . import config

_log = logging.getLogger(__name__)


def normalize_document_id(value) -> str:
    if value is None:
        return ""

    return str(value).strip()


def normalize_conversation_id(value) -> str:
    if value is None:
        return ""

    return str(value).strip()


# Role normalization map: DB/raw value → portal role
_ROLE_NORMALIZATION_MAP = {
    "management": "admin",
    "admin": "admin",
    "hr": "hr",
    "employee": "employee",
}


def normalize_role(role) -> str:
    """Normalize a raw DB role to a canonical portal role: admin | hr | employee.

    DB stores 'management' but the portal and filters expect 'admin'.
    This is the single source of truth for role normalization.
    """
    raw_value = getattr(role, "value", role)

    raw_str = str(raw_value).strip().lower() if raw_value is not None else ""
    normalized = _ROLE_NORMALIZATION_MAP.get(raw_str, "employee")

    _log.debug(
        "[ROLE_NORMALIZE] raw_role=%r normalized_role=%r",
        raw_str,
        normalized,
    )
    return normalized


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


def stable_text_hash(value: str) -> str:
    normalized_value = cached_normalize_text(value or "")
    if not normalized_value:
        return ""
    return sha1(normalized_value.encode("utf-8")).hexdigest()


def document_text(document) -> str:
    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip()


def document_text_hash(document) -> str:
    return stable_text_hash(document_text(document))


def document_page_key(document) -> tuple[str, object]:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        normalize_document_id(metadata.get("document_id")),
        metadata.get("page"),
    )


def document_section_key(document) -> tuple[str, object, str]:
    metadata = getattr(document, "metadata", {}) or {}
    section_label = (
        metadata.get("section_title")
        or metadata.get("section")
        or metadata.get("heading")
        or metadata.get("section_id")
        or metadata.get("chunk_id")
        or ""
    )
    normalized_section = cached_normalize_text(str(section_label or ""))
    return (
        normalize_document_id(metadata.get("document_id")),
        metadata.get("page"),
        normalized_section,
    )


def chunk_id_key(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    chunk_id = metadata.get("chunk_id") or metadata.get("id")

    if chunk_id:
        return str(chunk_id)

    doc_id = metadata.get("document_id", "")
    page = metadata.get("page", "")
    content_hash = document_text_hash(document)[:16]

    return f"{doc_id}:{page}:{content_hash}"


def infer_access_from_source(source: str) -> str:
    # Company/policy documents are always readable by all employees regardless of
    # filename keywords. The 'access' field is about who can READ the document,
    # not who uploaded it. Restricting by filename was causing employee-role
    # users to get zero results for HR/security policy queries.
    return "employee"


def candidate_key(document):
    page_number = document.metadata.get("page")
    content_key = document_text_hash(document)[:24]

    return (
        normalize_document_id(document.metadata.get("document_id")),
        page_number if isinstance(page_number, int) else -1,
        document.metadata.get("source") or "",
        content_key,
    )


def candidate_sort_key(document):
    return candidate_key(document)
