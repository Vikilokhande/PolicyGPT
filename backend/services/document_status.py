DOCUMENT_STATUS_ACTIVE = "ACTIVE"
DOCUMENT_STATUS_INDEXING = "INDEXING"
DOCUMENT_STATUS_DELETING = "DELETING"
DOCUMENT_STATUS_DELETED = "DELETED"
DOCUMENT_STATUS_FAILED = "FAILED"

DOCUMENT_STATUS_VALUES = frozenset(
    {
        DOCUMENT_STATUS_ACTIVE,
        DOCUMENT_STATUS_INDEXING,
        DOCUMENT_STATUS_DELETING,
        DOCUMENT_STATUS_DELETED,
        DOCUMENT_STATUS_FAILED,
    }
)
RETRIEVABLE_DOCUMENT_STATUSES = frozenset({DOCUMENT_STATUS_ACTIVE})
TERMINAL_VECTOR_CLEANUP_STATUSES = frozenset(
    {
        DOCUMENT_STATUS_FAILED,
        DOCUMENT_STATUS_DELETING,
        DOCUMENT_STATUS_DELETED,
    }
)

_STATUS_ALIASES = {
    "active": DOCUMENT_STATUS_ACTIVE,
    "completed": DOCUMENT_STATUS_ACTIVE,
    "embedded": DOCUMENT_STATUS_ACTIVE,
    "ready": DOCUMENT_STATUS_ACTIVE,
    "indexing": DOCUMENT_STATUS_INDEXING,
    "pending": DOCUMENT_STATUS_INDEXING,
    "processing": DOCUMENT_STATUS_INDEXING,
    "deleting": DOCUMENT_STATUS_DELETING,
    "deleted": DOCUMENT_STATUS_DELETED,
    "failed": DOCUMENT_STATUS_FAILED,
}

_PUBLIC_STATUS_MAP = {
    DOCUMENT_STATUS_ACTIVE: "completed",
    DOCUMENT_STATUS_INDEXING: "processing",
    DOCUMENT_STATUS_DELETING: "processing",
    DOCUMENT_STATUS_DELETED: "deleted",
    DOCUMENT_STATUS_FAILED: "failed",
}


def normalize_document_status(value, *, default: str = DOCUMENT_STATUS_INDEXING) -> str:
    normalized_value = str(value or "").strip()

    if not normalized_value:
        return default

    if normalized_value in DOCUMENT_STATUS_VALUES:
        return normalized_value

    return _STATUS_ALIASES.get(normalized_value.lower(), default)


def is_active_document_status(value) -> bool:
    return normalize_document_status(value) == DOCUMENT_STATUS_ACTIVE


def is_retrievable_document_status(value) -> bool:
    return normalize_document_status(value) in RETRIEVABLE_DOCUMENT_STATUSES


def public_document_status(value) -> str:
    normalized_status = normalize_document_status(value)
    return _PUBLIC_STATUS_MAP.get(normalized_status, "processing")
