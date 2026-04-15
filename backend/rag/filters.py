import logging

from .metadata import combine_filters, is_company_visible_chunk, user_metadata_matches, chunk_owner_id
from .normalization import normalize_access, normalize_document_id, normalize_document_type, normalize_role, normalize_scope

logger = logging.getLogger(__name__)


def normalize_id(x) -> str:
    """Normalize any ID to a stripped string for type-safe comparison."""
    return str(x).strip() if x is not None else ""


def _company_visibility_filter():
    return {
        "$or": [
            {"document_scope": "company"},
            {"document_scope": "policy"},
            {"document_type": "company"},
            {"document_type": "policy"},
        ]
    }


def role_can_access_chunk(chunk, user_role: str) -> bool:
    normalized_role = normalize_role(user_role)
    if normalized_role == "management":
        return True

    # STEP 4 FIX: admin role can access all chunks
    raw_role = str(user_role or "").strip().lower()
    if raw_role == "admin":
        return True

    chunk_access = normalize_access((getattr(chunk, "metadata", {}) or {}).get("access"))
    return chunk_access in {"employee", "all"}


def get_access_filter(role: str):
    normalized_role = normalize_role(role)

    if normalized_role == "management":
        return None

    return {
        "$or": [
            {"access": "employee"},
            {"access": "all"},
        ]
    }


def policy_filter(user_role: str = "employee"):
    return combine_filters(_company_visibility_filter(), get_access_filter(user_role))


def document_filter(document_id: str, user_id: str = ""):
    normalized_document_id = normalize_document_id(document_id)

    if not normalized_document_id:
        return None

    return {"document_id": normalized_document_id}


def all_documents_filter(user_role: str, user_id: str = ""):
    company_filter = _company_visibility_filter()
    user_filter = user_documents_filter(user_id)

    if company_filter and user_filter:
        return combine_filters(
            get_access_filter(user_role),
            {
                "$or": [
                    company_filter,
                    user_filter,
                ]
            },
        )

    return combine_filters(
        get_access_filter(user_role),
        company_filter or user_filter,
    )


def matches_chunk_scope(
    chunk,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    chunk_document_id = normalize_document_id(chunk.metadata.get("document_id"))
    if not chunk_document_id:
        return False

    normalized_scope_value = str(scope or "all").strip().lower()
    requested_document_id = normalize_document_id(document_id)
    chunk_scope = normalize_scope(chunk.metadata.get("document_scope"))
    chunk_type = normalize_document_type(chunk.metadata.get("document_type"))
    is_company_document = chunk_scope in {"policy", "company"} or chunk_type in {"policy", "company"}
    is_owned_document = user_metadata_matches(chunk, user_id)
    raw_role = str(user_role or "").strip().lower()
    is_admin = raw_role == "admin" or normalize_role(user_role) == "management"

    # STEP 3 FIX: use normalize_id for type-safe document_id comparison
    if requested_document_id and normalize_id(chunk_document_id) != normalize_id(requested_document_id):
        return False

    # STEP 4 FIX: access control — admin sees all, else check access field
    chunk_access = normalize_access((getattr(chunk, "metadata", {}) or {}).get("access"))
    chunk_uploaded_by = normalize_id(chunk.metadata.get("uploaded_by"))
    norm_user_id = normalize_id(user_id)
    allow_access = (
        chunk_access in {"all", "employee"}
        or (norm_user_id and chunk_uploaded_by == norm_user_id)
        or is_admin
    )
    if not allow_access:
        return False

    logger.debug(
        "FILTER_DECISION",
        extra={
            "doc_id": chunk.metadata.get("document_id"),
            "user_id": user_id,
            "allowed": True,
        },
    )

    if normalized_scope_value == "my-document":
        # STEP 7 FIX: my-document scope includes user docs AND admin-uploaded docs (unless restricted)
        if requested_document_id:
            return True
        # No specific document: include docs owned by user OR uploaded by admin with non-restricted access
        return is_owned_document or (is_admin and chunk_access not in {"management"})

    if normalized_scope_value == "company":
        return is_company_document

    return is_company_document or is_owned_document or is_admin


def user_documents_filter(user_id: str = ""):
    normalized_user_id = normalize_document_id(user_id)
    if not normalized_user_id:
        return None

    return {
        "$or": [
            {"user_id": normalized_user_id},
            {"uploaded_by": normalized_user_id},
        ]
    }


def company_documents_filter(user_role: str):
    return combine_filters(_company_visibility_filter(), get_access_filter(user_role))


def is_private_user_document(chunk) -> bool:
    return bool(user_metadata_matches(chunk) and not is_company_visible_chunk(chunk))


def matches_user_tier(chunk, user_id: str = "") -> bool:
    return user_metadata_matches(chunk, user_id)


def matches_company_tier(chunk, user_role: str, user_id: str = "") -> bool:
    return role_can_access_chunk(chunk, user_role) and is_company_visible_chunk(chunk)


def matches_collection_tier(chunk, user_role: str, user_id: str = "") -> bool:
    return (
        role_can_access_chunk(chunk, user_role)
        and (matches_company_tier(chunk, user_role, user_id) or matches_user_tier(chunk, user_id))
    )


def tier_filter_payload(tier: str, user_role: str, user_id: str = "", document_id: str = ""):
    scoped_document_filter = document_filter(document_id, user_id)
    if tier == "user":
        return combine_filters(user_documents_filter(user_id), get_access_filter(user_role), scoped_document_filter)
    if tier == "company":
        return combine_filters(company_documents_filter(user_role), scoped_document_filter)
    if tier == "document":
        return combine_filters(document_filter(document_id, user_id), get_access_filter(user_role))
    return combine_filters(all_documents_filter(user_role, user_id), scoped_document_filter)


def tier_matches_chunk(
    chunk,
    tier: str,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    # STEP 1 + STEP 3 FIX: normalize both sides to string before comparing
    requested_document_id = normalize_id(document_id)
    chunk_document_id = normalize_id((getattr(chunk, "metadata", {}) or {}).get("document_id"))
    if requested_document_id and chunk_document_id != requested_document_id:
        return False

    raw_role = str(user_role or "").strip().lower()
    is_admin = raw_role == "admin" or normalize_role(user_role) == "management"

    if tier == "user":
        # STEP 4 FIX: admin can access any user-tier doc
        return matches_user_tier(chunk, user_id) or is_admin
    if tier == "company":
        return matches_company_tier(chunk, user_role, user_id)
    if tier == "document":
        # STEP 4 FIX: admin sees any document-tier chunk
        return bool(requested_document_id) or is_admin
    return matches_collection_tier(chunk, user_role, user_id) or is_admin
