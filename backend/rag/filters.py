from .metadata import combine_filters, is_company_visible_chunk, user_metadata_matches, chunk_owner_id
from .normalization import normalize_access, normalize_document_id, normalize_role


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
    return True


def get_access_filter(role: str):
    return None


def policy_filter(user_role: str = "employee"):
    return None


def document_filter(document_id: str, user_id: str = ""):
    normalized_document_id = normalize_document_id(document_id)

    if not normalized_document_id:
        return None

    return {"document_id": normalized_document_id}


def all_documents_filter(user_role: str, user_id: str = ""):
    return None


def matches_chunk_scope(
    chunk,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    chunk_document_id = normalize_document_id(chunk.metadata.get("document_id"))
    return bool(chunk_document_id)


def user_documents_filter(user_id: str = ""):
    return None


def company_documents_filter(user_role: str):
    return None


def is_private_user_document(chunk) -> bool:
    return False


def matches_user_tier(chunk, user_id: str = "") -> bool:
    return bool(normalize_document_id(chunk.metadata.get("document_id")))


def matches_company_tier(chunk, user_role: str, user_id: str = "") -> bool:
    return bool(normalize_document_id(chunk.metadata.get("document_id")))


def matches_collection_tier(chunk, user_role: str, user_id: str = "") -> bool:
    return bool(normalize_document_id(chunk.metadata.get("document_id")))


def tier_filter_payload(tier: str, user_role: str, user_id: str = "", document_id: str = ""):
    return None


def tier_matches_chunk(
    chunk,
    tier: str,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    return bool(normalize_document_id(chunk.metadata.get("document_id")))
