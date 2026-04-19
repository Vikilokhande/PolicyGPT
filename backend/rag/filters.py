import logging

from .normalization import normalize_document_id

logger = logging.getLogger(__name__)


def normalize_id(x) -> str:
    """Normalize any ID to a stripped string for type-safe comparison."""
    return str(x).strip() if x is not None else ""


def _must_condition(key: str, value: str) -> dict:
    """Build a single Qdrant 'must' condition."""
    return {"key": str(key), "match": {"value": str(value)}}


def _should_condition(*conditions) -> dict | None:
    should_conds = [condition for condition in conditions if condition is not None]
    if not should_conds:
        return None
    if len(should_conds) == 1:
        return should_conds[0]
    return {"should": should_conds}


def build_qdrant_filter(*conditions) -> dict | None:
    """
    Build a Qdrant-native filter with 'must' array.
    Filters out None conditions.
    Returns None if no conditions remain.
    """
    must_conds = [c for c in conditions if c is not None]
    if not must_conds:
        return None
    return {"must": must_conds}


def tenant_filter_condition(tenant_id: str) -> dict:
    """Build tenant isolation condition. Raises if no tenant_id."""
    if not tenant_id or not str(tenant_id).strip():
        raise ValueError("tenant_id must be provided for secure filtration")
    return _must_condition("tenant_id", str(tenant_id).strip())


def document_filter_condition(document_id: str) -> dict | None:
    """Build document_id condition, or None if not provided."""
    normalized = normalize_document_id(document_id)
    if not normalized:
        return None
    return _must_condition("document_id", normalized)


def user_filter_conditions(user_id: str) -> list[dict]:
    """Build user ownership conditions (uploaded_by or user_id)."""
    normalized_user_id = normalize_document_id(user_id)
    if not normalized_user_id:
        return []
    return [
        _must_condition("user_id", normalized_user_id),
    ]


def tier_filter_payload(tier: str, tenant_id: str, user_id: str = "", document_id: str = "") -> dict | None:
    """
    Build a Qdrant-native filter payload for the given tier.
    Returns a dict with 'must' array ready for Qdrant search.

    CRITICAL RULES:
    - For tier='document' / scope='my-document': document_id MUST be present and non-empty.
      Raises ValueError if document_id is missing — caller must handle this as empty result,
      NEVER as a trigger for a global/unfiltered search.
    - For tier='personal': user_id MUST be present. Enforces the user's private docs.
    - For tier='company': enforces company-visible docs.
    - For tier='hybrid': allows company docs plus the requesting user's private docs.
    - All IDs are normalized to str before filter construction.
    - The filter is always in Qdrant native format: {"must": [...conditions...]}.
    """
    import logging
    _log = logging.getLogger(__name__)

    normalized_tenant = str(tenant_id or "").strip()
    normalized_doc_id = normalize_document_id(document_id)

    must_conds = []

    # Always require tenant isolation
    if normalized_tenant:
        must_conds.append(_must_condition("tenant_id", normalized_tenant))

    # Document-scoped: enforce document_id STRICTLY — raise if missing
    if tier == "document":
        if not normalized_doc_id:
            _log.error(
                "[FILTER_BROKEN] tier_filter_payload called with tier='document' but "
                "document_id is empty — raising to prevent tenant-wide retrieval. "
                "tenant_id=%s", normalized_tenant
            )
            raise ValueError(
                "document_id is required for tier='document' — cannot build a safe filter without it"
            )
        must_conds.append(_must_condition("document_id", normalized_doc_id))
        _log.debug(
            "[FILTER_BUILD] tier=document tenant_id=%s document_id=%s",
            normalized_tenant, normalized_doc_id,
        )

    # Personal mode: user's own private documents only.
    # Keep document_type as a compatibility fallback because existing points
    # may not have visibility populated yet.
    elif tier == "personal":
        normalized_user_id = normalize_document_id(user_id)
        if not normalized_user_id:
            _log.error(
                "[FILTER_BROKEN] tier='personal' requires user_id — raising to prevent "
                "cross-user leakage. tenant_id=%s", normalized_tenant
            )
            raise ValueError(
                "user_id is required for tier='personal' — cannot isolate personal docs without it"
            )
        must_conds.append(_must_condition("user_id", normalized_user_id))
        must_conds.append(
            _should_condition(
                _must_condition("visibility", "private"),
                _must_condition("document_type", "user_upload"),
            )
        )
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))
        _log.debug(
            "[FILTER_BUILD] tier=personal tenant_id=%s user_id=%s",
            normalized_tenant, normalized_user_id,
        )

    # Company mode: company-visible documents only.
    elif tier == "company":
        must_conds.append(
            _should_condition(
                _must_condition("visibility", "company"),
                _must_condition("document_type", "policy"),
            )
        )
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))
        _log.debug(
            "[FILTER_BUILD] tier=company tenant_id=%s", normalized_tenant,
        )

    # Hybrid mode: company docs plus the requesting user's private docs.
    elif tier == "hybrid":
        normalized_user_id = normalize_document_id(user_id)
        hybrid_should = [
            _should_condition(
                _must_condition("visibility", "company"),
                _must_condition("document_type", "policy"),
            )
        ]
        if normalized_user_id:
            hybrid_should.append(
                {
                    "must": [
                        _must_condition("user_id", normalized_user_id),
                        _should_condition(
                            _must_condition("visibility", "private"),
                            _must_condition("document_type", "user_upload"),
                        ),
                    ]
                }
            )
        must_conds.append(_should_condition(*hybrid_should))
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))
        _log.debug("[FILTER_BUILD] tier=hybrid tenant_id=%s", normalized_tenant)

    # User-scoped: enforce ownership — only return docs uploaded by this user
    elif tier == "user":
        normalized_user_id = normalize_document_id(user_id)
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))
        if normalized_user_id:
            must_conds.append(_must_condition("user_id", normalized_user_id))
            must_conds.append(
                _should_condition(
                    _must_condition("visibility", "private"),
                    _must_condition("document_type", "user_upload"),
                )
            )
            _log.debug(
                "[FILTER_BUILD] tier=user tenant_id=%s user_id=%s document_id=%s",
                normalized_tenant, normalized_user_id, normalized_doc_id,
            )

    # "company-legacy" or "all": just tenant isolation (+ optional document)
    else:
        if normalized_doc_id:
            must_conds.append(_must_condition("document_id", normalized_doc_id))

    if not must_conds:
        return None

    return {"must": must_conds}



def tier_matches_chunk(
    chunk,
    tier: str,
    tenant_id: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
) -> bool:
    """
    Check if a chunk matches the given tier/scope filter.
    Used for in-memory snapshot filtering.
    """
    if tier == "document":
        return matches_chunk_scope(chunk, tenant_id, "my-document", document_id, user_id)

    if tier in {"personal", "user"}:
        return matches_chunk_scope(chunk, tenant_id, "personal", document_id, user_id)

    if tier == "company":
        return matches_chunk_scope(chunk, tenant_id, "company", document_id, user_id)

    if tier == "hybrid":
        return matches_chunk_scope(chunk, tenant_id, "hybrid", document_id, user_id)

    return matches_chunk_scope(chunk, tenant_id, scope, document_id, user_id)


def matches_chunk_scope(
    chunk,
    tenant_id: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
) -> bool:
    """
    Check if a chunk matches the current request scope.
    Handles new modes: personal, company, hybrid, plus legacy all/my-document.

    ISOLATION RULES:
    - personal: chunk must have visibility=private AND uploaded_by == user_id
    - company:  chunk must have visibility=company
    - hybrid:   personal chunks only visible to owner; company chunks visible to all
    - my-document: strict document_id match
    - all: tenant only + ownership check for user_upload chunks
    """
    metadata = getattr(chunk, "metadata", {}) or {}

    # Always enforce tenant isolation
    chunk_tenant_id = normalize_id(metadata.get("tenant_id"))
    requested_tenant = normalize_id(tenant_id)
    if requested_tenant and chunk_tenant_id and chunk_tenant_id != requested_tenant:
        return False

    # Optional document_id filter (strict)
    requested_document_id = normalize_id(document_id)
    chunk_document_id = normalize_id(metadata.get("document_id"))
    if requested_document_id and chunk_document_id != requested_document_id:
        return False

    chunk_raw_visibility = normalize_id(metadata.get("visibility") or "")
    chunk_doc_type = normalize_id(
        metadata.get("document_type") or metadata.get("document_scope") or metadata.get("scope") or ""
    )
    # Derive effective visibility: prefer explicit visibility field, fall back on document_type
    if chunk_raw_visibility in ("private", "company"):
        chunk_visibility = chunk_raw_visibility
    elif chunk_doc_type == "policy":
        chunk_visibility = "company"
    elif chunk_doc_type == "user_upload":
        chunk_visibility = "private"
    else:
        chunk_visibility = ""  # unknown / legacy

    chunk_uploaded_by = normalize_id(metadata.get("uploaded_by") or metadata.get("user_id") or "")
    requested_user_id = normalize_id(user_id)

    # ── Personal mode ─────────────────────────────────────────────────────────
    if scope == "personal":
        if chunk_visibility != "private":
            return False
        if not requested_user_id:
            return False
        return chunk_uploaded_by == requested_user_id

    # ── Company mode ──────────────────────────────────────────────────────────
    if scope == "company":
        return chunk_visibility == "company"

    # ── Hybrid mode ───────────────────────────────────────────────────────────
    if scope == "hybrid":
        if chunk_visibility == "company":
            return True
        if chunk_visibility == "private":
            return bool(requested_user_id and chunk_uploaded_by == requested_user_id)
        return False

    # ── Legacy: my-document, all, company (old), user_upload isolation ────────
    chunk_doc_scope = normalize_id(
        metadata.get("document_scope") or metadata.get("scope") or metadata.get("document_type")
    )
    if chunk_doc_scope == "user_upload":
        if requested_user_id:
            if chunk_uploaded_by and chunk_uploaded_by != requested_user_id:
                return False

    return True
