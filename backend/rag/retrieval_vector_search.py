import logging

from fastapi import HTTPException

from backend.config import config
from .filters import tier_filter_payload
from .logging_utils import log_event, log_pipeline_trace
from .ranking import candidate_debug_payload, dedupe_vector_candidates, rank_candidate_matches
from .retrieval_base import lexical_candidates, query_vector_store, unfiltered_vector_candidates
from .vector_store import (
    FilteredVectorQueryError,
    StrictFilterEnforcementError,
    _run_with_timeout,
    extract_filter_keys,
    extract_filter_types,
    filter_vector_results,
    get_retrieval_vector_db,
    get_vector_metadata_keys_snapshot,
    get_vector_metadata_types_snapshot,
    is_vector_id_lookup_error,
    safe_default_documents,
    vector_collection_count,
)

logger = logging.getLogger(__name__)


def _is_strict_scope(scope: str, document_id: str) -> bool:
    """
    Returns True when we MUST NOT fall back to a global/unfiltered search.
    This is true when the user has selected a specific document.
    """
    return scope == "my-document" or bool(str(document_id or "").strip())


def vector_candidates(question: str, tenant_id: str, scope: str, document_id: str = "", user_id: str = ""):
    """
    Run a vector search with strict document/tenant isolation.

    Args:
        question:    The user's query text.
        tenant_id:   The tenant ID string (e.g. 'default') — used for Qdrant tenant isolation.
                     CRITICAL: this must be tenant_id, NOT user_role.
        scope:       'my-document' | 'company' | 'all'
        document_id: The specific document ID to restrict retrieval to (for scope='my-document').
        user_id:     The requesting user's ID string (for personal-document ownership filtering).

    RULES:
    - scope='my-document' or document_id set  → STRICT MODE: filter is mandatory, no fallback
    - scope='company'                          → tenant-scoped filter, no global fallback
    - scope='all'                              → tenant-scoped filter only
    - NEVER run unfiltered queries (prevents cross-document/cross-tenant leakage)
    """
    normalized_document_id = str(document_id or "").strip()
    strict_mode = _is_strict_scope(scope, normalized_document_id)

    # Build the appropriate filter for the scope
    if scope == "my-document" or normalized_document_id:
        filter_payload = tier_filter_payload("document", tenant_id, user_id, normalized_document_id)
    elif scope == "company":
        filter_payload = tier_filter_payload("company", tenant_id, user_id)
    else:
        filter_payload = tier_filter_payload("all", tenant_id, user_id)


    log_event(
        "VECTOR_SEARCH_FILTER",
        question=question[:200],
        scope=scope,
        document_id=normalized_document_id,
        user_id=user_id,
        filter_payload=filter_payload,
        strict_mode=strict_mode,
    )

    try:
        vector_db = get_retrieval_vector_db()
    except HTTPException as exc:
        log_event(
            "VECTOR_RESULTS_COUNT",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            count=0,
            detail=str(exc.detail),
        )
        return []

    collection_count = vector_collection_count(vector_db)
    filter_keys = extract_filter_keys(filter_payload)
    filter_types = extract_filter_types(filter_payload)

    # --- STRICT MODE: fail fast with empty result, never run global search ---
    if strict_mode:
        if filter_payload is None:
            log_event(
                "STRICT_FILTER_ABORTED",
                reason="no_filter_built",
                scope=scope,
                document_id=normalized_document_id,
                question=question[:200],
            )
            return []

        try:
            raw_candidates = _run_with_timeout(
                "vector_search_strict",
                config.VECTOR_SEARCH_TIMEOUT_SECONDS,
                query_vector_store,
                vector_db,
                question,
                k=config.TOP_K_CANDIDATES,
                filter_payload=filter_payload,
            )
        except TimeoutError:
            log_event(
                "VECTOR_SEARCH_TIMEOUT",
                question=question[:200],
                scope=scope,
                document_id=normalized_document_id,
                user_id=user_id,
                strict=True,
            )
            return []
        except (StrictFilterEnforcementError, FilteredVectorQueryError) as exc:
            log_event(
                "STRICT_FILTER_FAILED",
                question=question[:200],
                scope=scope,
                document_id=normalized_document_id,
                user_id=user_id,
                detail=str(exc),
            )
            return []
        except Exception as exc:
            log_event(
                "VECTOR_FILTER_ERROR",
                question=question[:200],
                scope=scope,
                document_id=normalized_document_id,
                user_id=user_id,
                detail=str(exc),
                strict=True,
            )
            return []

        raw_count = len(raw_candidates)
        log_event(
            "RETRIEVAL_PIPELINE_STAGE",
            stage_name="vector_search_strict",
            input_count=1,
            output_count=raw_count,
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
        )

        if raw_count == 0:
            log_event(
                "STRICT_SEARCH_EMPTY",
                question=question[:200],
                scope=scope,
                document_id=normalized_document_id,
                user_id=user_id,
                filter_payload=filter_payload,
                collection_count=collection_count,
            )
            return []

        # Post-filter: enforce document_id match in memory (defense in depth)
        if normalized_document_id:
            raw_candidates = [
                (doc, score)
                for doc, score in raw_candidates
                if str((doc.metadata or {}).get("document_id") or "").strip() == normalized_document_id
            ]
            if len(raw_candidates) < raw_count:
                log_event(
                    "STRICT_POST_FILTER",
                    question=question[:200],
                    document_id=normalized_document_id,
                    before=raw_count,
                    after=len(raw_candidates),
                )

        # Post-filter: enforce user ownership for personal (user_upload) documents.
        # An employee must only receive chunks they personally uploaded —
        # even if document_id is correct, deny if uploaded_by != user_id.
        # Management (admin/hr) pass empty user_id and bypass this check.
        normalized_user_id = str(user_id or "").strip()
        if normalized_user_id:
            before_ownership = len(raw_candidates)
            raw_candidates = [
                (doc, score)
                for doc, score in raw_candidates
                if (
                    # Allow policy/non-user-upload chunks through (they're company-wide)
                    str((doc.metadata or {}).get("document_scope") or (doc.metadata or {}).get("scope") or (doc.metadata or {}).get("document_type") or "").strip().lower() != "user_upload"
                    or str((doc.metadata or {}).get("uploaded_by") or (doc.metadata or {}).get("user_id") or "").strip() == normalized_user_id
                )
            ]
            if len(raw_candidates) < before_ownership:
                log_event(
                    "OWNERSHIP_POST_FILTER",
                    question=question[:200],
                    document_id=normalized_document_id,
                    user_id=normalized_user_id,
                    before=before_ownership,
                    after=len(raw_candidates),
                )

        ranked_candidates = rank_candidate_matches(question, raw_candidates, strict_scope=True)
        log_event(
            "VECTOR_RESULTS_COUNT",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            count=len(ranked_candidates),
            retrieved_document_ids=[
                str((doc.metadata or {}).get("document_id") or "") for doc, _ in ranked_candidates
            ],
        )
        return ranked_candidates[:config.TOP_K_RESULTS]

    # --- NORMAL MODE: tenant-scoped, no global fallback ---
    # Per-request flag — never mutates process-wide config.VECTOR_FILTERS_BROKEN
    _filters_broken_this_request = False
    available_metadata_keys = None
    available_metadata_types = None

    def resolved_metadata_keys():
        nonlocal available_metadata_keys
        if available_metadata_keys is None:
            available_metadata_keys = list(get_vector_metadata_keys_snapshot())
        return available_metadata_keys

    def resolved_metadata_types():
        nonlocal available_metadata_types
        if available_metadata_types is None:
            available_metadata_types = dict(get_vector_metadata_types_snapshot())
        return available_metadata_types

    # If filters are globally broken (process-level flag), log and return empty
    if filter_payload and (config.VECTOR_FILTERS_BROKEN or _filters_broken_this_request):
        log_event(
            "FILTER_STATUS",
            status="aborted_filters_broken",
            requested_k=config.TOP_K_CANDIDATES,
            filter_payload=filter_payload,
            filter_keys=filter_keys,
            filter_types=filter_types,
        )
        # Try lexical fallback within tenant scope
        try:
            lexical_fallback = lexical_candidates(question, tenant_id, scope, normalized_document_id, user_id)
        except Exception:
            lexical_fallback = []
        return [(doc, None) for doc in lexical_fallback[:config.TOP_K_RESULTS]]

    try:
        raw_candidates = _run_with_timeout(
            "vector_search",
            config.VECTOR_SEARCH_TIMEOUT_SECONDS,
            query_vector_store,
            vector_db,
            question,
            k=config.TOP_K_CANDIDATES,
            filter_payload=filter_payload,
        )
    except TimeoutError:
        log_event(
            "VECTOR_RESULTS_COUNT",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            count=0,
            collection_count=collection_count,
            timeout_seconds=config.VECTOR_SEARCH_TIMEOUT_SECONDS,
            detail="timeout",
        )
        return []
    except (StrictFilterEnforcementError, FilteredVectorQueryError) as exc:
        log_event(
            "FILTER_STATUS",
            status="failed_no_fallback",
            detail=str(exc),
            filter_payload=filter_payload,
            filter_keys=filter_keys,
        )
        # Per-request flag only — do NOT mutate global config
        _filters_broken_this_request = True
        return []
    except Exception as exc:
        filter_failed = bool(filter_payload)
        event_name = "vector_filter_lookup_error" if is_vector_id_lookup_error(exc) else "vector_filter_query_error"
        if event_name == "vector_filter_lookup_error":
            # Per-request only — do NOT set the permanent process flag
            _filters_broken_this_request = True

        log_event(
            event_name,
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            collection_count=collection_count,
            detail=str(exc),
            filter_payload=filter_payload,
            filter_keys=filter_keys,
            filter_types=filter_types,
            available_metadata_keys=resolved_metadata_keys(),
        )
        return []

    raw_count = len(raw_candidates)

    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="vector_search",
        input_count=1,
        output_count=raw_count,
        question=question[:200],
        scope=scope,
        document_id=normalized_document_id,
        user_id=user_id,
    )
    log_pipeline_trace(
        stage="vector_search",
        input_count=1,
        output_count=raw_count,
        scope=scope,
        document_id=normalized_document_id,
        user_id=user_id,
        candidates=candidate_debug_payload(raw_candidates),
    )

    try:
        # FIX: pass tenant_id (not the undefined user_role variable)
        filtered_candidates = filter_vector_results(raw_candidates, tenant_id, scope, normalized_document_id, user_id)
    except Exception as exc:
        log_event(
            "vector_filter_runtime_failure",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            detail=str(exc),
        )
        filtered_candidates = list(raw_candidates)

    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="filtering",
        input_count=raw_count,
        output_count=len(filtered_candidates),
        question=question[:200],
        scope=scope,
        document_id=normalized_document_id,
        user_id=user_id,
    )
    log_pipeline_trace(
        stage="filtering",
        input_count=raw_count,
        output_count=len(filtered_candidates),
        scope=scope,
        document_id=normalized_document_id,
        user_id=user_id,
        candidates=candidate_debug_payload(filtered_candidates),
    )

    # If filtered to empty, use lexical fallback within same scope — NOT global search
    if raw_count > 0 and not filtered_candidates:
        log_event(
            "FILTER_RESULT_EMPTY",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            raw_count=raw_count,
        )
        try:
            # FIX: pass tenant_id (not the undefined user_role variable)
            lexical_fallback = lexical_candidates(question, tenant_id, scope, normalized_document_id, user_id)
            if lexical_fallback:
                log_event(
                    "LEXICAL_FALLBACK_USED",
                    question=question[:200],
                    scope=scope,
                    document_id=normalized_document_id,
                    count=len(lexical_fallback),
                )
                return [(doc, None) for doc in lexical_fallback[:config.TOP_K_RESULTS]]
        except Exception:
            pass
        return []

    ranked_candidates = rank_candidate_matches(question, filtered_candidates, strict_scope=(scope == "my-document"))

    if raw_count > 0 and not ranked_candidates:
        log_event(
            "VECTOR_RANKING_FALLBACK",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            raw_count=raw_count,
            reason="ranking_removed_all_candidates",
        )
        try:
            lexical_fallback = lexical_candidates(question, tenant_id, scope, normalized_document_id, user_id)
            if lexical_fallback:
                ranked_candidates = [(doc, None) for doc in lexical_fallback[:config.TOP_K_RESULTS]]
            else:
                ranked_candidates = []
        except Exception:
            ranked_candidates = []

    log_pipeline_trace(
        stage="ranking",
        input_count=len(filtered_candidates),
        output_count=len(ranked_candidates),
        scope=scope,
        document_id=normalized_document_id,
        user_id=user_id,
        candidates=candidate_debug_payload(ranked_candidates),
    )

    log_event(
        "VECTOR_RESULTS_COUNT",
        question=question[:200],
        scope=scope,
        document_id=normalized_document_id,
        user_id=user_id,
        count=len(ranked_candidates),
        retrieved_document_ids=[
            str((doc.metadata or {}).get("document_id") or "") for doc, _ in ranked_candidates
        ],
    )

    return ranked_candidates[:config.TOP_K_RESULTS]
