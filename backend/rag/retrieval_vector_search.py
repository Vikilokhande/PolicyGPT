from fastapi import HTTPException

from backend.config import config
from .filters import all_documents_filter, policy_filter, tier_filter_payload
from .logging_utils import log_event, log_pipeline_trace
from .ranking import candidate_debug_payload, dedupe_vector_candidates, rank_candidate_matches
from .retrieval_base import lexical_candidates, query_vector_store, unfiltered_vector_candidates
from .vector_store import (
    FilteredVectorQueryError,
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


def vector_candidates(question: str, user_role: str, scope: str, document_id: str = "", user_id: str = ""):
    active_filter = tier_filter_payload("document", user_role, user_id, document_id)
    company_filter = policy_filter(user_role)
    available_filter = all_documents_filter(user_role, user_id)
    filter_payload = available_filter

    if scope == "my-document":
        filter_payload = active_filter
    elif scope == "company":
        filter_payload = active_filter if document_id else company_filter
    elif document_id:
        filter_payload = active_filter

    requested_filter_payload = filter_payload
    try:
        vector_db = get_retrieval_vector_db()
    except HTTPException as exc:
        log_event(
            "VECTOR_RESULTS_COUNT",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            count=0,
            detail=str(exc.detail),
        )
        return []

    collection_count = vector_collection_count(vector_db)
    filter_keys = extract_filter_keys(requested_filter_payload)
    filter_types = extract_filter_types(requested_filter_payload)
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

    def retry_without_filters(reason: str, *, detail: str = "", raw_count: int = 0):
        try:
            fallback_candidates = _run_with_timeout(
                "vector_search_unfiltered",
                config.VECTOR_SEARCH_TIMEOUT_SECONDS,
                unfiltered_vector_candidates,
                vector_db,
                question,
                user_role,
                scope,
                document_id,
                user_id,
            )
        except TimeoutError:
            log_event(
                "vector_filter_fallback_timeout",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                reason=reason,
                raw_count=raw_count,
                collection_count=collection_count,
                filter_payload=filter_payload,
                filter_keys=filter_keys,
                filter_types=filter_types,
            )
            return []
        except Exception as exc:
            log_event(
                "vector_filter_fallback_failed",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                reason=reason,
                raw_count=raw_count,
                collection_count=collection_count,
                detail=str(exc),
                filter_payload=filter_payload,
                filter_keys=filter_keys,
                available_metadata_keys=resolved_metadata_keys(),
                available_metadata_types=resolved_metadata_types(),
            )
            return []

        try:
            scoped_fallback_candidates = filter_vector_results(
                fallback_candidates,
                user_role,
                scope,
                document_id,
                user_id,
            )
        except Exception as exc:
            log_event(
                "vector_filter_runtime_failure",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                detail=str(exc),
            )
            scoped_fallback_candidates = list(fallback_candidates)

        if fallback_candidates and scoped_fallback_candidates:
            fallback_candidates = scoped_fallback_candidates
        elif fallback_candidates and not scoped_fallback_candidates and not str(document_id or "").strip():
            fallback_candidates = list(fallback_candidates)
        else:
            fallback_candidates = list(scoped_fallback_candidates)

        ranked_fallback_candidates = rank_candidate_matches(
            question,
            fallback_candidates,
            strict_scope=(scope == "my-document"),
        )
        if ranked_fallback_candidates:
            log_event(
                "vector_filter_fallback_used",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                reason=reason,
                raw_count=raw_count,
                count=len(ranked_fallback_candidates),
                collection_count=collection_count,
                detail=detail,
                filter_payload=filter_payload,
                filter_keys=filter_keys,
                filter_types=filter_types,
                available_metadata_keys=resolved_metadata_keys(),
                available_metadata_types=resolved_metadata_types(),
            )
            return ranked_fallback_candidates[:config.TOP_K_RESULTS]

        if fallback_candidates:
            log_event(
                "vector_filter_fallback_raw_used",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                reason=reason,
                raw_count=raw_count,
                count=len(fallback_candidates),
                collection_count=collection_count,
                detail=detail,
                filter_payload=filter_payload,
                filter_keys=filter_keys,
                filter_types=filter_types,
            )
            return list(fallback_candidates)[:config.TOP_K_RESULTS]

        if collection_count > 0:
            log_event(
                "vector_query_zero_with_nonempty_collection",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                reason=reason,
                raw_count=raw_count,
                collection_count=collection_count,
                detail=detail,
                filter_payload=filter_payload,
                filter_keys=filter_keys,
                filter_types=filter_types,
                available_metadata_keys=resolved_metadata_keys(),
                available_metadata_types=resolved_metadata_types(),
            )

            try:
                lexical_fallback = lexical_candidates(question, user_role, scope, document_id, user_id)
            except Exception as exc:
                log_event(
                    "vector_snapshot_lexical_failure",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    reason=reason,
                    raw_count=raw_count,
                    collection_count=collection_count,
                    detail=str(exc),
                )
                lexical_fallback = []

            if lexical_fallback:
                log_event(
                    "vector_filter_snapshot_fallback_used",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    reason=reason,
                    raw_count=raw_count,
                    count=len(lexical_fallback),
                    collection_count=collection_count,
                    strategy="lexical-snapshot",
                    lexical_count=len(lexical_fallback),
                    safe_default_count=0,
                    detail=detail,
                    filter_payload=filter_payload,
                    filter_keys=filter_keys,
                    filter_types=filter_types,
                )
                return [(document, None) for document in lexical_fallback][:config.TOP_K_RESULTS]

            safe_default_fallback = safe_default_documents(user_role, scope, document_id, user_id)
            if safe_default_fallback:
                log_event(
                    "vector_filter_snapshot_fallback_used",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    reason=reason,
                    raw_count=raw_count,
                    count=len(safe_default_fallback),
                    collection_count=collection_count,
                    strategy="safe-default-snapshot",
                    lexical_count=0,
                    safe_default_count=len(safe_default_fallback),
                    detail=detail,
                    filter_payload=filter_payload,
                    filter_keys=filter_keys,
                    filter_types=filter_types,
                )
                return [(document, None) for document in safe_default_fallback][:config.TOP_K_RESULTS]

        return []

    filter_retry_used = False
    filter_failed = False
    if requested_filter_payload and config.VECTOR_FILTERS_BROKEN:
        log_event(
            "FILTER_STATUS",
            status="failed",
            requested_k=config.TOP_K_CANDIDATES,
            detail="filters-marked-broken",
            filter_payload=requested_filter_payload,
            filter_keys=filter_keys,
            filter_types=filter_types,
        )
        filter_payload = None
        filter_failed = True
    else:
        filter_payload = requested_filter_payload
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
            document_id=document_id,
            user_id=user_id,
            count=0,
            collection_count=collection_count,
            timeout_seconds=config.VECTOR_SEARCH_TIMEOUT_SECONDS,
            detail="timeout",
        )
        return retry_without_filters("vector-timeout", detail="primary_timeout")
    except Exception as exc:
        filter_failed = True
        if filter_payload:
            event_name = "vector_filter_lookup_error" if is_vector_id_lookup_error(exc) else "vector_filter_query_error"
            if event_name == "vector_filter_lookup_error":
                config.VECTOR_FILTERS_BROKEN = True

            log_event(
                event_name,
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                collection_count=collection_count,
                detail=str(exc),
                filter_payload=filter_payload,
                filter_keys=filter_keys,
                filter_types=filter_types,
                available_metadata_keys=resolved_metadata_keys(),
                available_metadata_types=resolved_metadata_types(),
            )
            if isinstance(exc, FilteredVectorQueryError):
                return retry_without_filters("filtered-query-error", detail=str(exc))
            return retry_without_filters("filtered-query-error", detail=str(exc))

        log_event(
            "VECTOR_RESULTS_COUNT",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            count=0,
            collection_count=collection_count,
            detail=str(exc),
        )
        return retry_without_filters("vector-query-error", detail=str(exc))

    raw_count = len(raw_candidates)
    if filter_payload and raw_count == 0:
        try:
            raw_candidates = _run_with_timeout(
                "vector_search_unfiltered_retry",
                config.VECTOR_SEARCH_TIMEOUT_SECONDS,
                query_vector_store,
                vector_db,
                question,
                k=config.TOP_K_CANDIDATES,
                filter_payload=None,
            )
            raw_count = len(raw_candidates)
            filter_retry_used = True
            log_event(
                "FILTER_STATUS",
                status="retry_unfiltered",
                requested_k=config.TOP_K_CANDIDATES,
                filter_payload=filter_payload,
                scope=scope,
                document_id=document_id,
                user_id=user_id,
            )
        except Exception as exc:
            log_event(
                "FILTER_STATUS",
                status="retry_unfiltered_failed",
                requested_k=config.TOP_K_CANDIDATES,
                filter_payload=filter_payload,
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                detail=str(exc),
            )
            filter_failed = True

    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="vector_search",
        input_count=1,
        output_count=raw_count,
        removed_reason="vector_query",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        drop_point=bool(int(1) > 0 and int(raw_count) == 0),
    )
    log_pipeline_trace(
        stage="vector_search",
        input_count=1,
        output_count=raw_count,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        candidates=candidate_debug_payload(raw_candidates),
    )
    try:
        filtered_candidates = filter_vector_results(raw_candidates, user_role, scope, document_id, user_id)
    except Exception as exc:
        log_event(
            "vector_filter_runtime_failure",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail=str(exc),
        )
        filter_failed = True
        filtered_candidates = list(raw_candidates)
    else:
        if filter_failed or filter_retry_used:
            filter_retry_used = True
        if raw_count > 0 and not filtered_candidates and not str(document_id or "").strip():
            filtered_candidates = list(raw_candidates)
            filter_retry_used = True

    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="filtering",
        input_count=raw_count,
        output_count=len(filtered_candidates),
        removed_reason="scope_filter_bypassed" if (filter_failed or filter_retry_used) else "scope_filter",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        drop_point=bool(int(raw_count) > 0 and int(len(filtered_candidates)) == 0),
    )
    log_pipeline_trace(
        stage="filtering",
        input_count=raw_count,
        output_count=len(filtered_candidates),
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        candidates=candidate_debug_payload(filtered_candidates),
    )
    if raw_count > 0 and not filtered_candidates and not str(document_id or "").strip():
        log_event(
            "DATA_LOSS_GUARD",
            stage="filtering",
            input_count=raw_count,
            output_count=0,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail="vector_filter_empty",
        )
        filtered_candidates = list(raw_candidates)
    if raw_count > 0 and not filtered_candidates:
        return retry_without_filters("filtered-scope-empty", raw_count=raw_count)
    ranked_candidates = rank_candidate_matches(question, filtered_candidates, strict_scope=(scope == "my-document"))

    if raw_count > 0 and not ranked_candidates:
        log_event(
            "vector_filter_mismatch",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            collection_count=collection_count,
            raw_count=raw_count,
            filter_payload=filter_payload,
            filter_keys=filter_keys,
            filter_types=filter_types,
            available_metadata_keys=resolved_metadata_keys(),
            available_metadata_types=resolved_metadata_types(),
            raw_candidates=candidate_debug_payload(raw_candidates),
        )

    if raw_count > 0 and not ranked_candidates:
        log_event(
            "VECTOR_RANKING_FALLBACK",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            raw_count=raw_count,
            reason="ranking_removed_all_candidates",
        )
        ranked_candidates = dedupe_vector_candidates(filtered_candidates or raw_candidates)

    if filter_payload and collection_count > 0 and not ranked_candidates:
        log_event(
            "FILTER_STATUS",
            status="failed",
            requested_k=config.TOP_K_CANDIDATES,
            detail="filtered-empty" if raw_count == 0 else "filtered-mismatch",
            filter_payload=filter_payload,
            filter_keys=filter_keys,
            filter_types=filter_types,
        )
        return retry_without_filters("filtered-empty" if raw_count == 0 else "filtered-mismatch", raw_count=raw_count)

    log_pipeline_trace(
        stage="ranking",
        input_count=len(filtered_candidates),
        output_count=len(ranked_candidates),
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        candidates=candidate_debug_payload(ranked_candidates),
    )

    if raw_count > 0 and not ranked_candidates:
        log_event(
            "DATA_LOSS_GUARD",
            stage="ranking",
            input_count=raw_count,
            output_count=0,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail="vector_ranking_empty",
        )
        ranked_candidates = dedupe_vector_candidates(filtered_candidates or raw_candidates) or list(filtered_candidates or raw_candidates)
    if raw_count > 0 and not ranked_candidates:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")

    return ranked_candidates[:config.TOP_K_RESULTS]
