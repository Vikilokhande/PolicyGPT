from fastapi import HTTPException

from backend.config import config
from .filters import tier_filter_payload, tier_matches_chunk
from .logging_utils import log_event, log_pipeline_trace
from .ranking import (
    best_entry_similarity,
    build_candidate_entry,
    candidate_debug_payload,
    candidate_similarity_payload,
    filter_relevant_entries,
    scored_candidate_entries,
    select_ranked_candidates,
)
from .query_processing import build_query_profile
from .retrieval_base import query_vector_store, snapshot_tier_candidates
from .vector_store import (
    _run_with_timeout,
    extract_filter_keys,
    extract_filter_types,
    get_retrieval_vector_db,
    is_vector_id_lookup_error,
)


def _tolerant_access_filter():
    return {
        "$or": [
            {"access": "employee"},
            {"access": "all"},
            {"access": {"$exists": False}},
        ]
    }


def _relax_filter_payload(filter_payload):
    if not isinstance(filter_payload, dict):
        return filter_payload

    if set(filter_payload.keys()) == {"access"}:
        return _tolerant_access_filter()

    relaxed_payload = {}
    for key, value in filter_payload.items():
        if key == "access":
            relaxed_payload[key] = _tolerant_access_filter()
            continue
        if key in {"$and", "$or"} and isinstance(value, list):
            relaxed_children = [_relax_filter_payload(item) for item in value]
            relaxed_payload[key] = relaxed_children
            continue
        relaxed_payload[key] = value

    if "access" not in relaxed_payload:
        return relaxed_payload

    sibling_filters = [
        value if key == "access" else {key: value}
        for key, value in relaxed_payload.items()
        if key != "access"
    ]
    sibling_filters.append(relaxed_payload["access"])
    return {"$and": sibling_filters}


def log_tier_vector_count(event: str, *, question: str, scope: str, document_id: str, user_id: str, entries, tier: str, retrieval_mode: str, detail: str = ""):
    log_event(
        event,
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        count=len(entries),
        best_similarity=round(best_entry_similarity(entries), 4),
        retrieval_mode=retrieval_mode,
        detail=detail,
        scores=candidate_similarity_payload(entries),
    )


def tier_vector_event_name(tier: str) -> str:
    if tier == "user":
        return "USER_VECTOR_COUNT"
    if tier == "company":
        return "COMPANY_VECTOR_COUNT"
    if tier == "collection":
        return "COLLECTION_VECTOR_COUNT"
    return "DOCUMENT_VECTOR_COUNT"


def _guard_nonempty(
    stage_name: str,
    *,
    input_candidates,
    output_candidates,
    question: str,
    scope: str,
    document_id: str,
    user_id: str,
    tier: str,
    detail: str = "",
):
    if input_candidates and not output_candidates:
        log_event(
            "DATA_LOSS_GUARD",
            stage=stage_name,
            input_count=len(list(input_candidates)),
            output_count=0,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tier=tier,
            detail=detail,
        )
        output_candidates = list(input_candidates)
    if input_candidates and not output_candidates:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")
    return output_candidates


def vector_tier_candidates(
    question: str,
    tier: str,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    strict_scope = False
    filter_payload = _relax_filter_payload(tier_filter_payload(tier, user_role, user_id, document_id))
    retrieval_mode = "vector-filtered"
    filter_retry_used = False
    filter_failed = False
    query_filter = filter_payload

    log_event("PIPELINE_CHECKPOINT", step="before_vector_db", tier=tier)
    try:
        vector_db = get_retrieval_vector_db()
    except Exception as exc:
        log_event("CRITICAL_ERROR", detail=str(exc))
        raise
    if vector_db is None or getattr(vector_db, "_collection", None) is None:
        log_event(
            "CRITICAL_ERROR",
            step="vector_db_uninitialized",
            tier=tier,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        )
        raise RuntimeError("Vector DB is not initialized")

    query_filter = filter_payload
    if config.VECTOR_FILTERS_BROKEN and filter_payload:
        log_event(
            "FILTER_STATUS",
            status="failed",
            requested_k=config.TOP_K_CANDIDATES,
            detail="filters-marked-broken",
            filter_payload=filter_payload,
            filter_keys=extract_filter_keys(filter_payload),
            filter_types=extract_filter_types(filter_payload),
        )
        query_filter = None
        filter_failed = True

    log_event(
        "TIER_FILTER_APPLIED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        strict_scope=strict_scope,
        filter_payload=query_filter,
        filter_keys=extract_filter_keys(query_filter),
        filter_types=extract_filter_types(query_filter),
    )

    try:
        raw_candidates = _run_with_timeout(
            f"{tier}_vector_search",
            config.VECTOR_SEARCH_TIMEOUT_SECONDS,
            query_vector_store,
            vector_db,
            question,
            k=config.TOP_K_CANDIDATES,
            filter_payload=query_filter,
        )
    except TimeoutError:
        raw_candidates = []
        retrieval_mode = "vector-timeout"
        filter_failed = True
        retry_timeout = max(config.VECTOR_SEARCH_TIMEOUT_SECONDS * 2, config.VECTOR_SEARCH_TIMEOUT_SECONDS + 1.0)
        try:
            raw_candidates = _run_with_timeout(
                f"{tier}_vector_search_timeout_retry",
                retry_timeout,
                query_vector_store,
                vector_db,
                question,
                k=config.TOP_K_CANDIDATES,
                filter_payload=None,
            )
            retrieval_mode = "vector-timeout-retry"
            filter_retry_used = True
        except Exception as exc:
            log_event(
                "FILTER_STATUS",
                status="timeout_retry_failed",
                requested_k=config.TOP_K_CANDIDATES,
                filter_payload=query_filter,
                tier=tier,
                detail=str(exc),
            )
    except Exception as exc:
        if filter_payload and tier in {"company", "document"} and is_vector_id_lookup_error(exc):
            config.VECTOR_FILTERS_BROKEN = True
        raw_candidates = []
        retrieval_mode = "vector-error"
        filter_failed = True
        log_event(
            "tier_vector_query_error",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tier=tier,
            filter_payload=filter_payload,
            detail=str(exc),
        )

    if filter_payload and not raw_candidates:
        log_event(
            "OVER_FILTERING_DETECTED",
            stage="filtered_vector_search",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tier=tier,
            filter_payload=filter_payload,
        )
        try:
            raw_candidates = _run_with_timeout(
                f"{tier}_vector_search_unfiltered",
                config.VECTOR_SEARCH_TIMEOUT_SECONDS,
                query_vector_store,
                vector_db,
                question,
                k=config.TOP_K_CANDIDATES,
                filter_payload=None,
            )
            retrieval_mode = "vector-unfiltered-retry"
            filter_retry_used = True
            log_event(
                "FILTER_STATUS",
                status="retry_unfiltered",
                requested_k=config.TOP_K_CANDIDATES,
                filter_payload=filter_payload,
                tier=tier,
            )
        except Exception as exc:
            log_event(
                "FILTER_STATUS",
                status="retry_unfiltered_failed",
                requested_k=config.TOP_K_CANDIDATES,
                filter_payload=filter_payload,
                tier=tier,
                detail=str(exc),
            )
            filter_failed = True

    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="vector_search",
        input_count=1,
        output_count=len(raw_candidates),
        removed_reason="vector_query",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        retrieval_mode=retrieval_mode,
        drop_point=bool(int(1) > 0 and int(len(raw_candidates)) == 0),
    )
    if not raw_candidates:
        log_event(
            "OVER_FILTERING_DETECTED",
            stage="filtered_vector_search",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tier=tier,
            retrieval_mode=retrieval_mode,
        )
    log_pipeline_trace(
        stage="vector_search",
        input_count=1,
        output_count=len(raw_candidates),
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        candidates=candidate_debug_payload(raw_candidates),
    )

    try:
        # STEP 2 FIX: if filter was marked broken/failed, skip local filtering entirely
        # to prevent double-filtering already-unfiltered results
        if filter_failed:
            log_event(
                "FILTER_STATUS",
                status="local_filter_skipped",
                reason="filter_failed_or_broken",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                tier=tier,
                raw_candidate_count=len(raw_candidates),
            )
            filtered_candidates = list(raw_candidates)
            retrieval_mode = f"{retrieval_mode}-local-filter-skipped"
        else:
            filtered_candidates = [
                (document, score)
                for document, score in raw_candidates
                if tier_matches_chunk(document, tier, user_role, scope, document_id, user_id)
            ]
            # STEP 5 FIX: prevent empty overdrop — recover original candidates if all were dropped
            if not filtered_candidates and raw_candidates:
                log_event(
                    "FILTER_OVERDROP_RECOVERY",
                    stage="local_tier_filter",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    tier=tier,
                    raw_candidate_count=len(raw_candidates),
                    detail="all_candidates_dropped_recovering_originals",
                )
                filtered_candidates = list(raw_candidates)
                retrieval_mode = f"{retrieval_mode}-overdrop-recovered"
    except Exception as exc:
        log_event(
            "tier_filter_runtime_failure",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tier=tier,
            detail=str(exc),
        )
        filtered_candidates = list(raw_candidates)
        retrieval_mode = f"{retrieval_mode}-filter-bypassed"
    else:
        if filter_failed or filter_retry_used:
            retrieval_mode = f"{retrieval_mode}-filter-local"
        if raw_candidates and not filtered_candidates:
            retrieval_mode = f"{retrieval_mode}-filter-empty"

    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="filtering",
        input_count=len(raw_candidates),
        output_count=len(filtered_candidates),
        removed_reason="tier_filter",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        retrieval_mode=retrieval_mode,
        drop_point=bool(int(len(raw_candidates)) > 0 and int(len(filtered_candidates)) == 0),
    )
    if raw_candidates and not filtered_candidates:
        log_event(
            "DROP_POINT_DETECTED",
            stage="filtering",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tier=tier,
            retrieval_mode=retrieval_mode,
        )
    log_pipeline_trace(
        stage="filtering",
        input_count=len(raw_candidates),
        output_count=len(filtered_candidates),
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        candidates=candidate_debug_payload(filtered_candidates),
    )
    ranked_entries = scored_candidate_entries(question, filtered_candidates, strict_scope=strict_scope)

    if not ranked_entries and filtered_candidates:
        profile = build_query_profile(question)
        fallback_entries = []
        for document, raw_score in filtered_candidates:
            entry = build_candidate_entry(profile, document, raw_score)
            if entry is not None:
                fallback_entries.append(entry)
        fallback_entries = filter_relevant_entries(fallback_entries)
        ranked_entries = select_ranked_candidates(fallback_entries, profile=profile)
        if ranked_entries:
            retrieval_mode = f"{retrieval_mode}-ranking-fallback"

    if not ranked_entries:
        snapshot_documents = snapshot_tier_candidates(question, tier, user_role, scope, document_id, user_id)
        ranked_entries = scored_candidate_entries(
            question,
            [(document, None) for document in snapshot_documents],
            strict_scope=strict_scope,
        )
        if ranked_entries:
            retrieval_mode = "snapshot-fallback"

    if filtered_candidates and not ranked_entries:
        profile = build_query_profile(question)
        fallback_entries = []
        for document, raw_score in filtered_candidates:
            entry = build_candidate_entry(profile, document, raw_score)
            if entry is not None:
                fallback_entries.append(entry)
        fallback_entries = filter_relevant_entries(fallback_entries)
        ranked_entries = select_ranked_candidates(fallback_entries, profile=profile)
    if filtered_candidates and not ranked_entries:
        profile = build_query_profile(question)
        safety_entries = []
        for document, raw_score in filtered_candidates:
            entry = build_candidate_entry(profile, document, raw_score)
            if entry is not None:
                safety_entries.append(entry)
        if safety_entries:
            ranked_entries = select_ranked_candidates(safety_entries, profile=profile)
            if ranked_entries:
                retrieval_mode = f"{retrieval_mode}-safety-fallback"
    if filtered_candidates and not ranked_entries:
        log_event(
            "RETRIEVAL_PIPELINE_STAGE",
            stage_name="ranking_empty",
            input_count=len(filtered_candidates),
            output_count=0,
            removed_reason="hard_relevance_filter",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tier=tier,
            retrieval_mode=retrieval_mode,
            drop_point=True,
        )
        log_event(
            "DROP_POINT_DETECTED",
            stage="ranking_empty",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            tier=tier,
            retrieval_mode=retrieval_mode,
        )
        return list(filtered_candidates)[:3]

    log_tier_vector_count(
        tier_vector_event_name(tier),
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        entries=ranked_entries,
        tier=tier,
        retrieval_mode=retrieval_mode,
    )

    return [(entry["document"], entry["raw_score"]) for entry in ranked_entries]
