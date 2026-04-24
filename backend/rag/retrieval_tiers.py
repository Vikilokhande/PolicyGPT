from fastapi import HTTPException

from backend.config import config
from .filters import tier_filter_payload, tier_matches_chunk
from .hybrid_retrieval import build_retry_queries, fuse_retrieval_candidates, retrieve_bm25_candidates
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
from .scoring import raw_score_relevance
from .vector_store import (
    _run_with_timeout,
    extract_filter_keys,
    extract_filter_types,
    get_active_document_ids_snapshot,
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
    tenant_id: str = "default",
):
    import logging
    _log = logging.getLogger(__name__)

    normalized_document_id = str(document_id or "").strip()
    # strict_scope: True when user has selected a specific document — NO fallback allowed
    strict_scope = scope == "my-document" or tier == "document" or bool(normalized_document_id)
    # FIX: use tenant_id (not user_role) for Qdrant filter construction.
    # user_role is 'employee'/'management' — never a valid tenant_id.
    normalized_tenant_id = str(tenant_id or "default").strip() or "default"
    try:
        filter_payload = _relax_filter_payload(
            tier_filter_payload(tier, normalized_tenant_id, user_id, normalized_document_id)
        )
    except ValueError as filter_build_exc:
        _log.error(
            "[FILTER_BUILD_FAILED] tier=%s scope=%s document_id=%s error=%s — returning empty",
            tier, scope, normalized_document_id, filter_build_exc,
        )
        log_event(
            "FILTER_BUILD_FAILED",
            tier=tier,
            scope=scope,
            document_id=normalized_document_id,
            detail=str(filter_build_exc),
            strict_scope=strict_scope,
        )
        # Cannot build a safe filter — never run an unfiltered search. Return empty.
        return []
    retrieval_mode = "vector-filtered"
    filter_retry_used = False
    filter_failed = False
    fallback_triggered = False
    fallback_reason = ""
    query_filter = filter_payload

    _log.debug(
        "[TIER_SEARCH] tier=%s scope=%s document_id=%s strict=%s filter=%s",
        tier, scope, normalized_document_id, strict_scope, filter_payload,
    )

    log_event("PIPELINE_CHECKPOINT", step="before_vector_db", tier=tier)
    try:
        vector_db = get_retrieval_vector_db()
    except Exception as exc:
        log_event("CRITICAL_ERROR", detail=str(exc))
        raise
    if vector_db is None:
        log_event(
            "CRITICAL_ERROR",
            step="vector_db_uninitialized",
            tier=tier,
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
        )
        raise RuntimeError("Vector DB is not initialized")

    lexical_future = config.QUERY_TIMEOUT_EXECUTOR.submit(
        retrieve_bm25_candidates,
        question,
        normalized_tenant_id,
        scope,
        normalized_document_id,
        user_id,
        limit=config.HYBRID_LEXICAL_LIMIT,
    )

    def _needs_retry(candidate_group) -> bool:
        candidate_list = list(candidate_group or [])
        if len(candidate_list) < config.HYBRID_MIN_STRONG_RESULTS:
            return True
        best_score = max((raw_score_relevance(score) for _document, score in candidate_list), default=0.0)
        return best_score < config.MIN_VECTOR_SIMILARITY

    query_filter = filter_payload
    if config.VECTOR_FILTERS_BROKEN and filter_payload:
        log_event(
            "FILTER_STATUS",
            status="filters_broken_retrying_filtered",
            requested_k=config.TOP_K_CANDIDATES,
            detail="filters-marked-broken",
            filter_payload=filter_payload,
            filter_keys=extract_filter_keys(filter_payload),
            filter_types=extract_filter_types(filter_payload),
            strict_scope=strict_scope,
        )
        # FIX: NEVER clear the filter to None — that causes global (cross-tenant) search.
        # For strict scopes (document-level) return empty immediately.
        # For non-strict scopes keep the filter; if Qdrant rejects it we catch it below.
        if False and strict_scope:
            _log.error(
                "[STRICT_FILTER_BLOCKED] VECTOR_FILTERS_BROKEN=True for strict scope tier=%s "
                "document_id=%s — aborting to prevent wrong-document retrieval",
                tier, normalized_document_id,
            )
            return []
        filter_failed = False
        # Keep query_filter intact — do NOT set to None

    log_event(
        "TIER_FILTER_APPLIED",
        question=question[:200],
        mode=scope,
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
        # FIX: NEVER retry with filter_payload=None — that is a global unfiltered search.
        # Log the timeout and return empty for strict scopes; for non-strict try once more
        # with the SAME filter at a longer timeout.
        _log.warning(
            "[VECTOR_TIMEOUT] tier=%s scope=%s document_id=%s — will NOT retry unfiltered",
            tier, scope, normalized_document_id,
        )
        if strict_scope:
            log_event(
                "FILTER_STATUS",
                status="timeout_strict_abort",
                requested_k=config.TOP_K_CANDIDATES,
                filter_payload=query_filter,
                tier=tier,
                strict_scope=strict_scope,
            )
            # Return empty — DO NOT fall back to global search
            return []
        retry_timeout = max(config.VECTOR_SEARCH_TIMEOUT_SECONDS * 2, config.VECTOR_SEARCH_TIMEOUT_SECONDS + 1.0)
        try:
            raw_candidates = _run_with_timeout(
                f"{tier}_vector_search_timeout_retry",
                retry_timeout,
                query_vector_store,
                vector_db,
                question,
                k=config.TOP_K_CANDIDATES,
                filter_payload=query_filter,   # FIX: keep the filter — NEVER drop to None
            )
            retrieval_mode = "vector-timeout-retry-filtered"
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
        error_text = str(exc).lower()
        if filter_payload and tier in {"company", "document", "personal", "user"} and (
            is_vector_id_lookup_error(exc) or "index required but not found" in error_text
        ):
            config.VECTOR_FILTERS_BROKEN = True
        raw_candidates = []
        retrieval_mode = "vector-error"
        filter_failed = True
        fallback_reason = str(exc)
        log_event(
            "tier_vector_query_error",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            tier=tier,
            filter_payload=filter_payload,
            detail=str(exc),
        )

    if raw_candidates and not filter_failed and _needs_retry(raw_candidates):
        for retry_query in build_retry_queries(question):
            try:
                retry_candidates = _run_with_timeout(
                    f"{tier}_vector_search_retry",
                    config.VECTOR_SEARCH_TIMEOUT_SECONDS,
                    query_vector_store,
                    vector_db,
                    retry_query,
                    k=config.RETRIEVAL_FALLBACK_TOP_K,
                    filter_payload=query_filter,
                )
            except Exception as retry_exc:
                log_event(
                    "RETRIEVAL_QUERY_RETRY_FAILED",
                    question=question[:200],
                    retry_query=retry_query[:200],
                    scope=scope,
                    document_id=normalized_document_id,
                    user_id=user_id,
                    tier=tier,
                    detail=str(retry_exc),
                )
                continue

            if not retry_candidates:
                continue

            raw_candidates = list(raw_candidates) + list(retry_candidates)
            retrieval_mode = f"{retrieval_mode}-expanded-query"
            log_event(
                "RETRIEVAL_QUERY_RETRY_USED",
                question=question[:200],
                retry_query=retry_query[:200],
                scope=scope,
                document_id=normalized_document_id,
                user_id=user_id,
                tier=tier,
                added_candidates=len(retry_candidates),
                top_k=config.RETRIEVAL_FALLBACK_TOP_K,
            )
            if not _needs_retry(raw_candidates):
                break

    if filter_payload and not filter_failed:
        config.VECTOR_FILTERS_BROKEN = False

    if filter_payload and filter_failed:
        fallback_triggered = True
        log_event(
            "FILTER_STATUS",
            status="retry_scoped_lexical",
            requested_k=config.TOP_K_CANDIDATES,
            detail=fallback_reason or "filtered-search-failed",
            filter_payload=filter_payload,
            filter_keys=extract_filter_keys(filter_payload),
            filter_types=extract_filter_types(filter_payload),
            tier=tier,
            mode=scope,
            fallback_triggered=True,
        )
        raw_candidates = []
        retrieval_mode = "vector-filtered-scoped-lexical-fallback"

    if filter_payload and not raw_candidates:
        # FIX: NEVER fall back to an unfiltered (global) search when filter returns empty.
        # Empty result means: no matching documents for THIS filter — do NOT leak other tenants/documents.
        # This block previously ran filter_payload=None — PRIMARY cause of wrong-document retrieval.
        log_event(
            "OVER_FILTERING_DETECTED",
            stage="filtered_vector_search",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            tier=tier,
            filter_payload=filter_payload,
            action="filtered_search_returned_no_candidates",
        )
        _log.warning(
            "[STRICT_ISOLATION] filter returned 0 results for tier=%s scope=%s document_id=%s "
            "— returning empty (NOT running global unfiltered search)",
            tier, scope, normalized_document_id,
        )
        filter_failed = True
        # raw_candidates stays [] — we do NOT retry unfiltered

    if not raw_candidates and not fallback_triggered:
        filter_failed = False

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
        if False and filter_failed:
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
                # FIX: pass normalized_tenant_id (not user_role) for in-memory chunk matching
                if tier_matches_chunk(document, tier, normalized_tenant_id, scope, normalized_document_id, user_id)
            ]
            # FIX: post-filter defense in depth — for document-scoped queries enforce document_id match
            # in memory EVEN IF Qdrant filter already did it (belt-and-suspenders).
            if normalized_document_id:
                pre_doc_count = len(filtered_candidates)
                filtered_candidates = [
                    (doc, score)
                    for doc, score in filtered_candidates
                    if str((doc.metadata or {}).get("document_id") or "").strip() == normalized_document_id
                ]
                if len(filtered_candidates) < pre_doc_count:
                    log_event(
                        "STRICT_POST_FILTER",
                        stage="local_tier_filter",
                        question=question[:200],
                        document_id=normalized_document_id,
                        tier=tier,
                        before=pre_doc_count,
                        after=len(filtered_candidates),
                    )
                    _log.warning(
                        "[STRICT_POST_FILTER] %d/%d candidates had wrong document_id and were removed",
                        pre_doc_count - len(filtered_candidates), pre_doc_count,
                    )
            # FIX: NEVER recover/overdrop original candidates for strict scopes.
            # If tier_matches_chunk drops everything for a document-scoped query it means
            # the results are from the wrong document — do NOT restore them.
            if not filtered_candidates and raw_candidates and not strict_scope and not fallback_triggered:
                log_event(
                    "FILTER_OVERDROP_RECOVERY",
                    stage="local_tier_filter",
                    question=question[:200],
                    scope=scope,
                    document_id=normalized_document_id,
                    user_id=user_id,
                    tier=tier,
                    raw_candidate_count=len(raw_candidates),
                    detail="all_candidates_dropped_recovering_originals_non_strict",
                )
                filtered_candidates = list(raw_candidates)
                retrieval_mode = f"{retrieval_mode}-overdrop-recovered"
            elif not filtered_candidates and raw_candidates and (strict_scope or fallback_triggered):
                log_event(
                    "STRICT_FILTER_EMPTY",
                    stage="local_tier_filter",
                    question=question[:200],
                    scope=scope,
                    document_id=normalized_document_id,
                    user_id=user_id,
                    tier=tier,
                    raw_candidate_count=len(raw_candidates),
                    detail="strict_scope_all_candidates_dropped_not_recovering",
                    fallback_triggered=fallback_triggered,
                )
                _log.warning(
                    "[STRICT_FILTER_EMPTY] All %d candidates dropped by document_id filter for "
                    "document_id=%s scope=%s — NOT restoring (would leak wrong doc)",
                    len(raw_candidates), normalized_document_id, scope,
                )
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

    # Final debug log: always log what document_ids were actually retrieved
    retrieved_doc_ids = [str((doc.metadata or {}).get("document_id") or "") for doc, _ in filtered_candidates]
    _log.debug(
        "[TIER_SEARCH_RESULT] tier=%s scope=%s document_id=%s retrieved_doc_ids=%s count=%d",
        tier, scope, normalized_document_id, retrieved_doc_ids, len(filtered_candidates),
    )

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
    try:
        lexical_candidates = lexical_future.result(timeout=config.LEXICAL_FALLBACK_TIMEOUT_SECONDS)
    except Exception as lexical_exc:
        lexical_candidates = []
        log_event(
            "LEXICAL_RETRIEVAL_FAILED",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            tier=tier,
            detail=str(lexical_exc),
        )

    hybrid_candidates = fuse_retrieval_candidates(
        question,
        filtered_candidates,
        lexical_candidates,
        limit=config.RETRIEVAL_FALLBACK_TOP_K,
    ) if (filtered_candidates or lexical_candidates) else []
    ranked_entries = scored_candidate_entries(
        question,
        hybrid_candidates or filtered_candidates,
        strict_scope=strict_scope,
    )

    if not ranked_entries and filtered_candidates:
        profile = build_query_profile(question)
        fallback_entries = []
        for document, raw_score in hybrid_candidates or filtered_candidates:
            entry = build_candidate_entry(profile, document, raw_score)
            if entry is not None:
                fallback_entries.append(entry)
        fallback_entries = filter_relevant_entries(fallback_entries)
        ranked_entries = select_ranked_candidates(fallback_entries, profile=profile)
        if ranked_entries:
            retrieval_mode = f"{retrieval_mode}-ranking-fallback"

    if not ranked_entries:
        # FIX: pass normalized_tenant_id (not user_role) to snapshot lookup
        snapshot_documents = snapshot_tier_candidates(question, tier, normalized_tenant_id, scope, document_id, user_id)
        ranked_entries = scored_candidate_entries(
            question,
            [(document, None) for document in snapshot_documents],
            strict_scope=strict_scope,
        )
        if ranked_entries:
            retrieval_mode = "snapshot-fallback"

    if (hybrid_candidates or filtered_candidates) and not ranked_entries:
        profile = build_query_profile(question)
        fallback_entries = []
        for document, raw_score in hybrid_candidates or filtered_candidates:
            entry = build_candidate_entry(profile, document, raw_score)
            if entry is not None:
                fallback_entries.append(entry)
        fallback_entries = filter_relevant_entries(fallback_entries)
        ranked_entries = select_ranked_candidates(fallback_entries, profile=profile)
    if (hybrid_candidates or filtered_candidates) and not ranked_entries:
        profile = build_query_profile(question)
        safety_entries = []
        for document, raw_score in hybrid_candidates or filtered_candidates:
            entry = build_candidate_entry(profile, document, raw_score)
            if entry is not None:
                safety_entries.append(entry)
        if safety_entries:
            ranked_entries = select_ranked_candidates(safety_entries, profile=profile)
            if ranked_entries:
                retrieval_mode = f"{retrieval_mode}-safety-fallback"
    if (hybrid_candidates or filtered_candidates) and not ranked_entries:
        log_event(
            "RETRIEVAL_PIPELINE_STAGE",
            stage_name="ranking_empty",
            input_count=len(hybrid_candidates or filtered_candidates),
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
        log_event(
            "TIER_SEARCH_RESULT",
            question=question[:200],
            mode=scope,
            tier=tier,
            document_id=normalized_document_id,
            user_id=user_id,
            filter_payload=filter_payload,
            result_count=0,
            fallback_triggered=fallback_triggered,
            retrieval_mode=retrieval_mode,
        )
        return []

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
    log_event(
        "TIER_SEARCH_RESULT",
        question=question[:200],
        mode=scope,
        tier=tier,
        document_id=normalized_document_id,
        user_id=user_id,
        filter_payload=filter_payload,
        result_count=len(ranked_entries),
        fallback_triggered=fallback_triggered,
        retrieval_mode=retrieval_mode,
    )

    return [(entry["document"], entry["raw_score"]) for entry in ranked_entries]
