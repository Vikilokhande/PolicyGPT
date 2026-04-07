from fastapi import HTTPException

from . import config
from .filters import all_documents_filter, policy_filter, tier_filter_payload, tier_matches_chunk
from .logging_utils import log_event
from .normalization import candidate_sort_key
from .query_processing import build_query_profile
from .ranking import (
    best_entry_similarity,
    build_candidate_entry,
    candidate_debug_payload,
    candidate_similarity_payload,
    dedupe_vector_candidates,
    has_direct_relevance_evidence,
    rank_candidate_matches,
    scored_candidate_entries,
    select_ranked_candidates,
)
from .scoring import document_group_key, quick_keyword_score
from .vector_store import (
    _run_with_timeout,
    accessible_snapshot_documents,
    extract_filter_keys,
    extract_filter_types,
    filter_vector_results,
    get_retrieval_vector_db,
    get_vector_metadata_keys_snapshot,
    get_vector_metadata_types_snapshot,
    get_vector_documents_snapshot,
    is_vector_id_lookup_error,
    safe_default_documents,
    similarity_search_with_optional_filter,
    vector_collection_count,
)


def lexical_candidates(
    question: str,
    user_role: str,
    scope: str = "company",
    document_id: str = "",
    user_id: str = "",
):
    chunks = accessible_snapshot_documents(user_role, scope, document_id, user_id)
    profile = build_query_profile(question)

    if not chunks or not profile["query_terms"]:
        return []

    grouped_candidates = {}
    for chunk in chunks:
        quick_score = quick_keyword_score(profile, chunk)
        if quick_score <= 0:
            continue

        document_group = document_group_key(chunk)
        grouped_candidates.setdefault(document_group, []).append((chunk, quick_score))

    if not grouped_candidates:
        return []

    top_document_groups = sorted(
        grouped_candidates.items(),
        key=lambda item: (
            -max(score for _document, score in item[1]),
            item[0],
        ),
    )[:config.LEXICAL_TOP_DOCUMENTS]

    candidate_entries = []
    for _document_group, grouped_chunks in top_document_groups:
        for chunk, _quick_score in sorted(
            grouped_chunks,
            key=lambda item: (-item[1], candidate_sort_key(item[0])),
        )[:config.LEXICAL_TOP_CHUNKS_PER_DOCUMENT]:
            candidate_entries.append(
                build_candidate_entry(
                    profile,
                    chunk,
                    raw_score=None,
                )
            )

    candidate_entries = [
        entry
        for entry in candidate_entries
        if entry["combined_relevance"] > 0
    ]
    if scope == "my-document":
        candidate_entries = [
            entry
            for entry in candidate_entries
            if has_direct_relevance_evidence(entry)
        ]

    return [
        item["document"]
        for item in select_ranked_candidates(candidate_entries, profile=profile)
    ]


def unfiltered_vector_candidates(vector_db, question: str, user_role: str, scope: str, document_id: str = "", user_id: str = ""):
    raw_candidates = vector_db.similarity_search_with_score(
        question,
        k=max(config.TOP_K_CANDIDATES, config.TOP_K_RESULTS),
    )
    filtered_candidates = filter_vector_results(
        raw_candidates,
        user_role,
        scope,
        document_id,
        user_id,
    )
    return dedupe_vector_candidates(filtered_candidates)


def query_vector_store(vector_db, question: str, *, k: int, filter_payload=None):
    vector_question = build_query_profile(question)["vector_query"] or question
    return similarity_search_with_optional_filter(
        vector_db,
        vector_question,
        k=k,
        filter_payload=filter_payload,
    )


def raw_vector_candidates(question: str):
    vector_db = get_retrieval_vector_db()
    return query_vector_store(vector_db, question, k=config.TOP_K_CANDIDATES)


def snapshot_tier_candidates(
    question: str,
    tier: str,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    strict_scope = (
        scope == "my-document"
        or tier == "document"
        or (scope == "company" and bool(document_id) and tier == "company")
    )
    tier_documents = [
        chunk
        for chunk in get_vector_documents_snapshot()
        if tier_matches_chunk(chunk, tier, user_role, scope, document_id, user_id)
    ]
    return [
        document
        for document, _score in rank_candidate_matches(
            question,
            [(chunk, None) for chunk in tier_documents],
            strict_scope=strict_scope,
        )
    ]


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


def vector_tier_candidates(
    question: str,
    tier: str,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    strict_scope = (
        scope == "my-document"
        or tier == "document"
        or (scope == "company" and bool(document_id) and tier == "company")
    )
    filter_payload = tier_filter_payload(tier, user_role, user_id, document_id)
    retrieval_mode = "vector-filtered"

    try:
        vector_db = get_retrieval_vector_db()
    except HTTPException as exc:
        log_tier_vector_count(
            tier_vector_event_name(tier),
            question=question,
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            entries=[],
            tier=tier,
            retrieval_mode="vector-unavailable",
            detail=str(exc.detail),
        )
        return []

    query_filter = filter_payload
    if config.VECTOR_FILTERS_BROKEN and filter_payload:
        query_filter = None
        retrieval_mode = "vector-unfiltered"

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
    except Exception as exc:
        if filter_payload and tier in {"company", "document"} and is_vector_id_lookup_error(exc):
            config.VECTOR_FILTERS_BROKEN = True
        raw_candidates = []
        retrieval_mode = "vector-error"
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

    filtered_candidates = [
        (document, score)
        for document, score in raw_candidates
        if tier_matches_chunk(document, tier, user_role, scope, document_id, user_id)
    ]
    ranked_entries = scored_candidate_entries(
        question,
        filtered_candidates,
        strict_scope=strict_scope,
    )

    if not ranked_entries:
        snapshot_documents = snapshot_tier_candidates(
            question,
            tier,
            user_role,
            scope,
            document_id,
            user_id,
        )
        ranked_entries = scored_candidate_entries(
            question,
            [(document, None) for document in snapshot_documents],
            strict_scope=strict_scope,
        )
        if ranked_entries:
            retrieval_mode = "snapshot-fallback"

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

    return [
        (entry["document"], entry["raw_score"])
        for entry in ranked_entries
    ]


def merge_tier_matches(question: str, *candidate_groups):
    merged_candidates = []

    for candidate_group in candidate_groups:
        merged_candidates.extend(candidate_group or [])

    return rank_candidate_matches(question, merged_candidates)


def vector_candidates(question: str, user_role: str, scope: str, document_id: str = "", user_id: str = ""):
    active_filter = tier_filter_payload("document", user_role, user_id, document_id)
    company_filter = policy_filter(user_role)
    available_filter = all_documents_filter(user_role, user_id)
    filter_payload = available_filter

    if scope == "my-document":
        filter_payload = active_filter
    elif scope == "company":
        filter_payload = company_filter
    elif document_id:
        filter_payload = active_filter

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
    filter_keys = extract_filter_keys(filter_payload)
    filter_types = extract_filter_types(filter_payload)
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

            safe_default_fallback = safe_default_documents(
                user_role,
                scope,
                document_id,
                user_id,
            )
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

    if filter_payload and config.VECTOR_FILTERS_BROKEN:
        ranked_candidates = retry_without_filters("filters-marked-broken")
        return ranked_candidates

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
        )
        return []
    except Exception as exc:
        if filter_payload:
            if is_vector_id_lookup_error(exc):
                config.VECTOR_FILTERS_BROKEN = True
                event_name = "vector_filter_lookup_error"
            else:
                event_name = "vector_filter_query_error"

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
        return []

    raw_count = len(raw_candidates)
    filtered_candidates = filter_vector_results(
        raw_candidates,
        user_role,
        scope,
        document_id,
        user_id,
    )
    ranked_candidates = rank_candidate_matches(
        question,
        filtered_candidates,
        strict_scope=(scope == "my-document"),
    )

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

    if filter_payload and collection_count > 0 and not ranked_candidates:
        return retry_without_filters(
            "filtered-empty" if raw_count == 0 else "filtered-mismatch",
            raw_count=raw_count,
        )

    return ranked_candidates[:config.TOP_K_RESULTS]
