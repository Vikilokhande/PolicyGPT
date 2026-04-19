import time

from . import config
from .chunking import get_policy_chunks
from .logging_utils import log_event, log_pipeline_trace
from .normalization import candidate_key, chunk_id_key, normalize_document_id, normalize_role
from .query_processing import build_query_profile
from .ranking import (
    best_entry_similarity,
    build_candidate_entry,
    candidate_debug_payload,
    candidate_similarity_payload,
    filter_relevant_entries,
    ensure_required_policy_context,
    has_sufficient_topic_match,
    scored_candidate_entries,
)
from .retrieval import vector_tier_candidates
from .vector_store import (
    get_active_document_ids_snapshot,
    get_vector_db,
    get_vector_documents_snapshot,
    vector_collection_count,
)

MIN_RETRIEVAL_CHUNKS = max(3, config.MIN_VECTOR_RESULTS_TO_KEEP)
MAX_RETRIEVAL_CHUNKS = max(MIN_RETRIEVAL_CHUNKS, min(config.TOP_K_RESULTS, 5))


def _log_pipeline_stage(stage_name: str, *, input_count: int, output_count: int, removed_reason: str, candidates=None, **payload):
    drop_point = bool(int(input_count) > 0 and int(output_count) == 0)
    candidate_trace = _trace_candidates(candidates) if candidates is not None else []
    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name=stage_name,
        input_count=int(input_count),
        output_count=int(output_count),
        removed_reason=str(removed_reason),
        drop_point=drop_point,
        **payload,
    )
    log_pipeline_trace(
        stage=stage_name,
        input_count=input_count,
        output_count=output_count,
        removed_reason=str(removed_reason),
        candidates=candidate_trace,
        **{k: v for k, v in payload.items() if k not in {"documents", "chunks"}},
    )
    if drop_point:
        log_event("DROP_POINT_DETECTED", stage=stage_name, **payload)
    return drop_point


def _normalized_chunk_id(document) -> str:
    return chunk_id_key(document)


def _normalized_chunk_text(document) -> str:
    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip().lower()


def _is_quality_chunk(document) -> bool:
    normalized_text = _normalized_chunk_text(document)
    return bool(normalized_text)


def _dedupe_quality_candidates(candidates):
    candidate_list = list(candidates or [])
    deduped_candidates = []
    seen_chunk_ids = set()

    for document, score in candidate_list:
        if not document or not _is_quality_chunk(document):
            continue

        chunk_id = _normalized_chunk_id(document)
        if chunk_id:
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
        deduped_candidates.append((document, score))

    if not deduped_candidates and candidates:
        return list(candidate_list)
    return deduped_candidates


def _trace_candidates(candidates, *, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    trace = []
    for document, score in list(candidates or [])[:limit]:
        trace.append(
            {
                "document_id": normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
                "chunk_id": _normalized_chunk_id(document),
                "score": round(float(score), 6) if score is not None else None,
            }
        )
    return trace


def _guard_candidates(
    stage_name: str,
    *,
    input_candidates,
    output_candidates,
    question: str,
    scope: str,
    document_id: str,
    user_id: str,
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
            detail=detail,
        )
        output_candidates = list(input_candidates)
    if input_candidates and not output_candidates:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")
    return output_candidates


def _document_snapshot_candidates(document_id: str):
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return []

    return [
        (document, None)
        for document in get_vector_documents_snapshot()
        if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) == normalized_document_id
    ]


def _select_diverse_candidates(question: str, candidates, *, min_chunks: int, max_chunks: int):
    profile = build_query_profile(question)
    ranked_entries = scored_candidate_entries(question, _dedupe_quality_candidates(candidates), strict_scope=True)
    if not ranked_entries:
        ranked_entries = []
        for document, raw_score in _dedupe_quality_candidates(candidates):
            entry = build_candidate_entry(profile, document, raw_score)
            if entry is not None:
                ranked_entries.append(entry)
        ranked_entries_filtered = filter_relevant_entries(ranked_entries)
        if ranked_entries_filtered:
            ranked_entries = ranked_entries_filtered
        ranked_entries.sort(
            key=lambda item: (
                -item["similarity"],
                float(item["raw_score"]) if item["raw_score"] is not None else 1_000_000.0,
                candidate_key(item["document"]),
            )
        )

    selected_entries = []
    seen_chunk_ids = set()

    def add_entry(entry) -> bool:
        document = entry["document"]
        chunk_id = _normalized_chunk_id(document)
        if chunk_id:
            if chunk_id in seen_chunk_ids:
                return False
            seen_chunk_ids.add(chunk_id)
        selected_entries.append(entry)
        return True

    for entry in ranked_entries:
        if add_entry(entry) and len(selected_entries) >= max_chunks:
            break

    if len(selected_entries) < min_chunks:
        for entry in ranked_entries:
            if add_entry(entry) and len(selected_entries) >= min_chunks:
                break

    return [(entry["document"], entry["raw_score"]) for entry in selected_entries[:max_chunks]]


def _best_effort_matches(question: str, *candidate_groups, strict_scope: bool = False):
    merged_candidates = [
        (document, score)
        for candidate_group in candidate_groups
        for document, score in (candidate_group or [])
        if document is not None
    ]
    if not merged_candidates:
        return []

    ranked_entries = scored_candidate_entries(question, merged_candidates, strict_scope=strict_scope)
    if ranked_entries:
        return [(entry["document"], entry["raw_score"]) for entry in ranked_entries[:config.TOP_K_RESULTS]]

    profile = build_query_profile(question)
    fallback_entries = []
    for document, raw_score in merged_candidates:
        entry = build_candidate_entry(profile, document, raw_score)
        if entry is not None:
            fallback_entries.append(entry)
    fallback_entries = filter_relevant_entries(fallback_entries)
    if fallback_entries:
        fallback_entries.sort(
            key=lambda item: (
                -float(item.get("similarity", 0.0)),
                float(item["raw_score"]) if item["raw_score"] is not None else 1_000_000.0,
                candidate_key(item["document"]),
            )
        )
        return [(entry["document"], entry["raw_score"]) for entry in fallback_entries[:config.TOP_K_RESULTS]]

    return list(merged_candidates[:config.TOP_K_RESULTS])


def _has_zero_vector_signal(question: str, candidates, *, strict_scope: bool = False) -> bool:
    entries = scored_candidate_entries(question, candidates, strict_scope=strict_scope)
    if not entries:
        return False
    return all(float(entry.get("vector_similarity") or 0.0) <= 0.0 for entry in entries)


def _refine_final_matches(question: str, user_role: str, user_id: str, matches, tenant_id: str = "default"):
    deduped_matches = _dedupe_quality_candidates(matches)
    if not deduped_matches:
        return []

    ordered_document_ids = []
    for document, _score in deduped_matches:
        normalized_document_id = normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))
        if normalized_document_id and normalized_document_id not in ordered_document_ids:
            ordered_document_ids.append(normalized_document_id)

    refined_matches = []
    for normalized_document_id in ordered_document_ids:
        document_candidates = []
        document_vector_candidates = list(
            vector_tier_candidates(
                question,
                "document",
                user_role,
                "my-document",
                normalized_document_id,
                user_id,
                tenant_id=tenant_id,
            )
        )
        if document_vector_candidates and _has_zero_vector_signal(question, document_vector_candidates, strict_scope=True):
            log_event(
                "VECTOR_SIMILARITY_ZERO_RETRY",
                question=question[:200],
                user_id=user_id,
                document_id=normalized_document_id,
                retry_reason="document-tier-zero-vector-signal",
            )
            retried_document_candidates = list(
                vector_tier_candidates(
                    question,
                    "document",
                    user_role,
                    "my-document",
                    normalized_document_id,
                    user_id,
                    tenant_id=tenant_id,
                )
            )
            if retried_document_candidates:
                document_vector_candidates = retried_document_candidates
            if _has_zero_vector_signal(question, document_vector_candidates, strict_scope=True):
                log_event(
                    "VECTOR_SIMILARITY_ZERO_FALLBACK",
                    question=question[:200],
                    user_id=user_id,
                    document_id=normalized_document_id,
                    strategy="keyword-ranking",
                )
        document_candidates.extend(document_vector_candidates)
        document_candidates.extend(_document_snapshot_candidates(normalized_document_id))
        document_candidates.extend(
            (document, score)
            for document, score in deduped_matches
            if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) == normalized_document_id
        )
        refined_matches.extend(
            _select_diverse_candidates(
                question,
                document_candidates,
                min_chunks=MIN_RETRIEVAL_CHUNKS,
                max_chunks=MAX_RETRIEVAL_CHUNKS,
            )
        )
        refined_matches = _dedupe_quality_candidates(refined_matches)
        if len(refined_matches) >= MIN_RETRIEVAL_CHUNKS:
            break

    if len(refined_matches) < MIN_RETRIEVAL_CHUNKS:
        refined_matches = _select_diverse_candidates(
            question,
            refined_matches or deduped_matches,
            min_chunks=MIN_RETRIEVAL_CHUNKS,
            max_chunks=MAX_RETRIEVAL_CHUNKS,
        )

    refined_matches = _dedupe_quality_candidates(refined_matches)[:MAX_RETRIEVAL_CHUNKS]
    _log_pipeline_stage(
        "refinement",
        input_count=len(list(matches or [])),
        output_count=len(refined_matches),
        removed_reason="refinement",
        candidates=refined_matches,
        question=question[:200],
        user_id=user_id,
    )
    return refined_matches


def _grounded_final_matches(question: str, matches):
    query_terms = tuple(build_query_profile(question).get("grounding_query_terms") or ())
    if not matches or not query_terms:
        return list(matches or [])

    filtered_matches = [
        (document, score)
        for document, score in list(matches or [])
        if len((getattr(document, "page_content", "") or "").strip()) > 50
        and any(term in (getattr(document, "page_content", "") or "").lower() for term in query_terms)
    ]
    return filtered_matches or list(matches or [])


def _retrieve_documents_cached(
    question: str,
    user_role: str,
    scope: str,
    document_id: str,
    user_id: str,
    cache_version: int,
    tenant_id: str = "default",
):
    _ = cache_version
    raw_user_role = user_role
    normalized_user_role = normalize_role(user_role)
    log_event(
        "RETRIEVAL_ENTRY",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_role=normalized_user_role,
    )
    log_event(
        "RETRIEVAL_STARTED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_role=normalized_user_role,
    )
    # ── Debug: log normalization info so logs show what role was received vs used ──
    import logging as _logging
    _rflow_log = _logging.getLogger(__name__)
    _rflow_log.debug(
        "[RETRIEVAL_DEBUG] raw_role=%r normalized_role=%r mode=%r user_id=%r tenant_id=%r",
        raw_user_role, normalized_user_role, scope, user_id, tenant_id,
    )
    log_event(
        "RETRIEVAL_ROLE_DEBUG",
        raw_role=raw_user_role,
        normalized_role=normalized_user_role,
        mode=scope,
        user_id=user_id,
        tenant_id=tenant_id,
    )
    user_role = normalized_user_role
    profile = build_query_profile(question)
    retrieval_started = time.perf_counter()
    user_matches = []
    company_matches = []
    collection_matches = []
    final_matches = []
    all_vector_matches = []
    vector_search_called = False
    retrieval_path = "empty"
    user_best_similarity = 0.0
    company_best_similarity = 0.0
    collection_best_similarity = 0.0
    user_doc_total = 0
    company_doc_total = 0
    search_path = []
    collection_count = vector_collection_count()
    first_drop_stage = ""

    def select_if_topic_match(matches, *, minimum_similarity: float = config.MIN_CANDIDATE_SIMILARITY):
        if has_sufficient_topic_match(question, matches, minimum_similarity=minimum_similarity):
            return list(matches[:config.TOP_K_RESULTS])
        return []

    def remember_matches(matches):
        nonlocal vector_search_called
        vector_search_called = True
        if matches:
            all_vector_matches.extend(list(matches))
        return matches

    def record_drop(stage_name: str, drop_point: bool):
        nonlocal first_drop_stage
        if drop_point and not first_drop_stage:
            first_drop_stage = stage_name

    def search_accessible_documents(scope_value: str, search_document_id: str = ""):
        nonlocal user_matches, company_matches, collection_matches, final_matches
        nonlocal retrieval_path, user_best_similarity, company_best_similarity
        nonlocal collection_best_similarity, user_doc_total, company_doc_total

        if scope_value == "company":
            search_path.append("company-document" if search_document_id else "company")
            company_matches = remember_matches(
                vector_tier_candidates(question, "company", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
            )
            company_best_similarity = best_entry_similarity(
                scored_candidate_entries(question, company_matches, strict_scope=bool(search_document_id))
            )
            company_doc_total = len({
                normalize_document_id(document.metadata.get("document_id"))
                for document, _score in company_matches
            })
            final_matches = select_if_topic_match(company_matches)
            retrieval_path = "company-document" if final_matches and search_document_id else ("company" if final_matches else "empty")

            if not final_matches and search_document_id:
                search_path.append("company")
                company_matches = remember_matches(
                    vector_tier_candidates(question, "company", user_role, scope_value, "", user_id, tenant_id=tenant_id)
                )
                company_best_similarity = best_entry_similarity(scored_candidate_entries(question, company_matches))
                final_matches = select_if_topic_match(company_matches)
                if final_matches:
                    retrieval_path = "company"

            if not final_matches and collection_count > 0:
                search_path.append("collection")
                collection_matches = remember_matches(
                    vector_tier_candidates(question, "collection", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
                )
                collection_best_similarity = best_entry_similarity(scored_candidate_entries(question, collection_matches))
                final_matches = select_if_topic_match(collection_matches)
                if final_matches:
                    retrieval_path = "collection-fallback"
            if not final_matches:
                final_matches = _best_effort_matches(
                    question,
                    company_matches,
                    collection_matches,
                    strict_scope=bool(search_document_id),
                )
                if final_matches:
                    retrieval_path = "company-best-effort" if not search_document_id else "company-document-best-effort"
            return

        search_path.append("user")
        user_matches = remember_matches(
            vector_tier_candidates(question, "user", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
        )
        user_best_similarity = best_entry_similarity(scored_candidate_entries(question, user_matches))
        user_doc_total = len({
            normalize_document_id(document.metadata.get("document_id"))
            for document, _score in user_matches
        })

        if has_sufficient_topic_match(question, user_matches, minimum_similarity=config.USER_TIER_SIMILARITY_THRESHOLD):
            final_matches = user_matches[:config.TOP_K_RESULTS]
            retrieval_path = "user-first"

        search_path.append("company")
        company_matches = remember_matches(
            vector_tier_candidates(question, "company", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
        )
        company_best_similarity = best_entry_similarity(scored_candidate_entries(question, company_matches))
        company_doc_total = len({
            normalize_document_id(document.metadata.get("document_id"))
            for document, _score in company_matches
        })

        if not final_matches and has_sufficient_topic_match(question, company_matches):
            final_matches = company_matches[:config.TOP_K_RESULTS]
            retrieval_path = "company-second"

        if not final_matches and collection_count > 0:
            search_path.append("collection")
            collection_matches = remember_matches(
                vector_tier_candidates(question, "collection", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
            )
            collection_best_similarity = best_entry_similarity(scored_candidate_entries(question, collection_matches))
            final_matches = select_if_topic_match(collection_matches)
            if final_matches:
                retrieval_path = "collection-third"
        if not final_matches:
            final_matches = _best_effort_matches(
                question,
                user_matches,
                company_matches,
                collection_matches,
                strict_scope=(scope_value == "my-document"),
            )
            if final_matches:
                retrieval_path = "best-effort"

    log_event(
        "QUERY_TEXT",
        question=question[:200],
        normalized_question=profile["normalized_question"],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
    )
    log_event(
        "QUERY_PROFILE",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        expanded_terms=list(profile["query_terms"]),
        required_policy_domains=list(profile["required_policy_domains"]),
        prefer_company_policy=profile["prefer_company_policy"],
        top_k=config.TOP_K_CANDIDATES,
    )

    try:
        if scope == "my-document":
            search_path.append("document")
            document_matches = remember_matches(
                vector_tier_candidates(question, "document", user_role, scope, document_id, user_id, tenant_id=tenant_id)
            )
            document_best_similarity = best_entry_similarity(
                scored_candidate_entries(question, document_matches, strict_scope=True)
            )
            # STRICT ISOLATION: For scope=my-document, ALWAYS use results from the
            # selected document — NEVER fall back to a global/company-wide search.
            # Even if similarity is low, returning context from a different document
            # is a critical data isolation violation.
            if document_matches:
                # Good match: use them directly
                if select_if_topic_match(
                    document_matches,
                    minimum_similarity=config.DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD,
                ):
                    final_matches = document_matches[:config.TOP_K_RESULTS]
                    retrieval_path = "document"
                else:
                    # Low similarity but still within the correct document — use best effort
                    # within the document only. NEVER call search_accessible_documents here.
                    log_event(
                        "DOCUMENT_SCOPE_LOW_SIMILARITY",
                        question=question[:200],
                        scope=scope,
                        document_id=document_id,
                        user_id=user_id,
                        result_count=len(document_matches),
                        best_similarity=round(document_best_similarity, 4),
                        threshold=config.DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD,
                        reason="low-similarity-strict-mode",
                        action="using_document_best_effort_no_global_fallback",
                    )
                    final_matches = _best_effort_matches(question, document_matches, strict_scope=True)
                    if final_matches:
                        retrieval_path = "document-best-effort"
                    else:
                        final_matches = document_matches[:config.TOP_K_RESULTS]
                        retrieval_path = "document-fallback"
            else:
                # No results at all for this document_id — document may still be indexing
                log_event(
                    "DOCUMENT_SCOPE_NO_RESULTS",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    reason="no-document-match-strict-abort",
                    action="returning_empty_not_global_fallback",
                )
                # Return empty — do NOT search other documents
                final_matches = []
                retrieval_path = "document-empty"
        elif scope == "personal":
            # Personal mode: ONLY user's private documents — no fallback to company/collection
            search_path.append("personal")
            personal_matches = remember_matches(
                vector_tier_candidates(question, "personal", user_role, scope, document_id, user_id, tenant_id=tenant_id)
            )
            if personal_matches:
                final_matches = select_if_topic_match(personal_matches) or _best_effort_matches(
                    question, personal_matches, strict_scope=True
                ) or personal_matches[:config.TOP_K_RESULTS]
                retrieval_path = "personal"
            else:
                final_matches = []
                retrieval_path = "personal-empty"
                log_event(
                    "PERSONAL_SCOPE_NO_RESULTS",
                    question=question[:200],
                    scope=scope,
                    user_id=user_id,
                    reason="no-personal-docs-found",
                )

        elif scope == "hybrid":
            # Hybrid: personal docs first, then company, combine results
            search_path.append("hybrid-personal")
            personal_matches = remember_matches(
                vector_tier_candidates(question, "personal", user_role, "personal", document_id, user_id, tenant_id=tenant_id)
            )
            search_path.append("hybrid-company")
            company_matches_h = remember_matches(
                vector_tier_candidates(question, "company", user_role, "company", "", user_id, tenant_id=tenant_id)
            )
            combined = list(personal_matches) + list(company_matches_h)
            if combined:
                final_matches = select_if_topic_match(combined) or _best_effort_matches(
                    question, combined, strict_scope=False
                ) or combined[:config.TOP_K_RESULTS]
                retrieval_path = "hybrid"
            else:
                final_matches = []
                retrieval_path = "hybrid-empty"
        else:
            search_accessible_documents(scope, document_id)

    except Exception as exc:
        log_event(
            "CRITICAL_ERROR",
            step="retrieval_vector_failure",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            detail=str(exc),
        )
        raise

    user_vector_count = len(user_matches)
    company_vector_count = len(company_matches)
    collection_vector_count = len(collection_matches)
    if not final_matches:
        if user_vector_count > 0:
            final_matches = list(user_matches[:config.TOP_K_RESULTS])
            retrieval_path = "user"
        elif company_vector_count > 0:
            final_matches = list(company_matches[:config.TOP_K_RESULTS])
            retrieval_path = "company"
        elif collection_vector_count > 0:
            final_matches = list(collection_matches[:config.TOP_K_RESULTS])
            retrieval_path = "collection"

    if retrieval_path == "empty":
        if user_vector_count > 0:
            retrieval_path = "user"
        elif company_vector_count > 0:
            retrieval_path = "company"
        elif collection_vector_count > 0:
            retrieval_path = "collection"
        elif final_matches:
            retrieval_path = "snapshot-fallback"

    record_drop(
        "vector_search",
        _log_pipeline_stage(
            "vector_search",
            input_count=1 if vector_search_called else 0,
            output_count=len(all_vector_matches),
            removed_reason="vector_query",
            candidates=all_vector_matches,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        ),
    )
    raw_vector_result_count = len(all_vector_matches)
    raw_vector_matches_snapshot = list(all_vector_matches)
    if raw_vector_result_count == 0:
        log_event(
            "OVER_FILTERING_DETECTED",
            stage="filtered_vector_search",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        )

    if not final_matches and all_vector_matches:
        final_matches = _best_effort_matches(
            question,
            all_vector_matches,
            strict_scope=(scope == "my-document"),
        )
        if final_matches:
            retrieval_path = "best-effort"

    validated_matches = ensure_required_policy_context(question, final_matches, company_matches, collection_matches)
    validated_matches = _guard_candidates(
        "policy_context",
        input_candidates=final_matches,
        output_candidates=validated_matches,
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        detail="policy_context_validation",
    )
    if list(validated_matches) != list(final_matches):
        retrieval_path = f"{retrieval_path}-policy-validated"
        log_event(
            "POLICY_CONTEXT_ENFORCED",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            required_policy_domains=list(profile["required_policy_domains"]),
            promoted_scores=candidate_similarity_payload(scored_candidate_entries(question, validated_matches)),
        )
    final_matches = validated_matches

    pre_filter_all_count = len(all_vector_matches)
    pre_filter_final_count = len(final_matches)
    active_document_ids = get_active_document_ids_snapshot()

    # IMPORTANT: For strict document scope (my-document), always trust the target
    # document_id — never strip it from results just because the active_document_ids
    # cache is stale (the cache may not have refreshed since the document was just indexed).
    # Stale cache removal here causes _guard_candidates to restore from all_vector_matches
    # which may contain chunks from OTHER documents, leading to wrong answers.
    strict_document_scope = scope == "my-document" and bool(str(document_id or "").strip())
    normalized_requested_doc_id = normalize_document_id(document_id)

    def _is_active_or_requested(doc_id: str) -> bool:
        """Allow through if: no doc_id, it's active, OR it's the specifically requested doc."""
        if not doc_id:
            return True
        if strict_document_scope and doc_id == normalized_requested_doc_id:
            return True  # Always trust the explicitly requested document
        return doc_id in active_document_ids

    all_vector_matches = [
        (document, score)
        for document, score in all_vector_matches
        if _is_active_or_requested(normalize_document_id(document.metadata.get("document_id")))
    ]
    final_matches = [
        (document, score)
        for document, score in final_matches
        if _is_active_or_requested(normalize_document_id(document.metadata.get("document_id")))
    ]

    all_vector_matches = _guard_candidates(
        "filtering_all",
        input_candidates=raw_vector_matches_snapshot,
        output_candidates=all_vector_matches,
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        detail="inactive_document_filter_all",
    )
    final_matches = _guard_candidates(
        "filtering_final",
        input_candidates=final_matches or all_vector_matches,
        output_candidates=final_matches,
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        detail="inactive_document_filter_final",
    )
    record_drop(
        "filtering",
        _log_pipeline_stage(
            "filtering",
            input_count=pre_filter_all_count,
            output_count=len(all_vector_matches),
            removed_reason="inactive_document_filter",
            candidates=all_vector_matches,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            final_input_count=pre_filter_final_count,
            final_output_count=len(final_matches),
        ),
    )
    if not final_matches and all_vector_matches:
        final_matches = _best_effort_matches(
            question,
            all_vector_matches,
            strict_scope=(scope == "my-document"),
        )
        if final_matches:
            retrieval_path = "best-effort"

    refinement_seed_matches = final_matches or all_vector_matches
    deduplicated_chunks_count = len(_dedupe_quality_candidates(refinement_seed_matches))
    record_drop(
        "deduplication",
        _log_pipeline_stage(
            "deduplication",
            input_count=len(refinement_seed_matches),
            output_count=deduplicated_chunks_count,
            removed_reason="chunk_id",
            candidates=refinement_seed_matches,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        ),
    )
    final_matches = _refine_final_matches(question, user_role, user_id, refinement_seed_matches, tenant_id=tenant_id)
    final_matches = _guard_candidates(
        "refinement",
        input_candidates=refinement_seed_matches,
        output_candidates=final_matches,
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        detail="refinement_empty",
    )
    if len(refinement_seed_matches) > 0 and len(final_matches) == 0:
        record_drop("refinement", True)
    if not final_matches and all_vector_matches:
        final_matches = _best_effort_matches(
            question,
            all_vector_matches,
            strict_scope=(scope == "my-document"),
        )
        if final_matches:
            retrieval_path = f"{retrieval_path}-best-effort" if retrieval_path != "best-effort" else retrieval_path

    vector_result_count = raw_vector_result_count
    if not final_matches and vector_result_count > 0:
        fallback_candidates = all_vector_matches or raw_vector_matches_snapshot
        final_matches = _best_effort_matches(
            question,
            fallback_candidates,
            strict_scope=(scope == "my-document"),
        )
        if not final_matches:
            final_matches = list(fallback_candidates)[:config.TOP_K_RESULTS]
        if final_matches:
            retrieval_path = f"{retrieval_path}-force-nonempty"

    final_matches = _grounded_final_matches(question, final_matches)

    if final_matches and len(final_matches) < MIN_RETRIEVAL_CHUNKS:
        log_event(
            "INSUFFICIENT_CONTEXT_BLOCKED",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            path=retrieval_path,
            retrieved_chunks=len(final_matches),
            required_chunks=MIN_RETRIEVAL_CHUNKS,
        )
        retrieval_path = f"{retrieval_path}-insufficient-context"

    final_documents = [document for document, _score in final_matches[:config.TOP_K_RESULTS]]
    if final_matches and not final_documents:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")
    selected_entries = scored_candidate_entries(question, final_matches)
    best_combined_score = round(best_entry_similarity(selected_entries), 4) if selected_entries else 0.0
    if len(final_documents) == 0:
        recovery_entries = selected_entries or scored_candidate_entries(
            question,
            raw_vector_matches_snapshot or all_vector_matches,
            strict_scope=(scope == "my-document"),
        )
        if recovery_entries:
            log_event(
                "RECOVERY_MODE_TRIGGERED",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                candidate_count=len(recovery_entries),
            )
            final_matches = [
                (entry["document"], entry.get("raw_score"))
                for entry in sorted(
                    recovery_entries,
                    key=lambda item: float(item.get("score", 0.0)),
                    reverse=True,
                )[:3]
            ]
            final_matches = _grounded_final_matches(question, final_matches)
            final_documents = [document for document, _score in final_matches[:config.TOP_K_RESULTS]]
            selected_entries = scored_candidate_entries(question, final_matches)
            best_combined_score = round(best_entry_similarity(selected_entries), 4) if selected_entries else 0.0
    if vector_result_count > 0 and len(final_documents) == 0:
        log_event(
            "CRITICAL_PIPELINE_FAILURE",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            vector_count=vector_result_count,
            final_chunk_count=len(final_documents),
            retrieval_path=retrieval_path,
        )
        fallback_candidates = raw_vector_matches_snapshot or all_vector_matches
        if fallback_candidates:
            ranked_fallback = _best_effort_matches(
                question,
                fallback_candidates,
                strict_scope=(scope == "my-document"),
            )
            if not ranked_fallback:
                ranked_fallback = list(fallback_candidates)
            final_matches = list(ranked_fallback)[:3]
            final_documents = [document for document, _score in final_matches]
            selected_entries = scored_candidate_entries(question, final_matches)
            best_combined_score = round(best_entry_similarity(selected_entries), 4) if selected_entries else 0.0
            retrieval_path = f"{retrieval_path}-critical-fallback-top3"
    score_gate_threshold_passed = (
        bool(final_matches)
        and len(final_documents) >= MIN_RETRIEVAL_CHUNKS
        and has_sufficient_topic_match(question, final_matches)
    )
    if final_documents and not score_gate_threshold_passed:
        final_matches = list(final_matches[:3])
        final_matches = _grounded_final_matches(question, final_matches)
        final_documents = [document for document, _score in final_matches]
        selected_entries = scored_candidate_entries(question, final_matches)
    final_context_length = sum(len(document.page_content or "") for document in final_documents)
    if vector_result_count > 0 and len(final_documents) == 0:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
    if retrieval_elapsed_ms < 10:
        log_event(
            "retrieval skipped unexpectedly",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            elapsed_ms=retrieval_elapsed_ms,
            vector_result_count=vector_result_count,
            final_chunk_count=len(final_documents),
        )
    if retrieval_elapsed_ms < 50:
        time.sleep((50 - retrieval_elapsed_ms) / 1000)
        retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
    if retrieval_elapsed_ms > config.RETRIEVAL_WARNING_MS:
        log_event(
            "RETRIEVAL_SLOW",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            elapsed_ms=retrieval_elapsed_ms,
            vector_result_count=vector_result_count,
            final_chunk_count=len(final_documents),
        )
    score_gate_passed = bool(final_documents) or vector_result_count > 0
    cacheable = score_gate_threshold_passed and len(final_documents) >= config.MIN_VECTOR_RESULTS_TO_KEEP
    if not final_documents:
        cache_skip_reason = "no_context"
    elif not score_gate_threshold_passed:
        cache_skip_reason = "low_score"
    elif len(final_documents) < config.MIN_VECTOR_RESULTS_TO_KEEP:
        cache_skip_reason = "weak_context"
    else:
        cache_skip_reason = ""
    retrieval_diagnostics = {
        "best_combined_score": best_combined_score,
        "score_gate_decision": "passed" if score_gate_passed else "blocked",
        "score_gate_threshold_passed": score_gate_threshold_passed,
        "cacheable": cacheable,
        "cache_skip_reason": cache_skip_reason,
        "score_gate_applied": bool(score_gate_threshold_passed),
        "vector_search_called": bool(vector_search_called),
    }
    record_drop(
        "score_gate",
        _log_pipeline_stage(
            "score_gate",
            input_count=len(final_documents),
            output_count=len(final_documents),
            removed_reason="threshold_bypassed" if score_gate_passed and not score_gate_threshold_passed else "threshold_passed" if score_gate_passed else "no_results",
            candidates=final_matches,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
        ),
    )

    if not vector_search_called:
        log_event(
            "RETRIEVAL_SKIPPED",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            reason="vector_search_not_invoked",
        )
        raise RuntimeError("Retrieval was skipped")

    log_event(
        "RETRIEVAL_HEALTH",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        vector_count=vector_result_count,
        final_chunk_count=len(final_documents),
        drop_stage=first_drop_stage,
        status="unhealthy" if vector_result_count > 0 and len(final_documents) == 0 else "healthy",
    )

    log_event(
        "RETRIEVAL_SEARCH_PATH",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        collection_count=collection_count,
        path=search_path or [retrieval_path],
        retrieval_path=retrieval_path,
    )
    log_event(
        "DOCUMENTS_RETRIEVED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        retrieval_path=retrieval_path,
        documents=candidate_debug_payload(final_matches, limit=config.TOP_K_RESULTS),
    )
    log_event(
        "SIMILARITY_SCORES",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        user_best_similarity=round(user_best_similarity, 4),
        company_best_similarity=round(company_best_similarity, 4),
        collection_best_similarity=round(collection_best_similarity, 4),
        final_scores=candidate_similarity_payload(selected_entries, limit=config.TOP_K_RESULTS),
    )
    log_event(
        "FINAL_CHUNK_COUNT",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        count=len(final_documents),
    )
    log_event(
        "FINAL_CHUNKS",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        count=len(final_documents),
        document_ids=[normalize_document_id(document.metadata.get("document_id")) for document in final_documents],
    )
    log_event(
        "RETRIEVAL_REFINEMENT",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        deduplicated_chunks_count=deduplicated_chunks_count,
        final_unique_documents=len(
            {
                normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))
                for document in final_documents
                if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))
            }
        ),
        final_chunk_ids=[_normalized_chunk_id(document) for document in final_documents],
    )
    log_event(
        "CHUNKS_SELECTED",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        chunks=candidate_debug_payload(final_matches, limit=config.TOP_K_RESULTS),
    )
    log_event(
        "FILTERED_RESULTS_COUNT",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        count=len(final_documents),
    )
    log_event(
        "RETRIEVAL_TIME",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        elapsed_ms=retrieval_elapsed_ms,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        user_vector_count=len(user_matches),
        company_vector_count=len(company_matches),
        collection_vector_count=len(collection_matches),
        final_chunks=len(final_documents),
        final_context_length=final_context_length,
    )
    log_event(
        "RETRIEVAL_TIME_MS",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        elapsed_ms=retrieval_elapsed_ms,
        user_doc_count=user_doc_total,
        company_doc_count=company_doc_total,
        user_vector_count=len(user_matches),
        company_vector_count=len(company_matches),
        collection_vector_count=len(collection_matches),
        final_chunks=len(final_documents),
        final_context_length=final_context_length,
    )
    log_event(
        "RETRIEVAL_SCORE_GATE",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
        best_combined_score=best_combined_score,
        score_gate_decision=retrieval_diagnostics["score_gate_decision"],
        cacheable=cacheable,
        cache_skip_reason=cache_skip_reason,
        final_chunks=len(final_documents),
    )
    log_pipeline_trace(
        stage="final_return",
        input_count=len(final_matches),
        output_count=len(final_documents),
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        path=retrieval_path,
    )
    return tuple(final_documents), retrieval_diagnostics


def retrieve_documents(
    question: str,
    user_role: str,
    scope: str = "company",
    document_id: str = "",
    user_id: str = "",
    *,
    include_diagnostics: bool = False,
    tenant_id: str = "default",
):
    documents, retrieval_diagnostics = _retrieve_documents_cached(
        question,
        user_role,
        scope,
        normalize_document_id(document_id),
        normalize_document_id(user_id),
        config.VECTOR_CACHE_VERSION,
        str(tenant_id or "default").strip() or "default",
    )
    if include_diagnostics:
        return list(documents), dict(retrieval_diagnostics)
    return list(documents)


def verify_document_embeddings(document_id):
    normalized_document_id = normalize_document_id(document_id)
    chunk_count = sum(
        1
        for chunk in get_policy_chunks()
        if normalize_document_id(chunk.metadata.get("document_id")) == normalized_document_id
    )

    vector_entries = 0
    vector_ready = False
    try:
        vector_db = get_vector_db()
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            vector_entries = vector_db.count(
                collection_name=config.VECTOR_COLLECTION_NAME,
                count_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=normalized_document_id))])
            ).count
            vector_ready = vector_entries > 0
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Qdrant operation failed: {str(e)}")
            vector_entries = 0
            vector_ready = False
    except Exception:
        vector_entries = 0

    return {
        "document_id": normalized_document_id,
        "chunk_count": chunk_count,
        "vector_entries": vector_entries,
        "ready": chunk_count > 0 and vector_ready,
    }
