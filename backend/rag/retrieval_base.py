from backend.config import config
from .filters import tier_matches_chunk
from .hybrid_retrieval import retrieve_bm25_candidates
from .logging_utils import log_pipeline_trace
from .normalization import chunk_id_key, normalize_document_id
from .query_processing import build_query_profile
from .ranking import (
    best_entry_similarity,
    build_candidate_entry,
    dedupe_vector_candidates,
    filter_relevant_entries,
    has_direct_relevance_evidence,
    rank_candidate_matches,
    scored_candidate_entries,
    select_ranked_candidates,
)
from .scoring import document_group_key
from .vector_store import (
    accessible_snapshot_documents,
    get_retrieval_vector_db,
    get_vector_documents_snapshot,
    similarity_search_with_optional_filter,
)


def lexical_candidates(
    question: str,
    tenant_id: str,
    scope: str = "company",
    document_id: str = "",
    user_id: str = "",
):
    profile = build_query_profile(question)
    requested_document_id = normalize_document_id(document_id)

    if not profile["query_terms"]:
        return []

    lexical_candidates_with_scores = retrieve_bm25_candidates(
        question,
        tenant_id,
        scope,
        document_id,
        user_id,
        limit=max(config.LEXICAL_FALLBACK_LIMIT, config.HYBRID_LEXICAL_LIMIT),
    )
    if not lexical_candidates_with_scores:
        return []

    grouped_candidates = {}
    for chunk, lexical_score in lexical_candidates_with_scores:
        document_group = document_group_key(chunk)
        deduped_group = grouped_candidates.setdefault(document_group, {})
        chunk_key = chunk_id_key(chunk) or f"missing:{id(chunk)}"
        existing_entry = deduped_group.get(chunk_key)
        if existing_entry is None or lexical_score > existing_entry[1]:
            deduped_group[chunk_key] = (chunk, lexical_score)

    if not grouped_candidates:
        return []

    top_document_groups = sorted(
        grouped_candidates.items(),
        key=lambda item: (-max(score for _document, score in item[1].values()), item[0]),
    )[:config.LEXICAL_TOP_DOCUMENTS]

    candidate_entries = []
    for _document_group, grouped_chunk_map in top_document_groups:
        for chunk, _quick_score in sorted(
            grouped_chunk_map.values(),
            key=lambda item: (-item[1], str(item[0].metadata.get("document_id") or "")),
        )[:config.LEXICAL_TOP_CHUNKS_PER_DOCUMENT]:
            entry = build_candidate_entry(profile, chunk, raw_score=None)
            if entry is not None:
                candidate_entries.append(entry)

    if requested_document_id:
        candidate_entries = [
            entry
            for entry in candidate_entries
            if str(entry.get("document_id") or "").strip() == requested_document_id
        ]

    if len(candidate_entries) > 50:
        candidate_entries = sorted(
            candidate_entries,
            key=lambda item: float(item.get("score", 0.0) or 0.0),
            reverse=True,
        )[:50]

    filtered_candidate_entries = filter_relevant_entries(candidate_entries)
    if not filtered_candidate_entries and candidate_entries:
        filtered_candidate_entries = sorted(
            candidate_entries,
            key=lambda item: float(item.get("combined_relevance", item.get("score", 0.0)) or 0.0),
            reverse=True,
        )[:3]
        log_pipeline_trace(
            stage="lexical_filter_fallback",
            input_count=len(candidate_entries),
            output_count=len(filtered_candidate_entries),
            removed_reason="filter_relevant_entries_empty_using_top3",
        )
    candidate_entries = filtered_candidate_entries
    if scope == "my-document":
        candidate_entries = sorted(
            candidate_entries,
            key=lambda entry: (
                0 if has_direct_relevance_evidence(entry) else 1,
                -float(entry.get("combined_relevance", entry.get("score", 0.0)) or 0.0),
            ),
        )
    else:
        candidate_entries = sorted(
            candidate_entries,
            key=lambda entry: float(entry.get("combined_relevance", entry.get("score", 0.0)) or 0.0),
            reverse=True,
        )

    return [item["document"] for item in select_ranked_candidates(candidate_entries, profile=profile)]


def unfiltered_vector_candidates(vector_db, question: str, user_role: str, scope: str, document_id: str = "", user_id: str = ""):
    _ = (user_role, scope, document_id, user_id)
    raw_candidates = vector_db.similarity_search_with_score(question, k=max(config.TOP_K_CANDIDATES, config.TOP_K_RESULTS))
    return dedupe_vector_candidates(raw_candidates)


def query_vector_store(vector_db, question: str, *, k: int, filter_payload=None, allow_unfiltered: bool = False):
    vector_question = build_query_profile(question)["vector_query"] or question
    return similarity_search_with_optional_filter(
        vector_db,
        vector_question,
        k=k,
        filter_payload=filter_payload,
        allow_unfiltered=allow_unfiltered,
    )


def raw_vector_candidates(question: str):
    vector_db = get_retrieval_vector_db()
    return query_vector_store(vector_db, question, k=config.TOP_K_CANDIDATES)


def snapshot_tier_candidates(
    question: str,
    tier: str,
    tenant_id: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
):
    strict_scope = scope == "my-document" or tier == "document" or (scope == "company" and bool(document_id) and tier == "company")
    tier_documents = [
        chunk
        for chunk in get_vector_documents_snapshot()
        if tier_matches_chunk(chunk, tier, tenant_id, scope, document_id, user_id)
    ]
    return [
        document
        for document, _score in rank_candidate_matches(
            question,
            [(chunk, None) for chunk in tier_documents],
            strict_scope=strict_scope,
        )
    ]


def merge_tier_matches(question: str, *candidate_groups):
    merged_candidates = []
    for candidate_group in candidate_groups:
        merged_candidates.extend(candidate_group or [])
    ranked = rank_candidate_matches(question, merged_candidates)
    log_pipeline_trace(
        stage="merge_tiers",
        input_count=len(merged_candidates),
        output_count=len(ranked),
    )
    return ranked
