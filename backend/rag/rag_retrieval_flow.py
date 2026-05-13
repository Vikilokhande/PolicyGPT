import re
import time

<<<<<<< ours
from . import config
from .chunking import get_policy_chunks
from .diversity import collapse_items, select_diverse_items
from .logging_utils import log_event, log_pipeline_trace
from .normalization import candidate_key, chunk_id_key, normalize_document_id, normalize_role
from .query_processing import build_query_profile
=======
from backend.core.vector_activity import vector_write_active, vector_write_active_count, vector_write_pause_sleep_seconds
from backend.services.document_runtime_cache import get_cached_document_by_id

from . import config
from .chunk_quality import (
    chunk_document_id,
    chunk_identifier,
    chunk_page,
    chunk_quality_report,
    question_chunk_similarity,
    same_page_or_section,
    select_semantic_cluster,
    semantic_chunk_similarity,
    semantically_coherent_neighbor,
)
from .chunking import get_policy_chunks
from .context_utils import trace_log
from .diversity import collapse_items, collapse_page_items, select_diverse_items
from .logging_utils import log_event, log_pipeline_trace
from .normalization import candidate_key, chunk_id_key, normalize_document_id, normalize_role
from .query_processing import build_query_profile
from .request_cache import cache_miss_sentinel, get_cached, set_cached
>>>>>>> theirs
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
<<<<<<< ours
from .reranking import entry_keyword_boost, entry_section_penalty
from .retrieval import vector_tier_candidates
=======
from .reranking import (
    entry_domain_keyword_boost,
    entry_keyword_boost,
    entry_section_penalty,
    entry_security_principle_matches,
    query_requests_security_principles,
)
from .retrieval import vector_tier_candidates
from .reranking import get_candidate_reranker
from .scoring import raw_score_relevance
>>>>>>> theirs
from .vector_adapter import semantic_similarity
from .vector_store import (
    get_active_document_ids_snapshot,
    get_vector_db,
    get_vector_documents_snapshot,
    vector_collection_count,
)

MIN_RETRIEVAL_CHUNKS = max(3, config.MIN_VECTOR_RESULTS_TO_KEEP)
<<<<<<< ours
MAX_RETRIEVAL_CHUNKS = max(MIN_RETRIEVAL_CHUNKS, min(config.TOP_K_RESULTS, 5))
MAX_REFINEMENT_DOCUMENTS = max(1, min(2, config.TOP_K_RESULTS))
=======
MIN_CONTEXT_CHUNKS = max(3, MIN_RETRIEVAL_CHUNKS)
MAX_RETRIEVAL_CHUNKS = max(MIN_RETRIEVAL_CHUNKS, int(config.DYNAMIC_TOP_K_PRECISE))
MAX_REFINEMENT_DOCUMENTS = 3
MAX_CANDIDATES_BEFORE_SCORING = 50

_PRECISE_QUERY_MARKERS = re.compile(
    r"\b(how\s+many|maximum|minimum|limit|days|amount|number|count|salary|percentage|rate|total|allowance|entitle)\b",
    re.IGNORECASE,
)
_BROAD_QUERY_MARKERS = re.compile(
    r"\b(all|overview|summarize|summary|list|types|policies|benefits|cover|covers|guidelines?)\b",
    re.IGNORECASE,
)


def resolve_dynamic_top_k(question: str, profile: dict) -> int:
    normalized_question = str(question or "").strip().lower()
    profile = dict(profile or {})
    asks_numeric_answer = bool(profile.get("asks_numeric_answer"))
    has_numeric_literal = bool(re.search(r"\b\d+(?:\.\d+)?\b", normalized_question))
    specific_focus_terms = tuple(profile.get("specific_focus_terms") or ())
    is_precise = bool(
        asks_numeric_answer
        or has_numeric_literal
        or _PRECISE_QUERY_MARKERS.search(normalized_question)
        or len(specific_focus_terms) >= 3
    )
    is_broad = bool(
        not is_precise
        and (
            len(normalized_question.split()) >= 9
            or bool(_BROAD_QUERY_MARKERS.search(normalized_question))
            or bool(profile.get("asks_objective"))
            or bool(profile.get("asks_reason"))
            or bool(profile.get("asks_applicability"))
        )
    )
    if is_precise:
        selected_top_k = int(config.DYNAMIC_TOP_K_PRECISE)
        query_intent = "precise"
    elif is_broad:
        selected_top_k = int(getattr(config, "DYNAMIC_TOP_K_BROAD", 12))
        query_intent = "broad"
    else:
        selected_top_k = int(config.DYNAMIC_TOP_K_GENERIC)
        query_intent = "default"
    selected_top_k = min(max(3, selected_top_k), 12)
    trace_log(
        "DYNAMIC_TOP_K",
        {
            "question": normalized_question[:200],
            "selected_top_k": selected_top_k,
            "profile_numeric": asks_numeric_answer,
            "has_numeric_literal": has_numeric_literal,
            "specific_focus_terms": list(specific_focus_terms[:6]),
            "intent": query_intent,
        },
        stage="retrieval",
    )
    return selected_top_k


def _resolve_dynamic_top_k(question: str, profile: dict | None = None) -> tuple[int, str]:
    resolved_profile = dict(profile or build_query_profile(question))
    selected_top_k = resolve_dynamic_top_k(question, resolved_profile)
    if selected_top_k == int(config.DYNAMIC_TOP_K_PRECISE):
        query_intent = "precise"
    elif selected_top_k >= int(getattr(config, "DYNAMIC_TOP_K_BROAD", 12)):
        query_intent = "broad"
    else:
        query_intent = "default"
    return selected_top_k, query_intent
>>>>>>> theirs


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
<<<<<<< ours
    normalized_text = _normalized_chunk_text(document)
    return bool(normalized_text)
=======
    return bool(chunk_quality_report(document).get("accepted"))
>>>>>>> theirs


def _dedupe_quality_candidates(candidates):
    candidate_list = list(candidates or [])
<<<<<<< ours
    filtered_candidates = [
        (document, score)
        for document, score in candidate_list
        if document is not None and _is_quality_chunk(document)
    ]
=======
    filtered_candidates = []
    rejected_candidates = []
    for document, score in candidate_list:
        if document is None:
            continue
        quality_report = chunk_quality_report(document)
        if bool(quality_report.get("accepted")):
            filtered_candidates.append((document, score))
            continue
        rejected_candidates.append(
            {
                "document_id": chunk_document_id(document),
                "page": chunk_page(document),
                "chunk_id": chunk_identifier(document),
                "reasons": list(quality_report.get("reasons") or ()),
            }
        )
    if rejected_candidates:
        log_event(
            "CHUNK_QUALITY_REJECT",
            rejected_chunks=rejected_candidates[: min(10, len(rejected_candidates))],
        )
>>>>>>> theirs
    deduped_candidates, _dedupe_info = collapse_items(
        filtered_candidates,
        document_getter=lambda item: item[0],
        score_getter=lambda item: item[1] if item[1] is not None else 0.0,
    )
    if not deduped_candidates and candidates:
        return list(candidate_list)
    return list(deduped_candidates)


def _page_group_key(document) -> tuple[str, object]:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        normalize_document_id(metadata.get("document_id")),
        metadata.get("page"),
    )


def _keyword_terms(profile) -> tuple[str, ...]:
    short_allowlist = {"hr", "it"}
    prioritized_groups = (
        profile.get("original_focus_terms") or (),
        profile.get("specific_focus_terms") or (),
        profile.get("main_keywords") or (),
        profile.get("grounding_query_terms") or (),
        profile.get("query_terms") or (),
    )
    selected_terms = []
    seen_terms = set()

    for group in prioritized_groups:
        for term in group:
            normalized_term = str(term or "").strip().lower()
            if not normalized_term:
                continue
            if normalized_term in config.QUERY_STOPWORDS or normalized_term in config.GENERIC_RELEVANCE_TERMS:
                continue
            if len(normalized_term) <= 2 and normalized_term not in short_allowlist:
                continue
            if normalized_term in seen_terms:
                continue
            seen_terms.add(normalized_term)
            selected_terms.append(normalized_term)

    return tuple(selected_terms)


def _keyword_hit_count(text: str, keywords) -> int:
    normalized_text = " ".join(str(text or "").split()).strip().lower()
    if not normalized_text:
        return 0

    hit_count = 0
    for keyword in keywords or ():
        normalized_keyword = str(keyword or "").strip().lower()
        if not normalized_keyword:
            continue
        if " " in normalized_keyword:
            if normalized_keyword in normalized_text:
                hit_count += 1
        elif re.search(rf"\b{re.escape(normalized_keyword)}\b", normalized_text):
            hit_count += 1
    return hit_count


def _focus_query_terms(profile) -> tuple[str, ...]:
    ignored_terms = {"all", "any", "does", "do", "happens", "happen", "happened", "what", "when", "where", "which", "who", "why", "how"}
    selected_terms = []
    for term in (
        profile.get("specific_focus_terms")
        or profile.get("original_focus_terms")
        or profile.get("grounding_query_terms")
        or profile.get("query_terms")
        or ()
    ):
        normalized_term = str(term or "").strip().lower()
        if not normalized_term:
            continue
        if normalized_term in config.QUERY_STOPWORDS or normalized_term in config.GENERIC_RELEVANCE_TERMS:
            continue
        if normalized_term in ignored_terms:
            continue
        if len(normalized_term) <= 2:
            continue
        selected_terms.append(normalized_term)

    if len(selected_terms) > 1:
        selected_terms = [term for term in selected_terms if term != "leave"] or selected_terms
    return tuple(dict.fromkeys(selected_terms))


def _text_contains_term(normalized_text: str, term: str) -> bool:
    if not normalized_text or not term:
        return False
    if " " in term:
        return term in normalized_text
    return re.search(rf"\b{re.escape(term)}\b", normalized_text) is not None


def _entry_focus_match_count(entry, profile) -> int:
    normalized_text = _normalized_chunk_text(entry["document"])
    if not normalized_text:
        return 0
    return sum(1 for term in _focus_query_terms(profile) if _text_contains_term(normalized_text, term))


def _entry_has_exact_query_terms(entry, profile) -> bool:
    return bool(
        _entry_focus_match_count(entry, profile) > 0
        or int(entry.get("exact_term_matches", 0) or 0) > 0
        or int(entry.get("phrase_match_count", 0) or 0) > 0
    )


def _document_focus_match_count(document, profile) -> int:
    normalized_text = _normalized_chunk_text(document)
    if not normalized_text:
        return 0
    return sum(1 for term in _focus_query_terms(profile) if _text_contains_term(normalized_text, term))


def _focus_rescue_query(profile) -> str:
    focus_terms = list(_focus_query_terms(profile))
    if not focus_terms:
        return ""

    rescue_terms = list(focus_terms)
    if "leave" not in rescue_terms:
        rescue_terms.append("leave")
    if any(term in {"exhausted", "balance", "balances"} for term in focus_terms):
        rescue_terms.append("without pay")
        rescue_terms.append("loss of pay")

    return " ".join(dict.fromkeys(term for term in rescue_terms if term)).strip()


def _priority_keyword_boost_for_entry(entry, profile) -> float:
<<<<<<< ours
    if entry.get("keyword_boost") is not None:
        return float(entry.get("keyword_boost") or 0.0)
    return entry_keyword_boost(entry, profile=profile)
=======
    base_keyword_boost = (
        float(entry.get("keyword_boost") or 0.0)
        if entry.get("keyword_boost") is not None
        else entry_keyword_boost(entry, profile=profile)
    )
    domain_keyword_boost = (
        float(entry.get("domain_keyword_boost") or 0.0)
        if entry.get("domain_keyword_boost") is not None
        else entry_domain_keyword_boost(entry, profile=profile)
    )
    return base_keyword_boost + domain_keyword_boost
>>>>>>> theirs


def _rank_refinement_entries(question: str, candidates):
    profile = build_query_profile(question)
    ranked_entries = []
    for document, raw_score in _dedupe_quality_candidates(candidates):
        entry = build_candidate_entry(profile, document, raw_score)
        if entry is not None:
            ranked_entries.append(entry)

    filtered_entries = filter_relevant_entries(ranked_entries)
    ranked_entries = filtered_entries or ranked_entries
    ranked_entries.sort(
        key=lambda item: (
            -_entry_focus_match_count(item, profile),
            -(_entry_ranking_score(item) + _priority_keyword_boost_for_entry(item, profile)),
            -float(item.get("keyword_score", 0.0) or 0.0),
            -float(item.get("vector_similarity", item.get("similarity", 0.0)) or 0.0),
            candidate_key(item["document"]),
        ),
    )
    return ranked_entries


def _entry_ranking_score(entry) -> float:
    return float(
        entry.get(
            "final_score",
            entry.get(
                "selection_score",
                entry.get(
                    "cross_encoder_score",
                    entry.get(
                        "rerank_score",
                        entry.get("hybrid_score", entry.get("combined_relevance", entry.get("similarity", 0.0))),
                    ),
                ),
            ),
        )
        or 0.0
    )


def _clamp_context_score(value: float) -> float:
    return max(0.0, min(float(value or 0.0), 1.0))


<<<<<<< ours
def _entry_combined_score(entry) -> float:
    final_score = entry.get("final_score", entry.get("selection_score", entry.get("rerank_score")))
    if final_score is not None:
        return _clamp_context_score(final_score)

    combined_relevance = entry.get("combined_relevance", entry.get("hybrid_score", entry.get("similarity")))
    if combined_relevance is not None:
        return _clamp_context_score(combined_relevance)
=======
def _safe_context_score(value) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _first_context_score(entry, *keys) -> float:
    for key in keys:
        if key not in entry:
            continue
        value = entry.get(key)
        if value is None:
            continue
        return _safe_context_score(value)
    return 0.0


def _normalize_context_entry(entry):
    if entry is None:
        return None

    entry["final_score"] = _first_context_score(
        entry,
        "final_score",
        "selection_score",
        "cross_encoder_score",
        "rerank_score",
        "hybrid_score",
        "combined_relevance",
        "similarity",
    )
    entry["selection_score"] = _first_context_score(
        entry,
        "selection_score",
        "final_score",
        "cross_encoder_score",
        "rerank_score",
        "hybrid_score",
        "combined_relevance",
        "similarity",
    )
    entry["combined_relevance"] = _first_context_score(
        entry,
        "combined_relevance",
        "final_score",
        "selection_score",
        "hybrid_score",
        "similarity",
    )
    entry["score"] = _first_context_score(
        entry,
        "score",
        "final_score",
        "selection_score",
        "combined_relevance",
        "similarity",
    )
    entry["penalty"] = _safe_context_score(entry.get("penalty", 0.0))
    entry["protected"] = bool(entry.get("protected", False) or entry["final_score"] >= 0.7)
    return entry


def _entry_from_match(document, raw_score):
    metadata = getattr(document, "metadata", {}) or {}
    if not metadata:
        return None
    final_score = metadata.get("final_score", metadata.get("selection_score", metadata.get("score", metadata.get("rerank_score"))))
    if final_score is None:
        return None
    try:
        resolved_final_score = float(final_score)
    except (TypeError, ValueError):
        return None
    return {
        "document": document,
        "raw_score": raw_score,
        "vector_similarity": float(metadata.get("vector_similarity", metadata.get("normalized_vector_score", 0.0)) or 0.0),
        "normalized_bm25_score": float(metadata.get("normalized_bm25_score", metadata.get("bm25_score", 0.0)) or 0.0),
        "keyword_score": float(metadata.get("keyword_score", 0.0) or 0.0),
        "title_boost": float(metadata.get("title_boost", 0.0) or 0.0),
        "section_penalty": float(metadata.get("section_penalty", 0.0) or 0.0),
        "domain_keyword_boost": float(metadata.get("domain_keyword_boost", 0.0) or 0.0),
        "context_completeness": float(metadata.get("context_completeness", 0.0) or 0.0),
        "section_intent_boost": float(metadata.get("section_intent_boost", 0.0) or 0.0),
        "rerank_score": float(metadata.get("rerank_score", metadata.get("cross_encoder_score", resolved_final_score)) or resolved_final_score),
        "cross_encoder_score": float(metadata.get("cross_encoder_score", metadata.get("rerank_score", resolved_final_score)) or resolved_final_score),
        "combined_relevance": resolved_final_score,
        "final_score": resolved_final_score,
        "selection_score": float(metadata.get("selection_score", resolved_final_score) or resolved_final_score),
        "score": float(metadata.get("score", resolved_final_score) or resolved_final_score),
        "protected": bool(metadata.get("protected", False) or resolved_final_score >= 0.7),
        "deduplicated": bool(metadata.get("deduplicated", False)),
        "_dedupe_done": True,
    }


def _candidate_entries_from_matches(matches):
    entries = []
    for document, raw_score in list(matches or []):
        if document is None:
            continue
        entry = _entry_from_match(document, raw_score)
        if entry is not None:
            entries.append(entry)
    return entries


def _suppress_semantic_duplicate_entries(entries, *, threshold: float | None = None):
    ranked_entries = list(entries or [])
    if len(ranked_entries) <= 1:
        return ranked_entries

    duplicate_threshold = float(threshold if threshold is not None else config.SEMANTIC_DUPLICATE_THRESHOLD)
    kept_entries = []
    removed_entries = []

    for entry in ranked_entries:
        document = entry["document"]
        duplicate_of = None
        best_similarity = 0.0
        for kept_entry in kept_entries:
            similarity = semantic_chunk_similarity(document, kept_entry["document"])
            if similarity > best_similarity:
                best_similarity = similarity
            if similarity >= duplicate_threshold:
                duplicate_of = kept_entry
                break
        if duplicate_of is not None:
            removed_entries.append(
                {
                    "document_id": normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
                    "chunk_id": _normalized_chunk_id(document),
                    "duplicate_of_chunk_id": _normalized_chunk_id(duplicate_of["document"]),
                    "similarity": round(float(best_similarity), 4),
                }
            )
            continue
        kept_entries.append(entry)

    if removed_entries:
        log_event(
            "SEMANTIC_DUPLICATE_SUPPRESSED",
            threshold=round(duplicate_threshold, 4),
            removed_count=len(removed_entries),
            removed_chunks=removed_entries[: min(10, len(removed_entries))],
        )
    return kept_entries


def _entry_penalty(entry) -> float:
    return _safe_context_score(entry.get("penalty", 0.0))


def _effective_context_score(entry) -> float:
    base_score = _safe_context_score(entry.get("final_context_score", entry.get("combined_score", 0.0)))
    return _clamp_context_score(base_score - _entry_penalty(entry))


def _entry_combined_score(entry) -> float:
    final_score = entry.get("final_score", entry.get("selection_score", entry.get("rerank_score")))
    if final_score is not None:
        return _clamp_context_score(_safe_context_score(final_score))

    combined_relevance = entry.get("combined_relevance", entry.get("hybrid_score", entry.get("similarity")))
    if combined_relevance is not None:
        return _clamp_context_score(_safe_context_score(combined_relevance))
>>>>>>> theirs

    vector_similarity = float(entry.get("vector_similarity") or 0.0)
    keyword_score = float(entry.get("keyword_score") or 0.0)
    title_boost = float(entry.get("title_boost") or 0.0)
    weighted_score = _clamp_context_score(
        (0.6 * vector_similarity)
        + (0.25 * keyword_score)
        + (0.15 * title_boost)
    )
    if weighted_score > 0.0:
        return weighted_score
    return 0.0


<<<<<<< ours
def _final_entry_sort_key(entry) -> tuple[float, float, float, float, str]:
    document = entry["document"]
    return (
        float(entry.get("final_context_score", entry.get("combined_score", 0.0)) or 0.0),
=======
def _final_entry_sort_key(entry) -> tuple[int, float, float, float, float, str]:
    document = entry["document"]
    return (
        int(bool(entry.get("protected", False))),
        int(entry.get("expected_term_match_count", 0) or 0),
        float(entry.get("priority_keyword_boost", 0.0) or 0.0),
        _effective_context_score(entry),
>>>>>>> theirs
        float(entry.get("semantic_similarity", 0.0) or 0.0),
        _entry_ranking_score(entry),
        float(entry.get("keyword_score", 0.0) or 0.0),
        candidate_key(document),
    )


def _adaptive_semantic_threshold(entries) -> float:
    semantic_scores = [
        float(entry.get("semantic_similarity", 0.0) or 0.0)
        for entry in (entries or [])
<<<<<<< ours
        if entry.get("semantic_similarity") is not None
    ]
    if not semantic_scores:
        return max(0.5, float(config.MIN_SEMANTIC_RELEVANCE))
    best_semantic_score = max(semantic_scores)
    return max(0.5, min(float(config.MIN_SEMANTIC_RELEVANCE), best_semantic_score - 0.12))
=======
        if float(entry.get("semantic_similarity", 0.0) or 0.0) > 0.0
    ]
    if not semantic_scores:
        return 0.15  # Very low floor when no real semantic scores exist
    best_semantic_score = max(semantic_scores)
    # Adaptive: allow chunks that are within 0.15 of the best score
    return max(0.15, min(float(config.MIN_SEMANTIC_RELEVANCE), best_semantic_score - 0.15))
>>>>>>> theirs


def _log_final_context_removal(question: str, entry, *, reason: str, semantic_threshold: float):
    document = entry["document"]
    metadata = getattr(document, "metadata", {}) or {}
    preview = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:180]
    log_event(
        "FINAL_CONTEXT_CHUNK_REMOVED",
        question=question[:200],
        reason=reason,
        document_id=normalize_document_id(metadata.get("document_id")),
        page=metadata.get("page"),
        chunk_id=_normalized_chunk_id(document),
        combined_score=round(float(entry.get("combined_score", 0.0) or 0.0), 4),
        rerank_score=round(float(entry.get("rerank_score", 0.0) or 0.0), 4),
        vector_similarity=round(float(entry.get("vector_similarity", 0.0) or 0.0), 4),
        keyword_score=round(float(entry.get("keyword_score", 0.0) or 0.0), 4),
        title_boost=round(float(entry.get("title_boost", 0.0) or 0.0), 4),
        semantic_similarity=round(float(entry.get("semantic_similarity", 0.0) or 0.0), 4),
        semantic_threshold=round(float(semantic_threshold or 0.0), 4),
        keyword_hit_count=int(entry.get("keyword_hit_count", 0) or 0),
        preview=preview,
    )


<<<<<<< ours
def _prefer_unique_documents(entries, *, limit: int):
=======
def _log_final_context_soft_penalty(question: str, entry, *, reason: str, semantic_threshold: float, penalty: float):
    document = entry["document"]
    metadata = getattr(document, "metadata", {}) or {}
    preview = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:180]
    log_event(
        "FINAL_CONTEXT_CHUNK_SOFT_PENALTY",
        question=question[:200],
        reason=reason,
        document_id=normalize_document_id(metadata.get("document_id")),
        page=metadata.get("page"),
        chunk_id=_normalized_chunk_id(document),
        combined_score=round(float(entry.get("combined_score", 0.0) or 0.0), 4),
        rerank_score=round(float(entry.get("rerank_score", 0.0) or 0.0), 4),
        vector_similarity=round(float(entry.get("vector_similarity", 0.0) or 0.0), 4),
        keyword_score=round(float(entry.get("keyword_score", 0.0) or 0.0), 4),
        title_boost=round(float(entry.get("title_boost", 0.0) or 0.0), 4),
        semantic_similarity=round(float(entry.get("semantic_similarity", 0.0) or 0.0), 4),
        semantic_threshold=round(float(semantic_threshold or 0.0), 4),
        keyword_hit_count=int(entry.get("keyword_hit_count", 0) or 0),
        penalty=round(float(penalty or 0.0), 4),
        preview=preview,
    )


def _prefer_unique_documents(entries, *, limit: int, max_per_document: int = 2):
>>>>>>> theirs
    ranked_entries = sorted(entries or [], key=_final_entry_sort_key, reverse=True)
    if not ranked_entries:
        return []

    selected_entries = []
<<<<<<< ours
    seen_document_ids = set()
=======
    document_id_counts: dict[str, int] = {}
>>>>>>> theirs
    seen_chunk_keys = set()
    seen_source_signatures = set()

    def source_signature(document):
        metadata = getattr(document, "metadata", {}) or {}
        source_name = str(metadata.get("source_name") or metadata.get("source") or "").strip().lower()
        normalized_source = re.sub(r"[^a-z0-9]+", " ", source_name).strip()
        page = metadata.get("page")
        normalized_text = " ".join(str(getattr(document, "page_content", "") or "").split()).strip().lower()[:180]
        if not normalized_source or not normalized_text:
            return None
        return (normalized_source, page, normalized_text)

    for entry in ranked_entries:
        document = entry["document"]
        document_id = normalize_document_id(
            entry.get("document_id") or (getattr(document, "metadata", {}) or {}).get("document_id")
        )
<<<<<<< ours
        if document_id and document_id in seen_document_ids:
=======
        if document_id and document_id_counts.get(document_id, 0) >= max_per_document:
>>>>>>> theirs
            continue
        chunk_key = _normalized_chunk_id(document) or candidate_key(document)
        if chunk_key in seen_chunk_keys:
            continue
        duplicate_source_signature = source_signature(document)
        if duplicate_source_signature is not None and duplicate_source_signature in seen_source_signatures:
            continue
        if document_id:
<<<<<<< ours
            seen_document_ids.add(document_id)
=======
            document_id_counts[document_id] = document_id_counts.get(document_id, 0) + 1
>>>>>>> theirs
        seen_chunk_keys.add(chunk_key)
        if duplicate_source_signature is not None:
            seen_source_signatures.add(duplicate_source_signature)
        selected_entries.append(entry)
        if len(selected_entries) >= limit:
            return selected_entries

    for entry in ranked_entries:
        document = entry["document"]
        chunk_key = _normalized_chunk_id(document) or candidate_key(document)
        if chunk_key in seen_chunk_keys:
            continue
        seen_chunk_keys.add(chunk_key)
        selected_entries.append(entry)
        if len(selected_entries) >= limit:
            break

    return selected_entries[:limit]


<<<<<<< ours
=======
def _context_anchor_entries(entries):
    if not entries:
        return []

    anchor_entries = []
    semantic_anchor = max(
        entries,
        key=lambda entry: (
            float(entry.get("semantic_similarity", 0.0) or 0.0),
            float(entry.get("combined_score", 0.0) or 0.0),
            float(entry.get("keyword_score", 0.0) or 0.0),
            candidate_key(entry["document"]),
        ),
    )
    anchor_entries.append(semantic_anchor)

    keyword_anchor = max(
        entries,
        key=lambda entry: (
            int(entry.get("keyword_hit_count", 0) or 0),
            float(entry.get("keyword_score", 0.0) or 0.0),
            float(entry.get("combined_score", 0.0) or 0.0),
            candidate_key(entry["document"]),
        ),
    )
    if keyword_anchor is not semantic_anchor:
        anchor_entries.append(keyword_anchor)

    expected_term_anchor = max(
        entries,
        key=lambda entry: (
            int(entry.get("expected_term_match_count", 0) or 0),
            float(entry.get("priority_keyword_boost", 0.0) or 0.0),
            float(entry.get("combined_score", 0.0) or 0.0),
            candidate_key(entry["document"]),
        ),
    )
    if int(expected_term_anchor.get("expected_term_match_count", 0) or 0) > 0 and expected_term_anchor not in anchor_entries:
        anchor_entries.append(expected_term_anchor)

    return anchor_entries


def _select_context_entries(entries, *, limit: int, relevance_getter, question: str = ""):
    ranked_entries = sorted(entries or [], key=_final_entry_sort_key, reverse=True)
    if not ranked_entries or limit <= 0:
        return []

    selected_entries = []
    selected_keys = set()
    best_relevance = max((float(relevance_getter(entry) or 0.0) for entry in ranked_entries), default=0.0)
    relevance_floor = max(0.35, best_relevance * 0.7)

    def add_entry(entry) -> bool:
        chunk_key = _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        if chunk_key in selected_keys:
            return False
        selected_keys.add(chunk_key)
        selected_entries.append(entry)
        return True

    for entry in _context_anchor_entries(ranked_entries):
        add_entry(entry)
        if len(selected_entries) >= limit:
            return selected_entries[:limit]

    diverse_entries = select_diverse_items(
        ranked_entries,
        document_getter=lambda entry: entry["document"],
        relevance_getter=relevance_getter,
        max_results=limit,
        min_results=min(1, len(ranked_entries)),
    )
    log_event(
        "DIVERSITY_SCORING",
        question=str(question or "")[:200],
        input_count=len(ranked_entries),
        diverse_count=len(diverse_entries),
        scores=[round(float(entry.get("diversity_score") or 0.0), 4) for entry in diverse_entries[:5]],
    )

    for candidate_pool in (diverse_entries, ranked_entries):
        for entry in candidate_pool:
            if entry not in selected_entries and float(relevance_getter(entry) or 0.0) < relevance_floor:
                continue
            if add_entry(entry) and len(selected_entries) >= limit:
                return selected_entries[:limit]

    return selected_entries[:limit]


>>>>>>> theirs
def _best_combined_score(entries) -> float:
    return round(
        max((float(entry.get("combined_score", _entry_combined_score(entry)) or 0.0) for entry in (entries or [])), default=0.0),
        4,
    )


<<<<<<< ours
def _select_final_context_entries(question: str, matches, *, strict_scope: bool = False):
    profile = build_query_profile(question)
    keywords = _keyword_terms(profile)
    candidate_entries = scored_candidate_entries(
        question,
        matches,
        strict_scope=strict_scope,
        apply_rerank=True,
    )
    if not candidate_entries:
        return []
=======
def _document_fallback_score(document, raw_score) -> float:
    metadata = getattr(document, "metadata", {}) or {}
    score_values = []
    for key in (
        "final_context_score",
        "final_score",
        "selection_score",
        "combined_score",
        "score",
        "rerank_score",
        "hybrid_score",
        "vector_similarity",
    ):
        value = metadata.get(key)
        if value is None:
            continue
        try:
            score_values.append(_clamp_context_score(float(value)))
        except (TypeError, ValueError):
            continue
    try:
        score_values.append(_clamp_context_score(float(raw_score)))
    except (TypeError, ValueError):
        pass
    return max(score_values or [0.01])


def _fallback_context_entry(document, raw_score):
    metadata = getattr(document, "metadata", {}) or {}
    score = max(_document_fallback_score(document, raw_score), 0.01)
    keyword_score = _clamp_context_score(float(metadata.get("keyword_score", 0.0) or 0.0))
    lexical_score = int(metadata.get("lexical_score", 0) or 0)
    vector_similarity = max(
        _clamp_context_score(float(metadata.get("vector_similarity", 0.0) or 0.0)),
        _clamp_context_score(float(metadata.get("normalized_vector_score", 0.0) or 0.0)),
        _clamp_context_score(float(raw_score or 0.0)),
    )
    semantic_similarity = max(
        score,
        vector_similarity,
    )
    return {
        "document": document,
        "raw_score": raw_score,
        "combined_score": score,
        "combined_relevance": score,
        "final_context_score": score,
        "final_score": score,
        "selection_score": score,
        "rerank_score": score,
        "similarity": score,
        "score": score,
        "base_similarity": score,
        "hybrid_score": score,
        "semantic_similarity": semantic_similarity,
        "vector_similarity": vector_similarity,
        "keyword_score": keyword_score,
        "lexical_score": lexical_score,
        "keyword_hit_count": 0,
        "section_penalty": 0.0,
        "priority_keyword_boost": 0.0,
        "hybrid_seed_score": float(metadata.get("hybrid_seed_score", 0.0) or 0.0),
        "normalized_bm25_score": float(metadata.get("normalized_bm25_score", 0.0) or 0.0),
        "hybrid_rrf_score": float(metadata.get("hybrid_rrf_score", 0.0) or 0.0),
        "title_boost": float(metadata.get("title_boost", 0.0) or 0.0),
        "exact_query_term_hits": int(metadata.get("exact_query_term_hits", 0) or 0),
        "exact_phrase_hits": int(metadata.get("exact_phrase_hits", 0) or 0),
        "policy_keyword_hits": int(metadata.get("policy_keyword_hits", 0) or 0),
        "context_completeness": float(metadata.get("context_completeness", 0.0) or 0.0),
        "retrieval_channels": tuple(metadata.get("retrieval_channels") or ()),
        "matched_policy_domains": tuple(metadata.get("matched_policy_domains") or ()),
        "protected": bool(score >= 0.7),
        "penalty": 0.0,
        "deduplicated": False,
        "diversity_score": 0.0,
    }


def _context_log_payload(entries, *, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    payload = []
    for entry in list(entries or [])[:limit]:
        document = entry["document"] if isinstance(entry, dict) else entry
        metadata = getattr(document, "metadata", {}) or {}
        payload.append(
            {
                "document_id": normalize_document_id(metadata.get("document_id")),
                "page": metadata.get("page"),
                "score": round(
                    float(
                        (_effective_context_score(entry) if isinstance(entry, dict) else _document_fallback_score(document, None))
                        or 0.0
                    ),
                    4,
                ),
                "preview": " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:150],
            }
        )
    return payload


def _fallback_context_entries_from_matches(question: str, matches, *, limit: int = MIN_CONTEXT_CHUNKS):
    match_list = _dedupe_quality_candidates(list(matches or [])[:MAX_CANDIDATES_BEFORE_SCORING])
    fallback_entries = [
        _fallback_context_entry(document, raw_score)
        for document, raw_score in match_list
        if document is not None and str(getattr(document, "page_content", "") or "").strip()
    ]
    fallback_entries = _prefer_unique_documents(fallback_entries, limit=min(limit, len(fallback_entries)))
    if fallback_entries:
        log_event(
            "CONTEXT_RAW_CHUNK_FALLBACK",
            question=str(question or "")[:200],
            fallback_count=len(fallback_entries),
            final_context_sent_to_llm=_context_log_payload(fallback_entries),
        )
    return fallback_entries


def _ensure_minimum_context_entries(
    question: str,
    selected_entries,
    ranked_entries,
    matches,
    *,
    semantic_threshold: float,
):
    selected_entries = list(selected_entries or [])
    ranked_entries = list(ranked_entries or [])
    match_list = list(matches or [])
    available_count = len(_dedupe_quality_candidates(match_list)) if match_list else len(ranked_entries)
    target_count = min(MIN_CONTEXT_CHUNKS, max(len(selected_entries), available_count))
    if len(selected_entries) >= target_count:
        return selected_entries

    selected_keys = {
        _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        for entry in selected_entries
    }
    fallback_pool = sorted(ranked_entries, key=_final_entry_sort_key, reverse=True)
    fallback_pool.extend(
        entry
        for entry in _fallback_context_entries_from_matches(
            question,
            match_list,
            limit=MAX_CANDIDATES_BEFORE_SCORING,
        )
        if (_normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])) not in selected_keys
    )
    fallback_pool, _fallback_page_info = collapse_page_items(
        fallback_pool,
        document_getter=lambda entry: entry["document"],
        score_getter=_effective_context_score,
    )
    fallback_pool, _fallback_dedupe_info = collapse_items(
        fallback_pool,
        document_getter=lambda entry: entry["document"],
        score_getter=_effective_context_score,
    )
    fallback_pool = sorted(fallback_pool, key=_final_entry_sort_key, reverse=True)

    added_entries = []
    for entry in fallback_pool:
        chunk_key = _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        if chunk_key in selected_keys:
            continue
        selected_keys.add(chunk_key)
        selected_entries.append(entry)
        added_entries.append(entry)
        if len(selected_entries) >= target_count:
            break

    if added_entries:
        log_event(
            "MIN_CONTEXT_FALLBACK_ADDED",
            question=str(question or "")[:200],
            semantic_threshold=round(float(semantic_threshold or 0.0), 4),
            target_count=target_count,
            added_count=len(added_entries),
            final_context_sent_to_llm=_context_log_payload(selected_entries),
        )
    return selected_entries


def _select_final_context_entries(
    question: str,
    matches,
    *,
    strict_scope: bool = False,
    skip_all_strict_filters: bool = False,
):
    profile = build_query_profile(question)
    keywords = _keyword_terms(profile)
    expects_security_principles = query_requests_security_principles(profile)
    dynamic_top_k, query_intent = _resolve_dynamic_top_k(question, profile)
    final_context_limit = max(1, min(int(config.FINAL_CONTEXT_CHUNKS), dynamic_top_k))
    match_list = list(matches or [])
    candidate_entries = _candidate_entries_from_matches(match_list)
    reused_ranked_entries = bool(candidate_entries)
    if not candidate_entries:
        candidate_entries = scored_candidate_entries(
            question,
            match_list,
            strict_scope=strict_scope,
            apply_rerank=True,
        )
    else:
        log_event(
            "FINAL_CONTEXT_REUSED_RANKING",
            question=question[:200],
            candidate_count=len(candidate_entries),
        )
    candidate_entries = _suppress_semantic_duplicate_entries(candidate_entries)
    if not candidate_entries:
        fallback_entries = _fallback_context_entries_from_matches(
            question,
            match_list,
            limit=MIN_CONTEXT_CHUNKS,
        )
        if fallback_entries:
            log_event(
                "FINAL_CONTEXT_SCORING_FALLBACK",
                question=question[:200],
                reason="scored_candidate_entries_empty_using_top_retrieved_chunks",
                final_selected_count=len(fallback_entries),
                final_context_sent_to_llm=_context_log_payload(fallback_entries),
            )
        return fallback_entries

    anchor_entry = max(
        candidate_entries,
        key=lambda item: float(item.get("final_score", item.get("combined_relevance", item.get("similarity", 0.0))) or 0.0),
    )
    coherent_documents, rejected_documents = select_semantic_cluster(
        question,
        [entry["document"] for entry in candidate_entries],
        limit=max(len(candidate_entries), final_context_limit),
        anchor_document=anchor_entry["document"],
        strict_intent=True,
    )
    allowed_chunk_ids = {
        _normalized_chunk_id(document) or candidate_key(document)
        for document in coherent_documents
    }
    if rejected_documents:
        log_event(
            "SEMANTIC_GROUP_REJECT",
            question=question[:200],
            rejected_chunks=rejected_documents[: min(10, len(rejected_documents))],
            reused_ranked_entries=reused_ranked_entries,
        )
>>>>>>> theirs

    ranked_entries = []
    for entry in candidate_entries:
        document = entry["document"]
<<<<<<< ours
        page_text = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()
        updated_entry = dict(entry)
        updated_entry["keyword_hit_count"] = _keyword_hit_count(page_text, keywords) if page_text else 0
        updated_entry["semantic_similarity"] = (
            semantic_similarity(profile.get("vector_query") or question, page_text)
            if page_text
            else 0.0
=======
        chunk_key = _normalized_chunk_id(document) or candidate_key(document)
        if allowed_chunk_ids and chunk_key not in allowed_chunk_ids:
            continue
        page_text = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()
        updated_entry = _normalize_context_entry(dict(entry))
        updated_entry["keyword_hit_count"] = _keyword_hit_count(page_text, keywords) if page_text else 0
        if updated_entry.get("domain_keyword_boost") is None:
            updated_entry["domain_keyword_boost"] = entry_domain_keyword_boost(updated_entry, profile=profile)
        expected_term_matches = entry_security_principle_matches(updated_entry) if expects_security_principles else ()
        updated_entry["expected_term_matches"] = expected_term_matches
        updated_entry["expected_term_match_count"] = len(expected_term_matches)
        question_semantic_similarity = float(
            entry.get("question_semantic_similarity")
            or question_chunk_similarity(question, document)
            or 0.0
        )
        updated_entry["question_semantic_similarity"] = question_semantic_similarity
        updated_entry["semantic_similarity"] = max(
            float(entry.get("vector_similarity", 0.0) or 0.0),
            question_semantic_similarity,
>>>>>>> theirs
        )
        updated_entry["combined_score"] = _entry_combined_score(updated_entry)
        updated_entry["priority_keyword_boost"] = _priority_keyword_boost_for_entry(updated_entry, profile)
        updated_entry["section_penalty"] = float(
            updated_entry.get("section_penalty", entry_section_penalty(updated_entry, profile=profile)) or 0.0
        )
<<<<<<< ours
=======
        updated_entry["protected"] = bool(updated_entry.get("protected", False) or updated_entry["final_score"] >= 0.7)
        updated_entry["penalty"] = _safe_context_score(updated_entry.get("penalty", 0.0))
>>>>>>> theirs
        updated_entry["final_context_score"] = _clamp_context_score(float(updated_entry["combined_score"] or 0.0))
        ranked_entries.append(updated_entry)

    semantic_threshold = _adaptive_semantic_threshold(ranked_entries)
    log_event(
        "FINAL_CONTEXT_SCORE_CANDIDATES",
        question=question[:200],
        candidate_count=len(ranked_entries),
        semantic_threshold=round(semantic_threshold, 4),
        best_combined_score=_best_combined_score(ranked_entries),
    )
<<<<<<< ours

    def context_relevance(entry) -> float:
        return _clamp_context_score(
            (0.75 * float(entry.get("final_context_score", entry.get("combined_score", 0.0)) or 0.0))
            + (0.25 * float(entry.get("semantic_similarity", 0.0) or 0.0))
        )

    filtered_entries = []
    for entry in sorted(ranked_entries, key=_final_entry_sort_key, reverse=True):
=======
    ranked_entries_sorted = sorted(ranked_entries, key=_final_entry_sort_key, reverse=True)
    best_expected_rank = next(
        (
            index
            for index, entry in enumerate(ranked_entries_sorted)
            if int(entry.get("expected_term_match_count", 0) or 0) > 0
        ),
        None,
    )
    correct_answer_chunk_present = best_expected_rank is not None
    ranked_low = bool(correct_answer_chunk_present and int(best_expected_rank) >= final_context_limit)
    if correct_answer_chunk_present and ranked_low:
        log_event(
            "CONTEXT_QUALITY_FAILURE",
            question=question[:200],
            failure="ranking_issue",
            expected_chunk_rank=int(best_expected_rank) + 1,
        )

    def context_relevance(entry) -> float:
        fcs = _effective_context_score(entry)
        sem = float(entry.get("semantic_similarity", 0.0) or 0.0)
        exact_match_signal = min(
            0.12,
            float(entry.get("exact_match_signal", entry.get("exact_phrase_bonus", 0.0)) or 0.0) * 0.12,
        )
        density_score = min(0.08, float(entry.get("relevance_density", 0.0) or 0.0))
        return _clamp_context_score(
            (0.70 * fcs) + (0.22 * sem) + exact_match_signal + density_score
        )

    def merge_protected_entries(entries, protected_entries, limit):
        if not protected_entries:
            return list(entries or [])[:limit]

        merged_entries = []
        merged_keys = set()

        def add_entry(item) -> bool:
            chunk_key = _normalized_chunk_id(item["document"]) or candidate_key(item["document"])
            if chunk_key in merged_keys:
                return False
            merged_keys.add(chunk_key)
            merged_entries.append(item)
            return True

        for item in sorted(protected_entries, key=_final_entry_sort_key, reverse=True):
            add_entry(item)
        for item in list(entries or []):
            add_entry(item)
        return merged_entries[:limit]

    filtered_entries = []
    anchor_document = ranked_entries_sorted[0]["document"] if ranked_entries_sorted else None
    for entry in ranked_entries_sorted:
>>>>>>> theirs
        document = entry["document"]
        page_text = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()
        if not page_text:
            _log_final_context_removal(
                question,
                entry,
                reason="empty_text",
                semantic_threshold=semantic_threshold,
            )
            continue

<<<<<<< ours
        if keywords and int(entry.get("keyword_hit_count", 0) or 0) <= 0:
            _log_final_context_removal(
                question,
                entry,
                reason="keyword_miss",
=======
        relevance_density = float(entry.get("relevance_density", 0.0) or 0.0)
        if (
            not skip_all_strict_filters
            and not bool(entry.get("protected", False))
            and relevance_density < float(config.RELEVANCE_DENSITY_MIN)
            and not _entry_has_exact_query_terms(entry, profile)
        ):
            _log_final_context_removal(
                question,
                entry,
                reason="low_relevance_density",
>>>>>>> theirs
                semantic_threshold=semantic_threshold,
            )
            continue

<<<<<<< ours
        if float(entry.get("semantic_similarity", 0.0) or 0.0) < semantic_threshold:
            _log_final_context_removal(
                question,
                entry,
                reason="semantic_below_threshold",
                semantic_threshold=semantic_threshold,
            )
            continue

        filtered_entries.append(entry)

    deduped_filtered_entries, filtered_dedupe_info = collapse_items(
=======
        # SOFT PENALTY instead of hard drop for keyword miss.
        # Keeps the chunk but demotes it so keyword-matching chunks rank higher.
        if (
            not skip_all_strict_filters
            and not bool(entry.get("protected", False))
            and keywords
            and int(entry.get("keyword_hit_count", 0) or 0) <= 0
            and float(entry.get("combined_score", 0.0) or 0.0) < 0.5
        ):
            entry["penalty"] = _entry_penalty(entry) + 0.1
            _log_final_context_removal(
                question,
                entry,
                reason="keyword_miss_soft_penalty",
                semantic_threshold=semantic_threshold,
            )
            # Still keep — do NOT continue

        # SOFT THRESHOLD: Only drop if well below (60% of adaptive threshold).
        # Marginal chunks (between 60-100% of threshold) are kept with penalty.
        hard_floor = semantic_threshold * 0.6
        entry_semantic = float(entry.get("semantic_similarity", 0.0) or 0.0)
        if (
            not skip_all_strict_filters
            and not bool(entry.get("protected", False))
            and entry_semantic < hard_floor
        ):
            entry["penalty"] = _entry_penalty(entry) + 0.1
            _log_final_context_removal(
                question,
                entry,
                reason="semantic_well_below_threshold_soft_penalty",
                semantic_threshold=semantic_threshold,
            )
        elif (
            not skip_all_strict_filters
            and not bool(entry.get("protected", False))
            and entry_semantic < semantic_threshold
        ):
            # Marginal — apply small penalty but keep
            entry["penalty"] = _entry_penalty(entry) + 0.1

        if (
            not skip_all_strict_filters
            and anchor_document is not None
            and document is not anchor_document
            and not same_page_or_section(anchor_document, document)
            and semantic_chunk_similarity(anchor_document, document) < float(config.SEMANTIC_CHUNK_GROUP_SIMILARITY)
        ):
            anchor_document_id = normalize_document_id((getattr(anchor_document, "metadata", {}) or {}).get("document_id"))
            document_id = normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))
            same_document = bool(anchor_document_id and document_id and anchor_document_id == document_id)
            if (
                same_document
                and _entry_has_exact_query_terms(entry, profile)
                and relevance_density >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
                and float(entry.get("question_semantic_similarity", 0.0) or 0.0) >= max(0.5, semantic_threshold - 0.1)
            ):
                penalty = _entry_penalty(entry) + 0.08
                entry["penalty"] = penalty
                _log_final_context_soft_penalty(
                    question,
                    entry,
                    reason="semantic_cluster_mismatch",
                    semantic_threshold=semantic_threshold,
                    penalty=penalty,
                )
            else:
                _log_final_context_removal(
                    question,
                    entry,
                    reason="semantic_cluster_mismatch",
                    semantic_threshold=semantic_threshold,
                )
                continue

        filtered_entries.append(entry)

    # GUARANTEED MINIMUM: If filtering removed everything but we have ranked candidates,
    # use top-3 ranked_entries directly. This is the critical fix — the LLM must always
    # receive context when the retrieval pipeline found documents.
    if not filtered_entries and ranked_entries:
        filtered_entries = [
            entry
            for entry in ranked_entries_sorted
            if (
                float(entry.get("semantic_similarity", 0.0) or 0.0) >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
                and float(entry.get("relevance_density", 0.0) or 0.0) >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
            )
        ][:final_context_limit]
        if not filtered_entries and ranked_entries_sorted:
            filtered_entries = [ranked_entries_sorted[0]]
        log_event(
            "CONTEXT_FILTER_BYPASSED",
            question=question[:200],
            semantic_threshold=round(semantic_threshold, 4),
            bypassed_count=len(filtered_entries),
            reason="all_entries_filtered_using_top_ranked_fallback",
        )

    page_deduped_entries, page_dedupe_info = collapse_page_items(
>>>>>>> theirs
        filtered_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=context_relevance,
    )
<<<<<<< ours
    for entry in deduped_filtered_entries:
        entry["deduplicated"] = bool(entry.get("deduplicated", False) or filtered_dedupe_info.get("deduplicated"))
=======
    deduped_filtered_entries, filtered_dedupe_info = collapse_items(
        page_deduped_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=context_relevance,
    )
    for entry in deduped_filtered_entries:
        entry["deduplicated"] = bool(
            entry.get("deduplicated", False)
            or page_dedupe_info.get("deduplicated")
            or filtered_dedupe_info.get("deduplicated")
        )
>>>>>>> theirs

    min_diverse_count = min(len(deduped_filtered_entries), config.MIN_DIVERSE_CHUNKS)
    best_context_relevance = max((context_relevance(entry) for entry in deduped_filtered_entries), default=0.0)
    competitive_floor = best_context_relevance * 0.85
<<<<<<< ours
    competitive_entries = [
        entry
        for entry in deduped_filtered_entries
        if context_relevance(entry) >= competitive_floor
    ]
    selection_pool = competitive_entries if len(competitive_entries) >= min_diverse_count else deduped_filtered_entries
    target_count = min(len(selection_pool), config.FINAL_CONTEXT_CHUNKS)
    selected_entries = select_diverse_items(
        selection_pool,
        document_getter=lambda entry: entry["document"],
        relevance_getter=context_relevance,
        max_results=target_count,
        min_results=min_diverse_count,
    ) if selection_pool else []
=======
    if skip_all_strict_filters:
        selection_pool = list(deduped_filtered_entries)
    else:
        competitive_entries = [
            entry
            for entry in deduped_filtered_entries
            if bool(entry.get("protected", False)) or context_relevance(entry) >= competitive_floor
        ]
        selection_pool = competitive_entries if len(competitive_entries) >= min_diverse_count else deduped_filtered_entries
    protected_selection_entries = [
        entry
        for entry in selection_pool
        if bool(entry.get("protected", False))
    ]
    target_count = min(len(selection_pool), final_context_limit)
    selected_entries = _select_context_entries(
        selection_pool,
        limit=target_count,
        relevance_getter=context_relevance,
        question=question,
    ) if selection_pool else []
    selected_entries = merge_protected_entries(
        selected_entries,
        protected_selection_entries,
        final_context_limit,
    )
>>>>>>> theirs

    needs_recovery = (
        not selected_entries
        or (
<<<<<<< ours
=======
            not skip_all_strict_filters
            and
>>>>>>> theirs
            len(selected_entries) < min(config.MIN_DIVERSE_CHUNKS, len(ranked_entries))
            and len(ranked_entries) > len(selected_entries)
        )
    )
    if needs_recovery:
<<<<<<< ours
        fallback_pool, fallback_dedupe_info = collapse_items(
=======
        fallback_page_entries, fallback_page_info = collapse_page_items(
>>>>>>> theirs
            ranked_entries,
            document_getter=lambda entry: entry["document"],
            score_getter=context_relevance,
        )
<<<<<<< ours
        for entry in fallback_pool:
            entry["deduplicated"] = bool(entry.get("deduplicated", False) or fallback_dedupe_info.get("deduplicated"))
        fallback_entries = select_diverse_items(
            fallback_pool,
            document_getter=lambda entry: entry["document"],
            relevance_getter=context_relevance,
            max_results=min(len(fallback_pool), config.FINAL_CONTEXT_CHUNKS),
            min_results=min(len(fallback_pool), config.MIN_DIVERSE_CHUNKS),
        ) if fallback_pool else []
=======
        fallback_pool, fallback_dedupe_info = collapse_items(
            fallback_page_entries,
            document_getter=lambda entry: entry["document"],
            score_getter=context_relevance,
        )
        fallback_pool = [
            entry
            for entry in fallback_pool
            if bool(entry.get("protected", False))
            or (
                float(entry.get("semantic_similarity", 0.0) or 0.0) >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
                and float(entry.get("relevance_density", 0.0) or 0.0) >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
            )
        ] or list(fallback_pool[:1])
        for entry in fallback_pool:
            entry["deduplicated"] = bool(
                entry.get("deduplicated", False)
                or fallback_page_info.get("deduplicated")
                or fallback_dedupe_info.get("deduplicated")
            )
        fallback_protected_entries = [
            entry
            for entry in fallback_pool
            if bool(entry.get("protected", False))
        ]
        fallback_entries = _select_context_entries(
            fallback_pool,
            limit=min(len(fallback_pool), final_context_limit),
            relevance_getter=context_relevance,
            question=question,
        ) if fallback_pool else []
        fallback_entries = merge_protected_entries(
            fallback_entries,
            fallback_protected_entries,
            final_context_limit,
        )
>>>>>>> theirs
        if fallback_entries and len(fallback_entries) >= len(selected_entries):
            selected_entries = fallback_entries
            log_event(
                "FINAL_CONTEXT_FALLBACK",
                question=question[:200],
                semantic_threshold=round(semantic_threshold, 4),
                fallback_chunk_ids=[_normalized_chunk_id(entry["document"]) for entry in fallback_entries],
                best_combined_score=_best_combined_score(fallback_entries),
                reason="low_diversity_or_empty_filtered_pool",
            )

<<<<<<< ours
=======
    selected_entries = _ensure_minimum_context_entries(
        question,
        selected_entries,
        ranked_entries,
        match_list,
        semantic_threshold=semantic_threshold,
    )
    selected_entries = list(selected_entries[:final_context_limit])

>>>>>>> theirs
    selected_chunk_keys = {
        _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        for entry in selected_entries
    }
    for entry in deduped_filtered_entries:
        chunk_key = _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        if chunk_key not in selected_chunk_keys:
            _log_final_context_removal(
                question,
                entry,
                reason="context_limit",
                semantic_threshold=semantic_threshold,
            )

<<<<<<< ours
    if selected_entries:
=======
    # DEBUG: Log the final context that will be sent to LLM
    if selected_entries:
        context_quality_entries = list(selected_entries[:final_context_limit])
        contains_expected_terms = any(
            "confidentiality" in str(getattr(entry["document"], "page_content", "") or "").lower()
            or "integrity" in str(getattr(entry["document"], "page_content", "") or "").lower()
            or "availability" in str(getattr(entry["document"], "page_content", "") or "").lower()
            for entry in context_quality_entries
        )
        log_event(
            "CONTEXT_QUALITY",
            top_chunks=[
                {
                    "page": (entry["document"].metadata or {}).get("page"),
                    "score": round(_effective_context_score(entry), 4),
                }
                for entry in context_quality_entries
            ],
            contains_expected_terms=contains_expected_terms,
        )
        context_contains_irrelevant_high_score_chunks = bool(
            correct_answer_chunk_present and not contains_expected_terms and context_quality_entries
        )
        if context_contains_irrelevant_high_score_chunks:
            log_event(
                "CONTEXT_QUALITY_FAILURE",
                question=question[:200],
                failure="context_pollution",
                top_chunk_pages=[(entry["document"].metadata or {}).get("page") for entry in context_quality_entries],
            )
>>>>>>> theirs
        log_event(
            "FINAL_CONTEXT_SELECTION",
            deduplicated=bool(any(entry.get("deduplicated") for entry in selected_entries)),
            question=question[:200],
<<<<<<< ours
=======
            candidates_before_filtering=len(ranked_entries),
            candidates_after_filtering=len(filtered_entries),
            final_selected_count=len(selected_entries),
>>>>>>> theirs
            final_selected_docs=[
                {
                    "document_id": normalize_document_id((entry["document"].metadata or {}).get("document_id")),
                    "page": (entry["document"].metadata or {}).get("page"),
                    "chunk_id": _normalized_chunk_id(entry["document"]),
<<<<<<< ours
                    "score": round(float(entry.get("final_context_score", entry.get("combined_score", 0.0)) or 0.0), 4),
                    "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
                    "deduplicated": bool(entry.get("deduplicated", False)),
=======
                    "score": round(_effective_context_score(entry), 4),
                    "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
                    "deduplicated": bool(entry.get("deduplicated", False)),
                    "preview": " ".join(str(getattr(entry["document"], "page_content", "") or "").split()).strip()[:150],
>>>>>>> theirs
                }
                for entry in selected_entries
            ],
        )
        return selected_entries

<<<<<<< ours
    fallback_entries, fallback_dedupe_info = collapse_items(
=======
    # Last-resort fallback: use ranked_entries directly if everything else failed
    if ranked_entries:
        last_resort = [
            sorted(
                ranked_entries,
                key=lambda item: _safe_context_score(item.get("final_score", 0.0)),
                reverse=True,
            )[0]
        ]
        log_event(
            "FINAL_CONTEXT_LAST_RESORT",
            question=question[:200],
            semantic_threshold=round(semantic_threshold, 4),
            fallback_chunk_ids=[_normalized_chunk_id(entry["document"]) for entry in last_resort],
            best_combined_score=_best_combined_score(last_resort),
            reason="all_selection_paths_empty",
        )
        return last_resort

    fallback_page_entries, fallback_page_info = collapse_page_items(
>>>>>>> theirs
        ranked_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=context_relevance,
    )
<<<<<<< ours
    for entry in fallback_entries:
        entry["deduplicated"] = bool(entry.get("deduplicated", False) or fallback_dedupe_info.get("deduplicated"))
    fallback_entries = select_diverse_items(
        fallback_entries,
        document_getter=lambda entry: entry["document"],
        relevance_getter=context_relevance,
        max_results=min(len(fallback_entries), config.FINAL_CONTEXT_CHUNKS),
        min_results=min(len(fallback_entries), config.MIN_DIVERSE_CHUNKS),
    ) if fallback_entries else []
=======
    fallback_entries, fallback_dedupe_info = collapse_items(
        fallback_page_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=context_relevance,
    )
    for entry in fallback_entries:
        entry["deduplicated"] = bool(
            entry.get("deduplicated", False)
            or fallback_page_info.get("deduplicated")
            or fallback_dedupe_info.get("deduplicated")
        )
    fallback_protected_entries = [
        entry
        for entry in fallback_entries
        if bool(entry.get("protected", False))
    ]
    fallback_entries = _select_context_entries(
        fallback_entries,
        limit=min(len(fallback_entries), final_context_limit),
        relevance_getter=context_relevance,
        question=question,
    ) if fallback_entries else []
    fallback_entries = merge_protected_entries(
        fallback_entries,
        fallback_protected_entries,
        final_context_limit,
    )
>>>>>>> theirs
    if fallback_entries:
        log_event(
            "FINAL_CONTEXT_FALLBACK",
            question=question[:200],
            semantic_threshold=round(semantic_threshold, 4),
            fallback_chunk_ids=[_normalized_chunk_id(entry["document"]) for entry in fallback_entries],
            best_combined_score=_best_combined_score(fallback_entries),
            reason="filtered_context_empty",
        )
        log_event(
            "FINAL_CONTEXT_SELECTION",
            question=question[:200],
<<<<<<< ours
=======
            candidates_before_filtering=len(ranked_entries),
            candidates_after_filtering=0,
            final_selected_count=len(fallback_entries),
>>>>>>> theirs
            final_selected_docs=[
                {
                    "document_id": normalize_document_id((entry["document"].metadata or {}).get("document_id")),
                    "page": (entry["document"].metadata or {}).get("page"),
                    "chunk_id": _normalized_chunk_id(entry["document"]),
<<<<<<< ours
                    "score": round(float(entry.get("final_context_score", entry.get("combined_score", 0.0)) or 0.0), 4),
                    "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
                    "deduplicated": bool(entry.get("deduplicated", False)),
=======
                    "score": round(_effective_context_score(entry), 4),
                    "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
                    "deduplicated": bool(entry.get("deduplicated", False)),
                    "preview": " ".join(str(getattr(entry["document"], "page_content", "") or "").split()).strip()[:150],
>>>>>>> theirs
                }
                for entry in fallback_entries
            ],
        )
    return fallback_entries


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

<<<<<<< ours
    return [
=======
    cache_key = f"document_snapshot_candidates:{normalized_document_id}"
    cache_miss = cache_miss_sentinel()
    cached_value = get_cached(cache_key, cache_miss)
    if cached_value is not cache_miss:
        return list(cached_value)

    candidates = [
>>>>>>> theirs
        (document, None)
        for document in get_vector_documents_snapshot()
        if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) == normalized_document_id
    ]
<<<<<<< ours
=======
    set_cached(cache_key, tuple(candidates))
    return candidates
>>>>>>> theirs


def _select_diverse_candidates(question: str, candidates, *, min_chunks: int, max_chunks: int):
    profile = build_query_profile(question)
    ranked_entries = _rank_refinement_entries(question, candidates)
    if not ranked_entries:
        return []

    def refinement_relevance(entry) -> float:
        base_score = _clamp_context_score(_entry_ranking_score(entry))
        if _entry_has_exact_query_terms(entry, profile):
            base_score = _clamp_context_score(base_score + 0.08)
        focus_bonus = min(0.08, 0.02 * _entry_focus_match_count(entry, profile))
        return _clamp_context_score(base_score + focus_bonus)

    deduped_entries, dedupe_info = collapse_items(
        ranked_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=refinement_relevance,
    )
    for entry in deduped_entries:
        entry["deduplicated"] = bool(entry.get("deduplicated", False) or dedupe_info.get("deduplicated"))

    selected_entries = select_diverse_items(
        deduped_entries,
        document_getter=lambda entry: entry["document"],
        relevance_getter=refinement_relevance,
        max_results=min(len(deduped_entries), max_chunks),
        min_results=min(len(deduped_entries), min_chunks),
    )
    return [(entry["document"], entry["raw_score"]) for entry in selected_entries[:max_chunks]]


<<<<<<< ours
def _best_effort_matches(question: str, *candidate_groups, strict_scope: bool = False):
=======
def _best_effort_matches(question: str, *candidate_groups, strict_scope: bool = False, top_k: int | None = None):
>>>>>>> theirs
    merged_candidates = [
        (document, score)
        for candidate_group in candidate_groups
        for document, score in (candidate_group or [])
        if document is not None
    ]
    if not merged_candidates:
        return []

<<<<<<< ours
=======
    result_limit = max(1, int(top_k or config.TOP_K_RESULTS))
>>>>>>> theirs
    ranked_entries = scored_candidate_entries(
        question,
        merged_candidates,
        strict_scope=strict_scope,
        apply_rerank=False,
    )
    if ranked_entries:
<<<<<<< ours
        return [(entry["document"], entry["raw_score"]) for entry in ranked_entries[:config.TOP_K_RESULTS]]
=======
        return [(entry["document"], entry["raw_score"]) for entry in ranked_entries[:result_limit]]
>>>>>>> theirs

    profile = build_query_profile(question)
    fallback_entries = []
    for document, raw_score in merged_candidates:
        entry = build_candidate_entry(profile, document, raw_score)
        if entry is not None:
            fallback_entries.append(entry)
<<<<<<< ours
    fallback_entries = filter_relevant_entries(fallback_entries)
=======
    filtered_fallback_entries = filter_relevant_entries(fallback_entries)
    fallback_entries = filtered_fallback_entries or sorted(
        fallback_entries,
        key=lambda item: (
            -float(item.get("combined_relevance", item.get("similarity", 0.0)) or 0.0),
            candidate_key(item["document"]),
        ),
    )[:3]
>>>>>>> theirs
    if fallback_entries:
        fallback_entries.sort(
            key=lambda item: (
                -float(item.get("similarity", 0.0)),
                float(item["raw_score"]) if item["raw_score"] is not None else 1_000_000.0,
                candidate_key(item["document"]),
            )
        )
<<<<<<< ours
        return [(entry["document"], entry["raw_score"]) for entry in fallback_entries[:config.TOP_K_RESULTS]]
=======
        return [(entry["document"], entry["raw_score"]) for entry in fallback_entries[:result_limit]]
>>>>>>> theirs

    lexical_candidates = [
        (document, score)
        for document, score in merged_candidates
        if score is None
    ]
<<<<<<< ours
    return list(lexical_candidates[:config.TOP_K_RESULTS])
=======
    return list(lexical_candidates[:result_limit])
>>>>>>> theirs


def _has_zero_vector_signal(question: str, candidates, *, strict_scope: bool = False) -> bool:
    entries = scored_candidate_entries(question, candidates, strict_scope=strict_scope, apply_rerank=False)
    if not entries:
        return False
    return all(float(entry.get("vector_similarity") or 0.0) <= 0.0 for entry in entries)


def _refine_final_matches(question: str, user_role: str, user_id: str, matches, tenant_id: str = "default"):
    profile = build_query_profile(question)
    deduped_matches = _dedupe_quality_candidates(matches)
    if not deduped_matches:
        return []

    ordered_document_ids = []
    for document, _score in deduped_matches:
        normalized_document_id = normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id"))
        if normalized_document_id and normalized_document_id not in ordered_document_ids:
            ordered_document_ids.append(normalized_document_id)

    refinement_candidates = list(deduped_matches)
    for normalized_document_id in ordered_document_ids[:MAX_REFINEMENT_DOCUMENTS]:
<<<<<<< ours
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
        if document_vector_candidates and not any(
            _document_focus_match_count(document, profile) > 0
            for document, _score in document_vector_candidates
        ):
            rescue_query = _focus_rescue_query(profile)
            if rescue_query and rescue_query.strip().lower() != question.strip().lower():
                focus_rescue_candidates = list(
                    vector_tier_candidates(
                        rescue_query,
                        "document",
                        user_role,
                        "my-document",
                        normalized_document_id,
                        user_id,
                        tenant_id=tenant_id,
                    )
                )
                if focus_rescue_candidates:
                    log_event(
                        "FOCUS_QUERY_RESCUE",
                        question=question[:200],
                        rescue_query=rescue_query[:200],
                        user_id=user_id,
                        document_id=normalized_document_id,
                        result_count=len(focus_rescue_candidates),
                    )
                    document_candidates.extend(focus_rescue_candidates)
        document_candidates.extend(document_vector_candidates)
        document_candidates.extend(_document_snapshot_candidates(normalized_document_id))
        document_candidates.extend(
            (document, score)
            for document, score in deduped_matches
            if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) == normalized_document_id
        )
=======
        document_candidates = [
            (document, score)
            for document, score in deduped_matches
            if normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")) == normalized_document_id
        ]
        seed_documents = [document for document, _score in document_candidates]
        gated_snapshot_candidates = []
        rejected_snapshot_candidates = []
        for candidate_document, candidate_score in _document_snapshot_candidates(normalized_document_id):
            if any(
                semantically_coherent_neighbor(
                    seed_document,
                    candidate_document,
                    threshold=float(config.REFINEMENT_SEMANTIC_SIMILARITY),
                )
                for seed_document in seed_documents
            ):
                gated_snapshot_candidates.append((candidate_document, candidate_score))
                continue
            rejected_snapshot_candidates.append(
                {
                    "document_id": chunk_document_id(candidate_document),
                    "page": chunk_page(candidate_document),
                    "chunk_id": chunk_identifier(candidate_document),
                    "reason": "refinement_semantic_mismatch",
                }
            )
        if rejected_snapshot_candidates:
            log_event(
                "REFINEMENT_REJECTED_CHUNKS",
                question=question[:200],
                rejected_chunks=rejected_snapshot_candidates[: min(10, len(rejected_snapshot_candidates))],
            )
        document_candidates.extend(gated_snapshot_candidates)
>>>>>>> theirs
        refinement_candidates.extend(
            _select_diverse_candidates(
                question,
                document_candidates,
                min_chunks=1,
                max_chunks=min(2, MAX_RETRIEVAL_CHUNKS),
            )
        )
        refinement_candidates = _dedupe_quality_candidates(refinement_candidates)

<<<<<<< ours
    reranked_entries = _rank_refinement_entries(question, refinement_candidates)
=======
    reranked_entries = _suppress_semantic_duplicate_entries(
        _rank_refinement_entries(question, refinement_candidates)
    )
>>>>>>> theirs
    prioritized_entries = []
    seen_refined_chunk_ids = set()

    def add_refined_entry(entry) -> bool:
        chunk_key = _normalized_chunk_id(entry["document"]) or candidate_key(entry["document"])
        if chunk_key in seen_refined_chunk_ids:
            return False
        seen_refined_chunk_ids.add(chunk_key)
        prioritized_entries.append(entry)
        return True

    protected_entries = [
        entry
        for entry in reranked_entries
        if _entry_focus_match_count(entry, profile) > 0
    ]
    protected_entries = sorted(
        protected_entries,
        key=lambda item: (
            -_entry_focus_match_count(item, profile),
            -(float(item.get("rerank_score", item.get("similarity", 0.0)) or 0.0) + _priority_keyword_boost_for_entry(item, profile)),
            -float(item.get("keyword_score", 0.0) or 0.0),
            candidate_key(item["document"]),
        ),
    )
    for entry in protected_entries:
        add_refined_entry(entry)
        if len(prioritized_entries) >= MAX_RETRIEVAL_CHUNKS:
            break

    for entry in reranked_entries:
        if add_refined_entry(entry) and len(prioritized_entries) >= MAX_RETRIEVAL_CHUNKS:
            break

    refined_matches = [
        (entry["document"], entry.get("raw_score"))
        for entry in prioritized_entries[:MAX_RETRIEVAL_CHUNKS]
    ]

    if len(refined_matches) < MIN_RETRIEVAL_CHUNKS:
        refined_matches = _select_diverse_candidates(
            question,
            refinement_candidates or deduped_matches,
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


<<<<<<< ours
=======
def _wait_for_vector_write_idle(question: str, *, scope: str, document_id: str, user_id: str) -> None:
    while vector_write_active():
        sleep_s = vector_write_pause_sleep_seconds()
        log_event(
            "RETRIEVAL_WAITING_FOR_VECTOR_WRITE",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            active_writes=vector_write_active_count(),
            sleep_s=sleep_s,
        )
        time.sleep(sleep_s)


def _retrieval_plan(scope: str, document_id: str) -> list[tuple[str, str, str]]:
    normalized_scope = str(scope or "").strip().lower()
    normalized_document_id = normalize_document_id(document_id)
    if normalized_scope == "my-document":
        return [("document", "my-document", normalized_document_id)]
    if normalized_scope == "personal":
        return [("personal", "personal", normalized_document_id)]
    if normalized_scope == "hybrid":
        return [
            ("personal", "personal", normalized_document_id),
            ("company", "company", ""),
        ]
    return [("company", "company", normalized_document_id)]


def _unique_matches(matches, *, limit: int) -> list[tuple[object, object]]:
    unique_matches = []
    seen_keys = set()
    for document, raw_score in list(matches or []):
        chunk_key = _normalized_chunk_id(document) or candidate_key(document)
        if chunk_key in seen_keys:
            continue
        seen_keys.add(chunk_key)
        unique_matches.append((document, raw_score))
        if len(unique_matches) >= limit:
            break
    return unique_matches


def _filter_retrievable_matches(matches, *, strict_document_id: str = "") -> list[tuple[object, object]]:
    active_document_ids = set(get_active_document_ids_snapshot())
    filtered_matches = []
    for document, raw_score in list(matches or []):
        metadata = getattr(document, "metadata", {}) or {}
        candidate_document_id = normalize_document_id(metadata.get("document_id"))
        if not candidate_document_id:
            continue
        if strict_document_id and candidate_document_id != strict_document_id:
            continue
        cached_record = get_cached_document_by_id(candidate_document_id)
        if cached_record is not None and not bool(getattr(cached_record, "retrievable", False)):
            continue
        if candidate_document_id not in active_document_ids:
            continue
        filtered_matches.append((document, raw_score))
    return filtered_matches


def _build_deterministic_entries(question: str, matches):
    entries = []
    for document, raw_score in _unique_matches(matches, limit=max(config.TOP_K_CANDIDATES, config.TOP_K_RESULTS, 12)):
        metadata = getattr(document, "metadata", {}) or {}
        vector_similarity = max(
            float(metadata.get("vector_similarity", 0.0) or 0.0),
            raw_score_relevance(raw_score) if raw_score is not None else 0.0,
        )
        question_similarity = float(question_chunk_similarity(question, document) or 0.0)
        relevance_density = float(metadata.get("relevance_density", 0.0) or 0.0)
        bm25_score = float(metadata.get("normalized_bm25_score", metadata.get("bm25_score", 0.0)) or 0.0)
        base_score = max(vector_similarity, question_similarity, bm25_score)
        entry = {
            "document": document,
            "raw_score": raw_score,
            "vector_similarity": max(0.0, min(1.0, vector_similarity)),
            "question_semantic_similarity": max(0.0, min(1.0, question_similarity)),
            "normalized_bm25_score": max(0.0, min(1.0, bm25_score)),
            "keyword_score": 0.0,
            "relevance_density": max(0.0, min(1.0, relevance_density)),
            "context_completeness": max(0.0, min(1.0, float(metadata.get("context_completeness", 0.0) or 0.0))),
            "combined_relevance": max(0.0, min(1.0, base_score)),
            "final_score": max(0.0, min(1.0, base_score)),
            "selection_score": max(0.0, min(1.0, base_score)),
            "rerank_score": max(0.0, min(1.0, base_score)),
            "similarity": max(0.0, min(1.0, base_score)),
            "score": max(0.0, min(1.0, base_score)),
            "deduplicated": False,
            "protected": False,
            "diversity_score": 0.0,
        }
        if isinstance(metadata, dict):
            metadata["final_score"] = entry["final_score"]
            metadata["score"] = entry["score"]
            metadata["question_semantic_similarity"] = entry["question_semantic_similarity"]
            metadata["vector_similarity"] = entry["vector_similarity"]
        entries.append(entry)
    return entries


def _rank_deterministic_entries(question: str, matches):
    entries = _build_deterministic_entries(question, matches)
    if not entries:
        return []
    reranked_entries = get_candidate_reranker().rerank_entries(
        question,
        entries,
        profile=build_query_profile(question),
    )
    return list(reranked_entries or entries)


def _select_deterministic_context_entries(question: str, matches, *, strict_scope: bool = False):
    ranked_entries = _rank_deterministic_entries(question, matches)
    if not ranked_entries:
        return []

    filtered_entries = []
    for entry in ranked_entries:
        document = entry["document"]
        page_text = " ".join(str(getattr(document, "page_content", "") or "").split()).strip()
        if not page_text:
            continue
        semantic_signal = max(
            float(entry.get("cross_encoder_score", 0.0) or 0.0),
            float(entry.get("question_semantic_similarity", 0.0) or 0.0),
            float(entry.get("vector_similarity", 0.0) or 0.0),
        )
        relevance_density = float(entry.get("relevance_density", 0.0) or 0.0)
        if not strict_scope and semantic_signal < float(config.MIN_SEMANTIC_RELEVANCE):
            continue
        if not strict_scope and relevance_density < float(config.RELEVANCE_DENSITY_RELAXED_MIN) and semantic_signal < 0.45:
            continue
        entry["final_context_score"] = semantic_signal
        filtered_entries.append(entry)

    page_entries, page_info = collapse_page_items(
        filtered_entries,
        document_getter=lambda item: item["document"],
        score_getter=lambda item: float(item.get("final_context_score", item.get("final_score", 0.0)) or 0.0),
    )
    deduped_entries, dedupe_info = collapse_items(
        page_entries,
        document_getter=lambda item: item["document"],
        score_getter=lambda item: float(item.get("final_context_score", item.get("final_score", 0.0)) or 0.0),
    )
    for entry in deduped_entries:
        entry["deduplicated"] = bool(
            entry.get("deduplicated", False)
            or page_info.get("deduplicated")
            or dedupe_info.get("deduplicated")
        )
    selected_entries = sorted(
        deduped_entries,
        key=lambda item: (
            -float(item.get("final_context_score", item.get("final_score", 0.0)) or 0.0),
            -float(item.get("cross_encoder_score", 0.0) or 0.0),
            candidate_key(item["document"]),
        ),
    )[: max(1, int(config.FINAL_CONTEXT_CHUNKS))]
    if selected_entries:
        log_event(
            "FINAL_CONTEXT_SELECTION",
            question=question[:200],
            final_selected_count=len(selected_entries),
            final_selected_docs=[
                {
                    "document_id": normalize_document_id((entry["document"].metadata or {}).get("document_id")),
                    "page": (entry["document"].metadata or {}).get("page"),
                    "chunk_id": _normalized_chunk_id(entry["document"]),
                    "score": round(float(entry.get("final_context_score", 0.0) or 0.0), 4),
                    "cross_encoder_score": round(float(entry.get("cross_encoder_score", 0.0) or 0.0), 4),
                    "vector_similarity": round(float(entry.get("vector_similarity", 0.0) or 0.0), 4),
                    "question_similarity": round(float(entry.get("question_semantic_similarity", 0.0) or 0.0), 4),
                    "preview": " ".join(str(getattr(entry["document"], "page_content", "") or "").split()).strip()[:150],
                }
                for entry in selected_entries
            ],
        )
    return selected_entries


>>>>>>> theirs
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
<<<<<<< ours
    return filtered_matches or list(matches or [])
=======
    return filtered_matches
>>>>>>> theirs


def _retrieve_documents_cached(
    question: str,
    user_role: str,
    scope: str,
    document_id: str,
    user_id: str,
    cache_version: int,
    tenant_id: str = "default",
):
<<<<<<< ours
    _ = cache_version
=======
    cache_key = (
        f"retrieve_documents:{str(question or '').strip().lower()}:{str(user_role or '').strip().lower()}:"
        f"{str(scope or '').strip().lower()}:{str(document_id or '').strip()}:{str(user_id or '').strip()}:"
        f"{str(tenant_id or 'default').strip()}:{int(cache_version or 0)}"
    )
    cache_miss = cache_miss_sentinel()
    cached_value = get_cached(cache_key, cache_miss)
    if cached_value is not cache_miss:
        cached_documents, cached_diagnostics = cached_value
        return tuple(cached_documents), dict(cached_diagnostics)
>>>>>>> theirs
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
<<<<<<< ours
=======
    retrieval_top_k = resolve_dynamic_top_k(question, profile)
>>>>>>> theirs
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
<<<<<<< ours

    def select_if_topic_match(matches, *, minimum_similarity: float = config.MIN_CANDIDATE_SIMILARITY):
        if has_sufficient_topic_match(question, matches, minimum_similarity=minimum_similarity):
            return list(matches[:config.TOP_K_RESULTS])
        return []

=======
    vector_ms = 0.0
    bm25_ms = 0.0
    rerank_ms = 0.0

    def select_if_topic_match(matches, *, minimum_similarity: float = config.MIN_CANDIDATE_SIMILARITY):
        if has_sufficient_topic_match(question, matches, minimum_similarity=minimum_similarity):
            return list(matches[:retrieval_top_k])
        return []

    def limit_matches(matches):
        return list(list(matches or [])[:retrieval_top_k])

>>>>>>> theirs
    def remember_matches(matches):
        nonlocal vector_search_called
        vector_search_called = True
        if matches:
            all_vector_matches.extend(list(matches))
        return matches

<<<<<<< ours
=======
    def timed_vector_tier_matches(tier_name: str, scope_value: str, search_document_id: str = ""):
        nonlocal vector_ms, bm25_ms, rerank_ms
        matches, stats = vector_tier_candidates(
            question,
            tier_name,
            user_role,
            scope_value,
            search_document_id,
            user_id,
            tenant_id=tenant_id,
            top_k=retrieval_top_k,
            include_stats=True,
        )
        vector_ms += float(stats.get("vector_ms") or 0.0)
        bm25_ms += float(stats.get("bm25_ms") or 0.0)
        rerank_ms += float(stats.get("rerank_ms") or 0.0)
        return matches

>>>>>>> theirs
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
<<<<<<< ours
                vector_tier_candidates(question, "company", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
=======
                timed_vector_tier_matches("company", scope_value, search_document_id)
>>>>>>> theirs
            )
            company_best_similarity = best_entry_similarity(
                scored_candidate_entries(
                    question,
                    company_matches,
                    strict_scope=bool(search_document_id),
                    apply_rerank=False,
                )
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
<<<<<<< ours
                    vector_tier_candidates(question, "company", user_role, scope_value, "", user_id, tenant_id=tenant_id)
=======
                    timed_vector_tier_matches("company", scope_value, "")
>>>>>>> theirs
                )
                company_best_similarity = best_entry_similarity(
                    scored_candidate_entries(question, company_matches, apply_rerank=False)
                )
                final_matches = select_if_topic_match(company_matches)
                if final_matches:
                    retrieval_path = "company"

            if not final_matches and collection_count > 0:
                search_path.append("collection")
                collection_matches = remember_matches(
<<<<<<< ours
                    vector_tier_candidates(question, "collection", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
=======
                    timed_vector_tier_matches("collection", scope_value, search_document_id)
>>>>>>> theirs
                )
                collection_best_similarity = best_entry_similarity(
                    scored_candidate_entries(question, collection_matches, apply_rerank=False)
                )
                final_matches = select_if_topic_match(collection_matches)
                if final_matches:
                    retrieval_path = "collection-fallback"
            if not final_matches:
                final_matches = _best_effort_matches(
                    question,
                    company_matches,
                    collection_matches,
                    strict_scope=bool(search_document_id),
<<<<<<< ours
=======
                    top_k=retrieval_top_k,
>>>>>>> theirs
                )
                if final_matches:
                    retrieval_path = "company-best-effort" if not search_document_id else "company-document-best-effort"
            return

        search_path.append("user")
        user_matches = remember_matches(
<<<<<<< ours
            vector_tier_candidates(question, "user", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
=======
            timed_vector_tier_matches("user", scope_value, search_document_id)
>>>>>>> theirs
        )
        user_best_similarity = best_entry_similarity(
            scored_candidate_entries(question, user_matches, apply_rerank=False)
        )
        user_doc_total = len({
            normalize_document_id(document.metadata.get("document_id"))
            for document, _score in user_matches
        })

        if has_sufficient_topic_match(question, user_matches, minimum_similarity=config.USER_TIER_SIMILARITY_THRESHOLD):
<<<<<<< ours
            final_matches = user_matches[:config.TOP_K_RESULTS]
=======
            final_matches = limit_matches(user_matches)
>>>>>>> theirs
            retrieval_path = "user-first"

        search_path.append("company")
        company_matches = remember_matches(
<<<<<<< ours
            vector_tier_candidates(question, "company", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
=======
            timed_vector_tier_matches("company", scope_value, search_document_id)
>>>>>>> theirs
        )
        company_best_similarity = best_entry_similarity(
            scored_candidate_entries(question, company_matches, apply_rerank=False)
        )
        company_doc_total = len({
            normalize_document_id(document.metadata.get("document_id"))
            for document, _score in company_matches
        })

        if not final_matches and has_sufficient_topic_match(question, company_matches):
<<<<<<< ours
            final_matches = company_matches[:config.TOP_K_RESULTS]
=======
            final_matches = limit_matches(company_matches)
>>>>>>> theirs
            retrieval_path = "company-second"

        if not final_matches and collection_count > 0:
            search_path.append("collection")
            collection_matches = remember_matches(
<<<<<<< ours
                vector_tier_candidates(question, "collection", user_role, scope_value, search_document_id, user_id, tenant_id=tenant_id)
=======
                timed_vector_tier_matches("collection", scope_value, search_document_id)
>>>>>>> theirs
            )
            collection_best_similarity = best_entry_similarity(
                scored_candidate_entries(question, collection_matches, apply_rerank=False)
            )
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
<<<<<<< ours
=======
                top_k=retrieval_top_k,
>>>>>>> theirs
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
<<<<<<< ours
                vector_tier_candidates(question, "document", user_role, scope, document_id, user_id, tenant_id=tenant_id)
=======
                timed_vector_tier_matches("document", scope, document_id)
>>>>>>> theirs
            )
            document_best_similarity = best_entry_similarity(
                scored_candidate_entries(question, document_matches, strict_scope=True, apply_rerank=False)
            )
            if document_matches:
                if select_if_topic_match(
                    document_matches,
                    minimum_similarity=config.DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD,
                ):
<<<<<<< ours
                    final_matches = document_matches[:config.TOP_K_RESULTS]
=======
                    final_matches = limit_matches(document_matches)
>>>>>>> theirs
                    retrieval_path = "document"
                else:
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
                        action="using_document_best_effort_before_global_fallback",
                    )
<<<<<<< ours
                    final_matches = _best_effort_matches(question, document_matches, strict_scope=True)
=======
                    final_matches = _best_effort_matches(question, document_matches, strict_scope=True, top_k=retrieval_top_k)
>>>>>>> theirs
                    if final_matches:
                        retrieval_path = "document-best-effort"
                    else:
                        retrieval_path = "document-empty-after-best-effort"
            else:
                log_event(
                    "DOCUMENT_SCOPE_NO_RESULTS",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    reason="no-document-match-strict-fallback",
                    action="falling_back_to_accessible_search",
                )
                retrieval_path = "document-empty"
            if not final_matches:
                log_event(
                    "STRICT_SCOPE_GLOBAL_FALLBACK",
                    question=question[:200],
                    scope=scope,
                    document_id=document_id,
                    user_id=user_id,
                    reason="strict_scope_failed",
                    action="search_accessible_documents",
                )
                search_accessible_documents("policy")
                retrieval_path = retrieval_path or "strict-scope-global-fallback"
        elif scope == "personal":
            # Personal mode: ONLY user's private documents — no fallback to company/collection
            search_path.append("personal")
            personal_matches = remember_matches(
<<<<<<< ours
                vector_tier_candidates(question, "personal", user_role, scope, document_id, user_id, tenant_id=tenant_id)
            )
            if personal_matches:
                final_matches = select_if_topic_match(personal_matches) or _best_effort_matches(
                    question, personal_matches, strict_scope=True
                ) or personal_matches[:config.TOP_K_RESULTS]
=======
                timed_vector_tier_matches("personal", scope, document_id)
            )
            if personal_matches:
                final_matches = select_if_topic_match(personal_matches) or _best_effort_matches(
                    question, personal_matches, strict_scope=True, top_k=retrieval_top_k
                ) or limit_matches(personal_matches)
>>>>>>> theirs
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
<<<<<<< ours
                vector_tier_candidates(question, "personal", user_role, "personal", document_id, user_id, tenant_id=tenant_id)
            )
            search_path.append("hybrid-company")
            company_matches_h = remember_matches(
                vector_tier_candidates(question, "company", user_role, "company", "", user_id, tenant_id=tenant_id)
=======
                timed_vector_tier_matches("personal", "personal", document_id)
            )
            search_path.append("hybrid-company")
            company_matches_h = remember_matches(
                timed_vector_tier_matches("company", "company", "")
>>>>>>> theirs
            )
            combined = list(personal_matches) + list(company_matches_h)
            if combined:
                final_matches = select_if_topic_match(combined) or _best_effort_matches(
<<<<<<< ours
                    question, combined, strict_scope=False
                ) or combined[:config.TOP_K_RESULTS]
=======
                    question, combined, strict_scope=False, top_k=retrieval_top_k
                ) or limit_matches(combined)
>>>>>>> theirs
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
<<<<<<< ours
            final_matches = list(user_matches[:config.TOP_K_RESULTS])
            retrieval_path = "user"
        elif company_vector_count > 0:
            final_matches = list(company_matches[:config.TOP_K_RESULTS])
            retrieval_path = "company"
        elif collection_vector_count > 0:
            final_matches = list(collection_matches[:config.TOP_K_RESULTS])
=======
            final_matches = limit_matches(user_matches)
            retrieval_path = "user"
        elif company_vector_count > 0:
            final_matches = limit_matches(company_matches)
            retrieval_path = "company"
        elif collection_vector_count > 0:
            final_matches = limit_matches(collection_matches)
>>>>>>> theirs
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
<<<<<<< ours
=======
            top_k=retrieval_top_k,
>>>>>>> theirs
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
            promoted_scores=candidate_similarity_payload(
                scored_candidate_entries(question, validated_matches, apply_rerank=False)
            ),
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
<<<<<<< ours
=======
            top_k=retrieval_top_k,
>>>>>>> theirs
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
<<<<<<< ours
=======
            top_k=retrieval_top_k,
>>>>>>> theirs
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
<<<<<<< ours
        )
        if not final_matches:
            final_matches = list(fallback_candidates)[:config.TOP_K_RESULTS]
        if final_matches:
            retrieval_path = f"{retrieval_path}-force-nonempty"

=======
            top_k=retrieval_top_k,
        )
        if not final_matches:
            final_matches = limit_matches(fallback_candidates)
        if final_matches:
            retrieval_path = f"{retrieval_path}-force-nonempty"

    final_matches = limit_matches(final_matches)
>>>>>>> theirs
    final_matches = _grounded_final_matches(question, final_matches)

    if final_matches and len(final_matches) < MIN_RETRIEVAL_CHUNKS:
        log_event(
<<<<<<< ours
            "INSUFFICIENT_CONTEXT_BLOCKED",
=======
            "INSUFFICIENT_CONTEXT_WARNING",
>>>>>>> theirs
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            path=retrieval_path,
            retrieved_chunks=len(final_matches),
            required_chunks=MIN_RETRIEVAL_CHUNKS,
<<<<<<< ours
        )
        retrieval_path = f"{retrieval_path}-insufficient-context"

    strict_scope = scope == "my-document"
    selected_entries = _select_final_context_entries(question, final_matches, strict_scope=strict_scope)
=======
            action="allow_grounded_answer",
        )

    strict_scope = scope == "my-document"
    retrieval_health = "unhealthy" if vector_result_count > 0 and not final_matches else "healthy"
    # FIX: skip strict filters only when retrieval is UNHEALTHY (recovery mode)
    # — when healthy, filters should apply normally to maintain quality.
    skip_all_strict_filters = retrieval_health == "unhealthy"
    selected_entries = _select_final_context_entries(
        question,
        final_matches,
        strict_scope=strict_scope,
        skip_all_strict_filters=skip_all_strict_filters,
    )
    if len(selected_entries) < MIN_CONTEXT_CHUNKS:
        selected_entries = _ensure_minimum_context_entries(
            question,
            selected_entries,
            selected_entries,
            list(final_matches or []) + list(all_vector_matches or []) + list(raw_vector_matches_snapshot or []),
            semantic_threshold=config.MIN_SEMANTIC_RELEVANCE,
        )
>>>>>>> theirs
    final_context_filtered_all = bool(final_matches) and not selected_entries
    if selected_entries:
        final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
        final_documents = [entry["document"] for entry in selected_entries]
    else:
        final_matches = []
        final_documents = []

    if final_context_filtered_all:
        log_event(
            "FINAL_CONTEXT_FILTERED_EMPTY",
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=user_id,
            path=retrieval_path,
            semantic_threshold=config.MIN_SEMANTIC_RELEVANCE,
        )

    best_combined_score = _best_combined_score(selected_entries)
    if len(final_documents) == 0 and not final_context_filtered_all:
        recovery_entries = selected_entries or scored_candidate_entries(
            question,
            raw_vector_matches_snapshot or all_vector_matches,
            strict_scope=strict_scope,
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
<<<<<<< ours
                )[:config.TOP_K_RESULTS]
            ]
            final_matches = _grounded_final_matches(question, final_matches)
            recovery_matches = list(final_matches)
            selected_entries = _select_final_context_entries(question, recovery_matches, strict_scope=strict_scope)
=======
                )[:retrieval_top_k]
            ]
            final_matches = _grounded_final_matches(question, final_matches)
            recovery_matches = list(final_matches)
            recovery_health = "unhealthy" if vector_result_count > 0 and not recovery_matches else "healthy"
            selected_entries = _select_final_context_entries(
                question,
                recovery_matches,
                strict_scope=strict_scope,
                skip_all_strict_filters=(recovery_health == "unhealthy"),
            )
>>>>>>> theirs
            if recovery_matches and not selected_entries:
                final_context_filtered_all = True
            final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
            final_documents = [entry["document"] for entry in selected_entries]
            best_combined_score = _best_combined_score(selected_entries)
    if vector_result_count > 0 and len(final_documents) == 0 and not final_context_filtered_all:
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
<<<<<<< ours
            )
            if not ranked_fallback:
                ranked_fallback = list(fallback_candidates)
            fallback_matches = list(ranked_fallback)[:config.TOP_K_RESULTS]
            selected_entries = _select_final_context_entries(question, fallback_matches, strict_scope=strict_scope)
=======
                top_k=retrieval_top_k,
            )
            if not ranked_fallback:
                ranked_fallback = list(fallback_candidates)
            fallback_matches = limit_matches(ranked_fallback)
            fallback_health = "unhealthy" if vector_result_count > 0 and not fallback_matches else "healthy"
            selected_entries = _select_final_context_entries(
                question,
                fallback_matches,
                strict_scope=strict_scope,
                skip_all_strict_filters=(fallback_health == "unhealthy"),
            )
>>>>>>> theirs
            if fallback_matches and not selected_entries:
                final_context_filtered_all = True
            final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
            final_documents = [entry["document"] for entry in selected_entries]
            best_combined_score = _best_combined_score(selected_entries)
            retrieval_path = f"{retrieval_path}-critical-fallback-topk"
    score_gate_threshold_passed = (
        bool(final_matches)
<<<<<<< ours
        and len(final_documents) >= MIN_RETRIEVAL_CHUNKS
        and has_sufficient_topic_match(question, final_matches)
    )
    if final_documents and not score_gate_threshold_passed:
        final_matches = list(final_matches[:config.TOP_K_RESULTS])
        final_matches = _grounded_final_matches(question, final_matches)
        score_gate_matches = list(final_matches)
        selected_entries = _select_final_context_entries(question, score_gate_matches, strict_scope=strict_scope)
=======
        and has_sufficient_topic_match(question, final_matches)
    )
    retrieval_health = "unhealthy" if vector_result_count > 0 and len(final_documents) == 0 else "healthy"
    # FIX: skip strict filters only in recovery (unhealthy) mode
    skip_all_strict_filters = retrieval_health == "unhealthy"
    if final_documents and not score_gate_threshold_passed and not skip_all_strict_filters:
        final_matches = limit_matches(final_matches)
        final_matches = _grounded_final_matches(question, final_matches)
        score_gate_matches = list(final_matches)
        selected_entries = _select_final_context_entries(
            question,
            score_gate_matches,
            strict_scope=strict_scope,
            skip_all_strict_filters=False,
        )
>>>>>>> theirs
        if score_gate_matches and not selected_entries:
            final_context_filtered_all = True
        final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
        final_documents = [entry["document"] for entry in selected_entries]
        best_combined_score = _best_combined_score(selected_entries)
<<<<<<< ours
    final_context_length = sum(len(document.page_content or "") for document in final_documents)
    if vector_result_count > 0 and len(final_documents) == 0 and not final_context_filtered_all:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
=======
    if len(final_documents) == 0:
        all_candidates = scored_candidate_entries(
            question,
            raw_vector_matches_snapshot or all_vector_matches or final_matches,
            strict_scope=strict_scope,
        )
        if all_candidates:
            selected_entries = sorted(
                all_candidates,
                key=lambda item: _safe_context_score(item.get("final_score", 0.0)),
                reverse=True,
            )[:3]
            final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
            final_documents = [entry["document"] for entry in selected_entries]
            best_combined_score = _best_combined_score(selected_entries)
            final_context_filtered_all = False
            retrieval_path = f"{retrieval_path}-final-score-fallback"
    final_context_length = sum(len(document.page_content or "") for document in final_documents)
    if vector_result_count > 0 and len(final_documents) == 0:
        emergency_entries = _fallback_context_entries_from_matches(
            question,
            raw_vector_matches_snapshot or all_vector_matches or final_matches,
            limit=MIN_CONTEXT_CHUNKS,
        )
        if emergency_entries:
            selected_entries = emergency_entries
            final_matches = [(entry["document"], entry.get("raw_score")) for entry in selected_entries]
            final_documents = [entry["document"] for entry in selected_entries]
            final_context_length = sum(len(document.page_content or "") for document in final_documents)
            final_context_filtered_all = False
            retrieval_path = f"{retrieval_path}-pre-llm-context-fallback"
            best_combined_score = _best_combined_score(selected_entries)
            log_event(
                "PRE_LLM_CONTEXT_FALLBACK",
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=user_id,
                final_selected_count=len(selected_entries),
                final_context_sent_to_llm=_context_log_payload(selected_entries),
            )
    if vector_result_count > 0 and len(final_documents) == 0 and not final_context_filtered_all:
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
    timing_payload = {
        "embedding_ms": 0.0,
        "vector_ms": round(float(vector_ms), 2),
        "bm25_ms": round(float(bm25_ms), 2),
        "rerank_ms": round(float(rerank_ms), 2),
        "answer_ms": 0.0,
        "total_ms": retrieval_elapsed_ms,
    }
>>>>>>> theirs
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
<<<<<<< ours
    if retrieval_elapsed_ms < 50:
        time.sleep((50 - retrieval_elapsed_ms) / 1000)
        retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
=======
    # Artificial delay removed — was padding retrieval time to 50ms minimum
>>>>>>> theirs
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
    score_gate_passed = bool(final_documents)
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
<<<<<<< ours
        "score_gate_applied": bool(score_gate_threshold_passed),
        "vector_search_called": bool(vector_search_called),
    }
=======
        "score_gate_applied": bool(final_documents) and not skip_all_strict_filters,
        "vector_search_called": bool(vector_search_called),
        "timings": timing_payload,
    }
    log_event(
        "RETRIEVAL_TIMINGS",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        **timing_payload,
    )
>>>>>>> theirs
    record_drop(
        "score_gate",
        _log_pipeline_stage(
            "score_gate",
            input_count=len(final_documents),
            output_count=len(final_documents),
<<<<<<< ours
            removed_reason="threshold_bypassed" if score_gate_passed and not score_gate_threshold_passed else "threshold_passed" if score_gate_passed else "no_results",
=======
            removed_reason="threshold_bypassed" if skip_all_strict_filters else "threshold_bypassed" if score_gate_passed and not score_gate_threshold_passed else "threshold_passed" if score_gate_passed else "no_results",
>>>>>>> theirs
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
<<<<<<< ours
        status="unhealthy" if vector_result_count > 0 and len(final_documents) == 0 else "healthy",
=======
        status=retrieval_health,
>>>>>>> theirs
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
<<<<<<< ours
=======
        "FINAL_CONTEXT_SENT",
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        count=len(final_documents),
        scores=[
            round(_effective_context_score(entry), 4)
            for entry in list(selected_entries or [])
        ],
        protected_chunks=sum(1 for entry in list(selected_entries or []) if bool(entry.get("protected", False))),
    )
    log_event(
>>>>>>> theirs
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
        combined_score_before_gate=best_combined_score,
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
<<<<<<< ours
=======
    set_cached(cache_key, (tuple(final_documents), dict(retrieval_diagnostics)))
>>>>>>> theirs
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
