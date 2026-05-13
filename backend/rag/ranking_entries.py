import re

from backend.config import config
from .chunk_quality import (
    chunk_quality_report,
    compress_chunk_text,
    question_chunk_similarity,
    same_page_or_section,
    select_semantic_cluster,
    semantic_chunk_similarity,
)
from .diversity import collapse_items, collapse_page_items, select_diverse_items
from .logging_utils import log_event, log_pipeline_trace
from .normalization import candidate_sort_key, normalize_document_id
from .query_processing import build_query_profile, phrase_match_size
from .request_cache import cache_miss_sentinel, get_cached, set_cached
from .reranking import entry_keyword_boost, entry_section_penalty, get_candidate_reranker
from .scoring import (
    detailed_keyword_score,
    document_group_key,
    has_numeric_content,
    has_policy_rule_content,
    has_quantity_content,
    keyword_overlap_score,
    matched_policy_domains,
    numeric_focus_proximity_score,
    raw_score_relevance,
    reference_page_penalty,
    section_relevance_score,
    title_keyword_boost,
)


def _clamp_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _safe_score(value) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _first_available_score(entry, *keys) -> float:
    for key in keys:
        if key not in entry:
            continue
        value = entry.get(key)
        if value is None:
            continue
        return _safe_score(value)
    return 0.0


def _normalize_entry_scores(entry):
    if entry is None:
        return None

    entry["final_score"] = _first_available_score(
        entry,
        "final_score",
        "selection_score",
        "cross_encoder_score",
        "rerank_score",
        "hybrid_score",
        "combined_relevance",
        "similarity",
    )
    entry["selection_score"] = _first_available_score(
        entry,
        "selection_score",
        "final_score",
        "cross_encoder_score",
        "rerank_score",
        "hybrid_score",
        "combined_relevance",
        "similarity",
    )
    entry["combined_relevance"] = _first_available_score(
        entry,
        "combined_relevance",
        "final_score",
        "selection_score",
        "hybrid_score",
        "similarity",
    )
    entry["score"] = _first_available_score(
        entry,
        "score",
        "final_score",
        "selection_score",
        "combined_relevance",
        "similarity",
    )
    entry["penalty"] = _safe_score(entry.get("penalty", 0.0))
    entry["protected"] = bool(entry.get("protected", False) or entry["final_score"] >= 0.7)
    return entry


def _weighted_rank_score(*, vector_similarity: float, keyword_score: float, title_boost: float, raw_score) -> float:
    if raw_score is None:
        # Without vector evidence, cap the score to prevent keyword-only
        # chunks from outranking semantically grounded candidates.
        return min(0.40, _clamp_score((0.30 * float(keyword_score)) + (0.10 * float(title_boost))))
    return _clamp_score(
        (0.78 * float(vector_similarity))
        + (0.14 * float(keyword_score))
        + (0.08 * float(title_boost))
    )


def _entry_relevance_density(item) -> float:
    return _safe_score((item or {}).get("relevance_density", 0.0))


def _entry_semantic_signal(item) -> float:
    if item is None:
        return 0.0
    return max(
        _safe_score(item.get("vector_similarity", 0.0)),
        _safe_score(item.get("question_semantic_similarity", 0.0)),
    )


def _entry_has_strict_lexical_support(item) -> bool:
    if item is None:
        return False
    return bool(
        int(item.get("exact_phrase_hits", 0) or 0) > 0
        or int(item.get("phrase_match", 0) or 0) > 0
        or int(item.get("bigram_match", 0) or 0) > 0
        or int(item.get("exact_term_matches", 0) or 0) >= 2
        or int(item.get("specific_focus_matches", 0) or 0) > 0
        or int(item.get("focus_phrase_match_count", 0) or 0) > 0
    )


def _passes_vector_similarity_gate(item) -> bool:
    if item is None:
        return False
    if bool(item.get("protected", False)) or _safe_score(item.get("final_score")) >= 0.7:
        return True
    relevance_density = _entry_relevance_density(item)
    semantic_signal = _entry_semantic_signal(item)
    strict_lexical_support = _entry_has_strict_lexical_support(item)
    # Primary gate: semantic signal (vector similarity or question similarity).
    if semantic_signal >= float(config.MIN_VECTOR_SIMILARITY):
        return True
    # Cross-encoder rescue: if a cross-encoder score is available and strong.
    cross_encoder_score = _safe_score(item.get("cross_encoder_score", 0.0))
    if cross_encoder_score >= 0.45:
        return True
    # Strict lexical rescue: requires BOTH high relevance density AND high
    # final score.  Keyword overlap alone must NEVER allow survival.
    if (
        strict_lexical_support
        and relevance_density >= float(config.RELEVANCE_DENSITY_MIN)
        and _safe_score(item.get("final_score", item.get("combined_relevance", 0.0))) >= float(config.MIN_RELEVANT_ANSWER_SCORE)
        and semantic_signal >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
    ):
        return True
    return False


def _ranking_score(item) -> float:
    return float(
        item.get(
            "final_score",
            item.get(
                "selection_score",
                item.get(
                    "cross_encoder_score",
                    item.get(
                        "rerank_score",
                        item.get(
                            "hybrid_score",
                            item.get("combined_relevance", item.get("similarity", 0.0)),
                        ),
                    ),
                ),
            ),
        )
        or 0.0
    )


def _entry_text_preview(document, *, limit: int = 150) -> str:
    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:limit]


def _entry_score_for_log(entry) -> float:
    return float(
        entry.get(
            "final_score",
            entry.get(
                "selection_score",
                entry.get("combined_relevance", entry.get("hybrid_score", entry.get("similarity", 0.0))),
            ),
        )
        or 0.0
    )


def _entry_debug_payload(entries, *, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    payload = []
    for entry in list(entries or [])[:limit]:
        document = entry.get("document")
        metadata = getattr(document, "metadata", {}) or {}
        payload.append(
            {
                "document_id": normalize_document_id(metadata.get("document_id")),
                "page": metadata.get("page"),
                "score": round(_entry_score_for_log(entry), 4),
                "preview": _entry_text_preview(document),
            }
        )
    return payload


def _fallback_candidate_entry(document, raw_score):
    metadata = getattr(document, "metadata", {}) or {}
    metadata_score = metadata.get(
        "final_score",
        metadata.get(
            "selection_score",
            metadata.get("score", metadata.get("hybrid_score", metadata.get("combined_relevance"))),
        ),
    )
    try:
        metadata_score = float(metadata_score)
    except (TypeError, ValueError):
        metadata_score = 0.0

    vector_similarity = _clamp_score(
        raw_score_relevance(metadata.get("raw_vector_score", raw_score))
        if raw_score is not None or metadata.get("raw_vector_score") is not None
        else float(metadata.get("vector_similarity", 0.0) or 0.0)
    )
    keyword_score = _clamp_score(float(metadata.get("keyword_score", 0.0) or 0.0))
    hybrid_score = _clamp_score(float(metadata.get("hybrid_score", metadata_score) or 0.0))
    final_score = max(vector_similarity, keyword_score, hybrid_score, _clamp_score(metadata_score), 0.01)

    if isinstance(metadata, dict):
        metadata["vector_similarity"] = round(float(vector_similarity), 4)
        metadata["keyword_score"] = round(float(keyword_score), 4)
        metadata["hybrid_score"] = round(float(hybrid_score), 4)
        metadata["final_score"] = round(float(final_score), 4)
        metadata["score"] = round(float(final_score), 4)

    return {
        "document": document,
        "raw_score": raw_score,
        "lexical_score": int(metadata.get("lexical_score", 0) or 0),
        "lexical_similarity": 0.0,
        "anchor_source_matches": 0,
        "anchor_content_matches": 0,
        "original_focus_source_matches": 0,
        "original_focus_content_matches": 0,
        "source_match_count": 0,
        "phrase_match_count": int(metadata.get("phrase_match_count", 0) or 0),
        "focus_phrase_match_count": 0,
        "base_keyword_score": keyword_score,
        "keyword_intent_multiplier": 1.0,
        "keyword_score": keyword_score,
        "vector_similarity": vector_similarity,
        "question_semantic_similarity": _clamp_score(float(metadata.get("question_semantic_similarity", vector_similarity) or vector_similarity)),
        "hybrid_seed_score": _clamp_score(float(metadata.get("hybrid_seed_score", 0.0) or 0.0)),
        "normalized_bm25_score": _clamp_score(float(metadata.get("normalized_bm25_score", 0.0) or 0.0)),
        "hybrid_rrf_score": _clamp_score(float(metadata.get("hybrid_rrf_score", 0.0) or 0.0)),
        "base_similarity": final_score,
        "weighted_score": final_score,
        "hybrid_score": hybrid_score,
        "similarity": final_score,
        "score": final_score,
        "combined_relevance": final_score,
        "final_score": final_score,
        "document_id": normalize_document_id(metadata.get("document_id")),
        "document_group": document_group_key(document),
        "matched_policy_domains": tuple(),
        "section_score": 0.0,
        "title_match_count": 0,
        "title_boost": _clamp_score(float(metadata.get("title_boost", 0.0) or 0.0)),
        "has_numeric_signal": has_numeric_content(getattr(document, "page_content", "") or ""),
        "has_quantity_signal": has_quantity_content(getattr(document, "page_content", "") or ""),
        "has_policy_signal": has_policy_rule_content(getattr(document, "page_content", "") or ""),
        "numeric_score": 0,
        "numeric_focus_score": 0.0,
        "section_intent_boost": 0.0,
        "specific_focus_matches": 0,
        "reference_penalty": 0.0,
        "exact_term_matches": int(metadata.get("exact_query_term_hits", 0) or 0),
        "exact_query_term_hits": int(metadata.get("exact_query_term_hits", 0) or 0),
        "exact_phrase_hits": int(metadata.get("exact_phrase_hits", 0) or 0),
        "full_query_phrase_hit": int(metadata.get("full_query_phrase_hit", 0) or 0),
        "phrase_span": int(metadata.get("phrase_span", 0) or 0),
        "policy_keyword_hits": int(metadata.get("policy_keyword_hits", 0) or 0),
        "intent_boost": 0.0,
        "phrase_boost": 0.0,
        "direct_keyword_boost": 0.0,
        "leave_phrase_boost": 0.0,
        "entitlement_boost": 0.0,
        "domain_boost": 0.0,
        "phrase_match": 0,
        "bigram_match": 0,
        "main_keyword_match": False,
        "requires_strict_phrase_gate": False,
        "has_privilege_terms": False,
        "privilege_guard": False,
        "relevance_density": _clamp_score(float(metadata.get("relevance_density", 0.0) or 0.0)),
        "context_completeness": _clamp_score(float(metadata.get("context_completeness", 0.0) or 0.0)),
        "retrieval_channels": tuple(metadata.get("retrieval_channels") or ()),
        "protected": bool(final_score >= 0.7),
        "penalty": 0.0,
        "deduplicated": False,
        "diversity_score": 0.0,
    }


_KEYWORD_INTENT_TERMS = {
    "responsibilities",
    "responsibility",
    "roles",
    "role",
    "policy",
}


def _keyword_intent_multiplier(profile) -> float:
    normalized_question = str(profile.get("normalized_question") or "").strip().lower()
    query_terms = {
        str(term or "").strip().lower()
        for term in (
            profile.get("specific_focus_terms")
            or profile.get("original_focus_terms")
            or profile.get("query_terms")
            or ()
        )
    }
    if any(term in query_terms for term in _KEYWORD_INTENT_TERMS):
        return 1.10
    if any(term in normalized_question for term in _KEYWORD_INTENT_TERMS):
        return 1.05
    if profile.get("is_policy_query"):
        return 1.02
    return 1.0


def _selection_focus_terms(profile) -> tuple[str, ...]:
    ignored_terms = {"all", "any", "does", "do", "happens", "happen", "happened", "what", "when", "where", "which", "who", "why", "how"}
    focus_terms = []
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
        focus_terms.append(normalized_term)

    if len(focus_terms) > 1:
        focus_terms = [term for term in focus_terms if term != "leave"] or focus_terms
    return tuple(dict.fromkeys(focus_terms))


def _term_in_text(term: str, normalized_text: str) -> bool:
    if not term or not normalized_text:
        return False
    if " " in term:
        return term in normalized_text
    return re.search(rf"\b{re.escape(term)}\b", normalized_text) is not None


def _priority_keyword_boost(item, profile) -> float:
    if item.get("keyword_boost") is not None:
        return float(item.get("keyword_boost") or 0.0)
    return entry_keyword_boost(item, profile=profile)


def domain_filter(document, profile):
    metadata = getattr(document, "metadata", {}) or {}
    source_name = str(metadata.get("source_name") or "").strip().lower()
    normalized_name = re.sub(r"[^a-z0-9]+", " ", source_name).strip()
    source_terms = set(normalized_name.split())

    # Also pull keywords from page_content if source_name is missing (e.g. old Qdrant data)
    page_text = str(getattr(document, "page_content", "") or "").lower()
    has_source = bool(normalized_name)

    if profile.get("domain_hint") == "leave_policy":
        # Check source name first, then fall back to page content
        if has_source:
            return "leave" in normalized_name
        # source_name is empty: accept if page content clearly is about leave
        return "leave" in page_text

    if profile.get("domain_hint") == "security_policy":
        if has_source:
            return (
                "security" in normalized_name
                or "it" in source_terms
                or "technology" in source_terms
                or "password" in source_terms
            )
        # source_name is empty: accept if page content clearly is about security
        return (
            "security" in page_text
            or "password" in page_text
            or "authentication" in page_text
        )

    return True


def _filter_candidates_by_domain(candidates, profile):
    return [
        (document, score)
        for document, score in list(candidates or [])
        if document is not None and domain_filter(document, profile)
    ]


def _looks_like_toc_page(page_text: str, raw_page_text: str) -> bool:
    return (
        "chapter" in page_text
        or "table of contents" in page_text
        or "...." in raw_page_text
    )


def _matches_main_keyword(profile, source_text: str, page_text: str, source_terms, page_terms) -> bool:
    for keyword in profile.get("main_keywords") or ():
        normalized_keyword = str(keyword or "").strip().lower()
        if not normalized_keyword:
            continue
        if " " in normalized_keyword:
            if normalized_keyword in source_text or normalized_keyword in page_text:
                return True
            continue
        if normalized_keyword in source_terms or normalized_keyword in page_terms:
            return True
    return False


def _contains_any(text: str, phrases) -> bool:
    normalized_text = str(text or "").strip().lower()
    return any(phrase in normalized_text for phrase in phrases)


def _section_intent_boost(profile, source_text: str, page_text: str) -> float:
    boost = 0.0
    normalized_question = str(profile.get("normalized_question") or "")

    if profile.get("asks_applicability"):
        if _contains_any(page_text, ("applicability of the policy", "apply to", "applies to", "scope")):
            boost += 0.65
        if _contains_any(page_text, ("all employees", "members of itd", "wide dissemination", "strict adherence")):
            boost += 0.35

    if profile.get("asks_objective") or profile.get("asks_reason"):
        if _contains_any(page_text, ("nature and purpose", "purpose", "objective", "intended to assist")):
            boost += 0.65
        if _contains_any(page_text, ("introduction", "importance of documenting", "unambiguous", "transparent")):
            boost += 0.25

    if "it policy" in normalized_question and _contains_any(f"{source_text} {page_text}", ("it policy", "information technology policy")):
        boost += 0.25

    if profile.get("asks_password_guidance") or "password" in normalized_question:
        if _contains_any(page_text, ("password controls", "password construction", "password protection")):
            boost += 0.7
        if _contains_any(
            page_text,
            (
                "minimum of",
                "special character",
                "non alphabetic",
                "non-alphabetic",
                "number",
                "passwords would not be shared",
                "passwords would not be stored",
                "changed at least every thirty",
            ),
        ):
            boost += 0.45

    return boost


def build_candidate_entry(profile, document, raw_score):
    if not domain_filter(document, profile):
        return None

    quality_report = chunk_quality_report(document)
    if not bool(quality_report.get("accepted")):
        metadata = getattr(document, "metadata", {}) or {}
        log_event(
            "CHUNK_QUALITY_REJECT",
            document_id=normalize_document_id(metadata.get("document_id")),
            page=metadata.get("page"),
            chunk_id=str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip(),
            reasons=list(quality_report.get("reasons") or ()),
            meaningful_tokens=int(quality_report.get("meaningful_tokens") or 0),
            semantic_density=float(quality_report.get("semantic_density") or 0.0),
        )
        return None

    metadata = getattr(document, "metadata", {}) or {}
    source_text = re.sub(r"[^a-z0-9]+", " ", (document.metadata.get("source_name", "") or "").lower()).strip()
    cleaned_page_content = compress_chunk_text(document.page_content or "")
    raw_page_text = cleaned_page_content.lower()
    page_text = re.sub(r"[^a-z0-9]+", " ", raw_page_text).strip()
    if _looks_like_toc_page(page_text, raw_page_text):
        return None
    if "forward" in (profile.get("phrase_query_terms") or ()) and "forward" in page_text and "leave" not in page_text:
        return None

    source_terms = set(source_text.split())
    page_terms = set(page_text.split())
    effective_terms = profile.get("keyword_terms") or profile["ranked_terms"] or profile["query_terms"]
    query_terms = set(profile.get("query_terms", []))
    phrase_query_terms = profile.get("phrase_query_terms") or profile.get("query_terms") or ()
    full_query = profile["normalized_question"]
    phrase_match = 1 if full_query and full_query in page_text else 0
    bigram_match = 0
    for index in range(len(phrase_query_terms) - 1):
        phrase = f"{phrase_query_terms[index]} {phrase_query_terms[index + 1]}".strip()
        if phrase and phrase in page_text:
            bigram_match += 1
    phrase_span = phrase_match_size(phrase_query_terms, page_text, gap_limit=1)

    source_match_count = sum(1 for term in effective_terms if term in source_text)
    phrase_match_count = sum(1 for phrase in profile["priority_phrases"] if phrase in source_text or phrase in page_text)
    focus_phrase_match_count = sum(1 for phrase in profile.get("focus_phrases", ()) if phrase in source_text or phrase in page_text)
    anchor_source_matches = len(profile["anchor_term_set"] & source_terms)
    anchor_content_matches = len(profile["anchor_term_set"] & page_terms)
    original_focus_source_matches = len(profile["original_focus_term_set"] & source_terms)
    original_focus_content_matches = len(profile["original_focus_term_set"] & page_terms)
    lexical_score = detailed_keyword_score(profile, document)
    base_keyword_score = _clamp_score(keyword_overlap_score(profile, document))
    keyword_intent_multiplier = _keyword_intent_multiplier(profile)
    normalized_bm25_score = _clamp_score(float(metadata.get("normalized_bm25_score", metadata.get("bm25_score", 0.0)) or 0.0))
    keyword_score = _clamp_score(((base_keyword_score * keyword_intent_multiplier) * 0.88) + (normalized_bm25_score * 0.12))
    raw_vector_score = metadata.get("raw_vector_score", raw_score)
    vector_similarity = _clamp_score(raw_score_relevance(raw_vector_score) if raw_vector_score is not None else 0.0)
    question_semantic_similarity = _clamp_score(
        question_chunk_similarity(profile.get("rewritten_question") or profile.get("normalized_question") or "", document)
    )
    hybrid_seed_score = _clamp_score(float(metadata.get("hybrid_seed_score", raw_score_relevance(raw_score) if raw_score is not None else 0.0) or 0.0))
    hybrid_rrf_score = _clamp_score(float(metadata.get("hybrid_rrf_score", 0.0) or 0.0))
    lexical_similarity = min(1.0, lexical_score / config.LEXICAL_SIMILARITY_DIVISOR) if lexical_score > 0 else 0.0
    title_boost = title_keyword_boost(profile, document)
    matched_domains = matched_policy_domains(profile, source_text, page_text)
    section_score = section_relevance_score(profile, page_text, source_text)
    title_match_count = sum(1 for term in effective_terms if term in source_text)
    has_numeric_signal = has_numeric_content(page_text)
    has_quantity_signal = has_quantity_content(page_text)
    has_policy_signal = has_policy_rule_content(page_text)
    numeric_focus_score = numeric_focus_proximity_score(profile, page_text)
    section_intent_boost = _section_intent_boost(profile, source_text, page_text)
    exact_specific_focus_matches = len(profile["specific_focus_term_set"] & page_terms)
    reference_penalty = reference_page_penalty(document)
    exact_query_term_hits = int(metadata.get("exact_query_term_hits", 0) or 0)
    exact_phrase_hits = int(metadata.get("exact_phrase_hits", 0) or 0)
    full_query_phrase_hit = int(metadata.get("full_query_phrase_hit", 0) or 0)
    policy_keyword_hits = int(metadata.get("policy_keyword_hits", 0) or 0)
    context_completeness = _clamp_score(float(metadata.get("context_completeness", 0.0) or 0.0))
    retrieval_channels = tuple(metadata.get("retrieval_channels") or ())
    any_keyword_match = bool(query_terms & page_terms) or bool(query_terms & source_terms) or exact_query_term_hits > 0
    meaningful_tokens = max(1, int(quality_report.get("meaningful_tokens") or len(page_terms) or 1))
    density_focus_terms = set(profile.get("keyword_terms") or profile.get("specific_focus_terms") or effective_terms)
    density_focus_terms.discard("")
    density_matches = {
        term
        for term in density_focus_terms
        if term in page_terms or term in source_terms
    }
    relevance_density = float(len(density_matches)) / float(meaningful_tokens)
    exact_density_bonus = min(
        0.04,
        (0.01 * int(exact_query_term_hits > 0))
        + (0.015 * int(exact_phrase_hits > 0))
        + (0.01 * int(phrase_span > 1)),
    )
    relevance_density = _clamp_score(relevance_density + exact_density_bonus)
    # NOTE: direct_keyword_boost REMOVED — generic keyword match was adding
    # 0.06 unconditionally, inflating semantically unrelated chunks.
    direct_keyword_boost = 0.0
    leave_phrase_boost = 0.0
    if "leave" in full_query and "casual leave" in page_text and "sick leave" in page_text:
        leave_phrase_boost += 0.04
    entitlement_boost = 0.0
    if "entitlement" in page_text or "entitlements" in page_text:
        entitlement_boost += 0.03
        if profile.get("asks_numeric_answer") or "leave" in full_query:
            entitlement_boost += 0.02
    domain_boost = min(0.03, 0.01 * len(matched_domains))
    section_quality_boost = min(0.04, max(0.0, float(section_score)) / 260.0)
    policy_signal_boost = 0.01 if has_policy_signal else 0.0
    numeric_signal_boost = 0.04 if profile.get("asks_numeric_answer") and has_quantity_signal else 0.0
    reference_penalty_score = min(0.25, max(0.0, float(reference_penalty)) / 200.0)
    numeric_score = 0
    if profile.get("asks_numeric_answer"):
        if has_quantity_signal:
            numeric_score += 55
        else:
            numeric_score -= 12
        if has_policy_signal:
            numeric_score += 18

    content_terms = set(page_text.lower().split())
    exact_term_matches = max(len(query_terms & content_terms), exact_query_term_hits)
    exact_focus_boost = min(0.10, (0.03 * exact_specific_focus_matches) + (0.015 * exact_term_matches))
    exact_focus_boost = min(0.14, exact_focus_boost + min(0.03, 0.008 * phrase_span) + min(0.03, 0.015 * full_query_phrase_hit))
    intent_boost = min(0.12, exact_term_matches * 0.04)
    main_keyword_match = _matches_main_keyword(profile, source_text, page_text, source_terms, page_terms)
    requires_strict_phrase_gate = len(phrase_query_terms) > 1 and bool(profile.get("main_keywords"))
    phrase_boost = 0.0
    if phrase_match:
        phrase_boost += 0.12
    if full_query_phrase_hit:
        phrase_boost += 0.10
    phrase_boost += 0.05 * float(bigram_match)
    phrase_boost += min(0.08, 0.02 * float(phrase_span))
    phrase_boost += 0.04 * float(focus_phrase_match_count)
    phrase_boost += min(0.12, exact_phrase_hits * 0.06)
    for phrase in profile.get("priority_phrases", []):
        if phrase in page_text.lower():
            phrase_boost += 0.08
    semantic_signal = max(vector_similarity, question_semantic_similarity)
    similarity = (
        0.78 * semantic_signal
        + 0.08 * float(keyword_score)
        + 0.04 * normalized_bm25_score
        + min(0.06, intent_boost)
        + min(0.08, phrase_boost)
        + min(0.03, relevance_density)
    )
    # NOTE: hardcoded leave/password boosts REMOVED — they caused
    # cross-domain contamination by inflating generic term matches.
    if exact_term_matches == 0 and phrase_boost == 0:
        similarity *= 0.55
    similarity = _clamp_score(similarity)
    base_similarity = _clamp_score((0.85 * semantic_signal) + (0.15 * keyword_score))
    normalized_phrase_boost = min(0.10, max(0.0, float(phrase_boost)))
    normalized_section_intent_boost = min(0.08, max(0.0, float(section_intent_boost)) * 0.20)
    # ── Total additive boost cap ────────────────────────────────────
    # Prevents lexical boost stacking from overwhelming semantic ranking.
    # All non-semantic additive signals are capped at MAX_TOTAL_BOOST.
    MAX_TOTAL_BOOST = 0.15
    raw_additive_boosts = (
        direct_keyword_boost
        + min(0.06, normalized_phrase_boost)
        + domain_boost
        + min(0.04, exact_focus_boost)
        + section_quality_boost
        + min(0.03, normalized_section_intent_boost)
        + numeric_signal_boost
        + policy_signal_boost
        + leave_phrase_boost
        + entitlement_boost
        + min(0.01, policy_keyword_hits * 0.002)
        + (0.02 * context_completeness)
        + min(0.03, relevance_density)
    )
    capped_additive_boosts = min(MAX_TOTAL_BOOST, raw_additive_boosts)
    hybrid_score = _clamp_score(
        (0.70 * max(semantic_signal, hybrid_seed_score))
        + (0.04 * float(keyword_score))
        + (0.02 * lexical_similarity)
        + (0.02 * normalized_bm25_score)
        + (0.01 * title_boost)
        + (0.01 * hybrid_rrf_score)
        + capped_additive_boosts
        - reference_penalty_score
    )
    weighted_score = max(
        _weighted_rank_score(
        vector_similarity=max(semantic_signal, hybrid_seed_score if "vector" in retrieval_channels else semantic_signal),
        keyword_score=keyword_score,
        title_boost=title_boost,
        raw_score=raw_score,
        ),
        _clamp_score(
            (0.76 * max(semantic_signal, hybrid_seed_score))
            + (0.06 * keyword_score)
            + (0.04 * normalized_bm25_score)
            + (0.02 * hybrid_rrf_score)
            + min(0.03, exact_query_term_hits * 0.010)
            + min(0.01, policy_keyword_hits * 0.002)
            + (0.02 * context_completeness)
            + min(0.03, relevance_density)
        ),
    )
    similarity = weighted_score
    # Weighted average replaces max() — prevents any single inflated
    # lexical signal from dominating the combined relevance score.
    combined_relevance = (
        (0.50 * weighted_score)
        + (0.35 * hybrid_score)
        + (0.15 * hybrid_seed_score)
    )
    has_privilege_terms = (
        "privilege" in page_terms
        or "pl" in page_terms
        or "earned leave" in page_text
    )
    privilege_guard = _needs_privilege_guard(profile)
    if isinstance(metadata, dict):
        metadata["vector_similarity"] = round(float(vector_similarity), 4)
        metadata["keyword_score"] = round(float(keyword_score), 4)
        metadata["title_boost"] = round(float(title_boost), 4)
        metadata["hybrid_score"] = round(float(hybrid_score), 4)
        metadata["hybrid_seed_score"] = round(float(hybrid_seed_score), 4)
        metadata["normalized_bm25_score"] = round(float(normalized_bm25_score), 4)
        metadata["hybrid_rrf_score"] = round(float(hybrid_rrf_score), 4)
        metadata["question_semantic_similarity"] = round(float(question_semantic_similarity), 4)
        metadata["relevance_density"] = round(float(relevance_density), 4)
        metadata["context_completeness"] = round(float(context_completeness), 4)
        metadata["exact_query_term_hits"] = int(exact_query_term_hits)
        metadata["exact_phrase_hits"] = int(exact_phrase_hits)
        metadata["full_query_phrase_hit"] = int(full_query_phrase_hit)
        metadata["phrase_span"] = int(phrase_span)
        metadata["policy_keyword_hits"] = int(policy_keyword_hits)
        metadata["final_score"] = round(float(combined_relevance), 4)
        metadata["score"] = round(float(combined_relevance), 4)
    return {
        "document": document,
        "raw_score": raw_score,
        "lexical_score": lexical_score,
        "lexical_similarity": lexical_similarity,
        "anchor_source_matches": anchor_source_matches,
        "anchor_content_matches": anchor_content_matches,
        "original_focus_source_matches": original_focus_source_matches,
        "original_focus_content_matches": original_focus_content_matches,
        "source_match_count": source_match_count,
        "phrase_match_count": phrase_match_count,
        "focus_phrase_match_count": focus_phrase_match_count,
        "base_keyword_score": base_keyword_score,
        "keyword_intent_multiplier": keyword_intent_multiplier,
        "keyword_score": keyword_score,
        "vector_similarity": vector_similarity,
        "question_semantic_similarity": question_semantic_similarity,
        "hybrid_seed_score": hybrid_seed_score,
        "normalized_bm25_score": normalized_bm25_score,
        "hybrid_rrf_score": hybrid_rrf_score,
        "base_similarity": base_similarity,
        "weighted_score": weighted_score,
        "hybrid_score": hybrid_score,
        "similarity": similarity,
        "score": similarity,
        "combined_relevance": combined_relevance,
        "final_score": combined_relevance,
        "document_id": normalize_document_id(document.metadata.get("document_id")),
        "document_group": document_group_key(document),
        "matched_policy_domains": matched_domains,
        "section_score": section_score,
        "title_match_count": title_match_count,
        "title_boost": title_boost,
        "has_numeric_signal": has_numeric_signal,
        "has_quantity_signal": has_quantity_signal,
        "has_policy_signal": has_policy_signal,
        "numeric_score": numeric_score,
        "numeric_focus_score": numeric_focus_score,
        "section_intent_boost": section_intent_boost,
        "specific_focus_matches": exact_specific_focus_matches,
        "reference_penalty": reference_penalty,
        "exact_term_matches": exact_term_matches,
        "exact_query_term_hits": exact_query_term_hits,
        "exact_phrase_hits": exact_phrase_hits,
        "full_query_phrase_hit": full_query_phrase_hit,
        "phrase_span": phrase_span,
        "policy_keyword_hits": policy_keyword_hits,
        "intent_boost": intent_boost,
        "phrase_boost": phrase_boost,
        "direct_keyword_boost": direct_keyword_boost,
        "leave_phrase_boost": leave_phrase_boost,
        "entitlement_boost": entitlement_boost,
        "domain_boost": domain_boost,
        "phrase_match": phrase_match,
        "bigram_match": bigram_match,
        "main_keyword_match": main_keyword_match,
        "requires_strict_phrase_gate": requires_strict_phrase_gate,
        "has_privilege_terms": has_privilege_terms,
        "privilege_guard": privilege_guard,
        "relevance_density": relevance_density,
        "context_completeness": context_completeness,
        "retrieval_channels": retrieval_channels,
        "protected": bool(combined_relevance >= 0.7),
        "penalty": 0.0,
        "deduplicated": False,
        "diversity_score": 0.0,
    }


def _needs_privilege_guard(profile) -> bool:
    if not profile:
        return False
    terms = {str(term).strip().lower() for term in (profile.get("query_terms") or ())}
    phrases = [str(phrase).strip().lower() for phrase in (profile.get("priority_phrases") or ())]
    if "privilege" in terms or "pl" in terms:
        return True
    if "earned" in terms and "leave" in terms:
        return True
    for phrase in phrases:
        if "privilege" in phrase or "earned leave" in phrase or phrase == "pl":
            return True
    return False


def is_relevant(entry):
    return (
        float(entry.get("keyword_score", 0.0)) > 0.0
        or int(entry.get("phrase_match_count", 0)) > 0
        or int(entry.get("phrase_match", 0)) > 0
        or int(entry.get("bigram_match", 0)) > 0
        or float(entry.get("section_score", 0.0)) > 0.0
    )


def _is_low_quality_vector(entry) -> bool:
    return (
        float(entry.get("keyword_score", 0.0)) == 0.0
        and float(entry.get("vector_similarity", 0.0)) < 0.2
    )


def _fails_final_safety(entry) -> bool:
    return (
        float(entry.get("keyword_score", 0.0)) == 0.0
        and int(entry.get("phrase_match_count", 0)) == 0
        and int(entry.get("phrase_match", 0)) == 0
        and int(entry.get("bigram_match", 0)) == 0
    )


def filter_relevant_entries(entries):
    normalized_entries = [
        _normalize_entry_scores(item)
        for item in list(entries or [])
        if item is not None
    ]
    scored_entries = [
        item
        for item in normalized_entries
        if item is not None and _passes_vector_similarity_gate(item)
    ]
    # ── Context density filter ─────────────────────────────────────
    # Reject chunks where BOTH relevance density AND semantic signal
    # are weak — these are generic policy sections, broad governance
    # text, and TOC-like pages that passed the vector gate.
    density_filtered = []
    density_rejected = 0
    for item in scored_entries:
        rd = _entry_relevance_density(item)
        ss = _entry_semantic_signal(item)
        if rd < float(config.RELEVANCE_DENSITY_MIN) and ss < 0.45:
            density_rejected += 1
            continue
        density_filtered.append(item)
    if density_rejected:
        log_event(
            "DENSITY_FILTER_APPLIED",
            rejected=density_rejected,
            survivors=len(density_filtered),
        )
    scored_entries = density_filtered if density_filtered else scored_entries
    return sorted(
        scored_entries,
        key=lambda item: (
            -_ranking_score(item),
            -_entry_semantic_signal(item),
            -float(item.get("section_intent_boost", 0.0) or 0.0),
            -int(item.get("exact_term_matches", 0) or 0),
            -float(item.get("phrase_boost", 0.0) or 0.0),
            -float(item.get("relevance_density", 0.0) or 0.0),
            -float(item.get("keyword_score", 0.0) or 0.0),
            float(item["raw_score"]) if item.get("raw_score") is not None else 1_000_000.0,
            candidate_sort_key(item["document"]),
        ),
    )


def has_direct_relevance_evidence(entry) -> bool:
    return any(
        (
            entry["anchor_source_matches"] > 0,
            entry["anchor_content_matches"] > 0,
            entry["source_match_count"] > 0,
            entry["phrase_match_count"] > 0,
        )
    )


def has_anchor_relevance_evidence(entry) -> bool:
    return any(
        (
            entry["anchor_source_matches"] > 0,
            entry["anchor_content_matches"] > 0,
            entry["phrase_match_count"] > 0,
        )
    )


def _strict_fallback_entries(entries, *, limit: int = 3):
    filtered_entries = [
        item
        for item in list(entries or [])
        if item is not None
        and (
            _entry_has_strict_lexical_support(item)
            or _entry_semantic_signal(item) >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
        )
        and _entry_relevance_density(item) >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
    ]
    ranked_entries = filtered_entries or [item for item in list(entries or []) if item is not None]
    ranked_entries = sorted(
        ranked_entries,
        key=lambda item: (
            -_safe_score(item.get("final_score", item.get("combined_relevance", item.get("similarity", 0.0)))),
            -_entry_semantic_signal(item),
            -float(item.get("relevance_density", 0.0) or 0.0),
            -float(item.get("keyword_score", 0.0) or 0.0),
            candidate_sort_key(item["document"]),
        ),
    )
    return ranked_entries[:limit]


def candidate_similarity_payload(entries, *, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    payload = []
    seen_document_ids = set()
    for entry in list(entries or []):
        metadata = getattr(entry.get("document"), "metadata", {}) or {}
        document_id = normalize_document_id(metadata.get("document_id"))
        if document_id and document_id in seen_document_ids:
            continue
        if document_id:
            seen_document_ids.add(document_id)
        similarity = _first_available_score(
            entry,
            "similarity",
            "final_score",
            "selection_score",
            "combined_relevance",
            "score",
        )
        vector_similarity = _first_available_score(
            entry,
            "vector_similarity",
            "semantic_similarity",
            "similarity",
            "final_score",
        )
        lexical_score = int(
            _safe_score(
                entry.get(
                    "lexical_score",
                    metadata.get("lexical_score", 0),
                )
            )
        )
        payload.append(
            {
                "document_id": document_id,
                "page": metadata.get("page"),
                "source_name": metadata.get("source_name"),
                "similarity": round(float(similarity), 4),
                "base_similarity": round(float(entry.get("base_similarity", similarity)), 4),
                "hybrid_score": round(float(entry.get("hybrid_score", similarity)), 4),
                "final_score": round(float(entry.get("final_score", _ranking_score(entry))), 4),
                "rerank_score": round(float(entry.get("rerank_score", similarity)), 4),
                "cross_encoder_score": round(float(entry.get("cross_encoder_score", 0.0) or 0.0), 4),
                "keyword_boost": round(float(entry.get("keyword_boost", 0.0) or 0.0), 4),
                "section_penalty": round(float(entry.get("section_penalty", 0.0) or 0.0), 4),
                "keyword_score": round(float(entry.get("keyword_score", 0.0)), 4),
                "hybrid_seed_score": round(float(entry.get("hybrid_seed_score", 0.0) or 0.0), 4),
                "normalized_bm25_score": round(float(entry.get("normalized_bm25_score", 0.0) or 0.0), 4),
                "hybrid_rrf_score": round(float(entry.get("hybrid_rrf_score", 0.0) or 0.0), 4),
                "lexical_score": lexical_score,
                "title_boost": round(float(entry.get("title_boost", 0.0)), 4),
                "vector_similarity": round(float(vector_similarity), 4),
                "question_semantic_similarity": round(float(entry.get("question_semantic_similarity", 0.0) or 0.0), 4),
                "phrase_match": int(entry.get("phrase_match", 0)),
                "bigram_match": int(entry.get("bigram_match", 0)),
                "exact_query_term_hits": int(entry.get("exact_query_term_hits", 0) or 0),
                "exact_phrase_hits": int(entry.get("exact_phrase_hits", 0) or 0),
                "policy_keyword_hits": int(entry.get("policy_keyword_hits", 0) or 0),
                "relevance_density": round(float(entry.get("relevance_density", 0.0) or 0.0), 4),
                "context_completeness": round(float(entry.get("context_completeness", 0.0) or 0.0), 4),
                "retrieval_channels": list(entry.get("retrieval_channels") or ()),
                "matched_policy_domains": list(entry.get("matched_policy_domains") or ()),
                "deduplicated": bool(entry.get("deduplicated", False)),
                "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
            }
        )
        if len(payload) >= limit:
            break
    return payload


def select_ranked_candidates(entries, *, profile=None):
    if not entries:
        return []

    profile = profile or {}
    normalized_entries = [
        _normalize_entry_scores(item)
        for item in list(entries or [])
        if item is not None
    ]
    gated_entries = [
        item
        for item in normalized_entries
        if _passes_vector_similarity_gate(item)
    ]
    if not gated_entries:
        fallback_entries = _strict_fallback_entries(normalized_entries)
        log_pipeline_trace(
            stage="selection",
            input_count=len(normalized_entries),
            output_count=len(fallback_entries),
            removed_reason="vector_gate_bypassed_fallback",
            scores=candidate_similarity_payload(fallback_entries),
        )
        log_event(
            "VECTOR_GATE_FALLBACK",
            input_count=len(normalized_entries),
            fallback_count=len(fallback_entries),
            reason="all_candidates_below_gate_threshold",
        )
        gated_entries = fallback_entries
        if not gated_entries:
            return []

    def selection_score(item) -> float:
        return float(
            item.get(
                "final_score",
                item.get("selection_score", _ranking_score(item)),
            )
            or 0.0
        )

    def ranking_key(item):
        return (
            -int(bool(item.get("protected", False))),
            -selection_score(item),
            -float(item.get("keyword_boost", _priority_keyword_boost(item, profile)) or 0.0),
            float(item.get("section_penalty", entry_section_penalty(item, profile=profile)) or 0.0),
            -float(item.get("section_intent_boost", 0.0) or 0.0),
            -float(item.get("context_completeness", 0.0) or 0.0),
            -int(item.get("exact_term_matches", 0) or 0),
            -float(item.get("keyword_score", 0.0) or 0.0),
            -float(item.get("phrase_boost", 0.0) or 0.0),
            float(item["raw_score"]) if item["raw_score"] is not None else 1_000_000.0,
            candidate_sort_key(item["document"]),
        )

    skip_dedupe = bool(gated_entries) and all(bool(item.get("_dedupe_done")) for item in gated_entries)
    if skip_dedupe:
        page_collapsed_entries = list(gated_entries)
        deduped_entries = list(gated_entries)
        page_dedupe_info = {
            "removed_page_duplicates": 0,
            "deduplicated": False,
        }
        dedupe_info = {
            "removed_page_duplicates": 0,
            "removed_near_duplicates": 0,
            "deduplicated": False,
        }
    else:
        page_collapsed_entries, page_dedupe_info = collapse_page_items(
            gated_entries,
            document_getter=lambda item: item["document"],
            score_getter=selection_score,
        )
        deduped_entries, dedupe_info = collapse_items(
            page_collapsed_entries,
            document_getter=lambda item: item["document"],
            score_getter=selection_score,
        )
    for item in deduped_entries:
        item["deduplicated"] = bool(item.get("deduplicated", False) or dedupe_info.get("deduplicated"))
    removed_page_duplicates = int(page_dedupe_info.get("removed_page_duplicates", 0) or 0) + int(
        dedupe_info.get("removed_page_duplicates", 0) or 0
    )
    deduplicated = bool(page_dedupe_info.get("deduplicated") or dedupe_info.get("deduplicated"))

    ranked_entries = sorted(deduped_entries, key=ranking_key)
    if not ranked_entries:
        ranked_entries = sorted(gated_entries, key=ranking_key)[:3]
        if ranked_entries:
            log_event(
                "RANKING_EMPTY_FALLBACK",
                input_count=len(entries),
                fallback_count=len(ranked_entries),
                reason="dedupe_removed_all_using_top_gated_entries",
                candidates_after_ranking=_entry_debug_payload(ranked_entries),
            )
        else:
            ranked_entries = sorted(list(entries or []), key=ranking_key)[:3]
            if ranked_entries:
                log_event(
                    "RANKING_EMPTY_FALLBACK",
                    input_count=len(entries),
                    fallback_count=len(ranked_entries),
                    reason="selection_empty_using_top_input_entries",
                    candidates_after_ranking=_entry_debug_payload(ranked_entries),
                )
    if not ranked_entries:
        log_pipeline_trace(
            stage="selection",
            input_count=len(entries),
            output_count=0,
            removed_reason="ranking_selection_empty",
            scores=candidate_similarity_payload(gated_entries),
        )
        return []

    protected_entries = [item for item in ranked_entries if bool(item.get("protected", False))]
    max_results = min(len(ranked_entries), max(1, int(config.TOP_K_RESULTS)))
    min_results = min(len(ranked_entries), max(1, min(int(config.MIN_DIVERSE_CHUNKS), max_results)))
    selected_entries = select_diverse_items(
        ranked_entries,
        document_getter=lambda item: item["document"],
        relevance_getter=selection_score,
        max_results=max_results,
        min_results=max_results if len(ranked_entries) <= max_results else min_results,
    )
    if not selected_entries:
        selected_entries = ranked_entries[:max(1, max_results)]

    if protected_entries:
        merged_entries = []
        selected_keys = set()

        def add_selected(item) -> bool:
            chunk_key = candidate_sort_key(item["document"])
            if chunk_key in selected_keys:
                return False
            selected_keys.add(chunk_key)
            merged_entries.append(item)
            return True

        for item in protected_entries:
            add_selected(item)
        for item in selected_entries:
            add_selected(item)
        for item in ranked_entries:
            if len(merged_entries) >= max_results:
                break
            add_selected(item)
        selected_entries = merged_entries[:max_results]

    log_event(
        "FINAL_SELECTED_DOCS",
        deduplicated=deduplicated,
        removed_page_duplicates=removed_page_duplicates,
        removed_near_duplicates=int(dedupe_info.get("removed_near_duplicates", 0) or 0),
        final_selected_docs=[
            {
                "document_id": normalize_document_id((item["document"].metadata or {}).get("document_id")),
                "page": (item["document"].metadata or {}).get("page"),
                "score": round(float(selection_score(item) or 0.0), 4),
                "diversity_score": round(float(item.get("diversity_score", 0.0) or 0.0), 4),
                "deduplicated": bool(item.get("deduplicated", False)),
            }
            for item in selected_entries
        ],
    )
    log_pipeline_trace(
        stage="selection",
        input_count=len(gated_entries),
        output_count=len(selected_entries),
        removed_reason="ranking_selection_mmr",
        scores=candidate_similarity_payload(selected_entries),
    )
    return selected_entries[:max_results]


def dedupe_vector_candidates(candidates):
    candidate_list = list(candidates or [])
    page_collapsed_candidates, page_dedupe_info = collapse_page_items(
        candidate_list,
        document_getter=lambda item: item[0],
        score_getter=lambda item: item[1] if item[1] is not None else 0.0,
    )
    deduped_candidates, dedupe_info = collapse_items(
        page_collapsed_candidates,
        document_getter=lambda item: item[0],
        score_getter=lambda item: item[1] if item[1] is not None else 0.0,
    )
    sorted_candidates = sorted(
        deduped_candidates,
        key=lambda item: (
            -float(item[1] if item[1] is not None else -1.0),
            candidate_sort_key(item[0]),
        ),
    )
    candidate_trace = [
        {
            "document_id": normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
            "page": (getattr(document, "metadata", {}) or {}).get("page"),
            "score": round(float(score), 6) if score is not None else None,
        }
        for document, score in sorted_candidates[: config.RAW_VECTOR_LOG_LIMIT]
    ]

    input_count = len(candidate_list)
    output_count = len(sorted_candidates)
    removed_page_duplicates = int(page_dedupe_info.get("removed_page_duplicates", 0) or 0) + int(
        dedupe_info.get("removed_page_duplicates", 0) or 0
    )
    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="deduplication",
        input_count=input_count,
        output_count=output_count,
        removed_reason="content_hash+near_duplicate",
        deduplicated=bool(page_dedupe_info.get("deduplicated") or dedupe_info.get("deduplicated")),
        removed_page_duplicates=removed_page_duplicates,
        removed_near_duplicates=int(dedupe_info.get("removed_near_duplicates", 0) or 0),
        drop_point=bool(int(input_count) > 0 and int(output_count) == 0),
    )
    log_pipeline_trace(
        stage="deduplication",
        input_count=input_count,
        output_count=output_count,
        removed_reason="content_hash+near_duplicate",
        candidates=candidate_trace,
    )
    return sorted_candidates


def _candidate_request_signature(candidates) -> tuple[tuple[str, object, str, float | None, str], ...]:
    signature = []
    for document, raw_score in list(candidates or []):
        metadata = getattr(document, "metadata", {}) or {}
        signature.append(
            (
                normalize_document_id(metadata.get("document_id")),
                metadata.get("page"),
                str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip(),
                None if raw_score is None else round(float(raw_score or 0.0), 6),
                " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:120],
            )
        )
    return tuple(signature)


def scored_candidate_entries(question: str, candidates, *, strict_scope: bool = False, apply_rerank: bool = True):
    cache_key = (
        f"scored_candidate_entries:{str(question or '').strip().lower()}:"
        f"{int(bool(strict_scope))}:{int(bool(apply_rerank))}:{_candidate_request_signature(candidates)}"
    )
    cache_miss = cache_miss_sentinel()
    cached_entries = get_cached(cache_key, cache_miss)
    if cached_entries is not cache_miss:
        return list(cached_entries)

    profile = build_query_profile(question)
    domain_candidates = _filter_candidates_by_domain(dedupe_vector_candidates(candidates), profile)
    domain_candidates = list(
        domain_candidates[: min(max(config.TOP_K_CANDIDATES, config.MAX_RERANK_CANDIDATES), config.STRICT_SEMANTIC_MAX_CANDIDATES)]
    )
    all_entries = []
    for document, raw_score in domain_candidates:
        entry = build_candidate_entry(profile, document, raw_score)
        if entry is not None:
            all_entries.append(entry)
    if not all_entries and domain_candidates:
        all_entries = [
            _fallback_candidate_entry(document, raw_score)
            for document, raw_score in domain_candidates[:3]
            if document is not None and str(getattr(document, "page_content", "") or "").strip()
        ]
        log_event(
            "RANKING_BUILD_FALLBACK",
            input_count=len(domain_candidates),
            fallback_count=len(all_entries),
            reason="candidate_builder_removed_all_using_top_raw_candidates",
            candidates_before_ranking=_entry_debug_payload(all_entries),
        )
    for entry in all_entries:
        _normalize_entry_scores(entry)
        combined_relevance = entry.get("combined_relevance")
        if combined_relevance is None:
            combined_relevance = entry.get("similarity", 0.0)
        entry["combined_relevance"] = float(combined_relevance)
    log_event(
        "CANDIDATES_BEFORE_RANKING",
        question=str(question or "")[:200],
        candidates_before_ranking=len(all_entries),
        candidates=_entry_debug_payload(all_entries),
    )
    entries = filter_relevant_entries(all_entries)

    # RANKING FALLBACK: Never return empty when input candidates exist.
    # If filter_relevant_entries dropped everything, use top-3 by combined_relevance.
    if not entries and all_entries:
        entries = _strict_fallback_entries(all_entries)
        log_event(
            "RANKING_FILTER_FALLBACK",
            input_count=len(all_entries),
            fallback_count=len(entries),
            reason="filter_relevant_entries_empty_using_top3",
            candidates_after_ranking=_entry_debug_payload(entries),
        )

    input_count = len(all_entries)
    output_count = len(entries)
    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="ranking",
        input_count=input_count,
        output_count=output_count,
        removed_reason="score_thresholds",
        strict_scope=bool(strict_scope),
        drop_point=bool(int(input_count) > 0 and int(output_count) == 0),
    )
    if input_count > 0 and output_count == 0:
        log_event(
            "DROP_POINT_DETECTED",
            stage="ranking",
            strict_scope=bool(strict_scope),
        )
    log_pipeline_trace(
        stage="ranking",
        input_count=input_count,
        output_count=output_count,
        removed_reason="score_thresholds",
        strict_scope=bool(strict_scope),
        scores=candidate_similarity_payload(entries),
    )
    reranked_entries = (
        get_candidate_reranker().rerank_entries(question, entries, profile=profile)
        if apply_rerank
        else list(entries)
    )
    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="reranking",
        input_count=len(entries),
        output_count=len(reranked_entries),
        removed_reason="rerank_reordering" if apply_rerank else "rerank_skipped",
        strict_scope=bool(strict_scope),
        drop_point=False,
        rerank_applied=bool(apply_rerank),
    )
    log_pipeline_trace(
        stage="reranking",
        input_count=len(entries),
        output_count=len(reranked_entries),
        removed_reason="rerank_reordering" if apply_rerank else "rerank_skipped",
        strict_scope=bool(strict_scope),
        rerank_applied=bool(apply_rerank),
        scores=candidate_similarity_payload(reranked_entries),
    )
    if not reranked_entries and entries:
        reranked_entries = _strict_fallback_entries(entries)
        log_event(
            "RERANKING_EMPTY_FALLBACK",
            input_count=len(entries),
            fallback_count=len(reranked_entries),
            reason="reranker_returned_empty_using_top_ranked_entries",
            candidates_after_ranking=_entry_debug_payload(reranked_entries),
        )

    selected_entries = select_ranked_candidates(reranked_entries, profile=profile)
    if not selected_entries and all_entries:
        selected_entries = _strict_fallback_entries(all_entries)
        log_event(
            "RANKING_SELECTION_FALLBACK",
            input_count=len(all_entries),
            fallback_count=len(selected_entries),
            reason="selection_returned_empty_using_top_candidates",
            candidates_after_ranking=_entry_debug_payload(selected_entries),
        )

    # ── Semantic cluster pruning ────────────────────────────────────
    # Eliminate cross-domain contamination by keeping only chunks that
    # are semantically coherent with the top-ranked (anchor) chunk.
    # This is the primary defence against HR leave → IT security and
    # similar policy-domain leakage.
    if selected_entries and len(selected_entries) > 2:
        anchor_doc = selected_entries[0]["document"]
        candidate_docs = [e["document"] for e in selected_entries]
        cluster_docs, cluster_rejected = select_semantic_cluster(
            question,
            candidate_docs,
            limit=max(len(selected_entries), int(config.FINAL_CONTEXT_CHUNKS)),
            min_similarity=0.62,
            anchor_document=anchor_doc,
            strict_intent=True,
        )
        if cluster_docs:
            # Build a set of retained document identities for fast lookup
            cluster_doc_ids = set()
            for doc in cluster_docs:
                meta = getattr(doc, "metadata", {}) or {}
                cluster_doc_ids.add((
                    normalize_document_id(meta.get("document_id")),
                    meta.get("page"),
                    str(meta.get("chunk_id") or meta.get("section_id") or "").strip(),
                ))
            pruned_entries = [
                e for e in selected_entries
                if (
                    normalize_document_id((getattr(e["document"], "metadata", {}) or {}).get("document_id")),
                    (getattr(e["document"], "metadata", {}) or {}).get("page"),
                    str((getattr(e["document"], "metadata", {}) or {}).get("chunk_id") or (getattr(e["document"], "metadata", {}) or {}).get("section_id") or "").strip(),
                ) in cluster_doc_ids
            ]
            minimum_pruned_results = min(
                len(selected_entries),
                max(2, int(config.MIN_VECTOR_RESULTS_TO_KEEP)),
            )
            if pruned_entries and len(pruned_entries) >= minimum_pruned_results:
                log_event(
                    "SEMANTIC_CLUSTER_PRUNING",
                    question=str(question or "")[:200],
                    input_count=len(selected_entries),
                    output_count=len(pruned_entries),
                    rejected_count=len(cluster_rejected),
                    rejected=cluster_rejected[:5] if cluster_rejected else [],
                )
                selected_entries = pruned_entries

    log_event(
        "CANDIDATES_AFTER_RANKING",
        question=str(question or "")[:200],
        candidates_after_ranking=len(selected_entries),
        candidates=_entry_debug_payload(selected_entries),
    )
    set_cached(cache_key, tuple(selected_entries))
    return selected_entries


def rank_candidate_matches(question: str, candidates, *, strict_scope: bool = False, apply_rerank: bool = True):
    return [
        (item["document"], item["raw_score"])
        for item in scored_candidate_entries(question, candidates, strict_scope=strict_scope, apply_rerank=apply_rerank)
    ]
