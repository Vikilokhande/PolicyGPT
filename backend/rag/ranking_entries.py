import re

from backend.config import config
from .logging_utils import log_event, log_pipeline_trace
from .normalization import candidate_sort_key, chunk_id_key, normalize_document_id
from .query_processing import build_query_profile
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

    if profile.get("asks_objective"):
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

    source_text = re.sub(r"[^a-z0-9]+", " ", (document.metadata.get("source_name", "") or "").lower()).strip()
    raw_page_text = (document.page_content or "").lower()
    page_text = re.sub(r"[^a-z0-9]+", " ", raw_page_text).strip()
    if _looks_like_toc_page(page_text, raw_page_text):
        return None
    if "forward" in (profile.get("phrase_query_terms") or ()) and "forward" in page_text and "leave" not in page_text:
        return None

    source_terms = set(source_text.split())
    page_terms = set(page_text.split())
    effective_terms = profile["ranked_terms"] or profile["query_terms"]
    query_terms = set(profile.get("query_terms", []))
    phrase_query_terms = profile.get("phrase_query_terms") or profile.get("query_terms") or ()
    full_query = profile["normalized_question"]
    phrase_match = 1 if full_query and full_query in page_text else 0
    bigram_match = 0
    for index in range(len(phrase_query_terms) - 1):
        phrase = f"{phrase_query_terms[index]} {phrase_query_terms[index + 1]}".strip()
        if phrase and phrase in page_text:
            bigram_match += 1

    source_match_count = sum(1 for term in effective_terms if term in source_text)
    phrase_match_count = sum(1 for phrase in profile["priority_phrases"] if phrase in source_text or phrase in page_text)
    focus_phrase_match_count = sum(1 for phrase in profile.get("focus_phrases", ()) if phrase in source_text or phrase in page_text)
    anchor_source_matches = len(profile["anchor_term_set"] & source_terms)
    anchor_content_matches = len(profile["anchor_term_set"] & page_terms)
    original_focus_source_matches = len(profile["original_focus_term_set"] & source_terms)
    original_focus_content_matches = len(profile["original_focus_term_set"] & page_terms)
    lexical_score = detailed_keyword_score(profile, document)
    keyword_score = keyword_overlap_score(profile, document)
    if raw_score is None:
        vector_similarity = 0.5
    else:
        vector_similarity = raw_score_relevance(raw_score)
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
    numeric_score = 0
    if profile.get("asks_numeric_answer"):
        if has_quantity_signal:
            numeric_score += 55
        else:
            numeric_score -= 12
        if has_policy_signal:
            numeric_score += 18

    content_terms = set(page_text.lower().split())
    exact_term_matches = len(query_terms & content_terms)
    intent_boost = exact_term_matches * 0.15
    main_keyword_match = _matches_main_keyword(profile, source_text, page_text, source_terms, page_terms)
    requires_strict_phrase_gate = len(phrase_query_terms) > 1 and bool(profile.get("main_keywords"))
    phrase_boost = 0.0
    if phrase_match:
        phrase_boost += 0.3
    phrase_boost += 0.15 * float(bigram_match)
    phrase_boost += 0.1 * float(focus_phrase_match_count)
    for phrase in profile.get("priority_phrases", []):
        if phrase in page_text.lower():
            phrase_boost += 0.3
    similarity = (
        0.5 * max(vector_similarity, 0.3)
        + 0.25 * float(keyword_score)
        + intent_boost
        + phrase_boost
        + section_intent_boost
    )
    if "password" in full_query and "password" in page_text.lower():
        similarity += 0.4
    if "leave" in full_query and "leave" in page_text.lower():
        similarity += 0.2
    if profile.get("asks_numeric_answer") and any(char.isdigit() for char in raw_page_text):
        similarity += 0.25
    if exact_term_matches == 0 and phrase_boost == 0:
        similarity *= 0.3
    similarity = min(1.0, max(0.0, float(similarity)))
    combined_relevance = similarity
    has_privilege_terms = (
        "privilege" in page_terms
        or "pl" in page_terms
        or "earned leave" in page_text
    )
    privilege_guard = _needs_privilege_guard(profile)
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
        "keyword_score": keyword_score,
        "vector_similarity": vector_similarity,
        "similarity": similarity,
        "score": similarity,
        "combined_relevance": combined_relevance,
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
        "intent_boost": intent_boost,
        "phrase_boost": phrase_boost,
        "phrase_match": phrase_match,
        "bigram_match": bigram_match,
        "main_keyword_match": main_keyword_match,
        "requires_strict_phrase_gate": requires_strict_phrase_gate,
        "has_privilege_terms": has_privilege_terms,
        "privilege_guard": privilege_guard,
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
    scored_entries = [
        item
        for item in entries
        if item is not None
    ]
    return sorted(
        scored_entries,
        key=lambda item: (
            -float(item.get("combined_relevance", item.get("similarity", 0.0)) or 0.0),
            -float(item.get("section_intent_boost", 0.0) or 0.0),
            -int(item.get("exact_term_matches", 0) or 0),
            -float(item.get("phrase_boost", 0.0) or 0.0),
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


def candidate_similarity_payload(entries, *, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    return [
        {
            "document_id": normalize_document_id(entry["document"].metadata.get("document_id")),
            "page": entry["document"].metadata.get("page"),
            "source_name": entry["document"].metadata.get("source_name"),
            "similarity": round(float(entry["similarity"]), 4),
            "keyword_score": round(float(entry.get("keyword_score", 0.0)), 4),
            "lexical_score": int(entry["lexical_score"]),
            "title_boost": round(float(entry.get("title_boost", 0.0)), 4),
            "vector_similarity": round(float(entry["vector_similarity"]), 4),
            "phrase_match": int(entry.get("phrase_match", 0)),
            "bigram_match": int(entry.get("bigram_match", 0)),
            "matched_policy_domains": list(entry.get("matched_policy_domains") or ()),
        }
        for entry in list(entries)[:limit]
    ]


def select_ranked_candidates(entries, *, profile=None):
    if not entries:
        return []

    def has_keyword_signal(item) -> bool:
        return (
            float(item.get("keyword_score", 0.0)) > 0.0
            or int(item.get("phrase_match_count", 0)) > 0
            or int(item.get("phrase_match", 0)) > 0
            or int(item.get("bigram_match", 0)) > 0
        )

    def ranking_key(item):
        return (
            -item["similarity"],
            -float(item.get("section_intent_boost", 0.0) or 0.0),
            -int(item.get("exact_term_matches", 0) or 0),
            -float(item.get("phrase_boost", 0.0) or 0.0),
            float(item["raw_score"]) if item["raw_score"] is not None else 1_000_000.0,
            candidate_sort_key(item["document"]),
        )

    ranked_entries = sorted(entries, key=ranking_key)

    best_similarity = ranked_entries[0]["similarity"]
    best_document_group = ranked_entries[0]["document_group"]
    primary_threshold = max(config.MIN_CANDIDATE_SIMILARITY, best_similarity * config.MIN_RELATIVE_RELEVANCE)
    secondary_threshold = max(config.MIN_CANDIDATE_SIMILARITY, best_similarity * config.MIN_SECONDARY_DOCUMENT_RELEVANCE)
    selected_entries = []
    selected_document_groups = set()
    per_document_counts = {}
    selected_keys = set()
    preferred_primary_chunks = min(config.MAX_CHUNKS_PER_DOCUMENT, max(1, (config.TOP_K_RESULTS * 3 + 4) // 5))
    MAX_PER_DOCUMENT = 2

    def selection_key(document):
        chunk_key = chunk_id_key(document)
        if chunk_key:
            return chunk_key
        return f"missing:{id(document)}"

    def can_use(item):
        document_group = item["document_group"]
        current_count = per_document_counts.get(document_group, 0)
        if current_count >= MAX_PER_DOCUMENT:
            return False
        return current_count < config.MAX_CHUNKS_PER_DOCUMENT

    def add_item(item):
        document_group = item["document_group"]
        document_key = selection_key(item["document"])
        if document_key in selected_keys or not can_use(item):
            return False

        selected_entries.append(item)
        selected_keys.add(document_key)
        selected_document_groups.add(document_group)
        per_document_counts[document_group] = per_document_counts.get(document_group, 0) + 1
        return True

    def replace_lowest_ranked(preferred_item):
        document_key = selection_key(preferred_item["document"])
        if document_key in selected_keys or not can_use(preferred_item):
            return False

        replacement_index = None
        replacement_key = None
        for index in range(len(selected_entries) - 1, -1, -1):
            existing_item = selected_entries[index]
            if existing_item["document_group"] == preferred_item["document_group"]:
                continue
            replacement_index = index
            replacement_key = selection_key(existing_item["document"])
            break

        if replacement_index is None:
            return False

        removed_item = selected_entries.pop(replacement_index)
        removed_group = removed_item["document_group"]
        selected_keys.discard(replacement_key)
        per_document_counts[removed_group] = max(0, per_document_counts.get(removed_group, 1) - 1)
        if per_document_counts[removed_group] == 0:
            per_document_counts.pop(removed_group, None)
            selected_document_groups.discard(removed_group)

        return add_item(preferred_item)

    for item in ranked_entries:
        if item["document_group"] != best_document_group:
            continue
        if item["similarity"] < primary_threshold and selected_entries and not has_keyword_signal(item):
            continue
        add_item(item)
        if per_document_counts.get(best_document_group, 0) >= preferred_primary_chunks:
            break
        if len(selected_entries) >= config.TOP_K_RESULTS:
            break

    for item in ranked_entries:
        if item["similarity"] < primary_threshold and selected_entries and not has_keyword_signal(item):
            continue
        add_item(item)
        if len(selected_entries) >= config.TOP_K_RESULTS:
            break

    if not selected_entries and ranked_entries:
        add_item(ranked_entries[0])

    if len(selected_document_groups) < config.MIN_CONTEXT_DOCUMENTS:
        for item in ranked_entries:
            if item["document_group"] in selected_document_groups:
                continue
            if item["similarity"] < secondary_threshold and not has_keyword_signal(item):
                continue
            if (
                item["similarity"] < primary_threshold
                and item["source_match_count"] < 2
                and item["phrase_match_count"] < 1
                and not has_keyword_signal(item)
            ):
                continue
            if not add_item(item):
                continue
            if len(selected_document_groups) >= config.MIN_CONTEXT_DOCUMENTS or len(selected_entries) >= config.TOP_K_RESULTS:
                break

    if profile and selected_entries:
        preferred_document_entries = [item for item in selected_entries if item["document_group"] == best_document_group]
        has_numeric_coverage = any(item.get("has_quantity_signal") for item in preferred_document_entries)
        has_policy_coverage = any(item.get("has_policy_signal") for item in preferred_document_entries)
        needs_numeric_coverage = bool(profile.get("asks_numeric_answer")) and not has_numeric_coverage
        needs_policy_coverage = bool(profile.get("is_policy_query")) and not has_policy_coverage

        if needs_numeric_coverage or needs_policy_coverage:
            for item in ranked_entries:
                if item["document_group"] != best_document_group:
                    continue
                if needs_numeric_coverage and not item.get("has_quantity_signal"):
                    continue
                if needs_policy_coverage and not item.get("has_policy_signal"):
                    continue
                if add_item(item):
                    preferred_document_entries.append(item)
                elif len(selected_entries) >= config.TOP_K_RESULTS:
                    replace_lowest_ranked(item)

                preferred_document_entries = [
                    selected_item
                    for selected_item in selected_entries
                    if selected_item["document_group"] == best_document_group
                ]
                has_numeric_coverage = any(selected_item.get("has_quantity_signal") for selected_item in preferred_document_entries)
                has_policy_coverage = any(selected_item.get("has_policy_signal") for selected_item in preferred_document_entries)
                needs_numeric_coverage = bool(profile.get("asks_numeric_answer")) and not has_numeric_coverage
                needs_policy_coverage = bool(profile.get("is_policy_query")) and not has_policy_coverage
                if not needs_numeric_coverage and not needs_policy_coverage:
                    break

    if selected_entries:
        ordered_entries = sorted(selected_entries, key=ranking_key)[:config.TOP_K_RESULTS]
        unique_pages = set()
        filtered_entries = []
        for item in ordered_entries:
            page = item["document"].metadata.get("page")
            if page in unique_pages:
                continue
            unique_pages.add(page)
            filtered_entries.append(item)
        selected_entries = filtered_entries
        log_pipeline_trace(
            stage="selection",
            input_count=len(entries),
            output_count=len(selected_entries),
            removed_reason="ranking_selection",
            scores=candidate_similarity_payload(selected_entries),
        )
        return selected_entries[:config.TOP_K_RESULTS]

    if entries:
        log_pipeline_trace(
            stage="selection",
            input_count=len(entries),
            output_count=0,
            removed_reason="ranking_selection_empty",
            scores=candidate_similarity_payload(entries),
        )
        raise RuntimeError("DATA LOSS DETECTED IN PIPELINE")

    return ranked_entries[:config.TOP_K_RESULTS]


def dedupe_vector_candidates(candidates):
    candidate_list = list(candidates or [])
    deduped_candidates = {}
    candidate_trace = []
    fallback_log_count = 0

    for document, score in candidate_list:
        metadata = getattr(document, "metadata", {}) or {}
        has_explicit_chunk_id = bool(metadata.get("chunk_id") or metadata.get("id"))
        chunk_key = chunk_id_key(document)
        chunk_key = chunk_key or f"{metadata.get('document_id')}:{metadata.get('page')}"
        numeric_score = float(score) if score is not None else 999.0
        if len(candidate_trace) < config.RAW_VECTOR_LOG_LIMIT:
            candidate_trace.append(
                {
                    "document_id": normalize_document_id(metadata.get("document_id")),
                    "chunk_id": chunk_key,
                    "score": round(float(score), 6) if score is not None else None,
                }
            )
        if not has_explicit_chunk_id and fallback_log_count < config.RAW_VECTOR_LOG_LIMIT:
            fallback_log_count += 1
            log_event(
                "CHUNK_ID_FALLBACK",
                document_id=normalize_document_id(metadata.get("document_id")),
                page=metadata.get("page"),
                source_name=metadata.get("source_name"),
                fallback_chunk_id=chunk_key,
            )

        existing = deduped_candidates.get(chunk_key)
        if existing is None or numeric_score < existing[1]:
            deduped_candidates[chunk_key] = (document, numeric_score)

    input_count = len(candidate_list)
    output_count = len(deduped_candidates)
    log_event(
        "RETRIEVAL_PIPELINE_STAGE",
        stage_name="deduplication",
        input_count=input_count,
        output_count=output_count,
        removed_reason="chunk_id",
        drop_point=bool(int(input_count) > 0 and int(output_count) == 0),
    )
    log_pipeline_trace(
        stage="deduplication",
        input_count=input_count,
        output_count=output_count,
        removed_reason="chunk_id",
        candidates=candidate_trace,
    )
    return sorted(
        deduped_candidates.values(),
        key=lambda item: (float(item[1]), candidate_sort_key(item[0])),
    )


def scored_candidate_entries(question: str, candidates, *, strict_scope: bool = False):
    profile = build_query_profile(question)
    domain_candidates = _filter_candidates_by_domain(dedupe_vector_candidates(candidates), profile)
    all_entries = []
    for document, raw_score in domain_candidates:
        entry = build_candidate_entry(profile, document, raw_score)
        if entry is not None:
            all_entries.append(entry)
    for entry in all_entries:
        combined_relevance = entry.get("combined_relevance")
        if combined_relevance is None:
            combined_relevance = entry.get("similarity", 0.0)
        entry["combined_relevance"] = float(combined_relevance)
    entries = filter_relevant_entries(all_entries)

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

    return select_ranked_candidates(entries, profile=profile)


def rank_candidate_matches(question: str, candidates, *, strict_scope: bool = False):
    return [
        (item["document"], item["raw_score"])
        for item in scored_candidate_entries(question, candidates, strict_scope=strict_scope)
    ]
