import re

from . import config
from .normalization import candidate_key, candidate_sort_key, normalize_document_id, source_name
from .query_processing import build_query_profile
from .scoring import (
    detailed_keyword_score,
    document_group_key,
    has_policy_rule_content,
    has_quantity_content,
    has_numeric_content,
    keyword_overlap_score,
    matched_policy_domains,
    numeric_focus_proximity_score,
    raw_score_relevance,
    section_relevance_score,
    title_keyword_boost,
)


def build_candidate_entry(profile, document, raw_score):
    source_text = re.sub(r"[^a-z0-9]+", " ", (document.metadata.get("source_name", "") or "").lower()).strip()
    page_text = re.sub(r"[^a-z0-9]+", " ", (document.page_content or "").lower()).strip()
    source_terms = set(source_text.split())
    page_terms = set(page_text.split())
    effective_terms = profile["ranked_terms"] or profile["query_terms"]
    source_match_count = sum(1 for term in effective_terms if term in source_text)
    phrase_match_count = sum(1 for phrase in profile["priority_phrases"] if phrase in source_text or phrase in page_text)
    focus_phrase_match_count = sum(1 for phrase in profile.get("focus_phrases", ()) if phrase in source_text or phrase in page_text)
    anchor_source_matches = len(profile["anchor_term_set"] & source_terms)
    anchor_content_matches = len(profile["anchor_term_set"] & page_terms)
    original_focus_source_matches = len(profile["original_focus_term_set"] & source_terms)
    original_focus_content_matches = len(profile["original_focus_term_set"] & page_terms)
    lexical_score = detailed_keyword_score(profile, document)
    keyword_score = keyword_overlap_score(profile, document)
    vector_similarity = raw_score_relevance(raw_score)
    lexical_similarity = min(1.0, lexical_score / config.LEXICAL_SIMILARITY_DIVISOR) if lexical_score > 0 else 0.0
    title_boost = title_keyword_boost(profile, document)
    matched_domains = matched_policy_domains(profile, source_text, page_text)
    policy_domain_hits = len(matched_domains)
    section_score = section_relevance_score(profile, page_text, source_text)
    title_match_count = sum(1 for term in effective_terms if term in source_text)
    has_numeric_signal = has_numeric_content(page_text)
    has_quantity_signal = has_quantity_content(page_text)
    has_policy_signal = has_policy_rule_content(page_text)
    numeric_focus_score = numeric_focus_proximity_score(profile, page_text)
    numeric_score = 0

    if profile.get("asks_numeric_answer"):
        if has_quantity_signal:
            numeric_score += 55
        else:
            numeric_score -= 12

        if has_policy_signal:
            numeric_score += 18

    similarity = min(
        1.0,
        (0.7 * vector_similarity) + (0.3 * keyword_score) + title_boost,
    )
    combined_relevance = (
        (similarity * 1000.0)
        + lexical_score
        + (policy_domain_hits * 25.0)
        + section_score
        + numeric_score
        + numeric_focus_score
    )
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
        "combined_relevance": combined_relevance,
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
    }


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
            "matched_policy_domains": list(entry.get("matched_policy_domains") or ()),
        }
        for entry in list(entries)[:limit]
    ]


def select_ranked_candidates(entries, *, profile=None):
    if not entries:
        return []

    def ranking_key(item):
        return (
            -item["similarity"],
            -item.get("keyword_score", 0.0),
            -item.get("title_boost", 0.0),
            -item["combined_relevance"],
            float(item["raw_score"]) if item["raw_score"] is not None else float("inf"),
            candidate_sort_key(item["document"]),
        )

    ranked_entries = sorted(
        entries,
        key=ranking_key,
    )
    if any(float(item.get("keyword_score", 0.0)) > 0.0 for item in ranked_entries):
        ranked_entries = [
            item
            for item in ranked_entries
            if float(item.get("keyword_score", 0.0)) > 0.0
        ]

    best_similarity = ranked_entries[0]["similarity"]
    best_document_group = ranked_entries[0]["document_group"]
    primary_threshold = max(config.MIN_CANDIDATE_SIMILARITY, best_similarity * config.MIN_RELATIVE_RELEVANCE)
    secondary_threshold = max(config.MIN_CANDIDATE_SIMILARITY, best_similarity * config.MIN_SECONDARY_DOCUMENT_RELEVANCE)
    selected_entries = []
    selected_document_groups = set()
    per_document_counts = {}
    selected_keys = set()
    preferred_primary_chunks = min(config.MAX_CHUNKS_PER_DOCUMENT, max(1, (config.TOP_K_RESULTS * 3 + 4) // 5))

    def can_use(item):
        document_group = item["document_group"]
        return per_document_counts.get(document_group, 0) < config.MAX_CHUNKS_PER_DOCUMENT

    def add_item(item):
        document_group = item["document_group"]
        document_key = candidate_key(item["document"])
        if document_key in selected_keys or not can_use(item):
            return False

        selected_entries.append(item)
        selected_keys.add(document_key)
        selected_document_groups.add(document_group)
        per_document_counts[document_group] = per_document_counts.get(document_group, 0) + 1
        return True

    def replace_lowest_ranked(preferred_item):
        document_key = candidate_key(preferred_item["document"])
        if document_key in selected_keys or not can_use(preferred_item):
            return False

        replacement_index = None
        replacement_key = None
        for index in range(len(selected_entries) - 1, -1, -1):
            existing_item = selected_entries[index]
            if existing_item["document_group"] == preferred_item["document_group"]:
                continue
            replacement_index = index
            replacement_key = candidate_key(existing_item["document"])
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
        if item["similarity"] < primary_threshold and selected_entries:
            continue
        add_item(item)
        if per_document_counts.get(best_document_group, 0) >= preferred_primary_chunks:
            break
        if len(selected_entries) >= config.TOP_K_RESULTS:
            break

    for item in ranked_entries:
        if item["similarity"] < primary_threshold and selected_entries:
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
            if item["similarity"] < secondary_threshold:
                continue
            if item["similarity"] < primary_threshold and item["source_match_count"] < 2 and item["phrase_match_count"] < 1:
                continue
            if not add_item(item):
                continue
            if len(selected_document_groups) >= config.MIN_CONTEXT_DOCUMENTS or len(selected_entries) >= config.TOP_K_RESULTS:
                break

    if profile and selected_entries:
        preferred_document_entries = [
            item for item in selected_entries if item["document_group"] == best_document_group
        ]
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
                has_numeric_coverage = any(
                    selected_item.get("has_quantity_signal") for selected_item in preferred_document_entries
                )
                has_policy_coverage = any(
                    selected_item.get("has_policy_signal") for selected_item in preferred_document_entries
                )
                needs_numeric_coverage = bool(profile.get("asks_numeric_answer")) and not has_numeric_coverage
                needs_policy_coverage = bool(profile.get("is_policy_query")) and not has_policy_coverage
                if not needs_numeric_coverage and not needs_policy_coverage:
                    break

    if selected_entries:
        return sorted(
            selected_entries,
            key=ranking_key,
        )[:config.TOP_K_RESULTS]

    return ranked_entries[:1]


def dedupe_vector_candidates(candidates):
    deduped_candidates = {}

    for document, score in candidates or []:
        document_key = candidate_key(document)
        numeric_score = float(score) if score is not None else float("inf")
        existing = deduped_candidates.get(document_key)

        if existing is None or numeric_score < existing[1]:
            deduped_candidates[document_key] = (document, numeric_score)

    return sorted(
        deduped_candidates.values(),
        key=lambda item: (float(item[1]), candidate_sort_key(item[0])),
    )


def scored_candidate_entries(question: str, candidates, *, strict_scope: bool = False):
    profile = build_query_profile(question)
    all_entries = [
        build_candidate_entry(profile, document, raw_score)
        for document, raw_score in dedupe_vector_candidates(candidates)
    ]
    entries = list(all_entries)
    if strict_scope:
        entries = [
            item
            for item in entries
            if item["combined_relevance"] > 0
            and has_direct_relevance_evidence(item)
            and (
                item["similarity"] >= config.MIN_CANDIDATE_SIMILARITY
                or has_anchor_relevance_evidence(item)
            )
        ]
    else:
        entries = [
            item
            for item in entries
            if item["combined_relevance"] > 0 and item["similarity"] >= config.MIN_CANDIDATE_SIMILARITY
        ]

    if not entries:
        entries = [
            item
            for item in all_entries
            if item["combined_relevance"] > 0 and has_direct_relevance_evidence(item)
        ]

    return select_ranked_candidates(entries, profile=profile)


def rank_candidate_matches(question: str, candidates, *, strict_scope: bool = False):
    return [
        (item["document"], item["raw_score"])
        for item in scored_candidate_entries(question, candidates, strict_scope=strict_scope)
    ]


def _normalize_preview(text: str, limit: int = 180) -> str:
    normalized = re.sub(r"\s+", " ", text or "").strip()
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit].rstrip()}..."


def candidate_debug_payload(candidates, *, include_scores: bool = True, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    payload = []

    for item in list(candidates)[:limit]:
        if include_scores:
            document, score = item
        else:
            document, score = item, None

        payload.append(
            {
                "score": round(float(score), 6) if score is not None else None,
                "document_id": normalize_document_id(document.metadata.get("document_id")),
                "document_name": document.metadata.get("source_name") or source_name(document.metadata.get("source")),
                "source": document.metadata.get("source"),
                "scope": document.metadata.get("document_scope"),
                "access": document.metadata.get("access"),
                "access_type": type(document.metadata.get("access")).__name__,
                "page": document.metadata.get("page"),
                "user_id": normalize_document_id(document.metadata.get("user_id")),
                "user_id_type": type(document.metadata.get("user_id")).__name__,
                "uploaded_by": normalize_document_id(document.metadata.get("uploaded_by")),
                "uploaded_by_type": type(document.metadata.get("uploaded_by")).__name__,
                "document_id_type": type(document.metadata.get("document_id")).__name__,
                "text_preview": _normalize_preview(document.page_content),
            }
        )

    return payload


def merge_retrieved_documents(question: str, vector_matches, lexical_matches):
    from .scoring import keyword_score

    ranked_candidates = {}

    for document, score in vector_matches:
        key = candidate_key(document)
        entry = ranked_candidates.setdefault(
            key,
            {
                "document": document,
                "vector_score": None,
                "keyword_score": 0,
            },
        )
        entry["vector_score"] = float(score) if entry["vector_score"] is None else min(entry["vector_score"], float(score))
        entry["keyword_score"] = max(entry["keyword_score"], keyword_score(question, document))

    for document in lexical_matches:
        key = candidate_key(document)
        entry = ranked_candidates.setdefault(
            key,
            {
                "document": document,
                "vector_score": None,
                "keyword_score": 0,
            },
        )
        entry["keyword_score"] = max(entry["keyword_score"], keyword_score(question, document))

    ranked = sorted(
        ranked_candidates.values(),
        key=lambda item: (
            -item["keyword_score"],
            item["vector_score"] if item["vector_score"] is not None else float("inf"),
        ),
    )

    return [item["document"] for item in ranked[:config.TOP_K_RESULTS]]


def scored_snapshot_candidates(documents, *, base_score: float):
    return dedupe_vector_candidates(
        [
            (document, base_score + index)
            for index, document in enumerate(documents[:config.TOP_K_RESULTS])
        ]
    )


def merge_snapshot_documents(*document_groups):
    merged_documents = {}

    for document_group in document_groups:
        for document in document_group or []:
            key = candidate_key(document)
            if key not in merged_documents:
                merged_documents[key] = document
            if len(merged_documents) >= config.TOP_K_RESULTS:
                return list(merged_documents.values())

    return list(merged_documents.values())


def best_entry_similarity(entries) -> float:
    if not entries:
        return 0.0

    return max(float(entry["similarity"]) for entry in entries)


def matches_required_policy_context(question: str, candidates) -> bool:
    profile = build_query_profile(question)

    if not profile["required_policy_domains"]:
        return True

    entries = scored_candidate_entries(question, candidates)
    return any(entry.get("matched_policy_domains") for entry in entries)


def has_sufficient_topic_match(question: str, candidates, *, minimum_similarity: float = config.MIN_CANDIDATE_SIMILARITY) -> bool:
    if not candidates:
        return False

    profile = build_query_profile(question)
    entries = scored_candidate_entries(question, candidates)
    if not entries:
        return False

    if best_entry_similarity(entries) < minimum_similarity:
        return False

    if profile["required_policy_domains"] and not any(entry.get("matched_policy_domains") for entry in entries):
        return False

    top_entry = entries[0]
    if profile["original_focus_terms"]:
        required_focus_matches = min(2, len(profile["original_focus_terms"]))
        top_focus_matches = int(top_entry.get("original_focus_source_matches", 0)) + int(top_entry.get("original_focus_content_matches", 0))
        if top_focus_matches < required_focus_matches:
            return False

    anchor_match_total = int(top_entry.get("anchor_source_matches", 0)) + int(top_entry.get("anchor_content_matches", 0))
    if len(profile["anchor_terms"]) >= 2:
        required_anchor_matches = min(2, len(profile["anchor_terms"]))
        if anchor_match_total < required_anchor_matches and int(top_entry.get("phrase_match_count", 0)) < 1:
            return False

    return True


def ensure_required_policy_context(question: str, candidates, *fallback_groups):
    return list(candidates)
