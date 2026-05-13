import re

from . import config
from .normalization import cached_normalize_text, normalize_scope
from .query_processing import build_query_profile, extract_terms, phrase_match_size


def normalized_source_name(document) -> str:
    return cached_normalize_text(document.metadata.get("source_name", ""))


def normalized_page_text(document) -> str:
    return cached_normalize_text(document.page_content or "")


def document_group_key(document) -> str:
    document_id = document.metadata.get("document_id")
    if document_id:
        return str(document_id).strip()
    source = document.metadata.get("source") or document.metadata.get("source_name") or ""
    return f"source:{source}"


def document_priority_boost(profile, document, source_text: str, page_text: str) -> int:
    return 0


def reference_page_penalty(document) -> int:
    raw_text = str(getattr(document, "page_content", "") or "")
    normalized_raw = raw_text.lower()
    dot_leader_count = raw_text.count("...")

    if dot_leader_count >= 3:
        return 140
    if "table of contents" in normalized_raw or "contents" in normalized_raw:
        return 120
    if re.search(r"\bchapter\s+\d+\b", normalized_raw) and dot_leader_count >= 1:
        return 100
    return 0


def _text_contains_term(text: str, term: str) -> bool:
    normalized_text = cached_normalize_text(text or "")
    normalized_term = cached_normalize_text(term or "")

    if not normalized_text or not normalized_term:
        return False

    if len(normalized_term) <= 2:
        return re.search(rf"\b{re.escape(normalized_term)}\b", normalized_text) is not None

    return normalized_term in normalized_text


def ranking_keywords(profile):
    return tuple(
        dict.fromkeys(
            term
            for term in (
                profile.get("keyword_terms")
                or profile.get("anchor_terms")
                or profile.get("original_focus_terms")
                or profile.get("ranked_terms")
                or profile.get("query_terms")
                or ()
            )
            if term
        )
    )


def keyword_overlap_matches(profile, document) -> int:
    keywords = ranking_keywords(profile)

    if not keywords:
        return 0

    searchable_terms = set(
        extract_terms(
            f"{normalized_source_name(document)} {normalized_page_text(document)}"
        )
    )
    return sum(1 for term in keywords if term in searchable_terms)


def keyword_overlap_score(profile, document) -> float:
    keywords = ranking_keywords(profile)

    if not keywords:
        return 0.0

    return keyword_overlap_matches(profile, document) / float(len(keywords))


def title_keyword_boost(profile, document) -> float:
    title_text = normalized_source_name(document) or cached_normalize_text(document.metadata.get("source", ""))

    if not title_text:
        return 0.0

    boost = 0.0
    keywords = ranking_keywords(profile)

    if keywords and any(_text_contains_term(title_text, term) for term in keywords):
        boost += 0.10

    if any(
        _text_contains_term(title_text, hint)
        for term in profile.get("document_priority_terms", ())
        for hint in config.DOCUMENT_PRIORITY_HINTS.get(term, ())
    ):
        boost += 0.05

    if any(
        _text_contains_term(title_text, domain_term)
        for domain in profile.get("required_policy_domains", ())
        for domain_term in config.POLICY_DOMAIN_TERMS.get(domain, ())
    ):
        boost += 0.05

    return min(0.15, boost)


def has_numeric_content(text: str) -> bool:
    normalized_text = cached_normalize_text(text or "")
    if not normalized_text:
        return False

    if re.search(r"\b\d+(?:\.\d+)?\b", normalized_text):
        return True

    return any(
        term in normalized_text
        for term in (
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
        )
    )


def has_quantity_content(text: str) -> bool:
    normalized_text = cached_normalize_text(text or "")
    if not normalized_text:
        return False

    if re.search(
        r"\b\d+(?:\.\d+)?\s+(?:working\s+)?(?:day|days|month|months)\b",
        normalized_text,
    ):
        return True

    if re.search(r"\b\d+(?:\.\d+)?\s+(?:per\s+annum|annual(?:ly)?)\b", normalized_text):
        return True

    return bool(
        re.search(
            r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen)"
            r"\s+(?:working\s+)?(?:day|days|month|months)\b",
            normalized_text,
        )
    )


def has_policy_rule_content(text: str) -> bool:
    normalized_text = cached_normalize_text(text or "")
    if not normalized_text:
        return False

    return any(
        term in normalized_text
        for term in (
            "entitlement",
            "entitlements",
            "eligibility",
            "leave type",
            "leave types",
            "policy definition",
            "definition",
            "definitions",
            "scope",
            "rule",
            "rules",
            "allowed",
            "accrual",
            "privilege",
            "carry forward",
            "annual leave",
            "annual entitlement",
            "purpose",
        )
    )


def numeric_focus_proximity_score(profile, text: str) -> int:
    normalized_text = cached_normalize_text(text or "")
    if not normalized_text or not profile.get("asks_numeric_answer"):
        return 0

    score = 0
    count_pattern = (
        r"(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen)"
        r"(?:\s+working)?\s+(?:day|days|month|months|per\s+annum)"
    )

    for phrase in profile.get("focus_phrases", ()):
        if re.search(
            rf"\b{re.escape(phrase)}\b(?:\W+\w+){{0,8}}\W+{count_pattern}\b",
            normalized_text,
        ) or re.search(
            rf"\b{count_pattern}\b(?:\W+\w+){{0,8}}\W+{re.escape(phrase)}\b",
            normalized_text,
        ):
            score += 95

    for term in profile.get("specific_focus_terms", ()):
        if re.search(
            rf"\b{re.escape(term)}\b(?:\W+\w+){{0,6}}\W+{count_pattern}\b",
            normalized_text,
        ) or re.search(
            rf"\b{count_pattern}\b(?:\W+\w+){{0,6}}\W+{re.escape(term)}\b",
            normalized_text,
        ):
            score += 110
        elif term in normalized_text and has_quantity_content(normalized_text):
            score += 20

    return score


def section_relevance_score(profile, page_text: str, source_text: str) -> int:
    section_score = 0
    leading_text = page_text[:500]
    high_priority_terms = (
        "definition",
        "definitions",
        "entitlement",
        "entitlements",
        "eligibility",
        "leave type",
        "leave types",
        "policy definition",
        "overview",
        "privilege",
    )
    medium_priority_terms = ("scope", "purpose")
    low_priority_terms = ("carry forward", "annual",)

    for term in high_priority_terms:
        if term in leading_text:
            section_score += 48
        elif term in page_text:
            section_score += 24
        if term in source_text:
            section_score += 12

    for term in medium_priority_terms:
        if term in leading_text:
            section_score += 24
        elif term in page_text:
            section_score += 12
        if term in source_text:
            section_score += 6

    for term in low_priority_terms:
        if term in leading_text:
            section_score += 10
        elif term in page_text:
            section_score += 4
        if term in source_text:
            section_score += 4

    for term in config.REDUCED_SECTION_TERMS:
        if term in leading_text:
            section_score -= 35
        elif term in page_text:
            section_score -= 18
        if term in source_text:
            section_score -= 8

    focus_terms = profile.get("original_focus_terms") or ()
    focus_matches_in_leading_text = sum(1 for term in focus_terms if term in leading_text)
    section_score += focus_matches_in_leading_text * 35

    if "chapter" in leading_text and focus_terms and focus_matches_in_leading_text == 0:
        section_score -= 28

    return section_score


def matched_policy_domains(profile, source_text: str, page_text: str):
    searchable_text = f"{source_text} {page_text}".strip()
    matched_domains = []

    for domain in profile["required_policy_domains"]:
        domain_terms = config.POLICY_DOMAIN_TERMS.get(domain, frozenset())
        if any(term in searchable_text for term in domain_terms):
            matched_domains.append(domain)

    return tuple(matched_domains)


def quick_keyword_score(profile, document) -> int:
    effective_terms = profile.get("keyword_terms") or profile["ranked_terms"] or profile["query_terms"]

    if not effective_terms:
        return 0

    source_text = normalized_source_name(document)
    page_text = normalized_page_text(document)
    page_terms = set(page_text.split())
    source_matches = sum(1 for term in effective_terms if term in source_text)
    content_matches = sum(1 for term in effective_terms if term in page_text)
    phrase_matches = sum(1 for phrase in profile["priority_phrases"] if phrase in source_text or phrase in page_text)
    focus_phrase_matches = sum(1 for phrase in profile.get("focus_phrases", ()) if phrase in source_text or phrase in page_text)
    exact_focus_matches = len(profile["original_focus_term_set"] & page_terms)
    exact_specific_focus_matches = len(profile["specific_focus_term_set"] & page_terms)
    matched_domains = matched_policy_domains(profile, source_text, page_text)

    if source_matches == 0 and content_matches == 0 and phrase_matches == 0 and focus_phrase_matches == 0:
        return 0

    score = source_matches * 8 + content_matches * 3 + phrase_matches * 30
    score += focus_phrase_matches * 95
    score += exact_focus_matches * 24
    score += exact_specific_focus_matches * 95
    score += len(matched_domains) * 45
    score += document_priority_boost(profile, document, source_text, page_text)
    score += section_relevance_score(profile, page_text, source_text)
    if profile.get("prefer_company_policy") and exact_specific_focus_matches == 0 and not matched_domains:
        score -= 40
    score -= reference_page_penalty(document)
    return score


def detailed_keyword_score(profile, document) -> int:
    effective_terms = profile.get("keyword_terms") or profile["ranked_terms"] or profile["query_terms"]
    effective_term_set = profile.get("keyword_term_set") or profile["ranked_term_set"] or profile["query_term_set"]

    if not effective_term_set:
        return 0

    source_text = normalized_source_name(document)
    source_terms = set(source_text.split())
    page_text = normalized_page_text(document)
    page_terms = set(page_text.split())

    exact_source_matches = len(effective_term_set & source_terms)
    source_matches = sum(1 for term in effective_terms if term in source_text)
    content_matches = sum(1 for term in effective_terms if term in page_text)
    exact_content_matches = len(profile["ranked_term_set"] & page_terms)
    exact_focus_matches = len(profile["original_focus_term_set"] & page_terms)
    exact_specific_focus_matches = len(profile["specific_focus_term_set"] & page_terms)
    phrase_hits = phrase_match_size(profile["ranked_terms"], page_text, gap_limit=2)
    source_phrase_hits = phrase_match_size(profile["ranked_terms"], source_text, gap_limit=1)
    focus_phrase_hits = sum(1 for phrase in profile.get("focus_phrases", ()) if phrase in page_text)
    source_focus_phrase_hits = sum(1 for phrase in profile.get("focus_phrases", ()) if phrase in source_text)
    matched_domains = matched_policy_domains(profile, source_text, page_text)

    score = exact_source_matches * 50 + source_matches * 20 + content_matches * 3
    score += exact_content_matches * 16
    score += exact_focus_matches * 55
    score += exact_specific_focus_matches * 85
    score += phrase_hits * 90
    score += source_phrase_hits * 45
    score += focus_phrase_hits * 150
    score += source_focus_phrase_hits * 80
    score += len(matched_domains) * 60
    score += document_priority_boost(profile, document, source_text, page_text)
    score += section_relevance_score(profile, page_text, source_text)

    if profile["ranked_terms"] and exact_content_matches == len(profile["ranked_term_set"]):
        score += 120

    score -= reference_page_penalty(document)

    return score


def keyword_score(question: str, document) -> int:
    profile = build_query_profile(question)
    if not profile["query_terms"]:
        return 0
    return detailed_keyword_score(profile, document)


def raw_score_relevance(raw_score: float | None) -> float:
    if raw_score is None:
        return 0.0

    try:
        numeric_score = float(raw_score)
    except (TypeError, ValueError):
        return 0.0

    # Qdrant returns cosine similarity scores in range [-1, 1] where higher = more similar.
    # Clamp to [0, 1] for use as a similarity weight downstream.
    # NOTE: Do NOT use 1/(1+score) — that formula inverts the ranking (designed for L2 distance).
    return max(0.0, min(1.0, numeric_score))
