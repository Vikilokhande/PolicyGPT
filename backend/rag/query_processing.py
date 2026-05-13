import re
from functools import lru_cache

from . import config
from .normalization import cached_normalize_text, normalize_text
from .query_normalizer import normalize_query_for_retrieval

_SMALL_TALK_EXACT_MATCHES = {
    "good day",
    "good afternoon",
    "good evening",
    "good morning",
    "hello",
    "hello there",
    "how are you",
    "how are you doing",
    "how is it going",
    "hey",
    "hey there",
    "hi",
    "hi there",
    "thank you",
    "thanks",
    "thanks a lot",
}
_SMALL_TALK_PREFIXES = (
    "good day ",
    "good afternoon ",
    "good evening ",
    "good morning ",
    "hello ",
    "how are you ",
    "how is it going ",
    "hey ",
    "hi ",
    "thank you ",
    "thanks ",
)


def extract_terms(value: str):
    short_allowlist = {"hr", "it"}
    return [
        term
        for term in normalize_text(value).split()
        if len(term) > 2 or term in short_allowlist
    ]


def significant_terms(value: str):
    return [term for term in extract_terms(value) if term not in config.QUERY_STOPWORDS]


_AGGRESSIVE_LEAVE_EXPANSION_TERMS = {"carry", "forward", "encash", "encashment", "limit", "privilege", "entitlement"}
_GENERIC_LEAVE_QUERY_TERMS = {"leave", "policy", "employee", "employees", "hr"}
_LEAVE_EXPANSION_CONFIDENCE_THRESHOLD = 0.75
_AUXILIARY_POLICY_TERMS = frozenset(getattr(config, "AUXILIARY_POLICY_TERMS", set()))


def _allow_aggressive_leave_expansion(query_terms) -> bool:
    normalized_terms = tuple(str(term or "").strip().lower() for term in (query_terms or ()) if str(term or "").strip())
    if any(term in _AGGRESSIVE_LEAVE_EXPANSION_TERMS for term in normalized_terms):
        return True

    confidence = _leave_query_expansion_confidence(normalized_terms)
    return confidence < _LEAVE_EXPANSION_CONFIDENCE_THRESHOLD


def _leave_query_expansion_confidence(query_terms) -> float:
    focused_terms = [
        term
        for term in query_terms
        if len(term) > 2
        and term not in config.QUERY_STOPWORDS
        and term not in config.GENERIC_RELEVANCE_TERMS
        and term not in _GENERIC_LEAVE_QUERY_TERMS
    ]
    return min(1.0, len(focused_terms) / 2.0)


def _detect_policy_domains(query_terms) -> tuple[str, ...]:
    domain_scores = {domain: 0 for domain in config.POLICY_DOMAIN_TERMS}

    for term in query_terms:
        normalized_term = str(term or "").strip().lower()
        if not normalized_term:
            continue

        matched_direct_domain = False
        for domain, domain_terms in config.POLICY_DOMAIN_TERMS.items():
            if normalized_term in domain_terms:
                domain_scores[domain] += 3
                matched_direct_domain = True

        if matched_direct_domain:
            continue

        for expansion in config.QUERY_EXPANSION_MAP.get(normalized_term, ()):
            normalized_expansion = str(expansion or "").strip().lower()
            if not normalized_expansion:
                continue
            for domain, domain_terms in config.POLICY_DOMAIN_TERMS.items():
                if normalized_expansion in domain_terms:
                    domain_scores[domain] += 1

    best_score = max(domain_scores.values(), default=0)
    if best_score <= 0:
        return ()

    detected_domains = [
        domain
        for domain, score in domain_scores.items()
        if score == best_score
    ]
    return tuple(sorted(detected_domains))


def expand_query_terms(query_terms):
    # Domain-scoped expansion: only expand terms within the SAME detected policy
    # domain to prevent cross-domain pollution (e.g., HR terms in security queries).
    original_terms = list(dict.fromkeys(query_terms))
    expanded_terms = []
    required_policy_domains = set(_detect_policy_domains(query_terms))
    allow_aggressive_leave = _allow_aggressive_leave_expansion(original_terms)

    # Only expand if we detected a clear domain; expansion stays within that domain
    if required_policy_domains:
        allowed_expansion_terms = set()
        for domain in required_policy_domains:
            allowed_expansion_terms.update(config.POLICY_DOMAIN_TERMS.get(domain, frozenset()))

        seen = set(original_terms)
        for term in query_terms:
            for expansion in config.QUERY_EXPANSION_MAP.get(term, ()):
                if expansion not in seen and expansion in allowed_expansion_terms:
                    if (
                        "hr" in required_policy_domains
                        and not allow_aggressive_leave
                        and expansion in _AGGRESSIVE_LEAVE_EXPANSION_TERMS
                    ):
                        continue
                    expanded_terms.append(expansion)
                    seen.add(expansion)
                    if len(expanded_terms) >= 5:
                        break
            if len(expanded_terms) >= 5:
                break

    return tuple(original_terms + expanded_terms), tuple(sorted(required_policy_domains))


def _flexible_phrase_match(terms, normalized_text: str, *, gap_limit: int = 2) -> bool:
    if len(terms) < 2 or not normalized_text:
        return False

    pattern = rf"\b{re.escape(terms[0])}\b"

    for term in terms[1:]:
        pattern += rf"(?:\s+\w+){{0,{gap_limit}}}\s+\b{re.escape(term)}\b"

    return re.search(pattern, normalized_text) is not None


def phrase_match_size(query_terms, normalized_text: str, *, gap_limit: int = 2) -> int:
    if len(query_terms) < 2 or not normalized_text:
        return 0

    max_size = min(4, len(query_terms))

    for size in range(max_size, 1, -1):
        for start in range(0, len(query_terms) - size + 1):
            if _flexible_phrase_match(query_terms[start:start + size], normalized_text, gap_limit=gap_limit):
                return size

    return 0


def classify_query_intent(question: str):
    normalized_question = cached_normalize_text(question)
    words = [token for token in normalized_question.split() if token]
    word_count = len(words)
    is_small_talk = (
        normalized_question in _SMALL_TALK_EXACT_MATCHES
        or any(normalized_question.startswith(prefix) for prefix in _SMALL_TALK_PREFIXES)
    )

    return {
        "classification": "small_talk" if is_small_talk else "document_query",
        "normalized_question": normalized_question,
        "word_count": word_count,
        "skip_retrieval": is_small_talk,
    }


@lru_cache(maxsize=256)
def build_query_profile(question: str):
    normalized_query = normalize_query_for_retrieval(question)
    analysis_question = normalized_query.rewritten_question or str(question or "")
    normalized_question = cached_normalize_text(analysis_question)
    original_query_terms = tuple(dict.fromkeys(extract_terms(analysis_question)))
    short_focus_allowlist = {"hr", "it"}
    phrase_query_terms = tuple(
        term
        for term in original_query_terms
        if len(term) > 1 and term not in config.QUERY_STOPWORDS
    )
    phrase_terms = tuple(
        term for term in original_query_terms if len(term) > 1 and term not in config.FOCUS_PHRASE_STOPWORDS
    )
    query_terms, required_policy_domains = expand_query_terms(original_query_terms)
    ranked_terms = tuple(term for term in query_terms if term not in config.QUERY_STOPWORDS)
    query_term_set = frozenset(query_terms)
    ranked_term_set = frozenset(ranked_terms)
    anchor_terms = tuple(term for term in ranked_terms if term not in config.GENERIC_RELEVANCE_TERMS)
    original_focus_terms = tuple(
        term
        for term in original_query_terms
        if len(term) > 2 and term not in config.QUERY_STOPWORDS and term not in config.GENERIC_RELEVANCE_TERMS
    )
    priority_terms = tuple(term for term in query_terms if term in config.POLICY_PRIORITY_TERMS)
    matched_priority_phrases = tuple(
        phrase
        for phrase in config.POLICY_PRIORITY_PHRASES
        if phrase in normalized_question
    )
    document_priority_terms = tuple(
        term
        for term in original_query_terms
        if term in config.DOCUMENT_PRIORITY_HINTS
    )
    asks_numeric_answer = bool(
        re.search(r"\b(how many|number|days|count|maximum|minimum|limit|carry forward|carryforward)\b", normalized_question)
    )
    focus_phrases = tuple(
        dict.fromkeys(
            " ".join(phrase_terms[index:index + 2])
            for index in range(max(0, len(phrase_terms) - 1))
            if len(phrase_terms[index:index + 2]) == 2
            and not any(
                term in config.FOCUS_PHRASE_GENERIC_TERMS
                or term in config.QUERY_STOPWORDS
                or term in config.GENERIC_RELEVANCE_TERMS
                for term in phrase_terms[index:index + 2]
            )
        )
    )
    priority_phrases = tuple(dict.fromkeys((*matched_priority_phrases, *focus_phrases)))
    specific_focus_terms = tuple(
        term
        for term in phrase_terms
        if (
            (len(term) > 2 or term in short_focus_allowlist)
            and term not in config.QUERY_STOPWORDS
            and term not in config.GENERIC_RELEVANCE_TERMS
            and term
            not in {
                "day",
                "days",
                # NOTE: "leave" intentionally NOT excluded — it is the primary domain
                # signal for leave-policy queries and must contribute to scoring.
                "policy",
                "rule",
                "rules",
            }
        )
    )
    domain_hint = None
    if "leave" in normalized_question:
        domain_hint = "leave_policy"
    elif (
        "password" in normalized_question
        or "security" in normalized_question
        or "information security" in normalized_question
        or "it policy" in normalized_question
        or "information technology" in normalized_question
        or "it" in original_query_terms
    ):
        domain_hint = "security_policy"

    main_keywords = list(specific_focus_terms)
    if domain_hint == "leave_policy" and "leave" not in main_keywords:
        main_keywords.insert(0, "leave")
    if "password" in normalized_question and "password" not in main_keywords:
        main_keywords.insert(0, "password")
    elif domain_hint == "security_policy":
        for security_term in ("it", "security"):
            if security_term in original_query_terms and security_term not in main_keywords:
                main_keywords.insert(0, security_term)
        if not any(term in {"it", "security", "password"} for term in main_keywords):
            main_keywords.insert(0, "security")

    if not main_keywords:
        fallback_terms = (
            specific_focus_terms
            or tuple(
                term
                for term in phrase_query_terms
                if term not in config.QUERY_STOPWORDS and term not in config.GENERIC_RELEVANCE_TERMS
            )
            or tuple(
                term
                for term in ranked_terms
                if term not in config.GENERIC_RELEVANCE_TERMS and (len(term) > 2 or term in short_focus_allowlist)
            )
        )
        if fallback_terms:
            main_keywords.append(fallback_terms[0])

    main_keywords = tuple(dict.fromkeys(main_keywords))
    prioritized_keyword_terms = tuple(
        dict.fromkeys(
            term
            for term in (
                *specific_focus_terms,
                *main_keywords,
                *original_focus_terms,
                *ranked_terms,
            )
            if term and term not in config.QUERY_STOPWORDS
        )
    )
    strict_keyword_terms = tuple(
        term
        for term in prioritized_keyword_terms
        if term not in _AUXILIARY_POLICY_TERMS
    )
    keyword_terms = strict_keyword_terms or prioritized_keyword_terms
    asks_applicability = bool(
        re.search(r"\b(apply|applies|applicability|scope|eligible|eligibility)\b", normalized_question)
        or normalized_question.startswith("who does")
    )
    asks_reason = bool(
        re.search(r"\b(why|reason|reasons|importance|important)\b", normalized_question)
    )
    asks_objective = bool(
        re.search(r"\b(objective|purpose|intent|aim|goal|overview)\b", normalized_question)
    )
    asks_password_guidance = bool(
        "password" in normalized_question
        and re.search(r"\b(strong|characteristics|minimum|length|special|controls?)\b", normalized_question)
    )
    vector_expansion_terms = [
        term
        for term in query_terms
        if term not in original_query_terms
    ]
    if asks_reason:
        vector_expansion_terms = [
            term
            for term in vector_expansion_terms
            if term in {"security", "leave", "policy", "technology", "it", "hr"}
        ]
    grounding_query_terms = tuple(
        dict.fromkeys(
            term
            for term in (
                specific_focus_terms
                or main_keywords
                or original_focus_terms
                or ranked_terms
                or query_terms
                or original_query_terms
            )
            if term
            and term not in config.QUERY_STOPWORDS
            and (len(term) > 2 or term in short_focus_allowlist)
        )
    )
    return {
        "normalized_question": normalized_question,
        "original_query_terms": original_query_terms,
        "phrase_query_terms": phrase_query_terms,
        "query_terms": query_terms,
        "query_term_set": query_term_set,
        "ranked_terms": ranked_terms,
        "ranked_term_set": ranked_term_set,
        "anchor_terms": anchor_terms,
        "anchor_term_set": frozenset(anchor_terms),
        "original_focus_terms": original_focus_terms,
        "original_focus_term_set": frozenset(original_focus_terms),
        "priority_terms": priority_terms,
        "priority_phrases": priority_phrases,
        "focus_phrases": focus_phrases,
        "grounding_query_terms": grounding_query_terms,
        "specific_focus_terms": specific_focus_terms,
        "specific_focus_term_set": frozenset(specific_focus_terms),
        "main_keywords": main_keywords,
        "keyword_terms": keyword_terms,
        "keyword_term_set": frozenset(keyword_terms),
        "domain_hint": domain_hint,
        "asks_applicability": asks_applicability,
        "asks_reason": asks_reason,
        "asks_objective": asks_objective,
        "asks_password_guidance": asks_password_guidance,
        "document_priority_terms": document_priority_terms,
        "required_policy_domains": required_policy_domains,
        "prefer_company_policy": bool(required_policy_domains or priority_terms or priority_phrases),
        "asks_numeric_answer": asks_numeric_answer,
        "rewritten_question": analysis_question,
        "rewrite_applied": bool(normalized_query.rewrite_applied),
        "vector_query": (
            analysis_question
            if not query_terms or not vector_expansion_terms
            else f"{analysis_question}\nRelevant policy terms: {' '.join(vector_expansion_terms)}"
        ).strip(),
        "is_policy_query": bool(priority_terms or priority_phrases or required_policy_domains),
    }
