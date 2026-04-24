import difflib
import re
from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class NormalizedQuery:
    original: str
    rewritten_question: str
    retrieval_text: str
    normalized_question: str
    keywords: tuple[str, ...]
    rewrite_applied: bool = False


def _clean_question(question: str) -> str:
    return " ".join(str(question or "").split()).strip()


def _normalize_text(question: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(question or "").lower())
    return " ".join(normalized.split()).strip()


_TELEGRAPHIC_QUERY_MAX_TOKENS = 8
_WH_TERMS = {"what", "which", "who", "when", "where", "why", "how"}
_HELPER_TERMS = {
    "a",
    "an",
    "are",
    "can",
    "could",
    "do",
    "does",
    "for",
    "from",
    "in",
    "is",
    "may",
    "of",
    "on",
    "should",
    "the",
    "to",
    "under",
    "will",
}
_INTENT_TERMS = {
    "goal",
    "purpose",
    "objective",
    "aim",
    "intent",
    "scope",
    "eligibility",
    "eligible",
    "apply",
    "applies",
    "applicability",
    "limit",
    "maximum",
    "minimum",
    "count",
    "number",
    "days",
    "reason",
    "reasons",
    "importance",
}
_TOKEN_CORRECTIONS = {
    "abt": "about",
    "aply": "apply",
    "appliess": "applies",
    "aplly": "apply",
    "authn": "authentication",
    "authz": "authorization",
    "benifits": "benefits",
    "beravement": "bereavement",
    "calender": "calendar",
    "carryforward": "carry forward",
    "cary": "carry",
    "casul": "casual",
    "charcters": "characters",
    "charcter": "character",
    "eligiblity": "eligibility",
    "encahsment": "encashment",
    "goall": "goal",
    "hat": "what",
    "hom": "home",
    "howmny": "how many",
    "leav": "leave",
    "leavs": "leave",
    "minumum": "minimum",
    "pasword": "password",
    "paswd": "password",
    "plicy": "policy",
    "polciy": "policy",
    "polcy": "policy",
    "purpse": "purpose",
    "reimbursment": "reimbursement",
    "relevent": "relevant",
    "sickleave": "sick leave",
    "vacaton": "vacation",
    "wfh": "work from home",
    "workfromhome": "work from home",
    "wrk": "work",
}
_PHRASE_REPLACEMENTS = (
    (("work", "home"), ("work", "from", "home")),
    (("carry", "forward"), ("carry", "forward")),
    (("password", "reset"), ("password", "reset")),
)
_OBJECTIVE_TERMS = {"goal", "purpose", "objective", "aim", "intent"}
_APPLICABILITY_TERMS = {"apply", "applies", "applicability", "scope", "eligible", "eligibility", "who"}
_NUMERIC_TERMS = {"count", "days", "limit", "maximum", "minimum", "number"}
_REASON_TERMS = {"importance", "reason", "reasons", "why"}
_POLICY_HINT_TERMS = {
    *config.POLICY_PRIORITY_TERMS,
    "attendance",
    "benefit",
    "benefits",
    "holiday",
    "holidays",
    "password",
    "security",
    "travel",
    "vacation",
    "work",
    "home",
}
_REWRITE_VOCABULARY = frozenset(
    {
        *_WH_TERMS,
        *_HELPER_TERMS,
        *_INTENT_TERMS,
        *_POLICY_HINT_TERMS,
        "allowed",
        "annual",
        "authentication",
        "balance",
        "balances",
        "calendar",
        "casual",
        "characters",
        "document",
        "documents",
        "forgotten",
        "forward",
        "leave",
        "lost",
        "paid",
        "policy",
        "reset",
        "sick",
        "time",
        "unused",
    }
)


def _tokenize(question: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(question or "").lower())


def _correct_token(token: str) -> list[str]:
    normalized_token = str(token or "").strip().lower()
    if not normalized_token:
        return []

    manual_rewrite = _TOKEN_CORRECTIONS.get(normalized_token)
    if manual_rewrite:
        return [piece for piece in manual_rewrite.split() if piece]

    if normalized_token in _REWRITE_VOCABULARY:
        return [normalized_token]

    candidate_matches = difflib.get_close_matches(normalized_token, _REWRITE_VOCABULARY, n=1, cutoff=0.88)
    if candidate_matches:
        return [candidate_matches[0]]

    return [normalized_token]


def _expand_phrase_tokens(tokens: list[str]) -> list[str]:
    expanded_tokens: list[str] = []
    index = 0
    while index < len(tokens):
        replacement = None
        for source_tokens, target_tokens in _PHRASE_REPLACEMENTS:
            if tuple(tokens[index:index + len(source_tokens)]) == source_tokens:
                replacement = list(target_tokens)
                index += len(source_tokens)
                break
        if replacement is not None:
            expanded_tokens.extend(replacement)
            continue
        expanded_tokens.append(tokens[index])
        index += 1
    return expanded_tokens


def _is_telegraphic_query(cleaned_question: str, tokens: list[str]) -> bool:
    if not tokens:
        return False
    if "?" in str(cleaned_question or ""):
        return False
    if any(token in {"is", "are", "can", "do", "does"} for token in tokens[1:4]):
        return False
    if tokens[0] in _WH_TERMS:
        return len(tokens) <= _TELEGRAPHIC_QUERY_MAX_TOKENS
    if any(token in _WH_TERMS for token in tokens):
        return len(tokens) <= _TELEGRAPHIC_QUERY_MAX_TOKENS
    return len(tokens) <= _TELEGRAPHIC_QUERY_MAX_TOKENS


def _subject_terms(tokens: list[str]) -> list[str]:
    preserve_from_in_wfh = False
    for index in range(len(tokens) - 2):
        if tuple(tokens[index:index + 3]) == ("work", "from", "home"):
            preserve_from_in_wfh = True
            break
    subject = [
        token
        for token in tokens
        if token not in (_WH_TERMS | _INTENT_TERMS)
        and (token not in _HELPER_TERMS or (preserve_from_in_wfh and token == "from"))
    ]
    if {"work", "from", "home"}.issubset(set(subject)) and "leave" in subject:
        subject = [token for token in subject if token != "leave"]
    if "policy" in subject and len(subject) > 1:
        subject = [token for token in subject if token != "policy"] + ["policy"]
    return subject


def _join_subject_tokens(tokens: list[str]) -> str:
    if not tokens:
        return ""

    joined = " ".join(tokens).strip()
    if joined.endswith(" policy") or joined.endswith(" document"):
        return joined
    if any(token in _POLICY_HINT_TERMS for token in tokens):
        return f"{joined} policy".strip()
    return joined


def _rewrite_query(cleaned_question: str) -> tuple[str, bool]:
    corrected_tokens = _expand_phrase_tokens(
        [
            piece
            for token in _tokenize(cleaned_question)
            for piece in _correct_token(token)
        ]
    )
    if not corrected_tokens:
        return cleaned_question, False

    normalized_question = " ".join(corrected_tokens).strip()
    rewrite_applied = normalized_question != _normalize_text(cleaned_question)
    if not _is_telegraphic_query(cleaned_question, corrected_tokens):
        return (normalized_question if rewrite_applied else cleaned_question), rewrite_applied

    subject_text = _join_subject_tokens(_subject_terms(corrected_tokens))
    if not subject_text:
        return normalized_question, rewrite_applied

    if any(token in _OBJECTIVE_TERMS for token in corrected_tokens):
        return f"What is the goal of {subject_text}?".strip(), True
    if any(token in _REASON_TERMS for token in corrected_tokens):
        return f"Why does the {subject_text} matter?".strip(), True
    if any(token in _APPLICABILITY_TERMS for token in corrected_tokens):
        return f"Who is eligible under the {subject_text}?".strip(), True
    if any(token in {"limit", "maximum", "minimum"} for token in corrected_tokens):
        return f"What is the {subject_text} limit?".strip(), True
    if any(token in _NUMERIC_TERMS for token in corrected_tokens):
        return f"How many {subject_text} are allowed?".strip(), True
    return f"What does the {subject_text} say?".strip(), True


def normalize_query_for_retrieval(question: str) -> NormalizedQuery:
    cleaned_question = _clean_question(question)
    rewritten_question, rewrite_applied = _rewrite_query(cleaned_question)
    normalized_question = _normalize_text(rewritten_question or cleaned_question)
    keywords = tuple(dict.fromkeys(token for token in normalized_question.split() if token))

    return NormalizedQuery(
        original=cleaned_question,
        rewritten_question=rewritten_question or cleaned_question,
        retrieval_text=normalized_question or cleaned_question.lower(),
        normalized_question=normalized_question or cleaned_question.lower(),
        keywords=keywords,
        rewrite_applied=rewrite_applied,
    )
