import re

from .config import RETRIEVAL_EMPTY_MESSAGE
from .query_processing import build_query_profile

# Lazy import to avoid circular dependency at module load time
_sentence_selection = None
def _get_sentence_selection():
    global _sentence_selection
    if _sentence_selection is None:
        from . import sentence_selection as _mod
        _sentence_selection = _mod
    return _sentence_selection

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMERIC_QUERY_RE = re.compile(r"\b(how many|number|days|count)\b", flags=re.IGNORECASE)
_LIST_MARKER_ONLY_RE = re.compile(r"^(?:[-*]+|\d+[.)]?)$")
_REDUNDANT_ANSWER_PREFIX_RE = re.compile(
    r"^(?:according to (?:the )?(?:provided|retrieved) context|according to (?:the )?(?:provided|retrieved) documents|in other words)\s*[:,.-]?\s*",
    flags=re.IGNORECASE,
)
_GENERIC_FOCUS_TERMS = {
    "about",
    "allow",
    "allowed",
    "annual",
    "are",
    "count",
    "day",
    "days",
    "employee",
    "employees",
    "entitlement",
    "entitlements",
    "how",
    "leave",
    "many",
    "number",
    "per",
    "policy",
    "year",
}


def _clean_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _clean_multiline_text(value: str) -> str:
    cleaned_lines = []
    saw_content = False

    for raw_line in str(value or "").splitlines():
        cleaned_line = _clean_text(raw_line)
        if not cleaned_line:
            if saw_content and cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        cleaned_lines.append(cleaned_line)
        saw_content = True

    if cleaned_lines:
        while cleaned_lines and cleaned_lines[-1] == "":
            cleaned_lines.pop()
        return "\n".join(cleaned_lines).strip()
    return _clean_text(value)


def _split_sentences(value: str) -> list[str]:
    return [
        cleaned_sentence
        for sentence in _SENTENCE_SPLIT_RE.split(str(value or ""))
        for cleaned_sentence in [_clean_text(sentence)]
        if cleaned_sentence and not _LIST_MARKER_ONLY_RE.fullmatch(cleaned_sentence)
    ]


def concise_answer_text(answer_text: str, *, max_sentences: int = 2) -> str:
    normalized_answer = _clean_multiline_text(answer_text)
    if not normalized_answer:
        return ""

    cleaned_lines = []
    for raw_line in normalized_answer.splitlines():
        line = _clean_text(raw_line)
        if not line:
            continue
        lowered_line = line.lower()
        if lowered_line.startswith("summary:") or lowered_line.startswith("question:") or lowered_line.startswith("source:"):
            continue
        if _LIST_MARKER_ONLY_RE.fullmatch(line):
            continue
        line = re.sub(r"^(?:[-*]\s*|\d+[.)]\s*)", "", line).strip()
        if not line:
            continue
        cleaned_lines.append(line)

    cleaned_answer = " ".join(cleaned_lines).strip() or normalized_answer
    cleaned_answer = re.sub(r"^(?:final\s+answer|answer)(?:\s+\d+)?:\s*", "", cleaned_answer, flags=re.IGNORECASE).strip()

    while True:
        updated_answer = _REDUNDANT_ANSWER_PREFIX_RE.sub("", cleaned_answer).strip()
        if updated_answer == cleaned_answer:
            break
        cleaned_answer = updated_answer

    sentences = _split_sentences(cleaned_answer)
    if sentences:
        # ── Truncation guard ─────────────────────────────────────────
        # Drop incomplete trailing fragment (ends mid-sentence without
        # terminal punctuation, e.g. "for the purpose of")
        ss = _get_sentence_selection()
        if len(sentences) > 1 and ss.is_truncated_sentence(sentences[-1]):
            sentences = sentences[:-1]
        elif len(sentences) == 1 and ss.is_truncated_sentence(sentences[0]):
            # Single sentence that's truncated — keep but flag
            pass  # caller's truncation repair will handle
        cleaned_answer = " ".join(sentences[:max_sentences]).strip()

    return _clean_text(cleaned_answer)


def _is_metadata_sentence(sentence: str) -> bool:
    normalized = _clean_text(sentence).lower()
    if not normalized:
        return True
    return (
        normalized.startswith("document id:")
        or normalized == "content:"
        or (normalized.startswith("[") and normalized.endswith("]"))
    )


def _question_term_groups(question: str) -> tuple[set[str], set[str]]:
    normalized_question = str(question or "").lower()
    question_terms = {
        term
        for term in re.findall(r"[a-z0-9-]+", normalized_question)
        if len(term) > 2
    }
    try:
        profile = build_query_profile(question)
    except Exception:
        profile = {}

    focus_candidates = (
        profile.get("specific_focus_terms")
        or profile.get("main_keywords")
        or profile.get("original_focus_terms")
        or ()
    )
    focus_terms = {
        str(term or "").strip().lower()
        for term in focus_candidates
        if len(str(term or "").strip()) > 2
        and str(term or "").strip().lower() not in _GENERIC_FOCUS_TERMS
    }
    return question_terms, focus_terms


def extractive_answer_from_context(question: str, context: str, *, max_sentences: int = 5) -> str:
    needs_numeric_answer = query_needs_numeric_answer(question)
    question_terms, focus_terms = _question_term_groups(question)
    ranked_sentences = []

    for sentence in _split_sentences(context):
        if _is_metadata_sentence(sentence):
            continue
        sentence_terms = {
            term
            for term in re.findall(r"[a-z0-9-]+", sentence.lower())
            if len(term) > 2
        }
        if not sentence_terms:
            continue

        overlap = len(question_terms & sentence_terms)
        focus_overlap = len(focus_terms & sentence_terms)
        if focus_terms and focus_overlap <= 0 and overlap <= 1:
            continue
        numeric_bonus = 1 if needs_numeric_answer and re.search(r"\b\d+(?:\.\d+)?\b", sentence) else 0
        ranked_sentences.append(((4 * focus_overlap) + overlap + numeric_bonus, sentence))

    ranked_sentences.sort(key=lambda item: (-item[0], len(item[1])))
    selected = []

    for score, sentence in ranked_sentences:
        if score <= 0:
            continue
        if sentence not in selected:
            selected.append(sentence)
        if len(selected) >= max_sentences:
            break

    return " ".join(selected).strip()


def query_needs_numeric_answer(question: str) -> bool:
    return bool(_NUMERIC_QUERY_RE.search(str(question or "")))


def extract_consistent_numeric_answer(question: str, context: str, *, max_sentences: int = 2) -> str:
    if not query_needs_numeric_answer(question):
        return ""

    question_terms, focus_terms = _question_term_groups(question)
    sentences = [
        sentence
        for sentence in _split_sentences(context)
        if not _is_metadata_sentence(sentence)
    ]
    sentence_terms_list = [
        {
            term
            for term in re.findall(r"[a-z0-9-]+", sentence.lower())
            if len(term) > 2
        }
        for sentence in sentences
    ]
    evidence = []

    for index, sentence in enumerate(sentences):
        numbers = re.findall(r"\b\d+(?:\.\d+)?\b", sentence)
        if not numbers:
            continue

        sentence_terms = sentence_terms_list[index]
        overlap = len(question_terms & sentence_terms)
        focus_overlap = len(focus_terms & sentence_terms)
        can_borrow_focus_from_neighbors = (
            len(sentence_terms) <= 6
            or sentence.lower().startswith("entitlement")
            or sentence.lower().startswith("eligibility")
        )
        if focus_terms and focus_overlap <= 0 and can_borrow_focus_from_neighbors:
            neighboring_terms = set()
            if index > 0:
                neighboring_terms.update(sentence_terms_list[index - 1])
            if index + 1 < len(sentence_terms_list):
                neighboring_terms.update(sentence_terms_list[index + 1])
            focus_overlap = len(focus_terms & neighboring_terms)
            overlap = max(overlap, len(question_terms & neighboring_terms))
        if focus_terms and focus_overlap <= 0:
            continue
        if overlap <= 0 and not any(
            token in sentence.lower()
            for token in ("leave", "days", "day", "count", "number", "entitlement", "per annum")
        ):
            continue

        evidence.append(
            {
                "sentence": sentence,
                "numbers": list(dict.fromkeys(numbers)),
                "overlap": overlap,
                "focus_overlap": focus_overlap,
            }
        )

    if not evidence:
        return ""

    number_scores = {}
    for item in evidence:
        for number in item["numbers"]:
            score = number_scores.setdefault(
                number,
                {"count": 0, "best_focus_overlap": -1, "best_overlap": -1, "best_sentence": ""},
            )
            score["count"] += 1
            if item["focus_overlap"] > score["best_focus_overlap"] or (
                item["focus_overlap"] == score["best_focus_overlap"]
                and item["overlap"] > score["best_overlap"]
            ):
                score["best_focus_overlap"] = item["focus_overlap"]
                score["best_overlap"] = item["overlap"]
                score["best_sentence"] = item["sentence"]

    selected_number = sorted(
        number_scores.items(),
        key=lambda item: (
            -item[1]["count"],
            -item[1]["best_focus_overlap"],
            -item[1]["best_overlap"],
            item[0],
        ),
    )[0][0]

    selected_sentences = []
    for item in sorted(
        evidence,
        key=lambda candidate: (
            -candidate["focus_overlap"],
            -candidate["overlap"],
            len(candidate["sentence"]),
            candidate["sentence"],
        ),
    ):
        if selected_number not in item["numbers"]:
            continue
        if item["sentence"] not in selected_sentences:
            selected_sentences.append(item["sentence"])
        if len(selected_sentences) >= max_sentences:
            break

    return " ".join(selected_sentences).strip()


def build_summary_points(answer_text: str, *, max_points: int = 3) -> list[str]:
    normalized_answer = _clean_multiline_text(answer_text)
    if not normalized_answer or normalized_answer.lower() in {
        "not found",
        "not found.",
        "not found in documents",
        "not found in documents.",
        "answer not found in provided context",
        "answer not found in provided context.",
        "not specified in the provided policy context",
        "not specified in the provided policy context.",
        RETRIEVAL_EMPTY_MESSAGE.lower(),
    }:
        return [
            RETRIEVAL_EMPTY_MESSAGE,
            "Only indexed active documents were considered.",
            "No unsupported inference was added.",
        ]

    points = []
    for sentence in _split_sentences(normalized_answer):
        if sentence not in points:
            points.append(sentence.rstrip("."))
        if len(points) >= max_points:
            break

    if not points:
        points = [normalized_answer]

    return points[:max_points]


def format_answer_section(
    *,
    question: str,
    answer_text: str,
    source_lines: list[str],
    index: int,
    total_questions: int,
) -> str:
    normalized_answer = concise_answer_text(answer_text) or RETRIEVAL_EMPTY_MESSAGE
    # ── Final truncation guard ────────────────────────────────────────
    ss = _get_sentence_selection()
    if normalized_answer != RETRIEVAL_EMPTY_MESSAGE and ss.is_truncated_sentence(normalized_answer):
        # Attempt to complete from source_lines context if available
        context_text = " ".join(str(line) for line in source_lines if line)
        if context_text:
            repaired = ss.complete_truncated_answer(normalized_answer, context_text)
            if repaired != normalized_answer:
                normalized_answer = repaired
    answer_label = "Answer:" if total_questions == 1 else f"Answer {index}:"
    cleaned_source_lines = [_clean_text(line) for line in source_lines if _clean_text(line)]
    parts = [answer_label, normalized_answer]

    if cleaned_source_lines:
        parts.extend(["Source:", cleaned_source_lines[0]])

    return "\n".join(parts).strip()
