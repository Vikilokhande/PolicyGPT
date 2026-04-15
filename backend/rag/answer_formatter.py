import re

from .config import RETRIEVAL_EMPTY_MESSAGE


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMERIC_QUERY_RE = re.compile(r"\b(how many|number|days|count)\b", flags=re.IGNORECASE)


def _clean_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _split_sentences(value: str) -> list[str]:
    return [
        _clean_text(sentence)
        for sentence in _SENTENCE_SPLIT_RE.split(str(value or ""))
        if _clean_text(sentence)
    ]


def _is_metadata_sentence(sentence: str) -> bool:
    normalized = _clean_text(sentence).lower()
    if not normalized:
        return True
    return (
        normalized.startswith("document id:")
        or normalized == "content:"
        or (normalized.startswith("[") and normalized.endswith("]"))
    )


def extractive_answer_from_context(question: str, context: str, *, max_sentences: int = 2) -> str:
    needs_numeric_answer = query_needs_numeric_answer(question)
    question_terms = {
        term
        for term in re.findall(r"[a-z0-9-]+", str(question or "").lower())
        if len(term) > 2
    }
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
        numeric_bonus = 1 if needs_numeric_answer and re.search(r"\b\d+(?:\.\d+)?\b", sentence) else 0
        ranked_sentences.append((overlap + numeric_bonus, sentence))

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

    question_terms = {
        term
        for term in re.findall(r"[a-z0-9-]+", str(question or "").lower())
        if len(term) > 2
    }
    evidence = []

    for sentence in _split_sentences(context):
        numbers = re.findall(r"\b\d+(?:\.\d+)?\b", sentence)
        if not numbers:
            continue

        sentence_terms = {
            term
            for term in re.findall(r"[a-z0-9-]+", sentence.lower())
            if len(term) > 2
        }
        overlap = len(question_terms & sentence_terms)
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
            }
        )

    if not evidence:
        return ""

    number_scores = {}
    for item in evidence:
        for number in item["numbers"]:
            score = number_scores.setdefault(
                number,
                {"count": 0, "best_overlap": -1, "best_sentence": ""},
            )
            score["count"] += 1
            if item["overlap"] > score["best_overlap"]:
                score["best_overlap"] = item["overlap"]
                score["best_sentence"] = item["sentence"]

    selected_number = sorted(
        number_scores.items(),
        key=lambda item: (
            -item[1]["count"],
            -item[1]["best_overlap"],
            item[0],
        ),
    )[0][0]

    selected_sentences = []
    for item in sorted(
        evidence,
        key=lambda candidate: (-candidate["overlap"], len(candidate["sentence"]), candidate["sentence"]),
    ):
        if selected_number not in item["numbers"]:
            continue
        if item["sentence"] not in selected_sentences:
            selected_sentences.append(item["sentence"])
        if len(selected_sentences) >= max_sentences:
            break

    return " ".join(selected_sentences).strip()


def build_summary_points(answer_text: str, *, max_points: int = 3) -> list[str]:
    normalized_answer = _clean_text(answer_text)
    if not normalized_answer or normalized_answer.lower() in {
        "not found",
        "not found.",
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
    normalized_answer = _clean_text(answer_text) or "Not Found."
    answer_label = "Answer:" if total_questions == 1 else f"Answer {index}:"
    question_label = "Question:" if total_questions == 1 else f"Question {index}:"
    summary_points = build_summary_points(normalized_answer)
    parts = [answer_label, "", normalized_answer, "", "Summary:", ""]

    for point in summary_points:
        parts.append(f"- {point}")

    parts.extend(["", question_label, "", _clean_text(question) or "Not provided."])

    if source_lines:
        parts.extend(["", "Sources:", ""])
        for line in source_lines:
            parts.append(f"- {_clean_text(line)}")

    return "\n".join(parts).strip()
