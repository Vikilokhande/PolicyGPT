import re


_INLINE_NUMBERED_SPLIT_RE = re.compile(r"\s+(?=(?:\d+[.)]|[A-Za-z][.)])\s+)")
_LEADING_MARKER_RE = re.compile(r"^\s*(?:\d+[.)]|[A-Za-z][.)]|[-*•])\s*")


def _normalize_question_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _clean_question_fragment(value: str) -> str:
    cleaned = _LEADING_MARKER_RE.sub("", str(value or "").strip())
    return _normalize_question_text(cleaned)


def split_questions(question_text: str) -> list[str]:
    normalized_text = _normalize_question_text(question_text)

    if not normalized_text:
        return []

    line_candidates = [
        _clean_question_fragment(line)
        for raw_line in str(question_text or "").splitlines()
        if (line := raw_line.strip())
    ]
    line_candidates = [line for line in line_candidates if line]

    if len(line_candidates) > 1 and sum("?" in line for line in line_candidates) >= 1:
        return line_candidates

    numbered_segments = re.split(r"(?=\s*\d+[.)]\s+)", normalized_text)
    numbered_candidates = [_clean_question_fragment(segment) for segment in numbered_segments if segment.strip()]
    if len(numbered_candidates) > 1:
        return numbered_candidates

    question_mark_candidates = [
        _clean_question_fragment(part)
        for part in re.split(r"(?<=[?])\s+", normalized_text)
        if part.strip()
    ]
    if len(question_mark_candidates) > 1:
        return question_mark_candidates

    return [normalized_text]


def is_multi_question(question_text: str) -> bool:
    return len(split_questions(question_text)) > 1
