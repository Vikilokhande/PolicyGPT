import re
from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizedQuery:
    original: str
    retrieval_text: str
    normalized_question: str
    keywords: tuple[str, ...]


def _clean_question(question: str) -> str:
    return " ".join(str(question or "").split()).strip()


def _normalize_text(question: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(question or "").lower())
    return " ".join(normalized.split()).strip()


def normalize_query_for_retrieval(question: str) -> NormalizedQuery:
    cleaned_question = _clean_question(question)
    normalized_question = _normalize_text(cleaned_question)
    keywords = tuple(dict.fromkeys(token for token in normalized_question.split() if token))

    return NormalizedQuery(
        original=cleaned_question,
        retrieval_text=normalized_question or cleaned_question.lower(),
        normalized_question=normalized_question or cleaned_question.lower(),
        keywords=keywords,
    )
