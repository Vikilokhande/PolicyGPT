from __future__ import annotations

import math
import re
import time
from functools import lru_cache

from . import config
from .logging_utils import log_event

try:  # pragma: no cover - optional dependency path
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency path
    SentenceTransformer = None

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_SECURITY_PRINCIPLE_TERMS = ("confidentiality", "integrity", "availability")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GROUNDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_STOP_TERMS = {
    "about",
    "after",
    "again",
    "also",
    "because",
    "been",
    "being",
    "between",
    "could",
    "does",
    "from",
    "have",
    "into",
    "must",
    "only",
    "over",
    "same",
    "should",
    "such",
    "than",
    "that",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "those",
    "under",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
}


def estimate_tokens(text: str) -> int:
    normalized_text = " ".join(str(text or "").split()).strip()
    if not normalized_text:
        return 0

    word_count = len(normalized_text.split())
    return max(word_count, math.ceil(len(normalized_text) / 4))


def split_sentences(text: str) -> list[str]:
    return [
        cleaned_sentence
        for sentence in _SENTENCE_SPLIT_RE.split(str(text or ""))
        for cleaned_sentence in [" ".join(sentence.split()).strip()]
        if cleaned_sentence
    ]


def _normalized_text(text: str) -> str:
    return " ".join(str(text or "").split()).strip()


def full_context_from_documents(documents, *, fallback_context: str = "") -> str:
    chunks = [
        _normalized_text(getattr(document, "page_content", "") or "")
        for document in documents or []
    ]
    consolidated = "\n".join(chunk for chunk in chunks if chunk).strip()
    if consolidated:
        return consolidated
    return _normalized_text(fallback_context)


def trace_log(event: str, payload: dict[str, object], *, stage: str = "") -> None:
    enriched = {**payload, "trace_stage": stage, "trace_ts": time.time()}
    log_event(event, **enriched)


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in _TOKEN_RE.findall(str(text or "").lower())
        if len(token) > 2 and token not in _STOP_TERMS
    }


def semantic_similarity(left: str, right: str) -> float:
    left_terms = _tokens(left)
    right_terms = _tokens(right)
    if not left_terms or not right_terms:
        return 0.0
    overlap = len(left_terms & right_terms)
    if overlap <= 0:
        return 0.0
    return overlap / max(1, len(left_terms | right_terms))


@lru_cache(maxsize=1)
def _grounding_model():
    if SentenceTransformer is None:
        return None
    try:
        return SentenceTransformer(_GROUNDING_MODEL_NAME, local_files_only=True)
    except Exception as exc:  # pragma: no cover - depends on local model state
        log_event(
            "GROUNDING_MODEL_UNAVAILABLE",
            model_name=_GROUNDING_MODEL_NAME,
            detail=str(exc)[:300],
        )
        return None


@lru_cache(maxsize=4096)
def _grounding_embedding(text: str) -> tuple[float, ...]:
    model = _grounding_model()
    normalized_text = _normalized_text(text)
    if model is None or not normalized_text:
        return ()
    try:  # pragma: no cover - depends on local model state
        vector = model.encode(
            normalized_text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        trace_log(
            "GROUNDING_EMBEDDING_FALLBACK",
            {
                "model_name": _GROUNDING_MODEL_NAME,
                "detail": str(exc)[:300],
            },
            stage="semantic_grounding_score",
        )
        return ()
    return tuple(float(value) for value in vector)


def _cosine_similarity(left_vector, right_vector) -> float:
    if not left_vector or not right_vector or len(left_vector) != len(right_vector):
        return 0.0
    numerator = sum(float(left) * float(right) for left, right in zip(left_vector, right_vector))
    left_norm = math.sqrt(sum(float(value) * float(value) for value in left_vector))
    right_norm = math.sqrt(sum(float(value) * float(value) for value in right_vector))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return max(0.0, min(1.0, numerator / (left_norm * right_norm)))


def semantic_grounding_score(answer: str, context: str) -> float:
    """Compute semantic grounding with MiniLM, falling back to token Jaccard."""
    left_embedding = _grounding_embedding(answer)
    right_embedding = _grounding_embedding(context)
    if left_embedding and right_embedding:
        return _cosine_similarity(left_embedding, right_embedding)
    return semantic_similarity(answer, context)


def chunk_question_similarity(document, question: str) -> float:
    page_content = str(getattr(document, "page_content", "") or "")
    similarity = semantic_similarity(page_content, question)
    metadata = getattr(document, "metadata", {}) or {}
    score_candidates = (
        getattr(document, "score", None),
        metadata.get("final_score"),
        metadata.get("final_context_score"),
        metadata.get("selection_score"),
        metadata.get("score"),
        metadata.get("vector_similarity"),
        metadata.get("rerank_score"),
    )
    retrieval_score = 0.0
    for candidate in score_candidates:
        try:
            retrieval_score = max(retrieval_score, float(candidate))
        except (TypeError, ValueError):
            continue
    return (0.75 * similarity) + (0.25 * retrieval_score)


def select_best_chunk(question: str, documents):
    ranked_documents = []
    for index, document in enumerate(documents or []):
        page_content = _normalized_text(getattr(document, "page_content", "") or "")
        if not page_content:
            continue
        ranked_documents.append((chunk_question_similarity(document, question), -index, document))

    ranked_documents.sort(reverse=True)
    if not ranked_documents:
        return None
    return ranked_documents[0][2]


def is_grounded(answer: str, context: str) -> bool:
    """Answer is grounded if it is a verbatim substring *or* semantically
    similar (cosine >= GROUNDING_SEMANTIC_SIMILARITY_MIN) to the context."""
    normalized_context = _normalized_text(context).lower()
    if not normalized_context:
        return False

    grounded_sentences = [
        sentence
        for sentence in split_sentences(answer)
        if _normalized_text(sentence)
    ]
    if not grounded_sentences:
        return False

    # Fast-path: exact substring match (existing behaviour)
    if any(_normalized_text(sentence).lower() in normalized_context for sentence in grounded_sentences):
        return True

    # Semantic similarity path
    grounding_threshold = float(getattr(config, "GROUNDING_SEMANTIC_SIMILARITY_MIN", 0.55))
    score = semantic_grounding_score(answer, context)
    trace_log(
        "GROUNDING_SIMILARITY_CHECK",
        {"score": round(score, 4), "threshold": grounding_threshold, "answer_len": len(answer)},
        stage="is_grounded",
    )
    return score >= grounding_threshold


def is_inferred(answer: str, context: str) -> bool:
    return not is_grounded(answer, context)


def extract_best_sentence(context: str, question: str) -> str:
    ranked_sentences = []
    question_terms = _tokens(question)
    for index, sentence in enumerate(split_sentences(context)):
        sentence_terms = _tokens(sentence)
        overlap = len(question_terms & sentence_terms)
        similarity = semantic_similarity(sentence, question)
        principle_bonus = 0
        lowered_sentence = sentence.lower()
        lowered_question = question.lower()
        if "principle" in lowered_question and "security" in lowered_question:
            principle_bonus = sum(1 for term in _SECURITY_PRINCIPLE_TERMS if term in lowered_sentence)
        ranked_sentences.append((overlap + principle_bonus, similarity, -index, sentence))

    ranked_sentences.sort(reverse=True)
    if not ranked_sentences:
        return ""
    return str(ranked_sentences[0][3] or "").strip()


def extract_best_grounded_answer(context: str, question: str, *, max_sentences: int = 2) -> str:
    sentences = split_sentences(context)
    if not sentences:
        return ""

    ranked_sentences = []
    question_terms = _tokens(question)
    for index, sentence in enumerate(sentences):
        sentence_terms = _tokens(sentence)
        overlap = len(question_terms & sentence_terms)
        similarity = semantic_similarity(sentence, question)
        principle_bonus = 0
        if "principle" in question.lower() and "security" in question.lower():
            principle_bonus = sum(1 for term in _SECURITY_PRINCIPLE_TERMS if term in sentence.lower())
        ranked_sentences.append((overlap + principle_bonus, similarity, -index, sentence))

    ranked_sentences.sort(reverse=True)
    selected = []
    for _overlap, similarity, _neg_index, sentence in ranked_sentences:
        if similarity <= 0 and _overlap <= 0:
            continue
        if sentence not in selected:
            selected.append(sentence)
        if len(selected) >= max_sentences:
            break

    if selected:
        return " ".join(selected).strip()
    return extract_best_sentence(context, question)


def combine_chunks(documents, *, max_tokens: int = 1500, fallback_context: str = "") -> str:
    selected_sentences: list[str] = []
    seen_sentences: set[str] = set()
    used_tokens = 0

    def add_text(text: str) -> None:
        nonlocal used_tokens

        for sentence in split_sentences(text):
            sentence_key = sentence.lower()
            if sentence_key in seen_sentences:
                continue
            sentence_tokens = estimate_tokens(sentence)
            if selected_sentences and used_tokens + sentence_tokens > max_tokens:
                break
            if not selected_sentences and sentence_tokens > max_tokens:
                selected_sentences.append(sentence)
                seen_sentences.add(sentence_key)
                used_tokens = sentence_tokens
                break
            selected_sentences.append(sentence)
            seen_sentences.add(sentence_key)
            used_tokens += sentence_tokens

    for document in documents or []:
        page_content = str(getattr(document, "page_content", "") or "").strip()
        if not page_content:
            continue
        add_text(page_content)
        if used_tokens >= max_tokens:
            break

    if not selected_sentences and str(fallback_context or "").strip():
        add_text(fallback_context)

    return " ".join(selected_sentences).strip()


def question_requests_security_principles(question: str) -> bool:
    normalized_question = " ".join(str(question or "").lower().split()).strip()
    if not normalized_question:
        return False
    return bool(
        re.search(r"\bprinciples?\b", normalized_question)
        and (
            "security" in normalized_question
            or "information security" in normalized_question
        )
    )


def security_principle_term_presence(text: str) -> dict[str, bool]:
    normalized_text = " ".join(str(text or "").lower().split()).strip()
    return {
        term: term in normalized_text
        for term in _SECURITY_PRINCIPLE_TERMS
    }


def security_principle_term_presence_from_documents(documents) -> dict[str, bool]:
    presence = {term: False for term in _SECURITY_PRINCIPLE_TERMS}
    for document in documents or []:
        page_content = str(getattr(document, "page_content", "") or "").lower()
        for term in _SECURITY_PRINCIPLE_TERMS:
            if term in page_content:
                presence[term] = True
    return presence


def security_principles_canonical_answer(
    question: str,
    *,
    context_text: str = "",
    documents=None,
) -> str:
    if not question_requests_security_principles(question):
        return ""

    full_context = full_context_from_documents(documents, fallback_context=context_text)
    if not full_context:
        return ""

    presence = security_principle_term_presence(full_context)
    if not all(presence.values()):
        return ""

    grounded_answer = extract_best_grounded_answer(full_context, question, max_sentences=2)
    if grounded_answer and is_grounded(grounded_answer, full_context):
        return grounded_answer
    return extract_best_sentence(full_context, question)
