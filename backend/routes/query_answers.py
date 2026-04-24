import re

from backend.core import RETRIEVAL_EMPTY_MESSAGE
from backend.rag import config as rag_config
from backend.rag.answer_formatter import (
    extract_consistent_numeric_answer,
    extractive_answer_from_context,
    format_answer_section,
    query_needs_numeric_answer,
)

from .query_support import (
    NOT_FOUND_IN_DOCUMENT_MESSAGE,
    answer_supported_by_context,
    empty_answer_payload,
    fallback_answer_from_context,
    format_context_for_llm,
    group_context_documents,
    is_not_found_answer,
    normalized_response_answer,
    strip_answer_prefix,
    support_terms,
)

_LIST_MARKER_ONLY_RE = re.compile(r"^(?:[-*]+|\d+[.)]?)$")
_INFERENCE_MARKERS = (
    "implies",
    "suggests",
    "not explicitly stated",
    "it is not explicitly stated",
    "therefore",
)


def grounded_answer_from_context(question: str, context: str, documents, *, allow_chunk_fallback: bool = True) -> tuple[str, str]:
    grounded_context = context or format_context_for_llm(documents)
    numeric_answer = extract_consistent_numeric_answer(question, grounded_context)
    if numeric_answer:
        return numeric_answer, "numeric_consensus"

    extractive_answer = extractive_answer_from_context(question, grounded_context)
    if extractive_answer and answer_supported_by_context(extractive_answer, question, grounded_context):
        return extractive_answer, "extractive_context"

    if allow_chunk_fallback:
        chunk_fallback = strip_answer_prefix(fallback_answer_from_context(documents))
        if chunk_fallback:
            return chunk_fallback, "chunk_fallback"
    return "", "no_context"


def source_groups_for_answer(documents, answer_text: str, *, max_sources: int = 4):
    answer_terms = support_terms(answer_text)
    selected_groups = []
    for group in group_context_documents(documents, max_documents=max_sources, max_chunks_per_document=1):
        group_terms = support_terms(" ".join(group.get("chunks") or []))
        if not answer_terms or (answer_terms & group_terms):
            selected_groups.append(group)
    if selected_groups:
        return selected_groups[:max_sources]
    return group_context_documents(documents, max_documents=max_sources, max_chunks_per_document=1)


def _document_source_name(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(
        metadata.get("document_name")
        or metadata.get("source_name")
        or metadata.get("title")
        or metadata.get("document_filename")
        or metadata.get("filename")
        or metadata.get("source")
        or ""
    ).strip()


def _document_source_page(document) -> int | None:
    page = (getattr(document, "metadata", {}) or {}).get("page")
    return (page + 1) if isinstance(page, int) else None


def _numeric_score(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _question_context_overlap(question: str, context: str) -> int:
    return len(support_terms(question) & support_terms(context))


def _documents_have_relevant_context(question: str, context: str, documents) -> bool:
    if not list(documents or []):
        return False

    if _question_context_overlap(question, context) >= 2:
        return True

    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        vector_similarity = _numeric_score(metadata.get("vector_similarity"))
        final_score = _numeric_score(
            metadata.get("final_score", metadata.get("selection_score", metadata.get("score", metadata.get("rerank_score"))))
        )
        keyword_score = _numeric_score(metadata.get("keyword_score"))
        if vector_similarity >= float(rag_config.MIN_VECTOR_SIMILARITY):
            return True
        if final_score >= float(rag_config.MIN_RELEVANT_ANSWER_SCORE):
            return True
        if keyword_score >= 0.4 and _question_context_overlap(question, getattr(document, "page_content", "") or "") >= 1:
            return True

    return False


def _document_source_ranking(document, answer_text: str, *, index: int) -> tuple[float, float, float, int]:
    metadata = getattr(document, "metadata", {}) or {}
    rerank_score = metadata.get("final_score", metadata.get("selection_score", metadata.get("rerank_score", metadata.get("cross_encoder_score"))))
    score = metadata.get("score", metadata.get("final_score", metadata.get("combined_relevance", metadata.get("cross_encoder_score", 0.0))))
    answer_terms = support_terms(answer_text)
    document_terms = support_terms(str(getattr(document, "page_content", "") or ""))
    overlap = float(len(answer_terms & document_terms))
    return (
        float(rerank_score is not None),
        _numeric_score(rerank_score if rerank_score is not None else score),
        _numeric_score(score) + overlap,
        _numeric_score(score),
        -int(index),
    )


def _format_source_line(document_name: str, page: int | None) -> str:
    return f"{document_name} - Page {page}" if page is not None else document_name


def top_source_for_answer(documents, answer_text: str, *, fallback_lines=None) -> dict[str, object] | None:
    ranked_sources = {}

    for index, document in enumerate(documents or []):
        document_name = _document_source_name(document)
        page = _document_source_page(document)
        if not document_name or page is None:
            continue

        source_key = (document_name, page)
        candidate = {
            "document_name": document_name,
            "page": page,
            "line": _format_source_line(document_name, page),
            "ranking_key": _document_source_ranking(document, answer_text, index=index),
        }
        existing_candidate = ranked_sources.get(source_key)
        if existing_candidate is None or candidate["ranking_key"] > existing_candidate["ranking_key"]:
            ranked_sources[source_key] = candidate

    if ranked_sources:
        return sorted(
            ranked_sources.values(),
            key=lambda item: item["ranking_key"],
            reverse=True,
        )[0]

    for raw_line in fallback_lines or ():
        cleaned_line = " ".join(str(raw_line or "").split()).strip()
        if not cleaned_line:
            continue
        match = re.match(r"^(?P<document_name>.+?)\s*-\s*Page\s*(?P<page>\d+)\s*$", cleaned_line, flags=re.IGNORECASE)
        if match:
            return {
                "document_name": match.group("document_name").strip(),
                "page": int(match.group("page")),
                "line": cleaned_line,
            }

    return None


def format_answer_sources(documents, answer_text: str, *, max_sources: int = 4) -> str:
    top_source = top_source_for_answer(documents, answer_text)
    if not top_source:
        return ""
    return "Source:\n" + str(top_source.get("line") or "").strip()


def format_answer_source_lines(documents, answer_text: str, *, max_sources: int = 4) -> str:
    source_block = format_answer_sources(documents, answer_text, max_sources=max_sources)
    if source_block.startswith("Source:"):
        return source_block.split(":", 1)[1].strip()
    return source_block.strip()


def structured_sources_for_answer(documents, answer_text: str, *, max_sources: int = 4) -> list[dict[str, object]]:
    top_source = top_source_for_answer(documents, answer_text)
    if not top_source or top_source.get("page") is None:
        return []
    return [
        {
            "document_name": str(top_source.get("document_name") or "").strip(),
            "page": top_source.get("page"),
        }
    ]


def format_final_response_payload(rendered_answer: str, docs) -> dict[str, object]:
    direct_answer = normalized_response_answer(rendered_answer or RETRIEVAL_EMPTY_MESSAGE)
    if direct_answer == NOT_FOUND_IN_DOCUMENT_MESSAGE:
        return empty_answer_payload(direct_answer)

    top_source = top_source_for_answer(docs, direct_answer)
    if not top_source or top_source.get("page") is None:
        return empty_answer_payload(NOT_FOUND_IN_DOCUMENT_MESSAGE)

    return {
        "answer": direct_answer,
        "source": {
            "document_name": str(top_source.get("document_name") or "").strip(),
            "page": top_source.get("page"),
        },
    }


def build_frontend_answer_payload(rendered_answer: str, docs) -> dict[str, object]:
    return format_final_response_payload(rendered_answer, docs)


def _answer_sentences_supported(answer_text: str, question: str, context: str) -> bool:
    sentences = [
        " ".join(sentence.split()).strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", str(answer_text or ""))
        if " ".join(sentence.split()).strip()
        and not _LIST_MARKER_ONLY_RE.fullmatch(" ".join(sentence.split()).strip())
    ]
    if not sentences:
        return False
    return all(answer_supported_by_context(sentence, question, context) for sentence in sentences)


def _contains_inference_language(answer_text: str) -> bool:
    normalized_answer = " ".join(str(answer_text or "").split()).strip().lower()
    return any(marker in normalized_answer for marker in _INFERENCE_MARKERS)


def finalize_question_body(
    raw_answer_text: str,
    docs,
    question: str,
    compressed_context: str,
    *,
    index: int,
    total_questions: int,
    source_lines: list[str] | None = None,
    timed_out: bool = False,
    llm_error: Exception | None = None,
) -> tuple[str, str, str]:
    normalized_answer = str(raw_answer_text or "").strip()
    relevant_context_available = _documents_have_relevant_context(question, compressed_context, docs)
    llm_answer_supported = bool(
        normalized_answer
        and not is_not_found_answer(normalized_answer)
        and not _contains_inference_language(normalized_answer)
        and answer_supported_by_context(normalized_answer, question, compressed_context)
        and _answer_sentences_supported(normalized_answer, question, compressed_context)
    )

    if normalized_answer and is_not_found_answer(normalized_answer) and not relevant_context_available:
        final_answer_text = "Not found in document."
        answer_reason = "llm-not-found"
        final_answer_source = "llm_not_found"
    elif llm_answer_supported:
        final_answer_text = normalized_answer
        answer_reason = "grounded-answer"
        final_answer_source = "llm_supported"
    else:
        allow_chunk_fallback = bool(relevant_context_available or not normalized_answer)
        fallback_answer_text, fallback_source = grounded_answer_from_context(
            question,
            compressed_context,
            docs,
            allow_chunk_fallback=allow_chunk_fallback,
        )

        if query_needs_numeric_answer(question) and fallback_source == "numeric_consensus":
            final_answer_text = fallback_answer_text
            answer_reason = "numeric-consensus-grounded"
            final_answer_source = fallback_source
        elif fallback_source == "extractive_context":
            final_answer_text = fallback_answer_text
            answer_reason = "extractive-context-grounded"
            final_answer_source = fallback_source
        elif fallback_source == "chunk_fallback" and allow_chunk_fallback and fallback_answer_text:
            final_answer_text = fallback_answer_text
            answer_reason = "context-grounded-fallback" if not is_not_found_answer(normalized_answer) else "llm-not-found-recovered"
            final_answer_source = fallback_source
        elif normalized_answer and is_not_found_answer(normalized_answer):
            final_answer_text = "Not found in document."
            answer_reason = "llm-not-found"
            final_answer_source = "llm_not_found"
        elif llm_error and not normalized_answer:
            final_answer_text = RETRIEVAL_EMPTY_MESSAGE if not docs else strip_answer_prefix(fallback_answer_from_context(docs))
            answer_reason = "llm-error-context-fallback"
            final_answer_source = "chunk_fallback" if docs else "no_context"
        elif normalized_answer:
            if relevant_context_available and fallback_answer_text:
                final_answer_text = fallback_answer_text
                answer_reason = "ungrounded-llm-recovered"
                final_answer_source = fallback_source or "chunk_fallback"
            else:
                final_answer_text = RETRIEVAL_EMPTY_MESSAGE
                answer_reason = "ungrounded-llm-suppressed"
                final_answer_source = "grounded_empty"
        else:
            final_answer_text = RETRIEVAL_EMPTY_MESSAGE if not docs else strip_answer_prefix(fallback_answer_from_context(docs))
            answer_reason = "context-grounded-fallback"
            final_answer_source = "chunk_fallback" if docs else "no_context"

    if timed_out:
        answer_reason = f"{answer_reason}-partial-timeout"

    final_answer_text = normalized_response_answer(final_answer_text or RETRIEVAL_EMPTY_MESSAGE)
    resolved_source_lines = []
    if final_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE:
        top_source = top_source_for_answer(docs, final_answer_text, fallback_lines=source_lines)
        if top_source and top_source.get("page") is not None:
            resolved_source_lines = [str(top_source.get("line") or "").strip()]
        else:
            final_answer_text = NOT_FOUND_IN_DOCUMENT_MESSAGE

    return (
        format_answer_section(
            question=question,
            answer_text=final_answer_text,
            source_lines=resolved_source_lines,
            index=index,
            total_questions=total_questions,
        ),
        answer_reason,
        final_answer_source,
    )
