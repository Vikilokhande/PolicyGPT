from backend.core import RETRIEVAL_EMPTY_MESSAGE
from backend.rag.answer_formatter import (
    build_summary_points,
    extract_consistent_numeric_answer,
    extractive_answer_from_context,
    format_answer_section,
    query_needs_numeric_answer,
)

from .query_support import (
    answer_supported_by_context,
    context_has_meaningful_text,
    empty_answer_payload,
    fallback_answer_from_context,
    format_context_for_llm,
    group_context_documents,
    is_fallback_response_text,
    is_not_found_answer,
    normalize_context_text,
    strip_answer_prefix,
    support_terms,
)


def grounded_answer_from_context(question: str, context: str, documents) -> tuple[str, str]:
    grounded_context = context or format_context_for_llm(documents)
    numeric_answer = extract_consistent_numeric_answer(question, grounded_context)
    if numeric_answer:
        return numeric_answer, "numeric_consensus"

    extractive_answer = extractive_answer_from_context(question, grounded_context)
    if extractive_answer and answer_supported_by_context(extractive_answer, question, grounded_context):
        return extractive_answer, "extractive_context"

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


def format_answer_sources(documents, answer_text: str, *, max_sources: int = 4) -> str:
    lines = []
    for group in source_groups_for_answer(documents, answer_text, max_sources=max_sources):
        page_label = ", ".join(str(page) for page in group["pages"]) or "unknown"
        lines.append(f"{group['source_name']} - Page {page_label}")
    if not lines:
        return ""
    return "Sources:\n\n" + "\n".join(lines)


def format_answer_source_lines(documents, answer_text: str, *, max_sources: int = 4) -> str:
    source_block = format_answer_sources(documents, answer_text, max_sources=max_sources)
    if source_block.startswith("Sources:"):
        return source_block.split(":", 1)[1].strip()
    return source_block.strip()


def structured_sources_for_answer(documents, answer_text: str, *, max_sources: int = 4) -> list[dict[str, object]]:
    structured_sources = []
    seen_sources = set()
    for group in source_groups_for_answer(documents, answer_text, max_sources=max_sources):
        for page in group.get("pages") or [None]:
            source_entry = {"document_name": str(group.get("source_name") or "").strip(), "page": int(page) if isinstance(page, int) else None}
            source_key = (source_entry["document_name"], source_entry["page"])
            if not source_entry["document_name"] or source_key in seen_sources:
                continue
            seen_sources.add(source_key)
            structured_sources.append(source_entry)
    return structured_sources


def build_frontend_answer_payload(rendered_answer: str, docs) -> dict[str, object]:
    from .query_support import extract_answer_text

    direct_answer = extract_answer_text(rendered_answer) or RETRIEVAL_EMPTY_MESSAGE
    if is_fallback_response_text(direct_answer):
        return empty_answer_payload(direct_answer)
    found = bool(docs) and not is_fallback_response_text(direct_answer)
    return {
        "answer": direct_answer,
        "summary": build_summary_points(direct_answer),
        "sources": structured_sources_for_answer(docs, direct_answer),
        "found": found,
    }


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
    normalized_answer = " ".join((raw_answer_text or "").split()).strip()
    fallback_answer_text, fallback_source = grounded_answer_from_context(question, compressed_context, docs)
    llm_answer_supported = bool(
        normalized_answer
        and not is_not_found_answer(normalized_answer)
        and answer_supported_by_context(normalized_answer, question, compressed_context)
    )

    if query_needs_numeric_answer(question) and fallback_source == "numeric_consensus":
        final_answer_text = fallback_answer_text
        answer_reason = "numeric-consensus-grounded"
        final_answer_source = fallback_source
    elif fallback_source == "extractive_context":
        final_answer_text = fallback_answer_text
        answer_reason = "extractive-context-grounded"
        final_answer_source = fallback_source
    elif llm_answer_supported:
        final_answer_text = normalized_answer
        answer_reason = "grounded-answer"
        final_answer_source = "llm_supported"
    elif fallback_answer_text:
        final_answer_text = fallback_answer_text
        answer_reason = "context-grounded-fallback"
        final_answer_source = fallback_source
    elif llm_error and not normalized_answer:
        final_answer_text = RETRIEVAL_EMPTY_MESSAGE if not docs else strip_answer_prefix(fallback_answer_from_context(docs))
        answer_reason = "llm-error-context-fallback"
        final_answer_source = "chunk_fallback" if docs else "no_context"
    else:
        final_answer_text = RETRIEVAL_EMPTY_MESSAGE if not docs else strip_answer_prefix(fallback_answer_from_context(docs))
        answer_reason = "context-grounded-fallback"
        final_answer_source = "chunk_fallback" if docs else "no_context"

    if timed_out:
        answer_reason = f"{answer_reason}-partial-timeout"

    resolved_source_lines = list(source_lines or format_answer_source_lines(docs, final_answer_text).splitlines())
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
