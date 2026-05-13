import re

from backend.core import RETRIEVAL_EMPTY_MESSAGE
from backend.rag import config as rag_config
from backend.rag.answer_formatter import (
    build_summary_points,
    concise_answer_text,
    extract_consistent_numeric_answer,
    extractive_answer_from_context,
    format_answer_section,
    query_needs_numeric_answer,
)
from backend.rag.context_utils import (
    question_requests_security_principles,
    security_principle_term_presence,
    security_principles_canonical_answer,
)
from backend.rag.normalization import canonical_term, term_tokens
from .common import NO_RELEVANT_INFORMATION_MESSAGE, SMALL_TALK_REDIRECT_MESSAGE

NOT_FOUND_IN_DOCUMENT_MESSAGE = rag_config.RETRIEVAL_EMPTY_MESSAGE
_SUPPORT_STOP_TERMS = {
    canonical_term(term)
    for term in {
        "about",
        "after",
        "because",
        "being",
        "between",
        "document",
        "documents",
        "policy",
        "source",
        "their",
        "there",
        "these",
        "this",
        "what",
        "when",
        "where",
        "which",
        "with",
        "would",
    }
}


def fallback_response_messages() -> set[str]:
    return {
        RETRIEVAL_EMPTY_MESSAGE.lower(),
        NO_RELEVANT_INFORMATION_MESSAGE.lower(),
        SMALL_TALK_REDIRECT_MESSAGE.lower(),
        "answer not found in provided context",
        "answer not found in provided context.",
        "not specified in the provided policy context",
        "not specified in the provided policy context.",
        "answer not found in available documents.",
        "answer not found in indexed documents.",
        "not found",
        "not found.",
        "not found in documents",
        "not found in documents.",
        "not found in available documents.",
        "not found in indexed documents.",
        "no relevant information found in documents.",
        "no relevant information found in your documents.",
    }


def is_fallback_response_text(answer_text: str) -> bool:
    normalized_answer = " ".join((answer_text or "").split()).strip().lower()
    return normalized_answer in fallback_response_messages()


def empty_answer_payload(answer_text: str) -> dict[str, object]:
    normalized_answer = " ".join((answer_text or "").split()).strip() or NO_RELEVANT_INFORMATION_MESSAGE
    return {"answer": normalized_response_answer(normalized_answer), "source": None}


def strip_answer_prefix(answer_text: str) -> str:
    normalized = str(answer_text or "").strip()
    return re.sub(r"^(?:final\s+answer|answer)(?:\s+\d+)?:\s*", "", normalized, flags=re.IGNORECASE).strip()


def extract_answer_text(rendered_answer: str) -> str:
    normalized_text = str(rendered_answer or "").strip()
    if not normalized_text:
        return ""

    final_answer_match = re.search(
        r"(?:^|\n)\s*FINAL ANSWER:\s*(.*?)(?:\n\s*(?:Source|Summary|Question(?:\s+\d+)?|Step\s+\d+|Answer(?:\s+\d+)?)\s*:|\Z)",
        normalized_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if final_answer_match:
        return " ".join(final_answer_match.group(1).split()).strip()

    answer_match = re.search(
        r"^Answer(?:\s+\d+)?:\s*(.*?)(?:\n\s*Source:\s*|\n\s*Summary:\s*|\n\s*Question(?:\s+\d+)?:\s*|\Z)",
        normalized_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if answer_match:
        return " ".join(answer_match.group(1).split()).strip()
    return strip_answer_prefix(normalized_text)


def context_has_meaningful_text(context_text: str) -> bool:
    normalized_context = str(context_text or "").strip()
    if not normalized_context:
        return False

    without_headers = re.sub(r"\[[^\]]+\]", " ", normalized_context)
    without_labels = re.sub(r"Document ID:\s*\S+", " ", without_headers, flags=re.IGNORECASE)
    substantive_terms = [
        token
        for token in re.findall(r"[a-z0-9]+", without_labels.lower())
        if token not in {"page", "pages", "document", "id", "source", "content", "unknown"}
    ]
    return len(substantive_terms) >= 3


def normalize_context_text(text: str, *, limit: int = 900) -> str:
    normalized = " ".join((text or "").split()).strip()
    return normalized[:limit].rstrip()


def _complete_context_text(text: str, *, limit: int = 1800) -> str:
    normalized = " ".join(str(text or "").split()).strip()
    if len(normalized) <= limit:
        return normalized

    selected_sentences = []
    used_chars = 0
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", normalized):
        clean_sentence = " ".join(sentence.split()).strip()
        if not clean_sentence:
            continue
        next_length = used_chars + len(clean_sentence) + (1 if selected_sentences else 0)
        if selected_sentences and next_length > limit:
            break
        if not selected_sentences and len(clean_sentence) > limit:
            return clean_sentence
        selected_sentences.append(clean_sentence)
        used_chars = next_length

    return " ".join(selected_sentences).strip()


def context_document_key(document) -> str:
    document_id = str(document.metadata.get("document_id") or "").strip()
    if document_id:
        return document_id
    source_name = (
        document.metadata.get("document_name")
        or document.metadata.get("source_name")
        or document.metadata.get("title")
        or document.metadata.get("document_filename")
        or document.metadata.get("filename")
        or document.metadata.get("source")
        or "unknown-source"
    )
    return str(source_name).strip()


def group_context_documents(documents, *, max_documents: int = 1, max_chunks_per_document: int = 5):
    grouped_documents = []
    grouped_map = {}

    for document in documents or []:
        group_key = context_document_key(document)
        group = grouped_map.get(group_key)
        if group is None:
            if len(grouped_documents) >= max_documents:
                continue
            group = {
                "document_id": str(document.metadata.get("document_id") or "").strip(),
                "source_name": (
                    document.metadata.get("document_name")
                    or document.metadata.get("source_name")
                    or document.metadata.get("title")
                    or document.metadata.get("document_filename")
                    or document.metadata.get("filename")
                    or document.metadata.get("source")
                    or "Unknown source"
                ),
                "section_title": str(document.metadata.get("section_title") or document.metadata.get("section") or document.metadata.get("heading") or "").strip(),
                "pages": [],
                "chunks": [],
                "_seen_chunks": set(),
            }
            grouped_map[group_key] = group
            grouped_documents.append(group)

        page = document.metadata.get("page")
        if isinstance(page, int):
            page_number = page + 1
            if page_number not in group["pages"]:
                group["pages"].append(page_number)

        normalized_chunk = normalize_context_text(document.page_content or "")
        if not normalized_chunk or normalized_chunk in group["_seen_chunks"] or len(group["chunks"]) >= max_chunks_per_document:
            continue
        group["_seen_chunks"].add(normalized_chunk)
        group["chunks"].append(normalized_chunk)

    for group in grouped_documents:
        group["pages"].sort()
        group.pop("_seen_chunks", None)

    return grouped_documents


def format_context_for_llm(documents) -> str:
    def _context_score(document) -> float:
        metadata = getattr(document, "metadata", {}) or {}
        for score_key in ("final_score", "score"):
            score_value = metadata.get(score_key)
            if score_value is None:
                continue
            try:
                return float(score_value)
            except (TypeError, ValueError):
                continue
        return 0.0

    context_sections = []
    seen_chunks = set()
    scored_documents = sorted(
        list(documents or []),
        key=_context_score,
        reverse=True,
    )
    for document in scored_documents[: rag_config.TOP_K_RESULTS]:
        metadata = getattr(document, "metadata", {}) or {}
        document_id = str(metadata.get("document_id") or "").strip()
        source_name = str(
            metadata.get("document_name")
            or metadata.get("source_name")
            or metadata.get("title")
            or metadata.get("document_filename")
            or metadata.get("filename")
            or metadata.get("source")
            or "Unknown source"
        ).strip()
        page = metadata.get("page")
        page_label = str(page + 1) if isinstance(page, int) else "unknown"
        chunk_id = str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip()
        content = _complete_context_text(getattr(document, "page_content", "") or "")
        chunk_key = (source_name, page_label, content[:160])
        if not content or chunk_key in seen_chunks:
            continue
        seen_chunks.add(chunk_key)
        header_lines = [
            f"[Source {len(context_sections) + 1}: {source_name} - Page {page_label}]",
            f"Document ID: {document_id}",
        ]
        if chunk_id:
            header_lines.append(f"Chunk ID: {chunk_id}")
        header_lines.extend(["Content:", content])
        context_sections.append("\n".join(header_lines))
    return "\n\n".join(section for section in context_sections if section.strip())


def selected_context_payload(documents):
    return [
        {
            "document_id": group["document_id"],
            "source_name": group["source_name"],
            "pages": group["pages"],
            "chunk_count": len(group["chunks"]),
        }
        for group in group_context_documents(documents, max_documents=4, max_chunks_per_document=4)
    ]


def is_not_found_answer(answer_text: str) -> bool:
    normalized_answer = " ".join((answer_text or "").split()).strip().lower()
    exact_markers = {
        "",
        *(fallback_response_messages()),
        "answer not found in provided context",
        "answer not found in provided context.",
        "not specified in the provided policy context",
        "not specified in the provided policy context.",
        "not found in document",
        "not found in document.",
        "not found in context",
        "not found in context.",
        "answer not found in available documents",
        "answer not found in indexed documents",
        "no available knowledge found.",
        "no available knowledge found for this query.",
        "no indexed knowledge found.",
        "no indexed knowledge found for this query.",
    }
    if normalized_answer in exact_markers:
        return True

    contained_markers = {
        "not specified in the provided policy context",
        "answer not found in provided context",
        "not found in document",
        "not found in documents",
        "not found in context",
        "answer not found in available documents",
        "answer not found in indexed documents",
    }
    return any(marker in normalized_answer for marker in contained_markers)


def normalized_response_answer(answer_text: str) -> str:
    extracted_answer = extract_answer_text(answer_text)
    cleaned_answer = concise_answer_text(extracted_answer or answer_text or "")
    if not cleaned_answer or is_fallback_response_text(cleaned_answer):
        return NOT_FOUND_IN_DOCUMENT_MESSAGE
    # Only treat as "not found" if the ENTIRE answer is a short fallback message,
    # not if a longer valid answer happens to contain "not found" as a substring.
    normalized_check = " ".join(cleaned_answer.split()).strip()
    if len(normalized_check) < 80 and is_not_found_answer(cleaned_answer):
        return NOT_FOUND_IN_DOCUMENT_MESSAGE
    return cleaned_answer


def fallback_answer_from_context(documents) -> str:
    grouped_documents = group_context_documents(documents, max_documents=2, max_chunks_per_document=2)
    context_summaries = []
    for group in grouped_documents:
        if not group["chunks"]:
            continue
        page_label = ", ".join(str(page) for page in group["pages"]) or "unknown"
        section_title = group.get("section_title") or ""
        section_label = f"{section_title}, " if section_title else ""
        context_summaries.append(f"{group['source_name']} ({section_label}pages {page_label}): {group['chunks'][0]}")

    if not context_summaries:
        return (
            "Answer:\n\n"
            "Relevant indexed documents were retrieved, but the extracted context was too limited to compose a stable answer."
        )
    return "Answer:\n\n" + "\n\n".join(context_summaries)


def support_terms(text: str) -> set[str]:
    return term_tokens(text, min_length=4, stop_terms=_SUPPORT_STOP_TERMS)


def semantic_match(answer_text: str, context: str) -> float:
    normalized_answer = " ".join(str(answer_text or "").split()).strip().lower()
    normalized_context = " ".join(str(context or "").split()).strip().lower()
    if not normalized_answer or not normalized_context:
        return 0.0
    if normalized_answer in normalized_context:
        return 1.0

    answer_terms = support_terms(answer_text)
    context_terms = support_terms(context)
    if not answer_terms or not context_terms:
        return 0.0

    overlap = answer_terms & context_terms
    if not overlap:
        principle_presence = security_principle_term_presence(context)
        if all(principle_presence.values()) and len(answer_terms & set(principle_presence.keys())) >= 2:
            return 1.0
        return 0.0

    coverage = len(overlap) / max(1, len(answer_terms))
    precision = len(overlap) / max(1, min(len(answer_terms), len(context_terms)))
    return min(1.0, (0.7 * coverage) + (0.3 * precision))


def answer_supported_by_context(answer_text: str, question: str, context: str) -> bool:
    answer_terms = support_terms(answer_text)
    context_terms = support_terms(context)
    question_terms = support_terms(question)
    if not answer_terms or not context_terms:
        return False

    canonical_security_answer = security_principles_canonical_answer(question, context_text=context)
    if canonical_security_answer and support_terms(answer_text) & support_terms(canonical_security_answer):
        return True

    answer_overlap = answer_terms & context_terms
    topic_overlap = question_terms & context_terms if question_terms else set()
    if not answer_overlap:
        return semantic_match(answer_text, context) >= 0.65

    question_needs_number = bool(re.search(r"\b(how many|count|days|accrual|accrued|number)\b", (question or "").lower()))
    context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", context or ""))
    if question_needs_number and context_numbers:
        answer_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer_text or ""))
        if answer_numbers:
            return bool(answer_numbers & context_numbers)

    if question_requests_security_principles(question):
        principle_presence = security_principle_term_presence(context)
        if all(principle_presence.values()):
            return semantic_match(answer_text, canonical_security_answer or context) >= 0.66

    if question_terms and not topic_overlap:
        return bool(question_terms & answer_terms) and semantic_match(answer_text, context) >= 0.55
    return semantic_match(answer_text, context) >= 0.55
