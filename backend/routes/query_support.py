import re

from backend.core import RETRIEVAL_EMPTY_MESSAGE, format_answer_prompt
from backend.rag import config as rag_config
from backend.rag.answer_formatter import (
    build_summary_points,
    extract_consistent_numeric_answer,
    extractive_answer_from_context,
    format_answer_section,
    query_needs_numeric_answer,
)
from .common import NO_RELEVANT_INFORMATION_MESSAGE, SMALL_TALK_REDIRECT_MESSAGE


def fallback_response_messages() -> set[str]:
    return {
        RETRIEVAL_EMPTY_MESSAGE.lower(),
        NO_RELEVANT_INFORMATION_MESSAGE.lower(),
        SMALL_TALK_REDIRECT_MESSAGE.lower(),
        "answer not found in available documents.",
        "answer not found in indexed documents.",
        "not found",
        "not found.",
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
    return {"answer": normalized_answer, "summary": [normalized_answer], "sources": [], "found": False}


def strip_answer_prefix(answer_text: str) -> str:
    normalized = str(answer_text or "").strip()
    if normalized.lower().startswith("answer:"):
        return normalized.split(":", 1)[1].strip()
    return normalized


def extract_answer_text(rendered_answer: str) -> str:
    normalized_text = str(rendered_answer or "").strip()
    if not normalized_text:
        return ""

    answer_match = re.search(r"^Answer(?:\s+\d+)?:\s*(.*?)\n\s*Summary:", normalized_text, flags=re.IGNORECASE | re.DOTALL)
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


def context_document_key(document) -> str:
    document_id = str(document.metadata.get("document_id") or "").strip()
    if document_id:
        return document_id
    source_name = document.metadata.get("source_name") or document.metadata.get("source") or "unknown-source"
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
                "source_name": document.metadata.get("source_name") or document.metadata.get("source") or "Unknown source",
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
    context_sections = []
    for group in group_context_documents(documents, max_documents=4, max_chunks_per_document=4):
        pages = ", ".join(str(page) for page in group["pages"]) or "unknown"
        merged_content = "\n\n".join(group["chunks"]).strip()
        if merged_content:
            context_sections.append(
                f"[{group['source_name']} - Pages {pages}]\nDocument ID: {group['document_id']}\nContent:\n{merged_content}"
            )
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
    return normalized_answer in {
        "",
        *(fallback_response_messages()),
        "answer not found in available documents",
        "answer not found in indexed documents",
        "no available knowledge found.",
        "no available knowledge found for this query.",
        "no indexed knowledge found.",
        "no indexed knowledge found for this query.",
    }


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
    common_terms = {"about", "after", "because", "being", "between", "document", "documents", "policy", "source", "their", "there", "these", "this", "what", "when", "where", "which", "with", "would"}
    return {term for term in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(term) > 3 and term not in common_terms}


def answer_supported_by_context(answer_text: str, question: str, context: str) -> bool:
    answer_terms = support_terms(answer_text)
    context_terms = support_terms(context)
    question_terms = support_terms(question)
    if not answer_terms or not context_terms:
        return False

    answer_overlap = answer_terms & context_terms
    topic_overlap = question_terms & context_terms if question_terms else set()
    required_answer_overlap = min(3, max(1, len(answer_terms) // 5))
    if not (len(answer_overlap) >= required_answer_overlap and (not question_terms or bool(topic_overlap))):
        return False

    question_needs_number = bool(re.search(r"\b(how many|count|days|accrual|accrued|number)\b", (question or "").lower()))
    context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", context or ""))
    if question_needs_number and context_numbers:
        answer_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer_text or ""))
        if not answer_numbers or not (answer_numbers & context_numbers):
            return False
    return True
