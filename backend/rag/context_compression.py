import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document as LangChainDocument

from . import config
from .diversity import text_similarity
from .logging_utils import log_pipeline_trace
from .normalization import cached_normalize_text
from .query_processing import build_query_profile, phrase_match_size
from .scoring import detailed_keyword_score, keyword_overlap_score, normalized_source_name

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def estimate_tokens(text: str) -> int:
    normalized_text = " ".join(str(text or "").split()).strip()
    if not normalized_text:
        return 0

    word_count = len(normalized_text.split())
    return max(word_count, math.ceil(len(normalized_text) / 4))


def _sentence_preview(text: str, *, limit: int = 300) -> str:
    normalized_text = " ".join(str(text or "").split()).strip()
    if len(normalized_text) <= limit:
        return normalized_text
    return normalized_text[:limit].rstrip() + "..."


def _split_sentences(text: str) -> list[str]:
    raw_sentences = [
        " ".join(sentence.split()).strip()
        for sentence in _SENTENCE_SPLIT_RE.split(str(text or ""))
    ]
    return [sentence for sentence in raw_sentences if sentence]


def _sentence_is_duplicate(sentence: str, selected_sentences) -> bool:
    normalized_sentence = " ".join(str(sentence or "").split()).strip()
    if not normalized_sentence:
        return True
    for selected_sentence in selected_sentences:
        normalized_selected_sentence = " ".join(str(selected_sentence or "").split()).strip()
        if not normalized_selected_sentence:
            continue
        if normalized_sentence == normalized_selected_sentence:
            return True
        if text_similarity(normalized_sentence, normalized_selected_sentence) >= config.CONTEXT_SENTENCE_DEDUPE_THRESHOLD:
            return True
    return False


def _merge_sentences(*sentence_groups) -> tuple[list[str], int]:
    merged_sentences = []
    removed_sentences = 0
    for sentences in sentence_groups:
        for sentence in sentences or []:
            normalized_sentence = " ".join(str(sentence or "").split()).strip()
            if not normalized_sentence:
                continue
            if _sentence_is_duplicate(normalized_sentence, merged_sentences):
                removed_sentences += 1
                continue
            merged_sentences.append(normalized_sentence)
    return merged_sentences, removed_sentences


def _sentence_document(sentence: str, document) -> LangChainDocument:
    return LangChainDocument(
        page_content=sentence,
        metadata=dict(getattr(document, "metadata", {}) or {}),
    )


def _sentence_score(profile, sentence: str, document, sentence_index: int) -> float:
    sentence_document = _sentence_document(sentence, document)
    normalized_sentence = cached_normalize_text(sentence)
    keyword_score = detailed_keyword_score(profile, sentence_document)
    overlap_score = keyword_overlap_score(profile, sentence_document) * 100.0
    phrase_score = phrase_match_size(profile.get("ranked_terms") or (), normalized_sentence, gap_limit=1) * 35.0
    numeric_bonus = 25.0 if profile.get("asks_numeric_answer") and re.search(r"\b\d+(?:\.\d+)?\b", normalized_sentence) else 0.0
    lead_bonus = max(0.0, 12.0 - (sentence_index * 1.5))
    return keyword_score + overlap_score + phrase_score + numeric_bonus + lead_bonus


def _document_score(question: str, document) -> float:
    profile = build_query_profile(question)
    overlap_score = keyword_overlap_score(profile, document) * 100.0
    keyword_score = detailed_keyword_score(profile, document)
    title_bonus = 18.0 if any(
        term in normalized_source_name(document)
        for term in (profile.get("ranked_terms") or profile.get("query_terms") or ())
    ) else 0.0
    return keyword_score + overlap_score + title_bonus


def _page_label(document) -> str:
    page_number = (getattr(document, "metadata", {}) or {}).get("page")
    return str(page_number + 1) if isinstance(page_number, int) else "unknown"


def _source_name(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(
        metadata.get("document_name")
        or metadata.get("source_name")
        or metadata.get("source")
        or metadata.get("title")
        or metadata.get("document_filename")
        or metadata.get("filename")
        or "Unknown source"
    ).strip()


def _document_id(document) -> str:
    return str((getattr(document, "metadata", {}) or {}).get("document_id") or "").strip()


def _chunk_id(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip()


def _chunk_similarity(document) -> float:
    try:
        return float((getattr(document, "metadata", {}) or {}).get("score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


@lru_cache(maxsize=256)
def _local_pdf_page_text(file_name: str, page_index: int) -> str:
    normalized_file_name = str(file_name or "").strip()
    if not normalized_file_name:
        return ""

    candidate_paths = [
        Path("policies") / normalized_file_name,
        Path("backend") / "temp" / normalized_file_name,
    ]
    source_path = next((path for path in candidate_paths if path.exists() and path.is_file()), None)
    if source_path is None:
        return ""

    try:
        try:
            from pypdf import PdfReader
        except Exception:
            from PyPDF2 import PdfReader

        reader = PdfReader(str(source_path))
        if page_index < 0 or page_index >= len(reader.pages):
            return ""
        return " ".join(str(reader.pages[page_index].extract_text() or "").split()).strip()
    except Exception:
        return ""


def _candidate_source_files(document) -> list[str]:
    metadata = getattr(document, "metadata", {}) or {}
    candidates = []
    for key in ("source_name", "source", "filename", "document_filename", "title"):
        value = str(metadata.get(key) or "").strip()
        if value and value not in candidates:
            candidates.append(value)
    return candidates


def _expanded_context_text(question: str, document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    page_index = metadata.get("page")
    if not isinstance(page_index, int):
        return " ".join(str(getattr(document, "page_content", "") or "").split()).strip()

    normalized_question = cached_normalize_text(question)
    include_previous_page = bool(
        page_index > 0
        and re.search(r"\b(type|types|classification|available|entitlement|eligible|eligibility|calculated|joining|mid)\b", normalized_question)
    )
    candidate_page_indexes = ([page_index - 1] if include_previous_page else []) + [page_index]

    for file_name in _candidate_source_files(document):
        page_texts = [
            _local_pdf_page_text(file_name, candidate_page_index)
            for candidate_page_index in candidate_page_indexes
        ]
        page_texts = [page_text for page_text in page_texts if page_text]
        if page_texts:
            return "\n\n".join(page_texts)

    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip()


def _fit_complete_sentences(text: str, remaining_tokens: int) -> str:
    normalized_text = " ".join(str(text or "").split()).strip()
    if not normalized_text:
        return ""
    if estimate_tokens(normalized_text) <= remaining_tokens:
        return normalized_text

    selected_sentences = []
    used_tokens = 0
    for sentence in _split_sentences(normalized_text):
        sentence_tokens = estimate_tokens(sentence)
        if selected_sentences and used_tokens + sentence_tokens > remaining_tokens:
            break
        if not selected_sentences and sentence_tokens > remaining_tokens:
            return sentence
        selected_sentences.append(sentence)
        used_tokens += sentence_tokens

    return " ".join(selected_sentences).strip()


def _group_documents_for_context(question: str, documents) -> tuple[list[dict[str, object]], int]:
    grouped_sections = []
    grouped_map = {}
    removed_sentences = 0

    for document in documents or []:
        expanded_text = _expanded_context_text(question, document)
        if not expanded_text:
            continue

        metadata = getattr(document, "metadata", {}) or {}
        group_key = (
            _document_id(document),
            metadata.get("page"),
            _source_name(document),
        )
        group = grouped_map.get(group_key)
        if group is None:
            group = {
                "document": document,
                "score": _document_score(question, document) + _chunk_similarity(document),
                "sentences": [],
                "chunk_ids": [],
            }
            grouped_map[group_key] = group
            grouped_sections.append(group)

        group["score"] = max(float(group["score"]), _document_score(question, document) + _chunk_similarity(document))
        chunk_id = _chunk_id(document)
        if chunk_id and chunk_id not in group["chunk_ids"]:
            group["chunk_ids"].append(chunk_id)
        merged_sentences, removed_count = _merge_sentences(group["sentences"], _split_sentences(expanded_text))
        group["sentences"] = merged_sentences
        removed_sentences += removed_count

    grouped_sections.sort(
        key=lambda item: (
            -float(item.get("score", 0.0) or 0.0),
            _document_id(item["document"]),
            _chunk_id(item["document"]),
        ),
    )
    return grouped_sections, removed_sentences


def _format_context_section(document, text: str, *, chunk_ids=None) -> str:
    metadata_lines = [
        f"[{_source_name(document)} - Page {_page_label(document)}]",
        f"Document ID: {_document_id(document)}",
    ]
    resolved_chunk_ids = [str(chunk_id or "").strip() for chunk_id in (chunk_ids or ()) if str(chunk_id or "").strip()]
    chunk_id = _chunk_id(document)
    if not resolved_chunk_ids and chunk_id:
        resolved_chunk_ids.append(chunk_id)
    if resolved_chunk_ids:
        metadata_lines.append(f"Chunk ID: {', '.join(sorted(dict.fromkeys(resolved_chunk_ids)))}")
    metadata_lines.extend(["Content:", text.strip()])
    return "\n".join(line for line in metadata_lines if str(line or "").strip())


def compress_context_for_question(
    question: str,
    documents,
    *,
    max_tokens: int | None = None,
) -> dict[str, object]:
    token_budget = max_tokens or config.CONTEXT_MAX_PROMPT_TOKENS
    ranked_documents = sorted(
        list(documents or []),
        key=lambda document: (
            -_document_score(question, document),
            -_chunk_similarity(document),
            _document_id(document),
            _chunk_id(document),
        ),
    )
    grouped_sections, merged_sentence_duplicates = _group_documents_for_context(question, ranked_documents)
    selected_sections = []
    selected_chunk_keys = set()
    global_sentences = []
    used_tokens = 0

    for section in grouped_sections:
        document = section["document"]
        merged_sentences, removed_sentence_count = _merge_sentences(global_sentences, section.get("sentences") or [])
        section_sentences = merged_sentences[len(global_sentences):]
        merged_sentence_duplicates += removed_sentence_count
        if not section_sentences:
            continue
        global_sentences.extend(section_sentences)

        normalized_chunk = " ".join(section_sentences).strip()
        if not normalized_chunk:
            continue

        chunk_key = (_source_name(document), _page_label(document), normalized_chunk[:160])
        if chunk_key in selected_chunk_keys:
            continue

        header_tokens = estimate_tokens(
            f"[{_source_name(document)} - Page {_page_label(document)}] "
            f"Document ID: {_document_id(document)} Chunk ID: {', '.join(section.get('chunk_ids') or [_chunk_id(document)])} Content:"
        )
        remaining_tokens = token_budget - used_tokens - header_tokens
        if remaining_tokens <= 0:
            break

        context_text = _fit_complete_sentences(normalized_chunk, remaining_tokens)
        if not context_text:
            continue

        formatted_section = _format_context_section(document, context_text, chunk_ids=section.get("chunk_ids"))
        section_tokens = estimate_tokens(formatted_section)
        if selected_sections and used_tokens + section_tokens > token_budget:
            continue

        selected_sections.append(formatted_section)
        selected_chunk_keys.add(chunk_key)
        used_tokens += section_tokens

        if used_tokens >= token_budget:
            break

    if not selected_sections and grouped_sections:
        first_section = grouped_sections[0]
        first_document = first_section["document"]
        fallback_text = _fit_complete_sentences(
            " ".join(first_section.get("sentences") or []),
            max(64, token_budget),
        )
        if fallback_text:
            selected_sections.append(
                _format_context_section(first_document, fallback_text, chunk_ids=first_section.get("chunk_ids"))
            )
    elif not selected_sections and ranked_documents:
        first_document = ranked_documents[0]
        fallback_text = _fit_complete_sentences(
            str(getattr(first_document, "page_content", "") or ""),
            max(64, token_budget),
        )
        if fallback_text:
            selected_sections.append(_format_context_section(first_document, fallback_text))

    compressed_context = "\n\n".join(section for section in selected_sections if section.strip()).strip()
    log_pipeline_trace(
        stage="context_build",
        input_count=len(list(documents or [])),
        output_count=len(selected_sections),
        merged_sections=len(grouped_sections),
        removed_duplicate_sentences=merged_sentence_duplicates,
    )
    return {
        "context": compressed_context,
        "preview": _sentence_preview(compressed_context, limit=config.CONTEXT_PREVIEW_CHARS),
        "estimated_tokens": estimate_tokens(compressed_context),
    }
