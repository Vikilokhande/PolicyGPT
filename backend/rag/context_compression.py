import math
import re
from collections import defaultdict

from langchain_core.documents import Document as LangChainDocument

from . import config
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


def compress_context_for_question(
    question: str,
    documents,
    *,
    max_tokens: int | None = None,
) -> dict[str, object]:
    token_budget = max_tokens or config.CONTEXT_MAX_PROMPT_TOKENS
    profile = build_query_profile(question)
    ranked_sentences = []
    ranked_documents = sorted(
        list(documents or []),
        key=lambda document: (-_document_score(question, document), len(document.page_content or "")),
    )
    if ranked_documents:
        max_documents = min(len(ranked_documents), max(3, config.MAX_CONTEXT_CHUNKS))
        selected_documents = ranked_documents[:max_documents]
    else:
        selected_documents = list(documents or [])

    for document_index, document in enumerate(selected_documents):
        source_name = (
            (document.metadata or {}).get("source_name")
            or (document.metadata or {}).get("source")
            or "Unknown source"
        )
        page_number = (document.metadata or {}).get("page")
        page_label = str(page_number + 1) if isinstance(page_number, int) else "unknown"
        sentences = _split_sentences(document.page_content or "")
        if not sentences:
            sentences = [" ".join(str(document.page_content or "").split()).strip()]

        sentence_entries = []
        for sentence_index, sentence in enumerate(sentences):
            normalized_sentence = cached_normalize_text(sentence)
            if not normalized_sentence:
                continue

            score = _sentence_score(profile, sentence, document, sentence_index)
            contains_keyword = any(
                term in normalized_sentence
                for term in (profile.get("ranked_terms") or profile.get("query_terms") or ())
            )
            if not contains_keyword and score <= 0:
                continue

            sentence_entries.append(
                {
                    "document_index": document_index,
                    "sentence_index": sentence_index,
                    "score": score + (6.0 if contains_keyword else 0.0),
                    "source_name": str(source_name).strip(),
                    "page_label": page_label,
                    "sentence": sentence.strip(),
                }
            )

        if sentence_entries:
            best_sentence = max(sentence_entries, key=lambda item: (item["score"], -item["sentence_index"]))
            ranked_sentences.append(best_sentence | {"required": True})

        ranked_sentences.extend(
            entry | {"required": False}
            for entry in sentence_entries
        )

    ranked_sentences.sort(
        key=lambda item: (
            not item["required"],
            -item["score"],
            item["document_index"],
            item["sentence_index"],
        )
    )

    selected_groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    selected_sentence_keys = set()
    used_tokens = 0

    for entry in ranked_sentences:
        sentence_key = (entry["document_index"], entry["sentence_index"], entry["sentence"])
        if sentence_key in selected_sentence_keys:
            continue

        heading = f"[{entry['source_name']} - Page {entry['page_label']}]"
        sentence_tokens = estimate_tokens(f"{heading}\n{entry['sentence']}")
        if used_tokens and (used_tokens + sentence_tokens) > token_budget:
            continue

        used_tokens += sentence_tokens
        selected_sentence_keys.add(sentence_key)
        selected_groups[(entry["source_name"], entry["page_label"])].append(entry)

        if used_tokens >= token_budget:
            break

    if not selected_groups and documents:
        first_document = documents[0]
        source_name = (
            (first_document.metadata or {}).get("source_name")
            or (first_document.metadata or {}).get("source")
            or "Unknown source"
        )
        page_number = (first_document.metadata or {}).get("page")
        page_label = str(page_number + 1) if isinstance(page_number, int) else "unknown"
        fallback_sentence = _sentence_preview(first_document.page_content or "", limit=600)
        selected_groups[(str(source_name).strip(), page_label)].append(
            {
                "source_name": str(source_name).strip(),
                "page_label": page_label,
                "sentence": fallback_sentence,
            }
        )

    context_sections = []
    for (source_name, page_label), entries in sorted(
        selected_groups.items(),
        key=lambda item: (item[0][0].lower(), item[0][1]),
    ):
        ordered_sentences = [
            entry["sentence"]
            for entry in sorted(entries, key=lambda item: (item.get("document_index", 0), item.get("sentence_index", 0)))
        ]
        deduped_sentences = list(dict.fromkeys(sentence for sentence in ordered_sentences if sentence))
        if not deduped_sentences:
            continue

        context_sections.append(
            f"[{source_name} - Page {page_label}]\n" + " ".join(deduped_sentences)
        )

    compressed_context = "\n\n".join(section for section in context_sections if section.strip()).strip()
    log_pipeline_trace(
        stage="context_build",
        input_count=len(list(documents or [])),
        output_count=len(context_sections),
    )
    return {
        "context": compressed_context,
        "preview": _sentence_preview(compressed_context, limit=config.CONTEXT_PREVIEW_CHARS),
        "estimated_tokens": estimate_tokens(compressed_context),
    }
