import re

from backend.core import RETRIEVAL_EMPTY_MESSAGE, document_details_with_options
from backend.rag import config as rag_config
from backend.rag.answer_formatter import (
    concise_answer_text,
    extract_consistent_numeric_answer,
    extractive_answer_from_context,
    format_answer_section,
    query_needs_numeric_answer,
)
from backend.rag.chunk_quality import question_chunk_similarity, select_semantic_cluster
from backend.rag.context_compression import compress_context_for_question
from backend.rag.context_utils import (
    extract_best_sentence,
    extract_best_grounded_answer,
    full_context_from_documents,
    is_grounded,
    is_inferred,
    select_best_chunk,
    semantic_grounding_score,
    semantic_similarity,
    security_principle_term_presence_from_documents,
    trace_log,
)
from backend.rag.logging_utils import log_event
from backend.rag.sentence_selection import (
    is_truncated_sentence,
    select_best_supporting_sentence,
    validate_answer_completeness,
    validate_extractive_candidate,
    validate_numeric_entity_overlap,
)

from .query_support import (
    NOT_FOUND_IN_DOCUMENT_MESSAGE,
    answer_supported_by_context,
    context_has_meaningful_text,
    empty_answer_payload,
    extract_answer_text,
    format_context_for_llm,
    group_context_documents,
    is_not_found_answer,
    normalized_response_answer,
    semantic_match,
    strip_answer_prefix,
    support_terms,
)

_LIST_MARKER_ONLY_RE = re.compile(r"^(?:[-*]+|\d+[.)]?)$")
_METADATA_SENTENCE_RE = re.compile(r"^(?:\[[^\]]+\]|document id:|chunk id:|content:)\s*", flags=re.IGNORECASE)
_FORCE_GENERATE_MIN_SCORE = 0.1


def _normalized_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _split_context_sentences(context: str) -> list[str]:
    sentences = []
    for raw_sentence in re.split(r"(?<=[.!?])\s+|\n+", str(context or "")):
        cleaned_sentence = _normalized_text(raw_sentence)
        if not cleaned_sentence or _LIST_MARKER_ONLY_RE.fullmatch(cleaned_sentence):
            continue
        if _METADATA_SENTENCE_RE.match(cleaned_sentence):
            continue
        sentences.append(cleaned_sentence)
    return sentences


def _answer_in_context(answer_text: str, context: str) -> bool:
    normalized_answer = _normalized_text(answer_text).lower()
    normalized_context = _normalized_text(context).lower()
    return bool(normalized_answer and normalized_answer in normalized_context)


def _answer_sentences(answer_text: str) -> list[str]:
    return [
        sentence
        for sentence in _split_context_sentences(answer_text)
        if sentence
    ]


def _exact_source_matches(documents, answer_text: str) -> list[dict[str, object]]:
    answer_sentences = _answer_sentences(answer_text)
    if not answer_sentences:
        return []

    matches = []
    normalized_answer = _normalized_text(answer_text).lower()
    for index, document in enumerate(documents or []):
        document_text = _normalized_text(str(getattr(document, "page_content", "") or ""))
        if not document_text:
            continue
        normalized_document_text = document_text.lower()
        matched_sentences = [
            sentence
            for sentence in answer_sentences
            if _normalized_text(sentence).lower() in normalized_document_text
        ]
        if not matched_sentences:
            continue
        full_answer_match = normalized_answer in normalized_document_text
        matches.append(
            {
                "document": document,
                "document_name": _document_source_name(document),
                "page": _document_source_page(document),
                "line": _format_source_line(_document_source_name(document), _document_source_page(document)),
                "matched_sentences": matched_sentences,
                "matched_sentence_count": len(matched_sentences),
                "all_sentences_matched": len(matched_sentences) == len(answer_sentences),
                "full_answer_match": full_answer_match,
                "ranking_key": (
                    int(full_answer_match),
                    len(matched_sentences),
                    *_document_source_ranking(document, answer_text, index=index),
                ),
            }
        )

    matches.sort(key=lambda item: item["ranking_key"], reverse=True)
    return matches


def _best_single_source_match(documents, answer_text: str) -> dict[str, object] | None:
    for match in _exact_source_matches(documents, answer_text):
        if match.get("all_sentences_matched"):
            return match
    return None


def _single_source_grounded_answer(documents, answer_text: str, question: str) -> bool:
    best_match = _best_single_source_match(documents, answer_text)
    if not best_match:
        return False
    document = best_match.get("document")
    document_text = str(getattr(document, "page_content", "") or "")
    return is_grounded(answer_text, document_text) and answer_supported_by_context(answer_text, question, document_text)


def _single_best_chunk_documents(question: str, documents):
    document_list = list(documents or [])
    best_chunk = select_best_chunk(question, document_list)
    if best_chunk is None:
        return []
    coherent_documents, _rejected_documents = select_semantic_cluster(
        question,
        document_list,
        limit=max(1, min(len(document_list), int(rag_config.FINAL_CONTEXT_CHUNKS))),
    )
    if coherent_documents:
        best_chunk_id = (
            (getattr(best_chunk, "metadata", {}) or {}).get("chunk_id"),
            (getattr(best_chunk, "metadata", {}) or {}).get("document_id"),
            (getattr(best_chunk, "metadata", {}) or {}).get("page"),
        )
        if any(
            (
                (getattr(document, "metadata", {}) or {}).get("chunk_id"),
                (getattr(document, "metadata", {}) or {}).get("document_id"),
                (getattr(document, "metadata", {}) or {}).get("page"),
            )
            == best_chunk_id
            for document in coherent_documents
        ):
            return coherent_documents
    return [best_chunk]


def _question_allows_short_answer(question: str) -> bool:
    normalized_question = str(question or "").strip().lower()
    if query_needs_numeric_answer(question):
        return True
    return bool(re.match(r"^(?:is|are|was|were|can|could|should|do|does|did|has|have|had|may|will|would)\b", normalized_question))


def _reject_generic_short_answer(question: str, answer_text: str) -> bool:
    normalized_answer = _normalized_text(answer_text).rstrip(".").lower()
    if not normalized_answer:
        return False
    if _question_allows_short_answer(question):
        return False
    if normalized_answer in {"yes", "no", "allowed", "not allowed", "approved", "denied"}:
        return True
    if re.fullmatch(r"\d+(?:\.\d+)?(?:\s*(?:day|days|month|months|year|years|week|weeks))?", normalized_answer):
        return True
    return len(support_terms(normalized_answer)) <= 2 and len(normalized_answer) <= 24


def select_best_sentences(question: str, context: str, top_k: int = 2) -> list[str]:
    question_terms = support_terms(question)
    if not question_terms:
        return []

    ranked_sentences = []
    sentences = _split_context_sentences(context)
    numeric_question = query_needs_numeric_answer(question)

    for index, sentence in enumerate(sentences):
        sentence_terms = support_terms(sentence)
        overlap = len(question_terms & sentence_terms)
        if overlap <= 0:
            continue

        score = overlap
        if re.search(r"\b\d+(?:\.\d+)?\b", sentence):
            score += 1
            if numeric_question:
                score += 1

        ranked_sentences.append(
            {
                "score": score,
                "overlap": overlap,
                "index": index,
                "sentence": sentence,
            }
        )

    if not ranked_sentences:
        return []

    ranked_sentences.sort(key=lambda item: (-item["score"], -item["overlap"], len(item["sentence"]), item["index"]))
    best_sentence = ranked_sentences[0]
    selected = {best_sentence["index"]: best_sentence["sentence"]}

    if top_k > 1:
        adjacent_candidates = [
            item
            for item in ranked_sentences[1:]
            if abs(item["index"] - best_sentence["index"]) == 1
            and item["overlap"] >= max(1, min(2, best_sentence["overlap"]))
        ]
        adjacent_candidates.sort(key=lambda item: (-item["score"], -item["overlap"], len(item["sentence"]), item["index"]))
        for item in adjacent_candidates[: top_k - 1]:
            selected[item["index"]] = item["sentence"]

    return [sentence for _index, sentence in sorted(selected.items())]


def _best_matching_context_sentences(question: str, context: str, *, max_sentences: int = 2) -> str:
    question_terms = support_terms(question)
    if not question_terms:
        return ""

    ranked_sentences = []
    for cleaned_sentence in _split_context_sentences(context):
        sentence_terms = support_terms(cleaned_sentence)
        overlap = len(question_terms & sentence_terms)
        if overlap <= 0:
            continue
        ranked_sentences.append((overlap, len(cleaned_sentence), cleaned_sentence))

    if not ranked_sentences:
        return ""

    ranked_sentences.sort(key=lambda item: (-item[0], item[1]))
    selected_sentences = []
    for _overlap, _length, sentence in ranked_sentences:
        if sentence not in selected_sentences:
            selected_sentences.append(sentence)
        if len(selected_sentences) >= max_sentences:
            break
    return " ".join(selected_sentences).strip()


def _grounding_validation_payload(question: str, answer_text: str, context: str, *, source: str, passed: bool, reason: str) -> dict[str, object]:
    grounding_score = float(semantic_grounding_score(answer_text, context) or 0.0) if answer_text and context else 0.0
    return {
        "question": question[:200],
        "answer": str(answer_text or "")[:300],
        "source": source,
        "passed": bool(passed),
        "reason": reason,
        "grounding_score": round(grounding_score, 4),
        "threshold": float(rag_config.GROUNDING_SEMANTIC_SIMILARITY_MIN),
    }


def _validated_extractive_fallback(question: str, contexts, documents) -> tuple[str, str]:
    for source_name, context in contexts:
        normalized_context = _normalized_text(context)
        if not normalized_context:
            continue
        extractive_sentence = normalized_response_answer(extract_best_sentence(normalized_context, question) or "")
        if (
            not extractive_sentence
            or extractive_sentence == NOT_FOUND_IN_DOCUMENT_MESSAGE
            or _reject_generic_short_answer(question, extractive_sentence)
        ):
            continue
        grounding_score = float(semantic_grounding_score(extractive_sentence, normalized_context) or 0.0)
        grounded = bool(
            is_grounded(extractive_sentence, normalized_context)
            or grounding_score >= float(rag_config.GROUNDING_SEMANTIC_SIMILARITY_MIN)
        )
        supported = bool(
            grounded
            and _single_source_grounded_answer(documents, extractive_sentence, question)
            and answer_supported_by_context(extractive_sentence, question, normalized_context)
        )
        log_event(
            "GROUNDING_VALIDATION_RESULT",
            **_grounding_validation_payload(
                question,
                extractive_sentence,
                normalized_context,
                source=f"extractive_fallback:{source_name}",
                passed=supported,
                reason="verified_sentence" if supported else "unsupported_sentence",
            ),
        )
        if not supported:
            continue
        log_event(
            "EXTRACTIVE_FALLBACK_USED",
            question=question[:200],
            answer=extractive_sentence[:200],
            source=source_name,
            grounding_score=round(grounding_score, 4),
        )
        return extractive_sentence, source_name
    return "", ""


def _validation_context(question: str, context: str, documents) -> str:
    best_chunk = select_best_chunk(question, documents)
    if best_chunk is not None:
        best_chunk_text = _normalized_text(getattr(best_chunk, "page_content", "") or "")
        if best_chunk_text:
            return best_chunk_text
    compressed_context_payload = compress_context_for_question(
        question,
        documents,
        max_tokens=rag_config.CONTEXT_MAX_PROMPT_TOKENS,
    )
    combined_context = str(compressed_context_payload.get("context") or "").strip()
    return combined_context or context or format_context_for_llm(documents)


def _semantic_topic_consistent(question: str, answer_text: str, documents, context: str) -> bool:
    normalized_answer = _normalized_text(answer_text)
    if not normalized_answer:
        return False
    if _answer_in_context(normalized_answer, context):
        return True
    if any(_answer_in_context(normalized_answer, getattr(document, "page_content", "") or "") for document in list(documents or [])):
        return True
    answer_similarity = float(semantic_similarity(question, normalized_answer) or 0.0)
    best_chunk_similarity = max(
        (question_chunk_similarity(question, document) for document in list(documents or [])),
        default=0.0,
    )
    context_similarity = max(best_chunk_similarity, float(semantic_similarity(question, context) or 0.0))
    threshold = max(float(rag_config.ANSWER_TOPIC_SIMILARITY_MIN), min(0.65, context_similarity) - 0.25)
    return answer_similarity >= threshold


def _security_context_terms(documents, context: str) -> dict[str, bool]:
    presence = security_principle_term_presence_from_documents(documents)
    return presence


def grounded_answer_from_context(question: str, context: str, documents, *, allow_chunk_fallback: bool = True) -> tuple[str, str]:
    best_docs = _single_best_chunk_documents(question, documents)
    working_documents = best_docs or list(documents or [])
    coherent_documents, _rejected_documents = select_semantic_cluster(
        question,
        working_documents,
        limit=max(1, len(working_documents)),
    )
    if coherent_documents:
        working_documents = coherent_documents
    formatted_context = context or format_context_for_llm(working_documents)
    candidate_contexts = []

    for document in working_documents:
        page_content = _normalized_text(getattr(document, "page_content", "") or "")
        if page_content and page_content not in candidate_contexts:
            candidate_contexts.append(page_content)

    merged_context = _validation_context(question, formatted_context, working_documents)
    if merged_context:
        candidate_contexts.append(merged_context)

    if formatted_context and formatted_context not in candidate_contexts:
        candidate_contexts.append(formatted_context)

    if allow_chunk_fallback and working_documents:
        chunk_context = format_context_for_llm(working_documents)
        if chunk_context and chunk_context not in candidate_contexts:
            candidate_contexts.append(chunk_context)

    for grounded_context in candidate_contexts:
        strict_grounded_answer = extract_best_grounded_answer(grounded_context, question, max_sentences=1)
        if (
            strict_grounded_answer
            and is_grounded(strict_grounded_answer, grounded_context)
            and _single_source_grounded_answer(working_documents, strict_grounded_answer, question)
        ):
            return strict_grounded_answer, "strict_extractive_context"

        numeric_answer = extract_consistent_numeric_answer(question, grounded_context)
        if numeric_answer and is_grounded(numeric_answer, grounded_context) and _single_source_grounded_answer(working_documents, numeric_answer, question):
            return numeric_answer, "numeric_consensus"

        extractive_answer = extractive_answer_from_context(question, grounded_context)
        if (
            extractive_answer
            and is_grounded(extractive_answer, grounded_context)
            and _single_source_grounded_answer(working_documents, extractive_answer, question)
            and answer_supported_by_context(extractive_answer, question, grounded_context)
        ):
            return extractive_answer, "extractive_context"

        relaxed_extractive_answer = extractive_answer or _best_matching_context_sentences(question, grounded_context)
        if (
            relaxed_extractive_answer
            and is_grounded(relaxed_extractive_answer, grounded_context)
            and _single_source_grounded_answer(working_documents, relaxed_extractive_answer, question)
            and len(support_terms(question) & support_terms(relaxed_extractive_answer)) >= 1
        ):
            return relaxed_extractive_answer, "extractive_context_relaxed"

    top_ranked_chunk = select_best_chunk(question, working_documents)
    if top_ranked_chunk is not None:
        top_chunk_text = _normalized_text(getattr(top_ranked_chunk, "page_content", "") or "")
        repaired_answer = extract_best_grounded_answer(top_chunk_text, question, max_sentences=1)
        if repaired_answer and is_grounded(repaired_answer, top_chunk_text):
            return repaired_answer, "top_reranked_chunk"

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


def _top_document_score(documents) -> float:
    best_score = 0.0
    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        candidate_scores = (
            getattr(document, "score", None),
            metadata.get("final_score"),
            metadata.get("selection_score"),
            metadata.get("score"),
            metadata.get("combined_score"),
            metadata.get("combined_relevance"),
            metadata.get("final_context_score"),
            metadata.get("vector_similarity"),
            metadata.get("rerank_score"),
            metadata.get("cross_encoder_score"),
        )
        for candidate_score in candidate_scores:
            best_score = max(best_score, _numeric_score(candidate_score))
    return best_score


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
        final_context_score = _numeric_score(
            metadata.get("final_context_score", metadata.get("combined_score", metadata.get("combined_relevance")))
        )
        keyword_score = _numeric_score(metadata.get("keyword_score"))
        document_text = getattr(document, "page_content", "") or ""
        raw_overlap = _question_context_overlap(question, document_text)
        if vector_similarity >= float(rag_config.MIN_VECTOR_SIMILARITY):
            return True
        if final_score >= float(rag_config.MIN_RELEVANT_ANSWER_SCORE):
            return True
        if final_context_score >= float(rag_config.MIN_RELEVANT_ANSWER_SCORE):
            return True
        if raw_overlap >= 2:
            return True
        if raw_overlap >= 1 and (vector_similarity >= 0.3 or final_score >= 0.35 or final_context_score >= 0.35 or keyword_score >= 0.3):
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


def _structured_source_payload(document, *, fallback_document_name: str = "", fallback_page: int | None = None) -> dict[str, object]:
    details = document_details_with_options(document, db=None, with_highlight=False)
    document_name = str(details.get("document_name") or fallback_document_name or "").strip()
    page_number = details.get("page_number")
    if page_number is None:
        page_number = fallback_page
    document_id = str(details.get("document_id") or "").strip()
    source_link = str(details.get("source_link") or "").strip()
    file_url = f"/documents/{document_id}/file" if document_id else ""
    highlighted_pdf_path = str(details.get("highlighted_pdf_path") or source_link or file_url).strip()
    return {
        "document_name": document_name,
        "page": page_number,
        "document_id": document_id,
        "source_link": source_link,
        "highlighted_pdf_path": highlighted_pdf_path,
        "file_url": file_url,
    }


def top_source_for_answer(documents, answer_text: str, *, fallback_lines=None) -> dict[str, object] | None:
    exact_match = _best_single_source_match(documents, answer_text)
    if exact_match:
        return {
            "document": exact_match.get("document"),
            "document_name": exact_match.get("document_name"),
            "page": exact_match.get("page"),
            "line": exact_match.get("line"),
        }

    ranked_sources = {}

    for index, document in enumerate(documents or []):
        document_name = _document_source_name(document)
        page = _document_source_page(document)
        if not document_name or page is None:
            continue

        source_key = (document_name, page)
        candidate = {
            "document": document,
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
    exact_matches = [
        match
        for match in _exact_source_matches(documents, answer_text)[:max_sources]
        if match.get("all_sentences_matched") and match.get("page") is not None
    ]
    if exact_matches:
        top_match = exact_matches[0]
        line = str(top_match.get("line") or "").strip()
        if line:
            return "Source:\n" + line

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
    exact_matches = [
        match
        for match in _exact_source_matches(documents, answer_text)[:max_sources]
        if match.get("all_sentences_matched") and match.get("page") is not None
    ]
    if exact_matches:
        top_match = exact_matches[0]
        return [
            _structured_source_payload(
                top_match.get("document"),
                fallback_document_name=str(top_match.get("document_name") or "").strip(),
                fallback_page=top_match.get("page"),
            )
        ]

    top_source = top_source_for_answer(documents, answer_text)
    if not top_source or top_source.get("page") is None:
        return []
    return [
        _structured_source_payload(
            top_source.get("document"),
            fallback_document_name=str(top_source.get("document_name") or "").strip(),
            fallback_page=top_source.get("page"),
        )
    ]


def format_final_response_payload(rendered_answer: str, docs) -> dict[str, object]:
    direct_answer = normalized_response_answer(rendered_answer or RETRIEVAL_EMPTY_MESSAGE)
    if direct_answer == NOT_FOUND_IN_DOCUMENT_MESSAGE:
        return empty_answer_payload(direct_answer)

    structured_sources = structured_sources_for_answer(docs, direct_answer)
    source_summary = [
        {
            "document_name": str(source.get("document_name") or "").strip(),
            "page": source.get("page"),
        }
        for source in structured_sources
        if source.get("page") is not None
    ]
    top_source = structured_sources[0] if structured_sources else top_source_for_answer(docs, direct_answer)
    return {
        "answer": direct_answer,
        "source": {
            "document_name": str(top_source.get("document_name") or "").strip(),
            "page": top_source.get("page"),
        } if top_source and top_source.get("page") is not None else None,
        "sources": source_summary,
    }


def build_frontend_answer_payload(rendered_answer: str, docs) -> dict[str, object]:
    return format_final_response_payload(rendered_answer, docs)


def best_highlight_target_for_question(question: str, documents, *, preferred_answer: str = ""):
    docs = list(documents or [])
    if not docs:
        return None, ""

    grounded_context = format_context_for_llm(docs)
    normalized_preferred_answer = normalized_response_answer(preferred_answer or "")

    # ── PRIORITY 1: Use the preferred answer (already the finalized grounded answer)
    if normalized_preferred_answer and normalized_preferred_answer != NOT_FOUND_IN_DOCUMENT_MESSAGE and _answer_in_context(normalized_preferred_answer, grounded_context):
        highlight_text = normalized_preferred_answer
    else:
        # ── PRIORITY 2: Sentence-level selection (supporting sentence only)
        # Use the same sentence selector that powers extractive-first answers.
        # This ensures PDF highlighting targets ONLY the answer sentence.
        sentence_candidates = select_best_supporting_sentence(question, docs, top_k=1)
        if sentence_candidates and _answer_in_context(sentence_candidates[0], grounded_context):
            highlight_text = sentence_candidates[0]
        else:
            ranked_answer = normalized_response_answer(" ".join(select_best_sentences(question, grounded_context, top_k=1)).strip())
            if ranked_answer and ranked_answer != NOT_FOUND_IN_DOCUMENT_MESSAGE and _answer_in_context(ranked_answer, grounded_context):
                highlight_text = ranked_answer
            else:
                fallback_answer_text, _ = grounded_answer_from_context(
                    question,
                    grounded_context,
                    docs,
                    allow_chunk_fallback=True,
                )
                fallback_answer_text = normalized_response_answer(fallback_answer_text or "")
                highlight_text = fallback_answer_text if _answer_in_context(fallback_answer_text, grounded_context) else ""

    exact_match = _best_single_source_match(docs, highlight_text)
    if exact_match:
        match_text = highlight_text if bool(exact_match.get("full_answer_match")) else " ".join(exact_match.get("matched_sentences") or []).strip()
        return exact_match.get("document"), match_text

    normalized_highlight = _normalized_text(highlight_text).lower()
    if normalized_highlight:
        ranked_matches = []
        for index, document in enumerate(docs):
            document_text = _normalized_text(str(getattr(document, "page_content", "") or "")).lower()
            if normalized_highlight not in document_text:
                continue
            ranked_matches.append((_document_source_ranking(document, highlight_text, index=index), document))
        if ranked_matches:
            ranked_matches.sort(key=lambda item: item[0], reverse=True)
            return ranked_matches[0][1], highlight_text

    return docs[0], highlight_text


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
    normalized_answer = strip_answer_prefix(extract_answer_text(raw_answer_text) or raw_answer_text)
    normalized_answer = str(normalized_answer or "").strip()
    docs = list(docs or [])
    working_docs = _single_best_chunk_documents(question, docs) or docs
    grounded_context = compressed_context or format_context_for_llm(working_docs)
    validation_context = _validation_context(question, grounded_context, working_docs)
    full_context = full_context_from_documents(working_docs, fallback_context=validation_context)
    support_context = full_context or validation_context
    top_score = _top_document_score(working_docs)
    docs_found = len(working_docs)
    force_generate = bool(docs_found) or context_has_meaningful_text(validation_context)
    decision = "FORCE_GENERATE" if force_generate else "NOT_FOUND"
    log_event(
        "ANSWER_DECISION",
        docs_found=docs_found,
        top_score=top_score,
        decision=decision,
    )
    best_sentences = select_best_sentences(question, validation_context, top_k=1)
    ranked_answer_text = normalized_response_answer(" ".join(best_sentences).strip())
    question_support_overlap = len(support_terms(normalized_answer) & support_terms(question))
    context_terms_present = _security_context_terms(working_docs, validation_context)
    partial_terms_present = any(context_terms_present.values())
    all_terms_present = all(context_terms_present.values())
    trace_answer = normalized_response_answer(normalized_answer or "")
    log_event(
        "ANSWER_VALIDATION_DEBUG",
        generated_answer=trace_answer,
        context_terms_present=context_terms_present,
    )
    trace_log(
        "GROUNDING_CHECK",
        {
            "question": question,
            "generated_answer": trace_answer,
            "retrieved_chunks": [str(getattr(doc, "page_content", "") or "") for doc in working_docs],
        },
    )
    if partial_terms_present and not all_terms_present:
        print("WARNING: Fragmented context -> incomplete answer support")

    llm_has_context_overlap = bool(
        normalized_answer
        and not is_not_found_answer(normalized_answer)
        and _single_source_grounded_answer(working_docs, normalized_answer, question)
    )
    llm_topic_consistent = bool(
        normalized_answer
        and not is_not_found_answer(normalized_answer)
        and _semantic_topic_consistent(question, normalized_answer, working_docs, validation_context)
    )
    llm_fully_supported = (
        llm_has_context_overlap
        and llm_topic_consistent
        and answer_supported_by_context(normalized_answer, question, support_context)
    )
    log_event(
        "GROUNDING_VALIDATION",
        question=question[:200],
        llm_has_context_overlap=llm_has_context_overlap,
        llm_topic_consistent=llm_topic_consistent,
        docs_found=docs_found,
        top_score=top_score,
    )
    if normalized_answer and not is_not_found_answer(normalized_answer):
        log_event(
            "GROUNDING_VALIDATION_RESULT",
            **_grounding_validation_payload(
                question,
                normalized_answer,
                full_context or validation_context,
                source="llm",
                passed=llm_fully_supported,
                reason="llm_supported" if llm_fully_supported else "llm_failed_grounding",
            ),
        )

    if not docs and is_not_found_answer(normalized_answer):
        answer_reason = "no-docs"
        if timed_out:
            answer_reason = f"{answer_reason}-partial-timeout"
        return (
            format_answer_section(
                question=question,
                answer_text=NOT_FOUND_IN_DOCUMENT_MESSAGE,
                source_lines=[],
                index=index,
                total_questions=total_questions,
            ),
            answer_reason,
            "no_context",
        )

    fallback_answer_text, fallback_source = grounded_answer_from_context(
        question,
        validation_context,
        working_docs,
        allow_chunk_fallback=True,
    )
    fallback_answer_text = normalized_response_answer(fallback_answer_text or "")
    ranked_supported = bool(
        ranked_answer_text
        and ranked_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE
        and not _reject_generic_short_answer(question, ranked_answer_text)
        and _single_source_grounded_answer(working_docs, ranked_answer_text, question)
        and answer_supported_by_context(ranked_answer_text, question, support_context)
    )
    fallback_supported = bool(
        fallback_answer_text
        and fallback_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE
        and fallback_source in {
            "strict_extractive_context",
            "numeric_consensus",
            "extractive_context",
            "extractive_context_relaxed",
        }
        and not _reject_generic_short_answer(question, fallback_answer_text)
        and _single_source_grounded_answer(working_docs, fallback_answer_text, question)
        and answer_supported_by_context(fallback_answer_text, question, support_context)
    )
    # ── EXTRACTIVE-FIRST: Sentence-level selection ─────────────────────
    # Try to extract the single best supporting sentence from the
    # retrieved chunks BEFORE evaluating the LLM answer.  If the
    # sentence selector finds a grounded, entity-complete sentence,
    # use it directly — this eliminates wrong-sentence-selection and
    # numeric-fact-loss failures.
    sentence_selected_answer = ""
    sentence_candidates = select_best_supporting_sentence(question, working_docs, top_k=1)
    if sentence_candidates:
        candidate = sentence_candidates[0]
        candidate_check = validate_extractive_candidate(
            question,
            candidate,
            context=support_context,
        )
        entity_check = validate_numeric_entity_overlap(question, candidate, context=support_context)
        candidate_grounded = is_grounded(candidate, support_context)
        candidate_supported = (
            candidate_grounded
            and not is_truncated_sentence(candidate)
            and _single_source_grounded_answer(working_docs, candidate, question)
            and not _reject_generic_short_answer(question, candidate)
        )
        if candidate_supported and bool(candidate_check.get("passed")):
            sentence_selected_answer = candidate
            log_event(
                "EXTRACTIVE_SENTENCE_SELECTED",
                question=question[:200],
                answer=candidate[:200],
                entity_score=entity_check.get("score"),
                validation_reason=candidate_check.get("reason"),
            )
        else:
            log_event(
                "EXTRACTIVE_SENTENCE_REJECTED",
                question=question[:200],
                answer=candidate[:200],
                grounded=bool(candidate_grounded),
                entity_score=entity_check.get("score"),
                validation_reason=candidate_check.get("reason"),
                validation_score=candidate_check.get("score"),
            )

    if sentence_selected_answer:
        final_answer_text = sentence_selected_answer
        answer_reason = "extractive-sentence-selection"
        final_answer_source = "sentence_selection"
    elif (
        normalized_answer
        and not is_not_found_answer(normalized_answer)
        and llm_fully_supported
        and not _reject_generic_short_answer(question, normalized_answer)
    ):
        final_answer_text = normalized_answer
        answer_reason = "llm-grounded"
        final_answer_source = "llm_supported"
    elif ranked_supported:
        final_answer_text = ranked_answer_text
        answer_reason = "extractive-ranked"
        final_answer_source = "context"
    elif fallback_supported:
        final_answer_text = fallback_answer_text
        answer_reason = (
            "numeric-grounded"
            if fallback_source == "numeric_consensus"
            else "extractive-grounded"
        )
        final_answer_source = fallback_source
    else:
        # ── Extractive sentence fallback ──────────────────────────────
        # Before giving up, try to extract the single best verified sentence
        # from the context. This prevents false "not found" refusals when the
        # context actually contains the answer but the LLM paraphrased it.
        extractive_sentence, extractive_source = _validated_extractive_fallback(
            question,
            [
                ("validation_context", validation_context),
                ("full_context", full_context),
                ("grounded_context", grounded_context),
            ],
            working_docs,
        )
        if extractive_sentence:
            final_answer_text = extractive_sentence
            answer_reason = "extractive-fallback"
            final_answer_source = extractive_source or "verified_sentence"
        else:
            final_answer_text = NOT_FOUND_IN_DOCUMENT_MESSAGE
            answer_reason = "no-docs"
            final_answer_source = "no_context"

    # ── Post-acceptance grounding repair ──────────────────────────────
    # Validate accepted answers against the full context. If the LLM answer
    # is not well-grounded, attempt to repair with a strict extractive sentence.
    if final_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE:
        grounded_similarity = float(semantic_grounding_score(final_answer_text, full_context) or 0.0)
        exact_single_source_grounded = _single_source_grounded_answer(working_docs, final_answer_text, question)
        topic_consistent = _semantic_topic_consistent(question, final_answer_text, working_docs, validation_context)
        if (
            is_inferred(final_answer_text, full_context)
            or (
                grounded_similarity < float(rag_config.GROUNDING_SEMANTIC_SIMILARITY_MIN)
                and not exact_single_source_grounded
            )
            or not exact_single_source_grounded
            or not topic_consistent
        ):
            repaired_answer, repaired_source = _validated_extractive_fallback(
                question,
                [("full_context", full_context), ("validation_context", validation_context)],
                working_docs,
            )
            if repaired_answer:
                final_answer_text = repaired_answer
                answer_reason = "grounding-repair"
                final_answer_source = repaired_source or "strict_extractive_context"
            elif force_generate:
                answer_reason = f"{answer_reason}-weak-support"
            else:
                final_answer_text = NOT_FOUND_IN_DOCUMENT_MESSAGE
                answer_reason = "answer-not-in-context"
                final_answer_source = "no_context"

    if (
        final_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE
        and (
            not answer_supported_by_context(final_answer_text, question, support_context)
            or not _semantic_topic_consistent(question, final_answer_text, working_docs, validation_context)
        )
    ):
        repaired_answer, repaired_source = _validated_extractive_fallback(
            question,
            [("full_context", full_context), ("validation_context", validation_context)],
            working_docs,
        )
        if repaired_answer:
            final_answer_text = repaired_answer
            answer_reason = "grounding-repair-supported"
            final_answer_source = repaired_source or "strict_extractive_context"
        elif force_generate:
            answer_reason = f"{answer_reason}-weak-support"
        else:
            final_answer_text = NOT_FOUND_IN_DOCUMENT_MESSAGE
            answer_reason = "answer-not-in-context"
            final_answer_source = "no_context"

    answer_rejected_but_terms_exist = bool(
        final_answer_text == NOT_FOUND_IN_DOCUMENT_MESSAGE
        and (
            all_terms_present
            or semantic_match(normalized_answer, validation_context) >= 0.55
        )
    )
    if answer_rejected_but_terms_exist:
        print("WARNING: Over-strict validation")

    if docs_found and top_score >= _FORCE_GENERATE_MIN_SCORE and final_answer_text == NOT_FOUND_IN_DOCUMENT_MESSAGE:
        print("WARNING: Retrieval succeeded but answer generation still fell back to not found")
        repaired_answer, repaired_source = _validated_extractive_fallback(
            question,
            [("full_context", full_context), ("validation_context", validation_context)],
            working_docs,
        )
        if repaired_answer:
            final_answer_text = repaired_answer
            answer_reason = "retrieval-grounded-repair"
            final_answer_source = repaired_source or "strict_extractive_context"

    if timed_out:
        answer_reason = f"{answer_reason}-partial-timeout"

    final_answer_text = normalized_response_answer(final_answer_text or RETRIEVAL_EMPTY_MESSAGE)

    # ── Final completeness validation ─────────────────────────────────
    # Check for truncation and entity loss; repair if possible.
    if final_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE:
        final_answer_text = validate_answer_completeness(
            question, final_answer_text, support_context, working_docs,
        )
        final_answer_text = normalized_response_answer(final_answer_text or RETRIEVAL_EMPTY_MESSAGE)

    resolved_source_lines = []
    if final_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE:
        top_source = top_source_for_answer(working_docs, final_answer_text, fallback_lines=source_lines)
        if top_source and top_source.get("page") is not None:
            resolved_source_lines = [str(top_source.get("line") or "").strip()]
        # Do NOT override a valid answer with "Not found" just because source page is missing
        # The answer may still be correct even without a page-level source attribution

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
