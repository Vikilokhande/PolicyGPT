import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass

from . import config
from .chunk_quality import compress_chunk_text, select_semantic_cluster
from .context_compression import compress_context_for_question
from .query_processing import build_query_profile

MAX_LLM_CHUNKS = max(1, int(config.FINAL_CONTEXT_CHUNKS))
MAX_CONTEXT_CHARS = 20000
TOKEN_ESTIMATE_DIVISOR = 4
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMERIC_QUERY_RE = re.compile(r"\b(how many|number|maximum|max|minimum|min|days|count|limit)\b", flags=re.IGNORECASE)
_STOP_TERMS = {
    "about",
    "after",
    "all",
    "allow",
    "allowed",
    "and",
    "answer",
    "are",
    "can",
    "carry",
    "context",
    "days",
    "document",
    "documents",
    "from",
    "have",
    "how",
    "into",
    "many",
    "maximum",
    "minimum",
    "not",
    "number",
    "only",
    "page",
    "pages",
    "policy",
    "provided",
    "question",
    "retrieved",
    "that",
    "the",
    "their",
    "this",
    "using",
    "what",
    "when",
    "where",
    "which",
}

_llm_logger = logging.getLogger(__name__)


@dataclass
class LLMInputAudit:
    question: str
    documents: list[object]
    chunks: list[dict[str, object]]
    context: str
    total_chars: int
    estimated_tokens: float
    trimmed: bool = False


@dataclass
class LLMGenerationResult:
    text: str
    elapsed_ms: float
    timed_out: bool = False
    error: Exception | None = None
    usage_metadata: dict[str, object] | None = None


def _document_name(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(
        metadata.get("document_name")
        or metadata.get("source_name")
        or metadata.get("title")
        or metadata.get("document_filename")
        or metadata.get("filename")
        or metadata.get("source")
        or "Unknown source"
    ).strip()


def _document_id(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(metadata.get("document_id") or "").strip()


def _page_label(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    page = metadata.get("page")
    if isinstance(page, int):
        return str(page + 1)
    return "unknown"


def _document_score(document) -> float:
    metadata = getattr(document, "metadata", {}) or {}
    for key in (
        "score",
        "final_score",
        "final_context_score",
        "combined_score",
        "selection_score",
        "rerank_score",
        "hybrid_score",
        "similarity",
    ):
        value = metadata.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def _normalized_text(value: str) -> str:
    return " ".join(str(value or "").lower().split()).strip()


def _tokenize(text: str) -> set[str]:
    return {
        token
        for token in _TOKEN_RE.findall(_normalized_text(text))
        if len(token) > 2 and token not in _STOP_TERMS
    }


def _question_priority_score(question: str, document) -> float:
    document_text = _document_text(document)
    if not document_text:
        return 0.0

    normalized_question = _normalized_text(question)
    normalized_document = _normalized_text(document_text)
    metadata = getattr(document, "metadata", {}) or {}
    heading_text = _normalized_text(
        " ".join(
            filter(
                None,
                (
                    str(metadata.get("section_title") or "").strip(),
                    str(metadata.get("section") or "").strip(),
                    str(metadata.get("heading") or "").strip(),
                    str(metadata.get("source_name") or metadata.get("source") or "").strip(),
                ),
            )
        )
    )

    try:
        profile = build_query_profile(question)
    except Exception:
        profile = {}

    query_terms = _tokenize(question)
    focus_terms = {
        str(term or "").strip().lower()
        for term in (
            profile.get("specific_focus_terms")
            or profile.get("original_focus_terms")
            or profile.get("main_keywords")
            or ()
        )
        if len(str(term or "").strip()) > 2
    }
    document_terms = _tokenize(f"{heading_text} {normalized_document}")
    overlap = len(query_terms & document_terms)
    focus_overlap = len(focus_terms & document_terms)

    phrase_bonus = 0.0
    for phrase in (
        profile.get("priority_phrases")
        or profile.get("focus_phrases")
        or ()
    ):
        normalized_phrase = _normalized_text(phrase)
        if len(normalized_phrase) <= 3:
            continue
        if normalized_phrase in normalized_document or normalized_phrase in heading_text:
            phrase_bonus += 2.5

    numeric_bonus = 0.0
    if _NUMERIC_QUERY_RE.search(normalized_question):
        if re.search(r"\b\d+(?:\.\d+)?\b", normalized_document):
            numeric_bonus += 2.0
        if any(term in normalized_document for term in ("maximum", "minimum", "limit", "entitlement", "carry forward")):
            numeric_bonus += 1.5

    source_bonus = 1.0 if overlap > 0 and any(term in heading_text for term in focus_terms or query_terms) else 0.0
    return (3.0 * focus_overlap) + (1.5 * overlap) + phrase_bonus + numeric_bonus + source_bonus


def _dedupe_repeated_sentences(text: str) -> str:
    normalized_text = str(text or "").strip()
    if not normalized_text:
        return ""

    seen_sentences = set()
    deduped_sentences = []
    for sentence in _SENTENCE_SPLIT_RE.split(normalized_text):
        cleaned_sentence = " ".join(sentence.split()).strip()
        if not cleaned_sentence:
            continue
        sentence_key = cleaned_sentence.lower()
        if sentence_key in seen_sentences:
            continue
        seen_sentences.add(sentence_key)
        deduped_sentences.append(cleaned_sentence)

    if deduped_sentences:
        return " ".join(deduped_sentences).strip()
    return " ".join(normalized_text.split()).strip()


def _sentence_keys(text: str) -> set[str]:
    return {
        " ".join(sentence.split()).strip().lower()
        for sentence in _SENTENCE_SPLIT_RE.split(str(text or ""))
        if " ".join(sentence.split()).strip()
    }


def _document_text(document) -> str:
    return _dedupe_repeated_sentences(compress_chunk_text(getattr(document, "page_content", "") or ""))


def build_llm_input_audit(
    question: str,
    documents,
    *,
    fallback_context: str = "",
    max_chunks: int = MAX_LLM_CHUNKS,
    max_context_chars: int = MAX_CONTEXT_CHARS,
) -> LLMInputAudit:
    ranked_documents = sorted(
        list(enumerate(documents or [])),
        key=lambda item: (
            -_question_priority_score(question, item[1]),
            -_document_score(item[1]),
            item[0],
        ),
    )
    coherent_documents, rejected_documents = select_semantic_cluster(
        question,
        [document for _index, document in ranked_documents],
        limit=max_chunks,
    )
    if coherent_documents:
        coherent_keys = {
            (
                _document_id(document),
                _page_label(document),
                _document_text(document)[:200],
            )
            for document in coherent_documents
        }
        ranked_documents = [
            (index, document)
            for index, document in ranked_documents
            if (
                _document_id(document),
                _page_label(document),
                _document_text(document)[:200],
            )
            in coherent_keys
        ]
    if rejected_documents:
        _llm_logger.debug("LLM_INPUT_REJECTED %s", rejected_documents[: min(10, len(rejected_documents))])
    selected_documents = []
    seen_chunk_keys = set()
    for _, document in ranked_documents:
        chunk_text = _document_text(document)
        if not chunk_text:
            continue
        chunk_key = (_document_id(document), _page_label(document), chunk_text[:200])
        if chunk_key in seen_chunk_keys:
            continue
        seen_chunk_keys.add(chunk_key)
        selected_documents.append(document)
        if len(selected_documents) >= max_chunks:
            break

    chunks = []
    total_chars = 0

    _llm_logger.debug(
        "LLM_INPUT question=%s total_chunks=%d",
        question[:100],
        len(selected_documents),
    )

    for index, document in enumerate(selected_documents, start=1):
        chunk_text = _document_text(document)
        chunk_len = len(chunk_text)
        total_chars += chunk_len
        chunk = {
            "document_id": _document_id(document),
            "document_name": _document_name(document),
            "page": _page_label(document),
            "score": round(_document_score(document), 4),
            "text": chunk_text,
        }
        chunks.append(chunk)

        _llm_logger.debug(
            "LLM_INPUT_CHUNK idx=%d doc=%s page=%s len=%d",
            index,
            chunk["document_id"],
            chunk["page"],
            chunk_len,
        )

    _llm_logger.debug(
        "LLM_INPUT_CONTEXT total_chars=%d estimated_tokens=%.1f",
        total_chars,
        round(total_chars / TOKEN_ESTIMATE_DIVISOR, 2),
    )

    estimated_tokens = round(total_chars / TOKEN_ESTIMATE_DIVISOR, 2)

    compressed_context_payload = compress_context_for_question(
        question,
        selected_documents,
        max_tokens=config.CONTEXT_MAX_PROMPT_TOKENS,
    )
    combined_context = str(compressed_context_payload.get("context") or "").strip()
    if not combined_context and fallback_context:
        combined_context = str(fallback_context or "").strip()
    combined_sentence_keys = _sentence_keys(combined_context)
    detailed_context_blocks = []
    for chunk in chunks:
        chunk_text = str(chunk.get("text") or "").strip()
        if not chunk_text:
            continue
        chunk_sentences = [
            " ".join(sentence.split()).strip()
            for sentence in _SENTENCE_SPLIT_RE.split(chunk_text)
            if " ".join(sentence.split()).strip()
        ]
        novel_sentences = [
            sentence
            for sentence in chunk_sentences
            if sentence.lower() not in combined_sentence_keys
        ]
        if not novel_sentences:
            continue
        detailed_context_blocks.append(
            f"[Document: {chunk['document_name']} | Page: {chunk['page']}]\n{' '.join(novel_sentences)}"
        )
    detailed_context = "\n\n".join(detailed_context_blocks).strip()
    context = detailed_context
    if combined_context:
        context = f"[Combined Context]\n{combined_context}"
        if detailed_context:
            context = f"{context}\n\n{detailed_context}"

    if not context:
        fallback_text = str(fallback_context or "").strip()
        total_chars = len(fallback_text)
        estimated_tokens = round(total_chars / TOKEN_ESTIMATE_DIVISOR, 2)
        context = fallback_text

    trimmed = len(context) > max_context_chars
    if trimmed:
        context = context[:max_context_chars].rstrip()

    _llm_logger.debug(
        "LLM_CONTEXT_FINAL len=%d trimmed=%s",
        len(context),
        trimmed,
    )

    return LLMInputAudit(
        question=str(question or "").strip(),
        documents=selected_documents,
        chunks=chunks,
        context=context,
        total_chars=total_chars,
        estimated_tokens=estimated_tokens,
        trimmed=trimmed,
    )


def _response_text(response) -> str:
    if response is None:
        return ""

    for attribute in ("text", "content"):
        value = getattr(response, attribute, None)
        if isinstance(value, str):
            return value.strip()

    raw_response = getattr(response, "raw_response", None)
    raw_text = getattr(raw_response, "text", None)
    if isinstance(raw_text, str):
        return raw_text.strip()

    return str(response or "").strip()


def _usage_metadata(response) -> dict[str, object] | None:
    if response is None:
        return None

    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        raw_response = getattr(response, "raw_response", None)
        usage = getattr(raw_response, "usage_metadata", None)
    if usage is None:
        return None

    if isinstance(usage, dict):
        return usage

    normalized_usage = {}
    for key in ("prompt_token_count", "candidates_token_count", "total_token_count"):
        value = getattr(usage, key, None)
        if value is not None:
            normalized_usage[key] = value
    return normalized_usage or {"raw": str(usage)}


def generate_llm_answer(
    llm,
    prompt: str,
    *,
    timeout_seconds: float,
) -> LLMGenerationResult:
    started = time.perf_counter()
    timed_out = False
    error = None
    response = None
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(llm.invoke, prompt)

    try:
        response = future.result(timeout=timeout_seconds)
    except FutureTimeoutError:
        timed_out = True
        future.cancel()
    except Exception as exc:
        error = exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    answer_text = _response_text(response)
    usage_metadata = _usage_metadata(response)

    _llm_logger.debug("LLM_OUTPUT len=%d timed_out=%s", len(answer_text), timed_out)
    if usage_metadata:
        _llm_logger.debug("LLM_TOKEN_USAGE %s", usage_metadata)

    return LLMGenerationResult(
        text=answer_text,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        timed_out=timed_out,
        error=error,
        usage_metadata=usage_metadata,
    )


def stream_llm_answer(llm, prompt: str, *, timeout_seconds: float):
    """Yield tokens as they arrive from the LLM's stream() method.

    Falls back to invoke() + chunked output if .stream() is not available.
    """
    started = time.perf_counter()

    # Try true streaming first
    stream_fn = getattr(llm, "stream", None)
    if callable(stream_fn):
        try:
            for chunk in stream_fn(prompt):
                token = ""
                if hasattr(chunk, "content"):
                    token = chunk.content or ""
                elif isinstance(chunk, str):
                    token = chunk
                else:
                    token = str(chunk)
                if token:
                    yield token
                if (time.perf_counter() - started) > timeout_seconds:
                    _llm_logger.warning("LLM stream timed out after %.1fs", time.perf_counter() - started)
                    break
            return
        except Exception as exc:
            _llm_logger.warning("LLM stream() failed, falling back to invoke(): %s", exc)

    # Fallback: invoke synchronously, then yield in small chunks
    result = generate_llm_answer(llm, prompt, timeout_seconds=timeout_seconds)
    if result.text:
        yield from stream_text_tokens(
            result.text,
            target_chunk_size=int(getattr(config, "STREAM_TARGET_CHUNK_SIZE", 3)),
        )


def stream_text_tokens(text: str, *, target_chunk_size: int | None = None):
    if not text:
        return

    tokens = re.findall(r"\S+\s*", str(text))
    if not tokens:
        return

    resolved_chunk_size = max(
        1,
        int(target_chunk_size or getattr(config, "STREAM_TARGET_CHUNK_SIZE", 3)),
    )
    current_chunk = []

    for token in tokens:
        if current_chunk and len(current_chunk) >= resolved_chunk_size:
            yield "".join(current_chunk)
            current_chunk = [token]
            continue

        current_chunk.append(token)

    if current_chunk:
        yield "".join(current_chunk)
