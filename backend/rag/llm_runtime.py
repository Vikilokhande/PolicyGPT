import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass

MAX_LLM_CHUNKS = 3
MAX_CONTEXT_CHARS = 12000
TOKEN_ESTIMATE_DIVISOR = 4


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


def _document_text(document) -> str:
    return str(getattr(document, "page_content", "") or "").strip()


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
        key=lambda item: (-_document_score(item[1]), item[0]),
    )
    selected_documents = [document for _, document in ranked_documents[:max_chunks]]

    chunks = []
    total_chars = 0

    print("====== LLM INPUT DEBUG ======")
    print("Question:", question)
    print("Total chunks:", len(selected_documents))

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

        print(f"Chunk {index}:")
        print("Doc:", chunk["document_id"])
        print("Page:", chunk["page"])
        print("Length:", chunk_len)

    print("TOTAL CONTEXT LENGTH:", total_chars)

    estimated_tokens = round(total_chars / TOKEN_ESTIMATE_DIVISOR, 2)
    print("Estimated tokens:", estimated_tokens)

    context = "".join(
        f"\n[Document: {chunk['document_name']} | Page: {chunk['page']}]\n{chunk['text']}\n"
        for chunk in chunks
        if str(chunk.get("text") or "").strip()
    ).strip()

    if not context:
        fallback_text = str(fallback_context or "").strip()
        total_chars = len(fallback_text)
        estimated_tokens = round(total_chars / TOKEN_ESTIMATE_DIVISOR, 2)
        context = fallback_text

    trimmed = len(context) > max_context_chars
    if trimmed:
        context = context[:max_context_chars].rstrip()

    print("EXACT CONTEXT SENT TO LLM:")
    print(context)
    if trimmed:
        print("CONTEXT TRIMMED TO:", len(context))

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

    print("====== LLM OUTPUT ======")
    print(answer_text)
    if usage_metadata:
        print("====== LLM TOKEN USAGE ======")
        print(usage_metadata)

    return LLMGenerationResult(
        text=answer_text,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        timed_out=timed_out,
        error=error,
        usage_metadata=usage_metadata,
    )


def stream_text_tokens(text: str, *, target_chunk_size: int = 32):
    if not text:
        return

    tokens = re.findall(r"\S+\s*", str(text))
    if not tokens:
        return

    current_chunk = []
    current_length = 0

    for token in tokens:
        token_length = len(token)
        if current_chunk and current_length + token_length > target_chunk_size:
            yield "".join(current_chunk)
            current_chunk = [token]
            current_length = token_length
            continue

        current_chunk.append(token)
        current_length += token_length

    if current_chunk:
        yield "".join(current_chunk)
