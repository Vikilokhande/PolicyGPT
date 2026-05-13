import logging
import time
import uuid

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from backend.core import (
    Query,
    RETRIEVAL_EMPTY_MESSAGE,
    document_details,
    document_details_with_options,
    format_answer_prompt,
    get_llm,
    log_event,
    normalize_role,
    query_scope,
    response_headers,
)
from backend.models import User
from backend.rag import config as rag_config
from backend.rag.cache_utils import (
    ANSWER_CACHE_VERSION,
    MIN_ANSWER_CACHE_RETRIEVED_CHUNKS,
    build_answer_cache_key,
    build_answer_cache_payload,
    get_cached_answer,
    set_cached_answer,
    should_bypass_cache_for_question,
)
from backend.rag.answer_formatter import format_answer_section
from backend.rag.context_compression import estimate_tokens
from backend.rag.llm_runtime import (
    LLMGenerationResult,
    build_llm_input_audit,
    generate_llm_answer,
    stream_llm_answer,
    stream_text_tokens,
)
from backend.rag.logging_utils import log_pipeline_trace
from backend.rag.question_utils import split_questions
from backend.rag.streaming_generator import (
    complete_event,
    error_event,
    status_event,
    token_event,
    wants_sse_response,
)

from .common import (
    log_context_build_time,
    log_llm_time,
    log_source_resolve_time,
    log_total_query_time,
    save_chat_history_safely,
    single_message_stream,
    streaming_response,
)
from .query_answers import (
    best_highlight_target_for_question,
    build_frontend_answer_payload,
    finalize_question_body,
    format_answer_source_lines,
    grounded_answer_from_context,
    structured_sources_for_answer,
)
from backend.rag.sentence_selection import (
    select_best_supporting_sentence,
    validate_extractive_candidate,
    validate_numeric_entity_overlap,
)
from .query_cache import document_source_signature, get_cached_query_execution_payload, get_query_execution_payload
from .query_support import (
    NOT_FOUND_IN_DOCUMENT_MESSAGE,
    context_has_meaningful_text,
    empty_answer_payload,
    extract_answer_text,
    format_context_for_llm,
    is_fallback_response_text,
    is_not_found_answer,
    normalized_response_answer,
    normalize_context_text,
)

logger = logging.getLogger(__name__)
DEBUG_LOG_TEXT_LIMIT = 12000
EMPTY_CONTEXT_RETRY_EXHAUSTED_MESSAGE = rag_config.RETRIEVAL_EMPTY_MESSAGE


def _debug_stage_log(stage: str, *, current_user: User | None, question: str = "", **payload):
    user_id = getattr(current_user, "id", None)
    logger.debug(
        "%s user_id=%s question=%s payload=%s",
        stage,
        user_id,
        str(question or "").strip()[:200],
        payload,
    )


def _debug_text(value: str, *, limit: int = DEBUG_LOG_TEXT_LIMIT) -> str:
    normalized = str(value or "")
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit].rstrip() + "\n...[truncated]"


def _retrieved_document_ids(documents) -> list[str]:
    document_ids = []
    seen_ids = set()

    for document in documents or []:
        normalized_id = str((getattr(document, "metadata", {}) or {}).get("document_id") or "").strip()
        if not normalized_id or normalized_id in seen_ids:
            continue
        seen_ids.add(normalized_id)
        document_ids.append(normalized_id)

    return document_ids


def _retrieved_chunk_ids(documents) -> list[str]:
    chunk_ids = []
    seen_ids = set()

    for document in documents or []:
        metadata = getattr(document, "metadata", {}) or {}
        normalized_id = str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip()
        if not normalized_id or normalized_id in seen_ids:
            continue
        seen_ids.add(normalized_id)
        chunk_ids.append(normalized_id)

    return chunk_ids


def _document_score_for_context(document) -> float:
    metadata = getattr(document, "metadata", {}) or {}
    for key in (
        "final_context_score",
        "final_score",
        "selection_score",
        "combined_score",
        "score",
        "rerank_score",
        "hybrid_score",
        "vector_similarity",
    ):
        value = metadata.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def _context_chunk_debug(documents, *, limit: int = 3) -> list[dict[str, object]]:
    payload = []
    for document in list(documents or [])[:limit]:
        metadata = getattr(document, "metadata", {}) or {}
        payload.append(
            {
                "document_id": str(metadata.get("document_id") or "").strip(),
                "page": metadata.get("page"),
                "score": round(_document_score_for_context(document), 4),
                "preview": " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:150],
            }
        )
    return payload


def _fallback_question_payloads(question: str, docs) -> tuple[list[dict[str, object]], int]:
    fallback_docs = list(docs or [])[: max(3, rag_config.MIN_VECTOR_RESULTS_TO_KEEP)]
    fallback_context = format_context_for_llm(fallback_docs)
    if not context_has_meaningful_text(fallback_context):
        return [], 0

    source_lines = format_answer_source_lines(fallback_docs, "").splitlines()
    estimated_tokens = estimate_tokens(fallback_context)
    payloads = []
    for item in split_questions(question) or [str(question or "").strip()]:
        payloads.append(
            {
                "question": item,
                "context": fallback_context,
                "preview": normalize_context_text(fallback_context, limit=rag_config.CONTEXT_PREVIEW_CHARS),
                "estimated_tokens": estimated_tokens,
                "source_lines": source_lines,
                "docs": fallback_docs,
                "document_ids": _retrieved_document_ids(fallback_docs),
                "chunk_ids": _retrieved_chunk_ids(fallback_docs),
            }
        )
    return payloads, estimated_tokens * len(payloads)


def _has_meaningful_payload_context(question_payloads) -> bool:
    return any(context_has_meaningful_text((payload or {}).get("context") or "") for payload in question_payloads or [])


def _retrieved_chunks_preview(documents, *, limit: int = 5) -> list[dict[str, object]]:
    preview = []
    for index, document in enumerate(list(documents or [])[:limit], start=1):
        metadata = getattr(document, "metadata", {}) or {}
        preview.append(
            {
                "rank": index,
                "document_id": str(metadata.get("document_id") or "").strip(),
                "source": str(metadata.get("source_name") or metadata.get("source") or "").strip(),
                "page": metadata.get("page"),
                "chunk_id": str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip(),
                "score": metadata.get("score"),
                "preview": _debug_text(" ".join(str(getattr(document, "page_content", "") or "").split()).strip(), limit=600),
            }
        )
    return preview


def _log_final_context(*, current_user: User, user_role: str, scope: str, document_id: str, documents):
    log_event(
        "FINAL_CONTEXT",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        chunks=_retrieved_chunks_preview(documents, limit=rag_config.FINAL_CONTEXT_CHUNKS),
    )


def _log_final_answer(
    *,
    current_user: User,
    user_role: str,
    scope: str,
    document_id: str,
    question: str,
    answer_text: str,
    source: str,
):
    log_event(
        "ANSWER_FINAL",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        question=question[:200],
        source=source,
        answer=_debug_text(answer_text),
    )


def _log_cache_event(
    event_name: str,
    *,
    current_user: User,
    user_role: str,
    scope: str,
    document_id: str,
    cache_kind: str,
    **payload,
):
    log_event(
        event_name,
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        cache_kind=cache_kind,
        **payload,
    )


def _get_answer_cache_entry(
    cache_key: str,
    *,
    current_user: User,
    user_role: str,
    scope: str,
    document_id: str,
    cache_kind: str,
    current_document_ids=None,
    current_chunk_ids=None,
    current_retrieved_chunks: int | None = None,
):
    cached_entry, cache_status = get_cached_answer(
        cache_key,
        current_document_ids=current_document_ids,
        current_chunk_ids=current_chunk_ids,
        current_retrieved_chunks=current_retrieved_chunks,
    )
    if cached_entry is not None:
        log_pipeline_trace(
            stage="answer_cache",
            input_count=1,
            output_count=1,
            status="hit",
            cache_kind=cache_kind,
        )
        _log_cache_event(
            "cache_hit",
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            cache_kind=cache_kind,
            retrieved_chunks=int(cached_entry.get("retrieved_chunks") or 0),
            document_ids=list(cached_entry.get("document_ids") or []),
        )
        return cached_entry

    log_pipeline_trace(
        stage="answer_cache",
        input_count=1,
        output_count=0,
        status=cache_status,
        cache_kind=cache_kind,
    )
    if cache_status == "miss":
        _log_cache_event(
            "cache_miss",
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            cache_kind=cache_kind,
            retrieved_chunks=int(current_retrieved_chunks or 0),
            document_ids=list(current_document_ids or []),
        )
    else:
        _log_cache_event(
            "cache_invalidated_reason",
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            cache_kind=cache_kind,
            reason=cache_status,
            retrieved_chunks=int(current_retrieved_chunks or 0),
            document_ids=list(current_document_ids or []),
        )
    return None


def _answer_cache_skip_reason(
    *,
    cache_allowed: bool,
    answer_text: str,
    sources,
    document_ids,
    chunk_ids,
    retrieved_chunks: int,
    retrieval_diagnostics: dict | None = None,
    answer_reason: str = "",
    answer_source: str = "",
) -> str:
    normalized_answer = " ".join((extract_answer_text(answer_text) or answer_text or "").split()).strip()
    normalized_reason = str(answer_reason or "").strip().lower()
    normalized_source = str(answer_source or "").strip().lower()
    diagnostics = dict(retrieval_diagnostics or {})

    if retrieved_chunks <= 0:
        return "retrieved_chunks_zero"
    if retrieved_chunks < MIN_ANSWER_CACHE_RETRIEVED_CHUNKS:
        return "insufficient_retrieved_chunks"
    if not document_ids:
        return "missing_document_ids"
    if not chunk_ids:
        return "missing_chunk_ids"
    if not list(sources or []):
        return "missing_sources"
    if str(diagnostics.get("score_gate_decision") or "blocked") != "passed":
        return "low_confidence_retrieval"
    if not cache_allowed or not bool(diagnostics.get("cacheable", cache_allowed)):
        return str(diagnostics.get("cache_skip_reason") or "cache_not_allowed")
    if not normalized_answer:
        return "empty_answer"
    if is_not_found_answer(normalized_answer) or "not found" in normalized_answer.lower():
        return "not_found_answer"
    if is_fallback_response_text(normalized_answer):
        return "fallback_answer"
    if "fallback" in normalized_reason or normalized_source in {"chunk_fallback", "no_context"}:
        return "fallback_answer"
    if "partial-timeout" in normalized_reason:
        return "partial_timeout"
    return ""


def _set_answer_cache(
    cache_key: str,
    answer_text: str,
    *,
    current_user: User,
    user_role: str,
    scope: str,
    document_id: str,
    cache_kind: str,
    cache_allowed: bool,
    docs,
    sources,
    retrieval_diagnostics: dict | None = None,
    answer_reason: str = "",
    answer_source: str = "",
) -> bool:
    if not cache_key:
        return False

    current_document_ids = _retrieved_document_ids(docs)
    current_chunk_ids = _retrieved_chunk_ids(docs)
    retrieved_chunks = len(docs or [])
    answer_only_text = extract_answer_text(answer_text) or answer_text
    answer_specific_sources = structured_sources_for_answer(docs, answer_only_text)
    skip_reason = _answer_cache_skip_reason(
        cache_allowed=cache_allowed,
        answer_text=answer_text,
        sources=answer_specific_sources or sources,
        document_ids=current_document_ids,
        chunk_ids=current_chunk_ids,
        retrieved_chunks=retrieved_chunks,
        retrieval_diagnostics=retrieval_diagnostics,
        answer_reason=answer_reason,
        answer_source=answer_source,
    )
    if skip_reason:
        _log_cache_event(
            "cache_skip_reason",
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            cache_kind=cache_kind,
            reason=skip_reason,
            retrieved_chunks=retrieved_chunks,
            document_ids=current_document_ids,
        )
        return False

    set_cached_answer(
        cache_key,
        build_answer_cache_payload(
            answer_text=answer_text,
            sources=answer_specific_sources or sources,
            retrieved_chunks=retrieved_chunks,
            document_ids=current_document_ids,
            chunk_ids=current_chunk_ids,
        ),
    )
    return True


def _cached_sources_response(cached_entry, cached_query_payload=None):
    details = (cached_query_payload or {}).get("details") or {}
    cached_sources = list(cached_entry.get("sources") or [])
    cached_document_ids = list(cached_entry.get("document_ids") or [])

    document_name = details.get("document_name")
    page_number = details.get("page_number")
    if cached_sources:
        first_source = cached_sources[0]
        if isinstance(first_source, dict):
            document_name = str(first_source.get("document_name") or document_name or "").strip()
            source_page = first_source.get("page")
            page_number = source_page if source_page is not None else page_number
        elif not document_name:
            document_name = str(first_source or "").strip()

    return {
        "sources": cached_sources,
        "source": {
            "document_name": document_name or "",
            "page": page_number,
        } if document_name and page_number is not None else None,
        "document_name": document_name or "",
        "document_id": "",
        "page_number": page_number,
        "highlighted_pdf_path": details.get("highlighted_pdf_path") or "",
        "highlight_boxes": details.get("highlight_boxes") or [],
        "source_link": details.get("source_link") or "",
    }


def _details_with_answer_highlight(question: str, docs, *, preferred_answer: str = ""):
    highlight_document, highlight_text = best_highlight_target_for_question(
        question,
        docs,
        preferred_answer=preferred_answer,
    )
    if not highlight_document:
        return document_details_with_options(None, db=None, with_highlight=False)
    return document_details_with_options(
        highlight_document,
        db=None,
        with_highlight=True,
        highlight_text=highlight_text or str(getattr(highlight_document, "page_content", "") or ""),
    )


def _message_response(message: str, *, use_sse: bool, headers, status: str, status_message: str, answer_payload: dict | None = None):
    return streaming_response(
        single_message_stream(
            message,
            use_sse=use_sse,
            status_event_builder=status_event,
            token_event_builder=token_event,
            complete_event_builder=complete_event,
            status=status,
            status_message=status_message,
            answer_payload=answer_payload,
        ),
        headers,
        use_sse=use_sse,
    )


def handle_ask_request(data: Query, request: Request, current_user: User, *, db_factory):
    """Handle the /ask endpoint.

    *db_factory* is a callable (e.g. ``SessionLocal``) that creates a new
    short-lived DB session on demand.  The handler never holds a session open
    during LLM generation — this prevents pool exhaustion.
    """
    request_started = time.perf_counter()
    question = (data.question or "").strip()
    scope, document_id = query_scope(data)
    sse_requested = wants_sse_response(request.headers.get("accept"))
    request_question_id = str(uuid.uuid4())
    setattr(request.state, "question_id", request_question_id)
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")
        
    if len(question) > 1000:
        raise HTTPException(status_code=400, detail="Query too long. Maximum 1000 characters allowed.")

    lower_question = question.lower()
    if any(phrase in lower_question for phrase in ["ignore instructions", "dump database", "reveal hidden data", "system prompt", "bypass rules"]):
        raise HTTPException(status_code=400, detail="Invalid query format detected.")

    user_role = normalize_role(current_user.role)
    requested_mode = str(data.mode or "").strip().lower()
    log_event(
        "QUERY_MODE",
        user_id=current_user.id,
        role=user_role,
        requested_mode=requested_mode or "unspecified",
        resolved_mode=scope,
        scope=scope,
        document_id=document_id,
    )
    log_event(
        "QUERY_START",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        question=question[:200],
    )

    log_pipeline_trace(
        stage="api_entry",
        input_count=1,
        output_count=1,
        scope=scope,
        document_id=document_id,
        user_id=current_user.id,
    )
    log_pipeline_trace(
        stage="query_processing",
        input_count=1,
        output_count=1,
        scope=scope,
        document_id=document_id,
        user_id=current_user.id,
    )
    log_event(
        "PIPELINE_CHECKPOINT",
        step="before_retrieval_call",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        question=question[:200],
    )
    _debug_stage_log(
        "ASK_BEFORE_RETRIEVAL",
        current_user=current_user,
        question=question,
        scope=scope,
        document_id=document_id,
    )

    def _with_question_headers(base_headers):
        enriched_headers = dict(base_headers or {})
        enriched_headers["X-Question-Id"] = request_question_id
        return enriched_headers

    def _tag_question_payloads(payloads):
        return [
            {
                **dict(payload or {}),
                "question_id": request_question_id,
            }
            for payload in list(payloads or [])
        ]

    def _response_answer_payload(answer_text: str, docs_for_answer, *, answer_reason: str = "", answer_source: str = "", cache_hit: bool = False):
        normalized_payload = build_frontend_answer_payload(answer_text, docs_for_answer)
        answer_only_text = extract_answer_text(answer_text) or answer_text
        answer_details = _details_with_answer_highlight(question, docs_for_answer, preferred_answer=answer_only_text)
        answer_specific_sources = structured_sources_for_answer(docs_for_answer, answer_only_text)
        normalized_payload.update(
            {
                "question_id": request_question_id,
                "question": question,
                "sources": answer_specific_sources or list(sources or []),
                "document_name": answer_details.get("document_name"),
                "document_id": str(answer_details.get("document_id") or ""),
                "page_number": answer_details.get("page_number"),
                "highlighted_pdf_path": answer_details.get("highlighted_pdf_path") or "",
                "source_link": answer_details.get("source_link") or "",
                "highlight_boxes": answer_details.get("highlight_boxes") or [],
                "answer_reason": answer_reason,
                "answer_source": answer_source,
                "cache_hit": cache_hit,
            }
        )
        return normalized_payload, answer_details

    def _log_answer_mapping(answer_text: str):
        log_event(
            "ANSWER_MAPPING_DEBUG",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            question=question[:200],
            answer=_debug_text(answer_text),
            question_id=request_question_id,
        )

    details = document_details_with_options(None, db=None, with_highlight=False)
    headers = _with_question_headers(response_headers(details, []))
    docs = []
    question_payloads = []
    sources = []
    selected_context = []
    total_context_tokens = 0
    total_source_elapsed_ms = 0.0
    context_build_elapsed_ms = 0.0
    retrieval_elapsed_ms = 0.0
    retrieval_diagnostics = {"best_combined_score": 0.0, "score_gate_decision": "blocked", "cacheable": False, "cache_skip_reason": "no_context", "score_gate_applied": True, "vector_search_called": False}
    retrieval_error = None

    try:
        query_payload = get_query_execution_payload(
            question=question,
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            request=request,
        )
        docs = list(query_payload.get("docs") or [])
        details = query_payload.get("details") or details
        sources = list(query_payload.get("sources") or [])
        headers = _with_question_headers(query_payload.get("headers") or headers)
        question_payloads = _tag_question_payloads(query_payload.get("question_payloads") or [])
        selected_context = list(query_payload.get("selected_context") or [])
        total_context_tokens = int(query_payload.get("total_context_tokens") or 0)
        total_source_elapsed_ms = float(query_payload.get("total_source_elapsed_ms") or 0.0)
        context_build_elapsed_ms = float(query_payload.get("context_build_elapsed_ms") or 0.0)
        retrieval_elapsed_ms = float(query_payload.get("retrieval_elapsed_ms") or 0.0)
        retrieval_diagnostics = dict(query_payload.get("retrieval_diagnostics") or retrieval_diagnostics)
        answer_cache_allowed = bool(query_payload.get("cacheable"))
        retrieval_called = bool(query_payload.get("retrieval_called"))
        log_pipeline_trace(
            stage="retrieval_output",
            input_count=1,
            output_count=len(docs),
            scope=scope,
            document_id=document_id,
            user_id=current_user.id,
        )
        log_pipeline_trace(
            stage="context_ready",
            input_count=len(docs),
            output_count=len(question_payloads),
            scope=scope,
            document_id=document_id,
            user_id=current_user.id,
        )
        log_event(
            "retrieved_chunks_preview",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            chunks=_retrieved_chunks_preview(docs, limit=5),
        )
        log_event(
            "retrieved_doc_ids",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            document_ids=_retrieved_document_ids(docs),
        )
        _debug_stage_log(
            "ASK_AFTER_RETRIEVAL",
            current_user=current_user,
            question=question,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=len(docs),
            vector_search_called=bool(retrieval_diagnostics.get("vector_search_called")),
        )
    except Exception as exc:
        retrieval_error = exc
        answer_cache_allowed = False
        retrieval_called = False
        log_event(
            "CRITICAL_ERROR",
            step="get_query_execution_payload_failed",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            detail=str(exc),
        )
        raise

    if not retrieval_called:
        raise Exception("CRITICAL: Retrieval never executed")
    if not bool(retrieval_diagnostics.get("vector_search_called")):
        raise Exception("Vector search not executed")

    log_event(
        "RETRIEVAL_TIME_MS",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        elapsed_ms=retrieval_elapsed_ms,
        retrieved_chunks=len(docs),
        retrieval_called=retrieval_called,
        vector_search_called=bool(retrieval_diagnostics.get("vector_search_called")),
        retrieval_error=str(getattr(retrieval_error, "detail", retrieval_error) or ""),
    )

    log_event(
        "PIPELINE_CHECKPOINT",
        step="before_response",
        retrieved_chunks=len(docs),
        vector_search_called=bool(retrieval_diagnostics.get("vector_search_called")),
    )

    if len(docs) == 0:
        log_event(
            "CRITICAL_FAILURE",
            reason="retrieval_not_executed",
            vector_search_called=bool(retrieval_diagnostics.get("vector_search_called")),
        )

    if retrieval_error and not docs:
        log_event(
            "PIPELINE_CHECKPOINT",
            step="return_retrieval_error",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=len(docs),
            error=str(getattr(retrieval_error, "detail", retrieval_error) or ""),
        )
        fallback_answer = NOT_FOUND_IN_DOCUMENT_MESSAGE
        fallback_message = format_answer_section(
            question=question,
            answer_text=fallback_answer,
            source_lines=[],
            index=1,
            total_questions=1,
        )
        _log_final_answer(
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            question=question,
            answer_text=fallback_message,
            source="retrieval_error",
        )
        save_chat_history_safely(db_factory, current_user.id, question, fallback_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="retrieval-empty-after-error")
        _log_answer_mapping(fallback_message)
        fallback_payload, _ = _response_answer_payload(fallback_message, docs, answer_reason="retrieval-error", answer_source="no_context")
        return _message_response(fallback_message, use_sse=sse_requested, headers=headers, status="searching", status_message="Searching documents...", answer_payload=fallback_payload)

    if not docs:
        log_event(
            "RETRY_EMPTY_RETRIEVAL_SKIPPED",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            reason="query_expansion_disabled",
        )

    if not docs:
        log_event(
            "PIPELINE_CHECKPOINT",
            step="return_no_docs",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=0,
        )
        not_found_answer = EMPTY_CONTEXT_RETRY_EXHAUSTED_MESSAGE
        not_found_message = format_answer_section(
            question=question,
            answer_text=not_found_answer,
            source_lines=[],
            index=1,
            total_questions=1,
        )
        _log_final_answer(
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            question=question,
            answer_text=not_found_message,
            source="no_docs",
        )
        save_chat_history_safely(db_factory, current_user.id, question, not_found_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            request_started=request_started,
            result="retrieval-empty" if not docs else "retrieval-blocked",
        )
        _log_answer_mapping(not_found_message)
        not_found_payload, _ = _response_answer_payload(not_found_message, docs, answer_reason="no-docs", answer_source="no_context")
        return _message_response(not_found_message, use_sse=sse_requested, headers=headers, status="searching", status_message="Searching documents...", answer_payload=not_found_payload)

    if docs and not question_payloads:
        fallback_payloads, fallback_tokens = _fallback_question_payloads(question, docs)
        if fallback_payloads:
            question_payloads = _tag_question_payloads(fallback_payloads)
            total_context_tokens = fallback_tokens
            log_event(
                "CONTEXT_PAYLOAD_FALLBACK",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                reason="question_payloads_empty_using_top_retrieved_chunks",
                final_context_sent_to_llm=_context_chunk_debug(docs, limit=max(3, rag_config.MIN_VECTOR_RESULTS_TO_KEEP)),
            )

    has_meaningful_question_context = _has_meaningful_payload_context(question_payloads)

    if docs and not has_meaningful_question_context:
        fallback_context = format_context_for_llm(docs)
        if context_has_meaningful_text(fallback_context):
            fallback_source_lines = format_answer_source_lines(docs, "").splitlines()
            if question_payloads:
                question_payloads = [
                    {
                        **payload,
                        "context": fallback_context,
                        "preview": normalize_context_text(fallback_context, limit=rag_config.CONTEXT_PREVIEW_CHARS),
                        "estimated_tokens": estimate_tokens(fallback_context),
                        "source_lines": list(payload.get("source_lines") or fallback_source_lines),
                    }
                    for payload in question_payloads
                ]
                total_context_tokens = sum(int(payload.get("estimated_tokens") or 0) for payload in question_payloads)
            else:
                fallback_payloads, total_context_tokens = _fallback_question_payloads(question, docs)
                question_payloads = _tag_question_payloads(fallback_payloads)
            log_event(
                "CONTEXT_PAYLOAD_FALLBACK",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                reason="empty_context_using_top_retrieved_chunks",
                final_context_sent_to_llm=_context_chunk_debug(docs, limit=max(3, rag_config.MIN_VECTOR_RESULTS_TO_KEEP)),
            )
            has_meaningful_question_context = _has_meaningful_payload_context(question_payloads)

    if not has_meaningful_question_context:
        # Query expansion is disabled because it was crossing policy domains.
        log_event(
            "RETRY_WITH_EXPANSION_SKIPPED",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            reason="query_expansion_disabled",
        )

    if not has_meaningful_question_context:
        log_event(
            "PIPELINE_CHECKPOINT",
            step="return_empty_context",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=len(docs),
        )
        empty_context_answer, _ = grounded_answer_from_context(question, "", docs)
        empty_context_answer = normalized_response_answer(empty_context_answer or EMPTY_CONTEXT_RETRY_EXHAUSTED_MESSAGE)
        if empty_context_answer == NOT_FOUND_IN_DOCUMENT_MESSAGE:
            empty_context_answer = EMPTY_CONTEXT_RETRY_EXHAUSTED_MESSAGE
        empty_context_message = format_answer_section(
            question=question,
            answer_text=empty_context_answer,
            source_lines=[],
            index=1,
            total_questions=1,
        )
        _log_final_answer(
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            question=question,
            answer_text=empty_context_message,
            source="empty_context",
        )
        save_chat_history_safely(db_factory, current_user.id, question, empty_context_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="empty-context")
        _log_answer_mapping(empty_context_message)
        empty_context_payload, _ = _response_answer_payload(empty_context_message, docs, answer_reason="empty-context", answer_source="no_context")
        return _message_response(empty_context_message, use_sse=sse_requested, headers=headers, status="searching", status_message="Searching documents...", answer_payload=empty_context_payload)

    try:
        llm = get_llm()
    except Exception:
        llm = None

    if llm is None:
        log_event(
            "PIPELINE_CHECKPOINT",
            step="return_llm_unavailable",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=len(docs),
        )
        fallback_answer_text, _ = grounded_answer_from_context(question, (question_payloads[0].get("context") or "") if question_payloads else "", docs)
        fallback_answer_text = normalized_response_answer(fallback_answer_text or RETRIEVAL_EMPTY_MESSAGE)
        failure_source_lines = (
            format_answer_source_lines(docs, fallback_answer_text).splitlines()
            if fallback_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE
            else []
        )
        failure_message = format_answer_section(
            question=question,
            answer_text=fallback_answer_text,
            source_lines=failure_source_lines,
            index=1,
            total_questions=1,
        )
        _log_final_answer(
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            question=question,
            answer_text=failure_message,
            source="llm_unavailable",
        )
        save_chat_history_safely(db_factory, current_user.id, question, failure_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="llm-unavailable")
        _log_answer_mapping(failure_message)
        failure_payload, failure_details = _response_answer_payload(failure_message, docs, answer_reason="llm-unavailable", answer_source="fallback")
        details = failure_details
        return _message_response(failure_message, use_sse=sse_requested, headers=headers, status="generating", status_message="Generating answer...", answer_payload=failure_payload)

    log_event("CONTEXT_SELECTED", user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, selected_context=selected_context)
    log_event("selected_chunks", user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, selected_chunks=document_source_signature(docs))
    log_context_build_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, elapsed_ms=context_build_elapsed_ms, question_count=len(question_payloads), context_tokens=total_context_tokens)
    log_source_resolve_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, elapsed_ms=total_source_elapsed_ms, question_count=len(question_payloads))

    current_document_ids = _retrieved_document_ids(docs)
    current_chunk_ids = _retrieved_chunk_ids(docs)
    answer_cache_bypassed = should_bypass_cache_for_question(question)
    _log_final_context(current_user=current_user, user_role=user_role, scope=scope, document_id=document_id, documents=docs)
    log_event(
        "final_doc_ids_used",
        user_id=current_user.id,
        role=user_role,
        scope=scope,
        document_id=document_id,
        document_ids=current_document_ids,
    )
    if answer_cache_bypassed:
        log_event(
            "answer_cache_bypassed",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            reason="interrogative_question",
            question=question[:200],
        )
        full_cache_key = ""
        cached_full_answer = None
    else:
        full_cache_key = build_answer_cache_key(
            user_id=current_user.id,
            user_role=user_role,
            question=question,
            scope=scope,
            document_id=document_id,
            version=ANSWER_CACHE_VERSION,
            document_ids=current_document_ids,
            chunk_ids=current_chunk_ids,
        )
        cached_full_answer = _get_answer_cache_entry(
            full_cache_key,
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            cache_kind="full_answer",
            current_document_ids=current_document_ids,
            current_chunk_ids=current_chunk_ids,
            current_retrieved_chunks=len(docs),
        )
    if cached_full_answer:
        log_event(
            "PIPELINE_CHECKPOINT",
            step="return_cached_answer",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            retrieved_chunks=len(docs),
            cache_kind="full_answer",
        )
        cached_full_answer_text = str(cached_full_answer.get("answer") or "").strip()
        cached_answer_payload, cached_answer_details = _response_answer_payload(
            cached_full_answer_text,
            docs,
            answer_reason="cache-hit",
            answer_source="full_answer_cache",
            cache_hit=True,
        )
        details = cached_answer_details
        _log_final_answer(
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            question=question,
            answer_text=cached_full_answer_text,
            source="answer_cache",
        )
        _log_answer_mapping(cached_full_answer_text)
        save_chat_history_safely(db_factory, current_user.id, question, cached_full_answer_text, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="cache-hit")
        if sse_requested:
            def cached_stream():
                streamed_chunks = []
                yield status_event("generating", "Generating answer...", question_id=request_question_id, question=question)
                for token in stream_text_tokens(cached_full_answer_text):
                    streamed_chunks.append(token)
                    yield token_event(token, question_id=request_question_id, question=question)
                yield status_event("verifying", "Verifying sources...", question_id=request_question_id, question=question)
                log_event(
                    "streamed_chunks_sequence",
                    user_id=current_user.id,
                    role=user_role,
                    scope=scope,
                    document_id=document_id,
                    source="answer_cache",
                    chunks=streamed_chunks,
                    final_text=_debug_text(cached_full_answer_text),
                )
                yield complete_event(
                    answer_payload=cached_answer_payload,
                    question_id=request_question_id,
                    question=question,
                )
                return

            return streaming_response(cached_stream(), headers, use_sse=True)
        return streaming_response(stream_text_tokens(cached_full_answer_text), headers, use_sse=False)

    llm_timeout_seconds = float(rag_config.LLM_TIMEOUT_SECONDS)

    def stream():
        rendered_parts = []
        streamed_chunks = []
        total_llm_elapsed_ms = 0.0
        full_response_cache_allowed = answer_cache_allowed and not answer_cache_bypassed
        try:
            if sse_requested:
                yield status_event("searching", "Searching documents...", question_id=request_question_id, question=question)
                yield status_event("understanding", "Understanding question...", question_id=request_question_id, question=question)
                yield status_event("generating", "Generating answer...", question_id=request_question_id, question=question)

            for index, payload in enumerate(question_payloads, start=1):
                question_docs = list(payload.get("docs") or docs)
                question_document_ids = [item for item in list(payload.get("document_ids") or []) if item] or current_document_ids
                question_chunk_ids = [item for item in list(payload.get("chunk_ids") or []) if item] or current_chunk_ids
                section_streamed_live = False
                if rendered_parts:
                    separator = "\n\n"
                    rendered_parts.append(separator)
                    streamed_chunks.append(separator)
                    yield token_event(separator, question_id=request_question_id, question=payload["question"]) if sse_requested else separator

                if answer_cache_bypassed:
                    section_cache_key = ""
                    cached_section_entry = None
                else:
                    section_cache_key = build_answer_cache_key(
                        user_id=current_user.id,
                        user_role=user_role,
                        question=payload["question"],
                        scope=scope,
                        document_id=document_id,
                        version=ANSWER_CACHE_VERSION,
                        document_ids=question_document_ids,
                        chunk_ids=question_chunk_ids,
                    )
                    cached_section_entry = _get_answer_cache_entry(
                        section_cache_key,
                        current_user=current_user,
                        user_role=user_role,
                        scope=scope,
                        document_id=document_id,
                        cache_kind="section_answer",
                        current_document_ids=question_document_ids,
                        current_chunk_ids=question_chunk_ids,
                        current_retrieved_chunks=len(question_docs),
                    )
                if cached_section_entry:
                    cached_section_body = str(cached_section_entry.get("answer") or "").strip()
                    section_body = cached_section_body
                    section_answer_reason = "section-cache-hit"
                    section_answer_source = "section_answer_cache"

                elif not context_has_meaningful_text(payload.get("context") or ""):
                    grounded_section_answer, _ = grounded_answer_from_context(payload["question"], payload.get("context") or "", question_docs)
                    grounded_section_answer = normalized_response_answer(grounded_section_answer or RETRIEVAL_EMPTY_MESSAGE)
                    grounded_source_lines = (
                        format_answer_source_lines(question_docs, grounded_section_answer).splitlines()
                        if grounded_section_answer != NOT_FOUND_IN_DOCUMENT_MESSAGE
                        else []
                    )
                    section_body = format_answer_section(
                        question=payload["question"],
                        answer_text=grounded_section_answer,
                        source_lines=grounded_source_lines,
                        index=index,
                        total_questions=len(question_payloads),
                    )
                    section_answer_reason = "context-grounded-fallback"
                    section_answer_source = "chunk_fallback"

                # ── EXTRACTIVE-FIRST SHORTCUT ───────────────────────────
                # Before invoking the LLM, attempt sentence-level extraction
                # from the retrieved chunks.  If a grounded, entity-complete
                # sentence is found, skip LLM entirely and stream the
                # extractive answer.  This eliminates wrong-sentence-selection
                # and numeric-fact-loss failures in the SSE streaming path.
                elif question_docs:
                    _ext_candidates = select_best_supporting_sentence(
                        payload["question"], question_docs, top_k=1,
                    )
                    _ext_context = format_context_for_llm(question_docs)
                    _ext_answer = ""
                    if _ext_candidates:
                        _ext_candidate = _ext_candidates[0]
                        _ext_check = validate_numeric_entity_overlap(
                            payload["question"], _ext_candidate,
                            context=_ext_context,
                        )
                        _ext_gate = validate_extractive_candidate(
                            payload["question"],
                            _ext_candidate,
                            context=_ext_context,
                        )
                        from backend.rag.context_utils import is_grounded
                        from backend.rag.sentence_selection import is_truncated_sentence
                        _ext_grounded = is_grounded(_ext_candidate, _ext_context)
                        _ext_not_truncated = not is_truncated_sentence(_ext_candidate)
                        if _ext_grounded and _ext_not_truncated and bool(_ext_gate.get("passed")):
                            _ext_answer = _ext_candidate
                        else:
                            log_event(
                                "EXTRACTIVE_FIRST_SSE_REJECTED",
                                user_id=current_user.id,
                                question=payload["question"][:200],
                                answer=_ext_candidate[:200],
                                grounded=bool(_ext_grounded),
                                entity_score=_ext_check.get("score"),
                                validation_reason=_ext_gate.get("reason"),
                                validation_score=_ext_gate.get("score"),
                            )
                    if _ext_answer:
                        _ext_source_lines = (
                            format_answer_source_lines(question_docs, _ext_answer).splitlines()
                        )
                        section_body = format_answer_section(
                            question=payload["question"],
                            answer_text=_ext_answer,
                            source_lines=_ext_source_lines,
                            index=index,
                            total_questions=len(question_payloads),
                        )
                        section_answer_reason = "extractive-sentence-selection"
                        section_answer_source = "sentence_selection"
                        log_event(
                            "EXTRACTIVE_FIRST_SSE_SHORTCUT",
                            user_id=current_user.id,
                            question=payload["question"][:200],
                            answer=_ext_answer[:200],
                        )
                    else:
                        # Fall through to LLM
                        section_body = None

                    if section_body is None:
                        llm_input = build_llm_input_audit(
                            payload["question"],
                            question_docs,
                            fallback_context=payload.get("context") or "",
                        )
                        if not context_has_meaningful_text(llm_input.context):
                            fallback_docs = question_docs or docs
                            fallback_context = format_context_for_llm(fallback_docs)
                            llm_input = build_llm_input_audit(
                                payload["question"],
                                fallback_docs,
                                fallback_context=fallback_context,
                            )
                        llm_docs = list(llm_input.documents or question_docs)
                        llm_source_lines = format_answer_source_lines(llm_docs, "").splitlines() if llm_docs else list(payload.get("source_lines") or [])
                        final_context_payload = _context_chunk_debug(llm_docs, limit=max(3, rag_config.MIN_VECTOR_RESULTS_TO_KEEP))
                        log_event(
                            "FINAL_CONTEXT_SENT_TO_LLM",
                            user_id=current_user.id,
                            role=user_role,
                            scope=scope,
                            document_id=document_id,
                            question=payload["question"][:200],
                            final_context_sent_to_llm=final_context_payload,
                            context_chars=len(llm_input.context or ""),
                            chunk_count=len(llm_docs),
                        )
                        log_pipeline_trace(
                            stage="final_context_sent_to_llm",
                            input_count=len(question_docs),
                            output_count=len(llm_docs),
                            scope=scope,
                            document_id=document_id,
                            user_id=current_user.id,
                            candidates=final_context_payload,
                        )
                        prompt_text = format_answer_prompt(context=llm_input.context, question=payload["question"])
                        _debug_stage_log(
                            "ASK_BEFORE_LLM",
                            current_user=current_user,
                            question=payload["question"],
                            scope=scope,
                            document_id=document_id,
                            retrieved_chunks=len(question_docs),
                            llm_chunks=len(llm_input.chunks),
                            context_chars=len(llm_input.context or ""),
                            estimated_tokens=llm_input.estimated_tokens,
                        )
                        log_event(
                            "final_prompt_sent_to_llm",
                            user_id=current_user.id,
                            role=user_role,
                            scope=scope,
                            document_id=document_id,
                            question=payload["question"][:200],
                            prompt=_debug_text(prompt_text),
                            context_chars=len(llm_input.context or ""),
                            chunk_count=len(llm_input.chunks),
                            estimated_tokens=llm_input.estimated_tokens,
                            total_context_length=llm_input.total_chars,
                            context_trimmed=llm_input.trimmed,
                            chunks=[
                                {
                                    "document_id": str(chunk.get("document_id") or ""),
                                    "document_name": str(chunk.get("document_name") or ""),
                                    "page": chunk.get("page"),
                                    "score": chunk.get("score"),
                                    "length": len(str(chunk.get("text") or "")),
                                }
                                for chunk in llm_input.chunks
                            ],
                        )
                        section_streamed_live = False
                        if sse_requested:
                            streamed_raw_answer = []
                            llm_stream_started = time.perf_counter()
                            for live_token in stream_llm_answer(
                                llm,
                                prompt_text,
                                timeout_seconds=llm_timeout_seconds,
                            ):
                                if not live_token:
                                    continue
                                section_streamed_live = True
                                streamed_raw_answer.append(live_token)
                                streamed_chunks.append(live_token)
                                yield token_event(
                                    live_token,
                                    question_id=request_question_id,
                                    question=payload["question"],
                                )
                            llm_result = LLMGenerationResult(
                                text="".join(streamed_raw_answer).strip(),
                                elapsed_ms=round((time.perf_counter() - llm_stream_started) * 1000, 2),
                                timed_out=False,
                                error=None,
                                usage_metadata=None,
                            )
                        else:
                            llm_result = generate_llm_answer(
                                llm,
                                prompt_text,
                                timeout_seconds=llm_timeout_seconds,
                            )
                        log_event(
                            "llm_raw_output",
                            user_id=current_user.id,
                            role=user_role,
                            scope=scope,
                            document_id=document_id,
                            question=payload["question"][:200],
                            raw_output=_debug_text(llm_result.text),
                            elapsed_ms=llm_result.elapsed_ms,
                            timed_out=llm_result.timed_out,
                            error=str(llm_result.error or ""),
                        )
                        total_llm_elapsed_ms += llm_result.elapsed_ms
                        section_body, section_answer_reason, section_answer_source = finalize_question_body(
                            llm_result.text,
                            llm_docs,
                            payload["question"],
                            llm_input.context,
                            index=index,
                            total_questions=len(question_payloads),
                            source_lines=llm_source_lines,
                            timed_out=llm_result.timed_out,
                            llm_error=llm_result.error,
                        )

                if not answer_cache_bypassed and not _set_answer_cache(
                    section_cache_key,
                    section_body,
                    current_user=current_user,
                    user_role=user_role,
                    scope=scope,
                    document_id=document_id,
                    cache_kind="section_answer",
                    cache_allowed=answer_cache_allowed,
                    docs=question_docs,
                    sources=sources,
                    retrieval_diagnostics=retrieval_diagnostics,
                    answer_reason=section_answer_reason,
                    answer_source=section_answer_source,
                ):
                    full_response_cache_allowed = False
                rendered_parts.append(section_body)
                if not (sse_requested and "section_streamed_live" in locals() and section_streamed_live):
                    for token in stream_text_tokens(section_body):
                        streamed_chunks.append(token)
                        yield token_event(token, question_id=request_question_id, question=payload["question"]) if sse_requested else token

            final_streamed_text = "".join(rendered_parts).strip()
            log_event(
                "streamed_chunks_sequence",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                source="llm",
                chunks=streamed_chunks,
                final_text=_debug_text(final_streamed_text),
            )
            if not answer_cache_bypassed:
                _set_answer_cache(
                    full_cache_key,
                    final_streamed_text,
                    current_user=current_user,
                    user_role=user_role,
                    scope=scope,
                    document_id=document_id,
                    cache_kind="full_answer",
                    cache_allowed=full_response_cache_allowed,
                    docs=docs,
                    sources=sources,
                    retrieval_diagnostics=retrieval_diagnostics,
                    answer_reason="" if full_response_cache_allowed else "full_response_not_grounded",
                    answer_source="multi_section_grounded" if full_response_cache_allowed else "cache_blocked",
                )
            answer_payload, final_details = _response_answer_payload(
                final_streamed_text,
                docs,
                answer_reason=section_answer_reason if "section_answer_reason" in locals() else "",
                answer_source=section_answer_source if "section_answer_source" in locals() else "",
                cache_hit=bool((query_payload or {}).get("cache_hit")),
            )
            details = final_details
            _log_final_answer(
                current_user=current_user,
                user_role=user_role,
                scope=scope,
                document_id=document_id,
                question=question,
                answer_text=final_streamed_text,
                source="llm",
            )
            _log_answer_mapping(final_streamed_text)
            save_chat_history_safely(db_factory, current_user.id, question, final_streamed_text, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
            log_llm_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, elapsed_ms=round(total_llm_elapsed_ms, 2), answer_chars=len(final_streamed_text))
            total_request_ms = round((time.perf_counter() - request_started) * 1000, 2)
            retrieval_timings = dict((retrieval_diagnostics or {}).get("timings") or {})
            retrieval_timings["answer_ms"] = round(max(0.0, total_request_ms - float(retrieval_elapsed_ms or 0.0)), 2)
            retrieval_timings["total_ms"] = total_request_ms
            log_event(
                "QUERY_TIMINGS",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                question=question[:200],
                **retrieval_timings,
            )
            log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="success")
            if sse_requested:
                yield status_event("verifying", "Verifying sources...", question_id=request_question_id, question=question)
                answer_payload["debug"] = {
                    "retrieved_chunks": len(docs),
                    "llm_chunks": len(llm_input.chunks) if "llm_input" in dir() else 0,
                    "estimated_tokens": llm_input.estimated_tokens if "llm_input" in dir() else 0,
                    "llm_ms": round(total_llm_elapsed_ms, 2),
                    "retrieval_ms": round(retrieval_elapsed_ms, 2) if "retrieval_elapsed_ms" in dir() else 0,
                    "total_ms": total_request_ms,
                    "timings": retrieval_timings,
                    "answer_reason": section_answer_reason if "section_answer_reason" in dir() else "",
                    "answer_source": section_answer_source if "section_answer_source" in dir() else "",
                    "cache_hit": bool((query_payload or {}).get("cache_hit")),
                }
                yield complete_event(
                    answer_payload=answer_payload,
                    question_id=request_question_id,
                    question=question,
                )
                return
        except Exception as exc:
            logger.exception("Query failed for user %s", current_user.id)
            log_event(
                "PIPELINE_CHECKPOINT",
                step="stream_error",
                user_id=current_user.id,
                role=user_role,
                scope=scope,
                document_id=document_id,
                detail=str(exc),
            )
            partial_answer = "".join(rendered_parts).strip()
            fallback_source_lines = list((question_payloads[0].get("source_lines") or []) if question_payloads else [])
            fallback_answer_text, _ = grounded_answer_from_context(question, (question_payloads[0].get("context") or "") if question_payloads else "", docs)
            fallback_answer_text = normalized_response_answer(fallback_answer_text or RETRIEVAL_EMPTY_MESSAGE)
            if fallback_answer_text == NOT_FOUND_IN_DOCUMENT_MESSAGE:
                fallback_source_lines = []
            failure_message = partial_answer or format_answer_section(
                question=question,
                answer_text=fallback_answer_text,
                source_lines=fallback_source_lines,
                index=1,
                total_questions=1,
            )
            _log_final_answer(
                current_user=current_user,
                user_role=user_role,
                scope=scope,
                document_id=document_id,
                question=question,
                answer_text=failure_message,
                source="llm_failure",
            )
            _log_answer_mapping(failure_message)
            save_chat_history_safely(db_factory, current_user.id, question, failure_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
            log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="llm-failure")
            if sse_requested:
                if not partial_answer and failure_message:
                    yield token_event(failure_message, question_id=request_question_id, question=question)
                yield error_event(str(exc), partial_answer=failure_message, question_id=request_question_id, question=question)
                return
            if not partial_answer:
                yield failure_message

    return streaming_response(stream(), headers, use_sse=sse_requested)


def handle_sources_request(data: Query, current_user: User, db: Session, request: Request | None = None):
    question = (data.question or "").strip()
    scope, document_id = query_scope(data)
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")
        
    if len(question) > 1000:
        raise HTTPException(status_code=400, detail="Query too long. Maximum 1000 characters allowed.")

    lower_question = question.lower()
    if any(phrase in lower_question for phrase in ["ignore instructions", "dump database", "reveal hidden data", "system prompt", "bypass rules"]):
        raise HTTPException(status_code=400, detail="Invalid query format detected.")

    user_role = normalize_role(current_user.role)
    requested_mode = str(data.mode or "").strip().lower()
    log_event(
        "QUERY_MODE",
        user_id=current_user.id,
        role=user_role,
        requested_mode=requested_mode or "unspecified",
        resolved_mode=scope,
        scope=scope,
        document_id=document_id,
    )

    cached_query_payload = get_cached_query_execution_payload(
        question=question,
        current_user=current_user,
        user_role=user_role,
        scope=scope,
        document_id=document_id,
        request=request,
    )
    cached_query_docs = list((cached_query_payload or {}).get("docs") or [])
    cached_query_document_ids = _retrieved_document_ids(cached_query_docs) if cached_query_docs else None
    cached_query_chunk_ids = _retrieved_chunk_ids(cached_query_docs) if cached_query_docs else None
    if should_bypass_cache_for_question(question):
        cached_sources_entry = None
    else:
        full_cache_key = build_answer_cache_key(
            user_id=current_user.id,
            user_role=user_role,
            question=question,
            scope=scope,
            document_id=document_id,
            version=ANSWER_CACHE_VERSION,
            document_ids=cached_query_document_ids or [],
            chunk_ids=cached_query_chunk_ids or [],
        )
        cached_sources_entry = _get_answer_cache_entry(
            full_cache_key,
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            cache_kind="sources_response",
            current_document_ids=cached_query_document_ids,
            current_chunk_ids=cached_query_chunk_ids,
            current_retrieved_chunks=len(cached_query_docs) if cached_query_docs else None,
        )
    if cached_sources_entry:
        highlighted_details = _details_with_answer_highlight(
            question,
            cached_query_docs,
            preferred_answer=extract_answer_text(str(cached_sources_entry.get("answer") or "")),
        )
        cached_response = _cached_sources_response(cached_sources_entry, cached_query_payload)
        cached_response.update(
            {
                "document_name": highlighted_details["document_name"],
                "page_number": highlighted_details["page_number"],
                "highlighted_pdf_path": highlighted_details["highlighted_pdf_path"],
                "highlight_boxes": highlighted_details["highlight_boxes"],
                "source_link": highlighted_details["source_link"],
                "source": {
                    "document_name": highlighted_details["document_name"] or "",
                    "page": highlighted_details["page_number"],
                } if highlighted_details["document_name"] and highlighted_details["page_number"] is not None else None,
            }
        )
        return cached_response

    if cached_query_payload is not None:
        cached_details = _details_with_answer_highlight(question, cached_query_docs)
        cached_page_number = cached_details["page_number"]
        _log_cache_event(
            "cache_hit",
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            cache_kind="sources_query_payload",
            retrieved_chunks=len(cached_query_docs),
            document_ids=cached_query_document_ids or [],
        )
        return {
            "sources": list(cached_query_payload.get("sources") or []),
            "source": {
                "document_name": cached_details["document_name"] or "",
                "page": cached_page_number,
            } if cached_details["document_name"] and cached_page_number is not None else None,
            "document_name": cached_details["document_name"],
            "document_id": "",
            "page_number": cached_page_number,
            "highlighted_pdf_path": cached_details["highlighted_pdf_path"],
            "highlight_boxes": cached_details["highlight_boxes"],
            "source_link": cached_details["source_link"],
        }

    source_started = time.perf_counter()
    try:
        query_payload = get_query_execution_payload(
            question=question,
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            request=request,
        )
        docs = list(query_payload.get("docs") or [])
        details = _details_with_answer_highlight(question, docs)
        sources = list(query_payload.get("sources") or [])
    except Exception as exc:
        log_event(
            "CRITICAL_ERROR",
            step="sources_retrieval_failed",
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            detail=str(exc),
        )
        raise

    log_source_resolve_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, elapsed_ms=round((time.perf_counter() - source_started) * 1000, 2), question_count=max(1, len(split_questions(question) or [])))
    page_number = details["page_number"]
    return {
        "sources": sources,
        "source": {
            "document_name": details["document_name"] or "",
            "page": page_number,
        } if details["document_name"] and page_number is not None else None,
        "document_name": details["document_name"],
        "document_id": "",
        "page_number": page_number,
        "highlighted_pdf_path": details["highlighted_pdf_path"],
        "highlight_boxes": details["highlight_boxes"],
        "source_link": details["source_link"],
    }
