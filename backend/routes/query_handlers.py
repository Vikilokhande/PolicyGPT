import logging
import time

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
from backend.rag.llm_runtime import build_llm_input_audit, generate_llm_answer, stream_text_tokens
from backend.rag.logging_utils import log_pipeline_trace
from backend.rag.query_processing import classify_query_intent
from backend.rag.query_normalizer import normalize_query_for_retrieval
from backend.rag.question_utils import split_questions
from backend.rag.streaming_generator import (
    complete_event,
    error_event,
    status_event,
    token_event,
    wants_sse_response,
)

from .common import (
    NO_RELEVANT_INFORMATION_MESSAGE,
    log_context_build_time,
    log_llm_time,
    log_source_resolve_time,
    log_total_query_time,
    save_chat_history_safely,
    single_message_stream,
    streaming_response,
)
from .query_answers import (
    build_frontend_answer_payload,
    finalize_question_body,
    format_answer_source_lines,
    grounded_answer_from_context,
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


def _debug_stage_log(stage: str, *, current_user: User | None, question: str = "", **payload):
    user_id = getattr(current_user, "id", None)
    logger.info(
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
        "FINAL_ANSWER",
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
    skip_reason = _answer_cache_skip_reason(
        cache_allowed=cache_allowed,
        answer_text=answer_text,
        sources=sources,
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
            sources=sources,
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
    if not document_name and cached_sources:
        document_name = cached_sources[0]

    page_number = details.get("page_number")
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


def handle_ask_request(data: Query, request: Request, current_user: User, db: Session):
    request_started = time.perf_counter()
    question = (data.question or "").strip()
    scope, document_id = query_scope(data)
    normalized_query = normalize_query_for_retrieval(question)
    sse_requested = wants_sse_response(request.headers.get("accept"))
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
    query_intent = classify_query_intent(question)
    query_intent["skip_retrieval"] = False
    log_event("PIPELINE_CHECKPOINT", step="after_classification", skip_retrieval=query_intent["skip_retrieval"])
    for event_name, payload in (
        ("query_received", {"question": question[:200]}),
        ("QUERY_START", {"question": question[:200]}),
        (
            "QUERY_CLASSIFICATION",
            {
                "classification": query_intent["classification"],
                "skip_retrieval": query_intent["skip_retrieval"],
                "word_count": query_intent["word_count"],
                "normalized_question": query_intent["normalized_question"][:200],
            },
        ),
        (
            "query_normalized",
            {
                "normalized_question": normalized_query.normalized_question[:200],
                "retrieval_question": normalized_query.retrieval_text[:200],
            },
        ),
    ):
        log_event(event_name, user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, **payload)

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

    details = document_details_with_options(None, db=None, with_highlight=False)
    headers = response_headers(details, [])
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
        query_payload = get_query_execution_payload(question=question, current_user=current_user, user_role=user_role, scope=scope, document_id=document_id)
        docs = list(query_payload.get("docs") or [])
        details = query_payload.get("details") or details
        sources = list(query_payload.get("sources") or [])
        headers = query_payload.get("headers") or headers
        question_payloads = list(query_payload.get("question_payloads") or [])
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
        save_chat_history_safely(db, current_user.id, question, fallback_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="retrieval-empty-after-error")
        return _message_response(fallback_message, use_sse=sse_requested, headers=headers, status="searching", status_message="Searching documents...", answer_payload=empty_answer_payload(fallback_answer))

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
        not_found_answer = NOT_FOUND_IN_DOCUMENT_MESSAGE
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
        save_chat_history_safely(db, current_user.id, question, not_found_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(
            user_id=current_user.id,
            role=user_role,
            scope=scope,
            document_id=document_id,
            request_started=request_started,
            result="retrieval-empty" if not docs else "retrieval-blocked",
        )
        return _message_response(not_found_message, use_sse=sse_requested, headers=headers, status="searching", status_message="Searching documents...", answer_payload=empty_answer_payload(not_found_answer))

    if docs and not any(context_has_meaningful_text(payload.get("context") or "") for payload in question_payloads):
        fallback_context = format_context_for_llm(docs)
        if context_has_meaningful_text(fallback_context):
            fallback_source_lines = format_answer_source_lines(docs, "").splitlines()
            question_payloads = [
                {
                    **payload,
                    "context": fallback_context,
                    "preview": normalize_context_text(fallback_context, limit=rag_config.CONTEXT_PREVIEW_CHARS),
                    "estimated_tokens": total_context_tokens,
                    "source_lines": list(payload.get("source_lines") or fallback_source_lines),
                }
                for payload in question_payloads
            ]

    if not any(context_has_meaningful_text(payload.get("context") or "") for payload in question_payloads):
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
        empty_context_answer = normalized_response_answer(empty_context_answer or NO_RELEVANT_INFORMATION_MESSAGE)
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
        save_chat_history_safely(db, current_user.id, question, empty_context_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="empty-context")
        return _message_response(empty_context_message, use_sse=sse_requested, headers=headers, status="searching", status_message="Searching documents...", answer_payload=empty_answer_payload(empty_context_answer))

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
        save_chat_history_safely(db, current_user.id, question, failure_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="llm-unavailable")
        return _message_response(failure_message, use_sse=sse_requested, headers=headers, status="generating", status_message="Generating answer...", answer_payload=build_frontend_answer_payload(failure_message, docs))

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
        _log_final_answer(
            current_user=current_user,
            user_role=user_role,
            scope=scope,
            document_id=document_id,
            question=question,
            answer_text=cached_full_answer_text,
            source="answer_cache",
        )
        save_chat_history_safely(db, current_user.id, question, cached_full_answer_text, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
        log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="cache-hit")
        if sse_requested:
            def cached_stream():
                streamed_chunks = []
                yield status_event("generating", "Generating answer...")
                for token in stream_text_tokens(cached_full_answer_text):
                    streamed_chunks.append(token)
                    yield token_event(token)
                yield status_event("verifying", "Verifying sources...")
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
                yield complete_event(answer_payload=build_frontend_answer_payload(cached_full_answer_text, docs))

            return streaming_response(cached_stream(), headers, use_sse=True)
        return streaming_response(stream_text_tokens(cached_full_answer_text), headers, use_sse=False)

    def stream():
        rendered_parts = []
        streamed_chunks = []
        total_llm_elapsed_ms = 0.0
        full_response_cache_allowed = answer_cache_allowed and not answer_cache_bypassed
        try:
            if sse_requested:
                yield status_event("searching", "Searching documents...")
                yield status_event("understanding", "Understanding question...")
                yield status_event("generating", "Generating answer...")

            for index, payload in enumerate(question_payloads, start=1):
                question_docs = list(payload.get("docs") or docs)
                question_document_ids = [item for item in list(payload.get("document_ids") or []) if item] or current_document_ids
                question_chunk_ids = [item for item in list(payload.get("chunk_ids") or []) if item] or current_chunk_ids
                if rendered_parts:
                    separator = "\n\n"
                    rendered_parts.append(separator)
                    streamed_chunks.append(separator)
                    yield token_event(separator) if sse_requested else separator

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
                    rendered_parts.append(cached_section_body)
                    for token in stream_text_tokens(cached_section_body):
                        streamed_chunks.append(token)
                        yield token_event(token) if sse_requested else token
                    continue

                if not context_has_meaningful_text(payload.get("context") or ""):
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
                else:
                    llm_input = build_llm_input_audit(
                        payload["question"],
                        question_docs,
                        fallback_context=payload.get("context") or "",
                    )
                    llm_docs = list(llm_input.documents or question_docs)
                    llm_source_lines = format_answer_source_lines(llm_docs, "").splitlines() if llm_docs else list(payload.get("source_lines") or [])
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
                    llm_result = generate_llm_answer(llm, prompt_text, timeout_seconds=rag_config.LLM_TIMEOUT_SECONDS)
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
                        usage_metadata=llm_result.usage_metadata or {},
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
                for token in stream_text_tokens(section_body):
                    streamed_chunks.append(token)
                    yield token_event(token) if sse_requested else token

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
            _log_final_answer(
                current_user=current_user,
                user_role=user_role,
                scope=scope,
                document_id=document_id,
                question=question,
                answer_text=final_streamed_text,
                source="llm",
            )
            save_chat_history_safely(db, current_user.id, question, final_streamed_text, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
            log_llm_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, elapsed_ms=round(total_llm_elapsed_ms, 2), answer_chars=len(final_streamed_text))
            log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="success")
            if sse_requested:
                yield status_event("verifying", "Verifying sources...")
                yield complete_event(answer_payload=build_frontend_answer_payload(final_streamed_text, docs))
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
            save_chat_history_safely(db, current_user.id, question, failure_message, details, conversation_id=data.conversation_id, conversation_title=data.conversation_title)
            log_total_query_time(user_id=current_user.id, role=user_role, scope=scope, document_id=document_id, request_started=request_started, result="llm-failure")
            if sse_requested:
                if not partial_answer and failure_message:
                    yield token_event(failure_message)
                yield error_event(str(exc), partial_answer=failure_message)
                return
            if not partial_answer:
                yield failure_message

    return streaming_response(stream(), headers, use_sse=sse_requested)


def handle_sources_request(data: Query, current_user: User, db: Session):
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
    query_intent = classify_query_intent(question)
    query_intent["skip_retrieval"] = False

    cached_query_payload = get_cached_query_execution_payload(
        question=question,
        current_user=current_user,
        user_role=user_role,
        scope=scope,
        document_id=document_id,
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
        return _cached_sources_response(cached_sources_entry, cached_query_payload)

    if cached_query_payload is not None:
        cached_details = cached_query_payload.get("details") or document_details(None, db=None)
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
        query_payload = get_query_execution_payload(question=question, current_user=current_user, user_role=user_role, scope=scope, document_id=document_id)
        docs = list(query_payload.get("docs") or [])
        primary_doc = query_payload.get("primary_doc") or (docs[0] if docs else None)
        details = document_details(primary_doc, db=None)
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
