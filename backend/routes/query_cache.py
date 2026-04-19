from backend.core import document_details_with_options, response_headers, retrieve_documents, sources_payload
from backend.models import User
from backend.rag import config as rag_config
from backend.rag.context_compression import compress_context_for_question, estimate_tokens
from backend.rag.query_normalizer import normalize_query_for_retrieval
from backend.rag.question_utils import split_questions
from backend.rag.source_resolver import resolve_question_sources
from backend.services.runtime_cache import TTLRuntimeCache, build_runtime_cache_key

from .common import log_source_resolve_time
from .query_answers import format_answer_source_lines
from .query_support import context_has_meaningful_text, format_context_for_llm, normalize_context_text, selected_context_payload

QUERY_EXECUTION_CACHE = TTLRuntimeCache(
    ttl_seconds=rag_config.QUERY_RESULT_CACHE_TTL_SECONDS,
    max_items=rag_config.QUERY_RESULT_CACHE_MAX_ITEMS,
)
POLL_RESPONSE_CACHE = TTLRuntimeCache(
    ttl_seconds=rag_config.POLL_RESPONSE_CACHE_TTL_SECONDS,
    max_items=rag_config.QUERY_RESULT_CACHE_MAX_ITEMS,
)


def query_execution_cache_key(*, user_id: int, user_role: str, question: str, scope: str, document_id: str) -> str:
    return build_runtime_cache_key(
        user_id=int(user_id),
        user_role=str(user_role or "").strip().lower(),
        question=" ".join(str(question or "").split()).strip().lower(),
        scope=str(scope or "").strip().lower(),
        document_id=str(document_id or "").strip(),
        version=rag_config.VECTOR_CACHE_VERSION,
        pipeline_cache_version=rag_config.RETRIEVAL_PIPELINE_CACHE_VERSION,
    )


def poll_response_cache_key(*, endpoint: str, user_id: int, user_role: str) -> str:
    return build_runtime_cache_key(
        endpoint=str(endpoint or "").strip().lower(),
        user_id=int(user_id),
        user_role=str(user_role or "").strip().lower(),
    )


def cached_poll_response(*, endpoint: str, user_id: int, user_role: str, builder):
    cache_key = poll_response_cache_key(endpoint=endpoint, user_id=user_id, user_role=user_role)
    cached_response = POLL_RESPONSE_CACHE.get(cache_key)
    if cached_response is not None:
        return cached_response
    response_payload = builder()
    POLL_RESPONSE_CACHE.set(cache_key, response_payload)
    return response_payload


def query_payload_has_meaningful_context(payload) -> bool:
    return any(context_has_meaningful_text(item.get("context") or "") for item in list(payload.get("question_payloads") or []))


def document_source_signature(documents) -> list[dict[str, object]]:
    return [
        {
            "document_id": str((document.metadata or {}).get("document_id") or "").strip(),
            "page": (document.metadata or {}).get("page"),
            "chunk_id": str((document.metadata or {}).get("chunk_id") or (document.metadata or {}).get("section_id") or "").strip(),
            "source_name": str((document.metadata or {}).get("source_name") or (document.metadata or {}).get("source") or "").strip(),
        }
        for document in documents or []
    ]


def query_execution_cache_invalidation_reason(question: str, payload, *, current_source_signature: list[dict[str, object]] | None = None) -> str:
    docs = list(payload.get("docs") or [])
    if not docs:
        return "empty_cache"
    if len(docs) < rag_config.MIN_VECTOR_RESULTS_TO_KEEP:
        return "weak_context"
    retrieval_diagnostics = dict(payload.get("retrieval_diagnostics") or {})
    if str(retrieval_diagnostics.get("score_gate_decision") or "blocked") != "passed":
        return "low_score"
    if not query_payload_has_meaningful_context(payload):
        return "no_context"
    if current_source_signature is not None:
        if not current_source_signature:
            return "current_retrieval_empty"
        if list(payload.get("source_signature") or []) != list(current_source_signature):
            return "source_mismatch"
    return ""


def invalidate_response_caches():
    QUERY_EXECUTION_CACHE.clear()
    POLL_RESPONSE_CACHE.clear()


def prepare_question_payloads(question_text: str, docs):
    questions = split_questions(question_text) or [question_text.strip()]
    retrieval_query = normalize_query_for_retrieval(question_text).retrieval_text or question_text
    compression_future = rag_config.PREPROCESSING_EXECUTOR.submit(compress_context_for_question, retrieval_query, docs)
    source_future = rag_config.PREPROCESSING_EXECUTOR.submit(resolve_question_sources, retrieval_query, docs)
    compression = compression_future.result()
    source_resolution = source_future.result()
    shared_context = compression.get("context") or ""
    shared_preview = compression.get("preview") or ""
    shared_tokens = int(compression.get("estimated_tokens") or 0)
    shared_source_lines = list(source_resolution.get("lines") or [])

    if docs and not context_has_meaningful_text(shared_context):
        shared_context = format_context_for_llm(docs)
        shared_preview = normalize_context_text(shared_context, limit=rag_config.CONTEXT_PREVIEW_CHARS)
        shared_tokens = estimate_tokens(shared_context)
        if not shared_source_lines:
            shared_source_lines = format_answer_source_lines(docs, "").splitlines()

    prepared_payloads = [
        {
            "question": item,
            "context": shared_context,
            "preview": shared_preview,
            "estimated_tokens": shared_tokens,
            "source_lines": shared_source_lines,
        }
        for item in questions
    ]
    return prepared_payloads, shared_tokens, round(float(source_resolution.get("elapsed_ms") or 0.0), 2)


def build_query_execution_payload(*, question: str, current_user: User, user_role: str, scope: str, document_id: str):
    import time

    from backend.core import log_event
    log_event("PIPELINE_CHECKPOINT", step="before_retrieval", question=question[:200])
    retrieval_started = time.perf_counter()
    docs, retrieval_diagnostics = retrieve_documents(
        question,
        user_role,
        scope=scope,
        document_id=document_id,
        user_id=str(current_user.id),
        tenant_id=str(getattr(current_user, 'tenant_id', None) or 'default'),
        include_diagnostics=True,
    )
    log_event(
        "PIPELINE_CHECKPOINT",
        step="after_retrieval",
        question=question[:200],
        retrieved_chunks=len(docs or []),
        vector_search_called=bool((retrieval_diagnostics or {}).get("vector_search_called")),
    )
    cache_identity = {
        "user_id": int(current_user.id),
        "user_role": str(user_role or "").strip().lower(),
        "scope": str(scope or "").strip().lower(),
        "document_id": str(document_id or "").strip(),
    }
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)
    primary_doc = docs[0] if docs else None
    details = document_details_with_options(primary_doc, db=None, with_highlight=False)
    sources = sources_payload(docs, db=None)
    if not docs:
        log_event(
            "PIPELINE_CHECKPOINT",
            step="return_retrieval_empty",
            question=question[:200],
            retrieved_chunks=0,
            cacheable=False,
        )

    preprocessing_started = time.perf_counter()
    if docs:
        question_payloads, total_context_tokens, total_source_elapsed_ms = prepare_question_payloads(question, docs)
        selected_context = selected_context_payload(docs)
        context_build_elapsed_ms = round((time.perf_counter() - preprocessing_started) * 1000, 2)
        has_meaningful_context = any(context_has_meaningful_text(payload.get("context") or "") for payload in question_payloads)
    else:
        question_payloads = []
        total_context_tokens = 0
        total_source_elapsed_ms = 0.0
        selected_context = []
        context_build_elapsed_ms = 0.0
        has_meaningful_context = False
    cacheable = bool(retrieval_diagnostics.get("cacheable")) and len(docs) >= rag_config.MIN_VECTOR_RESULTS_TO_KEEP and has_meaningful_context
    cache_skip_reason = str(retrieval_diagnostics.get("cache_skip_reason") or "")
    if len(docs) < rag_config.MIN_VECTOR_RESULTS_TO_KEEP:
        cache_skip_reason = "weak_context"
    elif not has_meaningful_context or not docs:
        cache_skip_reason = "no_context"
    if not docs:
        cacheable = False

    return {
        "docs": docs,
        "retrieval_called": True,
        "cache_identity": cache_identity,
        "source_signature": document_source_signature(docs),
        "primary_doc": primary_doc,
        "details": details,
        "sources": sources,
        "headers": response_headers(details, sources),
        "question_payloads": question_payloads,
        "selected_context": selected_context,
        "total_context_tokens": total_context_tokens,
        "total_source_elapsed_ms": total_source_elapsed_ms,
        "context_build_elapsed_ms": context_build_elapsed_ms,
        "retrieval_elapsed_ms": retrieval_elapsed_ms,
        "retrieval_diagnostics": retrieval_diagnostics,
        "cacheable": cacheable,
        "cache_skip_reason": cache_skip_reason,
        "cache_hit": False,
    }


def empty_query_execution_payload() -> dict[str, object]:
    details = document_details_with_options(None, db=None, with_highlight=False)
    return {
        "docs": [],
        "retrieval_called": False,
        "cache_identity": {},
        "source_signature": [],
        "primary_doc": None,
        "details": details,
        "sources": [],
        "headers": response_headers(details, []),
        "question_payloads": [],
        "selected_context": [],
        "total_context_tokens": 0,
        "total_source_elapsed_ms": 0.0,
        "context_build_elapsed_ms": 0.0,
        "retrieval_elapsed_ms": 0.0,
        "retrieval_diagnostics": {
            "best_combined_score": 0.0,
            "score_gate_decision": "blocked",
            "cacheable": False,
            "cache_skip_reason": "no_context",
            "score_gate_applied": True,
            "vector_search_called": False,
        },
        "cacheable": False,
        "cache_skip_reason": "no_context",
        "cache_hit": False,
    }


def get_query_execution_payload(*, question: str, current_user: User, user_role: str, scope: str, document_id: str):
    cache_key = query_execution_cache_key(
        user_id=current_user.id,
        user_role=user_role,
        question=question,
        scope=scope,
        document_id=document_id,
    )
    cached_payload = QUERY_EXECUTION_CACHE.get(cache_key)
    if cached_payload is not None:
        cached_payload = dict(cached_payload)
        invalidation_reason = ""
        current_source_signature = None
        cache_identity = dict(cached_payload.get("cache_identity") or {})
        if not cache_identity:
            invalidation_reason = "cache_identity_missing"
        else:
            if str(cache_identity.get("user_id")) != str(current_user.id):
                invalidation_reason = "cache_identity_user_mismatch"
            elif str(cache_identity.get("user_role")) != str(user_role or "").strip().lower():
                invalidation_reason = "cache_identity_role_mismatch"
            elif str(cache_identity.get("scope")) != str(scope or "").strip().lower():
                invalidation_reason = "cache_identity_scope_mismatch"
            elif str(cache_identity.get("document_id")) != str(document_id or "").strip():
                invalidation_reason = "cache_identity_document_mismatch"
        try:
            current_docs, _current_diagnostics = retrieve_documents(
                question,
                user_role,
                scope=scope,
                document_id=document_id,
                user_id=str(current_user.id),
                tenant_id=str(getattr(current_user, 'tenant_id', None) or 'default'),
                include_diagnostics=True,
            )
            current_source_signature = document_source_signature(current_docs)
            if not invalidation_reason:
                invalidation_reason = query_execution_cache_invalidation_reason(
                    question,
                    cached_payload,
                    current_source_signature=current_source_signature,
                )
        except Exception:
            invalidation_reason = "revalidation_failed"

        retrieval_called = bool(cached_payload.get("retrieval_called"))
        vector_search_called = bool((cached_payload.get("retrieval_diagnostics") or {}).get("vector_search_called"))
        if not retrieval_called or not vector_search_called:
            invalidation_reason = invalidation_reason or "retrieval_not_executed"
            from backend.core import log_event

            log_event(
                "CRITICAL_FAILURE",
                reason="retrieval_not_executed",
                retrieval_called=retrieval_called,
                vector_search_called=vector_search_called,
                cache_hit=True,
                question=question[:200],
                scope=scope,
                document_id=document_id,
                user_id=str(current_user.id),
            )

        if not invalidation_reason:
            cached_payload["cache_hit"] = True
            return cached_payload

    payload = build_query_execution_payload(
        question=question,
        current_user=current_user,
        user_role=user_role,
        scope=scope,
        document_id=document_id,
    )
    if payload.get("cacheable"):
        QUERY_EXECUTION_CACHE.set(cache_key, payload)
    payload = dict(payload)
    retrieval_called = bool(payload.get("retrieval_called"))
    vector_search_called = bool((payload.get("retrieval_diagnostics") or {}).get("vector_search_called"))
    if not retrieval_called:
        from backend.core import log_event

        log_event(
            "CRITICAL_FAILURE",
            reason="retrieval_not_executed",
            retrieval_called=retrieval_called,
            vector_search_called=vector_search_called,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=str(current_user.id),
        )
        raise RuntimeError("CRITICAL: Retrieval never executed")
    if not vector_search_called:
        from backend.core import log_event

        log_event(
            "CRITICAL_FAILURE",
            reason="vector_search_not_executed",
            retrieval_called=retrieval_called,
            vector_search_called=vector_search_called,
            question=question[:200],
            scope=scope,
            document_id=document_id,
            user_id=str(current_user.id),
        )
        raise RuntimeError("Vector search not executed")
    return payload


def get_cached_query_execution_payload(*, question: str, current_user: User, user_role: str, scope: str, document_id: str):
    cache_key = query_execution_cache_key(
        user_id=current_user.id,
        user_role=user_role,
        question=question,
        scope=scope,
        document_id=document_id,
    )
    cached_payload = QUERY_EXECUTION_CACHE.get(cache_key)
    if cached_payload is None:
        return None
    cached_payload = dict(cached_payload)
    if not list(cached_payload.get("docs") or []):
        return None
    retrieval_called = bool(cached_payload.get("retrieval_called"))
    vector_search_called = bool((cached_payload.get("retrieval_diagnostics") or {}).get("vector_search_called"))
    if not retrieval_called or not vector_search_called:
        return None
    cache_identity = dict(cached_payload.get("cache_identity") or {})
    if not cache_identity:
        return None
    if str(cache_identity.get("user_id")) != str(current_user.id):
        return None
    if str(cache_identity.get("user_role")) != str(user_role or "").strip().lower():
        return None
    if str(cache_identity.get("scope")) != str(scope or "").strip().lower():
        return None
    if str(cache_identity.get("document_id")) != str(document_id or "").strip():
        return None
    try:
        current_docs, _current_diagnostics = retrieve_documents(
            question,
            user_role,
            scope=scope,
            document_id=document_id,
            user_id=str(current_user.id),
            tenant_id=str(getattr(current_user, 'tenant_id', None) or 'default'),
            include_diagnostics=True,
        )
        if not list(current_docs or []):
            return None
    except Exception:
        return None
    return cached_payload
