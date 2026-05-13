from concurrent.futures import TimeoutError as FuturesTimeoutError
import time

from backend.config import config
from backend.services.document_runtime_cache import get_cached_document_by_id

from .filters import tier_filter_payload, tier_matches_chunk
from .hybrid_retrieval import fuse_retrieval_candidates, retrieve_bm25_candidates
from .logging_utils import log_event, log_pipeline_trace
from .ranking import dedupe_vector_candidates
from .retrieval_base import query_vector_store
from .scoring import raw_score_relevance
from .vector_store import (
    _run_with_timeout,
    extract_filter_keys,
    extract_filter_types,
    get_retrieval_vector_db,
)


def _tolerant_access_filter():
    return {
        "$or": [
            {"access": "employee"},
            {"access": "all"},
            {"access": {"$exists": False}},
        ]
    }


def _relax_filter_payload(filter_payload):
    if not isinstance(filter_payload, dict):
        return filter_payload

    if set(filter_payload.keys()) == {"access"}:
        return _tolerant_access_filter()

    relaxed_payload = {}
    for key, value in filter_payload.items():
        if key == "access":
            relaxed_payload[key] = _tolerant_access_filter()
            continue
        if key in {"$and", "$or"} and isinstance(value, list):
            relaxed_payload[key] = [_relax_filter_payload(item) for item in value]
            continue
        relaxed_payload[key] = value

    return relaxed_payload


def _candidate_is_retrievable(document) -> bool:
    metadata = getattr(document, "metadata", {}) or {}
    document_id = str(metadata.get("document_id") or "").strip()
    if not document_id:
        return False
    cached_record = get_cached_document_by_id(document_id)
    if cached_record is None:
        return True
    return bool(getattr(cached_record, "retrievable", False))


def _candidate_payload(document, raw_score):
    metadata = getattr(document, "metadata", {}) or {}
    return {
        "document_id": str(metadata.get("document_id") or "").strip(),
        "page": metadata.get("page"),
        "chunk_id": str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip(),
        "score": round(raw_score_relevance(raw_score) if raw_score is not None else 0.0, 4),
        "preview": " ".join(str(getattr(document, "page_content", "") or "").split()).strip()[:160],
    }


def log_tier_vector_count(event: str, *, question: str, scope: str, document_id: str, user_id: str, entries, tier: str, retrieval_mode: str, detail: str = ""):
    similarities = [
        raw_score_relevance(raw_score) if raw_score is not None else 0.0
        for _document, raw_score in list(entries or [])
    ]
    log_event(
        event,
        question=question[:200],
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        count=len(entries),
        best_similarity=round(max(similarities, default=0.0), 4),
        retrieval_mode=retrieval_mode,
        detail=detail,
    )


def tier_vector_event_name(tier: str) -> str:
    if tier == "user":
        return "USER_VECTOR_COUNT"
    if tier == "company":
        return "COMPANY_VECTOR_COUNT"
    if tier == "collection":
        return "COLLECTION_VECTOR_COUNT"
    return "DOCUMENT_VECTOR_COUNT"


def vector_tier_candidates(
    question: str,
    tier: str,
    user_role: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
    tenant_id: str = "default",
    top_k: int | None = None,
    include_stats: bool = False,
):
    del user_role

    requested_k = min(max(int(top_k or config.TOP_K_CANDIDATES), 3), 12)
    retrieval_stats = {
        "vector_ms": 0.0,
        "bm25_ms": 0.0,
        "rerank_ms": 0.0,
        "top_k": requested_k,
    }

    def _return(matches):
        if include_stats:
            return list(matches or []), dict(retrieval_stats)
        return list(matches or [])

    normalized_document_id = str(document_id or "").strip()
    normalized_tenant_id = str(tenant_id or "default").strip() or "default"
    strict_scope = scope == "my-document" or tier == "document" or bool(normalized_document_id)

    try:
        filter_payload = _relax_filter_payload(
            tier_filter_payload(tier, normalized_tenant_id, user_id, normalized_document_id)
        )
    except ValueError as filter_build_exc:
        log_event(
            "FILTER_BUILD_FAILED",
            tier=tier,
            scope=scope,
            document_id=normalized_document_id,
            detail=str(filter_build_exc),
            strict_scope=strict_scope,
        )
        return _return([])

    log_event(
        "TIER_FILTER_APPLIED",
        question=question[:200],
        mode=scope,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        strict_scope=strict_scope,
        filter_payload=filter_payload,
        filter_keys=extract_filter_keys(filter_payload),
        filter_types=extract_filter_types(filter_payload),
    )

    vector_db = get_retrieval_vector_db()
    lexical_future = config.QUERY_TIMEOUT_EXECUTOR.submit(
        retrieve_bm25_candidates,
        question,
        normalized_tenant_id,
        scope,
        normalized_document_id,
        user_id,
        limit=config.HYBRID_LEXICAL_LIMIT,
    )

    vector_started = time.perf_counter()
    try:
        raw_candidates = _run_with_timeout(
            f"{tier}_vector_search",
            config.VECTOR_SEARCH_TIMEOUT_SECONDS,
            query_vector_store,
            vector_db,
            question,
            k=requested_k,
            filter_payload=filter_payload,
        )
    except TimeoutError as exc:
        raw_candidates = []
        log_event(
            "VECTOR_TIER_TIMEOUT",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            tier=tier,
            detail=str(exc),
        )
    except Exception as exc:
        raw_candidates = []
        log_event(
            "VECTOR_TIER_QUERY_ERROR",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            tier=tier,
            detail=str(exc),
        )
    finally:
        retrieval_stats["vector_ms"] = round((time.perf_counter() - vector_started) * 1000, 2)

    filtered_candidates = [
        (document, raw_score)
        for document, raw_score in list(raw_candidates or [])
        if tier_matches_chunk(document, tier, normalized_tenant_id, scope, normalized_document_id, user_id)
        and _candidate_is_retrievable(document)
    ]
    filtered_candidates = dedupe_vector_candidates(filtered_candidates)[:requested_k]

    bm25_started = time.perf_counter()
    lexical_candidates = []
    try:
        lexical_candidates = lexical_future.result(timeout=config.LEXICAL_FALLBACK_TIMEOUT_SECONDS)
    except FuturesTimeoutError as lexical_exc:
        lexical_future.cancel()
        log_event(
            "LEXICAL_RETRIEVAL_TIMEOUT",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            tier=tier,
            timeout_seconds=config.LEXICAL_FALLBACK_TIMEOUT_SECONDS,
            detail=str(lexical_exc),
        )
    except Exception as lexical_exc:
        log_event(
            "LEXICAL_RETRIEVAL_FAILED",
            question=question[:200],
            scope=scope,
            document_id=normalized_document_id,
            user_id=user_id,
            tier=tier,
            detail=str(lexical_exc),
        )
    finally:
        retrieval_stats["bm25_ms"] = round((time.perf_counter() - bm25_started) * 1000, 2)

    lexical_candidates = [
        (document, raw_score)
        for document, raw_score in list(lexical_candidates or [])
        if tier_matches_chunk(document, tier, normalized_tenant_id, scope, normalized_document_id, user_id)
        and _candidate_is_retrievable(document)
    ]
    lexical_candidates = dedupe_vector_candidates(lexical_candidates)[:requested_k]

    fused_candidates = []
    if filtered_candidates or lexical_candidates:
        fused_candidates = fuse_retrieval_candidates(
            question,
            filtered_candidates,
            lexical_candidates,
            limit=requested_k,
        )

    final_candidates = dedupe_vector_candidates(
        fused_candidates or filtered_candidates or lexical_candidates
    )[:requested_k]

    if filtered_candidates and lexical_candidates:
        retrieval_mode = "deterministic-hybrid"
    elif filtered_candidates:
        retrieval_mode = "vector-only"
    elif lexical_candidates:
        retrieval_mode = "lexical-only"
    else:
        retrieval_mode = "empty"

    log_pipeline_trace(
        stage="tier_retrieval",
        input_count=1,
        output_count=len(final_candidates),
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        tier=tier,
        retrieval_mode=retrieval_mode,
    )
    log_tier_vector_count(
        tier_vector_event_name(tier),
        question=question,
        scope=scope,
        document_id=document_id,
        user_id=user_id,
        entries=final_candidates,
        tier=tier,
        retrieval_mode=retrieval_mode,
    )
    log_event(
        "TIER_SEARCH_RESULT",
        question=question[:200],
        mode=scope,
        tier=tier,
        document_id=normalized_document_id,
        user_id=user_id,
        filter_payload=filter_payload,
        result_count=len(final_candidates),
        fallback_triggered=False,
        retrieval_mode=retrieval_mode,
        top_chunks=[
            _candidate_payload(document, raw_score)
            for document, raw_score in list(final_candidates[: min(5, len(final_candidates))])
        ],
    )

    return _return(final_candidates)
