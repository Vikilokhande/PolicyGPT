import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from functools import lru_cache

from fastapi import HTTPException
from backend.db import SessionLocal
from backend.models import Document as PolicyDocument
from langchain_core.documents import Document as LangChainDocument
from backend.rag.config import (
    MIN_CANDIDATE_SIMILARITY,
    RETRIEVAL_EMPTY_MESSAGE,
    TOP_K_RESULTS,
    USER_TIER_SIMILARITY_THRESHOLD,
    VECTOR_COLLECTION_NAME,
)
from backend.rag.logging_utils import configure_rag_logging, log_event, logger
from backend.rag.chunking import get_policy_chunks, split_policy_documents
from backend.rag.normalization import (
    normalize_access,
    normalize_conversation_id,
    normalize_document_id,
    normalize_document_type,
    normalize_optional_int,
    normalize_role,
    normalize_scope,
    normalize_storage_backend,
)
from backend.rag.metadata import (
    add_access_metadata,
    annotate_documents,
    chunk_owner_id,
    combine_filters,
    company_visibility_reason,
    is_company_visible_chunk,
    user_metadata_matches,
)
from backend.rag.query_processing import (
    build_query_profile,
    expand_query_terms,
    phrase_match_size,
    significant_terms,
)
from backend.rag.scoring import (
    detailed_keyword_score,
    document_group_key,
    document_priority_boost,
    keyword_overlap_matches,
    keyword_overlap_score,
    keyword_score,
    numeric_focus_proximity_score,
    quick_keyword_score,
    raw_score_relevance,
    section_relevance_score,
    title_keyword_boost,
)
from backend.rag.ranking import (
    best_entry_similarity,
    build_candidate_entry,
    candidate_debug_payload,
    candidate_similarity_payload,
    dedupe_vector_candidates,
    ensure_required_policy_context,
    has_anchor_relevance_evidence,
    has_direct_relevance_evidence,
    has_sufficient_topic_match,
    matches_required_policy_context,
    merge_retrieved_documents,
    merge_snapshot_documents,
    rank_candidate_matches,
    scored_candidate_entries,
    scored_snapshot_candidates,
    select_ranked_candidates,
)
from backend.rag.filters import (
    all_documents_filter,
    company_documents_filter,
    document_filter,
    get_access_filter,
    matches_chunk_scope,
    matches_collection_tier,
    matches_company_tier,
    matches_user_tier,
    policy_filter,
    tier_filter_payload,
    tier_matches_chunk,
    user_documents_filter,
)
from backend.rag.vector_store import (
    embedding_model_name,
    extract_filter_keys,
    extract_filter_types,
    filter_vector_results,
    get_embeddings,
    get_retrieval_vector_db,
    get_vector_db,
    get_vector_documents_snapshot,
    get_vector_metadata_keys_snapshot,
    get_vector_metadata_types_snapshot,
    is_vector_id_lookup_error,
    load_vector_db,
    persist_vector_db,
    rebuild_vector_db,
    reset_vector_store,
    safe_default_documents,
    vector_collection_count,
    vector_store_missing_document_ids,
    vector_store_needs_rebuild,
)
from backend.rag.retrieval import (
    lexical_candidates,
    log_tier_vector_count,
    merge_tier_matches,
    query_vector_store,
    raw_vector_candidates,
    snapshot_tier_candidates,
    tier_vector_event_name,
    unfiltered_vector_candidates,
    vector_candidates,
    vector_tier_candidates,
)
from backend.rag.rag_service import (
    Query,
    bump_vector_cache_version,
    default_conversation_title,
    document_details,
    document_details_with_options,
    document_record_for_result,
    document_record_map,
    format_answer_prompt as _service_format_answer_prompt,
    get_llm as _service_get_llm,
    page_number,
    prompt,
    query_scope,
    resolve_conversation_title,
    resolved_document_name,
    resolved_source_link,
    response_headers,
    retrieve_documents as _service_retrieve_documents,
    save_chat_history,
    sources_payload,
    template,
    verify_document_embeddings,
)

_VECTOR_INTEGRITY_VALIDATED = False
FAST_TOP_K_RESULTS = 4
FAST_MAX_CONTEXT_CHUNKS = 4
FAST_CONTEXT_CHAR_LIMIT = 2000
FAST_VECTOR_TIMEOUT_SECONDS = 1.5
FAST_VECTOR_CANDIDATE_LIMIT = 5
FAST_LEXICAL_DIVISOR = 200.0
FAST_VECTOR_WEIGHT = 0.7
FAST_LEXICAL_WEIGHT = 0.3
FAST_MIN_SIMILARITY = 0.45
FAST_MIN_TEXT_CHARS = 80
FAST_LEXICAL_ONLY_RAW_SCORE = 1_000_000.0
FAST_RETRIEVAL_EXECUTOR = ThreadPoolExecutor(max_workers=4)
template = """
You are a professional company policy assistant.
Answer ONLY from the provided context.
If context is available, answer using the best supported information from it.
Only reply exactly with "Answer not found in available documents." when no retrieved context is available.
For multiple questions, answer in a numbered list.
Make each item start with the bold question, followed by a short answer.
Keep the answer concise, natural, and deterministic.
Use short bullet points only for procedures or multi-step instructions.
Do not include source snippets or a Sources section in the answer body.

Context:
{context}

Question:
{question}

Answer:
"""


def _normalized_query_scope(scope: str) -> str:
    normalized_scope = str(scope or "all").strip().lower()
    return normalized_scope if normalized_scope in {"all", "company", "my-document"} else "all"


def _strip_user_filters(filter_payload):
    if isinstance(filter_payload, dict):
        cleaned_payload = {}
        for key, value in filter_payload.items():
            if key in {"uploaded_by", "user_id"}:
                continue

            cleaned_value = _strip_user_filters(value)
            if isinstance(cleaned_value, dict) and not cleaned_value:
                continue
            if isinstance(cleaned_value, list):
                cleaned_value = [item for item in cleaned_value if item]
                if not cleaned_value:
                    continue

            cleaned_payload[key] = cleaned_value

        if "$or" in cleaned_payload and not cleaned_payload["$or"]:
            cleaned_payload.pop("$or", None)
        if "$and" in cleaned_payload and not cleaned_payload["$and"]:
            cleaned_payload.pop("$and", None)

        return cleaned_payload

    if isinstance(filter_payload, list):
        return [item for item in (_strip_user_filters(value) for value in filter_payload) if item]

    return filter_payload


def invalidate_vector_integrity_cache():
    global _VECTOR_INTEGRITY_VALIDATED
    _VECTOR_INTEGRITY_VALIDATED = False


def _active_document_ids():
    session = SessionLocal()

    try:
        return {
            normalize_document_id(document_id)
            for (document_id,) in session.query(PolicyDocument.id)
            .filter(
                PolicyDocument.embedding_status == "completed",
                PolicyDocument.chunk_count > 0,
            )
            .all()
        }
    finally:
        session.close()


def _filter_active_candidates(candidates, active_document_ids):
    filtered_candidates = []
    removed_document_ids = set()

    for document, raw_score in candidates or []:
        document_id = normalize_document_id(document.metadata.get("document_id"))

        if document_id and document_id in active_document_ids:
            filtered_candidates.append((document, raw_score))
        elif document_id:
            removed_document_ids.add(document_id)

    if removed_document_ids:
        log_event(
            "INACTIVE_DOCUMENT_FILTERED",
            document_ids=sorted(removed_document_ids),
            count=len(removed_document_ids),
        )

    return filtered_candidates


def _filter_active_documents(documents, active_document_ids):
    filtered_documents = []
    removed_document_ids = set()

    for document in documents or []:
        document_id = normalize_document_id(document.metadata.get("document_id"))

        if document_id and document_id in active_document_ids:
            filtered_documents.append(document)
        elif document_id:
            removed_document_ids.add(document_id)

    if removed_document_ids:
        log_event(
            "INACTIVE_DOCUMENT_FILTERED",
            document_ids=sorted(removed_document_ids),
            count=len(removed_document_ids),
        )

    return filtered_documents


def _chunk_marked_deleted(document) -> bool:
    metadata = getattr(document, "metadata", {}) or {}
    value = metadata.get("is_deleted")

    if isinstance(value, bool):
        return value

    return str(value or "").strip().lower() in {"1", "true", "yes"}


def _matches_retrieval_scope(document, scope: str, document_id: str, active_document_ids) -> bool:
    normalized_document_id = normalize_document_id((document.metadata or {}).get("document_id"))

    if not normalized_document_id:
        return False

    if normalized_document_id not in active_document_ids:
        return False

    if _chunk_marked_deleted(document):
        return False

    return True


def _delete_vector_entries_for_document(vector_db, document_id: str):
    normalized_document_id = normalize_document_id(document_id)
    if not normalized_document_id:
        return

    try:
        vector_db._collection.delete(where={"document_id": normalized_document_id})
        return
    except Exception:
        logger.warning(
            "Filtered orphan vector cleanup failed for document %s; retrying by explicit ids.",
            normalized_document_id,
            exc_info=True,
        )

    try:
        records = vector_db._collection.get(include=["metadatas"])
        ids_to_delete = [
            record_id
            for record_id, metadata in zip(records.get("ids", []) or [], records.get("metadatas", []) or [])
            if metadata and normalize_document_id(metadata.get("document_id")) == normalized_document_id
        ]
        if ids_to_delete:
            vector_db._collection.delete(ids=ids_to_delete)
    except Exception:
        logger.warning(
            "Explicit orphan vector cleanup failed for document %s",
            normalized_document_id,
            exc_info=True,
        )


def _validate_vector_integrity():
    global _VECTOR_INTEGRITY_VALIDATED

    active_document_ids = _active_document_ids()

    if _VECTOR_INTEGRITY_VALIDATED:
        return active_document_ids

    orphan_document_ids = set()

    try:
        vector_db = get_vector_db()
        records = vector_db._collection.get(include=["metadatas"])
        orphan_document_ids = {
            normalize_document_id(metadata.get("document_id"))
            for metadata in records.get("metadatas", []) or []
            if metadata
            and normalize_document_id(metadata.get("document_id"))
            and normalize_document_id(metadata.get("document_id")) not in active_document_ids
        }

        if orphan_document_ids:
            for orphan_document_id in sorted(orphan_document_ids):
                log_event(
                    "METADATA_DELETED",
                    document_id=orphan_document_id,
                    reason="document_missing_from_mysql",
                )
                _delete_vector_entries_for_document(vector_db, orphan_document_id)
                log_event(
                    "VECTOR_DELETED",
                    document_id=orphan_document_id,
                    reason="orphan_vector_cleanup",
                )

            persist_vector_db(vector_db)
            bump_vector_cache_version()
    except Exception:
        logger.exception("Could not validate vector integrity against active documents.")
    finally:
        _VECTOR_INTEGRITY_VALIDATED = True

    return active_document_ids


def _page_candidate_key(document):
    page = document.metadata.get("page")
    source_identity = (
        str(
            document.metadata.get("source_name")
            or document.metadata.get("source")
            or normalize_document_id(document.metadata.get("document_id"))
            or ""
        ).strip().lower()
    )
    return (
        source_identity,
        page if isinstance(page, int) else -1,
    )


def _safe_vector_similarity(raw_score) -> float:
    try:
        return max(0.0, min(1.0, float(raw_score_relevance(raw_score))))
    except (TypeError, ValueError):
        return 0.0


def _normalized_candidate_text(document) -> str:
    return " ".join((document.page_content or "").split()).strip()


def _raw_lexical_score(question: str, document) -> int:
    return max(
        keyword_score(question, document),
        detailed_keyword_score(build_query_profile(question), document),
    )


def _keyword_overlap_count(question: str, document) -> int:
    return keyword_overlap_matches(build_query_profile(question), document)


def _passes_fast_relevance_checks(question: str, document, raw_score, *, require_vector: bool = False) -> bool:
    candidate_text = _normalized_candidate_text(document)
    if len(candidate_text) < FAST_MIN_TEXT_CHARS:
        return False

    lexical_similarity = _normalized_lexical_score(question, document)
    vector_similarity = _safe_vector_similarity(raw_score)

    if require_vector:
        return vector_similarity >= FAST_MIN_SIMILARITY

    if raw_score is not None and raw_score != FAST_LEXICAL_ONLY_RAW_SCORE:
        return vector_similarity >= FAST_MIN_SIMILARITY

    return lexical_similarity > 0.0


def _normalized_lexical_score(question: str, document) -> float:
    return keyword_overlap_score(build_query_profile(question), document)


def _combined_candidate_score(question: str, document, raw_score) -> float:
    vector_similarity = _safe_vector_similarity(raw_score)
    lexical_similarity = _normalized_lexical_score(question, document)
    title_boost = title_keyword_boost(build_query_profile(question), document)
    return min(1.0, (FAST_VECTOR_WEIGHT * vector_similarity) + (FAST_LEXICAL_WEIGHT * lexical_similarity) + title_boost)


def _with_fast_timeout(operation: str, callback, *args, **kwargs):
    future = FAST_RETRIEVAL_EXECUTOR.submit(callback, *args, **kwargs)

    try:
        return future.result(timeout=FAST_VECTOR_TIMEOUT_SECONDS)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"{operation} timed out after {FAST_VECTOR_TIMEOUT_SECONDS} seconds.") from exc


def _rank_fast_candidates(question: str, candidates):
    ranked_candidates = {}

    for document, raw_score in candidates or []:
        candidate_key = _page_candidate_key(document)
        candidate = (
            document,
            raw_score,
            _combined_candidate_score(question, document, raw_score),
        )
        existing_candidate = ranked_candidates.get(candidate_key)
        if existing_candidate is None:
            ranked_candidates[candidate_key] = candidate
            continue

        candidate_rank = (
            candidate[2],
            _normalized_lexical_score(question, candidate[0]),
            _keyword_overlap_count(question, candidate[0]),
            _safe_vector_similarity(candidate[1]),
            _raw_lexical_score(question, candidate[0]),
        )
        existing_rank = (
            existing_candidate[2],
            _normalized_lexical_score(question, existing_candidate[0]),
            _keyword_overlap_count(question, existing_candidate[0]),
            _safe_vector_similarity(existing_candidate[1]),
            _raw_lexical_score(question, existing_candidate[0]),
        )
        if candidate_rank > existing_rank:
            ranked_candidates[candidate_key] = candidate

    ranked_values = list(ranked_candidates.values())
    if any(_normalized_lexical_score(question, item[0]) > 0.0 for item in ranked_values):
        ranked_values = [
            item
            for item in ranked_values
            if _normalized_lexical_score(question, item[0]) > 0.0
        ]

    return sorted(
        ranked_values,
        key=lambda item: (
            -item[2],
            -_normalized_lexical_score(question, item[0]),
            -_keyword_overlap_count(question, item[0]),
            -_safe_vector_similarity(item[1]),
            -_raw_lexical_score(question, item[0]),
            _page_candidate_key(item[0]),
        ),
    )


def _lexical_tier_candidates(
    question: str,
    tier: str,
    user_role: str,
    scope: str,
    document_id: str,
    user_id: str,
    active_document_ids,
):
    candidates = []

    for document in get_vector_documents_snapshot():
        if not _matches_retrieval_scope(document, scope, document_id, active_document_ids):
            continue
        if not _passes_fast_relevance_checks(question, document, FAST_LEXICAL_ONLY_RAW_SCORE):
            continue

        candidates.append((document, FAST_LEXICAL_ONLY_RAW_SCORE))

    return _rank_fast_candidates(question, candidates)[:FAST_TOP_K_RESULTS]


def _vector_tier_candidates_fast(
    question: str,
    tier: str,
    user_role: str,
    scope: str,
    document_id: str,
    user_id: str,
    active_document_ids,
):
    vector_started = time.perf_counter()
    filter_started = None
    filter_payload = None
    raw_candidates = []
    retrieval_mode = "vector-filtered" if filter_payload else "vector-unfiltered"
    last_error = None

    try:
        vector_db = get_retrieval_vector_db()
    except HTTPException as exc:
        retrieval_mode = "lexical-fallback"
        last_error = str(exc.detail)
        vector_db = None

    if vector_db is not None:
        for attempt in range(1, 3):
            try:
                raw_candidates = _with_fast_timeout(
                    f"{tier}_vector_search",
                    query_vector_store,
                    vector_db,
                    question,
                    k=FAST_VECTOR_CANDIDATE_LIMIT,
                    filter_payload=filter_payload,
                )
                break
            except Exception as exc:
                last_error = str(exc)
                if attempt == 2:
                    retrieval_mode = "lexical-fallback"

    vector_elapsed_ms = round((time.perf_counter() - vector_started) * 1000, 2)

    if retrieval_mode == "lexical-fallback":
        ranked_fallback = _lexical_tier_candidates(
            question,
            tier,
            user_role,
            scope,
            document_id,
            user_id,
            active_document_ids,
        )
        log_event(
            "VECTOR_TIME",
            tier=tier,
            scope=scope,
            elapsed_ms=vector_elapsed_ms,
            retrieval_mode=retrieval_mode,
            detail=last_error,
        )
        log_event(
            "FILTER_TIME",
            tier=tier,
            scope=scope,
            elapsed_ms=0.0,
            count=len(ranked_fallback),
            retrieval_mode=retrieval_mode,
        )
        return ranked_fallback

    filter_started = time.perf_counter()
    filtered_candidates = []

    for document, raw_score in raw_candidates:
        if not _matches_retrieval_scope(document, scope, document_id, active_document_ids):
            continue
        if not _passes_fast_relevance_checks(question, document, raw_score, require_vector=True):
            continue

        filtered_candidates.append((document, raw_score))

    filter_elapsed_ms = round((time.perf_counter() - filter_started) * 1000, 2)
    ranked_candidates = _rank_fast_candidates(question, filtered_candidates)[:FAST_TOP_K_RESULTS]

    if not ranked_candidates:
        ranked_fallback = _lexical_tier_candidates(
            question,
            tier,
            user_role,
            scope,
            document_id,
            user_id,
            active_document_ids,
        )
        log_event(
            "VECTOR_TIME",
            tier=tier,
            scope=scope,
            elapsed_ms=vector_elapsed_ms,
            retrieval_mode="vector-empty-lexical-fallback",
            count=len(raw_candidates),
            detail="no-ranked-candidates",
        )
        log_event(
            "FILTER_TIME",
            tier=tier,
            scope=scope,
            elapsed_ms=filter_elapsed_ms,
            count=len(ranked_fallback),
            retrieval_mode="vector-empty-lexical-fallback",
        )
        return ranked_fallback

    log_event(
        "VECTOR_TIME",
        tier=tier,
        scope=scope,
        elapsed_ms=vector_elapsed_ms,
        retrieval_mode=retrieval_mode,
        count=len(raw_candidates),
    )
    log_event(
        "FILTER_TIME",
        tier=tier,
        scope=scope,
        elapsed_ms=filter_elapsed_ms,
        count=len(ranked_candidates),
        retrieval_mode=retrieval_mode,
    )

    return ranked_candidates


def _prepare_context_documents(documents):
    grouped_documents = {}
    ordered_group_keys = []

    for document in documents or []:
        group_key = document_group_key(document)
        if group_key not in grouped_documents:
            grouped_documents[group_key] = []
            ordered_group_keys.append(group_key)
        grouped_documents[group_key].append(document)

    prepared_documents = []
    seen_keys = set()
    remaining_chars = FAST_CONTEXT_CHAR_LIMIT

    group_offsets = {group_key: 0 for group_key in ordered_group_keys}

    while remaining_chars > 0 and len(prepared_documents) < FAST_MAX_CONTEXT_CHUNKS:
        advanced = False

        for group_key in ordered_group_keys:
            group_documents = grouped_documents.get(group_key) or []
            group_offset = group_offsets[group_key]

            while group_offset < len(group_documents):
                document = group_documents[group_offset]
                group_offset += 1
                candidate_key = _page_candidate_key(document)
                if candidate_key in seen_keys:
                    continue

                seen_keys.add(candidate_key)
                normalized_content = _normalized_candidate_text(document)
                if len(normalized_content) < FAST_MIN_TEXT_CHARS:
                    continue

                clipped_content = normalized_content[:remaining_chars].rstrip()
                if not clipped_content:
                    continue

                prepared_documents.append(
                    LangChainDocument(
                        page_content=clipped_content,
                        metadata=dict(document.metadata),
                    )
                )
                remaining_chars -= len(clipped_content)
                advanced = True
                break

            group_offsets[group_key] = group_offset

            if remaining_chars <= 0 or len(prepared_documents) >= FAST_MAX_CONTEXT_CHUNKS:
                break

        if not advanced:
            break

    return prepared_documents


def _merge_scope_candidates(question: str, *candidate_groups):
    merged_candidates = [
        candidate
        for candidate_group in candidate_groups
        for candidate in (candidate_group or [])
    ]
    return [
        (document, raw_score)
        for document, raw_score, _combined_score in _rank_fast_candidates(question, merged_candidates)[:FAST_TOP_K_RESULTS]
    ]


def retrieve_documents(
    question: str,
    user_role: str,
    scope: str = "company",
    document_id: str = "",
    user_id: str = "",
):
    from .system import synchronize_document_services

    requested_scope = _normalized_query_scope(scope)
    requested_document_id = normalize_document_id(document_id)
    requested_user_id = normalize_document_id(user_id)
    normalized_user_role = normalize_role(user_role)
    normalized_scope = "all"
    normalized_document_id = ""
    normalized_user_id = ""

    try:
        synchronize_document_services()
    except Exception:
        logger.exception("Pre-retrieval document synchronization failed.")
        log_event(
            "DOCUMENT_SYNC_FAILURE",
            scope=requested_scope,
            document_id=requested_document_id,
            user_id=requested_user_id,
        )

    active_document_ids = _validate_vector_integrity()

    normalized_question = "\n".join(
        line.strip()
        for line in str(question or "").splitlines()
        if line.strip()
    ) or str(question or "").strip()

    retrieval_started = time.perf_counter()
    tier_futures = {}

    tier_futures["active"] = FAST_RETRIEVAL_EXECUTOR.submit(
        _vector_tier_candidates_fast,
        normalized_question,
        "collection",
        normalized_user_role,
        normalized_scope,
        "",
        normalized_user_id,
        active_document_ids,
    )
    active_matches = tier_futures["active"].result()
    merged_matches = [*active_matches]
    if any(_safe_vector_similarity(item[1]) >= FAST_MIN_SIMILARITY for item in merged_matches):
        merged_matches = [
            item
            for item in merged_matches
            if _safe_vector_similarity(item[1]) >= FAST_MIN_SIMILARITY
        ]
    active_best_similarity = max((item[2] for item in active_matches), default=0.0)

    final_ranked_candidates = sorted(
        merged_matches,
        key=lambda item: (
            -item[2],
            -_normalized_lexical_score(normalized_question, item[0]),
            -_keyword_overlap_count(normalized_question, item[0]),
            -_safe_vector_similarity(item[1]),
            -_raw_lexical_score(normalized_question, item[0]),
            _page_candidate_key(item[0]),
        ),
    )
    final_documents = _prepare_context_documents(
        [document for document, _raw_score, _combined_score in final_ranked_candidates[:FAST_MAX_CONTEXT_CHUNKS]]
    )
    retrieval_elapsed_ms = round((time.perf_counter() - retrieval_started) * 1000, 2)

    log_event(
        "ACTIVE_RESULTS",
        question=normalized_question[:200],
        scope=requested_scope,
        document_id=requested_document_id,
        user_id=requested_user_id,
        count=len(active_matches),
        best_similarity=round(active_best_similarity, 4),
        results=candidate_debug_payload(
            [(document, raw_score) for document, raw_score, _combined_score in active_matches],
            limit=FAST_TOP_K_RESULTS,
        ),
    )
    log_event(
        "FINAL_RESULTS",
        question=normalized_question[:200],
        scope=requested_scope,
        document_id=requested_document_id,
        user_id=requested_user_id,
        count=len(final_documents),
        elapsed_ms=retrieval_elapsed_ms,
        results=candidate_debug_payload([(document, 0.0) for document in final_documents], limit=FAST_MAX_CONTEXT_CHUNKS),
    )

    return final_documents


def _normalized_prompt_question(question: str) -> str:
    questions = [line.strip() for line in str(question or "").splitlines() if line.strip()]
    if not questions:
        return ""
    if len(questions) == 1:
        return questions[0]
    return "\n".join(f"{index}. {item}" for index, item in enumerate(questions, start=1))


def format_answer_prompt(context: str, question: str) -> str:
    started = time.perf_counter()
    normalized_context = str(context or "").strip()[:FAST_CONTEXT_CHAR_LIMIT]
    normalized_question = _normalized_prompt_question(question)
    prompt_text = template.format(context=normalized_context, question=normalized_question)
    log_event(
        "CONTEXT_TIME",
        question=normalized_question[:200],
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        context_length=len(normalized_context),
        prompt_length=len(prompt_text),
    )
    return prompt_text


class _TimedLLMProxy:
    def __init__(self, llm):
        self._llm = llm

    def stream(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            for chunk in self._llm.stream(*args, **kwargs):
                yield chunk
        finally:
            log_event(
                "LLM_TIME",
                mode="stream",
                elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            )

    def invoke(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return self._llm.invoke(*args, **kwargs)
        finally:
            log_event(
                "LLM_TIME",
                mode="invoke",
                elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            )

    def __getattr__(self, name):
        return getattr(self._llm, name)


@lru_cache(maxsize=1)
def get_llm():
    return _TimedLLMProxy(_service_get_llm())

__all__ = [name for name in globals() if not name.startswith("_")]
